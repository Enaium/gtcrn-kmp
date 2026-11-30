/*
 * Copyright (c) 2026 Enaium
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

package cn.enaium.gtcrn.examples.waveform

import cn.enaium.audio.AudioBuffer
import cn.enaium.audio.AudioException
import cn.enaium.audio.AudioFormat
import cn.enaium.audio.AudioInput
import cn.enaium.audio.AudioOutput
import cn.enaium.audio.AudioSystem
import cn.enaium.audio.SampleFormat
import cn.enaium.audio.audioSystem
import cn.enaium.gtcrn.GTCRN_HOP_SIZE
import cn.enaium.gtcrn.GTCRN_SAMPLE_RATE
import cn.enaium.gtcrn.Gtcrn
import cn.enaium.gtcrn.createGtcrn

/** GTCRN processes 16 kHz mono only. */
internal const val GTCRN_RATE = GTCRN_SAMPLE_RATE

/** Frames buffered by a device, in GTCRN hops: 10 x 16 ms. */
private const val BUFFER_FRAMES = 10

/** UI frames between two attempts to open a device. */
private const val RETRY_FRAMES = 30

/**
 * The audio half of the example: reads the default input device at GTCRN's
 * fixed 16 kHz mono format, denoises every completed 16 ms frame with the
 * model embedded in gtcrn-kmp, publishes the
 * raw and the denoised samples into [inputScope] / [outputScope], and plays the
 * denoised signal back when playback is on.
 *
 * The device is drained from the render loop ([drain]) rather than a background
 * thread, which is what lets the same code run on the JVM and as a native
 * executable. The device buffers [BUFFER_FRAMES] hops, far more than one UI
 * frame, so a slow frame cannot drop audio.
 *
 * GTCRN's STFT holds one hop back, so the output scope is 16 ms behind the
 * input scope. The status line reports that latency.
 */
class DenoisePipeline private constructor(
    private val gtcrn: Gtcrn,
    private val system: AudioSystem,
    windowSamples: Int,
) : AutoCloseable {

    companion object {
        /**
         * Creates the ONNX session and the audio backend. Suspending because
         * the ONNX Runtime web backend really awaits on Kotlin/JS and Kotlin/Wasm.
         */
        suspend fun open(windowSamples: Int): DenoisePipeline {
            val gtcrn = createGtcrn()
            val system = try {
                audioSystem()
            } catch (t: Throwable) {
                gtcrn.close()
                throw t
            }
            return DenoisePipeline(gtcrn, system, windowSamples)
        }
    }

    /** Raw samples, as captured. */
    val inputScope = WaveformScope(windowSamples)

    /** Denoised samples, aligned with the input up to one hop of latency. */
    val outputScope = WaveformScope(windowSamples)

    /** Format requested from the devices. */
    val format: AudioFormat = AudioFormat(GTCRN_RATE, 1, SampleFormat.PCM_S16)

    /** Samples per GTCRN frame (256 = 16 ms at 16 kHz). */
    val frameSize: Int = GTCRN_HOP_SIZE

    /** Backend serving the devices, e.g. `"Core Audio"`. */
    val systemName: String get() = system.name

    /** Keeps both devices closed while set. */
    var paused: Boolean = false

    /** Plays the denoised signal back. Off by default: monitoring a microphone
     *  without asking feeds back. */
    var playbackEnabled: Boolean = false

    /** Playback level, `0..1`; the plots always show the unscaled signal. */
    var playbackVolume: Float = 1f

    /** Human readable name of the capture endpoint, once one is open. */
    var deviceName: String = "system default"
        private set

    /** Human readable name of the playback endpoint, once one is open. */
    var playbackDeviceName: String = "system default"
        private set

    /** Why no capture stream is open, or `null` while one is. */
    var captureError: String? = null
        private set

    /** Why no playback stream is open, or `null` while one is. */
    var playbackError: String? = null
        private set

    /** Samples fed to the denoiser since the device was opened. */
    var processedSamples: Long = 0L
        private set

    /** Playback frames the output device could not take in time. */
    var droppedPlaybackFrames: Long = 0L
        private set

    /** Colour of the synthetic noise mixed into the capture. */
    var noiseType: NoiseType = NoiseType.WHITE

    /** Level of the synthetic noise, or [NOISE_OFF_DB] to mix in nothing. */
    var noiseLevelDb: Float = NOISE_OFF_DB
        set(value) {
            field = value
            noiseAmplitude = if (value <= NOISE_OFF_DB) 0f else dbfsToAmplitude(value)
        }

    private var noiseAmplitude = 0f

    private val noise = NoiseGenerator()

    private var input: AudioInput? = null

    private var output: AudioOutput? = null

    // Scratch for one device read. It must fit whatever the device hands back
    // in a single call, otherwise the conversion would silently clip.
    private val buffer: AudioBuffer

    private val playbackBuffer: AudioBuffer

    private val samples: FloatArray

    // A process call may write one hop more than it was fed.
    private val denoised: FloatArray

    private val playbackSamples: FloatArray

    private var captureRetry = 0

    private var playbackRetry = 0

    private var closed = false

    /** Wall time of the most recent model run, in ms. */
    val inferenceMillis: Double get() = gtcrn.lastInferenceMillis

    /** Wall time of the most recent process call, in ms. */
    val processMillis: Double get() = gtcrn.lastProcessMillis

    /** Frames run through the model since the pipeline was created. */
    val processedFrames: Long get() = gtcrn.processedFrames

    /** One hop of algorithmic latency, in ms. */
    val latencyMillis: Double get() = gtcrn.latencyMillis

    init {
        buffer = AudioBuffer(format, frameSize * BUFFER_FRAMES)
        playbackBuffer = AudioBuffer(format, frameSize)
        samples = FloatArray(frameSize * BUFFER_FRAMES)
        denoised = FloatArray(samples.size + frameSize)
        playbackSamples = FloatArray(frameSize)
    }

    /**
     * Opens the devices the settings ask for, then denoises everything the
     * capture device buffered. Called once per UI frame; returns how many input
     * samples were read.
     */
    suspend fun drain(): Int {
        if (closed || paused) return 0
        val stream = input ?: openCaptureAfterRetry() ?: return 0
        syncPlayback()

        var processed = 0
        while (true) {
            val frames = stream.readNonBlocking(buffer)
            if (frames <= 0) break
            processed += process(frames)
        }
        return processed
    }

    /** Opens the capture device at most once every [RETRY_FRAMES] calls. */
    private fun openCaptureAfterRetry(): AudioInput? {
        if (captureRetry > 0) {
            captureRetry--
            return null
        }
        captureRetry = RETRY_FRAMES
        return openCapture()?.also { input = it }
    }

    private fun openCapture(): AudioInput? = try {
        val stream = system.openInput(format, bufferFrames = frameSize * BUFFER_FRAMES)
        check(stream.format.channelCount == 1 && stream.format.sampleRate == GTCRN_RATE) {
            "GTCRN needs 16 kHz mono, but the device opened as ${stream.format}"
        }
        stream.start()
        deviceName = stream.device?.name ?: system.defaultInputDevice()?.name ?: "system default"
        captureError = null
        println("capturing $deviceName [$systemName] $format")
        stream
    } catch (e: AudioException) {
        if (captureError == null) {
            val available = system.inputDevices().joinToString { it.name }
            captureError = "${e.message} - inputs: [$available]"
            println("capture unavailable: $captureError; retrying")
        }
        null
    }

    /** Opens or closes the playback stream to match [playbackEnabled]. */
    private fun syncPlayback() {
        if (!playbackEnabled) {
            output?.let {
                it.close()
                output = null
            }
            playbackError = null
            return
        }
        if (output != null) return
        if (playbackRetry > 0) {
            playbackRetry--
            return
        }
        playbackRetry = RETRY_FRAMES
        output = openPlayback()
    }

    private fun openPlayback(): AudioOutput? = try {
        val stream = system.openOutput(format, bufferFrames = frameSize * BUFFER_FRAMES)
        stream.start()
        playbackDeviceName = stream.device?.name ?: system.defaultOutputDevice()?.name ?: "system default"
        playbackError = null
        println("playing to $playbackDeviceName [$systemName] $format")
        stream
    } catch (e: AudioException) {
        if (playbackError == null) {
            val available = system.outputDevices().joinToString { it.name }
            playbackError = "${e.message} - outputs: [$available]"
            println("playback unavailable: $playbackError; retrying")
        }
        null
    }

    /** Denoises every sample the device returned in one read. */
    private suspend fun process(frames: Int): Int {
        val count = buffer.toFloats(samples, frames)
        noise.add(samples, count, noiseType, noiseAmplitude)
        inputScope.append(samples, count)

        val produced = gtcrn.process(samples, denoised, 0, count)
        if (produced > 0) {
            outputScope.append(denoised, produced)
            play(denoised, produced)
        }
        processedSamples += count
        return count
    }

    /** Hands the new denoised samples to the playback device, one hop at a time. */
    private fun play(values: FloatArray, count: Int) {
        val stream = output ?: return
        val volume = playbackVolume
        var offset = 0
        while (offset < count) {
            val length = minOf(frameSize, count - offset)
            for (i in 0 until length) playbackSamples[i] = values[offset + i] * volume
            playbackBuffer.putFloats(playbackSamples, length)
            val written = stream.writeNonBlocking(playbackBuffer)
            val taken = if (written > 0) written else 0
            if (taken < length) droppedPlaybackFrames += (length - taken).toLong()
            offset += length
        }
    }

    /** Releases the devices (if opened), the denoiser and the backend. */
    override fun close() {
        if (closed) return
        closed = true
        input?.close()
        input = null
        output?.close()
        output = null
        gtcrn.close()
        system.close()
    }
}
