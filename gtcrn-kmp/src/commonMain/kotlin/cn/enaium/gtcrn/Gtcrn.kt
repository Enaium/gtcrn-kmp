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

package cn.enaium.gtcrn

import cn.enaium.onnxruntime.Env
import cn.enaium.onnxruntime.FloatTensor
import cn.enaium.onnxruntime.GraphOptimizationLevel
import cn.enaium.onnxruntime.LogLevel
import cn.enaium.onnxruntime.Session
import cn.enaium.onnxruntime.SessionOptions
import cn.enaium.onnxruntime.Tensor
import cn.enaium.onnxruntime.createEnv
import cn.enaium.onnxruntime.createSession
import cn.enaium.onnxruntime.createSessionOptions
import cn.enaium.gtcrn.model.Resources
import kotlin.time.TimeSource

/** Sample rate GTCRN was trained on. */
const val GTCRN_SAMPLE_RATE: Int = 16_000

/** STFT frame size (32 ms at [GTCRN_SAMPLE_RATE]). */
const val GTCRN_FFT_SIZE: Int = 512

/** STFT hop size, and therefore the number of samples per model inference. */
const val GTCRN_HOP_SIZE: Int = 256

/** Non-redundant FFT bins in the model input. */
const val GTCRN_FFT_BINS: Int = GTCRN_FFT_SIZE / 2 + 1

/** Samples the streaming pipeline holds back once it is running (16 ms). */
const val GTCRN_LATENCY_SAMPLES: Int = GTCRN_HOP_SIZE

/** Official streaming model, simplified for ONNX Runtime. */
const val GTCRN_MODEL_URL: String =
    "https://github.com/Xiaobin-Rong/gtcrn/raw/main/stream/onnx_models/gtcrn_simple.onnx"

/** Resource path of the streaming model embedded in this library. */
const val GTCRN_EMBEDDED_MODEL: String = "gtcrn_simple.onnx"

private val MIX_SHAPE = longArrayOf(1, GTCRN_FFT_BINS.toLong(), 1, 2)
private val CONV_CACHE_SHAPE = longArrayOf(2, 1, 16, 16, 33)
private val TRA_CACHE_SHAPE = longArrayOf(2, 3, 1, 1, 16)
private val INTER_CACHE_SHAPE = longArrayOf(2, 1, 33, 16)

private val CONV_CACHE_SIZE = CONV_CACHE_SHAPE.fold(1L) { a, b -> a * b }.toInt()
private val TRA_CACHE_SIZE = TRA_CACHE_SHAPE.fold(1L) { a, b -> a * b }.toInt()
private val INTER_CACHE_SIZE = INTER_CACHE_SHAPE.fold(1L) { a, b -> a * b }.toInt()

/**
 * Streaming speech enhancement with GTCRN.
 *
 * The 16 kHz input is framed into 32 ms windows with a 16 ms hop, each window is
 * turned into the 257-bin spectrum the model expects, the model's complex mask
 * is applied to the same spectrum, and the result is overlap-added back. The
 * model's convolution, attention and inter-frame RNN caches are carried from
 * one hop to the next, so the output is that of the offline model, 16 ms behind
 * the input.
 *
 * Most callers want [GtcrnDenoiser] / [createGtcrnDenoiser], which hides this
 * framing and gives one frame in, one frame out. This class is the underlying
 * API for arbitrary chunk sizes and is what the waveform example polls the
 * audio device with.
 *
 * ```kotlin
 * val gtcrn = createGtcrn()  // embedded official model
 * try {
 *   val input = FloatArray(256)  // 16 ms at 16 kHz
 *   val output = FloatArray(512)  // room for a hop plus one more
 *   val count = gtcrn.process(input, output)
 *   // ... feed the next hop ...
 *   // on shutdown: gtcrn.flush(tail) writes the last held-back samples
 * } finally {
 *   gtcrn.close()
 * }
 * ```
 *
 * All methods that run the model suspend because onnxruntime-kmp is
 * asynchronous on Kotlin/JS and Kotlin/Wasm. On the JVM, Android and native
 * targets they complete without yielding; `runBlocking` is fine there.
 *
 * Instances are not thread-safe: feed one stream from one thread at a time.
 */
class Gtcrn internal constructor(
    private val env: Env,
    private val session: Session,
    private val options: SessionOptions?,
) : AutoCloseable {

    private val convCache = FloatArray(CONV_CACHE_SIZE)

    private val traCache = FloatArray(TRA_CACHE_SIZE)

    private val interCache = FloatArray(INTER_CACHE_SIZE)

    private val stft = StreamingStft { mixInput, enhancedOutput ->
        runModel(mixInput, enhancedOutput)
    }

    private var closed = false

    /** Sample rate of [process] and [flush]: always [GTCRN_SAMPLE_RATE]. */
    val sampleRate: Int get() = GTCRN_SAMPLE_RATE

    /** Samples per model inference: always [GTCRN_HOP_SIZE]. */
    val hopSize: Int get() = GTCRN_HOP_SIZE

    /** Samples the stream holds back once running: [GTCRN_HOP_SIZE]. */
    val latencySamples: Int get() = GTCRN_LATENCY_SAMPLES

    /** [latencySamples] in milliseconds (16 ms). */
    val latencyMillis: Double = GTCRN_LATENCY_SAMPLES * 1000.0 / GTCRN_SAMPLE_RATE

    /** Wall time of the most recent model run, in milliseconds. */
    var lastInferenceMillis: Double = 0.0
        private set

    /** Wall time of the most recent [process] or [flush] call, in milliseconds. */
    var lastProcessMillis: Double = 0.0
        private set

    /** Frames run through the model since creation or the last [reset]. */
    val processedFrames: Long get() = stft.processedFrames

    /**
     * Feeds [length] samples starting at [offset] in [input] and writes every
     * sample that became available to [output], starting at index 0.
     *
     * At most `length + hopSize - 1` samples are written. The first call of a
     * stream produces nothing (or fewer samples than were fed), because both the
     * look-ahead half-window and the next frame are needed before a block is
     * complete; from the third hop on, every hop in produces one hop out.
     *
     * [output] must have room for `length + hopSize` samples: a call that ends
     * just past a frame boundary completes one frame more than it fed, and each
     * completed frame writes a hop. The number of samples actually written is
     * returned.
     */
    suspend fun process(
        input: FloatArray,
        output: FloatArray,
        offset: Int = 0,
        length: Int = input.size - offset,
    ): Int {
        check(!closed) { "the denoiser is closed" }
        val start = TimeSource.Monotonic.markNow()
        val written = stft.process(input, offset, length, output, 0)
        lastProcessMillis = start.elapsedNow().inWholeMicroseconds / 1000.0
        return written
    }

    /**
     * Finishes the current stream: reflects the end of the signal, runs the
     * remaining frames and writes all samples that were still held back to
     * [output], starting at index 0.
     *
     * The output needs room for [GTCRN_HOP_SIZE] * 2 samples. Returns the number
     * of samples written, which is exactly the number of fed samples that have
     * not been returned by [process] yet. Call [reset] to start another stream.
     */
    suspend fun flush(output: FloatArray): Int {
        check(!closed) { "the denoiser is closed" }
        val start = TimeSource.Monotonic.markNow()
        val written = stft.flush(output, 0)
        lastProcessMillis = start.elapsedNow().inWholeMicroseconds / 1000.0
        return written
    }

    /**
     * Denoises a complete signal in one call and returns an array of the same
     * length. This resets the stream state first, so the result does not depend
     * on anything fed before. Use [process]/[flush] for live audio.
     */
    suspend fun enhance(input: FloatArray): FloatArray {
        check(!closed) { "the denoiser is closed" }
        reset()
        val output = FloatArray(input.size + GTCRN_HOP_SIZE)
        val written = process(input, output, 0, input.size)
        val tail = FloatArray(GTCRN_HOP_SIZE * 2)
        val flushed = flush(tail)
        check(written + flushed == input.size) {
            "stream lost samples: $written processed + $flushed flushed != ${input.size}"
        }
        tail.copyInto(output, written, 0, flushed)
        return output.copyOf(input.size)
    }

    /**
     * Clears the model caches and the STFT buffers, so the next [process] starts
     * a new stream. The ONNX session (and its loaded weights) is kept.
     */
    fun reset() {
        check(!closed) { "the denoiser is closed" }
        stft.reset()
        convCache.fill(0f)
        traCache.fill(0f)
        interCache.fill(0f)
    }

    /** Releases the ONNX session, its options and the environment. Idempotent. */
    override fun close() {
        if (closed) return
        closed = true
        session.close()
        options?.close()
        env.close()
    }

    private suspend fun runModel(mixInput: FloatArray, enhancedOutput: FloatArray) {
        val start = TimeSource.Monotonic.markNow()
        val outputs = session.run(
            "mix" to FloatTensor(MIX_SHAPE, mixInput),
            "conv_cache" to FloatTensor(CONV_CACHE_SHAPE, convCache),
            "tra_cache" to FloatTensor(TRA_CACHE_SHAPE, traCache),
            "inter_cache" to FloatTensor(INTER_CACHE_SHAPE, interCache),
        )
        lastInferenceMillis = start.elapsedNow().inWholeMicroseconds / 1000.0

        copyOutput(outputs, "enh", enhancedOutput)
        copyOutput(outputs, "conv_cache_out", convCache)
        copyOutput(outputs, "tra_cache_out", traCache)
        copyOutput(outputs, "inter_cache_out", interCache)
    }

    private fun copyOutput(outputs: Map<String, Tensor>, name: String, destination: FloatArray) {
        val tensor = outputs[name] as? FloatTensor
            ?: throw IllegalStateException("model output '$name' is missing or not float32")
        require(tensor.data.size == destination.size) {
            "model output '$name' has ${tensor.data.size} values, expected ${destination.size}"
        }
        tensor.data.copyInto(destination)
    }
}

/**
 * Creates a GTCRN denoiser from the official streaming model embedded in this
 * library. No file, classpath entry or platform asset has to be supplied; the
 * model is decoded from the compiled artifact.
 *
 * @param intraOpThreads threads ONNX Runtime may use inside one inference.
 */
suspend fun createGtcrn(intraOpThreads: Int = 1): Gtcrn {
    val model = checkNotNull(Resources.readBytes(GTCRN_EMBEDDED_MODEL)) {
        "the embedded $GTCRN_EMBEDDED_MODEL is missing from this build"
    }
    return createGtcrn(model, intraOpThreads)
}

/**
 * Creates a GTCRN denoiser from an `.onnx` model on disk.
 *
 * @param intraOpThreads threads ONNX Runtime may use inside one inference. One
 *   thread is enough for the 16 ms budget and keeps the frame-to-frame time
 *   predictable; raise it only on a machine where inference does not fit.
 */
suspend fun createGtcrn(modelPath: String, intraOpThreads: Int = 1): Gtcrn =
    openGtcrn(intraOpThreads) { env, options -> createSession(env, modelPath, options) }

/**
 * Creates a GTCRN denoiser from an in-memory `.onnx` model.
 *
 * Useful when the model is packaged as a resource or downloaded at runtime.
 */
suspend fun createGtcrn(model: ByteArray, intraOpThreads: Int = 1): Gtcrn =
    openGtcrn(intraOpThreads) { env, options -> createSession(env, model, options) }

private suspend fun openGtcrn(
    intraOpThreads: Int,
    openSession: suspend (Env, SessionOptions) -> Session,
): Gtcrn {
    require(intraOpThreads > 0) { "intraOpThreads must be positive: $intraOpThreads" }
    val env = createEnv(LogLevel.WARNING)
    val options = createSessionOptions()
    try {
        options.setGraphOptimizationLevel(GraphOptimizationLevel.ENABLE_ALL)
        options.setIntraOpNumThreads(intraOpThreads)
        val session = openSession(env, options)
        try {
            validate(session)
        } catch (t: Throwable) {
            session.close()
            throw t
        }
        return Gtcrn(env, session, options)
    } catch (t: Throwable) {
        options.close()
        env.close()
        throw t
    }
}

private val REQUIRED_INPUTS = listOf("mix", "conv_cache", "tra_cache", "inter_cache")
private val REQUIRED_OUTPUTS = listOf("enh", "conv_cache_out", "tra_cache_out", "inter_cache_out")

private fun validate(session: Session) {
    val missingInputs = REQUIRED_INPUTS - session.inputNames.toSet()
    require(missingInputs.isEmpty()) {
        "not a GTCRN streaming model: missing inputs $missingInputs; the model has ${session.inputNames}"
    }
    val missingOutputs = REQUIRED_OUTPUTS - session.outputNames.toSet()
    require(missingOutputs.isEmpty()) {
        "not a GTCRN streaming model: missing outputs $missingOutputs; the model has ${session.outputNames}"
    }
}
