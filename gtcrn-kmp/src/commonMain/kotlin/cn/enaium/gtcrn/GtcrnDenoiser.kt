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

/**
 * A fixed-frame GTCRN denoiser shaped like rnnoise's `Rnnoise` interface: one
 * frame in, one frame out, no STFT buffers to manage.
 *
 * ```kotlin
 * val denoiser = createGtcrnDenoiser()   // the embedded official model
 * try {
 *     val input = FloatArray(denoiser.frameSize)
 *     val output = FloatArray(denoiser.frameSize)
 *     while (streamHasAudio()) {
 *         readExactly(input)             // 256 samples = 16 ms at 16 kHz
 *         denoiser.processFrame(input, output)
 *         writeToOutput(output)
 *     }
 *     writeToOutput(denoiser.flush())    // the last frame still held back
 * } finally {
 *     denoiser.close()
 * }
 * ```
 *
 * [frameSize] is [GTCRN_HOP_SIZE] (256 samples, 16 ms). GTCRN needs one hop of
 * look-ahead, so the **first** [processFrame] call produces silence; from then
 * on each call returns the denoised version of the previous input frame. The
 * silence frame is the latency reported by [latencyMillis], and a live loop
 * either plays it (it is silence) or drops it.
 *
 * The output-buffer overload does not allocate; the single-argument overload
 * allocates the returned frame and is meant for short clips or tests. Both are
 * suspend because onnxruntime-web genuinely suspends on the browser targets; on
 * the JVM, Android and native targets they complete without yielding, so
 * `runBlocking` is fine in an audio loop.
 *
 * Instances are not thread-safe. Create one per stream and close it when done.
 */
interface GtcrnDenoiser : AutoCloseable {

    /** Sample rate expected by the denoiser: always [GTCRN_SAMPLE_RATE] (16 kHz). */
    val sampleRate: Int

    /** Samples per frame: always [GTCRN_HOP_SIZE] (256 = 16 ms). */
    val frameSize: Int

    /** Look-ahead introduced by the first silent frame, in milliseconds (16 ms). */
    val latencyMillis: Double

    /**
     * Denoises exactly one [frameSize]-sample frame from [input] into [output].
     *
     * Only the first [frameSize] samples of each array are read/written.
     * The first call of a new stream writes silence; afterwards each call writes
     * the denoised previous input frame.
     */
    suspend fun processFrame(input: FloatArray, output: FloatArray)

    /** Denoises one frame and returns the [frameSize]-sample result. */
    suspend fun processFrame(input: FloatArray): FloatArray

    /**
     * Flushes the stream and returns the last frame that was still held back.
     *
     * Call this once after the last input frame; the result is zero-padded to
     * [frameSize]. Calling it again returns silence. The denoiser cannot process
     * more frames after a flush.
     */
    suspend fun flush(): FloatArray

    /** Releases the ONNX session. Idempotent. */
    override fun close()
}

/**
 * Creates a frame denoiser from the official streaming model embedded in this
 * library. This is the simplest entry point for live audio.
 */
suspend fun createGtcrnDenoiser(intraOpThreads: Int = 1): GtcrnDenoiser =
    FrameGtcrnDenoiser(createGtcrn(intraOpThreads))

/** Creates a frame denoiser from an `.onnx` model on disk. */
suspend fun createGtcrnDenoiser(modelPath: String, intraOpThreads: Int = 1): GtcrnDenoiser =
    FrameGtcrnDenoiser(createGtcrn(modelPath, intraOpThreads))

/** Creates a frame denoiser from an in-memory `.onnx` model. */
suspend fun createGtcrnDenoiser(model: ByteArray, intraOpThreads: Int = 1): GtcrnDenoiser =
    FrameGtcrnDenoiser(createGtcrn(model, intraOpThreads))

private class FrameGtcrnDenoiser(private val gtcrn: Gtcrn) : GtcrnDenoiser {

    override val sampleRate: Int get() = gtcrn.sampleRate

    override val frameSize: Int get() = gtcrn.hopSize

    override val latencyMillis: Double get() = gtcrn.latencyMillis

    // process(input of one hop) may write one hop plus the extra room the
    // arbitrary-chunk API documents.
    private val buffer = FloatArray(frameSize * 2)

    private var flushed = false

    override suspend fun processFrame(input: FloatArray, output: FloatArray) {
        check(!flushed) { "the denoiser was flushed; create a new one for another stream" }
        require(input.size >= frameSize) {
            "input has ${input.size} samples, need at least $frameSize"
        }
        require(output.size >= frameSize) {
            "output has ${output.size} samples, need at least $frameSize"
        }

        val produced = gtcrn.process(input, buffer, 0, frameSize)
        // A fixed-hop stream produces either nothing (the priming frame) or
        // exactly one frame.
        val count = minOf(produced, frameSize)
        if (count > 0) buffer.copyInto(output, 0, 0, count)
        if (count < frameSize) output.fill(0f, count, frameSize)
    }

    override suspend fun processFrame(input: FloatArray): FloatArray =
        FloatArray(frameSize).also { processFrame(input, it) }

    override suspend fun flush(): FloatArray {
        if (flushed) return FloatArray(frameSize)
        flushed = true
        val count = gtcrn.flush(buffer)
        check(count <= frameSize) { "unexpected flush size: $count" }
        return FloatArray(frameSize) { if (it < count) buffer[it] else 0f }
    }

    override fun close() = gtcrn.close()
}
