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

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Does the spectral work for one model frame. [mix] is the model's `mix` input
 * laid out as 257 complex bins (real, imaginary) and [enhanced] must receive
 * the model's `enh` output in the same layout.
 */
internal fun interface SpectrumProcessor {
    suspend fun process(mix: FloatArray, enhanced: FloatArray)
}

/**
 * A radix-2 real FFT of a fixed power-of-two [size].
 *
 * The size is fixed at 512 by the GTCRN model: a 32 ms window at 16 kHz with
 * 257 non-redundant bins. The tables and the scratch buffers are allocated
 * once so a frame costs no allocations.
 */
internal class RealFft(private val size: Int) {

    init {
        require(size >= 2 && size and (size - 1) == 0) { "size must be a power of two: $size" }
    }

    private val log2 = size.countTrailingZeroBits()

    private val reversed = IntArray(size) {
        var value = it
        var result = 0
        repeat(log2) {
            result = (result shl 1) or (value and 1)
            value = value shr 1
        }
        result
    }

    // cos/sin of 2*pi*k/size. The butterfly only ever needs k < size/2.
    private val cosTable = FloatArray(size / 2) { cos(2.0 * PI * it / size).toFloat() }

    private val sinTable = FloatArray(size / 2) { sin(2.0 * PI * it / size).toFloat() }

    private val re = FloatArray(size)

    private val im = FloatArray(size)

    /**
     * Windows [samples] and writes the non-redundant spectrum to [spectrum]:
     * `spectrum[2k]` is the real part and `spectrum[2k + 1]` the imaginary part
     * of bin `k`, for `k` in `0..size/2` (inclusive).
     */
    fun analyze(samples: FloatArray, window: FloatArray, spectrum: FloatArray) {
        for (i in 0 until size) {
            re[i] = samples[i] * window[i]
            im[i] = 0f
        }
        transform(inverse = false)
        spectrum[0] = re[0]
        spectrum[1] = 0f
        for (k in 1..size / 2) {
            spectrum[2 * k] = re[k]
            spectrum[2 * k + 1] = im[k]
        }
    }

    /**
     * Inverse-transforms [spectrum] (same layout as [analyze]), applies the
     * synthesis [window] and writes [size] time-domain samples to [output].
     */
    fun synthesize(spectrum: FloatArray, window: FloatArray, output: FloatArray) {
        re[0] = spectrum[0]
        im[0] = spectrum[1]
        for (k in 1 until size / 2) {
            val real = spectrum[2 * k]
            val imaginary = spectrum[2 * k + 1]
            re[k] = real
            im[k] = imaginary
            re[size - k] = real
            im[size - k] = -imaginary
        }
        // Nyquist bin: real-only for a real signal.
        re[size / 2] = spectrum[size]
        im[size / 2] = spectrum[size + 1]

        transform(inverse = true)
        for (i in 0 until size) {
            output[i] = re[i] * window[i]
        }
    }

    private fun transform(inverse: Boolean) {
        for (i in 0 until size) {
            val j = reversed[i]
            if (j > i) {
                val tr = re[i]
                re[i] = re[j]
                re[j] = tr
                val ti = im[i]
                im[i] = im[j]
                im[j] = ti
            }
        }

        var length = 2
        while (length <= size) {
            val half = length / 2
            val step = size / length
            var block = 0
            while (block < size) {
                var twiddle = 0
                val end = block + half
                var i = block
                while (i < end) {
                    val c = cosTable[twiddle]
                    val s = if (inverse) sinTable[twiddle] else -sinTable[twiddle]
                    val j = i + half
                    val tr = re[j] * c - im[j] * s
                    val ti = re[j] * s + im[j] * c
                    re[j] = re[i] - tr
                    im[j] = im[i] - ti
                    re[i] += tr
                    im[i] += ti
                    twiddle += step
                    i++
                }
                block += length
            }
            length = length shl 1
        }

        if (inverse) {
            val scale = 1f / size
            for (i in 0 until size) {
                re[i] *= scale
                im[i] *= scale
            }
        }
    }
}

/** The periodic square-root Hann window GTCRN's STFT uses. */
internal fun sqrtHannWindow(size: Int): FloatArray = FloatArray(size) { n ->
    sqrt(0.5 - 0.5 * cos(2.0 * PI * n / size)).toFloat()
}

/**
 * Streaming STFT -> [SpectrumProcessor] -> ISTFT around the GTCRN model.
 *
 * The framing matches `torch.stft(..., center=True)` with the square-root Hann
 * window: the signal is reflect-padded by half a window, frames of
 * [GTCRN_FFT_SIZE] samples start every [GTCRN_HOP_SIZE] samples, and the
 * inverse uses the same window with overlap-add. The first frame only sees the
 * padding before the signal, so its first half is dropped; a frame's first half
 * is complete as soon as the next frame starts.
 *
 * [process] therefore holds back [GTCRN_HOP_SIZE] samples (16 ms) and emits one
 * block per hop after the first two hops have been fed. [flush] reflect-pads
 * the end, completes the last block and returns everything still pending, so
 * the output of a whole stream is exactly as long as its input.
 */
internal class StreamingStft(private val processor: SpectrumProcessor) {

    private val fft = RealFft(GTCRN_FFT_SIZE)

    private val window = sqrtHannWindow(GTCRN_FFT_SIZE)

    // The current padded frame; always holds the newest frameFill samples.
    private val frame = FloatArray(GTCRN_FFT_SIZE)

    private var frameFill = 0

    // Overlap-add accumulator. After a frame is processed its first hop is
    // complete and emitted, and the second hop stays here for the next frame.
    private val overlap = FloatArray(GTCRN_FFT_SIZE)

    // Sum of squared synthesis windows at every overlap-add position. It is 1
    // in the steady state (a periodic Hann sums to one at a 50% hop), but the
    // first and last hops only see one frame, where dividing by it is what
    // reconstructs the signal instead of fading it out.
    private val envelope = FloatArray(GTCRN_FFT_SIZE)

    private val synthesis = FloatArray(GTCRN_FFT_SIZE)

    private val mix = FloatArray(GTCRN_FFT_BINS * 2)

    private val enhanced = FloatArray(GTCRN_FFT_BINS * 2)

    // The first 257 input samples are needed to build the reflect prefix:
    // padded[0] is x[256], so nothing can be framed before that sample exists.
    private val start = FloatArray(GTCRN_HOP_SIZE + 1)

    private var startFill = 0

    private var started = false

    // The newest 256 input samples plus the previous one, for the reflect
    // suffix at the end (the suffix itself excludes the newest sample).
    private val tail = FloatArray(GTCRN_HOP_SIZE + 1)

    private var tailWrite = 0

    private var frames = 0L

    private var fed = 0L

    private var emitted = 0L

    private var flushed = false

    private var sink: FloatArray? = null

    private var sinkOffset = 0

    private var sinkCount = 0

    /** Frames that have been run through the model. */
    val processedFrames: Long get() = frames

    /**
     * Feeds [length] samples from [input], writing everything that became
     * available to [output] starting at [outputOffset].
     *
     * At most `length + GTCRN_HOP_SIZE - 1` samples are written; the first call
     * after creation (or [reset]) returns fewer, because two hops are needed
     * before the first block is complete. The caller must provide room for
     * `length + GTCRN_HOP_SIZE` samples.
     *
     * @return the number of samples written to [output]
     */
    suspend fun process(
        input: FloatArray,
        inputOffset: Int,
        length: Int,
        output: FloatArray,
        outputOffset: Int,
    ): Int {
        check(!flushed) { "the stream was already flushed; call reset() first" }
        require(inputOffset >= 0 && length >= 0 && inputOffset <= input.size - length) {
            "invalid input range: offset $inputOffset, length $length, size ${input.size}"
        }
        // A call can complete one frame more than it fed (when the previous
        // call stopped just short of a frame boundary), and each frame emits a
        // hop. The extra room is documented on Gtcrn.process.
        val capacity = length + GTCRN_HOP_SIZE
        require(outputOffset in 0..output.size && output.size - outputOffset >= capacity) {
            "output has ${output.size - outputOffset} samples left at $outputOffset, need $capacity"
        }

        begin(output, outputOffset)
        for (i in inputOffset until inputOffset + length) {
            feed(input[i])
        }
        return end()
    }

    /**
     * Finishes the stream: reflect-pads the end, runs the remaining frames and
     * writes every sample that was still held back to [output] at
     * [outputOffset]. The caller must provide room for [GTCRN_HOP_SIZE] * 2
     * samples.
     *
     * Idempotent; calling it again returns 0.
     *
     * @return the number of samples written to [output]
     */
    suspend fun flush(output: FloatArray, outputOffset: Int): Int {
        if (flushed) return 0
        require(
            outputOffset in 0..output.size &&
                output.size - outputOffset >= GTCRN_HOP_SIZE * 2,
        ) {
            "output has ${output.size - outputOffset} samples left at $outputOffset, " +
                "need ${GTCRN_HOP_SIZE * 2}"
        }
        flushed = true
        if (fed == 0L) return 0

        begin(output, outputOffset)
        if (!started) {
            // Shorter than one window plus a sample: the strict reflect rule of
            // torch does not apply there, so mirror repeatedly instead.
            started = true
            val count = startFill
            for (p in 0 until GTCRN_HOP_SIZE) append(reflect(GTCRN_HOP_SIZE - p, start, count))
            for (i in 0 until count) append(start[i])
            for (j in 0 until GTCRN_HOP_SIZE) append(reflect(count - 2 - j, start, count))
        } else {
            for (j in 0 until GTCRN_HOP_SIZE) {
                val index = tailWrite - 2 - j
                append(tail[floorMod(index, tail.size)])
            }
        }
        emit(GTCRN_HOP_SIZE)
        return end()
    }

    /** Clears the stream state (but not the model session or its weights). */
    fun reset() {
        frame.fill(0f)
        frameFill = 0
        overlap.fill(0f)
        envelope.fill(0f)
        synthesis.fill(0f)
        mix.fill(0f)
        enhanced.fill(0f)
        start.fill(0f)
        startFill = 0
        started = false
        tail.fill(0f)
        tailWrite = 0
        frames = 0L
        fed = 0L
        emitted = 0L
        flushed = false
        sink = null
        sinkOffset = 0
        sinkCount = 0
    }

    private suspend fun feed(value: Float) {
        fed++
        tail[tailWrite] = value
        tailWrite = (tailWrite + 1) % tail.size

        if (!started) {
            start[startFill++] = value
            if (startFill == GTCRN_HOP_SIZE + 1) {
                started = true
                // torch's reflect padding: x[256], x[255], ..., x[1], then the
                // signal itself.
                for (i in GTCRN_HOP_SIZE downTo 1) append(start[i])
                for (i in 0..GTCRN_HOP_SIZE) append(start[i])
            }
        } else {
            append(value)
        }
    }

    private suspend fun append(value: Float) {
        frame[frameFill++] = value
        if (frameFill == GTCRN_FFT_SIZE) {
            processFrame()
            frame.copyInto(frame, 0, GTCRN_HOP_SIZE, GTCRN_FFT_SIZE)
            frameFill = GTCRN_FFT_SIZE - GTCRN_HOP_SIZE
        }
    }

    private suspend fun processFrame() {
        fft.analyze(frame, window, mix)
        processor.process(mix, enhanced)
        fft.synthesize(enhanced, window, synthesis)

        for (i in 0 until GTCRN_FFT_SIZE) {
            overlap[i] += synthesis[i]
            envelope[i] += window[i] * window[i]
        }

        val first = frames == 0L
        frames++
        // Frame 0 only covers the reflect padding and the first half window;
        // its first hop is not part of the output.
        if (!first) emit(GTCRN_HOP_SIZE)

        overlap.copyInto(overlap, 0, GTCRN_HOP_SIZE, GTCRN_FFT_SIZE)
        overlap.fill(0f, GTCRN_FFT_SIZE - GTCRN_HOP_SIZE, GTCRN_FFT_SIZE)
        envelope.copyInto(envelope, 0, GTCRN_HOP_SIZE, GTCRN_FFT_SIZE)
        envelope.fill(0f, GTCRN_FFT_SIZE - GTCRN_HOP_SIZE, GTCRN_FFT_SIZE)
    }

    private fun emit(max: Int) {
        val remaining = fed - emitted
        if (remaining <= 0L) return
        val count = minOf(max.toLong(), remaining).toInt()
        val target = sink ?: error("no output sink")
        val destination = sinkOffset + sinkCount
        for (i in 0 until count) {
            val scale = envelope[i]
            target[destination + i] = if (scale > 1e-8f) overlap[i] / scale else overlap[i]
        }
        sinkCount += count
        emitted += count
    }

    private fun begin(output: FloatArray, offset: Int) {
        sink = output
        sinkOffset = offset
        sinkCount = 0
    }

    private fun end(): Int {
        val count = sinkCount
        sink = null
        sinkOffset = 0
        sinkCount = 0
        return count
    }

    private fun reflect(index: Int, values: FloatArray, size: Int): Float {
        if (size <= 1) return if (size == 1) values[0] else 0f
        val period = 2 * (size - 1)
        var i = floorMod(index, period)
        if (i >= size) i = period - i
        return values[i]
    }

    private fun floorMod(value: Int, modulus: Int): Int {
        val remainder = value % modulus
        return if (remainder < 0) remainder + modulus else remainder
    }
}
