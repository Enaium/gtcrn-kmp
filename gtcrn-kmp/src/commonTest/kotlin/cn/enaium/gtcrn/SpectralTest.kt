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

import kotlinx.coroutines.runBlocking
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class SpectralTest {

    @Test
    fun fftRoundTrips() {
        val fft = RealFft(512)
        val window = FloatArray(512) { 1f }
        val random = Random(7)
        val input = FloatArray(512) { random.nextFloat() * 2f - 1f }

        val spectrum = FloatArray(GTCRN_FFT_BINS * 2)
        val output = FloatArray(512)
        fft.analyze(input, window, spectrum)
        fft.synthesize(spectrum, window, output)

        var maxError = 0f
        for (i in input.indices) maxError = maxOf(maxError, abs(output[i] - input[i]))
        assertTrue(maxError < 1e-4f, "FFT round trip error: $maxError")
    }

    @Test
    fun squareRootHannSatisfiesCola() {
        val window = sqrtHannWindow(GTCRN_FFT_SIZE)
        // The squared window (a periodic Hann) sums to one with a 50% hop, so
        // the overlap-add needs no normalization.
        for (n in GTCRN_HOP_SIZE until GTCRN_HOP_SIZE + GTCRN_HOP_SIZE) {
            val sum = window[n] * window[n] + window[n - GTCRN_HOP_SIZE] * window[n - GTCRN_HOP_SIZE]
            assertTrue(abs(sum - 1f) < 1e-5f, "window envelope at $n is $sum")
        }
    }

    @Test
    fun identityStftReconstructsAnyChunking() = runBlocking {
        val input = FloatArray(4_000) { i ->
            (0.4 * sin(2.0 * PI * 440.0 * i / GTCRN_SAMPLE_RATE) +
                0.2 * sin(2.0 * PI * 1900.0 * i / GTCRN_SAMPLE_RATE)).toFloat()
        }

        for (chunk in listOf(1, 7, 123, 256, 511, 4_000)) {
            val output = reconstructIdentity(input, chunk)
            assertEquals(input.size, output.size, "chunk $chunk")
            var maxError = 0f
            for (i in input.indices) maxError = maxOf(maxError, abs(output[i] - input[i]))
            assertTrue(maxError < 1e-4f, "identity STFT error with chunk $chunk: $maxError")
        }
    }

    private suspend fun reconstructIdentity(input: FloatArray, chunk: Int): FloatArray {
        val stft = StreamingStft { mix, enhanced -> mix.copyInto(enhanced) }
        val output = FloatArray(input.size + GTCRN_HOP_SIZE * 2)
        var written = 0
        var offset = 0
        while (offset < input.size) {
            val length = minOf(chunk, input.size - offset)
            written += stft.process(input, offset, length, output, written)
            offset += length
        }
        written += stft.flush(output, written)
        return output.copyOf(written)
    }
}
