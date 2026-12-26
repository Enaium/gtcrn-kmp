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
import kotlin.math.sin
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlinx.coroutines.runBlocking

/**
 * Platform smoke test: loads the embedded model through onnxruntime-kmp on
 * every target the library is compiled for (including the iOS simulators and
 * devices) and runs a real inference.
 */
class GtcrnModelTest {

    @Test
    fun embeddedModelRunsOnThisTarget() = runBlocking {
        val input = FloatArray(1_024) { i ->
            (0.2 * sin(2.0 * PI * 440.0 * i / GTCRN_SAMPLE_RATE)).toFloat()
        }

        createGtcrn().use { gtcrn ->
            assertEquals(GTCRN_SAMPLE_RATE, gtcrn.sampleRate)
            assertEquals(GTCRN_HOP_SIZE, gtcrn.hopSize)

            val output = gtcrn.enhance(input)
            assertEquals(input.size, output.size)
            assertTrue(output.all { it.isFinite() }, "the model produced a non-finite sample")
            assertTrue(gtcrn.processedFrames > 0, "the model did not run")
        }
    }
}
