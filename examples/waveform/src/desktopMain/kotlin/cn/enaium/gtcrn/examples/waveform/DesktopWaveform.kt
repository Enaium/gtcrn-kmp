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

import kotlinx.coroutines.runBlocking

/**
 * Live GTCRN visualization for the JVM and native targets: the microphone is
 * captured at 16 kHz, every 16 ms hop is denoised by [DenoisePipeline] and both
 * signals are drawn with ImPlot in an SDL window.
 *
 * The browser has its own entry point (`Main.wasm.kt`) because it must drive
 * the loop from `requestAnimationFrame` and cannot use `runBlocking`.
 *
 * [frames] bounds the run, which is what the automated (headless) runs use.
 * Returns `false` when no window could be opened or the model could not be
 * loaded.
 */
fun runWaveformExample(frames: Int = Int.MAX_VALUE): Boolean {
    println("gtcrn-kmp waveform example (frames=$frames)")
    println("model: embedded gtcrn_simple.onnx")

    val pipeline = try {
        runBlocking { DenoisePipeline.open(windowSamples(MAX_WINDOW_MILLIS)) }
    } catch (t: Throwable) {
        println("cannot open the GTCRN model: ${t.message}")
        return false
    }

    val displayed = pipeline.use { denoiser ->
        denoiser.paused = audioStartsPaused
        val window = WaveformWindow(denoiser)
        ImGuiSdlApp.run("gtcrn-kmp waveform", frames) {
            // Pull the capture device on the render thread, then draw what it
            // produced. JVM/native complete the suspend call without yielding.
            runBlocking { denoiser.drain() }
            window.draw()
        }
    }
    println(
        "denoised ${pipeline.processedFrames} model frames " +
            "(${pipeline.processedSamples} input samples, " +
            "last inference ${fixed(pipeline.inferenceMillis, 2)} ms)",
    )
    println(if (displayed) "done" else "aborted")
    return displayed
}
