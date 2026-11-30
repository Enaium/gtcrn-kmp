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

import kotlin.coroutines.resume
import kotlinx.browser.window
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine

/**
 * Browser entry point: the page initializes SDL, Dear ImGui and the
 * `audio-io-kmp` Web Audio glue before this module runs, then every animation
 * frame polls the audio backend, runs GTCRN and paints the UI.
 *
 * The loop is a coroutine because onnxruntime-web suspends for real; it cannot
 * use `runBlocking`. Audio starts paused because an `AudioContext` may only
 * start after a user gesture - the first click on the UI's "audio" checkbox
 * opens the microphone.
 */
fun main() {
    println("gtcrn-kmp waveform example (wasm)")
    CoroutineScope(Dispatchers.Default).launch {
        val pipeline = try {
            DenoisePipeline.open(windowSamples(MAX_WINDOW_MILLIS))
        } catch (t: Throwable) {
            println("cannot open the GTCRN model: ${t.message}")
            return@launch
        }
        try {
            pipeline.paused = audioStartsPaused
            val ui = WaveformWindow(pipeline)
            val session = ImGuiSdlApp.start("gtcrn-kmp waveform") {
                ui.draw()
            } ?: run {
                println("aborted")
                return@launch
            }
            try {
                // The drain has to happen before the frame is drawn, and both
                // steps are asynchronous once more audio is available.
                while (true) {
                    pipeline.drain()
                    if (!session.step()) break
                    awaitAnimationFrame()
                }
            } finally {
                session.close()
            }
        } finally {
            pipeline.close()
        }
        println("done")
    }
}

/** Suspends until the browser calls the next animation frame. */
private suspend fun awaitAnimationFrame() = suspendCancellableCoroutine { continuation ->
    window.requestAnimationFrame {
        continuation.resume(Unit)
    }
}
