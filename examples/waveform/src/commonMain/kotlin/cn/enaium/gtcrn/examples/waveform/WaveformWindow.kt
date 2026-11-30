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

import cn.enaium.imgui.ImGui
import cn.enaium.imgui.ImGuiCond
import cn.enaium.imgui.ImGuiWindowFlags
import cn.enaium.imgui.ImVec2
import cn.enaium.imgui.ImVec4
import cn.enaium.imgui.extensions.implot.ImPlot
import cn.enaium.imgui.extensions.implot.ImPlotAxisFlags
import cn.enaium.imgui.extensions.implot.ImPlotCond
import cn.enaium.imgui.extensions.implot.ImPlotSpec
import kotlin.math.log10
import kotlin.math.round
import kotlin.math.roundToInt

/** Shortest window the slider allows, in milliseconds. */
internal const val MIN_WINDOW_MILLIS = 100

/** Longest window the slider allows, in milliseconds. */
internal const val MAX_WINDOW_MILLIS = 10_000

/** Window the example starts with, in milliseconds. */
internal const val DEFAULT_WINDOW_MILLIS = 1_000

/**
 * The example UI: the raw microphone capture and the denoised output drawn as
 * two ImPlot lines over the same sliding window, with one row of controls above
 * them and everything the pipeline reports folded into a "status" section.
 *
 * Both plots share one amplitude scale; the dBFS readouts in the status line
 * keep the absolute values visible.
 */
class WaveformWindow(
    private val pipeline: DenoisePipeline,
    initialWindowMillis: Int = DEFAULT_WINDOW_MILLIS,
) {

    private val sliderValue = IntArray(1) {
        initialWindowMillis.coerceIn(MIN_WINDOW_MILLIS, MAX_WINDOW_MILLIS)
    }

    private val audioActive = BooleanArray(1) { !pipeline.paused }

    private val playbackEnabled = BooleanArray(1) { pipeline.playbackEnabled }

    private val volume = FloatArray(1) { pipeline.playbackVolume }

    private val noiseEnabled = BooleanArray(1)

    private val noiseTypeIndex = IntArray(1) { pipeline.noiseType.ordinal }

    private val noiseLevelDb = FloatArray(1) { DEFAULT_NOISE_DB }

    private var windowMillis = sliderValue[0]

    /**
     * Min/max envelopes of the capture and the output: one pair per plot
     * column, written by the scopes and drawn as they are.
     */
    private var inputEnvelope = FloatArray(0)

    private var outputEnvelope = FloatArray(0)

    private var scale = MIN_SCALE

    /** Envelope columns the last frame used; adapted to what presentation costs. */
    private var columns = MAX_COLUMNS

    /** One frame of the UI. Call between [ImGui.newFrame] and [ImGui.render]. */
    fun draw() {
        val displaySize = ImGui.getIO().displaySize
        val columns = adaptColumns(displaySize.x.toInt())
        if (inputEnvelope.size != columns * 2) {
            inputEnvelope = FloatArray(columns * 2)
            outputEnvelope = FloatArray(columns * 2)
        }
        val samples = windowSamples(windowMillis)
        val step = maxOf((samples + columns - 1) / columns, 1)
        val inputPeak = pipeline.inputScope.scan(step, columns, inputEnvelope)
        val outputPeak = pipeline.outputScope.scan(step, columns, outputEnvelope)

        // Fast attack, slow release: the axis follows a louder passage at once
        // and shrinks back over roughly a second.
        scale = maxOf(inputPeak * HEADROOM, outputPeak * HEADROOM, scale * RELEASE, MIN_SCALE)

        // The window owns the whole viewport: pinned to the top-left corner,
        // resized to the display and stripped of decorations.
        ImGui.setNextWindowPos(ImVec2(0f, 0f), ImGuiCond.ALWAYS)
        ImGui.setNextWindowSize(displaySize, ImGuiCond.ALWAYS)
        if (ImGui.begin("gtcrn-kmp waveform", null, WINDOW_FLAGS)) {
            controls()

            if (ImGui.collapsingHeader("status")) status(inputPeak, outputPeak)
            ImGui.separator()

            val available = ImGui.getContentRegionAvail()
            val plotHeight = maxOf((available.y - PLOT_GAP) / 2f, MIN_PLOT_HEIGHT)
            plot("input (raw)", inputEnvelope, step, INPUT_COLOR, plotHeight)
            plot("output (denoised)", outputEnvelope, step, OUTPUT_COLOR, plotHeight)
        }
        ImGui.end()
    }

    /** The control row. Every control carries its explanation as a tooltip. */
    private fun controls() {
        newRow()

        placeCheck("audio", audioActive) { pipeline.paused = !audioActive[0] }
        ImGui.setItemTooltip("Start or pause audio capture.")

        placeCheck("playback", playbackEnabled) { pipeline.playbackEnabled = playbackEnabled[0] }
        ImGui.setItemTooltip("Play the denoised signal; off mutes the monitor.")

        placeSlider(SLIDER_WIDTH) {
            ImGui.sliderFloat("##volume", volume, 0f, 1f, "vol %.2f")
            pipeline.playbackVolume = volume[0]
        }
        ImGui.setItemTooltip("Playback level. The plots always show the unscaled signal.")

        placeCheck("noise", noiseEnabled)
        ImGui.setItemTooltip(
            "Mix synthetic noise into the capture, so the denoiser has something to remove " +
                "even in a quiet room.",
        )

        placeCombo(COMBO_WIDTH) {
            if (ImGui.combo("##noiseType", noiseTypeIndex, NOISE_TYPE_LABELS)) {
                pipeline.noiseType = NoiseType.entries[noiseTypeIndex[0]]
            }
        }
        ImGui.setItemTooltip("Noise colour: white, pink (-3 dB/octave) or brown (-6 dB/octave).")

        placeSlider(SLIDER_WIDTH) {
            ImGui.sliderFloat("##noiseLevel", noiseLevelDb, NOISE_OFF_DB, 0f, "%.0f dBFS")
        }
        pipeline.noiseLevelDb = if (noiseEnabled[0]) noiseLevelDb[0] else NOISE_OFF_DB
        ImGui.setItemTooltip("Level of the injected noise, in dBFS relative to full scale.")

        placeSlider(SLIDER_WIDTH) {
            if (ImGui.sliderInt("##window", sliderValue, MIN_WINDOW_MILLIS, MAX_WINDOW_MILLIS, "%d ms")) {
                windowMillis = sliderValue[0]
            }
        }
        ImGui.setItemTooltip("Length of the plotted window.")
    }

    /**
     * How many envelope columns the next frame may use.
     *
     * The plots are min/max pairs and every point costs a handful of vertices,
     * so a phone can afford far fewer of them than a desktop. This follows the
     * measured presentation cost: it halves while frames overshoot a 60 Hz
     * budget and grows again while there is headroom.
     */
    private fun adaptColumns(displayWidth: Int): Int {
        val present = FrameTiming.presentMillis
        columns = when {
            present > FRAME_BUDGET_MILLIS * 2 -> maxOf(columns / 2, MIN_COLUMNS)
            present < FRAME_BUDGET_MILLIS -> minOf(columns + columns / 4, MAX_COLUMNS)
            else -> columns
        }
        return minOf(maxOf(columns, MIN_COLUMNS), maxOf(displayWidth, MIN_COLUMNS))
    }

    /** Devices, format and levels: everything the plots do not show. */
    private fun status(inputPeak: Float, outputPeak: Float) {
        if (pipeline.paused) {
            ImGui.text("audio: paused - click audio to open the microphone")
        }

        val captureError = pipeline.captureError
        if (captureError == null) {
            ImGui.text("capture: ${pipeline.deviceName} via ${pipeline.systemName}")
        } else {
            ImGui.text("no capture yet, retrying: $captureError")
        }

        if (pipeline.playbackEnabled) {
            val playbackError = pipeline.playbackError
            if (playbackError == null) {
                val dropped = pipeline.droppedPlaybackFrames
                ImGui.text(
                    "playback: ${pipeline.playbackDeviceName} via ${pipeline.systemName}" +
                        if (dropped > 0L) " (dropped $dropped frames)" else "",
                )
            } else {
                ImGui.text("no playback yet, retrying: $playbackError")
            }
        } else {
            ImGui.text("playback: off")
        }

        ImGui.text(
            "format: ${pipeline.format}, GTCRN hop: ${pipeline.frameSize} samples " +
                "(${fixed(pipeline.latencyMillis, 0)} ms)",
        )
        ImGui.text("fed ${pipeline.processedSamples} samples, denoised ${pipeline.processedFrames} frames")
        ImGui.text(
            "peak: input ${dbfs(inputPeak)} dBFS, output ${dbfs(outputPeak)} dBFS" +
                " | amplitude axis: +-${fixed(scale.toDouble(), 4)}",
        )

        val budget = pipeline.latencyMillis
        val inference = pipeline.inferenceMillis
        val process = pipeline.processMillis
        val realTimeFactor = if (budget > 0.0) inference / budget else 0.0
        ImGui.text(
            "inference ${fixed(inference, 2)} ms, process ${fixed(process, 2)} ms " +
                "(${fixed(realTimeFactor, 2)}x of the 16 ms budget)",
        )
        ImGui.sameLine()
        ImGui.progressBar(
            minOf(realTimeFactor.toFloat(), 1f),
            ImVec2(220f * ImGui.getFontSize() / 13f, 0f),
            null,
        )
        ImGui.text(
            "latency: ${fixed(pipeline.latencyMillis, 0)} ms algorithmic look-ahead " +
                "(the output trace trails the input by one hop)",
        )
    }

    // =========================================================================
    // Layout
    //
    // The controls go into rows that wrap: every helper measures what it is
    // about to draw and starts a new row when the rest of the current one is
    // too small. Sizes are relative to the font.
    // =========================================================================

    /** Room the controls already placed on the current row take up. */
    private var rowWidth = 0f

    private fun newRow() {
        rowWidth = 0f
    }

    private fun reserve(width: Float) {
        val available = ImGui.getContentRegionAvail().x
        val needed = if (rowWidth > 0f) ITEM_GAP + width else width
        if (rowWidth > 0f && rowWidth + needed > available) {
            rowWidth = width
        } else {
            if (rowWidth > 0f) {
                ImGui.sameLine()
                rowWidth += ITEM_GAP
            }
            rowWidth += width
        }
    }

    private fun placeCheck(label: String, value: BooleanArray, onChange: () -> Unit = {}) {
        reserve(ImGui.getFrameHeight() + LABEL_GAP + ImGui.calcTextSize(label).x)
        if (ImGui.checkbox(label, value)) onChange()
    }

    private fun placeSlider(itemWidth: Float, block: () -> Unit) {
        reserve(itemWidth)
        ImGui.setNextItemWidth(itemWidth)
        block()
    }

    private fun placeCombo(itemWidth: Float, block: () -> Unit) {
        reserve(itemWidth)
        ImGui.setNextItemWidth(itemWidth)
        block()
    }

    /** Draws one envelope. Every pair of points covers [step] samples. */
    private fun plot(title: String, envelope: FloatArray, step: Int, color: ImVec4, height: Float) {
        if (!ImPlot.beginPlot(title, ImVec2(-1f, height))) return
        ImPlot.setupAxes("milliseconds", "amplitude", ImPlotAxisFlags.NONE, ImPlotAxisFlags.NONE)
        ImPlot.setupAxesLimits(
            0.0,
            windowMillis.toDouble(),
            -scale.toDouble(),
            scale.toDouble(),
            ImPlotCond.ALWAYS,
        )
        ImPlot.plotLine(
            "##$title",
            envelope,
            xScale = step / 2.0 * MILLIS_PER_SAMPLE,
            spec = ImPlotSpec(lineColor = color, lineWeight = 1f),
        )
        ImPlot.endPlot()
    }

    private fun dbfs(value: Float): String =
        if (value <= 0f) "-inf" else fixed(20.0 * log10(value.toDouble()), 1)

    private companion object {
        const val WINDOW_FLAGS = ImGuiWindowFlags.NO_TITLE_BAR or
            ImGuiWindowFlags.NO_RESIZE or
            ImGuiWindowFlags.NO_MOVE or
            ImGuiWindowFlags.NO_SCROLLBAR or
            ImGuiWindowFlags.NO_COLLAPSE or
            ImGuiWindowFlags.NO_SAVED_SETTINGS or
            ImGuiWindowFlags.NO_BRING_TO_FRONT_ON_FOCUS or
            ImGuiWindowFlags.NO_NAV_FOCUS

        val PLOT_GAP: Float get() = ImGui.getFontSize() * 0.5f

        val MIN_PLOT_HEIGHT: Float get() = ImGui.getFontSize() * 4f

        const val MAX_COLUMNS = 1024

        const val MIN_COLUMNS = 32

        const val FRAME_BUDGET_MILLIS = 10.0

        val SLIDER_WIDTH: Float get() = ImGui.getFontSize() * 8f

        val COMBO_WIDTH: Float get() = ImGui.getFontSize() * 8f

        val ITEM_GAP: Float get() = ImGui.getFontSize() * 8f / 13f

        val LABEL_GAP: Float get() = ImGui.getFontSize() * 4f / 13f

        const val DEFAULT_NOISE_DB = -40f

        val NOISE_TYPE_LABELS = NoiseType.entries.map { it.label }.toTypedArray()

        const val HEADROOM = 1.15f

        const val RELEASE = 0.97f

        const val MIN_SCALE = 1e-4f

        val INPUT_COLOR = ImVec4(0.95f, 0.45f, 0.35f, 1f)

        val OUTPUT_COLOR = ImVec4(0.35f, 0.85f, 0.5f, 1f)
    }
}

/** Samples a window of [millis] holds at GTCRN's fixed 16 kHz. */
internal fun windowSamples(millis: Int): Int = millis * GTCRN_RATE / 1000

/** One sample expressed in milliseconds, for the time axis. */
private const val MILLIS_PER_SAMPLE = 1000.0 / GTCRN_RATE

/**
 * Formats [value] with [decimals] digits after the point. `String.format` is
 * JVM only, and the example is shared with the native targets.
 */
internal fun fixed(value: Double, decimals: Int): String {
    if (value.isNaN()) return "nan"
    var factor = 1L
    repeat(decimals) { factor *= 10 }
    val scaled = round(value * factor).toLong()
    val magnitude = if (scaled < 0) -scaled else scaled
    val whole = magnitude / factor
    val fraction = (magnitude % factor).toString().padStart(decimals, '0')
    return "${if (scaled < 0) "-" else ""}$whole.$fraction"
}
