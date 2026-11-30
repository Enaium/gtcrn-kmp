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

/**
 * A sliding window of mono samples, written by the capture drain and read by
 * the render loop.
 *
 * Both run on the same thread - the render loop pulls from the device - so the
 * window needs no synchronization.
 */
class WaveformScope(val capacity: Int) {

    private val samples = FloatArray(capacity)

    private var writeIndex = 0

    private var size = 0

    /** Appends [count] samples, overwriting the oldest ones once full. */
    fun append(values: FloatArray, count: Int = values.size) {
        for (i in 0 until count) {
            samples[writeIndex] = values[i]
            if (++writeIndex == capacity) writeIndex = 0
        }
        size = minOf(size + count, capacity)
    }

    /**
     * Fills [destination] with one min/max pair per column over the newest
     * `step * columns` samples, oldest first, and returns their peak magnitude.
     *
     * The scope is read in place: nothing is copied out and walked a second time
     * on the render thread, which is what a ten second window would otherwise
     * cost every frame. Columns that reach further back than captured audio
     * (before the ring has filled) hold silence, so the plot always draws a full
     * sweep.
     *
     * Each pair is written in sample order, so the line follows the signal
     * instead of jumping between the extremes of a column.
     */
    fun scan(step: Int, columns: Int, destination: FloatArray): Float {
        require(step > 0) { "step must be positive: $step" }
        require(destination.size >= columns * 2) {
            "destination holds ${destination.size} floats, $columns columns need ${columns * 2}"
        }

        val wanted = step * columns
        val count = minOf(size, wanted)
        val pad = wanted - count // positions `0 until pad` hold silence

        var index = writeIndex - count
        if (index < 0) index += capacity

        var peak = 0f
        var written = 0
        for (column in 0 until columns) {
            val from = column * step
            val to = minOf(from + step, wanted)
            var lowest = Float.MAX_VALUE
            var highest = -Float.MAX_VALUE
            var lowestAt = Int.MAX_VALUE
            var highestAt = Int.MAX_VALUE
            for (position in from until to) {
                val value = if (position < pad) {
                    0f
                } else {
                    val sample = samples[index]
                    if (++index == capacity) index = 0
                    val magnitude = if (sample < 0f) -sample else sample
                    if (magnitude > peak) peak = magnitude
                    sample
                }
                if (value < lowest) {
                    lowest = value
                    lowestAt = position
                }
                if (value > highest) {
                    highest = value
                    highestAt = position
                }
            }
            destination[written++] = if (lowestAt <= highestAt) lowest else highest
            destination[written++] = if (lowestAt <= highestAt) highest else lowest
        }
        return peak
    }
}
