// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import android.os.PowerManager
import kotlin.math.ceil

/**
 * The ceiling a hot device puts on the map's frames, whatever asks for them
 * (the Swift `RenderLoopPacing.PowerConstraintState`). Battery saver has no
 * part here: the system itself lowers the screen's rate for it.
 */
internal object HeatFrameCap {
    /** The most frames a second at a thermal status of [PowerManager], null while the device is cool enough to draw at the screen's rate. */
    fun maximumFramesPerSecond(thermalStatus: Int): Int? = when {
        thermalStatus >= PowerManager.THERMAL_STATUS_CRITICAL -> 30
        thermalStatus >= PowerManager.THERMAL_STATUS_SEVERE -> 60
        else -> null
    }

    /**
     * How long to wait at [nowNanos] before asking for the vsync of the next frame, in milliseconds,
     * 0 for no wait. The frames are asked for the same whole number of refreshes apart, the fewest
     * that keep under the ceiling, for an even motion: 45 a second under 60 on a 90 Hz screen.
     */
    fun delayMillis(maximumFramesPerSecond: Int?, refreshRate: Float, lastFrameNanos: Long, nowNanos: Long): Long {
        if (maximumFramesPerSecond == null) return 0L
        // A 60 Hz screen may say 60.0001.
        val refreshes = ceil(refreshRate / maximumFramesPerSecond - RATE_TOLERANCE).toInt()
        if (refreshes <= 1) return 0L
        // Asked for in the middle of the refresh before, for the timer's jitter to move it to no other.
        val due = lastFrameNanos + ((refreshes - 0.5) * NANOS_PER_SECOND / refreshRate).toLong()
        return ((due - nowNanos) / NANOS_PER_MILLI).coerceAtLeast(0L)
    }

    private const val RATE_TOLERANCE = 0.05f
    private const val NANOS_PER_SECOND = 1.0e9
    private const val NANOS_PER_MILLI = 1_000_000L
}
