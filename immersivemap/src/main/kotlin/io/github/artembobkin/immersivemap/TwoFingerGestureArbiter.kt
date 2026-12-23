// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.round

/**
 * Gives two fingers on the map one meaning at a time, as the Swift
 * engine's `TwoFingerGestureArbiter` and the web's do: a pinch zooms the
 * map, a turn rotates it, and two fingers side by side dragged up or down
 * tilt it, and none of the three does what another does. The touch starts
 * undecided, and while it is undecided nothing moves the camera.
 *
 * A pinch and a turn are told apart by how far a finger went along the
 * line through the two (half the change of their spread) against how far
 * it went around their middle (its arc), both in points:
 *
 * - a turn: the arc reached [DECISION_DISTANCE] and is no shorter than the
 *   way along the line. A hand that turns also drifts in and out, so the
 *   even case is a turn;
 * - a pinch: the way along the line reached [DECISION_DISTANCE] and is
 *   [PINCH_LEAD] times the arc or more;
 * - in between the touch waits, and at [FORCED_DECISION_DISTANCE] the
 *   longer of the two has it.
 *
 * Fingers side by side may also tilt, and are a pinch or a turn only while
 * their middle stays behind (a pinch: the spread changed by no less than
 * the middle moved, a turn: the middle moved less than twice the arc). A
 * middle that moved [TILT_ACTIVATION_DISTANCE] and at least twice the arc
 * is a drag, a tilt if mostly vertical, and one that is no tilt leaves the
 * touch to become a pinch or a turn. Fingers stacked closer to vertically
 * than horizontally never tilt.
 *
 * A tilt stays a tilt until the fingers lift. A pinch and a turn are a
 * first reading of small movements, so each gives way to the other when the
 * fingers go on to show it was wrong: when all the way they went the other
 * way since they came down is [CORRECTION_LEAD] times the way they went
 * this one, and [CORRECTION_DISTANCE] at least.
 */
internal class TwoFingerGestureArbiter(
    private val startFirstX: Double,
    private val startFirstY: Double,
    private val startSecondX: Double,
    private val startSecondY: Double,
) {
    enum class Mode { UNDECIDED, ZOOM, ROTATE, TILT }

    var mode: Mode = Mode.UNDECIDED
        private set

    /** Whether the touch may still turn out a tilt. */
    private var mayTilt = abs(startSecondY - startFirstY) <= abs(startSecondX - startFirstX)

    private val startSpread = hypot(startSecondX - startFirstX, startSecondY - startFirstY)
    private val startAngle = atan2(startSecondY - startFirstY, startSecondX - startFirstX)

    /** The line between the fingers at the last event. */
    private var lastSpread = startSpread
    private var lastAngle = startAngle

    /** All the way a finger went along the line and around the middle since the touch began, back and forth counted. */
    private var radialPath = 0.0
    private var arcPath = 0.0

    /** Two fingers are down again after one lifted: where they are now is no way they went. */
    fun rejoin(firstX: Double, firstY: Double, secondX: Double, secondY: Double) {
        lastSpread = hypot(secondX - firstX, secondY - firstY)
        lastAngle = atan2(secondY - firstY, secondX - firstX)
    }

    /** The fingers are here now, in points. Which finger is which does not matter. */
    fun observe(firstX: Double, firstY: Double, secondX: Double, secondY: Double) {
        if (mode == Mode.TILT) return
        val spread = hypot(secondX - firstX, secondY - firstY)
        val angle = atan2(secondY - firstY, secondX - firstX)
        radialPath += abs(spread - lastSpread) / 2
        arcPath += lineTurn(lastAngle, angle) * (spread + lastSpread) / 4
        lastSpread = spread
        lastAngle = angle
        when (mode) {
            Mode.UNDECIDED -> decide(
                spread,
                angle,
                translationX = (firstX + secondX - startFirstX - startSecondX) / 2,
                translationY = (firstY + secondY - startFirstY - startSecondY) / 2,
            )
            Mode.ZOOM -> if (arcPath >= CORRECTION_DISTANCE && arcPath >= CORRECTION_LEAD * radialPath) mode = Mode.ROTATE
            Mode.ROTATE -> if (radialPath >= CORRECTION_DISTANCE && radialPath >= CORRECTION_LEAD * arcPath) mode = Mode.ZOOM
            Mode.TILT -> Unit
        }
    }

    private fun decide(spread: Double, angle: Double, translationX: Double, translationY: Double) {
        val spreadChange = abs(spread - startSpread)
        val radial = spreadChange / 2
        val arc = lineTurn(startAngle, angle) * startSpread / 2
        val travel = abs(translationX) + abs(translationY)
        val isPinch: Boolean
        val isTurn: Boolean
        if (max(radial, arc) >= FORCED_DECISION_DISTANCE) {
            isPinch = radial > arc
            isTurn = !isPinch
        } else {
            isPinch = radial >= DECISION_DISTANCE && radial >= PINCH_LEAD * arc
            isTurn = arc >= DECISION_DISTANCE && arc >= radial
        }
        if (isPinch && (!mayTilt || spreadChange >= travel)) {
            mode = Mode.ZOOM
        } else if (isTurn && (!mayTilt || travel < 2 * arc)) {
            mode = Mode.ROTATE
        } else if (mayTilt && travel >= 2 * arc && travel >= TILT_ACTIVATION_DISTANCE) {
            if (abs(translationY) > abs(translationX)) {
                mode = Mode.TILT
            } else {
                // No tilt is not yet a pinch or a turn: the fingers say which.
                mayTilt = false
                decide(spread, angle, translationX, translationY)
            }
        }
    }

    companion object {
        /** How far, in points, a finger must go along the line or around the middle to make a pinch or a turn. */
        const val DECISION_DISTANCE = 8.0

        /** How many times the arc the way along the line must be to make a pinch. */
        const val PINCH_LEAD = 1.5

        /** The distance, in points, at which a touch that is neither clearly is the one it is more. */
        const val FORCED_DECISION_DISTANCE = 24.0

        /** How many times this meaning's way the other's must be to take the touch over. */
        const val CORRECTION_LEAD = 2.0

        /** How far, in points, the fingers must have gone the other way to take the touch over. */
        const val CORRECTION_DISTANCE = 24.0

        /** How far, in points, the fingers' middle must move to make a drag. */
        const val TILT_ACTIVATION_DISTANCE = 8.0

        /** How far a line turned between two angles, radians, from 0 to a quarter turn: a line has no direction. */
        private fun lineTurn(from: Double, to: Double): Double {
            val turn = to - from
            return abs(turn - PI * round(turn / PI)).takeIf { it.isFinite() } ?: 0.0
        }
    }
}
