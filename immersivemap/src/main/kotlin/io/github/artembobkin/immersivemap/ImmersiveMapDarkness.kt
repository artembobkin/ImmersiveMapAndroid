// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

/**
 * The app's handle on how dark it is on the map, as the Swift engine's
 * `ImmersiveMapDarknessController`: one number from 0 for the day to 1 for
 * the night, the evening about 0.4. Given to the map as [ImmersiveMap]'s
 * `darkness` or [ImmersiveMapView.darkness], and set at any time:
 *
 *     val darkness = remember { ImmersiveMapDarknessController() }
 *     ImmersiveMap(ImmersiveMapStyleFile.day, darkness = darkness)
 *
 *     darkness.setDarkness(0.4)      // the evening
 *     darkness.useStyleDarkness()    // back to the style file's
 *
 * The 3D models of the map's buildings follow it: their walls darken evenly,
 * and their windows and signs light up and go out at the thresholds of the
 * style's table ([ImmersiveMapSettings.modelLighting]). The extruded
 * buildings, the ground, the roads and the app's own 3D models take the
 * style's colours and do not, so an app that brings the night changes its
 * style file as well.
 *
 * Until the app sets a darkness, the style's holds. The app's own holds
 * over the style's, through a change of the style too, until
 * [useStyleDarkness]. It can be set on every frame: it is a uniform of the
 * next frame, which the map draws by itself, and nothing is loaded or
 * prepared again. To take a still at the same hour, hand the number to its
 * settings ([ImmersiveMapSettings.modelLighting]). A tour's video is
 * recorded at the darkness the map has when the export starts.
 *
 * The darkness can be read and set from any thread.
 */
class ImmersiveMapDarknessController {
    private val lock = Any()
    private var appValue: Double? = null
    private var styleValue: Double? = null
    private var listener: Listener? = null

    /**
     * The darkness the map draws by: the app's, or the style's while the
     * app has set none. Null while the app has set none and no map on the
     * screen has the controller and its style file read.
     */
    val darkness: Double?
        get() = synchronized(lock) { appValue ?: styleValue }

    /** Whether the darkness is the app's ([setDarkness]) and not the style's. */
    val isSetByApp: Boolean
        get() = synchronized(lock) { appValue != null }

    /**
     * Sets the darkness over the style's. A value outside 0 to 1 is held
     * to it. One that is not a finite number is refused, and the darkness
     * stays as it was.
     */
    fun setDarkness(darkness: Double) {
        if (darkness.isFinite()) setAppValue(darkness.coerceIn(0.0, 1.0))
    }

    /** Gives the darkness back to the style file. */
    fun useStyleDarkness() = setAppValue(null)

    // The map view's side

    /** The map that draws by the darkness: told of every change, on the thread that made it. */
    internal fun interface Listener {
        fun darknessChanged()
    }

    /** The darkness the app set, null while the style's holds. */
    internal val appDarkness: Double?
        get() = synchronized(lock) { appValue }

    /** The style's darkness as the map of [listener] has it. */
    internal fun setStyleDarkness(darkness: Double, listener: Listener) = synchronized(lock) {
        if (this.listener === listener) styleValue = darkness
    }

    internal fun attach(listener: Listener) = synchronized(lock) { this.listener = listener }

    /** A map that is torn down does not take the binding of the one that came after it. */
    internal fun detach(listener: Listener) = synchronized(lock) {
        if (this.listener === listener) {
            this.listener = null
            styleValue = null
        }
    }

    /** Takes the value, and tells the map when it is another. */
    private fun setAppValue(darkness: Double?) {
        val listener = synchronized(lock) {
            if (appValue == darkness) return
            appValue = darkness
            listener
        }
        listener?.darknessChanged()
    }
}
