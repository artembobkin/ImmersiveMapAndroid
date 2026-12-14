// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import android.graphics.PointF
import android.os.Handler
import android.os.Looper
import kotlin.time.Duration
import kotlin.time.Duration.Companion.seconds

/** Where the camera stands: the place it looks at in degrees, its zoom, and its bearing and pitch in radians. */
data class ImmersiveMapCameraPosition(
    val latitudeDegrees: Double,
    val longitudeDegrees: Double,
    val zoom: Double,
    val bearing: Float = 0f,
    val pitch: Float = 0f,
)

/** The line a flight of the camera takes over the Earth. */
enum class ImmersiveMapCameraFlightRouteStyle {
    /** The great circle on the globe and where the flight starts or lands on it, the plane's straight line otherwise. */
    AUTOMATIC,
    MERCATOR_SHORTEST_PATH,
    GREAT_CIRCLE,
}

/** How a flight's zoom goes from the start's to the target's. */
enum class ImmersiveMapCameraFlightAltitudeStyle {
    DIRECT,

    /** Up first, the farther the target the higher, most of the way from above, then down to the target. */
    OVERVIEW_FIRST,
}

/** How the camera flies ([ImmersiveMapCameraController.fly]). */
data class ImmersiveMapCameraFlightOptions(
    val duration: Duration = 1.35.seconds,
    val routeStyle: ImmersiveMapCameraFlightRouteStyle = ImmersiveMapCameraFlightRouteStyle.AUTOMATIC,
    val altitudeStyle: ImmersiveMapCameraFlightAltitudeStyle = ImmersiveMapCameraFlightAltitudeStyle.DIRECT,
) {
    companion object {
        val default = ImmersiveMapCameraFlightOptions()
    }
}

/**
 * The camera of a map, moved from the app's code (the Swift engine's
 * `ImmersiveMapCameraController`): an app keeps one and gives it to the map
 * ([ImmersiveMap]'s `camera`, [ImmersiveMapView.cameraController]). A
 * command given before the map is on screen is kept and applied when it
 * is. The callbacks come on the main thread.
 *
 *     val camera = remember { ImmersiveMapCameraController() }
 *     ImmersiveMap(settings, camera = camera)
 *     camera.fly(ImmersiveMapCameraPosition(48.8584, 2.2945, zoom = 16.0))
 */
class ImmersiveMapCameraController {
    /** Called when a finger comes down on the map: the user takes the camera, and a flight ends where it is. */
    var onUserInteractionBegan: (() -> Unit)? = null

    /** Called after a frame in which the camera stood elsewhere than in the frame before. */
    var onCameraPositionChanged: ((ImmersiveMapCameraPosition) -> Unit)? = null

    private val main = Handler(Looper.getMainLooper())
    @Volatile
    private var view: ImmersiveMapView? = null
    private val pending = ArrayList<(ImmersiveMapView) -> Unit>()

    @Volatile
    private var position: ImmersiveMapCameraPosition? = null

    /** Puts the camera at a position at once. */
    fun jump(position: ImmersiveMapCameraPosition) {
        this.position = position
        command { it.jump(position) }
    }

    /**
     * Flies the camera to a position. [completion] is called once, on the
     * main thread: with true when the flight landed, with false when
     * another camera command, [cancelFlight] or the user's finger ended it.
     */
    fun fly(position: ImmersiveMapCameraPosition, options: ImmersiveMapCameraFlightOptions = ImmersiveMapCameraFlightOptions.default, completion: ((landed: Boolean) -> Unit)? = null) =
        command { it.fly(position, options, completion) }

    /** Ends the flight where the camera is. */
    fun cancelFlight() = command { it.cancelFlight() }

    /** Where the camera stood in the last frame, or was last put: null before either. */
    fun currentCameraPosition(): ImmersiveMapCameraPosition? = position

    /**
     * The coordinate under a point of the map's view, pixels from its top
     * left: a tap's place, or the view's centre where a reticle stands.
     * Null where the point is not on the map, with no map, and before the
     * map's first frame. The answer is by the frame last drawn: a jump
     * shows in it after the next one.
     */
    fun coordinateAt(x: Float, y: Float): GeoCoordinate? = view?.coordinateAt(x, y)

    /** The point of the map's view a coordinate is drawn at, the other way round, with the same limits. */
    fun pointFor(coordinate: GeoCoordinate): PointF? = view?.pointFor(coordinate)

    /** Gives a command to the map on the main thread, or keeps it for the map to come. */
    private fun command(command: (ImmersiveMapView) -> Unit) {
        if (Looper.myLooper() != main.looper) {
            main.post { command(command) }
            return
        }
        view?.let(command) ?: pending.add(command)
    }

    /** The map the controller moves from now on: it takes the commands kept for it. Main thread. */
    internal fun attach(view: ImmersiveMapView) {
        this.view = view
        pending.forEach { it(view) }
        pending.clear()
    }

    internal fun detach(view: ImmersiveMapView) {
        if (this.view === view) this.view = null
    }

    /** A frame drew the camera at another position. Main thread. */
    internal fun moved(position: ImmersiveMapCameraPosition) {
        this.position = position
        onCameraPositionChanged?.invoke(position)
    }
}
