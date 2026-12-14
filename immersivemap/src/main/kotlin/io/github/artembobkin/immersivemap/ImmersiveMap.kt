// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.text.BasicText
import androidx.compose.runtime.Composable
import androidx.compose.runtime.Stable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalUriHandler
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView

/**
 * What an app holds to command a map it shows with [ImmersiveMap]. A command
 * given before the map is on screen is kept and applied when it is.
 */
@Stable
class ImmersiveMapState internal constructor() {
    private var view: ImmersiveMapView? = null
    private var pendingCamera: DoubleArray? = null
    private var pendingLabelsEnabled: Boolean? = null
    private var pendingLabelLanguage: String? = null

    /** Whether a label command is kept: null is itself a command, leaving the labels to the file. */
    private var hasPendingLabelsEnabled = false
    private var hasPendingLabelLanguage = false

    /** Puts the camera at a latitude and longitude in degrees, the bearing and the pitch in radians. */
    fun setCameraPosition(latitude: Double, longitude: Double, zoom: Double, bearing: Double = 0.0, pitch: Double = 0.0) {
        val current = view
        if (current == null) {
            pendingCamera = doubleArrayOf(latitude, longitude, zoom, bearing, pitch)
        } else {
            current.setCameraPosition(latitude, longitude, zoom, bearing, pitch)
        }
    }

    /**
     * Shows the labels, or hides them, over what the style file says: null
     * leaves it to the file. The map stays on screen while its tiles are
     * made again.
     */
    fun setLabelsEnabled(enabled: Boolean?) {
        val current = view
        if (current == null) {
            pendingLabelsEnabled = enabled
            hasPendingLabelsEnabled = true
        } else {
            current.setLabelsEnabled(enabled)
        }
    }

    /**
     * Writes the names in a language by its code (`"en"`, `"ru"`), over
     * what the style file says: null leaves it to the file, which names a
     * language or takes the device's.
     */
    fun setLabelLanguage(code: String?) {
        val current = view
        if (current == null) {
            pendingLabelLanguage = code
            hasPendingLabelLanguage = true
        } else {
            current.setLabelLanguage(code)
        }
    }

    /** Tilts the camera by an angle in radians. */
    fun tiltBy(radians: Double) {
        view?.tiltBy(radians)
    }

    internal fun attach(view: ImmersiveMapView) {
        this.view = view
        pendingCamera?.let { view.setCameraPosition(it[0], it[1], it[2], it[3], it[4]) }
        pendingCamera = null
        if (hasPendingLabelsEnabled) view.setLabelsEnabled(pendingLabelsEnabled)
        hasPendingLabelsEnabled = false
        pendingLabelsEnabled = null
        if (hasPendingLabelLanguage) view.setLabelLanguage(pendingLabelLanguage)
        hasPendingLabelLanguage = false
        pendingLabelLanguage = null
    }

    internal fun detach() {
        view = null
    }
}

@Composable
fun rememberImmersiveMapState(): ImmersiveMapState = remember { ImmersiveMapState() }

/**
 * Where a tap on the credits leads: the licence of the map's tiles,
 * OpenStreetMap data under the ODbL (the web's `ImmersiveMapTilesService.attribution`).
 */
private const val ATTRIBUTION_URL = "https://www.openstreetmap.org/copyright"

/** The credits' separator on the line, as the web's badge. */
private const val CREDIT_SEPARATOR = " · "

/**
 * The map, drawn by [settings], with its data's credits in the bottom
 * right corner, which open the tiles' licence when tapped. Every setting of
 * the map is a style file's, with what the app's code sets over it by the
 * modifiers of [ImmersiveMapSettings]. [ImmersiveMapStyleFile.day] and
 * [ImmersiveMapStyleFile.night] are the two files the library ships.
 * Other settings given later are taken with the map kept on screen.
 * Settings that cannot be read show why in the map's place.
 *
 * The engine says which credits show at the zoom: the tiles' OpenStreetMap
 * credit always, the overview's biomes below the zoom the file names.
 * [onFrame] is called after every frame with the number of tiles it drew:
 * frames are drawn on demand, so it is quiet while nothing moves.
 *
 * [pins] are the pins the map shows, changed through their controller, and
 * [onPinTap] is called for a tap on one. [camera] moves the camera from
 * the app's code, flights among its moves, and hears where it stands.
 * [selection] is what the map has selected: a tap on a pin selects it.
 */
@Composable
fun ImmersiveMap(
    settings: ImmersiveMapSettings,
    modifier: Modifier = Modifier,
    state: ImmersiveMapState = rememberImmersiveMapState(),
    pins: ImmersiveMapPinsController? = null,
    onPinTap: ((ImmersiveMapPinTapEvent) -> Unit)? = null,
    camera: ImmersiveMapCameraController? = null,
    selection: ImmersiveMapSelectionController? = null,
    onFrame: ((tiles: Int) -> Unit)? = null,
) {
    val uriHandler = LocalUriHandler.current
    var credits by remember { mutableStateOf(emptyList<String>()) }
    Box(modifier) {
        AndroidView(
            modifier = Modifier.fillMaxSize(),
            factory = { context ->
                ImmersiveMapView(context).also { view ->
                    view.settings = settings
                    view.onCredits = { credits = it }
                    state.attach(view)
                }
            },
            update = { view ->
                view.onFrame = onFrame
                view.onPinTap = onPinTap
                view.pins = pins
                view.cameraController = camera
                view.selection = selection
                view.settings = settings
            },
            onRelease = { view ->
                state.detach()
                view.cameraController = null
                view.selection = null
            },
        )
        if (credits.isNotEmpty()) BasicText(
            credits.joinToString(CREDIT_SEPARATOR),
            Modifier
                .align(Alignment.BottomEnd)
                .windowInsetsPadding(WindowInsets.safeDrawing)
                .background(Color(0xB3FFFFFF))
                .clickable { uriHandler.openUri(ATTRIBUTION_URL) }
                .padding(horizontal = 6.dp, vertical = 2.dp),
            style = TextStyle(color = Color(0xFF333333), fontSize = 11.sp),
        )
    }
}

/** The map drawn by a style file with nothing set over it: [ImmersiveMap] with the file's [ImmersiveMapSettings]. */
@Composable
fun ImmersiveMap(
    styleFile: ImmersiveMapStyleFile,
    modifier: Modifier = Modifier,
    state: ImmersiveMapState = rememberImmersiveMapState(),
    pins: ImmersiveMapPinsController? = null,
    onPinTap: ((ImmersiveMapPinTapEvent) -> Unit)? = null,
    camera: ImmersiveMapCameraController? = null,
    selection: ImmersiveMapSelectionController? = null,
    onFrame: ((tiles: Int) -> Unit)? = null,
) = ImmersiveMap(remember(styleFile) { ImmersiveMapSettings(styleFile) }, modifier, state, pins, onPinTap, camera, selection, onFrame)
