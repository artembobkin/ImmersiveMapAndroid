// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import android.content.Context
import androidx.annotation.ColorInt
import io.github.artembobkin.immersivemap.engine.SettingChange
import io.github.artembobkin.immersivemap.engine.styleFileWith
import org.json.JSONObject

/** A place on the Earth, degrees. */
data class GeoCoordinate(val latitude: Double, val longitude: Double)

/**
 * The part of the Earth the camera stays over
 * ([ImmersiveMapSettings.cameraBounds]): the corners, the zooms the camera
 * is pulled into it between and the curve of that pull, and what its edge
 * does to a drag that passes it.
 */
data class ImmersiveMapCameraBounds(
    val southWest: GeoCoordinate,
    val northEast: GeoCoordinate,
    val pullZoomRange: ClosedFloatingPointRange<Double>,
    val pullCurve: PullCurve,
    val edgeBehavior: EdgeBehavior,
) {
    /** The pull by the zoom, a cubic Bézier curve's two control points. */
    data class PullCurve(val x1: Double, val y1: Double, val x2: Double, val y2: Double)

    sealed interface EdgeBehavior {
        /** The camera stops at the edge. */
        data object Hard : EdgeBehavior

        /** The camera passes the edge by up to [maximumStretch] points and is pulled back. */
        data class Elastic(val maximumStretch: Double, val pullHalfLife: Double, val pullProgression: Double) : EdgeBehavior
    }
}

/** The side of a pin's picture as the map keeps it, pixels ([ImmersiveMapSettings.pinSettings]). */
enum class ImmersiveMapPinSize(internal val pixels: Int) {
    PX64(64),
    PX128(128),
    PX256(256),
    PX512(512),
    PX1024(1024),
}

/** What a label shows when the feature has no name in the map's language. */
enum class ImmersiveMapLabelFallbackPolicy(internal val key: String) {
    /** The English name, then the local name, romanized where the map's language is written in Latin letters. */
    INTERNATIONAL("international"),

    /** The local name as the place spells it, then the English name. */
    LOCAL_FIRST("localFirst"),
}

/**
 * The map's settings: a style file and what an app's code sets over it, as
 * the Swift engine's `ImmersiveMapSettings` and its modifiers. Settings are
 * always made of a file, the one source of the map's look: every value is
 * the file's until a modifier names another, and each modifier gives new
 * settings and leaves these as they were:
 *
 *     ImmersiveMap(ImmersiveMapSettings(ImmersiveMapStyleFile.day).msaa().zoomRange(maximum = 18.0))
 *
 * A modifier's argument left null stays as the file states it. What the
 * file may not hold (a zoom out of its range) shows in the map's place, as
 * a file that cannot be read does.
 */
class ImmersiveMapSettings private constructor(
    /** The style file under the modifiers. */
    val styleFile: ImmersiveMapStyleFile,
    /** What the modifiers set: a setting's path in the file (`camera.maximumZoom`) and its value as JSON. */
    private val changes: Map<String, String>,
) {
    /** The settings of a style file, with nothing set over it. */
    constructor(styleFile: ImmersiveMapStyleFile) : this(styleFile, emptyMap())

    /**
     * The bytes of the style file the map is drawn by: the file's own with
     * no modifier, and otherwise the file the engine writes with the
     * modifiers in it. Throws as [ImmersiveMapStyleFile.read] does, and the
     * engine's exception for a value the file may not hold.
     */
    internal fun read(context: Context): ByteArray {
        val bytes = styleFile.read(context)
        return if (changes.isEmpty()) bytes else styleFileWith(bytes, changes.map { SettingChange(it.key, it.value) })
    }

    /** These settings with each named setting at its value, a null value's setting left as it is. */
    private fun changed(vararg settings: Pair<String, String?>): ImmersiveMapSettings {
        val set = settings.filter { it.second != null }
        if (set.isEmpty()) return this
        val all = LinkedHashMap(changes)
        // The last modifier of a setting stands: it is the last to be written into the file.
        for ((path, value) in set) {
            all.remove(path)
            all[path] = value
        }
        return ImmersiveMapSettings(styleFile, all)
    }

    // The camera.

    /** The zooms the camera may take. */
    fun zoomRange(minimum: Double? = null, maximum: Double? = null) =
        changed("camera.minimumZoom" to minimum?.json(), "camera.maximumZoom" to maximum?.json())

    /** The pitches the camera may take, radians. */
    fun pitchRange(minimum: Float? = null, maximum: Float? = null) =
        changed("camera.minimumPitch" to minimum?.json(), "camera.maximumPitch" to maximum?.json())

    /** The part of the Earth the camera stays over, or the whole of it with null. */
    fun cameraBounds(bounds: ImmersiveMapCameraBounds?) = changed("camera.bounds" to (bounds?.json() ?: NULL))

    /** How far the camera tilts for a two-finger drag. */
    fun tiltGestureSensitivity(sensitivity: Float) = changed("camera.tiltGestureSensitivity" to sensitivity.json())

    /** How far the camera turns for a two-finger turn. */
    fun rotationGestureSensitivity(sensitivity: Float) = changed("camera.rotationGestureSensitivity" to sensitivity.json())

    // The globe.

    /**
     * The globe at low zoom on or off: off keeps the map a plane at every
     * zoom. The handover's bounds are the shares of the way from the globe
     * to the plane it happens between.
     */
    fun globe(isEnabled: Boolean = true, airHandoverStart: Float? = null, airHandoverEnd: Float? = null) = changed(
        "presentation.isGlobeEnabled" to isEnabled.json(),
        "presentation.airHandoverStart" to airHandoverStart?.json(),
        "presentation.airHandoverEnd" to airHandoverEnd?.json(),
    )

    // The tiles.

    /** The tiles from a PMTiles archive such as `https://tiles.example.com/planet.pmtiles`. */
    fun tileArchive(archiveUrl: String) = changed("tiles.network.tileArchiveURL" to archiveUrl.json())

    /** The tiles by address, such as `https://tiles.example.com/{z}/{x}/{y}.mvt`, down to [maximumZoom]. */
    fun tileURLTemplate(template: String, maximumZoom: Int) = changed(
        "tiles.network.tileArchiveURL" to NULL,
        "tiles.network.tileURLTemplate" to template.json(),
        "tiles.network.tileURLMaximumZoom" to maximumZoom.json(),
    )

    /**
     * The deepest zoom of the tiles the map asks its source for, or the
     * source's own with null. Past it the camera keeps zooming over the
     * deepest tiles.
     */
    fun tileMaximumZoomLevel(maximumZoomLevel: Int?) = changed("tiles.coverage.maximumZoomLevel" to (maximumZoomLevel?.json() ?: NULL))

    /**
     * The overview of the globe laid into the tiles of the low zooms, or
     * not, and the camera's zoom its credit stays on the line up to.
     */
    fun overviewTiles(isEnabled: Boolean? = null, creditMaximumZoom: Double? = null) = changed(
        "tiles.overview.isEnabled" to isEnabled?.json(),
        "tiles.overview.creditMaximumZoom" to creditMaximumZoom?.json(),
    )

    // The labels.

    /** The labels shown or hidden, and where the glyphs of their text come from. */
    fun labels(isEnabled: Boolean? = null, glyphs: ImmersiveMapGlyphs? = null) = changed(
        "labels.isEnabled" to isEnabled?.json(),
        "labels.glyphs" to glyphs?.let { if (it == ImmersiveMapGlyphs.SYSTEM) "system" else "baked" }?.json(),
    )

    /**
     * The language the names are written in, by its code (`"en"`, `"ru"`),
     * and what a label shows for a feature with no name in it. A file that
     * names no language writes the names in the device's.
     */
    fun labelSettings(language: String? = null, fallbackPolicy: ImmersiveMapLabelFallbackPolicy? = null) = changed(
        "labels.language" to language?.let { JSONObject().put("code", it).toString() },
        "labels.fallbackPolicy" to fallbackPolicy?.key?.json(),
    )

    // The scene.

    /** The globe's atmosphere: the halo around the planet and the glow on the surface toward the limb. */
    fun atmosphere(isEnabled: Boolean = true) = changed("scene.atmosphere.isEnabled" to isEnabled.json())

    /** The flat map's sky on or off. Off leaves the sky the clear colour. */
    fun fog(isEnabled: Boolean = true) = changed("scene.fog.isEnabled" to isEnabled.json())

    /** The fog on the ground of the flat map. */
    fun groundFog(isEnabled: Boolean = true, veilsBuildings: Boolean? = null, takesSkyColor: Boolean? = null) = changed(
        "scene.groundFog.isEnabled" to isEnabled.json(),
        "scene.groundFog.veilsBuildings" to veilsBuildings?.json(),
        "scene.groundFog.takesSkyColor" to takesSkyColor?.json(),
    )

    /** The sun on the globe on or off, and the place on the Earth it stands over. */
    fun globeLight(isEnabled: Boolean = true, subsolarLatitudeDegrees: Float? = null, subsolarLongitudeDegrees: Float? = null) = changed(
        "scene.globeLight.isEnabled" to isEnabled.json(),
        "scene.globeLight.subsolarLatitudeDegrees" to subsolarLatitudeDegrees?.json(),
        "scene.globeLight.subsolarLongitudeDegrees" to subsolarLongitudeDegrees?.json(),
    )

    /**
     * The zoom the buildings stand from and the seconds they rise out of
     * the ground in. A rise of zero stands them up at once.
     */
    fun buildingExtrusion(buildingsMinimumZoom: Double? = null, riseSeconds: Double? = null) = changed(
        "scene.extrusion.buildingsMinimumZoom" to buildingsMinimumZoom?.json(),
        "scene.extrusion.riseSeconds" to riseSeconds?.coerceAtLeast(0.0)?.json(),
    )

    /**
     * How the far rings' ground, drawn from pictures of its tiles, reads
     * them: `maximumAnisotropy` is the most texels read along a slanted
     * pixel, 1 to 16, and `mipLevelBias` is added to the level the GPU
     * picks, below zero sharper and above softer. The map is made again for it.
     */
    fun tileRasterization(maximumAnisotropy: Int? = null, mipLevelBias: Double? = null) = changed(
        "tiles.rasterization.maximumAnisotropy" to maximumAnisotropy?.coerceIn(1, 16)?.json(),
        "tiles.rasterization.mipLevelBias" to mipLevelBias?.json(),
    )

    /** How far past the ground the camera sees the far rings' pictures reach, as a share of it. */
    fun tileCoverage(rasterBandMarginShare: Double) = changed("tiles.coverage.rasterBandMarginShare" to rasterBandMarginShare.coerceAtLeast(0.0).json())

    /**
     * The shadows the sun casts on the flat map: the buildings' on the
     * ground and on each other, and a soft one under each tree. `strength`
     * is how dark they are, from the zoom they come in at. `nearCoverageMeters`
     * and `farCoverageMeters` are the ground the sharp near window of the
     * light and the coarse far one reach, `mapResolution` the side of each
     * window's map in texels (256 to 4096), `maxCasterHeightMeters` the
     * tallest thing whose shadow is whole, `normalOffsetTexels` how far along
     * its normal a surface is read from, `softness` how wide a shadow's edge
     * is blurred (1 to 2.5) and `tint` the colour a shadow leaves of the light.
     */
    fun shadows(
        isEnabled: Boolean = true,
        strength: ImmersiveMapZoomCurve? = null,
        mapResolution: Int? = null,
        nearCoverageMeters: ImmersiveMapZoomCurve? = null,
        farCoverageMeters: ImmersiveMapZoomCurve? = null,
        maxCasterHeightMeters: Double? = null,
        normalOffsetTexels: Double? = null,
        softness: ImmersiveMapZoomCurve? = null,
        tint: ImmersiveMapRGBCurve? = null,
    ) = changed(
        "scene.shadows.isEnabled" to isEnabled.json(),
        "scene.shadows.strength" to strength?.json,
        "scene.shadows.mapResolution" to mapResolution?.json(),
        "scene.shadows.nearCoverageMeters" to nearCoverageMeters?.json,
        "scene.shadows.farCoverageMeters" to farCoverageMeters?.json,
        "scene.shadows.maxCasterHeightMeters" to maxCasterHeightMeters?.json(),
        "scene.shadows.normalOffsetTexels" to normalOffsetTexels?.json(),
        "scene.shadows.softness" to softness?.json,
        "scene.shadows.tint" to tint?.json,
    )

    /** The trees of the woods and the parks. */
    fun trees(
        isEnabled: Boolean? = null,
        minimumZoom: Double? = null,
        fullDensityZoom: Double? = null,
        nearDetailZoom: Double? = null,
        maximumPerTile: Int? = null,
    ) = changed(
        "scene.trees.isEnabled" to isEnabled?.json(),
        "scene.trees.minimumZoom" to minimumZoom?.json(),
        "scene.trees.fullDensityZoom" to fullDensityZoom?.json(),
        "scene.trees.nearDetailZoom" to nearDetailZoom?.json(),
        "scene.trees.maximumPerTile" to maximumPerTile?.coerceAtLeast(0)?.json(),
    )

    // The pins.

    /**
     * How the app's pins look and crowd ([ImmersiveMapPinsController]).
     * [size] is the side of a pin's picture as the map keeps it, and
     * [sizeScale] the pin's side on the screen in those. Where pins crowd
     * they push each other up to [maxOffsetPx] from their places, shrink
     * down to [compressedScale] and, [groupingThreshold] and more in one
     * place, gather into a flower: with [spreadsApart] false each stands
     * where it is put. The widths and distances are pixels of the screen.
     * [atlasSizePx] and [atlasPagesMax] bound the memory of the pins'
     * pictures, which is taken a page at a time as pictures come.
     */
    fun pinSettings(
        shape: ImmersiveMapPinShape? = null,
        size: ImmersiveMapPinSize? = null,
        sizeScale: Float? = null,
        compressedScale: Float? = null,
        atlasSizePx: Int? = null,
        atlasPagesMax: Int? = null,
        borderWidthPx: Float? = null,
        @ColorInt borderColor: Int? = null,
        @ColorInt fillColor: Int? = null,
        contentInset: Float? = null,
        @ColorInt beamColor: Int? = null,
        collisionPaddingPx: Float? = null,
        groupingThreshold: Int? = null,
        maxOffsetPx: Float? = null,
        collisionIterations: Int? = null,
        springK: Float? = null,
        smoothing: Float? = null,
        spreadsApart: Boolean? = null,
    ) = changed(
        "pins.shape" to shape?.json,
        "pins.size" to size?.pixels?.json(),
        "pins.sizeScale" to sizeScale?.json(),
        "pins.compressedScale" to compressedScale?.json(),
        "pins.atlasSizePx" to atlasSizePx?.json(),
        "pins.atlasPagesMax" to atlasPagesMax?.json(),
        "pins.borderWidthPx" to borderWidthPx?.json(),
        "pins.borderColor" to borderColor?.colorJson(),
        "pins.fillColor" to fillColor?.colorJson(),
        "pins.contentInset" to contentInset?.json(),
        "pins.beamColor" to beamColor?.colorJson(),
        "pins.collisionPaddingPx" to collisionPaddingPx?.json(),
        "pins.groupingThreshold" to groupingThreshold?.json(),
        "pins.maxOffsetPx" to maxOffsetPx?.json(),
        "pins.collisionIterations" to collisionIterations?.json(),
        "pins.springK" to springK?.json(),
        "pins.smoothing" to smoothing?.json(),
        "pins.spreadsApart" to spreadsApart?.json(),
    )

    // The picture.

    /**
     * The edges of the ground, the roads and the buildings smooth: the
     * world drawn with four samples a pixel, or back with one. The GPU
     * works about a half more for it, and a device that cannot draws as
     * without.
     */
    fun msaa(isEnabled: Boolean = true) = changed("postProcessing.multisampleCount" to (if (isEnabled) 4 else 1).json())

    override fun equals(other: Any?): Boolean =
        other is ImmersiveMapSettings && styleFile == other.styleFile && changes.entries.toList() == other.changes.entries.toList()

    override fun hashCode(): Int = 31 * styleFile.hashCode() + changes.hashCode()

    companion object {
        /** The value of a setting the file states as none. */
        private const val NULL = "null"

        private fun Boolean.json() = toString()

        private fun Number.json() = toString()

        private fun String.json() = JSONObject.quote(this)

        /** A colour as the file holds one: red, green, blue and alpha, each from zero to one. */
        private fun Int.colorJson() = ImmersiveMapPinsController.colorComponents(this).joinToString(",", "[", "]")

        private fun GeoCoordinate.json() = JSONObject().put("latitude", latitude).put("longitude", longitude)

        private fun ImmersiveMapCameraBounds.json() = JSONObject()
            .put("southWest", southWest.json())
            .put("northEast", northEast.json())
            .put("pullZoomRange", JSONObject().put("lowerBound", pullZoomRange.start).put("upperBound", pullZoomRange.endInclusive))
            .put("pullCurve", JSONObject().put("x1", pullCurve.x1).put("y1", pullCurve.y1).put("x2", pullCurve.x2).put("y2", pullCurve.y2))
            .put(
                "edgeBehavior",
                when (val edge = edgeBehavior) {
                    ImmersiveMapCameraBounds.EdgeBehavior.Hard -> JSONObject().put("kind", "hard")
                    is ImmersiveMapCameraBounds.EdgeBehavior.Elastic -> JSONObject()
                        .put("kind", "elastic")
                        .put("maximumStretch", edge.maximumStretch)
                        .put("pullHalfLife", edge.pullHalfLife)
                        .put("pullProgression", edge.pullProgression)
                },
            )
            .toString()
    }
}
