// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import android.content.Context
import android.util.Log
import io.github.artembobkin.immersivemap.engine.EngineLabelImages
import java.io.IOException

/**
 * Where the glyphs of the map's text come from.
 */
enum class ImmersiveMapGlyphs {
    /**
     * The device's fonts: every script it has a font for, Arabic, Hindi,
     * Chinese and the rest, as the system writes them. The text looks as
     * the device's own does, so it differs between devices. The default.
     */
    SYSTEM,

    /** The atlases the library ships, Latin and Cyrillic only: the same look on every device. */
    BAKED,
}

/**
 * The images the labels are drawn from, read from the library's assets
 * once per process: the bold and thin text atlases and the POI sprites
 * (the core's `map-assets`). With them the engine's tiles lay their labels
 * out.
 */
internal object LabelImages {
    private const val TEXT_ATLAS = "immersivemap/atlas.webp"
    private const val THIN_TEXT_ATLAS = "immersivemap/atlas_thin.webp"
    private const val POI_SPRITES = "immersivemap/poi_sprites.webp"

    @Volatile
    private var images: EngineLabelImages? = null

    @Volatile
    private var missing = false

    /** The images, null when the app was packaged without them (logged once): the map then has no labels. */
    fun read(context: Context): EngineLabelImages? {
        images?.let { return it }
        if (missing) return null
        return synchronized(this) {
            images ?: try {
                val assets = context.assets
                fun read(name: String) = assets.open(name).use { it.readBytes() }
                EngineLabelImages(read(TEXT_ATLAS), read(THIN_TEXT_ATLAS), read(POI_SPRITES)).also { images = it }
            } catch (error: IOException) {
                Log.w("ImmersiveMap", "no label images in the assets: the map has no labels", error)
                missing = true
                null
            }
        }
    }
}
