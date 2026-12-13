// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import android.content.Context
import android.util.Log
import java.io.IOException

/**
 * The overview of the globe the library ships: the biomes, lakes and roads
 * laid into the map's tiles at zooms 0 to 7 (the core's `map-assets`), with
 * the credit the biomes' licence asks for. Whether it is laid in, and the
 * zoom its credit is shown up to, are the style file's (`tiles.overview`).
 * The archive's bytes, read from the library's assets once per process.
 */
internal object OverviewArchive {
    private const val ASSET = "immersivemap/overview.pmtiles"

    @Volatile
    private var bytes: ByteArray? = null

    @Volatile
    private var missing = false

    /** The archive, null when the app was packaged without it (logged once). */
    fun read(context: Context): ByteArray? {
        bytes?.let { return it }
        if (missing) return null
        return synchronized(this) {
            bytes ?: try {
                context.assets.open(ASSET).use { it.readBytes() }.also { bytes = it }
            } catch (error: IOException) {
                Log.w("ImmersiveMap", "no overview archive in the assets ($ASSET): the overview zooms draw the tiles' own land cover", error)
                missing = true
                null
            }
        }
    }
}

/** The open source notices of the library and its engine, to show in an app's licences screen. */
object ImmersiveMapNotices {
    private const val ASSET = "immersivemap/NOTICES.txt"

    /** The notices' text: the map's data, the Java and Kotlin dependencies, and the engine's Rust crates with their licences. */
    fun text(context: Context): String = context.assets.open(ASSET).use { it.readBytes().decodeToString() }
}
