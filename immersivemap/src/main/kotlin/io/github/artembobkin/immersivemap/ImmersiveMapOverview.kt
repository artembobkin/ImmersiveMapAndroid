// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import android.content.Context
import android.util.Log
import java.io.IOException

/**
 * The overview of the globe the library ships: the biomes, lakes and roads
 * laid into the map's tiles at zooms 0 to 7 (the core's `map-assets`), with
 * the credit the biomes' licence asks for. The web's and iOS's
 * `OverviewSettings`.
 *
 * @property isEnabled Whether the overview's layers are laid into the tiles.
 *   Off, the overview zooms draw the tiles' own land cover alone, and the
 *   credit goes.
 * @property creditMaximumZoom The camera zoom the overview's credit is shown
 *   up to, not including: about where the biomes give way to the tiles' own
 *   land cover.
 */
data class ImmersiveMapOverview(
    val isEnabled: Boolean = true,
    val creditMaximumZoom: Double = 8.0,
)

/** The archive's bytes, read from the library's assets once per process. */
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
