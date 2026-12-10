// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import android.content.Context
import android.util.Log
import java.io.IOException

/**
 * The model the trees of the woods and the parks are drawn with, read from
 * the library's assets once per process (the core's `map-assets`). With it
 * the engine's tiles stand their trees.
 */
internal object TreeModel {
    private const val ASSET = "immersivemap/tree_broadleaf.immtree"

    @Volatile
    private var bytes: ByteArray? = null

    @Volatile
    private var missing = false

    /** The model's bytes, null when the app was packaged without it (logged once): the map then has no trees. */
    fun read(context: Context): ByteArray? {
        bytes?.let { return it }
        if (missing) return null
        return synchronized(this) {
            bytes ?: try {
                context.assets.open(ASSET).use { it.readBytes() }.also { bytes = it }
            } catch (error: IOException) {
                Log.w("ImmersiveMap", "no tree model in the assets: the map has no trees", error)
                missing = true
                null
            }
        }
    }
}
