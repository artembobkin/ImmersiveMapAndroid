// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import android.content.Context
import android.util.Log
import java.io.IOException

/**
 * The cloud cover the globe's clouds are drawn from (the core's
 * `map-assets`, `blue_marble_clouds.ktx`): a cube of one channel, which the
 * engine reads when a frame first shows the clouds. The file's bytes, read
 * from the library's assets once per process.
 */
internal object CloudMask {
    private const val ASSET = "immersivemap/blue_marble_clouds.ktx"

    @Volatile
    private var bytes: ByteArray? = null

    @Volatile
    private var missing = false

    /** The file, null when the app was packaged without it (logged once): the globe then has no clouds. */
    fun read(context: Context): ByteArray? {
        bytes?.let { return it }
        if (missing) return null
        return synchronized(this) {
            bytes ?: try {
                context.assets.open(ASSET).use { it.readBytes() }.also { bytes = it }
            } catch (error: IOException) {
                Log.w("ImmersiveMap", "no cloud cover in the assets ($ASSET): the globe has no clouds", error)
                missing = true
                null
            }
        }
    }
}
