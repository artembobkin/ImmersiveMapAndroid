// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import android.content.Context
import java.io.IOException

/**
 * A style file (.imstyle): every setting the map is drawn by. The map holds
 * no value of its own, so it is shown with a file, and without one it shows
 * why in its place. The library ships two, [day] and [night]. A style of an
 * app's own is a file made in the studio, given by its bytes.
 */
class ImmersiveMapStyleFile private constructor(private val asset: String?, private val bytes: ByteArray?) {
    /** A style file by its bytes, as an app reads them from its own assets or from the network. */
    constructor(bytes: ByteArray) : this(null, bytes.copyOf())

    /** The file's bytes. Throws [IOException] when the app was packaged without the library's file. */
    internal fun read(context: Context): ByteArray = bytes ?: context.assets.open(checkNotNull(asset)).use { it.readBytes() }

    override fun equals(other: Any?): Boolean =
        other is ImmersiveMapStyleFile && asset == other.asset && (bytes === other.bytes || (bytes != null && other.bytes != null && bytes.contentEquals(other.bytes)))

    override fun hashCode(): Int = 31 * (asset?.hashCode() ?: 0) + (bytes?.contentHashCode() ?: 0)

    companion object {
        /** The day's style the library ships (the core's `map-style-file`). */
        val day = ImmersiveMapStyleFile("immersivemap/day.imstyle", null)

        /** The night's style the library ships. */
        val night = ImmersiveMapStyleFile("immersivemap/night.imstyle", null)
    }
}
