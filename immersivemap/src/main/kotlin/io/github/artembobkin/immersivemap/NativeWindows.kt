// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import android.view.Surface

/**
 * The one call into the engine that is hand-written JNI (`engine/src/android.rs`):
 * the rest is the binding UniFFI generates, `ImmersiveMapEngine`, which
 * cannot take a [Surface].
 */
internal object NativeWindows {
    init {
        // JNI finds `acquire` in a library loaded this way; the UniFFI binding loads the same one through JNA.
        System.loadLibrary("immersive_map_engine")
    }

    /**
     * The native window of [surface], with a reference of its own, as a
     * number for `ImmersiveMapEngine`, which takes the reference over. 0
     * when the surface has none.
     */
    external fun acquire(surface: Surface): Long
}
