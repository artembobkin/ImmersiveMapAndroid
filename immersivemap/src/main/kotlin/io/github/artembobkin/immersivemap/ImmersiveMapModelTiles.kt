// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

/**
 * The app's handle on the 3D models of the model tiles, as the Swift
 * engine's `ImmersiveMapModelTilesController`. Given to the map as
 * [ImmersiveMap]'s `modelTiles` or [ImmersiveMapView.modelTiles], it hides
 * single models by their ids:
 *
 *     val modelTiles = remember { ImmersiveMapModelTilesController() }
 *     ImmersiveMap(ImmersiveMapStyleFile.day, modelTiles = modelTiles)
 *
 *     modelTiles.setHiddenModelIds(setOf("way/123"))
 *     modelTiles.setHiddenModelIds(emptySet())      // every model back
 *
 * For an app that shows another model of a building before the tiles have
 * it: hide the old one by its id and stand the new one in its place as a
 * scene model ([ImmersiveMapSceneModelsController]).
 *
 * The ids are the ones the model tiles carry (`way/123`), and they hold for
 * every tile of every zoom, loaded or yet to load. A change applies to the
 * next frame, which the map draws by itself, and loads nothing: a model is
 * a range of its tile's indices, and the frame draws the others, in the
 * picture and in the shadows. The building a hidden model stands in for
 * stays left out while the model's tile draws, so the app's own model can
 * stand there.
 *
 * The hidden models stay hidden through a change of the settings. A still
 * and a tour's video are drawn by renderers of their own with no
 * controller, and draw every model.
 *
 * The ids can be read and set from any thread.
 */
class ImmersiveMapModelTilesController {
    private val lock = Any()
    private var hiddenIds: Set<String> = emptySet()
    private var listener: Listener? = null

    /** The ids of the models hidden ([setHiddenModelIds]). */
    val hiddenModelIds: Set<String>
        get() = synchronized(lock) { hiddenIds }

    /**
     * Leaves the models of [ids] out of the model tiles, their shadows
     * too, and draws every other: the set takes the place of the last one,
     * and an empty one brings every model back.
     */
    fun setHiddenModelIds(ids: Collection<String>) {
        val next = ids.toSet()
        val listener = synchronized(lock) {
            if (hiddenIds == next) return
            hiddenIds = next
            listener
        }
        listener?.hiddenModelsChanged()
    }

    // The map view's side

    /** The map that draws without the hidden models: told of every change, on the thread that made it. */
    internal fun interface Listener {
        fun hiddenModelsChanged()
    }

    internal fun attach(listener: Listener) = synchronized(lock) { this.listener = listener }

    /** A map that is torn down does not take the binding of the one that came after it. */
    internal fun detach(listener: Listener) = synchronized(lock) {
        if (this.listener === listener) this.listener = null
    }
}
