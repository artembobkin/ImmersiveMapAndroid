// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap

import kotlin.coroutines.resume
import kotlinx.coroutines.suspendCancellableCoroutine

/**
 * How a refresh of the tiles ended ([ImmersiveMapModelTilesController.refresh],
 * [ImmersiveMapModelTilesController.setLocalTiles]): [Current] when every
 * tile it asked for is as it should be, and [Incomplete] when some could
 * not be read and stay as they were.
 */
enum class ImmersiveMapModelTilesRefreshOutcome { Current, Incomplete }

/**
 * A tile the app gives the map itself
 * ([ImmersiveMapModelTilesController.setLocalTiles]): its address, and its
 * bytes decompressed, empty for a tile with nothing in it.
 */
class ImmersiveMapLocalTile(val z: Int, val x: Int, val y: Int, val bytes: ByteArray)

/**
 * The app's handle on the 3D models of the map's buildings, as the Swift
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
 * The ids are the ones the tiles carry (`way/123`), and they hold for
 * every tile of every zoom, loaded or yet to load. A change applies to the
 * next frame, which the map draws by itself, and loads nothing: a model is
 * a range of its tile's indices, and the frame draws the others, in the
 * picture and in the shadows. The building a hidden model stands in for
 * stays left out while the model's tile draws, so the app's own model can
 * stand there.
 *
 * The hidden models stay hidden through a change of the settings and a
 * refresh of the tiles. A still and a tour's video are drawn by renderers
 * of their own with no controller, and draw every model.
 *
 * The models of a place come in the map's tile of the place, and near the
 * camera in a closer building tile, zoom 16. When the server's closer
 * tiles may have changed, [refresh] reads them again with the ones drawn
 * staying until the new ones are in, and
 * [setLocalTiles] draws tiles the app put together itself before the
 * server has them.
 *
 * Every member can be used from any thread.
 */
class ImmersiveMapModelTilesController {
    private val lock = Any()
    private var hiddenIds: Set<String> = emptySet()
    private var listener: Listener? = null
    private var localBuildings: List<ImmersiveMapLocalTile> = emptyList()

    /** The ids of the models hidden ([setHiddenModelIds]). */
    val hiddenModelIds: Set<String>
        get() = synchronized(lock) { hiddenIds }

    /**
     * Leaves the models of [ids] out of the tiles, their shadows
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

    /**
     * Reads the closer building tiles again, those of zoom 16, for a server
     * whose tiles may have changed. The map's own tiles, which carry the
     * buildings and the models up to zoom 15, are not asked about: they stay
     * as the disk keeps them. The tiles in view draw as they are until their new contents
     * are on the GPU, and give way to them between two frames, with no
     * rise out of the ground. Each is asked for by its ETag, so one that
     * has not changed is an HTTP 304 and is not loaded again. One the
     * server has no more goes. The tiles out of view are let go of and
     * come back as the server has them.
     *
     * Other headers for the requests are set as the source is, in the map's
     * settings ([ImmersiveMapSettings.buildingTiles]): a change of the headers alone reads the tiles again
     * in this way by itself.
     *
     * Returns once every such tile in view has its answer and the new
     * ones have been drawn: [ImmersiveMapModelTilesRefreshOutcome.Current],
     * or `Incomplete` when a tile could not be read or the controller is
     * given to no map. A tile that could not be read stays and is asked
     * for again after a pause, or at once by another call. A map that
     * draws no frames (off screen) keeps the call waiting for them.
     *
     * A model hidden by its id is hidden in the new tiles too, so showing
     * it there and taking a stand-in away right after this returns is one
     * frame of the map.
     */
    suspend fun refresh(): ImmersiveMapModelTilesRefreshOutcome = suspendCancellableCoroutine { continuation ->
        val listener = synchronized(lock) { listener }
        if (listener == null) continuation.resume(ImmersiveMapModelTilesRefreshOutcome.Incomplete)
        else listener.refresh { continuation.resume(it) }
    }

    /**
     * Draws building tiles of the app's own in place of the ones the map
     * has at the same addresses, of the same format, with the models of the
     * place in them or without. From zoom 11 to 15 one takes the place of
     * the buildings and the models in the map's tile, whose ground stays,
     * and at zoom 16 of the closer building tile. For an app that puts a tile together itself
     * and shows it before its server has it.
     *
     * [buildings] are the tiles. [models] are not read: a tile of models is
     * given inside the building tile of its place.
     *
     * The tiles given take the place of all those given before. An address
     * no longer given is the map's again. What is drawn at an address stays until its new tile is on
     * the GPU, and no other tile is asked for. The tiles stay through a
     * change of the settings and a refresh, and are not kept on disk. A
     * map without a source of buildings draws none of them.
     *
     * To go over to the server's own tiles of zoom 16 without the old ones
     * in between, have them read anew first:
     *
     *     modelTiles.setLocalTiles(buildings = listOf(ImmersiveMapLocalTile(16, x, y, bytes)))
     *     // The server has the tile now.
     *     modelTiles.refresh()
     *     modelTiles.setLocalTiles()
     *
     * Returns as [refresh] does, once the tiles in view are drawn. With no
     * map the tiles are kept for the map to come, and the answer is
     * `Incomplete`.
     */
    @Suppress("UNUSED_PARAMETER")
    suspend fun setLocalTiles(
        models: List<ImmersiveMapLocalTile> = emptyList(),
        buildings: List<ImmersiveMapLocalTile> = emptyList(),
    ): ImmersiveMapModelTilesRefreshOutcome = suspendCancellableCoroutine { continuation ->
        val listener = synchronized(lock) {
            localBuildings = buildings.toList()
            listener
        }
        if (listener == null) continuation.resume(ImmersiveMapModelTilesRefreshOutcome.Incomplete)
        else listener.localTilesChanged { continuation.resume(it) }
    }

    // The map view's side

    /** The building tiles the app gave ([setLocalTiles]). */
    internal val localBuildingTiles: List<ImmersiveMapLocalTile>
        get() = synchronized(lock) { localBuildings }

    /** The map that draws by the controller: told of every change, on the thread that made it. */
    internal interface Listener {
        fun hiddenModelsChanged()

        /** Reads the closer building tiles again, and tells how it ended, once. */
        fun refresh(done: (ImmersiveMapModelTilesRefreshOutcome) -> Unit)

        /** Takes the local tiles as they are now, and tells once they are drawn. */
        fun localTilesChanged(done: (ImmersiveMapModelTilesRefreshOutcome) -> Unit)
    }

    internal fun attach(listener: Listener) = synchronized(lock) { this.listener = listener }

    /** A map that is torn down does not take the binding of the one that came after it. */
    internal fun detach(listener: Listener) = synchronized(lock) {
        if (this.listener === listener) this.listener = null
    }
}
