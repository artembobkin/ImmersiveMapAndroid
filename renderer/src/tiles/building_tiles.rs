// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The map's buildings from zoom 11 on with the models that stand in for
//! some of them, as they lie on the GPU and as they come there (the Swift
//! `MapTileBuildings` and `BuildingTileStore`).
//!
//! Up to zoom 15 they are a part of the map's own tile. The loader's threads
//! read that part of the bytes the ground was parsed from (`read`) and write
//! it where the GPU reads it (`BuildingTileMaker::contents`), so a tile's
//! ground, buildings and models come and go together and a frame waits on
//! none of it (`loader`). With no source of buildings in the settings
//! (`BuildingTilesSettings`) a tile carries none.
//!
//! Zoom 16 alone comes in tiles of its own, richer models for the ground
//! near the eye (`BuildingTiles`): a few of them, the ones the core's
//! `CloserBuildingTiles` takes, each drawn in place of the cells of the
//! map's tile under it once it is in. Nothing waits for them, and where the
//! source has none (HTTP 204) the map's tile draws on.
//!
//! With the models a tile may carry the parts its generated houses repeat
//! (`model_tiles::parts`), which go on the GPU within the limits of a tile
//! (`ModelPartLimits`). Parts that cannot be read, or are over a limit, never
//! cost the tile its houses: they draw painted.
//!
//! The disk keeps the bytes of both as their source sent them, and a tile is
//! parsed as it loads: another style or another version of the parser reads
//! the same bytes.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use ash::vk;
use map_camera::SurfaceMode;
use map_frame::buildings::closer::CloserBuildingTiles;
use map_frame::buildings::coverage::BuildingPlacement;
use map_frame::view::View;
use map_style::style::default::ProtomapsBasemapMapStyle;
use map_style::style::{AnyMapStyle, MapStyleRuntime, TilePolygonStyle};
use model_tile::CompactTile;
use model_tile::building_tile::{instances_of, models_of};
use tile_parse::buildings::packing::ModelRanges;
use tile_parse::buildings::tile_parser::{BuildingTileParser, PreparedBuildingTile};
use tile_parse::buildings::CLOSER_ZOOM;

use super::archive::Archive;
use super::buildings::EXTRUDED_VERTEX_STRIDE;
use crate::model_tiles::parts::ReadParts;
use crate::model_tiles::{ModelTileMesh, PartsMaker};
use crate::settings::{BuildingTilesSettings, ModelPartLimits};
use crate::versioned_tiles::source::{TileBytes, VersionedTileSource};
use crate::versioned_tiles::local::LocalTiles;
use crate::versioned_tiles::store::{Loaded, Refreshed, VersionedTileStore};
use crate::versioned_tiles::{Kind, Tile};
use crate::vulkan::{Buffer, Device, Group, GroupLayout, Resource, VulkanError};

/// The closer building tiles as they are loaded.
pub const KIND: Kind = Kind { name: "building tiles", folder: "immersivemap-building-tiles", layout: "v1", extension: "mvt", zooms: &[CLOSER_ZOOM], archive: Archive::new, loads: 8 };

/// What to check when the source does not answer.
const SOURCE_HINT: &str = "Check that buildingTiles names the addresses or a PMTiles archive of building tiles.";

/// The buildings and models of a tile on the GPU, a map tile's or a closer
/// building tile's. One of the two is there.
pub struct BuildingTileContents {
    pub buildings: Option<Arc<BuildingTile>>,
    /// The models of the tile's place.
    pub models: Option<Arc<ModelTileMesh>>,
}

impl BuildingTileContents {
    /// The bytes both hold on the GPU.
    pub fn cost(&self) -> u64 {
        self.buildings.as_ref().map_or(0, |buildings| buildings.buffer.size()) + self.models.as_ref().map_or(0, |models| models.cost())
    }
}

/// The buildings and models a frame draws of a tile, and where.
#[derive(Clone)]
pub struct PlacedBuildings {
    pub placement: BuildingPlacement,
    pub contents: Arc<BuildingTileContents>,
    /// Of a tile beside the view: its models draw, its buildings do not.
    pub is_beside: bool,
}

/// The buildings of a building tile on the GPU.
pub struct BuildingTile {
    pub tile: Tile,
    /// One for each tile made: the same tile loaded again has another.
    pub id: u64,
    /// The arena: the vertices, the indices and the styles.
    pub buffer: Buffer,
    /// Bytes into the arena: the vertices are bound from here, the first vertex 0.
    pub vertex_offset: u64,
    /// The first index, in elements of `index_type`, and the count.
    pub first_index: u32,
    pub index_count: u32,
    pub index_type: vk::IndexType,
    /// The styles, bound as storage.
    pub styles: Group,
    /// Where each cell's indices start, the last the count
    /// (`tile_parse::buildings::cells`): empty for a tile kept whole.
    pub cell_index_starts: Vec<u32>,
    /// Each building's anchor by its ordinal, the middle of its footprint in
    /// the tile's render units (y up, 0 to 4096): where the relief lifts it from.
    pub anchors: Vec<[f32; 2]>,
    /// Where the buildings each model stands in for lie in the indices (`hidden_buildings`).
    pub model_ranges: ModelRanges,
    /// The style lays the buildings flat: they never stand.
    pub is_flat: bool,
}

impl BuildingTile {
    /// Whether the tile keeps its buildings by cells, as every tile of the map's does.
    pub fn by_cells(&self) -> bool {
        !self.cell_index_starts.is_empty()
    }
}

/// What a building tile's bytes hold, before the GPU has any of it.
pub struct ReadTile {
    buildings: Option<PreparedBuildingTile>,
    models: Option<CompactTile>,
    /// The parts that came with the models, weighed against `limits`.
    parts: Option<ReadParts>,
}

/// Reads a tile's bytes, its buildings and its models. Why they cannot be
/// read is the error: broken bytes, models of another version of the format,
/// or models that say they are another tile's. The parts of the models are
/// no reason: a tile whose parts cannot be read has its houses painted.
pub fn read(parser: &BuildingTileParser, tile: Tile, data: &[u8], limits: &ModelPartLimits) -> Result<ReadTile, String> {
    let buildings = parser.parse(tile.into(), data).map_err(|error| error.to_string())?;
    let models = models_of(data).and_then(|models| models.map(CompactTile::decode).transpose()).map_err(|error| error.to_string())?;
    if let Some(models) = &models {
        if [models.zoom, models.x, models.y].map(i64::from) != [tile.z, tile.x, tile.y].map(i64::from) {
            return Err(format!("its models say they are of {}/{}/{}", models.zoom, models.x, models.y));
        }
        if models.vertices.is_empty() || models.indices.is_empty() {
            return Err("its models have no geometry".to_owned());
        }
    }
    let parts = models.as_ref().and_then(|models| ReadParts::of(instances_of(data).ok()??, models, limits));
    Ok(ReadTile { buildings, models, parts })
}

/// Why the contents of a tile that was read are not on the GPU.
pub enum Unmade {
    /// Its arrays contradict one another.
    Unreadable(String),
    /// There was no memory for them.
    NoMemory(String),
}

/// What puts a tile that was read on the GPU, from any thread.
#[derive(Clone)]
pub struct BuildingTileMaker {
    pub device: Arc<Device>,
    /// The buildings' styles (`BuildingLayouts::styles`).
    pub styles: GroupLayout,
    /// What puts the parts of the models on the GPU, the shapes of every tile kept once.
    pub parts: PartsMaker,
}

fn no_memory(error: VulkanError) -> Unmade {
    Unmade::NoMemory(error.to_string())
}

impl BuildingTileMaker {
    fn make(&self, tile: Tile, prepared: PreparedBuildingTile) -> Result<BuildingTile, Unmade> {
        static MADE: AtomicU64 = AtomicU64::new(1);
        let PreparedBuildingTile { arena, meta } = prepared;
        let [vertices, indices, styles] = meta.spans;
        if meta.spans.iter().any(|span| span.byte_offset + span.byte_count > arena.len()) || vertices.byte_count as u64 != vertices.element_count as u64 * EXTRUDED_VERTEX_STRIDE || styles.byte_count < TilePolygonStyle::BYTES {
            return Err(Unmade::Unreadable("its spans do not fit its arena".to_owned()));
        }
        let (width, index_type) = if indices.index_width == Some(2) { (2, vk::IndexType::UINT16) } else { (4, vk::IndexType::UINT32) };
        let name = format!("building tile {}/{}/{}", tile.z, tile.x, tile.y);
        let mut usage = vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::STORAGE_BUFFER;
        if !meta.model_ranges.is_empty() {
            usage |= vk::BufferUsageFlags::TRANSFER_SRC;
        }
        let buffer = Buffer::with_contents(&self.device, &name, usage, &arena).map_err(no_memory)?;
        let group = Group::new(&self.styles, &name, &[Resource::Span { buffer: &buffer, offset: styles.byte_offset as u64, size: styles.byte_count as u64 }]).map_err(no_memory)?;
        Ok(BuildingTile {
            tile,
            id: MADE.fetch_add(1, Ordering::Relaxed),
            vertex_offset: vertices.byte_offset as u64,
            first_index: (indices.byte_offset / width) as u32,
            index_count: indices.element_count as u32,
            index_type,
            styles: group,
            cell_index_starts: meta.cell_index_starts,
            anchors: meta.building_anchors,
            model_ranges: meta.model_ranges,
            is_flat: meta.is_flat,
            buffer,
        })
    }

    /// A tile's buildings and models on the GPU, `None` for a tile with neither.
    pub fn contents(&self, tile: Tile, read: ReadTile) -> Result<Option<BuildingTileContents>, Unmade> {
        let ReadTile { buildings, models, parts } = read;
        if buildings.is_none() && models.is_none() {
            return Ok(None);
        }
        let buildings = buildings.map(|prepared| self.make(tile, prepared)).transpose()?;
        let models = models.map(|models| ModelTileMesh::new(&self.device, tile, models, parts, &self.parts)).transpose().map_err(no_memory)?;
        Ok(Some(BuildingTileContents { buildings: buildings.map(Arc::new), models: models.map(Arc::new) }))
    }

    /// A closer building tile of its bytes, as a thread of the store makes it.
    fn load(&self, parser: &BuildingTileParser, bytes: &dyn TileBytes, tile: Tile, data: &[u8], limits: &ModelPartLimits) -> Loaded<BuildingTileContents> {
        let made = read(parser, tile, data, limits).map_err(Unmade::Unreadable).and_then(|read| self.contents(tile, read));
        match made {
            Ok(None) => Loaded::Empty,
            Ok(Some(mesh)) => {
                // The memory budget holds both.
                let cost = mesh.cost();
                Loaded::Mesh { mesh, cost }
            }
            Err(Unmade::Unreadable(error)) => {
                // The bytes may be a kept file cut short: without it the source is read again.
                bytes.discard(tile);
                log::warn!("building tile {}/{}/{} cannot be read ({error}). The map's own tile draws in its place.", tile.z, tile.x, tile.y);
                Loaded::Unreadable
            }
            Err(Unmade::NoMemory(why)) => {
                log::warn!("building tile {}/{}/{} was not put on the GPU: {why}", tile.z, tile.x, tile.y);
                Loaded::Failed { retry_after: None }
            }
        }
    }
}

/// The closer building tiles, zoom 16: which of them the camera takes, their source and their store.
pub struct BuildingTiles {
    maker: BuildingTileMaker,
    parser: BuildingTileParser,
    cache_dir: Option<PathBuf>,
    /// The disk is cleared as the app starts (`TileLoadingSettings::clears_disk_on_launch`).
    clears_disk: bool,
    settings: BuildingTilesSettings,
    /// Kept while the settings name it, whatever the style: a tile asked once in a session is not asked again.
    /// Other headers alone put another in its place.
    source: Option<Arc<RwLock<Arc<VersionedTileSource>>>>,
    /// `None` without a source.
    store: Option<VersionedTileStore<BuildingTileContents>>,
    /// The building tiles the app gave the map (`MapEngine::set_local_tiles`), the loader's own.
    local: LocalTiles,
    /// The tiles the camera takes, kept between frames: a tile taken is not swapped for one barely nearer.
    closer: CloserBuildingTiles,
    /// The taken tiles on their way.
    pending: usize,
}

/// The parser of the buildings in `style`.
pub fn parser(style: &ProtomapsBasemapMapStyle) -> BuildingTileParser {
    BuildingTileParser::new(MapStyleRuntime::new(&AnyMapStyle::new(style)))
}

impl BuildingTiles {
    pub fn new(maker: BuildingTileMaker, style: &ProtomapsBasemapMapStyle, settings: &BuildingTilesSettings, local: LocalTiles, cache_dir: Option<PathBuf>, clears_disk: bool) -> BuildingTiles {
        let mut tiles = BuildingTiles { maker, parser: parser(style), cache_dir, clears_disk, settings: settings.clone(), source: None, store: None, local, closer: CloserBuildingTiles::new(), pending: 0 };
        tiles.remake_source();
        tiles
    }

    /// Takes new settings. Another source or another disk quota is another
    /// store, whose tiles come in over the ones drawn. Other headers alone
    /// ask the same source again, as `refresh` does. Other limits of a
    /// tile's parts (`ModelPartLimits::of_a_tile`) make the tiles again of
    /// the bytes the source keeps, each drawn as it is until then.
    pub fn set_settings(&mut self, settings: &BuildingTilesSettings) {
        let held = std::mem::replace(&mut self.settings, settings.clone());
        if (&held.source, held.disk_cache_size_in_bytes) != (&settings.source, settings.disk_cache_size_in_bytes) {
            self.remake_source();
            return;
        }
        if held.part_limits.of_a_tile() != settings.part_limits.of_a_tile() {
            self.remake_store();
        }
        if let (Some(source), Some(store)) = (&self.source, &mut self.store)
            && held.request_headers != settings.request_headers
        {
            let headed = settings.source.as_ref().map(|location| Arc::new(VersionedTileSource::new(KIND, location, &settings.request_headers, self.cache_dir.as_deref(), settings.disk_cache_size_in_bytes, false)));
            if let Some(headed) = headed {
                *source.write().expect("the tiles' source") = headed;
                store.refresh();
            }
        }
    }

    /// The GPU memory the buildings of the map may hold, these tiles' and the map tiles' together.
    pub fn memory_budget(&self) -> u64 {
        self.settings.memory_budget_in_bytes
    }

    /// Whether the settings name a source: without one the map has no buildings.
    pub fn has_source(&self) -> bool {
        self.source.is_some()
    }

    /// Reads the tiles again, for a source whose tiles may have changed.
    /// The ones in view draw as they are until their new contents are on
    /// the GPU, and give way to them between two frames. Each is asked for
    /// by its ETag. One the source has no more goes, and the tiles out of
    /// view are let go of. `refreshed` says when it is done.
    pub fn refresh(&mut self) {
        if let (Some(source), Some(store)) = (&self.source, &mut self.store) {
            source.read().expect("the tiles' source").refresh();
            store.refresh();
        }
    }

    /// The tiles at these addresses asked for again, alone: the app gave other ones for them, or took its own back.
    pub fn refresh_tiles(&mut self, tiles: &[Tile]) {
        if let Some(store) = &mut self.store {
            store.refresh_tiles(tiles);
        }
    }

    /// How a refresh ends by the last frame, `None` while a tile it wanted
    /// has no answer. A map without a source of buildings has nothing to ask for.
    pub fn refreshed(&self) -> Option<Refreshed> {
        self.store.as_ref().map_or(Some(Refreshed::Current), VersionedTileStore::refreshed)
    }

    /// Makes the tiles in `style` from now on, each drawn in the last one until it is in.
    pub fn set_style(&mut self, style: &ProtomapsBasemapMapStyle) {
        self.parser = parser(style);
        self.remake_store();
    }

    fn remake_source(&mut self) {
        let settings = &self.settings;
        self.source = settings.source.as_ref().map(|location| Arc::new(RwLock::new(Arc::new(VersionedTileSource::new(KIND, location, &settings.request_headers, self.cache_dir.as_deref(), settings.disk_cache_size_in_bytes, self.clears_disk)))));
        self.remake_store();
    }

    fn remake_store(&mut self) {
        let previous = self.store.take();
        let Some(source) = &self.source else { return };
        let (maker, parser, fetched, read, local) = (self.maker.clone(), self.parser.clone(), source.clone(), source.clone(), self.local.clone());
        let limits = self.settings.part_limits;
        let of = |source: &RwLock<Arc<VersionedTileSource>>| source.read().expect("the tiles' source").clone();
        let fetcher = Arc::new(move |tile, held: Option<&_>| local.fetch(of(&fetched).as_ref(), tile, held, KIND, SOURCE_HINT));
        let store = VersionedTileStore::new(KIND, fetcher, Box::new(move |tile, data| maker.load(&parser, of(&read).as_ref(), tile, data, &limits)), self.settings.memory_budget_in_bytes);
        self.store = Some(match previous {
            Some(previous) => store.following(previous),
            None => store,
        });
    }

    /// The frame's closer tiles that are in, to draw in place of the map
    /// tiles' cells under them: asks for the ones the camera takes, and lets
    /// the ones it left go past what the map tiles' buildings, `carried`
    /// bytes of them, leave of the memory budget. None before the camera is
    /// close enough, off the flat map and over tiles coarser than the last
    /// ones before theirs.
    pub fn frame(&mut self, view: &View, camera_zoom: f64, carried: u64) -> Vec<(Tile, Arc<BuildingTileContents>)> {
        self.pending = 0;
        let Some(store) = &mut self.store else {
            self.closer = CloserBuildingTiles::new();
            return Vec::new();
        };
        if view.presentation.surface_mode == SurfaceMode::Flat {
            let [east, north, _] = view.camera.eye;
            self.closer.update(&view.camera.projection_view, &view.presentation.flat, [east, north], camera_zoom, view.target_zoom);
        } else {
            self.closer = CloserBuildingTiles::new();
        }
        let now = Instant::now();
        store.take_landed(now);
        let taken = self.closer.taken();
        let (mut ready, mut pending) = (HashMap::new(), HashSet::new());
        // Asked every frame, for none too: the store lets go of what no frame wants, and answers a refresh, on this call.
        store.meshes(taken, now, &mut ready, &mut pending);
        self.pending = pending.len();
        store.set_cost_limit(self.settings.memory_budget_in_bytes.saturating_sub(carried));
        store.evict();
        if !self.closer.are_shown() {
            return Vec::new();
        }
        taken.iter().filter_map(|tile| Some((*tile, ready.remove(tile)?))).collect()
    }

    /// The taken tiles on their way in the last frame.
    pub fn pending(&self) -> usize {
        self.pending
    }

    /// Whether tiles are on their way.
    pub fn is_loading(&self) -> bool {
        self.store.as_ref().is_some_and(|store| store.loading() > 0)
    }

    /// How long until a wanted tile that could not be fetched may be asked for again.
    pub fn retry_after(&self) -> Option<Duration> {
        self.store.as_ref().and_then(|store| store.retry_after(Instant::now()))
    }

    /// The network is back: the tiles waiting out a pause are asked for by the next frame.
    pub fn network_returned(&mut self) -> bool {
        self.store.as_mut().is_some_and(VersionedTileStore::network_returned)
    }

    /// Lets go of the tiles the last frame did not want: the system is short of memory.
    pub fn trim(&mut self) {
        if let Some(store) = &mut self.store {
            store.trim();
        }
    }
}

#[cfg(test)]
mod tests {
    use model_tile::building_tile::with_models;
    use super::*;
    const HELD: Tile = Tile { z: 14, x: 9904, y: 5120 };

    /// A building tile of one block ten metres tall.
    fn one_building() -> Vec<u8> {
        fn field(number: u8, bytes: &[u8]) -> Vec<u8> {
            [&[number << 3 | 2, bytes.len() as u8], bytes].concat()
        }
        // The square from (500, 500), 800 units a side: the move, three lines, the close.
        let geometry = field(4, &[9, 0xE8, 0x07, 0xE8, 0x07, 26, 0xC0, 0x0C, 0, 0, 0xC0, 0x0C, 0xBF, 0x0C, 0, 15]);
        let feature = [vec![1 << 3, 1], field(2, &[0, 0, 1, 1]), vec![3 << 3, 3], geometry].concat();
        let (kind, height) = (field(1, b"building"), [5 << 3, 10]);
        let layer = [field(1, b"buildings"), field(2, &feature), field(3, b"kind"), field(3, b"height"), field(4, &kind), field(4, &height), vec![5 << 3, 0x80, 0x20, 15 << 3, 2]].concat();
        field(3, &layer)
    }

    /// A model tile of `tile` holding one triangle.
    fn one_model(tile: Tile) -> Vec<u8> {
        use model_tile::{CompactModel, CompactVertex};
        let vertex = |x: f32, y: f32, z: f32| CompactVertex { position: [x, y, z], normal: [0.0, -1.0, 0.0], colour: 0, shade: 255, light: CompactTile::UNLIT, wall: [0; 2], window: 0, glass: [0; 3] };
        let model = CompactModel { id: "way/1".to_owned(), latitude: 55.8, longitude: 37.62, altitude_meters: 0.0, replaced_buildings: Vec::new(), colours: vec![[200, 60, 50]], vertices: vec![vertex(10.0, 10.0, 0.0), vertex(20.0, 10.0, 0.0), vertex(20.0, 10.0, 30.0)], indices: vec![0, 1, 2], shadow: None };
        let piece = model.piece().expect("a model's piece");
        model_tile::compact::assemble(tile.z as u32, tile.x as u32, tile.y as u32, [piece.as_slice()])
    }

    /// The limits of the parts the engine ships.
    fn shipped_limits() -> ModelPartLimits {
        crate::settings::MapSettings::day("en").building_tiles.part_limits
    }

    /// What a tile's bytes read as: whether it has buildings, and the ids of its models.
    fn read_as(data: &[u8]) -> Result<(bool, Vec<String>), String> {
        let read = read(&parser(&crate::settings::MapSettings::day("en").style), HELD, data, &shipped_limits())?;
        Ok((read.buildings.is_some(), read.models.map_or_else(Vec::new, |models| models.models.into_iter().map(|model| model.id).collect())))
    }

    /// The parts of the model of `one_model` (IMSI version 1): one triangle stood at `count` places.
    fn parts_of_one_model(count: u32) -> Vec<u8> {
        let id = b"way/1";
        let mut bytes = b"IMSI".to_vec();
        // The version, then the owners, the runs, the vertices, the indices and the placements, and no shadows.
        for value in [1, 1, 1, 3, 3, count, 0] {
            bytes.extend_from_slice(&u32::to_le_bytes(value));
        }
        bytes.extend_from_slice(&(id.len() as u32).to_le_bytes());
        bytes.extend_from_slice(id);
        bytes.extend_from_slice(&[0; 3]);
        // The run: its owner, its indices and its placements.
        for value in [0, 0, 3, count] {
            bytes.extend_from_slice(&u32::to_le_bytes(value));
        }
        for corner in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]] {
            bytes.extend(corner.iter().flat_map(|value| value.to_le_bytes()));
            // The normal, then where on its material the vertex lies.
            bytes.extend_from_slice(&[0, 0x81, 0, 0]);
            bytes.extend_from_slice(&[0; 8]);
        }
        bytes.extend([0u32, 1, 2].iter().flat_map(|index| index.to_le_bytes()));
        for _ in 0..count {
            let mut placement = [0u8; 64];
            placement[31] = CompactTile::UNLIT;
            // The turn of a part is a direction: its cosine and its sine.
            placement[32..36].copy_from_slice(&1f32.to_le_bytes());
            bytes.extend_from_slice(&placement);
        }
        bytes
    }

    /// What `read` makes of the parts of a tile of `one_model` at `tile`: `None` without them,
    /// else the placements they are counted as and whether they go on the GPU.
    fn parts_read(tile: Tile, parts: &[u8], limits: &ModelPartLimits) -> Option<(u64, bool)> {
        let data = model_tile::building_tile::with_models_and_instances(&[], &one_model(tile), parts).expect("a tile");
        let read = read(&parser(&crate::settings::MapSettings::day("en").style), tile, &data, limits).expect("the tile is read, whatever its parts");
        assert_eq!(read.models.map(|models| models.models.len()), Some(1), "the house is whole");
        read.parts.map(|parts| {
            assert_eq!(parts.load.owners.iter().map(String::as_str).collect::<Vec<_>>(), ["way/1"]);
            (parts.load.placements, parts.upload.is_some())
        })
    }

    #[test]
    fn the_parts_of_a_tile_go_on_the_gpu_within_the_limits_of_a_tile() {
        let limits = shipped_limits();
        assert_eq!(parts_read(HELD, &parts_of_one_model(5), &limits), Some((5, true)));
        // Over a limit the house is painted, and still counted as a house that came with parts.
        assert_eq!(parts_read(HELD, &parts_of_one_model(5), &ModelPartLimits { tile_placements: 4, ..limits }), Some((0, false)));
        assert_eq!(parts_read(HELD, &parts_of_one_model(5), &ModelPartLimits { tile_triangles: 4, ..limits }), Some((0, false)));
        assert_eq!(parts_read(HELD, &parts_of_one_model(5), &ModelPartLimits { tile_shapes: 0, ..limits }), Some((0, false)));
        assert_eq!(parts_read(HELD, &parts_of_one_model(5), &ModelPartLimits { tile_bytes: 5 * 64, ..limits }), Some((0, false)));
        // The limits of a frame are no reason to keep a tile's parts off the GPU.
        assert_eq!(parts_read(HELD, &parts_of_one_model(5), &ModelPartLimits { frame_triangles: 0, frame_placements: 0, frame_draw_calls: 0, ..limits }), Some((5, true)));
        // The blocks of the layered zooms draw no parts.
        let layered = Tile { z: tile_parse::buildings::DEEPEST_LAYERED_ZOOM, x: 2476, y: 1280 };
        assert_eq!(parts_read(layered, &parts_of_one_model(5), &limits), Some((0, false)));
    }

    /// Parts that cannot be read never cost a tile its houses.
    #[test]
    fn a_tile_whose_parts_cannot_be_read_keeps_its_painted_houses() {
        let limits = shipped_limits();
        let parts = parts_of_one_model(2);
        assert_eq!(parts_read(HELD, &parts[..parts.len() - 1], &limits), None, "cut short");
        let mut later = parts.clone();
        later[4..8].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(parts_read(HELD, &later, &limits), None, "a later version");
        let mut elsewhere = parts;
        elsewhere[36] = b'x';
        assert_eq!(parts_read(HELD, &elsewhere, &limits), None, "parts of a house the tile has not");
    }

    #[test]
    fn a_tile_is_read_with_its_models_or_without_or_as_models_alone() {
        let (buildings, models) = (one_building(), one_model(HELD));
        let with = |buildings: &[u8], models: &[u8]| with_models(buildings, models).expect("a tile");
        assert_eq!(read_as(&buildings), Ok((true, Vec::new())));
        assert_eq!(read_as(&with(&buildings, &models)), Ok((true, vec!["way/1".to_owned()])));
        assert_eq!(read_as(&with(&[], &models)), Ok((false, vec!["way/1".to_owned()])), "a tile of models alone is a tile");
        assert_eq!(read_as(&[]), Ok((false, Vec::new())), "a tile of neither is empty");
    }

    /// The buildings of a tile whose models cannot be read are not drawn either: the tile is one.
    #[test]
    fn a_tile_whose_models_cannot_be_read_is_unreadable() {
        let tile = |models: &[u8]| read_as(&with_models(&one_building(), models).expect("a tile"));
        for other in [Tile { x: HELD.x + 1, ..HELD }, Tile { y: HELD.y + 1, ..HELD }, Tile { z: 15, ..HELD }] {
            assert!(tile(&one_model(other)).is_err(), "models of {other:?}");
        }
        let models = one_model(HELD);
        assert!(tile(&models[..models.len() - 1]).is_err(), "cut short");
        // The version follows the four bytes a model tile starts with.
        let mut older = models;
        older[4..8].copy_from_slice(&6u32.to_le_bytes());
        assert!(tile(&older).is_err(), "models of version 6");
    }
}
