// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The map's buildings from zoom 11 on, which come in tiles of their own
//! (the Swift `BuildingTile`, `BuildingTileStore` and the planning half of
//! `BuildingExtrusionRenderSubsystem`): loaded at zooms 11 to 17 from the
//! source the settings name (`BuildingTilesSettings`), the deepest ones
//! stretched under a closer camera. With no source the map draws no
//! buildings there: nothing of the map's own tiles takes their place.
//!
//! A tile carries the models of its place too (`model_tile::building_tile`):
//! one tile, one request and one store for both, so a building and the model
//! that stands in for it come and go together. A tile of models alone is
//! placed as any other. The models are decoded in the same load, whether the
//! map draws them or not, and `model_tiles` draws them. With them a tile may
//! carry the parts its generated houses repeat (`model_tiles::parts`), which
//! go on the GPU within the limits of a tile (`ModelPartLimits`). Parts that
//! cannot be read, or are over a limit, never cost the tile its houses: they
//! draw painted.
//!
//! The core reads a tile's bytes into an arena, metadata and roofs
//! (`tile_parse::buildings::tile_parser`) and into the models' mesh
//! (`CompactTile`) on the store's threads, and this uploads them. Each frame
//! it names the tiles the map's rings show (`map_frame::pyramid`), coarser
//! far from the eye, takes the ones that are in and what stands in for the rest (`map_frame::buildings::coverage`),
//! so tiles of two zooms change places with no frame between them. Where the
//! models draw it asks for the tiles next to those as well.
//!
//! The disk keeps a tile's bytes as its source sent them
//! (`versioned_tiles::source`), and a tile is parsed as it loads: another
//! style or another version of the parser reads the same bytes.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use ash::vk;
use map_frame::buildings::coverage::{self, BuildingPlacement, TileState};
use map_frame::planner::Slot;
use map_frame::pyramid::{self, Distance};
use map_frame::view::View;
use map_style::style::default::ProtomapsBasemapMapStyle;
use map_style::style::{AnyMapStyle, MapStyleRuntime, TilePolygonStyle};
use model_tile::CompactTile;
use model_tile::building_tile::{instances_of, models_of};
use tile_parse::buildings::packing::ModelRanges;
use tile_parse::buildings::roofs::BuildingRoofs;
use tile_parse::buildings::tile_parser::{BuildingTileParser, PreparedBuildingTile};
use tile_parse::buildings::{COARSEST_ZOOM, DEEPEST_ZOOM};

use super::archive::Archive;
use super::buildings::{EXTRUDED_VERTEX_STRIDE, QUARTER_COUNT};
use crate::model_tiles::parts::ReadParts;
use crate::model_tiles::{ModelTileMesh, PartsMaker};
use crate::settings::{BuildingTilesSettings, ModelPartLimits};
use crate::versioned_tiles::source::{TileBytes, VersionedTileSource};
use crate::versioned_tiles::local::LocalTiles;
use crate::versioned_tiles::store::{Loaded, Refreshed, VersionedTileStore};
use crate::versioned_tiles::{self, Kind, Tile};
use crate::vulkan::{Buffer, Device, Group, GroupLayout, Resource};

/// The building tiles as they are loaded.
pub const KIND: Kind = Kind { name: "building tiles", folder: "immersivemap-building-tiles", layout: "v1", extension: "mvt", zooms: &[11, 12, 13, 14, 15, 16, 17], archive: Archive::new, loads: 8 };

/// What to check when the source does not answer.
const SOURCE_HINT: &str = "Check that buildingTiles names the addresses or a PMTiles archive of building tiles.";

/// What a building tile holds on the GPU. One of the two is there: a tile
/// with neither is empty.
pub struct BuildingTileContents {
    pub buildings: Option<Arc<BuildingTile>>,
    /// The models of the tile's place.
    pub models: Option<Arc<ModelTileMesh>>,
}

/// A building tile a frame draws, and where.
pub type PlacedBuildings = (BuildingPlacement, Arc<BuildingTileContents>);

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
    /// Where each quarter's indices start, the last the count: empty for a tile kept whole.
    pub quarter_index_starts: Vec<u32>,
    /// Each building's anchor by its ordinal, the middle of its footprint in
    /// the tile's render units (y up, 0 to 4096): where the relief lifts it from.
    pub anchors: Vec<[f32; 2]>,
    /// Where the buildings each model stands in for lie in the indices (`hidden_buildings`).
    pub model_ranges: ModelRanges,
    /// The style lays the buildings flat: they never stand.
    pub is_flat: bool,
    pub roofs: Arc<BuildingRoofs>,
}

impl BuildingTile {
    /// Whether the tile keeps its buildings by quarters, as a tile coarser than the deepest does.
    pub fn by_quarters(&self) -> bool {
        self.quarter_index_starts.len() == QUARTER_COUNT + 1
    }
}

/// What a building tile's bytes hold, before the GPU has any of it.
struct ReadTile {
    buildings: Option<PreparedBuildingTile>,
    models: Option<CompactTile>,
    /// The parts that came with the models, weighed against `limits`.
    parts: Option<ReadParts>,
}

/// Reads a tile's bytes, its buildings and its models. Why they cannot be
/// read is the error: broken bytes, models of another version of the format,
/// or models that say they are another tile's. The parts of the models are
/// no reason: a tile whose parts cannot be read has its houses painted.
fn read(parser: &BuildingTileParser, tile: Tile, data: &[u8], limits: &ModelPartLimits) -> Result<ReadTile, String> {
    let buildings = parser.parse(tile_parse::tile::Tile { x: tile.x, y: tile.y, z: tile.z }, data).map_err(|error| error.to_string())?;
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

/// What puts a tile that was read on the GPU, from any thread.
#[derive(Clone)]
pub struct BuildingTileMaker {
    pub device: Arc<Device>,
    /// The buildings' styles (`BuildingLayouts::styles`).
    pub styles: GroupLayout,
    /// What puts the parts of the models on the GPU, the shapes of every tile kept once.
    pub parts: PartsMaker,
}

impl BuildingTileMaker {
    fn make(&self, tile: Tile, prepared: PreparedBuildingTile) -> Result<BuildingTile, String> {
        static MADE: AtomicU64 = AtomicU64::new(1);
        let PreparedBuildingTile { arena, meta, roofs } = prepared;
        let [vertices, indices, styles] = meta.spans;
        if meta.spans.iter().any(|span| span.byte_offset + span.byte_count > arena.len()) || vertices.byte_count as u64 != vertices.element_count as u64 * EXTRUDED_VERTEX_STRIDE || styles.byte_count < TilePolygonStyle::BYTES {
            return Err("its spans do not fit its arena".to_owned());
        }
        let (width, index_type) = if indices.index_width == Some(2) { (2, vk::IndexType::UINT16) } else { (4, vk::IndexType::UINT32) };
        let name = format!("building tile {}/{}/{}", tile.z, tile.x, tile.y);
        let mut usage = vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::STORAGE_BUFFER;
        if !meta.model_ranges.is_empty() {
            usage |= vk::BufferUsageFlags::TRANSFER_SRC;
        }
        let buffer = Buffer::with_contents(&self.device, &name, usage, &arena).map_err(|error| error.to_string())?;
        let group = Group::new(&self.styles, &name, &[Resource::Span { buffer: &buffer, offset: styles.byte_offset as u64, size: styles.byte_count as u64 }]).map_err(|error| error.to_string())?;
        Ok(BuildingTile {
            tile,
            id: MADE.fetch_add(1, Ordering::Relaxed),
            vertex_offset: vertices.byte_offset as u64,
            first_index: (indices.byte_offset / width) as u32,
            index_count: indices.element_count as u32,
            index_type,
            styles: group,
            quarter_index_starts: meta.quarter_index_starts,
            anchors: meta.building_anchors,
            model_ranges: meta.model_ranges,
            is_flat: meta.is_flat,
            roofs: Arc::new(roofs),
            buffer,
        })
    }

    /// The tile of its bytes, as a thread of the store makes it.
    fn load(&self, parser: &BuildingTileParser, bytes: &dyn TileBytes, tile: Tile, data: &[u8], limits: &ModelPartLimits) -> Loaded<BuildingTileContents> {
        let ReadTile { buildings, models, parts } = match read(parser, tile, data, limits) {
            Ok(ReadTile { buildings: None, models: None, .. }) => return Loaded::Empty,
            Ok(read) => read,
            Err(error) => {
                // The bytes may be a kept file cut short: without it the source is read again.
                bytes.discard(tile);
                log::warn!("building tile {}/{}/{} cannot be read ({error}). Its buildings and its models are not drawn.", tile.z, tile.x, tile.y);
                return Loaded::Unreadable;
            }
        };
        let buildings = buildings.map(|prepared| self.make(tile, prepared)).transpose();
        let models = models.map(|models| ModelTileMesh::new(&self.device, tile, models, parts, &self.parts)).transpose().map_err(|error| error.to_string());
        match buildings.and_then(|buildings| Ok((buildings, models?))) {
            Ok((buildings, models)) => {
                // The memory budget holds both.
                let cost = buildings.as_ref().map_or(0, |buildings| buildings.buffer.size()) + models.as_ref().map_or(0, ModelTileMesh::cost);
                Loaded::Mesh { mesh: BuildingTileContents { buildings: buildings.map(Arc::new), models: models.map(Arc::new) }, cost }
            }
            Err(why) => {
                log::warn!("building tile {}/{}/{} was not put on the GPU: {why}", tile.z, tile.x, tile.y);
                Loaded::Failed { retry_after: None }
            }
        }
    }
}

/// What the building tiles did in the last frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BuildingTileStats {
    /// The tiles whose buildings draw, a world copy each.
    pub drawn: usize,
    /// The wanted tiles on their way.
    pub pending: usize,
}

/// The map's building tiles: their source, their store and which of them draw.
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
    /// The building tiles the app gave the map (`MapEngine::set_local_tiles`).
    local: LocalTiles,
    /// The squares the last frame drew, for what stands in for a tile on its way.
    shown: HashSet<Slot>,
    /// The squares over the ground in view the last frame wanted (`pyramid::squares`).
    wanted: Vec<Slot>,
    stats: BuildingTileStats,
}

fn parser(style: &ProtomapsBasemapMapStyle) -> BuildingTileParser {
    BuildingTileParser::new(MapStyleRuntime::new(&AnyMapStyle::new(style)))
}

impl BuildingTiles {
    pub fn new(maker: BuildingTileMaker, style: &ProtomapsBasemapMapStyle, settings: &BuildingTilesSettings, cache_dir: Option<PathBuf>, clears_disk: bool) -> BuildingTiles {
        let mut tiles = BuildingTiles { maker, parser: parser(style), cache_dir, clears_disk, settings: settings.clone(), source: None, store: None, local: LocalTiles::default(), shown: HashSet::new(), wanted: Vec::new(), stats: BuildingTileStats::default() };
        tiles.remake_source();
        tiles
    }

    /// Takes new settings. Another source or another disk quota is another
    /// store, whose tiles come in over the ones drawn. Other headers alone
    /// ask the same source again, as `refresh` does. No source takes the
    /// buildings off the map, and the models with them. Other limits of a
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
        if let (Some(source), Some(store)) = (&self.source, &mut self.store) {
            store.set_cost_limit(settings.memory_budget_in_bytes);
            if held.request_headers != settings.request_headers {
                let headed = settings.source.as_ref().map(|location| Arc::new(VersionedTileSource::new(KIND, location, &settings.request_headers, self.cache_dir.as_deref(), settings.disk_cache_size_in_bytes, false)));
                if let Some(headed) = headed {
                    *source.write().expect("the tiles' source") = headed;
                    store.refresh();
                }
            }
        }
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

    /// The tiles the app gives in place of the source's, read by the loads from now on.
    pub fn set_local_tiles(&mut self, local: LocalTiles) {
        self.local = local;
        self.remake_store();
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
        let Some(source) = &self.source else {
            self.shown.clear();
            return;
        };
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

    /// The frame's building tiles over the map's `targets`, nearest first:
    /// asks for the ones in view and places what is in. Where the map draws
    /// the models it wants the tiles next to those too: a model reaches over
    /// its tile's edge, and its shadow further still. `view` is the frame's, whose
    /// finest targets the map stretches under a closer camera, and `distance`
    /// how the tiles get coarser far from the eye. None off the flat map.
    pub fn place(&mut self, targets: &[Slot], view: &View, camera_zoom: f64, distance: &Distance, on_flat_map: bool, draws_models: bool) -> Vec<PlacedBuildings> {
        self.stats = BuildingTileStats::default();
        let Some(store) = &mut self.store else { return Vec::new() };
        let now = Instant::now();
        store.take_landed(now);
        let zooms = COARSEST_ZOOM..=DEEPEST_ZOOM;
        self.wanted = if on_flat_map { pyramid::squares(targets, view.target_zoom, camera_zoom, &zooms, distance, &self.wanted) } else { Vec::new() };
        let mut wanted = self.wanted.clone();
        if draws_models {
            // They end with the last ring that has building tiles.
            let [center_x, center_y] = view.center_in_tiles.map(|place| place.floor() as i32);
            wanted.extend(pyramid::neighbours(&self.wanted, view.target_zoom, (center_x, center_y), versioned_tiles::reach(&zooms, &view.content.bands)));
        }
        let (placed, pending) = place(store, &mut self.shown, &wanted, now);
        store.evict();
        self.stats = BuildingTileStats { drawn: placed.iter().filter(|(_, tile)| tile.buildings.is_some()).count(), pending };
        placed
    }

    pub fn stats(&self) -> BuildingTileStats {
        self.stats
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

/// A frame's draws out of `store`: the `wanted` squares that are in, and
/// what stands in for the ones that are not. Also how many are on their way.
fn place<M: Send + Sync + 'static>(store: &mut VersionedTileStore<M>, shown: &mut HashSet<Slot>, wanted: &[Slot], now: Instant) -> (Vec<(BuildingPlacement, Arc<M>)>, usize) {
    let mut seen = HashSet::new();
    let tiles: Vec<Tile> = wanted.iter().map(|square| square.tile).filter(|tile| seen.insert(*tile)).collect();
    let (mut ready, mut pending) = (HashMap::new(), HashSet::new());
    store.meshes(&tiles, now, &mut ready, &mut pending);
    let state = |tile: Tile| {
        if ready.contains_key(&tile) {
            TileState::Ready
        } else if store.is_known_empty(tile) {
            TileState::Empty
        } else {
            TileState::Absent
        }
    };
    let placements = coverage::placements(wanted, shown, &state, &|tile| store.is_resident(tile));
    shown.clear();
    shown.extend(placements.iter().map(|placement| placement.place_in));
    let placed = placements
        .into_iter()
        .filter_map(|placement| {
            let tile = placement.place_in.tile;
            // A tile standing in is held as a wanted one is.
            let mesh = ready.get(&tile).cloned().or_else(|| store.held_mesh(tile))?;
            Some((placement, mesh))
        })
        .collect();
    (placed, pending.len())
}

#[cfg(test)]
mod tests {
    use model_tile::building_tile::with_models;
    use tile_parse::tile::quarters;

    use super::*;
    use crate::versioned_tiles::store::Fetched;

    fn slot(z: i32, x: i32, y: i32) -> Slot {
        Slot { tile: Tile { z, x, y }, wrap: 0 }
    }

    /// A store whose tile is its zoom, with nothing in the tiles `is_empty` names and no answer for the ones `is_offline` does.
    fn store(is_empty: fn(Tile) -> bool, is_offline: fn(Tile) -> bool) -> VersionedTileStore<i32> {
        let fetcher = Arc::new(move |tile, _: Option<&crate::versioned_tiles::source::HeldTile>| if is_offline(tile) { Fetched::Failed { retry_after: None } } else if is_empty(tile) { Fetched::Empty } else { Fetched::Tile(Vec::new()) });
        VersionedTileStore::new(KIND, fetcher, Box::new(|tile, _| Loaded::Mesh { mesh: tile.z, cost: 1 }), 1 << 20)
    }

    fn settle(store: &mut VersionedTileStore<i32>, shown: &mut HashSet<Slot>, wanted: &[Slot], now: Instant) -> Vec<(BuildingPlacement, Arc<i32>)> {
        let mut placed = place(store, shown, wanted, now).0;
        let started = Instant::now();
        while store.loading() > 0 {
            assert!(started.elapsed() < Duration::from_secs(10), "the tiles never landed");
            std::thread::sleep(Duration::from_millis(1));
            store.take_landed(now);
            placed = place(store, shown, wanted, now).0;
        }
        placed
    }

    fn drawn(placed: &[(BuildingPlacement, Arc<i32>)]) -> Vec<(Slot, u8)> {
        placed.iter().map(|(placement, _)| (placement.place_in, placement.quarters)).collect()
    }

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

    #[test]
    fn the_layer_is_loaded_at_the_zooms_the_parser_reads() {
        assert_eq!(KIND.zooms, (COARSEST_ZOOM..=DEEPEST_ZOOM).collect::<Vec<_>>());
    }

    #[test]
    fn the_buildings_stay_while_the_camera_comes_in_and_pulls_back() {
        let now = Instant::now();
        let (mut store, mut shown) = (store(|_| false, |_| false), HashSet::new());
        let coarse = [slot(13, 10, 20)];
        assert_eq!(drawn(&settle(&mut store, &mut shown, &coarse, now)), [(slot(13, 10, 20), quarters::ALL)]);
        for (zoom, coarser) in [(14, slot(13, 10, 20)), (15, slot(14, 20, 40)), (16, slot(15, 40, 80))] {
            let fine = [slot(zoom, coarser.tile.x * 2, coarser.tile.y * 2), slot(zoom, coarser.tile.x * 2 + 1, coarser.tile.y * 2)];
            let (placed, pending) = place(&mut store, &mut shown, &fine, now);
            assert_eq!((drawn(&placed), pending), (vec![(coarser, 0b0011)], 2), "the coarser tile in the quarters on their way");
            let placed = settle(&mut store, &mut shown, &fine, now);
            assert_eq!(drawn(&placed), fine.iter().map(|square| (*square, quarters::ALL)).collect::<Vec<_>>());
        }
        // Out to a 14 that is not in: the 15s on screen stay.
        shown = [slot(15, 60, 60)].into();
        settle(&mut store, &mut shown, &[slot(15, 60, 60)], now);
        let (placed, _) = place(&mut store, &mut shown, &[slot(14, 30, 30)], now);
        assert_eq!(drawn(&placed), [(slot(15, 60, 60), quarters::ALL)]);
    }

    /// Where the rings meet, tiles of two zooms are wanted at once: each
    /// draws itself, and a coarser one stands in for both.
    #[test]
    fn wanted_tiles_of_two_zooms_draw_together() {
        let now = Instant::now();
        let (mut store, mut shown) = (store(|_| false, |_| false), HashSet::new());
        let coarser = slot(14, 20, 40);
        settle(&mut store, &mut shown, &[coarser], now);
        let mixed = [slot(16, 80, 160), slot(16, 81, 160), slot(16, 80, 161), slot(16, 81, 161), slot(15, 41, 80), slot(15, 40, 81), slot(15, 41, 81)];
        let (placed, pending) = place(&mut store, &mut shown, &mixed, now);
        assert_eq!((drawn(&placed), pending), (vec![(coarser, quarters::ALL)], mixed.len()));
        let placed = settle(&mut store, &mut shown, &mixed, now);
        assert_eq!(drawn(&placed), mixed.map(|square| (square, quarters::ALL)));
    }

    #[test]
    fn an_empty_tile_draws_nothing_and_has_no_stand_in() {
        let now = Instant::now();
        let (mut store, mut shown) = (store(|tile| tile.z == 14, |_| false), HashSet::new());
        settle(&mut store, &mut shown, &[slot(13, 10, 20)], now);
        assert!(settle(&mut store, &mut shown, &[slot(14, 20, 40)], now).is_empty());
        assert!(store.is_known_empty(slot(14, 20, 40).tile));
    }

    #[test]
    fn with_no_answer_the_coarser_buildings_stay_and_the_tile_waits_its_pause() {
        let now = Instant::now();
        let (mut store, mut shown) = (store(|_| false, |tile| tile.z == 14), HashSet::new());
        settle(&mut store, &mut shown, &[slot(13, 10, 20)], now);
        let placed = settle(&mut store, &mut shown, &[slot(14, 20, 40)], now);
        assert_eq!(drawn(&placed), [(slot(13, 10, 20), 0b0001)]);
        assert!(store.retry_after(now).is_some() && store.network_returned());
    }

    /// Two world copies of a tile are one load and two draws.
    #[test]
    fn a_tile_in_two_world_copies_is_asked_for_once() {
        let (mut store, mut shown) = (store(|_| false, |_| false), HashSet::new());
        let wanted = [slot(14, 1, 1), Slot { wrap: 1, ..slot(14, 1, 1) }];
        assert_eq!(place(&mut store, &mut shown, &wanted, Instant::now()).1, 1);
        assert_eq!(settle(&mut store, &mut shown, &wanted, Instant::now()).len(), 2);
    }
}
