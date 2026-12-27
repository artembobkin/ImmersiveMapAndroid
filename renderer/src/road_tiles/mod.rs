// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The roads as meshes (`roadArchive` of the style file), read by address
//! or from an archive and drawn (the web engine's
//! `RoadTileRenderSubsystem`): each frame names the road tiles in and round
//! the view, takes the ones the store has on the GPU, and draws each in the
//! scene models' layer, one draw a tile, under the depth, the light and the
//! shadows the buildings and the models draw under. The roads draw on the
//! flat map only.
//!
//! Which tiles those are follows the map's rings as the model tiles do, and
//! which draw while some are on their way is the same planner's answer
//! (`model_tiles::planner`): a tile on its way is drawn as the loaded tile
//! of another zoom over its ground, or not at all.
//!
//! The tiles a frame draws are named for the map's own flat roads
//! (`DrawnRoads::tiles`), which are left out inside those squares in the
//! same frame (`hidden_road_cells`). A tile that is not drawn (not loaded
//! yet, missing, unreadable, let go of, or the roads turned off) is not
//! named, and the flat roads draw there.
//!
//! An object of a drawn tile can stand in for buildings, a bridge's tower
//! for the box the map has there: its id is named for the buildings
//! (`DrawnRoads::stand_ins`), so a building that names it is left out of
//! the frame and casts nothing, the tile's shadow mesh casting in its
//! place. The building is back in the frame the tile is not drawn.
//!
//! A tile's shadow mesh casts into the light's windows, depth alone, in the
//! camera's view or not.
//!
//! The format, the layout for the GPU and the shader are the core's
//! (`road-tile`, `road-tile.wgsl`).

use std::collections::{BTreeSet, HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::ops::RangeInclusive;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ash::vk;
use map_camera::SurfaceMode;
use map_frame::planner::Slot;
use map_frame::pyramid::Distance;
use map_geo::matrix::{self, Mat4};
use road_tile::RoadTile;

use crate::frame::{FrameContext, RenderSubsystem};
use crate::model_tiles::planner::{self, Tile, TileState};
use crate::render_layer::{RenderLayer, RenderPassAvailability};
use crate::scene_models::math::Volume;
use crate::settings::RoadArchiveSettings;
use crate::tiles::archive::Archive;
use crate::tiles::buildings::{STANDING_DEPTH, STANDING_STENCIL};
use crate::tiles::pipelines::{globe_shader, stencil};
use crate::tiles::subsystem::{SharedCasters, SharedGroup};
use crate::versioned_tiles::source::{Location, TileBytes, VersionedTileSource};
use crate::versioned_tiles::store::{Fetched, Loaded, VersionedTileStore};
use crate::versioned_tiles::{Kind, tile_over};
use crate::vulkan::passes::{FramePass, Subpass};
use crate::vulkan::pipeline::{Color, Cull, VertexBuffer};
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Buffer, Device, Frame, Group, GroupLayout, Pass, Pipeline, PipelineDescription, Resource, VulkanError};

/// The zooms there are road tiles of, a pyramid over the same ground as the
/// model tiles', lighter in the coarser ones (the core's `COARSEST_ZOOM` and
/// `DEEPEST_ZOOM`). A camera closer than the deepest zoom sees the deepest
/// zoom's tiles, and one farther than the coarsest sees the map's own flat
/// roads.
pub const ZOOMS: RangeInclusive<i32> = road_tile::tile::COARSEST_ZOOM as i32..=road_tile::tile::DEEPEST_ZOOM as i32;

/// The coarsest zoom whose tiles hold every road of their square. A coarser
/// tile holds the bridges of its square alone, so the map's own flat roads
/// draw under it.
pub const EVERY_ROAD_ZOOM: i32 = road_tile::tile::EVERY_ROAD_ZOOM as i32;

/// The road tiles as they are loaded. An archive of them is read as one of model tiles is.
pub const KIND: Kind = Kind { name: "road tiles", folder: "immersivemap-road-tiles", layout: "v1", extension: "imrd", zooms: &[14, 15, 16], archive: Archive::of_model_tiles, loads: 4 };

/// What to check when the source does not answer.
const SOURCE_HINT: &str = "Check that roadArchive names the addresses or a PMTiles archive of road tiles.";

const SHADER: &str = "scene-models/shaders/road-tile.wgsl";

/// The bytes of a draw record, the shader's `RoadTileDraw`.
const DRAW_BYTES: usize = 80;

/// The colours a frame's roads draw with, the shader's `RoadStyle`: sixteen
/// materials, four paints and the light, four floats each.
const STYLE_MATERIALS: usize = 16;
const STYLE_PAINTS: usize = 4;
const STYLE_BYTES: usize = (STYLE_MATERIALS + STYLE_PAINTS + 1) * 16;

/// Every cell of a map tile: it draws no road.
pub const ALL_ROAD_CELLS: u32 = 0xffff;

/// What the frame's road tiles say to the map's tiles.
#[derive(Debug, Default, Clone)]
pub struct DrawnRoads {
    /// The road tiles the frame draws as meshes, each in its copy of the
    /// world: the map's own flat roads are left out inside their squares.
    pub tiles: Arc<Vec<Slot>>,
    /// The ids of the drawn tiles' objects that stand in for buildings: a
    /// building that names one is not drawn and casts nothing.
    pub stand_ins: Arc<BTreeSet<String>>,
}

/// Written by the road tiles, which update before the map's tiles, and read by these.
pub type SharedDrawnRoads = Arc<Mutex<DrawnRoads>>;

/// The cells of the map tile `source`, drawn in the copy `wrap` of the
/// world, that the road tiles of `drawn` with every road
/// (`EVERY_ROAD_ZOOM`) cover: the tile is four cells by four, and the cell `x` from the west and `y` from the north is the bit
/// `y * 4 + x` (tile.wgsl, `kTileRoadsHidden`).
///
/// A map tile inside a drawn road tile draws no road at all. One that road
/// tiles one or two zooms finer lie in leaves out their cells. A road tile
/// three zooms finer or more is smaller than a cell: the flat roads stay
/// under it.
pub fn hidden_road_cells(source: Tile, wrap: i32, drawn: &[Slot]) -> u32 {
    let mut cells = 0;
    for road in drawn.iter().filter(|road| road.wrap == wrap && road.tile.z >= EVERY_ROAD_ZOOM) {
        let tile = road.tile;
        if tile.z <= source.z {
            if tile_over(source, tile.z) == Some(tile) {
                return ALL_ROAD_CELLS;
            }
            continue;
        }
        let finer = tile.z - source.z;
        if finer > 2 || tile_over(tile, source.z) != Some(source) {
            continue;
        }
        // The road tile's square in cells of the map tile.
        let side = 4 >> finer;
        let (x, y) = ((tile.x - (source.x << finer)) * side, (tile.y - (source.y << finer)) * side);
        for cell_y in y..y + side {
            for cell_x in x..x + side {
                cells |= 1 << (cell_y * 4 + cell_x);
            }
        }
    }
    cells
}

/// A road tile on the GPU: its pieces, one for a tile sent bare and one for
/// each maker of a tile sent in pieces (`road_tile::pieces`), each drawn as
/// a tile of its own in the one square.
pub struct RoadTileMesh {
    tile: Tile,
    pieces: Vec<Piece>,
    /// The square's cells of the deepest zoom the pieces cover: the flat map draws no road of its own in them.
    cells: u16,
    /// The ids of the tile's objects that stand in for buildings.
    stand_in_ids: Vec<String>,
}

/// A piece of a road tile: the vertices and the indices of its one draw,
/// the paint table its fragments read what a deck is painted with from, and
/// its shadow mesh, if it casts.
struct Piece {
    vertices: Buffer,
    indices: Buffer,
    index_count: u32,
    /// Held for the group, which reads it.
    _paint: Buffer,
    paint_group: Group,
    shadow: Option<ShadowMesh>,
    /// Metres above the map's plane a stored height of 0 stands at, and of the piece's highest vertex.
    base_height: f64,
    top_height: f64,
}

/// The squares a drawn road tile holds every road of: the tile itself where
/// its pieces cover every cell of it, and otherwise its covered cells, each
/// a square of the deepest zoom. A tile of the bridges alone covers none.
pub fn covered_squares(tile: Tile, cells: u16) -> Vec<Tile> {
    let every = u32::try_from(tile.z).map_or(0, road_tile::pieces::every_cell);
    if every == 0 || cells & every == 0 {
        return Vec::new();
    }
    if cells & every == every {
        return vec![tile];
    }
    let deeper = (*ZOOMS.end() - tile.z).clamp(0, 2);
    let side = 1 << deeper;
    let mut squares = Vec::new();
    for y in 0..side {
        for x in 0..side {
            if cells & 1 << (y * side + x) != 0 {
                squares.push(Tile { z: tile.z + deeper, x: tile.x * side + x, y: tile.y * side + y });
            }
        }
    }
    squares
}

struct ShadowMesh {
    vertices: Buffer,
    indices: Buffer,
    index_count: u32,
}

fn index_bytes(indices: &[u32]) -> Vec<u8> {
    indices.iter().flat_map(|index| index.to_ne_bytes()).collect()
}

/// What a thread of the store makes a tile's mesh with.
struct Maker {
    device: Arc<Device>,
    paint: GroupLayout,
}

impl Maker {
    /// The mesh of a tile's bytes and the bytes it holds on the GPU, `None` for a tile with nothing to draw.
    fn mesh(&self, tile: Tile, bytes: &[u8]) -> Result<Option<(RoadTileMesh, u64)>, Result<String, VulkanError>> {
        let (Ok(zoom), Ok(x), Ok(y)) = (u32::try_from(tile.z), u32::try_from(tile.x), u32::try_from(tile.y)) else {
            return Err(Ok("no such tile".to_owned()));
        };
        let square = road_tile::gpu::prepare_square(bytes, zoom, x, y).map_err(|error| Ok(error.to_string()))?;
        let name = format!("road tile {}/{}/{}", tile.z, tile.x, tile.y);
        let buffer = |usage, contents: &[u8]| Buffer::with_contents(&self.device, &name, usage, contents).map_err(Err);
        let mut cost = 0;
        let mut pieces = Vec::new();
        let mut stand_in_ids: Vec<String> = Vec::new();
        for prepared in square.pieces {
            if prepared.vertices.is_empty() || prepared.indices.is_empty() {
                continue;
            }
            let indices = index_bytes(&prepared.indices);
            let mut paint: Vec<u8> = prepared.paint.iter().flat_map(|value| value.to_le_bytes()).collect();
            // Never empty: the fragment's table is bound whatever the piece holds.
            paint.resize(paint.len().max(16), 0);
            cost += prepared.vertices.len() + indices.len() + paint.len();
            let vertices = buffer(vk::BufferUsageFlags::VERTEX_BUFFER, &prepared.vertices)?;
            let index_buffer = buffer(vk::BufferUsageFlags::INDEX_BUFFER, &indices)?;
            let paint_buffer = buffer(vk::BufferUsageFlags::STORAGE_BUFFER, &paint)?;
            let paint_group = Group::new(&self.paint, &name, &[Resource::Buffer(&paint_buffer)]).map_err(Err)?;
            let shadow = if prepared.shadow_vertices.is_empty() || prepared.shadow_indices.is_empty() {
                None
            } else {
                let shadow_indices = index_bytes(&prepared.shadow_indices);
                cost += prepared.shadow_vertices.len() + shadow_indices.len();
                Some(ShadowMesh { vertices: buffer(vk::BufferUsageFlags::VERTEX_BUFFER, &prepared.shadow_vertices)?, indices: buffer(vk::BufferUsageFlags::INDEX_BUFFER, &shadow_indices)?, index_count: prepared.shadow_indices.len() as u32 })
            };
            for id in prepared.stand_in_ids {
                if !stand_in_ids.contains(&id) {
                    stand_in_ids.push(id);
                }
            }
            pieces.push(Piece {
                vertices,
                indices: index_buffer,
                index_count: prepared.indices.len() as u32,
                _paint: paint_buffer,
                paint_group,
                shadow,
                base_height: f64::from(prepared.base_height),
                top_height: f64::from(prepared.top_height),
            });
        }
        if pieces.is_empty() {
            return Ok(None);
        }
        let mesh = RoadTileMesh { tile, pieces, cells: square.cells, stand_in_ids };
        Ok(Some((mesh, cost as u64)))
    }

    /// The mesh of a tile's bytes, as a thread of the store makes it.
    fn load(&self, bytes: &dyn TileBytes, tile: Tile, data: &[u8]) -> Loaded<RoadTileMesh> {
        match self.mesh(tile, data) {
            Ok(Some((mesh, cost))) => Loaded::Mesh { mesh, cost },
            Ok(None) => Loaded::Empty,
            Err(Ok(why)) => {
                // The bytes may be a kept file cut short: without it the source is read again.
                bytes.discard(tile);
                log::warn!("road tile {}/{}/{} cannot be read ({why}). The map's own flat roads draw there. Check that the road tiles were baked for this version of the engine.", tile.z, tile.x, tile.y);
                Loaded::Unreadable
            }
            Err(Err(error)) => {
                log::warn!("road tile {}/{}/{} was not put on the GPU: {error}", tile.z, tile.x, tile.y);
                Loaded::Failed { retry_after: None }
            }
        }
    }
}

struct Pipelines {
    /// The roads in the world pass: opaque, the scene depth tested and
    /// written, the mark of what stands on the ground raised where they land.
    world: Pipeline,
    /// The shadow meshes into a window of the light: depth alone, both faces.
    caster: Pipeline,
}

impl Pipelines {
    #[allow(clippy::too_many_arguments)]
    fn new(device: &Arc<Device>, pass: &FramePass, caster_pass: &FramePass, standing_frame: &GroupLayout, draws: &GroupLayout, paint: &GroupLayout, style: &GroupLayout, nothing: &GroupLayout) -> Result<Pipelines, VulkanError> {
        let shader = Shader::new("road tiles", &globe_shader(SHADER, device.capabilities.clip_distances))?;
        // The 20 bytes of a vertex (`road_tile::gpu`): the place, the height
        // and the object as four shorts, the normal as two bytes on the
        // octahedron, then u and v.
        let vertex = VertexBuffer {
            stride: road_tile::gpu::VERTEX_STRIDE as u32,
            is_per_instance: false,
            attributes: &[(0, vk::Format::R16G16B16A16_UINT, 0), (1, vk::Format::R8G8_SNORM, 8), (2, vk::Format::R32G32_SFLOAT, 12)],
        };
        let world = PipelineDescription {
            name: "road tiles",
            shader: &shader,
            constants: &[],
            vertex: "roadTileVertex",
            fragment: "roadTileFragment",
            groups: &[standing_frame, draws, paint, style],
            buffers: &[vertex],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            // Wound counter-clockwise seen from outside, as the models are.
            cull: Cull::Clockwise,
            depth: STANDING_DEPTH,
            stencil: Some(STANDING_STENCIL),
            color: Color::Replaced,
            subpass: Subpass::World,
        };
        // A shadow vertex: the place and the height as the first three of four shorts.
        let shadow = VertexBuffer { stride: RoadTile::SHADOW_VERTEX_STRIDE as u32, is_per_instance: false, attributes: &[(0, vk::Format::R16G16B16A16_UINT, 0)] };
        let caster = PipelineDescription { name: "road tile casters", vertex: "roadTileShadowVertex", fragment: "", groups: &[nothing, draws], buffers: &[shadow], cull: Cull::None, stencil: None, color: Color::Kept, ..world };
        Ok(Pipelines { world: Pipeline::new(device, pass, &world)?, caster: Pipeline::new(device, caster_pass, &caster)? })
    }
}

/// What a frame's road tiles came to, for the diagnostics and the tests.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RoadTileStats {
    /// The tiles the frame asked the store for.
    pub wanted: usize,
    /// Of those, the ones on their way.
    pub pending: usize,
    /// The tiles the frame draws in the camera's view.
    pub drawn: usize,
    /// The bytes the loaded tiles hold on the GPU.
    pub resident_bytes: u64,
}

/// The source a store reads, and what it was made with: another of these is another store.
#[derive(Debug, Clone, PartialEq)]
struct StoreKey {
    location: Location,
    headers: Vec<(String, String)>,
    disk_bytes: u64,
}

impl StoreKey {
    /// What the settings ask for, `None` where they name no source or the roads are off.
    fn of(settings: &RoadArchiveSettings) -> Option<StoreKey> {
        let location = settings.source.clone().filter(|_| settings.is_enabled)?;
        Some(StoreKey { location, headers: settings.request_headers.clone(), disk_bytes: settings.disk_cache_size_in_bytes })
    }
}

fn draws_of(device: &Arc<Device>, layout: &GroupLayout, records: usize) -> Result<(Buffer, Group), VulkanError> {
    let buffer = Buffer::per_frame(device, "road tile draws", vk::BufferUsageFlags::STORAGE_BUFFER, (records.max(32) * DRAW_BYTES) as u64)?;
    let group = Group::new(layout, "road tile draws", &[Resource::Buffer(&buffer)])?;
    Ok((buffer, group))
}

/// One draw's record: the matrix, and no depth bias.
fn push_record(records: &mut Vec<u8>, model: &Mat4) -> u32 {
    let record = (records.len() / DRAW_BYTES) as u32;
    for value in model {
        records.extend_from_slice(&(*value as f32).to_le_bytes());
    }
    records.extend_from_slice(&[0; 16]);
    record
}

/// The latitude, in radians, of the middle of a tile.
fn tile_middle_latitude(tile: Tile) -> f64 {
    (std::f64::consts::PI * (1.0 - 2.0 * (f64::from(tile.y) + 0.5) / 2f64.powi(tile.z))).sinh().atan()
}

/// Where a road tile stands in the frame's flat world.
pub struct Placement {
    /// A place in steps of the tile's grid, x east and y north, and a
    /// height in centimetres over `base_height` metres, into the world.
    pub model: Mat4,
    /// The tile's south-west corner and its side.
    pub origin: [f64; 2],
    pub size: f64,
    pub units_per_metre: f64,
}

pub fn placement(flat: &map_geo::FlatRenderState, tile: Tile, wrap: i32, base_height: f64) -> Placement {
    let [x, y, size] = flat.tile_origin_and_size(tile.x, tile.y, tile.z, wrap);
    let units_per_metre = map_geo::projection::world_units_per_meter(tile_middle_latitude(tile), flat.render_map_size);
    let step = size / f64::from(RoadTile::GRID_TILE);
    let lead = f64::from(RoadTile::GRID_ORIGIN) * step;
    let model = [step, 0.0, 0.0, 0.0, 0.0, step, 0.0, 0.0, 0.0, 0.0, units_per_metre / 100.0, 0.0, x - lead, y - lead, base_height * units_per_metre, 1.0];
    Placement { model, origin: [x, y], size, units_per_metre }
}

/// The frame's colours: the settings' materials and paints by their codes,
/// and `light`, what the night leaves of the models' walls. A code past the
/// ones there are draws as the first of its kind.
fn style_bytes(settings: &RoadArchiveSettings, light: [f32; 3]) -> [u8; STYLE_BYTES] {
    let mut bytes = [0; STYLE_BYTES];
    let materials = (0..STYLE_MATERIALS).map(|code| settings.materials[if code < settings.materials.len() { code } else { 0 }]);
    let paints = (0..STYLE_PAINTS).map(|code| settings.paints[if code < settings.paints.len() { code } else { 0 }]);
    for (colour, place) in materials.chain(paints).chain([light]).zip(bytes.as_chunks_mut::<16>().0) {
        for (value, place) in [colour[0], colour[1], colour[2], 1.0].iter().zip(place.as_chunks_mut::<4>().0) {
            *place = value.to_le_bytes();
        }
    }
    bytes
}

/// What a frame's wanted tiles are a function of: with the same the last frame's stand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct WantedOf {
    /// Whether the roads draw at all: on the flat map, from their zoom on.
    draws: bool,
    coverage_version: u32,
    /// The zoom of the frame's finest map tiles.
    base_zoom: i32,
    /// The map tile the camera looks at, and how far round it the roads lie.
    center: (i32, i32),
    reach: Option<i32>,
    /// What the distances from the eye are read from, bit for bit.
    distance: [u64; 8],
}

/// A piece of a tile the frame draws in the camera's view: its mesh, the piece and its record.
type Item = (Arc<RoadTileMesh>, usize, u32);

/// The roads of the road tiles, drawn.
pub struct RoadTilesSubsystem {
    device: Arc<Device>,
    pipelines: Pipelines,
    paint_layout: GroupLayout,
    draws_layout: GroupLayout,
    draws: Buffer,
    draws_group: Group,
    /// The frame's colours (`RoadStyle`).
    style: Buffer,
    style_group: Group,
    standing: SharedGroup,
    /// Where the drawn tiles are named for the map's tiles.
    drawn_roads: SharedDrawnRoads,
    settings: RoadArchiveSettings,
    cache_dir: Option<PathBuf>,
    clears_disk: bool,
    /// The tiles' store, `None` for a map whose settings name no source of roads, or with the roads off.
    store: Option<(StoreKey, VersionedTileStore<RoadTileMesh>)>,
    /// What the store's threads read the tiles from: another in its place for other headers.
    bytes: Arc<std::sync::RwLock<Arc<dyn TileBytes>>>,
    /// The tiles the last frame drew, which stay on screen while the tiles in their place load.
    shown: HashSet<Slot>,
    /// The tiles the frame wants, and what they were worked out from.
    wanted: Vec<Slot>,
    wanted_tiles: Vec<Tile>,
    wanted_of: Option<WantedOf>,
    states: HashMap<Tile, TileState>,
    ready: HashMap<Tile, Arc<RoadTileMesh>>,
    pending: HashSet<Tile>,
    records: Vec<u8>,
    items: Vec<Item>,
    /// Where the frame says what the roads cast, for the light's windows to be drawn by.
    casters: SharedCasters,
    /// The tiles whose shadow meshes cast, a window of the light after another.
    caster_items: [Vec<Item>; 2],
    /// What tells a window's casters from others (`OtherCasters::contents`).
    caster_contents: [u64; 2],
    stats: RoadTileStats,
}

/// The source of a subsystem that has no store yet.
struct NoTiles;

impl TileBytes for NoTiles {
    fn tile(&self, _: Tile) -> Result<crate::versioned_tiles::source::Outcome, crate::tiles::archive::ArchiveError> {
        Ok(crate::versioned_tiles::source::Outcome::ZoomMissing)
    }
}

impl RoadTilesSubsystem {
    /// `standing` is the frame the buildings are drawn by, `drawn_roads`
    /// where the drawn tiles are named for the map's tiles, and `cache_dir`
    /// the host's folder for what is kept on disk.
    #[allow(clippy::too_many_arguments)]
    pub fn new(device: &Arc<Device>, pass: &FramePass, caster_pass: &FramePass, casters: SharedCasters, standing: (GroupLayout, SharedGroup), drawn_roads: SharedDrawnRoads, settings: &RoadArchiveSettings, cache_dir: Option<PathBuf>, clears_disk: bool) -> Result<RoadTilesSubsystem, VulkanError> {
        let draws_layout = GroupLayout::new(device, "road tile draws", &[Binding::Storage])?;
        let paint_layout = GroupLayout::new(device, "road tile paint", &[Binding::Storage])?;
        let style_layout = GroupLayout::new(device, "road style", &[Binding::Uniform])?;
        let nothing_layout = GroupLayout::new(device, "nothing", &[])?;
        let pipelines = Pipelines::new(device, pass, caster_pass, &standing.0, &draws_layout, &paint_layout, &style_layout, &nothing_layout)?;
        let style = Buffer::per_frame(device, "road style", vk::BufferUsageFlags::UNIFORM_BUFFER, STYLE_BYTES as u64)?;
        let style_group = Group::new(&style_layout, "road style", &[Resource::Buffer(&style)])?;
        let (draws, draws_group) = draws_of(device, &draws_layout, 32)?;
        let mut subsystem = RoadTilesSubsystem {
            device: device.clone(),
            pipelines,
            paint_layout,
            draws_layout,
            draws,
            draws_group,
            style,
            style_group,
            standing: standing.1,
            drawn_roads,
            settings: settings.clone(),
            cache_dir,
            clears_disk,
            store: None,
            bytes: Arc::new(std::sync::RwLock::new(Arc::new(NoTiles))),
            shown: HashSet::new(),
            wanted: Vec::new(),
            wanted_tiles: Vec::new(),
            wanted_of: None,
            states: HashMap::new(),
            ready: HashMap::new(),
            pending: HashSet::new(),
            records: Vec::new(),
            items: Vec::new(),
            casters,
            caster_items: [Vec::new(), Vec::new()],
            caster_contents: [0; 2],
            stats: RoadTileStats::default(),
        };
        subsystem.remake_store();
        Ok(subsystem)
    }

    /// Takes new settings. Another source or another disk quota is another
    /// store, and the tiles load again. Other headers alone ask the same
    /// source again, the tiles drawn staying meanwhile. The roads turned
    /// off let go of the tiles. The rest applies to the open map.
    pub fn set_settings(&mut self, settings: &RoadArchiveSettings) {
        if self.settings == *settings {
            return;
        }
        self.settings = settings.clone();
        if let (Some(key), Some((held, store))) = (StoreKey::of(&self.settings), &mut self.store)
            && (&held.location, held.disk_bytes) == (&key.location, key.disk_bytes)
            && held.headers != key.headers
        {
            let source = VersionedTileSource::new(KIND, &key.location, &key.headers, self.cache_dir.as_deref(), key.disk_bytes, false);
            *self.bytes.write().expect("the tiles' source") = Arc::new(source);
            *held = key;
            store.set_cost_limit(self.settings.memory_budget_in_bytes);
            store.refresh();
            return;
        }
        self.remake_store();
    }

    fn remake_store(&mut self) {
        match (StoreKey::of(&self.settings), &mut self.store) {
            (Some(key), Some((held, store))) if *held == key => store.set_cost_limit(self.settings.memory_budget_in_bytes),
            (Some(key), _) => {
                let source: Arc<dyn TileBytes> = Arc::new(VersionedTileSource::new(KIND, &key.location, &key.headers, self.cache_dir.as_deref(), key.disk_bytes, self.clears_disk));
                let maker = Maker { device: self.device.clone(), paint: self.paint_layout.clone() };
                self.bytes = Arc::new(std::sync::RwLock::new(source));
                let (fetched, read) = (self.bytes.clone(), self.bytes.clone());
                let source = |bytes: &std::sync::RwLock<Arc<dyn TileBytes>>| bytes.read().expect("the tiles' source").clone();
                let fetcher = move |tile, held: Option<&_>| Fetched::from(source(&fetched).as_ref(), tile, held, KIND, SOURCE_HINT);
                let store = VersionedTileStore::new(KIND, Arc::new(fetcher), Box::new(move |tile, data| maker.load(source(&read).as_ref(), tile, data)), self.settings.memory_budget_in_bytes);
                self.store = Some((key, store));
                self.forget_plan();
            }
            (None, _) => {
                self.store = None;
                self.forget_plan();
            }
        }
    }

    /// Starts the frame's tiles over: another store holds other tiles.
    fn forget_plan(&mut self) {
        self.shown.clear();
        self.wanted.clear();
        self.wanted_tiles.clear();
        self.wanted_of = None;
    }

    /// Whether tiles are on their way.
    pub fn is_loading(&self) -> bool {
        self.store.as_ref().is_some_and(|(_, store)| store.loading() > 0)
    }

    /// The wanted tiles that are not in yet.
    pub fn pending(&self) -> usize {
        self.stats.pending
    }

    pub fn stats(&self) -> RoadTileStats {
        self.stats
    }

    /// How long until a wanted tile that could not be fetched may be asked for again.
    pub fn retry_after(&self) -> Option<Duration> {
        self.store.as_ref().and_then(|(_, store)| store.retry_after(Instant::now()))
    }

    /// The network is back: the tiles waiting out a pause are asked for by the next frame.
    pub fn network_returned(&mut self) -> bool {
        self.store.as_mut().is_some_and(|(_, store)| store.network_returned())
    }

    /// Lets go of the tiles the last frame did not want: the system is short of memory.
    pub fn trim(&mut self) {
        if let Some((_, store)) = &mut self.store {
            store.trim();
        }
    }

    /// Names the frame's drawn tiles and their stand-ins for the map's
    /// tiles, the handles left as they are while the same ones draw: what
    /// reads them compares the handle first.
    fn publish(drawn_roads: &SharedDrawnRoads, tiles: Vec<Slot>, stand_ins: BTreeSet<String>) {
        let mut shared = drawn_roads.lock().expect("the drawn roads");
        if *shared.tiles != tiles {
            shared.tiles = Arc::new(tiles);
        }
        if *shared.stand_ins != stand_ins {
            shared.stand_ins = Arc::new(stand_ins);
        }
    }

    fn record(&mut self, context: &FrameContext) {
        self.records.clear();
        self.items.clear();
        self.caster_items.iter_mut().for_each(Vec::clear);
        self.caster_contents = [0; 2];
        self.stats = RoadTileStats::default();
        let Some((_, store)) = &mut self.store else {
            Self::publish(&self.drawn_roads, Vec::new(), BTreeSet::new());
            return;
        };
        let view = context.view;
        let settings = &self.settings;
        let is_flat = view.presentation.surface_mode == SurfaceMode::Flat;
        let draws = settings.is_enabled && is_flat && context.planning_zoom >= settings.minimum_zoom;
        let now = Instant::now();
        store.take_landed(now);
        let [center_x, center_y] = view.center_in_tiles.map(|place| place.floor() as i32);
        let distance = Distance { eye: view.camera.eye, flat: view.presentation.flat, zoom_drop: settings.distance_zoom_drop, coarsest: *ZOOMS.start() };
        let ([eye_x, eye_y, eye_z], [pan_x, pan_y]) = (distance.eye, distance.flat.pan);
        let wanted_of = WantedOf {
            draws,
            coverage_version: view.content.coverage_version,
            base_zoom: view.target_zoom,
            center: (center_x, center_y),
            reach: planner::reach_of(&ZOOMS, &view.content.bands),
            distance: [eye_x, eye_y, eye_z, pan_x, pan_y, distance.flat.render_map_size, context.planning_zoom, distance.zoom_drop].map(f64::to_bits),
        };
        if self.wanted_of != Some(wanted_of) {
            self.wanted_of = Some(wanted_of);
            let last = std::mem::take(&mut self.wanted);
            // Below the roads' zoom nothing is loaded ahead.
            if draws {
                let targets: Vec<Slot> = view.content.targets.iter().map(|target| Slot { tile: Tile { z: target.tile.z, x: target.tile.x, y: target.tile.y }, wrap: target.tile.wrap }).collect();
                self.wanted = planner::wanted_tiles_of(&ZOOMS, &targets, wanted_of.base_zoom, context.planning_zoom, wanted_of.center, wanted_of.reach, &distance, &last);
            }
            self.wanted_tiles.clear();
            for wanted in &self.wanted {
                if !self.wanted_tiles.contains(&wanted.tile) {
                    self.wanted_tiles.push(wanted.tile);
                }
            }
        }
        self.ready.clear();
        self.pending.clear();
        store.meshes(&self.wanted_tiles, now, &mut self.ready, &mut self.pending);
        let (ready, pending) = (&mut self.ready, &self.pending);
        let mut planned: Vec<Slot> = Vec::new();
        if !self.wanted.is_empty() {
            self.states.clear();
            self.states.extend(self.wanted_tiles.iter().map(|tile| (*tile, if ready.contains_key(tile) { TileState::Ready } else if pending.contains(tile) { TileState::Pending } else { TileState::Absent })));
            let states = &self.states;
            planned = planner::plan_of(&ZOOMS, &self.wanted, |tile| states.get(&tile).copied().unwrap_or(TileState::Absent), |tile| store.is_resident(tile), &self.shown);
        }
        self.shown.clear();
        self.shown.extend(&planned);
        // A tile standing in for a wanted one is held as a wanted one is.
        for slot in &planned {
            if !ready.contains_key(&slot.tile)
                && let Some(mesh) = store.held_mesh(slot.tile)
            {
                ready.insert(slot.tile, mesh);
            }
        }
        self.stats = RoadTileStats { wanted: self.wanted_tiles.len(), pending: self.pending.len(), drawn: 0, resident_bytes: 0 };
        let volume = Volume::new(&view.camera.projection_view);
        // The light's windows are the plane's.
        let shadows = context.shadows.filter(|_| is_flat);
        let lights = shadows.map(|shadows| [Some(&shadows.near), shadows.far.as_ref()]).unwrap_or([None, None]).map(|window| window.map(|window| (window.light_projection_view, Volume::new(&window.light_projection_view))));
        let mut caster_contents = [std::collections::hash_map::DefaultHasher::new(), std::collections::hash_map::DefaultHasher::new()];
        let mut drawn: Vec<Slot> = Vec::new();
        let mut stand_ins = BTreeSet::new();
        // A tile is named once in each copy of the world.
        let mut named = HashSet::new();
        for slot in &planned {
            let Some(mesh) = self.ready.get(&slot.tile) else { continue };
            if !named.insert(*slot) {
                continue;
            }
            // A drawn tile, in view or not, is named for the flat roads and the buildings.
            drawn.extend(covered_squares(mesh.tile, mesh.cells).into_iter().map(|tile| Slot { tile, wrap: slot.wrap }));
            stand_ins.extend(mesh.stand_in_ids.iter().cloned());
            for (index, piece) in mesh.pieces.iter().enumerate() {
                let placed = placement(&view.presentation.flat, mesh.tile, slot.wrap, piece.base_height);
                // The tile's square and the sixth of it the grid runs past every edge, from its lowest height to its highest.
                let (low, high) = (piece.base_height.min(0.0) * placed.units_per_metre, piece.top_height.max(0.0) * placed.units_per_metre);
                let reach = placed.size / 6.0;
                let half = [placed.size * 0.5 + reach, placed.size * 0.5 + reach, (high - low) * 0.5];
                let center = [placed.origin[0] + placed.size * 0.5, placed.origin[1] + placed.size * 0.5, (low + high) * 0.5];
                let radius = half.iter().map(|side| side * side).sum::<f64>().sqrt();
                if piece.shadow.is_some() {
                    for (window, light) in lights.iter().enumerate() {
                        let Some((light_projection_view, light_volume)) = light else { continue };
                        if !light_volume.holds_sphere(center, radius) {
                            continue;
                        }
                        let record = push_record(&mut self.records, &matrix::multiply(light_projection_view, &placed.model));
                        // What the piece casts on the map, whatever the camera does.
                        (Arc::as_ptr(mesh) as usize, index, slot.wrap).hash(&mut caster_contents[window]);
                        self.caster_items[window].push((mesh.clone(), index, record));
                    }
                }
                if !volume.holds_sphere(center, radius) {
                    continue;
                }
                let record = push_record(&mut self.records, &placed.model);
                self.items.push((mesh.clone(), index, record));
            }
        }
        for window in 0..2 {
            if !self.caster_items[window].is_empty() {
                self.caster_contents[window] = caster_contents[window].finish();
            }
        }
        store.evict();
        self.stats.drawn = self.items.len();
        self.stats.resident_bytes = store.resident_cost();
        // The frame's handles of the meshes go with it: a tile let go is freed.
        self.ready.clear();
        Self::publish(&self.drawn_roads, drawn, stand_ins);
    }

    /// The roads' shadows into a window of the light: their shadow meshes, depth alone.
    fn encode_casters(&self, pass: &mut Pass<'_>, window: usize) {
        let items = &self.caster_items[window];
        if items.is_empty() {
            return;
        }
        pass.set_pipeline(&self.pipelines.caster);
        pass.set_group(1, &self.draws_group);
        for (mesh, piece, record) in items {
            let Some(shadow) = &mesh.pieces[*piece].shadow else { continue };
            pass.set_vertex_buffer(0, &shadow.vertices, 0);
            pass.set_index_buffer(&shadow.indices, 0, vk::IndexType::UINT32);
            pass.draw_indexed(0..shadow.index_count, 0, *record..*record + 1);
        }
    }

    fn encode_tiles(&self, pass: &mut Pass<'_>) {
        if self.items.is_empty() {
            return;
        }
        let standing = self.standing.lock().expect("the standing frame");
        pass.set_pipeline(&self.pipelines.world);
        pass.set_group(0, &standing);
        pass.set_group(1, &self.draws_group);
        pass.set_group(3, &self.style_group);
        pass.set_stencil_reference(stencil::SURFACE_MASK_BIT);
        for (mesh, piece, record) in &self.items {
            let piece = &mesh.pieces[*piece];
            pass.set_group(2, &piece.paint_group);
            pass.set_vertex_buffer(0, &piece.vertices, 0);
            pass.set_index_buffer(&piece.indices, 0, vk::IndexType::UINT32);
            pass.draw_indexed(0..piece.index_count, 0, *record..*record + 1);
        }
    }
}

impl RenderSubsystem for RoadTilesSubsystem {
    fn name(&self) -> &'static str {
        "road tiles"
    }

    fn layers(&self) -> &'static [RenderLayer] {
        &[RenderLayer::ShadowCasters, RenderLayer::FarShadowCasters, RenderLayer::SceneModels]
    }

    fn update(&mut self, context: &FrameContext, frame: &Frame) -> Result<(), VulkanError> {
        self.record(context);
        {
            let mut casters = self.casters.lock().expect("the road tiles' casters");
            for window in 0..2 {
                casters.casts[window] = !self.caster_items[window].is_empty();
                casters.contents[window] = self.caster_contents[window];
            }
        }
        if self.records.is_empty() {
            return Ok(());
        }
        if self.records.len() as u64 > self.draws.size() {
            (self.draws, self.draws_group) = draws_of(&self.device, &self.draws_layout, (self.records.len() / DRAW_BYTES).next_power_of_two())?;
        }
        frame.write(&self.draws, 0, &self.records);
        // The night darkens the roads as it does the models' walls.
        let lighting = context.model_lighting.bytes();
        let light = [0, 4, 8].map(|at| f32::from_le_bytes([lighting[at], lighting[at + 1], lighting[at + 2], lighting[at + 3]]));
        frame.write(&self.style, 0, &style_bytes(&self.settings, light));
        Ok(())
    }

    fn contribute_availability(&self, availability: &mut RenderPassAvailability) {
        availability.scene_models_enabled |= !self.items.is_empty();
    }

    fn encode(&self, layer: RenderLayer, pass: &mut Pass<'_>, _context: &FrameContext) {
        match layer {
            RenderLayer::ShadowCasters => self.encode_casters(pass, 0),
            RenderLayer::FarShadowCasters => self.encode_casters(pass, 1),
            RenderLayer::SceneModels => self.encode_tiles(pass),
            _ => {}
        }
    }
}

impl Drop for RoadTilesSubsystem {
    /// The tiles go, with what they cast and what they hid of the map.
    fn drop(&mut self) {
        *self.casters.lock().expect("the road tiles' casters") = Default::default();
        *self.drawn_roads.lock().expect("the drawn roads") = DrawnRoads::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slot(z: i32, x: i32, y: i32) -> Slot {
        Slot { tile: Tile { z, x, y }, wrap: 0 }
    }

    #[test]
    fn a_map_tile_draws_no_flat_road_where_a_road_tile_is_drawn() {
        let source = Tile { z: 14, x: 8, y: 4 };
        assert_eq!(hidden_road_cells(source, 0, &[]), 0);
        // In a drawn road tile, its own or a coarser one, and not in another copy of the world.
        assert_eq!(hidden_road_cells(source, 0, &[slot(14, 8, 4)]), ALL_ROAD_CELLS);
        assert_eq!(hidden_road_cells(Tile { z: 15, x: 17, y: 9 }, 0, &[slot(14, 8, 4)]), ALL_ROAD_CELLS);
        assert_eq!(hidden_road_cells(source, 1, &[slot(14, 8, 4)]), 0);
        assert_eq!(hidden_road_cells(source, 0, &[slot(14, 9, 4)]), 0);
        // A road tile a zoom finer is a quarter of the cells, the north-west one the first two of the first two rows.
        assert_eq!(hidden_road_cells(source, 0, &[slot(15, 16, 8)]), 0b0011_0011);
        // Two zooms finer it is one cell, here the last of the last row.
        assert_eq!(hidden_road_cells(source, 0, &[slot(16, 35, 19)]), 1 << 15);
        // A tile in pieces hides in the cells its pieces cover, squares of the deepest zoom.
        assert_eq!(covered_squares(source, 0xffff), [source]);
        assert_eq!(covered_squares(source, 0b0010), [Tile { z: 16, x: 33, y: 16 }]);
        assert_eq!(covered_squares(Tile { z: 15, x: 16, y: 8 }, 0b0100), [Tile { z: 16, x: 32, y: 17 }]);
        assert!(covered_squares(Tile { z: 13, x: 4, y: 2 }, 0xffff).is_empty());
        assert_eq!(hidden_road_cells(source, 0, &[Slot { tile: Tile { z: 16, x: 33, y: 16 }, wrap: 0 }]), 0b0010);
        // Three zooms finer it is smaller than a cell.
        assert_eq!(hidden_road_cells(source, 0, &[slot(17, 64, 32)]), 0);
        // A tile of the bridges alone hides no flat road.
        assert_eq!(hidden_road_cells(source, 0, &[slot(13, 4, 2)]), 0);
        assert_eq!(hidden_road_cells(Tile { z: 13, x: 4, y: 2 }, 0, &[slot(13, 4, 2)]), 0);
    }

    #[test]
    fn the_style_holds_the_colours_by_their_codes() {
        let settings = crate::settings::MapSettings::day("en").road_archive;
        let bytes = style_bytes(&settings, [0.5, 0.25, 1.0]);
        let vector = |at: usize| [0, 4, 8, 12].map(|part| f32::from_le_bytes(bytes[at * 16 + part..at * 16 + part + 4].try_into().expect("four bytes")));
        let [r, g, b] = settings.materials[0];
        assert_eq!(vector(0), [r, g, b, 1.0]);
        // A code past the ones there are draws as the first of its kind.
        assert_eq!(vector(STYLE_MATERIALS - 1), [r, g, b, 1.0]);
        let [r, g, b] = settings.paints[1];
        assert_eq!(vector(STYLE_MATERIALS + 1), [r, g, b, 1.0]);
        assert_eq!(vector(STYLE_MATERIALS + STYLE_PAINTS), [0.5, 0.25, 1.0, 1.0]);
    }

    #[test]
    fn a_tile_stands_on_its_grid() {
        let flat = map_geo::FlatRenderState { pan: [0.0, 0.0], render_map_size: 4096.0 * 16384.0 };
        let tile = Tile { z: 14, x: 9904, y: 5120 };
        let placed = placement(&flat, tile, 0, 10.0);
        let [x, y, size] = flat.tile_origin_and_size(tile.x, tile.y, tile.z, 0);
        // The grid's origin step is the tile's south-west corner, and the tile is the grid's steps wide.
        let at = |step: f64| placed.model[12] + step * placed.model[0];
        assert!((at(f64::from(RoadTile::GRID_ORIGIN)) - x).abs() < 1e-6 && (at(f64::from(RoadTile::GRID_ORIGIN) + f64::from(RoadTile::GRID_TILE)) - (x + size)).abs() < 1e-6);
        assert!((placed.model[13] + f64::from(RoadTile::GRID_ORIGIN) * placed.model[5] - y).abs() < 1e-6);
        // A height is centimetres over the base.
        assert!((placed.model[14] - 10.0 * placed.units_per_metre).abs() < 1e-9 && (placed.model[10] * 100.0 - placed.units_per_metre).abs() < 1e-12);
    }
}
