// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The models of the map's buildings, drawn (the Swift engine's
//! `ModelTileRenderSubsystem`). They come in the building tiles, the models
//! of a place in the tile of the place (`tiles::building_tiles`), so they
//! have no source, no store and no planner of their own: a frame draws the
//! models of the building tiles it places (`FrameContext::buildings`), over
//! the same ground and in the same quarters. The settings say whether they
//! draw at all and how (`ModelArchiveSettings`).
//!
//! A tile's models are one mesh in the tile's space with its colours in its
//! vertices, so a tile is one draw under the matrix the map's own buildings
//! of that tile take, and the models lie on the flat map as the buildings
//! do. A tile at the view's edge draws the cells of its grid the camera may
//! see, and a tile standing in for finer ones the cells of the quarters still
//! its own (`cells`). Like the buildings, the models draw on the flat map
//! only, from the settings' zoom on, each tile coming up out of the ground.
//!
//! Far from the camera the building tiles are coarser and their models
//! lighter. Past the distance that wants models coarser than any there are,
//! none draws, and the buildings stand there as plain boxes.
//!
//! The models cast no shadow of their own: the map's buildings they stand in
//! for cast it, as plain boxes a fraction as heavy.
//!
//! A model hides the map's buildings that name it: the frame's drawn tiles
//! say the ids of their models (`SharedDrawnModels`), and the buildings'
//! drawer leaves those out of the same frame (`tiles::hidden_buildings`).
//! A tile coming up over standing buildings takes their height, so a model
//! never rises out of the middle of one (`tiles::buildings::SharedStanding`).
//!
//! The models the app has hidden by their ids
//! (`ModelTilesSubsystem::set_hidden_model_ids`) are left out of the
//! picture: a model is a range of its tile's indices, so the tile draws the
//! runs of the others, and nothing is loaded. The buildings of a tile's models stay left out for all of
//! them, the hidden ones too, since the app stands a model of its own there.
//! Those of a hidden model cast nothing either (`DrawnModels::hidden`).
//!
//! A tile may carry the parts its generated houses repeat, each shape once
//! and the places it stands at (`parts`). A house with parts draws by them,
//! a shape a draw at each of its placements, and its own piece of the tile's
//! mesh is left out. The frame has limits for them (`ModelPartLimits`): the
//! tiles past one keep those houses as the buildings' boxes, and the other
//! models of such a tile still draw.
//!
//! The shader is the core's `model-tile.wgsl`. The evening and the night are
//! a uniform of the frame (`lighting`): a change of the darkness loads nothing.
//! The materials of the walls and the roofs are one array of pictures every
//! tile shares (`surfaces`).

pub mod cells;
pub mod lighting;
pub mod parts;
pub mod surfaces;

use std::collections::{BTreeSet, HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, Weak};

use ash::vk;
use map_camera::SurfaceMode;
use map_frame::planner::Slot;
use map_frame::pyramid::{self, Distance};
use map_geo::matrix::{self, Mat4};
use model_tile::{CompactTile, TileCell};

use cells::Run;
use lighting::LIGHTING_BYTES;
use parts::{Candidate, InstanceMesh, PartLibrary, PartLoad, ReadParts};
use surfaces::ModelSurfaces;

use crate::frame::{FrameContext, RenderSubsystem};
use crate::render_layer::{RenderLayer, RenderPassAvailability};
use crate::scene_models::math::Volume;
use crate::settings::{ModelArchiveSettings, ModelPartLimits};
use crate::shadows::CasterHole;
use crate::tiles::buildings::{self, ExtrusionRise, STANDING_DEPTH, STANDING_STENCIL, SharedStanding};
use crate::tiles::pipelines::{globe_shader, stencil};
use crate::tiles::subsystem::{SharedCasters, SharedGroup};
use crate::versioned_tiles::{Tile, share_ground};
use crate::vulkan::passes::{FramePass, Subpass};
use crate::vulkan::pipeline::{Color, Cull, VertexBuffer};
use crate::vulkan::ring::FRAMES;
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Buffer, Device, Frame, Group, GroupLayout, Pass, Pipeline, PipelineDescription, Resource, VulkanError};

/// How many zooms past the coarsest model tiles the distance may want
/// before the models give way to the buildings' boxes: the coarsest models
/// still draw where they are up to twice too fine for the screen.
const ZOOMS_PAST_COARSEST_DRAWN: f64 = 1.0;

/// The coarsest zoom a building tile carries models at (the Swift
/// `ModelTileContents.zooms`): the buildings' own tiles start a zoom above.
pub const COARSEST_MODEL_ZOOM: i32 = 12;

/// The units of a tile's space along a side: the buildings' own.
const TILE_EXTENT: f64 = 4096.0;

/// The ids of the models of the frame's drawn tiles.
#[derive(Debug, Default, Clone)]
pub struct DrawnModels {
    /// All of them: the map's buildings they stand in for are not drawn.
    pub drawn: Arc<BTreeSet<String>>,
    /// The ones the app has hidden: their buildings cast no shadow either,
    /// since the app stands a model of its own there, which casts its own.
    pub hidden: Arc<BTreeSet<String>>,
}

/// Written by the model tiles, which update before the map's tiles, and read by these.
pub type SharedDrawnModels = Arc<Mutex<DrawnModels>>;

/// Puts another set of ids in place, or leaves the handle when the ids are the same: what reads it compares the handle first.
fn share(held: &mut Arc<BTreeSet<String>>, ids: BTreeSet<String>) {
    if **held != ids {
        *held = Arc::new(ids);
    }
}

/// The bytes of a draw record, the shader's `ModelTileDraw`.
pub const DRAW_BYTES: usize = 80;

const SHADER: &str = "scene-models/shaders/model-tile.wgsl";

/// The models of a building tile on the GPU: one vertex buffer and one index
/// buffer for every model of the tile, and one draw.
pub struct ModelTileMesh {
    pub tile: Tile,
    /// Every index of the tile, counted from its first vertex.
    index_count: u32,
    /// The grid's cells along the curve: the runs a part of the tile draws by.
    cells: Vec<TileCell>,
    /// The bounds of the whole tile, in tile space.
    bounds_minimum: [f32; 3],
    bounds_maximum: [f32; 3],
    /// The vertices' stored positions into tile space: the first matrix a vertex of the tile takes.
    position_matrix: Mat4,
    /// The ids of the tile's models, letter for letter as the buildings they stand in for name them.
    model_ids: BTreeSet<String>,
    /// The tile's models in the order of the index buffer, each with its
    /// run of it: what the frame leaves a hidden model out by.
    models: Vec<(String, Run)>,
    /// `None` for a tile whose every model draws by its parts.
    buffers: Option<(Buffer, Buffer)>,
    /// The meshes the tile's models cast their own shadows by, `None` for a tile none of whose models casts one.
    shadow: Option<ShadowMesh>,
    /// The parts its houses repeat (`parts`), `None` for a tile that draws them painted.
    instances: Option<InstanceMesh>,
    /// What the houses that came with parts cost, drawn by them or painted:
    /// what a frame weighs the tile by (`parts::past_the_frame`). `None`
    /// for a tile that came with none.
    part_load: Option<PartLoad>,
}

/// What puts the parts of a tile on the GPU: the layout of its placements
/// and the shapes of the tiles before it. One for a map.
#[derive(Clone)]
pub struct PartsMaker {
    pub layout: GroupLayout,
    pub library: Arc<PartLibrary>,
}

impl PartsMaker {
    pub fn new(device: &Arc<Device>) -> Result<PartsMaker, VulkanError> {
        Ok(PartsMaker { layout: parts::placements_layout(device)?, library: Arc::default() })
    }
}

/// The meshes the models of a tile cast their own shadows by
/// (`CompactTile::shadow_vertices`): a model that stands in for no building
/// (a monument, a bridge, a pier) has no building's box to cast for it.
/// Positions alone, eight bytes a vertex, and 32-bit indices counted from
/// the first.
struct ShadowMesh {
    /// `None` for a tile whose every caster casts by its parts.
    buffers: Option<(Buffer, Buffer)>,
    /// The models that cast, in the order of their runs.
    models: Vec<ShadowModel>,
    /// The runs of them all.
    runs: Vec<Run>,
}

/// A model that casts a shadow of its own.
#[derive(Debug, Clone, PartialEq)]
struct ShadowModel {
    id: String,
    /// Its run of the shadow indices.
    indices: Run,
    /// The first of its indices in the picture: what says which quarter of the tile it stands in.
    first_index: u32,
    /// Its box, in tile space.
    bounds_minimum: [f32; 3],
    bounds_maximum: [f32; 3],
}

impl ShadowModel {
    /// Whether the model's whole shadow falls in a hole of the shadow map's
    /// far window, of a tile placed at `origin` by `scale`. A model taller
    /// than the hole allows for may throw past it.
    fn is_inside(&self, hole: &CasterHole, origin: [f64; 2], scale: f64) -> bool {
        let at = |bounds: &[f32; 3]| [origin[0] + f64::from(bounds[0]) * scale, origin[1] + f64::from(bounds[1]) * scale];
        f64::from(self.bounds_maximum[2]) * scale <= hole.max_caster_height && hole.holds(at(&self.bounds_minimum), at(&self.bounds_maximum))
    }
}

/// The models of a tile that cast a shadow of their own, each with whole
/// triangles inside the tile's `index_count` shadow indices. A model is given
/// by its id, its first shadow index and its count of them, its box, and the
/// first of its indices in the picture.
fn shadow_ranges<'a>(models: impl Iterator<Item = (&'a str, usize, usize, [[f32; 3]; 2], usize)>, index_count: usize) -> Vec<ShadowModel> {
    let mut ranges: Vec<ShadowModel> = models
        .filter(|(_, first, count, _, _)| *count > 0 && first % 3 == 0 && count % 3 == 0 && first + count <= index_count)
        .map(|(id, first, count, [bounds_minimum, bounds_maximum], first_index)| ShadowModel { id: id.to_owned(), indices: first as u32..(first + count) as u32, first_index: first_index as u32, bounds_minimum, bounds_maximum })
        .collect();
    ranges.sort_by_key(|model| model.indices.start);
    ranges
}

/// The runs of the shadow meshes of the models `casts` takes, neighbours in one.
fn shadow_runs(models: &[ShadowModel], casts: impl Fn(&ShadowModel) -> bool) -> Vec<Run> {
    let mut runs = Vec::new();
    for model in models.iter().filter(|model| casts(model)) {
        cells::append(&mut runs, model.indices.clone());
    }
    runs
}

impl ModelTileMesh {
    /// Puts the models of a tile on the GPU, from any thread, and the
    /// parts that came with them (`ReadParts`). Parts the GPU does not take
    /// leave the houses painted.
    pub fn new(device: &Arc<Device>, tile: Tile, contents: CompactTile, parts: Option<ReadParts>, maker: &PartsMaker) -> Result<ModelTileMesh, VulkanError> {
        let bytes_of = |indices: &[u32]| indices.iter().flat_map(|index| index.to_ne_bytes()).collect::<Vec<u8>>();
        let name = format!("models of tile {}/{}/{}", tile.z, tile.x, tile.y);
        let vertices = |bytes: &[u8]| Buffer::with_contents(device, &name, vk::BufferUsageFlags::VERTEX_BUFFER, bytes);
        let indices = |indices: &[u32]| Buffer::with_contents(device, &name, vk::BufferUsageFlags::INDEX_BUFFER, &bytes_of(indices));
        let models = model_ranges(contents.models.iter().map(|model| (model.id.as_str(), model.first_index, model.index_count)));
        let shadow_models =
            shadow_ranges(contents.models.iter().map(|model| (model.id.as_str(), model.first_shadow_index, model.shadow_index_count, [model.bounds_minimum, model.bounds_maximum], model.first_index)), contents.shadow_indices.len());
        let (instances, part_load) = match parts {
            None => (None, None),
            Some(ReadParts { load, upload }) => {
                let made = upload.and_then(|(parts, storage)| {
                    InstanceMesh::new(device, &maker.layout, &maker.library, &name, &parts, &storage, contents.indices.len() as u32, contents.shadow_indices.len() as u32)
                        .inspect_err(|error| log::warn!("the parts of building tile {}/{}/{} were not put on the GPU ({error}). Its houses draw painted.", tile.z, tile.x, tile.y))
                        .ok()
                });
                let load = if made.is_some() { load } else { load.painted(&contents) };
                (made, Some(load))
            }
        };
        // What every model draws by its parts of is not kept twice.
        let draws_painted = instances.as_ref().is_none_or(|instances| !instances.ordinary.is_empty());
        let casts_painted = instances.as_ref().is_none_or(|instances| !instances.ordinary_shadows.is_empty());
        let shadow = if shadow_models.is_empty() {
            None
        } else {
            let runs = shadow_runs(&shadow_models, |_| true);
            Some(ShadowMesh { buffers: if casts_painted { Some((vertices(&contents.shadow_vertices)?, indices(&contents.shadow_indices)?)) } else { None }, models: shadow_models, runs })
        };
        Ok(ModelTileMesh {
            tile,
            index_count: contents.indices.len() as u32,
            bounds_minimum: contents.bounds_minimum,
            bounds_maximum: contents.bounds_maximum,
            position_matrix: contents.position_matrix().map(f64::from),
            model_ids: contents.models.iter().map(|model| model.id.clone()).collect(),
            models,
            buffers: if draws_painted { Some((vertices(&contents.vertices)?, indices(&contents.indices)?)) } else { None },
            shadow,
            instances,
            part_load,
            cells: contents.cells,
        })
    }

    /// The bytes it holds on the GPU. The shapes of its parts are counted
    /// in every tile that holds them.
    pub fn cost(&self) -> u64 {
        let of = |buffers: &Option<(Buffer, Buffer)>| buffers.as_ref().map_or(0, |(vertices, indices)| vertices.size() + indices.size());
        of(&self.buffers) + self.shadow.as_ref().map_or(0, |shadow| of(&shadow.buffers)) + self.instances.as_ref().map_or(0, |instances| instances.cost)
    }

    /// Whether its houses draw by their parts, for the tests.
    pub fn has_parts(&self) -> bool {
        self.instances.is_some()
    }

    /// The models whose parts a frame may leave out, when the tile came
    /// with parts: the ones a frame past its limits draws as the buildings' boxes.
    pub fn part_owners(&self) -> Option<&BTreeSet<String>> {
        self.part_load.as_ref().map(|load| &load.owners)
    }
}

struct Pipelines {
    standing: Pipeline,
    /// A tile coming up out of the ground: what is still below it is not drawn.
    rising: Pipeline,
    /// The shadow meshes into a window of the light: depth alone, with no fragment stage.
    caster: Pipeline,
    /// The same three of the parts (`parts`): a shape drawn at each of its placements.
    parts_standing: Pipeline,
    parts_rising: Pipeline,
    parts_caster: Pipeline,
}

impl Pipelines {
    #[allow(clippy::too_many_arguments)]
    fn new(device: &Arc<Device>, pass: &FramePass, caster_pass: &FramePass, standing_frame: &GroupLayout, draws: &GroupLayout, lighting: &GroupLayout, nothing: &GroupLayout, placements: &GroupLayout) -> Result<Pipelines, VulkanError> {
        let shader = Shader::new("model tiles", &globe_shader(SHADER, device.capabilities.clip_distances))?;
        // The 24 bytes of a vertex, as the shader reads them: the position in
        // three of four shorts, the normal in the fourth's place as two bytes
        // on the octahedron, the colour and the light, then the windows the
        // shader draws on a wall: where on the wall the vertex stands as two
        // shorts, the window and its glass. The last is the height of its
        // model, metres.
        let vertex = VertexBuffer {
            stride: CompactTile::VERTEX_STRIDE as u32,
            is_per_instance: false,
            attributes: &[
                (0, vk::Format::R16G16B16A16_UNORM, 0),
                (1, vk::Format::R8G8_SNORM, CompactTile::NORMAL_OFFSET as u32),
                (2, vk::Format::R8G8B8A8_UNORM, CompactTile::COLOUR_OFFSET as u32),
                (3, vk::Format::R16G16_UINT, CompactTile::WALL_OFFSET as u32),
                (4, vk::Format::R8G8B8A8_UINT, CompactTile::WINDOW_OFFSET as u32),
                (5, vk::Format::R16G16_UINT, CompactTile::HEIGHT_OFFSET as u32),
            ],
        };
        let standing = PipelineDescription {
            name: "model tiles",
            shader: &shader,
            // The fragment filters its daytime windows by how many of them a pixel holds.
            constants: &[("kAdaptiveWindowDetail", 1.0)],
            vertex: "compactModelTileVertex",
            fragment: "compactModelTileFragment",
            groups: &[standing_frame, draws, nothing, lighting],
            buffers: &[vertex],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            // The models are wound counter-clockwise seen from outside.
            cull: Cull::Clockwise,
            depth: STANDING_DEPTH,
            stencil: Some(STANDING_STENCIL),
            color: Color::Replaced,
            subpass: Subpass::World,
        };
        let rising = PipelineDescription { name: "model tiles rising", constants: &[("kModelTileClipsBelowGround", 1.0), ("kAdaptiveWindowDetail", 1.0)], ..standing };
        // The 24 bytes of a vertex of a part: its place in the part, metres,
        // its normal with how far it leans to the wall's in four bytes, and
        // where on its material it lies. The placements are no vertex
        // buffer: the shader reads them by the instance (`modelParts`).
        let stride = model_tile::instances::VERTEX_STRIDE as u32;
        let part = VertexBuffer { stride, is_per_instance: false, attributes: &[(0, vk::Format::R32G32B32_SFLOAT, 0), (1, vk::Format::R8G8B8A8_SNORM, 12), (2, vk::Format::R32G32_SFLOAT, 16)] };
        let parts_standing = PipelineDescription { name: "model tile parts", vertex: "instancedModelTileVertex", groups: &[standing_frame, draws, placements, lighting], buffers: &[part], ..standing };
        let parts_rising = PipelineDescription { name: "model tile parts rising", constants: rising.constants, ..parts_standing };
        let mut world = Pipeline::all(device, pass, &[standing, rising, parts_standing, parts_rising])?.into_iter();
        // A shadow vertex: the position in three of four shorts, and nothing else.
        let shadow = VertexBuffer { stride: CompactTile::SHADOW_VERTEX_STRIDE as u32, is_per_instance: false, attributes: &[(0, vk::Format::R16G16B16A16_UNORM, 0)] };
        let caster = PipelineDescription { name: "model tile casters", constants: &[], vertex: "modelTileShadowVertex", fragment: "", groups: &[nothing, draws], buffers: &[shadow], cull: Cull::None, stencil: None, color: Color::Kept, ..standing };
        // A part casts by its own shape, its place alone read of each vertex.
        let part_shadow = VertexBuffer { stride, is_per_instance: false, attributes: &[(0, vk::Format::R32G32B32_SFLOAT, 0)] };
        let parts_caster = PipelineDescription { name: "model tile part casters", vertex: "instancedModelTileShadowVertex", groups: &[nothing, draws, placements], buffers: &[part_shadow], ..caster };
        let mut casters = Pipeline::all(device, caster_pass, &[caster, parts_caster])?.into_iter();
        let mut next = || world.next().expect("four pipelines");
        let (standing, rising, parts_standing, parts_rising) = (next(), next(), next(), next());
        let mut next = || casters.next().expect("two pipelines");
        Ok(Pipelines { standing, rising, parts_standing, parts_rising, caster: next(), parts_caster: next() })
    }
}

/// The models as runs of the index buffer, in its order. A model is given by its id, its first index and its index count.
fn model_ranges<'a>(models: impl Iterator<Item = (&'a str, usize, usize)>) -> Vec<(String, Run)> {
    let mut ranges: Vec<(String, Run)> = models.map(|(id, first, count)| (id.to_owned(), first as u32..(first + count) as u32)).collect();
    ranges.sort_by_key(|(_, run)| run.start);
    ranges
}

/// The runs of the models `keeps` takes, in the order of `models`, a model after another in one run.
fn runs_of(models: &[(String, Run)], keeps: impl Fn(&String) -> bool) -> Vec<Run> {
    let mut runs = Vec::new();
    for (_, run) in models.iter().filter(|(id, _)| keeps(id)) {
        cells::append(&mut runs, run.clone());
    }
    runs
}

/// What is left of a tile without its hidden models, `None` for a tile that holds none of them.
type Cut = Option<Arc<[Run]>>;

/// A tile the frame draws: its mesh, its record, whether it is still coming
/// up, the runs of its own indices, one for a tile in view whole, and the
/// draws of its parts.
struct Item {
    mesh: Arc<ModelTileMesh>,
    record: u32,
    is_rising: bool,
    runs: Vec<Run>,
    parts: Arc<[parts::Batch]>,
}

/// A standing tile whose models cast shadows of their own into a window of
/// the light: its mesh, its record under the window's light, the runs of
/// its shadow indices and the draws of its parts that cast.
struct CasterItem {
    mesh: Arc<ModelTileMesh>,
    record: u32,
    runs: Vec<Run>,
    parts: Arc<[parts::Batch]>,
}

/// The draws of a tile: the runs of its own mesh, without the models that
/// draw by their parts, and the draws of the parts of the models in `runs`.
/// `whole` are the runs of every model of the pass.
fn draws_of_runs(instances: Option<&InstanceMesh>, runs: Vec<Run>, whole: &[Run], shadow: bool) -> (Vec<Run>, Arc<[parts::Batch]>) {
    let Some(instances) = instances.filter(|instances| !shadow || instances.casts()) else { return (runs, Arc::default()) };
    let batches = instances.batches((runs != whole).then_some(&runs[..]), shadow);
    (cells::intersection(&runs, if shadow { &instances.ordinary_shadows } else { &instances.ordinary }), batches)
}

/// The first instance of a draw of parts: the shader reads the draw's
/// record and the placement of one number, the record's times the tile's
/// placements and the placement's. `None` past what the number holds.
fn first_instance(record: u32, placement_count: u32, first: u32) -> Option<u32> {
    record.checked_mul(placement_count)?.checked_add(first)
}

/// What a frame's models came to, for the app, the diagnostics and the tests.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ModelTileStats {
    /// The tiles whose models stand in the frame, in view or not.
    pub standing: usize,
    /// Of those, the ones in view, which it draws.
    pub drawn: usize,
    /// The draws they take: one a tile in view whole, and one a shape of its parts.
    pub draw_calls: usize,
    /// The tiles whose houses draw by their parts.
    pub with_parts: usize,
    /// The tiles whose houses with parts stand as the buildings' boxes: past
    /// the limits of a frame, or coarser than the camera's zoom (`ModelPartLimits`).
    pub past_part_limits: usize,
}

fn draws_of(device: &Arc<Device>, layout: &GroupLayout, records: usize) -> Result<(Buffer, Group), VulkanError> {
    let buffer = Buffer::per_frame(device, "model tile draws", vk::BufferUsageFlags::STORAGE_BUFFER, (records.max(32) * DRAW_BYTES) as u64)?;
    let group = Group::new(layout, "model tile draws", &[Resource::Buffer(&buffer)])?;
    Ok((buffer, group))
}

fn push_record(records: &mut Vec<u8>, model: &Mat4, depth_bias: f32) {
    for value in model {
        records.extend_from_slice(&(*value as f32).to_le_bytes());
    }
    for value in [depth_bias, 0.0, 0.0, 0.0] {
        records.extend_from_slice(&value.to_le_bytes());
    }
}

/// Where a model tile stands in the frame's flat world: the matrix of its
/// space into the world, the one the map's own buildings of the tile take,
/// and the world units a unit of tile space takes.
pub fn placement(flat: &map_geo::FlatRenderState, tile: Tile, wrap: i32) -> (Mat4, f64) {
    let [x, y, size] = flat.tile_origin_and_size(tile.x, tile.y, tile.z, wrap);
    let scale = size / TILE_EXTENT;
    ([scale, 0.0, 0.0, 0.0, 0.0, scale, 0.0, 0.0, 0.0, 0.0, scale, 0.0, x, y, 0.0, 1.0], scale)
}
/// The models of the building tiles, drawn.
pub struct ModelTilesSubsystem {
    device: Arc<Device>,
    pipelines: Pipelines,
    draws_layout: GroupLayout,
    draws: Buffer,
    draws_group: Group,
    /// In the place of the textures, which these models have none of.
    nothing: Group,
    /// The frame's darkness and lights (`ModelTileLightingUniform`), with the materials every tile shares.
    lighting: Buffer,
    lighting_group: Group,
    /// What a frame draws of the parts at the most (`ModelPartLimits::frame_triangles` and the two beside it).
    part_limits: ModelPartLimits,
    written: [u64; FRAMES],
    standing: SharedGroup,
    /// Where the drawn tiles name their models.
    drawn_models: SharedDrawnModels,
    /// The map's buildings as the last frame stood them.
    standing_buildings: SharedStanding,
    settings: ModelArchiveSettings,
    rise_seconds: f64,
    rise: ExtrusionRise<Slot>,
    /// The tiles whose models the last frame stood: one of them is not given
    /// up at the edge of the distance the models draw to.
    shown: Vec<Slot>,
    records: Vec<u8>,
    items: Vec<Item>,
    /// Where the frame says what the models cast themselves, for the light's windows to be drawn by.
    casters: SharedCasters,
    /// The standing tiles whose models cast shadows of their own, a window
    /// of the light after another: the mesh, its record under the window's
    /// light, and the runs of its shadow indices.
    /// The last are the ground shade's, the models from straight above (`ground_shade`).
    caster_items: [Vec<CasterItem>; 3],
    /// What tells a window's casters from others (`OtherCasters::contents`).
    caster_contents: [u64; 3],
    /// The ids of the models the app has hidden (`set_hidden_model_ids`).
    hidden: Arc<BTreeSet<String>>,
    /// What is left of the drawn tiles that hold a hidden model, kept while
    /// the ids stay: `None` for a tile that holds none. A tile is known by
    /// its mesh, which the entry keeps from being another's address.
    /// With it whether the entry is of a frame that left the tile's parts
    /// out: the models that have parts are then cut out as the hidden are.
    cuts: HashMap<usize, (Weak<ModelTileMesh>, bool, Cut)>,
    stats: ModelTileStats,
}

impl ModelTilesSubsystem {
    /// `standing` is the frame the buildings are drawn by. `drawn_models` is where the drawn tiles name their models,
    /// whose buildings the map's tiles leave out, and `standing_buildings`
    /// where those tiles say which buildings stand.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &Arc<Device>,
        pass: &FramePass,
        caster_pass: &FramePass,
        casters: SharedCasters,
        standing: (GroupLayout, SharedGroup),
        drawn_models: SharedDrawnModels,
        standing_buildings: SharedStanding,
        settings: &ModelArchiveSettings,
        part_limits: ModelPartLimits,
        rise_seconds: f64,
    ) -> Result<ModelTilesSubsystem, VulkanError> {
        let draws_layout = GroupLayout::new(device, "model tile draws", &[Binding::Storage])?;
        let lighting_layout = GroupLayout::new(device, "model tile lighting", &[Binding::Uniform, Binding::Image, Binding::Sampler])?;
        let nothing_layout = GroupLayout::new(device, "nothing", &[])?;
        let nothing = Group::new(&nothing_layout, "nothing", &[])?;
        // As the tiles' own (`PartsMaker`): two layouts of the same places are one to a pipeline.
        let placements_layout = parts::placements_layout(device)?;
        let pipelines = Pipelines::new(device, pass, caster_pass, &standing.0, &draws_layout, &lighting_layout, &nothing_layout, &placements_layout)?;
        let lighting = Buffer::per_frame(device, "model tile lighting", vk::BufferUsageFlags::UNIFORM_BUFFER, LIGHTING_BYTES as u64)?;
        let surfaces = ModelSurfaces::new(device)?;
        let lighting_group = Group::new(&lighting_layout, "model tile lighting", &[Resource::Buffer(&lighting), Resource::Image(&surfaces.image), Resource::Sampler(&surfaces.sampler)])?;
        let (draws, draws_group) = draws_of(device, &draws_layout, 32)?;
        Ok(ModelTilesSubsystem {
            device: device.clone(),
            pipelines,
            draws_layout,
            draws,
            draws_group,
            nothing,
            lighting,
            lighting_group,
            part_limits,
            written: [0; FRAMES],
            standing: standing.1,
            drawn_models,
            standing_buildings,
            settings: settings.clone(),
            rise_seconds,
            rise: ExtrusionRise::new(),
            shown: Vec::new(),
            records: Vec::new(),
            items: Vec::new(),
            casters,
            caster_items: [Vec::new(), Vec::new(), Vec::new()],
            caster_contents: [0; 3],
            hidden: Arc::default(),
            cuts: HashMap::new(),
            stats: ModelTileStats::default(),
        })
    }

    /// Takes new settings, which the next frame draws by. Nothing is loaded.
    pub fn set_settings(&mut self, settings: &ModelArchiveSettings, rise_seconds: f64) {
        self.rise_seconds = rise_seconds;
        self.settings = settings.clone();
    }

    /// Takes other limits of the parts. Those of a frame hold from the next
    /// frame on. Those of a tile are the building tiles' to load by
    /// (`BuildingTiles::set_settings`).
    pub fn set_part_limits(&mut self, limits: ModelPartLimits) {
        self.part_limits = limits;
    }

    /// Leaves the models of `ids` out of the tiles, their buildings' shadows too, and
    /// draws every other: the set takes the place of the last one, and an
    /// empty one brings every model back. The ids are the ones the tiles
    /// carry, and they hold for every tile of every zoom, loaded or yet to
    /// load. It applies to the next frame and loads nothing.
    pub fn set_hidden_model_ids(&mut self, ids: Arc<BTreeSet<String>>) {
        if *self.hidden != *ids {
            self.hidden = ids;
            self.cuts.clear();
        }
    }

    /// Whether a tile is coming up out of the ground.
    pub fn is_rising(&self) -> bool {
        self.rise.is_animating()
    }

    pub fn stats(&self) -> ModelTileStats {
        self.stats
    }

    fn record(&mut self, context: &FrameContext) {
        self.records.clear();
        self.items.clear();
        self.caster_items.iter_mut().for_each(Vec::clear);
        let view = context.view;
        let settings = &self.settings;
        // The tiles are in the flat map's space and draw there alone. Below
        // their zoom, and on a map with the models off, they stand in for no building.
        let is_raised = settings.source.is_some() && view.presentation.surface_mode == SurfaceMode::Flat && context.planning_zoom >= settings.minimum_zoom;
        let mut drawn: Vec<(Slot, u8, &Arc<ModelTileMesh>)> =
            if is_raised { context.buildings.iter().filter_map(|(placement, tile)| Some((placement.place_in, placement.quarters, tile.models.as_ref()?))).collect() } else { Vec::new() };
        // The models' tiles are of zooms 12 to 17, one zoom deeper than the coarsest buildings'.
        let distance = Distance { eye: view.camera.eye, flat: view.presentation.flat, zoom_drop: settings.distance_zoom_drop, coarsest: COARSEST_MODEL_ZOOM };
        let squares: Vec<Slot> = drawn.iter().map(|(square, _, _)| *square).collect();
        self.shown = pyramid::without_past_coarsest(&squares, ZOOMS_PAST_COARSEST_DRAWN, context.planning_zoom, &distance, &self.shown);
        let shown: HashSet<Slot> = self.shown.iter().copied().collect();
        drawn.retain(|(square, _, _)| shown.contains(square));
        // The tiles whose parts the frame has no room for, known by their
        // meshes, before any of them hides a building.
        let past_limits = self.past_part_limits(context, &drawn);
        let is_past = |mesh: &Arc<ModelTileMesh>| past_limits.contains(&(Arc::as_ptr(mesh) as usize));
        if !past_limits.is_empty() {
            // A tile of nothing but houses with parts draws nothing then.
            // One that holds other models too keeps them and their shadows.
            drawn.retain(|(_, _, mesh)| !(is_past(mesh) && mesh.part_owners() == Some(&mesh.model_ids)));
            let kept: HashSet<Slot> = drawn.iter().map(|(square, _, _)| *square).collect();
            self.shown.retain(|square| kept.contains(square));
        }
        {
            let standing = self.standing_buildings.lock().expect("the standing buildings");
            // Over standing buildings a tile takes the height of the ones that have stood the longest.
            let standing_since = |tile: &Slot| standing.iter().filter(|standing| standing.square.wrap == tile.wrap && share_ground(standing.square.tile, tile.tile)).map(|standing| standing.since).reduce(f64::min);
            self.rise.advance_over(&self.shown, context.time_seconds, self.rise_seconds, buildings::squares_overlap, standing_since);
        }
        self.stats = ModelTileStats { standing: drawn.len(), drawn: 0, draw_calls: 0, with_parts: 0, past_part_limits: past_limits.len() };
        let depth_bias = settings.depth_bias_at(context.planning_zoom) as f32;
        let volume = Volume::new(&view.camera.projection_view);
        // The light's windows are the plane's.
        let shadows = context.shadows.filter(|_| view.presentation.surface_mode == SurfaceMode::Flat);
        let lights = shadows
            .map(|shadows| [Some(shadows.near.light_projection_view), shadows.far.as_ref().map(|far| far.light_projection_view), shadows.shade.as_ref().map(|shade| shade.projection_view())])
            .unwrap_or([None; 3])
            .map(|light| light.map(|light| (light, Volume::new(&light))));
        let mut caster_contents = [(); 3].map(|()| std::collections::hash_map::DefaultHasher::new());
        // A drawn tile, in view or not, names its models. A tile not yet in names nothing, and the buildings stand.
        let mut drawn_models = BTreeSet::new();
        let mut named = HashSet::new();
        // The cuts of the tiles this frame draws: the others' are let go of.
        let mut known_cuts = std::mem::take(&mut self.cuts);
        for (square, quarters, mesh) in drawn {
            // The models a frame past its limits leaves to the buildings'
            // boxes, of this tile alone: a tile of another zoom may draw
            // the same house over the quarter beside it.
            let left_out = mesh.part_owners().filter(|_| is_past(mesh));
            if named.insert(mesh.tile) {
                // Only the houses the frame draws stand in for their buildings.
                drawn_models.extend(mesh.model_ids.iter().filter(|id| left_out.is_none_or(|owners| !owners.contains(*id))).cloned());
            }
            let is_excluded = |id: &String| self.hidden.contains(id) || left_out.is_some_and(|owners| owners.contains(id));
            // Without the models the app has hidden, and not at all when those are all it holds.
            let cut = if self.hidden.is_empty() && left_out.is_none() {
                None
            } else {
                let key = Arc::as_ptr(mesh) as usize;
                let (_, _, cut) = self.cuts.entry(key).or_insert_with(|| {
                    known_cuts.remove(&key).filter(|(known, was_left_out, _)| known.as_ptr() == Arc::as_ptr(mesh) && *was_left_out == left_out.is_some()).unwrap_or_else(|| {
                        let holds_excluded = mesh.model_ids.iter().any(is_excluded);
                        (Arc::downgrade(mesh), left_out.is_some(), holds_excluded.then(|| runs_of(&mesh.models, |id| !is_excluded(id)).into()))
                    })
                });
                cut.clone()
            };
            let whole: Vec<Run> = std::iter::once(0..mesh.index_count).collect();
            let mut runs = cut.map_or_else(|| whole.clone(), |cut| cut.to_vec());
            // Of a tile standing in for finer ones, the quarters its buildings draw in.
            let own = cells::of_quarters(&mesh.cells, quarters);
            if let Some(own) = &own {
                runs = cells::intersection(&runs, own);
            }
            if runs.is_empty() {
                continue;
            }
            let (placed, scale) = placement(&view.presentation.flat, mesh.tile, square.wrap);
            // Coming up out of the ground whole: the tile is lowered by what
            // is left of its tallest model's height, so its models keep
            // their shape and the tallest tops come out first.
            let height_scale = self.rise.height_scale(&square, context.time_seconds);
            let depth = (1.0 - height_scale) * f64::from(mesh.bounds_maximum[2].max(0.0)) * scale;
            let mut model = matrix::multiply(&placed, &mesh.position_matrix);
            model[14] -= depth;
            let (minimum, maximum) = (mesh.bounds_minimum.map(f64::from), mesh.bounds_maximum.map(f64::from));
            let center = [placed[12] + (minimum[0] + maximum[0]) * 0.5 * scale, placed[13] + (minimum[1] + maximum[1]) * 0.5 * scale, (minimum[2] + maximum[2]) * 0.5 * scale - depth];
            let radius = (0..3).map(|axis| (maximum[axis] - minimum[axis]).powi(2)).sum::<f64>().sqrt() * 0.5 * scale;
            if radius <= 0.0 {
                continue;
            }
            // A standing tile's models that stand in for no building cast by
            // their shadow meshes, in the camera's view or not: a shadow
            // falls where its model is not.
            if let Some(shadow) = mesh.shadow.as_ref().filter(|_| height_scale >= 1.0) {
                // While finer tiles come in over some of its quarters, only
                // the models the tile still draws cast by it.
                let casts = |model: &ShadowModel| !is_excluded(&model.id) && own.as_ref().is_none_or(|own| own.iter().any(|run| run.contains(&model.first_index)));
                let every_run = shadow_runs(&shadow.models, casts);
                for (window, light) in lights.iter().enumerate() {
                    let Some((light_projection_view, light_volume)) = light else { continue };
                    if every_run.is_empty() || !light_volume.holds_sphere(center, radius) {
                        continue;
                    }
                    // The far window goes without the models whose shadow no receiver reads from it.
                    let hole = shadows.and_then(|shadows| shadows.far_hole.as_ref()).filter(|_| window == 1);
                    let shadow_runs = hole.map_or_else(|| every_run.clone(), |hole| shadow_runs(&shadow.models, |model| casts(model) && !model.is_inside(hole, [placed[12], placed[13]], scale)));
                    if shadow_runs.is_empty() {
                        continue;
                    }
                    let record = (self.records.len() / DRAW_BYTES) as u32;
                    push_record(&mut self.records, &matrix::multiply(light_projection_view, &model), 0.0);
                    // What the tile casts on the map, whatever the camera does.
                    (Arc::as_ptr(mesh) as usize, square.wrap, &shadow_runs).hash(&mut caster_contents[window]);
                    let (runs, parts) = draws_of_runs(mesh.instances.as_ref(), shadow_runs, &shadow.runs, true);
                    self.caster_items[window].push(CasterItem { mesh: mesh.clone(), record, runs, parts });
                }
            }
            if !volume.holds_sphere(center, radius) {
                continue;
            }
            // Of a tile at the view's edge, the cells the camera may see. The
            // depth is not tested, as for the buildings' quarters: a model is
            // drawn nearer than it stands (`ModelArchiveSettings::depth_bias`).
            // A tile coming up out of the ground stands lowered, so its cells
            // are tested from there up to where they will stand.
            let corner = |bounds: &[f32; 3]| [placed[12] + f64::from(bounds[0]) * scale, placed[13] + f64::from(bounds[1]) * scale, f64::from(bounds[2]) * scale];
            let in_view = cells::visible(&mesh.cells, |cell| {
                let [west, south, floor] = corner(&cell.bounds_minimum);
                buildings::box_may_show(&view.camera.projection_view, [west, south, floor - depth], corner(&cell.bounds_maximum))
            });
            if let Some(in_view) = in_view {
                runs = cells::intersection(&runs, &in_view);
                if runs.is_empty() {
                    continue;
                }
            }
            // The parts of the models still drawn, and of the tile's own mesh what is no model's with parts.
            let (runs, parts) = draws_of_runs(mesh.instances.as_ref(), runs, &whole, false);
            if runs.is_empty() && parts.is_empty() {
                continue;
            }
            let record = (self.records.len() / DRAW_BYTES) as u32;
            push_record(&mut self.records, &model, depth_bias);
            self.stats.draw_calls += runs.len() + parts.len();
            self.stats.with_parts += usize::from(!parts.is_empty());
            self.items.push(Item { mesh: mesh.clone(), record, is_rising: height_scale < 1.0, runs, parts });
        }
        self.caster_contents = caster_contents.map(|contents| contents.finish());
        self.stats.drawn = self.items.len();
        let hidden = self.hidden.intersection(&drawn_models).cloned().collect();
        let mut shared = self.drawn_models.lock().expect("the drawn models");
        share(&mut shared.drawn, drawn_models);
        share(&mut shared.hidden, hidden);
    }

    /// The tiles of `drawn` whose houses with parts the frame leaves to the
    /// buildings' boxes, by the addresses of their meshes (the Swift
    /// `deferredParts`). A tile coarser than the camera's zoom is one: a
    /// finer tile may stand over a coarser one on its way as the camera
    /// pulls back, and its parts are not for that distance. So is a tile of
    /// the zooms whose blocks are layered. The others are weighed whole, a
    /// tile at a time, against the limits of a frame, the tiles in view
    /// first and the nearest of them first (`parts::past_the_frame`): what
    /// the view's edge and the app's hidden models take off a tile only
    /// lowers what it costs.
    fn past_part_limits(&self, context: &FrameContext, drawn: &[(Slot, u8, &Arc<ModelTileMesh>)]) -> HashSet<usize> {
        let view = context.view;
        let mut past = HashSet::new();
        let mut candidates: Vec<(usize, Candidate)> = Vec::new();
        for (square, _, mesh) in drawn {
            let Some(load) = &mesh.part_load else { continue };
            let key = Arc::as_ptr(*mesh) as usize;
            if mesh.tile.z <= tile_parse::buildings::DEEPEST_LAYERED_ZOOM || context.planning_zoom < f64::from(mesh.tile.z) {
                past.insert(key);
                continue;
            }
            let (placed, scale) = placement(&view.presentation.flat, mesh.tile, square.wrap);
            let corner = |bounds: &[f32; 3]| [placed[12] + f64::from(bounds[0]) * scale, placed[13] + f64::from(bounds[1]) * scale, f64::from(bounds[2]) * scale];
            let (minimum, maximum) = (corner(&mesh.bounds_minimum), corner(&mesh.bounds_maximum));
            // The tiles next to the view are loaded for what hangs over their edges.
            let in_view = buildings::box_may_show(&view.camera.projection_view, minimum, maximum);
            let range = (0..3).map(|axis| ((minimum[axis] + maximum[axis]) * 0.5 - view.camera.eye[axis]).powi(2)).sum();
            candidates.push((key, Candidate { in_view, range, square: *square, triangles: load.triangles, placements: load.placements, draw_calls: load.draw_calls(&self.hidden) }));
        }
        let weighed: Vec<Candidate> = candidates.iter().map(|(_, candidate)| *candidate).collect();
        past.extend(parts::past_the_frame(&weighed, &self.part_limits).into_iter().map(|at| candidates[at].0));
        past
    }

    /// The models' own shadows into a window of the light: their shadow
    /// meshes, depth alone, then the parts that cast, each shape at its placements.
    fn encode_casters(&self, pass: &mut Pass<'_>, window: usize) {
        let items = &self.caster_items[window];
        if items.iter().any(|item| !item.runs.is_empty()) {
            pass.set_pipeline(&self.pipelines.caster);
            pass.set_group(1, &self.draws_group);
            for item in items {
                let Some((vertices, indices)) = item.mesh.shadow.as_ref().and_then(|shadow| shadow.buffers.as_ref()).filter(|_| !item.runs.is_empty()) else { continue };
                pass.set_vertex_buffer(0, vertices, 0);
                pass.set_index_buffer(indices, 0, vk::IndexType::UINT32);
                for run in &item.runs {
                    pass.draw_indexed(run.clone(), 0, item.record..item.record + 1);
                }
            }
        }
        if items.iter().any(|item| !item.parts.is_empty()) {
            pass.set_pipeline(&self.pipelines.parts_caster);
            pass.set_group(1, &self.draws_group);
            for item in items {
                Self::encode_parts(pass, &item.mesh, item.record, &item.parts);
            }
        }
    }

    /// The draws of a tile's parts under the pipeline and the groups of
    /// their pass: the tile's placements, then a shape after another.
    fn encode_parts(pass: &mut Pass<'_>, mesh: &ModelTileMesh, record: u32, batches: &[parts::Batch]) {
        let Some(instances) = mesh.instances.as_ref().filter(|_| !batches.is_empty()) else { return };
        pass.set_group(2, &instances.placements);
        for batch in batches {
            let Some(first) = first_instance(record, instances.placement_count, batch.instances.start) else { continue };
            let Some(end) = first.checked_add(batch.instances.end - batch.instances.start) else { continue };
            pass.set_vertex_buffer(0, &batch.shape.buffer, batch.shape.vertex_offset);
            pass.set_index_buffer(&batch.shape.buffer, batch.shape.index_offset, vk::IndexType::UINT32);
            pass.draw_indexed(0..batch.shape.index_count, 0, first..end);
        }
    }

    fn encode_tiles(&self, pass: &mut Pass<'_>) {
        if self.items.is_empty() {
            return;
        }
        let standing = self.standing.lock().expect("the standing frame");
        for (pipeline, parts_pipeline, rising) in [(&self.pipelines.standing, &self.pipelines.parts_standing, false), (&self.pipelines.rising, &self.pipelines.parts_rising, true)] {
            let items = || self.items.iter().filter(|item| item.is_rising == rising);
            if items().any(|item| !item.runs.is_empty()) {
                pass.set_pipeline(pipeline);
                pass.set_group(0, &standing);
                pass.set_group(1, &self.draws_group);
                pass.set_group(2, &self.nothing);
                pass.set_group(3, &self.lighting_group);
                pass.set_stencil_reference(stencil::SURFACE_MASK_BIT);
                for item in items() {
                    let Some((vertices, indices)) = item.mesh.buffers.as_ref().filter(|_| !item.runs.is_empty()) else { continue };
                    pass.set_vertex_buffer(0, vertices, 0);
                    pass.set_index_buffer(indices, 0, vk::IndexType::UINT32);
                    for run in &item.runs {
                        pass.draw_indexed(run.clone(), 0, item.record..item.record + 1);
                    }
                }
            }
            if items().any(|item| !item.parts.is_empty()) {
                pass.set_pipeline(parts_pipeline);
                pass.set_group(0, &standing);
                pass.set_group(1, &self.draws_group);
                pass.set_group(3, &self.lighting_group);
                pass.set_stencil_reference(stencil::SURFACE_MASK_BIT);
                for item in items() {
                    Self::encode_parts(pass, &item.mesh, item.record, &item.parts);
                }
            }
        }
    }
}

impl RenderSubsystem for ModelTilesSubsystem {
    fn name(&self) -> &'static str {
        "model tiles"
    }

    fn layers(&self) -> &'static [RenderLayer] {
        &[RenderLayer::ShadowCasters, RenderLayer::FarShadowCasters, RenderLayer::GroundShadeCasters, RenderLayer::SceneModels]
    }

    fn update(&mut self, context: &FrameContext, frame: &Frame) -> Result<(), VulkanError> {
        self.record(context);
        {
            let mut casters = self.casters.lock().expect("the model tiles' casters");
            for window in 0..2 {
                casters.casts[window] = !self.caster_items[window].is_empty();
                casters.contents[window] = self.caster_contents[window];
            }
            casters.shade = (!self.caster_items[2].is_empty()).then_some(self.caster_contents[2]);
        }
        if self.records.is_empty() {
            return Ok(());
        }
        if self.records.len() as u64 > self.draws.size() {
            (self.draws, self.draws_group) = draws_of(&self.device, &self.draws_layout, (self.records.len() / DRAW_BYTES).next_power_of_two())?;
            self.written = [0; FRAMES];
        }
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.records.hash(&mut hasher);
        // Never zero, which is a copy that holds nothing.
        let contents = hasher.finish() | 1;
        if self.written[frame.slot()] != contents {
            self.written[frame.slot()] = contents;
            frame.write(&self.draws, 0, &self.records);
        }
        frame.write(&self.lighting, 0, &context.model_lighting.bytes());
        Ok(())
    }

    fn contribute_availability(&self, availability: &mut RenderPassAvailability) {
        availability.scene_models_enabled |= !self.items.is_empty();
    }

    fn encode(&self, layer: RenderLayer, pass: &mut Pass<'_>, _context: &FrameContext) {
        match layer {
            RenderLayer::ShadowCasters => self.encode_casters(pass, 0),
            RenderLayer::FarShadowCasters => self.encode_casters(pass, 1),
            RenderLayer::GroundShadeCasters => self.encode_casters(pass, 2),
            RenderLayer::SceneModels => self.encode_tiles(pass),
            _ => {}
        }
    }
}

impl Drop for ModelTilesSubsystem {
    /// The tiles go, and what they cast with them.
    fn drop(&mut self) {
        *self.casters.lock().expect("the model tiles' casters") = Default::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hidden_model_leaves_the_runs_of_the_others() {
        let models = model_ranges([("a", 0, 30), ("c", 60, 30), ("b", 30, 30), ("a", 90, 30)].into_iter());
        assert_eq!(models.iter().map(|(id, _)| id.as_str()).collect::<Vec<_>>(), ["a", "b", "c", "a"]);
        let without = |ids: &[&str]| runs_of(&models, |id| !ids.contains(&id.as_str())).iter().map(|run| (run.start, run.end)).collect::<Vec<_>>();
        assert_eq!(without(&[]), [(0, 120)]);
        assert_eq!(without(&["b"]), [(0, 30), (60, 120)]);
        // Every model of an id goes, and a tile of hidden models alone draws nothing.
        assert_eq!(without(&["a", "elsewhere"]), [(30, 90)]);
        assert!(without(&["a", "b", "c"]).is_empty());
    }

    /// The entry points are the shader's, and the vertex and the lights are the ones they read.
    #[test]
    fn the_shader_has_the_entry_points_of_the_models() {
        let module = naga::front::wgsl::parse_str(&globe_shader(SHADER, false)).expect("the shader parses");
        for name in ["compactModelTileVertex", "compactModelTileFragment", "modelTileShadowVertex", "instancedModelTileVertex", "instancedModelTileShadowVertex"] {
            assert!(module.entry_points.iter().any(|entry| entry.name == name), "{name}");
        }
        assert_eq!((CompactTile::VERTEX_STRIDE, CompactTile::NORMAL_OFFSET, CompactTile::COLOUR_OFFSET, CompactTile::LIGHT_OFFSET, CompactTile::WALL_OFFSET, CompactTile::WINDOW_OFFSET, CompactTile::HEIGHT_OFFSET), (24, 6, 8, 11, 12, 16, 20));
        assert_eq!(usize::from(CompactTile::LIGHT_COUNT), crate::scene::ModelLightingSettings::MAXIMUM_LIGHT_COUNT);
    }

    /// A model that stands in for no building casts by its own shadow mesh, and a hidden one casts nothing.
    #[test]
    fn the_models_with_shadow_meshes_cast_by_them() {
        // A house with no shadow mesh, two objects with two and three triangles, and one whose range is no triangles.
        let (near, far) = ([[0.0; 3], [10.0, 10.0, 5.0]], [[90.0, 0.0, 0.0], [100.0, 10.0, 5.0]]);
        let models = shadow_ranges([("house", 0, 0, near, 0), ("pier", 6, 9, far, 90), ("bridge", 0, 6, near, 30), ("broken", 15, 4, near, 60)].into_iter(), 19);
        assert_eq!(models.iter().map(|model| (model.id.as_str(), model.indices.clone())).collect::<Vec<_>>(), [("bridge", 0..6), ("pier", 6..15)]);
        let without = |hidden: &[&str]| shadow_runs(&models, |model| !hidden.contains(&model.id.as_str()));
        assert_eq!(without(&[]), vec![0..15]);
        assert_eq!(without(&["bridge"]), vec![6..15]);
        assert!(without(&["bridge", "pier"]).is_empty());
        // The far window leaves out the one inside its hole, unless it is taller than the hole allows for.
        let hole = |max_caster_height: f64| CasterHole { center: [100.0, 200.0], radius: 40.0, max_caster_height };
        let outside = |hole: CasterHole| shadow_runs(&models, |model| !model.is_inside(&hole, [100.0, 200.0], 2.0));
        assert_eq!(outside(hole(10.0)), vec![6..15]);
        assert_eq!(outside(hole(9.0)), vec![0..15]);
        assert_eq!(CompactTile::SHADOW_VERTEX_STRIDE, 8);
        // Of a tile standing in for finer ones, the casters whose pieces lie in the quarters it still draws.
        let within = |own: Run| shadow_runs(&models, |model| own.contains(&model.first_index));
        assert_eq!(within(0..60), vec![0..6]);
        assert_eq!(within(60..120), vec![6..15]);
        assert!(within(0..30).is_empty());
    }

    /// The placements are the shader's: a box of 32 bytes, then 64 bytes a
    /// placement, which the shader counts by the buffer's length.
    #[test]
    fn the_placements_are_laid_out_as_the_shader_reads_them() {
        use model_tile::instances::{INSTANCE_STRIDE, STORAGE_HEADER, VERTEX_STRIDE};
        let module = naga::front::wgsl::parse_str(&globe_shader(SHADER, true)).expect("the shader parses");
        let (_, placements) = module.types.iter().find(|(_, kind)| kind.name.as_deref() == Some("ModelParts")).expect("the placements");
        let naga::TypeInner::Struct { members, .. } = &placements.inner else { panic!("a struct") };
        let last = members.last().expect("the placements' table");
        assert_eq!(last.offset as usize, STORAGE_HEADER);
        let naga::TypeInner::Array { stride, size: naga::ArraySize::Dynamic, .. } = &module.types[last.ty].inner else { panic!("a table as long as its buffer") };
        assert_eq!(*stride as usize, INSTANCE_STRIDE);
        let (_, variable) = module.global_variables.iter().find(|(_, variable)| variable.name.as_deref() == Some("modelParts")).expect("the binding");
        assert_eq!(variable.binding.as_ref().map(|binding| (binding.group, binding.binding)), Some((2, 2)));
        let surfaces = |name: &str| module.global_variables.iter().find(|(_, variable)| variable.name.as_deref() == Some(name)).and_then(|(_, variable)| variable.binding.as_ref().map(|binding| (binding.group, binding.binding)));
        assert_eq!((surfaces("sharedSurfaces"), surfaces("sharedSurfaceSampler")), (Some((3, 1)), Some((3, 2))));
        assert_eq!(VERTEX_STRIDE, 24);
    }

    #[test]
    fn a_draw_of_parts_names_its_record_and_its_placement_in_one_number() {
        // The shader divides by the tile's placements for the record and takes what is left for the placement.
        let count = 300;
        let first = first_instance(7, count, 42).expect("an instance");
        assert_eq!((first / count, first % count), (7, 42));
        assert_eq!(first_instance(0, count, 299), Some(299));
        assert_eq!(first_instance(u32::MAX / 2, 3, 0), None, "past what the number holds, nothing is drawn");
        assert_eq!(first_instance(1, u32::MAX, 1), None);
    }

    #[test]
    fn a_draw_record_is_laid_out_as_the_shader_reads_it() {
        let source = globe_shader(SHADER, true);
        let module = naga::front::wgsl::parse_str(&source).expect("the shader parses");
        let (_, record) = module.types.iter().find(|(_, kind)| kind.name.as_deref() == Some("ModelTileDraw")).expect("the record");
        let naga::TypeInner::Struct { members, span } = &record.inner else { panic!("a struct") };
        assert_eq!(*span as usize, DRAW_BYTES);
        assert_eq!(members.iter().map(|member| member.offset).collect::<Vec<_>>(), [0, 64, 68, 72, 76]);
        let mut records = Vec::new();
        push_record(&mut records, &matrix::IDENTITY, 0.25);
        assert_eq!(records.len(), DRAW_BYTES);
        assert_eq!(f32::from_le_bytes(records[64..68].try_into().expect("four bytes")), 0.25);
    }

    #[test]
    fn a_tile_stands_where_the_maps_own_tile_does() {
        let flat = map_geo::FlatRenderState { pan: [0.0, 0.0], render_map_size: 4096.0 * 4.0 };
        // Zoom 2 has four tiles a side, each of the tile's own extent here: a unit of tile space is a unit of the world.
        let (placed, scale) = placement(&flat, Tile { z: 2, x: 2, y: 1 }, 0);
        assert_eq!(scale, 1.0);
        assert_eq!((placed[12], placed[13]), (0.0, 0.0), "the south west corner of the tile east and north of the middle");
        let (wrapped, _) = placement(&flat, Tile { z: 2, x: 2, y: 1 }, 1);
        assert_eq!(wrapped[12], 4096.0 * 4.0);
    }
}
