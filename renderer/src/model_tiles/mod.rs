// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The models of the map's buildings (`modelArchive` of the style file),
//! read by address or from an archive and drawn (the Swift engine's
//! `ModelTileRenderSubsystem`): each frame names
//! the model tiles in and round the view, takes the ones the store has on
//! the GPU, and draws each in the scene models' layer. A tile's models are one mesh in the tile's space with one
//! array of textures, so a tile is one draw under the matrix the map's own
//! buildings of that tile take, and the models lie on the flat map as the
//! buildings do. A tile of version 7 of the format (`CompactTile`) has no
//! texture: its colours are in its vertices, and its 16-bit indices count from
//! their model's first vertex, so it is a draw a model, by pipelines of its own. Like the buildings, they draw on the flat map only, from
//! the settings' zoom on, each tile coming up out of the ground.
//!
//! Which tiles those are is the map's own answer: the rings the map draws
//! its ground by give each piece of ground its zoom, and the models there
//! come from the model tile of that zoom (`planner::wanted_tiles`), as
//! the buildings do. So the models far from the camera are the light ones of
//! the coarse tiles. Which tiles draw while some are on their way is
//! `planner::plan`'s answer.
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
//! The shader is the core's `model-tile.wgsl`. The textures of a tile of version 6 are ASTC
//! where the GPU samples it, and decoded as the tile loads elsewhere. The
//! evening and the night are a uniform of the frame (`lighting`): a change
//! of the darkness loads nothing.

pub mod lighting;
pub mod planner;

use std::collections::{BTreeSet, HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use ash::vk;
use map_camera::SurfaceMode;
use map_frame::planner::Slot;
use map_frame::pyramid::Distance;
use map_geo::matrix::{self, Mat4};
use model_tile::{CompactTile, ModelTileContents, ModelTileFormatError};

use lighting::LIGHTING_BYTES;
use planner::{Tile, TileState};

use crate::shadows::CasterHole;
use crate::frame::{FrameContext, RenderSubsystem};
use crate::render_layer::{RenderLayer, RenderPassAvailability};
use crate::scene_models::math::Volume;
use crate::settings::ModelArchiveSettings;
use crate::tiles::archive::Archive;
use crate::tiles::buildings::{ExtrusionRise, STANDING_DEPTH, STANDING_STENCIL, SharedStanding};
use crate::tiles::subsystem::SharedCasters;
use crate::tiles::pipelines::{globe_shader, stencil};
use crate::tiles::subsystem::SharedGroup;
use crate::versioned_tiles::source::{Location, TileBytes, VersionedTileSource};
use crate::versioned_tiles::local::LocalTiles;
use crate::versioned_tiles::store::{Loaded, Refreshed, VersionedTileStore};
use crate::versioned_tiles::{Kind, share_ground};
use crate::vulkan::image::LevelTexels;
use crate::vulkan::passes::{FramePass, Subpass};
use crate::vulkan::pipeline::{Color, Cull, VertexBuffer};
use crate::vulkan::ring::FRAMES;
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Buffer, Device, Frame, Group, GroupLayout, Image, Pass, Pipeline, PipelineDescription, Resource, Sampler, VulkanError};

/// The model tiles as they are loaded, at the zooms of the pyramid (`planner::ZOOMS`).
pub const KIND: Kind = Kind { name: "model tiles", folder: "immersivemap-model-tiles", layout: "v1", extension: "immt", zooms: &[13, 14, 15, 16], archive: Archive::of_model_tiles, loads: 4 };

/// What to check when the source does not answer.
const SOURCE_HINT: &str = "Check that modelArchive names the addresses or a PMTiles archive of model tiles.";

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

/// A model tile on the GPU: one vertex buffer, one index buffer and, for a
/// tile of version 6 of the format, one array of textures for every model of the tile.
pub struct ModelTileMesh {
    pub tile: Tile,
    /// Every index of the tile.
    pub index_count: u32,
    /// What a draw of the whole tile takes: one run of a tile of version 6, a run a model of version 7.
    whole: Runs,
    /// The bounds of the whole tile, in tile space.
    pub bounds_minimum: [f32; 3],
    pub bounds_maximum: [f32; 3],
    /// The vertices' stored positions into tile space: the first matrix a vertex of the tile takes.
    pub position_matrix: Mat4,
    /// The ids of the tile's models, letter for letter as the buildings they stand in for name them.
    pub model_ids: BTreeSet<String>,
    /// The tile's models in the order of the index buffer, each with its
    /// run of it: what the frame leaves a hidden model out by. Empty when
    /// the tile's table does not cut the index buffer into whole triangles
    /// (the format does not promise it): the tile then draws whole, and
    /// none of its models can be hidden.
    pub models: Vec<(String, Run)>,
    vertices: Buffer,
    indices: Buffer,
    /// The array of the tile's textures and how it is read, `None` for a tile of version 7, which has its colours in its vertices.
    material: Option<Group>,
    /// The meshes the tile's models cast their own shadows by, `None` for a tile none of whose models casts one.
    shadow: Option<ShadowMesh>,
}

/// The meshes the models of a tile cast their own shadows by
/// (`CompactTile::shadow_vertices`): a model that stands in for no building
/// (a monument, a bridge, a pier) has no building's box to cast for it.
/// Positions alone, eight bytes a vertex, and 32-bit indices counted from
/// the first.
struct ShadowMesh {
    vertices: Buffer,
    indices: Buffer,
    /// The models that cast, in the order of their runs.
    models: Vec<ShadowModel>,
}

/// A model that casts a shadow of its own.
#[derive(Debug, Clone, PartialEq)]
struct ShadowModel {
    id: String,
    /// Its run of the shadow indices.
    indices: Range<u32>,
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
/// by its id, its first shadow index and its count of them, and its box.
fn shadow_ranges<'a>(models: impl Iterator<Item = (&'a str, usize, usize, [[f32; 3]; 2])>, index_count: usize) -> Vec<ShadowModel> {
    let mut ranges: Vec<ShadowModel> = models
        .filter(|(_, first, count, _)| *count > 0 && first % 3 == 0 && count % 3 == 0 && first + count <= index_count)
        .map(|(id, first, count, [bounds_minimum, bounds_maximum])| ShadowModel { id: id.to_owned(), indices: first as u32..(first + count) as u32, bounds_minimum, bounds_maximum })
        .collect();
    ranges.sort_by_key(|model| model.indices.start);
    ranges
}

/// The runs of the shadow meshes of the models `casts` takes, neighbours in one.
fn shadow_runs(models: &[ShadowModel], casts: impl Fn(&ShadowModel) -> bool) -> Vec<Range<u32>> {
    let mut runs: Vec<Range<u32>> = Vec::new();
    for model in models {
        if !casts(model) {
            continue;
        }
        let range = &model.indices;
        match runs.last_mut() {
            Some(last) if last.end == range.start => last.end = range.end,
            _ => runs.push(range.clone()),
        }
    }
    runs
}

impl ModelTileMesh {
    /// Whether the tile is of version 7 of the format: which vertices, indices and pipelines it draws with.
    pub fn is_compact(&self) -> bool {
        self.material.is_none()
    }

    fn index_type(&self) -> vk::IndexType {
        if self.is_compact() { vk::IndexType::UINT16 } else { vk::IndexType::UINT32 }
    }
}

/// The format of ASTC blocks of an edge, `None` for an edge the engine has no format for.
fn astc_format(block_edge: usize) -> Option<vk::Format> {
    Some(match block_edge {
        4 => vk::Format::ASTC_4X4_UNORM_BLOCK,
        5 => vk::Format::ASTC_5X5_UNORM_BLOCK,
        6 => vk::Format::ASTC_6X6_UNORM_BLOCK,
        8 => vk::Format::ASTC_8X8_UNORM_BLOCK,
        10 => vk::Format::ASTC_10X10_UNORM_BLOCK,
        12 => vk::Format::ASTC_12X12_UNORM_BLOCK,
        _ => return None,
    })
}

/// Where each level of each layer lies in a tile's texture bytes: level by level, a level's layers one after another.
fn texture_levels(texture: &model_tile::contents::Texture, layer_bytes: impl Fn(usize) -> usize) -> Vec<LevelTexels> {
    let mut levels = Vec::with_capacity(texture.mip_level_count * texture.layer_count);
    let mut offset = 0u64;
    for level in 0..texture.mip_level_count {
        let (width, height) = texture.level_size(level);
        for layer in 0..texture.layer_count {
            levels.push(LevelTexels { level: level as u32, layer: layer as u32, offset, size: [width as u32, height as u32] });
            offset += layer_bytes(level) as u64;
        }
    }
    levels
}

/// What a thread of the store makes a tile's mesh with.
struct Maker {
    device: Arc<Device>,
    material: GroupLayout,
    sampler: Sampler,
    /// Decodes the textures whatever the GPU samples, which a test asks for.
    decodes: bool,
}

/// Why a tile did not become a mesh.
enum MakeError {
    /// The bytes are no tile this engine reads.
    Unreadable(String),
    Gpu(VulkanError),
}

impl From<ModelTileFormatError> for MakeError {
    fn from(error: ModelTileFormatError) -> MakeError {
        MakeError::Unreadable(error.to_string())
    }
}

/// Refuses a tile whose bytes say they are another's.
fn check_place(tile: Tile, (zoom, x, y): (u32, u32, u32)) -> Result<(), MakeError> {
    if (i64::from(zoom), i64::from(x), i64::from(y)) != (i64::from(tile.z), i64::from(tile.x), i64::from(tile.y)) {
        return Err(MakeError::Unreadable(format!("the tile says it is {zoom}/{x}/{y}")));
    }
    Ok(())
}

impl Maker {
    /// The mesh of a tile's bytes, of either version of the format, and the bytes it holds on the GPU.
    fn mesh(&self, tile: Tile, bytes: &[u8]) -> Result<(ModelTileMesh, u64), MakeError> {
        if model_tile::format_version(bytes) == Some(CompactTile::VERSION) { self.compact_mesh(tile, bytes) } else { self.textured_mesh(tile, bytes) }
    }

    /// A tile of version 7: its vertices and indices decoded into what the GPU draws, and no texture.
    fn compact_mesh(&self, tile: Tile, bytes: &[u8]) -> Result<(ModelTileMesh, u64), MakeError> {
        let contents = CompactTile::decode(bytes)?;
        check_place(tile, (contents.zoom, contents.x, contents.y))?;
        if contents.vertices.is_empty() || contents.indices.is_empty() {
            return Err(MakeError::Unreadable("a tile with no geometry".to_owned()));
        }
        let indices: Vec<u8> = contents.indices.iter().flat_map(|index| index.to_ne_bytes()).collect();
        let name = format!("model tile {}/{}/{}", tile.z, tile.x, tile.y);
        let vertex_buffer = Buffer::with_contents(&self.device, &name, vk::BufferUsageFlags::VERTEX_BUFFER, &contents.vertices).map_err(MakeError::Gpu)?;
        let index_buffer = Buffer::with_contents(&self.device, &name, vk::BufferUsageFlags::INDEX_BUFFER, &indices).map_err(MakeError::Gpu)?;
        let models = model_ranges(
            contents.models.iter().map(|model| (model.id.as_str(), model.first_index, model.index_count, model.first_vertex, CompactTile::draw_height(model.bounds_maximum[2], model.latitude, contents.zoom))),
            contents.indices.len(),
        );
        let shadow_models = shadow_ranges(contents.models.iter().map(|model| (model.id.as_str(), model.first_shadow_index, model.shadow_index_count, [model.bounds_minimum, model.bounds_maximum])), contents.shadow_indices.len());
        let mut shadow_bytes = 0;
        let shadow = if shadow_models.is_empty() {
            None
        } else {
            let shadow_indices: Vec<u8> = contents.shadow_indices.iter().flat_map(|index| index.to_ne_bytes()).collect();
            shadow_bytes = contents.shadow_vertices.len() + shadow_indices.len();
            Some(ShadowMesh {
                vertices: Buffer::with_contents(&self.device, &name, vk::BufferUsageFlags::VERTEX_BUFFER, &contents.shadow_vertices).map_err(MakeError::Gpu)?,
                indices: Buffer::with_contents(&self.device, &name, vk::BufferUsageFlags::INDEX_BUFFER, &shadow_indices).map_err(MakeError::Gpu)?,
                models: shadow_models,
            })
        };
        let mesh = ModelTileMesh {
            tile,
            index_count: contents.indices.len() as u32,
            whole: runs_without(&models, &BTreeSet::new()).into(),
            bounds_minimum: contents.bounds_minimum,
            bounds_maximum: contents.bounds_maximum,
            position_matrix: contents.position_matrix().map(f64::from),
            model_ids: contents.models.iter().map(|model| model.id.clone()).collect(),
            models,
            vertices: vertex_buffer,
            indices: index_buffer,
            material: None,
            shadow,
        };
        Ok((mesh, (contents.vertices.len() + indices.len() + shadow_bytes) as u64))
    }

    /// A tile of version 6: its blocks as they are stored, and its textures.
    fn textured_mesh(&self, tile: Tile, bytes: &[u8]) -> Result<(ModelTileMesh, u64), MakeError> {
        let contents = ModelTileContents::decode(bytes)?;
        check_place(tile, (contents.zoom, contents.x, contents.y))?;
        let (vertices, indices, blocks) = (&bytes[contents.vertex_range.clone()], &bytes[contents.index_range.clone()], &bytes[contents.texture_range.clone()]);
        if vertices.is_empty() || indices.is_empty() {
            return Err(MakeError::Unreadable("a tile with no geometry".to_owned()));
        }
        contents.check_geometry(vertices, indices)?;
        let texture = &contents.texture;
        let Some(format) = astc_format(texture.block_edge) else {
            return Err(MakeError::Unreadable(format!("no format for ASTC {0}x{0}", texture.block_edge)));
        };
        let limits = &self.device.limits;
        if texture.width.max(texture.height) > limits.max_image_dimension2_d as usize || texture.layer_count > limits.max_image_array_layers as usize {
            return Err(MakeError::Unreadable(format!("textures of {}x{} in {} layers, more than this GPU holds", texture.width, texture.height, texture.layer_count)));
        }
        let name = format!("model tile {}/{}/{}", tile.z, tile.x, tile.y);
        let size = (texture.width as u32, texture.height as u32);
        let layers = Some(texture.layer_count as u32);
        let (image, texture_bytes) = if !self.decodes && self.device.samples_format(format) {
            let levels = texture_levels(texture, |level| texture.layer_byte_count(level));
            (Image::sampled_levels(&self.device, &name, format, size, layers, blocks, &levels).map_err(MakeError::Gpu)?, blocks.len())
        } else {
            let pixels = model_tile::astc::decode_rgba8(texture, blocks)?;
            let levels = texture_levels(texture, |level| model_tile::astc::rgba8_layer_byte_count(texture, level));
            (Image::sampled_levels(&self.device, &name, vk::Format::R8G8B8A8_UNORM, size, layers, &pixels, &levels).map_err(MakeError::Gpu)?, pixels.len())
        };
        let vertex_buffer = Buffer::with_contents(&self.device, &name, vk::BufferUsageFlags::VERTEX_BUFFER, vertices).map_err(MakeError::Gpu)?;
        let index_buffer = Buffer::with_contents(&self.device, &name, vk::BufferUsageFlags::INDEX_BUFFER, indices).map_err(MakeError::Gpu)?;
        let material = Group::new(&self.material, &name, &[Resource::Image(&image), Resource::Sampler(&self.sampler)]).map_err(MakeError::Gpu)?;
        let mesh = ModelTileMesh {
            tile,
            index_count: contents.index_count as u32,
            whole: [Run { indices: 0..contents.index_count as u32, first_vertex: 0, height: 0 }].into(),
            bounds_minimum: contents.bounds_minimum,
            bounds_maximum: contents.bounds_maximum,
            position_matrix: contents.position_matrix().map(f64::from),
            model_ids: contents.models.iter().map(|model| model.id.clone()).collect(),
            models: model_ranges(contents.models.iter().map(|model| (model.id.as_str(), model.first_index, model.index_count, 0, 0)), contents.index_count),
            vertices: vertex_buffer,
            indices: index_buffer,
            material: Some(material),
            shadow: None,
        };
        Ok((mesh, (vertices.len() + indices.len() + texture_bytes) as u64))
    }

    /// The mesh of a tile's bytes, as a thread of the store makes it.
    fn load(&self, bytes: &dyn TileBytes, tile: Tile, data: &[u8]) -> Loaded<ModelTileMesh> {
        match self.mesh(tile, data) {
            Ok((mesh, cost)) => Loaded::Mesh { mesh, cost },
            Err(MakeError::Unreadable(why)) => {
                // The bytes may be a kept file cut short: without it the source is read again.
                bytes.discard(tile);
                log::warn!("model tile {}/{}/{} cannot be read ({why}). Its models are not drawn. Check that the model tiles were baked for this version of the engine.", tile.z, tile.x, tile.y);
                Loaded::Unreadable
            }
            Err(MakeError::Gpu(error)) => {
                log::warn!("model tile {}/{}/{} was not put on the GPU: {error}", tile.z, tile.x, tile.y);
                Loaded::Failed { retry_after: None }
            }
        }
    }
}

struct Pipelines {
    standing: Pipeline,
    /// A tile coming up out of the ground: what is still below it is not drawn.
    rising: Pipeline,
    /// The same two for the tiles of version 7 of the format.
    compact_standing: Pipeline,
    compact_rising: Pipeline,
    /// The shadow meshes into a window of the light: depth alone, with no fragment stage.
    caster: Pipeline,
}

impl Pipelines {
    #[allow(clippy::too_many_arguments)]
    fn new(device: &Arc<Device>, pass: &FramePass, caster_pass: &FramePass, standing_frame: &GroupLayout, draws: &GroupLayout, material: &GroupLayout, lighting: &GroupLayout, nothing: &GroupLayout) -> Result<Pipelines, VulkanError> {
        let shader = Shader::new("model tiles", &globe_shader(SHADER, device.capabilities.clip_distances))?;
        let stride = ModelTileContents::VERTEX_STRIDE as u32;
        // The 16 bytes of a vertex, as the shader reads them: the position
        // in three of four shorts, the texture coordinate in the middle two
        // of the four from byte 4, the normal in two bytes and one, the layer.
        let whole = VertexBuffer {
            stride,
            is_per_instance: false,
            attributes: &[(0, vk::Format::R16G16B16A16_UNORM, 0), (1, vk::Format::R16G16B16A16_UNORM, 4), (2, vk::Format::R8G8_SNORM, 10), (3, vk::Format::R8_SNORM, 12), (4, vk::Format::R8_UINT, 13)],
        };
        let standing = PipelineDescription {
            name: "model tiles",
            shader: &shader,
            constants: &[],
            vertex: "modelTileVertex",
            fragment: "modelTileFragment",
            groups: &[standing_frame, draws, material, lighting],
            buffers: &[whole],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            // The models are wound counter-clockwise seen from outside.
            cull: Cull::Clockwise,
            depth: STANDING_DEPTH,
            stencil: Some(STANDING_STENCIL),
            color: Color::Replaced,
            subpass: Subpass::World,
        };
        let rising = PipelineDescription { name: "model tiles rising", constants: &[("kModelTileClipsBelowGround", 1.0)], ..standing };
        // The 20 bytes of a vertex of version 7: the position in three of
        // four shorts, the normal in the fourth's place as two bytes on the
        // octahedron, the colour and the light, then the windows the shader
        // draws on a wall: where on the wall the vertex stands as two
        // shorts, the window and its glass.
        let compact = VertexBuffer {
            stride: CompactTile::VERTEX_STRIDE as u32,
            is_per_instance: false,
            attributes: &[(0, vk::Format::R16G16B16A16_UNORM, 0), (1, vk::Format::R8G8_SNORM, CompactTile::NORMAL_OFFSET as u32), (2, vk::Format::R8G8B8A8_UNORM, CompactTile::COLOUR_OFFSET as u32), (3, vk::Format::R16G16_UINT, CompactTile::WALL_OFFSET as u32), (4, vk::Format::R8G8B8A8_UINT, CompactTile::WINDOW_OFFSET as u32)],
        };
        // The compact fragment filters its daytime windows by how many of them a pixel holds (`kAdaptiveWindowDetail`).
        let compact_standing = PipelineDescription { name: "compact model tiles", constants: &[("kAdaptiveWindowDetail", 1.0)], vertex: "compactModelTileVertex", fragment: "compactModelTileFragment", groups: &[standing_frame, draws, nothing, lighting], buffers: &[compact], ..standing };
        let compact_rising = PipelineDescription { name: "compact model tiles rising", constants: &[("kModelTileClipsBelowGround", 1.0), ("kAdaptiveWindowDetail", 1.0)], ..compact_standing };
        let mut world = Pipeline::all(device, pass, &[standing, rising, compact_standing, compact_rising])?.into_iter();
        // A shadow vertex: the position in three of four shorts, and nothing else.
        let shadow = VertexBuffer { stride: CompactTile::SHADOW_VERTEX_STRIDE as u32, is_per_instance: false, attributes: &[(0, vk::Format::R16G16B16A16_UNORM, 0)] };
        let caster = Pipeline::new(
            device,
            caster_pass,
            &PipelineDescription { name: "model tile casters", vertex: "modelTileShadowVertex", fragment: "", groups: &[nothing, draws], buffers: &[shadow], cull: Cull::None, stencil: None, color: Color::Kept, ..standing },
        )?;
        let mut next = || world.next().expect("four pipelines");
        Ok(Pipelines { standing: next(), rising: next(), compact_standing: next(), compact_rising: next(), caster })
    }
}

/// A run of a tile's indices, one draw.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Run {
    pub indices: Range<u32>,
    /// The vertex the indices count from: a model's first in a tile of version 7, 0 in one of version 6.
    pub first_vertex: u32,
    /// How tall the run's model is, as its draw says it (`CompactTile::draw_height`): whole metres, 0 for a height not known.
    pub height: u32,
}

/// What a frame draws of a tile: all of it, or what is left when some of its models are hidden.
type Runs = Arc<[Run]>;

/// The models as runs of the index buffer, in its order, or none when one
/// of them does not hold whole triangles inside the buffer. A model is given
/// by its id, its first index, its index count, the vertex its indices count from and its height as its draw says it.
fn model_ranges<'a>(models: impl Iterator<Item = (&'a str, usize, usize, usize, u32)>, index_count: usize) -> Vec<(String, Run)> {
    let mut ranges = Vec::new();
    for (id, first, count, first_vertex, height) in models {
        if first % 3 != 0 || count % 3 != 0 || first + count > index_count {
            return Vec::new();
        }
        ranges.push((id.to_owned(), Run { indices: first as u32..(first + count) as u32, first_vertex: first_vertex as u32, height }));
    }
    ranges.sort_by_key(|(_, run)| run.indices.start);
    ranges
}

/// The runs of the models that are not in `hidden`, in the order of
/// `models`, a model after another in one run when their indices count from one vertex and their draws say one height.
fn runs_without(models: &[(String, Run)], hidden: &BTreeSet<String>) -> Vec<Run> {
    let mut runs: Vec<Run> = Vec::new();
    for (id, run) in models {
        if hidden.contains(id) || run.indices.is_empty() {
            continue;
        }
        match runs.last_mut() {
            Some(last) if last.indices.end == run.indices.start && last.first_vertex == run.first_vertex && last.height == run.height => last.indices.end = run.indices.end,
            _ => runs.push(run.clone()),
        }
    }
    runs
}

/// What the frame draws of a mesh, a call a run: the run's height rides above the record in the instance index (model-tile.wgsl).
fn draw_mesh(pass: &mut Pass<'_>, mesh: &ModelTileMesh, runs: &[Run], record: u32) {
    pass.set_vertex_buffer(0, &mesh.vertices, 0);
    pass.set_index_buffer(&mesh.indices, 0, mesh.index_type());
    for run in runs {
        let instance = record | run.height << CompactTile::DRAW_RECORD_BITS;
        pass.draw_indexed(run.indices.clone(), run.first_vertex as i32, instance..instance + 1);
    }
}

/// A tile the frame draws: its mesh, its record, whether it is still coming
/// up, and its runs, fewer than the whole tile's when some of its models are hidden.
struct Item {
    mesh: Arc<ModelTileMesh>,
    record: u32,
    is_rising: bool,
    runs: Runs,
}

/// A standing tile whose models cast shadows of their own into a window of
/// the light: its mesh, its record under the window's light, and the runs of
/// its shadow indices.
type CasterItem = (Arc<ModelTileMesh>, u32, Vec<Range<u32>>);

/// What a frame's model tiles came to, for the diagnostics and the tests.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ModelTileStats {
    /// The tiles the frame asked the store for.
    pub wanted: usize,
    /// Of those, the ones on their way.
    pub pending: usize,
    /// The tiles the frame draws.
    pub drawn: usize,
    /// The bytes the loaded tiles hold on the GPU.
    pub resident_bytes: u64,
}

/// The source of a subsystem that has no store yet.
struct NoTiles;

impl TileBytes for NoTiles {
    fn tile(&self, _: Tile) -> Result<crate::versioned_tiles::source::Outcome, crate::tiles::archive::ArchiveError> {
        Ok(crate::versioned_tiles::source::Outcome::ZoomMissing)
    }
}

/// The source a store reads, and what it was made with: another of these is another store.
#[derive(Debug, Clone, PartialEq)]
struct StoreKey {
    location: Location,
    headers: Vec<(String, String)>,
    disk_bytes: u64,
}

impl StoreKey {
    /// What the settings ask for, `None` where they name no source.
    fn of(settings: &ModelArchiveSettings) -> Option<StoreKey> {
        let location = settings.source.clone()?;
        Some(StoreKey { location, headers: settings.request_headers.clone(), disk_bytes: settings.disk_cache_size_in_bytes })
    }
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
    let scale = size / f64::from(ModelTileContents::TILE_EXTENT);
    ([scale, 0.0, 0.0, 0.0, 0.0, scale, 0.0, 0.0, 0.0, 0.0, scale, 0.0, x, y, 0.0, 1.0], scale)
}

/// What a frame's wanted tiles are a function of: with the same the last frame's stand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct WantedOf {
    /// Whether the models draw at all: on the flat map, from their zoom on.
    is_raised: bool,
    coverage_version: u32,
    /// The zoom of the frame's finest map tiles.
    base_zoom: i32,
    /// The map tile the camera looks at, and how far round it the models stand.
    center: (i32, i32),
    reach: Option<i32>,
    /// What the distances from the eye are read from, bit for bit: the eye,
    /// the plane's pan and size, the camera's zoom and the fall of the detail.
    distance: [u64; 8],
}

/// The models of the model tiles, drawn.
pub struct ModelTilesSubsystem {
    device: Arc<Device>,
    pipelines: Pipelines,
    material_layout: GroupLayout,
    /// In the textures' place for a tile that has none.
    nothing: Group,
    sampler: Sampler,
    draws_layout: GroupLayout,
    draws: Buffer,
    draws_group: Group,
    /// The frame's darkness and lights (`ModelTileLightingUniform`).
    lighting: Buffer,
    lighting_group: Group,
    written: [u64; FRAMES],
    standing: SharedGroup,
    /// Where the drawn tiles name their models.
    drawn_models: SharedDrawnModels,
    /// The map's buildings as the last frame stood them.
    standing_buildings: SharedStanding,
    settings: ModelArchiveSettings,
    rise_seconds: f64,
    cache_dir: Option<PathBuf>,
    clears_disk: bool,
    decodes_textures: bool,
    /// The tiles' store, `None` for a map whose settings name no source of models.
    store: Option<(StoreKey, VersionedTileStore<ModelTileMesh>)>,
    /// What the store's threads read the tiles from: another in its place for other headers.
    bytes: Arc<std::sync::RwLock<Arc<dyn TileBytes>>>,
    /// The model tiles the app gave the map (`MapEngine::set_local_tiles`).
    local: LocalTiles,
    rise: ExtrusionRise<Slot>,
    /// The tiles the last frame drew, which stay on screen while the tiles in their place load.
    shown: HashSet<Slot>,
    /// The tiles the frame wants, and what they were worked out from.
    wanted: Vec<Slot>,
    wanted_tiles: Vec<Tile>,
    wanted_of: Option<WantedOf>,
    /// The tiles the frame draws, and the name of what they were planned from.
    drawn: Vec<Slot>,
    planned_of: Option<u64>,
    shown_name: u64,
    states: HashMap<Tile, TileState>,
    ready: HashMap<Tile, Arc<ModelTileMesh>>,
    pending: HashSet<Tile>,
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
    cuts: HashMap<usize, (Weak<ModelTileMesh>, Option<Runs>)>,
    stats: ModelTileStats,
}

impl ModelTilesSubsystem {
    /// `standing` is the frame the buildings are drawn by. `drawn_models` is where the drawn tiles name their models,
    /// whose buildings the map's tiles leave out, and `standing_buildings`
    /// where those tiles say which buildings stand.
    /// `cache_dir` is the host's folder for what is kept on disk.
    #[allow(clippy::too_many_arguments)]
    pub fn new(device: &Arc<Device>, pass: &FramePass, caster_pass: &FramePass, casters: SharedCasters, standing: (GroupLayout, SharedGroup), drawn_models: SharedDrawnModels, standing_buildings: SharedStanding, settings: &ModelArchiveSettings, rise_seconds: f64, cache_dir: Option<PathBuf>, clears_disk: bool) -> Result<ModelTilesSubsystem, VulkanError> {
        let draws_layout = GroupLayout::new(device, "model tile draws", &[Binding::Storage])?;
        let material_layout = GroupLayout::new(device, "model tile textures", &[Binding::Image, Binding::Sampler])?;
        let lighting_layout = GroupLayout::new(device, "model tile lighting", &[Binding::Uniform])?;
        let nothing_layout = GroupLayout::new(device, "nothing", &[])?;
        let nothing = Group::new(&nothing_layout, "nothing", &[])?;
        let pipelines = Pipelines::new(device, pass, caster_pass, &standing.0, &draws_layout, &material_layout, &lighting_layout, &nothing_layout)?;
        let lighting = Buffer::per_frame(device, "model tile lighting", vk::BufferUsageFlags::UNIFORM_BUFFER, LIGHTING_BYTES as u64)?;
        let lighting_group = Group::new(&lighting_layout, "model tile lighting", &[Resource::Buffer(&lighting)])?;
        let (draws, draws_group) = draws_of(device, &draws_layout, 32)?;
        let mut subsystem = ModelTilesSubsystem {
            device: device.clone(),
            pipelines,
            material_layout,
            nothing,
            // A facade is seen at a slant more often than head on.
            sampler: Sampler::of_levels(device, 4)?,
            draws_layout,
            draws,
            draws_group,
            lighting,
            lighting_group,
            written: [0; FRAMES],
            standing: standing.1,
            drawn_models,
            standing_buildings,
            settings: settings.clone(),
            rise_seconds,
            cache_dir,
            clears_disk,
            decodes_textures: false,
            store: None,
            bytes: Arc::new(std::sync::RwLock::new(Arc::new(NoTiles))),
            local: LocalTiles::default(),
            rise: ExtrusionRise::new(),
            shown: HashSet::new(),
            wanted: Vec::new(),
            wanted_tiles: Vec::new(),
            wanted_of: None,
            drawn: Vec::new(),
            planned_of: None,
            shown_name: 0,
            states: HashMap::new(),
            ready: HashMap::new(),
            pending: HashSet::new(),
            records: Vec::new(),
            items: Vec::new(),
            casters,
            caster_items: [Vec::new(), Vec::new(), Vec::new()],
            caster_contents: [0; 3],
            hidden: Arc::default(),
            cuts: HashMap::new(),
            stats: ModelTileStats::default(),
        };
        subsystem.remake_store();
        Ok(subsystem)
    }

    /// Takes new settings. Another source or another disk quota is another
    /// store, and the tiles load again. Other headers alone ask the same
    /// source again, the tiles drawn staying meanwhile (`refresh`). The
    /// rest applies to the open map.
    pub fn set_settings(&mut self, settings: &ModelArchiveSettings, rise_seconds: f64) {
        self.rise_seconds = rise_seconds;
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

    /// The tiles the app gives in place of the source's, read by the loads from now on.
    pub fn set_local_tiles(&mut self, local: LocalTiles) {
        self.local = local;
        self.store = None;
        self.remake_store();
    }

    /// Reads the tiles again, for a source whose tiles may have changed.
    /// The ones in view draw as they are until their new contents are on
    /// the GPU, and give way to them between two frames, with no rise out
    /// of the ground. Each is asked for by its ETag. One the source has no
    /// more goes, and the tiles out of view are let go of. `refreshed` says
    /// when it is done.
    pub fn refresh(&mut self) {
        if let Some((_, store)) = &mut self.store {
            self.bytes.read().expect("the tiles' source").refresh();
            store.refresh();
        }
    }

    /// The tiles at these addresses asked for again, alone: the app gave other ones for them, or took its own back.
    pub fn refresh_tiles(&mut self, tiles: &[Tile]) {
        if let Some((_, store)) = &mut self.store {
            store.refresh_tiles(tiles);
        }
    }

    /// How a refresh ends by the last frame, `None` while a tile it wanted
    /// has no answer. A map without a source of models has nothing to ask for.
    pub fn refreshed(&self) -> Option<Refreshed> {
        self.store.as_ref().map_or(Some(Refreshed::Current), |(_, store)| store.refreshed())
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

    /// Decodes the tiles' textures as they load even where the GPU samples
    /// ASTC: the path of a GPU that does not, which a test draws by.
    pub fn set_decodes_textures(&mut self, decodes: bool) {
        if self.decodes_textures != decodes {
            self.decodes_textures = decodes;
            self.store = None;
            self.remake_store();
        }
    }

    fn remake_store(&mut self) {
        match (StoreKey::of(&self.settings), &mut self.store) {
            (Some(key), Some((held, store))) if *held == key => store.set_cost_limit(self.settings.memory_budget_in_bytes),
            (Some(key), _) => {
                let source = VersionedTileSource::new(KIND, &key.location, &key.headers, self.cache_dir.as_deref(), key.disk_bytes, self.clears_disk);
                self.set_bytes(key, Arc::new(source));
            }
            (None, _) => self.store = None,
        }
        if self.store.is_none() {
            self.forget_plan();
        }
    }

    fn set_bytes(&mut self, key: StoreKey, bytes: Arc<dyn TileBytes>) {
        let maker = Maker { device: self.device.clone(), material: self.material_layout.clone(), sampler: self.sampler.clone(), decodes: self.decodes_textures };
        self.bytes = Arc::new(std::sync::RwLock::new(bytes));
        let (fetched, read, local) = (self.bytes.clone(), self.bytes.clone(), self.local.clone());
        let source = |bytes: &std::sync::RwLock<Arc<dyn TileBytes>>| bytes.read().expect("the tiles' source").clone();
        let fetcher = move |tile, held: Option<&_>| local.fetch(source(&fetched).as_ref(), tile, held, KIND, SOURCE_HINT);
        let store = VersionedTileStore::new(KIND, Arc::new(fetcher), Box::new(move |tile, data| maker.load(source(&read).as_ref(), tile, data)), self.settings.memory_budget_in_bytes);
        self.store = Some((key, store));
        self.forget_plan();
    }

    /// Starts the frame's tiles over: another store holds other tiles.
    fn forget_plan(&mut self) {
        self.shown.clear();
        self.drawn.clear();
        (self.wanted_of, self.planned_of, self.shown_name) = (None, None, 0);
    }

    /// Whether tiles are on their way.
    pub fn is_loading(&self) -> bool {
        self.store.as_ref().is_some_and(|(_, store)| store.loading() > 0)
    }

    /// The wanted tiles that are not in yet.
    pub fn pending(&self) -> usize {
        self.stats.pending
    }

    /// Whether a tile is coming up out of the ground.
    pub fn is_rising(&self) -> bool {
        self.rise.is_animating()
    }

    pub fn stats(&self) -> ModelTileStats {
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

    fn record(&mut self, context: &FrameContext) {
        self.records.clear();
        self.items.clear();
        self.caster_items.iter_mut().for_each(Vec::clear);
        self.stats = ModelTileStats::default();
        let Some((_, store)) = &mut self.store else {
            *self.drawn_models.lock().expect("the drawn models") = DrawnModels::default();
            return;
        };
        let view = context.view;
        let settings = &self.settings;
        let is_raised = view.presentation.surface_mode == SurfaceMode::Flat && context.planning_zoom >= settings.minimum_zoom;
        let now = Instant::now();
        store.take_landed(now);
        let [center_x, center_y] = view.center_in_tiles.map(|place| place.floor() as i32);
        let distance = Distance { eye: view.camera.eye, flat: view.presentation.flat, zoom_drop: settings.distance_zoom_drop, coarsest: *planner::ZOOMS.start() };
        let ([eye_x, eye_y, eye_z], [pan_x, pan_y]) = (distance.eye, distance.flat.pan);
        let wanted_of = WantedOf {
            is_raised,
            coverage_version: view.content.coverage_version,
            base_zoom: view.target_zoom,
            center: (center_x, center_y),
            reach: planner::reach(&view.content.bands),
            distance: [eye_x, eye_y, eye_z, pan_x, pan_y, distance.flat.render_map_size, context.planning_zoom, distance.zoom_drop].map(f64::to_bits),
        };
        if self.wanted_of != Some(wanted_of) {
            self.wanted_of = Some(wanted_of);
            let last = std::mem::take(&mut self.wanted);
            // Below the models' zoom nothing is loaded ahead.
            if is_raised {
                let targets: Vec<Slot> = view.content.targets.iter().map(|target| Slot { tile: Tile { z: target.tile.z, x: target.tile.x, y: target.tile.y }, wrap: target.tile.wrap }).collect();
                self.wanted = planner::wanted_tiles(&targets, wanted_of.base_zoom, context.planning_zoom, wanted_of.center, wanted_of.reach, &distance, &last);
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
        // What the plan is a function of: while it stays, the last frame's draws stand.
        let mut planned_of = std::collections::hash_map::DefaultHasher::new();
        (&self.wanted, store.resident_version(), self.shown_name).hash(&mut planned_of);
        for tile in &self.wanted_tiles {
            (ready.contains_key(tile), pending.contains(tile)).hash(&mut planned_of);
        }
        let planned_of = planned_of.finish();
        if self.planned_of != Some(planned_of) {
            self.planned_of = Some(planned_of);
            self.drawn.clear();
            if !self.wanted.is_empty() {
                self.states.clear();
                self.states.extend(self.wanted_tiles.iter().map(|tile| (*tile, if ready.contains_key(tile) { TileState::Ready } else if pending.contains(tile) { TileState::Pending } else { TileState::Absent })));
                let states = &self.states;
                self.drawn = planner::plan(&self.wanted, |tile| states.get(&tile).copied().unwrap_or(TileState::Absent), |tile| store.is_resident(tile), &self.shown);
            }
            // The tiles are in the flat map's space and draw there alone. Below their zoom they draw nothing.
            self.shown.clear();
            self.shown.extend(&self.drawn);
            // The name of what is shown, whatever its order.
            self.shown_name = self.drawn.iter().fold(self.drawn.len() as u64, |name, tile| {
                let mut hasher = std::collections::hash_map::DefaultHasher::new();
                tile.hash(&mut hasher);
                name ^ hasher.finish()
            });
        }
        // A tile standing in for a wanted one is held as a wanted one is.
        for drawn in &self.drawn {
            if !ready.contains_key(&drawn.tile)
                && let Some(mesh) = store.held_mesh(drawn.tile)
            {
                ready.insert(drawn.tile, mesh);
            }
        }
        {
            let standing = self.standing_buildings.lock().expect("the standing buildings");
            let overlap = |a: &Slot, b: &Slot| a.wrap == b.wrap && share_ground(a.tile, b.tile);
            // Over standing buildings a tile takes the height of the ones that have stood the longest.
            // One a refresh filled is no tile coming into view: the source has had something here since.
            let standing_since = |tile: &Slot| if store.is_newly_filled(tile.tile) { Some(f64::NEG_INFINITY) } else { standing.iter().filter(|standing| standing.square.wrap == tile.wrap && share_ground(standing.square.tile, tile.tile)).map(|standing| standing.since).reduce(f64::min) };
            self.rise.advance_over(&self.drawn, context.time_seconds, self.rise_seconds, overlap, standing_since);
        }
        self.stats = ModelTileStats { wanted: self.wanted_tiles.len(), pending: self.pending.len(), drawn: 0, resident_bytes: 0 };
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
        for drawn_tile in &self.drawn {
            let Some(mesh) = self.ready.get(&drawn_tile.tile) else { continue };
            if named.insert(mesh.tile) {
                drawn_models.extend(mesh.model_ids.iter().cloned());
            }
            // Without the models the app has hidden, and not at all when those are all it holds.
            let runs = if self.hidden.is_empty() || mesh.models.is_empty() {
                None
            } else {
                let key = Arc::as_ptr(mesh) as usize;
                let (_, runs) = self.cuts.entry(key).or_insert_with(|| {
                    known_cuts.remove(&key).filter(|(known, _)| known.as_ptr() == Arc::as_ptr(mesh)).unwrap_or_else(|| {
                        let holds_hidden = mesh.model_ids.iter().any(|id| self.hidden.contains(id));
                        (Arc::downgrade(mesh), holds_hidden.then(|| runs_without(&mesh.models, &self.hidden).into()))
                    })
                });
                runs.clone()
            };
            let runs = runs.unwrap_or_else(|| mesh.whole.clone());
            if runs.is_empty() {
                continue;
            }
            let (placed, scale) = placement(&view.presentation.flat, mesh.tile, drawn_tile.wrap);
            // Coming up out of the ground whole: the tile is lowered by what
            // is left of its tallest model's height, so its models keep
            // their shape and the tallest tops come out first.
            let height_scale = self.rise.height_scale(drawn_tile, context.time_seconds);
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
                let every_run = shadow_runs(&shadow.models, |model| !self.hidden.contains(&model.id));
                for (window, light) in lights.iter().enumerate() {
                    let Some((light_projection_view, light_volume)) = light else { continue };
                    if every_run.is_empty() || !light_volume.holds_sphere(center, radius) {
                        continue;
                    }
                    // The far window goes without the models whose shadow no receiver reads from it.
                    let hole = shadows.and_then(|shadows| shadows.far_hole.as_ref()).filter(|_| window == 1);
                    let shadow_runs = hole.map_or_else(|| every_run.clone(), |hole| shadow_runs(&shadow.models, |model| !self.hidden.contains(&model.id) && !model.is_inside(hole, [placed[12], placed[13]], scale)));
                    if shadow_runs.is_empty() {
                        continue;
                    }
                    let record = (self.records.len() / DRAW_BYTES) as u32;
                    push_record(&mut self.records, &matrix::multiply(light_projection_view, &model), 0.0);
                    // What the tile casts on the map, whatever the camera does.
                    (Arc::as_ptr(mesh) as usize, drawn_tile.wrap, &shadow_runs).hash(&mut caster_contents[window]);
                    self.caster_items[window].push((mesh.clone(), record, shadow_runs));
                }
            }
            if !volume.holds_sphere(center, radius) {
                continue;
            }
            let record = (self.records.len() / DRAW_BYTES) as u32;
            push_record(&mut self.records, &model, depth_bias);
            self.items.push(Item { mesh: mesh.clone(), record, is_rising: height_scale < 1.0, runs });
        }
        self.caster_contents = caster_contents.map(|contents| contents.finish());
        store.evict();
        self.stats.drawn = self.items.len();
        self.stats.resident_bytes = store.resident_cost();
        // The frame's handles of the meshes go with it: a tile let go is freed.
        self.ready.clear();
        let hidden = self.hidden.intersection(&drawn_models).cloned().collect();
        let mut shared = self.drawn_models.lock().expect("the drawn models");
        share(&mut shared.drawn, drawn_models);
        share(&mut shared.hidden, hidden);
    }

    /// The models' own shadows into a window of the light: their shadow meshes, depth alone.
    fn encode_casters(&self, pass: &mut Pass<'_>, window: usize) {
        let items = &self.caster_items[window];
        if items.is_empty() {
            return;
        }
        pass.set_pipeline(&self.pipelines.caster);
        pass.set_group(1, &self.draws_group);
        for (mesh, record, runs) in items {
            let Some(shadow) = &mesh.shadow else { continue };
            pass.set_vertex_buffer(0, &shadow.vertices, 0);
            pass.set_index_buffer(&shadow.indices, 0, vk::IndexType::UINT32);
            for run in runs {
                pass.draw_indexed(run.clone(), 0, *record..*record + 1);
            }
        }
    }

    fn encode_tiles(&self, pass: &mut Pass<'_>) {
        if self.items.is_empty() {
            return;
        }
        let standing = self.standing.lock().expect("the standing frame");
        let pipelines = &self.pipelines;
        for (pipeline, compact, rising) in [(&pipelines.standing, false, false), (&pipelines.compact_standing, true, false), (&pipelines.rising, false, true), (&pipelines.compact_rising, true, true)] {
            let mut items = self.items.iter().filter(|item| item.is_rising == rising && item.mesh.is_compact() == compact).peekable();
            if items.peek().is_none() {
                continue;
            }
            pass.set_pipeline(pipeline);
            pass.set_group(0, &standing);
            pass.set_group(1, &self.draws_group);
            pass.set_group(3, &self.lighting_group);
            pass.set_stencil_reference(stencil::SURFACE_MASK_BIT);
            for item in items {
                pass.set_group(2, item.mesh.material.as_ref().unwrap_or(&self.nothing));
                draw_mesh(pass, &item.mesh, &item.runs, item.record);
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
        let models = model_ranges([("a", 0, 30, 0, 0), ("c", 60, 30, 0, 0), ("b", 30, 30, 0, 0), ("a", 90, 30, 0, 0)].into_iter(), 120);
        assert_eq!(models.iter().map(|(id, _)| id.as_str()).collect::<Vec<_>>(), ["a", "b", "c", "a"]);
        let hidden = |ids: &[&str]| ids.iter().map(|id| (*id).to_owned()).collect::<BTreeSet<_>>();
        let run = |indices: Range<u32>, first_vertex| Run { indices, first_vertex, height: 0 };
        assert_eq!(runs_without(&models, &hidden(&[])), [run(0..120, 0)]);
        assert_eq!(runs_without(&models, &hidden(&["b"])), [run(0..30, 0), run(60..120, 0)]);
        // Every model of an id goes, and a tile of hidden models alone draws nothing.
        assert_eq!(runs_without(&models, &hidden(&["a", "elsewhere"])), [run(30..90, 0)]);
        assert!(runs_without(&models, &hidden(&["a", "b", "c"])).is_empty());
        // The models of version 7 count from a vertex each, so each is a run, one with no triangle none.
        let compact = model_ranges([("a", 0, 30, 0, 0), ("b", 30, 0, 20, 0), ("c", 30, 30, 24, 0)].into_iter(), 60);
        assert_eq!(runs_without(&compact, &hidden(&[])), [run(0..30, 0), run(30..60, 24)]);
        assert_eq!(runs_without(&compact, &hidden(&["a"])), [run(30..60, 24)]);
    }

    /// Each version of the format has its entry points, and the vertex and the lights of version 7 are the ones they read.
    #[test]
    fn the_shader_has_the_entry_points_of_both_versions() {
        let module = naga::front::wgsl::parse_str(&globe_shader(SHADER, false)).expect("the shader parses");
        for name in ["modelTileVertex", "modelTileFragment", "compactModelTileVertex", "compactModelTileFragment", "modelTileShadowVertex"] {
            assert!(module.entry_points.iter().any(|entry| entry.name == name), "{name}");
        }
        assert_eq!((CompactTile::VERTEX_STRIDE, CompactTile::NORMAL_OFFSET, CompactTile::COLOUR_OFFSET, CompactTile::LIGHT_OFFSET, CompactTile::WALL_OFFSET, CompactTile::WINDOW_OFFSET), (20, 6, 8, 11, 12, 16));
        assert_eq!(usize::from(CompactTile::LIGHT_COUNT), crate::scene::ModelLightingSettings::MAXIMUM_LIGHT_COUNT);
    }

    /// A model that stands in for no building casts by its own shadow mesh, and a hidden one casts nothing.
    #[test]
    fn the_models_with_shadow_meshes_cast_by_them() {
        // A house with no shadow mesh, two objects with two and three triangles, and one whose range is no triangles.
        let (near, far) = ([[0.0; 3], [10.0, 10.0, 5.0]], [[90.0, 0.0, 0.0], [100.0, 10.0, 5.0]]);
        let models = shadow_ranges([("house", 0, 0, near), ("pier", 6, 9, far), ("bridge", 0, 6, near), ("broken", 15, 4, near)].into_iter(), 19);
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
    }

    /// The format does not promise whole triangles: such a tile draws whole.
    #[test]
    fn a_table_that_cuts_a_triangle_or_leaves_the_buffer_gives_no_ranges() {
        assert!(model_ranges([("a", 0, 31, 0, 0)].into_iter(), 90).is_empty());
        assert!(model_ranges([("a", 1, 30, 0, 0)].into_iter(), 90).is_empty());
        assert!(model_ranges([("a", 60, 60, 0, 0)].into_iter(), 90).is_empty());
    }

    #[test]
    fn the_tiles_are_asked_for_at_the_zooms_of_the_pyramid() {
        assert_eq!(KIND.zooms, planner::ZOOMS.collect::<Vec<_>>());
    }

    /// Another template, archive, set of headers or disk quota is another store, and how the models are drawn is not.
    #[test]
    fn the_store_is_another_with_another_source() {
        let settings = crate::settings::MapSettings::day("en").model_archive;
        let key = |change: &dyn Fn(&mut ModelArchiveSettings)| {
            let mut changed = settings.clone();
            change(&mut changed);
            StoreKey::of(&changed)
        };
        let held = StoreKey::of(&settings);
        assert!(held.is_some());
        let template = "https://example.org/own/{z}/{x}/{y}.tile";
        let addressed = key(&|settings| settings.source = Some(Location::Addresses(template.to_owned())));
        assert_eq!(addressed.as_ref().map(|key| &key.location), Some(&Location::Addresses(template.to_owned())));
        assert_ne!(addressed, held);
        assert_ne!(key(&|settings| settings.source = Some(Location::Archive(template.to_owned()))), addressed);
        assert_ne!(key(&|settings| settings.request_headers = vec![("X-Key".to_owned(), "a".to_owned())]), held);
        assert_ne!(key(&|settings| settings.disk_cache_size_in_bytes = 0), held);
        assert_eq!(key(&|settings| (settings.memory_budget_in_bytes, settings.minimum_zoom) = (0, 15.0)), held);
        assert_eq!(key(&|settings| settings.source = None), None);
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

    #[test]
    fn the_levels_of_a_texture_lie_level_by_level_a_layer_after_another() {
        let texture = model_tile::contents::Texture { width: 8, height: 8, mip_level_count: 2, block_edge: 4, layer_count: 2 };
        let levels = texture_levels(&texture, |level| texture.layer_byte_count(level));
        let places: Vec<(u32, u32, u64, [u32; 2])> = levels.iter().map(|level| (level.level, level.layer, level.offset, level.size)).collect();
        // Four blocks of 16 bytes a layer of the first level, one of the second.
        assert_eq!(places, [(0, 0, 0, [8, 8]), (0, 1, 64, [8, 8]), (1, 0, 128, [4, 4]), (1, 1, 144, [4, 4])]);
        assert_eq!(astc_format(6), Some(vk::Format::ASTC_6X6_UNORM_BLOCK));
        assert_eq!(astc_format(7), None);
    }
}
