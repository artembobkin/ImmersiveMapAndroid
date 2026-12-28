// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The trees of the flat map's woods and parks (the web's
//! `TreeSubsystem`, `TreeModelStore` and `treeInstanceRanges`, the Swift
//! `TreeRenderSubsystem`, `TreeDrawer` and `TreeBuildingClearance`): the
//! engine's tree models, one for each kind of tree, instanced over each
//! tile's trees (the arena's tree instances, placed by the parser), opaque
//! into the world pass after the buildings. The trees draw from the map's
//! tiles (`tree_coverage::plan`), from the camera zoom the settings name
//! (`TreeSettings::minimum_zoom`), and rise out of the ground as the
//! buildings do. Below `TreeSettings::full_density_zoom` a tile draws a
//! prefix of each quarter's trees, which are sorted by priority, so the
//! trees thin evenly and a far zoom's trees are among a near zoom's.
//!
//! Which kind a tile's trees are of is asked for the tile as it draws, of
//! the table of the land's zones (`map_frame::trees::TreeZones`): nothing of
//! it is in a parsed tile. A tile of the tropics stands two kinds and draws
//! twice, each draw a share of the trees (`TreeShare`). Every draw has a
//! slot of its own (`tree_tile_bytes`): the model's height and its kind's
//! colours.
//!
//! A tree stands in no building: the buildings come in tiles of their own,
//! so a tile's trees under the roofs drawn over it are left out of the
//! frame (`TreeClearance`).
//!
//! A tree far from the camera draws as a quad with a picture of its model
//! (`tree_sprite_pipeline`): a tree is its model while it stands at least
//! `TreeSettings::sprite_screen_height` of the view's height on screen
//! (`TreeDetail`), and a picture below it. The pictures are the core's
//! (`map_frame::tree_pictures`), drawn the first time a kind stands in a
//! frame (`TreeKindPictures`).
//!
//! A kind's crown and bark are painted with its brush
//! (`map_frame::tree_brush`), one channel with its levels, which the models
//! sample (trees.wgsl group 2 of the models' pipeline) and the pictures have
//! painted into them. A kind with no brush is its palette's gradient alone.
//! The palm's fronds are flat and seen from both sides, so its models draw
//! unculled (`tree_pipeline`).
//!
//! A tree's shadow is a quad with the silhouette of its kind laid on the
//! ground along the sun's rays, drawn into the ground's shadow mask after
//! what the light's windows leave there, and only while the frame has
//! shadows (`tree_shadow_pipeline`). The silhouette is drawn again when the
//! sun moves.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use ash::vk;
use map_frame::buildings::roofs::{BuildingRoofCoverage, Source};
use map_frame::buildings::trees::trees_off_buildings;
use map_frame::planner::T;
use map_frame::tree_brush::TreeBrush;
use map_frame::tree_detail::{self, TreeSide};
use map_frame::tree_pictures::{self, TreeModelPictures, TreeShadowShape};
use map_frame::trees::{TreeShare, TreeZones};
pub use map_style::style::TreeKind;
use map_style::style::TreePalette;

use super::buildings::{STANDING_DEPTH, STANDING_STENCIL};
use super::gpu::TreeGeometry;
use super::loader::TileKey;
use crate::vulkan::passes::{FramePass, Subpass};
use crate::vulkan::pipeline::{Color, Cull, DepthTest, VertexBuffer};
use crate::vulkan::shader::Shader;
use crate::vulkan::image::LevelTexels;
use crate::vulkan::{Binding, Buffer, Device, Frame, Group, GroupLayout, Image, Pipeline, PipelineDescription, Resource, Sampler, VulkanError};

/// The arena's 16-byte tree instance (`tile_parse::trees::TreeInstance`).
pub const TREE_INSTANCE_STRIDE: u64 = 16;
/// One tree tile's uniform slot: the dynamic offsets' alignment.
pub const TREE_TILE_SLOT_BYTES: u64 = 256;
/// A draw's uniform (trees.wgsl `TreeTile`): a matrix, the height scale and
/// the share, and three colours.
pub const TREE_TILE_BYTES: u64 = 128;
/// A kind's uniform (trees.wgsl `TreeKind`): the pictures' shape, their
/// views, and the shadow's axis and extent.
pub const TREE_KIND_BYTES: u64 = 64;

/// What the trees are drawn with, as the host ships it (`map_assets`): the
/// model of each kind of tree with its brush, and the table of where each
/// grows. A kind with no model is not drawn and the others are, one with no
/// brush is not painted, and with no table every tree is a broadleaf one.
#[derive(Clone, Default)]
pub struct TreeAssets {
    models: [Option<Arc<[u8]>>; TreeKind::ALL.len()],
    brushes: [Option<Arc<[u8]>>; TreeKind::ALL.len()],
    zones: Option<Arc<[u8]>>,
}

/// The files by their sizes: their bytes are not for a log.
impl std::fmt::Debug for TreeAssets {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let size = |bytes: &Option<Arc<[u8]>>| bytes.as_ref().map(|bytes| bytes.len());
        f.debug_struct("TreeAssets").field("model_bytes", &self.models.each_ref().map(size)).field("brush_bytes", &self.brushes.each_ref().map(size)).field("zone_bytes", &size(&self.zones)).finish()
    }
}

impl TreeAssets {
    pub fn new(models: impl IntoIterator<Item = (TreeKind, Arc<[u8]>)>, zones: Option<Arc<[u8]>>) -> TreeAssets {
        let mut assets = TreeAssets { zones, ..Default::default() };
        for (kind, bytes) in models {
            assets.models[kind as usize] = Some(bytes);
        }
        assets
    }

    /// The kinds' brushes, each the KTX file `map_assets` ships.
    pub fn with_brushes(mut self, brushes: impl IntoIterator<Item = (TreeKind, Arc<[u8]>)>) -> TreeAssets {
        for (kind, bytes) in brushes {
            self.brushes[kind as usize] = Some(bytes);
        }
        self
    }
}

/// One level of detail of the model: its vertices and indices in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TreeModelLevel {
    pub vertex_offset: u32,
    pub vertex_count: u32,
    pub index_offset: u32,
    pub index_count: u32,
}

/// The tree model's tables (the Swift `TreeModelContents`, whose comment is
/// the format's reference): the file is drawn from as it is, one buffer.
///
/// The file is little-endian. A 24-byte header: the magic `IMTR`, the
/// format version (2), the count of levels of detail, the model's height
/// and its radius about the trunk in metres (two floats), and a reserved
/// word. Then one 16-byte entry per level, the near level first: the byte
/// offset and count of its vertices, the byte offset and count of its
/// indices, every offset from the file's start and 256-byte aligned. A
/// vertex is 20 bytes: the position in metres, z up, the trunk's foot at
/// the origin (three floats), four signed bytes of the normal and four
/// unsigned ones of shading. What they mean is the vertex's kind: a plain
/// or a painted surface, a cap of the crown, a palm's frond or a thin
/// branch (the core's `map-assets/trees/README.md` has the table, and
/// trees.wgsl reads it). The indices are 16-bit, wound counter-clockwise
/// seen from outside.
#[derive(Debug, Clone, PartialEq)]
pub struct TreeModelContents {
    /// The levels of detail, the near one first.
    pub levels: Vec<TreeModelLevel>,
    pub height_metres: f32,
    pub radius_metres: f32,
}

impl TreeModelContents {
    pub const MAGIC: [u8; 4] = *b"IMTR";
    pub const FORMAT_VERSION: u32 = 2;
    pub const HEADER_BYTES: usize = 24;
    pub const LEVEL_ENTRY_BYTES: usize = 16;
    pub const VERTEX_STRIDE: u64 = 20;
    pub const INDEX_STRIDE: usize = 2;
    pub const BLOCK_ALIGNMENT: u32 = 256;

    /// Reads the tables of a model file and checks that every level's
    /// geometry lies within the file and every index names a vertex.
    pub fn read(bytes: &[u8]) -> Result<TreeModelContents, String> {
        let u32_at = |at: usize| u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
        let f32_at = |at: usize| f32::from_bits(u32_at(at));
        if bytes.len() < Self::HEADER_BYTES {
            return Err("the file is shorter than its header".to_owned());
        }
        if bytes[..4] != Self::MAGIC {
            return Err("the file does not start with the magic".to_owned());
        }
        let version = u32_at(4);
        if version != Self::FORMAT_VERSION {
            return Err(format!("the file is of format version {version}, the engine reads {}", Self::FORMAT_VERSION));
        }
        let level_count = u32_at(8) as usize;
        if !(1..=8).contains(&level_count) {
            return Err(format!("the file holds {level_count} levels of detail"));
        }
        let height_metres = f32_at(12);
        let radius_metres = f32_at(16);
        if !(height_metres > 0.0 && height_metres.is_finite() && radius_metres >= 0.0 && radius_metres.is_finite()) {
            return Err("the model's size is not a positive number".to_owned());
        }
        if bytes.len() < Self::HEADER_BYTES + level_count * Self::LEVEL_ENTRY_BYTES {
            return Err("the file is shorter than its level table".to_owned());
        }
        let mut levels = Vec::with_capacity(level_count);
        for index in 0..level_count {
            let entry = Self::HEADER_BYTES + index * Self::LEVEL_ENTRY_BYTES;
            let level = TreeModelLevel { vertex_offset: u32_at(entry), vertex_count: u32_at(entry + 4), index_offset: u32_at(entry + 8), index_count: u32_at(entry + 12) };
            let end = |offset: u32, count: u32, stride: u64| u64::from(offset) + u64::from(count) * stride;
            let fits = level.vertex_count > 0
                && level.vertex_count <= 65_536
                && level.index_count > 0
                && level.index_count.is_multiple_of(3)
                && level.vertex_offset.is_multiple_of(Self::BLOCK_ALIGNMENT)
                && level.index_offset.is_multiple_of(Self::BLOCK_ALIGNMENT)
                && end(level.vertex_offset, level.vertex_count, Self::VERTEX_STRIDE) <= bytes.len() as u64
                && end(level.index_offset, level.index_count, Self::INDEX_STRIDE as u64) <= bytes.len() as u64;
            if !fits {
                return Err(format!("level {index} lies outside the file"));
            }
            let indices = &bytes[level.index_offset as usize..][..level.index_count as usize * Self::INDEX_STRIDE];
            if let Some(vertex) = indices.as_chunks::<2>().0.iter().map(|pair| u32::from(u16::from_le_bytes(*pair))).find(|&vertex| vertex >= level.vertex_count) {
                return Err(format!("level {index} names vertex {vertex} of {}", level.vertex_count));
            }
            levels.push(level);
        }
        Ok(TreeModelContents { levels, height_metres, radius_metres })
    }

    /// The level drawn at `level` (0 the near one), the farthest the file has past its count.
    pub fn level(&self, level: usize) -> TreeModelLevel {
        self.levels[level.min(self.levels.len() - 1)]
    }
}

/// Which of a tile's trees draw this frame (the web's `treeInstanceRanges`):
/// the first `share` of each quarter run of `starts` that `quarters` draws,
/// a quarter at a time and never joined (each is thinned on its own), at
/// least one tree of a run that has any. Without quarter starts the tile's
/// trees are one run, drawn only by a whole tile. `count` is the tile's
/// trees. The ranges are half-open.
pub fn instance_ranges(count: u32, starts: &[u32], quarters: u8, share: f32) -> Vec<(u32, u32)> {
    use super::buildings::{QUARTER_COUNT, QUARTERS_ALL};
    let mut runs = Vec::new();
    if starts.len() == QUARTER_COUNT + 1 {
        for quarter in 0..QUARTER_COUNT {
            if quarters & (1 << quarter) != 0 {
                runs.push((starts[quarter], starts[quarter + 1].min(count)));
            }
        }
    } else if quarters == QUARTERS_ALL {
        runs.push((0, count));
    }
    runs.into_iter()
        .filter(|(start, end)| end > start)
        .map(|(start, end)| {
            let length = end - start;
            let drawn = ((length as f32 * share).ceil() as u32).clamp(1, length);
            (start, start + drawn)
        })
        .collect()
}

/// The trees' frame uniform (standing-frame.wgsl `TreeFrame`): the light, normalized.
pub fn tree_frame_bytes(light: [f32; 3]) -> [u8; super::buildings::TREE_FRAME_BYTES as usize] {
    let length = (light[0] * light[0] + light[1] * light[1] + light[2] * light[2]).sqrt();
    let length = if length > 0.0 { length } else { 1.0 };
    floats([light[0] / length, light[1] / length, light[2] / length, 0.0])
}

/// Little-endian floats, for a uniform of `BYTES`.
fn floats<const COUNT: usize, const BYTES: usize>(values: [f32; COUNT]) -> [u8; BYTES] {
    let mut bytes = [0u8; BYTES];
    for (out, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(values) {
        *out = value.to_le_bytes();
    }
    bytes
}

/// A tile as its trees stand in the world: its origin and its side, and how far the trees have risen.
#[derive(Debug, Clone, Copy)]
pub struct TreeGround {
    pub origin: [f64; 2],
    pub size: f64,
    pub rise: f64,
}

/// A draw's uniform (`TreeTile`): the tile's matrix, scaled to its size and
/// moved to its origin, the height scale, the rise over the model's height
/// (a tree's height is in tile units, the model's in metres), which of the
/// tile's trees draw, how far the camera looks straight down (`overhead`),
/// how much smaller the trees the tile adds to its parent's still are
/// (`infill_reduction`, 0 for grown), and `palette`'s colours at `zoom`.
pub fn tree_tile_bytes(ground: TreeGround, share: TreeShare, contents: &TreeModelContents, palette: &TreePalette, zoom: f64, overhead: f32, infill_reduction: f32) -> [u8; TREE_TILE_BYTES as usize] {
    let scale = (ground.size / 4096.0) as f32;
    let share = match share {
        TreeShare::All => 0,
        TreeShare::Side(side) => 1 + side,
    };
    let [crown, shade, trunk] = [&palette.crown_color, &palette.crown_shade_color, &palette.trunk_color].map(|color| color.value(zoom));
    let matrix = [scale, 0.0, 0.0, 0.0, 0.0, scale, 0.0, 0.0, 0.0, 0.0, scale, 0.0, ground.origin[0] as f32, ground.origin[1] as f32, 0.0, 1.0];
    let mut values = [0.0f32; TREE_TILE_BYTES as usize / 4];
    values[..16].copy_from_slice(&matrix);
    values[16..20].copy_from_slice(&[ground.rise as f32 / contents.height_metres, f32::from_bits(share), overhead, infill_reduction]);
    for (at, [r, g, b]) in [(20, crown), (24, shade), (28, trunk)] {
        values[at..at + 4].copy_from_slice(&[r, g, b, 1.0]);
    }
    floats(values)
}

/// The model on the GPU: the whole file in one buffer, the levels drawn by their offsets.
pub struct TreeModelMesh {
    pub contents: TreeModelContents,
    pub buffer: Buffer,
    /// The kind's brush, one that paints nothing for a kind without its own.
    brush: TreeBrush,
    /// The brush as the models' pipeline reads it (trees.wgsl group 2, `tree_brush_layout`).
    pub brush_group: Group,
    /// The model's near level as the pictures are drawn from it, `None` for one that does not read.
    pictured: Option<TreeModelPictures>,
    /// The kind's pictures, made the first time it stands in a frame.
    pictures: Option<TreeKindPictures>,
}

impl TreeModelMesh {
    /// `brush` is the kind's KTX file, `None` for a kind that ships none.
    pub fn new(device: &Arc<Device>, bytes: &[u8], brush: Option<&[u8]>, brush_layout: &GroupLayout, brush_sampler: &Sampler) -> Result<TreeModelMesh, String> {
        let contents = TreeModelContents::read(bytes)?;
        let buffer = Buffer::with_contents(device, "tree model", vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER, bytes).map_err(|error| error.to_string())?;
        let brush = match brush.map(TreeBrush::read) {
            Some(Some(brush)) => brush,
            Some(None) => {
                log::warn!("a tree's brush is not one this engine reads: its trees are not painted");
                TreeBrush::plain()
            }
            None => TreeBrush::plain(),
        };
        let (width, height) = (brush.width(), brush.height());
        let image = Image::sampled_levels(device, "tree brush", vk::Format::R8_UNORM, (width, height), None, &brush.texels(), &level_texels(width, height, 1, 1)).map_err(|error| error.to_string())?;
        let brush_group = Group::new(brush_layout, "tree brush", &[Resource::Image(&image), Resource::Sampler(brush_sampler)]).map_err(|error| error.to_string())?;
        let near = contents.level(0);
        let pictured = TreeModelPictures::new(bytes, near.vertex_offset, near.vertex_count, near.index_offset, near.index_count, contents.radius_metres, contents.height_metres);
        Ok(TreeModelMesh { contents, buffer, brush, brush_group, pictured, pictures: None })
    }

    /// The group a frame draws the kind's sprites and shadows with, `None`
    /// while its pictures are not on the GPU yet (`TreeKindPictures::prepare`).
    pub fn pictures(&self) -> Option<&Group> {
        self.pictures.as_ref()?.group()
    }
}

/// Where each level of each layer lies in a texture of the core's (`tree_pictures`).
fn level_texels(width: u32, height: u32, layers: u32, channels: usize) -> Vec<LevelTexels> {
    let mut levels = Vec::new();
    let mut offset = 0;
    for level in 0..tree_pictures::mip_level_count(width, height) {
        let size = [(width >> level).max(1), (height >> level).max(1)];
        for layer in 0..layers {
            levels.push(LevelTexels { level, layer, offset, size });
            offset += u64::from(size[0]) * u64::from(size[1]) * channels as u64;
        }
    }
    levels
}

/// A kind's shadow on the GPU: the silhouette under a sun, and the group that reads it.
struct KindShadow {
    shape: TreeShadowShape,
    group: Group,
    /// The frame it was made in: the next one draws with it.
    made_at: u64,
}

/// The pictures of one kind of tree on the GPU (trees.wgsl group 2): the
/// sprite's views, made once, and the shadow's silhouette, made again when
/// the sun moves. An image is drawn with from the frame after the one it
/// was made in, so the shadow in use is the last one that is ready.
pub struct TreeKindPictures {
    normals: Image,
    shading: Image,
    shadow: Option<KindShadow>,
    next_shadow: Option<KindShadow>,
}

impl TreeKindPictures {
    fn new(device: &Arc<Device>, model: &TreeModelPictures, brush: &TreeBrush) -> Result<TreeKindPictures, VulkanError> {
        let pictures = model.sprite_pictures(Some(brush));
        let (side, layers) = (tree_pictures::SIDE, tree_pictures::LAYER_COUNT);
        let normals = Image::sampled_levels(device, "tree normals", vk::Format::R8G8B8A8_UNORM, (side, side), Some(layers), &pictures.normals, &level_texels(side, side, layers, tree_pictures::NORMALS_CHANNELS))?;
        let shading = Image::sampled_levels(device, "tree shading", vk::Format::R8G8_UNORM, (side, side), Some(layers), &pictures.shading, &level_texels(side, side, layers, tree_pictures::SHADING_CHANNELS))?;
        Ok(TreeKindPictures { normals, shading, shadow: None, next_shadow: None })
    }

    fn group(&self) -> Option<&Group> {
        self.shadow.as_ref().map(|shadow| &shadow.group)
    }

    /// Takes up the shadow made in an earlier frame, and makes the one of
    /// `light` where neither is of it.
    fn prepare(&mut self, device: &Arc<Device>, model: &TreeModelPictures, layout: &GroupLayout, sampler: &Sampler, light: [f32; 3], frame_number: u64) -> Result<(), VulkanError> {
        if self.next_shadow.as_ref().is_some_and(|next| frame_number > next.made_at) {
            self.shadow = self.next_shadow.take();
        }
        let shape = model.shadow_shape(light);
        if self.shadow.as_ref().is_some_and(|shadow| shadow.shape == shape) || self.next_shadow.as_ref().is_some_and(|next| next.shape == shape) {
            return Ok(());
        }
        let (width, height) = (tree_pictures::SHADOW_WIDTH, tree_pictures::SHADOW_HEIGHT);
        let picture = Image::sampled_levels(device, "tree shadow", vk::Format::R8_UNORM, (width, height), None, &model.shadow_picture(&shape), &level_texels(width, height, 1, tree_pictures::SHADOW_CHANNELS))?;
        let uniform: [u8; TREE_KIND_BYTES as usize] = floats(model.uniform_floats(&shape));
        let uniform = Buffer::with_contents(device, "tree kind", vk::BufferUsageFlags::UNIFORM_BUFFER, &uniform)?;
        let group = Group::new(layout, "tree kind", &[Resource::Buffer(&uniform), Resource::Image(&self.normals), Resource::Image(&self.shading), Resource::Image(&picture), Resource::Sampler(sampler)])?;
        self.next_shadow = Some(KindShadow { shape, group, made_at: frame_number });
        Ok(())
    }
}

/// The layout of a kind's pictures (trees.wgsl group 2): the kind's
/// uniform, the sprite's normals and shading, the shadow's silhouette and
/// their sampler.
pub fn tree_kind_layout(device: &Arc<Device>) -> Result<GroupLayout, VulkanError> {
    GroupLayout::new(device, "tree kind", &[Binding::Uniform, Binding::Image, Binding::Image, Binding::Image, Binding::Sampler])
}

/// The layout of a kind's brush (trees.wgsl group 2 of the models'
/// pipeline, which reads none of the kind's pictures): the brush and its
/// sampler, which repeats it.
pub fn tree_brush_layout(device: &Arc<Device>) -> Result<GroupLayout, VulkanError> {
    GroupLayout::new(device, "tree brush", &[Binding::Image, Binding::Sampler])
}

/// The kinds' models on the GPU and where each kind grows.
pub struct TreeModels {
    /// By the kind's place in `TreeKind::ALL`, `None` for one the host ships no model of, or one that does not read.
    meshes: [Option<TreeModelMesh>; TreeKind::ALL.len()],
    zones: Option<TreeZones>,
}

impl TreeModels {
    pub fn new(device: &Arc<Device>, assets: &TreeAssets, brush_layout: &GroupLayout, brush_sampler: &Sampler) -> TreeModels {
        let meshes = TreeKind::ALL.map(|kind| {
            let bytes = assets.models[kind as usize].as_ref()?;
            TreeModelMesh::new(device, bytes, assets.brushes[kind as usize].as_deref(), brush_layout, brush_sampler).map_err(|why| log::warn!("no {kind:?} trees: their model is malformed: {why}")).ok()
        });
        let zones = assets.zones.as_ref().and_then(|bytes| {
            let zones = TreeZones::read(bytes);
            if zones.is_none() {
                log::warn!("the table of the trees' zones is malformed: every tree is a broadleaf one");
            }
            zones
        });
        TreeModels { meshes, zones }
    }

    /// Whether there is nothing to draw a tree with.
    pub fn is_empty(&self) -> bool {
        self.meshes.iter().all(Option::is_none)
    }

    pub fn mesh(&self, kind: TreeKind) -> Option<&TreeModelMesh> {
        self.meshes[kind as usize].as_ref()
    }

    /// Makes the pictures of `kind` where it has none, and its shadow under
    /// `light`. A kind whose pictures fail keeps its models and lays no
    /// shadow, and says so once.
    pub fn prepare_pictures(&mut self, device: &Arc<Device>, kind: TreeKind, layout: &GroupLayout, sampler: &Sampler, light: [f32; 3], frame_number: u64) {
        let Some(mesh) = self.meshes[kind as usize].as_mut() else { return };
        let Some(model) = mesh.pictured.as_ref() else { return };
        if mesh.pictures.is_none() {
            match TreeKindPictures::new(device, model, &mesh.brush) {
                Ok(pictures) => mesh.pictures = Some(pictures),
                Err(error) => {
                    log::warn!("the {kind:?} trees draw as models alone: {error}");
                    mesh.pictured = None;
                    return;
                }
            }
        }
        if let Some(pictures) = mesh.pictures.as_mut()
            && let Err(error) = pictures.prepare(device, model, layout, sampler, light, frame_number)
        {
            log::warn!("the {kind:?} trees keep the shadow they had: {error}");
        }
    }

    /// The kinds a tile's trees are of that have a model, with the share of the trees each takes.
    pub fn stands(&self, tile: T) -> impl Iterator<Item = (TreeKind, TreeShare, &TreeModelMesh)> {
        kinds(self.zones.as_ref(), tile).iter().filter_map(|&(kind, share)| Some((kind, share, self.mesh(kind)?)))
    }
}

fn kinds(zones: Option<&TreeZones>, tile: T) -> &'static [(TreeKind, TreeShare)] {
    zones.map_or(&[(TreeKind::Broadleaf, TreeShare::All)], |zones| zones.kinds(tile.z, tile.x, tile.y))
}

/// A tile's trees as a frame draws them: the arena's own, or a copy without the ones in buildings.
#[derive(Clone)]
pub struct StandingTrees {
    pub buffer: Buffer,
    /// Bytes into the buffer of the first tree.
    pub byte_offset: u64,
    pub count: u32,
    /// Where each quarter's trees start, the last the count: empty for a tile kept whole.
    pub quarter_starts: Vec<u32>,
}

struct Cleared {
    /// The buildings the trees were cleared of.
    sources: BTreeSet<Source>,
    /// `None` for a tile none of whose trees is left.
    trees: Option<StandingTrees>,
}

/// The trees of each drawn tile off the buildings drawn over it, worked out
/// when those change and kept while the tile lives. A tile is told from
/// another of its key by its place among the tiles that landed.
#[derive(Default)]
pub struct TreeClearance {
    entries: HashMap<(TileKey, u64), Cleared>,
}

impl TreeClearance {
    /// What is left of the trees of `tile` in `arena` off the buildings of `roofs`, `None` for nothing.
    pub fn trees(&mut self, device: &Arc<Device>, tile: T, landed: u64, arena: &Buffer, own: &TreeGeometry, roofs: &BuildingRoofCoverage) -> Option<StandingTrees> {
        let sources = roofs.sources(tile);
        let key = ((tile.z, tile.x, tile.y), landed);
        if let Some(entry) = self.entries.get(&key).filter(|entry| entry.sources == sources) {
            return entry.trees.clone();
        }
        let whole = || StandingTrees { buffer: arena.clone(), byte_offset: own.byte_offset, count: own.count, quarter_starts: own.quarter_starts.clone() };
        let cleared = if sources.is_empty() { None } else { trees_off_buildings(tile, &arena.bytes(own.byte_offset, u64::from(own.count) * TREE_INSTANCE_STRIDE), &own.quarter_starts, roofs) };
        let trees = match cleared {
            None => Some(whole()),
            Some(cleared) if cleared.instances.is_empty() => None,
            Some(cleared) => match Buffer::with_contents(device, "trees off buildings", vk::BufferUsageFlags::VERTEX_BUFFER, &cleared.instances) {
                Ok(buffer) => Some(StandingTrees { buffer, byte_offset: 0, count: (cleared.instances.len() as u64 / TREE_INSTANCE_STRIDE) as u32, quarter_starts: cleared.quarter_starts }),
                Err(error) => {
                    log::warn!("the trees of {}/{}/{} keep off no building: {error}", tile.z, tile.x, tile.y);
                    Some(whole())
                }
            },
        };
        self.entries.insert(key, Cleared { sources, trees: trees.clone() });
        trees
    }

    /// Lets go of the copies of the tiles that are gone.
    pub fn retain(&mut self, is_live: impl Fn(TileKey, u64) -> bool) {
        self.entries.retain(|&(tile, landed), _| is_live(tile, landed));
    }
}

/// A tile's trees as a frame draws them by their detail: the buffer its
/// instances are read from, and the runs of them drawn as models and as
/// sprites. Half-open, in trees.
#[derive(Clone)]
pub struct TreeRuns {
    pub buffer: Buffer,
    pub byte_offset: u64,
    pub models: Vec<(u32, u32)>,
    pub sprites: Vec<(u32, u32)>,
}

/// What a tile's split was made of.
#[derive(Clone, PartialEq)]
struct SplitKey {
    ranges: Vec<(u32, u32)>,
    eye: [u32; 3],
    ratio: u32,
}

struct Split {
    /// The buffer the heights and the split were read from.
    source: (vk::Buffer, u64, u32),
    heights: (f32, f32),
    key: Option<SplitKey>,
    /// The near trees, then the far ones.
    bytes: Vec<u8>,
    near: u32,
    /// The frames' copies of `bytes`, written in every frame that draws from them.
    copy: Option<Buffer>,
    is_drawn: bool,
}

/// Which of each drawn tile's trees are models and which are sprites (the
/// Swift `TreeDetailSplit`, on `map_frame::tree_detail`): a tile whose
/// trees all fall on one side draws from its own instances, any other from
/// a copy with the near ones first, split again only when the eye has
/// moved a step or the trees it draws have changed. A tile is told from
/// another of its key by its place among the tiles that landed, and a copy
/// of the world from another by its wrap.
#[derive(Default)]
pub struct TreeDetail {
    splits: HashMap<(TileKey, u64, i32), Split>,
}

impl TreeDetail {
    /// Before a frame's tiles: no split is drawn from yet.
    pub fn begin(&mut self) {
        for split in self.splits.values_mut() {
            split.is_drawn = false;
        }
    }

    /// The runs of `ranges` of `standing` by their detail, the eye in the tile's own units.
    pub fn runs(&mut self, device: &Arc<Device>, key: (TileKey, u64, i32), standing: &StandingTrees, ranges: &[(u32, u32)], eye: [f32; 3], ratio: f32) -> TreeRuns {
        let whole = |models: bool| TreeRuns { buffer: standing.buffer.clone(), byte_offset: standing.byte_offset, models: if models { ranges.to_vec() } else { Vec::new() }, sprites: if models { Vec::new() } else { ranges.to_vec() } };
        if !(ratio > 0.0 && ratio.is_finite()) {
            return whole(true);
        }
        let source = (standing.buffer.raw(), standing.byte_offset, standing.count);
        let instances = || standing.buffer.bytes(standing.byte_offset, u64::from(standing.count) * TREE_INSTANCE_STRIDE);
        let split = self.splits.entry(key).or_insert_with(|| Split { source, heights: tree_detail::heights(&instances()), key: None, bytes: Vec::new(), near: 0, copy: None, is_drawn: false });
        if split.source != source {
            split.source = source;
            split.heights = tree_detail::heights(&instances());
            split.key = None;
        }
        let eye = tree_detail::stepped_eye(eye);
        match tree_detail::side(split.heights, eye, ratio) {
            TreeSide::Near => return whole(true),
            TreeSide::Far => return whole(false),
            TreeSide::Both => {}
        }
        let split_key = SplitKey { ranges: ranges.to_vec(), eye: eye.map(f32::to_bits), ratio: ratio.to_bits() };
        if split.key.as_ref() != Some(&split_key) {
            (split.bytes, split.near) = tree_detail::split(&instances(), ranges, eye, ratio);
            split.key = Some(split_key);
        }
        if split.copy.as_ref().is_none_or(|copy| copy.size() < split.bytes.len() as u64) {
            match Buffer::per_frame(device, "trees by detail", vk::BufferUsageFlags::VERTEX_BUFFER, (split.bytes.len() as u64).next_power_of_two()) {
                Ok(copy) => split.copy = Some(copy),
                Err(error) => {
                    log::warn!("the trees of {:?} all draw as models: {error}", key.0);
                    return whole(true);
                }
            }
        }
        let Some(copy) = split.copy.clone() else { return whole(true) };
        split.is_drawn = true;
        let total = (split.bytes.len() as u64 / TREE_INSTANCE_STRIDE) as u32;
        TreeRuns { buffer: copy, byte_offset: 0, models: if split.near > 0 { vec![(0, split.near)] } else { Vec::new() }, sprites: if split.near < total { vec![(split.near, total)] } else { Vec::new() } }
    }

    /// The splits this frame draws from, into the frame's copies.
    pub fn write(&self, frame: &Frame) {
        for split in self.splits.values().filter(|split| split.is_drawn) {
            if let Some(copy) = &split.copy {
                frame.write(copy, 0, &split.bytes);
            }
        }
    }

    /// Lets go of the splits of the tiles that are gone.
    pub fn retain(&mut self, is_live: impl Fn(TileKey, u64) -> bool) {
        self.splits.retain(|&(tile, landed, _), _| is_live(tile, landed));
    }
}

/// The model's vertex, then the tile's tree instance.
const VERTEX_BUFFERS: [VertexBuffer<'static>; 2] = [
    VertexBuffer { stride: TreeModelContents::VERTEX_STRIDE as u32, is_per_instance: false, attributes: &[(0, vk::Format::R32G32B32_SFLOAT, 0), (1, vk::Format::R8G8B8A8_SNORM, 12), (2, vk::Format::R8G8B8A8_UNORM, 16)] },
    VertexBuffer { stride: TREE_INSTANCE_STRIDE as u32, is_per_instance: true, attributes: &[(3, vk::Format::R32G32_SFLOAT, 0), (4, vk::Format::R32_SFLOAT, 8), (5, vk::Format::R32_UINT, 12)] },
];

/// The trees' pipeline (`StandingPipelines`, the trees' half), over the
/// standing frame the buildings read (`standing_frame`) and the draw's own
/// uniform (`tile`).
/// Whether a kind's model is seen from both sides: a palm's frond changes
/// winding between its outline from the side and the one from above.
pub fn is_two_sided(kind: TreeKind) -> bool {
    kind == TreeKind::Palm
}

/// The models' pipeline, culled for the closed models and not
/// (`two_sided`) for a kind whose model is flat (`is_two_sided`).
pub fn tree_pipeline(device: &Arc<Device>, pass: &FramePass, standing_frame: &GroupLayout, tile: &GroupLayout, brush: &GroupLayout, two_sided: bool) -> Result<Pipeline, VulkanError> {
    let shader = Shader::new("trees", &map_shaders::module("tile/shaders/trees.wgsl").unwrap_or_else(|error| panic!("{error}")))?;
    Pipeline::new(
        device,
        pass,
        &PipelineDescription {
            name: "trees",
            shader: &shader,
            constants: &[],
            vertex: "treeVertex",
            fragment: "treeFragment",
            groups: &[standing_frame, tile, brush],
            buffers: &VERTEX_BUFFERS,
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            // The model's triangles are wound counter-clockwise seen from outside.
            cull: if two_sided { Cull::None } else { Cull::Clockwise },
            depth: STANDING_DEPTH,
            stencil: Some(STANDING_STENCIL),
            color: Color::Replaced,
            subpass: Subpass::World,
        },
    )
}

/// A quad's draw: the tile's tree instances alone, four vertices a tree.
const QUAD_BUFFERS: [VertexBuffer<'static>; 1] = [VertexBuffer { stride: TREE_INSTANCE_STRIDE as u32, is_per_instance: true, attributes: &[(3, vk::Format::R32G32_SFLOAT, 0), (4, vk::Format::R32_SFLOAT, 8), (5, vk::Format::R32_UINT, 12)] }];

/// The far trees' pipeline: a quad a tree with the picture of its kind
/// (`treeSpriteVertex`), over the groups the models read and the kind's
/// pictures (`kind`), under the models' depth and stencil.
pub fn tree_sprite_pipeline(device: &Arc<Device>, pass: &FramePass, standing_frame: &GroupLayout, tile: &GroupLayout, kind: &GroupLayout) -> Result<Pipeline, VulkanError> {
    let shader = Shader::new("trees", &map_shaders::module("tile/shaders/trees.wgsl").unwrap_or_else(|error| panic!("{error}")))?;
    Pipeline::new(
        device,
        pass,
        &PipelineDescription {
            name: "tree sprites",
            shader: &shader,
            constants: &[],
            vertex: "treeSpriteVertex",
            fragment: "treeSpriteFragment",
            groups: &[standing_frame, tile, kind],
            buffers: &QUAD_BUFFERS,
            topology: vk::PrimitiveTopology::TRIANGLE_STRIP,
            // A quad faces the camera whichever way it is wound.
            cull: Cull::None,
            depth: STANDING_DEPTH,
            stencil: Some(STANDING_STENCIL),
            color: Color::Replaced,
            subpass: Subpass::World,
        },
    )
}

/// The trees' shadows, into the ground's shadow mask (`mask_pass`): a quad
/// a tree with the silhouette of its kind laid along the sun's rays
/// (`treeShadowVertex`), over the tile's instances. The darker of two
/// shadows stays where they cross, so nothing darkens twice. A tree is no
/// caster of the light's windows.
pub fn tree_shadow_pipeline(device: &Arc<Device>, mask_pass: &FramePass, standing_frame: &GroupLayout, tile: &GroupLayout, kind: &GroupLayout) -> Result<Pipeline, VulkanError> {
    let shader = Shader::new("trees", &map_shaders::module("tile/shaders/trees.wgsl").unwrap_or_else(|error| panic!("{error}")))?;
    Pipeline::new(
        device,
        mask_pass,
        &PipelineDescription {
            name: "tree shadows",
            shader: &shader,
            constants: &[],
            vertex: "treeShadowVertex",
            fragment: "treeShadowFragment",
            groups: &[standing_frame, tile, kind],
            buffers: &QUAD_BUFFERS,
            topology: vk::PrimitiveTopology::TRIANGLE_STRIP,
            cull: Cull::None,
            // The pass has no depth.
            depth: DepthTest { compare: vk::CompareOp::ALWAYS, writes: false, bias: 0 },
            stencil: None,
            color: Color::Darkest,
            subpass: Subpass::World,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiles::buildings::QUARTERS_ALL;

    #[test]
    fn the_shipped_models_read() {
        for (model, brush) in [
            (map_assets::TREE_MODEL, map_assets::TREE_BRUSH),
            (map_assets::PALM_TREE_MODEL, map_assets::PALM_TREE_BRUSH),
            (map_assets::CONIFER_TREE_MODEL, map_assets::CONIFER_TREE_BRUSH),
            (map_assets::UMBRELLA_PINE_TREE_MODEL, map_assets::UMBRELLA_PINE_TREE_BRUSH),
            (map_assets::ACACIA_TREE_MODEL, map_assets::ACACIA_TREE_BRUSH),
        ] {
            assert!(TreeBrush::read(brush.bytes).is_some(), "{} reads", brush.name);
            let contents = TreeModelContents::read(model.bytes).expect("a shipped tree model");
            assert!(contents.levels.len() >= 2, "a near and a far level");
            assert!(contents.height_metres > 1.0 && contents.radius_metres > 0.5);
            // The far level is lighter than the near one, and past the last level the last is drawn.
            assert!(contents.levels[1].index_count < contents.levels[0].index_count);
            assert_eq!(contents.level(99), *contents.levels.last().unwrap());
        }
    }

    /// The kinds a tile stands by the shipped table: one in Europe's woods, two in the tropics.
    #[test]
    fn a_tile_stands_the_kinds_of_its_land() {
        let zones = TreeZones::read(map_assets::TREE_ZONES.bytes).expect("the shipped zones");
        let every: Vec<&[(TreeKind, TreeShare)]> = (0..2048 * 2048).map(|at| zones.kinds(11, at % 2048, at / 2048)).collect();
        assert!(TreeKind::ALL.iter().all(|kind| every.iter().any(|kinds| kinds.iter().any(|stand| stand.0 == *kind))), "every kind grows somewhere");
        assert!(every.iter().any(|kinds| kinds.len() == 2 && kinds[0].1 == TreeShare::Side(0) && kinds[1].1 == TreeShare::Side(1)));
        // With no table every tree is a broadleaf one.
        assert_eq!(kinds(None, T { z: 15, x: 19_000, y: 10_000 }), [(TreeKind::Broadleaf, TreeShare::All)]);
    }

    fn model(levels: &[TreeModelLevel], len: usize) -> Vec<u8> {
        let mut bytes = vec![0u8; len];
        bytes[..4].copy_from_slice(b"IMTR");
        bytes[4..8].copy_from_slice(&TreeModelContents::FORMAT_VERSION.to_le_bytes());
        bytes[8..12].copy_from_slice(&(levels.len() as u32).to_le_bytes());
        bytes[12..16].copy_from_slice(&10.0f32.to_le_bytes());
        bytes[16..20].copy_from_slice(&3.0f32.to_le_bytes());
        for (index, level) in levels.iter().enumerate() {
            let at = 24 + index * 16;
            for (i, value) in [level.vertex_offset, level.vertex_count, level.index_offset, level.index_count].into_iter().enumerate() {
                bytes[at + i * 4..at + i * 4 + 4].copy_from_slice(&value.to_le_bytes());
            }
        }
        bytes
    }

    #[test]
    fn a_malformed_model_says_why() {
        let level = TreeModelLevel { vertex_offset: 256, vertex_count: 3, index_offset: 512, index_count: 3 };
        let good = model(&[level], 1024);
        assert!(TreeModelContents::read(&good).is_ok());
        assert!(TreeModelContents::read(&good[..10]).unwrap_err().contains("header"));
        let mut wrong = good.clone();
        wrong[0] = b'X';
        assert!(TreeModelContents::read(&wrong).unwrap_err().contains("magic"));
        let mut version = good.clone();
        version[4] = 1;
        assert!(TreeModelContents::read(&version).unwrap_err().contains("version 1"));
        // Geometry past the end, an offset off the block, an index past the vertices.
        assert!(TreeModelContents::read(&model(&[TreeModelLevel { index_offset: 1024, ..level }], 1024)).unwrap_err().contains("outside"));
        assert!(TreeModelContents::read(&model(&[TreeModelLevel { vertex_offset: 260, ..level }], 1024)).unwrap_err().contains("outside"));
        let mut index = good;
        index[514] = 7;
        assert!(TreeModelContents::read(&index).unwrap_err().contains("names vertex 7 of 3"));
    }

    #[test]
    fn the_ranges_thin_each_quarter_on_its_own() {
        let starts = [0, 10, 20, 20, 40];
        assert_eq!(instance_ranges(40, &starts, QUARTERS_ALL, 1.0), vec![(0, 10), (10, 20), (20, 40)]);
        // Half of each quarter, never joined; an empty quarter draws nothing.
        assert_eq!(instance_ranges(40, &starts, QUARTERS_ALL, 0.5), vec![(0, 5), (10, 15), (20, 30)]);
        // At least one tree of a quarter that has any.
        assert_eq!(instance_ranges(40, &starts, 0b0001, 0.001), vec![(0, 1)]);
        assert_eq!(instance_ranges(40, &starts, 0b1010, 1.0), vec![(10, 20), (20, 40)]);
        // A tile kept whole draws whole or nothing.
        assert_eq!(instance_ranges(7, &[], QUARTERS_ALL, 1.0), vec![(0, 7)]);
        assert!(instance_ranges(7, &[], 0b0111, 1.0).is_empty());
        assert!(instance_ranges(0, &[], QUARTERS_ALL, 1.0).is_empty());
    }

    #[test]
    fn the_shader_reads_the_uniforms_as_laid_out_here() {
        let source = map_shaders::module("tile/shaders/trees.wgsl").expect("the trees' shader");
        let module = naga::front::wgsl::parse_str(&source).expect("parses");
        let size = |name: &str| module.types.iter().find(|(_, ty)| ty.name.as_deref() == Some(name)).map(|(_, ty)| ty.inner.size(module.to_ctx()) as u64);
        assert_eq!(size("TreeTile"), Some(TREE_TILE_BYTES));
        assert_eq!(size("TreeKind"), Some(TREE_KIND_BYTES));
        assert_eq!(size("TreeFrame"), Some(super::super::buildings::TREE_FRAME_BYTES));
    }

    #[test]
    fn the_frame_uniform_is_the_light_normalized() {
        let bytes = tree_frame_bytes([0.0, 0.0, 2.0]);
        let float = |index: usize| f32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap());
        assert_eq!([0, 1, 2, 3].map(float), [0.0, 0.0, 1.0, 0.0]);
    }

    /// Each field where the shader reads it, the colours the kind's at the zoom.
    #[test]
    fn a_draws_slot_is_its_kinds() {
        let module = naga::front::wgsl::parse_str(&map_shaders::module("tile/shaders/trees.wgsl").unwrap()).unwrap();
        let naga::TypeInner::Struct { members, .. } = &module.types.iter().find(|(_, ty)| ty.name.as_deref() == Some("TreeTile")).unwrap().1.inner else { panic!("a struct") };
        let at = |name: &str| members.iter().find(|member| member.name.as_deref() == Some(name)).expect("the field").offset as usize / 4;
        let contents = TreeModelContents { levels: vec![], height_metres: 10.0, radius_metres: 2.0 };
        let palettes = crate::tiles::loader::tree_palettes(&crate::settings::day().style);
        let ground = TreeGround { origin: [3.0, 4.0], size: 8192.0, rise: 0.5 };
        for (kind, share, word) in [(TreeKind::Palm, TreeShare::Side(0), 1), (TreeKind::Broadleaf, TreeShare::Side(1), 2), (TreeKind::Conifer, TreeShare::All, 0)] {
            let palette = &palettes[kind as usize];
            let bytes = tree_tile_bytes(ground, share, &contents, palette, 15.0, 0.25, 0.0);
            let word_at = |index: usize| u32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap());
            let float = |index: usize| f32::from_bits(word_at(index));
            assert_eq!([float(0), float(5), float(10), float(12), float(13), float(15)], [2.0, 2.0, 2.0, 3.0, 4.0, 1.0]);
            assert_eq!((float(at("heightScale")), word_at(at("share")), float(at("overhead"))), (0.05, word, 0.25));
            for (name, color) in [("crownColor", &palette.crown_color), ("crownShadeColor", &palette.crown_shade_color), ("trunkColor", &palette.trunk_color)] {
                assert_eq!([0, 1, 2].map(|i| float(at(name) + i)), color.value(15.0));
            }
        }
        assert_ne!(palettes[TreeKind::Palm as usize], palettes[TreeKind::Conifer as usize]);
    }
}
