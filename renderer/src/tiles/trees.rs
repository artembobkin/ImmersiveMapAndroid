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
//! frame (`TreeClearance`). After thinning, `TreeView` packs just the
//! instances whose crown or shadow can enter the picture. Both passes
//! draw the same runs from the frame's buffer.
//!
//! A tree's shadow is its model laid flat on the ground along the sun's
//! rays, drawn into the ground's shadow mask after what the light's windows
//! leave there, and only while the frame has shadows (`tree_shadow_pipeline`).

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use ash::vk;
use map_frame::buildings::roofs::{BuildingRoofCoverage, Source};
use map_frame::buildings::trees::{ClearedTrees, trees_off_buildings};
use map_frame::planner::T;
use map_frame::trees::{TreeShare, TreeZones, tree_side};
pub use map_style::style::TreeKind;
use map_style::style::TreePalette;

use super::buildings::{STANDING_DEPTH, STANDING_STENCIL};
use super::gpu::TreeGeometry;
use super::loader::TileKey;
use crate::scene_models::math::Volume;
use crate::vulkan::passes::{FramePass, Subpass};
use crate::vulkan::pipeline::{Color, Cull, DepthTest, VertexBuffer};
use crate::vulkan::shader::Shader;
use crate::vulkan::{Buffer, Device, GroupLayout, Pipeline, PipelineDescription, VulkanError};

/// The arena's 16-byte tree instance (`tile_parse::trees::TreeInstance`).
pub const TREE_INSTANCE_STRIDE: u64 = 16;
/// One tree tile's uniform slot: the dynamic offsets' alignment.
pub const TREE_TILE_SLOT_BYTES: u64 = 256;
/// A draw's uniform (trees.wgsl `TreeTile`): a matrix, the height scale and
/// the share, and three colours.
pub const TREE_TILE_BYTES: u64 = 128;

/// What the trees are drawn with, as the host ships it (`map_assets`): the
/// model of each kind of tree, and the table of where each grows. A kind
/// with no model is not drawn and the others are, and with no table every
/// tree is a broadleaf one.
#[derive(Clone, Default)]
pub struct TreeAssets {
    models: [Option<Arc<[u8]>>; TreeKind::ALL.len()],
    zones: Option<Arc<[u8]>>,
}

/// The files by their sizes: their bytes are not for a log.
impl std::fmt::Debug for TreeAssets {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let size = |bytes: &Option<Arc<[u8]>>| bytes.as_ref().map(|bytes| bytes.len());
        f.debug_struct("TreeAssets").field("model_bytes", &self.models.each_ref().map(size)).field("zone_bytes", &size(&self.zones)).finish()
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
/// format version (1), the count of levels of detail, the model's height
/// and its radius about the trunk in metres (two floats), and a reserved
/// word. Then one 16-byte entry per level, the near level first: the byte
/// offset and count of its vertices, the byte offset and count of its
/// indices, every offset from the file's start and 256-byte aligned. A
/// vertex is 20 bytes: the position in metres, z up, the trunk's foot at
/// the origin (three floats), the unit normal as three signed bytes and a
/// padding byte, and four bytes of shading (how far up its part the point
/// lies, whether it is on the trunk, two reserved). The indices are
/// 16-bit, wound counter-clockwise seen from outside.
#[derive(Debug, Clone, PartialEq)]
pub struct TreeModelContents {
    /// The levels of detail, the near one first.
    pub levels: Vec<TreeModelLevel>,
    pub height_metres: f32,
    pub radius_metres: f32,
}

impl TreeModelContents {
    pub const MAGIC: [u8; 4] = *b"IMTR";
    pub const FORMAT_VERSION: u32 = 1;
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
    let [x, y, z] = light_direction(light);
    floats([x, y, z, 0.0])
}

fn light_direction(light: [f32; 3]) -> [f32; 3] {
    let length = (light[0] * light[0] + light[1] * light[1] + light[2] * light[2]).sqrt();
    let length = if length > 0.0 { length } else { 1.0 };
    light.map(|v| v / length)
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
/// tile's trees draw, and `palette`'s colours at `zoom`.
pub fn tree_tile_bytes(ground: TreeGround, share: TreeShare, contents: &TreeModelContents, palette: &TreePalette, zoom: f64) -> [u8; TREE_TILE_BYTES as usize] {
    let scale = (ground.size / 4096.0) as f32;
    let share = match share {
        TreeShare::All => 0,
        TreeShare::Side(side) => 1 + side,
    };
    let [crown, shade, trunk] = [&palette.crown_color, &palette.crown_shade_color, &palette.trunk_color].map(|color| color.value(zoom));
    let matrix = [scale, 0.0, 0.0, 0.0, 0.0, scale, 0.0, 0.0, 0.0, 0.0, scale, 0.0, ground.origin[0] as f32, ground.origin[1] as f32, 0.0, 1.0];
    let mut values = [0.0f32; TREE_TILE_BYTES as usize / 4];
    values[..16].copy_from_slice(&matrix);
    values[16..18].copy_from_slice(&[ground.rise as f32 / contents.height_metres, f32::from_bits(share)]);
    for (at, [r, g, b]) in [(20, crown), (24, shade), (28, trunk)] {
        values[at..at + 4].copy_from_slice(&[r, g, b, 1.0]);
    }
    floats(values)
}

/// The model on the GPU: the whole file in one buffer, the levels drawn by their offsets.
pub struct TreeModelMesh {
    pub contents: TreeModelContents,
    pub buffer: Buffer,
    /// The furthest vertex from the foot, in multiples of the tree's height.
    pub(super) reach: f64,
}

impl TreeModelMesh {
    pub fn new(device: &Arc<Device>, bytes: &[u8]) -> Result<TreeModelMesh, String> {
        let contents = TreeModelContents::read(bytes)?;
        let buffer = Buffer::with_contents(device, "tree model", vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER, bytes).map_err(|error| error.to_string())?;
        let reach = model_reach(&contents, bytes);
        Ok(TreeModelMesh { contents, buffer, reach })
    }
}

/// Bound every level including the cheaper crowns, which can slightly
/// exceed the height in the header. Turning a tree preserves this length.
fn model_reach(contents: &TreeModelContents, bytes: &[u8]) -> f64 {
    let mut squared = 0.0f64;
    let stride = TreeModelContents::VERTEX_STRIDE as usize;
    for level in &contents.levels {
        let vertices = &bytes[level.vertex_offset as usize..][..level.vertex_count as usize * stride];
        for vertex in vertices.chunks_exact(stride) {
            let [x, y, z, ..] = vertex.as_chunks::<4>().0 else { unreachable!() };
            let [x, y, z] = [x, y, z].map(|v| f64::from(f32::from_le_bytes(*v)));
            squared = squared.max(x * x + y * y + z * z);
        }
    }
    squared.sqrt() / f64::from(contents.height_metres)
}

/// The trees and their ground shadows share one instance buffer. A tree
/// outside the picture can still cast into it, especially at a low sun.
pub(super) struct TreeView {
    camera: Volume,
    stretch: f64,
}

impl TreeView {
    pub fn new(camera: Volume, light: [f32; 3]) -> Self {
        let [x, y, z] = light_direction(light);
        // trees.wgsl projects (xy, z) to xy - slide * z. Its greatest
        // stretch is sqrt(1 + |slide|^2), at least one for the tree itself.
        let slide = x.hypot(y) / z.max(0.2);
        Self { camera, stretch: 1.0f64.hypot(f64::from(slide)) }
    }

    /// Keep the priority prefixes chosen by instance_ranges, even when
    /// some of their trees are outside. Pack a single run per kind in the
    /// same order for both passes.
    pub fn append(&self, out: &mut Vec<u8>, ground: TreeGround, instances: &[u8], ranges: &[(u32, u32)], share: TreeShare, reach: f64) -> std::ops::Range<u32> {
        const STRIDE: usize = TREE_INSTANCE_STRIDE as usize;
        let start = (out.len() / STRIDE) as u32;
        let trees = instances.as_chunks::<STRIDE>().0;
        let scale = ground.size / 4096.0;
        let radius = reach * self.stretch * ground.rise;
        let [ox, oy] = ground.origin;
        for &(first, end) in ranges {
            for tree in &trees[first as usize..end as usize] {
                let [x, y, height, packed] = tree.as_chunks::<4>().0 else { unreachable!() };
                if let TreeShare::Side(side) = share && tree_side(u32::from_le_bytes(*packed)) != side {
                    continue;
                }
                let [x, y, height] = [x, y, height].map(|v| f64::from(f32::from_le_bytes(*v)));
                let foot = [ox + x * scale, oy + y * scale, 0.0];
                if self.camera.holds_sphere(foot, (height.abs() * radius + 0.25) * scale) {
                    out.extend_from_slice(tree);
                }
            }
        }
        start..(out.len() / STRIDE) as u32
    }
}

/// The kinds' models on the GPU and where each kind grows.
pub struct TreeModels {
    /// By the kind's place in `TreeKind::ALL`, `None` for one the host ships no model of, or one that does not read.
    meshes: [Option<TreeModelMesh>; TreeKind::ALL.len()],
    zones: Option<TreeZones>,
}

impl TreeModels {
    pub fn new(device: &Arc<Device>, assets: &TreeAssets) -> TreeModels {
        let meshes = TreeKind::ALL.map(|kind| {
            let bytes = assets.models[kind as usize].as_ref()?;
            TreeModelMesh::new(device, bytes).map_err(|why| log::warn!("no {kind:?} trees: their model is malformed: {why}")).ok()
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
    /// Read the mapped arena once. Scanning it on the CPU every frame
    /// can cost more than drawing the trees on a phone.
    trees: ClearedTrees,
    /// Allocated only for a caller asking for the whole filtered buffer.
    buffer: Option<Buffer>,
}

/// The trees of each drawn tile off the buildings drawn over it, worked out
/// when those change and kept while the tile lives. A tile is told from
/// another of its key by its place among the tiles that landed.
#[derive(Default)]
pub struct TreeClearance {
    entries: HashMap<(TileKey, u64), Cleared>,
}

impl TreeClearance {
    fn cleared(&mut self, tile: T, landed: u64, arena: &Buffer, own: &TreeGeometry, roofs: &BuildingRoofCoverage) -> &mut Cleared {
        let sources = roofs.sources(tile);
        let key = ((tile.z, tile.x, tile.y), landed);
        if self.entries.get(&key).is_none_or(|entry| entry.sources != sources) {
            let instances = arena.bytes(own.byte_offset, u64::from(own.count) * TREE_INSTANCE_STRIDE);
            let filtered = if sources.is_empty() { None } else { trees_off_buildings(tile, &instances, &own.quarter_starts, roofs) };
            let trees = filtered.unwrap_or_else(|| ClearedTrees { instances, quarter_starts: own.quarter_starts.clone() });
            self.entries.insert(key, Cleared { sources, trees, buffer: None });
        }
        self.entries.get_mut(&key).expect("the tile just cleared")
    }

    pub(super) fn instances(&mut self, tile: T, landed: u64, arena: &Buffer, own: &TreeGeometry, roofs: &BuildingRoofCoverage) -> &ClearedTrees {
        &self.cleared(tile, landed, arena, own, roofs).trees
    }

    /// What is left of the trees of `tile` in `arena` off the buildings of `roofs`, `None` for nothing.
    pub fn trees(&mut self, device: &Arc<Device>, tile: T, landed: u64, arena: &Buffer, own: &TreeGeometry, roofs: &BuildingRoofCoverage) -> Option<StandingTrees> {
        let entry = self.cleared(tile, landed, arena, own, roofs);
        let count = (entry.trees.instances.len() as u64 / TREE_INSTANCE_STRIDE) as u32;
        if count == 0 {
            return None;
        }
        let whole = || StandingTrees { buffer: arena.clone(), byte_offset: own.byte_offset, count: own.count, quarter_starts: own.quarter_starts.clone() };
        if count == own.count {
            return Some(whole());
        }
        if entry.buffer.is_none() {
            match Buffer::with_contents(device, "trees off buildings", vk::BufferUsageFlags::VERTEX_BUFFER, &entry.trees.instances) {
                Ok(buffer) => entry.buffer = Some(buffer),
                Err(error) => {
                    log::warn!("the trees of {}/{}/{} keep off no building: {error}", tile.z, tile.x, tile.y);
                    return Some(whole());
                }
            }
        }
        Some(StandingTrees { buffer: entry.buffer.clone()?, byte_offset: 0, count, quarter_starts: entry.trees.quarter_starts.clone() })
    }

    /// Lets go of the copies of the tiles that are gone.
    pub fn retain(&mut self, is_live: impl Fn(TileKey, u64) -> bool) {
        self.entries.retain(|&(tile, landed), _| is_live(tile, landed));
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
pub fn tree_pipeline(device: &Arc<Device>, pass: &FramePass, standing_frame: &GroupLayout, tile: &GroupLayout) -> Result<Pipeline, VulkanError> {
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
            groups: &[standing_frame, tile],
            buffers: &VERTEX_BUFFERS,
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            // The model's triangles are wound counter-clockwise seen from outside.
            cull: Cull::Clockwise,
            depth: STANDING_DEPTH,
            stencil: Some(STANDING_STENCIL),
            color: Color::Replaced,
            subpass: Subpass::World,
        },
    )
}

/// The trees' shadows, into the ground's shadow mask (`mask_pass`): the
/// model itself laid flat along the sun's rays (`treeShadowVertex`), over
/// the buffers the trees draw from. The darker of two shadows stays where
/// they cross, so nothing darkens twice. A tree is no caster of the light's
/// windows.
pub fn tree_shadow_pipeline(device: &Arc<Device>, mask_pass: &FramePass, standing_frame: &GroupLayout, tile: &GroupLayout) -> Result<Pipeline, VulkanError> {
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
            groups: &[standing_frame, tile],
            buffers: &VERTEX_BUFFERS,
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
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
        for model in [map_assets::TREE_MODEL, map_assets::PALM_TREE_MODEL, map_assets::CONIFER_TREE_MODEL, map_assets::UMBRELLA_PINE_TREE_MODEL, map_assets::ACACIA_TREE_MODEL] {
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
        bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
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
    fn a_far_crown_past_the_headers_height_is_still_inside_the_bound() {
        let near = TreeModelLevel { vertex_offset: 256, vertex_count: 3, index_offset: 512, index_count: 3 };
        let far = TreeModelLevel { vertex_offset: 768, index_offset: 1024, ..near };
        let mut bytes = model(&[near, far], 1280);
        bytes[264..268].copy_from_slice(&10f32.to_le_bytes());
        bytes[768..772].copy_from_slice(&5f32.to_le_bytes());
        bytes[776..780].copy_from_slice(&12f32.to_le_bytes());
        let contents = TreeModelContents::read(&bytes).unwrap();
        assert_eq!(model_reach(&contents, &bytes), 1.3);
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
        version[4] = 2;
        assert!(TreeModelContents::read(&version).unwrap_err().contains("version 2"));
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

    fn tree(x: f32, packed: u32) -> [u8; 16] {
        floats([x, 0.0, 1.0, f32::from_bits(packed)])
    }

    #[test]
    fn the_crown_or_its_shadow_can_be_in_view_with_the_trunk_outside() {
        let camera = Volume::new(&map_geo::matrix::IDENTITY);
        let high = TreeView::new(camera, [0.0, 0.0, 1.0]);
        let low = TreeView::new(camera, [3.0, 0.0, 0.0]);
        let ground = TreeGround { origin: [-8.0, 0.0], size: 4096.0, rise: 1.0 };
        let trees = [tree(9.8, 0), tree(13.0, 0), tree(18.0, 0)].concat();
        let mut drawn = Vec::new();
        assert_eq!(high.append(&mut drawn, ground, &trees, &[(0, 3)], TreeShare::All, 1.0), 0..1);
        assert_eq!(low.append(&mut drawn, ground, &trees, &[(0, 3)], TreeShare::All, 1.0), 1..3);
        assert_eq!(drawn, [tree(9.8, 0), tree(9.8, 0), tree(13.0, 0)].concat());
    }

    #[test]
    fn clipping_keeps_the_priority_prefix_and_each_kind_gets_its_own_trees() {
        let view = TreeView::new(Volume::new(&map_geo::matrix::IDENTITY), [0.0, 0.0, 1.0]);
        let ground = TreeGround { origin: [0.0; 2], size: 4096.0, rise: 1.0 };
        let trees = [tree(20.0, 0), tree(0.0, 1), tree(0.5, 0), tree(-0.5, 1)].concat();
        let ranges = instance_ranges(4, &[], QUARTERS_ALL, 0.75);
        let mut drawn = Vec::new();
        assert_eq!(view.append(&mut drawn, ground, &trees, &ranges, TreeShare::Side(0), 1.0), 0..1);
        assert_eq!(view.append(&mut drawn, ground, &trees, &ranges, TreeShare::Side(1), 1.0), 1..2);
        assert_eq!(drawn, [tree(0.5, 0), tree(0.0, 1)].concat());
    }

    #[test]
    fn the_shader_reads_the_uniforms_as_laid_out_here() {
        let source = map_shaders::module("tile/shaders/trees.wgsl").expect("the trees' shader");
        let module = naga::front::wgsl::parse_str(&source).expect("parses");
        let size = |name: &str| module.types.iter().find(|(_, ty)| ty.name.as_deref() == Some(name)).map(|(_, ty)| ty.inner.size(module.to_ctx()) as u64);
        assert_eq!(size("TreeTile"), Some(TREE_TILE_BYTES));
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
            let bytes = tree_tile_bytes(ground, share, &contents, palette, 15.0);
            let word_at = |index: usize| u32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap());
            let float = |index: usize| f32::from_bits(word_at(index));
            assert_eq!([float(0), float(5), float(10), float(12), float(13), float(15)], [2.0, 2.0, 2.0, 3.0, 4.0, 1.0]);
            assert_eq!((float(at("heightScale")), word_at(at("share"))), (0.05, word));
            for (name, color) in [("crownColor", &palette.crown_color), ("crownShadeColor", &palette.crown_shade_color), ("trunkColor", &palette.trunk_color)] {
                assert_eq!([0, 1, 2].map(|i| float(at(name) + i)), color.value(15.0));
            }
        }
        assert_ne!(palettes[TreeKind::Palm as usize], palettes[TreeKind::Conifer as usize]);
    }
}
