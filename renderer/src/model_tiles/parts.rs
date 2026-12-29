// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The parts the generated houses of a building tile repeat (the Swift
//! `ModelTileInstanceMesh`, `ModelTilePartLoad` and `ModelPartLibrary`): a
//! window's surround, a rail, a fire escape. A tile may carry them beside
//! its models (`model_tile::instances`, the field 17 of the tile): each
//! shape once, and the places it stands at as placements, 64 bytes each.
//! A house whose parts are drawn is not drawn by its painted pieces, and a
//! house without them is.
//!
//! The models of the tile stay what a frame sees, hides and casts by: a
//! run of placements names the model it belongs to by that model's run of
//! the tile's indices (`PartRun::owner`), so the parts of a model draw
//! where the model's own piece would (`batches`), and the pieces of the
//! models that have parts are left out of the tile's draw (`complement`).
//!
//! A shape is kept once for every tile that holds it (`PartLibrary`), and a
//! tile keeps its placements alone. What a tile's parts cost is counted as
//! the tile loads (`PartLoad`): a tile over the limits of a tile draws its
//! houses painted, and the tiles past the limits of a frame keep theirs as
//! the buildings' boxes (`past_the_frame`).

use std::collections::{BTreeSet, HashMap};
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::sync::{Arc, Mutex, Weak};

use ash::vk;
use map_frame::planner::Slot;
use model_tile::CompactTile;
use model_tile::instances::{INSTANCE_STRIDE, Instances, STORAGE_HEADER, VERTEX_STRIDE};

use super::cells::Run;
use crate::settings::ModelPartLimits;
use crate::vulkan::{Binding, Buffer, Device, Group, GroupLayout, Resource, VulkanError};

/// A run of placements of one shape, the parts of one model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartRun {
    /// Whether the run is drawn into the light's windows alone.
    pub shadow: bool,
    /// The shape, by its place among the tile's.
    pub shape: usize,
    /// The run of the tile's indices of the model the parts belong to: of
    /// its shadow indices for a run of the shadows.
    pub owner: Run,
    pub instances: Range<u32>,
}

/// A shape's place in the tables of its tile.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ShapeSpan {
    indices: Range<u32>,
    vertices: Range<u32>,
}

/// A shape as it is kept: its vertices, `VERTEX_STRIDE` bytes each, then its
/// indices counted from its own first vertex, so the bytes are the same in
/// every tile that holds the shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShapeBytes {
    pub data: Vec<u8>,
    /// Where the indices start in `data`.
    pub index_offset: usize,
}

impl ShapeBytes {
    pub fn index_count(&self) -> usize {
        (self.data.len() - self.index_offset) / 4
    }
}

/// The parts of a tile read into shapes and runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Parts {
    pub shapes: Vec<ShapeBytes>,
    /// In the order of the placements.
    pub runs: Vec<PartRun>,
}

impl Parts {
    /// The shapes and the runs of a decoded stream, `None` for one whose
    /// tables do not lie as the format says: each shape one run of the
    /// indices and one of the vertices, a shape after another.
    pub fn read(data: &Instances) -> Option<Parts> {
        let index = |at: u32| data.indices.get(at as usize * 4..at as usize * 4 + 4).map(|bytes| u32::from_le_bytes(bytes.try_into().expect("four bytes")));
        let mut spans: Vec<ShapeSpan> = Vec::new();
        let mut runs = Vec::with_capacity(data.runs.len());
        for run in &data.runs {
            if spans.last().is_none_or(|last| last.indices != run.indices) {
                let base = spans.last().map_or(0, |last| last.vertices.end);
                if run.indices.start != spans.last().map_or(0, |last| last.indices.end) || run.indices.is_empty() {
                    return None;
                }
                let mut end = base;
                for at in run.indices.clone() {
                    let vertex = index(at).filter(|vertex| *vertex >= base)?;
                    end = end.max(vertex.checked_add(1)?);
                }
                spans.push(ShapeSpan { indices: run.indices.clone(), vertices: base..end });
            }
            runs.push(PartRun { shadow: run.shadow, shape: spans.len() - 1, owner: run.model.clone(), instances: run.instances.clone() });
        }
        let shapes = spans
            .iter()
            .map(|span| {
                let mut bytes = data.vertices.get(span.vertices.start as usize * VERTEX_STRIDE..span.vertices.end as usize * VERTEX_STRIDE)?.to_vec();
                let index_offset = bytes.len();
                for at in span.indices.clone() {
                    bytes.extend_from_slice(&(index(at)? - span.vertices.start).to_le_bytes());
                }
                Some(ShapeBytes { data: bytes, index_offset })
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Parts { shapes, runs })
    }
}

/// What the parts of a tile cost (the Swift `ModelTilePartLoad`): every
/// placement of every shape, the ones drawn into the light's windows
/// counted twice, once for each window. The models the parts belong to are
/// found once, as the tile loads, so a busy frame keeps the other models of
/// a tile whose parts it has no room for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartLoad {
    /// The ids of the models that have parts.
    pub owners: BTreeSet<String>,
    pub triangles: u64,
    pub placements: u64,
    pub shapes: u64,
    pub bytes: u64,
    color_calls: u64,
    shadow_calls: u64,
    color_runs: u64,
    runs_by_id: HashMap<String, u64>,
}

impl PartLoad {
    pub fn new(parts: &Parts, placement_bytes: usize, tile: &CompactTile) -> PartLoad {
        // The models lie in the order of the cells, and a frame keeps or
        // drops a cell whole, in a tile giving way to finer ones too.
        let mut cell_of: HashMap<usize, usize> = HashMap::new();
        let mut cell = 0;
        for model in tile.models.iter().filter(|model| model.index_count > 0) {
            while cell < tile.cells.len() && tile.cells[cell].first_index + tile.cells[cell].index_count <= model.first_index {
                cell += 1;
            }
            cell_of.insert(model.first_index, cell);
        }
        let mut starts: HashMap<usize, u64> = HashMap::new();
        let (mut triangles, mut placements) = (0, 0);
        let (mut color_calls, mut shadow_calls, mut color_runs) = (0, 0, 0);
        let (mut shape, mut last_cell, mut groups) = (None, None, 0u64);
        for run in &parts.runs {
            let count = u64::from(run.instances.end - run.instances.start) * if run.shadow { 2 } else { 1 };
            placements += count;
            triangles += count * (parts.shapes[run.shape].index_count() / 3) as u64;
            if run.shadow {
                // Each window of the light may cut any of the casters out.
                shadow_calls += 2;
                shape = None;
                continue;
            }
            color_runs += 1;
            let start = run.owner.start as usize;
            *starts.entry(start).or_default() += 1;
            let current = cell_of.get(&start).copied().unwrap_or(start);
            if shape != Some(run.shape) {
                shape = Some(run.shape);
                groups = 0;
            }
            // The cells of a shape one after another draw in half as many
            // calls at the most: two kept cells need one dropped between
            // them to be two draws.
            if groups == 0 || last_cell != Some(current) {
                if groups.is_multiple_of(2) {
                    color_calls += 1;
                }
                groups += 1;
                last_cell = Some(current);
            }
        }
        let runs_by_id: HashMap<String, u64> = tile.models.iter().filter(|model| model.index_count > 0).filter_map(|model| Some((model.id.clone(), *starts.get(&model.first_index)?))).collect();
        PartLoad {
            owners: runs_by_id.keys().cloned().collect(),
            triangles,
            placements,
            shapes: parts.shapes.len() as u64,
            bytes: (placement_bytes + parts.shapes.iter().map(|shape| shape.data.len()).sum::<usize>()) as u64,
            color_calls,
            shadow_calls,
            color_runs,
            runs_by_id,
        }
    }

    /// The cost of the same models drawn by their painted pieces: of a tile
    /// whose parts are over the limits of a tile, or are not drawn at its zoom.
    pub fn painted(&self, tile: &CompactTile) -> PartLoad {
        let indices: usize = tile.models.iter().filter(|model| self.owners.contains(&model.id)).map(|model| model.index_count + 2 * model.shadow_index_count).sum();
        PartLoad { owners: self.owners.clone(), triangles: (indices / 3) as u64, placements: 0, shapes: 0, bytes: 0, color_calls: 0, shadow_calls: 0, color_runs: 0, runs_by_id: HashMap::new() }
    }

    /// The draws the parts take at the most with the models of `hidden`
    /// left out. A hidden model may cut a draw in two, and no more draws
    /// are needed than the runs left.
    pub fn draw_calls(&self, hidden: &BTreeSet<String>) -> u64 {
        if hidden.is_empty() || self.color_runs == 0 {
            return self.color_calls + self.shadow_calls;
        }
        let removed: u64 = hidden.iter().filter_map(|id| self.runs_by_id.get(id)).sum();
        (self.color_calls + removed).min(self.color_runs - removed) + self.shadow_calls
    }

    /// Whether the parts are within the limits of a tile. A tile over one of them draws its painted pieces.
    pub fn can_upload(&self, limits: &ModelPartLimits) -> bool {
        self.triangles <= limits.tile_triangles && self.placements <= limits.tile_placements && self.shapes <= limits.tile_shapes && self.bytes <= limits.tile_bytes
    }
}

/// The parts a tile's bytes carry, read on a thread of the store: what they
/// cost, and what goes on the GPU of them, `None` for a tile that draws its
/// houses painted.
pub struct ReadParts {
    pub load: PartLoad,
    /// The shapes and the runs, and the placements as the shader reads them.
    pub upload: Option<(Parts, Vec<u8>)>,
}

impl ReadParts {
    /// The parts in `stream`, the field 17 of the bytes of `tile`. `None`
    /// for a stream that cannot be read, of a later version or cut short:
    /// the tile's houses are whole without it, painted. A tile over the
    /// `limits` of a tile, and one of the zooms whose blocks are layered
    /// (`DEEPEST_LAYERED_ZOOM`), keeps its parts off the GPU and counts as painted.
    pub fn of(stream: &[u8], tile: &CompactTile, limits: &ModelPartLimits) -> Option<ReadParts> {
        let place = (tile.zoom, tile.x, tile.y);
        let data = match Instances::decode(stream, tile) {
            Ok(data) => data,
            Err(error) => {
                log::warn!("the parts of building tile {place:?} cannot be read ({error}). Its houses draw painted.");
                return None;
            }
        };
        let Some(parts) = Parts::read(&data) else {
            log::warn!("the parts of building tile {place:?} are not a shape after another. Its houses draw painted.");
            return None;
        };
        let load = PartLoad::new(&parts, data.storage.len().saturating_sub(STORAGE_HEADER), tile);
        let uploads = load.can_upload(limits) && i64::from(tile.zoom) > i64::from(tile_parse::buildings::DEEPEST_LAYERED_ZOOM);
        Some(if uploads { ReadParts { load, upload: Some((parts, data.storage)) } } else { ReadParts { load: load.painted(tile), upload: None } })
    }
}

/// The layout of a tile's placements: the third place of the shader's third
/// group (`modelParts`), after the two of the textures these models have none of.
pub fn placements_layout(device: &Arc<Device>) -> Result<GroupLayout, VulkanError> {
    GroupLayout::new(device, "model tile parts", &[Binding::Nothing, Binding::Nothing, Binding::Storage])
}

/// The runs of a tile's indices that belong to no model with parts, in
/// their order: what the tile still draws by its own mesh. `runs` are the
/// parts' of one pass, and `index_count` the indices of that pass.
pub fn complement(runs: &[PartRun], index_count: u32) -> Vec<Run> {
    let mut owners: Vec<&Run> = runs.iter().map(|run| &run.owner).collect();
    owners.sort_by_key(|owner| owner.start);
    owners.dedup();
    let mut kept = Vec::new();
    let mut first = 0;
    for owner in owners {
        if first < owner.start {
            kept.push(first..owner.start);
        }
        first = first.max(owner.end);
    }
    if first < index_count {
        kept.push(first..index_count);
    }
    kept
}

/// The draws of `runs`: a shape with the placements of it one after
/// another, of the models `visible` holds, or of every model for `None`. A
/// model is held by the first of its indices, since a frame keeps or drops
/// a model whole. `visible` is in the order of the indices.
pub fn group(runs: &[PartRun], visible: Option<&[Run]>) -> Vec<(usize, Range<u32>)> {
    let mut draws: Vec<(usize, Range<u32>)> = Vec::new();
    let mut seen: HashMap<u32, bool> = HashMap::new();
    for run in runs {
        if let Some(visible) = visible {
            let key = run.owner.start;
            let is_visible = *seen.entry(key).or_insert_with(|| {
                let at = visible.partition_point(|held| held.end <= key);
                visible.get(at).is_some_and(|held| held.contains(&key))
            });
            if !is_visible {
                continue;
            }
        }
        match draws.last_mut() {
            Some((shape, instances)) if *shape == run.shape && instances.end == run.instances.start => instances.end = run.instances.end,
            _ => draws.push((run.shape, run.instances.clone())),
        }
    }
    draws
}

/// A tile with parts a frame may draw, as the frame's limits weigh it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    /// Whether the camera may see the tile. The tiles next to the view are
    /// placed too, and count after the ones in it.
    pub in_view: bool,
    /// The square of the distance from the eye to the middle of the tile's models.
    pub range: f64,
    /// Where the tile is placed: what orders two tiles equally far.
    pub square: Slot,
    pub triangles: u64,
    pub placements: u64,
    pub draw_calls: u64,
}

/// The candidates past the limits of a frame, by their places in
/// `candidates`: the tiles in view go first, the nearest first, and one
/// that does not fit what is left of the limits is passed over, a lighter
/// one after it still taken.
pub fn past_the_frame(candidates: &[Candidate], limits: &ModelPartLimits) -> Vec<usize> {
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    let key = |square: &Slot| (square.tile.z, square.tile.x, square.tile.y, square.wrap);
    order.sort_by(|&a, &b| {
        let (a, b) = (&candidates[a], &candidates[b]);
        b.in_view.cmp(&a.in_view).then(a.range.total_cmp(&b.range)).then_with(|| key(&a.square).cmp(&key(&b.square)))
    });
    let (mut triangles, mut placements, mut calls) = (limits.frame_triangles, limits.frame_placements, limits.frame_draw_calls);
    let mut past = Vec::new();
    for at in order {
        let candidate = &candidates[at];
        if candidate.triangles > triangles || candidate.placements > placements || candidate.draw_calls > calls {
            past.push(at);
            continue;
        }
        triangles -= candidate.triangles;
        placements -= candidate.placements;
        calls -= candidate.draw_calls;
    }
    past.sort_unstable();
    past
}

/// A shape on the GPU. Several share a buffer: the vertices of this one
/// start at `vertex_offset` of it and its indices, counted from its own
/// first vertex, at `index_offset`.
pub struct Shape {
    pub buffer: Buffer,
    pub vertex_offset: u64,
    pub index_offset: u64,
    pub index_count: u32,
}

impl Shape {
    fn holds(&self, source: &ShapeBytes) -> bool {
        self.index_offset - self.vertex_offset == source.index_offset as u64 && self.index_count as usize == source.index_count() && self.buffer.bytes(self.vertex_offset, source.data.len() as u64) == source.data
    }
}

/// The bytes a buffer of new shapes holds at the most, unless one shape is
/// more: an uncommon detail does not keep the vertices of a whole
/// neighbourhood from going.
const PAGE_BYTES: usize = 16 * 1024;

/// What a shape's place in its buffer is a multiple of.
const SHAPE_ALIGNMENT: usize = 16;

#[derive(Default)]
struct Shelves {
    /// The shapes by the hash of their bytes. A tile holds its shapes, so
    /// the last tile to go takes a shape with it.
    buckets: HashMap<u64, Vec<Weak<Shape>>>,
    loads: u32,
}

/// The shapes of every tile of a map, each kept once (the Swift
/// `ModelPartLibrary`): the same window surround stands on the houses of a
/// whole town. Neither a colour, a model, a place nor a zoom tells two
/// shapes apart, only their bytes, which are compared when their hashes
/// meet. Tiles load on several threads, so one lock holds both the search
/// and what is added.
#[derive(Default)]
pub struct PartLibrary(Mutex<Shelves>);

impl PartLibrary {
    /// The shapes of `sources` on the GPU, in their order: the ones a tile
    /// holds already, and the others written into buffers of their own.
    pub fn shapes(&self, device: &Arc<Device>, sources: &[ShapeBytes]) -> Result<Vec<Arc<Shape>>, VulkanError> {
        let keys: Vec<u64> = sources
            .iter()
            .map(|source| {
                let mut hasher = std::collections::hash_map::DefaultHasher::new();
                (source.index_offset, &source.data).hash(&mut hasher);
                hasher.finish()
            })
            .collect();
        let mut shelves = self.0.lock().expect("the part library");
        shelves.loads += 1;
        if shelves.loads.is_multiple_of(32) {
            shelves.buckets.retain(|_, shapes| {
                shapes.retain(|shape| shape.strong_count() > 0);
                !shapes.is_empty()
            });
        }
        // A source is a shape held already, or the bytes of a new buffer from an offset on.
        enum Place {
            Held(Arc<Shape>),
            New { page: usize, offset: usize },
            /// The same bytes as an earlier source of this call.
            Same(usize),
        }
        let aligned = |source: &ShapeBytes| source.data.len().next_multiple_of(SHAPE_ALIGNMENT);
        let mut remaining: usize = sources.iter().map(aligned).sum();
        let mut pages: Vec<(Vec<u8>, usize)> = Vec::new();
        let mut places: Vec<Place> = Vec::with_capacity(sources.len());
        for (at, (source, key)) in sources.iter().zip(&keys).enumerate() {
            let size = aligned(source);
            let held = shelves.buckets.get(key).and_then(|shapes| shapes.iter().filter_map(Weak::upgrade).find(|shape| shape.holds(source)));
            let place = if let Some(shape) = held {
                Place::Held(shape)
            } else if let Some(earlier) = (0..at).find(|&earlier| keys[earlier] == *key && sources[earlier] == *source) {
                Place::Same(earlier)
            } else {
                if pages.last().is_none_or(|(bytes, capacity)| bytes.len() + size > *capacity) {
                    pages.push((Vec::new(), size.max(remaining.min(PAGE_BYTES))));
                }
                let (bytes, _) = pages.last_mut().expect("a page");
                let offset = bytes.len();
                bytes.extend_from_slice(&source.data);
                bytes.resize(offset + size, 0);
                Place::New { page: pages.len() - 1, offset }
            };
            places.push(place);
            remaining -= size;
        }
        let buffers = pages.iter().map(|(bytes, _)| Buffer::with_contents(device, "the parts of the buildings", vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER, bytes)).collect::<Result<Vec<_>, _>>()?;
        let mut shapes: Vec<Arc<Shape>> = Vec::with_capacity(sources.len());
        for ((place, source), key) in places.into_iter().zip(sources).zip(keys) {
            let shape = match place {
                Place::Held(shape) => shape,
                Place::Same(earlier) => shapes[earlier].clone(),
                Place::New { page, offset } => {
                    let shape = Arc::new(Shape { buffer: buffers[page].clone(), vertex_offset: offset as u64, index_offset: (offset + source.index_offset) as u64, index_count: source.index_count() as u32 });
                    shelves.buckets.entry(key).or_default().push(Arc::downgrade(&shape));
                    shape
                }
            };
            shapes.push(shape);
        }
        Ok(shapes)
    }
}

/// A draw of the parts: a shape and the placements of it one after another.
#[derive(Clone)]
pub struct Batch {
    pub shape: Arc<Shape>,
    pub instances: Range<u32>,
}

/// The runs of a tile's indices a frame drew, and the draws of the parts of the models in them.
type Selection = (Vec<Run>, Arc<[Batch]>);

/// The parts of a tile on the GPU (the Swift `ModelTileInstanceMesh`): its
/// placements, and the shapes they stand, which the tile shares with the
/// others (`PartLibrary`).
pub struct InstanceMesh {
    /// The placements as the shader reads them (`modelParts`): the box of
    /// the tile's models, then the placements.
    pub placements: Group,
    /// The placements of the tile: what a draw's first instance counts the draw's record in.
    pub placement_count: u32,
    /// The bytes the tile is counted to hold, its shapes too, whoever else holds them.
    pub cost: u64,
    /// The runs of the tile's indices that are the pieces of the models without parts.
    pub ordinary: Vec<Run>,
    /// The same of its shadow indices.
    pub ordinary_shadows: Vec<Run>,
    shapes: Vec<Arc<Shape>>,
    runs: Vec<PartRun>,
    shadows: Vec<PartRun>,
    whole: Arc<[Batch]>,
    whole_shadows: Arc<[Batch]>,
    /// The last draws of a part of the tile: a camera that moves keeps the
    /// same cells in view over many frames.
    selection: Mutex<Option<Selection>>,
}

impl InstanceMesh {
    /// Puts the parts of a tile on the GPU, from any thread. `storage` is
    /// the stream's (`Instances::storage`), and the two counts are the
    /// indices of the tile's models and of their shadow meshes.
    #[allow(clippy::too_many_arguments)]
    pub fn new(device: &Arc<Device>, layout: &GroupLayout, library: &PartLibrary, name: &str, parts: &Parts, storage: &[u8], index_count: u32, shadow_index_count: u32) -> Result<InstanceMesh, VulkanError> {
        let buffer = Buffer::with_contents(device, name, vk::BufferUsageFlags::STORAGE_BUFFER, storage)?;
        let placements = Group::new(layout, name, &[Resource::Nothing, Resource::Nothing, Resource::Buffer(&buffer)])?;
        let shapes = library.shapes(device, &parts.shapes)?;
        // Two shapes of the same bytes are one, and their placements one after another one draw.
        let same: Vec<usize> = (0..shapes.len()).map(|at| (0..at).find(|&earlier| Arc::ptr_eq(&shapes[earlier], &shapes[at])).unwrap_or(at)).collect();
        let of_pass = |shadow: bool| parts.runs.iter().filter(|run| run.shadow == shadow).map(|run| PartRun { shape: same[run.shape], ..run.clone() }).collect::<Vec<_>>();
        let (runs, shadows) = (of_pass(false), of_pass(true));
        let batches = |runs: &[PartRun], visible: Option<&[Run]>| batches_of(&shapes, runs, visible);
        Ok(InstanceMesh {
            placements,
            placement_count: ((storage.len().saturating_sub(STORAGE_HEADER)) / INSTANCE_STRIDE) as u32,
            cost: buffer.size() + parts.shapes.iter().map(|shape| shape.data.len() as u64).sum::<u64>(),
            ordinary: complement(&runs, index_count),
            ordinary_shadows: complement(&shadows, shadow_index_count),
            whole: batches(&runs, None),
            whole_shadows: batches(&shadows, None),
            shapes,
            runs,
            shadows,
            selection: Mutex::new(None),
        })
    }

    /// Whether some of the parts cast shadows of their own.
    pub fn casts(&self) -> bool {
        !self.shadows.is_empty()
    }

    /// The draws of the parts of the models `visible` holds, every one for
    /// `None`: of the picture, or with `shadow` of the light's windows,
    /// whose runs are of the tile's shadow indices.
    pub fn batches(&self, visible: Option<&[Run]>, shadow: bool) -> Arc<[Batch]> {
        let Some(visible) = visible else { return if shadow { self.whole_shadows.clone() } else { self.whole.clone() } };
        if shadow {
            return batches_of(&self.shapes, &self.shadows, Some(visible));
        }
        let mut selection = self.selection.lock().expect("the parts' last draws");
        match &*selection {
            Some((held, batches)) if held == visible => batches.clone(),
            _ => {
                let batches = batches_of(&self.shapes, &self.runs, Some(visible));
                *selection = Some((visible.to_vec(), batches.clone()));
                batches
            }
        }
    }
}

fn batches_of(shapes: &[Arc<Shape>], runs: &[PartRun], visible: Option<&[Run]>) -> Arc<[Batch]> {
    group(runs, visible).into_iter().map(|(shape, instances)| Batch { shape: shapes[shape].clone(), instances }).collect()
}

#[cfg(test)]
mod tests {
    use model_tile::compact::DecodedModel;
    use model_tile::instances::InstanceRun;
    use model_tile::TileCell;

    use super::*;
    use crate::versioned_tiles::Tile;

    /// A tile of `counts` models, a cell each, the model `at` named "house at" with its indices and its shadow indices.
    fn tile(counts: &[(usize, usize)]) -> CompactTile {
        let (mut first_index, mut first_shadow_index) = (0, 0);
        let models: Vec<DecodedModel> = counts
            .iter()
            .enumerate()
            .map(|(at, &(index_count, shadow_index_count))| {
                let model = DecodedModel { id: format!("house {at}"), latitude: 0.0, longitude: 0.0, altitude_meters: 0.0, replaced_buildings: Vec::new(), first_vertex: 0, vertex_count: 0, first_index, index_count, first_shadow_index, shadow_index_count, bounds_minimum: [0.0; 3], bounds_maximum: [1.0; 3] };
                first_index += index_count;
                first_shadow_index += shadow_index_count;
                model
            })
            .collect();
        let cells = models.iter().map(|model| TileCell { first_index: model.first_index, index_count: model.index_count, bounds_minimum: [0.0; 3], bounds_maximum: [1.0; 3] }).collect();
        CompactTile { zoom: 15, x: 0, y: 0, models, cells_per_side: 2, cells, bounds_minimum: [0.0; 3], bounds_maximum: [1.0; 3], vertices: Vec::new(), indices: vec![0; first_index], shadow_vertices: Vec::new(), shadow_indices: vec![0; first_shadow_index] }
    }

    /// A stream of two shapes, a triangle and a square of two, their vertices one table and their indices another.
    fn stream(runs: Vec<InstanceRun>) -> Instances {
        let count = runs.last().map_or(0, |run| run.instances.end) as usize;
        let indices: Vec<u8> = [0u32, 1, 2, 3, 4, 5, 3, 5, 6].iter().flat_map(|index| index.to_le_bytes()).collect();
        let vertices: Vec<u8> = (0..7 * VERTEX_STRIDE).map(|byte| byte as u8).collect();
        Instances { runs, vertices, indices, storage: vec![0; STORAGE_HEADER + count * INSTANCE_STRIDE] }
    }

    const TRIANGLE: Range<u32> = 0..3;
    const SQUARE: Range<u32> = 3..9;

    fn run(shadow: bool, model: Range<u32>, indices: Range<u32>, instances: Range<u32>) -> InstanceRun {
        InstanceRun { shadow, model, indices, instances }
    }

    fn ids(ids: &[&str]) -> BTreeSet<String> {
        ids.iter().map(|id| (*id).to_owned()).collect()
    }

    #[test]
    fn a_shape_is_its_vertices_and_its_indices_counted_from_its_own_first() {
        let data = stream(vec![run(false, 0..30, TRIANGLE, 0..4), run(false, 30..60, TRIANGLE, 4..6), run(false, 30..60, SQUARE, 6..7), run(true, 0..6, SQUARE, 7..9)]);
        let parts = Parts::read(&data).expect("the parts");
        assert_eq!(parts.runs.iter().map(|run| (run.shadow, run.shape, run.owner.clone(), run.instances.clone())).collect::<Vec<_>>(), [(false, 0, 0..30, 0..4), (false, 0, 30..60, 4..6), (false, 1, 30..60, 6..7), (true, 1, 0..6, 7..9)]);
        let [triangle, square] = &parts.shapes[..] else { panic!("two shapes") };
        assert_eq!((triangle.index_offset, triangle.index_count()), (3 * VERTEX_STRIDE, 3));
        assert_eq!(triangle.data[..triangle.index_offset], data.vertices[..3 * VERTEX_STRIDE]);
        assert_eq!((square.index_offset, square.index_count()), (4 * VERTEX_STRIDE, 6));
        assert_eq!(square.data[..square.index_offset], data.vertices[3 * VERTEX_STRIDE..]);
        let local: Vec<u32> = square.data[square.index_offset..].as_chunks::<4>().0.iter().map(|bytes| u32::from_le_bytes(*bytes)).collect();
        assert_eq!(local, [0, 1, 2, 0, 2, 3]);
        // A shape that does not follow the one before it, or reads a vertex of it, is no table of shapes.
        assert_eq!(Parts::read(&stream(vec![run(false, 0..30, SQUARE, 0..1)])), None);
        let mut shared = stream(vec![run(false, 0..30, TRIANGLE, 0..1), run(false, 0..30, SQUARE, 1..2)]);
        shared.indices[3 * 4..4 * 4].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(Parts::read(&shared), None);
    }

    #[test]
    fn the_parts_of_a_tile_cost_their_placements_and_those_of_the_shadows_twice() {
        let tile = tile(&[(30, 6), (30, 0), (30, 0)]);
        let data = stream(vec![run(false, 0..30, TRIANGLE, 0..4), run(false, 30..60, TRIANGLE, 4..6), run(false, 30..60, SQUARE, 6..7), run(true, 0..6, SQUARE, 7..9)]);
        let parts = Parts::read(&data).expect("the parts");
        let load = PartLoad::new(&parts, data.storage.len() - STORAGE_HEADER, &tile);
        assert_eq!(load.owners, ids(&["house 0", "house 1"]), "the third house has no parts");
        // Six triangles and one square of two, then two squares into each of two windows.
        assert_eq!((load.placements, load.triangles), (4 + 2 + 1 + 2 * 2, 6 + 2 + 2 * 2 * 2));
        assert_eq!((load.shapes, load.bytes), (2, (9 * INSTANCE_STRIDE + 7 * VERTEX_STRIDE + 9 * 4) as u64));
        // The triangles of two cells one after another are one draw, the square another, and the shadow one for each window.
        assert_eq!(load.draw_calls(&BTreeSet::new()), 2 + 2);
        // A hidden house may cut a draw in two, and no more draws are left than runs.
        assert_eq!(load.draw_calls(&ids(&["house 0"])), 2 + 2);
        assert_eq!(load.draw_calls(&ids(&["house 1", "elsewhere"])), 1 + 2);
        assert_eq!(load.draw_calls(&ids(&["house 2"])), 2 + 2);
    }

    #[test]
    fn the_cells_of_a_shape_draw_in_half_as_many_calls_at_the_most() {
        let tile = tile(&[(30, 0); 5]);
        let of = |houses: &[u32]| {
            let runs = houses.iter().enumerate().map(|(at, house)| run(false, house * 30..house * 30 + 30, TRIANGLE, at as u32..at as u32 + 1)).collect();
            let data = stream(runs);
            PartLoad::new(&Parts::read(&data).expect("the parts"), 0, &tile).draw_calls(&BTreeSet::new())
        };
        assert_eq!([of(&[0]), of(&[0, 1]), of(&[0, 1, 2]), of(&[0, 1, 2, 3]), of(&[0, 1, 2, 3, 4])], [1, 1, 2, 2, 3]);
        // Two runs of one house are one cell.
        assert_eq!(of(&[0, 0, 0]), 1);
    }

    #[test]
    fn a_tile_over_a_limit_of_a_tile_draws_painted() {
        let tile = tile(&[(30, 6), (30, 0), (60, 12)]);
        let data = stream(vec![run(false, 0..30, TRIANGLE, 0..4), run(true, 0..6, TRIANGLE, 4..5)]);
        let load = PartLoad::new(&Parts::read(&data).expect("the parts"), data.storage.len() - STORAGE_HEADER, &tile);
        let limits = ModelPartLimits { tile_triangles: load.triangles, tile_placements: load.placements, tile_shapes: load.shapes, tile_bytes: load.bytes, frame_triangles: 0, frame_placements: 0, frame_draw_calls: 0 };
        assert!(load.can_upload(&limits), "the limits of a frame are not a tile's");
        for over in [ModelPartLimits { tile_triangles: load.triangles - 1, ..limits }, ModelPartLimits { tile_placements: load.placements - 1, ..limits }, ModelPartLimits { tile_shapes: 0, ..limits }, ModelPartLimits { tile_bytes: load.bytes - 1, ..limits }] {
            assert!(!load.can_upload(&over), "{over:?}");
        }
        // Painted, the house costs its own triangles and those of its shadow mesh twice, and takes no draw of the parts.
        let painted = load.painted(&tile);
        assert_eq!((painted.owners.clone(), painted.triangles, painted.placements, painted.shapes, painted.bytes), (ids(&["house 0"]), (30 + 2 * 6) / 3, 0, 0, 0));
        assert_eq!(painted.draw_calls(&ids(&["house 0"])), 0);
    }

    /// A run alone, as a frame names the models of a tile in view whole.
    fn one(run: Run) -> Vec<Run> {
        std::iter::once(run).collect()
    }

    fn part(shape: usize, owner: Range<u32>, instances: Range<u32>) -> PartRun {
        PartRun { shadow: false, shape, owner, instances }
    }

    #[test]
    fn the_pieces_of_the_models_with_parts_are_left_out_of_the_tiles_draw() {
        let runs = [part(0, 30..60, 0..1), part(1, 30..60, 1..2), part(0, 90..120, 2..3)];
        assert_eq!(complement(&runs, 150), vec![0..30, 60..90, 120..150]);
        assert_eq!(complement(&runs, 120), vec![0..30, 60..90]);
        assert_eq!(complement(&[], 150), vec![0..150]);
        assert!(complement(&[part(0, 0..150, 0..1)], 150).is_empty(), "every model draws by its parts");
    }

    #[test]
    fn the_parts_draw_a_shape_with_its_placements_one_after_another() {
        let runs = [part(0, 0..30, 0..4), part(0, 30..60, 4..6), part(1, 30..60, 6..7), part(1, 60..90, 7..9), part(0, 90..120, 9..10)];
        assert_eq!(group(&runs, None), vec![(0, 0..6), (1, 6..9), (0, 9..10)]);
        // Of the models in view alone: a model is in by the first of its indices.
        assert_eq!(group(&runs, Some(&one(0..60))), vec![(0, 0..6), (1, 6..7)]);
        assert_eq!(group(&runs, Some(&[30..45, 90..120])), vec![(0, 4..6), (1, 6..7), (0, 9..10)]);
        // A model left out between two of a shape cuts the draw in two.
        let split = [part(0, 0..30, 0..1), part(0, 30..60, 1..2), part(0, 60..90, 2..3)];
        assert_eq!(group(&split, Some(&[0..30, 60..90])), vec![(0, 0..1), (0, 2..3)]);
        assert!(group(&runs, Some(&[])).is_empty());
        assert!(group(&runs, Some(&one(15..30))).is_empty(), "a run that starts past a model's first index does not hold it");
    }

    fn candidate(in_view: bool, range: f64, x: i32, cost: [u64; 3]) -> Candidate {
        let [triangles, placements, draw_calls] = cost;
        Candidate { in_view, range, square: Slot { tile: Tile { z: 15, x, y: 0 }, wrap: 0 }, triangles, placements, draw_calls }
    }

    #[test]
    fn the_tiles_past_the_limits_of_a_frame_are_the_farthest() {
        let limits = |frame_triangles, frame_placements, frame_draw_calls| ModelPartLimits { tile_triangles: 0, tile_placements: 0, tile_shapes: 0, tile_bytes: 0, frame_triangles, frame_placements, frame_draw_calls };
        let tiles = [candidate(true, 9.0, 0, [100, 10, 4]), candidate(true, 1.0, 1, [100, 10, 4]), candidate(true, 4.0, 2, [100, 10, 4])];
        assert!(past_the_frame(&tiles, &limits(300, 30, 12)).is_empty());
        assert_eq!(past_the_frame(&tiles, &limits(299, 30, 12)), [0], "the farthest gives way");
        assert_eq!(past_the_frame(&tiles, &limits(300, 19, 12)), [0, 2]);
        assert_eq!(past_the_frame(&tiles, &limits(300, 30, 3)), [0, 1, 2]);
        // A tile next to the view counts after the ones in it, however near.
        let beside = [candidate(false, 0.5, 0, [100, 10, 4]), candidate(true, 9.0, 1, [100, 10, 4])];
        assert_eq!(past_the_frame(&beside, &limits(100, 10, 4)), [0]);
        // A tile that does not fit is passed over, and a lighter one farther off still drawn.
        let heavy = [candidate(true, 1.0, 0, [100, 10, 4]), candidate(true, 2.0, 1, [250, 10, 4]), candidate(true, 3.0, 2, [100, 10, 4])];
        assert_eq!(past_the_frame(&heavy, &limits(200, 30, 12)), [1]);
        // Two tiles equally far are taken in the order of their squares, whatever order the frame names them in.
        let level = [candidate(true, 1.0, 5, [100, 10, 4]), candidate(true, 1.0, 3, [100, 10, 4])];
        assert_eq!(past_the_frame(&level, &limits(100, 10, 4)), [0]);
    }
}
