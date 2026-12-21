// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! A building or model tile can cover much more than the screen. Skip
//! runs whose bounds miss the camera. Adjacent runs draw together.
//! The light sees a different part of the city and keeps its own coverage.

use std::ops::Range;

use model_tile::contents::Model;
use tile_parse::buildings::packing::BuildingTileMeta;

use super::buildings::{EXTRUDED_VERTEX_STRIDE, QUARTER_COUNT};
use crate::scene_models::math::{Bounds, Volume};

/// A minimum before closing a block at the end of a volume. Smaller
/// blocks reject more geometry but cost more draw calls on dense tiles.
const BLOCK_INDICES: usize = 3 * 512;

/// Each block starts at the previous end. With no blocks the whole range draws.
#[derive(Default)]
pub(crate) struct MeshVisibility(Vec<Block>);

struct Block {
    end: u32,
    bounds: Bounds,
}

fn vertex_index(bytes: &[u8]) -> Option<usize> {
    match bytes {
        [a, b] => Some(u16::from_le_bytes([*a, *b]) as usize),
        [a, b, c, d] => Some(u32::from_le_bytes([*a, *b, *c, *d]) as usize),
        _ => None,
    }
}

/// The parser packs one volume at a time, with its ordinal in every
/// vertex. Volumes sharing a footprint can have equal depths, so they
/// must keep their order. A grid remembers the last sort key covering
/// each cell. A later volume can only move past unrelated volumes.
const GRID: usize = 128;

#[derive(Clone, Copy)]
struct PackedBounds {
    low: [i16; 3],
    high: [i16; 3],
}

impl PackedBounds {
    const EMPTY: Self = Self { low: [i16::MAX; 3], high: [i16::MIN; 3] };

    fn vertex(vertex: &[u8]) -> Self {
        let point = std::array::from_fn(|i| i16::from_le_bytes([vertex[i * 2], vertex[i * 2 + 1]]));
        Self { low: point, high: point }
    }

    fn include(&mut self, other: Self) {
        for i in 0..3 {
            self.low[i] = self.low[i].min(other.low[i]);
            self.high[i] = self.high[i].max(other.high[i]);
        }
    }

    fn bounds(self) -> Bounds {
        // tile-extruded.wgsl reads signed coordinates with two fractional bits.
        let unpack = |x| f32::from(x) * 0.25;
        Bounds { minimum: self.low.map(unpack), maximum: self.high.map(unpack) }
    }

    fn sort_key(self, last: &mut [u16]) -> u16 {
        // Morton order puts neighbouring buildings in neighbouring runs.
        // Include half a tile unit on each side when checking for overlap.
        let cell = |x: i32| (x * GRID as i32 / (4 * 4096)).clamp(0, GRID as i32 - 1) as usize;
        let [x0, y0, _] = self.low.map(|x| cell(i32::from(x) - 2));
        let [x1, y1, _] = self.high.map(|x| cell(i32::from(x) + 2));
        let spread = |x: usize| (0..GRID.ilog2()).fold(0u16, |key, bit| key | (((x >> bit) & 1) as u16) << (2 * bit));
        let mut key = spread((x0 + x1) / 2) | (spread((y0 + y1) / 2) << 1);
        let row = |y| y * GRID + x0..=y * GRID + x1;
        for y in y0..=y1 {
            for &previous in &last[row(y)] {
                key = key.max(previous);
            }
        }
        for y in y0..=y1 {
            last[row(y)].fill(key);
        }
        key
    }
}

impl MeshVisibility {
    /// The extent of the actual vertices, including roofs over the tile
    /// edge, even for a tile where a model may hide some of the buildings.
    pub(super) fn building_bounds(vertices: &[u8]) -> Bounds {
        let mut bounds = PackedBounds::EMPTY;
        for vertex in vertices.as_chunks::<{ EXTRUDED_VERTEX_STRIDE as usize }>().0 {
            bounds.include(PackedBounds::vertex(vertex));
        }
        bounds.bounds()
    }

    /// Bounds of the buildings each model can hide, in the stable order
    /// of the tile's model table. Measure once before uploading the arena.
    pub(super) fn replacement_bounds(arena: &[u8], meta: &BuildingTileMeta) -> Option<Vec<Bounds>> {
        if meta.model_ranges.is_empty() {
            return None;
        }
        let [vertices, indices, _] = meta.spans;
        let vertices = arena[vertices.byte_offset..][..vertices.byte_count].as_chunks::<{ EXTRUDED_VERTEX_STRIDE as usize }>().0;
        let data = &arena[indices.byte_offset..][..indices.byte_count];
        let width @ (2 | 4) = usize::from(indices.index_width?) else { return None };
        let mut boxes = Vec::with_capacity(meta.model_ranges.len());
        for ranges in meta.model_ranges.values() {
            let mut bounds = PackedBounds::EMPTY;
            for &(start, end) in ranges {
                let run = data.get(start as usize * width..end as usize * width)?;
                for index in run.chunks_exact(width) {
                    bounds.include(PackedBounds::vertex(vertices.get(vertex_index(index)?)?));
                }
            }
            boxes.push(bounds.bounds());
        }
        Some(boxes)
    }

    /// The model table gives the boxes in tile space, before quantization.
    /// Round out by a step of the tile's 16-bit positions. Only use a table
    /// that partitions the original draw in order, with no gaps or overlaps.
    pub(crate) fn models(models: &[Model], count: usize, tile: Bounds) -> Self {
        let step = tile.maximum_extent() as f32 / f32::from(u16::MAX);
        let mut blocks = Vec::with_capacity(models.len());
        let mut start = 0;
        for model in models {
            if model.first_index != start || !model.index_count.is_multiple_of(3) || (0..3).any(|i| model.bounds_minimum[i] > model.bounds_maximum[i]) {
                return Self::default();
            }
            let Some(end) = start.checked_add(model.index_count).filter(|&end| end <= count) else { return Self::default() };
            start = end;
            let bounds = Bounds { minimum: model.bounds_minimum.map(|x| x - step), maximum: model.bounds_maximum.map(|x| x + step) };
            blocks.push(Block { end: start as u32, bounds });
        }
        if start == count { Self(blocks) } else { Self::default() }
    }

    /// Pack neighbouring volumes together within each quarter on the loader
    /// thread. Leave indices that a model may replace at their original
    /// offsets. Commit the permutation only when the whole tile checked out.
    pub(super) fn buildings(arena: &mut [u8], meta: &BuildingTileMeta) -> Self {
        let [vertices, indices, _] = meta.spans;
        if !meta.model_ranges.is_empty() || indices.element_count <= BLOCK_INDICES {
            return Self::default();
        }
        let Some(width @ (2 | 4)) = indices.index_width.map(usize::from) else { return Self::default() };
        let vertices = &arena[vertices.byte_offset..][..vertices.byte_count];
        let data = indices.byte_offset..indices.byte_offset + indices.byte_count;
        let whole = [0, indices.element_count as u32];
        let starts = match meta.quarter_index_starts.as_slice() {
            [] => &whole[..],
            starts if starts.len() == QUARTER_COUNT + 1 => starts,
            _ => return Self::default(),
        };
        if indices.element_count * width != indices.byte_count || starts.first() != Some(&0) || starts.last() != Some(&whole[1]) {
            return Self::default();
        }
        let Some((blocks, sorted)) = Self::pack(vertices, &arena[data.clone()], width, starts, meta.building_anchors.len()) else { return Self::default() };
        arena[data].copy_from_slice(&sorted);
        blocks
    }

    fn pack(vertices: &[u8], indices: &[u8], width: usize, starts: &[u32], count: usize) -> Option<(Self, Vec<u8>)> {
        const STRIDE: usize = EXTRUDED_VERTEX_STRIDE as usize;
        let vertices = vertices.as_chunks::<STRIDE>().0;
        let ordinal = |v: &[u8; STRIDE]| usize::from(u16::from_le_bytes([v[10], v[11]]));
        let mut bounds = vec![PackedBounds::EMPTY; count];
        for vertex in vertices {
            bounds.get_mut(ordinal(vertex))?.include(PackedBounds::vertex(vertex));
        }
        let volume = |face: &[u8]| vertices.get(vertex_index(face.get(..width)?)?).map(ordinal);
        let mut sorted = Vec::with_capacity(indices.len());
        let mut blocks = Vec::new();
        let mut last = vec![0; GRID * GRID];
        let mut runs: Vec<(u16, usize, Range<usize>)> = Vec::new();
        for quarter in starts.windows(2) {
            let start = quarter[0] as usize * width;
            let end = quarter[1] as usize * width;
            let source = indices.get(start..end)?;
            if !source.len().is_multiple_of(3 * width) {
                return None;
            }
            last.fill(0);
            // Each triangle belongs to one volume. This includes the
            // parser's degenerate padding triangles at quarter boundaries.
            for (i, face) in source.chunks_exact(3 * width).enumerate() {
                let id = volume(face)?;
                if let Some((_, previous, range)) = runs.last_mut() && *previous == id {
                    range.end += 3 * width;
                } else {
                    let at = i * 3 * width;
                    runs.push((bounds[id].sort_key(&mut last), id, at..at + 3 * width));
                }
            }
            runs.sort_by_key(|run| run.0);
            let mut block = PackedBounds::EMPTY;
            let mut from = start;
            for (_, id, range) in runs.drain(..) {
                sorted.extend_from_slice(&source[range]);
                block.include(bounds[id]);
                if sorted.len() - from >= BLOCK_INDICES * width || sorted.len() == end {
                    blocks.push(Block { end: (sorted.len() / width) as u32, bounds: block.bounds() });
                    from = sorted.len();
                    block = PackedBounds::EMPTY;
                }
            }
        }
        Some((Self(blocks), sorted))
    }

    /// The part of each visible block inside the requested index range.
    /// The camera is in the mesh's space. Leave a quarter tile unit for
    /// rounding in the shader's single-precision transforms at screen edges.
    pub(crate) fn draw(&self, range: Range<u32>, camera: &Volume, draw: impl FnMut(Range<u32>)) {
        self.draw_in(range, std::slice::from_ref(camera), draw);
    }

    /// A model can span several parts of a shadow update. Submit it once.
    pub(crate) fn draw_in(&self, range: Range<u32>, volumes: &[Volume], mut draw: impl FnMut(Range<u32>)) {
        let mut start = range.start;
        let mut run = start;
        let first = self.0.partition_point(|block| block.end <= start);
        for block in &self.0[first..] {
            let end = block.end.min(range.end);
            let low = block.bounds.minimum.map(|x| f64::from(x) - 0.25);
            let high = block.bounds.maximum.map(|x| f64::from(x) + 0.25);
            if !volumes.iter().any(|volume| volume.holds_box(low, high)) {
                if run < start {
                    draw(run..start);
                }
                run = end;
            }
            start = end;
            if start == range.end {
                break;
            }
        }
        if run < range.end {
            draw(run..range.end);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use map_geo::matrix;

    fn draws(mesh: &MeshVisibility, indices: Range<u32>) -> Vec<Range<u32>> {
        let mut runs = Vec::new();
        mesh.draw(indices, &Volume::new(&matrix::IDENTITY), |range| runs.push(range));
        runs
    }

    fn model(start: usize, x: f32) -> Model {
        Model {
            id: start.to_string(), latitude: 0.0, longitude: 0.0, altitude_meters: 0.0, replaced_buildings: Vec::new(),
            first_index: start, index_count: 6, bounds_minimum: [x, 0.0, 0.0], bounds_maximum: [x + 1.0, 1.0, 2.0],
        }
    }

    const TILE: Bounds = Bounds { minimum: [-10.0; 3], maximum: [4096.0; 3] };

    #[test]
    fn consecutive_models_draw_together_and_only_in_the_requested_range() {
        let models = [model(0, -5.0), model(6, 0.0), model(12, -1.0), model(18, 5.0), model(24, 1.3)];
        let mesh = MeshVisibility::models(&models, 30, TILE);
        // The last box touches the margin once the position quantization is accounted for.
        assert_eq!(draws(&mesh, 0..30), [6..18, 24..30]);
        assert_eq!(draws(&mesh, 9..27), [9..18, 24..27]);
        assert_eq!(draws(&mesh, 6..15), vec![6..15]);
        assert!(draws(&mesh, 18..24).is_empty());
        assert!(draws(&mesh, 0..0).is_empty());
    }

    #[test]
    fn models_meeting_several_shadow_regions_draw_only_once() {
        let models = [model(0, -0.5), model(6, 5.0), model(12, 0.8)];
        let mesh = MeshVisibility::models(&models, 18, TILE);
        let regions = [[-1.0, -1.0, 0.0, 1.0], [0.0, -1.0, 1.0, 1.0]].map(|area| Volume::window(&matrix::IDENTITY, area));
        let mut runs = Vec::new();
        mesh.draw_in(0..18, &regions, |indices| runs.push(indices));
        assert_eq!(runs, [0..6, 12..18]);
    }

    #[test]
    fn an_incomplete_or_overlapping_model_table_keeps_the_original_draw() {
        for second in [3, 9, 12] {
            let mesh = MeshVisibility::models(&[model(0, 5.0), model(second, 5.0)], 18, TILE);
            assert_eq!(draws(&mesh, 0..18), vec![0..18]);
        }
        let mut invalid = model(0, 5.0);
        invalid.bounds_maximum[1] = -1.0;
        let mesh = MeshVisibility::models(&[invalid], 6, TILE);
        assert_eq!(draws(&mesh, 0..6), vec![0..6]);
        let mesh = MeshVisibility::models(&[model(0, 5.0)], 12, TILE);
        assert_eq!(draws(&mesh, 3..12), vec![3..12]);
    }

    fn vertex(x: i16, id: u16) -> [u8; 12] {
        let mut bytes = [0; 12];
        bytes[..2].copy_from_slice(&x.to_le_bytes());
        bytes[10..].copy_from_slice(&id.to_le_bytes());
        bytes
    }

    #[test]
    fn both_index_widths_keep_quarters_separate_and_bound_the_signed_quarter_units() {
        let vertices = [vertex(-8, 0), vertex(-4, 1), vertex(40, 1)].concat();
        assert_eq!(MeshVisibility::building_bounds(&vertices), Bounds { minimum: [-2.0, 0.0, 0.0], maximum: [10.0, 0.0, 0.0] });
        let edge = BLOCK_INDICES as u32;
        for width in [2, 4] {
            let indices: Vec<u8> = std::iter::repeat_n(0u32, BLOCK_INDICES).chain([2, 1, 2]).flat_map(|i| i.to_le_bytes().into_iter().take(width)).collect();
            let (mesh, sorted) = MeshVisibility::pack(&vertices, &indices, width, &[0, edge, edge, edge, edge + 3], 2).unwrap();
            assert_eq!(sorted, indices);
            assert_eq!(draws(&mesh, 0..edge + 3), vec![edge..edge + 3]);
            assert_eq!(mesh.0[1].bounds.minimum, [-1.0, 0.0, 0.0]);
            assert_eq!(mesh.0[1].bounds.maximum, [10.0, 0.0, 0.0]);
            assert!(draws(&mesh, 3..edge).is_empty());
            assert!(MeshVisibility::pack(&vertices, &indices, width, &[0, edge + 1], 2).is_none());
            assert!(MeshVisibility::pack(&vertices[..12], &indices, width, &[0, edge + 3], 2).is_none());
        }
    }

    #[test]
    fn a_models_index_offsets_survive_even_when_the_model_has_not_landed() {
        use tile_parse::buildings::packing::{ExtrudedLayer, write_building_arena};
        let layer = ExtrudedLayer {
            vertices: [vertex(8000, 0), vertex(0, 1)].concat(),
            vertex_count: 2,
            indices: std::iter::repeat_n(0, BLOCK_INDICES).chain([1, 1, 1]).collect(),
            building_anchors: vec![[2000.0, 0.0], [0.0, 0.0]],
            ..Default::default()
        };
        let (mut arena, mut meta) = write_building_arena(layer, false);
        let original = arena.clone();
        meta.model_ranges.insert("tower".to_owned(), vec![(0, BLOCK_INDICES as u32)]);
        let edge = BLOCK_INDICES as u32;
        meta.model_ranges.insert("house".to_owned(), vec![(edge, edge + 3)]);
        let boxes = MeshVisibility::replacement_bounds(&arena, &meta).unwrap();
        // The key order, independent of the order of the original runs.
        assert_eq!(boxes[0], Bounds { minimum: [0.0; 3], maximum: [0.0; 3] });
        assert_eq!(boxes[1], Bounds { minimum: [2000.0, 0.0, 0.0], maximum: [2000.0, 0.0, 0.0] });
        meta.model_ranges.insert("bad".to_owned(), vec![(edge, edge + 4)]);
        assert!(MeshVisibility::replacement_bounds(&arena, &meta).is_none());
        meta.model_ranges.remove("bad");
        let mesh = MeshVisibility::buildings(&mut arena, &meta);
        assert!(mesh.0.is_empty());
        assert_eq!(arena, original);

        meta.model_ranges.clear();
        let mesh = MeshVisibility::buildings(&mut arena, &meta);
        assert!(!mesh.0.is_empty());
        assert_ne!(arena, original);
    }

    #[test]
    fn a_volume_moves_past_only_disjoint_volumes_and_never_out_of_its_quarter() {
        // Volume 1 would sort before 0, but touches it. Volume 2 lies
        // further left and can move before both. Volume 3 is in another quarter.
        let vertices = [vertex(8100, 0), vertex(9200, 0), vertex(3000, 1), vertex(8100, 1), vertex(2000, 2), vertex(1000, 3)].concat();
        let bytes = |indices: [u16; 12]| indices.into_iter().flat_map(u16::to_le_bytes).collect::<Vec<_>>();
        let indices = bytes([0, 1, 0, 2, 3, 2, 4, 4, 4, 5, 5, 5]);
        let (_, sorted) = MeshVisibility::pack(&vertices, &indices, 2, &[0, 9, 12], 4).unwrap();
        assert_eq!(sorted, bytes([4, 4, 4, 0, 1, 0, 2, 3, 2, 5, 5, 5]));
    }
}
