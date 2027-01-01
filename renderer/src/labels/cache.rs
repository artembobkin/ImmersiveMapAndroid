// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The frame's label sources and the base labels of their tiles as one
//! packed working set (the web's `base/base-label-source-entry.ts` and
//! `base/base-label-cache.ts`, the Swift `BaseLabelSourceEntry` and
//! `BaseLabelCache`): the tiles in winner order, each tile's labels one run
//! in its own order, the runs end to end. A run is the head of the tile's
//! labels the camera's zoom needs (`zoom_head`), its length the source's. A label's index in the set is its
//! tile's start plus its index in the tile, the number the tile's vertices
//! carry plus the start the draw adds.
//!
//! The same feature reaches the set from several tiles (an exact tile and
//! the coarser one standing in beside it). The set keeps one copy per world
//! wrap, the one of the tile earliest in winner order, and marks the others
//! as its copies, which take no part in the frame.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use map_frame::planner::{Placement, Slot, T};

use super::rank::{BaseLabelRanks, merge_rank_runs};
use super::tile_labels::TileLabels;
use super::working_set::{LabelBlockMove, LabelWorkingSetChange};

/// A tile whose labels the frame shows, once per world copy: the resident
/// tile, the world copy it is placed in, and whether some placement draws it
/// in its own slot.
#[derive(Debug, Clone)]
pub struct LabelSource {
    /// The resident's own tile in the placement's world copy.
    pub owner: Slot,
    pub labels: Arc<TileLabels>,
    pub in_own_slot: bool,
    /// How many of the tile's labels the working set takes, from the first (`zoom_head`).
    pub label_count: usize,
}

/// A slot as a map key: the tile and the world copy.
fn slot_key(slot: Slot) -> (i32, i32, i32, i32) {
    (slot.tile.z, slot.tile.x, slot.tile.y, slot.wrap)
}

/// Winner order: own slot first, then the finer tile, then x, y and the world copy.
fn winner_order(a: &LabelSource, b: &LabelSource) -> std::cmp::Ordering {
    (!a.in_own_slot)
        .cmp(&!b.in_own_slot)
        .then(b.owner.tile.z.cmp(&a.owner.tile.z))
        .then(a.owner.tile.x.cmp(&b.owner.tile.x))
        .then(a.owner.tile.y.cmp(&b.owner.tile.y))
        .then(a.owner.wrap.cmp(&b.owner.wrap))
}

/// The frame's label sources from its placements: one per resident tile and
/// world copy, the one in its own slot preferred, in winner order. Only the
/// placements whose rules draw labels offer theirs, every label of the
/// tile; `labels` finds a resident tile's labels.
pub fn label_sources(placements: &[Placement], labels: impl Fn(T) -> Option<Arc<TileLabels>>) -> Vec<LabelSource> {
    let mut best: HashMap<(i32, i32, i32, i32), LabelSource> = HashMap::new();
    for placement in placements.iter().filter(|placement| placement.rules.labels) {
        let Some(tile_labels) = labels(placement.source) else { continue };
        let label_count = tile_labels.text.count;
        let source = LabelSource { owner: Slot { tile: placement.source, wrap: placement.place_in.wrap }, labels: tile_labels, in_own_slot: placement.source == placement.place_in.tile, label_count };
        let key = slot_key(source.owner);
        match best.get(&key) {
            Some(existing) if winner_order(&source, existing) != std::cmp::Ordering::Less => {}
            _ => {
                best.insert(key, source);
            }
        }
    }
    let mut sources: Vec<LabelSource> = best.into_values().collect();
    sources.sort_by(winner_order);
    sources
}

/// Whether two source lists are the same tiles in the same order, each the
/// same resident with the same slot ownership and as many labels taken: the
/// topology the working set is packed for.
pub fn same_sources(a: &[LabelSource], b: &[LabelSource]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.labels.id == y.labels.id && x.in_own_slot == y.in_own_slot && x.owner == y.owner && x.label_count == y.label_count)
}

/// The record the label shaders read per label, written every frame
/// (`LabelFrameRecord` in label-text.wgsl): the anchor on screen in device
/// pixels (origin bottom left), whether it is drawable, the shrink for its
/// distance, the fade, the collision box in points. Eight floats.
pub mod record {
    pub const FLOATS: usize = 8;
    pub const SCREEN_X: usize = 0;
    pub const SCREEN_Y: usize = 1;
    pub const VISIBLE: usize = 2;
    pub const PERSPECTIVE_SCALE: usize = 3;
    pub const FADE_ALPHA: usize = 4;
    pub const SIZE_X: usize = 5;
    pub const SIZE_Y: usize = 6;
}

/// One tile's run of the set.
#[derive(Debug, Clone)]
pub struct BaseLabelTileRecord {
    pub owner: Slot,
    pub labels: Arc<TileLabels>,
    pub start: usize,
    pub count: usize,
}

/// The base labels of the frame's tiles as one packed working set, its
/// per-label columns rebuilt when the tile set changes and read otherwise.
#[derive(Debug, Default)]
pub struct BaseLabelCache {
    pub records: Vec<BaseLabelTileRecord>,
    pub label_count: usize,
    /// Each label's tile.
    pub tiles: Vec<T>,
    /// Each label's tile record.
    pub tile_slots: Vec<u32>,
    pub uv: Vec<[f32; 2]>,
    /// The height in metres of the roof each label stands on, 0 for a label on the ground.
    pub roof_metres: Vec<f32>,
    /// The collision box's half size in layout points.
    pub half_sizes: Vec<[f32; 2]>,
    pub ranks: BaseLabelRanks,
    /// The set in rank order. Ties keep the earlier tile first.
    pub rank_order: Vec<i32>,
    pub min_camera_zoom: Vec<f32>,
    pub max_camera_zoom: Vec<f32>,
    pub is_local: Vec<bool>,
    pub is_copy: Vec<bool>,
    /// For each label the index of the copy of its feature the set keeps, `None` for a label the set keeps itself.
    pub copy_of: Vec<Option<usize>>,
    /// The labels that are copies, in index order.
    pub copy_indices: Vec<usize>,
    /// The per-frame records the shaders read ([`record`]).
    pub frame_records: Vec<f32>,
}

impl BaseLabelCache {
    /// Each tile's labels as a run of the set, start and end pairs.
    pub fn tile_runs(&self) -> Vec<usize> {
        self.records.iter().flat_map(|record| [record.start, record.start + record.count]).collect()
    }

    /// The labels of a tile of the set, `None` for a tile not in it.
    pub fn run(&self, owner: Slot) -> Option<Range<usize>> {
        self.records.iter().find(|record| record.owner == owner).map(|record| record.start..record.start + record.count)
    }

    /// The labels of a source's tile, `None` when the set holds no such tile or another resident of it.
    pub fn source_run(&self, source: &LabelSource) -> Option<Range<usize>> {
        self.records.iter().find(|record| record.owner == source.owner && record.labels.id == source.labels.id).map(|record| record.start..record.start + record.count)
    }

    pub fn keys(&self) -> &[u64] {
        &self.ranks.key
    }

    /// Lays the tiles of `sources` out end to end and rewrites every
    /// per-label column. A tile that stays with the same resident is a run
    /// that survived; one whose resident was replaced counts as new, so its
    /// labels fade in like a fresh tile's. A tile that stays with more labels
    /// than it had brings the rest as arrived, and one with fewer leaves the
    /// rest as departed.
    pub fn repack(&mut self, sources: &[LabelSource]) -> LabelWorkingSetChange {
        let previous = std::mem::take(&mut self.records);
        let previous_index: HashMap<(i32, i32, i32, i32), usize> = previous.iter().enumerate().map(|(index, record)| (slot_key(record.owner), index)).collect();
        let mut survived = vec![false; previous.len()];
        let (mut moves, mut arrived_runs, mut departed_runs) = (Vec::new(), Vec::new(), Vec::new());
        let mut start = 0;
        for source in sources {
            let count = source.label_count.min(source.labels.text.count);
            match previous_index.get(&slot_key(source.owner)).filter(|&&index| previous[index].labels.id == source.labels.id) {
                Some(&index) => {
                    survived[index] = true;
                    let (old_start, old_count) = (previous[index].start, previous[index].count);
                    let kept = count.min(old_count);
                    if kept > 0 {
                        moves.push(LabelBlockMove { old_start, new_start: start, count: kept });
                    }
                    if count > kept {
                        arrived_runs.push((start + kept, start + count));
                    }
                    if old_count > kept {
                        departed_runs.push((old_start + kept, old_start + old_count));
                    }
                }
                None if count > 0 => arrived_runs.push((start, start + count)),
                None => {}
            }
            self.records.push(BaseLabelTileRecord { owner: source.owner, labels: source.labels.clone(), start, count });
            start += count;
        }
        departed_runs.extend(previous.iter().zip(&survived).filter(|(record, survived)| !**survived && record.count > 0).map(|(record, _)| (record.start, record.start + record.count)));
        let previous_keys = std::mem::take(&mut self.ranks.key);
        self.rewrite_columns(start);
        self.merge_rank_order();
        self.mark_copies();
        LabelWorkingSetChange { count: start, moves, departed_runs, arrived_runs, previous_keys, keys: self.ranks.key.clone() }
    }

    fn rewrite_columns(&mut self, count: usize) {
        self.label_count = count;
        self.tiles = Vec::with_capacity(count);
        self.tile_slots = Vec::with_capacity(count);
        self.uv = Vec::with_capacity(count);
        self.roof_metres = Vec::with_capacity(count);
        self.half_sizes = Vec::with_capacity(count);
        self.ranks = BaseLabelRanks::default();
        self.min_camera_zoom = Vec::with_capacity(count);
        self.max_camera_zoom = Vec::with_capacity(count);
        self.is_local = Vec::with_capacity(count);
        self.frame_records = vec![0.0; count * record::FLOATS];
        for (slot, tile_record) in self.records.iter().enumerate() {
            let (labels, count) = (&tile_record.labels.text, tile_record.count);
            self.tiles.extend(std::iter::repeat_n(tile_record.owner.tile, count));
            self.tile_slots.extend(std::iter::repeat_n(slot as u32, count));
            self.uv.extend_from_slice(&labels.uv[..count]);
            self.roof_metres.extend_from_slice(&labels.roof_metres[..count]);
            self.half_sizes.extend(labels.size_points[..count].iter().map(|size| [size[0] * 0.5, size[1] * 0.5]));
            self.ranks.priority.extend_from_slice(&labels.ranks.priority[..count]);
            self.ranks.sort_priority.extend_from_slice(&labels.ranks.sort_priority[..count]);
            self.ranks.key.extend_from_slice(&labels.ranks.key[..count]);
            self.min_camera_zoom.extend_from_slice(&labels.min_camera_zoom[..count]);
            self.max_camera_zoom.extend_from_slice(&labels.max_camera_zoom[..count]);
            self.is_local.extend_from_slice(&labels.is_local[..count]);
            for (offset, size) in labels.size_points[..count].iter().enumerate() {
                let r = (tile_record.start + offset) * record::FLOATS;
                self.frame_records[r + record::PERSPECTIVE_SCALE] = 1.0;
                self.frame_records[r + record::SIZE_X] = size[0];
                self.frame_records[r + record::SIZE_Y] = size[1];
            }
        }
    }

    /// The tiles' rank orders laid end to end in the set's indices, the labels
    /// the set does not take left out, then merged into one.
    fn merge_rank_order(&mut self) {
        self.rank_order = self.records.iter().flat_map(|record| record.labels.text.rank_order.iter().filter(|&&offset| (offset as usize) < record.count).map(move |&offset| (record.start as i32) + offset)).collect();
        let runs = self.tile_runs();
        merge_rank_runs(&mut self.rank_order, &runs, &self.ranks);
    }

    /// Keeps the first copy of each feature in the set's order, per world
    /// wrap, and points the later copies at it. A label without a key is
    /// nobody's copy.
    fn mark_copies(&mut self) {
        let count = self.label_count;
        self.copy_of = vec![None; count];
        self.is_copy = vec![false; count];
        self.copy_indices.clear();
        let mut kept: HashMap<(i32, u64), usize> = HashMap::new();
        for tile_record in &self.records {
            for index in tile_record.start..tile_record.start + tile_record.count {
                let key = self.ranks.key[index];
                if key == 0 {
                    continue;
                }
                match kept.get(&(tile_record.owner.wrap, key)) {
                    Some(&kept_index) => {
                        self.copy_of[index] = Some(kept_index);
                        self.is_copy[index] = true;
                        self.copy_indices.push(index);
                    }
                    None => {
                        kept.insert((tile_record.owner.wrap, key), index);
                    }
                }
            }
        }
    }

    /// Each label's fade alpha times `multiplier` into the frame records, for the labels of `spans`.
    pub fn update_fade_alphas(&mut self, alphas: &[f32], multiplier: f32, spans: &[usize]) {
        for pair in spans.as_chunks::<2>().0 {
            for index in pair[0]..pair[1].min(self.label_count) {
                self.frame_records[index * record::FLOATS + record::FADE_ALPHA] = alphas.get(index).map_or(0.0, |alpha| alpha * multiplier);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use ash::vk;
    use tile_parse::prepared_labels::{TextLabelPlacementInput, TileLabelsMeta};

    use super::super::rank::sorted_rank_order;
    use super::super::tile_labels::LabelRuns;
    use super::*;
    use crate::vulkan::{Buffer, Device};

    /// One tile of four labels, keys 1 to 4, `None` on a machine with no GPU.
    fn source() -> Option<LabelSource> {
        let device = match Device::new(true, None) {
            Ok(device) => device,
            Err(why) => {
                eprintln!("no GPU, the label set's test is skipped: {why}");
                return None;
            }
        };
        let mut meta = TileLabelsMeta::default();
        meta.text.placement_inputs = [(15.0, 3), (15.0, 1), (16.0, 0), (17.0, 2)]
            .iter()
            .enumerate()
            .map(|(index, &(min_camera_zoom, collision_priority))| TextLabelPlacementInput {
                uv: [0.5, 0.5],
                roof_metres: 0.0,
                key: index as u64 + 1,
                sort_key: index as i32,
                collision_priority,
                label_size_points: [10.0, 6.0],
                min_camera_zoom,
                max_camera_zoom: f32::INFINITY,
                is_local: false,
            })
            .collect();
        let buffer = Buffer::with_contents(&device, "tile arena", vk::BufferUsageFlags::VERTEX_BUFFER, &[]).expect("a buffer");
        let owner = Slot { tile: T { z: 15, x: 8, y: 8 }, wrap: 0 };
        Some(LabelSource { owner, labels: TileLabels::new(buffer, &[], meta, LabelRuns::default()), in_own_slot: true, label_count: 4 })
    }

    /// The labels the tile keeps carry their fades, the rest arrive and leave as another tile's would.
    #[test]
    fn a_change_of_the_head_carries_the_labels_that_stay() {
        let Some(source) = source() else { return };
        let cut = |label_count: usize| [LabelSource { label_count, ..source.clone() }];
        let mut cache = BaseLabelCache::default();
        cache.repack(&cut(2));
        assert_eq!(cache.keys(), [1, 2]);
        assert_eq!(cache.rank_order, [1, 0], "the labels left out are in no order");
        assert_eq!(cache.rank_order, sorted_rank_order(&cache.ranks));
        assert_eq!((cache.run(source.owner), cache.source_run(&source)), (Some(0..2), Some(0..2)));

        let grown = cache.repack(&cut(4));
        assert_eq!(grown.moves, [LabelBlockMove { old_start: 0, new_start: 0, count: 2 }]);
        assert_eq!((grown.arrived_runs, grown.departed_runs), (vec![(2, 4)], vec![]));
        assert_eq!(cache.keys(), [1, 2, 3, 4]);

        let shrunk = cache.repack(&cut(1));
        assert_eq!(shrunk.moves, [LabelBlockMove { old_start: 0, new_start: 0, count: 1 }]);
        assert_eq!((shrunk.arrived_runs, shrunk.departed_runs), (vec![], vec![(1, 4)]));

        assert!(same_sources(&cut(1), &cut(1)) && !same_sources(&cut(1), &cut(2)), "a change of the head is a change of the set");
    }
}
