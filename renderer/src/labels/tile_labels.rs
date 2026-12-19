// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! A tile's labels as the frame reads them, made once when the tile lands
//! (the web's `base/tile-text-labels.ts` and `tile/store/tile-gpu.ts`'s
//! `readLabelSpans`): the placement records of its metadata as columns the
//! working set copies runs of, its labels in collision rank order, and where
//! each run of label vertices lies in its arena.
//!
//! The labels keep the parser's order: by the zoom they show from, then the
//! collision priority, then the sort key, so the labels a camera zoom shows
//! are a head of the tile's run (`LabelActiveSpans`).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use tile_parse::prepared_labels::{RoadLabelStyleRun, TextLabelSetMeta, TileLabelsMeta};
use tile_parse::unification::{ArenaSpan, TextRunCounts};

use super::rank::{BaseLabelRanks, clamp_i32, sorted_rank_order};
use crate::vulkan::Buffer;

/// One label vertex in the arena: 32 bytes (`LabelVertex`).
pub const LABEL_VERTEX_BYTES: u64 = 32;

/// A tile's screen labels as columns, index-aligned with its placement records.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TileTextLabels {
    pub count: usize,
    /// The anchor as a share of the tile, (0, 0) north-west.
    pub uv: Vec<[f32; 2]>,
    /// The element whose building the label stands on, 0 for a label on the ground.
    pub building_feature_id: Vec<u64>,
    /// The collision box in layout points.
    pub size_points: Vec<[f32; 2]>,
    pub ranks: BaseLabelRanks,
    /// The label's identity across tiles and zooms, 0 for none.
    pub keys: Vec<u64>,
    pub min_camera_zoom: Vec<f32>,
    /// Infinity for never.
    pub max_camera_zoom: Vec<f32>,
    pub is_local: Vec<bool>,
    /// The labels' indices in collision rank order.
    pub rank_order: Vec<i32>,
}

impl TileTextLabels {
    pub fn new(meta: &TextLabelSetMeta) -> TileTextLabels {
        let inputs = &meta.placement_inputs;
        let ranks = BaseLabelRanks {
            priority: inputs.iter().map(|input| clamp_i32(i64::from(input.collision_priority))).collect(),
            sort_priority: inputs.iter().map(|input| clamp_i32(i64::from(input.sort_key))).collect(),
            key: inputs.iter().map(|input| input.key).collect(),
        };
        TileTextLabels {
            count: inputs.len(),
            uv: inputs.iter().map(|input| input.uv).collect(),
            building_feature_id: inputs.iter().map(|input| input.building_feature_id).collect(),
            size_points: inputs.iter().map(|input| input.label_size_points).collect(),
            keys: inputs.iter().map(|input| input.key).collect(),
            min_camera_zoom: inputs.iter().map(|input| input.min_camera_zoom).collect(),
            max_camera_zoom: inputs.iter().map(|input| input.max_camera_zoom).collect(),
            is_local: inputs.iter().map(|input| input.is_local).collect(),
            rank_order: sorted_rank_order(&ranks),
            ranks,
        }
    }
}

/// A run of label vertices in the arena.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LabelVertexSpan {
    pub byte_offset: u64,
    pub vertex_count: u32,
}

/// Where a tile's label vertices lie in its arena, run by run in the order
/// of their styles in the metadata.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LabelRuns {
    pub glyph_runs: Vec<LabelVertexSpan>,
    pub poi_icon_runs: Vec<LabelVertexSpan>,
    pub route_shield_runs: Vec<LabelVertexSpan>,
    /// The names along the lines, the streets' and the rivers', which follow each other in one slot.
    pub road_runs: Vec<LabelVertexSpan>,
    pub surface_glyphs: LabelVertexSpan,
}

impl LabelRuns {
    /// The label slots of an arena, which follow its `first_slot` spans of
    /// geometry and trees, checked against what the metadata says
    /// of them: whole vertices in every slot and one run per run style, the
    /// road names' runs filling their slot.
    pub fn read(spans: &[ArenaSpan], first_slot: usize, counts: &TextRunCounts, labels: &TileLabelsMeta) -> Result<LabelRuns, String> {
        let run_count = counts.glyph_run_count + counts.poi_icon_run_count + counts.route_shield_run_count;
        let slots = spans.get(first_slot..first_slot + run_count + 2).ok_or("the arena has no label slots")?;
        let view = |span: &ArenaSpan| -> Result<LabelVertexSpan, String> {
            if span.byte_count as u64 != span.element_count as u64 * LABEL_VERTEX_BYTES {
                return Err("a label span is not whole vertices".to_owned());
            }
            Ok(LabelVertexSpan { byte_offset: span.byte_offset as u64, vertex_count: span.element_count as u32 })
        };
        let runs: Vec<LabelVertexSpan> = slots.iter().map(view).collect::<Result<_, _>>()?;
        let text = &labels.text;
        let (glyphs, rest) = runs.split_at(counts.glyph_run_count);
        let (pois, rest) = rest.split_at(counts.poi_icon_run_count);
        let (shields, rest) = rest.split_at(counts.route_shield_run_count);
        if text.glyph_run_styles.len() != glyphs.len() || text.poi_icon_run_styles.len() != pois.len() || text.route_shield_run_styles.len() != shields.len() {
            return Err("the label run styles do not match the arena's runs".to_owned());
        }
        Ok(LabelRuns { glyph_runs: glyphs.to_vec(), poi_icon_runs: pois.to_vec(), route_shield_runs: shields.to_vec(), road_runs: road_runs(rest[0], &labels.road.style_runs)?, surface_glyphs: rest[1] })
    }
}

/// The road glyphs' slot cut into the runs of its looks, in their order.
fn road_runs(slot: LabelVertexSpan, style_runs: &[RoadLabelStyleRun]) -> Result<Vec<LabelVertexSpan>, String> {
    let total = style_runs.iter().try_fold(0usize, |total, run| total.checked_add(run.vertex_count));
    if total != Some(slot.vertex_count as usize) {
        return Err("the road label runs do not fill the arena's road glyphs".to_owned());
    }
    let mut byte_offset = slot.byte_offset;
    Ok(style_runs
        .iter()
        .map(|run| {
            let span = LabelVertexSpan { byte_offset, vertex_count: run.vertex_count as u32 };
            byte_offset += run.vertex_count as u64 * LABEL_VERTEX_BYTES;
            span
        })
        .collect())
}

/// A resident tile's labels: what the label subsystems read of it.
#[derive(Debug)]
pub struct TileLabels {
    /// Unique to this upload of the tile: a tile parsed again is a new resident.
    pub id: u64,
    /// The tile's arena, which the label runs draw from.
    pub buffer: Buffer,
    pub meta: TileLabelsMeta,
    pub text: TileTextLabels,
    pub runs: LabelRuns,
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

impl TileLabels {
    pub fn new(buffer: Buffer, meta: TileLabelsMeta, runs: LabelRuns) -> Arc<TileLabels> {
        let text = TileTextLabels::new(&meta.text);
        Arc::new(TileLabels { id: NEXT_ID.fetch_add(1, Ordering::Relaxed), buffer, meta, text, runs })
    }

    /// The labels a frame counts: screen labels, road names and names painted on the map.
    pub fn count(&self) -> usize {
        self.text.count + self.meta.road.path_labels.len() + self.meta.surface.len()
    }
}

#[cfg(test)]
mod tests {
    use map_style::style::{ColorId, LabelFontWeight, LabelTextStyle};

    use super::*;

    fn run(key: i32, weight: LabelFontWeight, vertex_count: usize) -> RoadLabelStyleRun {
        let style = LabelTextStyle {
            key,
            fill_color: ColorId::TRANSPARENT,
            stroke_color: ColorId::TRANSPARENT,
            halo_em: 0.0,
            size_points: 12.0,
            weight,
            uppercased: false,
            embolden_points: 0.0,
            letter_spacing_em: 0.0,
            opacity: 1.0,
            halo_softness: 0.0,
            is_point_of_interest: false,
        };
        RoadLabelStyleRun { style, vertex_count }
    }

    /// The label slots of an arena after one slot of geometry: no screen labels, `road` vertices of road glyphs, none on the surface.
    fn spans(road: usize) -> [ArenaSpan; 3] {
        [(0, 64, 2), (64, road * 32, road), (64 + road * 32, 0, 0)].map(|(byte_offset, byte_count, element_count)| ArenaSpan { byte_offset, byte_count, element_count, index_width: None })
    }

    fn read(road: usize, style_runs: Vec<RoadLabelStyleRun>) -> Result<LabelRuns, String> {
        let mut labels = TileLabelsMeta::default();
        labels.road.style_runs = style_runs;
        LabelRuns::read(&spans(road), 1, &TextRunCounts::default(), &labels)
    }

    #[test]
    fn the_road_runs_follow_each_other_in_their_slot() {
        let runs = read(18, vec![run(1, LabelFontWeight::Thin, 12), run(2, LabelFontWeight::Bold, 6)]).expect("the runs fill the slot");
        assert_eq!(runs.road_runs, [LabelVertexSpan { byte_offset: 64, vertex_count: 12 }, LabelVertexSpan { byte_offset: 64 + 12 * 32, vertex_count: 6 }]);
        assert_eq!(read(0, Vec::new()).expect("a tile without road names").road_runs, []);
    }

    #[test]
    fn road_runs_that_do_not_fill_their_slot_are_refused() {
        for counts in [vec![], vec![12], vec![12, 12], vec![usize::MAX, 19]] {
            let style_runs = counts.iter().map(|&count| run(1, LabelFontWeight::Thin, count)).collect();
            assert!(read(18, style_runs).is_err(), "{counts:?}");
        }
    }
}
