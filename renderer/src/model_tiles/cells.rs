// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The runs of a model tile's indices a frame draws (the Swift
//! `ModelTileCells`). A tile's models are one mesh and one draw. They lie in
//! its indices in the order of the cells of a grid over the tile
//! (`CompactTile::cells`), along a Z-order curve, so a tile at the view's
//! edge draws only the cells the camera may see (`visible`), and a tile
//! standing in for finer ones the cells of the quarters still its own
//! (`of_quarters`), one draw for every run of consecutive cells. No model is
//! culled or drawn by itself.

use std::ops::Range;

use model_tile::TileCell;

use crate::tiles::buildings::{QUARTER_COUNT, QUARTERS_ALL};

/// A run of a tile's indices, one draw.
pub type Run = Range<u32>;

/// Adds `run` to the runs, joined to the last when it follows it. Nothing for an empty one.
pub fn append(runs: &mut Vec<Run>, run: Run) {
    if run.is_empty() {
        return;
    }
    match runs.last_mut() {
        Some(last) if last.end == run.start => last.end = run.end,
        _ => runs.push(run),
    }
}

fn run_of(cell: &TileCell) -> Run {
    cell.first_index as u32..(cell.first_index + cell.index_count) as u32
}

/// The runs of the `cells` that `is_visible` keeps, or `None` when every
/// cell with a model is kept: the tile then draws whole.
pub fn visible(cells: &[TileCell], is_visible: impl Fn(&TileCell) -> bool) -> Option<Vec<Run>> {
    let mut runs = Vec::new();
    let mut is_whole = true;
    for cell in cells.iter().filter(|cell| cell.index_count > 0) {
        if is_visible(cell) {
            append(&mut runs, run_of(cell));
        } else {
            is_whole = false;
        }
    }
    (!is_whole).then_some(runs)
}

/// The runs of the cells over the quarters of the tile in `mask`
/// (`tiles::buildings::QUARTERS_ALL`), or `None` for every quarter: the tile
/// then draws whole. A quarter is a run of the cells, since they lie along a
/// Z-order curve, and it holds the models of the finer tile over its ground
/// and no others, since a model lies in the cell of its origin. So a tile
/// standing in for finer ones leaves out the quarters of those that are in,
/// models and buildings alike.
pub fn of_quarters(cells: &[TileCell], mask: u8) -> Option<Vec<Run>> {
    let per_quarter = cells.len() / QUARTER_COUNT;
    if mask & QUARTERS_ALL == QUARTERS_ALL || per_quarter == 0 {
        return None;
    }
    let mut runs = Vec::new();
    for (on_curve, quarter_cells) in cells.chunks_exact(per_quarter).enumerate() {
        // The curve counts the rows from the south, and a quarter's bit from the north.
        let quarter = (on_curve & 1) | ((1 - (on_curve >> 1)) << 1);
        if mask & (1 << quarter) != 0 {
            append(&mut runs, run_of(&quarter_cells[0]).start..run_of(&quarter_cells[per_quarter - 1]).end);
        }
    }
    Some(runs)
}

/// What `runs` and `others` both hold, each in the order of the indices with
/// no run over another.
pub fn intersection(runs: &[Run], others: &[Run]) -> Vec<Run> {
    let mut shared = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < runs.len() && j < others.len() {
        let (a, b) = (&runs[i], &others[j]);
        append(&mut shared, a.start.max(b.start)..a.end.min(b.end));
        if a.end < b.end {
            i += 1;
        } else {
            j += 1;
        }
    }
    shared
}

#[cfg(test)]
mod tests {
    use model_tile::CompactTile;

    use super::*;

    /// The cells of a grid of `side` a side, each with the triangles `count` gives it by its place on the curve.
    fn cells(side: usize, count: impl Fn(usize) -> usize) -> Vec<TileCell> {
        let mut first_index = 0;
        (0..side * side)
            .map(|place| {
                let index_count = count(place) * 3;
                let cell = TileCell { first_index, index_count, bounds_minimum: [place as f32, 0.0, 0.0], bounds_maximum: [place as f32 + 1.0, 1.0, 1.0] };
                first_index += index_count;
                cell
            })
            .collect()
    }

    fn runs(ranges: &[(u32, u32)]) -> Vec<Run> {
        ranges.iter().map(|&(start, end)| start..end).collect()
    }

    #[test]
    fn a_tile_in_view_whole_draws_in_one_call() {
        // An empty cell is no reason to cut the tile.
        let cells = cells(2, |place| usize::from(place != 2));
        assert_eq!(visible(&cells, |cell| cell.index_count > 0), None);
        assert_eq!(visible(&cells, |_| false), Some(Vec::new()));
    }

    #[test]
    fn the_cells_in_view_one_after_another_are_one_run() {
        let cells = cells(4, |_| 1);
        let seen = |places: &[usize]| visible(&cells, |cell| places.contains(&(cell.bounds_minimum[0] as usize)));
        assert_eq!(seen(&[0, 1, 2]), Some(runs(&[(0, 9)])));
        assert_eq!(seen(&[1, 2, 7, 15]), Some(runs(&[(3, 9), (21, 24), (45, 48)])));
    }

    #[test]
    fn cells_with_nothing_between_them_are_one_run() {
        let cells = cells(2, |place| usize::from(place != 1));
        assert_eq!(visible(&cells, |cell| cell.bounds_minimum[0] < 3.0), Some(runs(&[(0, 6)])));
    }

    /// A quarter's bit is the tile's child of that place, and its run the cells of the models over that child's ground.
    #[test]
    fn a_quarter_is_the_run_of_the_cells_over_its_ground() {
        for side in [2, 4, 8] {
            let cells = cells(side, |_| 1);
            for quarter in 0..QUARTER_COUNT {
                let (east, south) = (quarter & 1, quarter >> 1);
                let half = side / 2;
                // The rows of the curve go from the south to the north.
                let rows = if south == 1 { 0..half } else { half..side };
                let mut places: Vec<usize> = rows.flat_map(|row| (east * half..(east + 1) * half).map(move |column| CompactTile::cell_order(column as u32, row as u32))).collect();
                places.sort_unstable();
                let mut expected = Vec::new();
                for place in places {
                    append(&mut expected, run_of(&cells[place]));
                }
                assert_eq!(expected.len(), 1);
                assert_eq!(of_quarters(&cells, 1 << quarter), Some(expected), "quarter {quarter} of {side} cells a side");
            }
        }
    }

    #[test]
    fn the_quarters_next_to_each_other_on_the_curve_are_one_run() {
        let cells = cells(2, |_| 1);
        assert_eq!(of_quarters(&cells, QUARTERS_ALL), None);
        assert_eq!(of_quarters(&cells, 0), Some(Vec::new()));
        assert_eq!(of_quarters(&cells, 0b1100), Some(runs(&[(0, 6)])), "the southern two");
        assert_eq!(of_quarters(&cells, 0b0011), Some(runs(&[(6, 12)])), "the northern two");
        assert_eq!(of_quarters(&cells, 0b0101), Some(runs(&[(0, 3), (6, 9)])), "the western two");
    }

    #[test]
    fn the_intersection_holds_what_both_do() {
        let held = runs(&[(0, 30), (60, 90)]);
        assert_eq!(intersection(&held, &runs(&[(0, 90)])), held);
        assert_eq!(intersection(&held, &runs(&[(15, 75)])), runs(&[(15, 30), (60, 75)]));
        assert_eq!(intersection(&held, &runs(&[(3, 6), (9, 12), (87, 120)])), runs(&[(3, 6), (9, 12), (87, 90)]));
        assert!(intersection(&held, &runs(&[(30, 60)])).is_empty());
        assert!(intersection(&held, &[]).is_empty());
    }
}
