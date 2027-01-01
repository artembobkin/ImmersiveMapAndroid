// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Which tiles of the flat map can show a label at all (the Swift
//! `LabelTileReach`): a label deeper than the labels' reach
//! (`visibility::distance_scale`) is hidden, so a tile that lies past it
//! whole has nothing to offer, and a tilted camera brings several such tiles
//! into view at once. They are left out of the working set before it is
//! packed.
//!
//! A tile is measured by its nearest possible label: the box of its labels'
//! points, from the lowest ground to the highest roof. A point up on a roof
//! is nearer to a tilted camera than the ground under it, so the ground
//! alone would leave out a tower whose name is in reach.

/// A tile joins the set a little before its nearest point is in reach and
/// leaves it a little after, so a camera resting on the limit does not
/// repack the set every frame.
pub const JOINING_SHARE: f64 = 1.05;
pub const LEAVING_SHARE: f64 = 1.15;

/// The labels' reach of a frame.
#[derive(Debug, Clone, Copy)]
pub struct LabelTileReach<'a> {
    /// The CPU's projection-view, column-major.
    pub projection_view: &'a [f64; 16],
    /// The clip-space w past which a label is hidden.
    pub maximum_depth: f64,
}

impl LabelTileReach<'_> {
    /// The least clip-space w of a tile's labels. `origin` is the tile on
    /// the flat map (x, y, size), `uv_bounds` holds its labels' points in
    /// its uv (lowest u and v, highest u and v, v from the north edge),
    /// `heights` the lowest and the highest they can draw at. The depth is
    /// linear in the position, so each axis gives its nearer end.
    pub fn nearest_depth(&self, origin: [f64; 3], uv_bounds: [f32; 4], heights: [f64; 2]) -> f64 {
        let m = self.projection_view;
        let [x, y, size] = origin;
        let [low_u, low_v, high_u, high_v] = uv_bounds.map(f64::from);
        let axes = [(m[3], [x + low_u * size, x + high_u * size]), (m[7], [y + (1.0 - high_v) * size, y + (1.0 - low_v) * size]), (m[11], heights)];
        axes.iter().map(|(slope, [lower, upper])| (slope * lower).min(slope * upper)).sum::<f64>() + m[15]
    }

    /// Whether the set takes a tile. One already in it that still shows a
    /// label stays until the label has faded out, or it would vanish at once.
    pub fn keeps(&self, nearest_depth: f64, is_in_set: bool, has_lit_labels: impl FnOnce() -> bool) -> bool {
        nearest_depth <= self.maximum_depth * if is_in_set { LEAVING_SHARE } else { JOINING_SHARE } || is_in_set && has_lit_labels()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A depth that grows to the north (y) and falls with the height (z), as
    /// a tilted camera's does: w = 1 + 0.5y - 0.25z.
    const TILTED: [f64; 16] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.0, 0.0, 1.0, -0.25, 0.0, 0.0, 0.0, 1.0];
    const REACH: LabelTileReach<'static> = LabelTileReach { projection_view: &TILTED, maximum_depth: 2.0 };
    const ORIGIN: [f64; 3] = [-3.0, 4.0, 2.0];
    const WHOLE_TILE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];

    #[test]
    fn a_tile_is_as_deep_as_its_nearest_edge() {
        assert!((REACH.nearest_depth(ORIGIN, WHOLE_TILE, [0.0, 0.0]) - 3.0).abs() < 1e-9);
    }

    #[test]
    fn a_roof_brings_a_tile_nearer() {
        assert!((REACH.nearest_depth(ORIGIN, WHOLE_TILE, [0.0, 4.0]) - 2.0).abs() < 1e-9);
    }

    /// v grows from the north edge, so a road past v 1 runs south.
    #[test]
    fn a_road_past_the_edge_brings_a_tile_nearer() {
        assert!((REACH.nearest_depth(ORIGIN, [0.0, 0.0, 1.0, 1.5], [0.0, 0.0]) - 2.5).abs() < 1e-9);
    }

    #[test]
    fn a_tile_joins_in_reach_and_leaves_past_it_once_dark() {
        assert!(REACH.keeps(2.0, false, || false));
        assert!(!REACH.keeps(2.2, false, || false));
        assert!(REACH.keeps(2.2, true, || false));
        assert!(!REACH.keeps(3.0, true, || false));
        assert!(REACH.keeps(3.0, true, || true));
    }
}
