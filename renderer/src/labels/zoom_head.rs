// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! How many of a tile's labels the working set takes at a camera zoom (the
//! Swift `LabelZoomHead`). The deepest tile serves every zoom past its own,
//! so it holds the labels of all of them: the places a street shows at 15
//! and the house numbers that wait for 17. They are ordered by the zoom they
//! show from (`TileTextLabels`), and the set takes the head the camera has
//! reached or is about to, so a change of the tiles packs the labels of this
//! zoom and not of the ones below it.
//!
//! The labels of a zoom the camera has reached are always in the head: it is
//! found anew every frame, for a zoom ahead of the camera's.

use std::ops::Range;

use super::tile_labels::TileTextLabels;

/// How far ahead of the camera, in zooms, a label joins the set.
pub const JOINING_LEAD: f64 = 0.5;
/// How far ahead of the camera a label already in the set may be and stay,
/// so a camera resting on a limit does not repack the set every frame.
pub const LEAVING_LEAD: f64 = 0.75;

/// The labels to take of `labels` at `camera_zoom`, counted from the first.
/// `held_count` is how many of them the set holds already, 0 for a tile new
/// to it. A label still on screen stays until it has faded out, and the
/// labels before it with it: `has_lit_labels` tells of a range of the tile's
/// own indices.
pub fn label_count(labels: &TileTextLabels, camera_zoom: f64, held_count: usize, has_lit_labels: impl FnOnce(Range<usize>) -> bool) -> usize {
    let joining = labels.count_through_zoom(camera_zoom + JOINING_LEAD);
    if held_count <= joining {
        return joining;
    }
    let staying = held_count.min(labels.count_through_zoom(camera_zoom + LEAVING_LEAD));
    if staying < held_count && has_lit_labels(staying..held_count) { held_count } else { staying }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn labels(zooms: &[f32]) -> TileTextLabels {
        TileTextLabels { count: zooms.len(), min_camera_zoom: zooms.to_vec(), ..TileTextLabels::default() }
    }

    /// The count with nothing of the set on screen.
    fn count(labels: &TileTextLabels, zoom: f64, held: usize) -> usize {
        label_count(labels, zoom, held, |_| false)
    }

    #[test]
    fn the_set_takes_the_zoom_reached_and_the_one_ahead() {
        let labels = labels(&[0.0, 15.0, 16.0, 16.0, 17.0]);
        assert_eq!([15.2, 15.5, 16.4, 17.0].map(|zoom| count(&labels, zoom, 0)), [2, 4, 4, 5]);
    }

    /// Whatever the set held before, no label the camera has reached is out.
    #[test]
    fn a_label_the_camera_has_reached_is_always_taken() {
        let labels = labels(&[0.0, 15.0, 16.0, 17.0, 18.0]);
        for step in 0..=100 {
            let zoom = 14.0 + f64::from(step) * 0.05;
            for held in 0..=5 {
                assert!(count(&labels, zoom, held) >= labels.count_through_zoom(zoom), "zoom {zoom}, {held} held");
            }
        }
    }

    #[test]
    fn a_label_in_the_set_leaves_farther_ahead_than_it_joins() {
        let labels = labels(&[15.0, 16.0]);
        assert_eq!(count(&labels, 15.3, 1), 1);
        assert_eq!(count(&labels, 15.3, 2), 2);
        assert_eq!(count(&labels, 15.1, 2), 1);
    }

    #[test]
    fn a_lit_label_stays_until_it_has_faded_out() {
        let labels = labels(&[15.0, 16.0, 16.0]);
        let mut asked = None;
        let lit = |range: Range<usize>| {
            asked = Some(range);
            true
        };
        assert_eq!(label_count(&labels, 15.0, 3, lit), 3);
        assert_eq!(asked, Some(1..3));
        assert_eq!(count(&labels, 15.0, 3), 1);
    }
}
