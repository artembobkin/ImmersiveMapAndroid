// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Tiles that change under their addresses, loaded apart from the map's own
//! (the Swift engine's `Tile/Loading/Versioned`): the closer buildings' with
//! the models in them (`tiles::building_tiles`) and the roads' (`road_tiles`). Where their bytes come from
//! and how they are kept on disk is `source`, which tiles are loaded and
//! which are let go is `store`. What a tile is made into is its layer's.
//! The tiles the app gives in place of a source's are `local`.

pub mod local;
pub mod source;
pub mod store;

use std::ops::RangeInclusive;

use map_visibility::rules::FlatRingBand;

use crate::tiles::archive::{Archive, ByteRanges};

/// A tile of a layer: x east, y south, as the map's tiles.
pub type Tile = map_frame::planner::T;

/// A layer's tiles: where its cache is, which zooms it has and how many load at a time.
#[derive(Debug, Clone, Copy)]
pub struct Kind {
    /// What the layer is called in the log and its threads.
    pub name: &'static str,
    /// The cache's folder under the host's, one for every source of the layer.
    pub folder: &'static str,
    /// The version of the cache's layout, part of its path.
    pub layout: &'static str,
    /// The extension of a tile's file.
    pub extension: &'static str,
    /// The zooms the layer has tiles at, the only ones an address is asked for. An archive says its own.
    pub zooms: &'static [i32],
    /// Reads an archive of the layer's tiles.
    pub archive: fn(Box<dyn ByteRanges>) -> Archive,
    /// The tiles loading at one time.
    pub loads: usize,
}

/// The tile of `zoom` a tile lies in, `None` for a finer zoom.
pub fn tile_over(tile: Tile, zoom: i32) -> Option<Tile> {
    let shift = tile.z - zoom;
    (0..32).contains(&shift).then(|| Tile { z: zoom, x: tile.x >> shift, y: tile.y >> shift })
}

/// The four tiles of the next zoom in a tile: north-west, north-east, south-west, south-east.
pub fn children(tile: Tile) -> [Tile; 4] {
    [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(dx, dy)| Tile { z: tile.z + 1, x: tile.x * 2 + dx, y: tile.y * 2 + dy })
}

/// Whether one of two tiles holds the other.
pub fn share_ground(a: Tile, b: Tile) -> bool {
    let (coarse, fine) = if a.z <= b.z { (a, b) } else { (b, a) };
    tile_over(fine, coarse.z) == Some(coarse)
}

/// How far round the tile the camera looks at a layer whose tiles are of
/// `zooms` stands, in tiles of the frame's finest zoom: to the end of the
/// last ring that has tiles of it. `None` where no ring has any.
pub fn reach(zooms: &RangeInclusive<i32>, bands: &[FlatRingBand]) -> Option<i32> {
    bands.iter().rev().find(|band| band.zoom >= *zooms.start()).map(|band| band.distance as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_share_ground_when_one_holds_the_other() {
        let tile = |z, x, y| Tile { z, x, y };
        assert!(share_ground(tile(14, 1, 1), tile(16, 5, 6)));
        assert!(share_ground(tile(16, 5, 6), tile(14, 1, 1)));
        assert!(!share_ground(tile(14, 1, 1), tile(16, 8, 6)));
        assert!(share_ground(tile(14, 1, 1), tile(14, 1, 1)));
    }
}
