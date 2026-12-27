// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Which model tiles a frame asks for and which it draws (the Swift
//! engine's `ModelTilePlanner` and `ModelTileRenderSubsystem.wantedTiles`).
//!
//! The wanted tiles are of the zooms the map's rings and the distance from
//! the eye give their ground (`map_frame::pyramid`), and a wanted tile that is loaded draws itself.
//! Until it is, the ground keeps the models it had: a loaded coarser tile
//! stands in for the tiles in it, or the loaded finer ones for the tile they
//! lie in, and the swap is one frame. Nothing is loaded for a stand-in, and
//! none stands in for a tile the source does not have: ground with no tile
//! of its own zoom has no models.
//!
//! No ground is drawn twice because the tiles are a pyramid: a tile holds
//! the models of the tiles under it and no others. So a coarser tile standing
//! in for one wanted tile stands in for every wanted tile under it, the
//! loaded ones among them, until all of them are in.

use std::collections::{HashMap, HashSet};
use std::ops::RangeInclusive;

use map_frame::planner::Slot;
use map_frame::pyramid::{self, Distance};
use map_visibility::rules::FlatRingBand;

pub use crate::versioned_tiles::Tile;
use crate::versioned_tiles::{children, tile_over};

/// The zooms there are model tiles of. A closer camera sees the
/// deepest zoom's tiles.
pub const ZOOMS: RangeInclusive<i32> = 13..=16;

/// How many zooms past the coarsest model tiles the distance may want
/// before the models give way to the buildings' boxes: the coarsest models
/// still draw where they are up to twice too fine for the screen.
const ZOOMS_PAST_COARSEST_DRAWN: f64 = 1.0;

/// How far round the tile the camera looks at the models stand, in tiles of
/// the frame's finest zoom: to the end of the last ring that has model
/// tiles. `None` where no ring has any.
pub fn reach(bands: &[FlatRingBand]) -> Option<i32> {
    reach_of(&ZOOMS, bands)
}

/// `reach` for a layer whose tiles are of `zooms`.
pub fn reach_of(zooms: &RangeInclusive<i32>, bands: &[FlatRingBand]) -> Option<i32> {
    bands.iter().rev().find(|band| band.zoom >= *zooms.start()).map(|band| band.distance as i32)
}

/// The model tiles a frame wants: the ones over the ground in view, in the
/// coverage's own order (finest first, which is nearest first), and after
/// them the ones next to those, since a model reaches over its tile's edge
/// and its shadow further still. `base_zoom` is the zoom of the frame's
/// finest targets, `center` the tile of it the camera looks at, and the
/// neighbours end at `reach`. Far from the eye the tiles are coarser than
/// the rings' (`distance`), and `last` are the tiles the last frame wanted.
/// Past the distance that wants models coarser than any there are, none is
/// wanted, and the buildings stand there as plain boxes.
pub fn wanted_tiles(targets: &[Slot], base_zoom: i32, camera_zoom: f64, center: (i32, i32), reach: Option<i32>, distance: &Distance, last: &[Slot]) -> Vec<Slot> {
    wanted_tiles_of(&ZOOMS, targets, base_zoom, camera_zoom, center, reach, distance, last)
}

/// `wanted_tiles` for a layer whose tiles are of `zooms`, a pyramid over the same ground.
#[allow(clippy::too_many_arguments)]
pub fn wanted_tiles_of(zooms: &RangeInclusive<i32>, targets: &[Slot], base_zoom: i32, camera_zoom: f64, center: (i32, i32), reach: Option<i32>, distance: &Distance, last: &[Slot]) -> Vec<Slot> {
    let mut wanted = pyramid::squares(targets, base_zoom, camera_zoom, zooms, distance, last);
    let neighbours = pyramid::neighbours(&wanted, base_zoom, center, reach);
    wanted.extend(neighbours);
    pyramid::without_past_coarsest(&wanted, ZOOMS_PAST_COARSEST_DRAWN, camera_zoom, distance, last)
}

/// What the store says of a wanted tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TileState {
    /// On the GPU.
    Ready,
    /// On its way.
    Pending,
    /// Not in the source, or not to be had for now.
    Absent,
}

/// The tiles grouped by the tile of `zoom` each lies in, in its copy of the
/// world, the groups in the order their first tile came in.
fn groups(tiles: &[Slot], zoom: i32) -> Vec<(Slot, Vec<Slot>)> {
    let mut order: Vec<(Slot, Vec<Slot>)> = Vec::new();
    let mut places: HashMap<Slot, usize> = HashMap::new();
    for tile in tiles {
        let Some(parent) = tile_over(tile.tile, zoom) else { continue };
        let key = Slot { tile: parent, wrap: tile.wrap };
        let place = *places.entry(key).or_insert_with(|| {
            order.push((key, Vec::new()));
            order.len() - 1
        });
        order[place].1.push(*tile);
    }
    order
}

struct Planner<'a, S: Fn(Tile) -> TileState, H: Fn(Tile) -> bool> {
    wanted: HashSet<Slot>,
    state: S,
    is_loaded: H,
    shown: &'a HashSet<Slot>,
    /// The deepest zoom there are tiles of.
    deepest: i32,
    drawn: Vec<Slot>,
}

impl<S: Fn(Tile) -> TileState, H: Fn(Tile) -> bool> Planner<'_, S, H> {
    /// The loaded finer tiles inside a tile that is not loaded, the nearest zoom first.
    fn draw_finer(&mut self, node: Slot) {
        if node.tile.z >= self.deepest {
            return;
        }
        for tile in children(node.tile) {
            let child = Slot { tile, wrap: node.wrap };
            if (self.is_loaded)(tile) {
                self.drawn.push(child);
            } else {
                self.draw_finer(child);
            }
        }
    }

    /// The draws over the ground of `node`, a wanted tile or a coarser one the wanted `members` lie in.
    fn draw(&mut self, node: Slot, members: &[Slot]) {
        if self.wanted.contains(&node) {
            match (self.state)(node.tile) {
                TileState::Ready => self.drawn.push(node),
                TileState::Pending => self.draw_finer(node),
                TileState::Absent => {}
            }
            return;
        }
        // Every wanted tile here has its answer: they draw, and a coarser tile has nothing left to stand in for.
        if members.iter().all(|member| (self.state)(member.tile) != TileState::Pending) {
            let ready = members.iter().filter(|member| (self.state)(member.tile) == TileState::Ready);
            self.drawn.extend(ready);
            return;
        }
        // The tile on screen stays. A finer one on screen under it stays
        // too, the coarser standing in only on ground nothing was shown on.
        let shown_under = || self.shown.iter().any(|tile| tile.wrap == node.wrap && tile.tile.z > node.tile.z && tile_over(tile.tile, node.tile.z) == Some(node.tile));
        if (self.shown.contains(&node) || !shown_under()) && (self.is_loaded)(node.tile) {
            self.drawn.push(node);
            return;
        }
        for (child, child_members) in groups(members, node.tile.z + 1) {
            self.draw(child, &child_members);
        }
    }
}

/// The tiles the frame draws, each in its copy of the world. `wanted` are
/// the tiles the frame asked the store for, of any zooms and no two on the
/// same ground, and `state` its answer for each. `is_loaded` says whether
/// another tile is on the GPU: nothing is loaded for a stand-in. `shown` is
/// what the last frame drew.
pub fn plan(wanted: &[Slot], state: impl Fn(Tile) -> TileState, is_loaded: impl Fn(Tile) -> bool, shown: &HashSet<Slot>) -> Vec<Slot> {
    plan_of(&ZOOMS, wanted, state, is_loaded, shown)
}

/// `plan` for a layer whose tiles are of `zooms`.
pub fn plan_of(zooms: &RangeInclusive<i32>, wanted: &[Slot], state: impl Fn(Tile) -> TileState, is_loaded: impl Fn(Tile) -> bool, shown: &HashSet<Slot>) -> Vec<Slot> {
    let mut planner = Planner { wanted: wanted.iter().copied().collect(), state, is_loaded, shown, deepest: *zooms.end(), drawn: Vec::new() };
    for (root, members) in groups(wanted, *zooms.start()) {
        planner.draw(root, &members);
    }
    planner.drawn
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tile of 14, its four tiles of 15 and the four tiles of 16 in the first of those.
    const COARSE: Tile = Tile { z: 14, x: 9904, y: 5120 };

    fn middle() -> [Tile; 4] {
        children(COARSE)
    }

    fn fine() -> [Tile; 4] {
        children(middle()[0])
    }

    fn slots(tiles: &[Tile]) -> Vec<Slot> {
        tiles.iter().map(|&tile| Slot { tile, wrap: 0 }).collect()
    }

    /// The draws over `wanted` with some of it ready, some on its way and the
    /// rest not in the source, `loaded` on the GPU beside them and `shown`
    /// drawn by the last frame.
    fn drawn(wanted: &[Tile], ready: &[Tile], pending: &[Tile], loaded: &[Tile], shown: &[Tile]) -> Vec<Slot> {
        let state = |tile: Tile| if ready.contains(&tile) { TileState::Ready } else if pending.contains(&tile) { TileState::Pending } else { TileState::Absent };
        plan(&slots(wanted), state, |tile| loaded.contains(&tile), &slots(shown).into_iter().collect())
    }

    /// The near ring's models in zoom 16, the far ring's in zoom 14, the ones
    /// in view first, and none past the last ring with model tiles.
    #[test]
    fn the_models_follow_the_rings() {
        let near = middle()[0];
        let far = Tile { x: COARSE.x + 1, ..COARSE };
        let beyond = Tile { z: 11, x: 1240, y: 640 };
        let band = |zoom, distance| FlatRingBand { zoom, distance, tile_count: 1, terrain_zoom: zoom };
        let reach = reach(&[band(15, 1.0), band(14, 3.0), band(11, 13.0)]);
        assert_eq!(reach, Some(3));
        // The distance takes nothing.
        let rings_alone = Distance { eye: [0.0, 0.0, 1.0], flat: map_geo::FlatRenderState { pan: [0.0, 0.0], render_map_size: 1.0 }, zoom_drop: 0.0, coarsest: 13 };
        let wanted = wanted_tiles(&slots(&[near, far, beyond]), 15, 16.2, (near.x, near.y), reach, &rings_alone, &[]);
        assert_eq!(wanted[..5], slots(&[&fine()[..], &[far]].concat()));
        assert_eq!(wanted.iter().collect::<HashSet<_>>().len(), wanted.len());
        assert!(wanted.iter().all(|slot| ZOOMS.contains(&slot.tile.z)));
        assert!(wanted.len() > 5, "the tiles next to the ones in view");
        assert!(!wanted.iter().any(|slot| slot.tile.z == 14 && slot.tile.x > far.x), "past the third ring");
    }

    #[test]
    fn the_loaded_tiles_draw_and_the_pending_ones_wait() {
        let fine = fine();
        assert_eq!(drawn(&fine, &fine[..2], &fine[2..3], &[], &[]), slots(&fine[..2]));
    }

    /// Zooming in: the coarser tile stays over all the wanted tiles under it,
    /// the loaded ones too, so no model draws twice.
    #[test]
    fn a_coarser_tile_stands_in_until_every_tile_under_it_is_in() {
        let fine = fine();
        assert_eq!(drawn(&fine, &fine[..1], &fine[1..2], &[COARSE], &[]), slots(&[COARSE]));
        assert_eq!(drawn(&fine, &fine[..2], &[], &[COARSE], &[]), slots(&fine[..2]), "all in: the swap is one frame");
    }

    #[test]
    fn the_nearest_coarser_tile_stands_in_over_its_own_ground() {
        let other = children(middle()[1])[0];
        let wanted = [&fine()[..], &[other]].concat();
        assert_eq!(drawn(&wanted, &[fine()[0], other], &[fine()[1]], &middle()[..1], &[]), slots(&[middle()[0], other]));
    }

    /// What is on screen stands in before a coarser tile that is loaded too,
    /// zooming in and zooming out, and a coarser tile on screen stays.
    #[test]
    fn the_tiles_on_screen_stand_in_first() {
        let (middle, fine) = (middle(), fine());
        assert_eq!(drawn(&fine, &[], &fine, &[COARSE, middle[0]], &middle[..1]), slots(&middle[..1]));
        assert_eq!(drawn(&middle[..1], &[], &middle[..1], &[&[COARSE], &fine[..]].concat(), &fine), slots(&fine));
        assert_eq!(drawn(&fine, &[], &fine, &[COARSE, middle[0]], &[COARSE]), slots(&[COARSE]));
    }

    /// Zooming out: the finer tiles stay inside a wanted tile on its way, and
    /// none of them under a loaded one over the same ground.
    #[test]
    fn the_finer_tiles_stand_in_for_a_tile_on_its_way() {
        let (middle, fine) = (middle(), fine());
        let loaded = [middle[1], fine[0], fine[3]];
        assert_eq!(drawn(&[COARSE], &[], &[COARSE], &loaded, &[]), slots(&[fine[0], fine[3], middle[1]]));
        assert_eq!(drawn(&[COARSE], &[COARSE], &[], &loaded, &[]), slots(&[COARSE]));
        assert_eq!(drawn(&[COARSE], &[], &[COARSE], &[middle[0], fine[0]], &[]), slots(&middle[..1]));
    }

    #[test]
    fn a_stand_in_keeps_the_copy_of_the_world() {
        let wanted = [Slot { tile: fine()[0], wrap: 1 }];
        assert_eq!(plan(&wanted, |_| TileState::Pending, |tile| tile == COARSE, &HashSet::new()), [Slot { tile: COARSE, wrap: 1 }]);
    }

    /// The near ring and the far one at once: each tile draws itself, and a
    /// coarser one stands in for the tiles of both zooms under it.
    #[test]
    fn tiles_of_two_zooms_draw_together() {
        let mixed = [&fine()[..], &middle()[1..]].concat();
        assert_eq!(drawn(&mixed, &mixed, &[], &[], &[]), slots(&mixed));
        assert_eq!(drawn(&mixed, &mixed[..6], &mixed[6..], &[COARSE], &[]), slots(&[COARSE]));
    }

    /// Ground whose own tile has no models shows no other zoom's.
    #[test]
    fn nothing_stands_in_for_a_tile_the_source_does_not_have() {
        assert!(drawn(&middle()[..1], &[], &[], &[COARSE, fine()[0]], &[]).is_empty());
    }
}
