// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The ground relief as what is placed on the ground or picked from it
//! reads it on the CPU: the labels, the pins, the annotations, the scene
//! models and the taps. The flat tiles own the terrain. Once a frame,
//! before anything is drawn, they hand this table the frame's datum and
//! rise and the heights of the terrain tiles in, shared with the store
//! rather than copied (`SharedGroundHeights`), and as they plan the terrain
//! each source's ground rises by. The subsystems, and the engine between
//! frames, read the ground from it. A weld written into a tile the table
//! shares copies the tile's heights once, as a worker's share does.
//!
//! A point of a tile is lifted as the ground of its tile is drawn
//! (`tile_lift`, the web's `GroundReliefTileLift`): by the terrain its
//! placements rise by. A point placed by its coordinate alone (a pin, a
//! model, a tap) reads the finest terrain in over it at the frame's terrain
//! zoom (`lift_at`), as the camera's datum does.
//!
//! Off the terrain the table says so (`is_active`) and nothing is read.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use map_frame::planner::{Placement, T};
use map_geo::FlatRenderState;

use crate::relief::store::ClosedRange;
use crate::relief::store::ground_relief_tile::metres_at_texture_uv;
use crate::relief::{KeyMap, tile_key, tile_parent_at};

/// The table the flat tiles fill and the rest of the frame reads.
pub type SharedGroundHeights = Arc<Mutex<GroundHeights>>;

/// One terrain tile's heights, shared with the store's tile.
#[derive(Debug)]
struct TerrainHeights {
    id: u64,
    revision: u64,
    size: usize,
    halves: Arc<Vec<u16>>,
}

/// The ground relief of the last frame the flat tiles planned, as the CPU reads it.
#[derive(Debug, Default)]
pub struct GroundHeights {
    is_active: bool,
    datum_metres: f64,
    /// The world units a metre of terrain rises by this frame: the world's scale times the relief's strength.
    rise_per_metre: f64,
    /// The zoom of the terrain a point placed by its coordinate reads.
    terrain_zoom: i32,
    range_metres: Option<ClosedRange>,
    flat: Option<FlatRenderState>,
    /// The store's version the terrain tiles were taken at.
    store_version: Option<u64>,
    terrains: KeyMap<TerrainHeights>,
    /// The terrain each source's ground rises by, by its tile's key and world copy.
    displacements: HashMap<(u64, i32), T>,
    displacements_hash: u64,
    /// The cells a side of the grid each tile zoom's ground rises on, 0 where it stays flat.
    path_cells: [u16; 32],
}

/// What a frame's relief is, for `GroundHeights::settle`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundHeightsFrame {
    pub is_active: bool,
    pub datum_metres: f64,
    pub world_units_per_metre: f64,
    pub strength: f64,
    pub terrain_zoom: i32,
    pub range_metres: Option<ClosedRange>,
    pub flat: FlatRenderState,
}

/// How far the drawn ground of one tile rises under its points: the
/// terrain its placements rise by, where the tile lies in it, the datum and
/// the rise.
#[derive(Debug, Clone, Copy)]
pub struct TileLift<'a> {
    terrain: &'a TerrainHeights,
    origin: [f64; 2],
    scale: f64,
    datum_metres: f64,
    rise_per_metre: f64,
}

impl TileLift<'_> {
    /// The terrain's metres under the point at `(u, v)` of the tile, v from its north edge.
    pub fn metres(&self, u: f64, v: f64) -> f64 {
        let (u, v) = (u.clamp(0.0, 1.0), v.clamp(0.0, 1.0));
        metres_at_texture_uv(&self.terrain.halves, self.terrain.size, self.origin[0] + u * self.scale, self.origin[1] + v * self.scale)
    }

    /// The lift under the point at `(u, v)` of the tile, in world units.
    pub fn world_units(&self, u: f64, v: f64) -> f64 {
        (self.metres(u, v) - self.datum_metres) * self.rise_per_metre
    }

    pub fn datum_metres(&self) -> f64 {
        self.datum_metres
    }

    pub fn rise_per_metre(&self) -> f64 {
        self.rise_per_metre
    }

    /// What the metres read under the tile's points depend on: the terrain
    /// tile, its welds and where the tile lies in it.
    pub fn key(&self) -> [u64; 4] {
        [self.terrain.id, self.terrain.revision, self.origin[0].to_bits() ^ self.origin[1].to_bits().rotate_left(32), self.scale.to_bits()]
    }
}

fn mix(hash: u64, value: u64) -> u64 {
    let mixed = (hash ^ value).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    mixed ^ (mixed >> 29)
}

impl GroundHeights {
    /// The frame's datum, rise and terrain, the store's tiles taken anew
    /// when its version moved (`tiles` is asked only then). Off the
    /// terrain the tiles are let go.
    pub fn settle<'a>(&mut self, frame: GroundHeightsFrame, store_version: u64, tiles: impl FnOnce() -> Box<dyn Iterator<Item = (T, u64, u64, usize, Arc<Vec<u16>>)> + 'a>) {
        self.is_active = frame.is_active;
        self.flat = Some(frame.flat);
        if !frame.is_active {
            self.release();
            return;
        }
        self.datum_metres = frame.datum_metres;
        self.rise_per_metre = frame.world_units_per_metre * frame.strength;
        self.terrain_zoom = frame.terrain_zoom;
        self.range_metres = frame.range_metres;
        if self.store_version != Some(store_version) {
            self.terrains.clear();
            for (at, id, revision, size, halves) in tiles() {
                self.terrains.insert(tile_key(at), TerrainHeights { id, revision, size, halves });
            }
            self.store_version = Some(store_version);
        }
    }

    /// The terrain each source's ground rises by this frame: the finest of its placements'.
    pub fn set_displacements(&mut self, placements: &[Placement]) {
        self.displacements.clear();
        if !self.is_active {
            self.displacements_hash = 0;
            return;
        }
        crate::tiles::relief::displacements_into(placements, &mut self.displacements);
        let mut hash = 0;
        for placement in placements {
            if let Some(terrain) = placement.displacement {
                hash = mix(mix(mix(hash, tile_key(placement.source)), placement.place_in.wrap as u64), tile_key(terrain));
            }
        }
        self.displacements_hash = hash;
    }

    /// The grid each tile zoom's ground rises on (`grid_cells`), from `from_tile_zoom` on.
    pub fn set_path_cells(&mut self, from_tile_zoom: i32, grid_cells: impl Fn(i32) -> u32) {
        for (zoom, cells) in self.path_cells.iter_mut().enumerate() {
            let zoom = zoom as i32;
            *cells = if zoom >= from_tile_zoom { grid_cells(zoom).min(u32::from(u16::MAX)) as u16 } else { 0 };
        }
    }

    /// Lets go of the terrain: the next frame on it takes the store's tiles anew.
    pub fn release(&mut self) {
        self.is_active = false;
        self.terrains.clear();
        self.store_version = None;
        self.displacements.clear();
        self.displacements_hash = 0;
    }

    /// Whether the frame is on the terrain: off it everything lies on the plane.
    pub fn is_active(&self) -> bool {
        self.is_active
    }

    /// What the lifts depend on: a change places what stands on the ground again.
    pub fn signature(&self) -> u64 {
        if !self.is_active {
            return 0;
        }
        let mut hash = mix(self.store_version.unwrap_or(0), self.datum_metres.to_bits());
        hash = mix(hash, self.rise_per_metre.to_bits());
        mix(hash, self.displacements_hash)
    }

    /// The step a road name's path of a tile of `tile_zoom` is cut at, in
    /// tile uv: the grid its ground rises on, as the road's ribbon is cut
    /// (`TileParseOptions::relief_subdivision_step`). `None` where the ground stays flat.
    pub fn path_step(&self, tile_zoom: i32) -> Option<f64> {
        let cells = *self.path_cells.get(usize::try_from(tile_zoom).ok()?)?;
        (cells > 0).then(|| 1.0 / f64::from(cells))
    }

    /// The lift of a tile's ground, by the terrain its placements rise by:
    /// `None` off the terrain and where the tile lies on the plane.
    pub fn tile_lift(&self, tile: T, wrap: i32) -> Option<TileLift<'_>> {
        if !self.is_active {
            return None;
        }
        let source = *self.displacements.get(&(tile_key(tile), wrap))?;
        if source.z > tile.z {
            return None;
        }
        let terrain = self.terrains.get(&tile_key(source))?;
        let placement = crate::relief::lifts::GroundReliefPlacement::of(tile, source);
        Some(TileLift { terrain, origin: [f64::from(placement.origin_x), f64::from(placement.origin_y)], scale: f64::from(placement.scale), datum_metres: self.datum_metres, rise_per_metre: self.rise_per_metre })
    }

    /// The lift of the ground under a point of the Mercator world (x east
    /// and y south, 0 to 1 across it), in world units: the finest terrain
    /// in over it at the frame's terrain zoom. `None` off the terrain and
    /// where no terrain over the point is in, which lies on the plane.
    pub fn lift_at(&self, point: [f64; 2]) -> Option<f64> {
        if !self.is_active {
            return None;
        }
        let zoom = self.terrain_zoom.clamp(0, 30);
        let count = f64::from(1u32 << zoom);
        let x = map_geo::projection::wrap_normalized_world_x(point[0]);
        let y = map_geo::projection::clamp_normalized_world_y(point[1]);
        let (column, row) = ((x * count).floor().min(count - 1.0), (y * count).floor().min(count - 1.0));
        let mut tile = T { z: zoom, x: column as i32, y: row as i32 };
        loop {
            if let Some(terrain) = self.terrains.get(&tile_key(tile)) {
                let tiles = f64::from(1u32 << tile.z);
                let (u, v) = (x * tiles - f64::from(tile.x), y * tiles - f64::from(tile.y));
                let metres = metres_at_texture_uv(&terrain.halves, terrain.size, u, v);
                return Some((metres - self.datum_metres) * self.rise_per_metre);
            }
            if tile.z == 0 {
                return None;
            }
            tile = tile_parent_at(tile, tile.z - 1)?;
        }
    }

    /// The point of the Mercator world under a point of the flat render world.
    pub fn mercator_of(&self, x: f64, y: f64) -> Option<[f64; 2]> {
        let flat = self.flat?;
        let (size, half) = (flat.render_map_size, flat.render_map_size * 0.5);
        Some([(x + half - flat.pan[0] * half) / size, 1.0 - (y + half + flat.pan[1] * half) / size])
    }

    /// The lift under a point of the flat render world, zero where nothing lifts it.
    pub fn lift_at_world(&self, x: f64, y: f64) -> f64 {
        self.mercator_of(x, y).and_then(|point| self.lift_at(point)).unwrap_or(0.0)
    }

    /// The lowest and the highest the ground is drawn at this frame, in
    /// world units: the terrain in, and the plane where none is.
    fn drawn_band(&self) -> (f64, f64) {
        let Some(range) = self.range_metres else { return (0.0, 0.0) };
        let low = (f64::from(range.lower_bound) - self.datum_metres) * self.rise_per_metre;
        let high = (f64::from(range.upper_bound) - self.datum_metres) * self.rise_per_metre;
        (low.min(0.0), high.max(0.0))
    }

    /// Where a ray of the flat render world from `near` toward `far` first
    /// meets the raised ground, walked in steps of about a terrain texel
    /// over the stretch where it is within the ground's heights, the
    /// crossing then halved down. `None` off the terrain and where the
    /// ray passes over the ground.
    pub fn ray_hit(&self, near: [f64; 3], far: [f64; 3]) -> Option<[f64; 3]> {
        if !self.is_active {
            return None;
        }
        let (low, high) = self.drawn_band();
        let at = |t: f64| [0, 1, 2].map(|axis| near[axis] + (far[axis] - near[axis]) * t);
        let descent = near[2] - far[2];
        let (start, end) = if descent.abs() > f64::MIN_POSITIVE {
            let (a, b) = ((near[2] - high) / descent, (near[2] - low) / descent);
            (a.min(b).max(0.0), a.max(b).min(1.0))
        } else if near[2] >= low && near[2] <= high {
            (0.0, 1.0)
        } else {
            return None;
        };
        if start.is_nan() || end.is_nan() || start > end {
            return None;
        }
        // Above the ground is positive, under it is not.
        let above = |t: f64| {
            let point = at(t);
            point[2] - self.lift_at_world(point[0], point[1])
        };
        let length = [0, 1].map(|axis| (far[axis] - near[axis]) * (end - start)).iter().map(|value| value * value).sum::<f64>().sqrt();
        let texel = self.flat.map_or(1.0, |flat| flat.render_map_size) / f64::from(1u32 << self.terrain_zoom.clamp(0, 30)) / 512.0;
        let steps = (length / (texel * 2.0)).ceil().clamp(16.0, 2048.0) as usize;
        let mut previous = (start, above(start));
        if previous.1 <= 0.0 {
            return Some(at(start));
        }
        for step in 1..=steps {
            let t = start + (end - start) * step as f64 / steps as f64;
            let value = above(t);
            if value <= 0.0 {
                let (mut over, mut under) = (previous.0, t);
                for _ in 0..30 {
                    let middle = (over + under) * 0.5;
                    if above(middle) > 0.0 {
                        over = middle;
                    } else {
                        under = middle;
                    }
                }
                let hit = at(under);
                return Some([hit[0], hit[1], self.lift_at_world(hit[0], hit[1])]);
            }
            previous = (t, value);
        }
        None
    }

    /// Whether the raised ground stands between `eye` and `point`, both in
    /// the flat render world: the line between them read at a few points
    /// where it is low enough to meet the ground, short of the point itself
    /// by a margin the slope it stands on never reaches. False off the terrain.
    pub fn hides(&self, eye: [f64; 3], point: [f64; 3]) -> bool {
        if !self.is_active {
            return false;
        }
        const SAMPLES: usize = 16;
        // The part of the line next to the point is its own ground.
        const LAST: f64 = 0.9;
        let (_, high) = self.drawn_band();
        let drop = eye[2] - point[2];
        // Only where the line is under the highest ground can the ground cover it.
        let first = if drop > f64::MIN_POSITIVE { ((eye[2] - high) / drop).max(0.0) } else { 0.0 };
        if first >= LAST {
            return false;
        }
        let distance = [0, 1, 2].map(|axis| point[axis] - eye[axis]).iter().map(|value| value * value).sum::<f64>().sqrt();
        // A ridge must stand clear of the line by a share of the distance, so a label on a slope does not flicker.
        let clearance = distance * 0.004;
        (0..SAMPLES).any(|sample| {
            let t = first + (LAST - first) * (sample as f64 + 0.5) / SAMPLES as f64;
            let [x, y, z] = [0, 1, 2].map(|axis| eye[axis] + (point[axis] - eye[axis]) * t);
            self.lift_at_world(x, y) > z + clearance
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame on a terrain of one zoom-1 tile, the north-east quarter of the world, `size` texels a side, `column` giving each column's metres.
    fn heights(size: usize, column: impl Fn(usize) -> f32) -> GroundHeights {
        let metres: Vec<f32> = (0..size * size).map(|index| column(index % size)).collect();
        let (low, high) = ground_relief::height_range(&metres);
        let halves = Arc::new(ground_relief::halves(&metres));
        let mut heights = GroundHeights::default();
        let frame = GroundHeightsFrame { is_active: true, datum_metres: 0.0, world_units_per_metre: 0.01, strength: 1.0, terrain_zoom: 1, range_metres: Some(ClosedRange::new(low, high)), flat: FlatRenderState { pan: [0.0, 0.0], render_map_size: 1000.0 } };
        heights.settle(frame, 1, || Box::new(std::iter::once((T { z: 1, x: 1, y: 0 }, 7, 0, size, halves))));
        heights
    }

    #[test]
    fn a_point_reads_the_finest_terrain_over_it() {
        let heights = heights(4, |column| column as f32 * 100.0);
        // The north-east quarter of the world, at zoom 1, read from zoom 3 down.
        let lift = heights.lift_at([0.5 + 0.5 * (3.5 / 4.0), 0.25]).expect("terrain in");
        assert!((lift - 3.0).abs() < 1e-3, "{lift}");
        assert_eq!(heights.lift_at([0.25, 0.25]), None, "no terrain over the west");
        let back = heights.mercator_of(250.0, 0.0).expect("flat");
        assert!((back[0] - 0.75).abs() < 1e-12 && (back[1] - 0.5).abs() < 1e-12, "{back:?}");
    }

    #[test]
    fn a_tile_rises_by_the_terrain_of_its_placements() {
        let mut heights = heights(4, |column| column as f32 * 100.0);
        let tile = T { z: 2, x: 3, y: 0 };
        let slot = map_frame::planner::Slot { tile, wrap: 0 };
        let placement = Placement { source: tile, place_in: slot, slot, rules: map_frame::planner::Rules { lines: true, labels: true, raster: -1 }, terrain: Some(T { z: 1, x: 1, y: 0 }), displacement: Some(T { z: 1, x: 1, y: 0 }) };
        let before = heights.signature();
        heights.set_displacements(&[placement]);
        assert_ne!(heights.signature(), before);
        let lift = heights.tile_lift(tile, 0).expect("on the terrain");
        // The tile's east edge is the terrain's east edge.
        assert!((lift.world_units(1.0, 0.5) - 3.0).abs() < 1e-3);
        assert!(heights.tile_lift(tile, 1).is_none(), "another world copy has no placement");
        heights.set_path_cells(2, |zoom| 16 << (zoom - 2));
        assert_eq!((heights.path_step(1), heights.path_step(3)), (None, Some(1.0 / 32.0)));
    }

    #[test]
    fn a_ray_meets_the_raised_ground_and_a_ridge_hides_what_is_behind_it() {
        // A ridge 3 world units high down the middle of the north-east quarter (x and y 0 to 500), the ground flat on either side.
        let heights = heights(8, |column| if column == 3 || column == 4 { 300.0 } else { 0.0 });
        // Straight down onto the ridge.
        let hit = heights.ray_hit([250.0, 250.0, 50.0], [250.0, 250.0, -50.0]).expect("hits");
        assert!((hit[2] - 3.0).abs() < 1e-3, "{hit:?}");
        // A low ray from the west meets the ridge's west slope, short of the ridge's top.
        let along = heights.ray_hit([0.0, 250.0, 1.5], [500.0, 250.0, 1.5]).expect("hits the slope");
        assert!(along[0] > 150.0 && along[0] < 250.0 && (along[2] - 1.5).abs() < 1e-3, "{along:?}");
        // Seen from low in the west the ground past the ridge is hidden, and seen from high above it is not.
        let behind = [450.0, 250.0, 0.0];
        assert!(heights.hides([20.0, 250.0, 1.0], behind));
        assert!(!heights.hides([450.0, 250.0, 100.0], behind));
        assert!(!heights.hides([20.0, 250.0, 1.0], [100.0, 250.0, 0.0]), "short of the ridge");
        let mut off = heights;
        off.release();
        assert!(!off.hides([20.0, 250.0, 1.0], behind) && off.ray_hit([250.0, 250.0, 50.0], [250.0, 250.0, -50.0]).is_none());
    }
}
