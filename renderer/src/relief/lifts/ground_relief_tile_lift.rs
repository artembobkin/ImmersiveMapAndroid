// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! How far the drawn ground of one tile rises under a point (the web's
//! `ground-relief-tile-lift.ts`, the Swift `GroundReliefTileLift`).

use map_frame::planner::T;

use super::ground_relief::GroundRelief;
use crate::relief::frame::GroundReliefFrame;

/// How far the drawn ground of one tile rises under a point, in world
/// units, for what is placed on the ground rather than drawn as it (the
/// labels): the terrain the ground of the tile rises by, the one its
/// placement is bound to, over the frame's datum, times the frame's
/// strength, so a point sits where the ground is drawn.
pub struct GroundReliefTileLift<'a, X> {
    pub relief: GroundRelief<'a, X>,
    pub units_per_metre: f64,
    pub datum_metres: f64,
}

impl<'a, X> GroundReliefTileLift<'a, X> {
    /// The lift of a tile's ground on the frame's relief, `None` on the plane, where the point stays as the tile does.
    pub fn new(frame: &GroundReliefFrame<'a, X>, tile: T, terrain: Option<T>) -> Option<GroundReliefTileLift<'a, X>> {
        let relief = frame.relief(tile, terrain?)?;
        Some(GroundReliefTileLift { relief, units_per_metre: frame.world_units_per_metre, datum_metres: frame.datum_metres })
    }

    /// The lift under the point at `(u, v)`, the tile's uv with v from its north edge, in world units.
    pub fn world_units(&self, u: f64, v: f64) -> f64 {
        self.relief.drawn_metres_at_tile_uv(u, v, self.datum_metres) * self.units_per_metre
    }
}
