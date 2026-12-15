// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! What rises with the ground (the web's `tile/relief/lifts/`): the heights
//! a ground tile rises by (`ground_relief`), the lift of one tile's ground
//! under a point (`ground_relief_tile_lift`), the datum the camera's
//! point sets (`ground_relief_camera_lift`) and the heights the buildings
//! stand at (`building_relief_lifts`), and the ground as what is placed on
//! it or picked from it reads it on the CPU (`ground_heights`).

pub mod building_relief_lifts;
pub mod ground_heights;
pub mod ground_relief;
pub mod ground_relief_camera_lift;
pub mod ground_relief_tile_lift;

pub use building_relief_lifts::{BuildingLifts, BuildingReliefLifts};
pub use ground_heights::{GroundHeights, GroundHeightsFrame, SharedGroundHeights, TileLift};
pub use ground_relief::{GroundRelief, GroundReliefPlacement};
pub use ground_relief_tile_lift::GroundReliefTileLift;
