// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The ground shade (`ShadowSettings::ground_shade_strength`): the flat
//! ground darkens next to what stands on it, whatever the sun does. A port
//! of the web's `shadows/ground-shade.ts`. The casters around the camera,
//! the buildings and the models, are drawn once from straight above into a
//! depth map of their roofs, the heights. A pyramid of how much of the sky
//! the roofs block is made of them (the core's ground-shade-filter.wgsl),
//! and the ground's mask reads it at three scales (ground-shadow-mask.wgsl).
//!
//! The window is a square of the plane around the place the camera looks
//! at, its side a power of two of the map's size and its middle on a grid of
//! the map, so while the camera pans within a step and keeps its height the
//! heights drawn stay right, and a frame draws them again only when the
//! window moved or a caster came, went or rose.

use std::hash::{Hash, Hasher};

use crate::shadows::ShadowSettings;

/// The height a depth of 0 stands for, in metres: no caster is taller.
pub const TOP_METERS: f64 = 3000.0;
/// How far under the plane a depth of 1 lies, in metres.
pub const FLOOR_METERS: f64 = 8.0;
/// The window's half side in distances from the eye to the place it looks at, before the rounding up to a power of two.
const HALF_IN_EYE_DISTANCES: f64 = 1.5;
/// The steps of the window's half its middle moves by.
const STEPS_IN_HALF: f64 = 8.0;
/// The widths of the band at the wall, the close one and the wide one, in distances from the eye.
const CONTACT_IN_EYE_DISTANCES: f64 = 0.003;
const NEAR_IN_EYE_DISTANCES: f64 = 0.004;
const WIDE_IN_EYE_DISTANCES: f64 = 0.009;

/// The ground shade's window of a frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundShadeWindow {
    /// Names the heights the window reads: two frames of one key read the same ones.
    pub key: u64,
    /// The window's middle in the frame's world.
    pub center: [f64; 2],
    /// Its half side in world units.
    pub half: f64,
    pub strength: f64,
    /// The levels of the coverage the band at the wall, the close one and the wide one are read at.
    pub levels: [f64; 3],
    /// How much each of the three weighs.
    pub weights: [f64; 3],
    /// The fade about the view's centre, whatever the snap and the rounded size of the window.
    pub inverse_fade_radius: f64,
    pub units_per_meter: f64,
    /// The side of the heights, in texels.
    pub resolution: u32,
}

/// The frame's window, `None` without a strength, a camera or a reach.
pub fn window(shadows: &ShadowSettings, eye: [f64; 3], flat_render_pan: [f64; 2], render_map_size: f64, units_per_meter: f64, resolution: u32) -> Option<GroundShadeWindow> {
    let (strength, reach) = (shadows.ground_shade_strength, shadows.ground_shade_reach_meters);
    let eye_distance = (eye[0] * eye[0] + eye[1] * eye[1] + eye[2] * eye[2]).sqrt();
    let half_map = render_map_size * 0.5;
    let positive = |value: f64| value.is_finite() && value > 0.0;
    if ![strength, reach, eye_distance, half_map, units_per_meter].into_iter().all(positive) || resolution < 2 {
        return None;
    }
    // In halves of the map, as the pan is: the same window at any size the map is drawn at.
    let required = (HALF_IN_EYE_DISTANCES * eye_distance).max(2.0 * reach * units_per_meter);
    let half_in_maps = 2f64.powf((required / half_map).log2().ceil());
    if !positive(half_in_maps) {
        return None;
    }
    let step = half_in_maps / STEPS_IN_HALF;
    // A place of the map stands at its own coordinate plus the pan east and minus it north: the camera looks at the world's origin.
    let anchored = [(-flat_render_pan[0] / step).round() * step, (flat_render_pan[1] / step).round() * step];
    let half = half_in_maps * half_map;
    // The first level averages 2x2 texels of the roofs. The widths are in
    // metres, so they hold across a change of the window's scale.
    let texel_meters = 2.0 * half / f64::from(resolution / 2) / units_per_meter;
    let eye_meters = eye_distance / units_per_meter;
    let contact = (0.035 * reach).min(1.0).hypot(CONTACT_IN_EYE_DISTANCES * eye_meters);
    let near = (0.12 * reach).min(6.0).hypot(NEAR_IN_EYE_DISTANCES * eye_meters);
    let wide = (0.4 * reach).hypot(WIDE_IN_EYE_DISTANCES * eye_meters);
    let level = |width: f64| (width / (0.5 * texel_meters)).log2().max(0.0);
    let weight = |value: f64| if value.is_finite() { value.max(0.0) } else { 0.0 };
    let mut key = std::collections::hash_map::DefaultHasher::new();
    (half_in_maps.to_bits(), anchored[0].to_bits(), anchored[1].to_bits(), resolution).hash(&mut key);
    Some(GroundShadeWindow {
        key: key.finish(),
        center: [(anchored[0] + flat_render_pan[0]) * half_map, (anchored[1] - flat_render_pan[1]) * half_map],
        half,
        strength: strength.min(1.0),
        levels: [level(contact), level(near), level(wide)],
        weights: [weight(shadows.ground_shade_contact), weight(shadows.ground_shade_close), weight(shadows.ground_shade_wide)],
        inverse_fade_radius: 1.0 / (eye_distance * HALF_IN_EYE_DISTANCES * 0.93),
        units_per_meter,
        resolution,
    })
}

impl GroundShadeWindow {
    /// World to clip of the camera straight above the window: east to the
    /// right, north up, `TOP_METERS` at a depth of 0 and `FLOOR_METERS`
    /// under the plane at 1.
    pub fn projection_view(&self) -> [f64; 16] {
        let top = TOP_METERS * self.units_per_meter;
        let range = (TOP_METERS + FLOOR_METERS) * self.units_per_meter;
        let mut out = [0.0; 16];
        out[0] = 1.0 / self.half;
        out[5] = 1.0 / self.half;
        out[10] = -1.0 / range;
        out[12] = -self.center[0] / self.half;
        out[13] = -self.center[1] / self.half;
        out[14] = top / range;
        out[15] = 1.0;
        out
    }

    /// The side of the coverage's first level and how many levels it has:
    /// the widest band is narrower than an eighth of the window.
    pub fn coverage_size(resolution: u32) -> (u32, u32) {
        let side = (resolution / 2).max(1);
        (side, (side.next_power_of_two().ilog2().saturating_sub(1)).max(1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shadows(strength: f64) -> ShadowSettings {
        ShadowSettings { ground_shade_strength: strength, ground_shade_reach_meters: 30.0, ..crate::settings::day().scene.shadows }
    }

    #[test]
    fn there_is_no_window_without_a_strength() {
        assert!(window(&shadows(0.0), [0.0, -300.0, 400.0], [0.1, 0.2], 4096.0, 0.01, 1024).is_none());
        assert!(window(&shadows(0.6), [0.0, -300.0, 400.0], [0.1, 0.2], 4096.0, 0.01, 1024).is_some());
    }

    #[test]
    fn a_pan_within_a_step_keeps_the_window_and_the_place_it_stands_at() {
        let at = |pan: [f64; 2]| window(&shadows(0.6), [0.0, -300.0, 400.0], pan, 4096.0, 0.01, 1024).unwrap();
        let (first, second) = (at([0.1, 0.2]), at([0.1004, 0.2]));
        assert_eq!(first.key, second.key);
        // The same place of the map: the middle moves with the pan.
        assert!((second.center[0] - first.center[0] - 0.0004 * 2048.0).abs() < 1e-9);
        assert_ne!(at([0.5, 0.2]).key, first.key);
    }

    #[test]
    fn the_roofs_at_the_top_are_at_no_depth_and_the_floor_at_one() {
        let window = window(&shadows(0.6), [0.0, -300.0, 400.0], [0.0, 0.0], 4096.0, 0.01, 1024).unwrap();
        let matrix = window.projection_view();
        let depth = |z: f64| matrix[10] * z + matrix[14];
        assert!(depth(TOP_METERS * 0.01).abs() < 1e-12);
        assert!((depth(-FLOOR_METERS * 0.01) - 1.0).abs() < 1e-12);
    }
}
