// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The shadows the sun casts on the flat map: the light's two windows of a
//! frame and what the shaders sample them by. A port of the web's
//! `shadows/shadow-frame-state-resolver.ts` and `shadow-uniform.ts` (the
//! Swift `ShadowFrameStateResolver`), and of their
//! `ShadowMapReuseController`, which keeps a window from frame to frame.
//!
//! There are two windows, each fitted the same way to the ground the camera
//! sees inside a disc around it: the near one to `near_coverage_meters` at
//! the camera's zoom, sharp, and the far one to `far_coverage_meters`,
//! coarse. A disc's radius is metres on the ground by the zoom, whatever
//! the pitch and the bearing. The shadows end at the far window's radius,
//! and the fade hides that edge.
//!
//! What casts from outside a disc is caught by moving the near plane toward
//! the light by `max_caster_height / L.z`: anything that shades a point lies
//! on the ray from it to the sun, at the same place of the light's view.
//!
//! The texels are held still so the shadows' edges do not crawl while the
//! camera moves: a window's side takes steps of the square root of two, and
//! its centre whole texels in coordinates that move with the map, since the
//! pan centres the world on the camera every frame.
//!
//! The sun stands still and so do the buildings, so a window drawn once
//! stays right until the camera leaves it. A window is fitted with room
//! about what the camera sees (`RADIUS_MARGIN`) and kept in the
//! coordinates that move with the map (`AnchoredFit`). While the kept fit
//! covers the frame the window is the same one, under the frame's pan, and
//! what was drawn into its map is read again (`ShadowFrame::fits`). On the
//! Pixel 10a drawing both maps of 4096 texels every frame takes more power
//! than the rest of the shadows together, most of it the memory's.

use map_camera::SurfaceMode;
use map_geo::matrix::{self, Mat4};
use map_style::support::{RgbCurve, ZoomCurve};
use serde::Deserialize;

/// The shadows of the style file's `scene.shadows`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ShadowSettings {
    pub is_enabled: bool,
    /// How dark a shadow is, 0...1, by the camera's zoom.
    pub strength: ZoomCurve,
    /// The side of a window's map, in texels.
    pub map_resolution: f64,
    /// The radius of the ground the near and the far window cover, metres.
    pub near_coverage_meters: ZoomCurve,
    pub far_coverage_meters: ZoomCurve,
    /// The tallest thing whose shadow is whole.
    pub max_caster_height_meters: f64,
    /// How far along its normal a surface is read from, in texels.
    pub normal_offset_texels: f64,
    /// How wide the edge of a shadow is blurred.
    pub softness: ZoomCurve,
    /// The colour a shadow leaves of the light.
    pub tint: RgbCurve,
    /// The longest shadow, in heights of what casts it.
    pub maximum_reach: f64,
    /// The share of the soft shadow in the ground's mask, 0...1.
    pub ground_softness: f64,
    /// How dark the flat ground is next to what stands on it, 0...1,
    /// whatever the sun does (`ground_shade`). 0 draws none of it.
    pub ground_shade_strength: f64,
    /// The width the widest band of the shade is blurred to, in metres.
    pub ground_shade_reach_meters: f64,
    /// How much the band at the wall, the close one and the wide one weigh.
    pub ground_shade_contact: f64,
    pub ground_shade_close: f64,
    pub ground_shade_wide: f64,
}

/// The least `maximum_reach` is held to, and the share of the reach up to
/// which a shadow is the sun's own.
const MINIMUM_REACH: f64 = 0.1;
const REACH_KNEE: f64 = 0.75;

/// The direction the shadows are cast along: the sun's azimuth, and its
/// elevation no lower than the one a shadow of `maximum_reach` caster heights
/// takes. A grazing sun would project a tower across whole neighbourhoods. Up
/// to the knee of the reach the direction is the sun's, and past it the reach
/// eases toward its most, the slope the same at the join.
pub fn projection_direction(sun: [f64; 3], maximum_reach: f64) -> [f64; 3] {
    let reach = if maximum_reach.is_finite() { maximum_reach.max(MINIMUM_REACH) } else { MINIMUM_REACH };
    let horizontal = sun[0].hypot(sun[1]);
    let knee = REACH_KNEE * reach;
    let excess = horizontal - knee * sun[2];
    if excess <= 0.0 {
        return sun;
    }
    let bounded = knee + excess / (sun[2] + excess / (reach - knee));
    let z = 1.0 / 1.0_f64.hypot(bounded);
    let scale = bounded * z / horizontal;
    [sun[0] * scale, sun[1] * scale, z]
}

/// The side of the shadow map for a request and a drawable: texels much
/// smaller than a pixel buy little on a soft edge. At least 2048 is left for
/// rooftops and inclined views, and the side goes by 1024 so a surface that
/// changes its size does not make the map anew every frame.
pub fn map_resolution(requested: f64, drawable_long_edge: Option<u32>) -> u32 {
    let long_edge = drawable_long_edge.unwrap_or(MAP_RESOLUTION_RANGE.1);
    let budget = (long_edge.div_ceil(1024) * 1024).clamp(2048, MAP_RESOLUTION_RANGE.1);
    (requested as u32).clamp(MAP_RESOLUTION_RANGE.0, budget)
}

fn smoothstep(low: f64, high: f64, value: f64) -> f64 {
    let t = ((value - low) / (high - low)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// How much of their strength the shadows keep under a sun at `elevation`
/// (z of its direction): they ease out toward the horizon, the tint with them.
fn low_sun_contrast(elevation: f64) -> f64 {
    smoothstep(MINIMUM_LIGHT_DIRECTION_Z, 0.08, elevation) * (0.6 + 0.4 * smoothstep(0.08, 0.8, elevation))
}

/// Below this height of the sun (z of the direction toward it) there are no shadows.
const MINIMUM_LIGHT_DIRECTION_Z: f64 = 0.05;
const MAX_CASTER_HEIGHT_RANGE: (f64, f64) = (10.0, 500.0);
/// A caster is never taller than this many of a window's radii.
const MAX_CASTER_HEIGHT_WINDOW_RADII: f64 = 10.0;
/// The receiver's bias, in texels of the depth's slope, and its floor under a sun overhead.
const RECEIVER_BIAS_TEXELS: f64 = 1.0;
const RECEIVER_BIAS_FLOOR_TEXELS: f64 = 0.15;
const NORMAL_OFFSET_TEXELS_RANGE: (f64, f64) = (0.0, 8.0);
const SOFTNESS_RANGE: (f64, f64) = (1.0, 2.5);
/// The texels at a window's edge left unread, which keep the blur's taps inside it.
const UV_INSET_TEXELS: f64 = 4.0;
pub const MAP_RESOLUTION_RANGE: (u32, u32) = (256, 4096);
const COVERAGE_METERS_RANGE: (f64, f64) = (5.0, 1_000_000.0);
/// Where a window's fade starts, as a share of its radius.
const FADE_START_SHARE: f64 = 0.75;
/// The points taken along each edge of the view to find the ground it sees.
const FOOTPRINT_SAMPLES_PER_EDGE: usize = 4;

/// The bytes of the shaders' `Shadow` (`shadow.wgsl`) and of a window in it.
pub const SHADOW_BYTES: usize = 288;
const WINDOW_BYTES: usize = 112;

/// What a frame's shadows are resolved from.
pub struct ShadowInput<'a> {
    pub shadows: &'a ShadowSettings,
    /// The direction toward the sun (`scene.light.direction`).
    pub light_direction: [f32; 3],
    pub surface: SurfaceMode,
    /// The CPU camera's matrix and eye, in render world units.
    pub projection_view: Mat4,
    pub eye: [f64; 3],
    pub center_world_mercator: [f64; 2],
    pub flat_render_pan: [f64; 2],
    pub render_map_size: f64,
    /// The zoom the eye sees, which the strength and the coverages are read at.
    pub zoom: f64,
    /// How far the ground falls and rises about the plane, in world units:
    /// the relief's heights, `None` on the plane.
    pub ground_heights: Option<(f64, f64)>,
    /// The long edge of what is drawn to, in pixels: the shadow map is no
    /// finer than it asks for. `None` leaves the map as requested.
    pub drawable_long_edge: Option<u32>,
}

/// The room a kept fit has about what the camera sees, as a share of the
/// window's radius: a tenth of it to travel before the window is fitted
/// again, for texels up to a tenth coarser.
const RADIUS_MARGIN: f64 = 1.1;

/// The far window's caster hole (`CasterHole`) as a share of the radius
/// where the receivers start reading the far window (the near window's fade
/// start), less the longest shadow a caster of `max_caster_height_meters`
/// throws. The rest of the radius is the slack the camera spends before the
/// far window is drawn again: about half a zoom level in, or 30% of the
/// radius of travel.
const FAR_CASTER_HOLE_SHARE: f64 = 0.7;

/// A disc of the ground, in flat world xy, inside which no receiver reads
/// the far window: the casters whose whole shadow falls in it are left out
/// of the far window's pass (the web's `ShadowCasterHole`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CasterHole {
    pub center: [f64; 2],
    pub radius: f64,
    /// The height in world units allowed for when the radius was reduced by
    /// the longest shadow: something taller may throw past the disc.
    pub max_caster_height: f64,
}

impl CasterHole {
    /// Whether the rectangle lies wholly inside: its farthest corner does.
    pub fn holds(&self, minimum: [f64; 2], maximum: [f64; 2]) -> bool {
        let farthest = |axis: usize| (minimum[axis] - self.center[axis]).abs().max((maximum[axis] - self.center[axis]).abs());
        farthest(0).hypot(farthest(1)) <= self.radius
    }
}

/// A window of the light as the shaders sample it (`ShadowCascade`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadowWindow {
    /// The light's projection and view: what the casters are drawn by.
    pub light_projection_view: Mat4,
    world_to_shadow_texture: Mat4,
    tent_spread: f64,
    fade_start_distance: f64,
    depth_bias: f64,
    fade_end_distance: f64,
    uv_inset: f64,
    normal_offset_world: f64,
    texel_size_uv: f64,
}

/// The shadows of a frame.
#[derive(Debug, Clone, PartialEq)]
pub struct ShadowFrame {
    pub near: ShadowWindow,
    /// The far window, when its coverage reaches past the near one's.
    pub far: Option<ShadowWindow>,
    /// The casters the far window is drawn without, `None` for one drawn whole.
    pub far_hole: Option<CasterHole>,
    /// The side of each window's map, in texels.
    pub map_resolution: u32,
    /// The name of each window's fit: a map drawn under a name is right
    /// for every frame of that name, while what casts and the map stay.
    pub fits: [u64; 2],
    /// The direction the shadows are cast along (`projection_direction`):
    /// what a silhouette on the ground lies along.
    pub projection_direction: [f64; 3],
    /// World units per metre on the ground at the frame's centre.
    pub units_per_meter: f64,
    /// The share of the soft shadow in the ground's mask.
    pub ground_softness: f64,
    /// The ground shade's window, on the plane without relief, `None` with the shade off.
    pub shade: Option<crate::ground_shade::GroundShadeWindow>,
    eye: [f64; 3],
    strength: f64,
    /// The sun itself, what the materials are lit by.
    light_direction: [f64; 3],
    tint: [f64; 3],
}

struct WindowSpec {
    radius: f64,
    max_caster_height: f64,
}

/// The window a frame asks for: a disc of `radius_meters` on the ground, with the tallest caster in world units.
fn window_spec(radius_meters: f64, units_per_meter: f64, max_caster_height_meters: f64) -> WindowSpec {
    let meters = if radius_meters.is_finite() { radius_meters.clamp(COVERAGE_METERS_RANGE.0, COVERAGE_METERS_RANGE.1) } else { COVERAGE_METERS_RANGE.0 };
    let radius = meters * units_per_meter;
    let limit = max_caster_height_meters.clamp(MAX_CASTER_HEIGHT_RANGE.0, MAX_CASTER_HEIGHT_RANGE.1);
    WindowSpec { radius, max_caster_height: (limit * units_per_meter).min(MAX_CASTER_HEIGHT_WINDOW_RADII * radius) }
}

/// One point of the view on the ground, held inside the disc of `max_distance` around the camera.
fn ground_point(ndc: [f64; 2], inverse: &Mat4, camera_ground: [f64; 2], max_distance: f64) -> Option<[f64; 2]> {
    let m = inverse;
    let unproject = |depth: f64| {
        let at = |row: usize| m[row] * ndc[0] + m[4 + row] * ndc[1] + m[8 + row] * depth + m[12 + row];
        let w = at(3);
        (w.abs() > 1e-9).then(|| [at(0) / w, at(1) / w, at(2) / w])
    };
    let (near, far) = (unproject(0.0)?, unproject(1.0)?);
    let (dx, dy, dz) = (far[0] - near[0], far[1] - near[1], far[2] - near[2]);
    let horizontal = dx.hypot(dy);
    if horizontal * horizontal <= 1e-20 || horizontal.is_nan() {
        return None;
    }
    // A ray over the horizon takes the disc's edge the way it was heading.
    let mut hit = [camera_ground[0] + dx / horizontal * max_distance, camera_ground[1] + dy / horizontal * max_distance];
    if dz.abs() > 1e-9 {
        let t = -near[2] / dz;
        if t > 0.0 && t <= 1.0 {
            hit = [near[0] + dx * t, near[1] + dy * t];
        }
    }
    let (ox, oy) = (hit[0] - camera_ground[0], hit[1] - camera_ground[1]);
    let distance = ox.hypot(oy);
    if distance > max_distance && distance > 1e-9 {
        hit = [camera_ground[0] + ox * (max_distance / distance), camera_ground[1] + oy * (max_distance / distance)];
    }
    (hit[0].is_finite() && hit[1].is_finite()).then_some(hit)
}

/// The ground the camera sees, in flat world XY: the edges of the view met
/// with the plane, every point no further than `max_distance` from the camera.
fn visible_ground_footprint(inverse: &Mat4, eye: [f64; 3], max_distance: f64) -> Vec<[f64; 2]> {
    if max_distance <= 0.0 || !max_distance.is_finite() {
        return Vec::new();
    }
    // Along the edges, not their corners alone: the far edge becomes an arc, whose extremes are between them.
    const CORNERS: [[f64; 2]; 4] = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    let mut points = Vec::with_capacity(4 * FOOTPRINT_SAMPLES_PER_EDGE);
    for (index, from) in CORNERS.iter().enumerate() {
        let to = CORNERS[(index + 1) % 4];
        for step in 0..FOOTPRINT_SAMPLES_PER_EDGE {
            let t = step as f64 / FOOTPRINT_SAMPLES_PER_EDGE as f64;
            let ndc = [from[0] + (to[0] - from[0]) * t, from[1] + (to[1] - from[1]) * t];
            points.extend(ground_point(ndc, inverse, [eye[0], eye[1]], max_distance));
        }
    }
    points
}

/// The least and the greatest of the receivers' x, y and depth in the
/// light's view: the footprint on the ground's lowest and lifted to the
/// tallest caster over its highest, `ground` the ground's heights about the
/// plane, `(0, 0)` without the relief.
fn extremes(footprint: &[[f64; 2]], max_caster_height: f64, ground: (f64, f64), light_view: &Mat4) -> Option<[(f64, f64); 3]> {
    if footprint.is_empty() || max_caster_height <= 0.0 || !max_caster_height.is_finite() {
        return None;
    }
    let mut ranges = [(f64::INFINITY, f64::NEG_INFINITY); 3];
    let m = light_view;
    for point in footprint {
        for z in [ground.0, ground.1 + max_caster_height] {
            let at = |row: usize| m[row] * point[0] + m[4 + row] * point[1] + m[8 + row] * z + m[12 + row];
            for (range, value) in ranges.iter_mut().zip([at(0), at(1), -at(2)]) {
                *range = (range.0.min(value), range.1.max(value));
            }
        }
    }
    let [x, y, depth] = ranges;
    let is_wide = x.1 - x.0 > 1e-6 && y.1 - y.0 > 1e-6;
    (is_wide && [x.0, x.1, y.0, y.1, depth.0, depth.1].iter().all(|value| value.is_finite())).then_some(ranges)
}

/// The least and the greatest depth of the ground and of what stands on it
/// under a whole window, the square of `extent` about `center` in the
/// light's view: at the square's corners, on the ground's lowest and at the
/// tallest caster over its highest.
fn square_depths(center: [f64; 2], extent: f64, max_caster_height: f64, ground: (f64, f64), light_view: &Mat4) -> Option<(f64, f64)> {
    let world = matrix::inverted(light_view)?;
    // How far a point sinks for each unit further from the light.
    let fall = world[10];
    let half = extent * 0.5;
    let mut depths = (f64::INFINITY, f64::NEG_INFINITY);
    for (x, y) in [(-half, -half), (half, -half), (half, half), (-half, half)] {
        let height_at_no_depth = world[2] * (center[0] + x) + world[6] * (center[1] + y) + world[14];
        for height in [ground.0, ground.1 + max_caster_height] {
            let depth = (height_at_no_depth - height) / fall;
            depths = (depths.0.min(depth), depths.1.max(depth));
        }
    }
    (depths.0.is_finite() && depths.1.is_finite()).then_some(depths)
}

/// The orthographic matrix with the depth in 0...1, as Metal's and Vulkan's.
fn orthographic(left: f64, right: f64, bottom: f64, top: f64, near: f64, far: f64) -> Mat4 {
    let (width, height, depth) = (right - left, top - bottom, far - near);
    let mut out = [0.0; 16];
    out[0] = 2.0 / width;
    out[5] = 2.0 / height;
    out[10] = -1.0 / depth;
    out[12] = -(right + left) / width;
    out[13] = -(top + bottom) / height;
    out[14] = -near / depth;
    out[15] = 1.0;
    out
}

/// One window's part of a frame: its disc and the ground the camera sees in it.
struct WindowInputs {
    spec: WindowSpec,
    footprint: Vec<[f64; 2]>,
}

/// What the windows of a frame are fitted from, resolved once.
struct FitInputs {
    /// The sun itself.
    sun: [f64; 3],
    /// The direction the shadows are cast along.
    light: [f64; 3],
    units_per_meter: f64,
    ground_softness: f64,
    shade: Option<crate::ground_shade::GroundShadeWindow>,
    light_view: Mat4,
    eye: [f64; 3],
    map_resolution: u32,
    windows: [Option<WindowInputs>; 2],
    normal_offset_texels: f64,
    softness: f64,
    /// How the pan reads along the light's axes: x, y and depth.
    pan: [f64; 3],
    /// The pan itself, in world xy.
    pan_shift: [f64; 2],
    strength: f64,
    tint: [f64; 3],
    /// How far the ground falls and rises about the plane, the plane among them.
    ground: (f64, f64),
}

/// A fitted window in the coordinates that move with the map, which a fit
/// outlives its frame in, with the light and the map's side it is right for.
#[derive(Debug, Clone, Copy, PartialEq)]
struct AnchoredFit {
    light: [f64; 3],
    map_resolution: u32,
    center: [f64; 2],
    /// The side of the square, in steps of the square root of two.
    extent: f64,
    /// The near and the far plane, the casters' reach and the slack in them.
    depth: (f64, f64),
}

/// The room a fit of `margin` keeps on every side, in world units: none for an exact one.
fn travel_padding(radius: f64, margin: f64) -> f64 {
    (margin - 1.0).max(0.0) * radius
}

impl FitInputs {
    /// The frame's inputs, `None` when it has no shadows: off the flat map,
    /// with the shadows off or of no strength at the zoom, or under a sun too low.
    fn new(input: &ShadowInput) -> Option<FitInputs> {
        let shadows = input.shadows;
        let strength = shadows.strength.value_f64(input.zoom).clamp(0.0, 1.0);
        // Not a number counts as none.
        if input.surface != SurfaceMode::Flat || !shadows.is_enabled || strength <= 0.0 || strength.is_nan() {
            return None;
        }
        let requested = input.light_direction.map(f64::from);
        let length = requested.iter().map(|value| value * value).sum::<f64>().sqrt();
        if length * length <= 1e-8 || !length.is_finite() {
            return None;
        }
        let sun = requested.map(|value| value / length);
        if sun[2] <= MINIMUM_LIGHT_DIRECTION_Z {
            return None;
        }
        let light = projection_direction(sun, shadows.maximum_reach);
        let contrast = low_sun_contrast(sun[2]);
        let eye = input.eye;
        let camera_distance = eye.iter().map(|value| value * value).sum::<f64>().sqrt();
        if camera_distance <= 1e-4 || !camera_distance.is_finite() {
            return None;
        }
        let latitude = map_geo::projection::latitude_from_normalized_world_y(input.center_world_mercator[1]);
        let units_per_meter = map_geo::projection::world_units_per_meter(latitude, input.render_map_size);
        if units_per_meter <= 0.0 || !units_per_meter.is_finite() {
            return None;
        }
        // From the world's origin: the view is the light's alone, so what stays
        // where it is keeps its place in it from frame to frame, for the snap.
        let up = if light[2].abs() > 0.99 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] };
        let light_view = matrix::look_at(light, [0.0; 3], up);
        let near_spec = window_spec(shadows.near_coverage_meters.value_f64(input.zoom), units_per_meter, shadows.max_caster_height_meters);
        let far_spec = window_spec(shadows.far_coverage_meters.value_f64(input.zoom), units_per_meter, shadows.max_caster_height_meters);
        let half_map = input.render_map_size * 0.5;
        let (pan_x, pan_y) = (input.flat_render_pan[0] * half_map, -input.flat_render_pan[1] * half_map);
        let along = |row: usize| light_view[row] * pan_x + light_view[4 + row] * pan_y;
        let inverse = matrix::inverted(&input.projection_view)?;
        let window = |spec: WindowSpec| {
            let footprint = visible_ground_footprint(&inverse, eye, spec.radius);
            (!footprint.is_empty()).then_some(WindowInputs { spec, footprint })
        };
        // The far window is worth its map when its fade starts where the near one ends, or beyond.
        let reaches = far_spec.radius * FADE_START_SHARE >= near_spec.radius;
        let near = window(near_spec)?;
        let map_resolution = map_resolution(shadows.map_resolution, input.drawable_long_edge);
        // The shade is the plane's: none over a relief.
        let shade = if input.ground_heights.is_none() { crate::ground_shade::window(shadows, eye, input.flat_render_pan, input.render_map_size, units_per_meter, map_resolution) } else { None };
        Some(FitInputs {
            shade,
            sun,
            light,
            units_per_meter,
            ground_softness: if shadows.ground_softness.is_finite() { shadows.ground_softness.clamp(0.0, 1.0) } else { 0.0 },
            light_view,
            eye,
            map_resolution,
            windows: [Some(near), reaches.then(|| window(far_spec)).flatten()],
            normal_offset_texels: shadows.normal_offset_texels.clamp(NORMAL_OFFSET_TEXELS_RANGE.0, NORMAL_OFFSET_TEXELS_RANGE.1),
            softness: shadows.softness.value_f64(input.zoom).clamp(SOFTNESS_RANGE.0, SOFTNESS_RANGE.1),
            // The depth is the view's z turned about.
            pan: [along(0), along(1), -along(2)],
            pan_shift: [pan_x, pan_y],
            strength: strength * contrast,
            // The tint darkens a surface itself, so it eases out with the strength.
            tint: shadows.tint.value_f64(input.zoom).map(|value| 1.0 - contrast * (1.0 - value.clamp(0.0, 1.0))),
            ground: input.ground_heights.map_or((0.0, 0.0), |(low, high)| (low.min(0.0), high.max(0.0))),
        })
    }

    /// One window fitted to its footprint with the room of `margin` about
    /// it (1 for none), `None` for a window the frame has not got.
    fn fit(&self, slot: usize, margin: f64) -> Option<AnchoredFit> {
        let window = self.windows[slot].as_ref()?;
        let spec = &window.spec;
        let inflated: Vec<[f64; 2]> = window.footprint.iter().map(|point| [self.eye[0] + (point[0] - self.eye[0]) * margin, self.eye[1] + (point[1] - self.eye[1]) * margin]).collect();
        let [x, y, depth] = extremes(&inflated, spec.max_caster_height, self.ground, &self.light_view)?;
        // The planes take the footprint as it is in too: grown about the
        // camera, its point nearest the light may move away from it.
        let [_, _, exact] = extremes(&window.footprint, spec.max_caster_height, self.ground, &self.light_view)?;
        let depth = (depth.0.min(exact.0), depth.1.max(exact.1));
        // The room on every side: grown about the camera alone a footprint
        // has almost none across the view beside the camera, and a turn of
        // a fraction of a degree would leave the window.
        let pad = travel_padding(spec.radius, margin);
        let (x, y) = ((x.0 - pad, x.1 + pad), (y.0 - pad, y.1 + pad));
        let resolution = f64::from(self.map_resolution);
        // A square whose side takes steps of the square root of two, with
        // room for the two insets of four texels and a texel for the centre's snap.
        let needed = (x.1 - x.0).max(y.1 - y.0) * (1.0 + 10.0 / resolution);
        if needed <= 0.0 || !needed.is_finite() {
            return None;
        }
        let extent = 2f64.powf((needed.log2() * 2.0).ceil() / 2.0);
        let texel = extent / resolution;
        // The centre on whole texels in the coordinates that move with the map.
        let snapped = |range: (f64, f64), pan: f64| (((range.0 + range.1) * 0.5 - pan) / texel).round() * texel;
        // The planes keep the room too: a zoom changes the casters' height
        // in world units and a tilt the footprint's depths every frame.
        let center = [snapped(x, self.pan[0]), snapped(y, self.pan[1])];
        // The depth holds for the whole square and not for what the camera
        // sees in it alone, so moving inside the square never asks for another fit.
        let square = square_depths([center[0] + self.pan[0], center[1] + self.pan[1]], extent, spec.max_caster_height, self.ground, &self.light_view)?;
        let near = depth.0.min(square.0) - spec.max_caster_height / self.light[2] - pad;
        let far = depth.1.max(square.1) + (2.0 * texel).max(0.01) + pad;
        Some(AnchoredFit { light: self.light, map_resolution: self.map_resolution, center, extent, depth: (near - self.pan[2], far - self.pan[2]) })
    }

    /// Whether a kept fit still serves the frame: the same light and map,
    /// what the camera sees inside the window with the inset its blur
    /// needs, and the window no coarser than a new fit by more than a step.
    fn is_covered_by(&self, fit: &AnchoredFit, slot: usize, margin: f64) -> bool {
        let Some(window) = &self.windows[slot] else { return false };
        if fit.light != self.light || fit.map_resolution != self.map_resolution {
            return false;
        }
        let spec = &window.spec;
        let Some([x, y, depth]) = extremes(&window.footprint, spec.max_caster_height, self.ground, &self.light_view) else { return false };
        let resolution = f64::from(fit.map_resolution);
        let usable = fit.extent * 0.5 - (UV_INSET_TEXELS + 1.0) * fit.extent / resolution;
        let center = [fit.center[0] + self.pan[0], fit.center[1] + self.pan[1]];
        if x.0 < center[0] - usable || x.1 > center[0] + usable || y.0 < center[1] - usable || y.1 > center[1] + usable {
            return false;
        }
        let (near, far) = (fit.depth.0 + self.pan[2], fit.depth.1 + self.pan[2]);
        // The planes went into the map's coordinates and back: a fit covers
        // its own frame within that rounding.
        let slack = 1e-9 * near.abs().max(far.abs()).max(1.0);
        if depth.0 - spec.max_caster_height / self.light[2] < near - slack || depth.1 > far + slack {
            return false;
        }
        let needed = ((x.1 - x.0).max(y.1 - y.0) * margin + 2.0 * travel_padding(spec.radius, margin)) * (1.0 + 10.0 / resolution);
        fit.extent <= needed * std::f64::consts::SQRT_2 * 1.001
    }

    /// A fit as the frame's window, under the frame's pan.
    fn window(&self, fit: &AnchoredFit, spec: &WindowSpec) -> Option<ShadowWindow> {
        if fit.light != self.light || fit.map_resolution != self.map_resolution {
            return None;
        }
        let resolution = f64::from(fit.map_resolution);
        let texel = fit.extent / resolution;
        let (center_x, center_y) = (fit.center[0] + self.pan[0], fit.center[1] + self.pan[1]);
        let (near, far) = (fit.depth.0 + self.pan[2], fit.depth.1 + self.pan[2]);
        let half = fit.extent * 0.5;
        let light_projection_view = matrix::multiply(&orthographic(center_x - half, center_x + half, center_y - half, center_y + half, near, far), &self.light_view);
        // To the map: u = 0.5x + 0.5, v = -0.5y + 0.5, the texture's first row at the top, the depth as it is.
        let uv_bias = [0.5, 0.0, 0.0, 0.0, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.5, 0.0, 1.0];
        // The bias as a share of the window's depth, by the steeper of the two slopes the light makes with the ground.
        let slope = self.light[0].hypot(self.light[1]) / self.light[2];
        let steepest = slope.max(1.0 / slope.max(1e-3));
        let depth_bias = (RECEIVER_BIAS_TEXELS * steepest.min(2.0) + RECEIVER_BIAS_FLOOR_TEXELS) * texel / (far - near).max(1e-6);
        Some(ShadowWindow {
            light_projection_view,
            world_to_shadow_texture: matrix::multiply(&uv_bias, &light_projection_view),
            tent_spread: self.softness,
            fade_start_distance: spec.radius * FADE_START_SHARE,
            depth_bias,
            fade_end_distance: spec.radius,
            uv_inset: UV_INSET_TEXELS / resolution,
            normal_offset_world: self.normal_offset_texels * texel,
            texel_size_uv: 1.0 / resolution,
        })
    }

    /// Where the camera stands over the ground, in the coordinates that move with the map.
    fn anchored_camera(&self) -> [f64; 2] {
        [self.eye[0] - self.pan_shift[0], self.eye[1] - self.pan_shift[1]]
    }

    /// The far window's hole for this frame, in the coordinates that move
    /// with the map: a disc about the camera's ground point. `None` without
    /// a far window, or when nothing is left of the disc.
    fn far_caster_hole(&self) -> Option<CasterHole> {
        let (near, far) = (self.windows[0].as_ref()?, self.windows[1].as_ref()?);
        let longest_shadow = far.spec.max_caster_height * self.light[0].hypot(self.light[1]) / self.light[2];
        let radius = near.spec.radius * FADE_START_SHARE * FAR_CASTER_HOLE_SHARE - longest_shadow;
        (radius > 0.0 && radius.is_finite()).then(|| CasterHole { center: self.anchored_camera(), radius, max_caster_height: far.spec.max_caster_height })
    }

    /// Whether this frame's receivers read the near window alone over the whole of a kept hole.
    fn is_served_by(&self, hole: &CasterHole) -> bool {
        let Some(near) = &self.windows[0] else { return false };
        let camera = self.anchored_camera();
        (camera[0] - hole.center[0]).hypot(camera[1] - hole.center[1]) + hole.radius <= near.spec.radius * FADE_START_SHARE
    }

    /// The frame's shadows of the windows' fits, the near one's needed.
    fn frame(&self, fits: &[Option<AnchoredFit>; 2], names: [u64; 2]) -> Option<ShadowFrame> {
        let window = |slot: usize| self.window(fits[slot].as_ref()?, &self.windows[slot].as_ref()?.spec);
        Some(ShadowFrame { near: window(0)?, far: window(1), far_hole: None, map_resolution: self.map_resolution, fits: names, projection_direction: self.light, units_per_meter: self.units_per_meter, ground_softness: self.ground_softness, shade: self.shade, eye: self.eye, strength: self.strength, light_direction: self.sun, tint: self.tint })
    }
}

/// The frame's shadows fitted to the frame alone, `None` when it has none.
#[cfg(test)]
fn resolve(input: &ShadowInput) -> Option<ShadowFrame> {
    let inputs = FitInputs::new(input)?;
    inputs.frame(&[inputs.fit(0, 1.0), inputs.fit(1, 1.0)], [0; 2])
}

/// The light's windows kept from frame to frame (`ShadowMapReuseController`).
/// Each window is fitted and named on its own: the near one follows the
/// camera closely and is fitted often, the far one is wide and seldom is.
///
/// The far window leaves out the casters whose whole shadow falls where the
/// receivers read the near window alone (`FAR_CASTER_HOLE_SHARE`). The hole
/// is part of what a window's name stands for: it is kept with the fit, and
/// when the camera's near disc no longer holds it the window takes another
/// hole and another name, so its map is drawn anew.
#[derive(Debug, Default)]
pub struct ShadowWindows {
    fits: [Option<AnchoredFit>; 2],
    names: [u64; 2],
    /// The hole of the far window's name, in the coordinates that move with the map.
    far_hole: Option<CasterHole>,
    /// Whether the last frame put the far window's fit off.
    far_put_off: bool,
    /// The size of the flat world the kept fits are measured in.
    render_map_size: f64,
}

impl ShadowWindows {
    /// The frame's shadows, `None` when it has none: each window by its
    /// kept fit while that covers the frame, by a new one otherwise.
    pub fn resolve(&mut self, input: &ShadowInput) -> Option<ShadowFrame> {
        // The flat world's units double at every whole zoom, and a fit is
        // kept in them: across the step no kept fit means anything.
        if self.render_map_size != input.render_map_size {
            self.render_map_size = input.render_map_size;
            self.fits = [None; 2];
            self.far_put_off = false;
        }
        let inputs = FitInputs::new(input)?;
        let (mut near_fitted, mut far_put_off) = (false, false);
        let far_name = self.names[1];
        for slot in 0..2 {
            if inputs.windows[slot].is_none() {
                self.fits[slot] = None;
                continue;
            }
            if self.fits[slot].is_some_and(|fit| inputs.is_covered_by(&fit, slot, RADIUS_MARGIN)) {
                continue;
            }
            // Both windows left on one frame, as under a turning camera: the
            // near one is fitted now and the far one on the next frame, so
            // no frame draws both maps anew. The far window lies past the
            // near one's fade, where a frame of a window a little short
            // does not show. Never twice running.
            if slot == 1 && near_fitted && self.fits[1].is_some() && !self.far_put_off {
                far_put_off = true;
                continue;
            }
            self.fits[slot] = inputs.fit(slot, RADIUS_MARGIN);
            if self.fits[slot].is_none() {
                continue;
            }
            self.names[slot] += 1;
            near_fitted |= slot == 0;
        }
        self.far_put_off = far_put_off;
        let is_broken = self.far_hole.is_some_and(|hole| !inputs.is_served_by(&hole));
        if self.fits[1].is_none() {
            self.far_hole = None;
        } else if self.names[1] != far_name {
            self.far_hole = inputs.far_caster_hole();
        } else if is_broken {
            self.far_hole = inputs.far_caster_hole();
            self.names[1] += 1;
        }
        let mut frame = inputs.frame(&self.fits, self.names)?;
        frame.far_hole = self.far_hole.map(|hole| CasterHole { center: [hole.center[0] + inputs.pan_shift[0], hole.center[1] + inputs.pan_shift[1]], ..hole });
        Some(frame)
    }
}

fn put(bytes: &mut [u8], offset: usize, values: &[f64]) {
    for (index, value) in values.iter().enumerate() {
        bytes[offset + index * 4..offset + index * 4 + 4].copy_from_slice(&(*value as f32).to_ne_bytes());
    }
}

impl ShadowWindow {
    fn write(&self, bytes: &mut [u8]) {
        put(bytes, 0, &self.world_to_shadow_texture);
        put(bytes, 64, &[self.tent_spread, self.fade_start_distance, self.depth_bias, self.fade_end_distance]);
        put(bytes, 80, &[self.uv_inset, self.uv_inset, 1.0 - self.uv_inset, 1.0 - self.uv_inset, self.normal_offset_world, 0.0, self.texel_size_uv, self.texel_size_uv]);
    }
}

/// A window no point is in: its rectangle is empty.
fn write_no_window(bytes: &mut [u8]) {
    put(bytes, 0, &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
    put(bytes, 64, &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0, -1.0, -1.0]);
}

impl ShadowFrame {
    /// The shaders' `Shadow`.
    pub fn uniform(&self) -> [u8; SHADOW_BYTES] {
        let mut bytes = [0; SHADOW_BYTES];
        self.near.write(&mut bytes[..WINDOW_BYTES]);
        match &self.far {
            Some(far) => far.write(&mut bytes[WINDOW_BYTES..2 * WINDOW_BYTES]),
            None => write_no_window(&mut bytes[WINDOW_BYTES..2 * WINDOW_BYTES]),
        }
        put(&mut bytes, 224, &[self.eye[0], self.eye[1], self.eye[2], self.strength]);
        put(&mut bytes, 240, &[self.light_direction[0], self.light_direction[1], self.light_direction[2], 0.0]);
        put(&mut bytes, 256, &[self.tint[0], self.tint[1], self.tint[2], 0.0]);
        // The footprints are discs around the camera, the only edges of a window the eye reaches: the fades are measured from it.
        put(&mut bytes, 272, &[self.eye[0], self.eye[1]]);
        bytes
    }
}

/// The shaders' `Shadow` of a frame without shadows: no strength, no window.
pub fn no_shadows() -> [u8; SHADOW_BYTES] {
    let mut bytes = [0; SHADOW_BYTES];
    write_no_window(&mut bytes[..WINDOW_BYTES]);
    write_no_window(&mut bytes[WINDOW_BYTES..2 * WINDOW_BYTES]);
    put(&mut bytes, 240, &[0.0, 0.0, 1.0, 0.0]);
    put(&mut bytes, 256, &[1.0, 1.0, 1.0, 0.0]);
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    const ZOOM: f64 = 16.0;
    const MAP_SIZE: f64 = 2.0 * std::f64::consts::PI * 0.14 * 65536.0;

    fn projection_view(eye: [f64; 3]) -> Mat4 {
        let distance = eye.iter().map(|value| value * value).sum::<f64>().sqrt();
        let up = if (eye[2] / distance).abs() > 0.99 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] };
        matrix::multiply(&matrix::perspective(0.9, 1.5, distance * 0.01, distance * 40.0), &matrix::look_at(eye, [0.0; 3], up))
    }

    fn eye(pitch: f64, bearing: f64, distance: f64) -> [f64; 3] {
        [bearing.sin() * pitch.sin() * distance, -bearing.cos() * pitch.sin() * distance, pitch.cos() * distance]
    }

    fn input<'a>(shadows: &'a ShadowSettings, light: [f32; 3], eye: [f64; 3], surface: SurfaceMode, zoom: f64) -> ShadowInput<'a> {
        ShadowInput { shadows, light_direction: light, surface, projection_view: projection_view(eye), eye, center_world_mercator: [0.5, 0.5], flat_render_pan: [0.312, -0.144], render_map_size: MAP_SIZE, zoom, ground_heights: None, drawable_long_edge: None }
    }

    fn project(m: &Mat4, point: [f64; 3]) -> [f64; 3] {
        let at = |row: usize| m[row] * point[0] + m[4 + row] * point[1] + m[8 + row] * point[2] + m[12 + row];
        [at(0) / at(3), at(1) / at(3), at(2) / at(3)]
    }

    fn day() -> (ShadowSettings, [f32; 3]) {
        let scene = crate::settings::day().scene;
        (scene.shadows, scene.light.direction)
    }

    #[test]
    fn there_are_no_shadows_off_the_plane_below_their_zoom_or_under_a_low_sun() {
        let (shadows, light) = day();
        let eye = [0.2, -0.35, 0.7];
        assert!(resolve(&input(&shadows, light, eye, SurfaceMode::Flat, ZOOM)).is_some());
        assert!(resolve(&input(&shadows, light, eye, SurfaceMode::Spherical, ZOOM)).is_none());
        // The day's shadows come in between zoom 12.5 and 13, whole where the buildings begin to stand.
        assert!(resolve(&input(&shadows, light, eye, SurfaceMode::Flat, 12.5)).is_none());
        let at_thirteen = resolve(&input(&shadows, light, eye, SurfaceMode::Flat, 13.0)).expect("shadows where the buildings begin");
        assert!((at_thirteen.strength - 0.22).abs() < 1e-6, "{}", at_thirteen.strength);
        assert!(resolve(&input(&ShadowSettings { is_enabled: false, ..shadows.clone() }, light, eye, SurfaceMode::Flat, ZOOM)).is_none());
        for low in [[1.0, 1.0, 0.01], [0.3, 0.3, -1.0], [0.0, 0.0, 0.0]] {
            assert!(resolve(&input(&shadows, low, eye, SurfaceMode::Flat, ZOOM)).is_none());
        }
        let coarse = ShadowSettings { map_resolution: 16.0, ..shadows.clone() };
        assert_eq!(resolve(&input(&coarse, light, eye, SurfaceMode::Flat, ZOOM)).unwrap().map_resolution, 256);
    }

    /// The ground the camera sees and what casts on it stay inside each window, whatever the camera and the sun.
    #[test]
    fn the_visible_ground_and_its_casters_are_inside_the_windows() {
        let (shadows, _) = day();
        let latitude = map_geo::projection::latitude_from_normalized_world_y(0.5);
        let units_per_meter = map_geo::projection::world_units_per_meter(latitude, MAP_SIZE);
        let mut seed = 0x5ad0_11fe_u64;
        let mut random = move |from: f64, to: f64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            from + (to - from) * ((seed >> 11) as f64 / (1u64 << 53) as f64)
        };
        for _ in 0..30 {
            let eye = eye(random(0.0, 75f64.to_radians()), random(0.0, std::f64::consts::TAU), random(0.5, 1.0));
            let light = [random(-1.0, 1.0) as f32, random(-1.0, 1.0) as f32, random(0.15, 1.2) as f32];
            let frame = resolve(&input(&shadows, light, eye, SurfaceMode::Flat, ZOOM)).unwrap();
            // A low sun casts along the reach-limited projection, also used by the mask.
            let toward = frame.projection_direction;
            let inverse = matrix::inverted(&projection_view(eye)).unwrap();
            let windows = [(Some(frame.near), &shadows.near_coverage_meters), (frame.far, &shadows.far_coverage_meters)];
            for (window, coverage) in windows {
                let Some(window) = window else { continue };
                let spec = window_spec(coverage.value_f64(ZOOM), units_per_meter, shadows.max_caster_height_meters);
                let footprint = visible_ground_footprint(&inverse, eye, spec.radius);
                assert!(!footprint.is_empty());
                for point in footprint {
                    for z in [0.0, spec.max_caster_height] {
                        let ndc = project(&window.light_projection_view, [point[0], point[1], z]);
                        assert!(ndc[0].abs() <= 1.001 && ndc[1].abs() <= 1.001 && (-0.001..=1.001).contains(&ndc[2]), "{ndc:?}");
                    }
                    let lift = spec.max_caster_height / toward[2];
                    let caster = [point[0] + toward[0] * lift, point[1] + toward[1] * lift, toward[2] * lift];
                    assert!(project(&window.light_projection_view, caster)[2] >= -0.001);
                }
            }
        }
    }

    /// A pan of whole texels moves the window with the map: a point of the map keeps its texel.
    #[test]
    fn the_windows_centre_lies_on_whole_texels_of_the_map() {
        let (shadows, light) = day();
        let eye = [0.2, -0.35, 0.7];
        let frame = resolve(&input(&shadows, light, eye, SurfaceMode::Flat, ZOOM)).unwrap();
        let m = frame.near.world_to_shadow_texture;
        // The world's point the pan moved from the origin, which the snap is measured from.
        let half = MAP_SIZE * 0.5;
        let anchor = project(&m, [0.312 * half, 0.144 * half, 0.0]);
        let texels = [anchor[0] * f64::from(frame.map_resolution), anchor[1] * f64::from(frame.map_resolution)];
        // The centre is whole texels from it and half a map from the map's corner, an even count of texels.
        for value in texels {
            assert!((value - value.round()).abs() < 1e-6, "{texels:?}");
        }
    }

    /// A camera that travels a little reads the windows it has, and one
    /// that travels far is given new ones, which cover what it sees either way.
    #[test]
    fn a_window_is_kept_while_the_camera_stays_inside_it() {
        let (shadows, light) = day();
        let half = MAP_SIZE * 0.5;
        let mut windows = ShadowWindows::default();
        let mut frame_at = |pan: [f64; 2], bearing: f64, far_is_fitted: bool| {
            let eye = eye(0.9, bearing, 0.8);
            let input = ShadowInput { flat_render_pan: pan, ..input(&shadows, light, eye, SurfaceMode::Flat, ZOOM) };
            let frame = windows.resolve(&input).unwrap();
            let inputs = FitInputs::new(&input).unwrap();
            for (window, of_frame) in inputs.windows.iter().zip([Some(frame.near), frame.far.filter(|_| far_is_fitted)]) {
                let (Some(window), Some(of_frame)) = (window, of_frame) else { continue };
                for point in &window.footprint {
                    let ndc = project(&of_frame.light_projection_view, [point[0], point[1], 0.0]);
                    assert!(ndc[0].abs() <= 1.0 && ndc[1].abs() <= 1.0 && (0.0..=1.0).contains(&ndc[2]), "{ndc:?}");
                }
            }
            frame
        };
        let first = frame_at([0.312, -0.144], 0.3, true);
        // A step of a hundredth of the near window's radius, and a small turn.
        let step = first.near.fade_end_distance * 0.01 / half;
        let second = frame_at([0.312 + step, -0.144], 0.31, true);
        assert_eq!(second.fits, first.fits);
        // The same window under the new pan: a point of the map keeps its texel and its depth.
        let moved = project(&second.near.world_to_shadow_texture, [step * half, 0.0, 0.0]);
        let was = project(&first.near.world_to_shadow_texture, [0.0; 3]);
        for (now, before) in moved.iter().zip(was) {
            assert!((now - before).abs() < 1e-9, "{moved:?} {was:?}");
        }
        // Two radii away the near window is another one.
        let far_step = first.near.fade_end_distance * 2.0 / half;
        let third = frame_at([0.312 + far_step, -0.144], 0.31, false);
        assert_ne!(third.fits[0], first.fits[0]);
        // The far window, left on the same frame, waits a frame for its turn,
        // but not with the hole it had: the camera reads it there now.
        assert_ne!(third.fits[1], first.fits[1]);
        let fourth = frame_at([0.312 + far_step, -0.144], 0.31, true);
        assert_eq!(fourth.fits[0], third.fits[0]);
        assert_ne!(fourth.fits[1], third.fits[1]);
    }

    /// The far window's hole stays where the map is, and serves while the near window alone is read over it.
    #[test]
    fn the_far_windows_caster_hole_is_glued_to_the_map() {
        let (mut shadows, light) = day();
        let latitude = map_geo::projection::latitude_from_normalized_world_y(0.5);
        let units_per_meter = map_geo::projection::world_units_per_meter(latitude, MAP_SIZE);
        let eye = [0.2, -0.35, 0.7];
        let distance = 0.8077_f64;
        let coverage = |distances: f64| serde_json::from_value::<ZoomCurve>(serde_json::json!(distances * distance / units_per_meter)).expect("a constant");
        (shadows.near_coverage_meters, shadows.far_coverage_meters) = (coverage(3.0), coverage(12.0));
        let mut windows = ShadowWindows::default();
        let first = windows.resolve(&input(&shadows, light, eye, SurfaceMode::Flat, ZOOM)).unwrap();
        let hole = first.far_hole.expect("a hole");
        assert!((hole.center[0] - eye[0]).abs() < 1e-9 && (hole.center[1] - eye[1]).abs() < 1e-9);
        assert!(hole.radius > 0.0 && hole.radius < 3.0 * distance * FADE_START_SHARE * FAR_CASTER_HOLE_SHARE);
        let step = 1e-6;
        let moved = windows.resolve(&ShadowInput { flat_render_pan: [0.312 + step, -0.144], ..input(&shadows, light, eye, SurfaceMode::Flat, ZOOM) }).unwrap();
        assert_eq!(moved.fits[1], first.fits[1]);
        assert!((moved.far_hole.unwrap().center[0] - hole.center[0] - step * MAP_SIZE * 0.5).abs() < 1e-9);
        // A near window of a third of the radius reads the far one over most of the hole.
        let smaller = ShadowSettings { near_coverage_meters: coverage(1.0), ..shadows.clone() };
        let shrunk = windows.resolve(&input(&smaller, light, eye, SurfaceMode::Flat, ZOOM)).unwrap();
        assert_ne!(shrunk.fits[1], first.fits[1]);
        assert!(shrunk.far_hole.is_none_or(|hole| hole.radius < distance * FADE_START_SHARE));
        assert_eq!(windows.resolve(&input(&smaller, light, eye, SurfaceMode::Flat, ZOOM)).unwrap().fits[1], shrunk.fits[1]);
    }

    #[test]
    fn the_uniform_is_laid_out_as_the_shaders_read_it() {
        let (shadows, light) = day();
        let frame = resolve(&input(&shadows, light, [0.2, -0.35, 0.7], SurfaceMode::Flat, ZOOM)).unwrap();
        let bytes = frame.uniform();
        let float = |offset: usize| f32::from_ne_bytes(bytes[offset..offset + 4].try_into().unwrap());
        assert_eq!(float(64), 1.5);
        assert!(float(68) > 0.0 && (float(68) / float(76) - 0.75).abs() < 1e-6);
        assert_eq!([float(80), float(88)], [4.0 / 4096.0, 1.0 - 4.0 / 4096.0]);
        assert_eq!(float(104), 1.0 / 4096.0);
        assert_eq!(frame.far.is_some(), float(112 + 80) < float(112 + 88));
        assert_eq!([float(224), float(228), float(232)], [0.2, -0.35, 0.7]);
        assert_eq!(float(236), 0.22);
        assert!((float(248) - 1.0 / (0.16f32 + 0.36 + 1.0).sqrt()).abs() < 1e-6);
        assert_eq!([float(256), float(260), float(264)], [0.88, 0.92, 1.0]);
        assert_eq!([float(272), float(276)], [0.2, -0.35]);
        let none = no_shadows();
        let float = |offset: usize| f32::from_ne_bytes(none[offset..offset + 4].try_into().unwrap());
        assert_eq!(float(236), 0.0);
        assert!(float(80) > float(88) && float(112 + 80) > float(112 + 88));
    }
}
