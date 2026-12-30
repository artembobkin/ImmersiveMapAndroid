// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Rain and snow over the flat map (`MapSettings::weather`), the port of
//! the Swift `WeatherEffect` and `WeatherPipeline`, by the core's
//! `weather.wgsl`: an animation of the post-processing.
//!
//! A sky tint and a field of drops or flakes in a single instanced strip
//! draw, over the finished world and under the labels and the pins.
//! Instance zero covers the sky and the ground, the other instances cover
//! only the particles' footprints. The camera moves the field once per new
//! view (`ParticleMotion`). On cached frames only the scene clock advances
//! it.
//!
//! The shader works in points with y down, before the perspective
//! division, and its vertex positions are turned with the screen like
//! every other shader's (`vulkan::turn`), so the uniform is built upright.
//! Of the camera's matrix only the x, y and w rows are read, which the
//! CPU's matrix and the one the GPU draws with share: the depths, which
//! differ between the two, are not.

use ash::vk;
use map_camera::{RenderCamera, SurfaceMode};
use map_geo::ease::smooth;

use crate::post_processing::effect::{PostProcessingDestination, PostProcessingEffect, PostProcessingEffectPlan, PostProcessingFrame, PostProcessingScene};
use crate::post_processing::pipeline_states::{PostProcessingBlend, PostProcessingState};
use crate::settings::{PostProcessingSettings, Weather};
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Buffer, Group, GroupLayout, Pipeline, Resource, VulkanError};

/// The bytes of `Weather` (weather.wgsl), seven vectors of four, pinned by the tests.
pub const WEATHER_BYTES: u64 = 112;

/// Keep even the longest streak offscreen when it wraps around the field, points.
pub const MARGIN: f32 = 24.0;
/// The field's near face, in clip w.
pub const NEAR_PLANE: f32 = 0.24;
/// The seconds after which the field repeats: each particle makes a whole number of trips in them.
pub const LOOP_SECONDS: f64 = 512.0;

/// The most particles of a draw, however large the picture.
pub const MAXIMUM_PARTICLES: f32 = 16_384.0;
/// The points of the field a particle of rain, and of snow, takes at full intensity.
const RAIN_AREA: f32 = 390.0;
const SNOW_AREA: f32 = 570.0;

/// How much of the weather a frame shows, 0 to 1 (the Swift
/// `WeatherEffect.visibility`). Rain, snow and their sky tint belong below
/// the cloud layer: they fade in over one zoom level after the globe has
/// fully unrolled, and show at every zoom of a map with the globe off.
pub fn visibility(scene: Option<&PostProcessingScene>) -> f32 {
    let Some(scene) = scene else { return 1.0 };
    if scene.surface != SurfaceMode::Flat {
        return 0.0;
    }
    if !scene.presentation.is_globe_enabled {
        return 1.0;
    }
    let start = scene.presentation.automatic_transition_start_zoom + scene.presentation.automatic_transition_span;
    smooth(scene.zoom - start) as f32
}

/// The frame's size in points, and the field round it: the frame with
/// its margins, and the depths from the near face to 1.
pub fn field_of(draw_size: (u32, u32), pixels_per_point: f64) -> ([f32; 2], [f32; 3]) {
    let scale = (pixels_per_point as f32).max(0.01);
    let size = [draw_size.0 as f32 / scale, draw_size.1 as f32 / scale];
    (size, [size[0] + 2.0 * MARGIN, size[1] + 2.0 * MARGIN, 1.0 - NEAR_PLANE])
}

/// How many drops or flakes a draw has. About a third of the volume
/// contributes visible particles, so the count keeps the same screen
/// density, with a cap for large exports.
pub fn particle_count(field: [f32; 3], intensity: f32, snow: bool) -> u32 {
    let area = field[0] * field[1];
    MAXIMUM_PARTICLES.min(3.0 * area * intensity / if snow { SNOW_AREA } else { RAIN_AREA }) as u32
}

/// The camera's matrix as the Swift engine holds it, in single floats: the columns of x and of z.
fn columns(scene: &PostProcessingScene) -> [[f32; 4]; 4] {
    std::array::from_fn(|column| std::array::from_fn(|row| scene.projection_view[column * 4 + row] as f32))
}

/// Gravity, wind and the camera's offset in the same coordinates: x and y
/// in points before the perspective division, z in clip w (the Swift
/// `WeatherPipeline.Projection`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeatherProjection {
    /// The way down, and how far the view is tilted from straight down, 0 to 1.
    pub down_and_tilt: [f32; 4],
    pub east: [f32; 3],
    /// How far the camera has carried the field, and the field's near face.
    pub offset_and_near: [f32; 4],
    pub inverse_field: [f32; 3],
}

impl WeatherProjection {
    pub fn new(scene: Option<&PostProcessingScene>, size: [f32; 2], field: [f32; 3], offset: [f32; 3]) -> WeatherProjection {
        let offset_and_near = [offset[0], offset[1], offset[2], NEAR_PLANE];
        let inverse_field = field.map(|side| 1.0 / side);
        // Convert the speed in points per second at unit depth to world
        // units, then the two clip axes back to points, y down.
        let inverse_focal_length = 2.0 * (RenderCamera::VERTICAL_FOV_RADIANS as f32 * 0.5).tan() / size[1];
        let scale = [size[0] * 0.5 * inverse_focal_length, -size[1] * 0.5 * inverse_focal_length, inverse_focal_length];
        let direction = |v: [f32; 4]| [v[0] * scale[0], v[1] * scale[1], v[3] * scale[2]];
        let Some(scene) = scene else { return WeatherProjection { down_and_tilt: [0.0, 1.0, 0.0, 1.0], east: [1.0, 0.0, 0.0], offset_and_near, inverse_field } };
        let columns = columns(scene);
        let down = columns[2].map(|value| -value);
        let tilt = (1.0 - down[3] * down[3]).max(0.0).sqrt();
        let [x, y, z] = direction(down);
        WeatherProjection { down_and_tilt: [x, y, z, tilt], east: direction(columns[0]), offset_and_near, inverse_field }
    }
}

/// Translation of the particle volume relative to the eye (the Swift
/// `ParticleMotion`). This belongs to one map, so the effect holds it.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ParticleMotion {
    /// The flat pan and the map's size in eye-to-target distances of the view before.
    previous: Option<([f64; 2], f64)>,
    phase: [f64; 3],
}

impl ParticleMotion {
    /// How far the field stands moved for this view, in the field's own units.
    pub fn offset(&mut self, scene: Option<&PostProcessingScene>, size: [f32; 2], field: [f32; 3]) -> [f32; 3] {
        let eye = scene.map(|scene| scene.eye.map(|value| value as f32));
        let (Some(scene), Some(eye)) = (scene.filter(|scene| scene.flat.render_map_size > 0.0), eye.filter(|eye| *eye != [0.0; 3])) else {
            *self = ParticleMotion::default();
            return [0.0; 3];
        };
        // Measure the map in eye-to-target distances. The map and the eye
        // rebase together at whole zooms, so their ratio stays continuous.
        let distance = (eye[0] * eye[0] + eye[1] * eye[1] + eye[2] * eye[2]).sqrt();
        let scale = scene.flat.render_map_size / f64::from(distance);
        let pan = scene.flat.pan;
        let standing = |phase: [f64; 3]| std::array::from_fn(|axis| phase[axis] as f32 * field[axis]);
        let Some(previous) = self.previous.replace((pan, scale)).filter(|previous| previous.0 != pan || previous.1 != scale) else {
            return standing(self.phase);
        };

        // Flat pan spans two units per world. Subtract in doubles before
        // scaling to street zoom, wrapping longitude and flipping Mercator y.
        let delta = [(pan[0] - previous.0[0]) * 0.5, (pan[1] - previous.0[1]) * 0.5];
        let stretch = (previous.1 * scale).sqrt();
        let moved = [(delta[0] - delta[0].round()) * stretch, -delta[1] * stretch];
        // Zoom moves the eye along the viewing axis. Log distances add to
        // the same travel regardless of how many frames the zoom takes.
        let dolly = (scale / previous.1).ln() as f32;
        let travel = [moved[0] as f32 + eye[0] * (dolly / distance), moved[1] as f32 + eye[1] * (dolly / distance), eye[2] * (dolly / distance)];
        let columns = columns(scene);
        let clip = |row: usize| columns[0][row] * travel[0] + columns[1][row] * travel[1] + columns[2][row] * travel[2];
        let shift = [clip(0) * size[0] * 0.5, -clip(1) * size[1] * 0.5, clip(3)];

        // At the median visible depth (~0.8) particles track the ground.
        // Keep just the fraction of a box so long pans retain precision.
        for axis in 0..3 {
            self.phase[axis] += f64::from(shift[axis] / field[axis]) * 0.8;
            self.phase[axis] -= self.phase[axis].round_ties_even();
        }
        standing(self.phase)
    }
}

/// What a tick sets of the draw: the weather's live controls and the clock.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeatherControls {
    pub snow: bool,
    pub intensity: f32,
    pub wind: f32,
    /// The phase of the loop, 0 to 1.
    pub phase: f32,
}

impl WeatherControls {
    pub fn new(settings: &PostProcessingSettings, time: f64) -> WeatherControls {
        WeatherControls {
            snow: settings.weather == Weather::Snow,
            intensity: settings.weather_intensity.min(1.0) as f32,
            wind: if settings.weather_wind.is_finite() { settings.weather_wind.clamp(-1.0, 1.0) as f32 } else { 0.0 },
            // Bound the time before converting it to float.
            phase: (time % LOOP_SECONDS / LOOP_SECONDS) as f32,
        }
    }
}

/// The uniform's bytes, `Weather` in weather.wgsl: downAndTilt 0, east 16,
/// offsetAndNear 32, inverseField 48, sizeScaleAndPhase 64,
/// intensityWindVisibilityAndSnow 80, marginAndLoop 96.
pub fn weather_bytes(projection: &WeatherProjection, size: [f32; 2], pixels_per_point: f32, visibility: f32, controls: &WeatherControls) -> Vec<u8> {
    let [east_x, east_y, east_z] = projection.east;
    let [field_x, field_y, field_z] = projection.inverse_field;
    let vectors: [[f32; 4]; 7] = [
        projection.down_and_tilt,
        [east_x, east_y, east_z, 0.0],
        projection.offset_and_near,
        [field_x, field_y, field_z, 0.0],
        [size[0], size[1], pixels_per_point, controls.phase],
        [controls.intensity, controls.wind, visibility, if controls.snow { 1.0 } else { 0.0 }],
        [MARGIN, LOOP_SECONDS as f32, 0.0, 0.0],
    ];
    vectors.iter().flatten().flat_map(|value| value.to_le_bytes()).collect()
}

/// The pipeline of `weather.wgsl` and what its draw reads.
struct WeatherPipeline {
    state: Pipeline,
    group: Group,
    uniform: Buffer,
}

/// A sky tint and a field of drops or flakes.
#[derive(Default)]
pub struct WeatherEffect {
    /// Made by the first frame it rains or snows in.
    pipeline: Option<WeatherPipeline>,
    motion: ParticleMotion,
}

impl PostProcessingEffect for WeatherEffect {
    fn name(&self) -> &'static str {
        "Weather"
    }

    fn is_enabled(&self, settings: &PostProcessingSettings) -> bool {
        settings.has_precipitation()
    }

    fn visibility(&self, scene: Option<&PostProcessingScene>) -> f32 {
        visibility(scene)
    }

    fn plan(&mut self, frame: &PostProcessingFrame<'_>) -> Result<Option<PostProcessingEffectPlan>, VulkanError> {
        if self.pipeline.is_none() {
            let build = frame.build;
            let shader = Shader::new("weather", map_shaders::source("render/post-processing/shaders/weather.wgsl").expect("map-shaders has the weather shader"))?;
            let layout = GroupLayout::new(build.device, "weather", &[Binding::Uniform])?;
            let state = PostProcessingState { name: "weather", shader: &shader, vertex: "weatherVertex", fragment: "weatherFragment", groups: &[&layout], topology: vk::PrimitiveTopology::TRIANGLE_STRIP, blend: PostProcessingBlend::OverMap }.make(build, PostProcessingDestination::Output)?;
            let uniform = Buffer::per_frame(build.device, "weather", vk::BufferUsageFlags::UNIFORM_BUFFER, WEATHER_BYTES)?;
            let group = Group::new(&layout, "weather", &[Resource::Buffer(&uniform)])?;
            self.pipeline = Some(WeatherPipeline { state, group, uniform });
        }
        let pipeline = self.pipeline.as_ref().expect("made above");
        let visibility = frame.visibility;
        let (size, field) = field_of(frame.draw_size, frame.pixels_per_point);
        let offset = self.motion.offset(frame.scene, size, field);
        let projection = WeatherProjection::new(frame.scene, size, field, offset);
        let pixels_per_point = (frame.pixels_per_point as f32).max(0.01);
        let (state, group, uniform) = (pipeline.state.clone(), pipeline.group.clone(), pipeline.uniform.clone());
        Ok(Some(PostProcessingEffectPlan::Animation(Box::new(move |tick, frame, pass| {
            let controls = WeatherControls::new(&tick.settings, tick.time);
            let count = particle_count(field, controls.intensity, controls.snow);
            frame.write(&uniform, 0, &weather_bytes(&projection, size, pixels_per_point, visibility, &controls));
            pass.set_pipeline(&state);
            pass.set_group(0, &group);
            // A strip of four corners an instance: the sky first, then the particles.
            pass.draw(0..4, 0..count + 1);
        }))))
    }

    fn release_resources(&mut self) {
        self.motion = ParticleMotion::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use map_camera::{CameraFrame, CameraState, Presentation, PresentationSettings};

    /// The scene of a camera over the day's map at `zoom`, pitched by `pitch`, the view `width` by `height` pixels.
    fn scene_at(center: [f64; 2], zoom: f64, pitch: f64, settings: &PresentationSettings) -> PostProcessingScene {
        let state = CameraState { center_world_mercator: center, zoom, bearing: 0.0, pitch };
        let presentation = Presentation::resolve(&state, settings, None);
        let camera = CameraFrame::resolve(&state, presentation.transition, 800.0, 600.0).expect("a camera");
        PostProcessingScene {
            surface: presentation.surface_mode,
            globe: presentation.globe,
            flat: presentation.flat,
            eye: camera.eye,
            projection_view: camera.projection_view,
            light: crate::settings::day().scene.globe_light,
            zoom,
            transition: presentation.transition,
            presentation: *settings,
        }
    }

    fn day() -> PresentationSettings {
        crate::settings::day().presentation
    }

    /// The weather shows on the flat map alone, fades in over one zoom after
    /// the globe has unrolled, and shows at every zoom of a map with no globe.
    #[test]
    fn the_weather_fades_in_after_the_unroll_and_always_shows_without_the_globe() {
        let settings = day();
        let end = settings.automatic_transition_start_zoom + settings.automatic_transition_span;
        let at = |zoom: f64, settings: &PresentationSettings| visibility(Some(&scene_at([0.5, 0.5], zoom, 0.0, settings)));
        assert_eq!(at(1.0, &settings), 0.0, "none on the globe");
        assert_eq!(at(end, &settings), 0.0, "none as the globe finishes unrolling");
        let half = at(end + 0.5, &settings);
        assert!((half - 0.5).abs() < 1e-6, "half way in half a zoom later, was {half}");
        assert!(at(end + 0.25, &settings) < half && half < at(end + 0.75, &settings));
        assert_eq!(at(end + 1.0, &settings), 1.0);
        assert_eq!(at(end + 6.0, &settings), 1.0);
        // The surface says: a scene still on the sphere shows none, whatever its zoom.
        let mut sphere = scene_at([0.5, 0.5], end + 2.0, 0.0, &settings);
        sphere.surface = SurfaceMode::Spherical;
        assert_eq!(visibility(Some(&sphere)), 0.0);
        let flat_only = PresentationSettings { is_globe_enabled: false, ..settings };
        assert_eq!(at(1.0, &flat_only), 1.0);
        assert_eq!(at(end + 0.25, &flat_only), 1.0);
        // An effect with no camera to go by is drawn whole.
        assert_eq!(visibility(None), 1.0);
    }

    /// The count keeps the screen's density, snow sparser than rain, and is capped for a large picture.
    #[test]
    fn the_particles_keep_their_density_up_to_the_cap() {
        let (size, field) = field_of((1200, 900), 3.0);
        assert_eq!(size, [400.0, 300.0]);
        assert_eq!(field, [448.0, 348.0, 0.76]);
        let area = 448.0 * 348.0;
        assert_eq!(particle_count(field, 1.0, false), (3.0 * area / 390.0) as u32);
        assert_eq!(particle_count(field, 0.5, false), (3.0 * area * 0.5 / 390.0) as u32);
        assert_eq!(particle_count(field, 1.0, true), (3.0 * area / 570.0) as u32);
        assert_eq!(particle_count(field, 0.0, true), 0);
        let (_, large) = field_of((7680, 4320), 1.0);
        assert_eq!(particle_count(large, 1.0, false), 16_384);
        // The scale is the screen's: twice the pixels a point is the same field.
        assert_eq!(field_of((2400, 1800), 6.0), (size, field));
    }

    /// The live controls: the intensity capped at 1, the wind held to its range and none when it is no number, the phase of the loop.
    #[test]
    fn the_controls_are_held_to_their_ranges() {
        let day = crate::settings::day().post_processing();
        let settings = PostProcessingSettings { weather: Weather::Snow, weather_intensity: 3.0, weather_wind: -7.0, ..day };
        assert_eq!(WeatherControls::new(&settings, 128.0), WeatherControls { snow: true, intensity: 1.0, wind: -1.0, phase: 0.25 });
        let settings = PostProcessingSettings { weather: Weather::Rain, weather_intensity: 0.4, weather_wind: f64::NAN, ..day };
        let controls = WeatherControls::new(&settings, LOOP_SECONDS * 3.0 + 384.0);
        assert_eq!(controls, WeatherControls { snow: false, intensity: 0.4, wind: 0.0, phase: 0.75 });
        // A day of running loses nothing of the phase: the time is bounded as a double.
        let late = WeatherControls::new(&settings, 86_400.0 * 30.0 + 64.0);
        assert!((late.phase - ((86_400.0 * 30.0 + 64.0) % 512.0 / 512.0) as f32).abs() < 1e-6);
    }

    /// Straight down the drops fall into the picture with no tilt. Pitched, they fall down the screen, and the east stays to the right.
    #[test]
    fn the_projection_follows_the_camera() {
        let (size, field) = field_of((800, 600), 1.0);
        let bare = WeatherProjection::new(None, size, field, [1.0, 2.0, 3.0]);
        assert_eq!((bare.down_and_tilt, bare.east), ([0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 0.0]));
        assert_eq!(bare.offset_and_near, [1.0, 2.0, 3.0, NEAR_PLANE]);
        assert_eq!(bare.inverse_field, [1.0 / field[0], 1.0 / field[1], 1.0 / field[2]]);

        let focal = 2.0 * (std::f32::consts::FRAC_PI_8).tan() / size[1];
        let top = WeatherProjection::new(Some(&scene_at([0.5, 0.4], 16.0, 0.0, &day())), size, field, [0.0; 3]);
        let [x, y, z, tilt] = top.down_and_tilt;
        assert!(x.abs() < 1e-4 && y.abs() < 1e-4 && tilt < 1e-3, "from above the drops recede, were {:?}", top.down_and_tilt);
        assert!((z - focal).abs() < focal * 1e-3, "down is a unit of clip w away, by the focal length: {z} against {focal}");
        // The east is one point to the right for a point of the world at unit depth, y untouched.
        assert!((top.east[0] - 1.0).abs() < 1e-3 && top.east[1].abs() < 1e-4 && top.east[2].abs() < 1e-6, "east was {:?}", top.east);

        let pitched = WeatherProjection::new(Some(&scene_at([0.5, 0.4], 16.0, 1.0, &day())), size, field, [0.0; 3]);
        let [x, y, z, tilt] = pitched.down_and_tilt;
        assert!(x.abs() < 1e-4 && y > 0.5, "pitched, the drops fall down the screen (y down): {:?}", pitched.down_and_tilt);
        assert!((tilt - 1f32.sin()).abs() < 1e-3, "the tilt is the pitch's sine, was {tilt}");
        assert!((z - focal * 1f32.cos()).abs() < focal * 1e-2);
        assert!((pitched.east[0] - 1.0).abs() < 1e-3 && pitched.east[1].abs() < 1e-4);
    }

    /// The field stands while the camera does, follows a pan against it, wraps round its box, and starts over with no flat map.
    #[test]
    fn the_field_moves_with_the_camera() {
        let (size, field) = field_of((800, 600), 1.0);
        let settings = day();
        let mut motion = ParticleMotion::default();
        let start = scene_at([0.5, 0.4], 16.0, 0.0, &settings);
        assert_eq!(motion.offset(Some(&start), size, field), [0.0; 3], "the first view only remembers where it stood");
        assert_eq!(motion.offset(Some(&start), size, field), [0.0; 3], "a camera at rest moves nothing");

        // A tenth of the view to the east: the ground goes west by 80 points, and the field with it at 0.8 of that.
        let world_per_point = {
            let a = CameraFrame::resolve(&CameraState { center_world_mercator: [0.5, 0.4], zoom: 16.0, bearing: 0.0, pitch: 0.0 }, 1.0, 800.0, 600.0).expect("a camera");
            // A point of the screen in world units at the ground: the eye's height by the focal length.
            a.eye[2] * 2.0 * (std::f64::consts::FRAC_PI_8).tan() / 600.0 / start.flat.render_map_size
        };
        let east = scene_at([0.5 + 80.0 * world_per_point, 0.4], 16.0, 0.0, &settings);
        let moved = motion.offset(Some(&east), size, field);
        assert!((moved[0] + 64.0).abs() < 0.5 && moved[1].abs() < 1e-3 && moved[2].abs() < 1e-4, "the field moved by {moved:?}");
        // Resting again, it stays where the pan left it.
        assert_eq!(motion.offset(Some(&east), size, field), moved);

        // South is down the screen: Mercator's y grows south, and so do the points.
        let south = scene_at([0.5 + 80.0 * world_per_point, 0.4 + 50.0 * world_per_point], 16.0, 0.0, &settings);
        let lower = motion.offset(Some(&south), size, field);
        assert!((lower[0] - moved[0]).abs() < 1e-2 && (lower[1] - (-40.0)).abs() < 0.5, "the field moved to {lower:?}");

        // A long pan keeps only the fraction of a box.
        let mut far = motion;
        let away = scene_at([0.5 + 80.0 * world_per_point + 5000.0 * world_per_point, 0.4 + 50.0 * world_per_point], 16.0, 0.0, &settings);
        let wrapped = far.offset(Some(&away), size, field);
        assert!(wrapped[0].abs() <= field[0] * 0.5 + 1e-3, "wrapped into the box, was {wrapped:?}");
        let expected = { let turns = f64::from(lower[0] - 4000.0) / f64::from(field[0]); ((turns - turns.round_ties_even()) * f64::from(field[0])) as f32 };
        assert!((wrapped[0] - expected).abs() < 1.0, "{} against {expected}", wrapped[0]);

        // Zooming in carries the field toward the eye: clip w falls, x and y stay under a camera looking straight down.
        let mut zooming = ParticleMotion::default();
        zooming.offset(Some(&start), size, field);
        let nearer = zooming.offset(Some(&scene_at([0.5, 0.4], 16.5, 0.0, &settings)), size, field);
        let expected = (0.5 * std::f64::consts::LN_2 * 0.8) as f32;
        assert!(nearer[0].abs() < 1e-3 && nearer[1].abs() < 1e-3, "the zoom moved the field sideways: {nearer:?}");
        assert!((nearer[2].abs() - expected).abs() < 2e-3, "half a zoom is half of ln 2 of the depth at 0.8: {} against {expected}", nearer[2]);

        // No scene, or the globe's with no flat map under it, and the field starts over.
        assert_eq!(motion.offset(None, size, field), [0.0; 3]);
        assert_eq!(motion, ParticleMotion::default());
    }

    /// The uniform's bytes lie where weather.wgsl reads them, member for member.
    #[test]
    fn the_uniform_mirrors_the_shader_struct_member_for_member() {
        let source = map_shaders::source("render/post-processing/shaders/weather.wgsl").expect("the weather shader");
        let module = naga::front::wgsl::parse_str(source).expect("weather.wgsl parses");
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).expect("a layout");
        let (_, ty) = module.types.iter().find(|(_, ty)| ty.name.as_deref() == Some("Weather")).expect("Weather");
        let naga::TypeInner::Struct { members, span } = &ty.inner else { panic!("a struct") };
        assert_eq!(u64::from(*span), WEATHER_BYTES);
        let offsets: Vec<(String, u32)> = members.iter().map(|member| (member.name.clone().unwrap_or_default(), member.offset)).collect();
        let expected = [("downAndTilt", 0), ("east", 16), ("offsetAndNear", 32), ("inverseField", 48), ("sizeScaleAndPhase", 64), ("intensityWindVisibilityAndSnow", 80), ("marginAndLoop", 96)];
        assert_eq!(offsets, expected.map(|(name, offset)| (name.to_owned(), offset)));
        let binding = module.global_variables.iter().find(|(_, variable)| variable.name.as_deref() == Some("weather")).and_then(|(_, variable)| variable.binding.as_ref().map(|binding| (binding.group, binding.binding)));
        assert_eq!(binding, Some((0, 0)));
        for entry in ["weatherVertex", "weatherFragment"] {
            assert!(module.entry_points.iter().any(|point| point.name == entry), "{entry}");
        }

        let projection = WeatherProjection { down_and_tilt: [1.0, 2.0, 3.0, 4.0], east: [5.0, 6.0, 7.0], offset_and_near: [8.0, 9.0, 10.0, 11.0], inverse_field: [12.0, 13.0, 14.0] };
        let controls = WeatherControls { snow: true, intensity: 0.5, wind: -0.25, phase: 0.75 };
        let bytes = weather_bytes(&projection, [400.0, 300.0], 3.0, 0.125, &controls);
        assert_eq!(bytes.len() as u64, WEATHER_BYTES);
        let vector = |offset: usize| -> [f32; 4] { std::array::from_fn(|index| f32::from_le_bytes(bytes[offset + index * 4..offset + index * 4 + 4].try_into().expect("four bytes"))) };
        assert_eq!(vector(0), [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(vector(16), [5.0, 6.0, 7.0, 0.0]);
        assert_eq!(vector(32), [8.0, 9.0, 10.0, 11.0]);
        assert_eq!(vector(48), [12.0, 13.0, 14.0, 0.0]);
        assert_eq!(vector(64), [400.0, 300.0, 3.0, 0.75]);
        assert_eq!(vector(80), [0.5, -0.25, 0.125, 1.0]);
        assert_eq!(vector(96), [MARGIN, 512.0, 0.0, 0.0]);
        let rain = weather_bytes(&projection, [400.0, 300.0], 3.0, 0.125, &WeatherControls { snow: false, ..controls });
        assert_eq!(f32::from_le_bytes(rain[92..96].try_into().expect("four bytes")), 0.0);
    }
}
