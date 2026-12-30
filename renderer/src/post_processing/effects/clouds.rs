// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The clouds of the globe (`postProcessing.cloudsEnabled`,
//! `cloudCoverage`), the port of the Swift `CloudEffect` and
//! `CloudPipeline`, by the core's `clouds.wgsl`: an animation of the
//! post-processing.
//!
//! One draw of the whole picture over the finished world, after FXAA and
//! the glow, and under the labels and the pins. The shader finds where
//! each pixel's ray meets the planet and reads the cloud cover there from
//! a cube of one channel, the host's `blue_marble_clouds.ktx`
//! (`map_assets::CLOUD_MASK`), which is read and put on the GPU by the
//! first frame that shows the clouds and let go of when they are turned
//! off.
//!
//! The clouds show on the resting globe alone. They fade as the camera
//! nears the surface and before the globe begins to unroll (`visibility`),
//! and a frame that shows none of them has no draw. They drift round the
//! pole axis once in `DRIFT_PERIOD_SECONDS`. Only the drift and the
//! coverage change on a cached frame: the camera's part of the uniform is
//! the scene's, kept with the draw.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;
use map_camera::{PresentationSettings, SurfaceMode};
use map_geo::GlobeUniform;
use map_geo::ease::smoothstep;
use map_geo::matrix::{self, Mat4};
use map_geo::projection::max_mercator_latitude;

use crate::globe::{GlobeLight, earth_direction, rotation_matrix};
use crate::post_processing::effect::{PostProcessingDestination, PostProcessingEffect, PostProcessingEffectPlan, PostProcessingFrame, PostProcessingScene};
use crate::post_processing::pipeline_states::{PostProcessingBlend, PostProcessingState};
use crate::settings::PostProcessingSettings;
use crate::vulkan::image::{CUBE_FACES, LevelTexels};
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Buffer, Device, Group, GroupLayout, Image, Pipeline, Resource, Sampler, VulkanError};

/// The bytes of `Clouds` (clouds.wgsl), pinned by the tests.
pub const CLOUDS_BYTES: u64 = 128;

/// The seconds the clouds take once round the pole axis.
pub const DRIFT_PERIOD_SECONDS: f64 = 1800.0;

/// The clouds are gone by this zoom, or by the one the globe begins to
/// unroll at when that is lower, and fade over this many zooms before it.
const FADE_END_ZOOM: f64 = 6.0;
const FADE_ZOOMS: f64 = 3.0;

/// The camera's height over the surface, in planet radii, the clouds start
/// to show from and are whole at.
const FADE_HEIGHTS: (f64, f64) = (0.035, 0.19);

/// The file's magic.
const KTX_MAGIC: [u8; 12] = [0xAB, b'K', b'T', b'X', b' ', b'1', b'1', 0xBB, b'\r', b'\n', 0x1A, b'\n'];
/// The header after the magic: 13 words.
const KTX_HEADER_BYTES: usize = 12 + 13 * 4;
/// The words that say one channel of bytes: the byte order, `GL_UNSIGNED_BYTE`,
/// a byte a channel, `GL_RED`, `GL_R8`, `GL_RED`.
const KTX_ONE_CHANNEL: [u32; 6] = [0x0403_0201, 0x1401, 1, 0x1903, 0x8229, 0x1903];

/// The cloud cover as the GPU takes it: a cube of one channel, a byte a
/// texel, every level of every face with its rows tight.
#[derive(Debug, Clone, PartialEq)]
pub struct CloudMask {
    /// The texels of a side of the widest level.
    pub side: u32,
    pub texels: Vec<u8>,
    /// Where each level of each face lies in `texels`: the faces +X, -X, +Y, -Y, +Z, -Z.
    pub levels: Vec<LevelTexels>,
}

impl CloudMask {
    /// Reads a KTX 1 file of one channel of bytes: a cube of six square
    /// faces, no array, with every level down to a single texel
    /// (`map-assets`' `clouds/README.md`). In the file a row is padded to
    /// four bytes, and so is a face. `None` for anything else.
    pub fn read(bytes: &[u8]) -> Option<CloudMask> {
        if bytes.get(..12)? != KTX_MAGIC {
            return None;
        }
        let word_at = |at: usize| -> Option<u32> { Some(u32::from_le_bytes(bytes.get(at..)?.get(..4)?.try_into().ok()?)) };
        let word = |index: usize| word_at(12 + index * 4);
        for (index, expected) in KTX_ONE_CHANNEL.into_iter().enumerate() {
            if word(index)? != expected {
                return None;
            }
        }
        let (side, height, depth, elements, faces, level_count, key_values) = (word(6)?, word(7)?, word(8)?, word(9)?, word(10)?, word(11)?, word(12)?);
        if !(1..=4096).contains(&side) || height != side || depth != 0 || elements != 0 || faces != CUBE_FACES {
            return None;
        }
        if level_count != 32 - side.leading_zeros() {
            return None;
        }
        let mut at = KTX_HEADER_BYTES.checked_add(key_values as usize)?;
        let mut texels = Vec::new();
        let mut levels = Vec::with_capacity((level_count * CUBE_FACES) as usize);
        for level in 0..level_count {
            let level_side = (side >> level).max(1) as usize;
            let row_bytes = level_side.next_multiple_of(4);
            // The size the file states is one face's.
            let size = word_at(at)? as usize;
            if size != row_bytes * level_side {
                return None;
            }
            at += 4;
            for layer in 0..CUBE_FACES {
                let rows = bytes.get(at..)?.get(..size)?;
                levels.push(LevelTexels { level, layer, offset: texels.len() as u64, size: [level_side as u32; 2] });
                texels.extend(rows.chunks_exact(row_bytes).flat_map(|row| &row[..level_side]));
                at += size.next_multiple_of(4);
            }
        }
        Some(CloudMask { side, texels, levels })
    }
}

/// The eye from the planet's centre, in planet radii, in the render world:
/// the world's origin is the front of the globe, a radius from its centre.
pub fn eye_in_globe_radii(eye: [f64; 3], radius: f64) -> [f64; 3] {
    [eye[0] / radius, eye[1] / radius, eye[2] / radius + 1.0]
}

/// How much of the clouds a frame shows, 0 to 1 (the Swift
/// `CloudEffect.visibility`). At high latitudes and steep pitches the camera
/// gets close to the surface sooner than its zoom would suggest, so they
/// fade before it reaches their shell by its height as by its zoom, and
/// before the globe begins to unroll. None off the sphere.
pub fn visibility(surface: SurfaceMode, globe: &GlobeUniform, eye: [f64; 3], zoom: f64, presentation: &PresentationSettings) -> f64 {
    if surface != SurfaceMode::Spherical || globe.radius <= 0.0 {
        return 0.0;
    }
    let end = presentation.automatic_transition_start_zoom.min(FADE_END_ZOOM);
    let by_zoom = 1.0 - smoothstep(end - FADE_ZOOMS, end, zoom);
    let [x, y, z] = eye_in_globe_radii(eye, globe.radius);
    let altitude = (x * x + y * y + z * z).sqrt() - 1.0;
    by_zoom * smoothstep(FADE_HEIGHTS.0, FADE_HEIGHTS.1, altitude)
}

/// The camera as the clouds' shader reads it (the Swift
/// `CloudPipeline.Projection`), in the earth-fixed directions of the
/// globe's tiles: y the pole axis, z toward longitude 0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CloudProjection {
    /// Clip space to a direction from the eye: `rays * (x, y, 1, 1)`.
    pub rays: Mat4,
    /// The eye from the planet's centre, in planet radii.
    pub eye: [f64; 3],
}

impl CloudProjection {
    /// The projection of a frame's globe under `projection_view`, the CPU's
    /// (`CameraFrame::projection_view`), with the eye at `eye` in the
    /// render world. `None` for a matrix that has no inverse.
    ///
    /// The matrix has to be the CPU's: the point `(x, y, 1, 1)` is on its
    /// far plane, in front of the eye. In the matrix the GPU draws with the
    /// depths are scaled (`RenderCamera::gpu_clip_depth_adjustment`), the
    /// same point lies past the far plane, which is behind the eye, and the
    /// directions would come out turned about.
    pub fn new(globe: &GlobeUniform, eye: [f64; 3], projection_view: &Mat4) -> Option<CloudProjection> {
        // As a matrix of column vectors, the pan's rotation takes the render
        // world's directions to the earth's: `GlobeFrameConstants::sphere_world`
        // goes the other way by its transpose.
        let rotation = rotation_matrix(globe.pan_y * max_mercator_latitude(), globe.pan_x * std::f64::consts::PI);
        // The inverse projection carries the pitch, the bearing and the
        // camera's padding. The eye is taken off in homogeneous space,
        // which leaves a direction.
        let mut from_eye = matrix::IDENTITY;
        from_eye[12..15].copy_from_slice(&[-eye[0], -eye[1], -eye[2]]);
        let rays = matrix::multiply(&rotation, &matrix::multiply(&from_eye, &matrix::inverted(projection_view)?));
        let [x, y, z] = eye_in_globe_radii(eye, globe.radius);
        let turned = |row: usize| rotation[row] * x + rotation[4 + row] * y + rotation[8 + row] * z;
        Some(CloudProjection { rays, eye: [turned(0), turned(1), turned(2)] })
    }
}

/// The cosine and the sine of the drift's angle at `time_seconds`: once
/// round in `DRIFT_PERIOD_SECONDS`.
pub fn drift(time_seconds: f64) -> [f64; 2] {
    let angle = time_seconds.rem_euclid(DRIFT_PERIOD_SECONDS) / DRIFT_PERIOD_SECONDS * std::f64::consts::TAU;
    [angle.cos(), angle.sin()]
}

/// The uniform's bytes, `Clouds` in clouds.wgsl: rays 0, eyeAndVisibility
/// 64, lightAndStrength 80, nightColorAndSoftness 96, rotationAndCoverage 112.
pub fn clouds_bytes(projection: &CloudProjection, visibility: f64, light: &GlobeLight, drift: [f64; 2], coverage: f64) -> Vec<u8> {
    let mut values: Vec<f64> = Vec::with_capacity((CLOUDS_BYTES / 4) as usize);
    values.extend_from_slice(&projection.rays);
    values.extend_from_slice(&[projection.eye[0], projection.eye[1], projection.eye[2], visibility]);
    values.extend_from_slice(&light.light_and_strength);
    values.extend_from_slice(&light.night_color_and_softness);
    values.extend_from_slice(&[drift[0], drift[1], coverage, 0.0]);
    values.iter().flat_map(|&value| (value as f32).to_le_bytes()).collect()
}

/// The cloud cover's file, or what was made of it.
enum Mask {
    /// The host shipped no cover: no clouds, whatever the settings say.
    Missing,
    /// The host's file, not on the GPU.
    File,
    /// The cube on the GPU, in the group the pipeline reads.
    Ready(Group),
    /// The file is no cube this engine reads, or the device had no memory for it: no clouds.
    Refused,
}

/// The pipeline of `clouds.wgsl` and what its draw reads by.
struct CloudPipeline {
    device: Arc<Device>,
    state: Pipeline,
    layout: GroupLayout,
    sampler: Sampler,
    uniform: Buffer,
}

/// A drifting layer on the globe.
pub struct CloudEffect {
    /// The host's `blue_marble_clouds.ktx`, `None` for a host that ships none.
    file: Option<Arc<[u8]>>,
    /// Made by the first frame that shows the clouds.
    pipeline: Option<CloudPipeline>,
    mask: Mask,
    /// The cloud draws recorded since the effect was made, for the tests.
    draws: Arc<AtomicU64>,
}

impl CloudEffect {
    /// The clouds of the cover in `file`, which the first frame that shows them reads.
    pub fn new(file: Option<Arc<[u8]>>) -> CloudEffect {
        let mask = if file.is_some() { Mask::File } else { Mask::Missing };
        CloudEffect { file, pipeline: None, mask, draws: Arc::new(AtomicU64::new(0)) }
    }

    /// The count of the cloud draws recorded so far, which goes on counting as they are.
    pub fn draws(&self) -> Arc<AtomicU64> {
        self.draws.clone()
    }

    fn read_mask(pipeline: &CloudPipeline, file: &[u8]) -> Result<Group, String> {
        let mask = CloudMask::read(file).ok_or("the cloud cover is not a cube this engine reads")?;
        let image = Image::sampled_cube(&pipeline.device, "the cloud cover", vk::Format::R8_UNORM, mask.side, &mask.texels, &mask.levels).map_err(|error| error.to_string())?;
        Group::new(&pipeline.layout, "clouds", &[Resource::Buffer(&pipeline.uniform), Resource::Image(&image), Resource::Sampler(&pipeline.sampler)]).map_err(|error| error.to_string())
    }
}

impl PostProcessingEffect for CloudEffect {
    fn name(&self) -> &'static str {
        "Clouds"
    }

    fn is_enabled(&self, settings: &PostProcessingSettings) -> bool {
        settings.has_clouds()
    }

    fn visibility(&self, scene: Option<&PostProcessingScene>) -> f32 {
        scene.map_or(0.0, |scene| visibility(scene.surface, &scene.globe, scene.eye, scene.zoom, &scene.presentation) as f32)
    }

    fn plan(&mut self, frame: &PostProcessingFrame<'_>) -> Result<Option<PostProcessingEffectPlan>, VulkanError> {
        let (Some(scene), Some(file)) = (frame.scene, &self.file) else { return Ok(None) };
        if matches!(self.mask, Mask::Refused) {
            return Ok(None);
        }
        if self.pipeline.is_none() {
            let build = frame.build;
            let shader = Shader::new("clouds", map_shaders::source("render/post-processing/shaders/clouds.wgsl").expect("map-shaders has the cloud shader"))?;
            let layout = GroupLayout::new(build.device, "clouds", &[Binding::Uniform, Binding::Image, Binding::Sampler])?;
            let state = PostProcessingState { name: "clouds", shader: &shader, vertex: "cloudVertex", fragment: "cloudFragment", groups: &[&layout], topology: vk::PrimitiveTopology::TRIANGLE_LIST, blend: PostProcessingBlend::OverMap }.make(build, PostProcessingDestination::Output)?;
            // Linear between the texels and between the levels: the shader asks for softer levels than the screen's.
            let sampler = Sampler::of_levels(build.device, 1)?;
            let uniform = Buffer::per_frame(build.device, "clouds", vk::BufferUsageFlags::UNIFORM_BUFFER, CLOUDS_BYTES)?;
            self.pipeline = Some(CloudPipeline { device: build.device.clone(), state, layout, sampler, uniform });
        }
        let pipeline = self.pipeline.as_ref().expect("made above");
        if matches!(self.mask, Mask::File) {
            self.mask = match CloudEffect::read_mask(pipeline, file) {
                Ok(group) => Mask::Ready(group),
                Err(why) => {
                    log::warn!("no clouds: {why}");
                    Mask::Refused
                }
            };
        }
        let Mask::Ready(group) = &self.mask else { return Ok(None) };
        let Some(projection) = CloudProjection::new(&scene.globe, scene.eye, &scene.projection_view) else { return Ok(None) };
        // The sun over its point of the planet, in the directions the shader works in: the tiles' light, before the pan turns it.
        let sun = earth_direction(scene.light.subsolar_latitude_degrees, scene.light.subsolar_longitude_degrees);
        let light = GlobeLight::resolve(&scene.light, sun, scene.surface, scene.transition, scene.zoom);
        let shown = f64::from(frame.visibility);
        let (state, group, uniform, draws) = (pipeline.state.clone(), group.clone(), pipeline.uniform.clone(), self.draws.clone());
        Ok(Some(PostProcessingEffectPlan::Animation(Box::new(move |tick, frame, pass| {
            let coverage = tick.settings.cloud_coverage.min(1.0);
            frame.write(&uniform, 0, &clouds_bytes(&projection, shown, &light, drift(tick.time), coverage));
            pass.set_pipeline(&state);
            pass.set_group(0, &group);
            pass.draw(0..3, 0..1);
            draws.fetch_add(1, Ordering::Relaxed);
        }))))
    }

    fn release_resources(&mut self) {
        // The cube goes, and the file is read again by the next frame that shows the clouds.
        if matches!(self.mask, Mask::Ready(_)) {
            self.mask = Mask::File;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use map_geo::matrix::IDENTITY;

    fn presentation(start_zoom: f64) -> PresentationSettings {
        PresentationSettings { automatic_transition_start_zoom: start_zoom, ..crate::settings::day().presentation }
    }

    /// A KTX cube of `side` texels a side, each texel its level, face, row and column mixed into a byte.
    fn cube_file(side: u32) -> (Vec<u8>, impl Fn(u32, u32, u32, u32) -> u8) {
        let texel = |level: u32, face: u32, row: u32, column: u32| (level * 67 + face * 31 + row * 7 + column * 3 + 1) as u8;
        let level_count = 32 - side.leading_zeros();
        let mut bytes = KTX_MAGIC.to_vec();
        for word in KTX_ONE_CHANNEL.into_iter().chain([side, side, 0, 0, CUBE_FACES, level_count, 0]) {
            bytes.extend(word.to_le_bytes());
        }
        for level in 0..level_count {
            let level_side = (side >> level).max(1);
            let row_bytes = level_side.next_multiple_of(4);
            bytes.extend((row_bytes * level_side).to_le_bytes());
            for face in 0..CUBE_FACES {
                for row in 0..level_side {
                    // The padding is not zero: a reader that took it for texels would show.
                    bytes.extend((0..row_bytes).map(|column| if column < level_side { texel(level, face, row, column) } else { 0xEE }));
                }
            }
        }
        (bytes, texel)
    }

    #[test]
    fn the_cube_is_read_with_its_rows_tight() {
        let (file, texel) = cube_file(8);
        let mask = CloudMask::read(&file).expect("a cube");
        assert_eq!(mask.side, 8);
        // Six faces of 8, 4, 2 and 1 a side.
        assert_eq!(mask.levels.len(), 24);
        assert_eq!(mask.texels.len(), 6 * (64 + 16 + 4 + 1));
        let mut expected_offset = 0;
        for (index, place) in mask.levels.iter().enumerate() {
            let (level, face) = (index as u32 / 6, index as u32 % 6);
            let side = 8 >> level;
            assert_eq!(*place, LevelTexels { level, layer: face, offset: expected_offset, size: [side, side] });
            // The levels of 2 and of 1 have padded rows in the file, and none here.
            for row in 0..side {
                for column in 0..side {
                    assert_eq!(mask.texels[(expected_offset + u64::from(row * side + column)) as usize], texel(level, face, row, column), "level {level} face {face} row {row} column {column}");
                }
            }
            expected_offset += u64::from(side * side);
        }
    }

    #[test]
    fn a_file_that_is_no_cube_of_one_channel_is_refused() {
        let (file, _) = cube_file(8);
        assert!(CloudMask::read(&file).is_some());
        assert!(CloudMask::read(&file[..file.len() - 1]).is_none(), "cut short");
        assert!(CloudMask::read(&[]).is_none());
        let with_word = |index: usize, value: u32| {
            let mut changed = file.clone();
            changed[12 + index * 4..16 + index * 4].copy_from_slice(&value.to_le_bytes());
            changed
        };
        assert!(CloudMask::read(&with_word(4, 0x8058)).is_none(), "four channels");
        assert!(CloudMask::read(&with_word(7, 4)).is_none(), "not square");
        assert!(CloudMask::read(&with_word(10, 1)).is_none(), "one face");
        assert!(CloudMask::read(&with_word(11, 1)).is_none(), "one level");
        assert!(CloudMask::read(&with_word(9, 2)).is_none(), "an array");
        let mut other = file.clone();
        other[0] = b'x';
        assert!(CloudMask::read(&other).is_none(), "another magic");
    }

    #[test]
    fn the_clouds_fade_toward_the_unroll_and_toward_the_surface() {
        let globe = GlobeUniform { pan_x: 0.0, pan_y: 0.0, radius: 2.0, transition: 0.0 };
        // An eye a radius over the surface: far over the clouds' shell.
        let high = [0.0, 0.0, 2.0];
        let shown = |zoom: f64, start: f64| visibility(SurfaceMode::Spherical, &globe, high, zoom, &presentation(start));
        assert_eq!(shown(1.0, 6.5), 1.0);
        assert_eq!(shown(3.0, 6.5), 1.0, "whole until three zooms before the end");
        assert!((shown(4.5, 6.5) - 0.5).abs() < 1e-12, "half way through the fade");
        assert_eq!(shown(6.0, 6.5), 0.0, "gone by zoom 6 where the globe unrolls later");
        assert_eq!(shown(7.0, 6.5), 0.0);
        // A globe that unrolls sooner has them gone sooner.
        assert_eq!(shown(4.0, 4.0), 0.0);
        assert!((shown(2.5, 4.0) - 0.5).abs() < 1e-12);
        // By the eye's height over the surface, in radii: none at 0.035, all at 0.19.
        let at_height = |height: f64| visibility(SurfaceMode::Spherical, &globe, [0.0, 0.0, height * globe.radius], 1.0, &presentation(6.5));
        assert_eq!(at_height(0.035), 0.0);
        assert_eq!(at_height(0.01), 0.0);
        assert!((at_height(0.1125) - 0.5).abs() < 1e-9);
        assert_eq!(at_height(0.19), 1.0);
        // The height is the eye's from the centre, whichever way it stands off.
        let aside = visibility(SurfaceMode::Spherical, &globe, [0.1125 * 2.0 + 2.0, 0.0, -2.0], 1.0, &presentation(6.5));
        assert!((aside - 0.5).abs() < 1e-9);
        // None on the plane, nor of a globe of no size.
        assert_eq!(visibility(SurfaceMode::Flat, &globe, high, 1.0, &presentation(6.5)), 0.0);
        assert_eq!(visibility(SurfaceMode::Spherical, &GlobeUniform { radius: 0.0, ..globe }, high, 1.0, &presentation(6.5)), 0.0);
    }

    #[test]
    fn the_drift_goes_once_round_in_its_period() {
        let close = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).abs() < 1e-9 && (a[1] - b[1]).abs() < 1e-9;
        assert!(close(drift(0.0), [1.0, 0.0]));
        assert!(close(drift(DRIFT_PERIOD_SECONDS / 4.0), [0.0, 1.0]));
        assert!(close(drift(DRIFT_PERIOD_SECONDS / 2.0), [-1.0, 0.0]));
        assert!(close(drift(DRIFT_PERIOD_SECONDS * 3.0 + 450.0), drift(450.0)));
    }

    fn unit(v: [f64; 3]) -> [f64; 3] {
        let length = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        v.map(|component| component / length)
    }

    /// `m * (v, 1)`, all four components.
    fn transformed(m: &Mat4, v: [f64; 3]) -> [f64; 4] {
        std::array::from_fn(|row| m[row] * v[0] + m[4 + row] * v[1] + m[8 + row] * v[2] + m[12 + row])
    }

    /// The directions the shader reconstructs are the globe tiles': a point
    /// of the planet, drawn where the globe's own matrices put it
    /// (`GlobeFrameConstants::sphere_world`), is seen along the ray of its
    /// pixel, from the eye, in earth-fixed coordinates.
    #[test]
    fn a_pixels_ray_meets_the_planet_where_the_tiles_draw_it() {
        let radius = 3.0;
        for (pan_x, pan_y, eye, up) in [(0.0, 0.0, [0.0, 0.0, 4.0], [0.0, 1.0, 0.0]), (0.3, -0.2, [0.4, -0.3, 2.5], [0.0, 1.0, 0.0]), (-0.8, 0.5, [-1.0, 2.0, 1.5], [0.3, 0.2, 1.0])] {
            let globe = GlobeUniform { pan_x, pan_y, radius, transition: 0.0 };
            let view = matrix::look_at(eye, [0.0, 0.0, -0.4 * radius], up);
            // The camera's own planes, the CPU's: `RenderCamera::NEAR_PLANE` and `FAR_PLANE`.
            let projection_view = matrix::multiply(&matrix::perspective(std::f64::consts::FRAC_PI_4, 0.6, 0.01, 200.0), &view);
            let projection = CloudProjection::new(&globe, eye, &projection_view).expect("an inverse");
            let constants = crate::globe::GlobeFrameConstants::new(&globe, &projection_view);
            // The eye is where the tiles' matrix would put it, were it a point of the planet's frame.
            let [x, y, z] = projection.eye;
            let eye_back = transformed(&constants.sphere_world, [x, y, z]);
            for axis in 0..3 {
                assert!((eye_back[axis] - eye[axis]).abs() < 1e-9, "pan {pan_x} {pan_y}: the eye's {axis}");
            }
            let mut seen = 0;
            for (latitude, longitude) in [(0.0, 0.0), (10.0, -20.0), (-35.0, 15.0), (50.0, 60.0), (-60.0, -100.0), (80.0, 170.0), (20.0, -60.0), (-15.0, 40.0)] {
                let direction = earth_direction(latitude, longitude);
                let clip = transformed(&constants.sphere_clip, direction);
                if clip[3] <= 0.0 {
                    continue;
                }
                let (ndc_x, ndc_y) = (clip[0] / clip[3], clip[1] / clip[3]);
                // As the vertex stage: `rays * (clip, 1, 1)`, then normalized by the fragment stage.
                let ray = unit(std::array::from_fn(|row| projection.rays[row] * ndc_x + projection.rays[4 + row] * ndc_y + projection.rays[8 + row] + projection.rays[12 + row]));
                let expected = unit([direction[0] - x, direction[1] - y, direction[2] - z]);
                for axis in 0..3 {
                    assert!((ray[axis] - expected[axis]).abs() < 1e-7, "pan {pan_x} {pan_y}, {latitude} {longitude}: axis {axis} is {} for {}", ray[axis], expected[axis]);
                }
                seen += 1;
            }
            assert!(seen >= 4, "pan {pan_x} {pan_y}: only {seen} points before the eye");
        }
    }

    /// The matrix the GPU draws with would turn the rays about: the clouds read the CPU's.
    #[test]
    fn the_rays_look_forward_through_the_cpus_matrix() {
        let globe = GlobeUniform { pan_x: 0.0, pan_y: 0.0, radius: 1.0, transition: 0.0 };
        let eye = [0.0, 0.0, 2.0];
        let projection_view = matrix::multiply(&matrix::perspective(std::f64::consts::FRAC_PI_4, 1.0, 0.01, 200.0), &matrix::look_at(eye, [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]));
        let projection = CloudProjection::new(&globe, eye, &projection_view).expect("an inverse");
        // The middle of the picture looks down at the planet: toward -z from an eye three radii up the z axis.
        assert_eq!(projection.eye, [0.0, 0.0, 3.0]);
        let middle = unit([projection.rays[8] + projection.rays[12], projection.rays[9] + projection.rays[13], projection.rays[10] + projection.rays[14]]);
        assert!((middle[2] + 1.0).abs() < 1e-9 && middle[0].abs() < 1e-9 && middle[1].abs() < 1e-9, "{middle:?}");
        // The top of the picture looks toward the north.
        let top = unit(std::array::from_fn(|row| projection.rays[4 + row] + projection.rays[8 + row] + projection.rays[12 + row]));
        assert!(top[1] > 0.3 && top[2] < 0.0, "{top:?}");
        // And the right of it toward the east.
        let right = unit(std::array::from_fn(|row| projection.rays[row] + projection.rays[8 + row] + projection.rays[12 + row]));
        assert!(right[0] > 0.3 && right[2] < 0.0, "{right:?}");
        assert!(CloudProjection::new(&globe, eye, &[0.0; 16]).is_none());
    }

    /// The uniform's offsets are the shader's, read from clouds.wgsl itself.
    #[test]
    fn the_uniform_mirrors_the_shader_struct_member_for_member() {
        let source = map_shaders::source("render/post-processing/shaders/clouds.wgsl").expect("the cloud shader");
        let module = naga::front::wgsl::parse_str(source).expect("clouds.wgsl parses");
        let mut layouter = naga::proc::Layouter::default();
        layouter.update(module.to_ctx()).expect("a layout");
        let (_, ty) = module.types.iter().find(|(_, ty)| ty.name.as_deref() == Some("Clouds")).expect("Clouds");
        let naga::TypeInner::Struct { members, span } = &ty.inner else { panic!("a struct") };
        assert_eq!(u64::from(*span), CLOUDS_BYTES);
        let offsets: Vec<(String, u32)> = members.iter().map(|member| (member.name.clone().unwrap_or_default(), member.offset)).collect();
        let expected = [("rays", 0), ("eyeAndVisibility", 64), ("lightAndStrength", 80), ("nightColorAndSoftness", 96), ("rotationAndCoverage", 112)];
        assert_eq!(offsets, expected.map(|(name, offset)| (name.to_owned(), offset)));
        // The uniform, the cube and its sampler, in the places the group gives them.
        let binding = |name: &str| module.global_variables.iter().find(|(_, variable)| variable.name.as_deref() == Some(name)).and_then(|(_, variable)| variable.binding.as_ref().map(|binding| (binding.group, binding.binding)));
        assert_eq!([binding("clouds"), binding("cloudMask"), binding("cloudSampler")], [Some((0, 0)), Some((0, 1)), Some((0, 2))]);

        // And the bytes put each value at its offset.
        let mut rays = IDENTITY;
        rays[13] = 7.0;
        let projection = CloudProjection { rays, eye: [0.5, 1.5, 2.5] };
        let light = GlobeLight { light_and_strength: [0.0, 0.6, 0.8, 0.5], night_color_and_softness: [0.1, 0.2, 0.3, 0.25] };
        let bytes = clouds_bytes(&projection, 0.75, &light, [0.5, -0.25], 0.625);
        assert_eq!(bytes.len() as u64, CLOUDS_BYTES);
        let at = |offset: usize| f32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("four bytes"));
        assert_eq!([at(0), at(13 * 4), at(60)], [1.0, 7.0, 1.0]);
        assert_eq!([at(64), at(68), at(72), at(76)], [0.5, 1.5, 2.5, 0.75]);
        assert_eq!([at(80), at(84), at(88), at(92)], [0.0, 0.6, 0.8, 0.5]);
        assert_eq!([at(96), at(100), at(104), at(108)], [0.1, 0.2, 0.3, 0.25]);
        assert_eq!([at(112), at(116), at(120), at(124)], [0.5, -0.25, 0.625, 0.0]);
    }

    /// The clouds are planned while they are on with a coverage above none, and never without the host's cover.
    #[test]
    fn the_clouds_run_by_their_switch_and_their_coverage() {
        let clouded = PostProcessingSettings { clouds_enabled: true, ..crate::settings::day().post_processing() };
        let effect = CloudEffect::new(None);
        assert!(effect.is_enabled(&clouded));
        assert!(!effect.is_enabled(&PostProcessingSettings { clouds_enabled: false, ..clouded }));
        assert!(!effect.is_enabled(&PostProcessingSettings { cloud_coverage: 0.0, ..clouded }));
        assert!(!effect.is_enabled(&PostProcessingSettings { cloud_coverage: f64::NAN, ..clouded }));
        // No scene, no clouds: they are tied to the camera.
        assert_eq!(effect.visibility(None), 0.0);
    }
}
