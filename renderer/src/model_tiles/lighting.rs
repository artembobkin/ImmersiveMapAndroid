// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! What the models of the map's buildings are lit by in a frame (the Swift
//! `ModelTileLightingUniform`): the factor of the walls and the state of
//! every light at the frame's darkness. Which lights burn is decided here,
//! once a frame, so the shader only looks its texel's code up.

use crate::scene::{ModelLightingSettings, SceneSettings};

const LIGHT_COUNT: usize = ModelLightingSettings::MAXIMUM_LIGHT_COUNT;

/// The bytes of the uniform, the shader's `ModelTileLighting`.
pub const LIGHTING_BYTES: usize = VECTOR_COUNT * 16;
/// The walls, a vector a code, then the frame's three: the sun, the sky and the horizon.
const VECTOR_COUNT: usize = 1 + LIGHT_COUNT + 3;

/// A light's `w`: it burns in the colour of `xyz`. Zero is a light that does not burn.
const OWN_COLOR: f32 = 1.0;
/// A light's `w`: it burns in the texture's colour, multiplied by `xyz`.
const TEXTURE_COLOR: f32 = 2.0;

/// The walls' factor in `xyz`, and in `w` whether any light burns, then a
/// vector a code. After them the day's light on a wall (`lit_by`): the unit
/// direction to the sun with the share of the day in `w`, the sky's colour
/// with the metres of a world unit in `w`, and the horizon's colour with
/// how much of the sky a curtain wall's glass shows in `w`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelTileLightingUniform {
    pub vectors: [[f32; 4]; VECTOR_COUNT],
}

impl ModelTileLightingUniform {
    /// `darkness` is the frame's, the app's or the style's, and `zoom` the camera's.
    pub fn new(settings: &ModelLightingSettings, darkness: f64, zoom: f64) -> ModelTileLightingUniform {
        let mut vectors = [[0.0; 4]; VECTOR_COUNT];
        // Exactly one at darkness 0, so the day is the texture's colour.
        let [red, green, blue] = settings.night_tint.value(zoom).map(|tint| 1.0 + (tint - 1.0) * darkness as f32);
        let mut any_burns = 0.0;
        for (light, vector) in settings.lights.iter().zip(&mut vectors[1..=LIGHT_COUNT]).filter(|(light, _)| light.is_lit(darkness)) {
            let [red, green, blue] = light.color.unwrap_or([1.0; 3]).map(|channel| channel * light.brightness);
            *vector = [red, green, blue, if light.color.is_some() { OWN_COLOR } else { TEXTURE_COLOR }];
            any_burns = 1.0;
        }
        vectors[0] = [red, green, blue, any_burns];
        ModelTileLightingUniform { vectors }
    }

    /// The same with the frame's light: the scene's sun and sky, and
    /// `world_units_per_meter`, the length of a metre on the ground at the
    /// frame's centre, which a wall's shade toward the street is measured in.
    pub fn lit_by(mut self, scene: &SceneSettings, darkness: f64, zoom: f64, world_units_per_meter: f64) -> ModelTileLightingUniform {
        let [x, y, z] = scene.light.direction;
        let length = (x * x + y * y + z * z).sqrt();
        let sun = if length > 0.0 && length.is_finite() { [x / length, y / length, z / length] } else { [0.0, 0.0, 1.0] };
        let meters_per_unit = if world_units_per_meter > 0.0 && world_units_per_meter.is_finite() { (1.0 / world_units_per_meter) as f32 } else { 0.0 };
        let reflection = scene.model_lighting.glass_reflection;
        let reflection = if reflection.is_finite() { reflection.clamp(0.0, 1.0) as f32 } else { 0.0 };
        let [sky, horizon] = [scene.fog.sky_color.value(zoom), scene.fog.horizon_color.value(zoom)];
        self.vectors[1 + LIGHT_COUNT] = [sun[0], sun[1], sun[2], (1.0 - darkness) as f32];
        self.vectors[2 + LIGHT_COUNT] = [sky[0], sky[1], sky[2], meters_per_unit];
        self.vectors[3 + LIGHT_COUNT] = [horizon[0], horizon[1], horizon[2], reflection];
        self
    }

    pub fn bytes(&self) -> [u8; LIGHTING_BYTES] {
        let mut bytes = [0; LIGHTING_BYTES];
        for (value, place) in self.vectors.iter().flatten().zip(bytes.as_chunks_mut::<4>().0) {
            *place = value.to_le_bytes();
        }
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::ModelLight;
    use crate::settings::MapSettings;

    fn uniform(darkness: f64) -> ModelTileLightingUniform {
        ModelTileLightingUniform::new(&MapSettings::day("en").scene.model_lighting, darkness, 16.0)
    }

    /// The codes that burn at a darkness.
    fn burning(darkness: f64) -> Vec<usize> {
        uniform(darkness).vectors[1..=LIGHT_COUNT].iter().enumerate().filter(|(_, light)| light[3] > 0.0).map(|(code, _)| code).collect()
    }

    fn close(a: &[f32], b: &[f32]) -> bool {
        a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-6)
    }

    #[test]
    fn the_uniform_is_laid_out_as_the_shader_reads_it() {
        let source = crate::tiles::pipelines::globe_shader(super::super::SHADER, true);
        let module = naga::front::wgsl::parse_str(&source).expect("the shader parses");
        let (_, lighting) = module.types.iter().find(|(_, kind)| kind.name.as_deref() == Some("ModelTileLighting")).expect("the uniform");
        let naga::TypeInner::Struct { members, span } = &lighting.inner else { panic!("a struct") };
        assert_eq!(*span as usize, LIGHTING_BYTES);
        assert_eq!(members.iter().map(|member| member.offset).collect::<Vec<_>>(), [0, 16, 400, 416, 432]);
        let bytes = uniform(0.4).bytes();
        assert_eq!(f32::from_le_bytes(bytes[18 * 16 + 12..19 * 16].try_into().expect("four bytes")), TEXTURE_COLOR, "the code 17's w");
    }

    #[test]
    fn the_day_leaves_the_models_as_they_are() {
        let mut day = [[0.0; 4]; VECTOR_COUNT];
        day[0] = [1.0, 1.0, 1.0, 0.0];
        assert_eq!(uniform(0.0).vectors, day);
    }

    #[test]
    fn the_walls_darken_evenly_to_the_nights_tint() {
        assert!(close(&uniform(0.5).vectors[0][..3], &[0.6, 0.605, 0.635]));
        assert!(close(&uniform(1.0).vectors[0][..3], &[0.2, 0.21, 0.27]));
    }

    /// A threshold is the first darkness a light burns at, and the first it is out at.
    #[test]
    fn the_lights_switch_at_their_thresholds() {
        assert!(burning(0.1).is_empty());
        assert_eq!(burning(0.11), [0, 4, 6, 10, 12, 15, 17]);
        assert_eq!(burning(0.4), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]);
        assert_eq!(burning(0.55), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]);
        assert_eq!(burning(0.73), [0, 1, 2, 3, 4, 5, 7, 8, 10, 14, 15, 17]);
        assert_eq!(burning(1.0), [0, 1, 2, 3, 4, 5, 15, 17]);
    }

    #[test]
    fn a_light_has_its_own_colour_or_the_textures() {
        let lights = uniform(0.4).vectors;
        assert!(close(&lights[1], &[0.54, 0.4212, 0.2592, 1.0]));
        assert_eq!(lights[18], [1.0, 1.0, 1.0, 2.0], "a sign keeps the colour of its texel");
    }

    #[test]
    fn a_row_past_the_codes_is_not_read() {
        let mut settings = MapSettings::day("en").scene.model_lighting;
        settings.lights = vec![ModelLight { on: 0.0, off: None, color: None, brightness: 1.0 }; 30];
        let lights = ModelTileLightingUniform::new(&settings, 1.0, 16.0).vectors;
        assert!(lights[1..=LIGHT_COUNT].iter().all(|light| light[3] == TEXTURE_COLOR));
        // Extra codes must not reach the sun, sky or horizon slots reserved for lit_by.
        assert_eq!(lights[1 + LIGHT_COUNT..], [[0.0; 4]; 3]);
    }

    #[test]
    fn the_shipped_files_part_in_the_darkness_alone() {
        let (day, night) = (MapSettings::day("en").scene.model_lighting, MapSettings::night("en").scene.model_lighting);
        assert_eq!((day.darkness, night.darkness), (0.0, 1.0));
        assert_eq!(night, ModelLightingSettings { darkness: 1.0, ..day });
    }

    #[test]
    fn a_darkness_is_held_to_its_range_and_one_that_is_no_number_is_refused() {
        assert_eq!([3.0, -3.0, 0.4].map(ModelLightingSettings::clamped_darkness), [Some(1.0), Some(0.0), Some(0.4)]);
        assert_eq!([f64::NAN, f64::INFINITY].map(ModelLightingSettings::clamped_darkness), [None; 2]);
    }
}
