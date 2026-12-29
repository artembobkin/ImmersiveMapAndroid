// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! What surrounds the map: space behind the globe and its stars, the
//! globe's atmosphere, the flat map's sky and the fog on its ground. The
//! web's `SpaceSettings`, `StarfieldSettings`, `AtmosphereSettings`,
//! `FogSettings` and `GroundFogSettings` (`configuration/scene-settings.ts`),
//! every value read from the style file's `scene` group
//! (`MapSettings::from_style_file`), and the world pass's clear colour
//! (`render/frame-clear-color.ts`, the Swift `RenderFrameClearColor`).

use map_style::support::{RgbCurve, RgbaCurve, ZoomCurve};
use serde::Deserialize;

use crate::globe::GlobeLightSettings;

/// Space behind the globe and the stars.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpaceSettings {
    /// The colour of space behind the globe and the stars, RGBA in 0...1,
    /// in sRGB as the target takes it.
    pub clear_color: RgbaCurve,
    /// Leaves everything outside the globe unpainted: the frame is cleared
    /// to a transparent pixel and no star is drawn, so whatever the host
    /// puts behind the map shows through a translucent surface.
    /// `clear_color` is then ignored. The globe itself stays opaque, and
    /// the flat map still covers the view with the map's colour.
    pub is_transparent: bool,
}

/// The stars around the globe (`starfield::make_stars` reads them).
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StarfieldSettings {
    /// How many stars; 0 draws none, and space still shows.
    pub star_count: u32,
    /// The sprites' size range, before the scale of the star sphere.
    pub size_min: f64,
    pub size_max: f64,
    pub brightness_min: f64,
    pub brightness_max: f64,
    /// The stars' own projection's planes, apart from the map's, so the
    /// map's depth precision is untouched.
    pub near: f64,
    pub far: f64,
    /// The star sphere's radius, in globe radii.
    pub radius_scale: f64,
}

/// The globe's atmosphere: a dense band hugging the limb, a wide faint
/// glow into space, a whitening at the edge and a narrow rim over the
/// surface, brighter on the sun's side.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AtmosphereSettings {
    pub is_enabled: bool,
    /// Its colour, RGB in 0...1.
    pub color: RgbCurve,
    pub intensity: ZoomCurve,
    /// The shell's thickness by the camera zoom, a scale of its widths:
    /// thick round the whole planet, thin as the camera comes down.
    pub thickness: ZoomCurve,
    /// How much darker the halo is on the night side, 0 to 1.
    pub sun_influence: ZoomCurve,
}

/// The flat map's sky above the horizon line: the horizon's colour at the
/// line, glowing into the sky's colour above it. Off, nothing is painted
/// above the line but the map's colour.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FogSettings {
    pub is_enabled: bool,
    pub sky_color: RgbCurve,
    pub horizon_color: RgbCurve,
}

/// The fog on the flat map's ground: thickest at the ground, thinning by e
/// every `height_meters` up, gathered along the view ray past
/// `start_distance_meters` and coming in over `start_softness_meters`. The
/// lengths and the density follow the camera zoom (read geometrically
/// between their stops), so the far ground fades into the air at every
/// scale. The globe has none.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GroundFogSettings {
    pub is_enabled: bool,
    pub density_per_kilometer: ZoomCurve,
    pub height_meters: ZoomCurve,
    pub start_distance_meters: ZoomCurve,
    pub start_softness_meters: ZoomCurve,
    /// Its colour; `None` for the air's horizon colour (`FogSettings`).
    pub color: Option<RgbCurve>,
    /// The most it veils, 0 to 1, by the camera zoom.
    pub maximum_opacity: ZoomCurve,
    /// Whether it veils the buildings and the models too.
    pub veils_buildings: bool,
    /// Whether the fog takes the sky's colour above the horizon line, as
    /// the sky behind a veiled building is.
    pub takes_sky_color: bool,
    /// Whether its heights are from sea level rather than the plane the
    /// ground is drawn from (the same until the relief is drawn).
    pub heights_from_sea_level: bool,
    /// The altitude the density is stated at, with the heights from sea level.
    pub base_altitude_meters: f64,
}

/// The buildings of the flat map (the web's `ExtrusionSettings`), which come
/// in tiles of their own from zoom 11 on (`BuildingTilesSettings`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExtrusionSettings {
    /// The camera zoom the buildings stand from, short of it they lie flat. Infinity stands none.
    pub buildings_minimum_zoom: f64,
    /// How long a tile's buildings take to rise out of the ground, from the
    /// frame they first draw in. Zero stands them up at once.
    pub rise_seconds: f64,
    /// How many zooms coarser the buildings' tiles are for each doubling of
    /// their distance from the eye. 0 leaves the zooms of the map's rings.
    pub buildings_distance_zoom_drop: f64,
    /// The colours of the standing buildings by the height of their roofs,
    /// each mixed into the style's fill by its alpha and read smoothly
    /// between two heights. Empty for the style's fill alone.
    pub building_height_colors: Vec<BuildingHeightColor>,
}

/// One stop of the buildings' colour by the height of the roof.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BuildingHeightColor {
    /// The roof's height above the ground in metres, at the end of the rise.
    pub height_meters: f64,
    /// RGB and how much of it is mixed into the building's fill, each in 0...1.
    pub color: [f32; 4],
}

/// The daylight of a city on the flat map without relief (the web's
/// `CityLightingSettings`): the plain extruded buildings differ a little in
/// tone, their roofs are lighter, their walls warmer toward the sun and
/// cooler away from it. Every strength is a curve of the camera zoom and
/// zero in the day's file and the night's: at zero nothing of it is drawn.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CityLightingSettings {
    /// How far a building's brightness may differ from its style's fill, 0
    /// to 0.1. The tiles carry the tones only when the theme says so
    /// (`features.buildingTones`).
    pub building_variation: ZoomCurve,
    /// The colour the tones run along.
    pub building_variation_tint: [f32; 3],
    /// How much lighter a face turned to the sky is, 0 to 0.1.
    pub roof_light: ZoomCurve,
    /// How far a wall is tinted by its side, 0 to 0.1.
    pub wall_tint: ZoomCurve,
    /// The colour shift of a wall facing the sun at a tint of one.
    pub wall_tint_axis: [f32; 3],
}

/// The city's daylight on the buildings at a camera zoom.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuildingLighting {
    pub variation: f32,
    pub variation_tint: [f32; 3],
    pub roof_light: f32,
    pub wall_tint: f32,
    pub wall_tint_axis: [f32; 3],
}

impl CityLightingSettings {
    /// The buildings' lighting at `zoom`, `None` with every strength zero or
    /// off the plane: it is the flat map's without relief.
    pub fn buildings_at(&self, zoom: f64, on_plane: bool) -> Option<BuildingLighting> {
        if !on_plane {
            return None;
        }
        let at = |curve: &ZoomCurve| { let value = curve.value_f64(zoom); if value.is_finite() { value.clamp(0.0, 0.1) as f32 } else { 0.0 } };
        let (variation, roof_light, wall_tint) = (at(&self.building_variation), at(&self.roof_light), at(&self.wall_tint));
        (variation > 0.0 || roof_light > 0.0 || wall_tint > 0.0).then_some(BuildingLighting { variation, variation_tint: self.building_variation_tint, roof_light, wall_tint, wall_tint_axis: self.wall_tint_axis })
    }
}

/// The places in the buildings' height colours (tile-extruded-look.wgsl `kHeightColorCount`).
pub const BUILDING_HEIGHT_COLOR_COUNT: usize = 256;

/// The buildings' height colours as the shader reads them: a ramp from the
/// ground to the highest stop, a colour and its share a place, and the
/// places a metre spans. `None` without colours.
pub fn building_height_ramp(colors: &[BuildingHeightColor]) -> Option<(Vec<f32>, f32)> {
    let mut stops: Vec<&BuildingHeightColor> = colors.iter().filter(|stop| stop.height_meters.is_finite()).collect();
    if stops.is_empty() {
        return None;
    }
    stops.sort_by(|a, b| a.height_meters.total_cmp(&b.height_meters));
    let last = BUILDING_HEIGHT_COLOR_COUNT - 1;
    let height = stops[stops.len() - 1].height_meters.max(1.0);
    let mut ramp = Vec::with_capacity(BUILDING_HEIGHT_COLOR_COUNT * 4);
    let mut upper = 0;
    for place in 0..=last {
        let meters = height * place as f64 / last as f64;
        while upper < stops.len() && stops[upper].height_meters <= meters {
            upper += 1;
        }
        let (a, b) = (stops[upper.saturating_sub(1)], stops[upper.min(stops.len() - 1)]);
        let t = if std::ptr::eq(a, b) { 0.0 } else { map_geo::ease::smoothstep(a.height_meters, b.height_meters, meters) as f32 };
        ramp.extend((0..4).map(|channel| a.color[channel] + (b.color[channel] - a.color[channel]) * t));
    }
    Some((ramp, (last as f64 / height) as f32))
}

/// The trees of the woods and the parks on the flat map (the web's
/// `TreeSettings`): they stand in the map's tiles from zoom 14 on, and need
/// the tree models the host ships (`TileSettings::with_trees`).
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TreeSettings {
    pub is_enabled: bool,
    /// The camera zoom the trees stand from.
    pub minimum_zoom: f64,
    /// The camera zoom a tile draws all its trees from: below it, half as
    /// many with every zoom, thinned evenly.
    pub full_density_zoom: f64,
    /// The camera zoom the model's near level is drawn from, its far one below.
    pub near_detail_zoom: f64,
    /// The share of the view's height under which a tree is drawn as a
    /// picture of its model, a quad for the model's hundreds of triangles.
    /// 0 draws every tree as its model.
    pub sprite_screen_height: f64,
    /// The most trees a tile stands: a change parses the tiles again.
    pub maximum_per_tile: i32,
    /// The camera zooms over which the trees a finer tile adds to its
    /// parent's grow to their size, from the zoom the finer tiles come in.
    /// Zero stands them whole at once.
    pub infill_growth_zooms: f64,
}

/// The evening and the night of the models of the map's buildings (the Swift
/// `ModelLightingSettings`): their walls darken evenly with `darkness`, and
/// the lights in their windows and signs switch on and off at thresholds of
/// it. Only those models: the extruded buildings, the ground, the roads and
/// the app's own scene models take the colours of the style and do not
/// follow it. Read by the frame, with nothing loaded or prepared again.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelLightingSettings {
    /// How dark it is, 0 for the day and 1 for the night, the evening about
    /// 0.4. The app's own value holds over this one (`MapEngine::set_darkness`).
    pub darkness: f64,
    /// What a model's colour is multiplied by at `darkness` 1. At 0 the
    /// colour is the texture's own, and between the two the factor runs
    /// evenly. A window that is lit does not take it.
    pub night_tint: RgbCurve,
    /// The lights the models' textures name by their place here, the first
    /// for the code 0 (`model_tile::contents`). A code with no row never lights.
    pub lights: Vec<ModelLight>,
    /// How much of the sky a curtain wall's glass shows by day, 0...1.
    pub glass_reflection: f64,
}

impl ModelLightingSettings {
    /// The codes a model's texture can name, and so the most lights that are read.
    pub const MAXIMUM_LIGHT_COUNT: usize = 24;

    /// A darkness held to 0...1, `None` for one that is not a finite number.
    pub fn clamped_darkness(darkness: f64) -> Option<f64> {
        darkness.is_finite().then(|| darkness.clamp(0.0, 1.0))
    }
}

/// A light of the models' windows or signs. It burns at its full brightness
/// from `on` to `off`, with no fade at either end, and neither a shadow nor
/// the night's tint darkens it. The ground fog veils it.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct ModelLight {
    /// The darkness the light switches on at, itself included.
    pub on: f64,
    /// The darkness the light switches off at, itself included. `None` for
    /// a light that burns to the end of the night.
    pub off: Option<f64>,
    /// The light's colour. `None` for the texture's own, as a sign has.
    pub color: Option<[f32; 3]>,
    /// What the light's colour is multiplied by.
    pub brightness: f32,
}

impl ModelLight {
    /// Whether the light burns at a darkness.
    pub fn is_lit(&self, darkness: f64) -> bool {
        darkness >= self.on && self.off.is_none_or(|off| darkness < off)
    }
}

/// The static sun of the flat map (the web's `SceneLightSettings`): the
/// direction toward the light, +x east, +y north, +z up. The trees are lit by it.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneLightSettings {
    pub direction: [f32; 3],
}

/// What surrounds the map: the scene group of the map's settings.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SceneSettings {
    pub space: SpaceSettings,
    pub starfield: StarfieldSettings,
    pub atmosphere: AtmosphereSettings,
    /// The flat map's sky.
    pub fog: FogSettings,
    pub ground_fog: GroundFogSettings,
    /// The air over the mountains (`scene.mountainGroundFog`): where the
    /// relief reads the country around the camera as mountains, the ground
    /// fog blends toward it by the reading's mountainousness
    /// (`ground_fog::resolve`), `None` for one air everywhere.
    pub mountain_ground_fog: Option<GroundFogSettings>,
    pub extrusion: ExtrusionSettings,
    pub trees: TreeSettings,
    /// The daylight on the plain buildings of the flat map.
    pub city_lighting: CityLightingSettings,
    /// How the models of the map's buildings look in the evening and at night.
    pub model_lighting: ModelLightingSettings,
    pub light: SceneLightSettings,
    /// The shadows the light casts on the flat map.
    pub shadows: crate::shadows::ShadowSettings,
    /// The sun on the globe.
    pub globe_light: GlobeLightSettings,
}

/// The world pass's clear colour: space for as long as the surface is the
/// sphere, most of the unroll included, so the stars stay through the
/// morph, and the map's colour from the surface switch on, where it shows
/// under a tile that has not arrived. Over the air handover (`mix`, the
/// presentation's `air_handover` at the frame's transition) space
/// brightens into the map's colour.
///
/// Transparent space clears to a transparent pixel and reaches the map's
/// colour through premultiplied values: a surface composited as
/// premultiplied alpha would be tinted by a colour at zero alpha.
pub fn frame_clear_color(mix: f64, space: &SpaceSettings, zoom: f64, map_color: [f64; 4]) -> [f64; 4] {
    let space_color = if space.is_transparent { [0.0; 4] } else { space.clear_color.value_f64(zoom) };
    let target = if space.is_transparent { [map_color[0] * map_color[3], map_color[1] * map_color[3], map_color[2] * map_color[3], map_color[3]] } else { map_color };
    let at = |i: usize| space_color[i] + (target[i] - space_color[i]) * mix;
    [at(0), at(1), at(2), at(3)]
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAP: [f64; 4] = [0.8, 0.6, 0.4, 1.0];

    #[test]
    fn space_brightens_into_the_map_over_the_handover() {
        let space = crate::settings::day().scene.space;
        assert_eq!(frame_clear_color(0.0, &space, 3.0, MAP), space.clear_color.value_f64(3.0));
        assert_eq!(frame_clear_color(1.0, &space, 3.0, MAP), [0.8, 0.6, 0.4, 1.0]);
        let half = frame_clear_color(0.5, &space, 3.0, MAP);
        assert!((half[0] - 0.404).abs() < 1e-6 && (half[2] - 0.216).abs() < 1e-6);
    }

    #[test]
    fn transparent_space_reaches_the_map_through_premultiplied_values() {
        let space = SpaceSettings { is_transparent: true, ..crate::settings::day().scene.space };
        assert_eq!(frame_clear_color(0.0, &space, 3.0, MAP), [0.0, 0.0, 0.0, 0.0]);
        let translucent = frame_clear_color(1.0, &space, 3.0, [0.8, 0.6, 0.4, 0.5]);
        assert_eq!(translucent, [0.4, 0.3, 0.2, 0.5]);
        let half = frame_clear_color(0.5, &space, 3.0, MAP);
        assert!((half[0] - 0.4).abs() < 1e-12 && (half[3] - 0.5).abs() < 1e-12);
    }
}
