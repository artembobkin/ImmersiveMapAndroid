// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! What the flat map's buildings are drawn with: the tiles' parts in
//! view, the rise (`ExtrusionRise`), the pipeline (the web's
//! `StandingPipelines`, the buildings' half), and what the buildings tell
//! the frame (`FrameRoofs`, `StandingBuildings`). The tiles they come in are
//! `building_tiles`, and which of them draw is the core's
//! `map_frame::buildings::coverage`.
//!
//! The buildings are opaque geometry drawn straight into the world pass
//! before the ground, which then fails its depth test under them. They
//! raise the stencil's surface mask bit where they land, so nothing lying
//! on the ground paints over them. They draw from zoom 11 on, on the flat
//! map only, and stand from a camera zoom on
//! (`ExtrusionSettings::buildings_minimum_zoom`). Each tile's grow out of the
//! ground from the frame they first stand in, and a tile taking over from
//! the tiles that stood there keeps their height. Short of that zoom, in
//! tiles coarser than the ones that rise, and in a tile whose style raises
//! none, they lie flat on the ground and cast nothing.
//!
//! On the ground relief each building stands level at the terrain's height
//! under its anchor (`BuildingReliefLifts`), by the pipelines' relief
//! variants, which the relief makes (`relief: true`).

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Arc, Mutex};

use ash::vk;
use map_frame::buildings::coverage;
use map_frame::planner::{Slot, T};

use crate::versioned_tiles::share_ground;
use crate::vulkan::passes::{FramePass, Subpass};
use crate::vulkan::pipeline::{Color, Cull, DepthTest, StencilTest, VertexBuffer};
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Device, GroupLayout, Pipeline, PipelineDescription, VulkanError};

/// The deepest zoom of the tileset until the archive's header says: the
/// map's tiles service (the web's `provisionalMaximumZoomLevel`).
pub const PROVISIONAL_DEEPEST_ZOOM: i32 = 15;

/// The 12-byte extruded vertex (`ExtrudedVertexIn`).
pub const EXTRUDED_VERTEX_STRIDE: u64 = 12;

/// The four quarters of a tile, the squares of its children: 0 north-west,
/// 1 north-east, 2 south-west, 3 south-east (x east, y south). The trees keep
/// to them, and what is out of view is told by them.
pub const QUARTER_COUNT: usize = 4;
/// Every quarter: the mask a whole tile draws with.
pub const QUARTERS_ALL: u8 = 0b1111;

/// The steps of a tile's rise the light's windows follow (the web's
/// `riseShadowSteps`): a rising tile's buildings cast into a window drawn
/// again at each step, not at every frame of the rise, the last step being
/// the full height.
pub const RISE_SHADOW_STEPS: f64 = 6.0;

/// The step of the rise a tile's buildings cast at, from its height scale:
/// 0 near the ground, [`RISE_SHADOW_STEPS`] at the full height.
pub fn rise_shadow_step(height_scale: f64) -> u8 {
    (height_scale.clamp(0.0, 1.0) * RISE_SHADOW_STEPS).floor() as u8
}

/// The light's windows taking turns when only what casts into them has
/// changed, as on the web (`mayDeferCasterChange`): while the buildings
/// rise, a frame draws one window's map, not two. One window a frame may
/// wait, the near and the far by turns, and never twice running, so a
/// window's map is at most a frame behind its casters.
#[derive(Debug, Default)]
pub struct CasterTurns {
    /// Whose turn it is to wait this frame: the far window's when set.
    far_waits: bool,
    /// The windows whose change waited in the last frame.
    waited: [bool; 2],
}

impl CasterTurns {
    /// Starts a frame: the turn passes to the other window.
    pub fn next_frame(&mut self) {
        self.far_waits = !self.far_waits;
    }

    /// Whether `window` (0 the near, 1 the far) draws its map this frame.
    /// `changed`: what the map would hold differs from what it holds.
    /// `casters_alone`: under the same fit, the change is what casts, and
    /// nothing moving casts into the window (a model on its path draws at once).
    /// `both`: the frame has both windows, so one may wait for the other.
    pub fn draws(&mut self, window: usize, changed: bool, casters_alone: bool, both: bool) -> bool {
        let waits = changed && casters_alone && both && window == usize::from(self.far_waits) && !self.waited[window];
        self.waited[window] = waits;
        changed && !waits
    }

    /// Whether a window's change waited this frame: the next frame draws it, so frames keep coming.
    pub fn is_waiting(&self) -> bool {
        self.waited.contains(&true)
    }

    /// Forgets the waits, as when the maps are made again.
    pub fn clear(&mut self) {
        *self = CasterTurns::default();
    }
}

/// The height no building or tree reaches, in the flat world's units: 2 km
/// at the equator, more than any tower at any latitude the map draws.
pub fn standing_ceiling(render_map_size: f64) -> f64 {
    render_map_size * 2000.0 / 40_075_016.686
}

/// Whether the box from `minimum` to `maximum` may show: false only when its
/// eight corners lie past one plane of the clip volume. The depth is not
/// tested. `m` is column-major.
pub fn box_may_show(m: &[f64; 16], minimum: [f64; 3], maximum: [f64; 3]) -> bool {
    let (mut left, mut right, mut below, mut above, mut behind) = (0, 0, 0, 0, 0);
    for corner in 0..8 {
        let [x, y, z] = [0, 1, 2].map(|axis| if (corner >> axis) & 1 == 0 { minimum[axis] } else { maximum[axis] });
        let cx = m[0] * x + m[4] * y + m[8] * z + m[12];
        let cy = m[1] * x + m[5] * y + m[9] * z + m[13];
        let cw = m[3] * x + m[7] * y + m[11] * z + m[15];
        left += i32::from(cx < -cw);
        right += i32::from(cx > cw);
        below += i32::from(cy < -cw);
        above += i32::from(cy > cw);
        behind += i32::from(cw <= 0.0);
    }
    left < 8 && right < 8 && below < 8 && above < 8 && behind < 8
}

/// The quarters of `mask` in view (`visibleQuarters`): the tile is the
/// square from (`origin_x`, `origin_y`) of side `size`, y up (north at the
/// top), standing from the lower of `heights` up to the higher: from the
/// plane up to the tallest building's height, or on the relief from its
/// lowest lift to its highest lift and that height. A tile kept whole draws
/// all its quarters or none.
pub fn visible_quarters(projection_view: &[f64; 16], origin_x: f64, origin_y: f64, size: f64, heights: [f64; 2], mask: u8, by_quarters: bool) -> u8 {
    visible_quarters_within(projection_view, origin_x, origin_y, size, heights, mask, by_quarters, 0.0)
}

/// `visible_quarters` with a margin on the ground around each square: the
/// crowns and the shadows that hang over a quarter's edges.
#[allow(clippy::too_many_arguments)]
pub fn visible_quarters_within(projection_view: &[f64; 16], origin_x: f64, origin_y: f64, size: f64, [floor, ceiling]: [f64; 2], mask: u8, by_quarters: bool, margin: f64) -> u8 {
    let may_show = |x: f64, y: f64, side: f64| box_may_show(projection_view, [x - margin, y - margin, floor], [x + side + margin, y + side + margin, ceiling]);
    if !by_quarters {
        return if may_show(origin_x, origin_y, size) { mask } else { 0 };
    }
    let half = size / 2.0;
    let mut visible = 0;
    for quarter in 0..QUARTER_COUNT {
        if mask & (1 << quarter) == 0 {
            continue;
        }
        let x = origin_x + (quarter & 1) as f64 * half;
        let y = origin_y + if quarter >> 1 == 0 { half } else { 0.0 };
        if may_show(x, y, half) {
            visible |= 1 << quarter;
        }
    }
    visible & QUARTERS_ALL
}

/// The quarters of `mask` not wholly inside a hole of the shadow map's far
/// window (the web's `quartersOutsideDisc`), of a tile placed as in
/// `visible_quarters`. A tile kept whole is tested whole.
pub fn quarters_outside(hole: &crate::shadows::CasterHole, origin_x: f64, origin_y: f64, size: f64, mask: u8, by_quarters: bool) -> u8 {
    let is_inside = |x: f64, y: f64, side: f64| hole.holds([x, y], [x + side, y + side]);
    if !by_quarters {
        return if is_inside(origin_x, origin_y, size) { 0 } else { mask };
    }
    let half = size / 2.0;
    let mut outside = 0;
    for quarter in 0..QUARTER_COUNT {
        let (x, y) = (origin_x + (quarter & 1) as f64 * half, origin_y + if quarter >> 1 == 0 { half } else { 0.0 });
        if mask & (1 << quarter) != 0 && !is_inside(x, y, half) {
            outside |= 1 << quarter;
        }
    }
    outside & QUARTERS_ALL
}

/// Whether two squares share ground: one holds the other, in the same world
/// copy (the rise's hand-over).
pub fn squares_overlap(a: &Slot, b: &Slot) -> bool {
    a.wrap == b.wrap && share_ground(a.tile, b.tile)
}

/// How far the parts of a layer of standing things have risen out of the
/// ground (`ExtrusionRise`): 0 not drawn, 1 at full height. A part rises
/// over `seconds` from the frame it is first drawn in, and is forgotten once
/// a frame leaves it out. The first frame stands its parts up at once, and a
/// part taking the place of parts the last frame drew goes on from the
/// furthest risen of them.
#[derive(Debug, Default)]
pub struct ExtrusionRise<K: Eq + Hash + Clone> {
    start_times: HashMap<K, f64>,
    last_time: Option<f64>,
    seconds: f64,
    animating: bool,
}

impl<K: Eq + Hash + Clone> ExtrusionRise<K> {
    pub fn new() -> ExtrusionRise<K> {
        ExtrusionRise { start_times: HashMap::new(), last_time: None, seconds: 0.0, animating: false }
    }

    /// Whether a part is still rising and the frames have to keep coming.
    pub fn is_animating(&self) -> bool {
        self.animating
    }

    /// Starts the parts first drawn in this frame and forgets the ones it
    /// leaves out. `keys` are the parts the frame draws, `overlaps` names
    /// the last frame's parts a new part takes the place of.
    pub fn advance(&mut self, keys: &[K], time: f64, seconds: f64, overlaps: impl Fn(&K, &K) -> bool) {
        self.advance_over(keys, time, seconds, overlaps, |_| None);
    }

    /// `advance` over things of another layer: `standing_since` says since
    /// when something has stood where a new part comes in, and the part
    /// goes on from there if that is further risen.
    pub fn advance_over(&mut self, keys: &[K], time: f64, seconds: f64, overlaps: impl Fn(&K, &K) -> bool, standing_since: impl Fn(&K) -> Option<f64>) {
        let is_first_frame = self.last_time.is_none();
        self.last_time = Some(time);
        self.seconds = seconds;
        let mut drawn: HashMap<K, f64> = HashMap::new();
        for key in keys {
            if drawn.contains_key(key) {
                continue;
            }
            let start = match self.start_times.get(key) {
                Some(&start) => start,
                None if is_first_frame => f64::NEG_INFINITY,
                None => self.start_times.iter().filter(|(previous, _)| overlaps(key, previous)).map(|(_, &start)| start).chain(standing_since(key)).fold(time, f64::min),
            };
            drawn.insert(key.clone(), start);
        }
        self.start_times = drawn;
        self.animating = seconds > 0.0 && self.start_times.values().any(|&start| time - start < seconds);
    }

    /// When a part began to rise, `None` for one the frame does not draw.
    pub fn start_time(&self, key: &K) -> Option<f64> {
        self.start_times.get(key).copied()
    }

    /// 0 to 1, linear in time; 0 for a part the frame does not draw.
    pub fn progress(&self, key: &K, time: f64) -> f64 {
        let Some(&start) = self.start_times.get(key) else { return 0.0 };
        if self.seconds <= 0.0 {
            return 1.0;
        }
        ((time - start) / self.seconds).clamp(0.0, 1.0)
    }

    /// The progress eased out: quick from the ground, settling at the top.
    pub fn height_scale(&self, key: &K, time: f64) -> f64 {
        if !self.start_times.contains_key(key) {
            return 0.0;
        }
        let remaining = 1.0 - self.progress(key, time);
        1.0 - remaining * remaining * remaining
    }
}

/// What the buildings' groups hold (`StandingPipelines`, the world half).
#[derive(Clone)]
pub struct BuildingLayouts {
    /// The standing frame (standing-frame.wgsl), which the trees read too.
    pub standing_frame: GroupLayout,
    /// A tile's building styles.
    pub styles: GroupLayout,
    /// The relief's lifts (group 3): bound empty off the relief.
    pub lifts: GroupLayout,
}

impl BuildingLayouts {
    pub fn new(device: &Arc<Device>) -> Result<BuildingLayouts, VulkanError> {
        use Binding::{Image, Sampler, Storage, Uniform};
        Ok(BuildingLayouts {
            // The camera, the buildings' fog, the shadows and their map with
            // its sampler, the trees' frame, an unread place, the palette.
            standing_frame: GroupLayout::new(device, "standing frame", &[Uniform, Uniform, Uniform, Image, Sampler, Uniform, Uniform, Storage])?,
            styles: GroupLayout::new(device, "extruded styles", &[Storage])?,
            lifts: GroupLayout::new(device, "building lifts", &[Storage, Uniform])?,
        })
    }
}

pub const BUILDING_LIFT_UNIFORM_BYTES: u64 = 16;
/// The trees' frame uniform (`TreeFrame`): the light.
pub const TREE_FRAME_BYTES: u64 = 16;

/// The extruded vertex: the position fetched as four sint16 (the fourth
/// unused), the normal as snorm8, the style index and the building's
/// ordinal in its tile.
const EXTRUDED_VERTEX: VertexBuffer<'static> = VertexBuffer {
    stride: EXTRUDED_VERTEX_STRIDE as u32,
    is_per_instance: false,
    attributes: &[(0, vk::Format::R16G16B16A16_SINT, 0), (1, vk::Format::R8G8_SNORM, 6), (2, vk::Format::R8_SNORM, 8), (3, vk::Format::R8_UINT, 9), (4, vk::Format::R16_UINT, 10)],
};

/// What stands on the ground: the scene depth, written, and the surface bit
/// raised where it lands, so nothing lying on the ground paints over it, or
/// the flat surface bit, as the draw's reference says. Both are written, so
/// the nearest surface of a pixel is the one that marks it.
pub(crate) const STANDING_DEPTH: DepthTest = DepthTest { compare: vk::CompareOp::LESS_OR_EQUAL, writes: true, bias: 0 };
pub(crate) const STANDING_STENCIL: StencilTest = StencilTest { compare: vk::CompareOp::ALWAYS, pass: vk::StencilOp::REPLACE, read_mask: 0, write_mask: super::pipelines::stencil::COVERED_MASK };

/// The override constants of the buildings' variant, lifted onto the relief with `relief`.
fn extruded_constants(relief: bool) -> [(&'static str, f64); 1] {
    [("kExtrudedRelief", if relief { 1.0 } else { 0.0 })]
}

/// The bytes of the buildings' look (tile-extruded-look.wgsl `BuildingLook`):
/// the strengths and the two tints, then the height colours.
pub const BUILDING_LOOK_BYTES: u64 = 48 + crate::scene::BUILDING_HEIGHT_COLOR_COUNT as u64 * 16;

/// The buildings' pipeline, over the tiles' draw records (`draws`), each
/// building lifted by its lift (group 3) with `relief`.
pub fn building_pipeline(device: &Arc<Device>, pass: &FramePass, layouts: &BuildingLayouts, draws: &GroupLayout, relief: bool) -> Result<Pipeline, VulkanError> {
    building_pipeline_of(device, pass, layouts, draws, relief, false)
}

/// The buildings' pipeline with the frame's look (tile-extruded-look.wgsl):
/// the colours by height and the city's daylight. Made when a frame first
/// asks for a look, as a map without one never does.
pub fn building_look_pipeline(device: &Arc<Device>, pass: &FramePass, layouts: &BuildingLayouts, draws: &GroupLayout, relief: bool) -> Result<Pipeline, VulkanError> {
    building_pipeline_of(device, pass, layouts, draws, relief, true)
}

fn building_pipeline_of(device: &Arc<Device>, pass: &FramePass, layouts: &BuildingLayouts, draws: &GroupLayout, relief: bool, look: bool) -> Result<Pipeline, VulkanError> {
    let file = if look { "tile/shaders/tile-extruded-look.wgsl" } else { "tile/shaders/tile-extruded.wgsl" };
    let shader = Shader::new(if look { "tile extruded look" } else { "tile extruded" }, &map_shaders::module(file).unwrap_or_else(|error| panic!("{error}")))?;
    Pipeline::new(
        device,
        pass,
        &PipelineDescription {
            name: match (look, relief) {
                (false, false) => "tile extruded",
                (false, true) => "tile extruded relief",
                (true, false) => "tile extruded look",
                (true, true) => "tile extruded look relief",
            },
            shader: &shader,
            constants: &extruded_constants(relief),
            vertex: if look { "tileExtrudedLookVertex" } else { "tileExtrudedVertex" },
            fragment: if look { "tileExtrudedLookFragment" } else { "tileExtrudedFragment" },
            groups: &[&layouts.standing_frame, draws, &layouts.styles, &layouts.lifts],
            buffers: &[EXTRUDED_VERTEX],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            // The walls and the lids are wound clockwise (the parser forces the exterior ring so).
            cull: Cull::CounterClockwise,
            depth: STANDING_DEPTH,
            stencil: Some(STANDING_STENCIL),
            color: Color::Replaced,
            subpass: Subpass::World,
        },
    )
}

/// The buildings into a window of the light: their depths alone, both
/// faces, by the light's matrix in each draw record (`tileExtrudedShadowVertex`).
/// It reads the draw records and the lifts, and nothing of the frame.
///
/// With `far_faces` the faces turned to the light are culled: what a building
/// a model stands in for casts by. The map then holds the far side of its
/// box, the model inside the box stands before it and is not in its own
/// building's shadow, and the ground and the neighbours behind are. Every
/// pass draws upside down alike, so the front face is the world pass's.
pub fn caster_pipeline(device: &Arc<Device>, pass: &FramePass, layouts: &BuildingLayouts, draws: &GroupLayout, relief: bool, far_faces: bool) -> Result<Pipeline, VulkanError> {
    let shader = Shader::new("tile extruded", &map_shaders::module("tile/shaders/tile-extruded.wgsl").unwrap_or_else(|error| panic!("{error}")))?;
    let nothing = GroupLayout::new(device, "nothing", &[])?;
    Pipeline::new(
        device,
        pass,
        &PipelineDescription {
            name: match (relief, far_faces) {
                (false, false) => "tile extruded casters",
                (true, false) => "tile extruded relief casters",
                (false, true) => "tile extruded far casters",
                (true, true) => "tile extruded relief far casters",
            },
            shader: &shader,
            constants: &extruded_constants(relief),
            vertex: "tileExtrudedShadowVertex",
            fragment: "",
            groups: &[&nothing, draws, &nothing, &layouts.lifts],
            buffers: &[VertexBuffer { stride: EXTRUDED_VERTEX_STRIDE as u32, is_per_instance: false, attributes: &[(0, vk::Format::R16G16B16A16_SINT, 0), (4, vk::Format::R16_UINT, 10)] }],
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            cull: if far_faces { Cull::Clockwise } else { Cull::None },
            depth: STANDING_DEPTH,
            stencil: None,
            color: Color::Kept,
            subpass: Subpass::World,
        },
    )
}

/// The height scale of a tile lying flat: kept off zero, since the roofs'
/// normals come out of the scaled matrix.
pub const FLAT_HEIGHT_SCALE: f64 = 0.001;

/// The tile units of z the basemap's style packs a metre of a building's
/// height into at its anchor zoom (`ExtrusionStyle::height_scale`).
const EXTRUSION_UNITS_PER_METRE: f64 = 8.0;

/// The world units a metre of a tile's packed heights spans as they come,
/// whatever the latitude: the tile zoom cancels between the vertices'
/// heights and the tile's matrix (the style's anchor zoom of 16).
fn packed_units_per_metre(render_map_size: f64) -> f64 {
    EXTRUSION_UNITS_PER_METRE * render_map_size / (4096.0 * 65536.0)
}

/// The world units a metre of a building of `tile` is drawn at along z: a
/// metre of the ground at the tile's centre, so a building keeps its
/// proportions at every latitude, as the trees and the models do. By the
/// tile and not the camera, so nothing changes as the camera moves.
pub fn world_units_per_building_metre(tile: T, render_map_size: f64) -> f64 {
    let latitude = map_geo::projection::latitude_from_normalized_world_y((f64::from(tile.y) + 0.5) / 2f64.powi(tile.z));
    map_geo::projection::world_units_per_meter(latitude, render_map_size)
}

/// The z scale of a tile's model matrix: the tile's own scale for a side of
/// `size` world units, its buildings' `height_scale` in the rise, and what
/// stretches the packed heights to `world_units_per_building_metre`.
pub fn model_z_scale(tile: T, size: f64, height_scale: f64) -> f64 {
    size / 4096.0 * height_scale * (world_units_per_building_metre(tile, 1.0) / packed_units_per_metre(1.0))
}

/// How far the buildings the frame draws have risen: what a label on a roof stands by.
#[derive(Debug, Default)]
pub struct FrameRoofs {
    /// Each drawn tile with its rise, 0 to 1, 0 for one lying flat.
    pub rises: Vec<(T, f32)>,
    /// Moves when `rises` does: the labels on the roofs are placed again then.
    pub signature: u64,
}

impl FrameRoofs {
    /// How far the buildings over a label's tile have risen (`coverage::rise_over`).
    pub fn rise_over(&self, tile: T) -> f32 {
        coverage::rise_over(self.rises.iter().copied(), tile)
    }

    /// The world units a metre of a roof over a label's tile stands at now: the buildings' own metre, as far as they have risen.
    pub fn units_per_metre(&self, tile: T, render_map_size: f64) -> f64 {
        world_units_per_building_metre(tile, render_map_size) * f64::from(self.rise_over(tile))
    }
}

/// The frame's roofs, written by the tiles as they place the buildings and read by the labels after them.
pub type SharedRoofs = Arc<Mutex<Arc<FrameRoofs>>>;

/// A tile's buildings standing over its ground, and since when it has risen out of it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StandingBuildings {
    pub square: Slot,
    pub since: f64,
}

/// Where buildings stand, written by the tiles and read by the model tiles:
/// a model coming up over them takes their height. The model tiles update
/// before the tiles, so what they read is the last frame's.
pub type SharedStanding = Arc<Mutex<Vec<StandingBuildings>>>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rising_tile_casts_by_six_steps_the_last_at_its_full_height() {
        assert_eq!(rise_shadow_step(0.0), 0);
        assert_eq!(rise_shadow_step(0.16), 0);
        assert_eq!(rise_shadow_step(0.17), 1);
        assert_eq!(rise_shadow_step(0.999), 5);
        assert_eq!(rise_shadow_step(1.0), 6);
        // Over a whole rise, eased as `ExtrusionRise::height_scale`, the step changes six times.
        let steps: Vec<u8> = (0..=120).map(|frame| rise_shadow_step(1.0 - (1.0 - f64::from(frame) / 120.0).powi(3))).collect();
        assert_eq!(steps.windows(2).filter(|pair| pair[0] != pair[1]).count(), 6);
    }

    #[test]
    fn the_windows_take_turns_while_only_their_casters_change() {
        let mut turns = CasterTurns::default();
        let mut owed = [false; 2];
        let mut drawn = [0; 2];
        for _ in 0..40 {
            turns.next_frame();
            let draws = [0, 1].map(|window| turns.draws(window, true, true, true));
            // One window a frame, and a window that waited draws in the next.
            assert!(!(draws[0] && draws[1]), "both windows drawn in one frame");
            for window in 0..2 {
                assert!(draws[window] || !owed[window], "window {window} waited twice running");
                owed[window] = !draws[window];
                drawn[window] += usize::from(draws[window]);
            }
            assert!(turns.is_waiting());
        }
        assert_eq!(drawn, [20, 20]);

        // A new fit, moving casters, or a frame with the near window alone draws at once.
        for (casters_alone, both) in [(false, true), (true, false)] {
            let mut turns = CasterTurns::default();
            for _ in 0..4 {
                turns.next_frame();
                assert!(turns.draws(0, true, casters_alone, both) && turns.draws(1, true, casters_alone, both));
                assert!(!turns.is_waiting());
            }
        }
        // Nothing changed, nothing drawn, nothing owed.
        let mut turns = CasterTurns::default();
        turns.next_frame();
        assert!(!turns.draws(0, false, true, true) && !turns.draws(1, false, true, true) && !turns.is_waiting());
    }

    fn tile_at(latitude_degrees: f64, z: i32) -> T {
        let [_, y] = map_geo::projection::world_mercator(latitude_degrees.to_radians(), 0.0);
        T { z, x: 0, y: (y * 2f64.powi(z)).floor() as i32 }
    }

    #[test]
    fn a_metre_of_a_building_is_a_metre_of_the_ground_under_it() {
        for latitude in [-54.8, 0.0, 13.75, 48.86, 55.75, 69.6] {
            for z in [13, 14, 15, 16] {
                let ground = map_geo::projection::world_units_per_meter(f64::to_radians(latitude), 1000.0);
                let ratio = world_units_per_building_metre(tile_at(latitude, z), 1000.0) / ground;
                // Within the height of a tile, whose centre speaks for all of it.
                assert!((ratio - 1.0).abs() < 2e-3, "{latitude} at z{z}: {ratio}");
            }
        }
    }

    #[test]
    fn packed_heights_come_back_in_their_metres() {
        for latitude in [-54.8, 0.0, 13.75, 55.75, 69.6] {
            for z in [13, 14, 15, 16] {
                let tile = tile_at(latitude, z);
                // 90 m as the style packs it: 8 units a metre at z16, half as many a zoom up.
                let packed = 90.0 * 8.0 * 2f64.powi(z - 16);
                let size = 1000.0 / 2f64.powi(z);
                let metre = world_units_per_building_metre(tile, 1000.0);
                let metres = |height_scale: f64| packed * model_z_scale(tile, size, height_scale) / metre;
                assert!((metres(1.0) - 90.0).abs() < 1e-9, "{latitude} at z{z}: {}", metres(1.0));
                assert!((metres(0.5) - 45.0).abs() < 1e-9, "half risen, {latitude} at z{z}: {}", metres(0.5));
            }
        }
    }

    #[test]
    fn a_label_stands_at_the_height_of_its_roof() {
        for latitude in [0.0, 13.75, 55.75] {
            let tile = tile_at(latitude, 15);
            for rise in [0.5, 1.0] {
                let roofs = FrameRoofs { rises: vec![(tile, rise)], signature: 0 };
                let roof = 90.0 * 8.0 * 0.5 * model_z_scale(tile, 1000.0 / 32768.0, f64::from(rise));
                let label = 90.0 * roofs.units_per_metre(tile, 1000.0);
                assert!((label / roof - 1.0).abs() < 1e-9, "{latitude} risen {rise}: {label} over {roof}");
            }
        }
    }

    fn square(z: i32, x: i32, y: i32) -> Slot {
        Slot { tile: T { z, x, y }, wrap: 0 }
    }

    #[test]
    fn the_quarters_out_of_view_draw_nothing() {
        // An orthographic camera over the square from (0, 0) to (1, 1): x and y as they are.
        let identity = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        // A tile from (0.5, -2.5) of side 2: only its north-west quarter (0.5..1.5, -1.5..-0.5) reaches into the view.
        assert_eq!(visible_quarters(&identity, 0.5, -2.5, 2.0, [0.0, 0.1], QUARTERS_ALL, true), 0b0001);
        assert_eq!(visible_quarters(&identity, 0.5, -2.5, 2.0, [0.0, 0.1], 0b1110, true), 0);
        assert_eq!(visible_quarters(&identity, 5.0, 5.0, 2.0, [0.0, 0.1], QUARTERS_ALL, true), 0);
        assert_eq!(visible_quarters(&identity, 5.0, 5.0, 2.0, [0.0, 0.1], QUARTERS_ALL, false), 0);
        assert_eq!(visible_quarters(&identity, -0.5, -0.5, 1.0, [0.0, 0.1], 0b0101, false), 0b0101);
    }

    /// A quarter is left out only when its farthest corner lies in the hole.
    #[test]
    fn the_quarters_inside_a_caster_hole_are_left_out() {
        let outside = |center: [f64; 2], radius: f64, mask: u8, by_quarters: bool| quarters_outside(&crate::shadows::CasterHole { center, radius, max_caster_height: 1.0 }, 0.0, 0.0, 2.0, mask, by_quarters);
        assert_eq!(outside([1.0, 1.0], 1.5, QUARTERS_ALL, true), 0);
        assert_eq!(outside([0.0, 0.0], 1.5, QUARTERS_ALL, true), 0b1011, "the south-west quarter alone is inside");
        assert_eq!(outside([0.0, 0.0], 1.2, QUARTERS_ALL, true), QUARTERS_ALL);
        assert_eq!(outside([0.0, 0.0], 1.5, 0b0100, true), 0);
        assert_eq!(outside([0.0, 0.0], 1.5, QUARTERS_ALL, false), QUARTERS_ALL);
        assert_eq!(outside([1.0, 1.0], 1.5, QUARTERS_ALL, false), 0);
    }

    #[test]
    fn the_rise_stands_the_first_frame_up_and_hands_height_over() {
        let mut rise: ExtrusionRise<Slot> = ExtrusionRise::new();
        let coarse = square(14, 10, 10);
        rise.advance(&[coarse], 0.0, 0.6, squares_overlap);
        assert_eq!(rise.height_scale(&coarse, 0.0), 1.0);
        assert!(!rise.is_animating());
        // A child taking over keeps the coarse tile's height; a new square rises.
        let child = square(15, 21, 20);
        let elsewhere = square(15, 0, 0);
        rise.advance(&[child, elsewhere], 1.0, 0.6, squares_overlap);
        assert_eq!(rise.height_scale(&child, 1.0), 1.0);
        assert_eq!(rise.height_scale(&elsewhere, 1.0), 0.0);
        assert!(rise.is_animating());
        let halfway = rise.height_scale(&elsewhere, 1.3);
        assert!((halfway - 0.875).abs() < 1e-12, "eased out: {halfway}");
        rise.advance(&[child, elsewhere], 1.6, 0.6, squares_overlap);
        assert_eq!(rise.height_scale(&elsewhere, 1.6), 1.0);
        assert!(!rise.is_animating());
        // Left out, forgotten: on its return it rises again.
        rise.advance(&[child], 2.0, 0.6, squares_overlap);
        rise.advance(&[child, elsewhere], 3.0, 0.6, squares_overlap);
        assert_eq!(rise.height_scale(&elsewhere, 3.0), 0.0);
        assert_eq!(rise.height_scale(&square(16, 0, 0), 3.0), 0.0, "a part not drawn");
    }

    /// A model over buildings that have stood a while stands at once, and over ones still rising goes on from them.
    #[test]
    fn a_part_over_something_standing_takes_its_height() {
        let mut rise: ExtrusionRise<Slot> = ExtrusionRise::new();
        rise.advance(&[], 0.0, 0.6, squares_overlap);
        let (over, beside) = (square(14, 10, 10), square(14, 12, 10));
        let standing = |key: &Slot| (*key == over).then_some(0.7);
        rise.advance_over(&[over, beside], 1.0, 0.6, squares_overlap, standing);
        assert_eq!((rise.start_time(&over), rise.start_time(&beside)), (Some(0.7), Some(1.0)));
        assert!((rise.progress(&over, 1.0) - 0.5).abs() < 1e-9 && rise.progress(&beside, 1.0) == 0.0);
        // What stood there goes, and the part keeps its own start.
        rise.advance(&[over, beside], 1.1, 0.6, squares_overlap);
        assert_eq!(rise.start_time(&over), Some(0.7));
    }

    /// A rise of zero, the shipped files' own, stands a part up in its first frame and asks for no more frames.
    #[test]
    fn a_rise_of_zero_stands_at_once() {
        let mut rise = ExtrusionRise::new();
        rise.advance(&[1], 1.0, 0.0, |_, _| false);
        rise.advance(&[1, 2], 2.0, 0.0, |_, _| false);
        assert_eq!([1, 2].map(|key| (rise.progress(&key, 2.0), rise.height_scale(&key, 2.0))), [(1.0, 1.0); 2]);
        assert!(!rise.is_animating());
    }

    #[test]
    fn the_shader_reads_the_vertex_and_the_records_as_laid_out_here() {
        let source = map_shaders::module("tile/shaders/tile-extruded.wgsl").expect("the extruded shader");
        let module = naga::front::wgsl::parse_str(&source).expect("parses");
        let draw = module.types.iter().find(|(_, ty)| ty.name.as_deref() == Some("BuildingDraw")).expect("BuildingDraw");
        assert_eq!(draw.1.inner.size(module.to_ctx()) as u64, super::super::pipelines::TILE_DRAW_BYTES, "a building draw is a tile draw record");
        let frame = module.types.iter().find(|(_, ty)| ty.name.as_deref() == Some("TreeFrame")).expect("TreeFrame");
        assert_eq!(frame.1.inner.size(module.to_ctx()) as u64, TREE_FRAME_BYTES);
    }
}
