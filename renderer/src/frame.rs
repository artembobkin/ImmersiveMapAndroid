// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The map's frame, shaped as the web's `render/frame-engine.ts` (the Swift
//! `RenderFrameEngine`): each subsystem updates, says what it has to draw,
//! encodes its GPU work, then draws the layers it owns into the pass that
//! hosts them, in the plan's order (`render_layer`).
//!
//! The web's passes are the shadow map's casters, the ground's shadow mask,
//! the world, the scene depth's resolve, the post-processing and the
//! overlay. This port has the world and the overlay so far, the two halves
//! of one render pass (`vulkan::passes`): the others come with the
//! subsystems that draw into them. The world draws over a depth and a
//! stencil, the overlay over a depth of its own (the labels' halo
//! ordering), and neither leaves the GPU. The road names hidden behind the
//! buildings read the world's depth where the world left it
//! (`FrameContext::scene_depth`).

use map_frame::view::View;

use crate::render_layer::{RenderLayer, RenderPassAvailability, pass_layers};
use crate::vulkan::passes::{FramePass, Targets};
use crate::vulkan::{Device, Frame, Image, Pass, VulkanError};

/// The style's base colours (`BaseColors`) as a frame draws them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameBaseColors {
    pub map: [f32; 4],
    pub north_cap: [f32; 4],
    pub south_cap: [f32; 4],
}

impl FrameBaseColors {
    pub fn resolve(colors: &map_style::style::BaseColors, camera_zoom: f64) -> FrameBaseColors {
        FrameBaseColors { map: colors.map.value(camera_zoom), north_cap: colors.north_cap.value(camera_zoom), south_cap: colors.south_cap.value(camera_zoom) }
    }
}

/// What every subsystem reads of a frame.
pub struct FrameContext<'a> {
    pub frame_number: u64,
    /// The drawable's size, in device pixels.
    pub draw_width: u32,
    pub draw_height: u32,
    pub pixels_per_point: f64,
    /// The camera's planning zoom, the one tiles and style fades answer.
    pub planning_zoom: f64,
    /// The frame's view of the shared core: presentation, render camera, coverage.
    pub view: &'a View<'a>,
    /// The projection-view the GPU draws with, its depth in the GPU's range.
    pub projection_view: [f32; 16],
    /// How far the globe's look has been handed over to the plane's
    /// (`PresentationSettings::air_handover` at the geometry's transition).
    pub globe_handover: f64,
    /// The colours of the style's palette as this frame draws them, RGBA a
    /// colour, in the palette's order (`Palette::resolve_frame` at the
    /// planning zoom): what the tiles' shaders read by place and the labels'
    /// records are filled from.
    pub palette: &'a [f32],
    /// What of the map no tile paints, at the planning zoom as the palette.
    pub base_colors: FrameBaseColors,
    /// The frame's clock, seconds: what animates without the camera, such as the stars' twinkle.
    pub time_seconds: f64,
    /// The fog on the flat map's ground, which what stands on it draws with.
    pub ground_fog: crate::ground_fog::GroundFogUniform,
    /// The fog the buildings draw with: the ground's, or none where it does not veil them (`GroundFogSettings::veils_buildings`).
    pub building_fog: crate::ground_fog::GroundFogUniform,
    /// The world's depth, which the overlay may read at its own pixels.
    pub scene_depth: &'a Image,
    /// Whether the road names hide behind what the world drew nearer.
    pub hides_road_names: bool,
}

/// A feature's drawing, the web's `RenderSubsystem`.
pub trait RenderSubsystem {
    fn name(&self) -> &'static str;
    /// The layers it draws.
    fn layers(&self) -> &'static [RenderLayer];
    /// The frame's CPU work, and what the GPU reads of it written to the
    /// frame's copies, before anything is recorded.
    fn update(&mut self, _context: &FrameContext, _frame: &Frame) -> Result<(), VulkanError> {
        Ok(())
    }
    /// After `update`: what the subsystem's content turns on in the frame's
    /// passes, such as the tile grid's layer when there are tiles.
    fn contribute_availability(&self, _availability: &mut RenderPassAvailability) {}
    /// Draws one of its layers into the half of the pass that hosts it.
    fn encode(&self, layer: RenderLayer, pass: &mut Pass<'_>, context: &FrameContext);
}

/// Updates the subsystems and says which layers the frame draws, the
/// world's and the overlay's, over what the frame has before them.
pub fn update(base: RenderPassAvailability, context: &FrameContext, frame: &Frame, subsystems: &mut [&mut dyn RenderSubsystem]) -> Result<(Vec<RenderLayer>, Vec<RenderLayer>), VulkanError> {
    for subsystem in subsystems.iter_mut() {
        subsystem.update(context, frame)?;
    }
    let mut availability = base;
    for subsystem in subsystems.iter() {
        subsystem.contribute_availability(&mut availability);
    }
    Ok(pass_layers(&availability))
}

/// The picture a frame draws.
pub struct Picture<'a> {
    pub pass: &'a FramePass,
    pub targets: &'a Targets,
    /// Its place among the targets' pictures.
    pub index: usize,
    pub clear_color: [f32; 4],
}

/// Records the frame's pass: the world's layers, then the overlay's.
pub fn draw(device: &Device, frame: &Frame, picture: &Picture, (world, overlay): (&[RenderLayer], &[RenderLayer]), context: &FrameContext, subsystems: &[&mut dyn RenderSubsystem]) {
    let mut pass = Pass::begin(device, frame, picture.pass, picture.targets, picture.index, picture.clear_color);
    let encode = |layers: &[RenderLayer], pass: &mut Pass<'_>| {
        for &layer in layers {
            for subsystem in subsystems.iter().filter(|subsystem| subsystem.layers().contains(&layer)) {
                subsystem.encode(layer, pass, context);
            }
        }
    };
    encode(world, &mut pass);
    pass.begin_overlay();
    encode(overlay, &mut pass);
}
