// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The shadows' passes, drawn before the world's: what casts into the
//! light's two windows (the shadow map, a layer a window), then how much
//! light is left on the ground at each pixel (the ground's shadow mask).
//! The web's `shadows/shadow-gpu-resources.ts` and
//! `ground-shadow-mask-subsystem.ts`, the Swift `ShadowSharedResources`.
//!
//! The ground of the flat map lies on one plane, so its shadow is told by
//! the pixel alone: the mask is drawn once a frame, at two fifths of the
//! screen a side, and every layer of the ground reads it with one tap. The
//! trees lay their shadows over it (`tiles/trees.rs`). What stands on the
//! ground compares with the map itself.
//!
//! Each window is drawn whole in every frame that has shadows, by a pass of
//! its own into its layer.

use std::sync::Arc;

use ash::vk;

use crate::frame::{FrameContext, RenderSubsystem};
use crate::ground_shade;
use crate::render_layer::RenderLayer;
use crate::vulkan::image::{SHADOW_MAP_FORMAT, SHADOW_MASK_FORMAT};
use crate::vulkan::passes::{FramePass, SideTargets, Subpass};
use crate::vulkan::pipeline::{Color, Cull, DepthTest};
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Buffer, Device, Frame, Group, GroupLayout, Image, Pass, Pipeline, PipelineDescription, Resource, Sampler, VulkanError};

/// The mask's side as a share of the screen's (`GroundShadowMask.resolutionScale`,
/// mirrored by `kGroundShadowMaskScale` in ground-shadow-receiver.wgsl).
const MASK_SCALE: f64 = 0.4;
/// The bytes of the mask pass's uniform (`GroundShadowMaskUniform`).
/// The last three vectors are the ground shade's, zero for a frame without it.
const MASK_UNIFORM_BYTES: u64 = 80 + 3 * 16;

/// The passes and what they draw into.
pub struct ShadowTargets {
    device: Arc<Device>,
    caster_pass: FramePass,
    mask_pass: FramePass,
    /// The light's windows and the ground's mask: one texel each until a frame has shadows.
    map: SideTargets,
    mask: SideTargets,
    /// The ground shade's: the pass its coverage is drawn in, the pipeline
    /// that reads the roofs' heights into it, and the heights and the
    /// coverage themselves, made when a frame first has the shade.
    filter_pass: FramePass,
    filter: Pipeline,
    filter_layout: GroupLayout,
    filter_sampler: Sampler,
    shade: Option<ShadeTargets>,
}

/// What the ground shade is drawn into (`ground_shade`).
struct ShadeTargets {
    /// The roofs' depths from straight above, drawn by the casters' pass.
    heights: SideTargets,
    /// How much of the sky the roofs block, the first level drawn of the heights.
    coverage: SideTargets,
    group: Group,
}

impl ShadowTargets {
    pub fn new(device: &Arc<Device>) -> Result<ShadowTargets, VulkanError> {
        let caster_pass = FramePass::side(device, "the shadow casters' pass", SHADOW_MAP_FORMAT)?;
        let mask_pass = FramePass::side(device, "the ground shadow mask's pass", SHADOW_MASK_FORMAT)?;
        let map = SideTargets::new(device, &caster_pass, &Image::shadow_map(device, 1)?)?;
        let mask = SideTargets::new(device, &mask_pass, &Image::shadow_mask(device, 1, 1)?)?;
        let filter_pass = FramePass::levels(device, "the ground shade's pass", SHADOW_MASK_FORMAT)?;
        let shader = Shader::new("ground shade filter", &map_shaders::module("shadows/shaders/ground-shade-filter.wgsl").unwrap_or_else(|error| panic!("{error}")))?;
        let filter_layout = GroupLayout::new(device, "ground shade filter", &[Binding::Image, Binding::Sampler])?;
        let filter = Pipeline::new(
            device,
            &filter_pass,
            &PipelineDescription {
                name: "ground shade footprints",
                shader: &shader,
                // The depths of the heights back to metres over the ground.
                constants: &[("topMeters", ground_shade::TOP_METERS), ("spanMeters", ground_shade::TOP_METERS + ground_shade::FLOOR_METERS)],
                vertex: "shadeVertex",
                fragment: "shadeFootprints",
                groups: &[&filter_layout],
                buffers: &[],
                topology: vk::PrimitiveTopology::TRIANGLE_LIST,
                cull: Cull::None,
                // The pass has no depth.
                depth: DepthTest { compare: vk::CompareOp::ALWAYS, writes: false, bias: 0 },
                stencil: None,
                color: Color::Replaced,
                subpass: Subpass::World,
            },
        )?;
        Ok(ShadowTargets { device: device.clone(), caster_pass, mask_pass, map, mask, filter_pass, filter, filter_layout, filter_sampler: Sampler::nearest(device)?, shade: None })
    }

    /// Makes what a frame with the ground shade draws into, for heights of
    /// `resolution` texels a side, and lets it go for a frame without the
    /// shade (`None`). What was there goes when no frame reads it any more.
    pub fn prepare_shade(&mut self, resolution: Option<u32>) -> Result<(), VulkanError> {
        let Some(resolution) = resolution else {
            self.shade = None;
            return Ok(());
        };
        if self.shade.as_ref().is_some_and(|shade| shade.heights.width == resolution) {
            return Ok(());
        }
        let heights = Image::ground_shade_heights(&self.device, resolution)?;
        let (side, levels) = ground_shade::GroundShadeWindow::coverage_size(resolution);
        let coverage = Image::ground_shade_coverage(&self.device, side, levels)?;
        let group = Group::new(&self.filter_layout, "ground shade filter", &[Resource::Image(&heights), Resource::Sampler(&self.filter_sampler)])?;
        self.shade = Some(ShadeTargets { heights: SideTargets::new(&self.device, &self.caster_pass, &heights)?, coverage: SideTargets::new(&self.device, &self.filter_pass, &coverage)?, group });
        Ok(())
    }

    /// The ground shade's coverage as the ground's mask reads it, `None` for a frame without the shade.
    pub fn shade_coverage(&self) -> Option<&Image> {
        self.shade.as_ref().map(|shade| shade.coverage.image())
    }

    /// What the ground shade's casters are drawn into: the roofs' heights.
    pub(crate) fn shade_heights(&self) -> Option<&SideTargets> {
        self.shade.as_ref().map(|shade| &shade.heights)
    }

    /// The coverage of the heights just drawn: its first level by a pass
    /// over the heights, each further level of the one before it.
    pub(crate) fn record_shade_coverage(&self, device: &Device, frame: &Frame) {
        let Some(shade) = &self.shade else { return };
        {
            let mut pass = Pass::begin_filter(device, frame, &self.filter_pass, &shade.coverage);
            pass.set_pipeline(&self.filter);
            pass.set_group(0, &shade.group);
            pass.draw(0..3, 0..1);
        }
        shade.coverage.image().record_levels(frame);
    }

    /// The pass the casters' pipelines are built for, and the mask's.
    pub fn caster_pass(&self) -> &FramePass {
        &self.caster_pass
    }

    pub fn mask_pass(&self) -> &FramePass {
        &self.mask_pass
    }

    /// The light's windows as the shaders compare with them, and the mask as the ground reads it.
    pub fn map(&self) -> &Image {
        self.map.image()
    }

    pub fn mask(&self) -> &Image {
        self.mask.image()
    }

    pub(crate) fn map_targets(&self) -> &SideTargets {
        &self.map
    }

    pub(crate) fn mask_targets(&self) -> &SideTargets {
        &self.mask
    }

    /// Makes what a frame with shadows draws into: windows of `resolution`
    /// texels a side and a mask for a screen of `draw_size`. What was there
    /// goes when no frame reads it any more.
    pub fn prepare(&mut self, resolution: u32, draw_size: (u32, u32)) -> Result<(), VulkanError> {
        if self.map.width != resolution {
            self.map = SideTargets::new(&self.device, &self.caster_pass, &Image::shadow_map(&self.device, resolution)?)?;
        }
        let side = |pixels: u32| ((f64::from(pixels) * MASK_SCALE).ceil() as u32).max(1);
        let (width, height) = (side(draw_size.0), side(draw_size.1));
        if (self.mask.width, self.mask.height) != (width, height) {
            self.mask = SideTargets::new(&self.device, &self.mask_pass, &Image::shadow_mask(&self.device, width, height)?)?;
        }
        Ok(())
    }
}

/// The ground's shadow mask: one triangle over its picture, which meets
/// each pixel's ray with the ground and compares there with the windows,
/// and by the shadows' softness weighs the depths about the place itself.
pub struct GroundShadowMaskSubsystem {
    pipeline: Pipeline,
    layout: GroupLayout,
    uniform: Buffer,
    /// The frame's `Shadow`, which the tiles write (`FlatTilesSubsystem::shadow_uniform`).
    shadow: Buffer,
    sampler: Sampler,
    /// Reads the map's depths as they are, for the soft shadow.
    depth_sampler: Sampler,
    /// Reads the ground shade's coverage between its texels and its levels.
    coverage_sampler: Sampler,
    /// What a frame without the ground shade reads in the coverage's place.
    empty_coverage: Image,
    /// The group, with the map and the coverage it reads.
    group: Option<(Image, Image, Group)>,
}

impl GroundShadowMaskSubsystem {
    pub fn new(device: &Arc<Device>, targets: &ShadowTargets, shadow: Buffer) -> Result<GroundShadowMaskSubsystem, VulkanError> {
        let shader = Shader::new("ground shadow mask", &map_shaders::module("shadows/shaders/ground-shadow-mask.wgsl").unwrap_or_else(|error| panic!("{error}")))?;
        let layout = GroupLayout::new(device, "ground shadow mask", &[Binding::Uniform, Binding::Uniform, Binding::Image, Binding::Sampler, Binding::Sampler, Binding::Image, Binding::Sampler])?;
        let pipeline = Pipeline::new(
            device,
            targets.mask_pass(),
            &PipelineDescription {
                name: "ground shadow mask",
                shader: &shader,
                constants: &[],
                vertex: "groundShadowMaskVertex",
                fragment: "groundShadowMaskFragment",
                groups: &[&layout],
                buffers: &[],
                topology: vk::PrimitiveTopology::TRIANGLE_LIST,
                cull: Cull::None,
                // The pass has no depth.
                depth: DepthTest { compare: vk::CompareOp::ALWAYS, writes: false, bias: 0 },
                stencil: None,
                color: Color::Replaced,
                subpass: Subpass::World,
            },
        )?;
        let uniform = Buffer::per_frame(device, "ground shadow mask", vk::BufferUsageFlags::UNIFORM_BUFFER, MASK_UNIFORM_BYTES)?;
        let empty_coverage = Image::sampled(device, "no roof coverage", vk::Format::R8G8_UNORM, 1, 1, Some(&[0, 0]))?;
        Ok(GroundShadowMaskSubsystem { pipeline, layout, uniform, shadow, sampler: Sampler::comparison(device)?, depth_sampler: Sampler::nearest(device)?, coverage_sampler: Sampler::of_levels(device, 1)?, empty_coverage, group: None })
    }
}

impl RenderSubsystem for GroundShadowMaskSubsystem {
    fn name(&self) -> &'static str {
        "ground shadow mask"
    }

    fn layers(&self) -> &'static [RenderLayer] {
        &[RenderLayer::GroundShadowMask]
    }

    fn update(&mut self, context: &FrameContext, frame: &Frame) -> Result<(), VulkanError> {
        let Some(shadows) = context.shadows else { return Ok(()) };
        // The camera's matrix as the CPU has it: a pixel's ray is the same whatever the depth's range.
        let Some(inverse) = map_geo::matrix::inverted(&context.view.camera.projection_view) else { return Ok(()) };
        let mut bytes = [0u8; MASK_UNIFORM_BYTES as usize];
        // The size, the length of a metre and the share of the soft shadow,
        // none of it over a relief: the soft shadow is the plane's.
        let softness = if context.ground.is_some() { 0.0 } else { shadows.ground_softness };
        let tail = [f64::from(context.shadow_mask.width()), f64::from(context.shadow_mask.height()), shadows.units_per_meter, softness];
        for (chunk, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(inverse.iter().chain(&tail)) {
            chunk.copy_from_slice(&(*value as f32).to_ne_bytes());
        }
        // The ground shade's window, its levels and its weights: zeros for a frame without the shade.
        let shade = shadows.shade.as_ref().zip(context.shade_coverage);
        if let Some((window, _)) = shade {
            let values = [window.center[0], window.center[1], 1.0 / (2.0 * window.half), window.strength, window.levels[0], window.levels[1], window.levels[2], window.inverse_fade_radius, window.weights[0], window.weights[1], window.weights[2], 0.0];
            for (chunk, value) in bytes[80..].as_chunks_mut::<4>().0.iter_mut().zip(values) {
                chunk.copy_from_slice(&(value as f32).to_ne_bytes());
            }
        }
        frame.write(&self.uniform, 0, &bytes);
        let coverage = shade.map_or(&self.empty_coverage, |(_, coverage)| coverage);
        if self.group.as_ref().is_none_or(|(map, read, _)| map.raw() != context.shadow_map.raw() || read.raw() != coverage.raw()) {
            let resources = [
                Resource::Buffer(&self.uniform), Resource::Buffer(&self.shadow), Resource::Image(context.shadow_map),
                Resource::Sampler(&self.sampler), Resource::Sampler(&self.depth_sampler),
                Resource::Image(coverage), Resource::Sampler(&self.coverage_sampler),
            ];
            let group = Group::new(&self.layout, "ground shadow mask", &resources)?;
            self.group = Some((context.shadow_map.clone(), coverage.clone(), group));
        }
        Ok(())
    }

    fn encode(&self, layer: RenderLayer, pass: &mut Pass<'_>, _context: &FrameContext) {
        let (RenderLayer::GroundShadowMask, Some((_, _, group))) = (layer, &self.group) else { return };
        pass.set_pipeline(&self.pipeline);
        pass.set_group(0, group);
        pass.draw(0..3, 0..1);
    }
}
