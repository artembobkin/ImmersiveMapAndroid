// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! What is done to the finished frame: FXAA (`postProcessing.fxaaEnabled`),
//! the port of the Swift `PostProcessingPipeline` and the web's
//! post-processing pass, and the glow (`postProcessing.bloomEnabled`, `bloom`).
//!
//! With either the frame is drawn into a picture of the engine's own in
//! place of the screen's, and a last pass carries it onto the screen's:
//! each pixel smoothed along the edge it lies on (`fxaa.wgsl`) with the
//! glow added over it, or the two in one draw in a frame with the glow alone. It
//! costs that picture and a pass over every pixel, so both are off in the
//! engine's style files: the map's own lines are smoothed where they are
//! drawn. A map with neither has neither the picture nor the pass.
//!
//! The frame lies in its picture turned as it does in the screen's, so the
//! last pass copies pixel to pixel and turns nothing.

use std::sync::Arc;

use ash::vk;

use crate::bloom::{Bloom, BloomValues};
use crate::vulkan::passes::{FramePass, LastTargets, Subpass};
use crate::vulkan::pipeline::{Color, Cull, DepthTest};
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Device, Frame, Group, GroupLayout, Image, Pass, Pipeline, PipelineDescription, Resource, Sampler, VulkanError};

/// What is done to a finished frame.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PostEffects {
    /// Smoothed along its edges.
    pub fxaa: bool,
    /// The glow around its bright parts, by these values.
    pub bloom: Option<BloomValues>,
}

impl PostEffects {
    /// Whether the frame is drawn into a picture of the engine's own for a last pass to carry across.
    pub fn any(&self) -> bool {
        self.fxaa || self.bloom.is_some()
    }

    /// Whether the two are done by the same passes and pipelines: they may differ in the glow's values alone.
    pub fn is_built_as(&self, other: &PostEffects) -> bool {
        self.fxaa == other.fxaa && self.bloom.is_some() == other.bloom.is_some()
    }
}

/// FXAA's pipeline and the layout of what it reads.
struct Fxaa {
    pipeline: Pipeline,
    layout: GroupLayout,
}

pub struct PostProcessing {
    pass: FramePass,
    sampler: Sampler,
    fxaa: Option<Fxaa>,
    bloom: Option<Bloom>,
    /// The frame as it was drawn, the pictures it is carried onto, and what FXAA reads the one by for the others.
    scene: Image,
    targets: LastTargets,
    group: Option<Group>,
}

impl PostProcessing {
    /// The pass onto pictures of `format`, `size` each, left in `left_in`, that does `effects`.
    pub fn new(device: &Arc<Device>, format: vk::Format, left_in: vk::ImageLayout, size: (u32, u32), pictures: &[vk::ImageView], effects: &PostEffects) -> Result<PostProcessing, VulkanError> {
        let pass = FramePass::last(device, format, left_in)?;
        let sampler = Sampler::linear(device)?;
        let fxaa = if effects.fxaa { Some(Fxaa::new(device, &pass)?) } else { None };
        let (scene, targets, group) = PostProcessing::pictures(device, &pass, fxaa.as_ref(), &sampler, format, size, pictures)?;
        let bloom = match effects.bloom {
            Some(values) => Some(Bloom::new(device, &pass, &sampler, &scene, values)?),
            None => None,
        };
        Ok(PostProcessing { pass, sampler, fxaa, bloom, scene, targets, group })
    }

    fn pictures(device: &Arc<Device>, pass: &FramePass, fxaa: Option<&Fxaa>, sampler: &Sampler, format: vk::Format, (width, height): (u32, u32), pictures: &[vk::ImageView]) -> Result<(Image, LastTargets, Option<Group>), VulkanError> {
        let scene = Image::scene(device, format, width, height)?;
        let targets = LastTargets::new(device, pass, (width, height), pictures)?;
        let group = match fxaa {
            Some(fxaa) => Some(Group::new(&fxaa.layout, "fxaa", &[Resource::Image(&scene), Resource::Sampler(sampler)])?),
            None => None,
        };
        Ok((scene, targets, group))
    }

    /// The pictures changed, their size with them.
    pub fn resize(&mut self, device: &Arc<Device>, format: vk::Format, size: (u32, u32), pictures: &[vk::ImageView]) -> Result<(), VulkanError> {
        (self.scene, self.targets, self.group) = PostProcessing::pictures(device, &self.pass, self.fxaa.as_ref(), &self.sampler, format, size, pictures)?;
        if let Some(bloom) = &mut self.bloom {
            bloom.resize(device, &self.scene)?;
        }
        Ok(())
    }

    /// The glow's values for the frames to come, of a pass that has the glow.
    pub fn set_bloom_values(&mut self, values: BloomValues) {
        if let Some(bloom) = &mut self.bloom {
            bloom.set_values(values);
        }
    }

    /// The picture the frame's own pass draws into.
    pub fn scene(&self) -> &Image {
        &self.scene
    }

    /// Records the glow's passes and the last pass, onto the picture at `index`. After the frame's own.
    pub fn draw(&self, device: &Device, frame: &Frame, index: usize) {
        if let Some(bloom) = &self.bloom {
            bloom.draw_passes(device, frame);
        }
        let mut pass = Pass::begin_last(device, frame, &self.pass, &self.targets, index);
        match (&self.fxaa, &self.group, &self.bloom) {
            (Some(fxaa), Some(group), bloom) => {
                pass.set_pipeline(&fxaa.pipeline);
                pass.set_group(0, group);
                pass.draw(0..3, 0..1);
                if let Some(bloom) = bloom {
                    bloom.draw_add(&mut pass);
                }
            }
            (_, _, Some(bloom)) => bloom.draw_composite(&mut pass),
            _ => {}
        }
    }
}

impl Fxaa {
    fn new(device: &Arc<Device>, pass: &FramePass) -> Result<Fxaa, VulkanError> {
        let shader = Shader::new("fxaa", map_shaders::source("render/post-processing/shaders/fxaa.wgsl").expect("map-shaders has the FXAA shader"))?;
        let layout = GroupLayout::new(device, "fxaa", &[Binding::Image, Binding::Sampler])?;
        let pipeline = Pipeline::new(
            device,
            pass,
            &PipelineDescription {
                name: "fxaa",
                shader: &shader,
                constants: &[],
                vertex: "postProcessingVertex",
                fragment: "fxaaFragment",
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
        Ok(Fxaa { pipeline, layout })
    }
}
