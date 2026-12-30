// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The glow around the bright parts of the world
//! (`postProcessing.bloomEnabled`), the port of the Swift `BloomEffect` and
//! `BloomPipeline` and the web's `BloomChain`, by the core's `bloom.wgsl`:
//! an addition. It is made of the world as it came in, in five passes over
//! small pictures of its own, and added over the finished picture.
//!
//! The world is read once into a picture a quarter of its size that keeps
//! what is brighter than the threshold, that one is halved twice, and the
//! three are mixed back from the smallest up. The result is added over the
//! picture in the frame's target, after the last rewrite and before the
//! clouds, the weather and the overlay: the labels stay sharp over it.
//!
//! Its pictures hold a sixteenth of the frame's pixels and less, five
//! passes over about a sixth of the frame in all. They are half floats: a
//! dim haze over a dark map shows the steps of eight bits. They are held
//! only while the glow is on.

use std::sync::Arc;

use ash::vk;

use crate::post_processing::effect::{PostProcessingBuild, PostProcessingDestination, PostProcessingEffect, PostProcessingEffectPlan, PostProcessingFrame, PostProcessingPass, PostProcessingTarget};
use crate::post_processing::pipeline_states::{PostProcessingBlend, PostProcessingState};
use crate::settings::PostProcessingSettings;
use crate::vulkan::passes::{FramePass, SideTargets};
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Buffer, Device, Group, GroupLayout, Image, Pipeline, Resource, Sampler, VulkanError};

/// The format of the glow's pictures: drawn into and filtered on every Vulkan device.
const FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;

/// The frame's size over this is the narrowest of the glow's pictures.
const FIRST_DIVISOR: u32 = 4;

/// The glow's pictures, each half the one before.
const LEVELS: usize = 3;

/// The bytes of `BloomUniform`.
const UNIFORM_BYTES: u64 = 16;

/// The names of the glow's passes, in the order they run (the Swift `BloomStep`).
const STEPS: [&str; 2 * LEVELS - 1] = ["Bloom prefilter", "Bloom halveToEighth", "Bloom halveToSixteenth", "Bloom mixAtEighth", "Bloom mixAtQuarter"];

/// The glow's values (`postProcessing.bloomThreshold`, `bloomScatter`, `bloomIntensity`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BloomValues {
    /// The brightness a pixel glows from, by its brightest channel.
    pub threshold: f32,
    /// The share of a wider blur in the mix with the narrower one.
    pub scatter: f32,
    /// How much of the glow is added to the frame.
    pub intensity: f32,
}

impl BloomValues {
    pub fn new(settings: &PostProcessingSettings) -> BloomValues {
        BloomValues { threshold: settings.bloom_threshold as f32, scatter: settings.bloom_scatter as f32, intensity: settings.bloom_intensity as f32 }
    }

    /// `BloomUniform` in bloom.wgsl: the threshold, the scatter, the intensity and a padding.
    pub fn bytes(self) -> [u8; UNIFORM_BYTES as usize] {
        let mut bytes = [0; UNIFORM_BYTES as usize];
        for (place, value) in [self.threshold, self.scatter, self.intensity].into_iter().enumerate() {
            bytes[place * 4..place * 4 + 4].copy_from_slice(&value.to_ne_bytes());
        }
        bytes
    }
}

/// One of the glow's own passes: what it draws into, by which pipeline, reading which group.
#[derive(Clone)]
struct Step {
    targets: Arc<SideTargets>,
    pipeline: Pipeline,
    group: Group,
}

/// The small pictures of the glow, for one picture of the world (the
/// Swift `BloomTextures`): the passes over them, and the finished glow.
struct BloomTextures {
    /// The world they are made of.
    world: Image,
    steps: Vec<Step>,
    /// The finished glow, as the add reads it.
    result: Group,
}

/// The pipelines of `bloom.wgsl` and what the draws of its passes read by.
struct BloomPipeline {
    device: Arc<Device>,
    pass: FramePass,
    prefilter: Pipeline,
    down: Pipeline,
    up: Pipeline,
    add: Pipeline,
    narrow: GroupLayout,
    wide: GroupLayout,
    sampler: Sampler,
    uniform: Buffer,
}

#[derive(Default)]
pub struct BloomEffect {
    /// Made by the first frame that glows.
    pipeline: Option<BloomPipeline>,
    /// Held only while the glow is on.
    textures: Option<BloomTextures>,
}

impl PostProcessingEffect for BloomEffect {
    fn name(&self) -> &'static str {
        "Bloom"
    }

    fn is_enabled(&self, settings: &PostProcessingSettings) -> bool {
        // A glow of no intensity adds nothing, so its passes are not run.
        settings.bloom_enabled && settings.bloom_intensity > 0.0
    }

    fn plan(&mut self, frame: &PostProcessingFrame<'_>) -> Result<Option<PostProcessingEffectPlan>, VulkanError> {
        if self.pipeline.is_none() {
            self.pipeline = Some(BloomPipeline::new(frame.build)?);
        }
        let pipeline = self.pipeline.as_ref().expect("made above");
        if self.textures.as_ref().is_none_or(|textures| textures.world.raw() != frame.world.raw()) {
            self.textures = None;
            self.textures = Some(pipeline.textures(frame.world)?);
        }
        let textures = self.textures.as_ref().expect("made above");
        let values = BloomValues::new(frame.settings);
        let passes = textures
            .steps
            .iter()
            .zip(STEPS)
            .enumerate()
            .map(|(index, (step, label))| {
                let (step, uniform) = (step.clone(), pipeline.uniform.clone());
                PostProcessingPass {
                    label,
                    target: PostProcessingTarget::Texture { pass: pipeline.pass.clone(), targets: step.targets.clone() },
                    draw: Box::new(move |frame, pass| {
                        // The values of the frame, for every pass of it and the add after them.
                        if index == 0 {
                            frame.write(&uniform, 0, &values.bytes());
                        }
                        pass.set_pipeline(&step.pipeline);
                        pass.set_group(0, &step.group);
                        pass.draw(0..3, 0..1);
                    }),
                }
            })
            .collect();
        let (add, result) = (pipeline.add.clone(), textures.result.clone());
        Ok(Some(PostProcessingEffectPlan::Addition {
            passes,
            // The finished glow added over the picture in the frame's target.
            draw: Box::new(move |_frame, pass| {
                pass.set_pipeline(&add);
                pass.set_group(0, &result);
                pass.draw(0..3, 0..1);
            }),
        }))
    }

    fn release_resources(&mut self) {
        self.textures = None;
    }
}

impl BloomPipeline {
    fn new(build: &PostProcessingBuild<'_>) -> Result<BloomPipeline, VulkanError> {
        let device = build.device;
        let pass = FramePass::filter(device, "the glow's pass", FORMAT)?;
        let shader = Shader::new("bloom", map_shaders::source("render/post-processing/shaders/bloom.wgsl").expect("map-shaders has the bloom shader"))?;
        let narrow = GroupLayout::new(device, "bloom", &[Binding::Image, Binding::Sampler, Binding::Uniform])?;
        let wide = GroupLayout::new(device, "bloom up", &[Binding::Image, Binding::Sampler, Binding::Uniform, Binding::Image])?;
        // The glow's own passes are into its pictures, the add into the frame's target.
        let own = PostProcessingBuild { device, output: build.output, texture: &pass };
        let state = |name: &str, fragment: &str, layout: &GroupLayout, blend: PostProcessingBlend, destination: PostProcessingDestination| {
            PostProcessingState { name, shader: &shader, vertex: "bloomVertex", fragment, groups: &[layout], topology: vk::PrimitiveTopology::TRIANGLE_LIST, blend }.make(&own, destination)
        };
        let (texture, output) = (PostProcessingDestination::Texture, PostProcessingDestination::Output);
        let prefilter = state("bloom prefilter", "bloomPrefilterFragment", &narrow, PostProcessingBlend::Replace, texture)?;
        let down = state("bloom down", "bloomDownFragment", &narrow, PostProcessingBlend::Replace, texture)?;
        let up = state("bloom up", "bloomUpFragment", &wide, PostProcessingBlend::Replace, texture)?;
        // The glow's colour added, the frame's alpha kept: with transparent space it is the map's coverage.
        let add = state("bloom add", "bloomAddFragment", &narrow, PostProcessingBlend::Add, output)?;
        let uniform = Buffer::per_frame(device, "bloom", vk::BufferUsageFlags::UNIFORM_BUFFER, UNIFORM_BYTES)?;
        Ok(BloomPipeline { device: device.clone(), pass, prefilter, down, up, add, narrow, wide, sampler: Sampler::linear(device)?, uniform })
    }

    /// The glow's pictures for the world in `world`: three that halve from
    /// a quarter of the frame down, and two for the mixes on the way back.
    fn textures(&self, world: &Image) -> Result<BloomTextures, VulkanError> {
        let device = &self.device;
        let narrow = |source: &Image| Group::new(&self.narrow, "bloom", &[Resource::Image(source), Resource::Sampler(&self.sampler), Resource::Buffer(&self.uniform)]);
        let wide = |source: &Image, wider: &Image| Group::new(&self.wide, "bloom up", &[Resource::Image(source), Resource::Sampler(&self.sampler), Resource::Buffer(&self.uniform), Resource::Image(wider)]);
        let mut sizes = Vec::with_capacity(LEVELS);
        let (mut width, mut height) = (world.width().div_ceil(FIRST_DIVISOR).max(1), world.height().div_ceil(FIRST_DIVISOR).max(1));
        for _ in 0..LEVELS {
            sizes.push((width, height));
            (width, height) = (width.div_ceil(2).max(1), height.div_ceil(2).max(1));
        }
        let picture = |level: usize| Image::filtered(device, FORMAT, sizes[level].0, sizes[level].1);
        // The bright parts at each level, and the mix at each but the widest, which is its own.
        let downs = (0..LEVELS).map(picture).collect::<Result<Vec<_>, _>>()?;
        let ups = (0..LEVELS - 1).map(picture).collect::<Result<Vec<_>, _>>()?;
        let step = |image: &Image, pipeline: &Pipeline, group: Group| Ok::<_, VulkanError>(Step { targets: Arc::new(SideTargets::new(device, &self.pass, image)?), pipeline: pipeline.clone(), group });
        let mut steps = vec![step(&downs[0], &self.prefilter, narrow(world)?)?];
        for level in 1..LEVELS {
            steps.push(step(&downs[level], &self.down, narrow(&downs[level - 1])?)?);
        }
        for level in (0..LEVELS - 1).rev() {
            let wider = if level == LEVELS - 2 { &downs[level + 1] } else { &ups[level + 1] };
            steps.push(step(&ups[level], &self.up, wide(&downs[level], wider)?)?);
        }
        Ok(BloomTextures { world: world.clone(), steps, result: narrow(&ups[0])? })
    }
}
