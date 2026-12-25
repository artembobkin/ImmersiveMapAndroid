// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The glow around the bright parts of the frame
//! (`postProcessing.bloomEnabled`), the port of the Swift `BloomPipeline`
//! and the web's `BloomChain`, by the core's `bloom.wgsl`.
//!
//! The frame is drawn into a picture of the engine's own, as for FXAA
//! (`post_processing`). That picture is read once into one a quarter of its
//! size that keeps what is brighter than the threshold, that one is halved
//! twice, and the three are mixed back from the smallest up. The last pass
//! then adds the result over the frame as it carries it onto the screen's
//! picture: in one draw with the frame, or over what FXAA drew.
//!
//! Its pictures hold a sixteenth of the frame's pixels and less, five
//! passes over about a sixth of the frame in all. They are half floats: a
//! dim haze over a dark map shows the steps of eight bits.
//!
//! The frame's one pass holds the world and the overlay (`vulkan::passes`),
//! so the frame the glow reads has the labels in it, and a bright label
//! glows too. On the web and in Swift the overlay has a pass of its own
//! after the glow. To part them here the world's depth would have to leave
//! the GPU's tile memory and come back for the overlay, on every frame with
//! the glow.

use std::sync::Arc;

use ash::vk;

use crate::vulkan::passes::{FramePass, SideTargets, Subpass};
use crate::vulkan::pipeline::{Blend, Color, Cull, DepthTest};
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Buffer, Device, Frame, Group, GroupLayout, Image, Pass, Pipeline, PipelineDescription, Resource, Sampler, VulkanError};

/// The format of the glow's pictures: drawn into and filtered on every Vulkan device.
const FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;

/// The frame's size over this is the narrowest of the glow's pictures.
const FIRST_DIVISOR: u32 = 4;

/// The glow's pictures, each half the one before.
const LEVELS: usize = 3;

/// The bytes of `BloomUniform`.
const UNIFORM_BYTES: u64 = 16;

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
    fn bytes(self) -> [u8; UNIFORM_BYTES as usize] {
        let mut bytes = [0; UNIFORM_BYTES as usize];
        for (place, value) in [self.threshold, self.scatter, self.intensity].into_iter().enumerate() {
            bytes[place * 4..place * 4 + 4].copy_from_slice(&value.to_ne_bytes());
        }
        bytes
    }
}

/// One of the glow's own passes: what it draws into, by which pipeline, reading which group.
struct Step {
    targets: SideTargets,
    pipeline: Pipeline,
    group: Group,
}

/// What the passes draw into and read at one size of the frame.
struct Pictures {
    steps: Vec<Step>,
    /// The finished glow, as `draw_add` reads it.
    result: Group,
    /// The frame as it was drawn with the finished glow, as `draw_composite` reads them.
    frame: Group,
}

/// What the glow draws with at any size of the frame.
struct Tools {
    pass: FramePass,
    prefilter: Pipeline,
    down: Pipeline,
    up: Pipeline,
    add: Pipeline,
    composite: Pipeline,
    narrow: GroupLayout,
    wide: GroupLayout,
    sampler: Sampler,
    uniform: Buffer,
}

pub struct Bloom {
    tools: Tools,
    values: BloomValues,
    pictures: Pictures,
}

impl Bloom {
    /// The glow of the frame in `scene`, added in `last`, the pass that ends the frame.
    pub fn new(device: &Arc<Device>, last: &FramePass, sampler: &Sampler, scene: &Image, values: BloomValues) -> Result<Bloom, VulkanError> {
        let pass = FramePass::filter(device, "the glow's pass", FORMAT)?;
        let shader = Shader::new("bloom", map_shaders::source("render/post-processing/shaders/bloom.wgsl").expect("map-shaders has the bloom shader"))?;
        let narrow = GroupLayout::new(device, "bloom", &[Binding::Image, Binding::Sampler, Binding::Uniform])?;
        let wide = GroupLayout::new(device, "bloom up", &[Binding::Image, Binding::Sampler, Binding::Uniform, Binding::Image])?;
        let pipeline = |pass: &FramePass, name: &str, fragment: &str, layout: &GroupLayout, color: Color| {
            Pipeline::new(
                device,
                pass,
                &PipelineDescription {
                    name,
                    shader: &shader,
                    constants: &[],
                    vertex: "bloomVertex",
                    fragment,
                    groups: &[layout],
                    buffers: &[],
                    topology: vk::PrimitiveTopology::TRIANGLE_LIST,
                    cull: Cull::None,
                    // The passes have no depth.
                    depth: DepthTest { compare: vk::CompareOp::ALWAYS, writes: false, bias: 0 },
                    stencil: None,
                    color,
                    subpass: Subpass::World,
                },
            )
        };
        let prefilter = pipeline(&pass, "bloom prefilter", "bloomPrefilterFragment", &narrow, Color::Replaced)?;
        let down = pipeline(&pass, "bloom down", "bloomDownFragment", &narrow, Color::Replaced)?;
        let up = pipeline(&pass, "bloom up", "bloomUpFragment", &wide, Color::Replaced)?;
        // The glow's colour added, the frame's alpha kept: with transparent space it is the map's coverage.
        let added = Blend([vk::BlendFactor::ONE, vk::BlendFactor::ONE, vk::BlendFactor::ZERO, vk::BlendFactor::ONE]);
        let add = pipeline(last, "bloom add", "bloomAddFragment", &narrow, Color::Blended(added))?;
        let composite = pipeline(last, "bloom composite", "bloomCompositeFragment", &wide, Color::Replaced)?;
        let uniform = Buffer::per_frame(device, "bloom", vk::BufferUsageFlags::UNIFORM_BUFFER, UNIFORM_BYTES)?;
        let tools = Tools { pass, prefilter, down, up, add, composite, narrow, wide, sampler: sampler.clone(), uniform };
        let pictures = tools.pictures(device, scene)?;
        Ok(Bloom { tools, values, pictures })
    }

    /// The frame's picture changed, its size with it: the glow's are made again.
    pub fn resize(&mut self, device: &Arc<Device>, scene: &Image) -> Result<(), VulkanError> {
        self.pictures = self.tools.pictures(device, scene)?;
        Ok(())
    }

    /// The glow's values for the frames to come.
    pub fn set_values(&mut self, values: BloomValues) {
        self.values = values;
    }

    /// Records the glow's own passes, after the frame's and before the last.
    pub fn draw_passes(&self, device: &Device, frame: &Frame) {
        frame.write(&self.tools.uniform, 0, &self.values.bytes());
        for step in &self.pictures.steps {
            let mut pass = Pass::begin_filter(device, frame, &self.tools.pass, &step.targets);
            pass.set_pipeline(&step.pipeline);
            pass.set_group(0, &step.group);
            pass.draw(0..3, 0..1);
        }
    }

    /// The frame with the glow over it, into the last pass in one draw: for a frame FXAA does not carry across. After `draw_passes` of the same frame.
    pub fn draw_composite(&self, pass: &mut Pass<'_>) {
        pass.set_pipeline(&self.tools.composite);
        pass.set_group(0, &self.pictures.frame);
        pass.draw(0..3, 0..1);
    }

    /// The glow added over what FXAA has drawn in the last pass. After `draw_passes` of the same frame.
    pub fn draw_add(&self, pass: &mut Pass<'_>) {
        pass.set_pipeline(&self.tools.add);
        pass.set_group(0, &self.pictures.result);
        pass.draw(0..3, 0..1);
    }
}

impl Tools {
    /// The glow's pictures for the frame in `scene`, and the passes over them.
    fn pictures(&self, device: &Arc<Device>, scene: &Image) -> Result<Pictures, VulkanError> {
        let narrow = |source: &Image| Group::new(&self.narrow, "bloom", &[Resource::Image(source), Resource::Sampler(&self.sampler), Resource::Buffer(&self.uniform)]);
        let wide = |source: &Image, wider: &Image| Group::new(&self.wide, "bloom up", &[Resource::Image(source), Resource::Sampler(&self.sampler), Resource::Buffer(&self.uniform), Resource::Image(wider)]);
        let mut sizes = Vec::with_capacity(LEVELS);
        let (mut width, mut height) = (scene.width().div_ceil(FIRST_DIVISOR).max(1), scene.height().div_ceil(FIRST_DIVISOR).max(1));
        for _ in 0..LEVELS {
            sizes.push((width, height));
            (width, height) = (width.div_ceil(2).max(1), height.div_ceil(2).max(1));
        }
        let picture = |level: usize| Image::filtered(device, FORMAT, sizes[level].0, sizes[level].1);
        // The bright parts at each level, and the mix at each but the widest, which is its own.
        let downs = (0..LEVELS).map(picture).collect::<Result<Vec<_>, _>>()?;
        let ups = (0..LEVELS - 1).map(picture).collect::<Result<Vec<_>, _>>()?;
        let step = |image: &Image, pipeline: &Pipeline, group: Group| Ok::<_, VulkanError>(Step { targets: SideTargets::new(device, &self.pass, image)?, pipeline: pipeline.clone(), group });
        let mut steps = vec![step(&downs[0], &self.prefilter, narrow(scene)?)?];
        for level in 1..LEVELS {
            steps.push(step(&downs[level], &self.down, narrow(&downs[level - 1])?)?);
        }
        for level in (0..LEVELS - 1).rev() {
            let wider = if level == LEVELS - 2 { &downs[level + 1] } else { &ups[level + 1] };
            steps.push(step(&ups[level], &self.up, wide(&downs[level], wider)?)?);
        }
        Ok(Pictures { steps, result: narrow(&ups[0])?, frame: wide(scene, &ups[0])? })
    }
}
