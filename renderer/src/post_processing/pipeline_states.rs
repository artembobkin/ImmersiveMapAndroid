// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The pipelines of the post-processing's fullscreen draws and the draw
//! that carries a picture across as it is: the port of the Swift
//! `PostProcessingPipelineStates.swift`.

use ash::vk;

use super::effect::{PostProcessingBuild, PostProcessingDestination, PostProcessingDraw};
use crate::vulkan::passes::Subpass;
use crate::vulkan::pipeline::{Blend, Color, Cull, DepthTest};
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Group, GroupLayout, Image, Pipeline, PipelineDescription, Resource, Sampler, VulkanError};

/// How a draw of the post-processing meets what is under it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PostProcessingBlend {
    Replace,
    /// Light added. With transparent space the target's alpha is the map's
    /// coverage, which neither the glow nor precipitation changes.
    Add,
    /// Premultiplied colour over the map, masked by its coverage.
    OverMap,
    /// An overlay already drawn on a transparent background.
    Premultiplied,
}

impl PostProcessingBlend {
    /// The factors: the colour's source and destination, then the alpha's.
    pub fn color(self) -> Color {
        use vk::BlendFactor as Factor;
        match self {
            PostProcessingBlend::Replace => Color::Replaced,
            PostProcessingBlend::Add => Color::Blended(Blend([Factor::ONE, Factor::ONE, Factor::ZERO, Factor::ONE])),
            PostProcessingBlend::OverMap => Color::Blended(Blend([Factor::DST_ALPHA, Factor::ONE_MINUS_SRC_ALPHA, Factor::ZERO, Factor::ONE])),
            // What the overlay's own layers leave on transparent black
            // (`Blend::OVER`) is premultiplied, with their coverage in the
            // alpha. Laid over the picture by these factors it gives the
            // picture the layers would have made drawn straight onto it.
            PostProcessingBlend::Premultiplied => Color::Blended(Blend::OVER_PREMULTIPLIED),
        }
    }
}

/// What a pipeline of the post-processing is built of, beside where it draws.
#[derive(Clone, Copy)]
pub struct PostProcessingState<'a> {
    pub name: &'a str,
    pub shader: &'a Shader,
    pub vertex: &'a str,
    pub fragment: &'a str,
    pub groups: &'a [&'a GroupLayout],
    pub topology: vk::PrimitiveTopology,
    pub blend: PostProcessingBlend,
}

impl PostProcessingState<'_> {
    /// One pipeline, for an effect that draws into one kind of place only.
    pub fn make(&self, build: &PostProcessingBuild<'_>, destination: PostProcessingDestination) -> Result<Pipeline, VulkanError> {
        let (pass, subpass) = match destination {
            PostProcessingDestination::Texture => (build.texture, Subpass::World),
            // The overlay's half, where the picture is one colour a pixel whatever the world's samples.
            PostProcessingDestination::Output => (build.output, Subpass::Overlay),
        };
        Pipeline::new(
            build.device,
            pass,
            &PipelineDescription {
                name: self.name,
                shader: self.shader,
                constants: &[],
                vertex: self.vertex,
                fragment: self.fragment,
                groups: self.groups,
                buffers: &[],
                topology: self.topology,
                cull: Cull::None,
                // The overlay's depth is neither tested nor written, and a picture of the post-processing's own has none.
                depth: DepthTest { compare: vk::CompareOp::ALWAYS, writes: false, bias: 0 },
                stencil: None,
                color: self.blend.color(),
                subpass,
            },
        )
    }
}

/// The pipeline of one fullscreen draw of the post-processing, built for
/// both places such a draw can land (`PostProcessingDestination`).
#[derive(Clone)]
pub struct PostProcessingPipelineStates {
    texture: Pipeline,
    output: Pipeline,
}

impl PostProcessingPipelineStates {
    pub fn new(build: &PostProcessingBuild<'_>, state: &PostProcessingState<'_>) -> Result<PostProcessingPipelineStates, VulkanError> {
        Ok(PostProcessingPipelineStates { texture: state.make(build, PostProcessingDestination::Texture)?, output: state.make(build, PostProcessingDestination::Output)? })
    }

    pub fn state(&self, destination: PostProcessingDestination) -> &Pipeline {
        match destination {
            PostProcessingDestination::Texture => &self.texture,
            PostProcessingDestination::Output => &self.output,
        }
    }
}

/// Carries a picture into the frame's target as it is, by the core's
/// `carry.wgsl`: the system's own draw for a frame in which no effect
/// rewrites the picture, for the kept background of an animation, and,
/// blended, for the kept overlay over it (`PostProcessingSystem::plan`).
pub struct PostProcessingCarryPipeline {
    state: Pipeline,
    overlay_state: Pipeline,
    layout: GroupLayout,
    sampler: Sampler,
    /// What the pipeline reads each picture of the last plan by.
    groups: Vec<(Image, Group)>,
}

impl PostProcessingCarryPipeline {
    pub fn new(build: &PostProcessingBuild<'_>) -> Result<PostProcessingCarryPipeline, VulkanError> {
        let shader = Shader::new("carry", map_shaders::source("render/post-processing/shaders/carry.wgsl").expect("map-shaders has the carry shader"))?;
        let layout = GroupLayout::new(build.device, "carry", &[Binding::Image, Binding::Sampler])?;
        let state = PostProcessingState { name: "carry", shader: &shader, vertex: "carryVertex", fragment: "carryFragment", groups: &[&layout], topology: vk::PrimitiveTopology::TRIANGLE_LIST, blend: PostProcessingBlend::Replace };
        let overlay = PostProcessingState { name: "carry overlay", blend: PostProcessingBlend::Premultiplied, ..state };
        Ok(PostProcessingCarryPipeline {
            state: state.make(build, PostProcessingDestination::Output)?,
            overlay_state: overlay.make(build, PostProcessingDestination::Output)?,
            layout,
            // Texel for pixel: the source and the target are of one size.
            sampler: Sampler::nearest(build.device)?,
            groups: Vec::new(),
        })
    }

    /// The draw of `source` into the frame's target: as it is, or with
    /// `as_overlay` over what is there.
    pub fn draw(&mut self, source: &Image, as_overlay: bool) -> Result<PostProcessingDraw, VulkanError> {
        let group = match self.groups.iter().find(|(image, _)| image.raw() == source.raw()) {
            Some((_, group)) => group.clone(),
            None => {
                let group = Group::new(&self.layout, "carry", &[Resource::Image(source), Resource::Sampler(&self.sampler)])?;
                self.groups.push((source.clone(), group.clone()));
                group
            }
        };
        let pipeline = if as_overlay { self.overlay_state.clone() } else { self.state.clone() };
        Ok(Box::new(move |_frame, pass| {
            pass.set_pipeline(&pipeline);
            pass.set_group(0, &group);
            pass.draw(0..3, 0..1);
        }))
    }

    /// Forgets every picture but `sources`, the ones the plan just made
    /// reads: a picture the system let go of is not kept alive here.
    pub fn keep(&mut self, sources: &[&Image]) {
        self.groups.retain(|(image, _)| sources.iter().any(|source| source.raw() == image.raw()));
    }
}
