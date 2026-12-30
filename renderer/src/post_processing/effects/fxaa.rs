// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! FXAA over the picture (`postProcessing.fxaaEnabled`), the port of the
//! Swift `FXAAEffect` and `FXAAPipeline` by the core's `fxaa.wgsl`: a
//! rewrite of one draw that holds no picture of its own. Each pixel is
//! smoothed along the edge it lies on, before the weather, the labels and
//! the pins, and a cached scene keeps the smoothed picture.
//!
//! The shader reads the size of what it samples, and the picture lies
//! turned as the target does, so the draw copies pixel to pixel and turns
//! nothing.

use std::sync::{Arc, Mutex};

use ash::vk;

use crate::post_processing::effect::{PostProcessingEffect, PostProcessingEffectPlan, PostProcessingFrame};
use crate::post_processing::pipeline_states::{PostProcessingBlend, PostProcessingPipelineStates, PostProcessingState};
use crate::settings::PostProcessingSettings;
use crate::vulkan::shader::Shader;
use crate::vulkan::{Binding, Group, GroupLayout, Image, Resource, Sampler, VulkanError};

/// The pipelines of FXAA and what its one draw reads by.
struct FxaaPipeline {
    states: PostProcessingPipelineStates,
    layout: GroupLayout,
    sampler: Sampler,
}

#[derive(Default)]
pub struct FxaaEffect {
    /// Made by the first frame that smooths.
    pipeline: Option<FxaaPipeline>,
    /// The picture the last plan read, with the group it is read by: a new
    /// one is made when the system hands the rewrite another picture.
    source: Arc<Mutex<Option<(Image, Group)>>>,
}

impl PostProcessingEffect for FxaaEffect {
    fn name(&self) -> &'static str {
        "FXAA"
    }

    fn is_enabled(&self, settings: &PostProcessingSettings) -> bool {
        settings.fxaa_enabled
    }

    fn plan(&mut self, frame: &PostProcessingFrame<'_>) -> Result<Option<PostProcessingEffectPlan>, VulkanError> {
        if self.pipeline.is_none() {
            let shader = Shader::new("fxaa", map_shaders::source("render/post-processing/shaders/fxaa.wgsl").expect("map-shaders has the FXAA shader"))?;
            let layout = GroupLayout::new(frame.build.device, "fxaa", &[Binding::Image, Binding::Sampler])?;
            let state = PostProcessingState { name: "fxaa", shader: &shader, vertex: "postProcessingVertex", fragment: "fxaaFragment", groups: &[&layout], topology: vk::PrimitiveTopology::TRIANGLE_LIST, blend: PostProcessingBlend::Replace };
            self.pipeline = Some(FxaaPipeline { states: PostProcessingPipelineStates::new(frame.build, &state)?, layout, sampler: Sampler::linear(frame.build.device)? });
        }
        let pipeline = self.pipeline.as_ref().expect("made above");
        let (states, layout, sampler, source) = (pipeline.states.clone(), pipeline.layout.clone(), pipeline.sampler.clone(), self.source.clone());
        Ok(Some(PostProcessingEffectPlan::Rewrite(Box::new(move |picture, destination| {
            let mut source = source.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            let group = match source.as_ref() {
                Some((read, group)) if read.raw() == picture.raw() => group.clone(),
                _ => {
                    let group = Group::new(&layout, "fxaa", &[Resource::Image(picture), Resource::Sampler(&sampler)])?;
                    *source = Some((picture.clone(), group.clone()));
                    group
                }
            };
            let state = states.state(destination).clone();
            Ok(Box::new(move |_frame, pass| {
                pass.set_pipeline(&state);
                pass.set_group(0, &group);
                pass.draw(0..3, 0..1);
            }))
        }))))
    }

    fn release_resources(&mut self) {
        *self.source.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
    }
}
