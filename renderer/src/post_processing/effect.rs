// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! One effect of the post-processing (`PostProcessingSystem`) and what it
//! sees of a frame: the port of the Swift `PostProcessingEffect.swift`.
//!
//! To add an effect, write a type of `PostProcessingEffect` in `effects`,
//! with its pipelines and its shader, and name it in
//! `PostProcessingSystem::standard_effects`. Nothing else of the renderer
//! changes: the pass plan, the attachments and the other effects do not
//! know it.
//!
//! An effect holds the pictures it draws into itself, makes them when a
//! frame first needs them, and lets them go in `release_resources`.

use std::sync::Arc;

use map_camera::{PresentationSettings, SurfaceMode};
use map_frame::view::View;
use map_geo::matrix::Mat4;
use map_geo::{FlatRenderState, GlobeUniform};

use crate::globe::GlobeLightSettings;
use crate::settings::PostProcessingSettings;
use crate::vulkan::passes::{FramePass, SideTargets, Targets};
use crate::vulkan::{Device, Frame, Image, Pass, VulkanError};

/// One effect: FXAA, the glow, the clouds, the weather, and whatever is added after them.
pub trait PostProcessingEffect {
    /// Names the effect in the logs.
    fn name(&self) -> &'static str;

    /// Whether the effect runs by these settings. The system asks only
    /// when the post-processing as a whole is on
    /// (`PostProcessingSettings::is_enabled`).
    fn is_enabled(&self, settings: &PostProcessingSettings) -> bool;

    /// Visibility at this camera. At zero the effect needs no world
    /// picture, no draw and no animation tick.
    fn visibility(&self, _scene: Option<&PostProcessingScene>) -> f32 {
        1.0
    }

    /// The effect's part of the frame, or `None` when it cannot draw in it:
    /// the frame then goes on without it, as it does when the device
    /// refuses the effect something.
    fn plan(&mut self, frame: &PostProcessingFrame<'_>) -> Result<Option<PostProcessingEffectPlan>, VulkanError>;

    /// Lets go of the pictures the effect holds: it is off, or the renderer frees its memory.
    fn release_resources(&mut self) {}
}

/// Projection data for effects tied to the camera. Cached draws keep a
/// copy of what they need of it, never the frame it came from.
#[derive(Debug, Clone, PartialEq)]
pub struct PostProcessingScene {
    pub surface: SurfaceMode,
    pub globe: GlobeUniform,
    pub flat: FlatRenderState,
    /// The eye in the render world.
    pub eye: [f64; 3],
    /// The camera's own projection and view, the CPU's
    /// (`CameraFrame::projection_view`): the near and the far plane of the
    /// camera, not the depths the GPU's matrix is scaled to.
    pub projection_view: Mat4,
    pub light: GlobeLightSettings,
    /// The zoom the eye sees.
    pub zoom: f64,
    /// How far the globe has unrolled, 0 the globe and 1 the plane.
    pub transition: f64,
    pub presentation: PresentationSettings,
}

impl PostProcessingScene {
    /// The scene of a frame's view, lit by `light`, on a map that unrolls by `presentation`.
    pub fn new(view: &View<'_>, light: &GlobeLightSettings, presentation: &PresentationSettings) -> PostProcessingScene {
        PostProcessingScene {
            surface: view.presentation.surface_mode,
            globe: view.presentation.globe,
            flat: view.presentation.flat,
            eye: view.camera.eye,
            projection_view: view.camera.projection_view,
            light: light.clone(),
            zoom: view.presentation.camera_state.zoom,
            transition: view.presentation.transition,
            presentation: *presentation,
        }
    }

    /// The eye from the planet's centre, in planet radii: the world's
    /// origin is on the front of the globe, one radius from its centre.
    /// Used only while the surface is spherical.
    pub fn eye_in_globe_radii(&self) -> [f64; 3] {
        [self.eye[0] / self.globe.radius, self.eye[1] / self.globe.radius, self.eye[2] / self.globe.radius + 1.0]
    }
}

/// What an effect builds its pipelines with.
pub struct PostProcessingBuild<'a> {
    pub device: &'a Arc<Device>,
    /// A pass of the frame's shape (`FramePass::frame`): what a draw onto
    /// the frame's target is built for (`PostProcessingDestination::Output`).
    pub output: &'a FramePass,
    /// The pass into a picture of the post-processing's own, of the frame's
    /// format (`PostProcessingDestination::Texture`).
    pub texture: &'a FramePass,
}

/// One frame as an effect sees it.
pub struct PostProcessingFrame<'a> {
    pub build: &'a PostProcessingBuild<'a>,
    /// The finished world, as the world's pass drew it: the system's
    /// input. It lies turned as the screen's pictures do (`vulkan::turn`).
    pub world: &'a Image,
    /// The map's size upright, in pixels.
    pub draw_size: (u32, u32),
    /// Screen-space effects move in points at every display scale.
    pub pixels_per_point: f64,
    pub settings: &'a PostProcessingSettings,
    pub scene: Option<&'a PostProcessingScene>,
    pub visibility: f32,
}

/// What can change between two draws of the same scene. An animated
/// effect reads its live controls here, even while the camera is still.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PostProcessingTick {
    /// The frame's clock, seconds.
    pub time: f64,
    pub settings: PostProcessingSettings,
}

/// Where a draw of the post-processing lands. A pipeline is built for one
/// of the two (`PostProcessingPipelineStates`), since the passes differ.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PostProcessingDestination {
    /// A picture of the post-processing's own, in a pass with no depth.
    Texture,
    /// The frame's target, in the overlay's half of a pass of the frame's
    /// shape, over that half's depth, which the draw neither tests nor writes.
    Output,
}

/// A draw into the pass being recorded, of the frame being recorded.
pub type PostProcessingDraw = Box<dyn Fn(&Frame, &mut Pass<'_>) + Send>;

/// A rewrite before it knows what it reads: called once a plan, with the
/// picture to read and the kind of place it draws into.
pub type PostProcessingRewrite = Box<dyn Fn(&Image, PostProcessingDestination) -> Result<PostProcessingDraw, VulkanError> + Send>;

/// A draw that moves with the clock and follows its live controls.
pub type PostProcessingAnimation = Box<dyn Fn(&PostProcessingTick, &Frame, &mut Pass<'_>) + Send>;

/// What an effect does to a frame.
pub enum PostProcessingEffectPlan {
    /// The effect rewrites the picture: it reads the picture so far and
    /// writes every pixel of the next one. The rewrites run in the order
    /// of the effects, the first reading the world and the last writing
    /// the frame's target.
    Rewrite(PostProcessingRewrite),

    /// The effect adds something over the finished picture. It makes it of
    /// the world as it came in, in `passes` of its own, each into a
    /// picture it owns, and `draw` blends the result over the frame's
    /// target after the last rewrite (a pipeline for
    /// `PostProcessingDestination::Output`).
    Addition { passes: Vec<PostProcessingPass>, draw: PostProcessingDraw },

    /// An addition that moves even while the world stands still. These
    /// draws run after all static additions so that only the animation
    /// needs a new time, and its background can be kept.
    Animation(PostProcessingAnimation),
}

/// What a pass of the post-processing draws into.
pub enum PostProcessingTarget {
    /// A picture of the post-processing's own (`PostProcessingDestination::Texture`), by the pass built for its format.
    Texture { pass: FramePass, targets: Arc<SideTargets> },
    /// A picture of the frame's format in a pass of the frame's shape
    /// (`PostProcessingDestination::Output`): a cached composite uses the
    /// output's pipelines, which expect the overlay's attachments.
    Output { pass: FramePass, targets: Arc<Targets> },
}

/// A render pass of the post-processing between the world's pass and the
/// overlay's. It writes every texel of its target.
pub struct PostProcessingPass {
    /// Names the pass in the logs and the tests.
    pub label: &'static str,
    pub target: PostProcessingTarget,
    pub draw: PostProcessingDraw,
}

impl PostProcessingPass {
    pub fn destination(&self) -> PostProcessingDestination {
        match self.target {
            PostProcessingTarget::Texture { .. } => PostProcessingDestination::Texture,
            PostProcessingTarget::Output { .. } => PostProcessingDestination::Output,
        }
    }
}
