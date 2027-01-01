// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Where the frames go: an Android window, whose pictures are taken from
//! the screen and given back to be shown, or a picture of the map's own,
//! for a host with no window, the tests among them. With it are the frames
//! on their way (`ring`), the passes they are drawn in with their depths,
//! and the post-processing between the world and the overlay
//! (`post_processing`).
//!
//! A picture of the screen's is given back to the screen with every frame,
//! and what it holds when it comes again is not the map's to count on. So
//! everything a later frame reads (the finished world, the background of
//! an animation, the overlay kept over it) is in pictures of the
//! post-processing's own, and a tick of an animation writes every pixel of
//! the screen's picture from them (`draw_animation`).

use std::sync::Arc;

use ash::vk;

use crate::engine::EngineError;
use crate::frame::{self, FrameContext, RenderSubsystem};
use crate::post_processing::effect::{PostProcessingScene, PostProcessingTick};
use crate::post_processing::{Cache, PostProcessingFramePlan, PostProcessingRequest, PostProcessingSystem};
use crate::render_layer::RenderPassAvailability;
use crate::settings::PostProcessingSettings;
use crate::shadow_pass::ShadowTargets;
use crate::vulkan::passes::{FrameOps, FramePass, FramePasses, SceneDepth, Targets};
use crate::vulkan::ring::Ring;
#[cfg(target_os = "android")]
use crate::vulkan::swapchain::Swapchain;
use crate::vulkan::{Device, Frame, Image, Pass, Turn, VulkanError};

/// The format of a picture of the map's own. Not sRGB, as the window's: the
/// shaders write colours already in sRGB.
const PICTURE_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;

/// A side of a picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PictureSide {
    Width,
    Height,
}

/// A picture with a side longer than the device draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PictureTooLarge {
    pub side: PictureSide,
    /// The side asked for, in pixels.
    pub pixels: u32,
    /// The longest the device draws.
    pub limit: u32,
}

impl std::fmt::Display for PictureTooLarge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let side = match self.side {
            PictureSide::Width => "width",
            PictureSide::Height => "height",
        };
        write!(f, "the picture's {side} of {} pixels is over the device's limit of {}", self.pixels, self.limit)
    }
}

impl std::error::Error for PictureTooLarge {}

/// The longest width and height of a picture the device draws: an image
/// it can hold and a pass can draw into whole.
pub fn largest_picture(limits: &vk::PhysicalDeviceLimits) -> (u32, u32) {
    (limits.max_image_dimension2_d.min(limits.max_framebuffer_width), limits.max_image_dimension2_d.min(limits.max_framebuffer_height))
}

/// Whether the device draws a picture of `size`, as it lies in memory.
/// Asked before the image is made: past the limits Vulkan need not fail, it may do anything.
fn check_picture(limits: &vk::PhysicalDeviceLimits, size: (u32, u32)) -> Result<(), PictureTooLarge> {
    let (width, height) = largest_picture(limits);
    for (side, pixels, limit) in [(PictureSide::Width, size.0, width), (PictureSide::Height, size.1, height)] {
        if pixels > limit {
            return Err(PictureTooLarge { side, pixels, limit });
        }
    }
    Ok(())
}

enum Target {
    #[cfg(target_os = "android")]
    Window(Box<Swapchain>),
    /// The window is gone and another is waited for: the size and the turn the last one had.
    #[cfg(target_os = "android")]
    Parked((u32, u32), Turn),
    Picture(Image, Turn),
}

impl Target {
    fn views(&self) -> Vec<vk::ImageView> {
        match self {
            #[cfg(target_os = "android")]
            Target::Window(swapchain) => swapchain.views().to_vec(),
            #[cfg(target_os = "android")]
            Target::Parked(..) => Vec::new(),
            Target::Picture(image, _) => vec![image.view()],
        }
    }

    /// The pictures' own size.
    fn size(&self) -> (u32, u32) {
        match self {
            #[cfg(target_os = "android")]
            Target::Window(swapchain) => (swapchain.extent().width, swapchain.extent().height),
            #[cfg(target_os = "android")]
            Target::Parked(size, _) => *size,
            Target::Picture(image, _) => (image.width(), image.height()),
        }
    }

    /// How far the map lies turned in the pictures.
    fn turn(&self) -> Turn {
        match self {
            #[cfg(target_os = "android")]
            Target::Window(swapchain) => swapchain.turn(),
            #[cfg(target_os = "android")]
            Target::Parked(_, turn) => *turn,
            Target::Picture(_, turn) => *turn,
        }
    }
}

/// What the post-processing reads of a frame, beside the frame's own context.
pub struct PostFrame<'a> {
    pub settings: &'a PostProcessingSettings,
    /// The camera as the effects tied to it read it.
    pub scene: Option<&'a PostProcessingScene>,
    /// Whether the scene may be kept for the ticks of an animation after
    /// it: the host says the map is at rest. A moving camera and an export
    /// keep nothing.
    pub caches_scene: bool,
}

pub struct Output {
    device: Arc<Device>,
    /// Goes first, waiting for the GPU to be done with what is below.
    ring: Ring,
    /// The passes of the frame's shape, and the one the map's pipelines are built for: the whole frame in one, with no post-processing.
    passes: FramePasses,
    pass: FramePass,
    targets: Targets,
    /// What is done to the finished world before the overlay is drawn over it, with the pictures it holds for that.
    post: PostProcessingSystem,
    /// The last frame's post-processing, when a tick of its animation alone can draw the scene again (`draw_animation`).
    settled: Option<PostProcessingFramePlan>,
    /// Whether the last frame drew an effect that moves.
    animated: bool,
    target: Target,
    /// The pictures' format and the layout a frame leaves one in.
    left_in: vk::ImageLayout,
    /// Whether the world's depth has memory behind it, for a map with post-processing (`Targets::new`).
    keeps_depth: bool,
}

impl Output {
    /// Draws into `window`, `width` by `height`, the world's edges smooth
    /// with `smooth` (`FramePass::new`), with the post-processing of
    /// `settings` and the cloud cover the host ships.
    ///
    /// # Safety
    /// `window` is a live native window, and the caller keeps it longer than the output.
    #[cfg(target_os = "android")]
    pub unsafe fn window(device: &Arc<Device>, window: *mut vk::ANativeWindow, width: u32, height: u32, smooth: bool, cloud_mask: Option<Arc<[u8]>>, settings: &PostProcessingSettings) -> Result<Output, VulkanError> {
        // Safety: the caller's word.
        let swapchain = unsafe { Swapchain::new(device, window, width, height)? };
        Output::new(device, swapchain.format(), vk::ImageLayout::PRESENT_SRC_KHR, smooth, cloud_mask, settings, Target::Window(Box::new(swapchain)))
    }

    /// Draws the map `width` by `height` into a picture, turned in it by `turn`, read back with `read_pixels`.
    /// `EngineError::PictureTooLarge` names the picture's own side, as it lies turned.
    pub fn picture(device: &Arc<Device>, width: u32, height: u32, turn: Turn, smooth: bool, cloud_mask: Option<Arc<[u8]>>, settings: &PostProcessingSettings) -> Result<Output, EngineError> {
        let (width, height) = turn.size((width, height));
        check_picture(&device.limits, (width, height))?;
        let image = Image::picture(device, PICTURE_FORMAT, width, height)?;
        Ok(Output::new(device, PICTURE_FORMAT, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, smooth, cloud_mask, settings, Target::Picture(image, turn))?)
    }

    fn new(device: &Arc<Device>, format: vk::Format, left_in: vk::ImageLayout, smooth: bool, cloud_mask: Option<Arc<[u8]>>, settings: &PostProcessingSettings, target: Target) -> Result<Output, VulkanError> {
        let mut passes = FramePasses::new(device, format, smooth);
        let pass = passes.get(FrameOps { clears: true, left_in, depth: SceneDepth::InPass })?;
        let post = PostProcessingSystem::new(device, format, cloud_mask);
        let keeps_depth = post.wants(settings);
        let targets = Targets::new(device, &pass, target.size(), target.turn(), &target.views(), keeps_depth)?;
        Ok(Output { device: device.clone(), ring: Ring::new(device)?, passes, pass, targets, post, settled: None, animated: false, target, left_in, keeps_depth })
    }

    /// Makes what the frames draw into again, for the target as it is now.
    /// The post-processing's pictures share the old depths, and go with them.
    fn remake_targets(&mut self) -> Result<(), VulkanError> {
        self.settled = None;
        self.post.release_textures();
        self.targets = Targets::new(&self.device, &self.pass, self.target.size(), self.target.turn(), &self.target.views(), self.keeps_depth)?;
        Ok(())
    }

    /// Other settings of the post-processing for the frames to come
    /// (`post_processing`). The scene kept for an animation is forgotten:
    /// the next frame is a whole one. A map that turns its first effect
    /// on, or its last off, has its depths made again, since only a map
    /// with post-processing keeps the world's depth between two passes.
    pub fn set_post_processing(&mut self, settings: &PostProcessingSettings) -> Result<(), VulkanError> {
        self.settled = None;
        let keeps_depth = self.post.wants(settings);
        if keeps_depth != self.keeps_depth {
            self.keeps_depth = keeps_depth;
            // A window to come makes its own.
            if !self.is_parked() {
                self.remake_targets()?;
            }
        }
        Ok(())
    }

    /// Whether the last frame drew an effect that moves with the camera at
    /// rest (the clouds, the rain): the host goes on drawing for it.
    pub fn is_animated(&self) -> bool {
        self.animated
    }

    /// Whether a tick of the animation alone can draw the last scene again (`draw_animation`).
    pub fn has_settled_scene(&self) -> bool {
        self.settled.is_some()
    }

    /// Forgets the scene kept for an animation: something of it changed.
    pub fn forget_scene(&mut self) {
        self.settled = None;
    }

    /// Lets go of everything the post-processing holds but its pipelines:
    /// the renderer frees its memory. The next frame makes what it needs again.
    pub fn release_post_processing(&mut self) {
        self.settled = None;
        self.post.release_resources();
    }

    /// The cloud draws recorded so far, and the pictures of the frame's size the post-processing holds now: for the tests.
    pub fn cloud_draws(&self) -> u64 {
        self.post.cloud_draws()
    }

    pub fn held_pictures(&self) -> usize {
        self.post.held_pictures()
    }

    /// Whether the window is gone and another is waited for (`leave_window`).
    pub fn is_parked(&self) -> bool {
        #[cfg(target_os = "android")]
        let parked = matches!(self.target, Target::Parked(..));
        #[cfg(not(target_os = "android"))]
        let parked = false;
        parked
    }

    /// Lets go of the window, which is going away: its pictures and its
    /// surface are destroyed, and no frame is drawn until `set_window`.
    /// The post-processing's pictures go with it, the scene kept for an
    /// animation among them. Everything else the map was drawn with stays.
    #[cfg(target_os = "android")]
    pub fn leave_window(&mut self) {
        if matches!(self.target, Target::Window(_)) {
            self.device.wait_idle();
            self.release_post_processing();
            self.target = Target::Parked(self.target.size(), self.target.turn());
        }
    }

    /// Draws into another window from now on, `width` by `height`. False,
    /// with nothing changed, when its pictures are of another format than
    /// the pipelines were built for, and for an output that draws a
    /// picture: the map then needs an engine made anew.
    ///
    /// # Safety
    /// `window` is a live native window, and the caller keeps it longer than the output draws to it.
    #[cfg(target_os = "android")]
    pub unsafe fn set_window(&mut self, window: *mut vk::ANativeWindow, width: u32, height: u32) -> Result<bool, VulkanError> {
        if matches!(self.target, Target::Picture(..)) {
            return Ok(false);
        }
        self.device.wait_idle();
        // Safety: the caller's word.
        let swapchain = unsafe { Swapchain::new(&self.device, window, width, height)? };
        if swapchain.format() != self.passes.color() {
            return Ok(false);
        }
        self.target = Target::Window(Box::new(swapchain));
        self.remake_targets()?;
        Ok(true)
    }

    pub fn pass(&self) -> &FramePass {
        &self.pass
    }

    /// The map's size upright, in device pixels.
    pub fn size(&self) -> (u32, u32) {
        self.targets.turn.size((self.targets.width, self.targets.height))
    }

    /// The world's depth, for what the overlay reads of it.
    pub fn world_depth(&self) -> &Image {
        self.targets.scene_depth()
    }

    /// How long the GPU worked on the last frame known to be done, in seconds.
    pub fn last_gpu_seconds(&self) -> Option<f64> {
        self.ring.last_gpu_seconds()
    }

    /// The window changed its size, or turned: the pictures and the depths
    /// are made again, and the post-processing's with them.
    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), EngineError> {
        match &mut self.target {
            #[cfg(target_os = "android")]
            Target::Window(swapchain) => swapchain.resize(width, height)?,
            // The window to come brings its own size.
            #[cfg(target_os = "android")]
            Target::Parked(..) => return Ok(()),
            Target::Picture(image, turn) => {
                let (width, height) = turn.size((width, height));
                check_picture(&self.device.limits, (width, height))?;
                *image = Image::picture(&self.device, PICTURE_FORMAT, width, height)?;
            }
        }
        Ok(self.remake_targets()?)
    }

    /// The picture of the target the frame is drawn into, `None` when the screen has none to give.
    fn acquire(&self, frame: &Frame) -> Result<Option<usize>, VulkanError> {
        match &self.target {
            #[cfg(target_os = "android")]
            Target::Window(swapchain) => swapchain.acquire(frame),
            #[cfg(target_os = "android")]
            Target::Parked(..) => Ok(None),
            Target::Picture(..) => {
                let _ = frame;
                Ok(Some(0))
            }
        }
    }

    /// Hands the frame to the GPU and shows its picture. False when the window has changed.
    fn finish(&mut self, frame: Frame, index: usize) -> Result<bool, VulkanError> {
        match &self.target {
            #[cfg(target_os = "android")]
            Target::Window(swapchain) => {
                self.ring.submit(frame, Some(swapchain.drawn(index)))?;
                swapchain.present(index)
            }
            #[cfg(target_os = "android")]
            Target::Parked(..) => self.ring.submit(frame, None).map(|()| false),
            Target::Picture(..) => {
                let _ = index;
                self.ring.submit(frame, None).map(|()| true)
            }
        }
    }

    /// A pass of the frame's shape onto the target's pictures that writes every pixel of one.
    fn screen_pass(&mut self, depth: SceneDepth) -> Result<FramePass, VulkanError> {
        self.passes.get(FrameOps { clears: false, left_in: self.left_in, depth })
    }

    /// Draws a frame and shows it. False when the window has changed and
    /// shows none until `resize`.
    ///
    /// With no effect of the post-processing showing, the frame is one
    /// pass: the world, then the overlay over it, into the target's
    /// picture. With one, the world goes into a picture of the
    /// post-processing's own, the effects' passes follow, and the last
    /// pass draws their result, the moving effects and the overlay into
    /// the target's picture (`post_processing`). When the scene is kept
    /// for an animation, the overlay is drawn into a transparent picture
    /// first and carried over the effects.
    ///
    /// The picture is asked for last, once the frame's CPU work is done: the
    /// screen may keep the frame waiting for one, and what the frame waits
    /// with is then already resolved, not the next frame's work.
    pub fn draw(&mut self, base: RenderPassAvailability, clear_color: [f32; 4], shadows: &ShadowTargets, context: &FrameContext, post: &PostFrame<'_>, subsystems: &mut [&mut dyn RenderSubsystem]) -> Result<bool, VulkanError> {
        self.settled = None;
        self.animated = false;
        if self.is_parked() {
            return Ok(false);
        }
        let frame = self.ring.begin()?;
        let layers = frame::update(base, context, &frame, subsystems)?;
        // The overlay reads the world's depth on the frames that hide the road names, and no others.
        let keeps_scene_depth = context.hides_road_names && self.targets.keeps_depth();
        let cache = match (post.caches_scene, layers.overlay.is_empty()) {
            (false, _) => Cache::None,
            (true, true) => Cache::World,
            (true, false) => Cache::WorldAndOverlay,
        };
        // Before the uploads are recorded: an effect may bring an image of its own (the cloud cover).
        let plan = self.post.plan(PostProcessingRequest { settings: post.settings, scene: post.scene, draw_size: self.size(), pixels_per_point: context.pixels_per_point, cache, keeps_scene_depth, targets: &self.targets, passes: &mut self.passes });
        let screen_pass = match &plan {
            Some(plan) => Some(self.screen_pass(if keeps_scene_depth && plan.overlay.is_none() { SceneDepth::Loaded } else { SceneDepth::InPass })?),
            None => None,
        };
        self.ring.record(&frame)?;
        let Some(index) = self.acquire(&frame)? else {
            // What came for the images is recorded already, and goes without a picture.
            self.ring.submit(frame, None)?;
            return Ok(false);
        };
        let device = &self.device;
        frame::prepare(device, &frame, shadows, &layers, context, subsystems);
        match (&plan, &screen_pass) {
            (Some(plan), Some(screen_pass)) => {
                {
                    let mut pass = Pass::begin(device, &frame, &plan.world_pass, &plan.input, 0, clear_color);
                    frame::encode(&layers.world, &mut pass, context, subsystems);
                    // The overlay's half is drawn after the effects, in a pass of its own.
                    pass.begin_overlay();
                }
                if let Some((overlay, overlay_pass)) = &plan.overlay {
                    // The layers above a moving effect, once, on transparent
                    // black. Straight after the world, whose depth they may
                    // read: the passes of the effects that follow clear it.
                    let mut pass = Pass::begin(device, &frame, overlay_pass, overlay, 0, [0.0; 4]);
                    pass.begin_overlay();
                    frame::encode(&layers.overlay, &mut pass, context, subsystems);
                }
                plan.record_passes(device, &frame);
                let tick = PostProcessingTick { time: context.time_seconds, settings: *post.settings };
                let mut pass = Pass::begin(device, &frame, screen_pass, &self.targets, index, clear_color);
                pass.begin_overlay();
                plan.draw_output(&tick, &frame, &mut pass);
                if plan.overlay.is_none() {
                    frame::encode(&layers.overlay, &mut pass, context, subsystems);
                }
            }
            _ => {
                let mut pass = Pass::begin(device, &frame, &self.pass, &self.targets, index, clear_color);
                frame::encode(&layers.world, &mut pass, context, subsystems);
                pass.begin_overlay();
                frame::encode(&layers.overlay, &mut pass, context, subsystems);
            }
        }
        let is_shown = self.finish(frame, index)?;
        self.animated = plan.as_ref().is_some_and(PostProcessingFramePlan::is_animated);
        // A frame the window did not take is drawn again, whole.
        self.settled = plan.filter(|plan| is_shown && plan.can_replay());
        Ok(is_shown)
    }

    /// A tick of the animation alone: the last scene's kept pictures with
    /// the moving effects at `tick`, and nothing of the map drawn again.
    /// The world, the effects' pictures and the transparent overlay were
    /// written by the frame that settled the scene. `None`, with nothing
    /// drawn, when no scene is kept or the target is no longer the one it
    /// was kept for: the caller draws a whole frame. False when the window
    /// has changed and shows none until `resize`.
    pub fn draw_animation(&mut self, tick: &PostProcessingTick) -> Result<Option<bool>, VulkanError> {
        if self.is_parked() || self.settled.as_ref().is_none_or(|plan| plan.size != (self.targets.width, self.targets.height)) {
            self.settled = None;
            return Ok(None);
        }
        // Nothing of the world is read: the depths are cleared in the pass and forgotten in it.
        let screen_pass = self.screen_pass(SceneDepth::InPass)?;
        let frame = self.ring.begin()?;
        self.ring.record(&frame)?;
        let Some(index) = self.acquire(&frame)? else {
            self.ring.submit(frame, None)?;
            return Ok(Some(false));
        };
        if let Some(plan) = &self.settled {
            let mut pass = Pass::begin(&self.device, &frame, &screen_pass, &self.targets, index, [0.0; 4]);
            pass.begin_overlay();
            plan.draw_output(tick, &frame, &mut pass);
        }
        let is_shown = self.finish(frame, index)?;
        if !is_shown {
            self.settled = None;
        }
        Ok(Some(is_shown))
    }

    /// The last frame as the picture's RGBA rows, top first, `None` for a window's.
    pub fn read_pixels(&self) -> Option<Result<Vec<u8>, VulkanError>> {
        match &self.target {
            #[cfg(target_os = "android")]
            Target::Window(_) => None,
            #[cfg(target_os = "android")]
            Target::Parked(..) => None,
            Target::Picture(image, _) => Some(image.read()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_is_held_to_the_smaller_of_the_image_and_the_pass() {
        let limits = vk::PhysicalDeviceLimits { max_image_dimension2_d: 8192, max_framebuffer_width: 4096, max_framebuffer_height: 16_384, ..Default::default() };
        assert_eq!(largest_picture(&limits), (4096, 8192));
        assert_eq!(check_picture(&limits, (4096, 8192)), Ok(()));
        assert_eq!(check_picture(&limits, (4097, 8192)), Err(PictureTooLarge { side: PictureSide::Width, pixels: 4097, limit: 4096 }));
        assert_eq!(check_picture(&limits, (4096, 8193)), Err(PictureTooLarge { side: PictureSide::Height, pixels: 8193, limit: 8192 }));
    }
}
