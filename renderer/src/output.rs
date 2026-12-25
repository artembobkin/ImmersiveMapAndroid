// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Where the frames go: an Android window, whose pictures are taken from
//! the screen and given back to be shown, or a picture of the map's own,
//! for a host with no window, the tests among them. With it are the frames
//! on their way (`ring`) and the pass they are drawn in with its depths.

use std::sync::Arc;

use ash::vk;

use crate::frame::{self, FrameContext, Picture, RenderSubsystem};
use crate::post_processing::{PostEffects, PostProcessing};
use crate::render_layer::RenderPassAvailability;
use crate::shadow_pass::ShadowTargets;
use crate::vulkan::passes::{FramePass, Targets};
use crate::vulkan::ring::Ring;
#[cfg(target_os = "android")]
use crate::vulkan::swapchain::Swapchain;
use crate::vulkan::{Device, Image, Turn, VulkanError};

/// The format of a picture of the map's own. Not sRGB, as the window's: the
/// shaders write colours already in sRGB.
const PICTURE_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;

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

pub struct Output {
    device: Arc<Device>,
    /// Goes first, waiting for the GPU to be done with what is below.
    ring: Ring,
    pass: FramePass,
    targets: Targets,
    /// The last pass of a frame that is smoothed or made to glow after it is drawn, and the picture the frame is drawn into for it.
    post: Option<PostProcessing>,
    target: Target,
    /// The pictures' format and the layout a frame leaves one in, and whether the world's edges are smooth.
    format: vk::Format,
    left_in: vk::ImageLayout,
    smooth: bool,
    /// What is done to the frames after they are drawn, as last asked: what a window to come is set up by.
    wants: PostEffects,
}

impl Output {
    /// Draws into `window`, `width` by `height`, the world's edges smooth with `smooth` (`FramePass::new`).
    ///
    /// # Safety
    /// `window` is a live native window, and the caller keeps it longer than the output.
    #[cfg(target_os = "android")]
    pub unsafe fn window(device: &Arc<Device>, window: *mut vk::ANativeWindow, width: u32, height: u32, smooth: bool, effects: PostEffects) -> Result<Output, VulkanError> {
        // Safety: the caller's word.
        let swapchain = unsafe { Swapchain::new(device, window, width, height)? };
        Output::new(device, swapchain.format(), vk::ImageLayout::PRESENT_SRC_KHR, smooth, effects, Target::Window(Box::new(swapchain)))
    }

    /// Draws the map `width` by `height` into a picture, turned in it by `turn`, read back with `read_pixels`.
    pub fn picture(device: &Arc<Device>, width: u32, height: u32, turn: Turn, smooth: bool, effects: PostEffects) -> Result<Output, VulkanError> {
        let (width, height) = turn.size((width, height));
        let image = Image::picture(device, PICTURE_FORMAT, width, height)?;
        Output::new(device, PICTURE_FORMAT, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, smooth, effects, Target::Picture(image, turn))
    }

    fn new(device: &Arc<Device>, format: vk::Format, left_in: vk::ImageLayout, smooth: bool, effects: PostEffects, target: Target) -> Result<Output, VulkanError> {
        let (pass, targets, post) = Output::passes(device, format, left_in, smooth, &effects, &target)?;
        Ok(Output { device: device.clone(), ring: Ring::new(device)?, pass, targets, post, target, format, left_in, smooth, wants: effects })
    }

    /// The frame's pass and what it draws into: the target's pictures, or
    /// with any of `effects` a picture of the engine's own, which the last
    /// pass then carries onto them. The two passes of the frame differ in nothing a
    /// pipeline is built by, so the pipelines of the one draw in the other.
    fn passes(device: &Arc<Device>, format: vk::Format, left_in: vk::ImageLayout, smooth: bool, effects: &PostEffects, target: &Target) -> Result<(FramePass, Targets, Option<PostProcessing>), VulkanError> {
        if !effects.any() {
            let pass = FramePass::new(device, format, left_in, smooth)?;
            let targets = Targets::new(device, &pass, target.size(), target.turn(), &target.views())?;
            return Ok((pass, targets, None));
        }
        let post = PostProcessing::new(device, format, left_in, target.size(), &target.views(), effects)?;
        let pass = FramePass::new(device, format, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, smooth)?;
        let targets = Targets::new(device, &pass, target.size(), target.turn(), &[post.scene().view()])?;
        Ok((pass, targets, Some(post)))
    }

    /// Does `effects` to the frames to come after they are drawn
    /// (`post_processing`): smooths them, makes them glow, or neither. The
    /// passes are made again only when another of the effects is on or off,
    /// not for the glow's values.
    pub fn set_post_effects(&mut self, effects: PostEffects) -> Result<(), VulkanError> {
        let built = effects.is_built_as(&self.wants);
        self.wants = effects;
        if self.is_parked() {
            return Ok(());
        }
        if built && effects.any() == self.post.is_some() {
            if let (Some(post), Some(values)) = (&mut self.post, effects.bloom) {
                post.set_bloom_values(values);
            }
            return Ok(());
        }
        (self.pass, self.targets, self.post) = Output::passes(&self.device, self.format, self.left_in, self.smooth, &effects, &self.target)?;
        Ok(())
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
    /// Everything else the map was drawn with stays.
    #[cfg(target_os = "android")]
    pub fn leave_window(&mut self) {
        if matches!(self.target, Target::Window(_)) {
            self.device.wait_idle();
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
        if swapchain.format() != self.format {
            return Ok(false);
        }
        self.target = Target::Window(Box::new(swapchain));
        (self.pass, self.targets, self.post) = Output::passes(&self.device, self.format, self.left_in, self.smooth, &self.wants, &self.target)?;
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

    /// The window changed its size: the pictures and the depths are made again.
    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), VulkanError> {
        match &mut self.target {
            #[cfg(target_os = "android")]
            Target::Window(swapchain) => swapchain.resize(width, height)?,
            // The window to come brings its own size.
            #[cfg(target_os = "android")]
            Target::Parked(..) => return Ok(()),
            Target::Picture(image, turn) => {
                let (width, height) = turn.size((width, height));
                *image = Image::picture(&self.device, PICTURE_FORMAT, width, height)?;
            }
        }
        let views = self.target.views();
        let pictures = match &mut self.post {
            Some(post) => {
                post.resize(&self.device, self.format, self.target.size(), &views)?;
                vec![post.scene().view()]
            }
            None => views,
        };
        self.targets = Targets::new(&self.device, &self.pass, self.target.size(), self.target.turn(), &pictures)?;
        Ok(())
    }

    /// Draws a frame and shows it. False when the window has changed and
    /// shows none until `resize`.
    ///
    /// The picture is asked for last, once the frame's CPU work is done: the
    /// screen may keep the frame waiting for one, and what the frame waits
    /// with is then already resolved, not the next frame's work.
    pub fn draw(&mut self, base: RenderPassAvailability, clear_color: [f32; 4], shadows: &ShadowTargets, context: &FrameContext, subsystems: &mut [&mut dyn RenderSubsystem]) -> Result<bool, VulkanError> {
        if self.is_parked() {
            return Ok(false);
        }
        let frame = self.ring.begin()?;
        let layers = frame::update(base, context, &frame, subsystems)?;
        self.ring.record(&frame)?;
        let index = match &self.target {
            #[cfg(target_os = "android")]
            Target::Window(swapchain) => swapchain.acquire(&frame)?,
            #[cfg(target_os = "android")]
            Target::Parked(..) => None,
            Target::Picture(..) => Some(0),
        };
        let Some(index) = index else {
            // What came for the images is recorded already, and goes without a picture.
            self.ring.submit(frame, None)?;
            return Ok(false);
        };
        // A frame smoothed or made to glow after it is drawn goes into the one picture of the engine's own.
        let picture = Picture { pass: &self.pass, targets: &self.targets, index: if self.post.is_some() { 0 } else { index }, clear_color, shadows };
        frame::draw(&self.device, &frame, &picture, &layers, context, subsystems);
        if let Some(post) = &self.post {
            post.draw(&self.device, &frame, index);
        }
        match &self.target {
            #[cfg(target_os = "android")]
            Target::Window(swapchain) => {
                self.ring.submit(frame, Some(swapchain.drawn(index)))?;
                swapchain.present(index)
            }
            #[cfg(target_os = "android")]
            Target::Parked(..) => self.ring.submit(frame, None).map(|()| false),
            Target::Picture(..) => self.ring.submit(frame, None).map(|()| true),
        }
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
