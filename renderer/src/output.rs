// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Where the frames go: an Android window, whose pictures are taken from
//! the screen and given back to be shown, or a picture of the map's own,
//! for a host with no window, the tests among them. With it are the frames
//! on their way (`ring`) and the pass they are drawn in with its depths.

use std::sync::Arc;

use ash::vk;

use crate::frame::{self, FrameContext, Picture, RenderSubsystem};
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
    Picture(Image, Turn),
}

impl Target {
    fn views(&self) -> Vec<vk::ImageView> {
        match self {
            #[cfg(target_os = "android")]
            Target::Window(swapchain) => swapchain.views().to_vec(),
            Target::Picture(image, _) => vec![image.view()],
        }
    }

    /// The pictures' own size.
    fn size(&self) -> (u32, u32) {
        match self {
            #[cfg(target_os = "android")]
            Target::Window(swapchain) => (swapchain.extent().width, swapchain.extent().height),
            Target::Picture(image, _) => (image.width(), image.height()),
        }
    }

    /// How far the map lies turned in the pictures.
    fn turn(&self) -> Turn {
        match self {
            #[cfg(target_os = "android")]
            Target::Window(swapchain) => swapchain.turn(),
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
    target: Target,
}

impl Output {
    /// Draws into `window`, `width` by `height`, the world's edges smooth with `smooth` (`FramePass::new`).
    ///
    /// # Safety
    /// `window` is a live native window, and the caller keeps it longer than the output.
    #[cfg(target_os = "android")]
    pub unsafe fn window(device: &Arc<Device>, window: *mut vk::ANativeWindow, width: u32, height: u32, smooth: bool) -> Result<Output, VulkanError> {
        // Safety: the caller's word.
        let swapchain = unsafe { Swapchain::new(device, window, width, height)? };
        Output::new(device, swapchain.format(), vk::ImageLayout::PRESENT_SRC_KHR, smooth, Target::Window(Box::new(swapchain)))
    }

    /// Draws the map `width` by `height` into a picture, turned in it by `turn`, read back with `read_pixels`.
    pub fn picture(device: &Arc<Device>, width: u32, height: u32, turn: Turn, smooth: bool) -> Result<Output, VulkanError> {
        let (width, height) = turn.size((width, height));
        let image = Image::picture(device, PICTURE_FORMAT, width, height)?;
        Output::new(device, PICTURE_FORMAT, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, smooth, Target::Picture(image, turn))
    }

    fn new(device: &Arc<Device>, format: vk::Format, left_in: vk::ImageLayout, smooth: bool, target: Target) -> Result<Output, VulkanError> {
        let pass = FramePass::new(device, format, left_in, smooth)?;
        let targets = Targets::new(device, &pass, target.size(), target.turn(), &target.views())?;
        Ok(Output { device: device.clone(), ring: Ring::new(device)?, pass, targets, target })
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
            Target::Picture(image, turn) => {
                let (width, height) = turn.size((width, height));
                *image = Image::picture(&self.device, PICTURE_FORMAT, width, height)?;
            }
        }
        self.targets = Targets::new(&self.device, &self.pass, self.target.size(), self.target.turn(), &self.target.views())?;
        Ok(())
    }

    /// Draws a frame and shows it. False when the window has changed and
    /// shows none until `resize`.
    ///
    /// The picture is asked for last, once the frame's CPU work is done: the
    /// screen may keep the frame waiting for one, and what the frame waits
    /// with is then already resolved, not the next frame's work.
    pub fn draw(&mut self, base: RenderPassAvailability, clear_color: [f32; 4], shadows: &ShadowTargets, context: &FrameContext, subsystems: &mut [&mut dyn RenderSubsystem]) -> Result<bool, VulkanError> {
        let frame = self.ring.begin()?;
        let layers = frame::update(base, context, &frame, subsystems)?;
        self.ring.record(&frame)?;
        let index = match &self.target {
            #[cfg(target_os = "android")]
            Target::Window(swapchain) => swapchain.acquire(&frame)?,
            Target::Picture(..) => Some(0),
        };
        let Some(index) = index else {
            // What came for the images is recorded already, and goes without a picture.
            self.ring.submit(frame, None)?;
            return Ok(false);
        };
        let picture = Picture { pass: &self.pass, targets: &self.targets, index, clear_color, shadows };
        frame::draw(&self.device, &frame, &picture, &layers, context, subsystems);
        match &self.target {
            #[cfg(target_os = "android")]
            Target::Window(swapchain) => {
                self.ring.submit(frame, Some(swapchain.drawn(index)))?;
                swapchain.present(index)
            }
            Target::Picture(..) => self.ring.submit(frame, None).map(|()| true),
        }
    }

    /// The last frame as the picture's RGBA rows, top first, `None` for a window's.
    pub fn read_pixels(&self) -> Option<Result<Vec<u8>, VulkanError>> {
        match &self.target {
            #[cfg(target_os = "android")]
            Target::Window(_) => None,
            Target::Picture(image, _) => Some(image.read()),
        }
    }
}
