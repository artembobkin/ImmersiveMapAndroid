// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The one render pass a frame is drawn in, and what it draws into.
//!
//! A phone's GPU draws a pass tile by tile in memory of its own, and what
//! costs it is carrying a tile out to the phone's memory and back. So the
//! world and the overlay over it are two subpasses of one pass: the picture
//! stays in the tile between them, the overlay reads the world's depth where
//! the world left it (`Binding::PassInput`), and the picture alone is ever
//! carried out. The depths are transient: cleared in the tile, forgotten in
//! it, with no memory of the phone's behind them.

use std::sync::Arc;

use ash::vk;

use super::device::{Device, Garbage, VulkanError};
use super::image::Image;
use super::turn::Turn;

/// The two halves of a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Subpass {
    /// Over a depth and a stencil.
    World = 0,
    /// Over a depth of its own, with the world's to read.
    Overlay = 1,
}

/// The overlay's own depth. It orders the labels' halos under their letters.
///
/// With a second depth the Pixel 10a's Mali says it does not merge the two
/// subpasses. By its power rails that costs 5 mW of the GPU's 120 at 60
/// frames a second, and nothing in the phone's memory, against an overlay
/// with no depth at all.
///
/// It is what keeps the map from four samples a pixel: with them the
/// unmerged subpasses carry every sample out of the tile and back, 240 mW
/// more of the GPU's and 400 of the memory's, and merged they cost 36 and
/// nothing. Smooth edges need the halos ordered without this depth first.
pub const OVERLAY_DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT;

struct Inner {
    device: Arc<Device>,
    raw: vk::RenderPass,
}

impl Drop for Inner {
    fn drop(&mut self) {
        self.device.discard(Garbage::RenderPass(self.raw));
    }
}

/// The pass, which every pipeline is built for.
#[derive(Clone)]
pub struct FramePass(Arc<Inner>);

impl FramePass {
    /// The pass that draws pictures of `color`, left in the layout `left_in`:
    /// to be shown, or copied out.
    pub fn new(device: &Arc<Device>, color: vk::Format, left_in: vk::ImageLayout) -> Result<FramePass, VulkanError> {
        use vk::{AccessFlags as Access, AttachmentLoadOp as Load, AttachmentStoreOp as Store, ImageLayout as Layout, PipelineStageFlags as Stage};
        let attachment = |format: vk::Format| {
            vk::AttachmentDescription::default()
                .format(format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(Load::CLEAR)
                .store_op(Store::DONT_CARE)
                .stencil_load_op(Load::DONT_CARE)
                .stencil_store_op(Store::DONT_CARE)
                .initial_layout(Layout::UNDEFINED)
        };
        let attachments = [
            attachment(color).store_op(Store::STORE).final_layout(left_in),
            // The stencil carries the tile-priority marks and the surface bits.
            attachment(device.capabilities.depth_stencil_format).stencil_load_op(Load::CLEAR).final_layout(Layout::DEPTH_STENCIL_READ_ONLY_OPTIMAL),
            attachment(OVERLAY_DEPTH_FORMAT).final_layout(Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        ];
        let picture = [vk::AttachmentReference { attachment: 0, layout: Layout::COLOR_ATTACHMENT_OPTIMAL }];
        let world_depth = vk::AttachmentReference { attachment: 1, layout: Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
        let read = [vk::AttachmentReference { attachment: 1, layout: Layout::DEPTH_STENCIL_READ_ONLY_OPTIMAL }];
        let overlay_depth = vk::AttachmentReference { attachment: 2, layout: Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
        let subpass = || vk::SubpassDescription::default().pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS).color_attachments(&picture);
        let subpasses = [subpass().depth_stencil_attachment(&world_depth), subpass().input_attachments(&read).depth_stencil_attachment(&overlay_depth)];
        let depths = Stage::EARLY_FRAGMENT_TESTS | Stage::LATE_FRAGMENT_TESTS;
        let (color_written, color_used) = (Access::COLOR_ATTACHMENT_WRITE, Access::COLOR_ATTACHMENT_READ | Access::COLOR_ATTACHMENT_WRITE);
        let (depth_written, depth_used) = (Access::DEPTH_STENCIL_ATTACHMENT_WRITE, Access::DEPTH_STENCIL_ATTACHMENT_READ | Access::DEPTH_STENCIL_ATTACHMENT_WRITE);
        // The depths are the same images frame after frame, and the picture waits for the screen to let go of it.
        let before = |dst: u32| {
            vk::SubpassDependency::default()
                .src_subpass(vk::SUBPASS_EXTERNAL)
                .dst_subpass(dst)
                .src_stage_mask(Stage::COLOR_ATTACHMENT_OUTPUT | depths)
                .src_access_mask(depth_written)
                .dst_stage_mask(Stage::COLOR_ATTACHMENT_OUTPUT | depths)
                .dst_access_mask(color_used | depth_used)
        };
        let dependencies = [
            before(0),
            before(1),
            // Pixel by pixel, so the tile need not leave the GPU between the two.
            vk::SubpassDependency::default()
                .src_subpass(0)
                .dst_subpass(1)
                .src_stage_mask(Stage::COLOR_ATTACHMENT_OUTPUT | depths)
                .src_access_mask(color_written | depth_written)
                .dst_stage_mask(Stage::COLOR_ATTACHMENT_OUTPUT | Stage::FRAGMENT_SHADER | depths)
                // The last is the end of the world's depth, dropped with the pass.
                .dst_access_mask(color_used | Access::INPUT_ATTACHMENT_READ | depth_used)
                .dependency_flags(vk::DependencyFlags::BY_REGION),
            vk::SubpassDependency::default()
                .src_subpass(1)
                .dst_subpass(vk::SUBPASS_EXTERNAL)
                .src_stage_mask(Stage::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(color_written)
                .dst_stage_mask(Stage::COLOR_ATTACHMENT_OUTPUT | Stage::TRANSFER)
                .dst_access_mask(Access::TRANSFER_READ),
        ];
        // Safety: the description lives through the call.
        let raw = unsafe { device.raw().create_render_pass(&vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpasses).dependencies(&dependencies), None) }.map_err(VulkanError::at("the frame's pass"))?;
        Ok(FramePass(Arc::new(Inner { device: device.clone(), raw })))
    }

    pub(super) fn raw(&self) -> vk::RenderPass {
        self.0.raw
    }
}

/// What the pass draws into at one size: the pictures, which are the
/// caller's, and the depths they share.
pub struct Targets {
    device: Arc<Device>,
    /// The pictures' own size, and how far the map lies turned in them.
    pub width: u32,
    pub height: u32,
    pub turn: Turn,
    /// The world's depth, for the overlay to read in the pass.
    pub world_depth: Image,
    pub overlay_depth: Image,
    framebuffers: Vec<vk::Framebuffer>,
}

impl Targets {
    pub fn new(device: &Arc<Device>, pass: &FramePass, (width, height): (u32, u32), turn: Turn, pictures: &[vk::ImageView]) -> Result<Targets, VulkanError> {
        let world_depth = Image::transient_depth(device, "the world's depth", device.capabilities.depth_stencil_format, width, height, true)?;
        let overlay_depth = Image::transient_depth(device, "the overlay's depth", OVERLAY_DEPTH_FORMAT, width, height, false)?;
        let mut targets = Targets { device: device.clone(), width, height, turn, world_depth, overlay_depth, framebuffers: Vec::with_capacity(pictures.len()) };
        for &picture in pictures {
            let views = [picture, targets.world_depth.view(), targets.overlay_depth.view()];
            // Safety: the views are live, and what is made goes before them.
            let framebuffer = unsafe { device.raw().create_framebuffer(&vk::FramebufferCreateInfo::default().render_pass(pass.raw()).attachments(&views).width(width).height(height).layers(1), None) }.map_err(VulkanError::at("a framebuffer"))?;
            targets.framebuffers.push(framebuffer);
        }
        Ok(targets)
    }

    pub(super) fn framebuffer(&self, picture: usize) -> vk::Framebuffer {
        self.framebuffers[picture]
    }
}

impl Drop for Targets {
    fn drop(&mut self) {
        for framebuffer in self.framebuffers.drain(..) {
            self.device.discard(Garbage::Framebuffer(framebuffer));
        }
    }
}
