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
/// The unmerged subpasses are why a smooth world becomes its picture at the
/// end of its own half (`FramePass::smooth`). With the overlay drawn in
/// samples too, every sample is carried out of the tile and back between
/// the two: 240 mW more of the GPU's and 400 of the memory's, against 40
/// and 6 as it is.
pub const OVERLAY_DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT;

/// The samples a pixel of a smooth world has.
pub const WORLD_SAMPLES: vk::SampleCountFlags = vk::SampleCountFlags::TYPE_4;

/// What a pass of the frame's shape does with the world's depth, the one
/// the overlay reads at its own pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SceneDepth {
    /// Cleared in the pass and forgotten in it: the frame whose world and overlay are one pass.
    InPass,
    /// Cleared, and kept for a later pass: the world's own pass of a frame
    /// whose overlay is drawn after the post-processing.
    Stored,
    /// Read back as an earlier pass left it: the overlay's pass of such a frame.
    Loaded,
}

/// How a pass of the frame's shape finds its attachments and leaves them.
/// The passes that differ in this alone are compatible, so a pipeline
/// built for one draws in every other and a framebuffer serves them all.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FrameOps {
    /// Whether the picture starts as the clear colour. Without it what the
    /// picture held is not read either: the pass writes every pixel.
    pub clears: bool,
    /// The layout the picture is left in: to be shown, copied out, or read by a later pass.
    pub left_in: vk::ImageLayout,
    pub depth: SceneDepth,
}

struct Inner {
    device: Arc<Device>,
    raw: vk::RenderPass,
    color: vk::Format,
    world_samples: vk::SampleCountFlags,
    /// Whether it draws a colour: a pass of depths alone has none.
    has_color: bool,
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
    /// to be shown, or copied out. With `smooth` the world is drawn with
    /// `WORLD_SAMPLES` a pixel where the device can.
    pub fn new(device: &Arc<Device>, color: vk::Format, left_in: vk::ImageLayout, smooth: bool) -> Result<FramePass, VulkanError> {
        FramePass::frame(device, color, smooth, FrameOps { clears: true, left_in, depth: SceneDepth::InPass })
    }

    /// A pass of the frame's shape, the world's half and the overlay's,
    /// that finds and leaves its attachments by `ops`. The frame of a map
    /// with post-processing is several of these (`post_processing`): the
    /// world into a picture of the engine's own, then the overlay over what
    /// the effects made of it.
    pub fn frame(device: &Arc<Device>, color: vk::Format, smooth: bool, ops: FrameOps) -> Result<FramePass, VulkanError> {
        let left_in = ops.left_in;
        let world_samples = if smooth && device.capabilities.smooth_world { WORLD_SAMPLES } else { vk::SampleCountFlags::TYPE_1 };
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
        // The stencil carries the tile-priority marks and the surface bits, and is never kept.
        let world_depth = attachment(device.capabilities.depth_stencil_format).stencil_load_op(Load::CLEAR).final_layout(Layout::DEPTH_STENCIL_READ_ONLY_OPTIMAL);
        let world_depth = match ops.depth {
            SceneDepth::InPass => world_depth,
            SceneDepth::Stored => world_depth.store_op(Store::STORE),
            SceneDepth::Loaded => world_depth.load_op(Load::LOAD).initial_layout(Layout::DEPTH_STENCIL_READ_ONLY_OPTIMAL),
        };
        let attachments = [
            attachment(color).load_op(if ops.clears { Load::CLEAR } else { Load::DONT_CARE }).store_op(Store::STORE).final_layout(left_in),
            world_depth,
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
        // The depths, and a smooth world's samples, are the same images frame
        // after frame, and the picture waits for the screen to let go of it,
        // or was read by the post-processing of the frame before.
        let before = |dst: u32| {
            vk::SubpassDependency::default()
                .src_subpass(vk::SUBPASS_EXTERNAL)
                .dst_subpass(dst)
                .src_stage_mask(Stage::COLOR_ATTACHMENT_OUTPUT | Stage::FRAGMENT_SHADER | depths)
                .src_access_mask(color_written | depth_written | Access::SHADER_READ)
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
                // Shown, copied out, or read by a pass of the post-processing.
                .dst_stage_mask(Stage::COLOR_ATTACHMENT_OUTPUT | Stage::TRANSFER | Stage::FRAGMENT_SHADER)
                .dst_access_mask(Access::TRANSFER_READ | Access::SHADER_READ),
        ];
        let made = if world_samples == vk::SampleCountFlags::TYPE_1 {
            // Safety: the description lives through the call.
            unsafe { device.raw().create_render_pass(&vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpasses).dependencies(&dependencies), None) }
        } else {
            FramePass::smooth(device, color, ops, &dependencies)
        };
        let raw = made.map_err(VulkanError::at("the frame's pass"))?;
        Ok(FramePass(Arc::new(Inner { device: device.clone(), raw, color, world_samples, has_color: true })))
    }

    /// The same pass with the world drawn in samples. They never leave the
    /// tile: at the end of the world's half they become the picture, one
    /// colour a pixel, and the first of them the depth the overlay reads.
    /// The overlay draws over the picture as it does without them, since
    /// its text has edges of its own making.
    ///
    /// A pass that keeps the world's depth for a later one keeps its
    /// samples, and the later one makes the first of them the overlay's
    /// again: the two passes must make it the same way to be compatible.
    fn smooth(device: &Device, color: vk::Format, ops: FrameOps, dependencies: &[vk::SubpassDependency]) -> Result<vk::RenderPass, vk::Result> {
        use vk::{AttachmentLoadOp as Load, AttachmentStoreOp as Store, ImageAspectFlags as Aspect, ImageLayout as Layout};
        let (one, depth_stencil) = (vk::SampleCountFlags::TYPE_1, device.capabilities.depth_stencil_format);
        let attachment = |format: vk::Format, samples: vk::SampleCountFlags| {
            vk::AttachmentDescription2::default()
                .format(format)
                .samples(samples)
                .load_op(Load::CLEAR)
                .store_op(Store::DONT_CARE)
                .stencil_load_op(Load::DONT_CARE)
                .stencil_store_op(Store::DONT_CARE)
                .initial_layout(Layout::UNDEFINED)
        };
        let world_depth = attachment(depth_stencil, WORLD_SAMPLES).stencil_load_op(Load::CLEAR).final_layout(Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        let world_depth = match ops.depth {
            SceneDepth::InPass => world_depth,
            // The stencil is kept with the depth, though nothing reads it
            // again: the two are one image, and a driver over Metal
            // (MoltenVK, which the tests draw on) leaves the samples'
            // depth behind unless both are stored.
            SceneDepth::Stored => world_depth.store_op(Store::STORE).stencil_store_op(Store::STORE),
            SceneDepth::Loaded => world_depth.load_op(Load::LOAD).initial_layout(Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        };
        // The first three are the pass's without samples, in their places
        // (`Targets`). The picture is written whole as the samples become
        // it, whatever `ops.clears` says: the samples are what is cleared.
        let attachments = [
            attachment(color, one).load_op(Load::DONT_CARE).store_op(Store::STORE).final_layout(ops.left_in),
            world_depth,
            attachment(OVERLAY_DEPTH_FORMAT, one).final_layout(Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
            attachment(color, WORLD_SAMPLES).final_layout(Layout::COLOR_ATTACHMENT_OPTIMAL),
            attachment(depth_stencil, one).load_op(Load::DONT_CARE).final_layout(Layout::DEPTH_STENCIL_READ_ONLY_OPTIMAL),
        ];
        let reference = |attachment: u32, layout: Layout, aspects: Aspect| vk::AttachmentReference2::default().attachment(attachment).layout(layout).aspect_mask(aspects);
        let both = Aspect::DEPTH | Aspect::STENCIL;
        let picture = [reference(0, Layout::COLOR_ATTACHMENT_OPTIMAL, Aspect::COLOR)];
        let samples = [reference(3, Layout::COLOR_ATTACHMENT_OPTIMAL, Aspect::COLOR)];
        let world_depth = reference(1, Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, both);
        let first_depth = reference(4, Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, both);
        let read = [reference(4, Layout::DEPTH_STENCIL_READ_ONLY_OPTIMAL, Aspect::DEPTH)];
        let overlay_depth = reference(2, Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, Aspect::DEPTH);
        // One sample serves: a road name is cut at a building's edge to the pixel.
        let mut depth_left = vk::SubpassDescriptionDepthStencilResolve::default().depth_resolve_mode(vk::ResolveModeFlags::SAMPLE_ZERO).stencil_resolve_mode(vk::ResolveModeFlags::SAMPLE_ZERO).depth_stencil_resolve_attachment(&first_depth);
        let subpass = || vk::SubpassDescription2::default().pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS);
        let subpasses = [
            subpass().color_attachments(&samples).resolve_attachments(&picture).depth_stencil_attachment(&world_depth).push_next(&mut depth_left),
            subpass().color_attachments(&picture).input_attachments(&read).depth_stencil_attachment(&overlay_depth),
        ];
        let dependencies: Vec<_> = dependencies
            .iter()
            .map(|dependency| {
                vk::SubpassDependency2::default()
                    .src_subpass(dependency.src_subpass)
                    .dst_subpass(dependency.dst_subpass)
                    .src_stage_mask(dependency.src_stage_mask)
                    .dst_stage_mask(dependency.dst_stage_mask)
                    .src_access_mask(dependency.src_access_mask)
                    .dst_access_mask(dependency.dst_access_mask)
                    .dependency_flags(dependency.dependency_flags)
            })
            .collect();
        // Safety: the description lives through the call.
        unsafe { device.raw().create_render_pass2(&vk::RenderPassCreateInfo2::default().attachments(&attachments).subpasses(&subpasses).dependencies(&dependencies), None) }
    }

    /// A pass beside the frame's, drawn before it into one image of
    /// `format`, depths or a colour, which the frame's shaders then read:
    /// the shadow map's and the ground's shadow mask's. It is one half
    /// (`Subpass::World`), and finds the image as the shaders read it and
    /// leaves it so.
    pub fn side(device: &Arc<Device>, name: &str, format: vk::Format) -> Result<FramePass, VulkanError> {
        use vk::{AccessFlags as Access, ImageLayout as Layout, PipelineStageFlags as Stage};
        let has_color = format != super::image::SHADOW_MAP_FORMAT;
        let attachments = [vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(Layout::SHADER_READ_ONLY_OPTIMAL)
            .final_layout(Layout::SHADER_READ_ONLY_OPTIMAL)];
        let (layout, stages, written) = if has_color {
            (Layout::COLOR_ATTACHMENT_OPTIMAL, Stage::COLOR_ATTACHMENT_OUTPUT, Access::COLOR_ATTACHMENT_READ | Access::COLOR_ATTACHMENT_WRITE)
        } else {
            (Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, Stage::EARLY_FRAGMENT_TESTS | Stage::LATE_FRAGMENT_TESTS, Access::DEPTH_STENCIL_ATTACHMENT_READ | Access::DEPTH_STENCIL_ATTACHMENT_WRITE)
        };
        let reference = vk::AttachmentReference { attachment: 0, layout };
        let references = [reference];
        let subpass = vk::SubpassDescription::default().pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS);
        let subpasses = [if has_color { subpass.color_attachments(&references) } else { subpass.depth_stencil_attachment(&reference) }];
        // The frame before read the image, and this one's reads it after the pass.
        let dependencies = [
            vk::SubpassDependency::default().src_subpass(vk::SUBPASS_EXTERNAL).dst_subpass(0).src_stage_mask(Stage::FRAGMENT_SHADER | stages).src_access_mask(Access::SHADER_READ | written).dst_stage_mask(stages).dst_access_mask(written),
            vk::SubpassDependency::default().src_subpass(0).dst_subpass(vk::SUBPASS_EXTERNAL).src_stage_mask(stages).src_access_mask(written).dst_stage_mask(Stage::FRAGMENT_SHADER).dst_access_mask(Access::SHADER_READ),
        ];
        // Safety: the description lives through the call.
        let raw = unsafe { device.raw().create_render_pass(&vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpasses).dependencies(&dependencies), None) }.map_err(VulkanError::at(name))?;
        Ok(FramePass(Arc::new(Inner { device: device.clone(), raw, color: format, world_samples: vk::SampleCountFlags::TYPE_1, has_color })))
    }

    /// The pass that ends a frame drawn into a picture of the engine's own
    /// (`post_processing`): it reads that picture and writes every pixel of the
    /// screen's, of `format`, which it leaves in `left_in`. It has no depth.
    pub fn last(device: &Arc<Device>, format: vk::Format, left_in: vk::ImageLayout) -> Result<FramePass, VulkanError> {
        use vk::{AccessFlags as Access, ImageLayout as Layout, PipelineStageFlags as Stage};
        // Every pixel is written, so what the picture held is not read.
        let attachments = [vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(Layout::UNDEFINED)
            .final_layout(left_in)];
        let references = [vk::AttachmentReference { attachment: 0, layout: Layout::COLOR_ATTACHMENT_OPTIMAL }];
        let subpasses = [vk::SubpassDescription::default().pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS).color_attachments(&references)];
        let (stage, written) = (Stage::COLOR_ATTACHMENT_OUTPUT, Access::COLOR_ATTACHMENT_WRITE);
        // The frame's own pass wrote what this one reads, and the picture waits for the screen to let go of it.
        let dependencies = [
            vk::SubpassDependency::default().src_subpass(vk::SUBPASS_EXTERNAL).dst_subpass(0).src_stage_mask(stage).src_access_mask(written).dst_stage_mask(Stage::FRAGMENT_SHADER | stage).dst_access_mask(Access::SHADER_READ | written),
            vk::SubpassDependency::default().src_subpass(0).dst_subpass(vk::SUBPASS_EXTERNAL).src_stage_mask(stage).src_access_mask(written).dst_stage_mask(stage | Stage::TRANSFER).dst_access_mask(Access::TRANSFER_READ),
        ];
        // Safety: the description lives through the call.
        let raw = unsafe { device.raw().create_render_pass(&vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpasses).dependencies(&dependencies), None) }.map_err(VulkanError::at("the last pass"))?;
        Ok(FramePass(Arc::new(Inner { device: device.clone(), raw, color: format, world_samples: vk::SampleCountFlags::TYPE_1, has_color: true })))
    }

    /// A pass between the frame's and the last (`bloom`): it reads the
    /// picture the pass before it drew and writes every texel of one image
    /// of `format`, which the pass after it reads. It is one half
    /// (`Subpass::World`) with no depth, and what the image held is not kept.
    pub fn filter(device: &Arc<Device>, name: &str, format: vk::Format) -> Result<FramePass, VulkanError> {
        use vk::{AccessFlags as Access, ImageLayout as Layout, PipelineStageFlags as Stage};
        let attachments = [vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(Layout::UNDEFINED)
            .final_layout(Layout::SHADER_READ_ONLY_OPTIMAL)];
        let references = [vk::AttachmentReference { attachment: 0, layout: Layout::COLOR_ATTACHMENT_OPTIMAL }];
        let subpasses = [vk::SubpassDescription::default().pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS).color_attachments(&references)];
        let (stage, written) = (Stage::COLOR_ATTACHMENT_OUTPUT, Access::COLOR_ATTACHMENT_WRITE);
        // The pass before wrote what this one reads, and the frame before read the image this one writes. The pass after reads it.
        let dependencies = [
            vk::SubpassDependency::default().src_subpass(vk::SUBPASS_EXTERNAL).dst_subpass(0).src_stage_mask(Stage::FRAGMENT_SHADER | stage).src_access_mask(Access::SHADER_READ | written).dst_stage_mask(Stage::FRAGMENT_SHADER | stage).dst_access_mask(Access::SHADER_READ | written),
            vk::SubpassDependency::default().src_subpass(0).dst_subpass(vk::SUBPASS_EXTERNAL).src_stage_mask(stage).src_access_mask(written).dst_stage_mask(Stage::FRAGMENT_SHADER).dst_access_mask(Access::SHADER_READ),
        ];
        // Safety: the description lives through the call.
        let raw = unsafe { device.raw().create_render_pass(&vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpasses).dependencies(&dependencies), None) }.map_err(VulkanError::at(name))?;
        Ok(FramePass(Arc::new(Inner { device: device.clone(), raw, color: format, world_samples: vk::SampleCountFlags::TYPE_1, has_color: true })))
    }

    /// A pass that writes every texel of the first level of an image of
    /// `format` and leaves it to be copied from, for the levels made of it
    /// after (`Image::record_levels`): the ground shade's coverage. It is
    /// one half (`Subpass::World`) with no depth, and what the image held is
    /// not kept.
    pub fn levels(device: &Arc<Device>, name: &str, format: vk::Format) -> Result<FramePass, VulkanError> {
        use vk::{AccessFlags as Access, ImageLayout as Layout, PipelineStageFlags as Stage};
        let attachments = [vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(Layout::UNDEFINED)
            .final_layout(Layout::TRANSFER_SRC_OPTIMAL)];
        let references = [vk::AttachmentReference { attachment: 0, layout: Layout::COLOR_ATTACHMENT_OPTIMAL }];
        let subpasses = [vk::SubpassDescription::default().pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS).color_attachments(&references)];
        // The pass before wrote the depths this one reads, the frame before read the image, and the levels are copied from it after the pass.
        let (stage, written) = (Stage::COLOR_ATTACHMENT_OUTPUT, Access::COLOR_ATTACHMENT_WRITE);
        let dependencies = [
            vk::SubpassDependency::default().src_subpass(vk::SUBPASS_EXTERNAL).dst_subpass(0).src_stage_mask(Stage::FRAGMENT_SHADER | Stage::TRANSFER | stage).src_access_mask(Access::SHADER_READ | Access::TRANSFER_READ | written).dst_stage_mask(Stage::FRAGMENT_SHADER | stage).dst_access_mask(Access::SHADER_READ | written),
            vk::SubpassDependency::default().src_subpass(0).dst_subpass(vk::SUBPASS_EXTERNAL).src_stage_mask(stage).src_access_mask(written).dst_stage_mask(Stage::TRANSFER).dst_access_mask(Access::TRANSFER_READ),
        ];
        // Safety: the description lives through the call.
        let raw = unsafe { device.raw().create_render_pass(&vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpasses).dependencies(&dependencies), None) }.map_err(VulkanError::at(name))?;
        Ok(FramePass(Arc::new(Inner { device: device.clone(), raw, color: format, world_samples: vk::SampleCountFlags::TYPE_1, has_color: true })))
    }

    /// The pass a far tile's ground is drawn in (`tiles::raster`): into
    /// four samples a texel, which stay in the pass's tile memory, and out
    /// of them into the first level of the tile's image, which it leaves to
    /// be copied from (`Image::record_levels`). What the image held is not kept.
    pub fn bake(device: &Arc<Device>, format: vk::Format) -> Result<FramePass, VulkanError> {
        use vk::{AccessFlags as Access, ImageLayout as Layout, PipelineStageFlags as Stage};
        let samples = vk::SampleCountFlags::TYPE_4;
        let attachment = vk::AttachmentDescription::default().format(format).stencil_load_op(vk::AttachmentLoadOp::DONT_CARE).stencil_store_op(vk::AttachmentStoreOp::DONT_CARE).initial_layout(Layout::UNDEFINED);
        let attachments = [
            attachment.samples(samples).load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::DONT_CARE).final_layout(Layout::COLOR_ATTACHMENT_OPTIMAL),
            attachment.samples(vk::SampleCountFlags::TYPE_1).load_op(vk::AttachmentLoadOp::DONT_CARE).store_op(vk::AttachmentStoreOp::STORE).final_layout(Layout::TRANSFER_SRC_OPTIMAL),
        ];
        let colors = [vk::AttachmentReference { attachment: 0, layout: Layout::COLOR_ATTACHMENT_OPTIMAL }];
        let resolves = [vk::AttachmentReference { attachment: 1, layout: Layout::COLOR_ATTACHMENT_OPTIMAL }];
        let subpasses = [vk::SubpassDescription::default().pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS).color_attachments(&colors).resolve_attachments(&resolves)];
        // The frame before read the image, and the levels are copied from it after the pass.
        let (stage, written) = (Stage::COLOR_ATTACHMENT_OUTPUT, Access::COLOR_ATTACHMENT_WRITE);
        let dependencies = [
            vk::SubpassDependency::default().src_subpass(vk::SUBPASS_EXTERNAL).dst_subpass(0).src_stage_mask(Stage::FRAGMENT_SHADER | Stage::TRANSFER | stage).src_access_mask(Access::SHADER_READ | Access::TRANSFER_READ | written).dst_stage_mask(stage).dst_access_mask(written),
            vk::SubpassDependency::default().src_subpass(0).dst_subpass(vk::SUBPASS_EXTERNAL).src_stage_mask(stage).src_access_mask(written).dst_stage_mask(Stage::TRANSFER).dst_access_mask(Access::TRANSFER_READ),
        ];
        // Safety: the description lives through the call.
        let raw = unsafe { device.raw().create_render_pass(&vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpasses).dependencies(&dependencies), None) }.map_err(VulkanError::at("the raster tiles' pass"))?;
        Ok(FramePass(Arc::new(Inner { device: device.clone(), raw, color: format, world_samples: samples, has_color: true })))
    }

    /// Whether the pass draws a colour.
    pub fn has_color(&self) -> bool {
        self.0.has_color
    }

    /// How many samples a pixel of `subpass` is drawn with.
    pub fn samples(&self, subpass: Subpass) -> vk::SampleCountFlags {
        if subpass == Subpass::World { self.0.world_samples } else { vk::SampleCountFlags::TYPE_1 }
    }

    pub(super) fn raw(&self) -> vk::RenderPass {
        self.0.raw
    }
}

/// The passes of the frame's shape a map draws in, each made the first
/// time it is asked for (`FramePass::frame`). They are compatible with one
/// another, so the map's pipelines, built for the first, draw in them all.
pub struct FramePasses {
    device: Arc<Device>,
    color: vk::Format,
    smooth: bool,
    made: std::collections::HashMap<FrameOps, FramePass>,
}

impl FramePasses {
    /// The passes onto pictures of `color`, the world's edges smooth with `smooth`.
    pub fn new(device: &Arc<Device>, color: vk::Format, smooth: bool) -> FramePasses {
        FramePasses { device: device.clone(), color, smooth, made: std::collections::HashMap::new() }
    }

    /// The format of the pictures the passes draw.
    pub fn color(&self) -> vk::Format {
        self.color
    }

    pub fn get(&mut self, ops: FrameOps) -> Result<FramePass, VulkanError> {
        if let Some(pass) = self.made.get(&ops) {
            return Ok(pass.clone());
        }
        let pass = FramePass::frame(&self.device, self.color, self.smooth, ops)?;
        self.made.insert(ops, pass.clone());
        Ok(pass)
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
    world_depth: Image,
    /// Whether the world's depth has memory behind it (`Targets::new`).
    keeps_depth: bool,
    overlay_depth: Image,
    /// Of a smooth world: its picture's samples, and the first sample of its depth.
    smooth: Option<(Image, Image)>,
    framebuffers: Vec<vk::Framebuffer>,
}

impl Targets {
    /// The targets of `pictures`, with depths of their own. With
    /// `keeps_depth` the world's depth has memory of the phone's behind it,
    /// so one pass may leave it for another (`SceneDepth::Stored`): what a
    /// map with post-processing needs, and no other.
    pub fn new(device: &Arc<Device>, pass: &FramePass, (width, height): (u32, u32), turn: Turn, pictures: &[vk::ImageView], keeps_depth: bool) -> Result<Targets, VulkanError> {
        let (samples, one) = (pass.samples(Subpass::World), vk::SampleCountFlags::TYPE_1);
        let depth_stencil = device.capabilities.depth_stencil_format;
        let world_depth = if keeps_depth { Image::kept_depth(device, "the world's depth", depth_stencil, width, height, samples, samples == one)? } else { Image::transient_depth(device, "the world's depth", depth_stencil, width, height, samples, samples == one)? };
        let overlay_depth = Image::transient_depth(device, "the overlay's depth", OVERLAY_DEPTH_FORMAT, width, height, one, false)?;
        let smooth = if samples == one { None } else { Some((Image::transient_samples(device, pass.0.color, width, height, samples)?, Image::transient_depth(device, "the world's first depth", depth_stencil, width, height, one, true)?)) };
        let mut targets = Targets { device: device.clone(), width, height, turn, world_depth, keeps_depth, overlay_depth, smooth, framebuffers: Vec::with_capacity(pictures.len()) };
        targets.frame(pass, pictures)?;
        Ok(targets)
    }

    /// The same depths under other pictures of the same size: the
    /// post-processing's own, which a pass of the frame's shape draws into
    /// as it does into the screen's (`post_processing`).
    pub fn onto(&self, pass: &FramePass, pictures: &[vk::ImageView]) -> Result<Targets, VulkanError> {
        let mut targets = Targets { device: self.device.clone(), width: self.width, height: self.height, turn: self.turn, world_depth: self.world_depth.clone(), keeps_depth: self.keeps_depth, overlay_depth: self.overlay_depth.clone(), smooth: self.smooth.clone(), framebuffers: Vec::with_capacity(pictures.len()) };
        targets.frame(pass, pictures)?;
        Ok(targets)
    }

    fn frame(&mut self, pass: &FramePass, pictures: &[vk::ImageView]) -> Result<(), VulkanError> {
        let (device, width, height) = (self.device.clone(), self.width, self.height);
        let targets = self;
        for &picture in pictures {
            let mut views = vec![picture, targets.world_depth.view(), targets.overlay_depth.view()];
            views.extend(targets.smooth.iter().flat_map(|(samples, depth)| [samples.view(), depth.view()]));
            // Safety: the views are live, and what is made goes before them.
            let framebuffer = unsafe { device.raw().create_framebuffer(&vk::FramebufferCreateInfo::default().render_pass(pass.raw()).attachments(&views).width(width).height(height).layers(1), None) }.map_err(VulkanError::at("a framebuffer"))?;
            targets.framebuffers.push(framebuffer);
        }
        Ok(())
    }

    /// Whether these are over the very depths of `other` (`onto`).
    pub fn shares_depths(&self, other: &Targets) -> bool {
        self.world_depth.raw() == other.world_depth.raw() && self.overlay_depth.raw() == other.overlay_depth.raw()
    }

    /// Whether the world's depth may be left by one pass for another.
    pub fn keeps_depth(&self) -> bool {
        self.keeps_depth
    }

    /// The world's depth as the overlay reads it in the pass.
    pub fn scene_depth(&self) -> &Image {
        self.smooth.as_ref().map_or(&self.world_depth, |(_, depth)| depth)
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

/// What the last pass (`FramePass::last`) draws into: the caller's pictures.
pub struct LastTargets {
    device: Arc<Device>,
    pub width: u32,
    pub height: u32,
    framebuffers: Vec<vk::Framebuffer>,
}

impl LastTargets {
    pub fn new(device: &Arc<Device>, pass: &FramePass, (width, height): (u32, u32), pictures: &[vk::ImageView]) -> Result<LastTargets, VulkanError> {
        let mut targets = LastTargets { device: device.clone(), width, height, framebuffers: Vec::with_capacity(pictures.len()) };
        for picture in pictures {
            // Safety: the view is live, and what is made goes before it.
            let framebuffer = unsafe { device.raw().create_framebuffer(&vk::FramebufferCreateInfo::default().render_pass(pass.raw()).attachments(std::slice::from_ref(picture)).width(width).height(height).layers(1), None) }.map_err(VulkanError::at("a framebuffer"))?;
            targets.framebuffers.push(framebuffer);
        }
        Ok(targets)
    }

    pub(super) fn framebuffer(&self, picture: usize) -> vk::Framebuffer {
        self.framebuffers[picture]
    }
}

impl Drop for LastTargets {
    fn drop(&mut self) {
        for framebuffer in self.framebuffers.drain(..) {
            self.device.discard(Garbage::Framebuffer(framebuffer));
        }
    }
}

/// What a pass beside the frame's (`FramePass::side`) draws into: an image,
/// or each layer of one.
pub struct SideTargets {
    device: Arc<Device>,
    pub width: u32,
    pub height: u32,
    /// Kept as long as its framebuffers.
    image: Image,
    /// The samples a pass draws before they become the image's texels (`FramePass::bake`).
    _samples: Option<Image>,
    framebuffers: Vec<vk::Framebuffer>,
}

impl SideTargets {
    pub fn new(device: &Arc<Device>, pass: &FramePass, image: &Image) -> Result<SideTargets, VulkanError> {
        let (width, height) = (image.width(), image.height());
        let whole = [image.view()];
        let views = if image.layer_views().is_empty() { &whole[..] } else { image.layer_views() };
        let mut targets = SideTargets { device: device.clone(), width, height, image: image.clone(), _samples: None, framebuffers: Vec::with_capacity(views.len()) };
        for view in views {
            // Safety: the view is live, and what is made goes before it.
            let framebuffer = unsafe { device.raw().create_framebuffer(&vk::FramebufferCreateInfo::default().render_pass(pass.raw()).attachments(std::slice::from_ref(view)).width(width).height(height).layers(1), None) }.map_err(VulkanError::at("a framebuffer"))?;
            targets.framebuffers.push(framebuffer);
        }
        Ok(targets)
    }

    /// What `FramePass::bake` draws into: `samples`, of the image's size,
    /// and the first level of `image`.
    pub fn resolved(device: &Arc<Device>, pass: &FramePass, samples: &Image, image: &Image) -> Result<SideTargets, VulkanError> {
        let (width, height) = (image.width(), image.height());
        let views = [samples.view(), image.layer_views()[0]];
        // Safety: the views are live, and what is made goes before them.
        let framebuffer = unsafe { device.raw().create_framebuffer(&vk::FramebufferCreateInfo::default().render_pass(pass.raw()).attachments(&views).width(width).height(height).layers(1), None) }.map_err(VulkanError::at("a raster tile's framebuffer"))?;
        Ok(SideTargets { device: device.clone(), width, height, image: image.clone(), _samples: Some(samples.clone()), framebuffers: vec![framebuffer] })
    }

    /// The image the pass draws, as the shaders read it after.
    pub fn image(&self) -> &Image {
        &self.image
    }

    pub(super) fn framebuffer(&self, layer: usize) -> vk::Framebuffer {
        self.framebuffers[layer]
    }
}

impl Drop for SideTargets {
    fn drop(&mut self) {
        for framebuffer in self.framebuffers.drain(..) {
            self.device.discard(Garbage::Framebuffer(framebuffer));
        }
    }
}
