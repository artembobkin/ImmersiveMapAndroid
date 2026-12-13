// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! What a pass draws into: the colour, which is kept, and the depth and
//! stencil, which no one reads after the pass. Those are transient
//! attachments, cleared and forgotten in the GPU's tile memory, and where
//! the device has lazily allocated memory they take none of the phone's.

use std::sync::Arc;

use ash::vk;

use crate::buffer::Buffer;
use crate::device::{Device, VulkanError};

struct Image {
    device: Arc<Device>,
    raw: vk::Image,
    view: vk::ImageView,
    memory: vk::DeviceMemory,
    memory_flags: vk::MemoryPropertyFlags,
}

impl Image {
    /// An image with memory of its own, of the first kind in `wanted` the device has for it.
    fn new(device: &Arc<Device>, what: &str, format: vk::Format, extent: vk::Extent2D, usage: vk::ImageUsageFlags, aspects: vk::ImageAspectFlags, wanted: &[vk::MemoryPropertyFlags]) -> Result<Image, VulkanError> {
        // Safety: what is made is put in `image` at once, which frees it, whole or in part.
        unsafe {
            let info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .usage(usage);
            let raw = device.raw().create_image(&info, None).map_err(VulkanError::at(what))?;
            let mut image = Image { device: device.clone(), raw, view: vk::ImageView::null(), memory: vk::DeviceMemory::null(), memory_flags: vk::MemoryPropertyFlags::empty() };
            let requirements = device.raw().get_image_memory_requirements(raw);
            let properties = device.memory_properties();
            let kinds = properties.memory_types_as_slice();
            let found = wanted.iter().find_map(|&flags| (0..kinds.len()).find(|&index| requirements.memory_type_bits >> index & 1 == 1 && kinds[index].property_flags.contains(flags)));
            let index = found.ok_or_else(|| VulkanError(format!("{what}: no memory for it")))?;
            image.memory_flags = kinds[index].property_flags;
            image.memory = device.raw().allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(requirements.size).memory_type_index(index as u32), None).map_err(VulkanError::at(what))?;
            device.raw().bind_image_memory(raw, image.memory, 0).map_err(VulkanError::at(what))?;
            let range = vk::ImageSubresourceRange::default().aspect_mask(aspects).level_count(1).layer_count(1);
            image.view = device.raw().create_image_view(&vk::ImageViewCreateInfo::default().image(raw).view_type(vk::ImageViewType::TYPE_2D).format(format).subresource_range(range), None).map_err(VulkanError::at(what))?;
            Ok(image)
        }
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        // Safety: the owner drops an image once the GPU is done with it. A null handle is let go as nothing.
        unsafe {
            self.device.raw().destroy_image_view(self.view, None);
            self.device.raw().destroy_image(self.raw, None);
            self.device.raw().free_memory(self.memory, None);
        }
    }
}

/// A picture drawn off the screen and read back, for the tests.
pub struct OffscreenTarget {
    device: Arc<Device>,
    extent: vk::Extent2D,
    render_pass: vk::RenderPass,
    framebuffer: vk::Framebuffer,
    color: Image,
    depth_stencil: Image,
}

impl OffscreenTarget {
    pub const COLOR_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;

    pub fn new(device: &Arc<Device>, width: u32, height: u32) -> Result<OffscreenTarget, VulkanError> {
        let extent = vk::Extent2D { width, height };
        // Vulkan asks every device for one of the two.
        let drawable = |format: &vk::Format| device.format_properties(*format).optimal_tiling_features.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT);
        let depth_format = [vk::Format::D32_SFLOAT_S8_UINT, vk::Format::D24_UNORM_S8_UINT].into_iter().find(drawable).ok_or_else(|| VulkanError("no format with a depth and a stencil".to_owned()))?;
        let own = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let color = Image::new(device, "the colour", Self::COLOR_FORMAT, extent, vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC, vk::ImageAspectFlags::COLOR, &[own])?;
        let depth_stencil = Image::new(
            device,
            "the depth and stencil",
            depth_format,
            extent,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT,
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
            &[own | vk::MemoryPropertyFlags::LAZILY_ALLOCATED, own],
        )?;
        let mut target = OffscreenTarget { device: device.clone(), extent, render_pass: vk::RenderPass::null(), framebuffer: vk::Framebuffer::null(), color, depth_stencil };
        target.render_pass = Self::render_pass_of(device, depth_format)?;
        let views = [target.color.view, target.depth_stencil.view];
        // Safety: the views and the pass are the target's, which destroys the framebuffer first.
        target.framebuffer = unsafe { device.raw().create_framebuffer(&vk::FramebufferCreateInfo::default().render_pass(target.render_pass).attachments(&views).width(width).height(height).layers(1), None) }.map_err(VulkanError::at("a framebuffer"))?;
        Ok(target)
    }

    fn render_pass_of(device: &Device, depth_format: vk::Format) -> Result<vk::RenderPass, VulkanError> {
        let attachments = [
            vk::AttachmentDescription::default()
                .format(Self::COLOR_FORMAT)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
            vk::AttachmentDescription::default()
                .format(depth_format)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::DONT_CARE)
                .stencil_load_op(vk::AttachmentLoadOp::CLEAR)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        ];
        let color = [vk::AttachmentReference { attachment: 0, layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL }];
        let depth = vk::AttachmentReference { attachment: 1, layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
        let subpasses = [vk::SubpassDescription::default().pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS).color_attachments(&color).depth_stencil_attachment(&depth)];
        // The picture is copied out after the pass.
        let dependencies = [vk::SubpassDependency::default()
            .src_subpass(0)
            .dst_subpass(vk::SUBPASS_EXTERNAL)
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags::TRANSFER)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
        // Safety: the description lives through the call.
        unsafe { device.raw().create_render_pass(&vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpasses).dependencies(&dependencies), None) }.map_err(VulkanError::at("a render pass"))
    }

    pub fn render_pass(&self) -> vk::RenderPass {
        self.render_pass
    }

    /// Whether the depth and stencil take none of the phone's memory unless the GPU has to spill them.
    pub fn depth_is_lazy(&self) -> bool {
        self.depth_stencil.memory_flags.contains(vk::MemoryPropertyFlags::LAZILY_ALLOCATED)
    }

    /// Draws a frame over `clear` and reads it back, four bytes a pixel, from the top left.
    pub fn draw(&self, clear: [f32; 4], encode: impl FnOnce(vk::CommandBuffer)) -> Result<Vec<u8>, VulkanError> {
        let (width, height) = (self.extent.width, self.extent.height);
        let picture = Buffer::for_reading(&self.device, "the picture", u64::from(width) * u64::from(height) * 4)?;
        let raw = self.device.raw();
        // Safety: the commands name what the target and the caller hold until the GPU is done.
        self.device.run_and_wait(|commands| unsafe {
            let values = [vk::ClearValue { color: vk::ClearColorValue { float32: clear } }, vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } }];
            let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: self.extent };
            raw.cmd_begin_render_pass(commands, &vk::RenderPassBeginInfo::default().render_pass(self.render_pass).framebuffer(self.framebuffer).render_area(area).clear_values(&values), vk::SubpassContents::INLINE);
            // Upside down, for the shaders' y goes up as on the web and in Metal.
            raw.cmd_set_viewport(commands, 0, &[vk::Viewport { x: 0.0, y: height as f32, width: width as f32, height: -(height as f32), min_depth: 0.0, max_depth: 1.0 }]);
            raw.cmd_set_scissor(commands, 0, &[area]);
            encode(commands);
            raw.cmd_end_render_pass(commands);
            let layers = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
            let copy = vk::BufferImageCopy::default().image_subresource(layers).image_extent(vk::Extent3D { width, height, depth: 1 });
            raw.cmd_copy_image_to_buffer(commands, self.color.raw, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, picture.raw(), &[copy]);
            let read = [vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(picture.raw())
                .size(vk::WHOLE_SIZE)];
            raw.cmd_pipeline_barrier(commands, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[], &read, &[]);
        })?;
        Ok(picture.bytes().to_vec())
    }
}

impl Drop for OffscreenTarget {
    fn drop(&mut self) {
        // Safety: `draw` waits for the GPU, so nothing of the target is in use.
        unsafe {
            self.device.raw().destroy_framebuffer(self.framebuffer, None);
            self.device.raw().destroy_render_pass(self.render_pass, None);
        }
    }
}
