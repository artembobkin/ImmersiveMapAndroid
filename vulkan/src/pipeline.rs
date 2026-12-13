// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! A pipeline of one of the core's shaders, with what it binds.

use std::ffi::CString;
use std::sync::Arc;

use ash::vk;

use crate::buffer::Buffer;
use crate::device::{Device, VulkanError};
use crate::shader;

/// What a pipeline is built of.
pub struct PipelineDescription<'a> {
    pub name: &'a str,
    pub wgsl: &'a str,
    /// The shader's override constants, by name.
    pub constants: &'a [(&'a str, f64)],
    pub vertex_entry: &'a str,
    pub fragment_entry: &'a str,
    /// The buffers of group 0, by their binding.
    pub bindings: &'a [(u32, vk::DescriptorType)],
    pub vertex_buffers: &'a [vk::VertexInputBindingDescription],
    pub vertex_attributes: &'a [vk::VertexInputAttributeDescription],
    pub blend: vk::PipelineColorBlendAttachmentState,
    pub depth_stencil: vk::PipelineDepthStencilStateCreateInfo<'a>,
}

pub struct Pipeline {
    device: Arc<Device>,
    raw: vk::Pipeline,
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
}

impl Pipeline {
    pub fn new(device: &Arc<Device>, render_pass: vk::RenderPass, description: &PipelineDescription) -> Result<Pipeline, VulkanError> {
        let code = shader::spirv(description.name, description.wgsl, description.constants)?;
        let entry = |name: &str| CString::new(name).map_err(|_| VulkanError(format!("{name:?} is no name of an entry point")));
        let (vertex_entry, fragment_entry) = (entry(description.vertex_entry)?, entry(description.fragment_entry)?);
        let raw = device.raw();
        let failed = VulkanError::at(description.name);
        // Safety: what is made is put in `pipeline` at once, which frees it, whole or in part. The module goes once the pipeline is built.
        unsafe {
            let mut pipeline = Pipeline { device: device.clone(), raw: vk::Pipeline::null(), layout: vk::PipelineLayout::null(), set_layout: vk::DescriptorSetLayout::null() };
            let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
            let bindings: Vec<_> = description.bindings.iter().map(|&(binding, kind)| vk::DescriptorSetLayoutBinding::default().binding(binding).descriptor_type(kind).descriptor_count(1).stage_flags(stages)).collect();
            pipeline.set_layout = raw.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None).map_err(&failed)?;
            let set_layouts = [pipeline.set_layout];
            pipeline.layout = raw.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts), None).map_err(&failed)?;

            let module = raw.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(&failed)?;
            let shader_stages = [
                vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(module).name(&vertex_entry),
                vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(module).name(&fragment_entry),
            ];
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default().vertex_binding_descriptions(description.vertex_buffers).vertex_attribute_descriptions(description.vertex_attributes);
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
            let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
            let samples = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let blends = [description.blend];
            let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blends);
            let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR]);
            let info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&shader_stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&assembly)
                .viewport_state(&viewport)
                .rasterization_state(&raster)
                .multisample_state(&samples)
                .depth_stencil_state(&description.depth_stencil)
                .color_blend_state(&blend)
                .dynamic_state(&dynamic)
                .layout(pipeline.layout)
                .render_pass(render_pass);
            let built = raw.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None);
            raw.destroy_shader_module(module, None);
            pipeline.raw = built.map_err(|(_, error)| failed(error))?[0];
            Ok(pipeline)
        }
    }

    /// Binds the pipeline and its group for the draws that follow.
    pub fn bind(&self, commands: vk::CommandBuffer, group: &BindGroup) {
        // Safety: the caller holds the pipeline and the group until the GPU is done with `commands`.
        unsafe {
            self.device.raw().cmd_bind_pipeline(commands, vk::PipelineBindPoint::GRAPHICS, self.raw);
            self.device.raw().cmd_bind_descriptor_sets(commands, vk::PipelineBindPoint::GRAPHICS, self.layout, 0, &[group.set], &[]);
        }
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        // Safety: the owner drops a pipeline once the GPU is done with it.
        unsafe {
            self.device.raw().destroy_pipeline(self.raw, None);
            self.device.raw().destroy_pipeline_layout(self.layout, None);
            self.device.raw().destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

/// The buffers a pipeline's group 0 reads, which the caller keeps as long as the group.
pub struct BindGroup {
    device: Arc<Device>,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
}

impl BindGroup {
    pub fn new(pipeline: &Pipeline, buffers: &[(u32, vk::DescriptorType, &Buffer)]) -> Result<BindGroup, VulkanError> {
        let device = &pipeline.device;
        let failed = VulkanError::at("a descriptor set");
        // Safety: the pool is the group's own, and the buffers are live as they are written into the set.
        unsafe {
            let sizes: Vec<_> = buffers.iter().map(|&(_, ty, _)| vk::DescriptorPoolSize { ty, descriptor_count: 1 }).collect();
            let pool = device.raw().create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).map_err(&failed)?;
            let mut group = BindGroup { device: device.clone(), pool, set: vk::DescriptorSet::null() };
            let layouts = [pipeline.set_layout];
            group.set = device.raw().allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts)).map_err(&failed)?[0];
            for &(binding, kind, buffer) in buffers {
                let info = [vk::DescriptorBufferInfo { buffer: buffer.raw(), offset: 0, range: vk::WHOLE_SIZE }];
                device.raw().update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(group.set).dst_binding(binding).descriptor_type(kind).buffer_info(&info)], &[]);
            }
            Ok(group)
        }
    }
}

impl Drop for BindGroup {
    fn drop(&mut self) {
        // Safety: the owner drops a group once the GPU is done with it.
        unsafe { self.device.raw().destroy_descriptor_pool(self.pool, None) };
    }
}
