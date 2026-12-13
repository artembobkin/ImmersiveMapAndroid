// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The whole path on the machine's own Vulkan: a shader of the core made a
//! pipeline, its buffers written in the memory the GPU reads, a pass with a
//! transient depth, the picture read back.

use ash::vk;
use map_vulkan::buffer::Buffer;
use map_vulkan::device::Device;
use map_vulkan::pipeline::{BindGroup, Pipeline, PipelineDescription};
use map_vulkan::target::OffscreenTarget;

const SIDE: u32 = 256;

#[test]
fn a_star_is_drawn_where_it_stands() {
    let device = Device::new(true).expect("a device");
    println!("adapter: {} (validated: {})", device.name, device.is_validated);
    let target = OffscreenTarget::new(&device, SIDE, SIDE).expect("a target");

    let attribute = |location, offset, format| vk::VertexInputAttributeDescription { location, binding: 0, format, offset };
    let float = vk::Format::R32_SFLOAT;
    let additive = vk::PipelineColorBlendAttachmentState {
        blend_enable: vk::TRUE,
        src_color_blend_factor: vk::BlendFactor::SRC_ALPHA,
        dst_color_blend_factor: vk::BlendFactor::ONE,
        color_blend_op: vk::BlendOp::ADD,
        src_alpha_blend_factor: vk::BlendFactor::ONE,
        dst_alpha_blend_factor: vk::BlendFactor::ONE,
        alpha_blend_op: vk::BlendOp::ADD,
        color_write_mask: vk::ColorComponentFlags::RGBA,
    };
    let pipeline = Pipeline::new(
        &device,
        target.render_pass(),
        &PipelineDescription {
            name: "the stars",
            wgsl: map_shaders::source("starfield/shaders/starfield-stars.wgsl").expect("the stars' shader"),
            constants: &[],
            vertex_entry: "starfieldVertex",
            fragment_entry: "starfieldFragment",
            bindings: &[(0, vk::DescriptorType::UNIFORM_BUFFER)],
            vertex_buffers: &[vk::VertexInputBindingDescription { binding: 0, stride: 32, input_rate: vk::VertexInputRate::INSTANCE }],
            vertex_attributes: &[attribute(0, 0, vk::Format::R32G32B32_SFLOAT), attribute(1, 12, float), attribute(2, 16, float), attribute(3, 20, float), attribute(4, 24, float), attribute(5, 28, float)],
            blend: additive,
            depth_stencil: vk::PipelineDepthStencilStateCreateInfo::default().depth_test_enable(true).depth_compare_op(vk::CompareOp::LESS_OR_EQUAL),
        },
    )
    .expect("a pipeline");

    let bytes = |floats: &[f32]| floats.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<u8>>();
    let identity: [f32; 16] = std::array::from_fn(|i| if i % 5 == 0 { 1.0 } else { 0.0 });
    let side = SIDE as f32;
    let params = [&identity[..], &identity[..], &[side, side, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]].concat();
    let params = Buffer::with_contents(&device, "params", vk::BufferUsageFlags::UNIFORM_BUFFER, &bytes(&params)).expect("params");
    // One star up and to the right of the middle: position, size, brightness, temperature, phase, halo.
    let star = Buffer::with_contents(&device, "star", vk::BufferUsageFlags::VERTEX_BUFFER, &bytes(&[0.5, 0.5, 0.0, 60.0, 1.0, 0.5, 0.0, 0.0])).expect("a star");
    println!("buffers in {:?}, depth lazy: {}", star.memory_flags(), target.depth_is_lazy());
    assert!(star.memory_flags().contains(vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::DEVICE_LOCAL), "the buffer is not in the memory the two share");
    let group = BindGroup::new(&pipeline, &[(0, vk::DescriptorType::UNIFORM_BUFFER, &params)]).expect("a group");

    let picture = target
        .draw([0.0, 0.0, 0.0, 1.0], |commands| {
            pipeline.bind(commands, &group);
            // Safety: the buffers outlive the draw, which waits for the GPU.
            unsafe {
                device.raw().cmd_bind_vertex_buffers(commands, 0, &[star.raw()], &[0]);
                device.raw().cmd_draw(commands, 6, 1, 0, 0);
            }
        })
        .expect("a picture");

    let green = |x: u32, y: u32| picture[((y * SIDE + x) * 4 + 1) as usize];
    assert!(green(192, 64) > 200, "the star's middle is {}", green(192, 64));
    for (x, y) in [(192, 192), (64, 64), (64, 192), (128, 128)] {
        assert_eq!(green(x, y), 0, "something is drawn at {x}, {y}");
    }
    assert_eq!(device.complaints(), 0, "the validation layer complained");
}
