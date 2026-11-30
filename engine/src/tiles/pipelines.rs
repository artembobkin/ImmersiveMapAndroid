// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The flat tile pipelines and the placement prepass's, ports of the web's
//! `pipelines/tile-pipeline.ts` and `pipelines/placement-pipeline.ts` on
//! the web's own shaders (`shaders/web`, copied from ImmersiveMap Web):
//!
//! - `OpaqueFills`: the ground's opaque fills, unblended, the rank band
//!   written (less-equal) under the tile-priority test (the priority bits alone).
//! - `Fills`: the translucent fills, blended, tested only.
//! - `Lines`: the ground's ribbons and the bridge overlay, blended, tested only, with the line fields.
//! - `RoadOpaque` / `RoadBlended`: the road ribbons, the rank written under a strict test.
//! - `RoadEdgeLines`: the roads' one-pixel edge lines, line primitives.
//!
//! The layouts are the web's, less the globe's binding (frame binding 3),
//! which only the sphere's shaders read. The relief's variants are left
//! out until the relief is ported: every class binds the relief's empty
//! group, as the web does on the plane.

use crate::frame::FrameFormats;

/// The flat tile shader, put together as the web does: the libraries, then the tile shader.
pub const TILE_SHADER: &str = concat!(
    include_str!("../../shaders/web/tile/shaders/tile-shading.wgsl"),
    "\n",
    include_str!("../../shaders/web/ground-fog/shaders/ground-fog.wgsl"),
    "\n",
    include_str!("../../shaders/web/shadows/shaders/shadow.wgsl"),
    "\n",
    include_str!("../../shaders/web/shadows/shaders/ground-shadow-receiver.wgsl"),
    "\n",
    include_str!("../../shaders/web/tile/relief/shaders/ground-relief.wgsl"),
    "\n",
    include_str!("../../shaders/web/tile/shaders/tile.wgsl"),
);
pub const PLACEMENT_SHADER: &str = include_str!("../../shaders/web/tile/shaders/placement.wgsl");

/// Byte sizes of the uniforms and records the shaders read, checked against
/// the shaders' own layout by the tests.
pub const CAMERA_BYTES: u64 = 80;
pub const OVERVIEW_FADE_BYTES: u64 = 64;
pub const GROUND_FOG_BYTES: u64 = 80;
pub const SHADOW_BYTES: u64 = 288;
pub const GROUND_RELIEF_BYTES: u64 = 144;
pub const TILE_DRAW_BYTES: u64 = 80;

/// The tile-priority stencil (`TileSourceStencilPriority`).
pub mod stencil {
    /// The reference of a source, 1 to 17: the cleared stencil (0) is ground nobody was given.
    pub fn reference(source_zoom: i32) -> u32 {
        source_zoom.clamp(0, 16) as u32 + 1
    }
    pub const PRIORITY_MASK: u32 = 0x3f;
    /// The standing surfaces raise it as they draw: nothing lying on the ground paints over them.
    pub const SURFACE_MASK_BIT: u32 = 0x80;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FlatTileClass {
    OpaqueFills,
    Fills,
    Lines,
    RoadOpaque,
    RoadBlended,
    RoadEdgeLines,
}

impl FlatTileClass {
    pub const ALL: [FlatTileClass; 6] = [FlatTileClass::OpaqueFills, FlatTileClass::Fills, FlatTileClass::Lines, FlatTileClass::RoadOpaque, FlatTileClass::RoadBlended, FlatTileClass::RoadEdgeLines];

    fn is_road(self) -> bool {
        matches!(self, FlatTileClass::RoadOpaque | FlatTileClass::RoadBlended | FlatTileClass::RoadEdgeLines)
    }

    fn is_blended(self) -> bool {
        !matches!(self, FlatTileClass::OpaqueFills | FlatTileClass::RoadOpaque)
    }

    /// The override constants of the class's variant (`kTile*`).
    fn constants(self) -> [(&'static str, f64); 5] {
        let flag = |on: bool| if on { 1.0 } else { 0.0 };
        [
            ("kTileLineFields", flag(!matches!(self, FlatTileClass::OpaqueFills | FlatTileClass::Fills))),
            ("kTileRoadRibbons", flag(self.is_road())),
            ("kTileRoadBlended", flag(matches!(self, FlatTileClass::RoadBlended | FlatTileClass::RoadEdgeLines))),
            ("kTileGroundRelief", 0.0),
            ("kTileReliefLineDepthPull", 0.0),
        ]
    }

    /// The class's depth-stencil state (`flatTileDepthStencil`), on the plane.
    fn depth_stencil(self, format: wgpu::TextureFormat) -> wgpu::DepthStencilState {
        let opaque = self == FlatTileClass::OpaqueFills;
        let face = wgpu::StencilFaceState { compare: wgpu::CompareFunction::Equal, fail_op: wgpu::StencilOperation::Keep, depth_fail_op: wgpu::StencilOperation::Keep, pass_op: wgpu::StencilOperation::Keep };
        let read_mask = if opaque { stencil::PRIORITY_MASK } else { stencil::PRIORITY_MASK | stencil::SURFACE_MASK_BIT };
        let writes_rank = matches!(self, FlatTileClass::OpaqueFills | FlatTileClass::RoadOpaque | FlatTileClass::RoadBlended);
        wgpu::DepthStencilState {
            format,
            depth_write_enabled: Some(writes_rank),
            depth_compare: Some(if opaque { wgpu::CompareFunction::LessEqual } else { wgpu::CompareFunction::Less }),
            stencil: wgpu::StencilState { front: face, back: face, read_mask, write_mask: 0 },
            bias: wgpu::DepthBiasState::default(),
        }
    }
}

/// The tile vertex (`TileVertexIn`), 16 bytes.
const TILE_VERTEX_ATTRIBUTES: [wgpu::VertexAttribute; 5] = [
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 0, shader_location: 0 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint8, offset: 8, shader_location: 1 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Sint8, offset: 9, shader_location: 2 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Sint16, offset: 10, shader_location: 3 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Snorm8x2, offset: 12, shader_location: 4 },
];

/// Coverage accumulates on a transparent destination, over an opaque one the result is unchanged.
const TILE_BLEND: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::SrcAlpha, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add },
    alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add },
};

pub struct FlatTilePipelines {
    pub frame_layout: wgpu::BindGroupLayout,
    pub draw_layout: wgpu::BindGroupLayout,
    pub styles_layout: wgpu::BindGroupLayout,
    pub relief_layout: wgpu::BindGroupLayout,
    classes: Vec<(FlatTileClass, wgpu::RenderPipeline)>,
    /// The placement prepass on the plane.
    pub placement: wgpu::RenderPipeline,
}

fn uniform(binding: u32, visibility: wgpu::ShaderStages, size: u64) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: wgpu::BufferSize::new(size) }, count: None }
}

fn storage(binding: u32, visibility: wgpu::ShaderStages, size: Option<u64>) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: size.and_then(wgpu::BufferSize::new) }, count: None }
}

fn texture(binding: u32, visibility: wgpu::ShaderStages, sample_type: wgpu::TextureSampleType, view_dimension: wgpu::TextureViewDimension) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility, ty: wgpu::BindingType::Texture { sample_type, view_dimension, multisampled: false }, count: None }
}

fn sampler(binding: u32, visibility: wgpu::ShaderStages, kind: wgpu::SamplerBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility, ty: wgpu::BindingType::Sampler(kind), count: None }
}

impl FlatTilePipelines {
    pub fn new(device: &wgpu::Device, formats: FrameFormats) -> FlatTilePipelines {
        use wgpu::ShaderStages as S;
        let both = S::VERTEX | S::FRAGMENT;
        let float = wgpu::TextureSampleType::Float { filterable: true };
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tile frame"),
            entries: &[
                uniform(0, both, CAMERA_BYTES),
                uniform(1, both, OVERVIEW_FADE_BYTES),
                // The ground fog, mixed in by every ground fragment.
                uniform(2, S::FRAGMENT, GROUND_FOG_BYTES),
                // The ground's shadows: the frame's shadow uniform, the ground shadow mask and its sampler,
                uniform(4, S::FRAGMENT, SHADOW_BYTES),
                texture(5, S::FRAGMENT, float, wgpu::TextureViewDimension::D2),
                sampler(6, S::FRAGMENT, wgpu::SamplerBindingType::Filtering),
                // and the shadow map's windows, which the relief samples at its raised points.
                texture(7, S::FRAGMENT, wgpu::TextureSampleType::Depth, wgpu::TextureViewDimension::D2Array),
                sampler(8, S::FRAGMENT, wgpu::SamplerBindingType::Comparison),
            ],
        });
        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("tile draw"), entries: &[storage(0, both, Some(TILE_DRAW_BYTES))] });
        let styles_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("tile styles"), entries: &[storage(0, both, None), storage(1, both, None), storage(2, both, None)] });
        let relief_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ground relief"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: both, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(GROUND_RELIEF_BYTES) }, count: None },
                texture(1, S::VERTEX, float, wgpu::TextureViewDimension::D2),
                texture(2, S::FRAGMENT, float, wgpu::TextureViewDimension::D2),
                texture(3, S::FRAGMENT, float, wgpu::TextureViewDimension::D2),
                sampler(4, both, wgpu::SamplerBindingType::Filtering),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("tile"), bind_group_layouts: &[Some(&frame_layout), Some(&draw_layout), Some(&styles_layout), Some(&relief_layout)], immediate_size: 0 });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("tile"), source: wgpu::ShaderSource::Wgsl(TILE_SHADER.into()) });
        let classes = FlatTileClass::ALL
            .iter()
            .map(|&class| {
                let constants = class.constants();
                let options = wgpu::PipelineCompilationOptions { constants: &constants, zero_initialize_workgroup_memory: false };
                let edge_lines = class == FlatTileClass::RoadEdgeLines;
                let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(&format!("tile {class:?}")),
                    layout: Some(&layout),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("tileVertex"),
                        compilation_options: options.clone(),
                        buffers: &[Some(wgpu::VertexBufferLayout { array_stride: 16, step_mode: wgpu::VertexStepMode::Vertex, attributes: &TILE_VERTEX_ATTRIBUTES })],
                    },
                    primitive: if edge_lines {
                        wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::LineList, ..Default::default() }
                    } else {
                        wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, front_face: wgpu::FrontFace::Ccw, cull_mode: Some(wgpu::Face::Back), ..Default::default() }
                    },
                    depth_stencil: Some(class.depth_stencil(formats.world_depth_stencil)),
                    multisample: wgpu::MultisampleState::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some(if class.is_road() { "tileRoadFragment" } else { "tileFragment" }),
                        compilation_options: options,
                        targets: &[Some(wgpu::ColorTargetState { format: formats.color, blend: class.is_blended().then_some(TILE_BLEND), write_mask: wgpu::ColorWrites::ALL })],
                    }),
                    multiview_mask: None,
                    cache: None,
                });
                (class, pipeline)
            })
            .collect();

        // The placement prepass: the depth always passes and is never
        // written, the priority bits are replaced by the source's reference.
        let mark = wgpu::StencilFaceState { compare: wgpu::CompareFunction::Always, fail_op: wgpu::StencilOperation::Keep, depth_fail_op: wgpu::StencilOperation::Keep, pass_op: wgpu::StencilOperation::Replace };
        let placement_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("placement"), bind_group_layouts: &[Some(&frame_layout), Some(&draw_layout)], immediate_size: 0 });
        let placement_module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("placement"), source: wgpu::ShaderSource::Wgsl(PLACEMENT_SHADER.into()) });
        let placement = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("placement stencil"),
            layout: Some(&placement_layout),
            vertex: wgpu::VertexState { module: &placement_module, entry_point: Some("placementVertex"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, front_face: wgpu::FrontFace::Ccw, cull_mode: Some(wgpu::Face::Back), ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: formats.world_depth_stencil,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState { front: mark, back: mark, read_mask: 0, write_mask: stencil::PRIORITY_MASK },
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &placement_module,
                entry_point: Some("placementFragment"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: formats.color, blend: None, write_mask: wgpu::ColorWrites::empty() })],
            }),
            multiview_mask: None,
            cache: None,
        });
        FlatTilePipelines { frame_layout, draw_layout, styles_layout, relief_layout, classes, placement }
    }

    pub fn pipeline(&self, class: FlatTileClass) -> &wgpu::RenderPipeline {
        &self.classes.iter().find(|(c, _)| *c == class).expect("every class is built").1
    }
}
