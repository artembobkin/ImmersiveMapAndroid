// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! A prepared tile on the GPU, a port of the web's `store/tile-gpu.ts`: the
//! arena the core wrote (every GPU-bound array of the tile in one blob, in
//! the canonical slot order, each span 256-byte aligned) uploaded as one
//! buffer, and the views the drawers read: the ground, the road buckets and
//! the bridge overlay, each with its style tables bound as storage.

use tile_parse::unification::{ARENA_SPAN_ALIGNMENT, ArenaSpan, GroundStyleRun, RUN_FLATTENED, TileArenaMeta};
use wgpu::util::DeviceExt;

/// The road structures and roles in the arena's order (the web's
/// `roadStructureDrawOrder` and `roadPassRoleDrawOrder`).
pub const ROAD_STRUCTURES: usize = 4;
pub const ROAD_ROLES: usize = 5;
/// The geometry layers: the ground, the road buckets, the bridge overlay.
const GEOMETRY_LAYERS: usize = 1 + ROAD_STRUCTURES * ROAD_ROLES + 1;
const SPANS_PER_LAYER: usize = 5;
/// Byte strides of the style tables (`ArenaStride`).
const POLYGON_STYLE_BYTES: usize = 16;
const ZOOM_FADE_BYTES: usize = 8;
const LINE_STYLE_BYTES: usize = 68;

/// What the road pass reads of a road style before drawing (`RoadStyleInfo`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoadStyleInfo {
    pub is_alpha_opaque: bool,
    pub zoom_fade: [f32; 2],
    pub ramp_start_alpha: f32,
    pub ramp_start_zoom: f32,
    pub ramp_end_zoom: f32,
    pub is_dashed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoadLayerPass {
    Hidden,
    Opaque,
    Blended,
}

/// The fade's progress at the camera zoom, as the shader computes it (`styleFadeProgress`).
pub fn style_fade_progress(zoom_fade: [f32; 2], camera_zoom: f32) -> f32 {
    let span = zoom_fade[1] - zoom_fade[0];
    if span == 0.0 {
        return if camera_zoom >= zoom_fade[1] { 1.0 } else { 0.0 };
    }
    ((camera_zoom - zoom_fade[0]) / span).clamp(0.0, 1.0)
}

/// A road layer's pass this frame: opaque writes its rank unblended, anything else blends.
pub fn road_layer_pass(styles: &[RoadStyleInfo], camera_zoom: f32) -> RoadLayerPass {
    if styles.is_empty() {
        return RoadLayerPass::Blended;
    }
    if styles.iter().all(|style| style_fade_progress(style.zoom_fade, camera_zoom) <= 0.0) {
        return RoadLayerPass::Hidden;
    }
    let opaque = styles.iter().all(|style| {
        let ramp_one = style.ramp_start_alpha >= 1.0 || style.ramp_end_zoom <= style.ramp_start_zoom || camera_zoom >= style.ramp_end_zoom;
        style.is_alpha_opaque && !style.is_dashed && ramp_one && style_fade_progress(style.zoom_fade, camera_zoom) >= 1.0
    });
    if opaque { RoadLayerPass::Opaque } else { RoadLayerPass::Blended }
}

/// One geometry layer's view of the arena.
pub struct GpuGeometryLayer {
    /// Bytes into the arena.
    pub vertex_offset: u64,
    pub index_offset: u64,
    pub index_count: u32,
    pub index_format: wgpu::IndexFormat,
    /// The three style tables, `None` for an empty layer.
    pub styles: Option<wgpu::BindGroup>,
    /// The ground's runs, by style and class in paint order.
    pub runs: Vec<GroundStyleRun>,
    pub is_flattened: bool,
    pub road_styles: Vec<RoadStyleInfo>,
    /// The road buckets only: the index the one-pixel edge lines start at.
    pub edge_line_index_start: Option<u32>,
}

impl GpuGeometryLayer {
    pub fn base_vertex(&self) -> i32 {
        (self.vertex_offset / 16) as i32
    }

    pub fn first_index(&self) -> u32 {
        let width = if self.index_format == wgpu::IndexFormat::Uint16 { 2 } else { 4 };
        (self.index_offset / width) as u32
    }
}

pub struct GpuTile {
    pub buffer: wgpu::Buffer,
    pub byte_length: u64,
    pub ground: GpuGeometryLayer,
    /// The road buckets in the arena's order: structure by structure, role by role.
    pub roads: Vec<GpuGeometryLayer>,
    pub bridge_overlay: GpuGeometryLayer,
}

impl GpuTile {
    /// A road bucket by its structure and role, in the arena's orders.
    pub fn road(&self, structure: usize, role: usize) -> &GpuGeometryLayer {
        &self.roads[structure * ROAD_ROLES + role]
    }
}

fn f32_at(arena: &[u8], at: usize) -> f32 {
    arena.get(at..at + 4).map_or(0.0, |bytes| f32::from_le_bytes(bytes.try_into().expect("4 bytes")))
}

/// A road layer's style tables, read out of the arena before upload.
fn read_road_styles(arena: &[u8], styles: &ArenaSpan, fades: &ArenaSpan, lines: &ArenaSpan) -> Vec<RoadStyleInfo> {
    let count = styles.element_count;
    if count == 0 || fades.element_count != count || lines.element_count != count {
        return Vec::new();
    }
    (0..count)
        .map(|i| {
            let fade = fades.byte_offset + i * ZOOM_FADE_BYTES;
            let line = lines.byte_offset + i * LINE_STYLE_BYTES;
            RoadStyleInfo {
                is_alpha_opaque: f32_at(arena, styles.byte_offset + i * POLYGON_STYLE_BYTES + 12) >= 1.0,
                zoom_fade: [f32_at(arena, fade), f32_at(arena, fade + 4)],
                // LineStyle: dashLengthPoints at 4, rampStartZoom at 36, rampEndZoom at 40, rampStartAlpha at 44.
                is_dashed: f32_at(arena, line + 4) > 0.0,
                ramp_start_zoom: f32_at(arena, line + 36),
                ramp_end_zoom: f32_at(arena, line + 40),
                ramp_start_alpha: f32_at(arena, line + 44),
            }
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArenaMismatch(pub String);

/// Uploads a prepared tile and makes its layers' views. Fails when the
/// spans do not fit the arena: the tile is then taken as unreadable.
pub fn create_gpu_tile(device: &wgpu::Device, styles_layout: &wgpu::BindGroupLayout, arena: &[u8], meta: &TileArenaMeta) -> Result<GpuTile, ArenaMismatch> {
    if meta.spans.len() < GEOMETRY_LAYERS * SPANS_PER_LAYER {
        return Err(ArenaMismatch(format!("{} spans, fewer than the geometry layers' {}", meta.spans.len(), GEOMETRY_LAYERS * SPANS_PER_LAYER)));
    }
    for span in &meta.spans {
        if span.byte_offset % ARENA_SPAN_ALIGNMENT != 0 || span.byte_offset + span.byte_count > arena.len() {
            return Err(ArenaMismatch("a span lies outside the arena".to_owned()));
        }
    }
    // The buffer's size is a multiple of 4, as a buffer mapped at creation must be.
    let mut contents = arena.to_vec();
    contents.resize(arena.len().div_ceil(4).max(4) * 4, 0);
    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("tile arena"), contents: &contents, usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::INDEX | wgpu::BufferUsages::STORAGE });
    let mut road_index = 0;
    let mut layers: Vec<GpuGeometryLayer> = (0..GEOMETRY_LAYERS)
        .map(|layer| {
            let [vertices, indices, styles, fades, lines] = std::array::from_fn(|i| meta.spans[layer * SPANS_PER_LAYER + i]);
            let is_ground = layer == 0;
            let is_road = layer > 0 && layer < GEOMETRY_LAYERS - 1;
            let empty = indices.element_count == 0 || styles.byte_count == 0;
            let binding = |binding: u32, span: &ArenaSpan, minimum: usize| wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &buffer, offset: span.byte_offset as u64, size: wgpu::BufferSize::new(span.byte_count.max(minimum) as u64) }),
            };
            let bind_group = (!empty).then(|| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("tile styles"),
                    layout: styles_layout,
                    entries: &[binding(0, &styles, POLYGON_STYLE_BYTES), binding(1, &fades, ZOOM_FADE_BYTES), binding(2, &lines, LINE_STYLE_BYTES)],
                })
            });
            let edge_line_index_start = is_road.then(|| meta.road_edge_line_index_starts.get(road_index).map(|&start| start as u32)).flatten();
            if is_road {
                road_index += 1;
            }
            GpuGeometryLayer {
                vertex_offset: vertices.byte_offset as u64,
                index_offset: indices.byte_offset as u64,
                index_count: indices.element_count as u32,
                index_format: if indices.index_width == Some(2) { wgpu::IndexFormat::Uint16 } else { wgpu::IndexFormat::Uint32 },
                styles: bind_group,
                runs: if is_ground { meta.ground_style_runs.clone() } else { Vec::new() },
                is_flattened: is_ground && meta.ground_style_runs.iter().any(|run| run.flags & RUN_FLATTENED != 0),
                road_styles: if is_road { read_road_styles(arena, &styles, &fades, &lines) } else { Vec::new() },
                edge_line_index_start,
            }
        })
        .collect();
    let bridge_overlay = layers.pop().expect("the bridge overlay");
    let roads = layers.split_off(1);
    let ground = layers.pop().expect("the ground");
    Ok(GpuTile { byte_length: contents.len() as u64, buffer, ground, roads, bridge_overlay })
}
