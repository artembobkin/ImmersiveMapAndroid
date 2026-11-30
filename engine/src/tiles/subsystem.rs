// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The flat map's tiles in the frame: the placement prepass (the web's
//! `PlacementStencilSubsystem`, on the plane) and the ground with what lies
//! on it (`FlatMapSurfaceSubsystem` over `FlatMapSurfaceDrawer`), with the
//! resident tiles they draw from (the web's working set, much reduced).
//!
//! Each frame the subsystem takes the tiles that landed, asks the loader
//! for the coverage's missing ones, plans the placements with the core's
//! planner (a target not in yet draws what the last frame showed there,
//! else its resident descendants, else its finest resident ancestor), and
//! records the draws in the web's order:
//!
//! - placement stencil: every placement's square marked with its source's
//!   zoom, coarse first, so the ground paints each slot from one source;
//! - ground: every source's opaque fills, then the translucent fills;
//! - roads: the ground's ribbons, the road buckets nearest band first
//!   (opaque, then blended), the roads' edge lines, the bridge overlay.
//!
//! Not yet here: raster stand-ins for the far rings (their targets draw
//! their geometry), the relief, the shadows and the fog (their uniforms are
//! bound at strength zero), and the sphere.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use map_frame::planner::{self, NoRelief, Placement, PlannerInput, Rules, Slot, T};
use map_geo::matrix;
use tile_parse::unification::{GroundStyleRun, RUN_ALPHA_OPAQUE, RUN_FLATTENED, RUN_LINES_CLASS};
use wgpu::util::DeviceExt;

use super::gpu::{GpuGeometryLayer, GpuTile, ROAD_ROLES, ROAD_STRUCTURES, RoadLayerPass, create_gpu_tile, road_layer_pass, style_fade_progress};
use super::loader::{Outcome, TileKey, TileLoader, key};
use super::pipelines::{self, FlatTileClass, FlatTilePipelines, stencil};
use crate::frame::{FrameContext, FrameFormats, RenderSubsystem};
use crate::render_layer::RenderLayer;

/// The rank-depth constants (`GlobeSurfaceDepthRank`, `RoadRankDepth`).
mod depth_rank {
    pub const LAYER_DEPTH_STEP: f32 = 3.2e-6;
    /// The ribbons class sits one class band nearer than the fills: 256 styles and one step.
    pub const CLASS_DEPTH_BAND: f32 = 257.0 * LAYER_DEPTH_STEP;
    pub const FLAT_ROADS_DEPTH_OFFSET: f32 = 600.0 * LAYER_DEPTH_STEP;
    pub const RANKS_PER_BAND: f32 = 12.0;
    /// The roles of a structure's band, in its order; the overlay role has a band of its own.
    const STRUCTURE_ROLES: usize = 4;
    pub const BRIDGE_OVERLAY_BAND: usize = super::ROAD_STRUCTURES * STRUCTURE_ROLES;

    /// The band of a road bucket: structure and role by their indices in the arena's orders.
    pub fn band(structure: usize, role: usize) -> usize {
        if role < STRUCTURE_ROLES { structure * STRUCTURE_ROLES + role } else { BRIDGE_OVERLAY_BAND + 1 + structure }
    }

    pub fn depth_offset(band: usize) -> f32 {
        FLAT_ROADS_DEPTH_OFFSET + band as f32 * RANKS_PER_BAND * LAYER_DEPTH_STEP
    }

    /// Every road bucket with its band, nearest first: the order the roads draw in.
    pub fn layers_nearest_first() -> Vec<(usize, usize, usize)> {
        let mut layers: Vec<(usize, usize, usize)> = (0..super::ROAD_STRUCTURES).flat_map(|s| (0..super::ROAD_ROLES).map(move |r| (s, r, band(s, r)))).collect();
        layers.sort_by_key(|layer| std::cmp::Reverse(layer.2));
        layers
    }

    /// The share of a road's alpha its edge lines draw with.
    pub const ROAD_EDGE_LINE_ALPHA: f32 = 0.5;
}

/// How long a tile that could not be fetched waits before it is asked for again.
const RETRY_AFTER: Duration = Duration::from_secs(5);
/// The GPU bytes the resident tiles may hold before the least recently drawn go.
const RESIDENT_BYTE_BUDGET: u64 = 192 << 20;
/// The tiles subdivided for the sphere: their roads are baked into the lines class (`ground-subdivision.ts`).
fn is_subdivided(zoom: i32) -> bool {
    zoom <= 7
}

/// Which of a tile's layers a draw reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LayerRef {
    Ground,
    Road(usize),
    Bridge,
}

#[derive(Debug, Clone, Copy)]
struct Draw {
    class: FlatTileClass,
    tile: TileKey,
    layer: LayerRef,
    first_index: u32,
    count: u32,
    base_vertex: i32,
    instance: u32,
    stencil: u32,
}

struct Resident {
    /// `None` for a tile the archive does not have: it is in, and draws nothing.
    gpu: Option<GpuTile>,
    last_used: u64,
}

/// A source's draws this frame: one per (tile, wrap), finest first.
struct Source {
    tile: T,
    wrap: i32,
    stencil: u32,
    draws_lines: bool,
}

/// What the tiles did in the last frame.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TileStats {
    pub resident: usize,
    pub resident_bytes: u64,
    pub placements: usize,
    pub draws: usize,
    /// Tiles that landed in this frame, and the slowest one's load in seconds.
    pub landed: usize,
    pub slowest_load: f64,
    /// Tiles wanted or on their way.
    pub loading: bool,
}

pub struct FlatTilesSubsystem {
    device: wgpu::Device,
    pipelines: FlatTilePipelines,
    loader: TileLoader,
    resident: HashMap<TileKey, Resident>,
    /// Tiles that could not be read: when, and whether another try could help.
    failed: HashMap<TileKey, (Instant, bool)>,
    previous: Vec<Placement>,
    use_clock: u64,

    camera_buffer: wgpu::Buffer,
    overview_fade_buffer: wgpu::Buffer,
    frame_group: wgpu::BindGroup,
    relief_group: wgpu::BindGroup,
    draws_buffer: wgpu::Buffer,
    draws_group: wgpu::BindGroup,
    records: Vec<u8>,

    placement_draws: Vec<(u32, u32)>,
    draws: Vec<Draw>,
    /// Where the roads' draws start in `draws`.
    roads_start: usize,
    stats: TileStats,
}

fn zeroed_uniform(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: &vec![0u8; size as usize], usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST })
}

/// A one-texel texture of `value`, what an input the frame does not have yet is bound to.
fn texel(device: &wgpu::Device, queue: &wgpu::Queue, label: &str, value: [u8; 4]) -> wgpu::TextureView {
    use wgpu::util::DeviceExt as _;
    let size = wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 };
    device
        .create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor { label: Some(label), size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba8Unorm, usage: wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[] },
            wgpu::util::TextureDataOrder::LayerMajor,
            &value,
        )
        .create_view(&wgpu::TextureViewDescriptor::default())
}

fn draws_group(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, buffer: &wgpu::Buffer) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("tile draws"), layout, entries: &[wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() }] })
}

fn draws_buffer(device: &wgpu::Device, records: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor { label: Some("tile draws"), size: records.max(64) * pipelines::TILE_DRAW_BYTES, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false })
}

/// The view depth of the ground point under the centre of the screen, 0
/// when the centre ray misses the ground (`screenCentreGroundDepth`).
pub fn screen_centre_ground_depth(camera: &[f64; 16]) -> f64 {
    let Some(inverse) = matrix::inverted(camera) else {
        return 0.0;
    };
    let unproject = |z: f64| -> Option<[f64; 3]> {
        let w = inverse[11] * z + inverse[15];
        if w.abs() <= f64::MIN_POSITIVE {
            return None;
        }
        Some([(inverse[8] * z + inverse[12]) / w, (inverse[9] * z + inverse[13]) / w, (inverse[10] * z + inverse[14]) / w])
    };
    let (Some(near), Some(far)) = (unproject(0.0), unproject(1.0)) else {
        return 0.0;
    };
    let descent = near[2] - far[2];
    if descent.abs() <= f64::MIN_POSITIVE {
        return 0.0;
    }
    let t = near[2] / descent;
    if !t.is_finite() || t <= 0.0 {
        return 0.0;
    }
    let (gx, gy) = (near[0] + (far[0] - near[0]) * t, near[1] + (far[1] - near[1]) * t);
    let depth = camera[3] * gx + camera[7] * gy + camera[15];
    if depth.is_finite() && depth > 0.0 { depth } else { 0.0 }
}

/// The overview-fade uniform (`writeOverviewFade`), from the CPU camera matrix.
pub fn overview_fade(pixels_per_point: f64, camera_zoom: f64, width: f64, height: f64, camera: &[f64; 16]) -> [f32; 16] {
    let reference_depth = screen_centre_ground_depth(camera);
    let ax = [camera[0], camera[1], camera[3]];
    let ay = [camera[4], camera[5], camera[7]];
    let mut centre_px = 0.0;
    if reference_depth > 0.0 {
        let gradient = [ax[2], ay[2]];
        let length = gradient[0].hypot(gradient[1]);
        let across = if length > 1e-9 { [-gradient[1] / length, gradient[0] / length] } else { [1.0, 0.0] };
        let step_x = ax[0] * across[0] + ay[0] * across[1];
        let step_y = ax[1] * across[0] + ay[1] * across[1];
        let pixels = (step_x * width * 0.5).hypot(step_y * height * 0.5) / reference_depth;
        centre_px = if pixels.is_finite() { pixels } else { 0.0 };
    }
    [pixels_per_point, camera_zoom, width, height, reference_depth, centre_px, 0.0, 0.0, ax[0], ax[1], ax[2], 0.0, ay[0], ay[1], ay[2], 0.0].map(|value| value as f32)
}

/// Tile units per pixel of a dash at a source tile's world size (`lineDashUnitsPerPixel`).
fn line_dash_units_per_pixel(source_tile_world_size: f64, drawable_height_px: f64) -> f64 {
    if source_tile_world_size <= 0.0 || drawable_height_px <= 0.0 {
        return 0.0;
    }
    4096.0 * 2.0 * (std::f64::consts::PI / 8.0).tan() / (drawable_height_px * source_tile_world_size)
}

/// The index spans of a ground layer worth drawing (`visibleRunSpans`): runs
/// faded out drop, contiguous survivors merge.
fn visible_run_spans(layer: &GpuGeometryLayer, camera_zoom: f32, filter: impl Fn(&GroundStyleRun) -> bool) -> Vec<(u32, u32)> {
    let mut spans: Vec<(u32, u32)> = Vec::new();
    if layer.index_count == 0 {
        return spans;
    }
    for run in &layer.runs {
        if !filter(run) || style_fade_progress(run.zoom_fade, camera_zoom) <= 0.0 {
            continue;
        }
        match spans.last_mut() {
            Some(last) if last.0 + last.1 == run.index_start => last.1 += run.index_count,
            _ => spans.push((run.index_start, run.index_count)),
        }
    }
    spans
}

impl FlatTilesSubsystem {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, formats: FrameFormats, loader: TileLoader) -> FlatTilesSubsystem {
        let pipelines = FlatTilePipelines::new(device, formats);
        let camera_buffer = zeroed_uniform(device, "tile camera", pipelines::CAMERA_BYTES);
        let overview_fade_buffer = zeroed_uniform(device, "tile overview fade", pipelines::OVERVIEW_FADE_BYTES);
        // The fog and the shadows at strength zero, until they are ported.
        let fog_buffer = zeroed_uniform(device, "ground fog", pipelines::GROUND_FOG_BYTES);
        let shadow_buffer = zeroed_uniform(device, "shadow", pipelines::SHADOW_BYTES);
        let shadow_mask = texel(device, queue, "ground shadow mask", [255, 255, 255, 255]);
        let shadow_map = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("shadow map"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let linear = device.create_sampler(&wgpu::SamplerDescriptor { label: Some("linear"), mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
        let comparison =
            device.create_sampler(&wgpu::SamplerDescriptor { label: Some("shadow comparison"), mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, compare: Some(wgpu::CompareFunction::LessEqual), ..Default::default() });
        fn buffer(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry { binding, resource: buffer.as_entire_binding() }
        }
        let frame_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tile frame"),
            layout: &pipelines.frame_layout,
            entries: &[
                buffer(0, &camera_buffer),
                buffer(1, &overview_fade_buffer),
                buffer(2, &fog_buffer),
                buffer(4, &shadow_buffer),
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&shadow_mask) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&linear) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&shadow_map) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Sampler(&comparison) },
            ],
        });
        // The relief's empty group (`GroundReliefGpu.bindEmpty`): every class's layout carries it.
        let relief_buffer = zeroed_uniform(device, "ground relief", pipelines::GROUND_RELIEF_BYTES);
        let flat_heights = texel(device, queue, "flat heights", [0, 0, 0, 0]);
        let no_occlusion = texel(device, queue, "no occlusion", [0, 0, 0, 0]);
        let relief_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ground relief empty"),
            layout: &pipelines.relief_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &relief_buffer, offset: 0, size: wgpu::BufferSize::new(pipelines::GROUND_RELIEF_BYTES) }) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&flat_heights) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&flat_heights) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&no_occlusion) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&linear) },
            ],
        });
        let draws_buffer = draws_buffer(device, 1024);
        let draws_group = draws_group(device, &pipelines.draw_layout, &draws_buffer);
        FlatTilesSubsystem {
            device: device.clone(),
            pipelines,
            loader,
            resident: HashMap::new(),
            failed: HashMap::new(),
            previous: Vec::new(),
            use_clock: 0,
            camera_buffer,
            overview_fade_buffer,
            frame_group,
            relief_group,
            draws_buffer,
            draws_group,
            records: Vec::new(),
            placement_draws: Vec::new(),
            draws: Vec::new(),
            roads_start: 0,
            stats: TileStats::default(),
        }
    }

    pub fn stats(&self) -> TileStats {
        self.stats
    }

    /// Whether the loader has tiles to bring in: the host draws again when they land.
    pub fn is_loading(&self) -> bool {
        self.loader.is_busy()
    }

    /// Takes in the tiles that landed since the last frame.
    fn take_landed(&mut self) {
        self.stats.landed = 0;
        self.stats.slowest_load = 0.0;
        for landed in self.loader.landed() {
            let tile_key = key(landed.tile);
            match landed.outcome {
                Outcome::Ready(prepared) => match create_gpu_tile(&self.device, &self.pipelines.styles_layout, &prepared.arena, &prepared.meta) {
                    Ok(gpu) => {
                        self.resident.insert(tile_key, Resident { gpu: Some(gpu), last_used: self.use_clock });
                        self.failed.remove(&tile_key);
                    }
                    Err(why) => {
                        log::warn!("tile {tile_key:?} is unreadable: {}", why.0);
                        self.failed.insert(tile_key, (Instant::now(), false));
                    }
                },
                Outcome::Missing => {
                    self.resident.insert(tile_key, Resident { gpu: None, last_used: self.use_clock });
                }
                Outcome::Failed(error) => {
                    let retry = matches!(error, super::archive::ArchiveError::Unreachable(_));
                    log::warn!("tile {tile_key:?}: {error}");
                    self.failed.insert(tile_key, (Instant::now(), retry));
                }
            }
            self.stats.landed += 1;
            self.stats.slowest_load = self.stats.slowest_load.max(landed.seconds);
        }
    }

    /// Asks the loader for the targets not in yet, in the coverage's order.
    fn want(&mut self, targets: &[(Slot, Rules)]) {
        let now = Instant::now();
        let mut seen = std::collections::HashSet::new();
        let wanted: Vec<T> = targets
            .iter()
            .map(|(slot, _)| slot.tile)
            .filter(|tile| seen.insert(key(*tile)))
            .filter(|tile| !self.resident.contains_key(&key(*tile)))
            .filter(|tile| match self.failed.get(&key(*tile)) {
                Some(&(when, retry)) => retry && now.duration_since(when) >= RETRY_AFTER,
                None => true,
            })
            .collect();
        self.loader.want(wanted);
    }

    /// Lets the least recently drawn tiles go past the budget, never one this frame draws or wants.
    fn evict(&mut self) {
        let bytes = |resident: &Resident| resident.gpu.as_ref().map_or(0, |gpu| gpu.byte_length);
        let mut total: u64 = self.resident.values().map(bytes).sum();
        if total > RESIDENT_BYTE_BUDGET {
            let mut candidates: Vec<(u64, TileKey)> = self.resident.iter().filter(|(_, resident)| resident.last_used < self.use_clock).map(|(&tile, resident)| (resident.last_used, tile)).collect();
            candidates.sort_unstable();
            for (_, tile) in candidates {
                if total <= RESIDENT_BYTE_BUDGET {
                    break;
                }
                if let Some(resident) = self.resident.remove(&tile) {
                    total -= bytes(&resident);
                }
            }
        }
        self.stats.resident = self.resident.len();
        self.stats.resident_bytes = total;
    }

    /// One draw record (`writeDraw`): the tile's model matrix, its depth band, its alpha and its dash scale.
    fn record(&mut self, context: &FrameContext, tile: T, wrap: i32, band_offset: f32, rank_step: f32, alpha_scale: f32) -> u32 {
        let [ox, oy, size] = context.view.presentation.flat.tile_origin_and_size(tile.x, tile.y, tile.z, wrap);
        let scale = (size / 4096.0) as f32;
        let dash = (context.pixels_per_point * line_dash_units_per_pixel(size, context.draw_height as f64)) as f32;
        let values: [f32; 20] = [scale, 0.0, 0.0, 0.0, 0.0, scale, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, ox as f32, oy as f32, 0.0, 1.0, band_offset, rank_step, alpha_scale, dash];
        let instance = (self.records.len() as u64 / pipelines::TILE_DRAW_BYTES) as u32;
        for value in values {
            self.records.extend_from_slice(&value.to_le_bytes());
        }
        instance
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_layer(&mut self, context: &FrameContext, source: &Source, layer_ref: LayerRef, class: FlatTileClass, band_offset: f32, spans: &[(u32, u32)], alpha_scale: f32) {
        let Some(gpu) = self.resident.get(&key(source.tile)).and_then(|resident| resident.gpu.as_ref()) else {
            return;
        };
        let layer = match layer_ref {
            LayerRef::Ground => &gpu.ground,
            LayerRef::Road(index) => &gpu.roads[index],
            LayerRef::Bridge => &gpu.bridge_overlay,
        };
        if spans.is_empty() || layer.styles.is_none() {
            return;
        }
        // The fills of a flattened ground take one depth: no rank step between their styles.
        let rank_step = if class == FlatTileClass::OpaqueFills && layer.is_flattened { 0.0 } else { depth_rank::LAYER_DEPTH_STEP };
        let (first_index, base_vertex) = (layer.first_index(), layer.base_vertex());
        let instance = self.record(context, source.tile, source.wrap, band_offset, rank_step, alpha_scale);
        for &(start, count) in spans {
            self.draws.push(Draw { class, tile: key(source.tile), layer: layer_ref, first_index: first_index + start, count, base_vertex, instance, stencil: source.stencil });
        }
    }

    fn layer(&self, source: &Source, layer_ref: LayerRef) -> Option<&GpuGeometryLayer> {
        let gpu = self.resident.get(&key(source.tile))?.gpu.as_ref()?;
        Some(match layer_ref {
            LayerRef::Ground => &gpu.ground,
            LayerRef::Road(index) => &gpu.roads[index],
            LayerRef::Bridge => &gpu.bridge_overlay,
        })
    }

    /// The frame's draws over its placements, in the web's order.
    fn record_draws(&mut self, context: &FrameContext, placements: &[Placement]) {
        self.records.clear();
        self.placement_draws.clear();
        self.draws.clear();
        let zoom = context.planning_zoom as f32;

        // The prepass: coarse squares first, so a finer mark lies over a coarser one.
        let mut ordered: Vec<&Placement> = placements.iter().collect();
        ordered.sort_by_key(|placement| placement.place_in.tile.z);
        for placement in ordered {
            let instance = self.record(context, placement.place_in.tile, placement.place_in.wrap, 0.0, 0.0, 1.0);
            self.placement_draws.push((instance, stencil::reference(placement.source.z)));
        }

        // The unique sources, finest first.
        let mut sources: Vec<Source> = Vec::new();
        for placement in placements {
            match sources.iter_mut().find(|source| source.tile == placement.source && source.wrap == placement.place_in.wrap) {
                Some(source) => source.draws_lines |= placement.rules.lines,
                None => sources.push(Source { tile: placement.source, wrap: placement.place_in.wrap, stencil: stencil::reference(placement.source.z), draws_lines: placement.rules.lines }),
            }
        }
        sources.sort_by_key(|source| std::cmp::Reverse(source.stencil));

        // A flattened ground's fills overlap nowhere: every run draws in the opaque pass.
        let is_opaque_fill = move |run: &GroundStyleRun| run.flags & RUN_LINES_CLASS == 0 && (run.flags & RUN_FLATTENED != 0 || (run.flags & RUN_ALPHA_OPAQUE != 0 && style_fade_progress(run.zoom_fade, zoom) >= 1.0));
        let is_translucent_fill = move |run: &GroundStyleRun| run.flags & RUN_LINES_CLASS == 0 && !is_opaque_fill(run);
        let is_lines = |run: &GroundStyleRun| run.flags & RUN_LINES_CLASS != 0;

        for (class, filter) in [(FlatTileClass::OpaqueFills, &is_opaque_fill as &dyn Fn(&GroundStyleRun) -> bool), (FlatTileClass::Fills, &is_translucent_fill)] {
            for source in &sources {
                let spans = self.layer(source, LayerRef::Ground).map(|layer| visible_run_spans(layer, zoom, filter)).unwrap_or_default();
                self.draw_layer(context, source, LayerRef::Ground, class, 0.0, &spans, 1.0);
            }
        }
        self.roads_start = self.draws.len();

        let lined: Vec<&Source> = sources.iter().filter(|source| source.draws_lines).collect();
        for &source in &lined {
            let spans = self.layer(source, LayerRef::Ground).map(|layer| visible_run_spans(layer, zoom, is_lines)).unwrap_or_default();
            self.draw_layer(context, source, LayerRef::Ground, FlatTileClass::Lines, depth_rank::CLASS_DEPTH_BAND, &spans, 1.0);
        }

        #[derive(Clone, Copy, PartialEq)]
        enum RoadPass {
            Opaque,
            Blended,
            Baked,
        }
        let mut road_draws: Vec<(usize, LayerRef, usize, RoadPass, u32, u32)> = Vec::new();
        for (structure, role, band) in depth_rank::layers_nearest_first() {
            let layer_ref = LayerRef::Road(structure * ROAD_ROLES + role);
            for (index, &source) in lined.iter().enumerate() {
                let Some(layer) = self.layer(source, layer_ref) else {
                    continue;
                };
                if layer.index_count == 0 {
                    continue;
                }
                let pass = if is_subdivided(source.tile.z) {
                    RoadPass::Baked
                } else {
                    match road_layer_pass(&layer.road_styles, zoom) {
                        RoadLayerPass::Hidden => continue,
                        RoadLayerPass::Opaque => RoadPass::Opaque,
                        RoadLayerPass::Blended => RoadPass::Blended,
                    }
                };
                let edge_start = layer.edge_line_index_start.unwrap_or(layer.index_count).min(layer.index_count);
                road_draws.push((index, layer_ref, band, pass, edge_start, layer.index_count));
            }
        }
        for opaque in [true, false] {
            for &(index, layer_ref, band, pass, edge_start, count) in &road_draws {
                if (pass == RoadPass::Opaque) != opaque {
                    continue;
                }
                let offset = depth_rank::depth_offset(band);
                if pass == RoadPass::Baked {
                    self.draw_layer(context, lined[index], layer_ref, FlatTileClass::Lines, offset, &[(0, count)], 1.0);
                } else {
                    let class = if pass == RoadPass::Opaque { FlatTileClass::RoadOpaque } else { FlatTileClass::RoadBlended };
                    let spans: &[(u32, u32)] = if edge_start > 0 { &[(0, edge_start)] } else { &[] };
                    self.draw_layer(context, lined[index], layer_ref, class, offset, spans, 1.0);
                }
            }
        }
        for &(index, layer_ref, band, pass, edge_start, count) in &road_draws {
            if pass != RoadPass::Baked && edge_start < count {
                self.draw_layer(context, lined[index], layer_ref, FlatTileClass::RoadEdgeLines, depth_rank::depth_offset(band), &[(edge_start, count - edge_start)], depth_rank::ROAD_EDGE_LINE_ALPHA);
            }
        }
        for &source in &lined {
            let count = self.layer(source, LayerRef::Bridge).map_or(0, |layer| layer.index_count);
            if count > 0 {
                self.draw_layer(context, source, LayerRef::Bridge, FlatTileClass::Lines, depth_rank::depth_offset(depth_rank::BRIDGE_OVERLAY_BAND), &[(0, count)], 1.0);
            }
        }
    }

    fn encode_draws(&self, pass: &mut wgpu::RenderPass<'_>, draws: &[Draw]) {
        if draws.is_empty() {
            return;
        }
        pass.set_bind_group(0, &self.frame_group, &[]);
        pass.set_bind_group(1, &self.draws_group, &[]);
        pass.set_bind_group(3, &self.relief_group, &[0]);
        let mut class = None;
        let mut styles: Option<(TileKey, LayerRef)> = None;
        let mut buffer: Option<(TileKey, wgpu::IndexFormat)> = None;
        let mut reference = None;
        for draw in draws {
            let Some(gpu) = self.resident.get(&draw.tile).and_then(|resident| resident.gpu.as_ref()) else {
                continue;
            };
            let layer = match draw.layer {
                LayerRef::Ground => &gpu.ground,
                LayerRef::Road(index) => &gpu.roads[index],
                LayerRef::Bridge => &gpu.bridge_overlay,
            };
            let Some(group) = &layer.styles else { continue };
            if class != Some(draw.class) {
                class = Some(draw.class);
                pass.set_pipeline(self.pipelines.pipeline(draw.class));
            }
            if styles != Some((draw.tile, draw.layer)) {
                styles = Some((draw.tile, draw.layer));
                pass.set_bind_group(2, group, &[]);
            }
            // The tile's whole arena is bound once: a layer is reached by its first vertex and first index.
            if buffer != Some((draw.tile, layer.index_format)) {
                if buffer.map(|bound| bound.0) != Some(draw.tile) {
                    pass.set_vertex_buffer(0, gpu.buffer.slice(..));
                }
                pass.set_index_buffer(gpu.buffer.slice(..), layer.index_format);
                buffer = Some((draw.tile, layer.index_format));
            }
            if reference != Some(draw.stencil) {
                reference = Some(draw.stencil);
                pass.set_stencil_reference(draw.stencil);
            }
            pass.draw_indexed(draw.first_index..draw.first_index + draw.count, draw.base_vertex, draw.instance..draw.instance + 1);
        }
    }
}

impl RenderSubsystem for FlatTilesSubsystem {
    fn name(&self) -> &'static str {
        "flat tiles"
    }

    fn layers(&self) -> &'static [RenderLayer] {
        &[RenderLayer::PlacementStencil, RenderLayer::FlatMapSurface, RenderLayer::FlatMapRoads]
    }

    fn update(&mut self, context: &FrameContext, queue: &wgpu::Queue) {
        self.use_clock += 1;
        self.take_landed();
        let view = context.view;
        let targets: Vec<(Slot, Rules)> = view
            .content
            .targets
            .iter()
            .map(|target| {
                let tile = T { z: target.tile.z, x: target.tile.x, y: target.tile.y };
                // The far rings' raster ground is not ported: their targets draw their geometry.
                (Slot { tile, wrap: target.tile.wrap }, Rules { lines: target.lines, labels: target.labels, raster: -1 })
            })
            .collect();
        self.want(&targets);
        let resident: Vec<T> = self.resident.keys().map(|&(z, x, y)| T { z, x, y }).collect();
        let placements = planner::plan(&PlannerInput { targets: &targets, resident: &resident, backdrop_zoom: None, descendant_search_depth: i32::MAX, previous: &self.previous }, &mut NoRelief);
        for tile in placements.iter().map(|placement| placement.source).chain(targets.iter().map(|(slot, _)| slot.tile)) {
            if let Some(resident) = self.resident.get_mut(&key(tile)) {
                resident.last_used = self.use_clock;
            }
        }
        self.evict();
        self.record_draws(context, &placements);
        self.stats.placements = placements.len();
        self.stats.draws = self.draws.len() + self.placement_draws.len();
        self.stats.loading = self.loader.is_busy();
        self.previous = placements;

        // The frame's uniforms and draw records.
        let mut camera = [0u8; pipelines::CAMERA_BYTES as usize];
        for (bytes, value) in camera.as_chunks_mut::<4>().0.iter_mut().zip(context.projection_view.iter().copied().chain(view.camera.eye.map(|value| value as f32))) {
            bytes.copy_from_slice(&value.to_le_bytes());
        }
        queue.write_buffer(&self.camera_buffer, 0, &camera);
        let fade = overview_fade(context.pixels_per_point, context.planning_zoom, context.draw_width as f64, context.draw_height as f64, &view.camera.projection_view);
        queue.write_buffer(&self.overview_fade_buffer, 0, &fade.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<u8>>());
        if self.records.len() as u64 > self.draws_buffer.size() {
            self.draws_buffer = draws_buffer(&self.device, (self.records.len() as u64 / pipelines::TILE_DRAW_BYTES).next_power_of_two());
            self.draws_group = draws_group(&self.device, &self.pipelines.draw_layout, &self.draws_buffer);
        }
        if !self.records.is_empty() {
            queue.write_buffer(&self.draws_buffer, 0, &self.records);
        }
    }

    fn encode(&self, layer: RenderLayer, pass: &mut wgpu::RenderPass<'_>, _context: &FrameContext) {
        match layer {
            RenderLayer::PlacementStencil => {
                if self.placement_draws.is_empty() {
                    return;
                }
                pass.set_pipeline(&self.pipelines.placement);
                pass.set_bind_group(0, &self.frame_group, &[]);
                pass.set_bind_group(1, &self.draws_group, &[]);
                for &(instance, reference) in &self.placement_draws {
                    pass.set_stencil_reference(reference);
                    pass.draw(0..6, instance..instance + 1);
                }
            }
            RenderLayer::FlatMapSurface => self.encode_draws(pass, &self.draws[..self.roads_start]),
            RenderLayer::FlatMapRoads => self.encode_draws(pass, &self.draws[self.roads_start..]),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_road_bands_run_nearest_first_with_the_bridges_overlay_apart() {
        let layers = depth_rank::layers_nearest_first();
        assert_eq!(layers.len(), ROAD_STRUCTURES * ROAD_ROLES);
        // The overlay roles sit past the bridge overlay's band, the bridges' fill under them.
        assert_eq!(layers[0], (3, 4, depth_rank::BRIDGE_OVERLAY_BAND + 4));
        assert!(layers.windows(2).all(|pair| pair[0].2 > pair[1].2));
        assert_eq!(depth_rank::band(0, 0), 0);
        assert_eq!(depth_rank::band(3, 3), 15);
    }

    #[test]
    fn faded_runs_drop_and_contiguous_runs_merge() {
        let run = |index_start, index_count, zoom_fade, flags| GroundStyleRun { index_start, index_count, zoom_fade, flags };
        let layer = GpuGeometryLayer {
            vertex_offset: 0,
            index_offset: 0,
            index_count: 30,
            index_format: wgpu::IndexFormat::Uint16,
            styles: None,
            runs: vec![run(0, 6, [0.0, 0.0], RUN_ALPHA_OPAQUE), run(6, 6, [0.0, 0.0], RUN_ALPHA_OPAQUE), run(12, 6, [16.0, 17.0], RUN_ALPHA_OPAQUE), run(18, 12, [0.0, 0.0], RUN_ALPHA_OPAQUE)],
            is_flattened: false,
            road_styles: Vec::new(),
            edge_line_index_start: None,
        };
        assert_eq!(visible_run_spans(&layer, 14.0, |_| true), vec![(0, 12), (18, 12)]);
    }

    #[test]
    fn a_camera_looking_straight_down_finds_the_ground_at_its_height() {
        // A perspective look down from z 10 over the plane, column-major:
        // w the view depth (10 - z), depth 0 at z 9 and 1 at z -10.
        let mut camera = [0.0; 16];
        camera[0] = 1.0;
        camera[5] = 1.0;
        camera[10] = -20.0 / 19.0;
        camera[14] = 180.0 / 19.0;
        camera[11] = -1.0;
        camera[15] = 10.0;
        let depth = screen_centre_ground_depth(&camera);
        assert!((depth - 10.0).abs() < 1e-6, "{depth}");
    }
}
