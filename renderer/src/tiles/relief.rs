// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The ground relief as the flat tiles draw it: the relief's runtime over
//! the store of terrain the tile workers load, its GPU side and its
//! pipelines, made only for a map with the relief on (`TileRelief`). The
//! planner places a tile with the terrain of its slot's ring once that is in
//! (`PlannerRelief`, the web's `terrain` and `terrainResident` of the
//! working set), and the placement prepass marks the ground once per point
//! on the raised grid (`ground_squares`, the web's `PlacementGroundSquare`).
//!
//! The flat ground alone rises here. The far rings' pictures, the
//! buildings, the trees, the shadows' casters, the labels, the pins and the
//! camera's follow of the terrain stay on the plane for now.

use std::sync::Arc;

use map_frame::planner::{self, Placement, Rules, Slot, T};
use map_frame::view::View;

use crate::relief::frame::ground_relief_gpu::{GroundReliefGpu, GroundReliefVulkanTextures, ReliefBinding};
use crate::relief::ground_relief_runtime::{GroundReliefFrameCoverage, GroundReliefFrameStart, GroundReliefRuntime};
use crate::relief::store::{GroundReliefURLTerrainSource, TerrainDemandRequest};
use crate::relief::{KeySet, tile_key, tile_parent_at};
use crate::settings::MapSettings;
use crate::tiles::loader::{GroundFlatteningSettings, TileLoader};
use crate::tiles::pipelines::{ReliefPipelines, TileLayouts};
use crate::vulkan::passes::FramePass;
use crate::vulkan::{Device, Frame, Sampler, VulkanError};

type Runtime = GroundReliefRuntime<GroundReliefVulkanTextures, GroundReliefURLTerrainSource>;

/// The ground relief of the flat tiles.
pub struct TileRelief {
    runtime: Runtime,
    pub gpu: GroundReliefGpu,
    pub pipelines: ReliefPipelines,
    /// The grid the flattened ground is cut to, which the raised placement marks keep to.
    flattening: GroundFlatteningSettings,
    /// The terrain the last plan wanted and found out, asked for with the frame's demand.
    missing: Vec<T>,
    missing_keys: KeySet,
    /// The frame's start seconds, for the rise's time.
    last_seconds: Option<f64>,
}

impl TileRelief {
    /// The relief of `settings`, its terrain loaded on `loader`'s workers.
    /// The tileset's deepest zoom is the source's once its header is read,
    /// the provisional one until then.
    pub fn new(device: &Arc<Device>, pass: &FramePass, layouts: &TileLayouts, sampler: &Sampler, settings: &MapSettings, loader: &TileLoader) -> Result<TileRelief, VulkanError> {
        let pipelines = ReliefPipelines::new(device, pass, layouts)?;
        let gpu = GroundReliefGpu::new(device, &layouts.relief, sampler)?;
        let deepest = loader.max_zoom().map_or(super::buildings::PROVISIONAL_DEEPEST_ZOOM, i32::from);
        let theme = &settings.style.theme;
        let source = GroundReliefURLTerrainSource::new(&settings.ground_relief.source, loader.jobs());
        let runtime = Runtime::new(&settings.ground_relief, deepest, &theme.hillshade, &theme.terrain_occlusion, source, GroundReliefVulkanTextures::new(device));
        Ok(TileRelief { runtime, gpu, pipelines, flattening: settings.ground_flattening.clone(), missing: Vec::new(), missing_keys: KeySet::default(), last_seconds: None })
    }

    /// The settings a running map changes in place (`GroundReliefRuntime::apply_settings`).
    pub fn apply_settings(&mut self, settings: &MapSettings) {
        let theme = &settings.style.theme;
        self.runtime.apply_settings(&settings.ground_relief, &theme.hillshade, &theme.terrain_occlusion);
        self.flattening = settings.ground_flattening.clone();
    }

    /// The frame's start, before its coverage (`GroundReliefRuntime::start_frame`),
    /// `seconds` the frame's clock: how far the relief falls and rises about
    /// the plane this frame (`ViewInput::relief_heights`), `None` off it.
    pub fn start_frame(&mut self, mut start: GroundReliefFrameStart, seconds: f64) -> Option<(f64, f64)> {
        start.delta_time = self.last_seconds.map(|last| (seconds - last).max(0.0));
        self.last_seconds = Some(seconds);
        self.runtime.start_frame(&start);
        self.runtime.coverage_heights(start.is_flat)
    }

    /// The frame once its coverage is resolved (`GroundReliefRuntime::settle_frame`).
    pub fn settle_frame(&mut self, view: &View<'_>, is_flat: bool, planning_zoom: f64) {
        self.runtime.settle_frame(&GroundReliefFrameCoverage {
            is_flat,
            tile_zoom: view.target_zoom,
            flat_ring_bands: &view.content.bands,
            center_world_mercator: view.presentation.camera_state.center_world_mercator,
            planning_zoom,
        });
        self.gpu.begin();
    }

    /// Whether the frame is on the terrain: off it every tile lies on the plane.
    pub fn is_active(&self) -> bool {
        self.runtime.state.is_active()
    }

    /// Whether the relief rises or collapses: frames keep coming until it stands or lies flat.
    pub fn is_transitioning(&self) -> bool {
        self.runtime.state.is_transitioning()
    }

    /// Whether terrain is on its way: the host draws again when it lands.
    pub fn is_loading(&self) -> bool {
        self.runtime.store().is_busy()
    }

    /// What the planner asks of the terrain: the plan's terrain found out is kept for the frame's demand.
    pub fn planner(&mut self, on_terrain: bool) -> PlannerRelief<'_> {
        self.missing.clear();
        self.missing_keys.clear();
        PlannerRelief { relief: self, on_terrain }
    }

    /// The frame's terrain demand, once a frame (the web's `GroundReliefTerrainDemand.request`).
    pub fn request(&mut self, on_flat_map: bool, view: &View<'_>, targets: &[(Slot, Rules)], shown: &[Placement], now: f64) {
        let request = TerrainDemandRequest { on_flat_map, tile_zoom: view.target_zoom, targets, shown, missing: &self.missing, center_world_mercator: view.presentation.camera_state.center_world_mercator };
        self.runtime.store_mut().request(&request, now);
    }

    /// A draw's relief over `tile`: the terrain `displacement` its grid
    /// rises by, its slopes shaded by `terrain` (the displacement's when not
    /// in), over `square`, the tile itself or a square inside it. `None`
    /// for a tile whose terrain is not in: it lies on the plane.
    pub fn bind(&mut self, tile: T, displacement: T, terrain: Option<T>, square: T, render_map_size: f64) -> Option<ReliefBinding> {
        let frame = self.runtime.frame();
        let relief = frame.relief(tile, displacement)?;
        let shading = terrain.and_then(|terrain| frame.relief(tile, terrain)).unwrap_or(relief);
        let (relief, shading) = if square == tile { (relief, shading) } else { (relief.narrowed(square, tile), shading.narrowed(square, tile)) };
        Some(self.gpu.slot(&relief, &shading, square, &frame.values, render_map_size))
    }

    /// The frame's uniforms and groups, once its draws are recorded.
    pub fn finish(&mut self, frame: &Frame) -> Result<(), VulkanError> {
        self.gpu.finish(frame)
    }

    /// The cells a side of the grid a vector source of `zoom` is cut to (`groundFlatteningGrid`).
    pub fn grid_cells(&self, zoom: i32) -> u32 {
        let grid = self.flattening.grid_by_tile_zoom.get(&zoom).copied().unwrap_or(self.flattening.grid);
        grid.clamp(1, 256) as u32
    }
}

/// What the planner asks of the terrain (`planner::Relief`): on the
/// terrain a tile is placed with the terrain of its slot's ring, once that
/// is in, and the terrain it finds out is asked for with the frame's demand.
pub struct PlannerRelief<'a> {
    relief: &'a mut TileRelief,
    on_terrain: bool,
}

impl planner::Relief for PlannerRelief<'_> {
    fn terrain(&mut self, tile: T, slot_zoom: i32) -> Option<(T, T)> {
        if !self.on_terrain {
            return None;
        }
        let store = self.relief.runtime.store();
        Some((store.terrain_source(tile, slot_zoom), store.displacement_source(tile, slot_zoom)))
    }

    fn terrain_resident(&mut self, tile: T) -> bool {
        let resident = self.relief.runtime.store().is_resident(tile);
        if !resident && self.relief.missing_keys.insert(tile_key(tile)) {
            self.relief.missing.push(tile);
        }
        resident
    }
}

/// A ground source as the ground draws it: the tile, the world copy, and
/// the terrain its grid rises by, `None` on the plane (`PlacementGroundSource`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroundSource {
    pub tile: T,
    pub wrap: i32,
    pub displacement: Option<T>,
}

fn slot_key(slot: Slot) -> (u64, i32) {
    (tile_key(slot.tile), slot.wrap)
}

/// The terrain each source rises by wherever it draws, by its tile and
/// world copy: the finest of its placements' (`PlacementGroundSquare.displacements`).
pub fn displacements(placements: &[Placement]) -> std::collections::HashMap<(u64, i32), T> {
    let mut terrains: std::collections::HashMap<(u64, i32), T> = std::collections::HashMap::new();
    for placement in placements {
        let Some(terrain) = placement.displacement else { continue };
        let source = (tile_key(placement.source), placement.place_in.wrap);
        if terrains.get(&source).is_none_or(|known| terrain.z > known.z) {
            terrains.insert(source, terrain);
        }
    }
    terrains
}

/// The frame's ground, each point once (`PlacementGroundSquare.squares`):
/// every placement's square less the finer squares inside it, the rest
/// split into the largest descendants that hold none of them. Placements
/// sharing a square take it once, from the last one, as the last mark of a
/// square is the one the stencil keeps.
pub fn ground_squares(placements: &[Placement]) -> Vec<(GroundSource, Slot)> {
    let displacements = displacements(placements);
    // The last placement of a square owns it, in the order the squares first came.
    let mut order: Vec<(u64, i32)> = Vec::new();
    let mut owners: std::collections::HashMap<(u64, i32), &Placement> = std::collections::HashMap::new();
    for placement in placements {
        if owners.insert(slot_key(placement.place_in), placement).is_none() {
            order.push(slot_key(placement.place_in));
        }
    }
    let Some(shallowest) = owners.values().map(|placement| placement.place_in.tile.z).min() else { return Vec::new() };
    // Every square with a finer square inside it.
    let mut holds_finer: std::collections::HashSet<(u64, i32)> = std::collections::HashSet::new();
    for placement in owners.values() {
        let square = placement.place_in;
        for zoom in (shallowest..square.tile.z).rev() {
            let Some(ancestor) = tile_parent_at(square.tile, zoom) else { break };
            if !holds_finer.insert((tile_key(ancestor), square.wrap)) {
                break;
            }
        }
    }
    let mut squares = Vec::new();
    for key in order {
        let placement = owners[&key];
        let wrap = placement.place_in.wrap;
        let source = GroundSource { tile: placement.source, wrap, displacement: displacements.get(&(tile_key(placement.source), wrap)).copied().or(placement.displacement) };
        let mut pending = vec![placement.place_in];
        while let Some(next) = pending.pop() {
            if !holds_finer.contains(&slot_key(next)) {
                squares.push((source, next));
                continue;
            }
            let z = next.tile.z + 1;
            for dy in 0..=1 {
                for dx in 0..=1 {
                    let part = Slot { tile: T { z, x: next.tile.x * 2 + dx, y: next.tile.y * 2 + dy }, wrap };
                    // A finer placement's own square is its to take.
                    if !owners.contains_key(&slot_key(part)) {
                        pending.push(part);
                    }
                }
            }
        }
    }
    squares
}

/// The cells a side a square takes of its source's grid of `source_cells`,
/// on the same lines: the source's cells over the part of it the square
/// is, one at the least (`PlacementGroundSquare.cells`).
pub fn square_cells(source_cells: u32, source_zoom: i32, square_zoom: i32) -> u32 {
    (source_cells >> (square_zoom - source_zoom).clamp(0, 31)).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn placement(source: T, place_in: T, displacement: Option<T>) -> Placement {
        let slot = Slot { tile: place_in, wrap: 0 };
        Placement { source, place_in: slot, slot, rules: Rules { lines: true, labels: true, raster: -1 }, terrain: displacement, displacement }
    }

    #[test]
    fn a_coarse_square_gives_up_the_ground_of_the_finer_ones_inside_it() {
        let parent = T { z: 10, x: 4, y: 4 };
        let child = T { z: 11, x: 8, y: 8 };
        let terrain = T { z: 10, x: 4, y: 4 };
        let squares = ground_squares(&[placement(parent, parent, None), placement(child, child, Some(terrain))]);
        let mut tiles: Vec<T> = squares.iter().map(|(_, square)| square.tile).collect();
        tiles.sort_by_key(|tile| (tile.z, tile.x, tile.y));
        assert_eq!(tiles, [(8, 8), (8, 9), (9, 8), (9, 9)].map(|(x, y)| T { z: 11, x, y }), "the parent's three other quarters, and the child");
        let child_square = squares.iter().find(|(_, square)| square.tile == child).expect("the child's own");
        assert_eq!(child_square.0.displacement, Some(terrain));
        assert!(squares.iter().filter(|(_, square)| square.tile != child).all(|(source, _)| source.tile == parent && source.displacement.is_none()));
    }

    #[test]
    fn a_source_rises_by_the_finest_terrain_of_its_placements() {
        let source = T { z: 12, x: 0, y: 0 };
        let coarse = T { z: 10, x: 0, y: 0 };
        let fine = T { z: 11, x: 0, y: 0 };
        let found = displacements(&[placement(source, source, Some(coarse)), placement(source, T { z: 13, x: 0, y: 0 }, Some(fine))]);
        assert_eq!(found.get(&(tile_key(source), 0)), Some(&fine));
    }

    #[test]
    fn a_square_takes_its_share_of_the_sources_cells() {
        assert_eq!(square_cells(64, 12, 12), 64);
        assert_eq!(square_cells(64, 12, 14), 16);
        assert_eq!(square_cells(4, 12, 15), 1);
        assert_eq!(square_cells(64, 13, 12), 64);
    }
}
