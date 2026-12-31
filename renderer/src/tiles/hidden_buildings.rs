// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The map's buildings a model stands in for, left out of the frame: the
//! Swift engine's `HiddenBuildingIndexBuffers` over the core's
//! `map_frame::buildings::hidden`.
//!
//! A building names the model that stands in for it (the `model` tag of its
//! feature), and while a model of that id is drawn its buildings are not, at
//! every zoom alike. A tile's buildings are one run of indices in its arena,
//! and where each model's lie in it the tile says (`BuildingTile::model_ranges`).
//! The arena cannot change: the building comes back when its model goes, and
//! the frames in flight still read it. So a tile with hidden buildings gets a
//! working buffer of its own, a copy of its indices without their ranges,
//! and draws that. The vertices are shared, only indices are copied, and only
//! for the tiles that hold a hidden building. The renderer copies on the
//! GPU: a CPU read of the mapped arena can stall a phone for a whole frame.
//!
//! A working buffer is built in the frame the hidden buildings change and
//! kept for as long as its tile lives. The models that came or went reach
//! only the tiles that name them: a city's hundreds of drawn models change
//! with every tile that lands, and a tile with none of theirs is not looked
//! at again. With nothing hidden (the models are
//! gone, or not shown yet) the tile draws its own indices, and the working
//! buffer waits: the same buildings hidden again cost nothing. The world
//! pass and the shadow casters have buffers of their own: a building a model
//! stands in for casts the model's shadow, and only the ones of a model the
//! app has hidden cast none.

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex, Weak};

use ash::vk;
use map_frame::buildings::hidden::{copy_indices, index_runs, working_layout};
use tile_parse::buildings::packing::IndexRun;

use super::building_tiles::BuildingTile;
use crate::vulkan::buffer::IndexCopy;
use crate::vulkan::{Buffer, Device, Frame};

/// What a tile's buildings draw from this frame.
#[derive(Clone)]
pub enum HiddenIndices {
    /// The tile's own indices, whole: it holds no hidden building.
    Whole,
    /// The working buffer, from its start, and where each cell starts in
    /// it, the count last (empty for a tile kept whole). `id` is one for
    /// each buffer made.
    Working { id: u64, buffer: Buffer, index_count: u32, cell_starts: Vec<u32> },
    /// Nothing: every building of the tile is hidden, or the working buffer could not be made.
    Nothing,
}

impl HiddenIndices {
    /// What tells the indices apart for the shadows' maps: the same tile and the same name, the same buildings.
    pub fn name(&self) -> u64 {
        match self {
            HiddenIndices::Whole => 0,
            HiddenIndices::Nothing => 1,
            HiddenIndices::Working { id, .. } => 2 + id,
        }
    }
}

struct Entry {
    tile: Weak<BuildingTile>,
    /// Whether a model the tile names came or went since the entry was checked.
    is_stale: bool,
    /// The runs the working buffer holds, `None` for a tile that draws whole.
    runs: Option<Vec<IndexRun>>,
    indices: HiddenIndices,
}

/// The working buffers of the tiles, by the tile's id: the same tile loaded again is another entry.
#[derive(Default)]
pub struct HiddenBuildingIndexBuffers {
    /// The models drawn when one last was.
    models: Arc<BTreeSet<String>>,
    is_hiding: bool,
    made: u64,
    entries: HashMap<u64, Entry>,
    /// The tiles among the entries that name each model.
    tiles_by_model: HashMap<String, Vec<u64>>,
    /// Only a renderer can record a transfer. A standalone caller of
    /// `indices` still gets a filled buffer immediately.
    pending: Option<Mutex<HashMap<u64, IndexCopy>>>,
}

impl HiddenBuildingIndexBuffers {
    pub(super) fn for_frames() -> Self {
        Self { pending: Some(Mutex::default()), ..Self::default() }
    }

    /// A frame may miss its surface after update. Keep the copies until
    /// a frame is actually drawn, replacing a superseded copy by tile id.
    pub(super) fn prepare(&self, device: &Device, frame: &Frame) {
        if let Some(pending) = &self.pending {
            let mut copies = pending.lock().expect("the index copies");
            frame.copy_indices(device, copies.drain().map(|(_, copy)| copy));
        }
    }

    /// Takes the models the frame draws, whose buildings it leaves out, and
    /// lets go of the buffers of the tiles that are gone. With no models the
    /// last ones are kept, and the working buffers with them, for their return.
    pub fn update(&mut self, models: &Arc<BTreeSet<String>>) {
        let held = self.entries.len();
        self.entries.retain(|_, entry| entry.tile.strong_count() > 0);
        if self.entries.len() != held {
            let entries = &self.entries;
            self.tiles_by_model.retain(|_, tiles| {
                tiles.retain(|tile| entries.contains_key(tile));
                !tiles.is_empty()
            });
        }
        if let Some(pending) = &mut self.pending {
            pending.get_mut().expect("the index copies").retain(|id, _| self.entries.contains_key(id));
        }
        self.is_hiding = !models.is_empty();
        if self.is_hiding && !Arc::ptr_eq(models, &self.models) && **models != *self.models {
            for tile in self.models.symmetric_difference(models).filter_map(|model| self.tiles_by_model.get(model)).flatten() {
                if let Some(entry) = self.entries.get_mut(tile) {
                    entry.is_stale = true;
                }
            }
            self.models = models.clone();
        }
    }

    /// What a tile's buildings draw from, the ones of the last `update`'s models left out.
    pub fn indices(&mut self, device: &Arc<Device>, tile: &Arc<BuildingTile>) -> HiddenIndices {
        if !self.is_hiding || tile.model_ranges.is_empty() {
            return HiddenIndices::Whole;
        }
        if let Some(entry) = self.entries.get(&tile.id).filter(|entry| !entry.is_stale) {
            return entry.indices.clone();
        }
        let runs = index_runs(&tile.model_ranges, tile.index_count, &self.models);
        if let Some(entry) = self.entries.get_mut(&tile.id).filter(|entry| entry.runs == runs) {
            // Another set of models that takes the same buildings out of this tile: its working buffer stands.
            entry.is_stale = false;
            return entry.indices.clone();
        }
        let indices = self.make_indices(device, tile, runs.as_deref());
        if self.entries.insert(tile.id, Entry { tile: Arc::downgrade(tile), is_stale: false, runs, indices: indices.clone() }).is_none() {
            for model in tile.model_ranges.keys() {
                match self.tiles_by_model.get_mut(model) {
                    Some(tiles) => tiles.push(tile.id),
                    None => drop(self.tiles_by_model.insert(model.clone(), vec![tile.id])),
                }
            }
        }
        indices
    }

    fn make_indices(&mut self, device: &Arc<Device>, tile: &BuildingTile, runs: Option<&[IndexRun]>) -> HiddenIndices {
        let mut pending = self.pending.as_mut().map(|pending| pending.get_mut().expect("the index copies"));
        if let Some(copies) = &mut pending {
            copies.remove(&tile.id);
        }
        let Some(runs) = runs else { return HiddenIndices::Whole };
        let layout = working_layout(runs, &tile.cell_index_starts);
        if layout.index_count == 0 {
            return HiddenIndices::Nothing;
        }
        let width = if tile.index_type == vk::IndexType::UINT16 { 2 } else { 4 };
        let name = format!("buildings {}/{}/{} without the models'", tile.tile.z, tile.tile.x, tile.tile.y);
        let base = u64::from(tile.first_index) * width;
        let buffer = if let Some(copies) = pending {
            let offset = |index| base + u64::from(index) * width;
            let ranges = layout.segments.iter().flatten().map(|&(start, end)| offset(start)..offset(end));
            IndexCopy::new(&name, &tile.buffer, ranges).map(|copy| {
                let buffer = copy.destination.clone();
                copies.insert(tile.id, copy);
                buffer
            })
        } else {
            let source = tile.buffer.bytes(base, u64::from(tile.index_count) * width);
            let bytes = copy_indices(&layout, width as usize, &source);
            Buffer::with_contents(device, &name, vk::BufferUsageFlags::INDEX_BUFFER, &bytes)
        };
        // Without the buffer the tile's buildings are not drawn: there is no second way to draw them.
        match buffer {
            Ok(buffer) => {
                self.made += 1;
                HiddenIndices::Working { id: self.made, buffer, index_count: layout.index_count, cell_starts: layout.cell_starts }
            }
            Err(error) => {
                log::error!("{name}: {error}");
                HiddenIndices::Nothing
            }
        }
    }
}
