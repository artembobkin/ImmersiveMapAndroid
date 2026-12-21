// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! What may have changed in a shadow map under the same light projection.
//! Clear both the old and the new footprints, then replay current casters
//! overlapping either. The pass only takes the nearest depth. Drawing an
//! unchanged caster again between cleared regions leaves those depths intact.

use ash::vk;

use crate::scene_models::math::Bounds;
use crate::tiles::hidden_buildings::HiddenBounds;

/// The geometry and the exact transform read by the shader. A snapshot
/// does not keep a buffer, or its tile, alive.
#[derive(PartialEq)]
pub struct ShadowTile {
    geometry: Geometry,
    matrix: [f32; 16],
    bounds: Bounds,
    hidden: Option<HiddenBounds>,
}

#[derive(PartialEq)]
enum Geometry {
    Buildings { tile: u64, indices: u64, quarters: u8 },
    Models(u64),
}

impl ShadowTile {
    fn new(geometry: Geometry, record: &[u8], bounds: Bounds) -> Self {
        let matrix = std::array::from_fn(|i| f32::from_le_bytes(record[4 * i..4 * i + 4].try_into().unwrap()));
        Self { geometry, matrix, bounds, hidden: None }
    }

    pub(crate) fn buildings(tile: u64, indices: u64, quarters: u8, record: &[u8], bounds: Bounds, hidden: Option<HiddenBounds>) -> Self {
        Self { hidden, ..Self::new(Geometry::Buildings { tile, indices, quarters }, record, bounds) }
    }

    pub(crate) fn models(tile: u64, record: &[u8]) -> Self {
        // The draw includes the unpacking of the normalized vertex positions.
        Self::new(Geometry::Models(tile), record, Bounds { minimum: [0.0; 3], maximum: [1.0; 3] })
    }

    /// What this draw has that the other version of the map lacks.
    /// If just the index selection changed, only buildings excluded by
    /// the other selection can differ. Without both lists take the tile.
    fn difference(&self, other: &[Self], side: u32, into: &mut Vec<Footprint>) -> Option<()> {
        if other.contains(self) {
            return Some(());
        }
        if let Geometry::Buildings { tile, quarters, .. } = self.geometry
            && let Some(hidden) = &self.hidden
            && let Some(peer) = other.iter().find(|draw| {
                draw.matrix == self.matrix && matches!(draw.geometry, Geometry::Buildings { tile: id, quarters: mask, .. } if id == tile && mask == quarters)
            })
            && let Some(excluded) = &peer.hidden
        {
            for &(id, bounds) in excluded.iter() {
                if hidden.binary_search_by_key(&id, |entry| entry.0).is_err() {
                    into.push(self.footprint(bounds, side)?);
                }
            }
        } else {
            into.push(self.footprint(self.bounds, side)?);
        }
        Some(())
    }

    /// Project all eight corners into texels. The light is orthographic
    /// and Vulkan's viewport has negative height.
    fn footprint(&self, bounds: Bounds, side: u32) -> Option<Footprint> {
        let m = self.matrix.map(f64::from);
        if [m[3], m[7], m[11], m[15]] != [0.0, 0.0, 0.0, 1.0] || !m.iter().all(|x| x.is_finite()) {
            return None;
        }
        let Bounds { minimum, maximum } = bounds;
        if (0..3).any(|i| minimum[i] > maximum[i]) {
            return None;
        }
        let half = f64::from(side) * 0.5;
        let points = std::array::from_fn(|corner| {
            let [x, y, z] = [0, 1, 2].map(|i| f64::from(if corner & (1 << i) == 0 { minimum[i] } else { maximum[i] }));
            let axis = |i: usize| m[i] * x + m[4 + i] * y + m[8 + i] * z + m[12 + i];
            [(1.0 + axis(0)) * half, (1.0 - axis(1)) * half]
        });
        points.iter().flatten().all(|x| x.is_finite()).then_some(Footprint(points))
    }
}

#[derive(Default)]
pub(super) struct Previous(Option<(u64, Vec<ShadowTile>)>);

pub(super) struct Update {
    pub area: vk::Rect2D,
    pub regions: Vec<vk::ClearRect>,
}

impl Previous {
    /// None requests a full clear, including the first known pass after
    /// a caster that cannot describe its bounds.
    pub fn replace(&mut self, fit: u64, side: u32, tiles: Option<Vec<ShadowTile>>) -> Option<Update> {
        let previous = self.0.take();
        let tiles = tiles?;
        self.0 = Some((fit, tiles));
        let (last_fit, old) = previous?;
        let (_, current) = self.0.as_ref()?;
        // Keep the comparison bounded even on a view spanning many tiles.
        if last_fit != fit || old.len().max(current.len()) > 256 {
            return None;
        }
        let models = current.iter().any(|tile| matches!(tile.geometry, Geometry::Models(_)));
        let mut clear = Vec::new();
        let mut added = Vec::new();
        for tile in &old {
            tile.difference(current, side, &mut clear)?;
        }
        // Every building is replayed inside the scissor. A new building
        // can add depth without clearing the models under it. Models are
        // culled to the clear regions, so new models must be included.
        for tile in current {
            let draw_only = models && matches!(tile.geometry, Geometry::Buildings { .. });
            tile.difference(&old, side, if draw_only { &mut added } else { &mut clear })?;
        }
        Update::cover(&clear, &added, side, models)
    }
}

// A texel for rasterization and one for the shader's single precision.
const MARGIN: f64 = 2.0;
const STRIPS: u32 = 16;

struct Footprint([[f64; 2]; 8]);

/// A half-open interval of texels, clipped to the map.
#[derive(Clone, Copy)]
struct Span {
    start: u32,
    end: u32,
}

impl Span {
    fn empty(side: u32) -> Self {
        Self { start: side, end: 0 }
    }

    fn include(&mut self, value: f64, side: u32) {
        self.start = self.start.min((value - MARGIN).floor() as u32);
        self.end = self.end.max(((value + MARGIN).ceil() as u32).min(side));
    }
}

impl Footprint {
    /// Extremes of a box within a strip occur at a corner or where one
    /// of its twelve edges crosses a side. Expand along both axes.
    fn extend(&self, axis: usize, strip: Span, across: &mut Span, side: u32) {
        let other = 1 - axis;
        let start = f64::from(strip.start) - MARGIN;
        let end = f64::from(strip.end) + MARGIN;
        for (i, p) in self.0.iter().enumerate() {
            if (start..=end).contains(&p[axis]) {
                across.include(p[other], side);
            }
            // Corners differing in exactly one bit are neighbours.
            for bit in [1, 2, 4] {
                let q = self.0[i | bit];
                if i & bit != 0 || p[axis] == q[axis] {
                    continue;
                }
                for boundary in [start, end] {
                    let t = (boundary - p[axis]) / (q[axis] - p[axis]);
                    if (0.0..=1.0).contains(&t) {
                        across.include(p[other] + t * (q[other] - p[other]), side);
                    }
                }
            }
        }
    }
}

fn rectangle([x, y]: [Span; 2]) -> vk::ClearRect {
    let offset = vk::Offset2D { x: x.start as i32, y: y.start as i32 };
    let extent = vk::Extent2D { width: x.end - x.start, height: y.end - y.start };
    vk::ClearRect::default().rect(vk::Rect2D { offset, extent }).layer_count(1)
}

fn texels(rect: &vk::ClearRect) -> u64 {
    u64::from(rect.rect.extent.width) * u64::from(rect.rect.extent.height)
}

impl Update {
    fn cover(changes: &[Footprint], added: &[Footprint], side: u32, models: bool) -> Option<Self> {
        let mut whole = [Span::empty(side); 2];
        for tile in changes.iter().chain(added) {
            for point in tile.0 {
                for axis in 0..2 {
                    whole[axis].include(point[axis], side);
                }
            }
        }
        if whole.iter().any(|span| span.start >= span.end) {
            return None;
        }
        let bounds = rectangle(whole);
        let mut regions = vec![bounds];
        // A rotated model tile can occupy a small fraction of its bounding
        // rectangle. Use the cheaper of horizontal and vertical strips for
        // local changes, where it saves drawing other detailed models.
        if models && (1..=24).contains(&changes.len()) {
            for axis in 0..2 {
                let span = whole[axis];
                let edge = |i| span.start + (span.end - span.start) * i / STRIPS;
                let mut strips = Vec::with_capacity(STRIPS as usize);
                for i in 0..STRIPS {
                    let mut part = [Span::empty(side); 2];
                    part[axis] = Span { start: edge(i), end: edge(i + 1) };
                    if part[axis].start == part[axis].end {
                        continue;
                    }
                    for tile in changes {
                        tile.extend(axis, part[axis], &mut part[1 - axis], side);
                    }
                    if part[1 - axis].start < part[1 - axis].end {
                        strips.push(rectangle(part));
                    }
                }
                if strips.len() > 1 && strips.iter().map(texels).sum::<u64>() < regions.iter().map(texels).sum() {
                    regions = strips;
                }
            }
        }
        // With one rectangle the render area itself is the clear.
        Some(Self { area: bounds.rect, regions })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(id: u64, x: f32, y: f32) -> ShadowTile {
        let mut matrix = map_geo::matrix::IDENTITY.map(|x| x as f32);
        matrix[0] = 0.125;
        matrix[5] = 0.125;
        matrix[12] = x;
        matrix[13] = y;
        ShadowTile::models(id, &matrix.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>())
    }

    fn covers(update: &Update, x: i32, y: i32) -> bool {
        update.regions.iter().any(|r| {
            let at = r.rect.offset;
            (at.x..at.x + r.rect.extent.width as i32).contains(&x) && (at.y..at.y + r.rect.extent.height as i32).contains(&y)
        })
    }

    #[test]
    fn changed_fit_and_unknown_geometry_require_full_passes() {
        let mut previous = Previous::default();
        let tiles = |x| Some(vec![model(1, x, 0.0)]);
        assert!(previous.replace(1, 128, tiles(0.0)).is_none());
        assert!(previous.replace(2, 128, tiles(0.1)).is_none());
        assert!(previous.replace(2, 128, None).is_none());
        assert!(previous.replace(2, 128, tiles(0.2)).is_none());
        assert!(previous.replace(2, 128, tiles(0.3)).is_some());
        let mut perspective = model(1, 0.4, 0.0);
        perspective.matrix[3] = 0.25;
        assert!(previous.replace(2, 128, Some(vec![perspective])).is_none());
        assert!(previous.replace(2, 128, tiles(0.0)).is_none());
        assert!(previous.replace(2, 128, tiles(f32::NAN)).is_none());
    }

    #[test]
    fn a_move_clears_both_footprints_and_a_removal_clears_the_last_one() {
        let mut previous = Previous::default();
        previous.replace(1, 128, Some(vec![model(1, -0.75, 0.5), model(2, -0.5, -0.5)]));
        let update = previous.replace(1, 128, Some(vec![model(2, -0.5, -0.5), model(1, 0.75, -0.5)])).unwrap();
        assert!(covers(&update, 16, 32) && covers(&update, 112, 96));
        assert!(!covers(&update, 32, 96) && !covers(&update, 64, 64));
        let removal = previous.replace(1, 128, Some(vec![model(2, -0.5, -0.5)])).unwrap();
        assert_eq!(removal.regions.len(), 1);
        assert_eq!(removal.area, removal.regions[0].rect);
        assert!(covers(&removal, 112, 96) && !covers(&removal, 16, 32));
    }

    #[test]
    fn building_quarters_and_working_buffers_change_the_shadow() {
        let mut previous = Previous::default();
        let tile = |indices, quarters| {
            let mut tile = model(5, -1.0, 0.9);
            tile.geometry = Geometry::Buildings { tile: 5, indices, quarters };
            Some(vec![tile])
        };
        previous.replace(1, 128, tile(0, 3));
        for current in [tile(0, 2), tile(7, 2)] {
            let update = previous.replace(1, 128, current).unwrap();
            assert_eq!(update.area.offset, vk::Offset2D { x: 0, y: 0 });
            assert_eq!(update.area.extent, vk::Extent2D { width: 10, height: 9 });
        }
    }

    #[test]
    fn a_model_replaces_only_the_buildings_that_name_it() {
        let mut previous = Previous::default();
        let tile = |indices, hidden: &[(usize, Bounds)]| {
            let mut tile = model(4, -0.5, 0.0);
            tile.geometry = Geometry::Buildings { tile: 4, indices, quarters: 15 };
            tile.bounds.maximum = [8.0; 3];
            tile.hidden = Some(hidden.into());
            Some(vec![tile])
        };
        let left = Bounds { minimum: [1.0; 3], maximum: [2.0; 3] };
        let right = Bounds { minimum: [6.0; 3], maximum: [7.0; 3] };
        previous.replace(1, 128, tile(3, &[(0, left)]));
        let update = previous.replace(1, 128, tile(4, &[(0, left), (1, right)])).unwrap();
        assert!(covers(&update, 84, 12) && !covers(&update, 44, 52));
        let back = previous.replace(1, 128, tile(5, &[(0, left)])).unwrap();
        assert_eq!(update.area, back.area);
    }

    #[test]
    fn new_buildings_can_add_depth_outside_the_cleared_strips() {
        let mut previous = Previous::default();
        let scene = |id, x| {
            let mut tile = model(id, x, 0.5);
            tile.geometry = Geometry::Buildings { tile: id, indices: 0, quarters: 15 };
            Some(vec![tile, model(1, 0.0, 0.0)])
        };
        previous.replace(1, 128, scene(1, -0.75));
        let update = previous.replace(1, 128, scene(2, 0.75)).unwrap();
        // The new tile must be inside the scissor even though no model
        // under it needs to be redrawn.
        assert!(covers(&update, 16, 32) && !covers(&update, 112, 32));
        assert_eq!(update.area.offset.x as u32 + update.area.extent.width, 122);
    }

    #[test]
    fn strips_cover_a_tilted_box_even_when_its_corners_are_outside() {
        let mut tile = model(1, -1.3, -1.1);
        tile.matrix[0] = 2.5;
        tile.matrix[1] = 2.2;
        tile.matrix[4] = -0.15;
        tile.matrix[5] = 0.12;
        tile.matrix[8] = 0.07;
        tile.matrix[9] = 0.21;
        let update = Update::cover(&[tile.footprint(tile.bounds, 128).unwrap()], &[], 128, true).unwrap();
        assert!(update.regions.len() > 1 && update.regions.iter().map(texels).sum::<u64>() < 128 * 64);
        for x in 0..=256 {
            for y in [0.0, 0.5, 1.0] {
                for z in [0.0, 0.5, 1.0] {
                    let x = f64::from(x) / 256.0;
                    let u = ((-0.3 + 2.5 * x - 0.15 * y + 0.07 * z) * 64.0).floor() as i32;
                    let v = ((2.1 - 2.2 * x - 0.12 * y - 0.21 * z) * 64.0).floor() as i32;
                    if (0..128).contains(&u) && (0..128).contains(&v) {
                        assert!(covers(&update, u, v), "{u} {v}");
                    }
                }
            }
        }
    }
}
