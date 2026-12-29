// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The materials the models of every tile share (the Swift
//! `ModelTileSurfaces`): brick, plaster, a roof's tiles. A face names a
//! layer of them by its number (`CompactTile::SHARED_SURFACE`), so no tile
//! carries a picture. They come with the core (`model_tile::SURFACES`, IMSF
//! version 1): a layer a material, each with its smaller levels, the colour
//! and the relief of one number packed into one layer.

use std::io::Read;
use std::sync::Arc;

use ash::vk;

use crate::vulkan::image::LevelTexels;
use crate::vulkan::{Device, Image, Sampler, VulkanError};

/// The side of a layer, texels: its levels go down to one texel.
const SIDE: u32 = 256;

/// How far along a slanted wall the sampler reads: a facade is seen at a slant more often than head on.
const ANISOTROPY: u32 = 4;

/// The texel of the layer that stands in for the materials when they cannot
/// be read: no tint in its alpha and a relief that leans nowhere, so the
/// models stay painted.
const PLAIN: [u8; 4] = [128, 128, 255, 255];

/// The sides of a layer's levels, the largest first.
fn level_sides() -> impl Iterator<Item = u32> {
    (0..=SIDE.ilog2()).map(|level| SIDE >> level)
}

/// The layers of `file` and their texels, four bytes each: a layer after
/// another, each its levels from the largest down. `None` for what is not
/// the materials' file, or does not hold what it says.
pub fn read(file: &[u8]) -> Option<(u32, Vec<u8>)> {
    let (header, packed) = file.split_at_checked(6)?;
    if &header[..4] != b"IMSF" || header[4] != 1 || header[5] == 0 {
        return None;
    }
    let layers = u32::from(header[5]);
    let size = layers as usize * level_sides().map(|side| (side * side * 4) as usize).sum::<usize>();
    let mut texels = Vec::with_capacity(size);
    // One byte past what the file says it holds tells a longer one.
    flate2::read::DeflateDecoder::new(packed).take(size as u64 + 1).read_to_end(&mut texels).ok()?;
    (texels.len() == size).then_some((layers, texels))
}

/// Where each level of each layer lies in the texels `read` gives.
fn levels(layers: u32) -> Vec<LevelTexels> {
    let mut offset = 0;
    let mut levels = Vec::new();
    for layer in 0..layers {
        for (level, side) in level_sides().enumerate() {
            levels.push(LevelTexels { level: level as u32, layer, offset, size: [side, side] });
            offset += u64::from(side * side * 4);
        }
    }
    levels
}

/// The materials on the GPU: an array of them, and how the shader reads it,
/// repeated across a wall.
pub struct ModelSurfaces {
    pub image: Image,
    pub sampler: Sampler,
}

impl ModelSurfaces {
    pub fn new(device: &Arc<Device>) -> Result<ModelSurfaces, VulkanError> {
        let name = "the models' surfaces";
        let image = match read(model_tile::SURFACES) {
            Some((layers, texels)) => Image::sampled_levels(device, name, vk::Format::R8G8B8A8_UNORM, (SIDE, SIDE), Some(layers), &texels, &levels(layers))?,
            None => {
                log::warn!("the models' surfaces cannot be read: the models draw painted.");
                Image::sampled_levels(device, name, vk::Format::R8G8B8A8_UNORM, (1, 1), Some(1), &PLAIN, &[LevelTexels { level: 0, layer: 0, offset: 0, size: [1, 1] }])?
            }
        };
        Ok(ModelSurfaces { image, sampler: Sampler::repeating_along(device, ANISOTROPY)? })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cores_surfaces_are_layers_with_their_levels() {
        let (layers, texels) = read(model_tile::SURFACES).expect("the core's surfaces");
        assert!(layers > 0);
        // 256 texels a side down to one: a third more than the first level.
        let layer_bytes = (SIDE * SIDE * 4 + (SIDE * SIDE - 1) / 3 * 4) as usize;
        assert_eq!(texels.len(), layers as usize * layer_bytes);
        // A layer's levels lie one after another, and a layer after another.
        let levels = levels(2);
        assert_eq!(levels.len(), 2 * 9);
        assert_eq!((levels[0].size, levels[8].size, levels[8].level), ([256, 256], [1, 1], 8));
        assert_eq!((levels[9].layer, levels[9].level, levels[9].offset), (1, 0, layer_bytes as u64));
        assert_eq!(levels[17].offset + 4, 2 * layer_bytes as u64);
    }

    #[test]
    fn what_is_not_the_surfaces_file_is_not_read() {
        let file = model_tile::SURFACES;
        assert_eq!(read(&file[..5]), None);
        assert_eq!(read(b"IMSG\x01\x01"), None);
        let other_version: Vec<u8> = [&file[..4], &[2], &file[5..]].concat();
        assert_eq!(read(&other_version), None);
        // A file that says it holds one more layer than it does.
        let mut longer = file.to_vec();
        longer[5] += 1;
        assert_eq!(read(&longer), None);
        if file[5] > 1 {
            let mut shorter = file.to_vec();
            shorter[5] -= 1;
            assert_eq!(read(&shorter), None);
        }
    }
}
