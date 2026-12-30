// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The effects of the post-processing, in the order they run
//! (`PostProcessingSystem::standard_effects`): FXAA and the glow, which
//! stand still with the world, then the clouds and the weather, which move
//! over it.

pub mod bloom;
pub mod clouds;
pub mod fxaa;
pub mod weather;
