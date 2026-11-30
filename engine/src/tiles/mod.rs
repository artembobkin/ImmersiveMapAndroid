// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The map's vector tiles on the plane: loaded (`loader`, over `archive`
//! and `cache`), uploaded (`gpu`), placed in the frame's coverage with
//! stand-ins while they load (the core's `map_frame::planner`), and drawn
//! with the web's shaders and in the web's order (`pipelines`, `subsystem`).

pub mod archive;
pub mod cache;
pub mod gpu;
pub mod loader;
pub mod pipelines;
pub mod subsystem;
