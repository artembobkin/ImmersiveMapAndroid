// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The Android renderer on Vulkan itself, with no layer between.
//!
//! A phone's CPU and GPU share one memory, so what the CPU writes for the
//! GPU is written once, in the buffer the GPU reads (`buffer`). The depth
//! and the stencil of a pass live in the GPU's tile memory alone (`target`).
//! The shaders are the core's WGSL, the same text the web draws with
//! (`shader`).

pub mod buffer;
pub mod device;
pub mod pipeline;
pub mod shader;
pub mod target;
