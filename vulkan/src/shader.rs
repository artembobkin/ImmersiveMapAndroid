// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The core's WGSL made SPIR-V, which Vulkan reads.

use naga::back::pipeline_constants::process_overrides;
use naga::back::spv;
use naga::valid::{Capabilities, ValidationFlags, Validator};

use crate::device::VulkanError;

/// The module of `wgsl` as SPIR-V 1.3, Vulkan 1.1's, its override constants
/// set to `constants` by name, and to their defaults where it says nothing.
pub fn spirv(name: &str, wgsl: &str, constants: &[(&str, f64)]) -> Result<Vec<u32>, VulkanError> {
    let module = naga::front::wgsl::parse_str(wgsl).map_err(|error| VulkanError(error.emit_to_string_with_path(wgsl, name)))?;
    let info = Validator::new(ValidationFlags::all(), Capabilities::all()).validate(&module).map_err(|error| VulkanError(error.emit_to_string_with_path(wgsl, name)))?;
    let constants = constants.iter().map(|&(name, value)| (name.to_owned(), value)).collect();
    let (module, info) = process_overrides(&module, &info, None, &constants).map_err(|error| VulkanError(format!("{name}: {error}")))?;
    let mut options = spv::Options { lang_version: (1, 3), ..Default::default() };
    // The viewport turns the picture upright (`target`), as Vulkan 1.1 can, and not the shader.
    options.flags.remove(spv::WriterFlags::ADJUST_COORDINATE_SPACE);
    spv::write_vec(&module, &info, &options, None).map_err(|error| VulkanError(format!("{name}: {error}")))
}

#[cfg(test)]
mod tests {
    /// Every module of the core that needs no feature of its own becomes SPIR-V.
    #[test]
    fn the_core_shaders_translate() {
        let mut refused = Vec::new();
        for shader in map_shaders::modules() {
            let code = map_shaders::module(shader.path).expect("a module and what it requires");
            let code = map_shaders::clip_distance_variant(&code, false);
            if let Err(error) = super::spirv(shader.path, &code, &[]) {
                refused.push(format!("{}: {error}", shader.path));
            }
        }
        assert!(refused.is_empty(), "{}", refused.join("\n"));
    }
}
