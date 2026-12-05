// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Writes the core's assets (`map_assets::ASSETS`: the overview archive of
//! the globe, the label atlases and the POI sprites with their layout) into
//! a folder, from the core this engine is pinned to: the Gradle build
//! packages the folder as the library's assets, and the view hands the
//! archive's and the images' bytes to the engine.
//!   cargo run --features assets --bin engine-assets -- <dir>

fn main() {
    let folder = std::env::args_os().nth(1).map(std::path::PathBuf::from).expect("usage: engine-assets <dir>");
    std::fs::create_dir_all(&folder).expect("the assets' folder");
    for asset in map_assets::ASSETS {
        let path = folder.join(asset.name);
        // Written only when it changed: Gradle sees the same file, with its time.
        if std::fs::read(&path).ok().as_deref() != Some(asset.bytes) {
            std::fs::write(&path, asset.bytes).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        }
    }
}
