// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The web's shaders the engine draws with (`shaders/web`) are copies: this
//! fails when one no longer matches ImmersiveMap Web's, so a change on the
//! web is copied over, not missed. With no checkout of the web it is skipped.

use std::path::{Path, PathBuf};

/// ImmersiveMap Web's `packages/immersive-map/src`: WEB_SHADERS, else a checkout next to this repository.
fn web_root() -> Option<PathBuf> {
    let root = std::env::var_os("WEB_SHADERS").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../ImmersiveMapWeb/packages/immersive-map/src"));
    root.is_dir().then_some(root)
}

fn copies(dir: &Path, files: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("the copies' folder").flatten() {
        let path = entry.path();
        if path.is_dir() {
            copies(&path, files);
        } else if path.extension().is_some_and(|extension| extension == "wgsl") {
            files.push(path);
        }
    }
}

#[test]
fn the_copied_web_shaders_match_the_webs() {
    let Some(web) = web_root() else {
        eprintln!("no ImmersiveMap Web checkout (WEB_SHADERS), the copies are not compared");
        return;
    };
    let ours = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("shaders/web");
    if !ours.is_dir() {
        // On a device: the copies are compiled in, their sources are not there.
        eprintln!("no source tree here, the copies are compared on the host");
        return;
    }
    let mut files = Vec::new();
    copies(&ours, &mut files);
    assert!(!files.is_empty());
    let differing: Vec<String> = files
        .iter()
        .filter_map(|file| {
            let relative = file.strip_prefix(&ours).expect("under the copies");
            let theirs = std::fs::read_to_string(web.join(relative)).ok();
            (theirs.as_deref() != std::fs::read_to_string(file).ok().as_deref()).then(|| relative.display().to_string())
        })
        .collect();
    assert!(differing.is_empty(), "copy these from the web again: {differing:?}");
}
