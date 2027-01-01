// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The tiles the app gives the map itself, in place of the ones its sources
//! have at the same addresses (the Swift engine's `LocalTiles`): an app
//! that has put a tile together before its server has.
//!
//! A tile given is read, checked and drawn as one that came from the
//! source, and is never kept on disk. The tiles belong to the engine and
//! outlive a store and a change of the settings.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use super::source::{HeldTile, TileBytes};
use super::store::Fetched;
use super::{Kind, Tile};

/// A layer's tile as the app gave it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalTile {
    /// The tile's bytes, inflated, empty for a tile with nothing in it.
    pub bytes: Arc<Vec<u8>>,
    /// What the tile is told apart by from every other given one. No server's ETag: those are in quotes.
    pub tag: String,
}

/// Whether a tile held on the GPU was the app's own: a source is not asked for it by this tag.
pub fn is_local_tag(tag: Option<&str>) -> bool {
    tag.is_some_and(|tag| tag.starts_with("local:"))
}

/// One layer's tiles, shared by the engine that sets them and the threads that load by them.
#[derive(Debug, Clone, Default)]
pub struct LocalTiles(Arc<Mutex<HashMap<Tile, LocalTile>>>);

impl LocalTiles {
    pub fn tile(&self, tile: Tile) -> Option<LocalTile> {
        self.0.lock().expect("the local tiles").get(&tile).cloned()
    }

    /// Other tiles in place of the last ones. Answers the addresses whose
    /// tile is another now. A tile given again with the same bytes is the
    /// same tile.
    pub fn set(&self, given: impl IntoIterator<Item = (Tile, Vec<u8>)>) -> Vec<Tile> {
        static LAST_TAG: AtomicU64 = AtomicU64::new(0);
        let mut tiles = self.0.lock().expect("the local tiles");
        let mut next: HashMap<Tile, LocalTile> = HashMap::new();
        for (address, bytes) in given {
            let tile = match tiles.get(&address) {
                Some(last) if *last.bytes == bytes => last.clone(),
                _ => LocalTile { bytes: Arc::new(bytes), tag: format!("local:{}", LAST_TAG.fetch_add(1, Ordering::Relaxed) + 1) },
            };
            next.insert(address, tile);
        }
        let mut changed: Vec<Tile> = next.iter().filter(|(address, tile)| tiles.get(address) != Some(tile)).map(|(address, _)| *address).collect();
        changed.extend(tiles.keys().filter(|address| !next.contains_key(address)));
        *tiles = next;
        changed
    }

    /// A tile as a thread of a store fetches it: the app's own where it
    /// gave one, else the source's. The source is not asked by the tag of a
    /// tile the app gave before.
    pub fn fetch(&self, bytes: &dyn TileBytes, tile: Tile, held: Option<&HeldTile>, kind: Kind, hint: &str) -> Fetched {
        let Some(local) = self.tile(tile) else {
            let held = held.map(|held| HeldTile { etag: held.etag.clone().filter(|etag| !is_local_tag(Some(etag))) });
            return Fetched::from(bytes, tile, held.as_ref(), kind, hint);
        };
        if held.is_some_and(|held| held.etag.as_deref() == Some(local.tag.as_str())) {
            Fetched::Unchanged
        } else if local.bytes.is_empty() {
            Fetched::Empty
        } else {
            Fetched::Tagged { bytes: local.bytes.to_vec(), etag: Some(local.tag), confirmed: true }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tile(x: i32) -> Tile {
        Tile { z: 14, x, y: 0 }
    }

    #[test]
    fn a_set_answers_the_addresses_whose_tile_is_another() {
        let tiles = LocalTiles::default();
        assert_eq!(tiles.set([(tile(1), b"a".to_vec())]), [tile(1)]);
        let first = tiles.tile(tile(1)).expect("given");
        assert!(is_local_tag(Some(&first.tag)) && !is_local_tag(Some("\"etag\"")) && !is_local_tag(None));
        // Given again with the same bytes it is the same tile.
        assert_eq!(tiles.set([(tile(1), b"a".to_vec()), (tile(2), b"b".to_vec())]), [tile(2)]);
        assert_eq!(tiles.tile(tile(1)), Some(first.clone()));
        // Another tile at an address, and an address given no more.
        let mut changed = tiles.set([(tile(1), b"a2".to_vec())]);
        changed.sort_by_key(|tile| tile.x);
        assert_eq!(changed, [tile(1), tile(2)]);
        assert_ne!(tiles.tile(tile(1)).map(|tile| tile.tag), Some(first.tag));
        assert_eq!(tiles.tile(tile(2)), None);
        assert_eq!(tiles.set([]), [tile(1)]);
    }

    #[test]
    fn a_tile_given_is_fetched_in_place_of_the_sources() {
        struct Source;
        impl TileBytes for Source {
            fn tile(&self, _: Tile) -> Result<crate::versioned_tiles::source::Outcome, crate::tiles::archive::ArchiveError> {
                Ok(crate::versioned_tiles::source::Outcome::Tile(b"source".to_vec()))
            }
        }
        let kind = crate::versioned_tiles::TEST_KIND;
        let tiles = LocalTiles::default();
        tiles.set([(tile(1), b"local".to_vec()), (tile(2), Vec::new())]);
        let tag = tiles.tile(tile(1)).expect("given").tag;
        assert!(matches!(tiles.fetch(&Source, tile(1), None, kind, ""), Fetched::Tagged { bytes, etag, confirmed: true } if bytes == b"local" && etag.as_deref() == Some(tag.as_str())));
        assert!(matches!(tiles.fetch(&Source, tile(1), Some(&HeldTile { etag: Some(tag) }), kind, ""), Fetched::Unchanged));
        assert!(matches!(tiles.fetch(&Source, tile(2), None, kind, ""), Fetched::Empty), "an empty one is a tile with nothing in it");
        assert!(matches!(tiles.fetch(&Source, tile(3), None, kind, ""), Fetched::Tagged { bytes, .. } if bytes == b"source"));
    }
}
