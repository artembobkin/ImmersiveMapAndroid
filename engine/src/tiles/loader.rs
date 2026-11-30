// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The tile loader: threads that take the tiles the frame wants, finest
//! need first, read each from the disk cache or the archive, and parse it
//! with the core (`tile_parse`) into the arena the GPU takes. The web's
//! `tile-loader.ts` with its workers; here the workers are threads that
//! call the core directly. The render thread hands over what it wants with
//! `want` and takes what landed with `landed`; it never waits on a worker.

use std::collections::{HashSet, VecDeque};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use map_frame::planner::T;
use map_style::adaptation::{GlyphCoverage, TileLabelDecisions};
use map_style::style::default::ProtomapsBasemapMapStyle;
use map_style::style::{AnyMapStyle, MapStyleRuntime};
use map_style::support::{LabelFallbackPolicy, LabelLanguage};
use tile_parse::options::TileParseOptions;
use tile_parse::parser::TileMvtParser;
use tile_parse::unification::TileArenaMeta;

use super::archive::{Archive, ArchiveError};
use super::cache::DiskCache;

/// A tile as `HashSet`s key it.
pub type TileKey = (i32, i32, i32);

pub fn key(tile: T) -> TileKey {
    (tile.z, tile.x, tile.y)
}

/// A parsed tile, ready to upload.
pub struct Prepared {
    pub arena: Vec<u8>,
    pub meta: TileArenaMeta,
}

pub enum Outcome {
    Ready(Box<Prepared>),
    /// The archive has no such tile.
    Missing,
    Failed(ArchiveError),
}

pub struct Landed {
    pub tile: T,
    pub outcome: Outcome,
    /// How long the worker spent on it, read and parse, in seconds.
    pub seconds: f64,
}

struct Queue {
    /// The tiles wanted and not taken yet, most needed first.
    wanted: VecDeque<T>,
    /// The tiles a worker is on.
    taken: HashSet<TileKey>,
    stop: bool,
}

struct Shared {
    queue: Mutex<Queue>,
    wake: Condvar,
    archive: Archive,
    cache: Option<DiskCache>,
    /// Whether the cache was checked against the archive's version, once its header was read.
    cache_checked: std::sync::Once,
}

pub struct TileLoader {
    shared: Arc<Shared>,
    landed: Receiver<Landed>,
    workers: Vec<JoinHandle<()>>,
}

/// The parser a worker parses with: the default light style, without the
/// labels and the relief, which this port does not draw yet.
fn parser() -> TileMvtParser {
    let style = ProtomapsBasemapMapStyle::default();
    let runtime = MapStyleRuntime::new(&AnyMapStyle::new(&style));
    let decisions = TileLabelDecisions::new(runtime.style.as_ref(), GlyphCoverage::new(Vec::new()), &LabelLanguage::default(), LabelFallbackPolicy::default());
    TileMvtParser::new(runtime, decisions, TileParseOptions::basic(false, 14))
}

fn load(shared: &Shared, parser: &TileMvtParser, tile: T) -> Outcome {
    let (Ok(z), Ok(x), Ok(y)) = (u8::try_from(tile.z), u32::try_from(tile.x), u32::try_from(tile.y)) else {
        return Outcome::Missing;
    };
    let mvt = match shared.cache.as_ref().and_then(|cache| cache.get(tile)) {
        Some(bytes) => bytes,
        None => match shared.archive.tile(z, x, y) {
            Ok(Some(bytes)) => {
                if let Some(cache) = &shared.cache {
                    // The header is read now: a cache of an older upload is emptied before it is written to.
                    shared.cache_checked.call_once(|| cache.check_version(&shared.archive.version()));
                }
                if let Some(cache) = &shared.cache {
                    cache.put(tile, &bytes);
                }
                bytes
            }
            Ok(None) => return Outcome::Missing,
            Err(error) => return Outcome::Failed(error),
        },
    };
    match parser.parse(tile_parse::tile::Tile { x: tile.x, y: tile.y, z: tile.z }, &mvt) {
        Ok(prepared) => Outcome::Ready(Box::new(Prepared { arena: prepared.arena, meta: prepared.meta })),
        Err(error) => Outcome::Failed(ArchiveError::Unreadable(format!("{error:?}"))),
    }
}

fn work(shared: Arc<Shared>, landed: Sender<Landed>) {
    let parser = parser();
    loop {
        let tile = {
            let mut queue = shared.queue.lock().expect("not poisoned");
            loop {
                if queue.stop {
                    return;
                }
                if let Some(tile) = queue.wanted.pop_front() {
                    queue.taken.insert(key(tile));
                    break tile;
                }
                queue = shared.wake.wait(queue).expect("not poisoned");
            }
        };
        let started = std::time::Instant::now();
        let outcome = load(&shared, &parser, tile);
        let sent = landed.send(Landed { tile, outcome, seconds: started.elapsed().as_secs_f64() });
        shared.queue.lock().expect("not poisoned").taken.remove(&key(tile));
        if sent.is_err() {
            return;
        }
    }
}

impl TileLoader {
    /// A loader over an archive, with a disk cache when there is one, on `threads` threads.
    pub fn new(archive: Archive, cache: Option<DiskCache>, threads: usize) -> TileLoader {
        let shared = Arc::new(Shared { queue: Mutex::new(Queue { wanted: VecDeque::new(), taken: HashSet::new(), stop: false }), wake: Condvar::new(), archive, cache, cache_checked: std::sync::Once::new() });
        let (sender, landed) = channel();
        let workers = (0..threads.max(1))
            .map(|index| {
                let (shared, sender) = (shared.clone(), sender.clone());
                std::thread::Builder::new().name(format!("tile loader {index}")).spawn(move || work(shared, sender)).expect("a thread")
            })
            .collect();
        TileLoader { shared, landed, workers }
    }

    /// The threads a device's loader runs on: one core is left to the render thread.
    pub fn default_threads() -> usize {
        std::thread::available_parallelism().map_or(2, |cores| cores.get().saturating_sub(1)).clamp(1, 4)
    }

    /// The tiles to load, most needed first. Replaces what was wanted
    /// before: a tile the camera has left is dropped before a worker takes
    /// it. The tiles a worker is on already are left out.
    pub fn want(&self, tiles: impl IntoIterator<Item = T>) {
        let mut queue = self.shared.queue.lock().expect("not poisoned");
        let taken = std::mem::take(&mut queue.taken);
        queue.wanted = tiles.into_iter().filter(|tile| !taken.contains(&key(*tile))).collect();
        queue.taken = taken;
        if !queue.wanted.is_empty() {
            self.shared.wake.notify_all();
        }
    }

    /// Whether a worker is on the tile.
    pub fn is_loading(&self, tile: T) -> bool {
        self.shared.queue.lock().expect("not poisoned").taken.contains(&key(tile))
    }

    /// Whether anything is wanted or on its way.
    pub fn is_busy(&self) -> bool {
        let queue = self.shared.queue.lock().expect("not poisoned");
        !queue.wanted.is_empty() || !queue.taken.is_empty()
    }

    /// The tiles that landed since the last call.
    pub fn landed(&self) -> Vec<Landed> {
        self.landed.try_iter().collect()
    }

    /// The archive's deepest zoom, once a worker has read its header.
    pub fn max_zoom(&self) -> Option<u8> {
        self.shared.archive.max_zoom()
    }
}

impl Drop for TileLoader {
    fn drop(&mut self) {
        {
            let mut queue = self.shared.queue.lock().expect("not poisoned");
            queue.stop = true;
            queue.wanted.clear();
        }
        self.shared.wake.notify_all();
        // A worker in the middle of a fetch finishes it first: the threads are let go, not waited for.
        self.workers.clear();
    }
}
