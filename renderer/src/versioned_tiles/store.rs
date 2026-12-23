// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Loads the tiles of a layer a frame wants and lets go of the ones it has
//! left (the Swift engine's `VersionedTileStore`).
//!
//! A frame names the tiles it wants (`meshes`). The store
//! answers with the ones on the GPU and starts loading the rest, a few at
//! a time, nearest first, on threads of its own. The render thread never
//! waits on them: it takes what landed at the start of its next frame.
//! A load is two steps, the bytes fetched and the mesh made of them, and
//! only the second touches the GPU: a store that goes takes what makes the
//! meshes with it, so a thread still fetching finds nothing to make one
//! with and never holds the device past the store.
//!
//! The tiles a frame wants are never let go. The ones the camera has left
//! stay, so a return costs nothing, until the total passes the memory
//! budget, and then the longest unused go first.
//!
//! A tile the source does not have is remembered as empty and never asked
//! for again, and so is a tile of a zoom the source does not have. A tile
//! that could not be fetched is asked for again after a pause that grows
//! with each failure, or as long as its host asks for (HTTP 429), for as
//! long as a frame wants it.
//!
//! A store that follows another (`following`), as one in a new style or
//! from a new source does, takes over its tiles: each stands in until this
//! store's own is in, and they go once every wanted tile has its answer.
//!
//! A source may change under an open map (`refresh`): the tiles the store
//! holds draw on while they are asked for again, and each gives way to its
//! new contents once they are on the GPU.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

use super::source::{Answer, HeldTile, TileBytes};
use super::{Kind, Tile};
use crate::tiles::archive::ArchiveError;

/// The pause after a first failure, doubled by each one after it up to the longest.
pub const RETRY_BASE_PAUSE: Duration = Duration::from_secs(5);
pub const RETRY_MAXIMUM_PAUSE: Duration = Duration::from_secs(60);
/// The longest pause a host is taken at its word for.
pub const LONGEST_ASKED_PAUSE: Duration = Duration::from_secs(24 * 3600);
/// The empty tiles remembered before the list starts over.
pub const MAXIMUM_REMEMBERED_EMPTY_TILES: usize = 16_384;

/// How a tile's load ended.
pub enum Loaded<M> {
    /// On the GPU, holding `cost` bytes there.
    Mesh { mesh: M, cost: u64 },
    /// The source has nothing there.
    Empty,
    /// Bytes that are no tile. A tile held stays, not asked for again until the next refresh, and one not held is empty.
    Unreadable,
    /// The source could not answer. Worth asking again, no sooner than the time it named.
    Failed { retry_after: Option<Duration> },
}

/// How a refresh ended: every tile the last frame wanted is as the source
/// has it, or some of them could not be asked for and stay as they were.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refreshed {
    Current,
    Incomplete,
}

impl Refreshed {
    /// The outcome of two refreshes waited for together.
    pub fn and(self, other: Refreshed) -> Refreshed {
        if self == Refreshed::Current { other } else { self }
    }
}

/// What the source said of a tile.
pub enum Fetched {
    /// The tile's bytes, of a source that tells no upload from another.
    Tile(Vec<u8>),
    /// The tile's bytes with the ETag they came with. `confirmed` is false
    /// for a copy the source could not be asked about.
    Tagged { bytes: Vec<u8>, etag: Option<String>, confirmed: bool },
    /// The tile the store holds is still the source's.
    Unchanged,
    /// The source has nothing there, or no tiles of the zoom at all.
    Empty,
    /// The source could not answer. Worth asking again, no sooner than the time it named.
    Failed { retry_after: Option<Duration> },
}

impl Fetched {
    /// A tile's bytes as a thread of the store fetches them. `hint`
    /// tells a reader of the log what to check when the source does not answer.
    /// `held` is what the store has of the tile when it asks again for it.
    pub fn from(bytes: &dyn TileBytes, tile: Tile, held: Option<&HeldTile>, kind: Kind, hint: &str) -> Fetched {
        match bytes.answer(tile, held) {
            Ok(Answer::Tile { bytes, etag, confirmed }) => Fetched::Tagged { bytes, etag, confirmed },
            Ok(Answer::Unchanged) => Fetched::Unchanged,
            Ok(Answer::Missing | Answer::ZoomMissing) => Fetched::Empty,
            Err(error) => {
                // Every wanted tile carries the same news: said once a while for a layer.
                static LAST: Mutex<Vec<(&str, Instant)>> = Mutex::new(Vec::new());
                let mut last = LAST.lock().expect("the last notices");
                if !last.iter().any(|(name, at)| *name == kind.name && at.elapsed() <= Duration::from_secs(30)) {
                    last.retain(|(name, _)| *name != kind.name);
                    last.push((kind.name, Instant::now()));
                    log::warn!("the source of the {} did not answer for {}/{}/{} ({error}). {hint}", kind.name, tile.z, tile.x, tile.y);
                }
                let retry_after = match error {
                    ArchiveError::Refused { retry_after, .. } => retry_after.and_then(|seconds| Duration::try_from_secs_f64(seconds).ok()),
                    _ => None,
                };
                Fetched::Failed { retry_after }
            }
        }
    }
}

/// What a thread loaded of a tile.
enum Landed<M> {
    /// The tile made, with the ETag its bytes came with and whether the source was asked about them.
    Loaded { loaded: Loaded<M>, etag: Option<String>, confirmed: bool },
    /// The tile the store holds is still the source's.
    Unchanged,
}

/// What the threads loaded, each load under the name it lands with.
type Results<M> = Arc<Mutex<HashMap<(Tile, u64), Landed<M>>>>;

/// What fetches a tile's bytes, on a thread of the store's, with what the
/// store holds of a tile it asks for again. It may take as long as a request does.
pub type Fetcher = Arc<dyn Fn(Tile, Option<&HeldTile>) -> Fetched + Send + Sync>;
/// What makes a tile's mesh of its bytes, on the same thread.
pub type Maker<M> = Box<dyn Fn(Tile, &[u8]) -> Loaded<M> + Send + Sync>;

enum State<M> {
    /// On its way. `failures` is how many loads of the tile have failed
    /// before this one, and `generation` how many refreshes came before it
    /// began: what it brings may be older than a later one.
    Loading { failures: u32, generation: u64 },
    /// `etag` is what the tile is asked for again by.
    Ready { mesh: Arc<M>, cost: u64, last_used: u64, etag: Option<String> },
    Failed { failures: u32, retry_at: Instant },
}

/// A tile the store knows, held or empty, asked for again after a refresh.
enum Reload {
    Loading { failures: u32, generation: u64 },
    /// `retry_at` is `None` for a tile left alone until the next refresh.
    Failed { failures: u32, retry_at: Option<Instant> },
}

/// The tiles waiting for a thread, each with what the store holds of it, and whether the store is gone.
struct Queue {
    tiles: VecDeque<(Tile, Option<HeldTile>)>,
    closed: bool,
}

struct Workers {
    queue: Arc<(Mutex<Queue>, Condvar)>,
    landed: Receiver<(Tile, u64)>,
}

impl Drop for Workers {
    fn drop(&mut self) {
        let (queue, wake) = &*self.queue;
        queue.lock().expect("the queue").closed = true;
        wake.notify_all();
    }
}

/// The pause after `failures` failures in a row.
pub fn retry_pause(failures: u32) -> Duration {
    RETRY_BASE_PAUSE.saturating_mul(1u32 << failures.saturating_sub(1).min(8)).min(RETRY_MAXIMUM_PAUSE)
}

pub struct VersionedTileStore<M: Send + Sync + 'static> {
    kind: Kind,
    fetcher: Fetcher,
    /// Gone with the store: a thread finds `None` and makes nothing.
    maker: Arc<RwLock<Option<Maker<M>>>>,
    cost_limit: u64,
    states: HashMap<Tile, State<M>>,
    empty: HashSet<Tile>,
    /// The tiles taken over from the store before this one.
    stand_ins: HashMap<Tile, Arc<M>>,
    /// The tiles of the last frame: wanted, or held as stand-ins.
    wanted: HashSet<Tile>,
    workers: Option<Workers>,
    /// What the threads loaded, until the render thread takes it.
    results: Results<M>,
    loading: usize,
    use_clock: u64,
    /// Moves when a tile comes onto the GPU or leaves it.
    resident_version: u64,
    /// How many times the source was said to have changed (`refresh`).
    generation: u64,
    /// The tiles held, and the ones known empty, that were not asked for since the last refresh.
    stale: HashSet<Tile>,
    /// The loads of the stale tiles.
    reloads: HashMap<Tile, Reload>,
    /// The tiles known empty that a refresh filled since the last frame, and the ones it had filled for that frame.
    filled: HashSet<Tile>,
    newly_filled: HashSet<Tile>,
    /// How a refresh would end by the last frame, `None` while a wanted tile has no answer.
    settled: Option<Refreshed>,
}

impl<M: Send + Sync + 'static> VersionedTileStore<M> {
    pub fn new(kind: Kind, fetcher: Fetcher, maker: Maker<M>, cost_limit: u64) -> VersionedTileStore<M> {
        VersionedTileStore { kind, fetcher, maker: Arc::new(RwLock::new(Some(maker))), cost_limit, states: HashMap::new(), empty: HashSet::new(), stand_ins: HashMap::new(), wanted: HashSet::new(), workers: None, results: Arc::default(), loading: 0, use_clock: 0, resident_version: 0, generation: 0, stale: HashSet::new(), reloads: HashMap::new(), filled: HashSet::new(), newly_filled: HashSet::new(), settled: None }
    }

    /// This store in the place of `previous`, whose tiles stand in for its own until those are in.
    pub fn following(mut self, mut previous: VersionedTileStore<M>) -> VersionedTileStore<M> {
        self.stand_ins = std::mem::take(&mut previous.stand_ins);
        self.stand_ins.retain(|tile, _| !previous.empty.contains(tile));
        self.stand_ins.extend(std::mem::take(&mut previous.states).into_iter().filter_map(|(tile, state)| if let State::Ready { mesh, .. } = state { Some((tile, mesh)) } else { None }));
        self
    }

    /// The memory the tiles left behind may keep from now on.
    pub fn set_cost_limit(&mut self, cost_limit: u64) {
        self.cost_limit = cost_limit;
    }

    /// The tiles on their way.
    pub fn loading(&self) -> usize {
        self.loading
    }

    /// The bytes the loaded tiles hold on the GPU.
    pub fn resident_cost(&self) -> u64 {
        self.states.values().map(|state| if let State::Ready { cost, .. } = state { *cost } else { 0 }).sum()
    }

    /// Moves when a tile comes onto the GPU or leaves it: what was planned over the tiles there holds while it stays.
    pub fn resident_version(&self) -> u64 {
        self.resident_version
    }

    /// Whether a tile is on the GPU, this store's own or one standing in.
    pub fn is_resident(&self, tile: Tile) -> bool {
        matches!(self.states.get(&tile), Some(State::Ready { .. })) || self.stand_in(tile).is_some()
    }

    /// Whether the source is known to have nothing in a tile.
    pub fn is_known_empty(&self, tile: Tile) -> bool {
        self.empty.contains(&tile)
    }

    fn stand_in(&self, tile: Tile) -> Option<&Arc<M>> {
        self.stand_ins.get(&tile).filter(|_| !self.empty.contains(&tile))
    }

    /// Takes in what the threads loaded since the last frame. Returns whether anything landed.
    pub fn take_landed(&mut self, now: Instant) -> bool {
        let Some(workers) = &self.workers else { return false };
        let mut landed_any = false;
        let mut landings = Vec::new();
        while let Ok((tile, load)) = workers.landed.try_recv() {
            if let Some(landed) = self.results.lock().expect("the results").remove(&(tile, load)) {
                landings.push((tile, landed));
            }
        }
        for (tile, landed) in landings {
            landed_any |= self.land(tile, landed, now);
        }
        landed_any
    }

    /// Takes in one load. Returns whether the store was waiting for it.
    fn land(&mut self, tile: Tile, landed: Landed<M>, now: Instant) -> bool {
        let (failures, generation, is_reload) = match (self.reloads.get(&tile), self.states.get(&tile)) {
            (Some(Reload::Loading { failures, generation }), _) => (*failures, *generation, true),
            (_, Some(State::Loading { failures, generation })) => (*failures, *generation, false),
            _ => return false,
        };
        self.loading -= 1;
        if is_reload {
            self.reloads.remove(&tile);
        } else {
            self.states.remove(&tile);
        }
        // A load from before the last refresh may bring what the source had before it.
        let is_current = generation == self.generation;
        let is_held = is_reload && matches!(self.states.get(&tile), Some(State::Ready { .. }));
        let (loaded, etag, confirmed) = match landed {
            Landed::Unchanged => {
                if is_current && is_reload {
                    self.stale.remove(&tile);
                }
                return true;
            }
            Landed::Loaded { loaded, etag, confirmed } => (loaded, etag, confirmed),
        };
        let fail = |store: &mut Self, retry_at: Option<Instant>| {
            // A failure from before the refresh is forgotten: the tile is asked for anew.
            if !is_current {
                return;
            }
            match (is_reload, retry_at) {
                (true, _) => drop(store.reloads.insert(tile, Reload::Failed { failures: failures + 1, retry_at })),
                (false, Some(retry_at)) => drop(store.states.insert(tile, State::Failed { failures: failures + 1, retry_at })),
                (false, None) => {}
            }
        };
        match loaded {
            Loaded::Failed { retry_after } => {
                let pause = retry_pause(failures + 1).max(retry_after.unwrap_or_default().min(LONGEST_ASKED_PAUSE));
                fail(self, Some(now + pause));
                return true;
            }
            // A tile held is not given up for bytes that cannot be read.
            Loaded::Unreadable if is_held => {
                fail(self, None);
                return true;
            }
            _ => {}
        }
        // Drawn, but not known to be the source's since the refresh: the refresh counts it as failed.
        let is_unconfirmed = is_current && !confirmed && self.generation > 0;
        if is_current && !is_unconfirmed {
            self.stale.remove(&tile);
        } else {
            self.stale.insert(tile);
        }
        // What the tile had until now gives way between two frames.
        if matches!(self.states.get(&tile), Some(State::Ready { .. })) {
            self.states.remove(&tile);
            self.resident_version += 1;
        }
        match loaded {
            Loaded::Mesh { mesh, cost } => {
                if self.empty.remove(&tile) {
                    self.filled.insert(tile);
                }
                self.states.insert(tile, State::Ready { mesh: Arc::new(mesh), cost, last_used: self.use_clock, etag });
                self.resident_version += 1;
            }
            _ => {
                if self.empty.len() >= MAXIMUM_REMEMBERED_EMPTY_TILES {
                    self.empty.clear();
                }
                self.empty.insert(tile);
            }
        }
        if is_unconfirmed {
            self.reloads.insert(tile, Reload::Failed { failures: failures + 1, retry_at: Some(now + retry_pause(failures + 1)) });
        }
        true
    }

    /// The source may have changed: every tile held is asked for again
    /// when a frame wants it, the known empty ones too, and draws as it is
    /// until its new contents are on the GPU. A tile the source has no more
    /// goes, and one that could not be asked for stays and is asked for
    /// again after a pause. The tiles out of the frame are let go of, so
    /// none comes back as it was. `refreshed` says how it ended, from the
    /// first frame whose every wanted tile has its answer.
    pub fn refresh(&mut self) {
        let known: Vec<Tile> = self.states.iter().filter_map(|(tile, state)| matches!(state, State::Ready { .. }).then_some(*tile)).chain(self.empty.iter().copied()).collect();
        self.ask_again(known);
    }

    /// The same for these tiles alone, the others staying as they are: the
    /// app gave the map their contents, or took them back.
    pub fn refresh_tiles(&mut self, tiles: &[Tile]) {
        let known = tiles.iter().copied().filter(|tile| matches!(self.states.get(tile), Some(State::Ready { .. })) || self.empty.contains(tile)).collect();
        self.ask_again(known);
    }

    fn ask_again(&mut self, tiles: Vec<Tile>) {
        self.generation += 1;
        self.stale.extend(tiles);
        self.network_returned();
        self.settled = None;
    }

    /// How a refresh ends by the last frame: `None` while a tile it wanted
    /// has no answer, and until a frame has come since the refresh.
    pub fn refreshed(&self) -> Option<Refreshed> {
        self.settled
    }

    /// Whether this is the first frame with the contents a refresh found
    /// for a tile known empty: the ground was in view already, and only the
    /// source changed.
    pub fn is_newly_filled(&self, tile: Tile) -> bool {
        self.newly_filled.contains(&tile)
    }

    /// The stale tiles neither this frame nor the last one wants are let go
    /// of. One the last frame held may be held again.
    fn forget_stale(&mut self, last_wanted: &HashSet<Tile>) {
        let gone: Vec<Tile> = self.stale.iter().copied().filter(|tile| !self.wanted.contains(tile) && !last_wanted.contains(tile)).collect();
        for tile in gone {
            self.stale.remove(&tile);
            self.empty.remove(&tile);
            if matches!(self.states.get(&tile), Some(State::Ready { .. })) {
                self.resident_version += 1;
            }
            self.states.remove(&tile);
            // A load on its way lands as a first one.
            if let Some(Reload::Loading { failures, generation }) = self.reloads.remove(&tile) {
                self.states.insert(tile, State::Loading { failures, generation });
            }
        }
    }

    /// One call a frame. `wanted` is the tiles the frame wants, nearest
    /// first: the order the missing ones start loading in. The ones on the
    /// GPU go into `ready`, and the ones on their way into `pending`, some of
    /// them with a stand-in among the ready. A tile waiting out its pause
    /// after a failure is not on its way: what waits for it does not wait
    /// forever.
    pub fn meshes(&mut self, wanted: &[Tile], now: Instant, ready: &mut HashMap<Tile, Arc<M>>, pending: &mut HashSet<Tile>) {
        self.use_clock += 1;
        let last_wanted = std::mem::take(&mut self.wanted);
        self.wanted.extend(wanted);
        if !self.stale.is_empty() {
            self.forget_stale(&last_wanted);
        }
        if !self.newly_filled.is_empty() || !self.filled.is_empty() {
            self.newly_filled = std::mem::take(&mut self.filled);
        }
        let mut is_waiting = false;
        for &tile in wanted {
            let held = match self.states.get_mut(&tile) {
                Some(State::Ready { mesh, last_used, etag, .. }) => {
                    *last_used = self.use_clock;
                    ready.insert(tile, mesh.clone());
                    Some(HeldTile { etag: etag.clone() })
                }
                _ => None,
            };
            if held.is_some() || self.empty.contains(&tile) {
                // A tile asked for again after a refresh is not on its way: what it had, or its emptiness, stands meanwhile.
                if !self.stale.contains(&tile) {
                    continue;
                }
                let failures = match self.reloads.get(&tile) {
                    Some(Reload::Loading { .. }) => continue,
                    Some(Reload::Failed { retry_at, .. }) if retry_at.is_none_or(|at| now < at) => continue,
                    Some(Reload::Failed { failures, .. }) => *failures,
                    None => 0,
                };
                if self.loading < self.kind.loads && self.start(tile, held) {
                    self.reloads.insert(tile, Reload::Loading { failures, generation: self.generation });
                    self.loading += 1;
                }
                continue;
            }
            is_waiting = true;
            if let Some(mesh) = self.stand_ins.get(&tile) {
                ready.insert(tile, mesh.clone());
            }
            let failures = match self.states.get(&tile) {
                Some(State::Loading { .. }) => {
                    pending.insert(tile);
                    continue;
                }
                Some(State::Failed { retry_at, .. }) if now < *retry_at => continue,
                Some(State::Failed { failures, .. }) => *failures,
                _ => 0,
            };
            // Past the limit the tile waits for a later frame: a load that ends brings one.
            if pending.insert(tile) && self.loading < self.kind.loads && self.start(tile, None) {
                self.states.insert(tile, State::Loading { failures, generation: self.generation });
                self.loading += 1;
            }
        }
        if !is_waiting && !wanted.is_empty() && !self.stand_ins.is_empty() {
            self.stand_ins.clear();
            self.resident_version += 1;
        }
        self.settled = self.settle(wanted);
    }

    /// How a refresh ends on this frame: once every tile it wants has its answer, or failed to get one.
    fn settle(&self, wanted: &[Tile]) -> Option<Refreshed> {
        let mut outcome = Refreshed::Current;
        for tile in wanted {
            let is_known = matches!(self.states.get(tile), Some(State::Ready { .. })) || self.empty.contains(tile);
            if is_known && !self.stale.contains(tile) {
                continue;
            }
            if !matches!(self.reloads.get(tile), Some(Reload::Failed { .. })) && !matches!(self.states.get(tile), Some(State::Failed { .. })) {
                return None;
            }
            outcome = Refreshed::Incomplete;
        }
        Some(outcome)
    }

    /// The mesh of a tile the frame did not ask for, if it is on the GPU:
    /// a tile of another zoom, drawn in place of a wanted one still on its
    /// way. Nothing is loaded for it, and it is held like a wanted one until
    /// the next frame.
    pub fn held_mesh(&mut self, tile: Tile) -> Option<Arc<M>> {
        let Some(State::Ready { mesh, last_used, .. }) = self.states.get_mut(&tile) else { return self.stand_in(tile).cloned() };
        *last_used = self.use_clock;
        self.wanted.insert(tile);
        Some(mesh.clone())
    }

    /// Lets go of the longest unused tiles the frame did not want, down to `cost_limit`.
    fn trim_to(&mut self, cost_limit: u64) {
        let mut total = self.resident_cost();
        if total <= cost_limit {
            return;
        }
        let mut left: Vec<(u64, Tile, u64)> = self.states.iter().filter_map(|(tile, state)| if let State::Ready { cost, last_used, .. } = state { (!self.wanted.contains(tile)).then_some((*last_used, *tile, *cost)) } else { None }).collect();
        left.sort_unstable();
        for (_, tile, cost) in left {
            if total <= cost_limit {
                break;
            }
            self.states.remove(&tile);
            total -= cost;
            self.resident_version += 1;
        }
    }

    /// Keeps the tiles left behind within the budget.
    pub fn evict(&mut self) {
        self.trim_to(self.cost_limit);
    }

    /// Lets go of everything the last frame did not want: the system is short of memory.
    pub fn trim(&mut self) {
        self.trim_to(0);
        self.stand_ins.retain(|tile, _| self.wanted.contains(tile));
    }

    /// The network is back after being away: the tiles waiting out a pause
    /// are asked for again by the next frame, their failures forgotten.
    /// Returns whether there were any.
    pub fn network_returned(&mut self) -> bool {
        let before = self.states.len() + self.reloads.len();
        self.states.retain(|_, state| !matches!(state, State::Failed { .. }));
        self.reloads.retain(|_, reload| !matches!(reload, Reload::Failed { .. }));
        self.states.len() + self.reloads.len() != before
    }

    /// How long until a wanted tile that could not be fetched may be asked for again.
    pub fn retry_after(&self, now: Instant) -> Option<Duration> {
        let waits = self.states.iter().filter_map(|(tile, state)| match state {
            State::Failed { retry_at, .. } if self.wanted.contains(tile) => Some(retry_at.saturating_duration_since(now)),
            _ => None,
        });
        let reloads = self.reloads.iter().filter_map(|(tile, reload)| match reload {
            Reload::Failed { retry_at: Some(retry_at), .. } if self.wanted.contains(tile) => Some(retry_at.saturating_duration_since(now)),
            _ => None,
        });
        waits.chain(reloads).min()
    }

    fn start(&mut self, tile: Tile, held: Option<HeldTile>) -> bool {
        if self.workers.is_none() {
            self.workers = self.start_workers();
        }
        let Some(workers) = &self.workers else { return false };
        let (queue, wake) = &*workers.queue;
        queue.lock().expect("the queue").tiles.push_back((tile, held));
        wake.notify_one();
        true
    }

    fn start_workers(&self) -> Option<Workers> {
        let queue = Arc::new((Mutex::new(Queue { tiles: VecDeque::new(), closed: false }), Condvar::new()));
        let (landing, landed): (Sender<(Tile, u64)>, _) = std::sync::mpsc::channel();
        let mut started = 0;
        for index in 0..self.kind.loads {
            let (queue, landing, fetcher, maker, results) = (queue.clone(), landing.clone(), self.fetcher.clone(), self.maker.clone(), self.results.clone());
            let work = move || {
                let mut load = 0u64;
                loop {
                    let (tile, held) = {
                        let (queue, wake) = &*queue;
                        let mut queue = queue.lock().expect("the queue");
                        loop {
                            if queue.closed {
                                return;
                            }
                            if let Some(tile) = queue.tiles.pop_front() {
                                break tile;
                            }
                            queue = wake.wait(queue).expect("the queue");
                        }
                    };
                    let fetched = fetcher(tile, held.as_ref());
                    // Made and handed over while the store is there to take it.
                    let maker = maker.read().expect("the maker");
                    let Some(make) = maker.as_ref() else { return };
                    let whole = |loaded| Landed::Loaded { loaded, etag: None, confirmed: true };
                    let loaded = match fetched {
                        Fetched::Tile(bytes) => whole(make(tile, &bytes)),
                        Fetched::Tagged { bytes, etag, confirmed } => Landed::Loaded { loaded: make(tile, &bytes), etag, confirmed },
                        Fetched::Unchanged => Landed::Unchanged,
                        Fetched::Empty => whole(Loaded::Empty),
                        Fetched::Failed { retry_after } => whole(Loaded::Failed { retry_after }),
                    };
                    // Named by the thread and its count: an answer is found under the name it lands with.
                    load += 1;
                    let name = (tile, (index as u64) << 48 | load);
                    results.lock().expect("the results").insert(name, loaded);
                    if landing.send(name).is_err() {
                        return;
                    }
                }
            };
            match std::thread::Builder::new().name(format!("{} {index}", self.kind.name)).spawn(work) {
                Ok(_) => started += 1,
                Err(error) => log::error!("no thread for the {}: {error}", self.kind.name),
            }
        }
        (started > 0).then_some(Workers { queue, landed })
    }
}

impl<M: Send + Sync + 'static> Drop for VersionedTileStore<M> {
    fn drop(&mut self) {
        // Waits for a mesh being made, and leaves the tiles fetched after it nothing to be made with.
        *self.maker.write().expect("the maker") = None;
        self.results.lock().expect("the results").clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KIND: Kind = crate::model_tiles::KIND;

    fn tile(x: i32) -> Tile {
        Tile { z: 14, x, y: 0 }
    }

    /// A store whose tiles load as `answer` says, a mesh being its tile's x.
    fn store(cost_limit: u64, answer: impl Fn(Tile) -> Loaded<i32> + Send + Sync + 'static) -> VersionedTileStore<i32> {
        VersionedTileStore::new(KIND, Arc::new(|_, _| Fetched::Tile(Vec::new())), Box::new(move |tile, _| answer(tile)), cost_limit)
    }

    /// Runs frames wanting `wanted` until nothing is on its way.
    fn settle(store: &mut VersionedTileStore<i32>, wanted: &[Tile], now: Instant) -> (HashMap<Tile, Arc<i32>>, HashSet<Tile>) {
        for _ in 0..2000 {
            let (mut ready, mut pending) = (HashMap::new(), HashSet::new());
            store.take_landed(now);
            store.meshes(wanted, now, &mut ready, &mut pending);
            store.evict();
            if pending.is_empty() {
                return (ready, pending);
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        panic!("the tiles never landed");
    }

    #[test]
    fn a_wanted_tile_loads_and_an_empty_one_is_not_asked_for_again() {
        let asked = Arc::new(Mutex::new(Vec::new()));
        let seen = asked.clone();
        let mut store = store(1000, move |tile| {
            seen.lock().expect("asked").push(tile);
            if tile.x == 2 { Loaded::Empty } else { Loaded::Mesh { mesh: tile.x, cost: 10 } }
        });
        let now = Instant::now();
        let (mut ready, mut pending) = (HashMap::new(), HashSet::new());
        store.meshes(&[tile(1), tile(2)], now, &mut ready, &mut pending);
        assert!(ready.is_empty());
        assert_eq!(pending.len(), 2);
        assert_eq!(store.loading(), 2);
        let (ready, _) = settle(&mut store, &[tile(1), tile(2)], now);
        assert_eq!(ready.keys().copied().collect::<Vec<_>>(), [tile(1)]);
        assert_eq!(store.loading(), 0);
        settle(&mut store, &[tile(1), tile(2)], now);
        assert_eq!(asked.lock().expect("asked").len(), 2, "each asked for once");
        assert_eq!(store.resident_cost(), 10);
    }

    #[test]
    fn no_more_than_a_few_tiles_load_at_a_time() {
        let mut store = store(1000, |tile| Loaded::Mesh { mesh: tile.x, cost: 1 });
        let wanted: Vec<Tile> = (0..10).map(tile).collect();
        let (mut ready, mut pending) = (HashMap::new(), HashSet::new());
        store.meshes(&wanted, Instant::now(), &mut ready, &mut pending);
        assert_eq!(pending.len(), 10, "all on their way as far as the frame knows");
        assert_eq!(store.loading(), KIND.loads);
        let (ready, _) = settle(&mut store, &wanted, Instant::now());
        assert_eq!(ready.len(), 10);
    }

    #[test]
    fn a_failed_tile_waits_out_a_pause_that_grows() {
        assert_eq!(retry_pause(1), Duration::from_secs(5));
        assert_eq!(retry_pause(2), Duration::from_secs(10));
        assert_eq!(retry_pause(20), Duration::from_secs(60));
        let mut store = store(1000, |_| Loaded::Failed { retry_after: None });
        let now = Instant::now();
        settle(&mut store, &[tile(1)], now);
        // Waiting out its pause it is not on its way, and the host learns when to draw again.
        let (mut ready, mut pending) = (HashMap::new(), HashSet::new());
        store.meshes(&[tile(1)], now + Duration::from_secs(4), &mut ready, &mut pending);
        assert!(pending.is_empty());
        assert_eq!(store.retry_after(now + Duration::from_secs(4)), Some(Duration::from_secs(1)));
        // After it the tile is asked for again, and the second failure waits longer.
        store.meshes(&[tile(1)], now + Duration::from_secs(6), &mut ready, &mut pending);
        assert_eq!(pending.len(), 1);
        let later = now + Duration::from_secs(6);
        settle(&mut store, &[tile(1)], later);
        assert_eq!(store.retry_after(later), Some(Duration::from_secs(10)));
        // The network back, the failure is forgotten.
        assert!(store.network_returned());
        assert_eq!(store.retry_after(later), None);
        assert!(!store.network_returned());
    }

    #[test]
    fn a_host_that_names_a_pause_is_not_asked_sooner() {
        let asked = Duration::from_secs(90);
        let mut store = store(1000, move |tile| Loaded::Failed { retry_after: Some(if tile.x == 1 { asked } else { Duration::from_secs(1) }) });
        let now = Instant::now();
        settle(&mut store, &[tile(1)], now);
        assert_eq!(store.retry_after(now), Some(asked));
        let (mut ready, mut pending) = (HashMap::new(), HashSet::new());
        store.meshes(&[tile(1)], now + Duration::from_secs(89), &mut ready, &mut pending);
        assert!(pending.is_empty());
        // A shorter one does not cut the store's own pause.
        settle(&mut store, &[tile(2)], now);
        assert_eq!(store.retry_after(now), Some(RETRY_BASE_PAUSE));
    }

    /// HTTP 429 as its tiles' source says it reaches the store with its `Retry-After`.
    #[test]
    fn an_answer_of_too_many_requests_carries_its_pause() {
        struct Busy;
        impl TileBytes for Busy {
            fn tile(&self, tile: Tile) -> Result<crate::versioned_tiles::source::Outcome, ArchiveError> {
                if tile.x == 1 { Err(ArchiveError::Refused { status: 429, retry_after: Some(30.0), what: "busy".to_owned() }) } else { Err(ArchiveError::Unreachable("offline".to_owned())) }
            }
        }
        assert!(matches!(Fetched::from(&Busy, tile(1), None, KIND, ""), Fetched::Failed { retry_after: Some(pause) } if pause == Duration::from_secs(30)));
        assert!(matches!(Fetched::from(&Busy, tile(2), None, KIND, ""), Fetched::Failed { retry_after: None }));
    }

    #[test]
    fn the_store_before_this_one_stands_in_until_the_tiles_are_in() {
        let now = Instant::now();
        let mut old = store(1000, |tile| if tile.x == 3 { Loaded::Empty } else { Loaded::Mesh { mesh: tile.x, cost: 10 } });
        settle(&mut old, &[tile(1), tile(2), tile(3)], now);
        let mut new = store(1000, |tile| if tile.x == 2 { Loaded::Empty } else { Loaded::Mesh { mesh: tile.x + 100, cost: 10 } }).following(old);
        let (mut ready, mut pending) = (HashMap::new(), HashSet::new());
        new.meshes(&[tile(1), tile(2), tile(3)], now, &mut ready, &mut pending);
        assert_eq!((ready.get(&tile(1)).map(|mesh| **mesh), ready.get(&tile(2)).map(|mesh| **mesh), ready.get(&tile(3))), (Some(1), Some(2), None));
        assert_eq!(pending.len(), 3, "asked for all the same");
        assert!(new.is_resident(tile(2)) && new.held_mesh(tile(1)).is_some());
        let (ready, _) = settle(&mut new, &[tile(1), tile(2), tile(3)], now);
        assert_eq!(ready.get(&tile(1)).map(|mesh| **mesh), Some(101));
        // Nothing in this store's tile: the old one is no stand-in any more.
        assert!(!ready.contains_key(&tile(2)) && new.is_known_empty(tile(2)) && !new.is_resident(tile(2)));
        assert_eq!(new.held_mesh(tile(2)), None);
    }

    #[test]
    fn the_tiles_left_behind_go_past_the_budget_the_longest_unused_first() {
        let mut store = store(25, |tile| Loaded::Mesh { mesh: tile.x, cost: 10 });
        let now = Instant::now();
        settle(&mut store, &[tile(1)], now);
        settle(&mut store, &[tile(2)], now);
        settle(&mut store, &[tile(3)], now);
        // Three tiles of ten bytes over a budget of twenty five: the first seen goes.
        assert!(!store.is_resident(tile(1)));
        assert!(store.is_resident(tile(2)) && store.is_resident(tile(3)));
        // What the frame wants stays whatever it costs.
        settle(&mut store, &[tile(1), tile(2), tile(3), tile(4)], now);
        assert_eq!(store.resident_cost(), 40);
        // A stand-in is held as a wanted tile is.
        let (mut ready, mut pending) = (HashMap::new(), HashSet::new());
        store.meshes(&[tile(4)], now, &mut ready, &mut pending);
        assert_eq!(store.held_mesh(tile(3)).as_deref(), Some(&3));
        assert_eq!(store.held_mesh(tile(9)), None);
        store.evict();
        assert!(store.is_resident(tile(3)) && store.is_resident(tile(4)));
        assert_eq!(store.resident_cost(), 20);
        // Short of memory, everything the frame did not want goes.
        store.meshes(&[tile(4)], now, &mut ready, &mut pending);
        store.trim();
        assert_eq!(store.resident_cost(), 10);
    }

    /// A source without a zoom: its tiles are empty ground, asked for once.
    #[test]
    fn a_tile_of_a_zoom_the_source_lacks_is_not_asked_for_again() {
        struct Shallow;
        impl TileBytes for Shallow {
            fn tile(&self, _: Tile) -> Result<crate::versioned_tiles::source::Outcome, ArchiveError> {
                Ok(crate::versioned_tiles::source::Outcome::ZoomMissing)
            }
        }
        let deep = Tile { z: 16, x: 0, y: 0 };
        let mut store: VersionedTileStore<i32> = VersionedTileStore::new(KIND, Arc::new(|tile, _| Fetched::from(&Shallow, tile, None, KIND, "")), Box::new(|_, _| unreachable!("there are no bytes to make it of")), 1000);
        settle(&mut store, &[deep], Instant::now());
        assert!(store.is_known_empty(deep));
        let (mut ready, mut pending) = (HashMap::new(), HashSet::new());
        store.meshes(&[deep], Instant::now(), &mut ready, &mut pending);
        assert!(ready.is_empty() && pending.is_empty() && store.loading() == 0);
    }

    /// A store whose loads answer as the script says now, a mesh being a number of the script's.
    type Script = Arc<Mutex<HashMap<Tile, Scripted>>>;

    #[derive(Clone, Copy)]
    enum Scripted {
        Mesh(i32, bool),
        Unchanged,
        Empty,
        Unreadable,
        Failed,
    }

    /// The ETags the loads were asked with.
    type HeldLog = Arc<Mutex<Vec<Option<String>>>>;

    fn scripted() -> (VersionedTileStore<i32>, Script, HeldLog) {
        let script: Script = Arc::default();
        let held_log: HeldLog = Arc::default();
        let (fetched, made, log) = (script.clone(), script.clone(), held_log.clone());
        let answer = move |script: &Script, tile: Tile| script.lock().expect("the script").get(&tile).copied().unwrap_or(Scripted::Empty);
        let made_answer = answer;
        let fetcher = move |tile, held: Option<&HeldTile>| {
            log.lock().expect("the log").push(held.and_then(|held| held.etag.clone()));
            match answer(&fetched, tile) {
                Scripted::Mesh(mesh, confirmed) => Fetched::Tagged { bytes: Vec::new(), etag: Some(format!("etag-{mesh}")), confirmed },
                Scripted::Unchanged => Fetched::Unchanged,
                Scripted::Empty => Fetched::Empty,
                Scripted::Unreadable => Fetched::Tile(Vec::new()),
                Scripted::Failed => Fetched::Failed { retry_after: None },
            }
        };
        let maker = move |tile, _: &[u8]| match made_answer(&made, tile) {
            Scripted::Mesh(mesh, _) => Loaded::Mesh { mesh, cost: 1 },
            _ => Loaded::Unreadable,
        };
        (VersionedTileStore::new(KIND, Arc::new(fetcher), Box::new(maker), 1000), script, held_log)
    }

    fn say(script: &Script, tile: Tile, answer: Scripted) {
        script.lock().expect("the script").insert(tile, answer);
    }

    /// Runs frames wanting `wanted` until the refresh has ended.
    fn refreshed(store: &mut VersionedTileStore<i32>, wanted: &[Tile], now: Instant) -> (Refreshed, Vec<i32>) {
        for _ in 0..2000 {
            let (mut ready, mut pending) = (HashMap::new(), HashSet::new());
            store.take_landed(now);
            store.meshes(wanted, now, &mut ready, &mut pending);
            if let Some(outcome) = store.refreshed() {
                return (outcome, wanted.iter().filter_map(|tile| ready.get(tile).map(|mesh| **mesh)).collect());
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        panic!("the refresh never ended");
    }

    #[test]
    fn the_old_contents_draw_until_the_new_are_in() {
        let (mut store, script, held) = scripted();
        let now = Instant::now();
        say(&script, tile(1), Scripted::Mesh(1, true));
        settle(&mut store, &[tile(1)], now);
        say(&script, tile(1), Scripted::Mesh(2, true));
        store.refresh();
        assert_eq!(store.refreshed(), None, "not before a frame has come");
        let (mut ready, mut pending) = (HashMap::new(), HashSet::new());
        store.meshes(&[tile(1)], now, &mut ready, &mut pending);
        assert_eq!(ready.get(&tile(1)).map(|mesh| **mesh), Some(1), "the tile draws as it is while it is asked for again");
        assert!(pending.is_empty(), "a tile asked for again is not on its way");
        assert_eq!(store.refreshed(), None);
        assert_eq!(refreshed(&mut store, &[tile(1)], now), (Refreshed::Current, vec![2]));
        assert_eq!(held.lock().expect("the log").last(), Some(&Some("etag-1".to_owned())), "asked for by the ETag it came with");
    }

    #[test]
    fn a_tile_that_has_not_changed_is_kept_and_one_the_source_has_no_more_goes() {
        let (mut store, script, _) = scripted();
        let now = Instant::now();
        say(&script, tile(1), Scripted::Mesh(1, true));
        say(&script, tile(2), Scripted::Mesh(2, true));
        settle(&mut store, &[tile(1), tile(2)], now);
        let version = store.resident_version();
        say(&script, tile(1), Scripted::Unchanged);
        store.refresh_tiles(&[tile(1)]);
        assert_eq!(refreshed(&mut store, &[tile(1), tile(2)], now), (Refreshed::Current, vec![1, 2]));
        assert_eq!(store.resident_version(), version, "nothing on the GPU changed");
        say(&script, tile(2), Scripted::Empty);
        store.refresh();
        assert_eq!(refreshed(&mut store, &[tile(1), tile(2)], now), (Refreshed::Current, vec![1]));
        assert!(store.is_known_empty(tile(2)));
    }

    #[test]
    fn a_tile_that_could_not_be_asked_for_stays_and_the_refresh_is_incomplete() {
        let (mut store, script, _) = scripted();
        let now = Instant::now();
        for (x, answer) in [(1, Scripted::Failed), (2, Scripted::Unreadable), (3, Scripted::Mesh(30, false))] {
            say(&script, tile(x), Scripted::Mesh(x, true));
            settle(&mut store, &[tile(x)], now);
            say(&script, tile(x), answer);
            store.refresh();
            // A copy the source could not be asked about draws, and is not called current.
            let drawn = if x == 3 { 30 } else { x };
            assert_eq!(refreshed(&mut store, &[tile(x)], now), (Refreshed::Incomplete, vec![drawn]));
            assert!(!store.is_known_empty(tile(x)));
        }
        // The one whose bytes cannot be read is left alone until the next refresh.
        assert_eq!(store.retry_after(now), Some(RETRY_BASE_PAUSE));
    }

    #[test]
    fn an_empty_tile_a_refresh_fills_is_newly_filled_for_one_frame() {
        let (mut store, script, _) = scripted();
        let now = Instant::now();
        settle(&mut store, &[tile(1)], now);
        assert!(store.is_known_empty(tile(1)));
        say(&script, tile(1), Scripted::Mesh(1, true));
        store.refresh();
        assert_eq!(refreshed(&mut store, &[tile(1)], now), (Refreshed::Current, vec![1]));
        assert!(store.is_newly_filled(tile(1)), "the frame that first draws it does not raise it out of the ground");
        let (mut ready, mut pending) = (HashMap::new(), HashSet::new());
        store.meshes(&[tile(1)], now, &mut ready, &mut pending);
        assert!(!store.is_newly_filled(tile(1)));
    }

    #[test]
    fn the_tiles_the_camera_has_left_are_let_go_of() {
        let (mut store, script, _) = scripted();
        let now = Instant::now();
        say(&script, tile(1), Scripted::Mesh(1, true));
        say(&script, tile(2), Scripted::Mesh(2, true));
        settle(&mut store, &[tile(1), tile(2)], now);
        settle(&mut store, &[tile(1)], now);
        settle(&mut store, &[tile(1)], now);
        say(&script, tile(2), Scripted::Mesh(20, true));
        store.refresh();
        refreshed(&mut store, &[tile(1)], now);
        assert!(!store.is_resident(tile(2)), "a tile out of the frames does not come back as it was");
        let (ready, _) = settle(&mut store, &[tile(2)], now);
        assert_eq!(ready.get(&tile(2)).map(|mesh| **mesh), Some(20));
        // With nothing in view a refresh ends at once.
        store.refresh();
        let (mut ready, mut pending) = (HashMap::new(), HashSet::new());
        store.meshes(&[], now, &mut ready, &mut pending);
        assert_eq!(store.refreshed(), Some(Refreshed::Current));
        assert_eq!(Refreshed::Current.and(Refreshed::Incomplete), Refreshed::Incomplete);
    }
}
