// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The tile loader: threads that take the tiles the frame wants, finest
//! need first, read each from the disk cache or the tile source, parse it
//! with the core (`tile_parse`) and write it where the GPU reads it. The web's
//! `tile-loader.ts` with its workers; here the workers are threads that
//! call the core directly. The render thread hands over what it wants with
//! `want` and takes what landed with `landed`; it never waits on a worker.
//!
//! The network has threads of its own, the fetchers, as many as the fetches
//! at once (`LoaderLimits::fetches`), and the workers never wait for it: a
//! worker takes a tile the disk has and parses it, and one it has not goes
//! to a fetcher, which hands the bytes back to be parsed. So a slow network
//! holds up no tile that is on the disk, and the parses at once
//! (`LoaderLimits::parses`) are held apart from the fetches. Every hand-over
//! takes the tile the last `want` put first, not the first to come.
//!
//! The tiles are parsed in a style (`ProtomapsBasemapMapStyle`) and with the label
//! settings (`LabelSettings`: whether there are labels, their language and
//! fallback), which `set_parse_settings` changes while the workers run:
//! each takes the new ones before its next tile, and every tile lands with
//! the revision of the settings it was parsed with, so the render thread
//! can tell a tile of the old settings from one of the new. The bytes come
//! from the same cache and archive whatever the settings: only the parse
//! is done again.
//!
//! The overview of the globe, when the host ships one, is laid into the
//! tiles of the zooms it covers as they are read (`lay_overview`, the web's
//! `OverviewTileSource`): after the disk cache, which keeps the map's tiles
//! as the archive served them, so a new overview needs no new cache.
//!
//! With labels on, the parse lays each tile's labels out into its arena
//! (`tile_parse::prepared_labels`), the text the atlases can draw, as the
//! web's worker does.
//!
//! From zoom 11 on a tile carries the buildings and the models of its place
//! (`model_tile::building_tile::building_part`). The worker that parses the
//! ground parses them too and writes all of it where the GPU reads it, so a
//! tile lands whole and no frame waits on its megabytes. A tile the app gives
//! (`MapEngine::set_local_tiles`) takes the place of that part. The disk
//! keeps the tile's bytes, so neither the switch of the buildings nor a given
//! tile needs another file there.
//!
//! The workers run other work beside the map's tiles (`TileJobs`): the
//! ground relief's terrain tiles are fetched and decoded on them
//! (`relief::store::GroundReliefURLTerrainSource`), as the web's workers
//! load terrain beside the tiles, with the same disk cache.

use super::building_tiles::{self, ReadTile, Unmade};
use super::gpu::{GpuTile, TileMaker, label_runs};
use crate::labels::system_glyphs::{GlyphLease, SystemGlyphAtlas};
use crate::settings::ModelPartLimits;
use crate::versioned_tiles::local::{LocalTile, LocalTiles};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::JoinHandle;

use map_frame::planner::T;
use map_style::adaptation::{GlyphCoverage, TileLabelDecisions};
use map_style::style::default::ProtomapsBasemapMapStyle;
use map_style::style::{AnyMapStyle, MapStyleRuntime};
use map_style::support::{LabelFallbackPolicy, LabelLanguage};
use tile_parse::buildings::tile_parser::BuildingTileParser;
use tile_parse::options::TileParseOptions;
use tile_parse::parser::{PreparedTile, TileMvtParser};
use text_layout::TextLayout;

use super::archive::{Archive, ArchiveError};
use super::cache::DiskCache;
use super::source::TileSource;

/// A tile as `HashSet`s key it.
pub type TileKey = (i32, i32, i32);

pub fn key(tile: T) -> TileKey {
    (tile.z, tile.x, tile.y)
}

/// A parsed tile, ready to draw.
pub struct Prepared {
    pub tile: GpuTile,
    /// The tag of the tile the app gave for the buildings, `None` for the
    /// map tile's own (`LocalTile::tag`).
    pub given: Option<String>,
    /// The tile's hold of its names' glyphs in the system's atlas, its
    /// vertices already moved to them (`TileLoader::use_system_glyphs`).
    pub glyphs: Option<GlyphLease>,
    /// The pictures drawn into the atlas for this tile, and the seconds
    /// its glyphs took on the loader's thread, drawing included.
    pub glyphs_drawn: usize,
    pub glyph_seconds: f64,
}

pub enum Outcome {
    Ready(Box<Prepared>),
    /// The source has no such tile.
    Missing,
    Failed(ArchiveError),
}

/// The label settings a tile is parsed with (the npm package's
/// `labels.isEnabled`, `labels.language` and `labels.fallbackPolicy`):
/// baked into the prepared tiles, so a change parses them again.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LabelSettings {
    /// Whether the labels show (`labels.isEnabled`). Off, the label
    /// subsystems are skipped, and the tiles keep their text: on again
    /// shows it with nothing parsed. The loader's own copy is always on,
    /// so the switch is no reason to parse a tile again.
    pub is_enabled: bool,
    /// Whether the tiles carry their text at all (`labels.isPrepared`):
    /// off, the parse lays no text out, which loads a tile for less, and
    /// the map has no labels whatever `is_enabled` says.
    pub is_prepared: bool,
    /// The language the names are shown in: the file's, or the system's
    /// where the file names none.
    pub language: LabelLanguage,
    /// What a name shows when a feature has none in the language.
    pub fallback_policy: LabelFallbackPolicy,
}

/// The flattened ground (`tiles.groundFlattening`, the Swift
/// `GroundFlatteningSettings`): from a tile zoom on, a tile's ground fills
/// are one layer of triangles that overlap nowhere, cut to a grid, in
/// place of the layers a coarser tile stacks. Nothing of such a ground is
/// ordered in depth, which keeps the near ground whole with the camera in
/// the street and the tiles many screens wide.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroundFlatteningSettings {
    pub is_enabled: bool,
    /// The first tile zoom that is flattened, the tileset's deepest without one.
    pub from_tile_zoom: Option<i32>,
    /// The grid's cells a side, and those of the tile zooms that have their own.
    pub grid: i32,
    pub grid_by_tile_zoom: std::collections::BTreeMap<i32, i32>,
}

impl GroundFlatteningSettings {
    /// None of it: every tile keeps its layers.
    pub fn off() -> GroundFlatteningSettings {
        GroundFlatteningSettings { is_enabled: false, from_tile_zoom: None, grid: 16, grid_by_tile_zoom: Default::default() }
    }

    /// The grid of a tile of `tile_zoom`, inside the range a tile is cut
    /// to, so what is drawn over the ground takes its lines.
    pub fn grid_for_tile_zoom(&self, tile_zoom: i32) -> i32 {
        clamped_grid(self.grid_by_tile_zoom.get(&tile_zoom).copied().unwrap_or(self.grid))
    }
}

/// A grid's cells a side inside the range the parse cuts a tile to.
fn clamped_grid(cells: i32) -> i32 {
    let range = TileParseOptions::GROUND_FLATTENING_GRID_RANGE;
    cells.clamp(*range.start(), *range.end())
}

/// What the workers parse with: the style and the label settings.
#[derive(Debug, Clone, PartialEq)]
pub struct ParseSettings {
    /// The built-in style in the theme of the style file the map draws by.
    pub style: ProtomapsBasemapMapStyle,
    pub labels: LabelSettings,
    /// The most trees a tile stands, 0 for none: trees off, or no tree
    /// model to draw them with.
    pub trees_maximum_per_tile: i32,
    pub ground_flattening: GroundFlatteningSettings,
    /// The tile zoom the ground relief stands from while it is on
    /// (`relief::settings::ground_relief_tile_zoom` of the deepest zoom
    /// there is), `None` off: from there the ground is flattened whatever
    /// the flattening's own settings, and its roads and lines take a vertex
    /// at every crossing of the grid, to rise with the terrain.
    pub ground_relief_tile_zoom: Option<i32>,
    /// The limits of a tile's repeated parts where the map draws buildings
    /// (`buildingTiles` names a source), `None` where it draws none: the
    /// tiles then carry neither buildings nor models.
    pub buildings: Option<ModelPartLimits>,
    /// The deepest zoom whose tiles are ground, for an archive that goes on
    /// with building tiles alone (`MapSettings::deepest_ground_zoom`), `None`
    /// for a source whose every zoom is.
    pub deepest_ground_zoom: Option<i32>,
}

impl ParseSettings {
    /// Whether a tile parsed with `other` is the one these settings make:
    /// the styles may differ in colours, which the frame reads from its
    /// palette, and in nothing else. The limits of a frame's parts are no
    /// part of a tile.
    pub fn prepare_alike(&self, other: &ParseSettings) -> bool {
        // The same style is told without making its palettes.
        let recoloured = ParseSettings { style: self.style.clone(), buildings: self.buildings, ..other.clone() };
        let parts = |settings: &ParseSettings| settings.buildings.map(|limits| limits.of_a_tile());
        *self == recoloured && parts(self) == parts(other) && styles_prepare_alike(&self.style, &other.style)
    }
}

/// Whether the tiles made in one style draw in the other as they are
/// (`AnyMapStyle::prepares_tiles_alike`), as the day's do in the night.
pub fn styles_prepare_alike(a: &ProtomapsBasemapMapStyle, b: &ProtomapsBasemapMapStyle) -> bool {
    a == b || AnyMapStyle::new(a).prepares_tiles_alike(&AnyMapStyle::new(b))
}

pub struct Landed {
    pub tile: T,
    pub outcome: Outcome,
    /// The revision of the settings it was parsed with (`TileLoader::style_revision`).
    pub style_revision: u64,
    /// How long the worker spent on it, read and parse, in seconds.
    pub seconds: f64,
}

/// Work for the tile workers beside the map's tiles (`TileJobs::run`),
/// given the disk cache the map's tiles are kept in, when there is one.
pub type TileJob = Box<dyn FnOnce(Option<&DiskCache>) + Send>;

/// How much the loader does at once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoaderLimits {
    /// The tiles parsed at once: the workers.
    pub parses: usize,
    /// The tiles fetched from the source at once: the fetchers.
    pub fetches: usize,
    /// The tiles that may wait to be taken, the most needed kept: the frame asks for the others again.
    pub waiting: usize,
}

/// A tile's bytes from the source, to be parsed.
struct Fetched {
    tile: T,
    mvt: Vec<u8>,
    /// How long the fetch took, in seconds.
    seconds: f64,
}

struct Queue {
    /// The tiles wanted and not taken yet, most needed first.
    wanted: VecDeque<T>,
    /// Where each tile stands in the last `want`: the lower, the more needed.
    order: HashMap<TileKey, usize>,
    /// The tiles a thread is on, or that wait for one between the stages.
    taken: HashSet<TileKey>,
    /// The taken tiles the disk has not, waiting for a fetcher.
    missed: Vec<T>,
    /// The taken tiles fetched, waiting for a worker.
    fetched: Vec<Fetched>,
    /// The jobs not taken yet, in the order they were given, and how many a worker is on.
    jobs: VecDeque<TileJob>,
    jobs_running: usize,
    stop: bool,
}

impl Queue {
    fn new() -> Queue {
        Queue { wanted: VecDeque::new(), order: HashMap::new(), taken: HashSet::new(), missed: Vec::new(), fetched: Vec::new(), jobs: VecDeque::new(), jobs_running: 0, stop: false }
    }

    /// Where a tile stands in the last `want`, last for one it left out.
    fn rank(&self, tile: T) -> usize {
        self.order.get(&key(tile)).copied().unwrap_or(usize::MAX)
    }

    /// The most needed of some tiles, by its place among them, with its rank.
    fn most_needed(&self, tiles: impl Iterator<Item = T>) -> Option<(usize, usize)> {
        tiles.enumerate().map(|(index, tile)| (index, self.rank(tile))).min_by_key(|&(_, rank)| rank)
    }

    /// Takes the tiles of a new frame, most needed first, `waiting` of them
    /// at the most. What is between two stages and no longer wanted is let
    /// go of, as the web's loader does: a fast pan over a cold ground does
    /// not fetch every tile it saw for a frame.
    fn want(&mut self, tiles: impl IntoIterator<Item = T>, waiting: usize) {
        let tiles: Vec<T> = tiles.into_iter().collect();
        self.order = tiles.iter().enumerate().map(|(index, tile)| (key(*tile), index)).collect();
        let (order, taken) = (&self.order, &mut self.taken);
        let mut keeps = |tile: T| order.contains_key(&key(tile)) || !taken.remove(&key(tile));
        self.missed.retain(|tile| keeps(*tile));
        self.fetched.retain(|fetched| keeps(fetched.tile));
        self.wanted = tiles.into_iter().filter(|tile| !self.taken.contains(&key(*tile))).take(waiting).collect();
    }

    /// What a worker takes next: a job while the map's tiles leave it room
    /// (they keep all but `job_workers`), else the most needed of the tiles
    /// fetched and the first one wanted.
    fn next_work(&mut self, job_workers: usize) -> Option<Work> {
        if (self.wanted.is_empty() && self.fetched.is_empty() || self.jobs_running < job_workers)
            && let Some(job) = self.jobs.pop_front()
        {
            self.jobs_running += 1;
            return Some(Work::Job(job));
        }
        let first_wanted = self.wanted.front().map(|tile| self.rank(*tile));
        if let Some((index, rank)) = self.most_needed(self.fetched.iter().map(|fetched| fetched.tile))
            && first_wanted.is_none_or(|first| rank <= first)
        {
            return Some(Work::Fetched(self.fetched.swap_remove(index)));
        }
        self.take_wanted().map(Work::Tile)
    }

    /// What a fetcher takes next: the most needed tile the disk has not, or
    /// the first one wanted, which nobody has looked for on the disk yet.
    fn next_fetch(&mut self) -> Option<Fetch> {
        if let Some((index, _)) = self.most_needed(self.missed.iter().copied()) {
            return Some(Fetch::Missed(self.missed.swap_remove(index)));
        }
        self.take_wanted().map(Fetch::Unread)
    }

    fn take_wanted(&mut self) -> Option<T> {
        let tile = self.wanted.pop_front()?;
        self.taken.insert(key(tile));
        Some(tile)
    }
}

/// What a worker takes next.
enum Work {
    Tile(T),
    Fetched(Fetched),
    Job(TileJob),
}

/// What a fetcher takes next.
enum Fetch {
    /// A tile the disk has not.
    Missed(T),
    /// A tile not looked for on the disk yet.
    Unread(T),
}

struct Shared {
    queue: Mutex<Queue>,
    /// Wakes the workers, and the fetchers.
    wake: Condvar,
    wake_fetchers: Condvar,
    /// The most tiles that wait to be taken (`LoaderLimits::waiting`).
    waiting: usize,
    source: TileSource,
    /// The overview laid into the tiles of its zooms (`TileSettings::overview_archive`).
    overview: Option<Archive>,
    /// Whether an unreadable overview was logged: once, then the map draws without it.
    overview_warned: std::sync::Once,
    cache: Option<DiskCache>,
    /// Whether the cache was checked against the archive's version, once its header was read.
    cache_checked: std::sync::Once,
    /// The building tiles the app gave the map.
    local: LocalTiles,
    /// The settings the workers parse with, with their revision, bumped at each change.
    settings: Mutex<(u64, ParseSettings)>,
    /// The layout the labels are set with, `None` when they cannot be laid
    /// out: the host shipped no images for them.
    labels: Option<Arc<TextLayout>>,
    /// What the workers touch of the GPU. Taken away when the loader goes,
    /// so a worker still in the middle of a fetch holds nothing of it.
    gpu: RwLock<Option<LoaderGpu>>,
    /// Whether the loader was made with a GPU: one made without one
    /// (`TileLoader::without_gpu`) lands its map tiles as failed.
    has_gpu: bool,
    /// The workers the jobs may take while map tiles wait: half of them, one at least.
    job_workers: usize,
    /// Tiles sent and not taken by `landed` yet: counted before a worker
    /// lets go of its tile, so `is_busy` never misses one in between.
    unclaimed: AtomicUsize,
    /// Whether an archive's header is still to be read, which tells the
    /// map how deep its tiles go: `is_busy` until then.
    reads_header: AtomicBool,
}

struct LoaderGpu {
    /// Writes a parsed tile where the GPU reads it, on the worker's thread.
    maker: TileMaker,
    /// The atlas of the system's glyphs, when the text is drawn with the
    /// host's fonts: a worker has each parsed tile's glyphs drawn into it.
    glyphs: Option<SystemGlyphAtlas>,
}

pub struct TileLoader {
    shared: Arc<Shared>,
    landed: Receiver<Landed>,
    workers: Vec<JoinHandle<()>>,
}

/// The parser a worker parses with: the built-in style in the settings'
/// palette, with the labels `labels` can set (the baked atlases' Latin and
/// Cyrillic, or every script of the system's fonts) in the settings'
/// language when there is a layout and the settings say, the ground
/// flattened as they say, or from the relief's tile zoom with the relief on.
/// The trees stand from `tile_parse::trees::COARSEST_ZOOM`, as many a tile as the settings say,
/// and a tile coarser than `deepest_zoom`, the tileset's deepest, keeps them
/// by quarters. Its buildings from zoom 11 on are parsed apart, of the same
/// bytes (`building_tiles::read`).
fn parser(settings: &ParseSettings, text: Option<&Arc<TextLayout>>, deepest_zoom: i32) -> TileMvtParser {
    let text = text.filter(|_| settings.labels.is_prepared);
    let labels = text.is_some();
    let runtime = MapStyleRuntime::new(&AnyMapStyle::new(&settings.style));
    let coverage = text.map_or_else(|| GlyphCoverage::new([]), |text| text.source().glyph_coverage());
    let decisions = TileLabelDecisions::new(runtime.style.as_ref(), coverage, &settings.labels.language, settings.labels.fallback_policy);
    let flattening = &settings.ground_flattening;
    let options = TileParseOptions {
        deepest_source_zoom: Some(deepest_zoom),
        // Without a zoom of its own the flattening is the deepest tiles': the ones the camera stands among.
        // On the relief the ground rises from the relief's zoom, which a tileset stopping short of it flattens from its deepest.
        ground_flattening_from_tile_zoom: match settings.ground_relief_tile_zoom {
            Some(zoom) => Some(zoom.min(deepest_zoom)),
            None => flattening.is_enabled.then(|| flattening.from_tile_zoom.unwrap_or(deepest_zoom)),
        },
        ground_relief_enabled: settings.ground_relief_tile_zoom.is_some(),
        ground_flattening_grid: clamped_grid(flattening.grid),
        ground_flattening_grid_by_tile_zoom: flattening.grid_by_tile_zoom.iter().map(|(&zoom, &grid)| (zoom, clamped_grid(grid))).collect(),
        tree_minimum_source_zoom: (settings.trees_maximum_per_tile > 0).then_some(tile_parse::trees::COARSEST_ZOOM),
        tree_maximum_per_tile: settings.trees_maximum_per_tile.max(0),
        buildings_enabled: settings.buildings.is_some(),
        ..TileParseOptions::basic(labels)
    };
    TileMvtParser::with_text_layout(runtime, decisions, options, text.cloned().unwrap_or_else(text_layout::bundled))
}

/// The tileset's deepest zoom: the source's, an archive's once its header is
/// read, the tiles service's until then (a tile read from the disk cache
/// reads no header). An archive that goes on with building tiles alone ends
/// where its ground does.
fn deepest_zoom(shared: &Shared, settings: &ParseSettings) -> i32 {
    let deepest = shared.source.max_zoom().map_or(super::buildings::PROVISIONAL_DEEPEST_ZOOM, i32::from);
    settings.deepest_ground_zoom.map_or(deepest, |ground| deepest.min(ground))
}

/// The style's label opacity by zoom, which the label drawers read at frame time.
pub fn label_opacity(style: &ProtomapsBasemapMapStyle) -> map_style::style::LabelOpacity {
    style.theme.label_opacity.clone()
}

/// The style's colours of each kind of tree, in the kinds' order (`TreeKind::ALL`).
pub fn tree_palettes(style: &ProtomapsBasemapMapStyle) -> [map_style::style::TreePalette; map_style::style::TreeKind::ALL.len()] {
    map_style::style::TreeKind::ALL.map(|kind| style.theme.tree_palette(kind))
}

/// The tile's address, `None` for one no source has.
fn address(tile: T) -> Option<(u8, u32, u32)> {
    Some((u8::try_from(tile.z).ok()?, u32::try_from(tile.x).ok()?, u32::try_from(tile.y).ok()?))
}

/// The tile's bytes from the disk cache.
fn cached(shared: &Shared, tile: T) -> Option<Vec<u8>> {
    shared.cache.as_ref()?.get(tile)
}

/// The tile's bytes from the source, kept on the disk, or what became of it instead.
fn fetch(shared: &Shared, tile: T) -> Result<Vec<u8>, Outcome> {
    let (z, x, y) = address(tile).ok_or(Outcome::Missing)?;
    match shared.source.tile(z, x, y) {
        Ok(Some(bytes)) => {
            if let Some(cache) = &shared.cache {
                // The header is read now: a cache of an older upload is emptied before it is written to.
                shared.cache_checked.call_once(|| cache.check_version(&shared.source.version()));
                cache.put(tile, &bytes);
            }
            Ok(bytes)
        }
        Ok(None) => Err(Outcome::Missing),
        Err(error) => Err(Outcome::Failed(error)),
    }
}

/// The tile parsed from its bytes, or what became of it instead.
fn parse(shared: &Shared, parsers: &Parsers, tile: T, mvt: Vec<u8>) -> Result<Parsed, Outcome> {
    let (z, x, y) = address(tile).ok_or(Outcome::Missing)?;
    let mvt = lay_overview(shared, z, x, y, mvt);
    let ground = parsers.ground.parse(tile.into(), &mvt).map_err(|error| Outcome::Failed(ArchiveError::Unreadable(format!("{error:?}"))))?;
    let limits = parsers.buildings.as_ref().filter(|_| tile.z >= tile_parse::buildings::COARSEST_ZOOM);
    let Some((parser, limits)) = limits else {
        return Ok(Parsed { ground, buildings: None, given: None });
    };
    let given = shared.local.tile(tile);
    let buildings = match &given {
        Some(given) => building_tiles::read(parser, tile, &given.bytes, limits),
        None => model_tile::building_tile::building_part(&mvt, tile_parse::buildings::LAYER_NAME)
            .map_err(|error| error.to_string())
            .and_then(|part| building_tiles::read(parser, tile, &part, limits)),
    };
    let buildings = buildings
        .inspect_err(|error| log::warn!("the buildings of tile {z}/{x}/{y} cannot be read ({error}). Its ground is drawn without them and without its models."))
        .ok();
    Ok(Parsed { ground, buildings, given: given.map(|given: LocalTile| given.tag) })
}

/// What a worker parses with, made again as the settings change.
struct Parsers {
    ground: TileMvtParser,
    /// The buildings' parser and the limits of a tile's parts, `None` on a map without buildings.
    buildings: Option<(BuildingTileParser, ModelPartLimits)>,
}

impl Parsers {
    fn new(settings: &ParseSettings, text: Option<&Arc<TextLayout>>, deepest_zoom: i32) -> Parsers {
        Parsers { ground: parser(settings, text, deepest_zoom), buildings: settings.buildings.map(|limits| (building_tiles::parser(&settings.style), limits)) }
    }
}

/// A tile parsed, before the GPU has any of it.
struct Parsed {
    ground: PreparedTile,
    /// Its buildings and models, `None` where it has none or they cannot be read.
    buildings: Option<ReadTile>,
    /// The tag of the tile the app gave for them.
    given: Option<String>,
}

/// Hands a tile over to the render thread and lets go of it: false when nobody is there to take it.
fn land(shared: &Shared, sender: &Sender<Landed>, landed: Landed) -> bool {
    let tile = key(landed.tile);
    shared.unclaimed.fetch_add(1, Ordering::SeqCst);
    let sent = sender.send(landed).is_ok();
    shared.queue.lock().expect("not poisoned").taken.remove(&tile);
    sent
}

/// A parsed tile made one the GPU draws, its glyphs in the atlas.
fn prepare(gpu: &LoaderGpu, tile: T, parsed: Parsed) -> Outcome {
    let Parsed { ground: mut parsed, buildings, given } = parsed;
    let (mut glyphs, mut glyphs_drawn, mut glyph_seconds) = (None, 0, 0.0);
    if let Some(atlas) = &gpu.glyphs
        && let Ok(runs) = label_runs(&parsed.meta)
    {
        let started = std::time::Instant::now();
        let (lease, drawn) = atlas.place(&mut parsed.arena, &runs);
        glyphs = Some(lease);
        glyphs_drawn = drawn;
        glyph_seconds = started.elapsed().as_secs_f64();
    }
    let buildings = match buildings.map(|read| gpu.maker.buildings.contents(tile, read)).transpose() {
        Ok(buildings) => buildings.flatten(),
        Err(Unmade::Unreadable(why)) => {
            log::warn!("the buildings of tile {}/{}/{} cannot be read ({why}). Its ground is drawn without them and without its models.", tile.z, tile.x, tile.y);
            None
        }
        // The tile is one: without memory for its buildings it is asked for again whole.
        Err(Unmade::NoMemory(why)) => return Outcome::Failed(ArchiveError::Unreadable(why)),
    };
    match gpu.maker.make(&parsed.arena, parsed.meta, buildings) {
        Ok(tile) => Outcome::Ready(Box::new(Prepared { tile, given, glyphs, glyphs_drawn, glyph_seconds })),
        Err(why) => Outcome::Failed(ArchiveError::Unreadable(why.0)),
    }
}

/// The map tile with the overview's layers laid in, when the overview has
/// the tile: the two messages one after the other, which is one tile with
/// both tiles' layers, since an MVT tile is a run of `layer` fields. The
/// map tile alone past the overview's zooms (its archive has none there),
/// where it carries no tile (open ocean), and when it cannot be read,
/// which is logged once. Nothing here knows what a layer means: the style
/// reads them by name.
fn lay_overview(shared: &Shared, z: u8, x: u32, y: u32, mvt: Vec<u8>) -> Vec<u8> {
    let Some(overview) = &shared.overview else {
        return mvt;
    };
    match overview.tile(z, x, y) {
        Ok(Some(bytes)) => merge_tiles(mvt, &bytes),
        Ok(None) => mvt,
        Err(error) => {
            shared.overview_warned.call_once(|| log::warn!("the overview archive cannot be read ({error}): the overview zooms draw the tiles' own land cover"));
            mvt
        }
    }
}

/// Two MVT tiles as one: `map`'s bytes, then `overview`'s.
pub fn merge_tiles(mut map: Vec<u8>, overview: &[u8]) -> Vec<u8> {
    map.extend_from_slice(overview);
    map
}

/// A fetcher: brings the tiles the disk has not from the source, and hands their bytes to the workers.
fn fetch_tiles(shared: Arc<Shared>, landed: Sender<Landed>) {
    loop {
        let next = {
            let mut queue = shared.queue.lock().expect("not poisoned");
            loop {
                if queue.stop {
                    return;
                }
                if let Some(next) = queue.next_fetch() {
                    break next;
                }
                queue = shared.wake_fetchers.wait(queue).expect("not poisoned");
            }
        };
        let started = std::time::Instant::now();
        let (tile, bytes) = match next {
            Fetch::Missed(tile) => (tile, None),
            Fetch::Unread(tile) => (tile, cached(&shared, tile)),
        };
        let fetched = bytes.map_or_else(|| fetch(&shared, tile), Ok);
        let seconds = started.elapsed().as_secs_f64();
        match fetched {
            Ok(mvt) => {
                shared.queue.lock().expect("not poisoned").fetched.push(Fetched { tile, mvt, seconds });
                shared.wake.notify_one();
            }
            Err(outcome) => {
                let style_revision = shared.settings.lock().expect("not poisoned").0;
                if !land(&shared, &landed, Landed { tile, outcome, style_revision, seconds }) {
                    return;
                }
            }
        }
    }
}

/// A worker: parses the tiles, and runs the jobs beside them.
fn work(shared: Arc<Shared>, landed: Sender<Landed>) {
    let (mut revision, mut settings) = shared.settings.lock().expect("not poisoned").clone();
    let mut deepest = deepest_zoom(&shared, &settings);
    let mut parsers = Parsers::new(&settings, shared.labels.as_ref(), deepest);
    loop {
        let work = {
            let mut queue = shared.queue.lock().expect("not poisoned");
            loop {
                if queue.stop {
                    return;
                }
                if let Some(work) = queue.next_work(shared.job_workers) {
                    break work;
                }
                queue = shared.wake.wait(queue).expect("not poisoned");
            }
        };
        let mut started = std::time::Instant::now();
        let (tile, mvt, fetch_seconds) = match work {
            Work::Fetched(fetched) => (fetched.tile, fetched.mvt, fetched.seconds),
            Work::Tile(tile) => match cached(&shared, tile) {
                Some(mvt) => (tile, mvt, 0.0),
                None => {
                    shared.queue.lock().expect("not poisoned").missed.push(tile);
                    shared.wake_fetchers.notify_one();
                    continue;
                }
            },
            Work::Job(job) => {
                job(shared.cache.as_ref());
                shared.queue.lock().expect("not poisoned").jobs_running -= 1;
                continue;
            }
        };
        // The settings changed since the last tile, or the archive's header
        // told its deepest zoom: this one is parsed with the new ones.
        let current = shared.settings.lock().expect("not poisoned").0;
        if current != revision || deepest_zoom(&shared, &settings) != deepest {
            (revision, settings) = shared.settings.lock().expect("not poisoned").clone();
            deepest = deepest_zoom(&shared, &settings);
            parsers = Parsers::new(&settings, shared.labels.as_ref(), deepest);
            started = std::time::Instant::now();
        }
        let parsed = parse(&shared, &parsers, tile, mvt);
        // Held until the tile is the loader's: it goes with the loader, not with this thread.
        let gpu = shared.gpu.read().expect("not poisoned");
        let outcome = match (gpu.as_ref(), parsed) {
            (_, Err(outcome)) => outcome,
            (Some(gpu), Ok(parsed)) => prepare(gpu, tile, parsed),
            (None, Ok(_)) if shared.has_gpu => return,
            (None, Ok(_)) => Outcome::Failed(ArchiveError::Unreadable("a loader without a GPU makes no tiles".to_owned())),
        };
        if !land(&shared, &landed, Landed { tile, outcome, style_revision: revision, seconds: fetch_seconds + started.elapsed().as_secs_f64() }) {
            return;
        }
    }
}

impl TileLoader {
    /// A loader over a tile source, with the overview laid in and a disk cache
    /// when there are, doing as much at once as `limits`, made for the GPU by `maker`, parsing with `settings`, the
    /// labels set with `labels` when there is a layout (their images are
    /// there) and the settings say.
    #[allow(clippy::too_many_arguments)]
    pub fn new(source: TileSource, overview: Option<Archive>, cache: Option<DiskCache>, limits: LoaderLimits, settings: ParseSettings, labels: Option<Arc<TextLayout>>, maker: TileMaker) -> TileLoader {
        TileLoader::start(source, overview, cache, limits, settings, labels, Some(maker))
    }

    /// A loader with nothing of the GPU, for its jobs (`jobs`) where there
    /// is no device, as in a test of the terrain's loads: a map tile asked
    /// of it is read and parsed, and lands as failed.
    pub fn without_gpu(source: TileSource, cache: Option<DiskCache>, threads: usize, settings: ParseSettings) -> TileLoader {
        TileLoader::start(source, None, cache, LoaderLimits { parses: threads, fetches: threads, waiting: usize::MAX }, settings, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn start(source: TileSource, overview: Option<Archive>, cache: Option<DiskCache>, limits: LoaderLimits, settings: ParseSettings, labels: Option<Arc<TextLayout>>, maker: Option<TileMaker>) -> TileLoader {
        let threads = limits.parses.max(1);
        let shared = Arc::new(Shared {
            queue: Mutex::new(Queue::new()),
            wake: Condvar::new(),
            wake_fetchers: Condvar::new(),
            waiting: limits.waiting.max(1),
            source,
            overview,
            overview_warned: std::sync::Once::new(),
            cache,
            cache_checked: std::sync::Once::new(),
            local: LocalTiles::default(),
            settings: Mutex::new((0, settings)),
            labels,
            has_gpu: maker.is_some(),
            gpu: RwLock::new(maker.map(|maker| LoaderGpu { maker, glyphs: None })),
            job_workers: (threads / 2).max(1),
            unclaimed: AtomicUsize::new(0),
            reads_header: AtomicBool::new(false),
        });
        // Read at once, and not with the first tile fetched: with every tile
        // in the disk cache none is. A header that cannot be read is read
        // again with the next tile.
        if matches!(shared.source, TileSource::Archive(_)) {
            shared.reads_header.store(true, Ordering::SeqCst);
            let reader = Arc::downgrade(&shared);
            shared.queue.lock().expect("not poisoned").jobs.push_back(Box::new(move |_| {
                let Some(shared) = reader.upgrade() else { return };
                if let TileSource::Archive(archive) = &shared.source
                    && let Err(why) = archive.open()
                {
                    log::warn!("the tile archive's header cannot be read: {why}");
                }
                shared.reads_header.store(false, Ordering::SeqCst);
            }));
        }
        let (sender, landed) = channel();
        let start = |name: String, run: fn(Arc<Shared>, Sender<Landed>)| {
            let (shared, sender) = (shared.clone(), sender.clone());
            std::thread::Builder::new().name(name).spawn(move || run(shared, sender)).expect("a thread")
        };
        let parsing = (0..threads).map(|index| start(format!("tile loader {index}"), work));
        let fetching = (0..limits.fetches.max(1)).map(|index| start(format!("tile fetcher {index}"), fetch_tiles));
        let workers = parsing.chain(fetching).collect();
        TileLoader { shared, landed, workers }
    }

    /// Has the workers hold and draw each parsed tile's glyphs in the
    /// system's atlas. Said once, before the first tile is asked for.
    pub fn use_system_glyphs(&self, atlas: SystemGlyphAtlas) {
        if let Some(gpu) = self.shared.gpu.write().expect("not poisoned").as_mut() {
            gpu.glyphs = Some(atlas);
        }
    }

    /// The threads a device's loader runs on, `most` at the most: one core is left to the render thread.
    pub fn default_threads(most: usize) -> usize {
        std::thread::available_parallelism().map_or(2, |cores| cores.get().saturating_sub(1)).clamp(1, most.max(1))
    }

    /// The tiles to load, most needed first. Replaces what was wanted
    /// before: a tile the camera has left is dropped before a thread takes
    /// it, and between the fetch and the parse. The tiles a thread is on
    /// already are left out.
    pub fn want(&self, tiles: impl IntoIterator<Item = T>) {
        let mut queue = self.shared.queue.lock().expect("not poisoned");
        queue.want(tiles, self.shared.waiting);
        if !queue.wanted.is_empty() {
            self.shared.wake.notify_all();
            self.shared.wake_fetchers.notify_all();
        }
    }

    /// Parses from now on with `settings`: a worker takes them before its
    /// next tile, and the tiles on their way land with the old revision.
    /// What was wanted is dropped: the render thread asks again, with the
    /// new settings. Returns the new revision, the same one when the
    /// settings are, or make the same tiles (`ParseSettings::prepare_alike`):
    /// the tiles held and on their way are then as good as new ones.
    pub fn set_parse_settings(&self, settings: ParseSettings) -> u64 {
        let mut current = self.shared.settings.lock().expect("not poisoned");
        if current.1.prepare_alike(&settings) {
            current.1 = settings;
        } else {
            *current = (current.0 + 1, settings);
            self.shared.queue.lock().expect("not poisoned").wanted.clear();
        }
        current.0
    }

    /// The settings the tiles are parsed with now.
    pub fn parse_settings(&self) -> ParseSettings {
        self.shared.settings.lock().expect("not poisoned").1.clone()
    }

    /// The revision of the settings the tiles are parsed with now.
    pub fn style_revision(&self) -> u64 {
        self.shared.settings.lock().expect("not poisoned").0
    }

    /// Whether the tile is on its way: a thread is on it, or it waits between two stages.
    pub fn is_loading(&self, tile: T) -> bool {
        self.shared.queue.lock().expect("not poisoned").taken.contains(&key(tile))
    }

    /// How many tiles are wanted or on their way, and not in yet.
    pub fn pending(&self) -> usize {
        let queue = self.shared.queue.lock().expect("not poisoned");
        queue.wanted.len() + queue.taken.len()
    }

    /// Whether anything is wanted, on its way, or landed and not taken by
    /// `landed` yet, or an archive's header is being read: a host that draws again while this says so takes in
    /// every tile, the last one too.
    pub fn is_busy(&self) -> bool {
        if self.shared.reads_header.load(Ordering::SeqCst) {
            return true;
        }
        {
            let queue = self.shared.queue.lock().expect("not poisoned");
            if !queue.wanted.is_empty() || !queue.taken.is_empty() {
                return true;
            }
        }
        // A worker counts its tile before it lets go of it: with nothing taken, every sent tile is counted here.
        self.shared.unclaimed.load(Ordering::SeqCst) > 0
    }

    /// The tiles that landed since the last call.
    pub fn landed(&self) -> Vec<Landed> {
        let landed: Vec<Landed> = self.landed.try_iter().collect();
        self.shared.unclaimed.fetch_sub(landed.len(), Ordering::SeqCst);
        landed
    }

    /// The source's deepest zoom of ground: an archive's once a worker has read its header.
    pub fn max_zoom(&self) -> Option<u8> {
        let deepest = self.shared.source.max_zoom()?;
        let ground = self.shared.settings.lock().expect("not poisoned").1.deepest_ground_zoom;
        Some(ground.and_then(|ground| u8::try_from(ground).ok()).map_or(deepest, |ground| deepest.min(ground)))
    }

    /// The building tiles the app gives the map, which the workers read in
    /// place of what the map's tiles carry.
    pub fn local_tiles(&self) -> &LocalTiles {
        &self.shared.local
    }

    /// The tag of the tile the app gave for a tile's buildings, as a tile
    /// parsed now would land with it (`Prepared::given`).
    pub fn given_tag(&self, tile: T) -> Option<String> {
        let carries = tile.z >= tile_parse::buildings::COARSEST_ZOOM && self.shared.settings.lock().expect("not poisoned").1.buildings.is_some();
        carries.then(|| self.shared.local.tile(tile)).flatten().map(|given| given.tag)
    }

    /// What hands the workers jobs beside the map's tiles.
    pub fn jobs(&self) -> TileJobs {
        TileJobs { shared: self.shared.clone() }
    }
}

/// Hands the tile workers jobs beside the map's tiles: kept by what runs
/// work on them (the relief's terrain source), apart from the loader. A job
/// given once the loader has gone is never run.
#[derive(Clone)]
pub struct TileJobs {
    shared: Arc<Shared>,
}

impl TileJobs {
    /// Runs `job` on a worker, after the jobs given before it. The jobs
    /// take half the workers while map tiles wait, all of them while none do.
    pub fn run(&self, job: TileJob) {
        let mut queue = self.shared.queue.lock().expect("not poisoned");
        if queue.stop {
            return;
        }
        queue.jobs.push_back(job);
        self.shared.wake.notify_one();
    }

    /// The jobs given and not done yet.
    pub fn pending(&self) -> usize {
        let queue = self.shared.queue.lock().expect("not poisoned");
        queue.jobs.len() + queue.jobs_running
    }
}

impl Drop for TileLoader {
    fn drop(&mut self) {
        {
            let mut queue = self.shared.queue.lock().expect("not poisoned");
            queue.stop = true;
            queue.wanted.clear();
            queue.missed.clear();
            queue.fetched.clear();
            queue.jobs.clear();
        }
        self.shared.wake.notify_all();
        self.shared.wake_fetchers.notify_all();
        // Waits for a tile being made, and leaves the ones after it nothing to be made with.
        *self.shared.gpu.write().expect("not poisoned") = None;
        // A worker in the middle of a fetch finishes it first: the threads are let go, not waited for.
        self.workers.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_draws_take_the_grid_the_tile_was_cut_to() {
        let flattening = GroundFlatteningSettings { grid: 0, grid_by_tile_zoom: [(12, 128), (13, 512), (14, 1000)].into(), ..GroundFlatteningSettings::off() };
        assert_eq!([11, 12, 13, 14].map(|zoom| flattening.grid_for_tile_zoom(zoom)), [1, 128, 512, 512]);
    }

    /// The shipped night draws from the day's tiles, so the switch between
    /// them asks for none. What a tile bakes makes other tiles.
    #[test]
    fn the_night_is_parsed_as_the_day_and_another_bake_is_not() {
        let of = |settings: crate::settings::MapSettings| ParseSettings {
            style: settings.style,
            labels: settings.labels,
            trees_maximum_per_tile: 0,
            ground_flattening: settings.ground_flattening,
            ground_relief_tile_zoom: None,
            buildings: Some(settings.building_tiles.part_limits),
            deepest_ground_zoom: None,
        };
        let (day, night) = (of(crate::settings::MapSettings::day("en")), of(crate::settings::MapSettings::night("en")));
        assert_ne!(day, night);
        assert!(day.prepare_alike(&night) && night.prepare_alike(&day));
        let mut toned = day.clone();
        toned.style.theme.features.building_tones = !toned.style.theme.features.building_tones;
        assert!(!day.prepare_alike(&toned));
        assert!(!day.prepare_alike(&ParseSettings { trees_maximum_per_tile: 5, ..night.clone() }), "another setting of the parse beside the colours");
        assert!(!day.prepare_alike(&ParseSettings { buildings: None, ..night.clone() }), "the buildings off");
        let limited = |change: fn(&mut ModelPartLimits)| {
            let mut limits = night.buildings.expect("the shipped limits");
            change(&mut limits);
            ParseSettings { buildings: Some(limits), ..night.clone() }
        };
        assert!(day.prepare_alike(&limited(|limits| limits.frame_placements += 1)), "a frame's limits bake nothing");
        assert!(!day.prepare_alike(&limited(|limits| limits.tile_placements += 1)));
    }

    fn tile(x: i32) -> T {
        T { x, y: 0, z: 14 }
    }

    /// The queue keeps the most needed of what may wait, and a tile left between two stages goes with the demand for it.
    #[test]
    fn what_waits_is_bounded_and_goes_with_the_demand() {
        let mut queue = Queue::new();
        queue.want([tile(1), tile(2), tile(3), tile(4)], 3);
        assert_eq!(queue.wanted, [tile(1), tile(2), tile(3)]);
        for _ in 0..2 {
            let Some(Work::Tile(missed)) = queue.next_work(1) else { panic!("a tile") };
            queue.missed.push(missed);
        }
        let Some(Fetch::Missed(first)) = queue.next_fetch() else { panic!("a missed tile") };
        assert_eq!(first, tile(1));
        queue.fetched.push(Fetched { tile: first, mvt: Vec::new(), seconds: 0.0 });
        // The camera left the first two: neither the fetched one nor the missed one is held.
        queue.want([tile(4), tile(3)], 3);
        assert!(queue.missed.is_empty() && queue.fetched.is_empty() && queue.taken.is_empty());
        assert_eq!(queue.wanted, [tile(4), tile(3)]);
    }

    /// Each stage takes the tile the last frame put first, not the first to come.
    #[test]
    fn the_most_needed_tile_goes_first_at_every_stage() {
        let mut queue = Queue::new();
        queue.want([tile(1), tile(2), tile(3)], 8);
        while let Some(tile) = queue.take_wanted() {
            queue.missed.push(tile);
        }
        queue.want([tile(3), tile(5), tile(2), tile(1)], 8);
        assert!(matches!(queue.next_fetch(), Some(Fetch::Missed(first)) if first == tile(3)));
        assert!(matches!(queue.next_fetch(), Some(Fetch::Missed(second)) if second == tile(2)));
        queue.fetched.push(Fetched { tile: tile(2), mvt: Vec::new(), seconds: 0.0 });
        assert!(matches!(queue.next_work(1), Some(Work::Tile(first)) if first == tile(5)), "wanted before the one fetched");
        assert!(matches!(queue.next_work(1), Some(Work::Fetched(fetched)) if fetched.tile == tile(2)));
        assert!(queue.next_work(1).is_none());
        assert!(matches!(queue.next_fetch(), Some(Fetch::Missed(last)) if last == tile(1)));
    }
}
