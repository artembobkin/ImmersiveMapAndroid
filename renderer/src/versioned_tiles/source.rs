// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Where the tiles of a layer come from: the disk cache, and behind it
//! tiles by address or one PMTiles archive (the Swift engine's
//! `VersionedTileSource`).
//!
//! An archive is read by the same client the map's is: the header and the
//! directory once, then one range request a tile. A tile the directory does
//! not list costs no request, which matters for a layer most of the map has
//! none of.
//!
//! Tiles by address are ones a CDN keeps close to whoever asks: a tile of a
//! zoom the layer has (`Kind::zooms`) is asked of its address, HTTP 204 is
//! a tile with nothing in it, and each tile is kept on disk with the ETag
//! it came with, under its own zoom, x and y: two tiles may share an ETag.
//! Asked again in a later session it is asked with that ETag
//! (`If-None-Match`), and HTTP 304 serves the copy on disk. A tile asked
//! once in a session is not asked again in it, and with no network the copy
//! on disk serves.
//!
//! A tile the layer holds already is asked for with the ETag it came with
//! (`HeldTile`), and neither the disk nor an earlier answer of the session
//! speaks for the source then: it is unchanged, or it comes anew. When the
//! source may have changed (`refresh`), what is known of it is forgotten,
//! and the disk stays.
//!
//! The disk keeps a tile inflated, as its source sent it. Nothing of how it
//! is drawn is in it, so another style reads the same copy. The tiles of an
//! archive are kept under the archive's URL and the ETag its host gives it.
//! An archive overwritten under one name changes its ETag: the tiles kept
//! under the old one are removed, and the map shows the new tiles with no
//! cache to clear. With no network the last ETag seen stands, so the tiles
//! on disk still serve.

use std::collections::HashSet;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use super::{Kind, Tile};
use crate::tiles::archive::{Archive, ArchiveError, ArchiveFile, ByteRanges, FileRanges, Held, HttpRanges};
use crate::tiles::source::{Conditional, TileAddresses};

/// The file that remembers the upload last seen, and the folder of a host that sends no ETag.
const CURRENT_FILE: &str = "current";
const UNVERSIONED: &str = "unversioned";
/// The folder of the tiles read by address, each kept with its own ETag.
const ADDRESSED: &str = "addressed";
/// The extension of the file that keeps a tile's ETag, beside the tile.
const ETAG_EXTENSION: &str = "etag";

/// Where a layer's tiles are.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Location {
    /// One PMTiles archive: an address, or a `file:` URL or an absolute
    /// path that reads it from disk (`ArchiveFile::of_location`).
    Archive(String),
    /// A tile by its address, a URL with `{z}`, `{x}` and `{y}` in it.
    Addresses(String),
}

impl Location {
    /// The source a style file's two settings name: the archive where there
    /// is one, else the tiles by address, else none. An empty text names nothing.
    pub fn named(archive_url: Option<String>, tile_url_template: Option<String>) -> Option<Location> {
        let named = |url: Option<String>| url.filter(|url| !url.is_empty());
        named(archive_url).map(Location::Archive).or_else(|| named(tile_url_template).map(Location::Addresses))
    }
}

/// What the source says of a tile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// The tile's bytes, inflated.
    Tile(Vec<u8>),
    /// The source has nothing in this tile.
    Missing,
    /// The source holds no tiles of this zoom at all.
    ZoomMissing,
}

/// A tile the layer holds, by the ETag it came with, `None` when the source sent none.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct HeldTile {
    pub etag: Option<String>,
}

/// The answer for a tile, with what the layer asks for it again by.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Answer {
    /// The tile's bytes, inflated, with the ETag they came with (the
    /// archive's for a tile of an archive). `confirmed` is false for a copy
    /// on disk the source could not be asked about.
    Tile { bytes: Vec<u8>, etag: Option<String>, confirmed: bool },
    /// The tile held is still the source's.
    Unchanged,
    Missing,
    ZoomMissing,
}

/// What reads a tile's bytes: the source, or what a test gives.
pub trait TileBytes: Send + Sync {
    fn tile(&self, tile: Tile) -> Result<Outcome, ArchiveError>;
    /// The tile, from the disk or the network, the network alone for a
    /// tile `held`: neither the disk nor an earlier answer of the session
    /// speaks for the source then.
    fn answer(&self, tile: Tile, _held: Option<&HeldTile>) -> Result<Answer, ArchiveError> {
        Ok(match self.tile(tile)? {
            Outcome::Tile(bytes) => Answer::Tile { bytes, etag: None, confirmed: true },
            Outcome::Missing => Answer::Missing,
            Outcome::ZoomMissing => Answer::ZoomMissing,
        })
    }
    /// The source may have changed: what is known of it is forgotten, the
    /// archive's directory and the tiles asked for, and the disk stays.
    fn refresh(&self) {}
    /// Drops a kept tile whose bytes turned out not to be a tile.
    fn discard(&self, _tile: Tile) {}
}

pub struct VersionedTileSource {
    kind: Kind,
    /// Makes the archive's client: again when the archive turns out to have been replaced.
    opens: Box<dyn Fn() -> Archive + Send + Sync>,
    archive: Mutex<Arc<Archive>>,
    /// Where the tiles are by address, `None` for an archive the tiles are read out of.
    addressed: Option<TileAddresses>,
    /// The tiles by address the host has answered for in this session: their copies on disk are the host's.
    confirmed: Mutex<HashSet<Tile>>,
    /// The folder of this archive's tiles on disk, a folder for each upload under it. `None` keeps nothing.
    folder: Option<PathBuf>,
    /// The folder's name of the upload in use.
    version: Mutex<String>,
    quota: u64,
    /// Trimmed once, by the first load.
    trims: std::sync::Once,
}

/// The name of an upload's folder: its ETag hashed, since an ETag is no file name.
fn version_name(etag: &str) -> String {
    if etag.is_empty() {
        return UNVERSIONED.to_owned();
    }
    let mut hasher = DefaultHasher::new();
    etag.hash(&mut hasher);
    format!("{:016x}", hasher.finish())
}

impl VersionedTileSource {
    /// The source of the tiles at `location`, every request carrying
    /// `headers`, keeping up to `quota` bytes of them under `cache_dir`, in
    /// a folder of the archive's URL or the addresses' template.
    pub fn new(kind: Kind, location: &Location, headers: &[(String, String)], cache_dir: Option<&Path>, quota: u64, clears: bool) -> VersionedTileSource {
        let (url, addressed) = match location {
            Location::Archive(url) => (url, None),
            Location::Addresses(template) => (template, Some(TileAddresses::new(template, u8::MAX, headers.to_vec()))),
        };
        let (location, headers_of) = (url.to_owned(), headers.to_vec());
        let file = ArchiveFile::of_location(url);
        let opens = move || {
            let ranges: Box<dyn ByteRanges> = match &file {
                Some(file) => Box::new(FileRanges::of(file.clone())),
                None => Box::new(HttpRanges::new(location.clone(), headers_of.clone())),
            };
            (kind.archive)(ranges)
        };
        VersionedTileSource::with(kind, Box::new(opens), url, addressed, cache_dir, quota, clears)
    }

    /// The same over whatever archive `opens` makes, which a test gives.
    pub fn with(kind: Kind, opens: Box<dyn Fn() -> Archive + Send + Sync>, identity: &str, addressed: Option<TileAddresses>, cache_dir: Option<&Path>, quota: u64, clears: bool) -> VersionedTileSource {
        let root = cache_dir.map(|cache| cache.join(kind.folder));
        // The style file's clearing of the disk as the app starts: once for each folder in the life of the process.
        static CLEARED: Mutex<std::collections::BTreeSet<PathBuf>> = Mutex::new(std::collections::BTreeSet::new());
        if clears
            && let Some(root) = &root
            && CLEARED.lock().expect("the cleared folders").insert(root.clone())
        {
            let _ = std::fs::remove_dir_all(root);
        }
        let mut hasher = DefaultHasher::new();
        identity.hash(&mut hasher);
        let folder = root.filter(|_| quota > 0).map(|root| root.join(kind.layout).join(format!("{:016x}", hasher.finish())));
        let version = if addressed.is_some() {
            // Each tile has its own ETag, so one folder.
            ADDRESSED.to_owned()
        } else {
            let remembered = folder.as_ref().and_then(|folder| std::fs::read_to_string(folder.join(CURRENT_FILE)).ok()).filter(|name| !name.is_empty());
            remembered.unwrap_or_else(|| UNVERSIONED.to_owned())
        };
        let archive = Mutex::new(Arc::new(opens()));
        VersionedTileSource { kind, opens, archive, addressed, confirmed: Mutex::new(HashSet::new()), folder, version: Mutex::new(version), quota, trims: std::sync::Once::new() }
    }

    fn archive(&self) -> Arc<Archive> {
        self.archive.lock().expect("the archive").clone()
    }

    /// Reads the header and the directory again with the next tile.
    fn forget_archive(&self) {
        *self.archive.lock().expect("the archive") = Arc::new((self.opens)());
    }

    fn file(&self, tile: Tile) -> Option<PathBuf> {
        let folder = self.folder.as_ref()?;
        Some(folder.join(&*self.version.lock().expect("the version")).join(format!("{}-{}-{}.{}", tile.z, tile.x, tile.y, self.kind.extension)))
    }

    /// Moves to the tiles of the upload `etag` names. On a change the
    /// version is remembered on disk for a session without a network, and
    /// the tiles of every other upload are removed: their archive is gone.
    fn use_version(&self, etag: &str) {
        let name = version_name(etag);
        {
            let mut version = self.version.lock().expect("the version");
            if *version == name {
                return;
            }
            version.clone_from(&name);
        }
        let Some(folder) = &self.folder else { return };
        let _ = std::fs::create_dir_all(folder);
        let _ = std::fs::write(folder.join(CURRENT_FILE), &name);
        for entry in std::fs::read_dir(folder).into_iter().flatten().flatten() {
            if entry.file_name() != name.as_str() && entry.file_name() != CURRENT_FILE {
                let _ = std::fs::remove_dir_all(entry.path());
            }
        }
    }

    /// Removes the least recently read tiles until the upload's folder fits the quota.
    fn trim(&self) {
        let Some(folder) = &self.folder else { return };
        let folder = folder.join(&*self.version.lock().expect("the version"));
        let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = std::fs::read_dir(folder)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|entry| {
                let path = entry.path();
                if path.extension().is_some_and(|extension| extension == ETAG_EXTENSION) {
                    return None;
                }
                let metadata = entry.metadata().ok()?;
                Some((metadata.modified().ok()?, metadata.len(), path))
            })
            .collect();
        let mut total: u64 = files.iter().map(|file| file.1).sum();
        files.sort();
        for (_, length, path) in files {
            if total <= self.quota {
                break;
            }
            if std::fs::remove_file(&path).is_ok() {
                // A tile's ETag goes with it.
                let _ = std::fs::remove_file(path.with_extension(ETAG_EXTENSION));
                total -= length;
            }
        }
    }

    fn keep(&self, tile: Tile, bytes: &[u8]) {
        let Some(path) = self.file(tile) else { return };
        Self::write(&path, bytes);
    }

    /// Writes a file whole or not at all.
    fn write(path: &Path, bytes: &[u8]) {
        let Some(parent) = path.parent() else { return };
        // The cache is an optimisation: a tile that could not be kept is asked from the archive again.
        let _ = std::fs::create_dir_all(parent);
        let partial = path.with_extension(format!("partial-{:?}", std::thread::current().id()).replace(['(', ')'], ""));
        if std::fs::write(&partial, bytes).is_ok() && std::fs::rename(&partial, path).is_err() {
            let _ = std::fs::remove_file(&partial);
        }
    }

    /// The bytes kept at `path`, `None` when there are none.
    fn kept(path: &Path) -> Option<Vec<u8>> {
        let kept = std::fs::read(path).ok().filter(|kept| !kept.is_empty())?;
        // The date is what the quota trims by: the least recently read go first.
        if let Ok(file) = std::fs::File::options().append(true).open(path) {
            let _ = file.set_modified(std::time::SystemTime::now());
        }
        Some(kept)
    }

    fn read(&self, tile: Tile, held: Option<&HeldTile>) -> Result<Answer, ArchiveError> {
        let archive = self.archive();
        // The archive's ETag first: it says which upload the tiles on disk
        // must be of. Without an answer (no network) the version remembered
        // stands, and the disk serves what it has. A tile held is not
        // answered for without it.
        let opened = archive.open();
        let etag = opened.is_ok().then(|| archive.version()).filter(|etag| !etag.is_empty());
        if opened.is_ok() {
            self.use_version(&archive.version());
        }
        if held.is_some()
            && let Err(error) = &opened
        {
            return Err(error.clone());
        }
        if let (Some(held), Some(etag)) = (held, &etag)
            && held.etag.as_ref() == Some(etag)
        {
            return Ok(Answer::Unchanged);
        }
        self.trims.call_once(|| self.trim());
        // With no ETag to tell the uploads apart, a tile held is read out of the archive again.
        if (held.is_none() || etag.is_some())
            && let Some(kept) = self.file(tile).as_deref().and_then(Self::kept)
        {
            return Ok(Answer::Tile { bytes: kept, confirmed: etag.is_some(), etag });
        }
        opened?;
        match archive.held(tile.z as u8, tile.x as u32, tile.y as u32, true)? {
            Held::Tile(bytes) if bytes.is_empty() => Ok(Answer::Missing),
            Held::Tile(bytes) => {
                self.keep(tile, &bytes);
                Ok(Answer::Tile { bytes, etag, confirmed: true })
            }
            Held::Missing | Held::Listed => Ok(Answer::Missing),
            Held::OutsideZooms => Ok(Answer::ZoomMissing),
        }
    }

    /// The tile from its address, or from the disk when the host says the
    /// copy there is its own, or cannot be asked.
    fn read_addressed(&self, addresses: &TileAddresses, tile: Tile, held: Option<&HeldTile>) -> Result<Answer, ArchiveError> {
        if !self.kind.zooms.contains(&tile.z) {
            return Ok(Answer::ZoomMissing);
        }
        self.trims.call_once(|| self.trim());
        let path = self.file(tile);
        let etag_path = path.as_ref().map(|path| path.with_extension(ETAG_EXTENSION));
        let kept = if held.is_some() { None } else { path.as_deref().and_then(Self::kept) };
        let kept_etag = kept.as_ref().and(etag_path.as_ref()).and_then(|etag_path| std::fs::read_to_string(etag_path).ok()).filter(|etag| !etag.is_empty());
        let kept_answer = |kept: Vec<u8>, confirmed: bool| Answer::Tile { bytes: kept, etag: kept_etag.clone(), confirmed };
        if let Some(kept) = &kept
            && self.confirmed.lock().expect("the confirmed tiles").contains(&tile)
        {
            return Ok(kept_answer(kept.clone(), true));
        }
        let etag = match held {
            Some(held) => held.etag.clone(),
            None => kept_etag.clone(),
        };
        let answer = match addresses.conditional_tile(tile.z as u8, tile.x as u32, tile.y as u32, etag.as_deref()) {
            Ok(answer) => answer,
            // No network, or a host in trouble: the copy on disk serves until the host answers.
            Err(error) => return kept.map(|kept| kept_answer(kept, false)).ok_or(error),
        };
        self.confirmed.lock().expect("the confirmed tiles").insert(tile);
        match answer {
            // Asked with an ETag only for a tile held or on disk.
            Conditional::NotModified => match kept {
                Some(kept) => Ok(kept_answer(kept, true)),
                None if held.is_some() => Ok(Answer::Unchanged),
                None => Err(ArchiveError::Refused { status: 304, retry_after: None, what: "a tile not on disk answered 304".to_owned() }),
            },
            Conditional::Tile(bytes, _) if bytes.is_empty() => {
                self.discard(tile);
                Ok(Answer::Missing)
            }
            Conditional::Tile(bytes, etag) => {
                let etag = etag.filter(|etag| !etag.is_empty());
                if let (Some(path), Some(etag_path)) = (&path, &etag_path) {
                    Self::write(path, &bytes);
                    match &etag {
                        Some(etag) => Self::write(etag_path, etag.as_bytes()),
                        None => {
                            let _ = std::fs::remove_file(etag_path);
                        }
                    }
                }
                Ok(Answer::Tile { bytes, etag, confirmed: true })
            }
            Conditional::Missing => {
                self.discard(tile);
                Ok(Answer::Missing)
            }
        }
    }
}

impl TileBytes for VersionedTileSource {
    fn tile(&self, tile: Tile) -> Result<Outcome, ArchiveError> {
        Ok(match self.answer(tile, None)? {
            Answer::Tile { bytes, .. } => Outcome::Tile(bytes),
            Answer::Missing | Answer::Unchanged => Outcome::Missing,
            Answer::ZoomMissing => Outcome::ZoomMissing,
        })
    }

    fn answer(&self, tile: Tile, held: Option<&HeldTile>) -> Result<Answer, ArchiveError> {
        if let Some(addresses) = &self.addressed {
            return self.read_addressed(addresses, tile, held);
        }
        self.read(tile, held).inspect_err(|error| {
            // An archive that is not what its header said may have been
            // replaced under its name: the next try reads it anew.
            if matches!(error, ArchiveError::Unreadable(_)) {
                self.forget_archive();
            }
        })
    }

    fn refresh(&self) {
        self.confirmed.lock().expect("the confirmed tiles").clear();
        self.forget_archive();
    }

    fn discard(&self, tile: Tile) {
        if let Some(path) = self.file(tile) {
            let _ = std::fs::remove_file(&path);
            let _ = std::fs::remove_file(path.with_extension(ETAG_EXTENSION));
        }
        self.confirmed.lock().expect("the confirmed tiles").remove(&tile);
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::tiles::archive::MemoryRanges;

    const KIND: Kind = crate::road_tiles::KIND;

    /// A PMTiles archive of tiles of the engine's own holding `tiles`.
    pub fn archive_of(tiles: &[(Tile, Vec<u8>)]) -> Vec<u8> {
        let tiles = tiles.iter().map(|(tile, bytes)| pmtiles::WriterTile { z: tile.z as u8, x: tile.x as u32, y: tile.y as u32, data: bytes.clone() }).collect();
        pmtiles::write_archive(tiles, pmtiles::Compression::None, pmtiles::TileType::Unknown).expect("an archive")
    }

    fn source(archive: Vec<u8>, cache: Option<&Path>) -> VersionedTileSource {
        let bytes: Arc<[u8]> = archive.into();
        VersionedTileSource::with(KIND, Box::new(move || Archive::of_road_tiles(Box::new(MemoryRanges::new("models", bytes.clone())))), "memory://models", None, cache, 1 << 20, false)
    }

    const HELD: Tile = Tile { z: 14, x: 9904, y: 5120 };

    #[test]
    fn a_tile_is_read_out_of_the_archive_and_what_it_lacks_costs_nothing() {
        let source = source(archive_of(&[(HELD, b"models".to_vec()), (Tile { z: 14, x: 9905, y: 5120 }, b"more".to_vec())]), None);
        assert_eq!(source.tile(HELD).ok(), Some(Outcome::Tile(b"models".to_vec())));
        assert_eq!(source.tile(Tile { z: 14, x: 9905, y: 5120 }).ok(), Some(Outcome::Tile(b"more".to_vec())));
        assert_eq!(source.tile(Tile { z: 14, x: 1, y: 1 }).ok(), Some(Outcome::Missing));
        assert_eq!(source.tile(Tile { z: 16, x: 1, y: 1 }).ok(), Some(Outcome::ZoomMissing));
    }

    #[test]
    fn what_is_no_archive_of_tiles_is_an_error_worth_no_tile() {
        let source = source(b"not an archive".to_vec(), None);
        assert!(matches!(source.tile(HELD), Err(ArchiveError::Unreadable(_))));
    }

    #[test]
    fn a_tile_read_once_comes_back_from_the_disk() {
        let cache = std::env::temp_dir().join(format!("immersivemap-model-source-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache);
        let first = source(archive_of(&[(HELD, b"models".to_vec())]), Some(&cache));
        assert_eq!(first.tile(HELD).ok(), Some(Outcome::Tile(b"models".to_vec())));
        let kept = first.file(HELD).expect("a file");
        assert_eq!(std::fs::read(&kept).ok().as_deref(), Some(&b"models"[..]));
        // The disk answers for an archive that no longer does.
        let offline = VersionedTileSource::with(KIND, Box::new(|| Archive::of_road_tiles(Box::new(FileRanges::new("/nonexistent/models.pmtiles")))), "memory://models", None, Some(&cache), 1 << 20, false);
        assert_eq!(offline.tile(HELD).ok(), Some(Outcome::Tile(b"models".to_vec())));
        assert!(offline.tile(Tile { z: 14, x: 1, y: 1 }).is_err(), "what the disk lacks waits for the archive");
        // A tile that turned out unreadable is dropped.
        first.discard(HELD);
        assert!(!kept.exists());
        // Another upload under the same name leaves the old tiles behind.
        first.keep(HELD, b"old");
        first.use_version("\"another\"");
        assert!(!kept.exists());
        let _ = std::fs::remove_dir_all(&cache);
    }

    /// The tile's bytes and ETag, and the requests asked: the URL and the ETag.
    type Shared<T> = Arc<Mutex<T>>;
    type TileAndETag = Option<(Vec<u8>, String)>;
    type Asked = Vec<(String, Option<String>)>;

    /// A host of one tile by address, `None` for a tile with nothing in it, and the ETags it was asked with.
    #[derive(Clone, Default)]
    struct Host {
        tile: Shared<TileAndETag>,
        unreachable: Arc<std::sync::atomic::AtomicBool>,
        asked: Shared<Asked>,
    }

    impl Host {
        fn addresses(&self) -> TileAddresses {
            let host = self.clone();
            TileAddresses::with_fetch("https://tiles.example.com/models/{z}/{x}/{y}.tile", u8::MAX, move |url, etag| {
                host.asked.lock().expect("the log").push((url.to_owned(), etag.map(str::to_owned)));
                if host.unreachable.load(std::sync::atomic::Ordering::Relaxed) {
                    return Err(ArchiveError::Unreachable("unreachable".to_owned()));
                }
                let answer = |status, etag: Option<&String>, body: Vec<u8>| crate::tiles::source::Answer { status, retry_after: None, etag: etag.cloned(), body };
                Ok(match &*host.tile.lock().expect("the tile") {
                    None => answer(204, None, Vec::new()),
                    Some((_, tag)) if etag == Some(tag.as_str()) => answer(304, Some(tag), Vec::new()),
                    Some((bytes, tag)) => answer(200, Some(tag), bytes.clone()),
                })
            })
        }

        fn source(&self, cache: &Path) -> VersionedTileSource {
            VersionedTileSource::with(KIND, Box::new(|| Archive::of_road_tiles(Box::new(FileRanges::new("/nonexistent/models.pmtiles")))), "memory://models", Some(self.addresses()), Some(cache), 1 << 20, false)
        }

        fn set(&self, tile: Option<(&[u8], &str)>) {
            *self.tile.lock().expect("the tile") = tile.map(|(bytes, etag)| (bytes.to_vec(), etag.to_owned()));
        }

        fn etags(&self) -> Vec<Option<String>> {
            self.asked.lock().expect("the log").iter().map(|(_, etag)| etag.clone()).collect()
        }
    }

    fn cache_folder(name: &str) -> PathBuf {
        let cache = std::env::temp_dir().join(format!("immersivemap-model-source-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache);
        cache
    }

    #[test]
    fn a_tile_by_address_is_asked_alone_kept_with_its_etag_and_not_asked_again_in_the_session() {
        let cache = cache_folder("addressed");
        let host = Host::default();
        host.set(Some((b"models", "\"t1\"")));
        let source = host.source(&cache);
        assert_eq!(source.tile(HELD).ok(), Some(Outcome::Tile(b"models".to_vec())));
        assert_eq!(source.tile(HELD).ok(), Some(Outcome::Tile(b"models".to_vec())));
        assert_eq!(*host.asked.lock().expect("the log"), [("https://tiles.example.com/models/14/9904/5120.tile".to_owned(), None)]);
        // Only the zooms the layer has are asked.
        assert_eq!(source.tile(Tile { z: 12, x: 1, y: 1 }).ok(), Some(Outcome::ZoomMissing));
        assert_eq!(source.tile(Tile { z: 17, x: 1, y: 1 }).ok(), Some(Outcome::ZoomMissing));
        assert_eq!(host.asked.lock().expect("the log").len(), 1);
        // 204 is a tile with nothing in it.
        host.set(None);
        assert_eq!(source.tile(Tile { z: 15, x: 1, y: 1 }).ok(), Some(Outcome::Missing));
        let _ = std::fs::remove_dir_all(&cache);
    }

    #[test]
    fn a_tile_held_is_asked_of_the_host_by_its_etag() {
        let cache = cache_folder("held");
        let host = Host::default();
        host.set(Some((b"first", "\"t1\"")));
        let source = host.source(&cache);
        let first = Answer::Tile { bytes: b"first".to_vec(), etag: Some("\"t1\"".to_owned()), confirmed: true };
        assert_eq!(source.answer(HELD, None).ok(), Some(first.clone()));
        // Held, it is asked of the host again, answered for in the session or not.
        let held = HeldTile { etag: Some("\"t1\"".to_owned()) };
        assert_eq!(source.answer(HELD, Some(&held)).ok(), Some(Answer::Unchanged));
        assert_eq!(host.etags(), [None, Some("\"t1\"".to_owned())]);
        // Baked again, it comes anew.
        host.set(Some((b"second", "\"t2\"")));
        assert_eq!(source.answer(HELD, Some(&held)).ok(), Some(Answer::Tile { bytes: b"second".to_vec(), etag: Some("\"t2\"".to_owned()), confirmed: true }));
        // After a refresh the copy on disk is asked about again, and is not confirmed when the host cannot be.
        let asked = host.etags().len();
        let _ = source.answer(HELD, None);
        assert_eq!(host.etags().len(), asked, "answered for in the session");
        source.refresh();
        let _ = source.answer(HELD, None);
        assert_eq!(host.etags().len(), asked + 1);
        source.refresh();
        host.unreachable.store(true, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(source.answer(HELD, None).ok(), Some(Answer::Tile { bytes: b"second".to_vec(), etag: Some("\"t2\"".to_owned()), confirmed: false }));
        // With no host a tile held has no answer: the disk does not speak for it.
        assert!(source.answer(HELD, Some(&held)).is_err());
        let _ = std::fs::remove_dir_all(&cache);
    }

    #[test]
    fn a_kept_tile_is_asked_with_its_etag_and_304_serves_the_disk() {
        let cache = cache_folder("revalidated");
        let host = Host::default();
        host.set(Some((b"first", "\"t1\"")));
        let _ = host.source(&cache).tile(HELD);
        assert_eq!(host.source(&cache).tile(HELD).ok(), Some(Outcome::Tile(b"first".to_vec())));
        assert_eq!(host.etags(), [None, Some("\"t1\"".to_owned())]);
        // Baked again: it comes anew, and its new ETag is kept.
        host.set(Some((b"second", "\"t2\"")));
        assert_eq!(host.source(&cache).tile(HELD).ok(), Some(Outcome::Tile(b"second".to_vec())));
        let _ = host.source(&cache).tile(HELD);
        assert_eq!(host.etags().last(), Some(&Some("\"t2\"".to_owned())));
        // Emptied: dropped from the disk.
        host.set(None);
        let source = host.source(&cache);
        assert_eq!(source.tile(HELD).ok(), Some(Outcome::Missing));
        assert!(!source.file(HELD).expect("a file").exists());
        let _ = std::fs::remove_dir_all(&cache);
    }

    #[test]
    fn without_a_network_the_tiles_by_address_on_disk_serve() {
        let cache = cache_folder("offline");
        let host = Host::default();
        host.set(Some((b"models", "\"t1\"")));
        let _ = host.source(&cache).tile(HELD);
        host.unreachable.store(true, std::sync::atomic::Ordering::Relaxed);
        let offline = host.source(&cache);
        assert_eq!(offline.tile(HELD).ok(), Some(Outcome::Tile(b"models".to_vec())));
        assert!(offline.tile(Tile { z: 14, x: 1, y: 1 }).is_err(), "what the disk lacks waits for the network");
        let _ = std::fs::remove_dir_all(&cache);
    }

    /// Two tiles of one ETag, as a host gives tiles of the same bytes: each is kept as its own.
    #[test]
    fn tiles_that_share_an_etag_are_not_taken_for_one_another() {
        let cache = cache_folder("shared-etag");
        let addresses = || {
            TileAddresses::with_fetch("https://tiles.example.com/buildings/{z}/{x}/{y}.mvt", u8::MAX, |url, etag| {
                let status = if etag == Some("\"one\"") { 304 } else { 200 };
                let body = if status == 304 { Vec::new() } else { url.as_bytes().to_vec() };
                Ok(crate::tiles::source::Answer { status, retry_after: None, etag: Some("\"one\"".to_owned()), body })
            })
        };
        let source = || VersionedTileSource::with(crate::tiles::building_tiles::KIND, Box::new(|| Archive::new(Box::new(FileRanges::new("/nonexistent/buildings.pmtiles")))), "buildings", Some(addresses()), Some(&cache), 1 << 20, false);
        let tiles = [Tile { z: 16, x: 42830, y: 28020 }, Tile { z: 16, x: 42831, y: 28021 }];
        let read = |source: &VersionedTileSource| tiles.map(|tile| match source.tile(tile) {
            Ok(Outcome::Tile(bytes)) => String::from_utf8(bytes).expect("the URL"),
            other => panic!("{other:?}"),
        });
        let first = read(&source());
        assert_eq!(first, ["https://tiles.example.com/buildings/16/42830/28020.mvt", "https://tiles.example.com/buildings/16/42831/28021.mvt"]);
        // A later session: the host answers 304 to both, and each has its own copy.
        assert_eq!(read(&source()), first);
        assert_eq!(source().tile(Tile { z: 10, x: 0, y: 0 }).ok(), Some(Outcome::ZoomMissing));
        let _ = std::fs::remove_dir_all(&cache);
    }

    /// A host on this machine that answers one request with `answer`, and what it was asked.
    fn served_once(answer: &'static [u8]) -> (String, std::thread::JoinHandle<String>) {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("a port");
        let host = format!("http://{}", listener.local_addr().expect("its address"));
        let asked = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("a request");
            let (mut request, mut part) = (Vec::new(), [0; 1024]);
            while !request.windows(4).any(|end| end == b"\r\n\r\n") {
                let read = stream.read(&mut part).expect("the request");
                assert!(read > 0, "the request ended before its headers did");
                request.extend_from_slice(&part[..read]);
            }
            stream.write_all(answer).expect("the answer sent");
            String::from_utf8(request).expect("a request's text")
        });
        (host, asked)
    }

    /// The template named is the one read, whatever it is, with its query string and the headers.
    #[test]
    fn the_tiles_are_asked_for_at_the_template_named_with_the_headers() {
        let cache = cache_folder("template");
        let headers = [("X-Key".to_owned(), "of-a-test".to_owned())];
        let read = |answer| {
            let (host, asked) = served_once(answer);
            let source = VersionedTileSource::new(KIND, &Location::Addresses(format!("{host}/own/{{z}}-{{x}}-{{y}}.bin?key=a")), &headers, Some(&cache), 1 << 20, false);
            let outcome = source.tile(HELD).ok();
            let request = asked.join().expect("the host");
            assert!(request.starts_with("GET /own/14-9904-5120.bin?key=a HTTP/1.1\r\n"), "{request}");
            assert!(request.to_ascii_lowercase().contains("x-key: of-a-test\r\n"), "{request}");
            outcome
        };
        assert_eq!(read(b"HTTP/1.1 200 OK\r\nETag: \"t1\"\r\nContent-Length: 6\r\nConnection: close\r\n\r\nmodels"), Some(Outcome::Tile(b"models".to_vec())));
        assert_eq!(read(b"HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n"), Some(Outcome::Missing));
        let _ = std::fs::remove_dir_all(&cache);
    }

    /// Two sources never read one another's kept tiles, and the same source finds its own.
    #[test]
    fn the_disk_keeps_the_tiles_of_each_source_apart() {
        let cache = cache_folder("sources");
        let file = |location: Location| VersionedTileSource::new(KIND, &location, &[], Some(&cache), 1 << 20, false).file(HELD).expect("a file");
        let addresses = |host: &str| Location::Addresses(format!("https://{host}/models/{{z}}/{{x}}/{{y}}.tile"));
        let archive = || Location::Archive("https://a.example.com/models.pmtiles".to_owned());
        assert_eq!(file(addresses("a.example.com")), file(addresses("a.example.com")));
        assert_ne!(file(addresses("a.example.com")), file(addresses("b.example.com")));
        assert_ne!(file(addresses("a.example.com")), file(archive()));
        assert_eq!(file(archive()), file(archive()));
        let _ = std::fs::remove_dir_all(&cache);
    }
}
