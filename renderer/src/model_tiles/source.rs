// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Where model tiles come from: the disk cache, and behind it the model
//! archive (the Swift engine's `ModelTileSource`). The archive is a
//! PMTiles file like the map's, read by the same client: the header and
//! the directory once, then one range request a tile. A tile the
//! directory does not list costs no request, which matters here because
//! most of the map has no models.
//!
//! The hosted archive's tiles are at addresses of their own, which a CDN
//! keeps close to whoever asks: there the directory says which tiles there
//! are, and a tile it lists is read from its address, in the version the
//! directory is of. A tile the directory lists and the address lacks is a
//! newer archive published since, so the directory is read again, once.
//!
//! The disk keeps a tile as the GPU takes it, inflated, under the
//! archive's URL and the ETag its host gives it. An archive overwritten
//! under one name changes its ETag: the tiles kept under the old one are
//! removed, and the map shows the new models with no cache to clear. With
//! no network the last ETag seen stands, so the tiles on disk still serve.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use super::planner::Tile;
use crate::tiles::archive::{Archive, ArchiveError, ArchiveFile, ByteRanges, FileRanges, Held, HttpRanges};
use crate::tiles::source::TileAddresses;

/// The archive of models the engine's style files name.
pub const HOSTED_ARCHIVE_URL: &str = "https://tiles.immersivemap.dev/models.pmtiles";
/// The hosted archive's tiles by address. `{version}` is the ETag the directory was read under.
pub const HOSTED_TILE_URL_TEMPLATE: &str = "https://tiles.immersivemap.dev/models/{z}/{x}/{y}.tile?v={version}";

/// The folder of the model tiles under the host's cache folder, and the version of its layout.
const ROOT_FOLDER: &str = "immersivemap-model-tiles";
const LAYOUT: &str = "v1";
/// The file that remembers the upload last seen, and the folder of a host that sends no ETag.
const CURRENT_FILE: &str = "current";
const UNVERSIONED: &str = "unversioned";

/// What the source says of a tile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// The tile's bytes, inflated.
    Tile(Vec<u8>),
    /// The archive has no models in this tile.
    Missing,
    /// The archive holds no tiles of this zoom at all: its level of detail was not baked.
    ZoomMissing,
}

/// What reads a model tile's bytes: the source, or what a test gives.
pub trait ModelTileBytes: Send + Sync {
    fn tile(&self, tile: Tile) -> Result<Outcome, ArchiveError>;
    /// Drops a kept tile whose bytes turned out not to be a tile.
    fn discard(&self, _tile: Tile) {}
}

/// The directory lists a tile its address does not have.
struct ListedTileMissing;

enum ReadError {
    Archive(ArchiveError),
    ListedTileMissing,
}

impl From<ArchiveError> for ReadError {
    fn from(error: ArchiveError) -> ReadError {
        ReadError::Archive(error)
    }
}

pub struct ModelTileSource {
    /// Makes the archive's client: again when the archive turns out to have been replaced.
    opens: Box<dyn Fn() -> Archive + Send + Sync>,
    archive: Mutex<Arc<Archive>>,
    /// The template of the tiles' addresses and the requests' headers, `None` for an archive the tiles are read out of.
    addressed: Option<(String, Vec<(String, String)>)>,
    /// The addresses of the version in use.
    addresses: Mutex<Option<(String, Arc<TileAddresses>)>>,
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

impl ModelTileSource {
    /// The source of the archive at `url`, an address, or a `file:` URL or
    /// an absolute path that reads it from disk (`ArchiveFile::of_location`), keeping up to `quota` bytes of its tiles under `cache_dir`.
    pub fn new(url: &str, headers: &[(String, String)], cache_dir: Option<&Path>, quota: u64, clears: bool) -> ModelTileSource {
        let (location, headers_of) = (url.to_owned(), headers.to_vec());
        let file = ArchiveFile::of_location(url);
        let opens = move || {
            let ranges: Box<dyn ByteRanges> = match &file {
                Some(file) => Box::new(FileRanges::of(file.clone())),
                None => Box::new(HttpRanges::new(location.clone(), headers_of.clone())),
            };
            Archive::of_model_tiles(ranges)
        };
        let addressed = (url == HOSTED_ARCHIVE_URL).then(|| (HOSTED_TILE_URL_TEMPLATE.to_owned(), headers.to_vec()));
        ModelTileSource::with(Box::new(opens), url, addressed, cache_dir, quota, clears)
    }

    /// The same over whatever archive `opens` makes, which a test gives.
    pub fn with(opens: Box<dyn Fn() -> Archive + Send + Sync>, identity: &str, addressed: Option<(String, Vec<(String, String)>)>, cache_dir: Option<&Path>, quota: u64, clears: bool) -> ModelTileSource {
        let root = cache_dir.map(|cache| cache.join(ROOT_FOLDER));
        // The style file's clearing of the disk as the app starts: once in the life of the process.
        static CLEARED: std::sync::Once = std::sync::Once::new();
        if clears && let Some(root) = &root {
            CLEARED.call_once(|| {
                let _ = std::fs::remove_dir_all(root);
            });
        }
        let mut hasher = DefaultHasher::new();
        identity.hash(&mut hasher);
        let folder = root.filter(|_| quota > 0).map(|root| root.join(LAYOUT).join(format!("{:016x}", hasher.finish())));
        let remembered = folder.as_ref().and_then(|folder| std::fs::read_to_string(folder.join(CURRENT_FILE)).ok()).filter(|name| !name.is_empty());
        let archive = Mutex::new(Arc::new(opens()));
        ModelTileSource { opens, archive, addressed, addresses: Mutex::new(None), folder, version: Mutex::new(remembered.unwrap_or_else(|| UNVERSIONED.to_owned())), quota, trims: std::sync::Once::new() }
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
        Some(folder.join(&*self.version.lock().expect("the version")).join(format!("{}-{}-{}.immt", tile.z, tile.x, tile.y)))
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
                let metadata = entry.metadata().ok()?;
                Some((metadata.modified().ok()?, metadata.len(), entry.path()))
            })
            .collect();
        let mut total: u64 = files.iter().map(|file| file.1).sum();
        files.sort();
        for (_, length, path) in files {
            if total <= self.quota {
                break;
            }
            if std::fs::remove_file(path).is_ok() {
                total -= length;
            }
        }
    }

    fn keep(&self, tile: Tile, bytes: &[u8]) {
        let Some(path) = self.file(tile) else { return };
        let Some(parent) = path.parent() else { return };
        // The cache is an optimisation: a tile that could not be kept is asked from the archive again.
        let _ = std::fs::create_dir_all(parent);
        let partial = path.with_extension(format!("partial-{:?}", std::thread::current().id()).replace(['(', ')'], ""));
        if std::fs::write(&partial, bytes).is_ok() && std::fs::rename(&partial, &path).is_err() {
            let _ = std::fs::remove_file(&partial);
        }
    }

    /// The tile out of the archive, or from its address when the archive lists it and its tiles have addresses.
    fn archive_bytes(&self, archive: &Archive, tile: Tile) -> Result<Held, ReadError> {
        let (z, x, y) = (tile.z as u8, tile.x as u32, tile.y as u32);
        let Some((template, headers)) = &self.addressed else { return Ok(archive.held(z, x, y, true)?) };
        match archive.held(z, x, y, false)? {
            Held::Listed => {}
            other => return Ok(other),
        }
        let version = archive.version().trim_matches('"').to_owned();
        let addresses = {
            let mut addresses = self.addresses.lock().expect("the addresses");
            match &*addresses {
                Some((of, addresses)) if *of == version => addresses.clone(),
                _ => {
                    let made = Arc::new(TileAddresses::new(template.replace("{version}", &version), u8::MAX, headers.clone()));
                    *addresses = Some((version, made.clone()));
                    made
                }
            }
        };
        match addresses.tile(z, x, y)? {
            Some(bytes) => Ok(Held::Tile(bytes)),
            None => Err(ReadError::ListedTileMissing),
        }
    }

    fn read(&self, tile: Tile) -> Result<Outcome, ReadError> {
        let archive = self.archive();
        // The archive's ETag first: it says which upload the tiles on disk
        // must be of. Without an answer (no network) the version remembered
        // stands, and the disk serves what it has.
        let opened = archive.open();
        if opened.is_ok() {
            self.use_version(&archive.version());
        }
        self.trims.call_once(|| self.trim());
        if let Some(path) = self.file(tile)
            && let Ok(kept) = std::fs::read(&path)
            && !kept.is_empty()
        {
            // The date is what the quota trims by: the least recently read go first.
            if let Ok(file) = std::fs::File::options().append(true).open(&path) {
                let _ = file.set_modified(std::time::SystemTime::now());
            }
            return Ok(Outcome::Tile(kept));
        }
        opened?;
        match self.archive_bytes(&archive, tile)? {
            Held::Tile(bytes) if bytes.is_empty() => Ok(Outcome::Missing),
            Held::Tile(bytes) => {
                self.keep(tile, &bytes);
                Ok(Outcome::Tile(bytes))
            }
            Held::Missing | Held::Listed => Ok(Outcome::Missing),
            Held::OutsideZooms => Ok(Outcome::ZoomMissing),
        }
    }
}

impl ModelTileBytes for ModelTileSource {
    fn tile(&self, tile: Tile) -> Result<Outcome, ArchiveError> {
        let again = |_: ListedTileMissing| {
            // Published again since the directory was read.
            self.forget_archive();
            match self.read(tile) {
                Ok(outcome) => Ok(outcome),
                Err(ReadError::Archive(error)) => Err(error),
                Err(ReadError::ListedTileMissing) => Err(ArchiveError::Refused { status: 404, retry_after: None, what: "the archive lists a tile its address does not have".to_owned() }),
            }
        };
        match self.read(tile) {
            Ok(outcome) => Ok(outcome),
            Err(ReadError::ListedTileMissing) => again(ListedTileMissing),
            Err(ReadError::Archive(error)) => {
                // An archive that is not what its header said may have been
                // replaced under its name: the next try reads it anew.
                if matches!(error, ArchiveError::Unreadable(_)) {
                    self.forget_archive();
                }
                Err(error)
            }
        }
    }

    fn discard(&self, tile: Tile) {
        if let Some(path) = self.file(tile) {
            let _ = std::fs::remove_file(path);
        }
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::tiles::archive::MemoryRanges;

    /// A PMTiles archive of model tiles holding `tiles`.
    pub fn archive_of(tiles: &[(Tile, Vec<u8>)]) -> Vec<u8> {
        let tiles = tiles.iter().map(|(tile, bytes)| pmtiles::WriterTile { z: tile.z as u8, x: tile.x as u32, y: tile.y as u32, data: bytes.clone() }).collect();
        pmtiles::write_archive(tiles, pmtiles::Compression::None, pmtiles::TileType::Unknown).expect("an archive")
    }

    fn source(archive: Vec<u8>, cache: Option<&Path>) -> ModelTileSource {
        let bytes: Arc<[u8]> = archive.into();
        ModelTileSource::with(Box::new(move || Archive::of_model_tiles(Box::new(MemoryRanges::new("models", bytes.clone())))), "memory://models", None, cache, 1 << 20, false)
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
    fn what_is_no_archive_of_model_tiles_is_an_error_worth_no_tile() {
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
        let offline = ModelTileSource::with(Box::new(|| Archive::of_model_tiles(Box::new(FileRanges::new("/nonexistent/models.pmtiles")))), "memory://models", None, Some(&cache), 1 << 20, false);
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
}
