// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! Downloads the real tiles the tests draw into `renderer/fixtures/`
//! (git-ignored), so no test touches the network. Run it once, and again to
//! take the tiles the host has now:
//!
//!   cargo run --release --example fetch_fixtures
//!
//! It writes `fixtures.pmtiles`, the map's tiles, `buildings.pmtiles`, the
//! closer building tiles with their models, and `terrain/<z>-<x>-<y>.webp`.
//! Nothing is written until everything is here, so a failed run leaves the
//! last fixtures as they were. `FIXTURES` in the environment names another
//! folder, for this and for the tests.

use std::error::Error;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use map_renderer::tiles::archive::{Archive, HttpRanges, inflate};
use pmtiles::{Compression, TileType, WriterTile, write_archive};

const ARCHIVE: &str = "https://tiles.immersivemap.dev/map.pmtiles";
const BUILDINGS: &str = "https://tiles.immersivemap.dev/map/{z}/{x}/{y}.mvt";
const TERRAIN: &str = "https://tiles.mapterhorn.com/{z}/{x}/{y}.webp";
/// How many tiles are on their way at once.
const CONNECTIONS: usize = 4;

type Failure = Box<dyn Error + Send + Sync>;

#[derive(Debug, Clone, Copy, PartialEq)]
struct Tile {
    z: u8,
    x: u32,
    y: u32,
}

impl Tile {
    fn at(latitude: f64, longitude: f64, z: u8) -> Tile {
        let count = f64::from(1u32 << z);
        let south = (1.0 - latitude.to_radians().tan().asinh() / std::f64::consts::PI) / 2.0;
        Tile { z, x: ((longitude + 180.0) / 360.0 * count) as u32, y: (south * count) as u32 }
    }

    /// The tile and those within `radius` of it, in the world.
    fn block(self, radius: i64) -> Vec<Tile> {
        let world = 0..1i64 << self.z;
        let around = |middle: u32| (i64::from(middle) - radius..=i64::from(middle) + radius).filter(|at| world.contains(at)).map(|at| at as u32).collect::<Vec<_>>();
        let columns = around(self.x);
        around(self.y).into_iter().flat_map(|y| columns.iter().map(move |&x| Tile { z: self.z, x, y })).collect()
    }

    fn children(self) -> [Tile; 4] {
        [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(east, south)| Tile { z: self.z + 1, x: self.x * 2 + east, y: self.y * 2 + south })
    }

    fn url(self, template: &str) -> String {
        template.replace("{z}", &self.z.to_string()).replace("{x}", &self.x.to_string()).replace("{y}", &self.y.to_string())
    }
}

/// The blocks of `zooms` around a place, a tile to each side.
fn place(latitude: f64, longitude: f64, zooms: std::ops::RangeInclusive<u8>) -> Vec<Tile> {
    zooms.flat_map(|z| Tile::at(latitude, longitude, z).block(1)).collect()
}

/// The ground the tests' cameras look at: two cities, the Alps and the globe.
fn map_tiles() -> Vec<Tile> {
    let world = (0..=2u8).flat_map(|z| (0..1u32 << z).flat_map(move |y| (0..1u32 << z).map(move |x| Tile { z, x, y })));
    let mut tiles: Vec<Tile> = world.collect();
    tiles.extend(place(48.1, 18.1, 3..=5));
    tiles.extend(place(55.752, 37.6175, 14..=15));
    tiles.extend(place(40.715, -74.011, 14..=15));
    tiles.extend(place(45.977, 7.653, 10..=13));
    tiles
}

fn main() -> Result<(), Failure> {
    let out = std::env::var_os("FIXTURES").map(PathBuf::from).unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures"));
    let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(60))).build().into();

    let archive = Archive::new(Box::new(HttpRanges::new(ARCHIVE, Vec::new()).keeping(CONNECTIONS)));
    let map = fetch_all("map", &map_tiles(), |tile| Ok(archive.tile(tile.z, tile.x, tile.y)?))?;
    // The four a close camera over the Kremlin reads, which take the place of their map tile's buildings together.
    let buildings = fetch_all("building", &Tile::at(55.752, 37.6175, 15).children(), |tile| download(&agent, &tile.url(BUILDINGS))?.map(|bytes| Ok(inflate(bytes)?)).transpose())?;
    let terrain = fetch_all("terrain", &place(45.977, 7.653, 10..=12), |tile| download(&agent, &tile.url(TERRAIN)))?;

    std::fs::create_dir_all(out.join("terrain"))?;
    write(&out.join("fixtures.pmtiles"), &packed(map)?)?;
    write(&out.join("buildings.pmtiles"), &packed(buildings)?)?;
    for (Tile { z, x, y }, bytes) in terrain {
        write(&out.join(format!("terrain/{z}-{x}-{y}.webp")), &bytes)?;
    }
    println!("written to {}", out.display());
    Ok(())
}

/// Every tile's bytes, a few fetched at once. A tile the host does not have
/// is named and left out, and any other failure ends the run.
fn fetch_all(what: &str, tiles: &[Tile], fetch: impl Fn(Tile) -> Result<Option<Vec<u8>>, Failure> + Sync) -> Result<Vec<(Tile, Vec<u8>)>, Failure> {
    let next = AtomicUsize::new(0);
    let fetched = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..CONNECTIONS)
            .map(|_| {
                scope.spawn(|| -> Result<(), Failure> {
                    while let Some(&tile) = tiles.get(next.fetch_add(1, Ordering::Relaxed)) {
                        match fetch(tile) {
                            Ok(Some(bytes)) => fetched.lock().expect("not poisoned").push((tile, bytes)),
                            Ok(None) => println!("no {what} tile {}/{}/{}", tile.z, tile.x, tile.y),
                            Err(error) => {
                                // The others stop after the tile they are at.
                                next.store(tiles.len(), Ordering::Relaxed);
                                return Err(format!("{what} tile {}/{}/{}: {error}", tile.z, tile.x, tile.y).into());
                            }
                        }
                    }
                    Ok(())
                })
            })
            .collect();
        workers.into_iter().try_for_each(|worker| worker.join().expect("a worker does not panic"))
    })?;
    let fetched = fetched.into_inner().expect("not poisoned");
    println!("{} {what} tiles, {} bytes", fetched.len(), fetched.iter().map(|(_, bytes)| bytes.len()).sum::<usize>());
    Ok(fetched)
}

/// The body at `url`, `None` where the host has nothing there.
fn download(agent: &ureq::Agent, url: &str) -> Result<Option<Vec<u8>>, Failure> {
    let bytes = match agent.get(url).call() {
        Ok(mut response) => response.body_mut().with_config().limit(1 << 28).read_to_vec()?,
        Err(ureq::Error::StatusCode(404 | 410)) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    Ok((!bytes.is_empty()).then_some(bytes))
}

fn packed(tiles: Vec<(Tile, Vec<u8>)>) -> Result<Vec<u8>, Failure> {
    let tiles = tiles.into_iter().map(|(Tile { z, x, y }, bytes)| Ok(WriterTile { z, x, y, data: gzip(&bytes)? })).collect::<Result<Vec<_>, Failure>>()?;
    Ok(write_archive(tiles, Compression::Gzip, TileType::Mvt)?)
}

fn gzip(bytes: &[u8]) -> Result<Vec<u8>, Failure> {
    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    encoder.write_all(bytes)?;
    Ok(encoder.finish()?)
}

/// A file written whole or not at all.
fn write(path: &Path, bytes: &[u8]) -> Result<(), Failure> {
    let partial = path.with_extension("partial");
    std::fs::write(&partial, bytes)?;
    Ok(std::fs::rename(&partial, path)?)
}
