// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The overview of the globe laid into the map's tiles, with no GPU: what
//! the archive the core ships carries, where it stops, and what a merged
//! tile holds. The frames it draws are in `frames.rs`.

use std::path::PathBuf;
use std::sync::Arc;

use map_renderer::tiles::archive::{Archive, FileRanges, MemoryRanges};
use map_renderer::tiles::loader::merge_tiles;
use map_renderer::{MapSettings, OVERVIEW_CREDIT, OverviewSettings, TileSettings};

fn overview() -> Archive {
    Archive::new(Box::new(MemoryRanges::new("overview", Arc::from(map_assets::OVERVIEW.bytes))))
}

fn layer_names(bytes: &[u8]) -> Vec<String> {
    mvt::Tile::decode(bytes).expect("an MVT tile").layers.iter().map(|layer| layer.name.to_owned()).collect()
}

#[test]
fn the_overview_carries_the_biomes_down_to_zoom_7_and_stops_there() {
    let overview = overview();
    let world = overview.tile(0, 0, 0).expect("readable").expect("the world tile");
    let names = layer_names(&world);
    assert!(names.contains(&"biome".to_owned()) && names.contains(&"lake".to_owned()), "{names:?}");
    // Central Africa at zoom 7: the rain forest.
    assert!(overview.tile(7, 71, 63).expect("readable").is_some_and(|bytes| layer_names(&bytes).contains(&"biome".to_owned())));
    // Past its zooms the archive has nothing: the map tile is left alone.
    assert_eq!(overview.tile(8, 142, 126).expect("readable"), None);
    assert_eq!(overview.max_zoom(), Some(7));
}

#[test]
fn a_merged_tile_holds_the_map_tiles_layers_then_the_overviews() {
    let root = std::env::var_os("FIXTURES").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../ImmersiveMapWeb/fixtures"));
    let path = root.join("fixtures.pmtiles");
    if !path.is_file() {
        eprintln!("no fixtures at {}, the merge test is skipped", path.display());
        return;
    }
    // Africa at zoom 2, from the fixtures' globe.
    let map = Archive::new(Box::new(FileRanges::new(path))).tile(2, 2, 1).expect("readable").expect("the fixture tile");
    let overview = overview().tile(2, 2, 1).expect("readable").expect("the overview tile");
    let merged = merge_tiles(map.clone(), &overview);
    assert_eq!(merged.len(), map.len() + overview.len());
    let (map_names, overview_names, merged_names) = (layer_names(&map), layer_names(&overview), layer_names(&merged));
    assert!(!map_names.contains(&"biome".to_owned()), "the map's own tile has no biomes: {map_names:?}");
    assert_eq!(merged_names, [map_names, overview_names].concat());
}

#[test]
fn the_overviews_credit_shows_below_its_zoom_while_it_is_laid_in() {
    let base = TileSettings::new(None);
    // The day's file lays the overview in and credits it below zoom 8.
    let day = MapSettings::day("en").overview;
    assert_eq!(day, OverviewSettings { is_enabled: true, credit_maximum_zoom: 8.0 });
    // A host that ships no overview credits none.
    assert_eq!(base.resolved_attribution(&day), base.attribution);
    let shipped = base.clone().with_overview(Arc::from(map_assets::OVERVIEW.bytes));
    assert_eq!(map_assets::OVERVIEW_CREDIT, OVERVIEW_CREDIT, "the renderer's words are the asset's");
    let shown = |settings: &TileSettings, overview: &OverviewSettings, zoom: f64| settings.resolved_attribution(overview).credits_at_zoom(Some(zoom)).iter().map(|credit| credit.text.clone()).collect::<Vec<_>>();
    assert_eq!(shown(&shipped, &day, 2.0), ["© OpenStreetMap", OVERVIEW_CREDIT]);
    assert_eq!(shown(&shipped, &day, 7.99), ["© OpenStreetMap", OVERVIEW_CREDIT]);
    assert_eq!(shown(&shipped, &day, 8.0), ["© OpenStreetMap"]);
    // The zoom is a setting.
    let longer = OverviewSettings { credit_maximum_zoom: 10.0, ..day };
    assert_eq!(shown(&shipped, &longer, 9.5), ["© OpenStreetMap", OVERVIEW_CREDIT]);
    // Off, the overview is neither laid in nor credited.
    let off = OverviewSettings { is_enabled: false, ..day };
    assert!(!shipped.lays_overview(&off));
    assert_eq!(shown(&shipped, &off, 2.0), ["© OpenStreetMap"]);
}
