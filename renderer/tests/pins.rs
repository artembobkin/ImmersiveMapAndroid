// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The app's pins, drawn offscreen as an app's would be: shown on their
//! coordinates, found by a tap, coming to rest where they crowd, gliding to
//! a new coordinate, hidden behind the globe, in a shape of the app's own.
//! What a pin looks like is judged by eye: no test here reads a pixel.

use std::path::PathBuf;
use std::sync::Arc;

use map_renderer::pins::{Pin, PinImages};
use map_renderer::settings::{PinShape, PinShapeKind};
use map_renderer::{EngineError, MapEngine, MapSettings, TileArchiveLocation, TileSettings};

const WIDTH: u32 = 720;
const HEIGHT: u32 = 1280;
/// The display the pins' sizes are given at: two pixels a point, where a
/// pin is the settings' pixels.
const PIXELS_PER_POINT: f64 = 2.0;

/// An app's pictures: each one colour all over, and white counters.
struct Pictures;

impl PinImages for Pictures {
    fn picture(&self, image: u64, size: u32) -> Option<Vec<u8>> {
        // The app let go of picture 404.
        (image != 404).then(|| [255u8, 0, 0, 255].repeat((size * size) as usize))
    }

    fn count_badge(&self, _text: &str, size: u32) -> Option<Vec<u8>> {
        Some([255u8; 4].repeat((size * size) as usize))
    }

    /// A disc that fills the shape's square.
    fn shape_coverage(&self, _shape: &PinShape, side: u32, margin: f64) -> Option<Vec<u8>> {
        let (middle, radius) = (f64::from(side) * 0.5, f64::from(side) * (0.5 - margin));
        Some((0..side * side).map(|index| if (f64::from(index % side) + 0.5 - middle).hypot(f64::from(index / side) + 0.5 - middle) < radius { 255 } else { 0 }).collect())
    }
}

fn settings() -> MapSettings {
    let mut settings = MapSettings { tile_source: TileArchiveLocation::File(PathBuf::from("no-archive.pmtiles").into()), ..MapSettings::day("en") };
    // The shipped file names the hosted models and the hosted buildings: the tests draw without the network.
    settings.building_models.is_enabled = false;
    settings.building_tiles.source = None;
    settings
}

/// An engine with no tiles, its clock held at zero, looking down at Moscow.
fn engine(settings: &MapSettings) -> Option<MapEngine> {
    engine_at(settings, PIXELS_PER_POINT)
}

/// The same, on a display of `pixels_per_point` pixels a point.
fn engine_at(settings: &MapSettings, pixels_per_point: f64) -> Option<MapEngine> {
    let mut engine = match MapEngine::offscreen_scaled(WIDTH, HEIGHT, pixels_per_point, &TileSettings { loader_threads: Some(1), ..TileSettings::new(None) }, settings) {
        Ok(engine) => engine,
        Err(EngineError::NoDevice(why)) => {
            eprintln!("no GPU, the pin tests are skipped: {why}");
            return None;
        }
        Err(error) => panic!("{error}"),
    };
    engine.set_pin_images(Arc::new(Pictures));
    engine.set_frame_time(Some(0.0));
    engine.set_camera_position(55.75, 37.62, 12.0, 0.0, 0.0).expect("Moscow");
    Some(engine)
}

fn frame(engine: &mut MapEngine) -> map_renderer::FrameStats {
    let stats = engine.render().expect("a frame");
    assert_eq!(engine.device().complaints(), 0, "the frame is not valid: the log says why");
    stats
}

fn pin(id: u64, latitude: f64, longitude: f64, image: u64) -> Pin {
    Pin { id, latitude, longitude, image, ..Pin::default() }
}

/// The pin a tap finds at a pixel of the picture: a tap is in points.
fn pin_at(engine: &MapEngine, x: f64, y: f64) -> Option<u64> {
    engine.pin_at(x / PIXELS_PER_POINT, y / PIXELS_PER_POINT)
}

#[test]
fn a_pin_stands_on_its_coordinate_and_a_tap_finds_it() {
    let Some(mut engine) = engine(&settings()) else { return };
    assert_eq!(frame(&mut engine).pins_shown, 0);
    engine.set_pins(vec![pin(7, 55.75, 37.62, 1)]);
    let stats = frame(&mut engine);
    assert_eq!(stats.pins_shown, 1, "{stats:?}");
    // The bubble stands on the middle of the screen: a tap finds it above the point, and not below.
    let (x, y) = (WIDTH / 2, HEIGHT / 2);
    assert_eq!(pin_at(&engine, f64::from(x), f64::from(y - 55)), Some(7));
    assert_eq!(pin_at(&engine, f64::from(x), f64::from(y + 20)), None);
    assert_eq!(pin_at(&engine, 100.0, 100.0), None);
    assert!(!engine.is_fading(), "a pin that stands still asks for no frames");

    // Without its pins the map shows none.
    engine.set_pins(Vec::new());
    assert_eq!(frame(&mut engine).pins_shown, 0);
    assert_eq!(pin_at(&engine, f64::from(x), f64::from(y - 55)), None);
}

#[test]
fn pins_of_one_place_are_both_shown_and_come_to_rest() {
    let Some(mut engine) = engine(&settings()) else { return };
    engine.set_pins(vec![pin(1, 55.75, 37.62, 1), pin(2, 55.7501, 37.6201, 2)]);
    // The layout settles over some frames.
    let mut time = 0.0;
    for _ in 0..240 {
        time += 1.0 / 60.0;
        engine.set_frame_time(Some(time));
        let stats = frame(&mut engine);
        assert_eq!(stats.pins_shown, 2, "{stats:?}");
        if !engine.is_fading() {
            break;
        }
    }
    assert!(!engine.is_fading(), "the pins came to rest");

    // Where they stand as they are put, both are shown still.
    let mut anchored = settings();
    anchored.pins.spreads_apart = false;
    engine.set_settings(&anchored);
    assert_eq!(frame(&mut engine).pins_shown, 2);
}

#[test]
fn a_pin_glides_to_a_new_coordinate() {
    let Some(mut engine) = engine(&settings()) else { return };
    engine.set_pins(vec![pin(1, 55.75, 37.62, 1)]);
    frame(&mut engine);
    let middle = (f64::from(WIDTH / 2), f64::from(HEIGHT / 2 - 55));
    assert_eq!(pin_at(&engine, middle.0, middle.1), Some(1));

    // East, by less than half the screen.
    engine.set_pins(vec![pin(1, 55.75, 37.63, 1)]);
    assert!(engine.is_fading(), "a move is an animation");
    engine.set_frame_time(Some(0.1));
    frame(&mut engine);
    assert!(engine.is_fading());
    engine.set_frame_time(Some(1.0));
    frame(&mut engine);
    assert!(!engine.is_fading());
    assert_eq!(pin_at(&engine, middle.0, middle.1), None);
    let east = (0..WIDTH).step_by(8).find(|&x| pin_at(&engine, f64::from(x), middle.1) == Some(1)).expect("the pin is on the row it was");
    assert!(east > WIDTH / 2 + 20, "{east}");
}

#[test]
fn the_globe_hides_the_pins_behind_it() {
    let Some(mut engine) = engine(&settings()) else { return };
    engine.set_camera_position(55.75, 37.62, 1.5, 0.0, 0.0).expect("the globe");
    engine.set_pins(vec![pin(1, 55.75, 37.62, 1), pin(2, -55.75, -142.38, 2)]);
    let stats = frame(&mut engine);
    assert!(stats.spherical);
    assert_eq!(stats.pins_shown, 1, "{stats:?}");
}

#[test]
fn a_merged_pin_is_shown_with_its_counter_and_a_pin_of_a_lost_picture_is_not() {
    let Some(mut engine) = engine(&settings()) else { return };
    // The first is drawn with its counter over it; the second, north of it, has no picture to draw.
    engine.set_pins(vec![Pin { count: 12, ..pin(1, 55.75, 37.62, 1) }, pin(2, 55.80, 37.62, 404)]);
    let stats = frame(&mut engine);
    assert_eq!(stats.pins_shown, 1, "{stats:?}");
    let (x, y) = (f64::from(WIDTH / 2), f64::from(HEIGHT / 2));
    assert_eq!(pin_at(&engine, x, y - 55.0), Some(1));
    let [lost_x, lost_y] = engine.point_for(55.80, 37.62).expect("in view");
    assert_eq!(engine.pin_at(lost_x, lost_y - 20.0), None, "a pin that is not drawn takes no tap");
}

#[test]
fn a_pin_of_the_files_shape_stands_on_the_shapes_anchor() {
    // A disc the app draws, standing on its middle.
    let mut round = settings();
    round.pins.shape = PinShape { kind: PinShapeKind::Paths, paths: vec!["M0.5,0A0.5,0.5 0 1 1 0.5,1A0.5,0.5 0 1 1 0.5,0Z".to_owned()], anchor: map_renderer::settings::PinShapePoint { x: 0.5, y: 0.5 }, ..round.pins.shape };
    let Some(mut engine) = engine(&round) else { return };
    engine.set_pins(vec![pin(1, 55.75, 37.62, 1)]);
    assert_eq!(frame(&mut engine).pins_shown, 1);
    // The disc lies about the point: a tap finds it below the point as above it, where the day's bubble has nothing.
    let (x, y) = (f64::from(WIDTH / 2), f64::from(HEIGHT / 2));
    assert_eq!(pin_at(&engine, x, y + 30.0), Some(1));
    assert_eq!(pin_at(&engine, x, y - 30.0), Some(1));

    // A bare picture stands on the same anchor.
    let mut bare = settings();
    bare.pins.shape = PinShape { kind: PinShapeKind::Picture, ..round.pins.shape.clone() };
    engine.set_settings(&bare);
    assert_eq!(frame(&mut engine).pins_shown, 1);
    assert_eq!(pin_at(&engine, x, y + 30.0), Some(1));
}

#[test]
fn a_pin_keeps_its_points_on_a_coarser_display() {
    // At one pixel a point the bare picture is half the reference's side.
    let mut bare = settings();
    bare.pins.shape.kind = PinShapeKind::Picture;
    let Some(mut engine) = engine_at(&bare, 1.0) else { return };
    engine.set_pins(vec![pin(1, 55.75, 37.62, 1)]);
    assert_eq!(frame(&mut engine).pins_shown, 1);
    // A tap finds it on its half, and not beyond.
    let (x, y) = (f64::from(WIDTH / 2), f64::from(HEIGHT / 2));
    assert_eq!(engine.pin_at(x, y - 27.0), Some(1));
    assert_eq!(engine.pin_at(x, y - 60.0), None);
}
