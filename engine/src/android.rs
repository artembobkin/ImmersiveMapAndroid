// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The binding. Kotlin takes a `Surface`'s native window with
//! `NativeWindows.acquire` (JNI, below) and makes an `ImmersiveMapEngine`
//! over it, which owns the window from then on. The engine's calls come
//! from the view's render thread; the lock UniFFI's objects need is never
//! contended. A call that fails logs why and leaves the engine as it was,
//! except the constructor, which throws `MapEngineError`.

use std::ptr::NonNull;
use std::sync::{Arc, Mutex, MutexGuard};

use jni::JNIEnv;
use jni::objects::{JClass, JObject};
use jni::sys::jlong;
use map_render::labels::atlases::LabelImages;
use map_render::scene::FogSettings;
use map_render::{GlyphHost, LabelLanguage, LabelSettings, MapEngine, OverviewSettings, SystemFonts, TileSettings};
use map_style::style::default::ProtomapsBasemapMapStyle;
use ndk::native_window::NativeWindow;
use raw_window_handle::{AndroidDisplayHandle, AndroidNdkWindowHandle, RawDisplayHandle, RawWindowHandle};

fn init_logging() {
    android_logger::init_once(android_logger::Config::default().with_max_level(log::LevelFilter::Info).with_tag("ImmersiveMap"));
}

/// The native window of a `Surface`, with a reference of its own, as a
/// number: 0 for a `Surface` with none. The reference is the caller's to
/// hand to `ImmersiveMapEngine`, which takes it over.
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_artembobkin_immersivemap_NativeWindows_acquire(env: JNIEnv, _class: JClass, surface: JObject) -> jlong {
    init_logging();
    // Safety: `surface` is a live `android.view.Surface` for the length of this call.
    match unsafe { NativeWindow::from_surface(env.get_raw().cast(), surface.as_raw().cast()) } {
        Some(window) => {
            let pointer = window.ptr().as_ptr() as jlong;
            // The reference goes with the number, to the engine that takes it.
            std::mem::forget(window);
            pointer
        }
        None => {
            log::error!("the Surface has no native window");
            0
        }
    }
}

/// Why an engine could not be made.
#[derive(Debug, uniffi::Error)]
pub enum MapEngineError {
    /// The window, the GPU or the device refused: the reason says which.
    Creation { reason: String },
}

impl std::fmt::Display for MapEngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Creation { reason } => write!(f, "the engine could not be made: {reason}"),
        }
    }
}

impl std::error::Error for MapEngineError {}

/// The overview of the globe the app ships: the archive's bytes (the
/// library's `overview.pmtiles` asset, from the core's `map-assets`),
/// whether it is laid into the tiles, and the camera zoom its credit is
/// shown up to. The core's `OverviewSettings`.
#[derive(uniffi::Record)]
pub struct EngineOverview {
    /// None for an app that ships none: the overview zooms draw the tiles' own land cover.
    pub archive: Option<Vec<u8>>,
    pub is_enabled: bool,
    pub credit_maximum_zoom: f64,
}

/// The images the labels are drawn from, as the app ships them (the
/// library's `atlas.webp`, `atlas_thin.webp` and `poi_sprites.webp` assets,
/// from the core's `map-assets`). With them the tiles lay their labels out.
#[derive(uniffi::Record)]
pub struct EngineLabelImages {
    pub text_atlas: Vec<u8>,
    pub thin_text_atlas: Vec<u8>,
    pub poi_sprites: Vec<u8>,
}

/// The system's fonts, as the app's Kotlin gives them (`SystemFonts`, over
/// `android.graphics.Paint`): what measures and draws the pieces of the
/// map's text, so the names are written in every script the device has a
/// font for, shaped and fallen back as the system does. Measured from the
/// threads that parse the tiles, drawn from the render thread. The core's
/// `map_render::SystemFonts`; sizes are in pixels at the atlas's em, 48.
#[uniffi::export(with_foreign)]
pub trait EngineFonts: Send + Sync {
    /// A piece's advance and the box of its picture from its place on the
    /// baseline, y up: advance, left, bottom, right, top. The box is whole
    /// pixels with a margin of 8 round the ink, empty for a piece that
    /// draws nothing or is wider than 1536 or taller than 256.
    fn measure(&self, text: String, bold: bool) -> Vec<f32>;
    /// The starts of the words of a text, as UTF-16 offsets.
    fn word_starts(&self, text: String) -> Vec<u32>;
    /// The height of a line in ems.
    fn line_height(&self, bold: bool) -> f32;
    /// What tells these fonts from another system's.
    fn identity(&self) -> String;
    /// The coverage of a piece in the box `measure` gave it, white on
    /// nothing: `width` by `height` bytes, the top row first, the pen at
    /// `-left` across and `top` down.
    fn draw(&self, text: String, bold: bool, left: i32, top: i32, width: u32, height: u32) -> Vec<u8>;
}

/// The app's fonts as the core takes them.
struct Fonts(Arc<dyn EngineFonts>);

impl GlyphHost for Fonts {
    fn measure(&self, text: &str, bold: bool) -> [f32; 5] {
        // A measure that is not five numbers draws nothing.
        self.0.measure(text.to_owned(), bold).try_into().unwrap_or([f32::NAN; 5])
    }

    fn word_starts(&self, text: &str) -> Vec<u32> {
        self.0.word_starts(text.to_owned())
    }

    fn line_height(&self, bold: bool) -> f32 {
        self.0.line_height(bold)
    }

    fn identity(&self) -> String {
        self.0.identity()
    }
}

impl SystemFonts for Fonts {
    fn draw(&self, text: &str, bold: bool, left: i32, top: i32, width: u32, height: u32) -> Vec<u8> {
        self.0.draw(text.to_owned(), bold, left, top, width, height)
    }
}

/// The night as the core's preset style file has it (`presets::NIGHT_FILE`):
/// the map's style with the night's theme laid over the day's, and the sky.
struct NightLook {
    style: ProtomapsBasemapMapStyle,
    sky_color: [f64; 3],
    horizon_color: [f64; 3],
}

/// The night, read once; `None`, logged, for a preset this build cannot read.
fn night_look() -> Option<&'static NightLook> {
    static LOOK: std::sync::OnceLock<Option<NightLook>> = std::sync::OnceLock::new();
    LOOK.get_or_init(|| read_night().map_err(|why| log::error!("the night's style file cannot be read: {why}")).ok()).as_ref()
}

fn read_night() -> Result<NightLook, String> {
    use serde_json::Value;
    /// `patch` laid over `base`: an object's fields one by one, anything else whole.
    fn lay(base: &mut Value, patch: &Value) {
        match (base, patch) {
            (Value::Object(base), Value::Object(patch)) => {
                for (key, value) in patch {
                    match base.get_mut(key) {
                        Some(slot) if slot.is_object() && value.is_object() => lay(slot, value),
                        _ => {
                            base.insert(key.clone(), value.clone());
                        }
                    }
                }
            }
            (base, patch) => *base = patch.clone(),
        }
    }
    let file = map_style_file::read(map_style_file::presets::NIGHT_FILE).map_err(|why| format!("{why:?}"))?;
    let patch = map_style_file::to_engine_json(&file.settings);
    let mut theme = serde_json::to_value(&ProtomapsBasemapMapStyle::default().theme).map_err(|why| why.to_string())?;
    lay(&mut theme, &patch["mapStyle"]["theme"]);
    let style = ProtomapsBasemapMapStyle::new(serde_json::from_value(theme).map_err(|why| why.to_string())?);
    let rgb = |key: &str| -> Result<[f64; 3], String> { serde_json::from_value(patch["scene"]["fog"][key].clone()).map_err(|why| format!("{key}: {why}")) };
    Ok(NightLook { style, sky_color: rgb("skyColor")?, horizon_color: rgb("horizonColor")? })
}

/// The engine with the window it draws to, which must outlive the surface made of it.
struct Drawing {
    engine: MapEngine,
    _window: NativeWindow,
}

/// The map's engine, drawing to one native window.
#[derive(uniffi::Object)]
pub struct ImmersiveMapEngine {
    drawing: Mutex<Drawing>,
}

#[uniffi::export]
impl ImmersiveMapEngine {
    /// An engine drawing to `window`, a number `NativeWindows.acquire` gave,
    /// which it takes over (released with the engine, or at once when it
    /// cannot be made). `width` by `height` pixels at `density` pixels a
    /// point, the tiles it fetches kept under `cache_dir`, with `overview`
    /// laid into them, their labels when `labels` brings the images, their
    /// text in the system's fonts when `fonts` brings them (else from the
    /// baked atlases of `labels`), and the trees of the woods and the parks
    /// when `tree_model` brings the model (the library's
    /// `tree_broadleaf.immtree` asset, from the core's `map-assets`).
    #[uniffi::constructor]
    #[allow(clippy::too_many_arguments)]
    pub fn new(window: i64, cache_dir: String, width: i32, height: i32, density: f32, overview: EngineOverview, labels: Option<EngineLabelImages>, fonts: Option<Arc<dyn EngineFonts>>, tree_model: Option<Vec<u8>>) -> Result<Arc<Self>, MapEngineError> {
        init_logging();
        let failed = |reason: String| {
            log::error!("the engine could not be made: {reason}");
            MapEngineError::Creation { reason }
        };
        let pointer = NonNull::new(window as *mut ndk_sys::ANativeWindow).ok_or_else(|| failed("no native window".to_owned()))?;
        // Safety: the number is `acquire`'s, with the reference it took, handed over once.
        let window = unsafe { NativeWindow::from_ptr(pointer) };
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = wgpu::Backends::VULKAN;
        let instance = wgpu::Instance::new(descriptor);
        let window_handle = AndroidNdkWindowHandle::new(window.ptr().cast());
        let target = wgpu::SurfaceTargetUnsafe::RawHandle { raw_display_handle: Some(RawDisplayHandle::Android(AndroidDisplayHandle::new())), raw_window_handle: RawWindowHandle::AndroidNdk(window_handle) };
        // Safety: the window is kept beside the engine and dropped after it, so it outlives the surface.
        let surface = unsafe { instance.create_surface_unsafe(target) }.map_err(|error| failed(error.to_string()))?;
        let (width, height) = (width.max(1) as u32, height.max(1) as u32);
        let mut tiles = TileSettings::hosted(Some(cache_dir.into()));
        tiles.overview = OverviewSettings { is_enabled: overview.is_enabled, credit_maximum_zoom: overview.credit_maximum_zoom };
        if let Some(archive) = overview.archive {
            tiles = tiles.with_overview(Arc::from(archive));
        }
        if let Some(model) = tree_model {
            tiles = tiles.with_tree_model(Arc::from(model));
        }
        if let Some(images) = labels {
            tiles = tiles.with_labels(LabelImages { text_atlas: Arc::from(images.text_atlas), thin_text_atlas: Arc::from(images.thin_text_atlas), poi_sprites: Arc::from(images.poi_sprites) });
        }
        if let Some(fonts) = fonts {
            tiles = tiles.with_system_glyphs(Arc::new(Fonts(fonts)));
        }
        let engine = pollster::block_on(MapEngine::with_surface(&instance, surface, width, height, f64::from(density), &tiles)).map_err(|error| failed(error.to_string()))?;
        for line in engine.gpu_report().lines() {
            log::info!("{line}");
        }
        Ok(Arc::new(Self { drawing: Mutex::new(Drawing { engine, _window: window }) }))
    }

    pub fn resize(&self, width: i32, height: i32) {
        self.engine().resize(width.max(1) as u32, height.max(1) as u32);
    }

    /// Draws a frame. The number of tiles drawn, -1 for a frame that failed.
    pub fn render(&self) -> i32 {
        match self.engine().render() {
            Ok(stats) => stats.tiles as i32,
            Err(why) => {
                log::error!("the frame was not drawn: {why}");
                -1
            }
        }
    }

    /// The credits of the map's data to show at the camera's zoom now, in
    /// order: the badge's line. A credit comes and goes with the zoom.
    pub fn visible_credits(&self) -> Vec<String> {
        self.engine().visible_credits()
    }

    /// Whether tiles are on their way: the view draws again until they land.
    pub fn is_loading(&self) -> bool {
        self.engine().is_loading()
    }

    /// How long until a tile that could not be fetched may be asked for
    /// again, in milliseconds, and nothing with no tile waiting. A tile is
    /// asked for by the frame that wants it, so the view draws one frame
    /// then: without it the map keeps its hole until the next gesture.
    pub fn retry_after_millis(&self) -> Option<i64> {
        self.engine().retry_after().map(|pause| i64::try_from(pause.as_millis()).unwrap_or(i64::MAX))
    }

    /// The network is back, which the view hears from the system: the
    /// tiles whose request never reached a server are asked for by the
    /// next frame. Whether there were any: the view draws a frame then.
    pub fn network_returned(&self) -> bool {
        self.engine().network_returned()
    }

    /// Whether labels are fading: the view draws every vsync until they end.
    pub fn is_fading(&self) -> bool {
        self.engine().is_fading()
    }

    /// A drag by a distance in points.
    pub fn pan(&self, delta_x: f64, delta_y: f64) {
        self.engine().pan(delta_x, delta_y);
    }

    /// The drag ended with no fling: a cancelled touch, or a second finger.
    pub fn end_pan(&self) {
        self.engine().end_pan();
    }

    /// The drag ended with the finger moving at a velocity, points per
    /// second, at `now`, seconds: on the globe a fast enough release keeps it
    /// turning, slowing to a stop. True when it does: the view draws while
    /// `advance_animations` says so.
    pub fn end_pan_with_velocity(&self, velocity_x: f64, velocity_y: f64, now: f64) -> bool {
        self.engine().end_pan_with_velocity(velocity_x, velocity_y, now)
    }

    /// A pinch by `scale` about a point of the view, in points from its top left.
    pub fn zoom_about(&self, scale: f64, focus_x: f64, focus_y: f64) {
        self.engine().zoom_about(scale, focus_x, focus_y);
    }

    /// A turn of the map by an angle, radians.
    pub fn rotate(&self, delta: f64) {
        self.engine().rotate(delta);
    }

    /// A two-finger turn by the fingers' angle, radians, clockwise on screen positive: the map turns with them.
    pub fn rotate_by_gesture(&self, angle: f64) {
        self.engine().rotate_by_gesture(angle);
    }

    /// A double tap at a point, in points from the view's top left: a flight one level in toward it, starting at `now`, seconds.
    pub fn double_tap_zoom(&self, x: f64, y: f64, now: f64) {
        self.engine().double_tap_zoom(x, y, now);
    }

    /// Moves the camera's animations, the fling's inertia and the double tap's flight, to `now`, seconds. True while one goes on.
    pub fn advance_animations(&self, now: f64) -> bool {
        self.engine().advance_animations(now)
    }

    /// Stops the camera's animations where they are.
    pub fn cancel_animations(&self) {
        self.engine().cancel_animations();
    }

    /// Draws the map by night, or by day again: the core's night style
    /// file, or the built-in day. The tiles on screen stay until the ones
    /// in the new palette land: the view draws frames while `is_loading`
    /// says so.
    pub fn set_night(&self, night: bool) {
        let mut engine = self.engine();
        let mut scene = engine.scene_settings();
        scene.fog = FogSettings::day();
        // The horizon takes the new map's colour, as under the core's old night.
        scene.ground_fog.color = None;
        let style = match (night, night_look()) {
            (true, Some(look)) => {
                scene.fog.sky_color = look.sky_color;
                scene.fog.horizon_color = look.horizon_color;
                look.style.clone()
            }
            _ => ProtomapsBasemapMapStyle::default(),
        };
        engine.set_map_style(style);
        engine.set_scene_settings(scene);
    }

    pub fn is_night(&self) -> bool {
        night_look().is_some_and(|look| *self.engine().map_style() == look.style)
    }

    /// The labels from now on: whether the map has them, and the language
    /// of their names by its code (`"en"`, `"ru"`, `"pt-BR"`; the names
    /// are looked up by its language part). The tiles are made again; the
    /// ones on screen stay until the new ones land, and the view draws
    /// frames while `is_loading` says so. Nothing happens when the labels
    /// are already so.
    pub fn set_labels(&self, enabled: bool, language: String) {
        let mut engine = self.engine();
        let settings = LabelSettings { is_enabled: enabled, language: LabelLanguage::new(&language), ..engine.label_settings() };
        engine.set_label_settings(settings);
    }

    /// Whether the map has labels.
    pub fn labels_enabled(&self) -> bool {
        self.engine().label_settings().is_enabled
    }

    /// The labels' language, its code normalized (`"pt-br"`).
    pub fn label_language(&self) -> String {
        self.engine().label_settings().language.code().to_owned()
    }

    /// A tilt of the camera by an angle, radians.
    pub fn tilt(&self, delta: f64) {
        self.engine().tilt(delta);
    }

    /// A two-finger tilt drag by a vertical distance in points, down tilting further.
    pub fn tilt_by_drag(&self, translation_y: f64) {
        self.engine().tilt_by_drag(translation_y);
    }

    /// The camera at a latitude and longitude in degrees, the bearing and the pitch in radians. True when taken.
    pub fn set_camera_position(&self, latitude: f64, longitude: f64, zoom: f64, bearing: f64, pitch: f64) -> bool {
        match self.engine().set_camera_position(latitude, longitude, zoom, bearing, pitch) {
            Ok(()) => true,
            Err(why) => {
                log::warn!("the camera position was not taken: {why}");
                false
            }
        }
    }
}

impl ImmersiveMapEngine {
    /// The engine, for one call. A call that panicked mid-way leaves it as it left it.
    fn engine(&self) -> EngineGuard<'_> {
        EngineGuard(self.drawing.lock().unwrap_or_else(|poisoned| poisoned.into_inner()))
    }
}

struct EngineGuard<'a>(MutexGuard<'a, Drawing>);

impl std::ops::Deref for EngineGuard<'_> {
    type Target = MapEngine;
    fn deref(&self) -> &MapEngine {
        &self.0.engine
    }
}

impl std::ops::DerefMut for EngineGuard<'_> {
    fn deref_mut(&mut self) -> &mut MapEngine {
        &mut self.0.engine
    }
}
