// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! The Android renderer. The camera, the presentation, the tile coverage,
//! the tile parse and the style are the core's crates, and this one loads
//! the tiles and draws what they resolve with Vulkan (`vulkan`), on the
//! shaders of `map-shaders`, the ones ImmersiveMap Web draws with.
//!
//! It draws into an Android window, or into a picture of its own with none,
//! so it runs and is tested on the machine it is written on too. A host
//! hands the engine its window and its gestures.

pub mod camera_follow;
pub mod camera_motion;
pub mod engine;
pub mod frame;
pub mod globe;
pub mod ground_fog;
pub mod ground_scale;
pub mod horizon;
pub mod labels;
pub mod layers;
pub mod output;
pub mod pins;
pub mod post_processing;
pub mod model_tiles;
pub mod relief;
pub mod render_layer;
pub mod road_tiles;
pub mod scene;
pub mod scene_models;
pub mod screen;
pub mod settings;
pub mod ground_shade;
pub mod shadow_pass;
pub mod shadows;
pub mod starfield;
mod coverage_grid;
pub mod tile_grid;
pub mod tiles;
pub mod versioned_tiles;
pub mod vulkan;
pub mod yuv;

pub use tiles::loader::LabelSettings;
pub use labels::system_glyphs::{GlyphChoice, GlyphHost, SystemFonts};
pub use engine::{EngineError, FrameStats, MapEngine, SceneDemand, OVERVIEW_CREDIT, OverviewSettings, OverviewSource, TileArchiveLocation, TileSettings};
pub use map_style::support::{LabelFallbackPolicy, LabelLanguage};
pub use globe::GlobeLightSettings;
pub use relief::settings::{GroundReliefEncoding, GroundReliefSettings, ImmersiveMapTerrainSource, TerrainSurroundingsSettings};
pub use relief::lifts::{TerrainSurroundings, TerrainSurroundingsKind};
pub use map_camera::flight::{FlightAltitude, FlightRoute};
pub use labels::prepare::LabelBaseSettings;
pub use settings::{PostProcessingSettings, Weather, AttributionPosition, AttributionSettings, AttributionSize, BuildingTilesSettings, GestureSettings, LabelGlyphs, MapSettings, BuildingModelsSettings, ModelPartLimits, RoadArchiveSettings, RenderLoopSettings, SettingsError, TileDepth, TileLoadingSettings};
pub use scene_models::{DiskFiles, ModelFiles, PathAnimation, PathResult, SceneModel, SceneModelHit};
pub use model_tiles::ModelTileStats;
pub use road_tiles::RoadTileStats;
pub use scene::{AtmosphereSettings, ExtrusionSettings, FogSettings, GroundFogSettings, ModelLight, ModelLightingSettings, SceneLightSettings, SceneSettings, SpaceSettings, StarfieldSettings, TreeSettings};
