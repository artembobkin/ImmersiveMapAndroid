# ImmersiveMap Android

[![License](https://img.shields.io/github/license/artembobkin/ImmersiveMapAndroid?style=flat-square)](LICENSE)

ImmersiveMap Android is the Android port of [ImmersiveMap](https://github.com/artembobkin/ImmersiveMap), the Swift and Metal map engine for Apple platforms. The engine is Rust, drawing with Vulkan, and the library an app adds is Kotlin with a Jetpack Compose entry.

It shares its engine code with [ImmersiveMap Web](https://github.com/artembobkin/ImmersiveMapWeb) through [ImmersiveMapCore](https://github.com/artembobkin/ImmersiveMapCore): the camera, the presentation, the tile coverage, the tile parse and the style are the same Rust on both.

## State

This is the start of the port. What works:

- The flat map: the hosted tiles, each read at an address of its own and kept in a cache on disk, parsed on loader threads and drawn with ImmersiveMap Web's own shaders: the ground, the lines and the roads.
- The globe at low zoom, lit by the sun, with its polar caps, unrolling into the plane between zoom 6 and 7.
- The overview of the globe: the biomes, lakes and roads ImmersiveMapCore ships (`map-assets`), laid into the tiles of zooms 0 to 7, as on the web and iOS (`ImmersiveMapOverview`). Its credit, "Biomes © RESOLVE, CC BY 4.0", shows beside the tiles' below zoom 8.
- The names and the POIs over the map: place and country names, the POIs with their icons, the route numbers on their plates and, on the plane, the street names along their streets, kept apart by the shared collision solve and faded in and out, on the plane, the globe and through the unroll. The names of the seas, the lakes and the oceans lie on the water itself and grow with the map. Their fonts and icons are ImmersiveMapCore's (`map-assets`).
- Day and night: the two style files ImmersiveMapCore ships (`map-style-file`'s `presets`), each whole, given to the map as `ImmersiveMapStyleFile.day` and `ImmersiveMapStyleFile.night`. The map stays on screen while it changes file.
- The labels on or off (`ImmersiveMapState.setLabelsEnabled`), and their language (`setLabelLanguage`, a code such as `"ru"`): the device's language by default, as the npm package's `labels.isEnabled` and `labels.language`. The names are written with the device's own fonts, in every script it has a font for (Arabic, Hindi, Japanese, Chinese and the rest), shaped as the system shapes them; a style file whose `labels.glyphs` is `baked` draws them from the library's atlases instead, Latin and Cyrillic only, the same on every device, and `labels(glyphs = ImmersiveMapGlyphs.BAKED)` says so over the file. The map stays on screen while its tiles are made again.
- The buildings on the plane, from zoom 14: they rise out of the ground as their tiles arrive, in the day's or the night's colours. From zoom 16 they hide the street names behind them, and the name of a building stands on its roof.
- The trees of the woods and the parks among them, from zoom 14, drawn with a lighter model below zoom 16.5, rising with their tiles in the day's or the night's colours. The tree model is ImmersiveMapCore's (`map-assets`).
- The shadows of the sun on the plane, coming in between zoom 14 and 15: the buildings cast them on the ground and on each other through the light's two windows, a sharp near one and a coarse far one, and each tree lays a soft one under its crown. A window's map is drawn again only when the camera leaves it or what casts changes, as on the web, so a map that stands still or pans a little reads the map it has: on a Pixel 10a drawing both maps every frame took more power than the rest of the shadows together. The `shadows()` modifier sets them, its zoom curves as the Swift engine's (`ImmersiveMapZoomCurve`).
- The far rings' ground from pictures of its tiles, as on the web and iOS: a tile the coverage places far from the camera has its fills drawn once into a picture of 64 or 128 texels with its smaller levels, and the frames draw the picture on its square, read along the slant of the ground (`tiles.rasterization`). The horizon backdrop is such a picture too. A file that keeps the globe past zoom 7 has the pictures on the sphere as well. Each picture is drawn in a pass of its own whose samples never leave the GPU's tile memory, where the web keeps an atlas and copies out of it. Over Europe at zoom 8.3 toward the horizon a Pixel 10a's GPU works 1.2 ms a frame with them and 1.7 ms without.
- The app's pins, as the Swift engine's: pictures in a frame standing on their coordinates over the labels, changed through an `ImmersiveMapPinsController` (add, move, update, merge, remove). A pin glides to a new coordinate, a selected one breathes, crowded pins push apart on cones to their places and gather into flowers (the core's solver, the one the web runs), a merged pin wears a counter, and a tap finds the topmost pin (`onPinTap`). The frame is the bubble, a circle, a rounded rectangle, SVG path data, a mask or the bare picture (`pinSettings(shape = ...)`). A pin's bitmap is drawn into the atlas when the pin first comes into view, a few a frame, and the atlas takes its memory a page of 1024 texels at a time, 4 MB each, where the other engines take the whole of it up front. Nothing of the pins is made until the map has one.
- The app's 3D models, as the Swift engine's scene models: glTF 2.0 (`.gltf`, `.glb`) and OBJ files of the app's assets or the device, standing at their coordinates on the plane, the globe and through the unroll, changed through an `ImmersiveMapSceneModelsController` (add, move, turn, scale, lift, remove, and `animate` along an `ImmersiveMapGeoPath` with a completion). They are lit as the buildings are, cast the sun's shadows through the same two windows, and a model sunk below the surface can cut its pit into the ground (`cutsIntoGround`). A tap finds the nearest model under the finger (`onSceneModelTap`), and the selection holds one (`ImmersiveMapSelection.Kind.sceneModel`). A file is read and its mesh made on a thread of the models' own, models of one file share one mesh, and a map with no model compiles and uploads nothing for them.
- The model archive (`modelArchive`, `modelArchiveSettings`): the 3D models of the map's buildings from a PMTiles archive of model tiles, the hosted one in the engine's style files, on the plane from zoom 14 at three levels of detail by the camera's zoom. The tiles in view are read over range requests on four threads, kept on disk, drawn with their ASTC textures where the GPU reads them and decoded where it does not, held in memory within a budget, and a tile that failed is asked for again after a pause. The models rise as they land and cast the sun's shadows. The map's own building under a model is not left out yet: the model is drawn a little nearer (`depthBias`) and covers it.
- Smooth edges when the app asks (the `msaa()` modifier), as the other engines' `msaa`: the world is drawn with four samples a pixel, which never leave the GPU's tile memory. Off by default: the GPU works about a half more for it.
- The settings set in code over a style file, by modifiers as the Swift engine's: `ImmersiveMapSettings(ImmersiveMapStyleFile.day).msaa().zoomRange(maximum = 18.0)`. There are modifiers for the camera's ranges, bounds and gestures, the globe, the tiles' source and depth, the overview, the labels, the sky, the fog, the sun, the buildings, the trees, the shadows, the far rings' pictures, the ground relief and the pins.
- The camera of the shared core: drag, pinch about a point, two-finger turn and tilt, the double tap's flight, the zoom and pitch ranges.
- The camera from the app's code, as the Swift engine's `ImmersiveMapCameraController`: `jump`, `fly` along the great circle or the plane's line, straight or up over the Earth first, with a completion that says whether it landed, `cancelFlight`, where the camera stands now and a callback when it moves or the user takes it, and the coordinate under a point of the view and the point of a coordinate, on the plane, the globe and the unroll between them.
- The selection, as the Swift engine's `ImmersiveMapSelectionController`: a tap on a pin selects it, a tap on the bare map lets go of it and is told to the app (`onMapBackgroundTap`), and the app selects and clears from code.
- The camera's motion as the style file states it: the globe pulled upright as it zooms out (`globeUprightPull`), the bearing held within a limit that on the globe opens with the zoom (`bearingLimit`, `globeBearingLimit`), the elastic bounds drawing the camera back, a tilt eased to where the fingers put it, the share of a pinch that keeps the map under the fingers, and the double tap's zoom on or off (`doubleTapZoom`), a tap acting at once with it off.
- The tiles' requests and their keep, as the style file states them: headers on every request (`tileArchive`, `tileURLTemplate`), the most tiles loaded at once under the device's cores (`tileParsing`), and the disk the fetched tiles take, how long they stay and whether it is emptied as the app starts (`tileCache`).
- The labels hidden and shown at once with no tile prepared again (`labels(isEnabled)`), or left out of the tiles for a map that never shows one (`labels(isPrepared)`).
- The labels' fades drawn at their own rate with the camera at rest, 30 frames a second in the engine's style files, and a frame at every refresh for measuring (`renderLoopSettings`).
- The drag zones in the bottom corners, as in the Swift engine: one thumb tilts the camera in the leading corner and zooms it in the trailing one (`cameraControlZones`), on in the engine's style files.
- The theme of the built-in style changed from code (`mapTheme`): a colour, a size or a switch by its path in the style file, in the shape the file keeps it in.
- FXAA over the finished frame (`fxaa`, `postProcessingSettings`): a last pass that smooths the buildings' outlines. A map without it has neither the pass nor the picture it reads, and the switch is taken with the map on screen.
- The flattened ground (`groundFlattening`): the deepest tiles' ground fills as one layer of triangles cut to a grid, as the style file says, so the near ground stays whole with the camera in the street.
- The ground relief, as the Swift engine's (`groundRelief`): the flattened ground raised by terrain tiles from the zoom the relief appears at and collapsed back into the plane past the zoom it collapses at, or where the source has no tile, with the heights exaggerated if asked. The slopes are shaded pixel by pixel, the mountains cast the sun's shadows, the buildings stand and the names ride on the terrain, and the camera's gestures keep it above the ground. The terrain tiles load a few at once, nearest first, and those the frame stopped reading are kept for a zoom or a pan back. Off in the engine's style files. As in Swift, the pins, the annotations, the 3D models, `coordinateAt` and the point of a coordinate keep to the base plane, and `jump` and `fly` are set outright, with no clearance over the ground.
- The terrain's source (`terrain`, `ImmersiveMapTerrainSource`): a URL template of PNG or WebP tiles in the Terrarium or the Mapbox encoding, with the credit its licence asks for on the attribution line while the relief stands. Mapterhorn's open global terrain in the engine's style files.
- The country around the camera read as mountains or a plain (`onTerrainSurroundingsChange`, `ImmersiveMapTerrainSurroundings`, tuned by `terrainSurroundings`): the span of the terrain's heights over a disc around the point the camera looks at, smoothed over time, as a kind with hysteresis and a mountainousness from 0 to 1, with every change and null off the terrain. The still and the video wait for the terrain tiles as for the map's.
- The air over the mountains (`mountainGroundFog`, `noMountainGroundFog`): a second ground fog the frame blends toward by the mountainousness, so a pan from a plain into a range fades one air into the other.
- The overview from an archive of the app's or one the style file carries (`overviewTiles(source = …)`).
- The badge of the data's credits as the Swift engine draws it: one line with no plate, each glyph in a dark halo, the engine's own credit first. Its size, corner, margin, colour and the credit of an app's own data are settings (`attributionSettings`, `attribution`), and a line too wide for the map scrolls from its start to its end and back.
- The space round the globe left unpainted (`transparentSpace`), so the app's own background shows through and around it. Such a map is drawn in the view's own layer, and every other map on a surface of its own, which the system shows for the least work.
- The style file's settings from code, as the Swift engine's modifiers patch them: the rest of the camera's (`cameraSettings`), how the globe gives way to the plane (`presentationSettings`), the labels' layout (`labelLayout`), the space and its stars (`spaceColor`, `starfield`), the light's direction (`sceneLight`), the atmosphere, the sky, the ground fog and the globe's night, each with its curves by the zoom.
- Rendering on demand: a frame is drawn at the next vsync after something asks for one, and nothing is drawn while nothing moves.
- The camera along a path (`ImmersiveMapCameraController.follow`, `cancelFollow`): the waypoints of an `ImmersiveMapGeoPath` joined by great circles, travelled by arc length on a linear or an easing curve, with the path's course up the screen. The camera trails its point by a half life, which rounds the corners, and keeps its own zoom and pitch unless the options name them. A finger, another camera command or the cancel ends the travel, and the completion is called once.
- The camera's snapshot (`currentCameraSnapshot`, `onCameraSnapshotChanged`): its position, how far it may turn and tilt where it stands, the surface under it and the metres of ground a dp spans. `ImmersiveMapCameraPosition.metersPerDp`, `zoom` and the two `fitting` give the scale at a zoom and the camera that fits a circle or a region into a view less a padding.
- The on-screen camera controls (`ImmersiveMap(cameraControls = true)`, `ImmersiveMapCameraControlPanel`): the bearing and the pitch by buttons and sliders, held to the camera's limits and eased by `setCameraAngleTarget`. They need no controller of the app's. `cameraPosition` is where the camera stands when the map appears.
- `controlsHidden` hides the controls drawn over the map, the camera's panel and the drag zones, for a clean frame. `onFrameRendered` reports every frame drawn: its index, the render thread's time, when it is expected on the display, the tiles it draws and those still to come.
- Annotations (`ImmersiveMap(annotations = ImmersiveMapAnnotations(…))`): composables of the app's own kept over places of the map, placed by the projection of the frame its pins are drawn by and faded over the globe's horizon. The engine holds each place's projection basis and hands a frame's points over as bytes, and a moving map places the composables anew without composing or measuring them. A touch on one is its content's, a touch beside them the map's.
- The tile grid (`ImmersiveMap(tileGrid = ImmersiveMapTileGridController())`): the grid of XYZ tiles an app's user picks tiles on, drawn over the map and its names and under the pins, on the plane, the globe and the unroll alike. A tap selects a tile and a second one lets it go. The controller holds the selected tiles, changes them from code, tells every change (`onSelectionChanged`) and every tap refused (`onTapRejected`), and gives a tile a text of the app's own (`labelProvider`). `tileGridSettings` and `tileGridSelection` set the zooms, the look, the gesture, the limit and the bounds a tap may select in. A map without a grid compiles and uploads nothing for it.
- The layers of the app's own data, as the Swift engine's (`ImmersiveMap(layers = ImmersiveMapLayersController())`): zones, lines and points of the sources an app registers under a name, a GeoJSON file, a GeoJSON document in memory or shapes built in code, each `ImmersiveMapLayer` saying which source it draws, in which styles, at which zooms. They lie on the ground under the names and the buildings, on the plane, the globe and the unroll alike. A source is read off the render thread when a layer first draws it, the layer's mesh is built by ImmersiveMapCore (`layer-mesh`) and kept on disk, so the next launch draws it without reading the source, and the shapes held in memory are bounded (`inputLimitBytes`, `cacheLimitBytes`, `onSourceFailed`). A tap finds the shape under it, a layer's points before its lines before its zones (`onLayerTap`), and the selection can hold one (`ImmersiveMapSelection.Kind.layer`). A map without layers compiles and uploads nothing for them.
- The camera's padding (`cameraPadding`, and the `padding` of `jump` and `fly`): the point the camera looks at is drawn at the middle of the view less the padding, for a map under a sheet or a bar. The projection is shifted, so the globe, the horizon, the stars, the taps and a pinch's still point all follow, and the whole view is still drawn. A flight eases the padding on its own curve.
- A still of the map with no view (`ImmersiveMapStillRecorder`, `ImmersiveMapStillConfiguration`, `ImmersiveMapFrameFormat`): a suspending `capture` of the settings, a camera, pins and 3D models draws with an engine of its own to a Vulkan image, waits for the tiles and the fades, takes the frame at a fixed scene time and returns a `Bitmap`. The live map keeps its state, and the two share the tiles on the device.
- A camera tour (`ImmersiveMapCameraTourController`, `ImmersiveMapCameraTourShot`): a flight and a hold for each shot, once or in a loop, ended by `stop` or by the user's finger.
- A tour as a video file (`ImmersiveMapTourVideoRecorder`, the map's `tourVideoRecorder`): the tour is drawn frame by frame at a fixed step by a second engine with no window, each frame waiting for its tiles, and encoded by the device's HEVC or H.264 encoder (`MediaCodec`) into an MP4 with exact frame times, BT.709. The pins and the app's annotations are in the frames as they were when the export started.
- A map kept warm (`viewReuse`, `viewReuseSettings`): when the map's surface leaves, its screen left or the app in the background, the engine lets go of the window and keeps its pipelines, atlases and tiles in memory for `parkedTimeToLive`. A surface that comes in that time is drawn to at once, and the next `ImmersiveMap` of the activity takes the kept map over with its camera. The engine is let go of when the time is up, when the system asks for memory, and with its activity.
- The debug panel (`debugPanel`, `debugSettings`): the camera's place, what the frames draw (the surface, the planning zoom, the tiles drawn, on their way and in memory, the labels, the pins) and what they cost the CPU and the GPU, with the zoom badge in the top trailing corner. It is told of the frames four times a second, and costs nothing while it is off.

What is not there yet: everything else the other ports draw.

It runs on a Lenovo TB373FU (Mali-G615, Android 16).

## Layout

- `renderer/`: the renderer, a Rust crate on Vulkan (`src/vulkan`): the tiles, the frame and the drawing, with the camera, the tile parse, the style and the shaders from ImmersiveMapCore, pinned to a commit. It draws off the screen too, so its tests run on the host and on a device.
- `engine/`: the binding, a Rust crate built as the library the app loads. `src/android.rs` exports `ImmersiveMapEngine` through [UniFFI](https://mozilla.github.io/uniffi-rs/), and one hand-written JNI call that UniFFI cannot make: the native window of a `Surface`.
- `immersivemap/`: the Android library. Its build compiles the engine with cargo-ndk, generates the Kotlin binding with UniFFI (`engine/uniffi.toml`), writes the core's assets into the library's (`engine/engine-assets.rs`: the overview archive, the label images and the tree model, from the pinned core), and writes the open source notices from Cargo's list of the crates the engine links and their licence files (`notices-header.txt` opens them). `ImmersiveMapView` owns the `Surface`, the render thread and the gestures, and `ImmersiveMap` is its Compose entry.
- `app/`: the app the work in progress is run in.

## Building

Needed once:

- A JDK 17 or newer, and the Android SDK with platform 37.2 and NDK 28.2.13676358 (`sdkmanager "platforms;android-37.2" "ndk;28.2.13676358"`). Point `ANDROID_HOME` at the SDK or write `sdk.dir` in `local.properties`.
- Rust with the Android targets and cargo-ndk:

```sh
rustup target add aarch64-linux-android x86_64-linux-android
cargo install cargo-ndk
```

Then:

```sh
./gradlew :app:assembleDebug      # the engine for arm64-v8a and x86_64, the library and the app
./gradlew :app:installDebug       # onto a connected device or a running emulator
```

Android Studio opens the project as it is.

## Testing

The renderer's tests draw frames to a picture on the host's GPU, drive the gestures and compare what is drawn. The tiles they draw are ImmersiveMap Web's fixtures, read from its checkout beside this one or from the folder `FIXTURES` names, and the tests that need them are skipped without. A Mac needs `brew install vulkan-loader molten-vk vulkan-validationlayers`, and every Vulkan call is then checked by the validation layer.

```sh
cd renderer
cargo clippy --all-targets -- -D warnings
cargo test
cd ../engine
cargo clippy --all-targets --features bindgen,assets -- -D warnings
cargo ndk -t arm64-v8a clippy -- -D warnings      # the binding, with ANDROID_NDK_HOME set
cd ..
./gradlew :app:assembleDebug                      # the engine, the Kotlin binding, the library and the app
```

Then run the app on a device and use the map.

## Using it

```kotlin
val map = rememberImmersiveMapState()
ImmersiveMap(ImmersiveMapStyleFile.day, Modifier.fillMaxSize(), map)
// Latitude and longitude in degrees, the bearing and the pitch in radians.
map.setCameraPosition(40.7128, -74.0060, zoom = 14.0, bearing = 0.4, pitch = 1.0)
```

The map is drawn by a style file, the one source of its look: `ImmersiveMapStyleFile.day` and `ImmersiveMapStyleFile.night` are the two the library ships, and `ImmersiveMapStyleFile(bytes)` is a file made in the studio. `ImmersiveMapSettings` are always made of a file, and a modifier sets a value over it and gives new settings:

```kotlin
val settings = ImmersiveMapSettings(ImmersiveMapStyleFile.night)
    .msaa()
    .zoomRange(minimum = 3.0, maximum = 18.0)
    .labelSettings(language = "ru")
    .trees(isEnabled = false)
ImmersiveMap(settings, Modifier.fillMaxSize(), map)
```

The camera is moved through a controller the app holds:

```kotlin
val camera = remember { ImmersiveMapCameraController() }
ImmersiveMap(settings, Modifier.fillMaxSize(), camera = camera)
camera.fly(ImmersiveMapCameraPosition(48.8584, 2.2945, zoom = 15.5, pitch = 1.0f),
    ImmersiveMapCameraFlightOptions(4.seconds, altitudeStyle = ImmersiveMapCameraFlightAltitudeStyle.OVERVIEW_FIRST)) { landed -> }
```

Pins are kept by a controller the app holds, and changed through it from any thread:

```kotlin
val pins = remember { ImmersiveMapPinsController() }
ImmersiveMap(settings.pinSettings(shape = ImmersiveMapPinShape.circle), Modifier.fillMaxSize(), map, pins,
    onPinTap = { tap -> pins.update(tap.pin.id, isSelected = !tap.pin.isSelected) })
pins.add(ImmersiveMapPin(id = 1, GeoCoordinate(48.8584, 2.2945), bitmap))
pins.move(id = 1, latitude = 48.8606, longitude = 2.3376)
```

Pins that show the same `Bitmap` share its place in the map's memory.

The overview of the globe is on in the shipped files, its credit shown up to zoom 8: `overviewTiles(isEnabled = false)` leaves it out. The archive adds 5.5 MB to the app, once whatever its ABIs.

The library's open source notices (the map's data, the Java and Kotlin dependencies, and every Rust crate of the engine with its licence) are `ImmersiveMapNotices.text(context)`, for an app's licences screen. The demo app shows them under Notices.

Android 10 (API 29) and newer, 64-bit devices.

## License

MIT, see [LICENSE](LICENSE).
