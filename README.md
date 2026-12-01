# ImmersiveMap Android

[![License](https://img.shields.io/github/license/artembobkin/ImmersiveMapAndroid?style=flat-square)](LICENSE)

ImmersiveMap Android is the Android port of [ImmersiveMap](https://github.com/artembobkin/ImmersiveMap), the Swift and Metal map engine for Apple platforms. The engine is Rust, drawing with [wgpu](https://wgpu.rs) over Vulkan, and the library an app adds is Kotlin with a Jetpack Compose entry.

It shares its engine code with [ImmersiveMap Web](https://github.com/artembobkin/ImmersiveMapWeb) through [ImmersiveMapCore](https://github.com/artembobkin/ImmersiveMapCore): the camera, the presentation, the tile coverage, the tile parse and the style are the same Rust on both.

## State

This is the start of the port. What works:

- The flat map: the tiles of a PMTiles archive, the hosted one by default, read over HTTP range requests and kept in a cache on disk, parsed on loader threads and drawn with ImmersiveMap Web's own shaders: the ground, the lines and the roads.
- Day and night: the built-in style's two palettes (`ImmersiveMapState.setNight`). The map stays on screen while it changes palette.
- The camera of the shared core: drag, pinch about a point, two-finger turn and tilt, the double tap's flight, the zoom and pitch ranges.
- Rendering on demand: a frame is drawn at the next vsync after something asks for one, and nothing is drawn while nothing moves.

What is not there yet: the far rings' raster ground, labels, the globe (the map is the plane at every zoom), buildings, the relief, shadows and fog, everything else the other ports draw.

It runs on a Lenovo TB373FU (Mali-G615, Android 16).

## Layout

- The renderer is ImmersiveMapCore's `map-render`, a git dependency pinned to a commit in `engine/Cargo.toml`: the tiles, the frame and the drawing, free of the platform and tested there, on the host and on a device.
- `engine/`: the binding, a Rust crate built as the library the app loads. `src/android.rs` exports `ImmersiveMapEngine` through [UniFFI](https://mozilla.github.io/uniffi-rs/), and one hand-written JNI call that UniFFI cannot make: the native window of a `Surface`.
- `immersivemap/`: the Android library. Its build compiles the engine with cargo-ndk and generates the Kotlin binding with UniFFI (`engine/uniffi.toml`). `ImmersiveMapView` owns the `Surface`, the render thread and the gestures, and `ImmersiveMap` is its Compose entry.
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

The renderer's tests are ImmersiveMapCore's: they draw frames to a texture on the host's GPU, build every shader into pipelines, drive the gestures, and run on a device too (`scripts/test-android.sh` there). Here:

```sh
cd engine
cargo clippy --all-targets --features bindgen -- -D warnings
cargo ndk -t arm64-v8a clippy -- -D warnings      # the binding, with ANDROID_NDK_HOME set
cd ..
./gradlew :app:assembleDebug                      # the engine, the Kotlin binding, the library and the app
```

Then run the app on a device and use the map.

## Using it

```kotlin
val map = rememberImmersiveMapState()
ImmersiveMap(Modifier.fillMaxSize(), map)
// Latitude and longitude in degrees, the bearing and the pitch in radians.
map.setCameraPosition(40.7128, -74.0060, zoom = 14.0, bearing = 0.4, pitch = 1.0)
```

Android 10 (API 29) and newer, 64-bit devices.

## License

MIT, see [LICENSE](LICENSE).
