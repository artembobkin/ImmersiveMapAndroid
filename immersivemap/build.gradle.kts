plugins {
    alias(libs.plugins.android.library)
    alias(libs.plugins.kotlin.compose)
}

// The ABIs the engine is built for: 64-bit devices, and the emulator of an Intel machine.
val engineAbis = listOf("arm64-v8a", "x86_64")
val engineDirectory = rootProject.layout.projectDirectory.dir("engine")
val engineLibraries = layout.buildDirectory.dir("engine/jniLibs")
val engineBinding = layout.buildDirectory.dir("generated/uniffi/kotlin")

android {
    namespace = "io.github.artembobkin.immersivemap"
    compileSdk {
        version = release(37) {
            minorApiLevel = 2
        }
    }
    ndkVersion = "28.2.13676358"

    defaultConfig {
        // Android 10: Vulkan 1.1 on every 64-bit device.
        minSdk = 29
        ndk {
            abiFilters += engineAbis
        }
    }

    buildFeatures {
        compose = true
    }

    sourceSets {
        getByName("main") {
            jniLibs.directories.add(engineLibraries.get().asFile.path)
            kotlin.directories.add(engineBinding.get().asFile.path)
        }
    }
}

// The engine is Rust (`engine/`), built for Android by cargo-ndk into the
// library's native libraries. `cargo install cargo-ndk` and the Rust targets
// of `engineAbis` are needed once (README.md).
// Gradle's daemon does not always inherit a shell's PATH: cargo is looked for where rustup puts it too.
val cargoPath = System.getProperty("user.home").let { home ->
    listOf("$home/.cargo/bin", "/opt/homebrew/opt/rustup/bin", System.getenv("PATH")).joinToString(":")
}
val buildEngine = tasks.register<Exec>("buildEngine") {
    description = "Builds the Rust engine for Android with cargo-ndk."
    group = "build"
    workingDir = engineDirectory.asFile
    inputs.dir(engineDirectory.dir("src"))
    inputs.file(engineDirectory.file("Cargo.toml"))
    inputs.file(engineDirectory.file("Cargo.lock"))
    outputs.dir(engineLibraries)
    environment("PATH", cargoPath)
    val ndkDirectory = androidComponents.sdkComponents.ndkDirectory
    doFirst {
        environment("ANDROID_NDK_HOME", ndkDirectory.get().asFile.absolutePath)
    }
    commandLine(
        listOf("cargo", "ndk") + engineAbis.flatMap { listOf("-t", it) } +
            listOf("--platform", "29", "-o", engineLibraries.get().asFile.path, "build", "--release"),
    )
}

// The Kotlin binding, which UniFFI generates from the built engine's
// interface (`engine/uniffi.toml` names its package), with the UniFFI the
// engine is built with.
val generateEngineBinding = tasks.register<Exec>("generateEngineBinding") {
    description = "Generates the engine's Kotlin binding with UniFFI."
    group = "build"
    dependsOn(buildEngine)
    workingDir = engineDirectory.asFile
    val library = engineLibraries.map { it.file("${engineAbis.first()}/libimmersive_map_engine.so") }
    inputs.file(library)
    inputs.file(engineDirectory.file("uniffi.toml"))
    outputs.dir(engineBinding)
    environment("PATH", cargoPath)
    doFirst {
        delete(engineBinding)
    }
    commandLine(
        "cargo", "run", "--quiet", "--features", "bindgen", "--bin", "uniffi-bindgen", "--",
        "generate", "--library", library.get().asFile.path, "--language", "kotlin",
        "--out-dir", engineBinding.get().asFile.path, "--no-format",
    )
}

tasks.named("preBuild") {
    dependsOn(generateEngineBinding)
}

dependencies {
    implementation(platform(libs.compose.bom))
    implementation(libs.compose.ui)
    implementation(libs.compose.foundation)
    implementation(libs.jna) { artifact { type = "aar" } }
    implementation(libs.androidx.annotation)
}
