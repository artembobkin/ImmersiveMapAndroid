// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! UniFFI's binding generator, built with the library's own UniFFI so the
//! two always match. The Gradle build runs it on the built library:
//!   cargo run --features bindgen --bin uniffi-bindgen -- generate --library <.so> --language kotlin --out-dir <dir>

fn main() {
    uniffi::uniffi_bindgen_main()
}
