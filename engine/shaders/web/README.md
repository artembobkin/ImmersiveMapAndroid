# The web's shaders

Copied unchanged from ImmersiveMap Web's `packages/immersive-map/src`, at the
same paths, so their `// requires:` lines read as they do there. Taken at
ImmersiveMap Web `5f80ff2`.

The engine builds its pipelines on them (`src/tiles/pipelines.rs`), and
`tests/shader_copies.rs` fails when one of them no longer matches the web's
checkout (`WEB_SHADERS`, else `../ImmersiveMapWeb` next to this repository):
copy the web's file over it and run the tests.
