# Notes for Claude Code

Rust workspace: `gs-core` (CPU data/formats/sort), `gs-render` (wgpu + WGSL), `gs-viewer` (eframe app).

## Commands

- Build and run: `cargo run --release -p gs-viewer -- --demo` (or a `.ply` / `.splat` path)
- Check everything: `cargo fmt --all && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace`
- Headless render: `cargo run --release -p gs-render --example snapshot -- --input FILE --out shot.png`
- Browser build: `cd crates/gs-viewer && trunk serve --release` (needs the `wasm32-unknown-unknown`
  target and `trunk`); lint it with `cargo clippy --target wasm32-unknown-unknown -p gs-viewer -- -D warnings`

## Rules of thumb

- `wgpu` must stay on the same major version as `egui-wgpu` (from `eframe`); bump them together.
- WGSL uniforms use only `vec4`/`mat4` members (vec3 alignment differs between drivers).
- The splat record layout (10 u32 words) lives in both `gs-render/src/pack.rs` and
  `shaders/preprocess.wgsl`; change them together and run the golden tests.
- `gs_core::sort::hash32` and `hash32` in `preprocess.wgsl` must stay identical (density filter).
- Rendering changes need a passing `cargo test -p gs-render --test golden`; without a GPU,
  install `mesa-vulkan-drivers` (lavapipe) so these tests run instead of skipping.
- The viewer also runs in browsers (wasm32, WebGPU, one thread): use `web_time` instead of
  `std::time::Instant`, and keep threads and anything that blocks (pollster, `capture_rgba8`,
  rfd) behind `#[cfg(not(target_arch = "wasm32"))]`. Browser glue lives in `gs-viewer/src/web.rs`.
