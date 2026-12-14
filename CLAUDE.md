# Notes for Claude Code

Rust workspace: `gs-core` (CPU data/formats/sort), `gs-render` (wgpu + WGSL), `gs-viewer` (eframe app).

## Commands

- Build and run: `cargo run --release -p gs-viewer -- --demo` (or a `.ply` / `.splat` path)
- Check everything: `cargo fmt --all && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace`
- Headless render: `cargo run --release -p gs-render --example snapshot -- --input FILE --out shot.png`

## Rules of thumb

- `wgpu` must stay on the same major version as `egui-wgpu` (from `eframe`); bump them together.
- WGSL uniforms use only `vec4`/`mat4` members (vec3 alignment differs between drivers).
- The splat record layout (10 u32 words) lives in both `gs-render/src/pack.rs` and
  `shaders/preprocess.wgsl`; change them together and run the golden tests.
- `gs_core::sort::hash32` and `hash32` in `preprocess.wgsl` must stay identical (density filter).
- Rendering changes need a passing `cargo test -p gs-render --test golden`; without a GPU,
  install `mesa-vulkan-drivers` (lavapipe) so these tests run instead of skipping.
