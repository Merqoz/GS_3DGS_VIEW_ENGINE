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
- The splat record layout (10 u32 words) lives in both `gs-core/src/record.rs` and
  `shaders/preprocess.wgsl`; change them together and run the golden tests. So do the draw-entry
  tag bits (`gs_core::lod::tag`: instance 20 bits, size boost 8, level 4) and the four record
  pages (`SPLAT_PAGES` in `renderer.rs`, `splats0..3` in the shader).
- Instances stay on the GPU, relative to an anchor (`Renderer::set_instances`; the shader gets
  `view_anchor`/`camera_anchor`). The viewer uploads them only together with the draw list built
  from them (`poll_sort`), so the list on screen always matches; never upload them on their own.
- Placed copies (`gs_core::forest`, `SceneObject::placements`) replace an object's grid of
  copies; bump `placements_rev` whenever they change (the viewer rebuilds its instance list from
  a cheap per-object signature, not every frame).
- Demo assets live in `assets/demo` with their credits (CC BY: keep the attribution in
  `CREDITS.md` and the README); trunk copies them to `demo/` on the site, and CI puts them next
  to the desktop builds.
- LOD selection, thinning and sorting happen on the CPU (`gs_core::lod`); the GPU only draws the
  list it is given. Keep per-frame CPU work proportional to the splats drawn, not stored.
- Streamed levels (`gs_core::stream`) live in pool blocks in the last record page. A pool block
  must never be rewritten while the list on screen draws it: evict only runs the latest planned
  list did not draw, and drop lists built from views older than the latest eviction
  (`Streamer::eviction_epoch`).
- Rendering changes need a passing `cargo test -p gs-render --test golden`; without a GPU,
  install `mesa-vulkan-drivers` (lavapipe) so these tests run instead of skipping.
- Touch: the first finger is egui's primary pointer (orbit, or paint with the brush), two-finger
  gestures come from `multi_touch()` (pan, twist, pinch). On touch screens the view toolbar and
  the fly pad stand in for the keys; phones (`web::phone_like`) get a lower budget, and
  `Auto` resolution caps the drawn pixels (the resolve pass scales up bilinearly).
- The viewer also runs in browsers (wasm32, WebGPU, one thread): use `web_time` instead of
  `std::time::Instant`, and keep threads and anything that blocks (pollster, `capture_rgba8`,
  rfd) behind `#[cfg(not(target_arch = "wasm32"))]`. Browser glue lives in `gs-viewer/src/web.rs`.
