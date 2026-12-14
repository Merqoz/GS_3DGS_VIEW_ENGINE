# GS 3DGS View Engine

A fast viewer for **3D Gaussian Splatting** models and **point clouds**, written in Rust on
[wgpu](https://wgpu.rs). It carries over the look of our Blender addon (SuperSplat-matched
Gaussians, classic vs web-exact tones, view-dependent colour) and is built to scale to large
scenes with many objects.

![Viewer showing the demo scene as Gaussian splats](docs/viewer-splats.png)

**Try it in your browser:** <https://merqoz.github.io/GS_3DGS_VIEW_ENGINE/>
([with the demo scene](https://merqoz.github.io/GS_3DGS_VIEW_ENGINE/?demo)). It needs a browser
with WebGPU; see [In the browser](#in-the-browser).

## Status: milestone 1 – the viewer

What works today:

- **Formats:** 3DGS `.ply` (binary or ASCII, SH degree 0–3), plain coloured point-cloud `.ply`,
  and antimatter15 `.splat`. Load several files at once; each becomes an object with its own
  transform, visibility and up axis.
- **Display modes:** Gaussian splats, Solid (opaque discs, depth-tested) and Point cloud.
- **Point cloud while moving (`M`):** while the camera moves the view switches to points (no
  sorting needed), and back to splats the moment you stop and the sort for the new view is
  ready. Built for integrated GPUs like the Intel HD 620.

  ![While moving, the view shows the point cloud](docs/viewer-moving-points.png)

- **The addon's looks:** Gaussian mode *Soft (classic)*, *Defined (v2.15)* (the default) or
  *PlayCanvas exact*; *Web-exact tones* (blend in sRGB like SuperSplat) or classic linear
  blending; de-spike (max stretch), sharpness, splat scale, max splat size, opacity cutoff,
  density, exposure, AA compensation, SH on/off and max degree.
- **Fixes from the addon, built in:** COLMAP/3DGS files are Y-down, so they're turned right side
  up by default. Camera clipping fits the scene automatically (reverse-Z, infinite far plane).
  SH memory is reduced automatically when the GPU runs out of buffer space.
- **Background loading** with progress, drag and drop, screenshots, and a 1M-splat generated
  terrain for benchmarking.
- **Runs in the browser too** (WebAssembly + WebGPU), published with GitHub Pages.

## Quick start

1. Install Rust with [rustup](https://rustup.rs).
2. Run:

```sh
cargo run --release -p gs-viewer -- path/to/scene.ply        # one or more files
cargo run --release -p gs-viewer -- --demo                   # built-in test scene
cargo run --release -p gs-viewer -- --terrain 2000000        # performance test
```

Always use `--release` for real scenes. Every push also builds the viewer for Windows, macOS and
Linux in GitHub Actions (**Actions → CI → Artifacts**), so you can try it without installing Rust.

### Controls

| Input | Action |
|---|---|
| Left or middle drag | Orbit |
| Right drag, or Shift + drag | Pan |
| Wheel / pinch | Zoom |
| W A S D, Q E | Fly (Shift = 4× faster) |
| F | Frame all |
| 1 / 2 / 3 | Splats / Solid / Point cloud |
| M | Point cloud while moving |
| Ctrl+O | Open files (or drop them on the window) |

## In the browser

The same viewer runs as a web page: <https://merqoz.github.io/GS_3DGS_VIEW_ENGINE/>. Drop `.ply`
or `.splat` files on it, or use **Open…**. The files are read by your browser and stay on your
computer; nothing is uploaded. Add `?demo` or `?terrain=1000000` to the address to load a test
scene at start-up.

It needs **WebGPU** (the renderer uses compute shaders, which WebGL lacks): Chrome or Edge 113+
on Windows, macOS and ChromeOS, Chrome 121+ on Android, Safari 26 (macOS, iOS and iPadOS 26),
and Firefox 141+ on Windows (145+ on Apple-silicon Macs with macOS 26). Browsers on Linux mostly
still need WebGPU switched on in their flags. If the page says WebGPU is missing on Windows, check that hardware acceleration is on in
the browser settings.

Differences from the desktop app:

- The browser gives the viewer one thread, so sorting and file parsing share it with the UI.
  The page pauses for a moment while a big file is parsed, and sorting is limited to about half
  of each frame while you move. On big scenes, **M** (point cloud while moving) keeps it smooth.
- Files up to 1.5 GB (the browser's memory limit for WebAssembly is 4 GB, and the file and the
  parsed scene are both held in it). Use the desktop app for bigger scenes.
- No screenshot button yet.

To build and serve it locally:

```sh
rustup target add wasm32-unknown-unknown
cargo install --locked trunk
cd crates/gs-viewer && trunk serve --release --open
```

The [Pages workflow](.github/workflows/pages.yml) builds the site on every pull request and
publishes it on every push to `main`. One-time setup in the repository: **Settings → Pages →
Build and deployment → Source: GitHub Actions**.

## How it works

```
crates/
  gs-core     data model, PLY/.splat loaders, scene objects, depth sort (CPU, no GPU code)
  gs-render   wgpu renderer + WGSL shaders, headless rendering for tests and tools
  gs-viewer   the app (eframe/egui), for the desktop and the browser
```

Every frame:

1. **Sort** (background thread; in the browser, between frames): all visible objects are sorted
   together, back to front, with a counting sort on 16-bit keys taken from the float bits of the
   depth. That gives fine precision up close and still covers kilometres of background. A
   million splats takes about 15 ms on a laptop CPU, and on the desktop the UI never waits for
   it.
2. **Preprocess** (compute shader, one thread per splat): culling, EWA projection of each 3D
   Gaussian to a screen ellipse, de-spike, and spherical-harmonics colour (in the object's own
   frame, so rotated objects stay correct). Doing this once per splat instead of once per quad
   corner is one of the main gains over the addon.
3. **Draw** into an offscreen image: sorted quads with premultiplied alpha (splats), or opaque
   depth-tested quads (solid / points).
4. **Resolve** to the window with exposure and the right colour encoding.

Splats are packed into 40 bytes each, plus 92 bytes for degree-3 SH, using f16 for rotation,
log-scale, opacity, colour and SH. Positions stay f32.

## Testing

```sh
cargo test --workspace
```

Besides the unit tests, `gs-render/tests/golden.rs` renders small known scenes on a real device
and checks pixels against the maths. It covers footprint size against the projection, ellipse
orientation, sort order, depth testing in the point modes, SH view direction, the 2 px discard,
both tone modes and exposure. This is the addon's calibration self-test, automated. On a machine
with no GPU the tests skip; CI runs them on Mesa's software Vulkan driver (lavapipe):

```sh
sudo apt install mesa-vulkan-drivers   # Linux, if you have no GPU
```

You can render a PNG without a window:

```sh
cargo run --release -p gs-render --example snapshot -- --input scene.ply --out shot.png
```

## Roadmap

1. ~~Viewer at parity with the Blender addon~~ (this milestone)
2. GPU radix sort and compaction; time the GPU per stage
3. Offline baker: LoD tree per object, spatial chunks, compressed streamable scene format;
   one splat budget shared by all objects; streaming into a GPU page pool
4. ~~Web build (WASM + WebGPU) on GitHub Pages~~ (done early); SPZ, SuperSplat compressed PLY /
   SOG and glTF `KHR_gaussian_splatting` import
5. Editing (crop box, lasso, export) and LAS/LAZ point clouds

## License

Not chosen yet.
