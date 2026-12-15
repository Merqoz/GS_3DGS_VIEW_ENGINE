# GS 3DGS View Engine

A fast viewer for **3D Gaussian Splatting** models and **point clouds**, written in Rust on
[wgpu](https://wgpu.rs). It carries over the look of our Blender addon (SuperSplat-matched
Gaussians, classic vs web-exact tones, view-dependent colour) and is built to scale to large
scenes with many objects.

![Viewer showing the demo scene as Gaussian splats](docs/viewer-splats.png)

**Try it in your browser:** <https://merqoz.github.io/GS_3DGS_VIEW_ENGINE/>
([with the demo scene](https://merqoz.github.io/GS_3DGS_VIEW_ENGINE/?demo), or
[the Forest demo](https://merqoz.github.io/GS_3DGS_VIEW_ENGINE/?forest): 100,000 trees). It needs
a browser with WebGPU; see [In the browser](#in-the-browser).

## Status: milestone 2 – many objects

What works today:

- **Formats:** 3DGS `.ply` (binary or ASCII, SH degree 0–3), SuperSplat's **compressed `.ply`**,
  plain coloured point-cloud `.ply`, antimatter15 `.splat`, and PlayCanvas **SOG** (version 2
  and 3, as a `.sog` bundle, a zip or a folder) including **Streamed SOG** scenes with their
  level-of-detail tree (`lod-meta.json`, e.g. SuperSplat / splat-transform LOD exports). Load several files at once; each becomes an
  object with its own transform, visibility and up axis.
- **Copies (instances):** give any object a grid of copies, from 1 to 10,000, or place them
  by hand with the object brush (up to about a million). Copies share one set of splat data on
  the GPU, so 500 copies of a 9-million-splat scan cost the same memory as one.
- **Object brush and ground plane (map editing):** add a generated flat ground (*Add ground
  plane*, 2 × 2 km by default) and paint copies of any loaded object onto it, as with the
  foliage and prefab brushes of the Far Cry or Unity editors: trees, bushes, rocks, houses. Press
  **B**, then left drag paints and Shift + drag erases; brush radius, spacing between copies,
  random turn and size range are kept per object (a house can stay unturned while trees vary).
  *Scatter* spreads any number of copies over the ground, evenly or as *woods with clearings*
  (meadows and glades, thinning out towards their edges), and Ctrl+Z undoes. Each copy stands
  on the ground at the object's lowest splats.
- **Forest demo:** 100,000 copies of one scanned tree in woods with clearings on the 2 × 2 km
  ground, opened from a meadow at the edge of the woods. The 1.2-million-splat tree is stored
  once; far trees are thinned and drawn as rounder, larger splats, near ones get the detail.

  ![The Forest demo: 100,000 Sawara cypresses](docs/forest-demo.jpg)

- **Level of detail with a splat budget:** every frame, each copy picks the detail its screen
  size needs from the scene's LOD tree (or by thinning, for plain PLY files), and one budget
  (4 million splats by default, 2 million in the browser) is shared by everything in view.
  Copies outside the view cost nothing. *Colour by detail level* shows the choice.
- **Close-up priority:** within an object's *close-up distance* (a tenth of its size by default)
  the detail goes first to what is nearest, so whatever you fly up to is drawn at its finest,
  and the far background and sky are thinned first when the budget is tight.
- **Smooth to move around:** the camera eases into every orbit, pan, zoom and fly move. While it
  moves, the viewer draws a share of the budget sized to hold a target frame rate (30 FPS by
  default) and brings back the full detail as soon as it stops. A still frame is drawn once:
  hovering or using the side panel does not redraw the splats.
- **Finest detail up close (streaming):** a Streamed SOG scene loads only the levels that fit
  *Load SOG scenes up to* (10M splats by default). The finer levels stay in the file and are
  streamed in, piece by piece (one piece = one leaf of the LOD tree), only for the parts of the
  object within *Finest detail within* of the camera (a tenth of the object's size by default),
  nearest first. They go into a fixed GPU pool (*Streaming room*, 2M splats on the desktop) and
  make room again when you move away. For the Dolores scan this brings the 10M-splat finest level
  in where you look, without holding all 19.4M splats in memory.
- **Crop to the main area:** per object, draw only the splats inside a box. Scans usually carry
  a sky dome and stray splats around the site, which add up once an object is repeated.
- **Display modes:** Gaussian splats, Solid (opaque discs, depth-tested) and Point cloud.
- **Point cloud while moving (`M`, off by default):** while the camera moves the view switches
  to points (no sorting needed), and back to splats the moment you stop and the sort for the
  new view is ready.

  ![While moving, the view shows the point cloud](docs/viewer-moving-points.png)

- **The addon's looks:** Gaussian mode *Soft (classic)*, *Defined (v2.15)* (the default) or
  *PlayCanvas exact*; *Web-exact tones* (blend in sRGB like SuperSplat) or classic linear
  blending; de-spike (max stretch), sharpness, splat scale, max splat size, opacity cutoff,
  density, exposure, AA compensation, SH on/off and max degree.
- **Fixes from the addon, built in:** COLMAP/3DGS files are Y-down, so they're turned right side
  up by default. Camera clipping fits the scene automatically (reverse-Z, infinite far plane).
  SH memory is reduced automatically when the GPU runs out of buffer space.
- **Background loading** with progress, drag and drop, screenshots, and a 1M-splat generated
  terrain for benchmarking. `gs-viewer --copies 500 scene.zip` opens a scene with 500 copies;
  `--view X,Y,Z,DISTANCE,YAW,PITCH` (or `?view=` in the browser) opens it at a viewpoint, as
  shown and copied under *Camera*; `--ground 1000 --scatter 100000 tree.sog` (or `?ground` and
  `?scatter=` with a dropped file) spreads copies of a file over a new ground.
- **Runs in the browser too** (WebAssembly + WebGPU), published with GitHub Pages, and on
  **phones and tablets**: touch gestures, on-screen buttons and a fly pad, a panel that folds
  away, and a lighter start (see [On phones and tablets](#on-phones-and-tablets)).

## Quick start

1. Install Rust with [rustup](https://rustup.rs).
2. Run:

```sh
cargo run --release -p gs-viewer -- path/to/scene.ply        # one or more files
cargo run --release -p gs-viewer -- --demo                   # built-in test scene
cargo run --release -p gs-viewer -- --forest                 # Forest demo (100,000 trees)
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
| B (Esc) | Object brush on / off: paints copies of the object picked under *Object brush* |
| Left drag / Shift + left drag | (brush on) paint / erase copies; Alt + drag or middle drag orbits |
| [ ] or - + | (brush on) smaller / bigger brush |
| Ctrl+Z | Undo the last stroke, scatter or clear |

On a touch screen: one finger orbits (or paints, with the brush on), two fingers pan and twist
to turn, pinch zooms, and the pad at the bottom right flies (arrows, Up and Down).

## In the browser

The same viewer runs as a web page: <https://merqoz.github.io/GS_3DGS_VIEW_ENGINE/>. Drop `.ply`
or `.splat` files on it, or use **Open…**. The files are read by your browser and stay on your
computer; nothing is uploaded. Add `?demo`, `?forest` or `?terrain=1000000` to the address to
load a test scene at start-up. The Forest demo downloads its tree (20 MB) from the site.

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
- Streaming the finest levels decodes each piece of the file on the page's thread, so it waits
  until the camera stops and then pauses briefly (about 0.2 s per chunk) while new detail comes
  in. The desktop app decodes in the background, several images at once, and reads the pieces
  straight from the file on disk.
- No screenshot button yet.

### On phones and tablets

The site works on phones and tablets whose browser has WebGPU: Chrome 121+ on Android, and
Safari on iOS and iPadOS 26. On a phone the view gets the whole screen; **Menu** (top left)
opens the side panel, and it folds away again when you load something or tap **Hide**.

- **One finger** orbits, or paints copies when **Brush** is on (**Erase** makes strokes erase,
  **−** and **+** size the brush, **Undo** takes the last stroke back).
- **Two fingers** pan; twist them to turn around the centre; **pinch** to zoom.
- **The pad** at the bottom right flies: hold an arrow to move forward, back or sideways, and
  **Up** or **Down** to rise or sink.
- Phones start lighter: a 1-million-splat budget, a coarser ground plane, and the splats drawn
  at about 1.5 megapixels at most and scaled up smoothly (*Image → Resolution* changes it).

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
  gs-core     data model, PLY/.splat/SOG loaders, assets with LOD trees, scene objects and
              copies, LOD selection and depth sort (CPU, no GPU code)
  gs-render   wgpu renderer + WGSL shaders, headless rendering for tests and tools
  gs-viewer   the app (eframe/egui), for the desktop and the browser
```

A loaded file becomes an **asset**: its splats as 40-byte records (f32 position, f16 rotation,
log-scale, opacity and colour, plus an index into a shared SH table), grouped by LOD level, and
a tree whose every node knows its range of records at each level. Streamed SOG scenes bring
their own tree; a PLY file or a plain SOG is split by position into a tree of 16,384-splat
leaves, so its far parts can be thinned while the near ones keep their detail. The records of
each leaf are shuffled once at load time, so any prefix of a leaf is an unbiased sample of it.
Assets are uploaded once; objects and their copies are **instances** that point at them. The
instances stay on the GPU and change only together with a new draw list built for them, so
painting a hundred thousand copies never shows a list with the wrong ones.

Every frame:

1. **Choose and sort** (background thread; in the browser, between frames). Each instance walks
   its asset's tree: nodes outside the view are skipped; a node's screen size picks the coarsest
   level that still gives about `detail` splats per pixel; a far-away instance stops at the root
   and draws a thinned prefix of each leaf, with the remaining splats drawn larger (and rounder:
   each now stands for its neighbourhood, not a single needle) to keep the coverage. `detail`
   is lowered until everything fits the budget. The chosen splats of all
   instances are then sorted together, back to front, with a counting sort on 16-bit keys taken
   from the float bits of the depth (fine precision up close, kilometres of background still
   fit). For 500 copies of a 9.4M-splat scan this takes 5–35 ms, and on the desktop the UI never
   waits for it.
2. **Preprocess** (compute shader, one thread per chosen splat): EWA projection of each 3D
   Gaussian to a screen ellipse, de-spike, and spherical-harmonics colour (in the asset's own
   frame, so rotated copies stay correct). Each instance's transform is combined with the camera
   in double precision, so copies 20 km from the origin stay sharp.
3. **Draw** into an offscreen image: sorted quads with premultiplied alpha (splats), or opaque
   depth-tested quads (solid / points).
4. **Resolve** to the window with exposure and the right colour encoding.

Large scenes are split over four storage buffers, so they fit GPUs and browsers that allow only
128 MB per buffer.

**Streaming** uses the last of those buffers as a pool of 16,384-splat blocks. LOD selection
asks for a streamed level only at leaves within an object's *finest detail* distance that want
more detail than the loaded levels have. A worker decodes the chunk files holding those leaves
(nearest first; on the desktop the archive is read from disk on demand) and copies just the
wanted leaves into free blocks, with their SH palettes. The pool keeps the nearest wanted pieces
that fit; anything farther, or no longer wanted, gives its blocks back once the list on screen
stops drawing it, so a block is never rewritten while it is drawn. Until a piece arrives, its
leaf draws its finest loaded level.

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

You can render a PNG without a window, and look into a scene file or time the LOD selection:

```sh
cargo run --release -p gs-render --example snapshot -- --input scene.zip --copies 500 --crop --out shot.png
cargo run --release -p gs-render --example snapshot -- --input scene.zip --fine-distance 20 \
    --eye 3.5,3,4.5 --target 1,2.3,0 --lod-colors --out close.png   # streams the finest level
cargo run --release -p gs-render --example snapshot -- --input assets/demo/sawara-cypress.sog \
    --ground 1000 --scatter 100000 --woodland --background 0.68,0.76,0.84 --fine-distance 370 \
    --eye 0,7,-240 --target 85,9,-240 --out forest.png              # the Forest demo's view
cargo run --release -p gs-core --example inspect -- scene.zip
cargo run --release -p gs-core --example lod_bench -- scene.zip --copies 500
```

## Roadmap

1. ~~Viewer at parity with the Blender addon~~
2. ~~Many objects: copies (instances), LOD with one splat budget for everything, SOG and
   Streamed SOG import, crop box~~ (this milestone)
3. GPU radix sort and compaction (the browser sorts on its only thread); time the GPU per stage
4. Streaming: ~~load the finest LOD levels on demand, near the camera, into a GPU block pool~~;
   decode in a Web Worker in the browser; a LOD tree for large PLY files; an offline baker
5. ~~Web build (WASM + WebGPU) on GitHub Pages~~; ~~SuperSplat compressed PLY~~; SPZ and glTF
   `KHR_gaussian_splatting` import
6. Editing (lasso, export) and LAS/LAZ point clouds
7. Map editing: ~~object brush, ground plane, scatter with clearings~~; ground with height,
   saving and loading maps

## License

Not chosen yet. The Forest demo's tree, `assets/demo/sawara-cypress.sog`, is "Sawara Cypress
(Chamaecyparis pisifera)" by Casey Tree Specialists, CC BY 4.0
([source](https://superspl.at/scene/ff38c748), see [its credits](assets/demo/CREDITS.md)).
