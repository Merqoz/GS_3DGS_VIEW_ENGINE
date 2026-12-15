//! GS 3DGS View Engine – viewer for the desktop and the browser.
//!
//! * Desktop: `gs-viewer [--copies N] [--view V] [--demo] [--terrain N]
//!   [--ground HALF] [--scatter N] [--forest] [FILE]...` where FILE is a `.ply`, `.splat`,
//!   `.sog`, a zipped SOG scene or a `lod-meta.json`.
//! * Browser: `trunk build --release` in this folder (see `index.html`). In the
//!   page URL, `?demo` or `?terrain=N` loads a scene at start-up and
//!   `?copies=N` gives it N copies; `?view=X,Y,Z,DIST,YAW,PITCH` sets the
//!   camera (as shown under "Camera" in the side panel); `?ground=HALF` adds
//!   a ground plane and `?scatter=N` spreads N copies of the first object
//!   loaded (a dropped file) over it; `?forest` starts the Forest demo.

mod app;
mod camera;
#[cfg(not(target_arch = "wasm32"))]
mod desktop;
#[cfg(target_arch = "wasm32")]
mod web;

/// What to load at startup.
pub enum StartItem {
    #[cfg(not(target_arch = "wasm32"))]
    File(std::path::PathBuf),
    Demo,
    Terrain(usize),
    /// Copies for objects loaded after this item.
    Copies(u32),
    /// Camera once the first object is in: orbit centre x, y, z, distance,
    /// yaw and pitch in degrees (see "Camera" in the side panel).
    View([f32; 6]),
    /// A ground plane of this half size (m) around the origin.
    Ground(f32),
    /// This many brush copies of the first object loaded, over the ground.
    Scatter(u32),
    /// The Forest demo (100,000 trees).
    Forest,
}

/// Parses a view: six comma-separated numbers.
fn parse_view(v: &str) -> Option<[f32; 6]> {
    let n: Vec<f32> = v
        .split(',')
        .map(|x| x.trim().parse::<f32>())
        .collect::<Result<_, _>>()
        .ok()?;
    let view: [f32; 6] = n.try_into().ok()?;
    view.iter().all(|x| x.is_finite()).then_some(view)
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result {
    desktop::run()
}

#[cfg(target_arch = "wasm32")]
fn main() {
    web::start();
}
