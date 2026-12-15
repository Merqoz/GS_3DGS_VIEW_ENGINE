//! GS 3DGS View Engine – viewer for the desktop and the browser.
//!
//! * Desktop: `gs-viewer [--demo] [--terrain N] [FILE.ply | FILE.splat]...`
//! * Browser: `trunk build --release` in this folder (see `index.html`). In the
//!   page URL, `?demo` or `?terrain=N` loads a scene at start-up.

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
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result {
    desktop::run()
}

#[cfg(target_arch = "wasm32")]
fn main() {
    web::start();
}
