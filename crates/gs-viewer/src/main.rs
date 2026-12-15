//! GS 3DGS View Engine – viewer for the desktop and the browser.
//!
//! * Desktop: `gs-viewer [--copies N] [--demo] [--terrain N] [FILE]...` where
//!   FILE is a `.ply`, `.splat`, `.sog`, a zipped SOG scene or a `lod-meta.json`.
//! * Browser: `trunk build --release` in this folder (see `index.html`). In the
//!   page URL, `?demo` or `?terrain=N` loads a scene at start-up and
//!   `?copies=N` gives it N copies.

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
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result {
    desktop::run()
}

#[cfg(target_arch = "wasm32")]
fn main() {
    web::start();
}
