//! Core data model for the GS 3DGS view engine.
//!
//! Everything in here is plain CPU code with no GPU dependency, so it can be
//! unit-tested anywhere:
//!
//! * [`SplatCloud`] – one loaded splat / point-cloud object.
//! * [`ply`] and [`splat_file`] – file loaders (and a 3DGS PLY writer).
//! * [`scene`] – objects with transforms (several objects share one scene).
//! * [`sort`] – the back-to-front depth sort, including a background worker.
//! * [`synthetic`] – generated test scenes (no download needed).

pub mod cloud;
pub mod ply;
pub mod scene;
pub mod sh;
pub mod sort;
pub mod splat_file;
pub mod synthetic;

pub use cloud::{Aabb, CloudKind, SplatCloud};
pub use scene::{SceneObject, Transform, UpAxis};

use std::path::Path;

/// Errors produced while loading a splat or point-cloud file.
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("not a PLY file (missing 'ply' magic)")]
    NotPly,
    #[error("unsupported file: {0}")]
    Unsupported(String),
    #[error("malformed file: {0}")]
    Malformed(String),
}

/// Parses a file that is already in memory (e.g. picked or dropped in a
/// browser), picking the format from `file_name`'s extension.
pub fn load_bytes(
    file_name: &str,
    bytes: &[u8],
    progress: &dyn Fn(f32),
) -> Result<SplatCloud, LoadError> {
    let ext = Path::new(file_name)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "ply" => ply::read_ply(bytes, progress),
        "splat" => splat_file::parse_splat(bytes, progress),
        other => Err(LoadError::Unsupported(format!(
            "'.{other}' files are not supported yet (use .ply or .splat)"
        ))),
    }
}

/// Loads any supported file, picking the format from the extension.
///
/// `progress` is called with values in `0.0..=1.0` while the file is read.
pub fn load_path(path: &Path, progress: &dyn Fn(f32)) -> Result<SplatCloud, LoadError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "ply" => ply::load_ply(path, progress),
        "splat" => splat_file::load_splat(path, progress),
        other => Err(LoadError::Unsupported(format!(
            "'.{other}' files are not supported yet (use .ply or .splat)"
        ))),
    }
}
