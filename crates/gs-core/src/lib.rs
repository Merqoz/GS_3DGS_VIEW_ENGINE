//! Core data model for the GS 3DGS view engine.
//!
//! Everything in here is plain CPU code with no GPU dependency, so it can be
//! unit-tested anywhere:
//!
//! * [`SplatCloud`] – one loaded splat / point-cloud file, as plain arrays.
//! * [`SplatAsset`] – splat data ready for rendering: compact [`SplatRecord`]s
//!   and a level-of-detail tree, shared by any number of instances.
//! * [`ply`], [`splat_file`] and [`sog`] – file loaders (and a 3DGS PLY writer).
//! * [`scene`] – objects with transforms and copies (instances).
//! * [`lod`] – picks the detail level of every instance under a splat budget
//!   and builds the back-to-front draw list; [`sort`] runs it off the UI thread.
//! * [`synthetic`] – generated test scenes (no download needed).

pub mod archive;
pub mod asset;
pub mod cloud;
pub mod lod;
pub mod ply;
pub mod record;
pub mod scene;
pub mod sh;
pub mod sog;
pub mod sort;
pub mod splat_file;
pub mod synthetic;

pub use asset::{LodNode, SplatAsset};
pub use cloud::{Aabb, CloudKind, SplatCloud};
pub use record::SplatRecord;
pub use scene::{Copies, SceneObject, Transform, UpAxis};
pub use sog::SogOptions;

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

fn stem_of(file_name: &str) -> String {
    Path::new(file_name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(file_name)
        .to_string()
}

fn extension_of(file_name: &str) -> String {
    Path::new(file_name)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default()
}

const SUPPORTED: &str = "use .ply, .splat, .sog, a zipped SOG scene, or lod-meta.json";

/// Loads any supported scene file from disk as an asset: PLY, `.splat`,
/// SOG bundles and zipped SOG scenes (`.sog`, `.zip`), or the `lod-meta.json`
/// / `meta.json` of a SOG scene in a folder.
pub fn load_asset_path(
    path: &Path,
    opts: &SogOptions,
    progress: &dyn Fn(f32),
) -> Result<SplatAsset, LoadError> {
    let file_name = path
        .file_name()
        .and_then(|f| f.to_str())
        .unwrap_or_default()
        .to_string();
    match extension_of(&file_name).as_str() {
        "ply" | "splat" => {
            let cloud = load_path(path, progress)?;
            Ok(SplatAsset::from_cloud(stem_of(&file_name), &cloud))
        }
        "sog" | "zip" => {
            let bytes = std::fs::read(path)?;
            sog::load_zip(&stem_of(&file_name), &bytes, opts, progress)
        }
        "json" => sog::load_dir(path, opts, progress),
        other => Err(LoadError::Unsupported(format!(
            "'.{other}' files are not supported ({SUPPORTED})"
        ))),
    }
}

/// Like [`load_asset_path`] for a file that is already in memory (picked or
/// dropped in a browser). Folders are not available there, so SOG scenes
/// must be zipped.
pub fn load_asset_bytes(
    file_name: &str,
    bytes: &[u8],
    opts: &SogOptions,
    progress: &dyn Fn(f32),
) -> Result<SplatAsset, LoadError> {
    match extension_of(file_name).as_str() {
        "ply" | "splat" => {
            let cloud = load_bytes(file_name, bytes, progress)?;
            Ok(SplatAsset::from_cloud(stem_of(file_name), &cloud))
        }
        "sog" | "zip" => sog::load_zip(&stem_of(file_name), bytes, opts, progress),
        other => Err(LoadError::Unsupported(format!(
            "'.{other}' files are not supported here ({SUPPORTED}, zipped)"
        ))),
    }
}
