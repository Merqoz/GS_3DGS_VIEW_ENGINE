//! Loader for the compact `.splat` format (antimatter15's web viewer).
//!
//! 32 bytes per splat, little-endian:
//! `position: f32x3 | scale: f32x3 | rgba: u8x4 | rotation: u8x4 (w, x, y, z)`
//! with rotation bytes mapped as `(b - 128) / 128`. No SH data.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use crate::LoadError;
use crate::cloud::{CloudKind, SplatCloud};

const RECORD: usize = 32;

pub fn load_splat(path: &Path, progress: &dyn Fn(f32)) -> Result<SplatCloud, LoadError> {
    let mut bytes = Vec::new();
    File::open(path)?.read_to_end(&mut bytes)?;
    parse_splat(&bytes, progress)
}

pub fn parse_splat(bytes: &[u8], progress: &dyn Fn(f32)) -> Result<SplatCloud, LoadError> {
    if !bytes.len().is_multiple_of(RECORD) {
        return Err(LoadError::Malformed(format!(
            ".splat size {} is not a multiple of {RECORD} bytes",
            bytes.len()
        )));
    }
    let n = bytes.len() / RECORD;
    let mut cloud = SplatCloud {
        kind: CloudKind::Gaussian,
        positions: Vec::with_capacity(n),
        log_scales: Vec::with_capacity(n),
        rotations: Vec::with_capacity(n),
        opacities: Vec::with_capacity(n),
        colors: Vec::with_capacity(n),
        sh_degree: 0,
        sh_rest: Vec::new(),
    };
    let f = |b: &[u8], i: usize| f32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    for (k, r) in bytes.as_chunks::<RECORD>().0.iter().enumerate() {
        let r: &[u8] = r;
        cloud.positions.push([f(r, 0), f(r, 4), f(r, 8)]);
        cloud
            .log_scales
            .push([f(r, 12), f(r, 16), f(r, 20)].map(|s| s.max(1e-12).ln()));
        cloud.colors.push([
            r[24] as f32 / 255.0,
            r[25] as f32 / 255.0,
            r[26] as f32 / 255.0,
        ]);
        cloud.opacities.push(r[27] as f32 / 255.0);
        let q = [r[28], r[29], r[30], r[31]].map(|b| (b as f32 - 128.0) / 128.0);
        let len = q.iter().map(|c| c * c).sum::<f32>().sqrt();
        cloud.rotations.push(if len > 1e-6 {
            q.map(|c| c / len)
        } else {
            [1.0, 0.0, 0.0, 0.0]
        });
        if k % 65536 == 0 {
            progress(k as f32 / n.max(1) as f32);
        }
    }
    progress(1.0);
    Ok(cloud)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_one_record() {
        let mut r = Vec::new();
        for v in [1.0f32, 2.0, 3.0, 0.5, 0.25, 0.125] {
            r.extend_from_slice(&v.to_le_bytes());
        }
        r.extend_from_slice(&[255, 128, 0, 51]);
        r.extend_from_slice(&[255, 128, 128, 128]);
        let c = parse_splat(&r, &|_| {}).unwrap();
        assert_eq!(c.positions[0], [1.0, 2.0, 3.0]);
        assert!((c.log_scales[0][0] - 0.5f32.ln()).abs() < 1e-6);
        assert_eq!(c.colors[0][0], 1.0);
        assert!((c.opacities[0] - 0.2).abs() < 1e-6);
        assert!((c.rotations[0][0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn rejects_partial_records() {
        assert!(parse_splat(&[0u8; 33], &|_| {}).is_err());
    }
}
