//! The compact per-splat record shared by the CPU and the GPU.
//!
//! Assets keep their splats in this form: the sorter reads positions and
//! opacity from it, and the renderer uploads the array as is. The layout must
//! match `gs-render/src/shaders/preprocess.wgsl` (10 u32 words):
//!
//! | word | contents |
//! |------|----------|
//! | 0..2 | position x, y, z (f32) |
//! | 3    | SH row in the asset's SH table ([`NO_SH`] = none) |
//! | 4..5 | rotation w, x, y, z (f16) |
//! | 6..7 | log scale x, y, z, opacity (f16) |
//! | 8..9 | base colour r, g, b (f16), unused |

use bytemuck::{Pod, Zeroable};
use half::f16;

use crate::sh;

/// No view-dependent colour for this splat.
pub const NO_SH: u32 = u32::MAX;

/// One splat in 40 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct SplatRecord {
    pub pos: [f32; 3],
    /// Row in the owning asset's SH table, or [`NO_SH`].
    pub sh_row: u32,
    /// Unit quaternion `(w, x, y, z)` as f16 bits.
    pub rot: [u16; 4],
    /// Natural-log scales x, y, z and opacity (0..1) as f16 bits.
    pub scale_opacity: [u16; 4],
    /// Base colour `0.5 + SH_C0 * f_dc` (r, g, b) as f16 bits; the last slot is 0.
    pub color: [u16; 4],
}

#[inline]
pub fn to_f16(v: f32) -> u16 {
    f16::from_f32(v).to_bits()
}

#[inline]
pub fn from_f16(bits: u16) -> f32 {
    f16::from_bits(bits).to_f32()
}

impl SplatRecord {
    pub fn new(
        pos: [f32; 3],
        rotation: [f32; 4],
        log_scale: [f32; 3],
        opacity: f32,
        color: [f32; 3],
        sh_row: u32,
    ) -> Self {
        Self {
            pos,
            sh_row,
            rot: rotation.map(to_f16),
            scale_opacity: [
                to_f16(log_scale[0]),
                to_f16(log_scale[1]),
                to_f16(log_scale[2]),
                to_f16(opacity),
            ],
            color: [to_f16(color[0]), to_f16(color[1]), to_f16(color[2]), 0],
        }
    }

    #[inline]
    pub fn opacity(&self) -> f32 {
        from_f16(self.scale_opacity[3])
    }

    pub fn log_scale(&self) -> [f32; 3] {
        [
            from_f16(self.scale_opacity[0]),
            from_f16(self.scale_opacity[1]),
            from_f16(self.scale_opacity[2]),
        ]
    }

    pub fn rotation(&self) -> [f32; 4] {
        self.rot.map(from_f16)
    }

    pub fn color(&self) -> [f32; 3] {
        [
            from_f16(self.color[0]),
            from_f16(self.color[1]),
            from_f16(self.color[2]),
        ]
    }
}

/// u32 words per SH row for a degree (the non-DC coefficients as f16 pairs).
pub fn sh_words(degree: u8) -> usize {
    (sh::rest_coeffs(degree) * 3).div_ceil(2)
}

/// Appends one SH row of `degree`: `values` holds coefficient-major RGB
/// (`[c0.r, c0.g, c0.b, c1.r, ...]`); missing values are zero, extra ones cut.
pub fn push_sh_row(values: &[f32], degree: u8, out: &mut Vec<u32>) {
    let n = sh::rest_coeffs(degree) * 3;
    let value = |k: usize| {
        if k < n {
            values.get(k).copied().unwrap_or(0.0)
        } else {
            0.0
        }
    };
    for w in 0..sh_words(degree) {
        let lo = to_f16(value(2 * w)) as u32;
        let hi = to_f16(value(2 * w + 1)) as u32;
        out.push(lo | (hi << 16));
    }
}

/// Re-packs SH rows of one degree to another (zero-padded or cut).
pub fn convert_sh_rows(rows: &[u32], from: u8, to: u8) -> Vec<u32> {
    if from == to {
        return rows.to_vec();
    }
    let (wf, wt) = (sh_words(from), sh_words(to));
    if wt == 0 {
        return Vec::new();
    }
    let n_rows = rows.len().checked_div(wf).unwrap_or(0);
    let mut out = Vec::with_capacity(n_rows * wt);
    let mut values = Vec::with_capacity(wf * 2);
    for row in rows.chunks_exact(wf.max(1)).take(n_rows) {
        values.clear();
        for &w in row {
            values.push(from_f16(w as u16));
            values.push(from_f16((w >> 16) as u16));
        }
        values.truncate(sh::rest_coeffs(from) * 3);
        push_sh_row(&values, to, &mut out);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_is_ten_words_in_gpu_order() {
        assert_eq!(std::mem::size_of::<SplatRecord>(), 40);
        let r = SplatRecord::new(
            [1.0, 2.0, 3.0],
            [1.0, 0.0, 0.5, 0.0],
            [-1.0, -2.0, -3.0],
            0.75,
            [0.25, 0.5, 1.0],
            7,
        );
        let words: &[u32] = bytemuck::cast_slice(std::slice::from_ref(&r));
        assert_eq!(words.len(), 10);
        assert_eq!(f32::from_bits(words[1]), 2.0);
        assert_eq!(words[3], 7);
        // Word 4 = (w, x): w in the low half.
        assert_eq!(from_f16(words[4] as u16), 1.0);
        assert_eq!(from_f16((words[5]) as u16), 0.5);
        assert_eq!(from_f16((words[7] >> 16) as u16), 0.75);
        assert_eq!(from_f16((words[8] >> 16) as u16), 0.5);
        assert_eq!(r.opacity(), 0.75);
        assert_eq!(r.log_scale(), [-1.0, -2.0, -3.0]);
    }

    #[test]
    fn sh_rows_pad_and_cut() {
        assert_eq!(sh_words(0), 0);
        assert_eq!(sh_words(1), 5);
        assert_eq!(sh_words(2), 12);
        assert_eq!(sh_words(3), 23);
        let vals: Vec<f32> = (0..9).map(|k| k as f32 * 0.125).collect();
        let mut row = Vec::new();
        push_sh_row(&vals, 1, &mut row);
        assert_eq!(row.len(), 5);
        let up = convert_sh_rows(&row, 1, 3);
        assert_eq!(up.len(), 23);
        assert_eq!(from_f16((up[4] & 0xffff) as u16), 1.0); // value 8
        assert!(up[5..].iter().all(|&w| w == 0));
        let down = convert_sh_rows(&up, 3, 1);
        assert_eq!(down, row);
    }
}
