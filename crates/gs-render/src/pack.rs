//! Packs [`SplatCloud`]s into the GPU layouts read by `preprocess.wgsl`.

use gs_core::{SplatCloud, sh};
use half::f16;

/// u32 words per splat in the main splat buffer.
pub const SPLAT_WORDS: usize = 10;

/// u32 words per splat in the SH buffer for a degree (f16 pairs).
pub fn sh_words(degree: u8) -> usize {
    (sh::rest_coeffs(degree) * 3).div_ceil(2)
}

#[inline]
fn pack2(a: f32, b: f32) -> u32 {
    (f16::from_f32(a).to_bits() as u32) | ((f16::from_f32(b).to_bits() as u32) << 16)
}

pub struct Packed {
    pub splats: Vec<u32>,
    pub sh: Vec<u32>,
}

/// Packs all clouds (object index = position in `clouds`). SH is stored at
/// `sh_degree`; clouds with less SH are zero-filled, clouds with more are cut.
pub fn pack(clouds: &[&SplatCloud], sh_degree: u8) -> Packed {
    let n: usize = clouds.iter().map(|c| c.len()).sum();
    let words = sh_words(sh_degree);
    let coeffs = sh::rest_coeffs(sh_degree);
    let mut splats = Vec::with_capacity(n * SPLAT_WORDS);
    let mut sh_out = Vec::with_capacity(n * words);
    let mut values = vec![0f32; words * 2];

    for (object, cloud) in clouds.iter().enumerate() {
        let available = sh::rest_coeffs(cloud.sh_degree);
        for i in 0..cloud.len() {
            let p = cloud.positions[i];
            let q = cloud.rotations[i];
            let s = cloud.log_scales[i];
            let c = cloud.colors[i];
            splats.extend_from_slice(&[
                p[0].to_bits(),
                p[1].to_bits(),
                p[2].to_bits(),
                object as u32,
                pack2(q[0], q[1]),
                pack2(q[2], q[3]),
                pack2(s[0], s[1]),
                pack2(s[2], cloud.opacities[i]),
                pack2(c[0], c[1]),
                pack2(c[2], 0.0),
            ]);

            if words > 0 {
                values.fill(0.0);
                let rest = cloud.sh_rest_of(i);
                let k = coeffs.min(available);
                values[..3 * k].copy_from_slice(&rest[..3 * k]);
                for pair in values.chunks_exact(2) {
                    sh_out.push(pack2(pair[0], pair[1]));
                }
            }
        }
    }
    Packed { splats, sh: sh_out }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gs_core::synthetic;

    #[test]
    fn sizes_match_the_shader_layout() {
        assert_eq!(sh_words(0), 0);
        assert_eq!(sh_words(1), 5);
        assert_eq!(sh_words(2), 12);
        assert_eq!(sh_words(3), 23);
        let c = synthetic::demo_scene();
        let p = pack(&[&c], 3);
        assert_eq!(p.splats.len(), c.len() * SPLAT_WORDS);
        assert_eq!(p.sh.len(), c.len() * 23);
        // Degree-1 data padded up to degree 3: first 9 values, then zeros.
        let i = (0..c.len()).find(|&i| c.sh_rest_of(i)[3] != 0.0).unwrap();
        let w = &p.sh[i * 23..(i + 1) * 23];
        let v1 = f16::from_bits((w[1] >> 16) as u16).to_f32();
        assert!((v1 - c.sh_rest_of(i)[3]).abs() < 1e-3);
        assert!(w[5..].iter().all(|&x| x == 0));
    }
}
