//! Spherical-harmonics constants and a CPU reference evaluator.
//!
//! The GPU evaluates the same formulas in `preprocess.wgsl`; the CPU version
//! exists for tests and for tools that need a splat's colour.

use glam::Vec3;

/// Band-0 constant. Base colour = `0.5 + SH_C0 * f_dc`.
pub const SH_C0: f32 = 0.282_094_8;
pub const SH_C1: f32 = 0.488_602_5;
pub const SH_C2: [f32; 5] = [
    1.092_548_4,
    -1.092_548_4,
    0.315_391_57,
    -1.092_548_4,
    0.546_274_2,
];
pub const SH_C3: [f32; 7] = [
    -0.590_043_6,
    2.890_611_4,
    -0.457_045_8,
    0.373_176_33,
    -0.457_045_8,
    1.445_305_7,
    -0.590_043_6,
];

/// Number of non-DC coefficients per colour channel for an SH degree.
pub fn rest_coeffs(degree: u8) -> usize {
    match degree {
        0 => 0,
        1 => 3,
        2 => 8,
        _ => 15,
    }
}

/// Highest SH degree whose rest coefficients fit in `per_channel` values.
pub fn degree_for_rest_coeffs(per_channel: usize) -> u8 {
    if per_channel >= 15 {
        3
    } else if per_channel >= 8 {
        2
    } else if per_channel >= 3 {
        1
    } else {
        0
    }
}

/// View-dependent colour offset from the non-DC coefficients.
///
/// `rest` is coefficient-major with interleaved RGB (`[c][rgb]`), and `dir`
/// is the normalised direction from the camera to the splat, in the splat's
/// own (object) coordinates.
pub fn eval_rest(degree: u8, rest: &[f32], dir: Vec3) -> Vec3 {
    let c = |k: usize| Vec3::new(rest[3 * k], rest[3 * k + 1], rest[3 * k + 2]);
    let (x, y, z) = (dir.x, dir.y, dir.z);
    let mut out = Vec3::ZERO;
    if degree >= 1 {
        out += -SH_C1 * y * c(0) + SH_C1 * z * c(1) - SH_C1 * x * c(2);
    }
    if degree >= 2 {
        let (xx, yy, zz) = (x * x, y * y, z * z);
        let (xy, yz, xz) = (x * y, y * z, x * z);
        out += SH_C2[0] * xy * c(3)
            + SH_C2[1] * yz * c(4)
            + SH_C2[2] * (2.0 * zz - xx - yy) * c(5)
            + SH_C2[3] * xz * c(6)
            + SH_C2[4] * (xx - yy) * c(7);
        if degree >= 3 {
            out += SH_C3[0] * y * (3.0 * xx - yy) * c(8)
                + SH_C3[1] * xy * z * c(9)
                + SH_C3[2] * y * (4.0 * zz - xx - yy) * c(10)
                + SH_C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * c(11)
                + SH_C3[4] * x * (4.0 * zz - xx - yy) * c(12)
                + SH_C3[5] * z * (xx - yy) * c(13)
                + SH_C3[6] * x * (xx - 3.0 * yy) * c(14);
        }
    }
    out
}
