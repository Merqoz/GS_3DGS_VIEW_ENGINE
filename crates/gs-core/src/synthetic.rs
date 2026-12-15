//! Generated scenes for testing and benchmarking (no downloads needed).
//!
//! These are authored Y-up, so load them with [`crate::UpAxis::PosY`].

use std::f32::consts::{PI, TAU};

use glam::{Quat, Vec3};

use crate::cloud::{CloudKind, SplatCloud};
use crate::sh::{self, SH_C1};

/// Small deterministic RNG (xorshift32), so generated scenes never change.
struct Rng(u32);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 8) as f32 / 16_777_216.0
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next()
    }
}

struct Writer {
    cloud: SplatCloud,
}

impl Writer {
    fn new(sh_degree: u8) -> Self {
        Self {
            cloud: SplatCloud {
                kind: CloudKind::Gaussian,
                sh_degree,
                ..Default::default()
            },
        }
    }

    /// `rot` turns the splat's local axes into the world; `scale` is per local axis.
    fn push(&mut self, pos: Vec3, scale: Vec3, rot: Quat, color: Vec3, opacity: f32, rest: &[f32]) {
        let c = &mut self.cloud;
        c.positions.push(pos.to_array());
        c.log_scales
            .push(scale.max(Vec3::splat(1e-6)).to_array().map(f32::ln));
        let q = rot.normalize();
        c.rotations.push([q.w, q.x, q.y, q.z]);
        c.colors.push(color.to_array());
        c.opacities.push(opacity);
        let stride = sh::rest_coeffs(c.sh_degree) * 3;
        for k in 0..stride {
            c.sh_rest.push(rest.get(k).copied().unwrap_or(0.0));
        }
    }
}

/// A small, recognisable test scene (~9,500 splats):
/// a checker floor, three spheres of surface-aligned discs, a few needle
/// splats (to try de-spike on) and view-dependent colour on the middle sphere
/// (green seen from +Z, magenta seen from -Z).
pub fn demo_scene() -> SplatCloud {
    let mut w = Writer::new(1);
    let mut rng = Rng(0x1234_5678);

    // Checker floor, 64 x 64 flat discs.
    let n = 64;
    let extent = 3.2;
    for iz in 0..n {
        for ix in 0..n {
            let x = -extent + (ix as f32 + 0.5) * (2.0 * extent / n as f32);
            let z = -extent + (iz as f32 + 0.5) * (2.0 * extent / n as f32);
            let dark = ((ix / 8) + (iz / 8)) % 2 == 0;
            let color = if dark {
                Vec3::new(0.22, 0.24, 0.30)
            } else {
                Vec3::new(0.75, 0.76, 0.80)
            };
            w.push(
                Vec3::new(x, 0.0, z),
                Vec3::new(0.065, 0.004, 0.065),
                Quat::IDENTITY,
                color,
                0.95,
                &[],
            );
        }
    }

    // Three spheres of discs lying on the surface.
    let centers = [
        Vec3::new(-1.4, 0.6, 0.0),
        Vec3::new(0.0, 0.6, 0.0),
        Vec3::new(1.4, 0.6, 0.0),
    ];
    let tints = [
        Vec3::new(0.85, 0.20, 0.18),
        Vec3::new(0.30, 0.70, 0.35),
        Vec3::new(0.20, 0.35, 0.85),
    ];
    let per_sphere = 1800;
    let golden = PI * (3.0 - 5f32.sqrt());
    for (s, (&center, &tint)) in centers.iter().zip(&tints).enumerate() {
        for i in 0..per_sphere {
            let y = 1.0 - 2.0 * (i as f32 + 0.5) / per_sphere as f32;
            let r = (1.0 - y * y).sqrt();
            let a = golden * i as f32;
            let normal = Vec3::new(r * a.cos(), y, r * a.sin());
            let pos = center + normal * 0.55;
            let shade = 0.65 + 0.35 * normal.y.max(0.0);
            let rot = Quat::from_rotation_arc(Vec3::Y, normal);
            // Degree-1 SH: the z term flips colour between front and back.
            let rest = if s == 1 {
                let k = 0.6;
                vec![0.0, 0.0, 0.0, k, -k, k, 0.0, 0.0, 0.0]
            } else {
                vec![]
            };
            w.push(
                pos,
                Vec3::new(0.055, 0.006, 0.055),
                rot,
                tint * shade,
                0.9,
                &rest,
            );
        }
    }

    // Needles poking out of the right sphere.
    for _ in 0..30 {
        let dir = Vec3::new(
            rng.range(-1.0, 1.0),
            rng.range(0.0, 1.0),
            rng.range(-1.0, 1.0),
        )
        .normalize_or(Vec3::Y);
        let pos = centers[2] + dir * 0.75;
        w.push(
            pos,
            Vec3::new(0.35, 0.008, 0.008),
            Quat::from_rotation_arc(Vec3::X, dir),
            Vec3::new(0.95, 0.95, 0.9),
            0.8,
            &[],
        );
    }
    w.cloud
}

/// `n` small white splats on the Z axis between `z0` and `z1`, evenly spaced
/// but stored in a scrambled order (handy for sort tests).
pub fn line_along_z(n: usize, z0: f32, z1: f32) -> SplatCloud {
    let mut w = Writer::new(0);
    for i in 0..n {
        let k = (i * 7919) % n;
        let z = z0 + (z1 - z0) * k as f32 / n as f32;
        w.push(
            Vec3::new(0.0, 0.0, z),
            Vec3::splat(0.01),
            Quat::IDENTITY,
            Vec3::ONE,
            1.0,
            &[],
        );
    }
    w.cloud
}

/// Smooth value noise in [0, 1] (bilinear over a hashed lattice, smoothstep).
pub(crate) fn value_noise(x: f32, z: f32, seed: u32) -> f32 {
    let hash = |i: i32, j: i32| {
        let mut h =
            (i as u32).wrapping_mul(0x8da6_b343) ^ (j as u32).wrapping_mul(0xd816_3841) ^ seed;
        h ^= h >> 13;
        h = h.wrapping_mul(0x5bd1_e995);
        h ^= h >> 15;
        (h & 0xffff) as f32 / 65535.0
    };
    let (i, j) = (x.floor() as i32, z.floor() as i32);
    let (fx, fz) = (x - x.floor(), z - z.floor());
    let (sx, sz) = (fx * fx * (3.0 - 2.0 * fx), fz * fz * (3.0 - 2.0 * fz));
    let a = hash(i, j) + (hash(i + 1, j) - hash(i, j)) * sx;
    let b = hash(i, j + 1) + (hash(i + 1, j + 1) - hash(i, j + 1)) * sx;
    a + (b - a) * sz
}

/// A flat ground of `n` splats covering `-half..half` in x and z at height
/// 0 (Y up): flat discs on a jittered grid, coloured like a meadow and
/// forest floor (dry and green grass, moss, bare soil) by smooth noise.
pub fn ground_plane(half: f32, n: usize) -> SplatCloud {
    let mut w = Writer::new(0);
    let mut rng = Rng(0x2545_f491);
    let side = (n.max(1) as f32).sqrt().ceil() as usize;
    let spacing = 2.0 * half / side as f32;
    let dry = Vec3::new(0.46, 0.42, 0.27);
    let green = Vec3::new(0.24, 0.36, 0.16);
    let moss = Vec3::new(0.18, 0.27, 0.12);
    let soil = Vec3::new(0.27, 0.21, 0.15);
    for row in 0..side {
        for col in 0..side {
            if row * side + col >= n {
                break;
            }
            let x = -half + (col as f32 + rng.range(0.1, 0.9)) * spacing;
            let z = -half + (row as f32 + rng.range(0.1, 0.9)) * spacing;
            // Large patches of dry and green grass, smaller moss and soil.
            let wide =
                value_noise(x / 90.0, z / 90.0, 1) * 0.7 + value_noise(x / 23.0, z / 23.0, 2) * 0.3;
            let fine = value_noise(x / 6.0, z / 6.0, 3);
            let mut c = dry.lerp(green, ((wide - 0.35) * 2.5).clamp(0.0, 1.0));
            c = c.lerp(moss, ((fine - 0.62) * 3.0).clamp(0.0, 1.0) * 0.8);
            c = c.lerp(soil, ((0.3 - fine) * 3.0).clamp(0.0, 1.0) * 0.7);
            let jitter = rng.range(0.85, 1.1);
            let size = spacing * rng.range(0.55, 0.8);
            w.push(
                Vec3::new(x, 0.0, z),
                Vec3::new(size, spacing * 0.02, size * rng.range(0.7, 1.0)),
                Quat::from_rotation_y(rng.range(0.0, TAU)),
                c * jitter,
                1.0,
                &[],
            );
        }
    }
    w.cloud
}

/// A procedural landscape with `n` splats over 400 m x 400 m, for testing
/// performance with large scenes.
pub fn terrain(n: usize) -> SplatCloud {
    let mut w = Writer::new(0);
    let mut rng = Rng(0x9e37_79b9);
    let half = 200.0;
    let height = |x: f32, z: f32| {
        12.0 * (x * 0.021).sin() * (z * 0.017).cos()
            + 5.0 * (x * 0.063 + 1.3).sin() * (z * 0.051 + 0.7).sin()
            + 1.5 * (x * 0.21).sin() * (z * 0.19).cos()
    };
    let spacing = (4.0 * half * half / n.max(1) as f32).sqrt();
    for _ in 0..n {
        let x = rng.range(-half, half);
        let z = rng.range(-half, half);
        let y = height(x, z);
        let e = 0.5;
        let normal = Vec3::new(
            height(x - e, z) - height(x + e, z),
            2.0 * e,
            height(x, z - e) - height(x, z + e),
        )
        .normalize();
        let t = ((y + 18.0) / 36.0).clamp(0.0, 1.0);
        let grass = Vec3::new(0.22, 0.42, 0.16);
        let rock = Vec3::new(0.45, 0.40, 0.34);
        let snow = Vec3::new(0.92, 0.93, 0.95);
        let base = if t < 0.6 {
            grass.lerp(rock, t / 0.6)
        } else {
            rock.lerp(snow, (t - 0.6) / 0.4)
        };
        let jitter = 0.85 + 0.3 * rng.next();
        let size = spacing * rng.range(0.6, 1.1);
        let spin = Quat::from_rotation_y(rng.range(0.0, TAU));
        w.push(
            Vec3::new(x, y, z),
            Vec3::new(size, size * 0.08, size * 0.7),
            Quat::from_rotation_arc(Vec3::Y, normal) * spin,
            base * jitter,
            rng.range(0.6, 1.0),
            &[],
        );
    }
    w.cloud
}

/// Expected colour offset of the demo scene's middle sphere seen along `dir`
/// (used by render tests).
pub fn demo_sh_offset(dir_z: f32) -> Vec3 {
    let k = 0.6;
    Vec3::new(k, -k, k) * (SH_C1 * dir_z)
}

#[cfg(test)]
mod tests {
    #[test]
    fn ground_plane_is_flat_and_covers_its_square() {
        let c = super::ground_plane(50.0, 10_000);
        assert_eq!(c.len(), 10_000);
        c.validate().unwrap();
        assert!(
            c.positions
                .iter()
                .all(|p| p[1] == 0.0 && p[0].abs() <= 50.0 && p[2].abs() <= 50.0)
        );
        let b = c.bounds();
        assert!(b.min.x < -48.0 && b.max.x > 48.0 && b.min.z < -48.0 && b.max.z > 48.0);
    }

    use super::*;

    #[test]
    fn generated_clouds_are_consistent() {
        for c in [demo_scene(), line_along_z(50, 0.0, 1.0), terrain(5000)] {
            c.validate().unwrap();
            assert!(!c.is_empty());
        }
    }

    #[test]
    fn demo_sh_matches_reference_evaluator() {
        let c = demo_scene();
        // Find a splat from the middle sphere (it has non-zero SH).
        let i = (0..c.len())
            .find(|&i| c.sh_rest_of(i).iter().any(|v| *v != 0.0))
            .unwrap();
        let dir = Vec3::new(0.0, 0.0, -1.0);
        let got = sh::eval_rest(1, c.sh_rest_of(i), dir);
        assert!((got - demo_sh_offset(-1.0)).length() < 1e-6);
    }
}
