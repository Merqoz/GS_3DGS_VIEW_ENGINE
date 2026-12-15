//! The in-memory representation of one splat (or point-cloud) object.

use glam::{Mat4, Vec3};

/// What the source file contained.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CloudKind {
    /// A trained 3D Gaussian Splatting model (shape, opacity, SH colour).
    #[default]
    Gaussian,
    /// A plain coloured point cloud. Shapes are synthesised as small round
    /// splats so it can still be drawn in every display mode.
    PointCloud,
}

/// One splat object, stored as structure-of-arrays.
///
/// All per-splat vectors have the same length. Colours are kept in the space
/// the model was trained in (display / sRGB-like values), exactly as the
/// original 3DGS renderer uses them.
#[derive(Clone, Debug, Default)]
pub struct SplatCloud {
    pub kind: CloudKind,
    /// Centre positions in the file's own coordinates.
    pub positions: Vec<[f32; 3]>,
    /// Natural log of the three axis scales (as stored in 3DGS PLY files).
    pub log_scales: Vec<[f32; 3]>,
    /// Unit quaternions in `(w, x, y, z)` order.
    pub rotations: Vec<[f32; 4]>,
    /// Opacity in `0..=1` (already passed through the sigmoid).
    pub opacities: Vec<f32>,
    /// Base colour `0.5 + SH_C0 * f_dc`, not clamped.
    pub colors: Vec<[f32; 3]>,
    /// Spherical-harmonics degree of `sh_rest` (0 = no view dependence).
    pub sh_degree: u8,
    /// Non-DC SH coefficients: per splat `rest_coeffs(sh_degree) * 3` floats,
    /// coefficient-major with interleaved RGB (`[c0.r, c0.g, c0.b, c1.r, ...]`).
    pub sh_rest: Vec<f32>,
}

impl SplatCloud {
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Floats of `sh_rest` per splat.
    pub fn sh_rest_stride(&self) -> usize {
        crate::sh::rest_coeffs(self.sh_degree) * 3
    }

    /// The non-DC SH coefficients of splat `i`.
    pub fn sh_rest_of(&self, i: usize) -> &[f32] {
        let s = self.sh_rest_stride();
        &self.sh_rest[i * s..(i + 1) * s]
    }

    /// Checks that all arrays agree in length.
    pub fn validate(&self) -> Result<(), String> {
        let n = self.len();
        let checks = [
            ("log_scales", self.log_scales.len()),
            ("rotations", self.rotations.len()),
            ("opacities", self.opacities.len()),
            ("colors", self.colors.len()),
        ];
        for (name, len) in checks {
            if len != n {
                return Err(format!("{name} has {len} entries, expected {n}"));
            }
        }
        if self.sh_rest.len() != n * self.sh_rest_stride() {
            return Err(format!(
                "sh_rest has {} values, expected {}",
                self.sh_rest.len(),
                n * self.sh_rest_stride()
            ));
        }
        Ok(())
    }

    /// Exact bounds of all splat centres.
    pub fn bounds(&self) -> Aabb {
        let mut b = Aabb::EMPTY;
        for p in &self.positions {
            b.extend(Vec3::from_array(*p));
        }
        b
    }

    /// Bounds that ignore the outermost `trim` fraction of splats on each axis
    /// (e.g. `0.02` drops 2% at both ends). Captures often contain a few
    /// far-away floaters that would otherwise make "frame all" useless.
    pub fn robust_bounds(&self, trim: f32) -> Aabb {
        robust_bounds_of(self.len(), |i| self.positions[i], trim)
    }

    /// Typical spacing between neighbouring points, estimated from the
    /// bounding box. Used to give plain point clouds a sensible splat size.
    pub fn estimate_spacing(&self) -> f32 {
        let b = self.robust_bounds(0.01);
        if !b.is_valid() || self.is_empty() {
            return 0.01;
        }
        let s = b.size().max(Vec3::splat(1e-6));
        // Scans sample surfaces, so spread the points over half the box surface.
        let area = s.x * s.y + s.y * s.z + s.z * s.x;
        (area / self.len() as f32).sqrt().max(1e-6)
    }
}

/// Bounds of `n` points that ignore the outermost `trim` fraction on each
/// axis (see [`SplatCloud::robust_bounds`]). Samples at most ~200k points.
pub fn robust_bounds_of(n: usize, position: impl Fn(usize) -> [f32; 3], trim: f32) -> Aabb {
    if n == 0 {
        return Aabb::EMPTY;
    }
    let step = (n / 200_000).max(1);
    let mut axes: [Vec<f32>; 3] = Default::default();
    for i in (0..n).step_by(step) {
        let p = position(i);
        for (axis, v) in axes.iter_mut().zip(p) {
            if v.is_finite() {
                axis.push(v);
            }
        }
    }
    let mut min = Vec3::ZERO;
    let mut max = Vec3::ZERO;
    for (k, axis) in axes.iter_mut().enumerate() {
        if axis.is_empty() {
            return Aabb::EMPTY;
        }
        let last = axis.len() - 1;
        let lo = ((last as f32) * trim).floor() as usize;
        let hi = ((last as f32) * (1.0 - trim)).ceil() as usize;
        let lo_v = *axis.select_nth_unstable_by(lo, f32::total_cmp).1;
        let hi_v = *axis.select_nth_unstable_by(hi.min(last), f32::total_cmp).1;
        min[k] = lo_v;
        max[k] = hi_v;
    }
    Aabb { min, max }
}

/// Axis-aligned bounding box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Default for Aabb {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Aabb {
    pub const EMPTY: Aabb = Aabb {
        min: Vec3::splat(f32::INFINITY),
        max: Vec3::splat(f32::NEG_INFINITY),
    };

    pub fn is_valid(&self) -> bool {
        self.min.cmple(self.max).all() && self.min.is_finite() && self.max.is_finite()
    }

    pub fn extend(&mut self, p: Vec3) {
        if p.is_finite() {
            self.min = self.min.min(p);
            self.max = self.max.max(p);
        }
    }

    pub fn contains(&self, p: Vec3) -> bool {
        p.cmpge(self.min).all() && p.cmple(self.max).all()
    }

    pub fn union(&self, other: &Aabb) -> Aabb {
        if !self.is_valid() {
            return *other;
        }
        if !other.is_valid() {
            return *self;
        }
        Aabb {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    pub fn size(&self) -> Vec3 {
        self.max - self.min
    }

    /// Half the diagonal.
    pub fn radius(&self) -> f32 {
        self.size().length() * 0.5
    }

    /// Bounds of this box after a transform (all 8 corners are transformed).
    pub fn transformed(&self, m: &Mat4) -> Aabb {
        if !self.is_valid() {
            return *self;
        }
        let mut out = Aabb::EMPTY;
        for i in 0..8 {
            let c = Vec3::new(
                if i & 1 == 0 { self.min.x } else { self.max.x },
                if i & 2 == 0 { self.min.y } else { self.max.y },
                if i & 4 == 0 { self.min.z } else { self.max.z },
            );
            out.extend(m.transform_point3(c));
        }
        out
    }
}
