//! Scene objects: a loaded cloud plus where it sits in the world.

use std::sync::Arc;

use glam::{EulerRot, Mat4, Quat, Vec3};

use crate::asset::SplatAsset;
use crate::cloud::Aabb;

/// Which axis points "up" in the source data.
///
/// The viewer's world is Y-up. 3DGS captures come out of COLMAP with the
/// camera convention Y-down, which is why they look upside down in naive
/// viewers (the Blender addon needed the same fix).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UpAxis {
    /// -Y is up: 3DGS / COLMAP / SuperSplat exports. Rotated 180° about X.
    #[default]
    NegY,
    /// +Z is up: Blender, most laser scanners. Rotated -90° about X.
    PosZ,
    /// +Y is up: use the data as-is.
    PosY,
}

impl UpAxis {
    pub const ALL: [UpAxis; 3] = [UpAxis::NegY, UpAxis::PosZ, UpAxis::PosY];

    pub fn label(self) -> &'static str {
        match self {
            UpAxis::NegY => "-Y (3DGS / COLMAP)",
            UpAxis::PosZ => "+Z (Blender / scanners)",
            UpAxis::PosY => "+Y (as stored)",
        }
    }

    /// Rotation that brings this convention to the viewer's Y-up world.
    pub fn to_y_up(self) -> Mat4 {
        match self {
            UpAxis::NegY => Mat4::from_rotation_x(std::f32::consts::PI),
            UpAxis::PosZ => Mat4::from_rotation_x(-std::f32::consts::FRAC_PI_2),
            UpAxis::PosY => Mat4::IDENTITY,
        }
    }
}

/// Placement of an object in the world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    pub translation: Vec3,
    /// Extra rotation in degrees (applied X, then Y, then Z) after the up-axis fix.
    pub rotation_deg: Vec3,
    /// Uniform scale.
    pub scale: f32,
    pub up_axis: UpAxis,
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            translation: Vec3::ZERO,
            rotation_deg: Vec3::ZERO,
            scale: 1.0,
            up_axis: UpAxis::default(),
        }
    }
}

impl Transform {
    /// Object-to-world matrix: `T * R * S * up_fix`.
    pub fn matrix(&self) -> Mat4 {
        let r = Quat::from_euler(
            EulerRot::ZYX,
            self.rotation_deg.z.to_radians(),
            self.rotation_deg.y.to_radians(),
            self.rotation_deg.x.to_radians(),
        );
        Mat4::from_scale_rotation_translation(Vec3::splat(self.scale), r, self.translation)
            * self.up_axis.to_y_up()
    }
}

/// A grid of copies of an object (instances that share its splat data).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Copies {
    /// How many copies, the object itself included (1 = no extra copies).
    pub count: u32,
    /// Distance between neighbouring copies in world units; 0 = automatic
    /// (the object's footprint plus 10%).
    pub spacing: f32,
}

impl Default for Copies {
    fn default() -> Self {
        Self {
            count: 1,
            spacing: 0.0,
        }
    }
}

/// One object in the scene: an asset placed in the world, optionally repeated
/// as a grid of copies on the ground (world XZ) plane.
#[derive(Clone, Debug)]
pub struct SceneObject {
    /// Stable id (survives removing other objects).
    pub id: u64,
    pub name: String,
    pub asset: Arc<SplatAsset>,
    pub transform: Transform,
    pub visible: bool,
    /// Bounds of the bulk of the splats, in asset space (floaters trimmed).
    pub local_bounds: Aabb,
    pub copies: Copies,
    /// Only splats inside this box (asset space) are drawn. Scans usually
    /// carry a sky dome and stray splats around the area of interest, which
    /// matter once an object is repeated many times.
    pub crop: Option<Aabb>,
    /// Streamed SOG scenes: the finer levels that were not loaded are
    /// streamed in for the parts within this world distance of the camera
    /// (0 = never). See `crate::stream`.
    pub fine_distance: f32,
}

impl SceneObject {
    pub fn new(id: u64, name: impl Into<String>, asset: Arc<SplatAsset>) -> Self {
        let local_bounds = asset.framing_bounds;
        // Streamable assets start with the finest detail within a tenth of
        // their size.
        let fine_distance = if asset.stream.is_some() {
            (local_bounds.radius() * 0.1).max(1e-3)
        } else {
            0.0
        };
        Self {
            id,
            name: name.into(),
            asset,
            transform: Transform::default(),
            visible: true,
            local_bounds,
            copies: Copies::default(),
            crop: None,
            fine_distance,
        }
    }

    /// Index of the asset-space axis that points up in the world.
    pub fn up_axis_index(&self) -> usize {
        match self.transform.up_axis {
            UpAxis::NegY | UpAxis::PosY => 1,
            UpAxis::PosZ => 2,
        }
    }

    /// A crop box around the main area: the bulk of the splats across the
    /// ground, the full height along the up axis.
    pub fn main_area_crop(&self) -> Aabb {
        let mut b = self.local_bounds;
        let full = self.asset.bounds();
        if !b.is_valid() || !full.is_valid() {
            return full;
        }
        let up = self.up_axis_index();
        b.min[up] = full.min[up];
        b.max[up] = full.max[up];
        b
    }

    /// Grid columns for the copies (rows follow from the count).
    pub fn copy_columns(&self) -> u32 {
        (self.copies.count.max(1) as f32).sqrt().ceil() as u32
    }

    /// Distance between neighbouring copies in world units.
    pub fn copy_spacing(&self) -> f32 {
        if self.copies.spacing > 0.0 {
            return self.copies.spacing;
        }
        let b = self
            .crop
            .unwrap_or_else(|| self.asset.bounds())
            .transformed(&self.transform.matrix());
        if !b.is_valid() {
            return 1.0;
        }
        let s = b.size();
        (s.x.max(s.z) * 1.1).max(1e-3)
    }

    /// Asset-to-world matrices of all copies (the first is the object itself).
    pub fn instance_matrices(&self) -> impl Iterator<Item = Mat4> + '_ {
        let base = self.transform.matrix();
        let cols = self.copy_columns();
        let step = self.copy_spacing();
        (0..self.copies.count.max(1)).map(move |k| {
            let offset = Vec3::new((k % cols) as f32 * step, 0.0, (k / cols) as f32 * step);
            Mat4::from_translation(offset) * base
        })
    }

    /// Robust bounds in world space, covering all copies.
    pub fn world_bounds(&self) -> Aabb {
        let one = self.local_bounds.transformed(&self.transform.matrix());
        let n = self.copies.count.max(1);
        if n == 1 || !one.is_valid() {
            return one;
        }
        let cols = self.copy_columns();
        let rows = n.div_ceil(cols);
        let step = self.copy_spacing();
        Aabb {
            min: one.min,
            max: one.max + Vec3::new((cols - 1) as f32 * step, 0.0, (rows - 1) as f32 * step),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthetic;

    #[test]
    fn copies_form_a_grid() {
        let asset = Arc::new(SplatAsset::from_cloud("demo", &synthetic::demo_scene()));
        let mut o = SceneObject::new(1, "demo", asset);
        o.transform.up_axis = UpAxis::PosY;
        o.copies = Copies {
            count: 5,
            spacing: 10.0,
        };
        let m: Vec<Mat4> = o.instance_matrices().collect();
        assert_eq!(m.len(), 5);
        assert_eq!(o.copy_columns(), 3);
        assert_eq!(m[0].w_axis.truncate(), Vec3::ZERO);
        assert_eq!(m[4].w_axis.truncate(), Vec3::new(10.0, 0.0, 10.0));
        let b = o.world_bounds();
        let one = o.local_bounds;
        assert!((b.max.x - (one.max.x + 20.0)).abs() < 1e-4);
        assert!((b.max.z - (one.max.z + 10.0)).abs() < 1e-4);
    }
}
