//! Scene objects: a loaded cloud plus where it sits in the world.

use std::sync::Arc;

use glam::{EulerRot, Mat4, Quat, Vec3};

use crate::cloud::{Aabb, SplatCloud};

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

/// One object in the scene.
#[derive(Clone, Debug)]
pub struct SceneObject {
    /// Stable id (survives removing other objects).
    pub id: u64,
    pub name: String,
    pub cloud: Arc<SplatCloud>,
    pub transform: Transform,
    pub visible: bool,
    /// Bounds of the bulk of the splats, in object space (floaters trimmed).
    pub local_bounds: Aabb,
}

impl SceneObject {
    pub fn new(id: u64, name: impl Into<String>, cloud: Arc<SplatCloud>) -> Self {
        let local_bounds = cloud.robust_bounds(0.02);
        Self {
            id,
            name: name.into(),
            cloud,
            transform: Transform::default(),
            visible: true,
            local_bounds,
        }
    }

    /// Robust bounds in world space.
    pub fn world_bounds(&self) -> Aabb {
        self.local_bounds.transformed(&self.transform.matrix())
    }
}
