//! Scene objects: a loaded cloud plus where it sits in the world.

use std::sync::Arc;

use glam::{EulerRot, Mat4, Quat, Vec3};

use crate::asset::SplatAsset;
use crate::cloud::Aabb;
use crate::forest::{Brush, Placement};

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
    /// Close-up distance in world units (0 = off): parts of the object
    /// this close to the camera get the detail first (`LodParams::near_priority`),
    /// and for Streamed SOG scenes the finer levels that were not loaded are
    /// streamed in there (`crate::stream`).
    pub fine_distance: f32,
    /// Hand-placed copies (forest brush, scatter). When there are any, they
    /// are the copies, instead of the grid of `copies`.
    pub placements: Vec<Placement>,
    /// Bumped whenever `placements` change.
    pub placements_rev: u64,
    /// The point of the asset that stands on the ground at a placement, in
    /// asset space: the middle of the bounds, at the lowest splats.
    pub ground_anchor: Vec3,
    /// How the object brush places copies of this object (each object keeps
    /// its own: trees turned and sized at random, houses perhaps not).
    pub brush: Brush,
}

impl SceneObject {
    pub fn new(id: u64, name: impl Into<String>, asset: Arc<SplatAsset>) -> Self {
        let local_bounds = asset.framing_bounds;
        // Close-up detail within a tenth of the object's size.
        let fine_distance = (local_bounds.radius() * 0.1).max(1e-3);
        let mut object = Self {
            id,
            name: name.into(),
            asset,
            transform: Transform::default(),
            visible: true,
            local_bounds,
            copies: Copies::default(),
            crop: None,
            fine_distance,
            placements: Vec::new(),
            placements_rev: 0,
            ground_anchor: Vec3::ZERO,
            brush: Brush::default(),
        };
        object.update_ground_anchor();
        object.brush = object.default_brush();
        object
    }

    /// Sets the up axis; the ground anchor follows.
    pub fn set_up_axis(&mut self, up: UpAxis) {
        if self.transform.up_axis != up {
            self.transform.up_axis = up;
            self.update_ground_anchor();
        }
    }

    /// [`Self::update_ground_anchor`], builder style.
    pub fn with_ground_anchor(mut self) -> Self {
        self.update_ground_anchor();
        self
    }

    /// Finds `ground_anchor` for the current up axis: below the middle of
    /// the framing bounds, at the lowest splats (ignoring the lowest 0.5%).
    pub fn update_ground_anchor(&mut self) {
        let r = self.transform.up_axis.to_y_up();
        let records = &self.asset.records;
        let step = (records.len() / 200_000).max(1);
        let mut heights: Vec<f32> = records
            .iter()
            .step_by(step)
            .map(|rec| r.transform_point3(Vec3::from_array(rec.pos)).y)
            .filter(|y| y.is_finite())
            .collect();
        let low = if heights.is_empty() {
            0.0
        } else {
            let k = heights.len() / 200;
            *heights.select_nth_unstable_by(k, f32::total_cmp).1
        };
        let mid = r.transform_point3(self.local_bounds.center());
        self.ground_anchor = r.inverse().transform_point3(Vec3::new(mid.x, low, mid.z));
    }

    /// Brush settings that suit this object: copies 80% of its width apart
    /// on the ground (crowns just touching for trees), a brush about four
    /// copies across.
    pub fn default_brush(&self) -> Brush {
        let spacing = (self.footprint_width() * 0.8).max(1e-3);
        Brush {
            radius: spacing * 2.0,
            spacing,
            ..Brush::default()
        }
    }

    /// Number of copies drawn.
    pub fn copy_count(&self) -> usize {
        if self.placements.is_empty() {
            self.copies.count.max(1) as usize
        } else {
            self.placements.len()
        }
    }

    /// Width of one placed copy on the ground (at size 1), in world units.
    pub fn footprint_width(&self) -> f32 {
        let b = self.local_bounds.transformed(&self.placement_base());
        if b.is_valid() {
            b.size().x.max(b.size().z)
        } else {
            1.0
        }
    }

    /// Placed copies make a landscape: close-up detail then matters within
    /// a few hundred metres (about 30 copies across), not within a tenth of
    /// one object, so the nearest copies get the detail first. Only raises
    /// it (0 = off stays off).
    pub fn landscape_close_up(&mut self) {
        let reach = self.footprint_width() * 30.0;
        if self.fine_distance > 0.0 && self.fine_distance < reach {
            self.fine_distance = reach;
        }
    }

    /// Asset-to-world matrix of a placement: the ground anchor stands at the
    /// placement's position, turned and sized as it says.
    pub fn placement_matrix(&self, p: &Placement) -> Mat4 {
        place(&self.placement_base(), p)
    }

    /// What all placements share: the object's rotation and size (not its
    /// position, which the placements decide), ground anchor at the origin.
    fn placement_base(&self) -> Mat4 {
        let mut base = self.transform.matrix();
        base.w_axis = glam::Vec4::W;
        base * Mat4::from_translation(-self.ground_anchor)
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

    /// Asset-to-world matrices of all copies: the placements if there are
    /// any, else the grid (the first is the object itself).
    pub fn instance_matrices(&self) -> Box<dyn Iterator<Item = Mat4> + '_> {
        if !self.placements.is_empty() {
            let base = self.placement_base();
            return Box::new(self.placements.iter().map(move |p| place(&base, p)));
        }
        let base = self.transform.matrix();
        let cols = self.copy_columns();
        let step = self.copy_spacing();
        Box::new((0..self.copies.count.max(1)).map(move |k| {
            let offset = Vec3::new((k % cols) as f32 * step, 0.0, (k / cols) as f32 * step);
            Mat4::from_translation(offset) * base
        }))
    }

    /// Robust bounds in world space, covering all copies.
    pub fn world_bounds(&self) -> Aabb {
        if !self.placements.is_empty() {
            let mut ground = Aabb::EMPTY;
            let mut biggest = 0.0f32;
            for p in &self.placements {
                ground.extend(p.position);
                biggest = biggest.max(p.scale);
            }
            let one = self.placement_matrix(&Placement {
                position: Vec3::ZERO,
                yaw: 0.0,
                scale: biggest,
            });
            let shape = self.local_bounds.transformed(&one);
            let reach = shape.size().x.max(shape.size().z) * 0.5;
            return Aabb {
                min: ground.min + Vec3::new(-reach, shape.min.y.min(0.0), -reach),
                max: ground.max + Vec3::new(reach, shape.max.y.max(0.0), reach),
            };
        }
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

/// `base` stood at a placement: turned about the world up axis, sized, moved.
fn place(base: &Mat4, p: &Placement) -> Mat4 {
    Mat4::from_scale_rotation_translation(
        Vec3::splat(p.scale),
        glam::Quat::from_rotation_y(p.yaw),
        p.position,
    ) * *base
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

    #[test]
    fn placements_stand_the_object_on_the_ground() {
        // A Y-down capture, as 3DGS files come.
        let mut cloud = synthetic::demo_scene();
        for p in &mut cloud.positions {
            p[1] = -p[1];
        }
        let asset = Arc::new(SplatAsset::from_cloud("demo", &cloud));
        let mut o = SceneObject::new(1, "demo", asset);
        assert_eq!(o.transform.up_axis, UpAxis::NegY);
        let at = Vec3::new(50.0, 2.0, -30.0);
        o.placements = vec![
            Placement {
                position: at,
                yaw: 1.0,
                scale: 2.0,
            },
            Placement {
                position: Vec3::ZERO,
                yaw: 0.0,
                scale: 1.0,
            },
        ];
        assert_eq!(o.copy_count(), 2);
        let m: Vec<Mat4> = o.instance_matrices().collect();
        assert_eq!(m.len(), 2);
        // The anchor lands on the placement; the copy stands above it.
        assert!((m[0].transform_point3(o.ground_anchor) - at).length() < 1e-3);
        let top = m[0].transform_point3(o.local_bounds.center());
        assert!(top.y > at.y, "the middle of the object is above the ground");
        let b = o.world_bounds();
        assert!(b.contains(at) && b.contains(Vec3::ZERO));
    }
}
