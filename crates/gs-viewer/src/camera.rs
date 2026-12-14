//! Orbit camera with pan, zoom and WASD fly movement.

use glam::{Mat4, Vec3};
use gs_core::Aabb;
use gs_render::FrameInput;

pub struct OrbitCamera {
    pub target: Vec3,
    /// Rotation around world +Y, radians.
    pub yaw: f32,
    /// Elevation, radians (clamped just short of the poles).
    pub pitch: f32,
    pub distance: f32,
    pub fov_y_deg: f32,
    /// Size of the scene, used to scale zoom limits and fly speed.
    pub scene_radius: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: Vec3::ZERO,
            yaw: 0.6,
            pitch: 0.35,
            distance: 6.0,
            fov_y_deg: 50.0,
            scene_radius: 3.0,
        }
    }
}

impl OrbitCamera {
    fn offset_dir(&self) -> Vec3 {
        Vec3::new(
            self.pitch.cos() * self.yaw.sin(),
            self.pitch.sin(),
            self.pitch.cos() * self.yaw.cos(),
        )
    }

    pub fn eye(&self) -> Vec3 {
        self.target + self.offset_dir() * self.distance
    }

    pub fn forward(&self) -> Vec3 {
        -self.offset_dir()
    }

    pub fn right(&self) -> Vec3 {
        self.forward().cross(Vec3::Y).normalize_or(Vec3::X)
    }

    pub fn view(&self) -> Mat4 {
        glam::camera::rh::view::look_at_mat4(self.eye(), self.target, Vec3::Y)
    }

    /// Near plane. Reverse-Z with an infinite far plane keeps depth precise even
    /// with a tiny near plane, so it just scales with the orbit distance.
    pub fn near(&self) -> f32 {
        (self.distance * 1e-4).clamp(1e-5, 1.0)
    }

    pub fn frame_input(&self, size: [u32; 2]) -> FrameInput {
        let aspect = size[0].max(1) as f32 / size[1].max(1) as f32;
        let near = self.near();
        FrameInput {
            view: self.view(),
            proj: glam::camera::rh::proj::directx::perspective_infinite_reverse(
                self.fov_y_deg.to_radians(),
                aspect,
                near,
            ),
            camera_position: self.eye(),
            near,
            size,
        }
    }

    /// Looks at the whole box from the current direction.
    pub fn frame_bounds(&mut self, b: &Aabb) {
        if !b.is_valid() {
            return;
        }
        let r = b.radius().max(1e-3);
        self.target = b.center();
        self.scene_radius = r;
        self.distance = r / (self.fov_y_deg.to_radians() * 0.5).sin() * 1.05;
    }

    /// Mouse drag in points.
    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.006;
        self.pitch = (self.pitch + dy * 0.006).clamp(-1.55, 1.55);
    }

    /// Mouse drag in points; `viewport_height` in points. The point under the
    /// cursor (at target depth) follows the mouse.
    pub fn pan(&mut self, dx: f32, dy: f32, viewport_height: f32) {
        let k = 2.0 * self.distance * (self.fov_y_deg.to_radians() * 0.5).tan()
            / viewport_height.max(1.0);
        let up = self.right().cross(self.forward());
        self.target += (-self.right() * dx + up * dy) * k;
    }

    /// Multiplies the orbit distance (< 1 zooms in).
    pub fn zoom(&mut self, factor: f32) {
        let r = self.scene_radius.max(1e-3);
        self.distance = (self.distance * factor).clamp(r * 1e-5, r * 200.0);
    }

    /// Moves target and eye together. `dir`: x = right, y = up, z = forward.
    pub fn fly(&mut self, dir: Vec3, dt: f32, speed: f32) {
        let movement = self.right() * dir.x + Vec3::Y * dir.y + self.forward() * dir.z;
        self.target += movement * speed * dt;
    }
}
