//! Orbit camera with pan, zoom and WASD fly movement.
//!
//! Input moves a goal pose; the drawn camera eases towards it every frame
//! ([`OrbitCamera::update`]), so orbiting, panning, wheel zoom and flying
//! glide instead of jumping, whatever the frame rate.

use glam::{Mat4, Vec3};
use gs_core::Aabb;
use gs_render::FrameInput;

/// Where the camera is (or is going): orbit centre, angles and distance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub target: Vec3,
    /// Rotation around world +Y, radians.
    pub yaw: f32,
    /// Elevation, radians (clamped just short of the poles).
    pub pitch: f32,
    pub distance: f32,
}

impl Pose {
    fn offset_dir(&self) -> Vec3 {
        Vec3::new(
            self.pitch.cos() * self.yaw.sin(),
            self.pitch.sin(),
            self.pitch.cos() * self.yaw.cos(),
        )
    }

    fn forward(&self) -> Vec3 {
        -self.offset_dir()
    }

    fn right(&self) -> Vec3 {
        self.forward().cross(Vec3::Y).normalize_or(Vec3::X)
    }
}

pub struct OrbitCamera {
    /// The pose being drawn.
    pub pose: Pose,
    /// The pose input is taking the camera to.
    goal: Pose,
    pub fov_y_deg: f32,
    /// Size of the scene, used to scale zoom limits and fly speed.
    pub scene_radius: f32,
    /// Ease the camera towards its goal (off = jump straight there).
    pub smooth: bool,
    /// Flying: the velocity the keys ask for this frame, and the current one.
    fly_wish: Vec3,
    fly_velocity: Vec3,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        let pose = Pose {
            target: Vec3::ZERO,
            yaw: 0.6,
            pitch: 0.35,
            distance: 6.0,
        };
        Self {
            pose,
            goal: pose,
            fov_y_deg: 50.0,
            scene_radius: 3.0,
            smooth: true,
            fly_wish: Vec3::ZERO,
            fly_velocity: Vec3::ZERO,
        }
    }
}

/// Time constants (seconds): orbit and pan follow the hand closely, wheel
/// zoom and flying a little more softly.
const POSE_TAU: f32 = 0.05;
const ZOOM_TAU: f32 = 0.09;
const FLY_TAU: f32 = 0.15;

/// Share of the remaining way covered in `dt` with time constant `tau`.
fn ease(dt: f32, tau: f32) -> f32 {
    1.0 - (-dt / tau).exp()
}

impl OrbitCamera {
    pub fn eye(&self) -> Vec3 {
        self.pose.target + self.pose.offset_dir() * self.pose.distance
    }

    pub fn view(&self) -> Mat4 {
        glam::camera::rh::view::look_at_mat4(self.eye(), self.pose.target, Vec3::Y)
    }

    /// Near plane. Reverse-Z with an infinite far plane keeps depth precise even
    /// with a tiny near plane, so it just scales with the orbit distance.
    pub fn near(&self) -> f32 {
        (self.pose.distance * 1e-4).clamp(1e-5, 1.0)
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

    /// Jumps to `pose` (no easing).
    pub fn set_pose(&mut self, pose: Pose) {
        let pose = Pose {
            pitch: pose.pitch.clamp(-1.55, 1.55),
            distance: pose.distance.max(1e-5),
            ..pose
        };
        self.pose = pose;
        self.goal = pose;
        self.fly_velocity = Vec3::ZERO;
    }

    /// Finishes any easing at once.
    pub fn snap(&mut self) {
        self.set_pose(self.goal);
    }

    /// Looks at the whole box from the current direction (eased).
    pub fn frame_bounds(&mut self, b: &Aabb) {
        if !b.is_valid() {
            return;
        }
        let r = b.radius().max(1e-3);
        self.scene_radius = r;
        self.goal.target = b.center();
        self.goal.distance = r / (self.fov_y_deg.to_radians() * 0.5).sin() * 1.05;
        self.fly_velocity = Vec3::ZERO;
    }

    /// Turns the goal to look from these angles (radians).
    pub fn look_from(&mut self, yaw: f32, pitch: f32) {
        self.goal.yaw = yaw;
        self.goal.pitch = pitch.clamp(-1.55, 1.55);
    }

    /// The pose input is taking the camera to.
    pub fn goal(&self) -> Pose {
        self.goal
    }

    /// Mouse drag in points.
    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.goal.yaw -= dx * 0.006;
        self.goal.pitch = (self.goal.pitch + dy * 0.006).clamp(-1.55, 1.55);
    }

    /// Mouse drag in points; `viewport_height` in points. The point under the
    /// cursor (at target depth) follows the mouse.
    pub fn pan(&mut self, dx: f32, dy: f32, viewport_height: f32) {
        let g = &mut self.goal;
        let k =
            2.0 * g.distance * (self.fov_y_deg.to_radians() * 0.5).tan() / viewport_height.max(1.0);
        let up = g.right().cross(g.forward());
        g.target += (-g.right() * dx + up * dy) * k;
    }

    /// Multiplies the orbit distance (< 1 zooms in).
    pub fn zoom(&mut self, factor: f32) {
        let r = self.scene_radius.max(1e-3);
        self.goal.distance = (self.goal.distance * factor).clamp(r * 1e-5, r * 200.0);
    }

    /// Keys held this frame: `dir` x = right, y = up, z = forward (zero when
    /// none), `speed` in world units per second. The camera speeds up and
    /// brakes smoothly.
    pub fn fly(&mut self, dir: Vec3, speed: f32) {
        let g = &self.goal;
        self.fly_wish = (g.right() * dir.x + Vec3::Y * dir.y + g.forward() * dir.z) * speed;
    }

    /// Advances the easing by `dt` seconds. Returns true while the camera is
    /// still on its way (keep drawing frames).
    pub fn update(&mut self, dt: f32) -> bool {
        let dt = dt.clamp(0.0, 0.1);
        // Flying moves the goal; the velocity eases towards what the keys ask.
        let fly = if self.smooth { ease(dt, FLY_TAU) } else { 1.0 };
        self.fly_velocity += (self.fly_wish - self.fly_velocity) * fly;
        self.fly_wish = Vec3::ZERO;
        let reach = self.goal.distance.max(self.scene_radius * 1e-4);
        if self.fly_velocity.length() < reach * 1e-3 {
            self.fly_velocity = Vec3::ZERO;
        }
        self.goal.target += self.fly_velocity * dt;

        if !self.smooth {
            self.pose = self.goal;
            return self.fly_velocity != Vec3::ZERO;
        }
        let (k, kz) = (ease(dt, POSE_TAU), ease(dt, ZOOM_TAU));
        let (p, g) = (&mut self.pose, &self.goal);
        p.target += (g.target - p.target) * k;
        p.yaw += (g.yaw - p.yaw) * k;
        p.pitch += (g.pitch - p.pitch) * k;
        p.distance = (p.distance.ln() + (g.distance.ln() - p.distance.ln()) * kz).exp();
        // Close enough: land exactly, so the view (and the draw list) settles.
        let settled = (g.target - p.target).length() < p.distance * 1e-4
            && (g.yaw - p.yaw).abs() < 1e-4
            && (g.pitch - p.pitch).abs() < 1e-4
            && (g.distance / p.distance - 1.0).abs() < 1e-4;
        if settled {
            self.pose = self.goal;
        }
        !settled || self.fly_velocity != Vec3::ZERO
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eases_towards_the_goal_and_settles() {
        let mut c = OrbitCamera::default();
        let start = c.pose;
        c.zoom(0.5);
        c.orbit(100.0, 0.0);
        assert!(c.update(1.0 / 60.0), "still moving after one frame");
        assert!(c.pose.distance < start.distance && c.pose.distance > start.distance * 0.5);
        let mut frames = 0;
        while c.update(1.0 / 60.0) {
            frames += 1;
            assert!(frames < 600, "never settles");
        }
        assert!((c.pose.distance - start.distance * 0.5).abs() < 1e-6);
        assert_eq!(c.pose, c.goal);
    }

    #[test]
    fn flying_accelerates_and_brakes() {
        let mut c = OrbitCamera::default();
        let start = c.pose.target;
        c.fly(Vec3::Z, 2.0);
        c.update(0.05);
        let first = c.fly_velocity.length();
        assert!(first > 0.0 && first < 2.0, "speeds up gradually: {first}");
        for _ in 0..60 {
            c.fly(Vec3::Z, 2.0);
            c.update(1.0 / 60.0);
        }
        assert!((c.fly_velocity.length() - 2.0).abs() < 0.05);
        // Keys released: it brakes to a stop, a little further on.
        let mut frames = 0;
        while c.update(1.0 / 60.0) {
            frames += 1;
            assert!(frames < 600);
        }
        assert!(c.fly_velocity == Vec3::ZERO);
        assert!((c.pose.target - start).length() > 2.0);
    }

    #[test]
    fn without_smoothing_it_jumps() {
        let mut c = OrbitCamera {
            smooth: false,
            ..Default::default()
        };
        c.zoom(0.5);
        c.update(1.0 / 60.0);
        assert!((c.pose.distance - 3.0).abs() < 1e-6);
    }
}
