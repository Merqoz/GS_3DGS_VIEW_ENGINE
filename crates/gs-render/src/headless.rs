//! Helpers for rendering without a window (tests, the `snapshot` example,
//! batch tools), plus the device limits and camera helpers the viewer shares.
//! Creating a headless device blocks, so that part is native-only.

use glam::Vec3;

use crate::FrameInput;

/// A device + queue with no window attached.
#[cfg(not(target_arch = "wasm32"))]
pub struct Headless {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_info: wgpu::AdapterInfo,
}

/// Device limits for splat scenes: the adapter's full buffer sizes (large
/// scenes need storage buffers far above WebGPU's 128 MiB default), WebGPU
/// defaults for everything else.
pub fn device_descriptor(adapter: &wgpu::Adapter) -> wgpu::DeviceDescriptor<'static> {
    let supported = adapter.limits();
    let defaults = wgpu::Limits::default();
    let required_limits = wgpu::Limits {
        max_storage_buffer_binding_size: supported.max_storage_buffer_binding_size,
        max_buffer_size: supported.max_buffer_size,
        max_texture_dimension_2d: defaults
            .max_texture_dimension_2d
            .min(supported.max_texture_dimension_2d),
        ..defaults
    };
    wgpu::DeviceDescriptor {
        label: Some("gs device"),
        required_limits,
        ..Default::default()
    }
}

/// Creates a headless device on a native backend (Vulkan / Metal / DX12).
/// `WGPU_BACKEND` overrides the choice. Returns `None` if no adapter exists.
#[cfg(not(target_arch = "wasm32"))]
pub fn create_device() -> Option<Headless> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
    if std::env::var_os("WGPU_BACKEND").is_none() {
        desc.backends = wgpu::Backends::PRIMARY;
    }
    let instance = wgpu::Instance::new(desc);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .ok()?;
    let adapter_info = adapter.get_info();
    let (device, queue) = pollster::block_on(adapter.request_device(&device_descriptor(&adapter)))
        .map_err(|e| log::warn!("request_device failed: {e}"))
        .ok()?;
    Some(Headless {
        device,
        queue,
        adapter_info,
    })
}

impl FrameInput {
    /// A perspective camera at `eye` looking at `target` (Y up), with a
    /// reverse-Z infinite projection.
    pub fn look_at(eye: Vec3, target: Vec3, fov_y_deg: f32, size: [u32; 2]) -> FrameInput {
        let view = glam::camera::rh::view::look_at_mat4(eye, target, Vec3::Y);
        let near = ((eye - target).length() * 1e-3).max(1e-4);
        let aspect = size[0].max(1) as f32 / size[1].max(1) as f32;
        // WebGPU clip space: z in [0, 1], y up (glam's "directx" convention).
        let proj = glam::camera::rh::proj::directx::perspective_infinite_reverse(
            fov_y_deg.to_radians(),
            aspect,
            near,
        );
        FrameInput {
            view,
            proj,
            camera_position: eye,
            near,
            size,
        }
    }

    /// The same camera for LOD selection (`gs_core::lod`).
    pub fn lod_view(&self) -> gs_core::lod::View {
        gs_core::lod::View {
            view: self.view,
            proj: self.proj,
            camera_position: self.camera_position,
            height_px: self.size[1].max(1) as f32,
            near: self.near,
        }
    }
}
