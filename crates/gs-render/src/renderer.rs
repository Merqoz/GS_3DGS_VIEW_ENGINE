use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use gs_core::SplatCloud;
use wgpu::util::DeviceExt;

use crate::pack::{self, SPLAT_WORDS};
use crate::{DisplayMode, GaussianMode, RenderSettings};

/// Offscreen colour storage. Classic tones render through an sRGB *view* of
/// the same texture so blending happens in linear light.
const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const COLOR_FORMAT_SRGB: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const WORKGROUP: u32 = 256;

const FLAG_NORMALIZED_KERNEL: u32 = 1;
const FLAG_MIN_PIXEL_DISCARD: u32 = 2;
const FLAG_ALPHA_CLIP: u32 = 4;
const FLAG_AA_COMPENSATION: u32 = 8;
const FLAG_LINEAR_OUTPUT: u32 = 16;
const FLAG_USE_SH: u32 = 32;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Globals {
    view: [[f32; 4]; 4],
    proj: [[f32; 4]; 4],
    viewport: [f32; 4],
    focal: [f32; 4],
    shape: [f32; 4],
    style: [f32; 4],
    misc: [f32; 4],
    counts: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ObjectGpu {
    model: [[f32; 4]; 4],
    camera_local: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ResolveParams {
    exposure: f32,
    dst_srgb: u32,
    _pad: [u32; 2],
}

/// Camera and output size for one frame.
#[derive(Clone, Copy, Debug)]
pub struct FrameInput {
    /// World-to-view matrix (right-handed, camera looks down -Z).
    pub view: Mat4,
    /// Projection with WebGPU depth range (z in 0..1). Use reverse-Z
    /// (`glam::camera::rh::proj::directx::perspective_infinite_reverse`): the
    /// point modes test depth with `Greater`.
    pub proj: Mat4,
    pub camera_position: Vec3,
    pub near: f32,
    /// Output size in physical pixels.
    pub size: [u32; 2],
}

/// Per-object state for a frame, in the order the clouds were uploaded.
#[derive(Clone, Copy, Debug)]
pub struct ObjectInput {
    pub model: Mat4,
    pub visible: bool,
}

/// What a frame drew.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameStats {
    pub mode: DisplayMode,
    /// Instances submitted to the draw call.
    pub instances: u32,
}

/// Facts about the uploaded scene.
#[derive(Clone, Copy, Debug, Default)]
pub struct SceneInfo {
    pub splats: u32,
    pub objects: u32,
    /// SH degree kept on the GPU (may be lower than in the files if memory is short).
    pub sh_degree: u8,
    /// Highest SH degree found in the files.
    pub sh_degree_in_files: u8,
    pub gpu_bytes: u64,
}

#[derive(Debug, thiserror::Error)]
pub enum UploadError {
    #[error("the scene is too large for this GPU: {0}")]
    TooLarge(String),
}

struct GpuScene {
    info: SceneInfo,
    sh_stride: u32,
    objects_buf: wgpu::Buffer,
    order_buf: wgpu::Buffer,
    preprocess_bg: wgpu::BindGroup,
    draw_bg: wgpu::BindGroup,
}

struct Targets {
    size: [u32; 2],
    view_plain: wgpu::TextureView,
    view_srgb: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    screen_bg: wgpu::BindGroup,
    // Read by `capture_rgba8`, which browsers can't run (it blocks).
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    capture_bg: wgpu::BindGroup,
}

struct DrawPipelines {
    splat: wgpu::RenderPipeline,
    points: wgpu::RenderPipeline,
    solid: wgpu::RenderPipeline,
}

/// Renders splat scenes into an offscreen image.
pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    globals_buf: wgpu::Buffer,
    preprocess_layout: wgpu::BindGroupLayout,
    draw_layout: wgpu::BindGroupLayout,
    resolve_layout: wgpu::BindGroupLayout,
    preprocess_pipeline: wgpu::ComputePipeline,
    display_pipelines: DrawPipelines,
    linear_pipelines: DrawPipelines,
    resolve_module: wgpu::ShaderModule,
    resolve_pipeline_layout: wgpu::PipelineLayout,
    resolve_pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    screen_params: wgpu::Buffer,
    capture_params: wgpu::Buffer,
    scene: Option<GpuScene>,
    targets: Option<Targets>,
    order_len: u32,
}

fn storage_entry(
    binding: u32,
    read_only: bool,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

impl Renderer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let preprocess_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gs preprocess"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("shaders/common.wgsl"),
                    include_str!("shaders/preprocess.wgsl")
                )
                .into(),
            ),
        });
        let draw_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gs draw"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("shaders/common.wgsl"),
                    include_str!("shaders/draw.wgsl")
                )
                .into(),
            ),
        });
        let resolve_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gs resolve"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("shaders/common.wgsl"),
                    include_str!("shaders/resolve.wgsl")
                )
                .into(),
            ),
        });

        let cs = wgpu::ShaderStages::COMPUTE;
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let preprocess_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gs preprocess layout"),
            entries: &[
                uniform_entry(0, cs),
                storage_entry(1, true, cs),
                storage_entry(2, true, cs),
                storage_entry(3, true, cs),
                storage_entry(4, false, cs),
            ],
        });
        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gs draw layout"),
            entries: &[
                uniform_entry(0, vf),
                storage_entry(1, true, wgpu::ShaderStages::VERTEX),
                storage_entry(2, true, wgpu::ShaderStages::VERTEX),
            ],
        });
        let resolve_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gs resolve layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                uniform_entry(1, wgpu::ShaderStages::FRAGMENT),
            ],
        });

        let preprocess_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gs preprocess pipeline layout"),
            bind_group_layouts: &[Some(&preprocess_layout)],
            immediate_size: 0,
        });
        let preprocess_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("gs preprocess"),
                layout: Some(&preprocess_pl),
                module: &preprocess_module,
                entry_point: Some("preprocess"),
                compilation_options: Default::default(),
                cache: None,
            });

        let draw_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gs draw pipeline layout"),
            bind_group_layouts: &[Some(&draw_layout)],
            immediate_size: 0,
        });
        let make_set = |format| DrawPipelines {
            splat: draw_pipeline(
                device,
                &draw_pl,
                &draw_module,
                "vs_splat",
                "fs_splat",
                format,
                true,
            ),
            points: draw_pipeline(
                device,
                &draw_pl,
                &draw_module,
                "vs_points",
                "fs_points",
                format,
                false,
            ),
            solid: draw_pipeline(
                device,
                &draw_pl,
                &draw_module,
                "vs_solid",
                "fs_solid",
                format,
                false,
            ),
        };
        let display_pipelines = make_set(COLOR_FORMAT);
        let linear_pipelines = make_set(COLOR_FORMAT_SRGB);

        let resolve_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("gs resolve pipeline layout"),
                bind_group_layouts: &[Some(&resolve_layout)],
                immediate_size: 0,
            });

        let params_buf = |label| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: std::mem::size_of::<ResolveParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        Self {
            device: device.clone(),
            queue: queue.clone(),
            globals_buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gs globals"),
                size: std::mem::size_of::<Globals>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            preprocess_layout,
            draw_layout,
            resolve_layout,
            preprocess_pipeline,
            display_pipelines,
            linear_pipelines,
            resolve_module,
            resolve_pipeline_layout,
            resolve_pipelines: HashMap::new(),
            screen_params: params_buf("gs resolve params (screen)"),
            capture_params: params_buf("gs resolve params (capture)"),
            scene: None,
            targets: None,
            order_len: 0,
        }
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn scene_info(&self) -> Option<SceneInfo> {
        self.scene.as_ref().map(|s| s.info)
    }

    /// Splats in the current back-to-front order (0 until the first sort is uploaded).
    pub fn sorted_len(&self) -> u32 {
        self.order_len
    }

    /// Uploads all clouds as one scene (object index = position in `clouds`).
    /// Replaces any previous scene and forgets the sort order.
    pub fn upload_scene(&mut self, clouds: &[&SplatCloud]) -> Result<SceneInfo, UploadError> {
        self.scene = None;
        self.order_len = 0;
        let n: usize = clouds.iter().map(|c| c.len()).sum();
        if n == 0 {
            return Ok(SceneInfo::default());
        }
        if clouds.len() > u16::MAX as usize {
            return Err(UploadError::TooLarge(format!(
                "{} objects (max 65535)",
                clouds.len()
            )));
        }
        if n > u32::MAX as usize / 64 {
            return Err(UploadError::TooLarge(format!("{n} splats")));
        }

        let limits = self.device.limits();
        let max_binding = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let splat_bytes = (n * SPLAT_WORDS * 4) as u64;
        let projected_bytes = (n * 32) as u64;
        if splat_bytes.max(projected_bytes) > max_binding {
            return Err(UploadError::TooLarge(format!(
                "{n} splats need a {} MB buffer, the GPU allows {} MB",
                splat_bytes.max(projected_bytes) >> 20,
                max_binding >> 20
            )));
        }

        // Memory-aware SH ladder: drop SH degree until the SH buffer fits.
        let sh_degree_in_files = clouds.iter().map(|c| c.sh_degree).max().unwrap_or(0);
        let mut sh_degree = sh_degree_in_files;
        while sh_degree > 0 && (n * pack::sh_words(sh_degree) * 4) as u64 > max_binding {
            sh_degree -= 1;
        }
        if sh_degree < sh_degree_in_files {
            log::warn!(
                "SH degree reduced from {sh_degree_in_files} to {sh_degree} to fit GPU buffer limits"
            );
        }

        let packed = pack::pack(clouds, sh_degree);
        let device = &self.device;
        let storage = wgpu::BufferUsages::STORAGE;
        let splats_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gs splats"),
            contents: bytemuck::cast_slice(&packed.splats),
            usage: storage,
        });
        let sh_contents: &[u32] = if packed.sh.is_empty() {
            &[0; 4]
        } else {
            &packed.sh
        };
        let sh_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gs sh"),
            contents: bytemuck::cast_slice(sh_contents),
            usage: storage,
        });
        let objects_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gs objects"),
            size: (clouds.len().max(1) * std::mem::size_of::<ObjectGpu>()) as u64,
            usage: storage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let projected_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gs projected"),
            size: projected_bytes,
            usage: storage,
            mapped_at_creation: false,
        });
        let order_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gs order"),
            size: (n * 4) as u64,
            usage: storage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let preprocess_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gs preprocess bind group"),
            layout: &self.preprocess_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.globals_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: splats_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: sh_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: objects_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: projected_buf.as_entire_binding(),
                },
            ],
        });
        let draw_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gs draw bind group"),
            layout: &self.draw_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.globals_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: projected_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: order_buf.as_entire_binding(),
                },
            ],
        });

        let info = SceneInfo {
            splats: n as u32,
            objects: clouds.len() as u32,
            sh_degree,
            sh_degree_in_files,
            gpu_bytes: splats_buf.size()
                + sh_buf.size()
                + objects_buf.size()
                + projected_buf.size()
                + order_buf.size(),
        };
        self.scene = Some(GpuScene {
            info,
            sh_stride: pack::sh_words(sh_degree) as u32,
            objects_buf,
            order_buf,
            preprocess_bg,
            draw_bg,
        });
        Ok(info)
    }

    /// Removes the scene from the GPU.
    pub fn clear_scene(&mut self) {
        self.scene = None;
        self.order_len = 0;
    }

    /// Sets the back-to-front draw order (global splat indices, farthest first).
    pub fn upload_order(&mut self, order: &[u32]) {
        let Some(scene) = &self.scene else {
            return;
        };
        if order.len() > scene.info.splats as usize {
            log::warn!("ignoring a sort result that does not match the scene");
            return;
        }
        if !order.is_empty() {
            self.queue
                .write_buffer(&scene.order_buf, 0, bytemuck::cast_slice(order));
        }
        self.order_len = order.len() as u32;
    }

    fn ensure_targets(&mut self, size: [u32; 2]) {
        let size = [size[0].max(1), size[1].max(1)];
        if self.targets.as_ref().is_some_and(|t| t.size == size) {
            return;
        }
        let device = &self.device;
        let extent = wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        };
        let color = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gs offscreen colour"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: COLOR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[COLOR_FORMAT_SRGB],
        });
        let view_plain = color.create_view(&wgpu::TextureViewDescriptor::default());
        let view_srgb = color.create_view(&wgpu::TextureViewDescriptor {
            format: Some(COLOR_FORMAT_SRGB),
            ..Default::default()
        });
        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gs offscreen depth"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let resolve_bg = |params: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gs resolve bind group"),
                layout: &self.resolve_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view_plain),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: params.as_entire_binding(),
                    },
                ],
            })
        };
        let screen_bg = resolve_bg(&self.screen_params);
        let capture_bg = resolve_bg(&self.capture_params);
        self.targets = Some(Targets {
            size,
            depth_view: depth.create_view(&wgpu::TextureViewDescriptor::default()),
            view_plain,
            view_srgb,
            screen_bg,
            capture_bg,
        });
    }

    /// Renders one frame into the offscreen image. Call [`Self::screen_resolve`]
    /// or [`Self::capture_rgba8`] afterwards to show or read it.
    pub fn render(
        &mut self,
        frame: &FrameInput,
        settings: &RenderSettings,
        objects: &[ObjectInput],
    ) -> FrameStats {
        self.ensure_targets(frame.size);
        let targets = self.targets.as_ref().expect("targets were just created");
        let [w, h] = targets.size;
        let linear = !settings.web_exact_tones;
        let bg = settings.background;
        let clear = if linear {
            wgpu::Color {
                r: srgb_to_linear(bg[0]) as f64,
                g: srgb_to_linear(bg[1]) as f64,
                b: srgb_to_linear(bg[2]) as f64,
                a: 1.0,
            }
        } else {
            wgpu::Color {
                r: bg[0] as f64,
                g: bg[1] as f64,
                b: bg[2] as f64,
                a: 1.0,
            }
        };
        let color_view = if linear {
            &targets.view_srgb
        } else {
            &targets.view_plain
        };
        let pipelines = if linear {
            &self.linear_pipelines
        } else {
            &self.display_pipelines
        };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gs frame"),
            });
        let mut stats = FrameStats {
            mode: settings.mode,
            instances: 0,
        };

        if let Some(scene) = &self.scene {
            let n = scene.info.splats;
            let p00 = frame.proj.x_axis.x;
            let p11 = frame.proj.y_axis.y;
            let mut flags = 0u32;
            match settings.gaussian {
                GaussianMode::Soft => {}
                GaussianMode::Defined => flags |= FLAG_MIN_PIXEL_DISCARD,
                GaussianMode::PlayCanvasExact => {
                    flags |= FLAG_MIN_PIXEL_DISCARD | FLAG_NORMALIZED_KERNEL | FLAG_ALPHA_CLIP
                }
            }
            if settings.antialias_compensation {
                flags |= FLAG_AA_COMPENSATION;
            }
            if linear {
                flags |= FLAG_LINEAR_OUTPUT;
            }
            let sh_degree = if settings.use_sh {
                settings.max_sh_degree.min(scene.info.sh_degree)
            } else {
                0
            };
            if sh_degree > 0 {
                flags |= FLAG_USE_SH;
            }
            let globals = Globals {
                view: frame.view.to_cols_array_2d(),
                proj: frame.proj.to_cols_array_2d(),
                viewport: [w as f32, h as f32, 1.0 / w as f32, 1.0 / h as f32],
                focal: [
                    p00 * w as f32 * 0.5,
                    p11 * h as f32 * 0.5,
                    1.3 / p00,
                    1.3 / p11,
                ],
                shape: [
                    settings.splat_scale,
                    settings.max_stretch,
                    settings.sharpness.max(1e-3),
                    settings.max_splat_size,
                ],
                style: [
                    settings.opacity_cutoff,
                    settings.density,
                    settings.point_size,
                    settings.point_min_opacity,
                ],
                misc: [settings.solid_scale, frame.near, 0.0, 0.0],
                counts: [n, sh_degree as u32, scene.sh_stride, flags],
            };
            self.queue
                .write_buffer(&self.globals_buf, 0, bytemuck::bytes_of(&globals));

            let mut gpu_objects: Vec<ObjectGpu> = (0..scene.info.objects as usize)
                .map(|k| {
                    let o = objects.get(k).copied().unwrap_or(ObjectInput {
                        model: Mat4::IDENTITY,
                        visible: false,
                    });
                    let local = o.model.inverse().transform_point3(frame.camera_position);
                    ObjectGpu {
                        model: o.model.to_cols_array_2d(),
                        camera_local: [
                            local.x,
                            local.y,
                            local.z,
                            if o.visible { 1.0 } else { 0.0 },
                        ],
                    }
                })
                .collect();
            if gpu_objects.is_empty() {
                gpu_objects.push(ObjectGpu::zeroed());
            }
            self.queue
                .write_buffer(&scene.objects_buf, 0, bytemuck::cast_slice(&gpu_objects));

            // Preprocess. 2D dispatch so scenes above 16.7M splats still fit
            // the 65,535 workgroups-per-dimension limit.
            let groups = n.div_ceil(WORKGROUP);
            let gx = groups.min(65_535);
            let gy = groups.div_ceil(gx);
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gs preprocess"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.preprocess_pipeline);
                pass.set_bind_group(0, &scene.preprocess_bg, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
            }

            let uses_depth = settings.mode != DisplayMode::Splats;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gs draw"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: uses_depth.then_some(
                    wgpu::RenderPassDepthStencilAttachment {
                        view: &targets.depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.0), // reverse-Z: 0 is infinitely far
                            store: wgpu::StoreOp::Discard,
                        }),
                        stencil_ops: None,
                    },
                ),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &scene.draw_bg, &[]);
            let (pipeline, instances) = match settings.mode {
                DisplayMode::Splats => (&pipelines.splat, self.order_len),
                DisplayMode::Points => (&pipelines.points, n),
                DisplayMode::Solid => (&pipelines.solid, n),
            };
            if instances > 0 {
                pass.set_pipeline(pipeline);
                pass.draw(0..4, 0..instances);
            }
            stats.instances = instances;
        } else {
            // No scene: just clear.
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gs clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        self.queue.submit([encoder.finish()]);
        stats
    }

    fn resolve_pipeline(&mut self, format: wgpu::TextureFormat) -> wgpu::RenderPipeline {
        if let Some(p) = self.resolve_pipelines.get(&format) {
            return p.clone();
        }
        let p = self
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("gs resolve"),
                layout: Some(&self.resolve_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &self.resolve_module,
                    entry_point: Some("vs_fullscreen"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &self.resolve_module,
                    entry_point: Some("fs_resolve"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            });
        self.resolve_pipelines.insert(format, p.clone());
        p
    }

    /// Pipeline and bind group that copy the last frame into a render pass
    /// targeting `format` (draw 3 vertices). Used by the viewer's paint callback.
    pub fn screen_resolve(
        &mut self,
        format: wgpu::TextureFormat,
        settings: &RenderSettings,
    ) -> Option<(wgpu::RenderPipeline, wgpu::BindGroup)> {
        self.targets.as_ref()?;
        let pipeline = self.resolve_pipeline(format);
        let params = ResolveParams {
            exposure: 2f32.powf(settings.exposure),
            dst_srgb: format.is_srgb() as u32,
            _pad: [0; 2],
        };
        self.queue
            .write_buffer(&self.screen_params, 0, bytemuck::bytes_of(&params));
        let bg = self.targets.as_ref()?.screen_bg.clone();
        Some((pipeline, bg))
    }

    /// Reads the last frame back as tightly packed RGBA8 (sRGB) pixels.
    /// Blocks until the GPU is done, so it is native-only.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn capture_rgba8(&mut self, settings: &RenderSettings) -> Option<(u32, u32, Vec<u8>)> {
        let [w, h] = self.targets.as_ref()?.size;
        let pipeline = self.resolve_pipeline(COLOR_FORMAT);
        let params = ResolveParams {
            exposure: 2f32.powf(settings.exposure),
            dst_srgb: 0,
            _pad: [0; 2],
        };
        self.queue
            .write_buffer(&self.capture_params, 0, bytemuck::bytes_of(&params));
        let targets = self.targets.as_ref()?;
        let device = &self.device;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gs capture"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: COLOR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let padded_row = (w * 4).div_ceil(256) * 256;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gs capture readback"),
            size: (padded_row * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gs capture"),
        });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gs capture resolve"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &targets.capture_bg, &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([encoder.finish()]);

        let slice = buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv().ok()?.ok()?;
        let data = slice.get_mapped_range().ok()?;
        let mut out = Vec::with_capacity((w * h * 4) as usize);
        for row in data.chunks_exact(padded_row as usize).take(h as usize) {
            out.extend_from_slice(&row[..(w * 4) as usize]);
        }
        drop(data);
        buffer.unmap();
        Some((w, h, out))
    }
}

fn draw_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    vs: &str,
    fs: &str,
    format: wgpu::TextureFormat,
    blended: bool,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(vs),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some(vs),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleStrip,
            ..Default::default()
        },
        // Blended splats are sorted instead of depth tested; the opaque point
        // modes use a reverse-Z depth buffer.
        depth_stencil: (!blended).then(|| wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Greater),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fs),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: blended.then_some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}
