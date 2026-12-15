use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use glam::{DMat4, DVec3, Mat4, Vec3};
use gs_core::SplatAsset;
use gs_core::lod::DrawEntry;
use gs_core::record::{self, SplatRecord};
use gs_core::stream::{BLOCK, PoolLayout, PoolWrite};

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
const FLAG_LOD_COLORS: u32 = 64;

/// Bytes per entry of the projected buffer (`Projected` in common.wgsl).
const PROJECTED_BYTES: u64 = 32;
/// Largest piece written to the GPU at once while uploading assets.
const UPLOAD_CHUNK: usize = 32 << 20;
/// Splat records are split over this many storage buffers (see preprocess.wgsl).
/// With a stream pool, the last page holds the pool and the others the scene.
const SPLAT_PAGES: usize = 4;
const RECORD_BYTES: usize = std::mem::size_of::<SplatRecord>();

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
    pages: [u32; 4],
    /// The view with the instance anchor added back (see `InstanceGpu`).
    view_anchor: [[f32; 4]; 4],
    /// Camera position relative to the anchor.
    camera_anchor: [f32; 4],
}

/// One instance on the GPU. It does not change with the camera: transforms
/// are relative to an anchor (the middle of all instances, in f64) and the
/// view is applied per splat, so copies far from the origin stay sharp and
/// moving the camera uploads nothing per instance.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InstanceGpu {
    /// Asset-to-world transform, relative to the anchor.
    model: [[f32; 4]; 4],
    /// Its inverse (world relative to the anchor to asset), for the camera
    /// position in asset space (view-dependent colour).
    model_inv: [[f32; 4]; 4],
    /// x = first record of the asset, y = first SH row, z = 1 if valid.
    bases: [u32; 4],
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

/// One placed copy of an uploaded asset, for a frame. The draw list refers to
/// instances by their position in the slice passed to [`Renderer::render`].
#[derive(Clone, Copy, Debug)]
pub struct InstanceInput {
    /// Index into the assets passed to [`Renderer::upload_assets`].
    pub asset: u32,
    /// Asset-to-world transform.
    pub model: Mat4,
}

/// What a frame drew.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameStats {
    pub mode: DisplayMode,
    /// Quads submitted to the draw call (entries of the draw list).
    pub instances: u32,
}

/// Facts about the uploaded scene.
#[derive(Clone, Copy, Debug, Default)]
pub struct SceneInfo {
    /// Splat records on the GPU (all assets, all resident levels).
    pub splats: u32,
    pub assets: u32,
    /// SH degree kept on the GPU (may be lower than in the files if memory is short).
    pub sh_degree: u8,
    /// Highest SH degree found in the files.
    pub sh_degree_in_files: u8,
    /// Bytes of asset data (records, SH tables and the stream pool).
    pub gpu_bytes: u64,
    /// Records the stream pool holds (0 = no pool).
    pub pool_records: u32,
}

/// GPU room asked for streamed levels (see `gs_core::stream`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamPoolRequest {
    /// Records to hold; rounded down to whole blocks and capped by the GPU.
    pub records: u32,
    /// SH palettes (one per resident chunk) and rows per palette.
    pub palette_slots: u32,
    pub rows_per_palette: u32,
}

/// Where the stream pool is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamPoolGpu {
    pub layout: PoolLayout,
    /// Record index (over all records) of pool block 0.
    pub record_start: u32,
    /// SH row (over all rows) of palette slot 0.
    pub sh_start: u32,
}

#[derive(Debug, thiserror::Error)]
pub enum UploadError {
    #[error("the scene is too large for this GPU: {0}")]
    TooLarge(String),
}

struct GpuScene {
    info: SceneInfo,
    sh_stride: u32,
    /// Record pages (unused ones hold a tiny placeholder).
    pages: [wgpu::Buffer; SPLAT_PAGES],
    records_per_page: u32,
    sh_buf: wgpu::Buffer,
    /// Per asset: first record and first SH row.
    bases: Vec<[u32; 2]>,
    pool: Option<StreamPoolGpu>,
}

/// Buffers sized by the draw list and the instance count (grown on demand).
struct DrawBuffers {
    entry_capacity: u32,
    instance_capacity: u32,
    entries_buf: wgpu::Buffer,
    projected_buf: wgpu::Buffer,
    instances_buf: wgpu::Buffer,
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
    draw: Option<DrawBuffers>,
    targets: Option<Targets>,
    draw_len: u32,
    page_limit: Option<usize>,
    /// Instances set with `set_instances`, uploaded when `instances_dirty`.
    instances: Vec<InstanceInput>,
    instances_dirty: bool,
    /// Middle of the instances (f64); GPU transforms are relative to it.
    anchor: DVec3,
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
                storage_entry(4, true, cs),
                storage_entry(5, false, cs),
                storage_entry(6, true, cs),
                storage_entry(7, true, cs),
                storage_entry(8, true, cs),
            ],
        });
        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gs draw layout"),
            entries: &[
                uniform_entry(0, vf),
                storage_entry(1, true, wgpu::ShaderStages::VERTEX),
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
            draw: None,
            targets: None,
            draw_len: 0,
            page_limit: None,
            instances: Vec::new(),
            instances_dirty: true,
            anchor: DVec3::ZERO,
        }
    }

    /// Testing aid: cap the records per storage page (as on a device with
    /// small buffer bindings). Takes effect at the next upload.
    #[doc(hidden)]
    pub fn set_page_limit(&mut self, records: Option<usize>) {
        self.page_limit = records;
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn scene_info(&self) -> Option<SceneInfo> {
        self.scene.as_ref().map(|s| s.info)
    }

    /// Entries in the current draw list (0 until one is uploaded).
    pub fn draw_len(&self) -> u32 {
        self.draw_len
    }

    fn max_binding(&self) -> u64 {
        let limits = self.device.limits();
        limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size)
    }

    /// The longest draw list this GPU can take (limited by the projected buffer).
    pub fn max_draw_entries(&self) -> u32 {
        (self.max_binding() / PROJECTED_BYTES).min(u32::MAX as u64) as u32
    }

    /// The most instances a draw list can refer to on this GPU (the draw
    /// entry's instance bits, or the instance buffer's binding limit).
    pub fn max_instances(&self) -> u32 {
        let fit = self.max_binding() / std::mem::size_of::<InstanceGpu>() as u64;
        fit.min(gs_core::lod::MAX_INSTANCES as u64) as u32
    }

    /// Uploads the assets that instances will refer to (by position in
    /// `assets`). Replaces the previous scene and forgets the draw list.
    pub fn upload_assets(&mut self, assets: &[&SplatAsset]) -> Result<SceneInfo, UploadError> {
        self.upload_scene(assets, None)
    }

    /// Like [`upload_assets`](Self::upload_assets), also making room for
    /// streamed levels (see [`stream_pool`](Self::stream_pool)). The pool is
    /// left out if the scene needs all four record pages or the GPU has no
    /// room for one block.
    pub fn upload_scene(
        &mut self,
        assets: &[&SplatAsset],
        pool: Option<StreamPoolRequest>,
    ) -> Result<SceneInfo, UploadError> {
        self.scene = None;
        self.draw = None;
        self.draw_len = 0;
        self.instances_dirty = true;
        let n: usize = assets.iter().map(|a| a.len()).sum();
        if n == 0 {
            return Ok(SceneInfo::default());
        }
        let max_binding = self.max_binding();
        // Record indices stay below 2^31 even in the last page.
        let records_per_page = (max_binding / RECORD_BYTES as u64)
            .min((u32::MAX / 8) as u64)
            .min(self.page_limit.unwrap_or(usize::MAX) as u64)
            .max(1) as usize;
        if n > records_per_page * SPLAT_PAGES {
            return Err(UploadError::TooLarge(format!(
                "{n} splats need {} MB, this GPU can hold {} MB of splats; load less detail",
                (n * RECORD_BYTES) >> 20,
                (records_per_page * SPLAT_PAGES * RECORD_BYTES) >> 20
            )));
        }
        let pool_blocks = match pool {
            Some(p) if n <= records_per_page * (SPLAT_PAGES - 1) => {
                (p.records.min(records_per_page as u32) / BLOCK) as usize
            }
            Some(_) => {
                log::warn!("no room for streamed levels: the loaded levels need all record pages");
                0
            }
            None => 0,
        };
        let pool = pool.filter(|_| pool_blocks > 0);

        // SH table: every asset's rows at one common degree, then the pool's
        // palettes. Lower the degree until the table fits the GPU (PLY files
        // have one row per splat).
        let sh_degree_in_files = assets.iter().map(|a| a.sh_degree).max().unwrap_or(0);
        let rows_of = |a: &SplatAsset| {
            a.sh_rows
                .len()
                .checked_div(record::sh_words(a.sh_degree))
                .unwrap_or(0)
        };
        let asset_rows: usize = assets.iter().map(|a| rows_of(a)).sum();
        let pool_rows = pool.map_or(0, |p| {
            p.palette_slots as usize * p.rows_per_palette as usize
        });
        let total_rows = asset_rows + pool_rows;
        let mut sh_degree = sh_degree_in_files;
        while sh_degree > 0 && (total_rows * record::sh_words(sh_degree) * 4) as u64 > max_binding {
            sh_degree -= 1;
        }
        if sh_degree < sh_degree_in_files {
            log::warn!(
                "SH degree reduced from {sh_degree_in_files} to {sh_degree} to fit GPU buffer limits"
            );
        }
        let stride = record::sh_words(sh_degree);

        let device = &self.device;
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let pages: [wgpu::Buffer; SPLAT_PAGES] = std::array::from_fn(|k| {
            let records = if pool.is_some() && k == SPLAT_PAGES - 1 {
                pool_blocks * BLOCK as usize
            } else {
                n.saturating_sub(k * records_per_page).min(records_per_page)
            };
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gs splats"),
                size: ((records * RECORD_BYTES) as u64).max(16),
                usage: storage,
                mapped_at_creation: false,
            })
        });
        let sh_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gs sh"),
            size: ((total_rows * stride * 4) as u64).max(16),
            usage: storage,
            mapped_at_creation: false,
        });
        let mut bases = Vec::with_capacity(assets.len());
        let (mut splat_at, mut row_at) = (0usize, 0usize);
        for a in assets {
            bases.push([splat_at as u32, row_at as u32]);
            // Records in pieces, split where a page ends.
            let piece_records = UPLOAD_CHUNK / RECORD_BYTES;
            let mut done = 0;
            while done < a.len() {
                let global = splat_at + done;
                let (page, at) = (global / records_per_page, global % records_per_page);
                let count = (a.len() - done)
                    .min(records_per_page - at)
                    .min(piece_records);
                self.queue.write_buffer(
                    &pages[page],
                    (at * RECORD_BYTES) as u64,
                    bytemuck::cast_slice(&a.records[done..done + count]),
                );
                done += count;
            }
            if stride > 0 && rows_of(a) > 0 {
                let rows = record::convert_sh_rows(&a.sh_rows, a.sh_degree, sh_degree);
                let bytes: &[u8] = bytemuck::cast_slice(&rows);
                for (k, piece) in bytes.chunks(UPLOAD_CHUNK).enumerate() {
                    let offset = (row_at * stride * 4 + k * UPLOAD_CHUNK) as u64;
                    self.queue.write_buffer(&sh_buf, offset, piece);
                }
            }
            splat_at += a.len();
            row_at += rows_of(a);
        }

        let pool = pool.map(|p| StreamPoolGpu {
            layout: PoolLayout {
                blocks: pool_blocks as u32,
                palette_slots: if stride > 0 { p.palette_slots } else { 0 },
                rows_per_palette: p.rows_per_palette,
            },
            record_start: ((SPLAT_PAGES - 1) * records_per_page) as u32,
            sh_start: asset_rows as u32,
        });
        let info = SceneInfo {
            splats: n as u32,
            assets: assets.len() as u32,
            sh_degree,
            sh_degree_in_files,
            gpu_bytes: pages.iter().map(|p| p.size()).sum::<u64>() + sh_buf.size(),
            pool_records: (pool_blocks * BLOCK as usize) as u32,
        };
        self.scene = Some(GpuScene {
            info,
            sh_stride: stride as u32,
            pages,
            records_per_page: records_per_page as u32,
            sh_buf,
            bases,
            pool,
        });
        Ok(info)
    }

    /// The stream pool made by [`upload_scene`](Self::upload_scene), if any.
    pub fn stream_pool(&self) -> Option<StreamPoolGpu> {
        self.scene.as_ref().and_then(|s| s.pool)
    }

    /// First record and first SH row of an uploaded asset.
    pub fn asset_bases(&self, asset: usize) -> Option<[u32; 2]> {
        self.scene
            .as_ref()
            .and_then(|s| s.bases.get(asset).copied())
    }

    /// Writes streamed blocks and palettes into the pool.
    pub fn write_stream(&mut self, writes: &[PoolWrite]) {
        let Some(scene) = &self.scene else {
            return;
        };
        let Some(pool) = scene.pool else {
            return;
        };
        let page = &scene.pages[SPLAT_PAGES - 1];
        let stride = scene.sh_stride as usize;
        for w in writes {
            match w {
                PoolWrite::Block { block, records } => {
                    if *block >= pool.layout.blocks || records.len() > BLOCK as usize {
                        continue;
                    }
                    let offset = *block as u64 * BLOCK as u64 * RECORD_BYTES as u64;
                    self.queue
                        .write_buffer(page, offset, bytemuck::cast_slice(records));
                }
                PoolWrite::Palette { slot, rows, degree } => {
                    if stride == 0 || *slot >= pool.layout.palette_slots {
                        continue;
                    }
                    let rows = record::convert_sh_rows(rows, *degree, scene.info.sh_degree);
                    let max = pool.layout.rows_per_palette as usize * stride;
                    let rows = &rows[..rows.len().min(max)];
                    let row = pool.sh_start as usize
                        + *slot as usize * pool.layout.rows_per_palette as usize;
                    self.queue.write_buffer(
                        &scene.sh_buf,
                        (row * stride * 4) as u64,
                        bytemuck::cast_slice(rows),
                    );
                }
            }
        }
    }

    /// Removes the scene from the GPU.
    pub fn clear_scene(&mut self) {
        self.instances_dirty = true;
        self.scene = None;
        self.draw = None;
        self.draw_len = 0;
    }

    /// Makes sure the draw buffers hold `entries` entries and `instances`
    /// instances. Buffers that are too small are replaced (the draw list only
    /// when the entry buffers are), and the bind groups are rebuilt.
    fn ensure_draw_buffers(&mut self, entries: u32, instances: u32) {
        let Some(scene) = &self.scene else {
            return;
        };
        let max_entries = self.max_draw_entries().max(1);
        let (old_entries, old_instances) = self
            .draw
            .as_ref()
            .map_or((0, 0), |d| (d.entry_capacity, d.instance_capacity));
        let entries = entries.min(max_entries);
        if self.draw.is_some() && old_entries >= entries && old_instances >= instances {
            return;
        }
        // Grow with headroom so a slowly rising list does not reallocate every frame.
        let grow = |need: u32, old: u32, min: u32| {
            if need <= old && old > 0 {
                old
            } else {
                need.max(old + old / 2).max(min)
            }
        };
        let entry_capacity = grow(entries, old_entries, 1 << 16).min(max_entries);
        let instance_capacity = grow(instances, old_instances, 64).min(self.max_instances().max(1));
        let device = &self.device;
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let old = self.draw.take();
        let old_instances_buf = match &old {
            Some(d) if d.instance_capacity == instance_capacity => Some(d.instances_buf.clone()),
            _ => None,
        };
        let (entries_buf, projected_buf, kept_list) = match old {
            Some(d) if d.entry_capacity == entry_capacity => (d.entries_buf, d.projected_buf, true),
            _ => (
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("gs draw list"),
                    size: entry_capacity as u64 * 8,
                    usage: storage,
                    mapped_at_creation: false,
                }),
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("gs projected"),
                    size: entry_capacity as u64 * PROJECTED_BYTES,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                }),
                false,
            ),
        };
        let instances_buf = match old_instances_buf {
            Some(b) => b,
            None => {
                self.instances_dirty = true;
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("gs instances"),
                    size: (instance_capacity as usize * std::mem::size_of::<InstanceGpu>()) as u64,
                    usage: storage,
                    mapped_at_creation: false,
                })
            }
        };
        fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            }
        }
        let preprocess_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gs preprocess bind group"),
            layout: &self.preprocess_layout,
            entries: &[
                entry(0, &self.globals_buf),
                entry(1, &scene.pages[0]),
                entry(2, &scene.sh_buf),
                entry(3, &instances_buf),
                entry(4, &entries_buf),
                entry(5, &projected_buf),
                entry(6, &scene.pages[1]),
                entry(7, &scene.pages[2]),
                entry(8, &scene.pages[3]),
            ],
        });
        let draw_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gs draw bind group"),
            layout: &self.draw_layout,
            entries: &[entry(0, &self.globals_buf), entry(1, &projected_buf)],
        });
        if !kept_list {
            // The old list went with the old buffers.
            self.draw_len = 0;
        }
        self.draw = Some(DrawBuffers {
            entry_capacity,
            instance_capacity,
            entries_buf,
            projected_buf,
            instances_buf,
            preprocess_bg,
            draw_bg,
        });
    }

    /// Sets the draw list (see `gs_core::lod`): far-to-near for splats.
    pub fn upload_draw_list(&mut self, entries: &[DrawEntry]) {
        if self.scene.is_none() {
            return;
        }
        let instances = self.draw.as_ref().map_or(1, |d| d.instance_capacity);
        self.ensure_draw_buffers(entries.len().min(u32::MAX as usize) as u32, instances);
        let Some(d) = &self.draw else {
            return;
        };
        let n = entries.len().min(d.entry_capacity as usize);
        if n < entries.len() {
            log::warn!(
                "draw list cut from {} to {n} entries (GPU buffer limit)",
                entries.len()
            );
        }
        if n > 0 {
            self.queue
                .write_buffer(&d.entries_buf, 0, bytemuck::cast_slice(&entries[..n]));
        }
        self.draw_len = n as u32;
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

    /// Sets the instances the draw list refers to (by position). They stay
    /// on the GPU until changed, so call this only when they change.
    pub fn set_instances(&mut self, instances: &[InstanceInput]) {
        self.instances.clear();
        self.instances.extend_from_slice(instances);
        self.instances_dirty = true;
    }

    /// Uploads the instances if they (or the buffers holding them) changed.
    fn upload_instances(&mut self) {
        if self.scene.is_none() {
            return;
        }
        let entries = self.draw.as_ref().map_or(0, |d| d.entry_capacity);
        let max = self.max_instances() as usize;
        if self.instances.len() > max {
            log::warn!(
                "{} instances, but the GPU takes {max}; the rest are not drawn",
                self.instances.len()
            );
            self.instances.truncate(max);
        }
        self.ensure_draw_buffers(entries, self.instances.len().max(1) as u32);
        let (Some(scene), Some(draw)) = (&self.scene, &self.draw) else {
            return;
        };
        if !self.instances_dirty {
            return;
        }
        // Anchor: the middle of all instance origins, so the f32 transforms
        // stay small even for scenes far from the world origin.
        let (mut lo, mut hi) = (DVec3::splat(f64::MAX), DVec3::splat(f64::MIN));
        for inst in &self.instances {
            let t = inst.model.w_axis.truncate().as_dvec3();
            lo = lo.min(t);
            hi = hi.max(t);
        }
        self.anchor = if self.instances.is_empty() {
            DVec3::ZERO
        } else {
            (lo + hi) * 0.5
        };
        let to_anchor = DMat4::from_translation(-self.anchor);
        let mut gpu: Vec<InstanceGpu> = self
            .instances
            .iter()
            .map(|inst| {
                let model = to_anchor * inst.model.as_dmat4();
                InstanceGpu {
                    model: model.as_mat4().to_cols_array_2d(),
                    model_inv: model.inverse().as_mat4().to_cols_array_2d(),
                    bases: match scene.bases.get(inst.asset as usize) {
                        Some(&[splats, rows]) => [splats, rows, 1, 0],
                        None => [0, 0, 0, 0],
                    },
                }
            })
            .collect();
        if gpu.is_empty() {
            gpu.push(InstanceGpu::zeroed());
        }
        self.queue
            .write_buffer(&draw.instances_buf, 0, bytemuck::cast_slice(&gpu));
        self.instances_dirty = false;
    }

    /// Sets `instances` and renders (for one-off frames; an interactive app
    /// calls [`Self::set_instances`] when they change and [`Self::render_frame`]).
    pub fn render(
        &mut self,
        frame: &FrameInput,
        settings: &RenderSettings,
        instances: &[InstanceInput],
    ) -> FrameStats {
        self.set_instances(instances);
        self.render_frame(frame, settings)
    }

    /// Renders one frame of the instances set last into the offscreen image.
    /// Call [`Self::screen_resolve`] or [`Self::capture_rgba8`] afterwards to
    /// show or read it.
    pub fn render_frame(&mut self, frame: &FrameInput, settings: &RenderSettings) -> FrameStats {
        self.ensure_targets(frame.size);
        self.upload_instances();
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

        if let (Some(scene), Some(draw)) = (&self.scene, &self.draw) {
            let n = self.draw_len;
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
            if settings.lod_colors {
                flags |= FLAG_LOD_COLORS;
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
                    1.0,
                    settings.point_size,
                    settings.point_min_opacity,
                ],
                misc: [settings.solid_scale, frame.near, 0.0, 0.0],
                counts: [n, sh_degree as u32, scene.sh_stride, flags],
                pages: [scene.records_per_page, SPLAT_PAGES as u32, 0, 0],
                // In f64, so the anchor offset cancels exactly.
                view_anchor: (frame.view.as_dmat4() * DMat4::from_translation(self.anchor))
                    .as_mat4()
                    .to_cols_array_2d(),
                camera_anchor: {
                    let c = frame.camera_position.as_dvec3() - self.anchor;
                    [c.x as f32, c.y as f32, c.z as f32, 0.0]
                },
            };
            self.queue
                .write_buffer(&self.globals_buf, 0, bytemuck::bytes_of(&globals));

            // Preprocess. 2D dispatch so lists above 16.7M entries still fit
            // the 65,535 workgroups-per-dimension limit.
            let groups = n.div_ceil(WORKGROUP).max(1);
            let gx = groups.min(65_535);
            let gy = groups.div_ceil(gx);
            if n > 0 {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gs preprocess"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.preprocess_pipeline);
                pass.set_bind_group(0, &draw.preprocess_bg, &[]);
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
            pass.set_bind_group(0, &draw.draw_bg, &[]);
            let pipeline = match settings.mode {
                DisplayMode::Splats => &pipelines.splat,
                DisplayMode::Points => &pipelines.points,
                DisplayMode::Solid => &pipelines.solid,
            };
            if n > 0 {
                pass.set_pipeline(pipeline);
                pass.draw(0..4, 0..n);
            }
            stats.instances = n;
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
