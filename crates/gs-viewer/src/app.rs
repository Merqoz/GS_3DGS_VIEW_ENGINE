//! The viewer application: scene management (objects and their copies), UI,
//! input, level of detail and sorting, and the "point cloud while moving"
//! switch.

use std::collections::VecDeque;
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{self, Receiver};

use web_time::{Duration, Instant};

use eframe::{egui, egui_wgpu, wgpu};
use glam::Vec3;
use gs_core::forest::{self, Grid, Placement, Rng};
use gs_core::lod::{Instance, LodParams, LodStats};
use gs_core::sort::{SortJob, SortWorker, spawn_sort_worker};
use gs_core::stream::{AssetPoolBases, Streamer};
use gs_core::{Aabb, CloudKind, SceneObject, SogOptions, SplatAsset, UpAxis};
use gs_render::{
    DisplayMode, FrameInput, GaussianMode, InstanceInput, RenderSettings, Renderer, SceneInfo,
    StreamPoolRequest,
};

use crate::StartItem;
use crate::camera::{OrbitCamera, Pose};

/// Paints the renderer's offscreen image inside egui's render pass.
struct ResolveCallback {
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
}

impl egui_wgpu::CallbackTrait for ResolveCallback {
    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        _resources: &egui_wgpu::CallbackResources,
    ) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

type LoadFn = Box<dyn FnOnce(&dyn Fn(f32)) -> Result<SplatAsset, String> + Send>;

/// A file being loaded (or a scene being generated).
struct LoadJob {
    name: String,
    up_axis: UpAxis,
    progress: Arc<AtomicU32>,
    state: LoadState,
    /// Makes the ground plane (see `ViewerApp::set_ground`).
    ground: bool,
    /// Copies to place once the object is in.
    scatter: Option<ScatterPlan>,
}

enum LoadState {
    /// Running on a background thread.
    #[cfg(not(target_arch = "wasm32"))]
    Running(Receiver<Result<SplatAsset, String>>),
    /// The browser has no threads here: the job runs on the main thread, once
    /// a frame showing its progress bar is on screen.
    #[cfg(target_arch = "wasm32")]
    Queued {
        job: Option<LoadFn>,
        frames_waited: u32,
    },
}

impl LoadJob {
    /// The result, once the job has finished.
    fn poll(&mut self) -> Option<Result<SplatAsset, String>> {
        match &mut self.state {
            #[cfg(not(target_arch = "wasm32"))]
            LoadState::Running(rx) => match rx.try_recv() {
                Ok(result) => Some(result),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => {
                    Some(Err(format!("{}: loading failed unexpectedly", self.name)))
                }
            },
            #[cfg(target_arch = "wasm32")]
            LoadState::Queued { job, frames_waited } => {
                *frames_waited += 1;
                if *frames_waited < 2 {
                    return None;
                }
                let job = job.take()?;
                let progress = self.progress.clone();
                Some(job(&move |v: f32| {
                    progress.store((v.clamp(0.0, 1.0) * 1000.0) as u32, Ordering::Relaxed)
                }))
            }
        }
    }
}

/// Everything a draw list depends on. When this changes, a new list is needed.
#[derive(Clone, PartialEq)]
struct ListKey {
    scene_gen: u64,
    size: [u32; 2],
    view: [f32; 16],
    /// The instances (copies of visible objects): `ViewerApp::instances_gen`.
    instances_gen: u64,
    params: LodParams,
    /// Streamed runs on the GPU (`Streamer::generation`).
    stream_gen: u64,
}

impl ListKey {
    /// Equal apart from the streamed runs: the list shows this view, maybe
    /// with less detail than is now resident.
    fn same_view(&self, other: &ListKey) -> bool {
        self.scene_gen == other.scene_gen
            && self.size == other.size
            && self.view == other.view
            && self.instances_gen == other.instances_gen
            && self.params == other.params
    }
}

/// What an object's instances depend on. Compared every frame (cheap); the
/// instance list is rebuilt only when it changes.
#[derive(Clone, PartialEq)]
struct ObjectSig {
    id: u64,
    asset: u32,
    visible: bool,
    transform: gs_core::Transform,
    copies: gs_core::Copies,
    crop: Option<Aabb>,
    fine_distance: f32,
    /// `placements_rev` and the number of placements.
    placements: (u64, usize),
    ground_anchor: Vec3,
}

/// A sort running on the worker.
struct InFlight {
    id: u64,
    key: ListKey,
    /// The stream pool's eviction epoch its views were taken at.
    epoch: u64,
    /// The instances it sorts: uploaded together with its list, so the list
    /// on screen always matches the instances on the GPU.
    instances: Arc<Vec<Instance>>,
}

/// The object brush: paints copies of the selected object onto the ground,
/// like the foliage and prefab brushes of map editors. Works for any
/// object (trees, rocks, houses); each object keeps its own settings
/// (`SceneObject::brush`).
struct BrushTool {
    /// The left button paints instead of orbiting (B).
    active: bool,
    rng: Rng,
    /// Neighbour lookup for spacing: the object id, `placements_rev` and
    /// spacing it was built for.
    grid: Option<(u64, u64, f32, Grid)>,
    /// Where the pointer meets the ground, while it is over the view.
    hover: Option<Vec3>,
    /// The stroke erases (Shift held when it started, or `erase_mode`).
    erasing: bool,
    /// Strokes erase (the on-screen Erase button, for touch screens).
    erase_mode: bool,
    /// The stroke under way: object id and its `placements_rev` at the start.
    stroke: Option<(u64, u64)>,
    /// Where the stroke's last dab went.
    last_dab: Option<Vec3>,
    /// Bumped for each scatter (a new pattern each time).
    seed: u64,
    /// Copies the scatter button places.
    scatter_count: u32,
    /// Scatter as woods with clearings and meadows instead of evenly.
    clearings: bool,
    /// Placements before each stroke, scatter or clear, newest last (Ctrl+Z).
    undo: Vec<(u64, Vec<Placement>)>,
    /// Half the side of the ground plane to add.
    ground_half: f32,
    /// The ground plane object, once added.
    ground: Option<u64>,
}

impl Default for BrushTool {
    fn default() -> Self {
        Self {
            active: false,
            rng: Rng::new(0x5eed),
            grid: None,
            hover: None,
            erasing: false,
            erase_mode: false,
            stroke: None,
            last_dab: None,
            seed: 0,
            scatter_count: 100_000,
            clearings: false,
            undo: Vec::new(),
            ground_half: 1000.0,
            ground: None,
        }
    }
}

/// Undo steps kept (each holds one object's placements).
const UNDO_STEPS: usize = 16;

/// The Forest demo: copies of one tree (`assets/demo`, served as `demo/` on
/// the web site) in woods with clearings on a generated ground.
const FOREST_TREE: &str = "sawara-cypress.sog";
const FOREST_COPIES: u32 = 100_000;
const FOREST_GROUND_HALF: f32 = 1000.0;
/// Seen from a meadow, across to the edge of the woods: eye and look-at point.
const FOREST_EYE: Vec3 = Vec3::new(0.0, 7.0, -240.0);
const FOREST_LOOK: Vec3 = Vec3::new(85.0, 9.0, -240.0);
/// A hazy sky instead of the night-dark default background.
const FOREST_SKY: [f32; 3] = [0.68, 0.76, 0.84];
const FOREST_CREDIT: (&str, &str) = (
    "Sawara Cypress by Casey Tree Specialists, CC BY 4.0",
    "https://superspl.at/scene/ff38c748",
);

/// Copies placed once an object has loaded.
#[derive(Clone, Copy, Debug, PartialEq)]
enum ScatterPlan {
    /// Spread evenly over the ground (`--scatter N`).
    Even(u32),
    /// The Forest demo: woods with clearings, then the demo's view.
    Forest,
}

/// Everything a rendered frame depends on: when it is unchanged, the last
/// image is shown again instead of drawing every splat once more.
#[derive(Clone, PartialEq)]
struct RenderKey {
    view: [f32; 16],
    proj: [f32; 16],
    size: [u32; 2],
    settings: RenderSettings,
    /// `ViewerApp::gpu_gen` (draw list with its instances, streamed blocks, scene).
    gpu_gen: u64,
}

/// Shows a cheap mode while the camera moves, splats when it settles.
struct MotionSwitch {
    enabled: bool,
    mode: DisplayMode,
    settle: Duration,
}

pub struct ViewerApp {
    renderer: Renderer,
    target_format: wgpu::TextureFormat,
    adapter: String,

    objects: Vec<SceneObject>,
    next_id: u64,
    selected: Option<u64>,
    /// Bumped whenever objects are added or removed (requires a GPU re-upload).
    scene_gen: u64,
    uploaded_gen: u64,
    scene_info: Option<SceneInfo>,

    /// The uploaded assets (shared with the sort worker) and each object's index in them.
    draw_assets: Arc<Vec<Arc<SplatAsset>>>,
    asset_of_object: Vec<u32>,
    sorter: SortWorker,
    next_job: u64,
    in_flight: Option<InFlight>,
    /// Every copy of every visible object, in a stable order; rebuilt when
    /// `instance_sig` changes.
    instances: Arc<Vec<Instance>>,
    instance_sig: Vec<ObjectSig>,
    /// Bumped whenever `instances` is rebuilt.
    instances_gen: u64,
    /// `instances_gen` of the instances on the GPU (those of the list there).
    gpu_instances_gen: Option<u64>,
    /// There are more copies than the GPU can take; the rest are not drawn.
    instances_cut: bool,
    brush: BrushTool,
    /// The key the uploaded draw list was built for.
    sorted: Option<ListKey>,
    sort_time: Duration,
    list_stats: LodStats,
    last_key: Option<ListKey>,
    /// Most splats drawn per frame, all objects and copies together.
    budget: u32,
    /// Wanted splats per pixel of projected area (the budget may lower it).
    detail: f32,
    /// Close-up priority (see `LodParams::near_priority`).
    near_priority: f32,
    /// While the camera moves, draw a share of the budget to hold `motion_fps`.
    light_motion: bool,
    motion_fps: f32,
    /// The share of the budget used while moving (adjusted from frame times).
    motion_share: f32,
    motion_share_updated: Instant,
    /// The camera moved within the settle time (set each frame).
    moving_now: bool,
    /// How much of a streamed SOG scene to load.
    sog: SogOptions,
    /// Streams the levels of SOG scenes that were not loaded, near the camera.
    streamer: Option<Streamer>,
    /// Records the GPU keeps for streamed levels (0 = no streaming).
    stream_pool_records: u32,
    ctx: egui::Context,
    /// Copies given to newly loaded objects (`--copies` / `?copies=`).
    new_object_copies: u32,
    /// Camera to use once the first object is in (`--view` / `?view=`).
    pending_view: Option<[f32; 6]>,
    /// A start-up view was asked for (then scattering does not reframe).
    view_requested: bool,
    /// Copies to place once their object (or, for `None`, the first object
    /// that is not the ground) and the ground are in.
    pending_scatter: Option<(Option<u64>, ScatterPlan)>,
    /// Credits shown with objects: object id, text, link.
    credits: Vec<(u64, &'static str, &'static str)>,
    /// A file being downloaded (the browser's Forest demo).
    downloading: Option<String>,
    /// The side panel is shown (hidden at first on phone-sized screens).
    show_panel: bool,
    /// The panel's first state was chosen from the screen size.
    layout_done: bool,
    /// A phone-sized screen (narrower than 640 points): the panel covers the
    /// view while open, so it closes again when something is loaded.
    compact: bool,
    /// A touch screen is in use: on-screen buttons, bigger touch targets.
    touch: bool,
    /// A phone: a small touch screen (lower budget and resolution).
    phone: bool,
    /// Drawing resolution as a share of the screen's (0 = automatic).
    render_scale: f32,
    /// Size of the image drawn last (physical pixels).
    render_size: [u32; 2],
    /// Fly direction held on the on-screen pad (touch), used next frame.
    pad_fly: Vec3,

    camera: OrbitCamera,
    fly_speed: f32,
    settings: RenderSettings,
    despike_on: bool,
    despike_value: f32,
    motion: MotionSwitch,
    last_motion: Instant,
    shown_mode: DisplayMode,
    drawn: u32,
    /// Bumped whenever what is on the GPU changes (list, streamed data, scene).
    gpu_gen: u64,
    last_render: Option<RenderKey>,

    loads: Vec<LoadJob>,
    messages: Vec<String>,
    frame_times: VecDeque<f32>,
    last_frame: Instant,
    continuous: bool,

    /// Files the browser has read (chooser or drop), waiting to be parsed.
    #[cfg(target_arch = "wasm32")]
    incoming: (
        mpsc::Sender<crate::web::Incoming>,
        Receiver<crate::web::Incoming>,
    ),
    #[cfg(target_arch = "wasm32")]
    file_picker: Option<crate::web::FilePicker>,
}

impl ViewerApp {
    pub fn new(cc: &eframe::CreationContext<'_>, start: Vec<StartItem>) -> anyhow::Result<Self> {
        let rs = cc
            .wgpu_render_state
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("the wgpu renderer is not available"))?;
        let info = rs.adapter.get_info();
        // Browsers usually keep the GPU's name to themselves.
        let adapter = if info.name.is_empty() {
            format!("{:?} (the browser hides the GPU name)", info.backend)
        } else {
            format!("{} ({:?})", info.name, info.backend)
        };
        log::info!("GPU: {adapter}");

        let ctx = cc.egui_ctx.clone();
        let sorter = spawn_sort_worker(move || ctx.request_repaint());
        #[cfg(target_arch = "wasm32")]
        let incoming = mpsc::channel();
        #[cfg(target_arch = "wasm32")]
        let file_picker = crate::web::FilePicker::new(cc.egui_ctx.clone(), incoming.0.clone());

        // Phones get a lighter start: fewer splats, less streaming room.
        #[cfg(target_arch = "wasm32")]
        let (touch, phone) = (crate::web::touch_screen(), crate::web::phone_like());
        #[cfg(not(target_arch = "wasm32"))]
        let (touch, phone) = (false, false);
        let mut app = Self {
            renderer: Renderer::new(&rs.device, &rs.queue),
            target_format: rs.target_format,
            adapter,
            objects: Vec::new(),
            next_id: 1,
            selected: None,
            scene_gen: 0,
            uploaded_gen: 0,
            scene_info: None,
            draw_assets: Arc::new(Vec::new()),
            asset_of_object: Vec::new(),
            sorter,
            next_job: 1,
            in_flight: None,
            instances: Arc::new(Vec::new()),
            instance_sig: Vec::new(),
            instances_gen: 0,
            gpu_instances_gen: None,
            instances_cut: false,
            brush: BrushTool::default(),
            sorted: None,
            sort_time: Duration::ZERO,
            list_stats: LodStats::default(),
            last_key: None,
            // For the still image: it is drawn once, and while the camera moves
            // only a share of it is used (see `motion_share`). The browser sorts
            // on its only thread, so it starts lower.
            budget: if phone {
                1_000_000
            } else if cfg!(target_arch = "wasm32") {
                2_000_000
            } else {
                4_000_000
            },
            detail: 1.0,
            near_priority: 1.0,
            light_motion: true,
            motion_fps: 30.0,
            motion_share: 0.35,
            motion_share_updated: Instant::now(),
            moving_now: false,
            sog: SogOptions::default(),
            streamer: None,
            // Browsers have less memory to spare.
            stream_pool_records: if phone {
                500_000
            } else if cfg!(target_arch = "wasm32") {
                1_000_000
            } else {
                2_000_000
            },
            ctx: cc.egui_ctx.clone(),
            new_object_copies: 1,
            pending_view: None,
            view_requested: false,
            pending_scatter: None,
            credits: Vec::new(),
            downloading: None,
            show_panel: true,
            layout_done: false,
            compact: false,
            touch,
            phone,
            render_scale: 0.0,
            render_size: [0, 0],
            pad_fly: Vec3::ZERO,
            camera: OrbitCamera::default(),
            fly_speed: 1.0,
            settings: RenderSettings::default(),
            despike_on: true,
            despike_value: 4.0,
            motion: MotionSwitch {
                enabled: false,
                mode: DisplayMode::Points,
                settle: Duration::from_millis(120),
            },
            last_motion: Instant::now(),
            shown_mode: DisplayMode::Splats,
            drawn: 0,
            gpu_gen: 0,
            last_render: None,
            loads: Vec::new(),
            messages: Vec::new(),
            frame_times: VecDeque::new(),
            last_frame: Instant::now(),
            continuous: false,
            #[cfg(target_arch = "wasm32")]
            incoming,
            #[cfg(target_arch = "wasm32")]
            file_picker,
        };
        for item in start {
            match item {
                #[cfg(not(target_arch = "wasm32"))]
                StartItem::File(f) => app.load_file(&cc.egui_ctx, f),
                StartItem::Demo => app.load_demo(&cc.egui_ctx),
                StartItem::Terrain(n) => app.load_terrain(&cc.egui_ctx, n),
                StartItem::Copies(n) => app.new_object_copies = n.clamp(1, 10_000),
                StartItem::View(v) => {
                    app.pending_view = Some(v);
                    app.view_requested = true;
                }
                StartItem::Ground(half) => {
                    app.brush.ground_half = half;
                    app.add_ground(&cc.egui_ctx);
                }
                StartItem::Scatter(n) => app.pending_scatter = Some((None, ScatterPlan::Even(n))),
                StartItem::Forest => app.load_forest_demo(&cc.egui_ctx),
            }
        }
        Ok(app)
    }

    fn load_demo(&mut self, ctx: &egui::Context) {
        self.start_job(
            ctx,
            "Demo scene".into(),
            UpAxis::PosY,
            Box::new(|_| {
                let cloud = gs_core::synthetic::demo_scene();
                Ok(SplatAsset::from_cloud("Demo scene", &cloud))
            }),
        );
    }

    fn load_terrain(&mut self, ctx: &egui::Context, n: usize) {
        self.start_job(
            ctx,
            format!("Terrain ({})", fmt_count(n)),
            UpAxis::PosY,
            Box::new(move |_| {
                let cloud = gs_core::synthetic::terrain(n);
                Ok(SplatAsset::from_cloud("Terrain", &cloud))
            }),
        );
    }

    // ------------------------------------------------------------ loading --

    fn start_job(&mut self, ctx: &egui::Context, name: String, up_axis: UpAxis, job: LoadFn) {
        let progress = Arc::new(AtomicU32::new(0));
        #[cfg(not(target_arch = "wasm32"))]
        let state = {
            let (tx, rx) = mpsc::channel();
            let p = progress.clone();
            let ctx = ctx.clone();
            std::thread::spawn(move || {
                let report = |v: f32| {
                    p.store((v.clamp(0.0, 1.0) * 1000.0) as u32, Ordering::Relaxed);
                    ctx.request_repaint();
                };
                let result = job(&report);
                let _ = tx.send(result);
                ctx.request_repaint();
            });
            LoadState::Running(rx)
        };
        #[cfg(target_arch = "wasm32")]
        let state = {
            ctx.request_repaint();
            LoadState::Queued {
                job: Some(job),
                frames_waited: 0,
            }
        };
        self.loads.push(LoadJob {
            name,
            up_axis,
            progress,
            state,
            ground: false,
            scatter: None,
        });
    }

    /// Generates a flat ground of `ViewerApp::brush.ground_half` around the
    /// origin to paint copies on (replacing an earlier one).
    fn add_ground(&mut self, ctx: &egui::Context) {
        let half = self.brush.ground_half.clamp(1.0, 20_000.0);
        // About one splat per 2 m², within what the platform handles well.
        let most = if self.phone {
            500_000.0
        } else if cfg!(target_arch = "wasm32") {
            1_000_000.0
        } else {
            4_000_000.0
        };
        let n = ((2.0 * half).powi(2) / 2.0).clamp(10_000.0, most) as usize;
        let side = 2.0 * half;
        self.start_job(
            ctx,
            format!("Ground {side:.0} × {side:.0} m"),
            UpAxis::PosY,
            Box::new(move |_| {
                let cloud = gs_core::synthetic::ground_plane(half, n);
                Ok(SplatAsset::from_cloud("Ground", &cloud))
            }),
        );
        if let Some(job) = self.loads.last_mut() {
            job.ground = true;
        }
    }

    /// Places the copies of `pending_scatter` once their object is in, and
    /// the ground if one is on its way.
    fn apply_pending_scatter(&mut self) {
        let Some((target, plan)) = self.pending_scatter else {
            return;
        };
        if self.loads.iter().any(|j| j.ground) {
            return;
        }
        let Some(k) = self.objects.iter().position(|o| match target {
            Some(id) => o.id == id,
            None => Some(o.id) != self.brush.ground,
        }) else {
            return;
        };
        self.pending_scatter = None;
        self.selected = Some(self.objects[k].id);
        match plan {
            ScatterPlan::Even(n) => {
                self.brush.scatter_count = n;
                self.scatter(k);
                if !self.view_requested {
                    self.frame_all();
                }
            }
            ScatterPlan::Forest => {
                let edge = glam::Vec2::splat(FOREST_GROUND_HALF - 10.0);
                let y = self.ground_height();
                let o = &mut self.objects[k];
                o.placements = forest::scatter_where(
                    -edge,
                    edge,
                    y,
                    FOREST_COPIES as usize,
                    &o.brush,
                    1,
                    forest::woodland(7),
                );
                o.placements_rev += 1;
                o.landscape_close_up();
                self.brush.scatter_count = FOREST_COPIES;
                self.brush.clearings = true;
                self.credits
                    .push((self.objects[k].id, FOREST_CREDIT.0, FOREST_CREDIT.1));
                if !self.view_requested {
                    let d = FOREST_EYE - FOREST_LOOK;
                    self.camera.set_pose(Pose {
                        target: FOREST_LOOK,
                        distance: d.length(),
                        yaw: d.x.atan2(d.z),
                        pitch: (d.y / d.length()).asin(),
                    });
                    self.camera.snap();
                }
            }
        }
    }

    /// The Forest demo: 100,000 copies of a tree in woods with clearings on a
    /// 2 × 2 km ground, seen from a meadow.
    fn load_forest_demo(&mut self, ctx: &egui::Context) {
        self.brush.ground_half = FOREST_GROUND_HALF;
        self.add_ground(ctx);
        self.settings.background = FOREST_SKY;
        #[cfg(not(target_arch = "wasm32"))]
        match forest_tree_path() {
            Some(path) => {
                self.load_file(ctx, path);
                if let Some(job) = self.loads.last_mut() {
                    job.name = "Sawara Cypress".into();
                    job.scatter = Some(ScatterPlan::Forest);
                }
            }
            None => self.message(format!(
                "Forest demo: the tree ({FOREST_TREE}) is neither in demo/ next to the app \
                 nor in assets/demo/ (it comes with the repository); open any tree, \
                 then use Scatter"
            )),
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.downloading = Some("Downloading the demo tree (20 MB)".into());
            crate::web::fetch_file(
                &format!("demo/{FOREST_TREE}"),
                FOREST_TREE.into(),
                ctx,
                &self.incoming.0,
            );
        }
    }

    /// The ground plane arrived: it replaces the previous one, and the
    /// selection (what the brush paints) stays where it was.
    fn set_ground(&mut self, id: u64, previous: Option<u64>) {
        if let Some(old) = self.brush.ground.replace(id)
            && self.objects.iter().any(|o| o.id == old)
        {
            self.objects.retain(|o| o.id != old);
            self.scene_gen += 1;
        }
        if let Some(o) = self.objects.iter_mut().find(|o| o.id == id) {
            o.copies.count = 1;
        }
        if previous.is_some_and(|p| self.objects.iter().any(|o| o.id == p)) {
            self.selected = previous;
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn load_file(&mut self, ctx: &egui::Context, path: PathBuf) {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());
        let sog = self.sog;
        self.start_job(
            ctx,
            name,
            UpAxis::NegY,
            Box::new(move |progress| {
                gs_core::load_asset_path(&path, &sog, progress)
                    .map_err(|e| format!("{}: {e}", path.display()))
            }),
        );
    }

    /// Parses a file the browser has read.
    #[cfg(target_arch = "wasm32")]
    fn load_bytes(&mut self, ctx: &egui::Context, name: String, bytes: Vec<u8>) {
        let file_name = name.clone();
        let sog = self.sog;
        self.start_job(
            ctx,
            name,
            UpAxis::NegY,
            Box::new(move |progress| {
                gs_core::load_asset_bytes(&file_name, bytes, &sog, progress)
                    .map_err(|e| format!("{file_name}: {e}"))
            }),
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn open_dialog(&mut self, ctx: &egui::Context) {
        if let Some(paths) = rfd::FileDialog::new()
            .add_filter(
                "Splats, point clouds and SOG scenes",
                &["ply", "splat", "sog", "zip", "json"],
            )
            .add_filter("All files", &["*"])
            .pick_files()
        {
            for p in paths {
                self.load_file(ctx, p);
            }
        }
    }

    /// Opens the browser's file chooser; the files arrive in `incoming`.
    #[cfg(target_arch = "wasm32")]
    fn open_dialog(&mut self, _ctx: &egui::Context) {
        match &self.file_picker {
            Some(picker) => picker.open(),
            None => self.message("the browser's file chooser is not available".into()),
        }
    }

    fn poll_loads(&mut self, ctx: &egui::Context) {
        #[cfg(target_arch = "wasm32")]
        while let Ok((name, bytes)) = self.incoming.1.try_recv() {
            // The Forest demo's tree, downloaded from the site.
            let forest = self.downloading.is_some() && name == FOREST_TREE;
            if forest {
                self.downloading = None;
            }
            match bytes {
                Ok(bytes) => {
                    self.load_bytes(ctx, name, bytes);
                    if forest && let Some(job) = self.loads.last_mut() {
                        job.name = "Sawara Cypress".into();
                        job.scatter = Some(ScatterPlan::Forest);
                    }
                }
                Err(e) => self.message(format!("{name}: {e}")),
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        let _ = ctx;

        let mut i = 0;
        while i < self.loads.len() {
            let Some(result) = self.loads[i].poll() else {
                i += 1;
                continue;
            };
            let job = self.loads.remove(i);
            match result {
                Ok(asset) if asset.is_empty() => {
                    self.message(format!("{}: the file contains no splats", job.name))
                }
                Ok(asset) => {
                    let previous = self.selected;
                    let id = self.add_object(job.name, job.up_axis, asset);
                    if job.ground {
                        self.set_ground(id, previous);
                    }
                    if let Some(plan) = job.scatter {
                        self.pending_scatter = Some((Some(id), plan));
                    }
                    self.apply_pending_scatter();
                }
                Err(e) => self.message(e),
            }
        }
    }

    fn add_object(&mut self, name: String, up_axis: UpAxis, asset: SplatAsset) -> u64 {
        if !asset.skipped_levels.is_empty() {
            log::info!(
                "{name}: loaded detail levels {:?}; finer levels {:?} skipped to stay under {} splats",
                asset.levels,
                asset.skipped_levels,
                fmt_count(self.sog.max_splats)
            );
        }
        let mut object = SceneObject::new(self.next_id, name, Arc::new(asset));
        object.set_up_axis(up_axis);
        object.brush = object.default_brush();
        object.copies.count = self.new_object_copies;
        self.next_id += 1;
        let first = self.objects.is_empty();
        let id = object.id;
        self.selected = Some(id);
        self.objects.push(object);
        self.scene_gen += 1;
        if first {
            self.frame_all();
            self.camera.snap();
            if let Some(v) = self.pending_view.take() {
                self.set_view(v);
            }
        }
        id
    }

    /// Orbit centre x, y, z, distance, yaw and pitch (degrees).
    fn view_values(&self) -> [f32; 6] {
        let c = self.camera.goal();
        [
            c.target.x,
            c.target.y,
            c.target.z,
            c.distance,
            c.yaw.to_degrees(),
            c.pitch.to_degrees(),
        ]
    }

    fn set_view(&mut self, v: [f32; 6]) {
        self.camera.set_pose(Pose {
            target: Vec3::new(v[0], v[1], v[2]),
            distance: v[3].max(1e-4),
            yaw: v[4].to_radians(),
            pitch: v[5].to_radians(),
        });
    }

    fn message(&mut self, msg: String) {
        log::warn!("{msg}");
        self.messages.push(msg);
        if self.messages.len() > 6 {
            self.messages.remove(0);
        }
    }

    fn frame_all(&mut self) {
        let b = self
            .objects
            .iter()
            .filter(|o| o.visible)
            .fold(Aabb::EMPTY, |acc, o| acc.union(&o.world_bounds()));
        self.camera.frame_bounds(&b);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn save_screenshot(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("PNG image", &["png"])
            .set_file_name("screenshot.png")
            .save_file()
        else {
            return;
        };
        let settings = self.effective_settings(self.shown_mode);
        match self.renderer.capture_rgba8(&settings) {
            Some((w, h, rgba)) => {
                if let Err(e) = write_png(&path, w, h, &rgba) {
                    self.message(format!("could not save {}: {e}", path.display()));
                }
            }
            None => self.message("nothing to capture yet".into()),
        }
    }

    // ------------------------------------------------------------ sorting --

    fn upload_scene(&mut self) {
        self.gpu_gen += 1;
        // Objects may share an asset; upload each asset once.
        let mut assets: Vec<Arc<SplatAsset>> = Vec::new();
        self.asset_of_object = self
            .objects
            .iter()
            .map(|o| {
                let k = assets
                    .iter()
                    .position(|a| Arc::ptr_eq(a, &o.asset))
                    .unwrap_or_else(|| {
                        assets.push(o.asset.clone());
                        assets.len() - 1
                    });
                k as u32
            })
            .collect();
        let refs: Vec<&SplatAsset> = assets.iter().map(|a| a.as_ref()).collect();
        // Room for streamed levels if any asset has some.
        let streams: Vec<_> = assets.iter().filter_map(|a| a.stream.as_ref()).collect();
        let request =
            (!streams.is_empty() && self.stream_pool_records > 0).then(|| StreamPoolRequest {
                records: self.stream_pool_records,
                palette_slots: streams
                    .iter()
                    .map(|s| s.chunks.len() as u32)
                    .sum::<u32>()
                    .min(64),
                rows_per_palette: streams
                    .iter()
                    .map(|s| s.max_palette_rows)
                    .max()
                    .unwrap_or(0)
                    .max(1),
            });
        self.streamer = None;
        match self.renderer.upload_scene(&refs, request) {
            Ok(info) => self.scene_info = Some(info),
            Err(e) => {
                self.scene_info = None;
                self.message(e.to_string());
            }
        }
        if let Some(pool) = self.renderer.stream_pool() {
            let bases = (0..assets.len())
                .map(|i| {
                    let [records, rows] = self.renderer.asset_bases(i).unwrap_or_default();
                    AssetPoolBases {
                        records: pool.record_start - records,
                        sh_rows: pool.sh_start - rows,
                    }
                })
                .collect();
            let ctx = self.ctx.clone();
            // Decoded chunks kept for when the camera comes back.
            let cache = if cfg!(target_arch = "wasm32") { 1 } else { 3 };
            self.streamer = Some(Streamer::new(
                pool.layout,
                assets.clone(),
                bases,
                cache,
                move || ctx.request_repaint(),
            ));
        } else if request.is_some() && self.scene_info.is_some() {
            self.message(
                "no GPU room for streaming finer levels; lower \"Load SOG scenes up to\"".into(),
            );
        }
        self.draw_assets = Arc::new(assets);
        self.uploaded_gen = self.scene_gen;
        self.gpu_instances_gen = None;
        self.sorted = None;
        self.list_stats = LodStats::default();
    }

    /// Rebuilds `instances` (every copy of every visible object, in a
    /// stable order) if anything they depend on changed.
    fn refresh_instances(&mut self) {
        let sig: Vec<ObjectSig> = self
            .objects
            .iter()
            .enumerate()
            .map(|(k, o)| ObjectSig {
                id: o.id,
                asset: self.asset_of_object.get(k).copied().unwrap_or(u32::MAX),
                visible: o.visible,
                transform: o.transform,
                copies: o.copies,
                crop: o.crop,
                fine_distance: o.fine_distance,
                placements: (o.placements_rev, o.placements.len()),
                ground_anchor: o.ground_anchor,
            })
            .collect();
        if sig == self.instance_sig {
            return;
        }
        let max = self.renderer.max_instances() as usize;
        let total: usize = self
            .objects
            .iter()
            .filter(|o| o.visible)
            .map(|o| o.copy_count())
            .sum();
        let mut out = Vec::with_capacity(total.min(max));
        for (k, o) in self.objects.iter().enumerate() {
            if !o.visible {
                continue;
            }
            let asset = sig[k].asset;
            let room = max - out.len();
            out.extend(o.instance_matrices().take(room).map(|model| Instance {
                asset,
                model,
                crop: o.crop,
                fine_distance: o.fine_distance,
            }));
        }
        self.instances_cut = total > out.len();
        self.instances = Arc::new(out);
        self.instances_gen += 1;
        self.instance_sig = sig;
    }

    fn lod_params(&self, sort: bool) -> LodParams {
        // While moving, a share of the budget keeps the frame rate up.
        let share = if self.light_motion && self.moving_now {
            self.motion_share
        } else {
            1.0
        };
        let budget = ((self.budget as f32 * share) as u32).max(self.budget.min(100_000));
        LodParams {
            budget: budget.min(self.renderer.max_draw_entries()),
            detail: self.detail,
            min_opacity: self.settings.opacity_cutoff,
            density: self.settings.density,
            sort,
            near_priority: self.near_priority,
            ..Default::default()
        }
    }

    /// While moving: fewer splats if frames take longer than the target,
    /// more if they are well within it. Checked a few times a second, so a
    /// new draw list has arrived in between.
    fn adjust_motion_share(&mut self) {
        if self.motion_share_updated.elapsed() < Duration::from_millis(250) {
            return;
        }
        let n = self.frame_times.len().min(8);
        if n < 4 {
            return;
        }
        let avg = self.frame_times.iter().rev().take(n).sum::<f32>() / n as f32;
        let target = 1.0 / self.motion_fps.max(5.0);
        if avg > target * 1.15 {
            self.motion_share = (self.motion_share * 0.75).max(0.04);
        } else if avg < target * 0.8 {
            self.motion_share = (self.motion_share * 1.15).min(1.0);
        }
        self.motion_share_updated = Instant::now();
    }

    fn list_key(&self, frame: &FrameInput, sort: bool) -> ListKey {
        ListKey {
            scene_gen: self.scene_gen,
            size: frame.size,
            view: frame.view.to_cols_array(),
            instances_gen: self.instances_gen,
            params: self.lod_params(sort),
            stream_gen: self.streamer.as_ref().map_or(0, |s| s.generation()),
        }
    }

    fn poll_sort(&mut self) {
        if let Some(out) = self.sorter.poll()
            && let Some(job) = self.in_flight.take()
            && job.id == out.id
            && job.key.scene_gen == self.uploaded_gen
        {
            // Pool blocks freed since the sort started may hold other
            // splats now: such a list is dropped (a new one follows, as
            // the stream generation moved on too).
            if self
                .streamer
                .as_ref()
                .is_some_and(|s| s.eviction_epoch() != job.epoch)
            {
                return;
            }
            // The list refers to its instances by position: they go to the
            // GPU together, so painting or moving objects never shows a list
            // with the wrong copies.
            if self.gpu_instances_gen != Some(job.key.instances_gen) {
                let inputs: Vec<InstanceInput> = job
                    .instances
                    .iter()
                    .map(|i| InstanceInput {
                        asset: i.asset,
                        model: i.model,
                    })
                    .collect();
                self.renderer.set_instances(&inputs);
                self.gpu_instances_gen = Some(job.key.instances_gen);
            }
            self.renderer.upload_draw_list(&out.list.entries);
            self.gpu_gen += 1;
            self.list_stats = out.list.stats;
            let key = job.key;
            self.sorted = Some(key);
            self.sort_time = out.elapsed;
            if let Some(s) = &mut self.streamer {
                s.plan(&out.list.wanted);
            }
        }
    }

    /// Takes finished chunks into the stream pool and starts the next.
    fn update_streaming(&mut self) {
        // The browser decodes on its only thread: not while the camera moves.
        let may_start = !(cfg!(target_arch = "wasm32") && self.moving_now);
        if let Some(s) = &mut self.streamer {
            let writes = s.update(may_start);
            if !writes.is_empty() {
                self.renderer.write_stream(&writes);
                self.gpu_gen += 1;
            }
        }
    }

    fn submit_sort(&mut self, key: &ListKey, frame: &FrameInput) {
        let id = self.next_job;
        let (streams, epoch) = match &mut self.streamer {
            Some(s) => (s.views(), s.eviction_epoch()),
            None => (Arc::default(), 0),
        };
        let job = SortJob {
            id,
            assets: self.draw_assets.clone(),
            streams,
            instances: self.instances.clone(),
            view: frame.lod_view(),
            params: key.params,
        };
        if self.sorter.submit(job) {
            self.next_job += 1;
            self.in_flight = Some(InFlight {
                id,
                key: key.clone(),
                epoch,
                instances: self.instances.clone(),
            });
        }
    }

    fn effective_settings(&self, mode: DisplayMode) -> RenderSettings {
        RenderSettings {
            mode,
            max_stretch: if self.despike_on {
                self.despike_value
            } else {
                0.0
            },
            ..self.settings.clone()
        }
    }

    // ---------------------------------------------------------------- input --

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        let (open, frame, m1, m2, m3, motion) = ctx.input(|i| {
            (
                i.modifiers.command && i.key_pressed(egui::Key::O),
                i.key_pressed(egui::Key::F),
                i.key_pressed(egui::Key::Num1),
                i.key_pressed(egui::Key::Num2),
                i.key_pressed(egui::Key::Num3),
                i.key_pressed(egui::Key::M),
            )
        });
        if open {
            self.open_dialog(ctx);
        }
        if frame {
            self.frame_all();
        }
        if m1 {
            self.settings.mode = DisplayMode::Splats;
        }
        if m2 {
            self.settings.mode = DisplayMode::Solid;
        }
        if m3 {
            self.settings.mode = DisplayMode::Points;
        }
        if motion {
            self.motion.enabled = !self.motion.enabled;
        }
        let (brush, stop, smaller, larger, undo) = ctx.input(|i| {
            (
                i.key_pressed(egui::Key::B),
                i.key_pressed(egui::Key::Escape),
                i.key_pressed(egui::Key::OpenBracket) || i.key_pressed(egui::Key::Minus),
                i.key_pressed(egui::Key::CloseBracket)
                    || i.key_pressed(egui::Key::Plus)
                    || i.key_pressed(egui::Key::Equals),
                i.modifiers.command && i.key_pressed(egui::Key::Z),
            )
        });
        if brush {
            self.brush.active = !self.brush.active;
        }
        if stop {
            self.brush.active = false;
        }
        if (smaller || larger)
            && self.brush.active
            && let Some(k) = self.selected_index()
        {
            let r = &mut self.objects[k].brush.radius;
            *r = (*r * if larger { 1.25 } else { 0.8 }).clamp(0.01, 1e5);
        }
        if undo {
            self.undo_placements();
        }

        let dropped: Vec<egui::DroppedFileHandle> = ctx.input(|i| i.raw.dropped_files.clone());
        for f in dropped {
            #[cfg(not(target_arch = "wasm32"))]
            self.load_file(ctx, f.path().to_path_buf());
            #[cfg(target_arch = "wasm32")]
            crate::web::read_dropped(&f, ctx, &self.incoming.0);
        }
    }

    /// Returns true while the user is actively steering the camera.
    /// `brush_owns_left`: the left button paints (the object brush).
    fn handle_camera_input(
        &mut self,
        ui: &egui::Ui,
        response: &egui::Response,
        rect: egui::Rect,
        brush_owns_left: bool,
    ) -> bool {
        let shift = ui.input(|i| i.modifiers.shift);
        let d = response.drag_delta();
        let mut active = false;
        // Two or more fingers on the view: they pan, twist to turn around
        // the centre (and pinch to zoom, below); one finger orbits or paints.
        let fingers = ui
            .input(|i| i.multi_touch())
            .filter(|_| response.hovered() || response.is_pointer_button_down_on());
        if let Some(t) = fingers {
            let m = t.translation_delta;
            if m != egui::Vec2::ZERO {
                self.camera.pan(m.x, m.y, rect.height());
            }
            if t.rotation_delta != 0.0 {
                // `orbit` turns 0.006 rad per point dragged.
                self.camera.orbit(-t.rotation_delta / 0.006, 0.0);
            }
            active = true;
        }
        let left = response.dragged_by(egui::PointerButton::Primary)
            && !brush_owns_left
            && fingers.is_none();
        if left || response.dragged_by(egui::PointerButton::Middle) {
            if shift && left {
                self.camera.pan(d.x, d.y, rect.height());
            } else {
                self.camera.orbit(d.x, d.y);
            }
            active = true;
        }
        if response.dragged_by(egui::PointerButton::Secondary) {
            self.camera.pan(d.x, d.y, rect.height());
            active = true;
        }
        if response.hovered() {
            let (scroll, pinch) = ui.input(|i| (i.smooth_scroll_delta().y, i.zoom_delta()));
            if scroll != 0.0 {
                self.camera.zoom((-scroll * 0.0015).exp());
            }
            if pinch != 1.0 {
                self.camera.zoom(1.0 / pinch);
            }
        }
        // W A S D, Q E (unless a text field has the keys) and the on-screen pad fly.
        let keys = if ui.ctx().egui_wants_keyboard_input() {
            Vec3::ZERO
        } else {
            ui.input(|i| {
                let mut v = Vec3::ZERO;
                let mut key = |k: egui::Key, d: Vec3| {
                    if i.key_down(k) {
                        v += d;
                    }
                };
                key(egui::Key::W, Vec3::Z);
                key(egui::Key::S, -Vec3::Z);
                key(egui::Key::D, Vec3::X);
                key(egui::Key::A, -Vec3::X);
                key(egui::Key::E, Vec3::Y);
                key(egui::Key::Q, -Vec3::Y);
                v
            })
        };
        let dir = keys + self.pad_fly;
        if dir != Vec3::ZERO {
            // Speed follows the orbit distance: slow up close, fast when zoomed out.
            let boost = if shift { 4.0 } else { 1.0 };
            let goal = self.camera.goal();
            let reach = goal.distance.max(self.camera.scene_radius * 1e-3);
            let speed = reach * 0.6 * self.fly_speed * boost;
            self.camera.fly(dir.normalize(), speed);
            active = true;
        }
        active
    }

    // ------------------------------------------------------------- viewport --

    fn viewport(&mut self, ui: &mut egui::Ui, dt: f32) {
        let (rect, response) =
            ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());
        let painting = self.brush_input(ui, &response, rect);
        let steering = self.handle_camera_input(ui, &response, rect, painting);
        // Ease the camera towards where the input is taking it.
        let gliding = self.camera.update(dt);

        if self.uploaded_gen != self.scene_gen {
            self.upload_scene();
        }
        self.refresh_instances();

        let ppp = ui.ctx().pixels_per_point();
        let full = rect.size() * ppp;
        let scale = self.resolution_scale(full);
        let size = [
            (full.x * scale).round().max(1.0) as u32,
            (full.y * scale).round().max(1.0) as u32,
        ];
        self.render_size = size;
        let frame = self.camera.frame_input(size);

        // Motion detection: anything that changes the draw list counts
        // (painting copies too, so strokes get the lighter, faster lists).
        let probe = self.list_key(&frame, true);
        let changed = self.last_key.as_ref().is_none_or(|k| {
            k.view != probe.view || k.instances_gen != probe.instances_gen || k.size != probe.size
        });
        if steering || gliding || changed {
            self.last_motion = Instant::now();
        }
        self.last_key = Some(probe);
        let moving = self.last_motion.elapsed() < self.motion.settle;
        self.moving_now = moving;
        if moving && self.light_motion {
            self.adjust_motion_share();
        }

        self.poll_sort();
        self.update_streaming();
        // Splats need a back-to-front list; the point modes (and the motion
        // switch while moving) only need the level-of-detail selection.
        let point_mode_now =
            self.settings.mode != DisplayMode::Splats || (self.motion.enabled && moving);
        let key = self.list_key(&frame, !point_mode_now);
        if self.instances.is_empty() && self.gpu_instances_gen != Some(self.instances_gen) {
            // Nothing visible: nothing to sort either, so clear the screen here.
            self.renderer.set_instances(&[]);
            self.renderer.upload_draw_list(&[]);
            self.gpu_instances_gen = Some(self.instances_gen);
            self.gpu_gen += 1;
            self.sorted = None;
            self.list_stats = LodStats::default();
        }
        let in_flight_matches = self.in_flight.as_ref().is_some_and(|j| j.key == key);
        if self.sorted.as_ref() != Some(&key)
            && !in_flight_matches
            && !self.sorter.is_busy()
            && !self.instances.is_empty()
            && self.scene_info.is_some()
        {
            self.submit_sort(&key, &frame);
        }
        let current = self.sorted.as_ref() == Some(&key);
        // Streamed detail arriving does not count as the view being stale.
        let current_view = self.sorted.as_ref().is_some_and(|k| k.same_view(&key));
        let list_sorted = self.sorted.as_ref().is_some_and(|k| k.params.sort);

        let mode = if self.settings.mode == DisplayMode::Splats
            && ((self.motion.enabled && (moving || !current_view)) || !list_sorted)
        {
            self.motion.mode
        } else {
            self.settings.mode
        };
        let settings = self.effective_settings(mode);
        // Draw the splats only when something changed; otherwise the last
        // image is shown again (hovering the panel costs nothing). The
        // instances change only together with the list (`poll_sort`).
        let render_key = RenderKey {
            view: frame.view.to_cols_array(),
            proj: frame.proj.to_cols_array(),
            size: frame.size,
            settings: settings.clone(),
            gpu_gen: self.gpu_gen,
        };
        if self.continuous || self.last_render.as_ref() != Some(&render_key) {
            let stats = self.renderer.render_frame(&frame, &settings);
            self.shown_mode = mode;
            self.drawn = stats.instances;
            self.last_render = Some(render_key);
        }

        if let Some((pipeline, bind_group)) =
            self.renderer.screen_resolve(self.target_format, &settings)
        {
            ui.painter().add(egui_wgpu::Callback::new_paint_callback(
                rect,
                ResolveCallback {
                    pipeline,
                    bind_group,
                },
            ));
        }
        self.viewport_overlays(ui, rect, mode, &frame);
        self.view_toolbar(ui, rect);
        self.fly_pad(ui, rect);

        let waiting_for_list = !current && !self.instances.is_empty();
        if moving
            || waiting_for_list
            || self.sorter.is_busy()
            || self.streamer.as_ref().is_some_and(|s| s.is_busy())
            || !self.loads.is_empty()
            || self.continuous
        {
            ui.ctx().request_repaint();
        }
    }

    fn viewport_overlays(
        &self,
        ui: &egui::Ui,
        rect: egui::Rect,
        mode: DisplayMode,
        frame: &FrameInput,
    ) {
        let painter = ui.painter_at(rect);
        let text_color = egui::Color32::from_gray(200);
        if self.objects.is_empty() && self.loads.is_empty() {
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "Drop .ply, .splat or .sog files (or a zipped SOG scene) here\n\
                 or use Open… / Demo scene in the panel",
                egui::FontId::proportional(18.0),
                text_color,
            );
        }
        if ui.input(|i| !i.raw.hovered_files.is_empty()) {
            painter.rect_filled(rect, 0.0, egui::Color32::from_black_alpha(140));
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "Drop to load",
                egui::FontId::proportional(24.0),
                egui::Color32::WHITE,
            );
        }
        if mode != self.settings.mode {
            painter.text(
                rect.right_top() + egui::vec2(-10.0, 10.0),
                egui::Align2::RIGHT_TOP,
                format!("{} (moving)", mode.label()),
                egui::FontId::proportional(14.0),
                text_color,
            );
        }
        if self.brush.active {
            self.brush_overlay(&painter, rect, frame);
        }
    }

    /// The brush circle on the ground, and what the mouse does now.
    fn brush_overlay(&self, painter: &egui::Painter, rect: egui::Rect, frame: &FrameInput) {
        let target = self.selected_index().map(|k| &self.objects[k]);
        let hint = match target {
            Some(o) if self.touch => format!(
                "Brush: {} · {} copies · one finger {} · two fingers move, pinch zooms",
                o.name,
                fmt_count(o.placements.len()),
                if self.brush.erase_mode {
                    "erases"
                } else {
                    "paints"
                }
            ),
            Some(o) => format!(
                "Brush: {} · {} copies · drag: paint · Shift + drag: erase · [ ] or - +: size · \
                 Alt + drag: orbit · Ctrl+Z: undo · B: done",
                o.name,
                fmt_count(o.placements.len())
            ),
            None => "Brush: pick the object to paint in the panel".to_string(),
        };
        // Above the fly pad on touch screens.
        let lift = if self.touch { 170.0 } else { 10.0 };
        let bottom_left = rect.left_bottom() + egui::vec2(10.0, -lift);
        let galley = painter.layout(
            hint,
            egui::FontId::proportional(14.0),
            egui::Color32::from_gray(230),
            (rect.width() - 28.0).max(80.0),
        );
        let text_rect = egui::Align2::LEFT_BOTTOM.anchor_size(bottom_left, galley.size());
        painter.rect_filled(
            text_rect.expand(4.0),
            4.0,
            egui::Color32::from_black_alpha(150),
        );
        painter.galley(text_rect.min, galley, egui::Color32::WHITE);

        let (Some(o), Some(centre)) = (target, self.brush.hover) else {
            return;
        };
        let colour = if self.brush.erasing {
            egui::Color32::from_rgb(255, 110, 90)
        } else {
            egui::Color32::from_rgb(140, 235, 120)
        };
        let view_proj = frame.proj * frame.view;
        let to_screen = |p: Vec3| {
            let c = view_proj * p.extend(1.0);
            (c.w > 1e-6).then(|| {
                egui::pos2(
                    rect.left() + (c.x / c.w * 0.5 + 0.5) * rect.width(),
                    rect.top() + (0.5 - c.y / c.w * 0.5) * rect.height(),
                )
            })
        };
        let r = o.brush.radius;
        let ring: Vec<Option<egui::Pos2>> = (0..=72)
            .map(|i| {
                let a = i as f32 / 72.0 * std::f32::consts::TAU;
                to_screen(centre + Vec3::new(r * a.cos(), 0.0, r * a.sin()))
            })
            .collect();
        let stroke = egui::Stroke::new(2.0, colour);
        let shadow = egui::Stroke::new(4.0, egui::Color32::from_black_alpha(120));
        for s in [shadow, stroke] {
            for w in ring.windows(2) {
                if let (Some(a), Some(b)) = (w[0], w[1]) {
                    painter.line_segment([a, b], s);
                }
            }
        }
        if let Some(p) = to_screen(centre) {
            painter.circle_filled(p, 3.0, colour);
        }
    }

    /// On a phone the open panel covers the view: close it once something
    /// is on its way, so the result shows.
    fn close_panel_if_compact(&mut self) {
        if self.compact {
            self.show_panel = false;
        }
    }

    /// Share of the full resolution to draw at. Auto draws everything on
    /// computers (up to about 4K) and keeps phones, whose screens are very
    /// dense and whose GPUs fill fewer pixels, under about 1.5 megapixels.
    fn resolution_scale(&self, full: egui::Vec2) -> f32 {
        if self.render_scale > 0.0 {
            return self.render_scale;
        }
        let most = if self.touch { 1.5e6 } else { 8.3e6 };
        (most / (full.x * full.y).max(1.0)).sqrt().min(1.0)
    }

    /// Buttons over the view for what the keyboard does on a computer
    /// (shown on touch screens, and to bring the hidden panel back).
    fn view_toolbar(&mut self, ui: &egui::Ui, rect: egui::Rect) {
        // With the panel open on a phone there is no room (the panel has it all).
        if (self.show_panel && !self.touch) || rect.width() < 220.0 {
            return;
        }
        let ctx = ui.ctx().clone();
        egui::Area::new(egui::Id::unique("view toolbar"))
            .fixed_pos(rect.left_top() + egui::vec2(8.0, 8.0))
            .order(egui::Order::Foreground)
            .show(&ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.set_max_width(rect.width() - 32.0);
                        if !self.show_panel && ui.button("Menu").clicked() {
                            self.show_panel = true;
                        }
                        ui.toggle_value(&mut self.brush.active, "Brush")
                            .on_hover_text("Paint copies of the object picked in the panel (B)");
                        if self.brush.active {
                            ui.toggle_value(&mut self.brush.erase_mode, "Erase")
                                .on_hover_text("Strokes erase copies (Shift on a keyboard)");
                            if let Some(k) = self.selected_index() {
                                let r = &mut self.objects[k].brush.radius;
                                if ui.button("−").on_hover_text("Smaller brush").clicked() {
                                    *r = (*r * 0.8).max(0.01);
                                }
                                if ui.button("+").on_hover_text("Bigger brush").clicked() {
                                    *r = (*r * 1.25).min(1e5);
                                }
                            }
                        }
                        if ui
                            .add_enabled(!self.brush.undo.is_empty(), egui::Button::new("Undo"))
                            .clicked()
                        {
                            self.undo_placements();
                        }
                        if ui.button("Frame").on_hover_text("Frame all (F)").clicked() {
                            self.frame_all();
                        }
                    });
                });
            });
    }

    /// A pad for flying on touch screens (W A S D, E and Q on a keyboard):
    /// hold a button to move. Read on the next frame's camera input.
    fn fly_pad(&mut self, ui: &egui::Ui, rect: egui::Rect) {
        self.pad_fly = Vec3::ZERO;
        if !self.touch || rect.width() < 220.0 || rect.height() < 320.0 {
            return;
        }
        let button = egui::vec2(46.0, 46.0);
        let gap = 6.0;
        let side = 3.0 * button.x + 2.0 * gap;
        let ctx = ui.ctx().clone();
        let mut dir = Vec3::ZERO;
        egui::Area::new(egui::Id::unique("fly pad"))
            .fixed_pos(rect.right_bottom() - egui::vec2(side + 14.0, side + 14.0))
            .order(egui::Order::Foreground)
            .show(&ctx, |ui| {
                ui.spacing_mut().item_spacing = egui::vec2(gap, gap);
                let cells: [[Option<PadButton>; 3]; 3] = [
                    [
                        Some(("Up", Vec3::Y, "Rise")),
                        Some(("↑", Vec3::Z, "Forward")),
                        Some(("Down", -Vec3::Y, "Sink")),
                    ],
                    [
                        Some(("←", -Vec3::X, "Left")),
                        None,
                        Some(("→", Vec3::X, "Right")),
                    ],
                    [None, Some(("↓", -Vec3::Z, "Back")), None],
                ];
                egui::Grid::new("fly pad grid")
                    .spacing(egui::vec2(gap, gap))
                    .show(ui, |ui| {
                        for row in cells {
                            for cell in row {
                                match cell {
                                    Some((label, d, tip)) => {
                                        let b = egui::Button::new(
                                            egui::RichText::new(label)
                                                .size(17.0)
                                                .color(egui::Color32::WHITE),
                                        )
                                        .fill(egui::Color32::from_black_alpha(150));
                                        let r = ui.add_sized(button, b).on_hover_text(tip);
                                        if r.is_pointer_button_down_on() {
                                            dir += d;
                                        }
                                    }
                                    None => {
                                        ui.allocate_space(button);
                                    }
                                }
                            }
                            ui.end_row();
                        }
                    });
            });
        if dir != Vec3::ZERO {
            self.pad_fly = dir;
            ctx.request_repaint();
        }
    }

    // --------------------------------------------------------------- brush --

    /// Index of the selected object: the one the brush paints.
    fn selected_index(&self) -> Option<usize> {
        self.objects
            .iter()
            .position(|o| Some(o.id) == self.selected)
    }

    /// Height of the ground the brush paints on: the ground plane's, else 0.
    fn ground_height(&self) -> f32 {
        self.brush
            .ground
            .and_then(|id| self.objects.iter().find(|o| o.id == id))
            .map_or(0.0, |g| g.transform.translation.y)
    }

    /// Where the ray through `pos` (in the view) meets the level ground at `height`.
    fn ground_hit(&self, pos: egui::Pos2, rect: egui::Rect, height: f32) -> Option<Vec3> {
        let x = (pos.x - rect.left()) / rect.width().max(1.0) * 2.0 - 1.0;
        let y = 1.0 - (pos.y - rect.top()) / rect.height().max(1.0) * 2.0;
        let t = (self.camera.fov_y_deg.to_radians() * 0.5).tan();
        let aspect = rect.width() / rect.height().max(1.0);
        let dir =
            self.camera
                .view()
                .inverse()
                .transform_vector3(Vec3::new(x * t * aspect, y * t, -1.0));
        let eye = self.camera.eye();
        let s = (height - eye.y) / dir.y;
        (s > 0.0 && s.is_finite()).then(|| eye + dir * s)
    }

    /// The object brush: left drag paints copies of the selected object on
    /// the ground, Shift + left drag erases them, Alt + drag still orbits.
    /// Returns true while it owns the left button.
    fn brush_input(&mut self, ui: &egui::Ui, response: &egui::Response, rect: egui::Rect) -> bool {
        self.brush.hover = None;
        let Some(k) = self.selected_index().filter(|_| self.brush.active) else {
            return false;
        };
        let (alt, shift, pressed, down) = ui.input(|i| {
            (
                i.modifiers.alt,
                i.modifiers.shift,
                i.pointer.primary_pressed(),
                i.pointer.primary_down(),
            )
        });
        if alt || ui.input(|i| i.multi_touch()).is_some() {
            // Alt + drag orbits; two fingers move the camera.
            return false;
        }
        let shift = shift || self.brush.erase_mode;
        let pointer = response.hover_pos().or(response.interact_pointer_pos());
        let height = self.ground_height();
        self.brush.hover = pointer.and_then(|p| self.ground_hit(p, rect, height));
        let held = down && response.is_pointer_button_down_on();
        if !held {
            // A stroke that changed nothing leaves no undo step.
            if let Some((id, rev)) = self.brush.stroke.take()
                && self.objects[k].id == id
                && self.objects[k].placements_rev == rev
            {
                self.brush.undo.pop();
            }
            // The circle shows what a stroke would do.
            self.brush.erasing = shift;
            self.brush.last_dab = None;
            return true;
        }
        if pressed || self.brush.stroke.is_none() {
            self.push_undo(k);
            let o = &self.objects[k];
            self.brush.stroke = Some((o.id, o.placements_rev));
            self.brush.erasing = shift;
            self.brush.last_dab = None;
        }
        // Keep filling the circle while the button is held still.
        ui.ctx().request_repaint();
        let Some(centre) = self.brush.hover else {
            return true;
        };
        let mut room = (self.renderer.max_instances() as usize)
            .saturating_sub(self.instances.len().max(self.objects[k].placements.len()));
        let o = &mut self.objects[k];
        let brush = o.brush;
        // Dabs half a radius apart along the way since the last frame, so a
        // quick stroke leaves no gaps, whatever the frame rate.
        let from = self.brush.last_dab.unwrap_or(centre);
        let step = (brush.radius * 0.5).max(1e-3);
        let n = ((centre - from).length() / step).ceil().clamp(1.0, 64.0) as usize;
        let dabs = (1..=n).map(|i| from.lerp(centre, i as f32 / n as f32));
        self.brush.last_dab = Some(centre);
        if self.brush.erasing {
            let mut removed = 0;
            for p in dabs {
                removed += forest::erase(&mut o.placements, p, brush.radius);
            }
            if removed > 0 {
                o.placements_rev += 1;
            }
            return true;
        }
        // Neighbour lookup for the spacing, rebuilt if the copies changed
        // some other way (erase, scatter, undo).
        let fresh = matches!(&self.brush.grid, Some((id, rev, cell, _))
            if *id == o.id && *rev == o.placements_rev && *cell == brush.spacing);
        if !fresh {
            let grid = Grid::new(&o.placements, brush.spacing);
            self.brush.grid = Some((o.id, o.placements_rev, brush.spacing, grid));
        }
        let Some((_, rev, _, grid)) = &mut self.brush.grid else {
            return true;
        };
        let mut added = 0;
        for p in dabs {
            let attempts = forest::paint_attempts(&brush).min(room);
            let n = forest::paint(
                &mut o.placements,
                grid,
                p,
                &brush,
                attempts,
                &mut self.brush.rng,
            );
            room -= n;
            added += n;
        }
        if added > 0 {
            if added == o.placements.len() {
                // The first copies.
                o.landscape_close_up();
            }
            o.placements_rev += 1;
            *rev = o.placements_rev;
        }
        true
    }

    /// Remembers object `k`'s copies for Ctrl+Z.
    fn push_undo(&mut self, k: usize) {
        let o = &self.objects[k];
        self.brush.undo.push((o.id, o.placements.clone()));
        if self.brush.undo.len() > UNDO_STEPS {
            self.brush.undo.remove(0);
        }
    }

    fn undo_placements(&mut self) {
        while let Some((id, placements)) = self.brush.undo.pop() {
            if let Some(o) = self.objects.iter_mut().find(|o| o.id == id) {
                o.placements = placements;
                o.placements_rev += 1;
                return;
            }
        }
    }

    /// Replaces object `k`'s copies with `brush.scatter_count` spread over
    /// the ground plane (or, without one, a square that fits them at the
    /// brush spacing).
    fn scatter(&mut self, k: usize) {
        let count = (self.brush.scatter_count as usize).min(self.renderer.max_instances() as usize);
        let ground = self
            .brush
            .ground
            .and_then(|id| self.objects.iter().find(|o| o.id == id))
            .map(|g| g.world_bounds())
            .filter(|b| b.is_valid());
        let (min, max) = match ground {
            Some(b) => {
                let inset = b.size() * 0.005;
                (
                    glam::Vec2::new(b.min.x + inset.x, b.min.z + inset.z),
                    glam::Vec2::new(b.max.x - inset.x, b.max.z - inset.z),
                )
            }
            None => {
                let half = (count.max(1) as f32).sqrt() * self.objects[k].brush.spacing * 0.5;
                (glam::Vec2::splat(-half), glam::Vec2::splat(half))
            }
        };
        let y = self.ground_height();
        self.push_undo(k);
        self.brush.seed += 1;
        let seed = self.brush.seed;
        let o = &mut self.objects[k];
        o.placements = if self.brush.clearings {
            let woods = forest::woodland(seed as u32);
            forest::scatter_where(min, max, y, count, &o.brush, seed, woods)
        } else {
            forest::scatter(min, max, y, count, &o.brush, seed)
        };
        o.placements_rev += 1;
        o.landscape_close_up();
    }

    // ---------------------------------------------------------------- panel --

    fn side_panel(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.heading("GS 3DGS View Engine");
            if ui
                .small_button("Hide")
                .on_hover_text("Hide this panel for a bigger view (Menu brings it back)")
                .clicked()
            {
                self.show_panel = false;
            }
        });
        ui.horizontal_wrapped(|ui| {
            if ui
                .button("Open…")
                .on_hover_text("Ctrl+O, or drop files on the view")
                .clicked()
            {
                self.open_dialog(&ctx);
                self.close_panel_if_compact();
            }
            if ui.button("Demo scene").clicked() {
                self.load_demo(&ctx);
                self.close_panel_if_compact();
            }
            if ui
                .button("1M terrain")
                .on_hover_text("Generated 1,000,000-splat landscape for performance tests")
                .clicked()
            {
                self.load_terrain(&ctx, 1_000_000);
                self.close_panel_if_compact();
            }
            if ui
                .button("Forest")
                .on_hover_text(
                    "100,000 Sawara cypresses in woods with clearings on a 2 × 2 km \
                     ground, painted with the object brush. Tree by Casey Tree \
                     Specialists (CC BY 4.0).",
                )
                .clicked()
            {
                self.load_forest_demo(&ctx);
                self.close_panel_if_compact();
            }
        });
        if let Some(d) = &self.downloading {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(d);
            });
        }
        for job in &self.loads {
            let p = job.progress.load(Ordering::Relaxed) as f32 / 1000.0;
            ui.add(egui::ProgressBar::new(p).text(format!("Loading {}", job.name)));
        }
        if !self.messages.is_empty() {
            ui.add_space(4.0);
            for m in &self.messages {
                ui.colored_label(ui.visuals().warn_fg_color, m);
            }
            if ui.small_button("Clear messages").clicked() {
                self.messages.clear();
            }
        }
        ui.separator();

        egui::CollapsingHeader::new("Scene")
            .default_open(true)
            .show(ui, |ui| self.scene_section(ui));
        egui::CollapsingHeader::new("Object brush")
            .default_open(true)
            .show(ui, |ui| self.brush_section(ui));
        egui::CollapsingHeader::new("Display")
            .default_open(true)
            .show(ui, |ui| self.display_section(ui));
        egui::CollapsingHeader::new("Gaussian look")
            .default_open(true)
            .show(ui, |ui| self.look_section(ui));
        egui::CollapsingHeader::new("Shape and filtering")
            .default_open(false)
            .show(ui, |ui| self.shape_section(ui));
        egui::CollapsingHeader::new("Image")
            .default_open(false)
            .show(ui, |ui| self.image_section(ui));
        egui::CollapsingHeader::new("Camera")
            .default_open(false)
            .show(ui, |ui| self.camera_section(ui));
        egui::CollapsingHeader::new("Statistics")
            .default_open(true)
            .show(ui, |ui| self.stats_section(ui));
        egui::CollapsingHeader::new("Controls")
            .default_open(false)
            .show(ui, |ui| {
                ui.label(
                    "Left / middle drag: orbit\n\
                     Right drag or Shift + drag: pan\n\
                     Wheel / pinch: zoom\n\
                     W A S D + Q E: fly (Shift = faster)\n\
                     F: frame all   1 2 3: display mode\n\
                     M: point cloud while moving   Ctrl+O: open\n\
                     B: object brush on / off (Esc: off)\n\
                     \u{2003}left drag: paint   Shift + drag: erase\n\
                     \u{2003}[ ] or - +: brush size   Alt + drag: orbit\n\
                     Ctrl+Z: undo painting\n\
                     Touch: one finger orbits (or paints with the brush),\n\
                     \u{2003}two fingers pan, pinch zooms, the pad flies",
                );
            });
    }

    fn scene_section(&mut self, ui: &mut egui::Ui) {
        if self.objects.is_empty() {
            ui.weak("No objects loaded.");
            return;
        }
        let mut remove = None;
        let selected = &mut self.selected;
        egui::Grid::new("objects").num_columns(3).show(ui, |ui| {
            for o in &mut self.objects {
                ui.checkbox(&mut o.visible, "").on_hover_text("Show / hide");
                if ui
                    .selectable_label(*selected == Some(o.id), &o.name)
                    .on_hover_text(format!(
                        "{} splats × {} cop{}",
                        fmt_count(o.asset.len()),
                        fmt_count(o.copy_count()),
                        if o.copy_count() == 1 { "y" } else { "ies" }
                    ))
                    .clicked()
                {
                    *selected = Some(o.id);
                }
                if ui.small_button("Remove").clicked() {
                    remove = Some(o.id);
                }
                ui.end_row();
            }
        });
        if let Some(id) = remove {
            self.objects.retain(|o| o.id != id);
            self.scene_gen += 1;
            if self.selected == Some(id) {
                self.selected = self.objects.last().map(|o| o.id);
            }
        }

        let radius = self.camera.scene_radius.max(1e-3);
        let mut frame_this = None;
        let mut clear_placements = false;
        if let Some(o) = self
            .objects
            .iter_mut()
            .find(|o| Some(o.id) == self.selected)
        {
            ui.separator();
            let kind = match o.asset.kind {
                CloudKind::Gaussian => "Gaussian splats",
                CloudKind::PointCloud => "point cloud",
            };
            ui.label(egui::RichText::new(&o.name).strong());
            ui.weak(format!(
                "{kind} · {} splats · SH degree {}",
                fmt_count(o.asset.len()),
                o.asset.sh_degree
            ));
            for (_, text, url) in self.credits.iter().filter(|c| c.0 == o.id) {
                ui.hyperlink_to(*text, *url);
            }
            if o.asset.level_count() > 1 || !o.asset.skipped_levels.is_empty() {
                let sizes: Vec<String> = o
                    .asset
                    .levels
                    .iter()
                    .zip(o.asset.level_sizes())
                    .map(|(l, n)| format!("L{l} {}", fmt_short(n as usize)))
                    .collect();
                let skipped = if o.asset.skipped_levels.is_empty() {
                    String::new()
                } else {
                    format!(" · finer levels {:?} not loaded", o.asset.skipped_levels)
                };
                ui.weak(format!("Detail levels: {}{skipped}", sizes.join(", ")));
            }
            let mut on = o.fine_distance > 0.0;
            ui.horizontal(|ui| {
                if ui
                    .checkbox(&mut on, "Close-up detail within")
                    .on_hover_text(
                        "Parts of this object this close to the camera get the detail first. \
                         For streamed SOG scenes, the finer levels that were not loaded are \
                         streamed in there, piece by piece, and dropped when you move away.",
                    )
                    .changed()
                {
                    o.fine_distance = if on {
                        (o.local_bounds.radius() * o.transform.scale * 0.1).max(1e-3)
                    } else {
                        0.0
                    };
                }
                if on {
                    ui.add(
                        egui::DragValue::new(&mut o.fine_distance)
                            .speed(radius as f64 * 0.002)
                            .range(1e-3..=1e7)
                            .suffix(" m"),
                    );
                }
            });
            if let Some(stream) = &o.asset.stream {
                let levels: Vec<String> = stream.levels.iter().map(|l| format!("L{l}")).collect();
                ui.weak(format!(
                    "Streamable: {} ({} splats, read from the file when needed)",
                    levels.join(", "),
                    fmt_short(stream.total_splats() as usize)
                ));
            }
            if !o.placements.is_empty() {
                ui.horizontal(|ui| {
                    ui.label(format!(
                        "Copies: {} placed with the brush",
                        fmt_count(o.placements.len())
                    ));
                    if ui
                        .small_button("Clear")
                        .on_hover_text("Back to the grid of copies (Ctrl+Z brings them back)")
                        .clicked()
                    {
                        clear_placements = true;
                    }
                });
            } else {
                ui.horizontal(|ui| {
                    ui.label("Copies");
                    ui.add(
                        egui::DragValue::new(&mut o.copies.count)
                            .range(1..=10_000)
                            .speed(1.0),
                    )
                    .on_hover_text(
                        "Instances of this object on a grid. They share the splat data; \
                         the level of detail and the splat budget keep the frame cost \
                         bounded. The object brush places copies by hand instead.",
                    );
                    for n in [1, 100, 500] {
                        if ui.small_button(n.to_string()).clicked() {
                            o.copies.count = n;
                        }
                    }
                });
            }
            let mut crop_on = o.crop.is_some();
            if ui
                .checkbox(&mut crop_on, "Crop to the main area")
                .on_hover_text(
                    "Draw only the splats inside a box (asset coordinates). Starts around \
                     the bulk of the splats, so sky domes and stray splats of scans go away.",
                )
                .changed()
            {
                o.crop = crop_on.then(|| o.main_area_crop());
            }
            if let Some(c) = &mut o.crop {
                let speed = (c.size().max_element() as f64 * 0.003).max(1e-4);
                for (label, v) in [("Min", &mut c.min), ("Max", &mut c.max)] {
                    ui.horizontal(|ui| {
                        ui.label(label);
                        ui.add(egui::DragValue::new(&mut v.x).speed(speed).prefix("x "));
                        ui.add(egui::DragValue::new(&mut v.y).speed(speed).prefix("y "));
                        ui.add(egui::DragValue::new(&mut v.z).speed(speed).prefix("z "));
                    });
                }
            }
            if o.placements.is_empty() {
                ui.horizontal(|ui| {
                    let mut auto = o.copies.spacing <= 0.0;
                    if ui.checkbox(&mut auto, "Auto spacing").changed() {
                        o.copies.spacing = if auto { 0.0 } else { o.copy_spacing() };
                    }
                    if !auto {
                        ui.add(
                            egui::DragValue::new(&mut o.copies.spacing)
                                .speed(radius as f64 * 0.005)
                                .range(1e-3..=1e7)
                                .suffix(" m"),
                        );
                    } else {
                        ui.weak(format!("{:.1} m", o.copy_spacing()));
                    }
                });
            }
            let up_before = o.transform.up_axis;
            let t = &mut o.transform;
            egui::ComboBox::from_label("Up axis")
                .selected_text(t.up_axis.label())
                .show_ui(ui, |ui| {
                    for a in UpAxis::ALL {
                        ui.selectable_value(&mut t.up_axis, a, a.label());
                    }
                });
            ui.horizontal(|ui| {
                ui.label("Position");
                let speed = radius as f64 * 0.005;
                ui.add(
                    egui::DragValue::new(&mut t.translation.x)
                        .speed(speed)
                        .prefix("x "),
                );
                ui.add(
                    egui::DragValue::new(&mut t.translation.y)
                        .speed(speed)
                        .prefix("y "),
                );
                ui.add(
                    egui::DragValue::new(&mut t.translation.z)
                        .speed(speed)
                        .prefix("z "),
                );
            });
            ui.horizontal(|ui| {
                ui.label("Rotation");
                for (v, p) in [
                    (&mut t.rotation_deg.x, "x "),
                    (&mut t.rotation_deg.y, "y "),
                    (&mut t.rotation_deg.z, "z "),
                ] {
                    ui.add(egui::DragValue::new(v).speed(0.5).prefix(p).suffix("°"));
                }
            });
            ui.horizontal(|ui| {
                ui.label("Scale");
                ui.add(
                    egui::DragValue::new(&mut t.scale)
                        .speed(0.01)
                        .range(0.001..=1000.0),
                );
            });
            let mut frame_clicked = false;
            ui.horizontal(|ui| {
                if ui.button("Reset transform").clicked() {
                    let up = t.up_axis;
                    *t = gs_core::Transform {
                        up_axis: up,
                        ..Default::default()
                    };
                }
                frame_clicked = ui
                    .button("Frame")
                    .on_hover_text("Frame this object and all its copies")
                    .clicked();
            });
            if o.transform.up_axis != up_before {
                // A new up axis stands the object on another side.
                o.update_ground_anchor();
            }
            if frame_clicked {
                frame_this = Some(o.world_bounds());
            }
        }
        if let Some(b) = frame_this {
            self.camera.frame_bounds(&b);
        }
        if clear_placements && let Some(k) = self.selected_index() {
            self.push_undo(k);
            let o = &mut self.objects[k];
            o.placements.clear();
            o.placements_rev += 1;
        }
    }

    fn brush_section(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let has_ground = self
            .brush
            .ground
            .is_some_and(|id| self.objects.iter().any(|o| o.id == id));
        ui.horizontal(|ui| {
            let label = if has_ground {
                "Replace ground"
            } else {
                "Add ground plane"
            };
            if ui
                .button(label)
                .on_hover_text("A flat meadow around the origin to paint copies on")
                .clicked()
            {
                self.add_ground(&ctx);
            }
            ui.add(
                egui::DragValue::new(&mut self.brush.ground_half)
                    .range(10.0..=20_000.0)
                    .speed(5.0)
                    .prefix("± ")
                    .suffix(" m"),
            )
            .on_hover_text("Half its side: ± 1000 m makes 2 × 2 km");
        });
        let choices: Vec<(u64, String)> = self
            .objects
            .iter()
            .filter(|o| Some(o.id) != self.brush.ground)
            .map(|o| (o.id, o.name.clone()))
            .collect();
        if choices.is_empty() {
            ui.weak("Load an object to paint with: a tree, bush, rock, house…");
            return;
        }
        let current = self
            .selected_index()
            .map_or("(pick one)".to_string(), |k| self.objects[k].name.clone());
        ui.horizontal(|ui| {
            ui.label("Paint");
            egui::ComboBox::from_id_salt("brush object")
                .selected_text(current)
                .show_ui(ui, |ui| {
                    for (id, name) in &choices {
                        ui.selectable_value(&mut self.selected, Some(*id), name);
                    }
                });
            ui.toggle_value(&mut self.brush.active, "Brush (B)")
                .on_hover_text(
                    "Left drag paints copies of this object on the ground, Shift + drag \
                     erases them. Alt + drag or the middle button orbits.",
                );
        });
        let Some(k) = self.selected_index() else {
            return;
        };
        let max = self.renderer.max_instances();
        let ground_area = self
            .brush
            .ground
            .and_then(|id| self.objects.iter().find(|o| o.id == id))
            .map(|g| g.world_bounds())
            .filter(|b| b.is_valid())
            .map(|b| b.size().x * b.size().z);
        let o = &mut self.objects[k];
        let defaults = o.default_brush();
        let b = &mut o.brush;
        ui.add(
            egui::Slider::new(&mut b.radius, 0.1..=1000.0)
                .logarithmic(true)
                .text("Radius (m)"),
        );
        ui.add(
            egui::Slider::new(&mut b.spacing, 0.05..=500.0)
                .logarithmic(true)
                .text("Spacing (m)"),
        )
        .on_hover_text("Smallest distance between two painted copies");
        ui.horizontal(|ui| {
            ui.checkbox(&mut b.random_turn, "Random turn")
                .on_hover_text(
                    "Turn each copy at random about the up axis (off for buildings that \
                 should line up)",
                );
            ui.label("Size");
            ui.add(
                egui::DragValue::new(&mut b.scale[0])
                    .range(0.05..=20.0)
                    .speed(0.01),
            );
            ui.label("to");
            ui.add(
                egui::DragValue::new(&mut b.scale[1])
                    .range(0.05..=20.0)
                    .speed(0.01),
            );
        });
        if ui
            .small_button("Fit brush to object")
            .on_hover_text("Spacing and radius from this object's size, sizes back to default")
            .clicked()
        {
            *b = defaults;
        }
        ui.separator();
        let mut scatter = false;
        ui.horizontal(|ui| {
            scatter = ui
                .button("Scatter")
                .on_hover_text(
                    "Replace this object's copies with this many, spread evenly over the \
                     ground plane (Ctrl+Z undoes)",
                )
                .clicked();
            ui.add(
                egui::DragValue::new(&mut self.brush.scatter_count)
                    .range(1..=max)
                    .speed(100.0),
            );
            for (n, label) in [(1_000, "1k"), (10_000, "10k"), (100_000, "100k")] {
                if ui.small_button(label).clicked() {
                    self.brush.scatter_count = n;
                }
            }
        });
        ui.checkbox(&mut self.brush.clearings, "Woods with clearings")
            .on_hover_text(
                "Leave meadows and glades, and thin the copies out towards their \
                 edges, instead of covering the ground evenly",
            );
        if let Some(area) = ground_area {
            let apart = (area / self.brush.scatter_count.max(1) as f32).sqrt();
            let what = if self.brush.clearings {
                "closer in the woods"
            } else {
                "over the ground"
            };
            ui.weak(format!("about {apart:.1} m apart on average, {what}"));
        }
        let mut clear = false;
        let mut undo = false;
        ui.horizontal(|ui| {
            clear = ui
                .add_enabled(!o.placements.is_empty(), egui::Button::new("Clear copies"))
                .clicked();
            undo = ui
                .add_enabled(
                    !self.brush.undo.is_empty(),
                    egui::Button::new("Undo (Ctrl+Z)"),
                )
                .clicked();
        });
        ui.weak(format!(
            "{} painted cop{} of {}",
            fmt_count(o.placements.len()),
            if o.placements.len() == 1 { "y" } else { "ies" },
            o.name
        ));
        if scatter {
            self.scatter(k);
        }
        if clear {
            self.push_undo(k);
            let o = &mut self.objects[k];
            o.placements.clear();
            o.placements_rev += 1;
        }
        if undo {
            self.undo_placements();
        }
    }

    fn display_section(&mut self, ui: &mut egui::Ui) {
        for (m, key) in DisplayMode::ALL.into_iter().zip(["1", "2", "3"]) {
            ui.radio_value(
                &mut self.settings.mode,
                m,
                format!("{}  ({key})", m.label()),
            );
        }
        ui.add_space(4.0);
        ui.checkbox(&mut self.motion.enabled, "Point cloud while moving (M)")
            .on_hover_text(
                "While the camera moves, draw a cheap mode that needs no sorting; \
                 switch back to splats the moment it stops and the sort is ready.",
            );
        ui.add_enabled_ui(self.motion.enabled, |ui| {
            egui::ComboBox::from_label("While moving")
                .selected_text(self.motion.mode.label())
                .show_ui(ui, |ui| {
                    for m in [DisplayMode::Points, DisplayMode::Solid] {
                        ui.selectable_value(&mut self.motion.mode, m, m.label());
                    }
                });
        });
        ui.checkbox(&mut self.light_motion, "Lighter detail while moving")
            .on_hover_text(
                "While the camera moves, draw fewer splats so the frame rate stays near the \
                 target; the full detail comes back as soon as it stops.",
            );
        ui.add_enabled_ui(self.light_motion, |ui| {
            ui.add(
                egui::Slider::new(&mut self.motion_fps, 15.0..=120.0)
                    .text("Target FPS while moving"),
            );
        });
        ui.checkbox(&mut self.camera.smooth, "Smooth camera")
            .on_hover_text("Orbit, pan, zoom and flying glide to a stop instead of jumping");
        let mut ms = self.motion.settle.as_millis() as u32;
        if ui
            .add(egui::Slider::new(&mut ms, 0..=600).text("Settle delay (ms)"))
            .on_hover_text("How long the camera must be still before it counts as stopped")
            .changed()
        {
            self.motion.settle = Duration::from_millis(ms as u64);
        }
        ui.add_space(4.0);
        ui.add(
            egui::Slider::new(&mut self.settings.point_size, 1.0..=20.0).text("Point size (px)"),
        );
        ui.add(
            egui::Slider::new(&mut self.settings.point_min_opacity, 0.0..=1.0)
                .text("Point opacity threshold"),
        )
        .on_hover_text("Faint splats are skipped in the point and solid modes");
        ui.add(
            egui::Slider::new(&mut self.settings.solid_scale, 0.1..=1.0).text("Solid core size"),
        );

        ui.add_space(6.0);
        ui.label(egui::RichText::new("Level of detail").strong());
        let max = self.renderer.max_draw_entries().clamp(250_000, 16_000_000);
        ui.add(
            egui::Slider::new(&mut self.budget, 100_000..=max)
                .logarithmic(true)
                .text("Splat budget")
                .custom_formatter(|v, _| fmt_short(v as usize)),
        )
        .on_hover_text(
            "Most splats drawn for the still image, all objects and copies together. \
             Near parts get the detail first; far copies are thinned. While the camera \
             moves, a share of it is used to keep the frame rate (see Display).",
        );
        ui.add(
            egui::Slider::new(&mut self.detail, 0.02..=4.0)
                .logarithmic(true)
                .text("Detail"),
        )
        .on_hover_text(
            "Splats wanted per pixel of screen area. The budget can lower it; \
             lower values draw coarser levels sooner.",
        );
        ui.add(egui::Slider::new(&mut self.near_priority, 0.0..=2.0).text("Close-up priority"))
            .on_hover_text(
                "Parts of an object within its close-up distance get the detail first, the more \
             the closer they are; the far background is thinned first when the budget is \
             tight. 0 = every part alike.",
            );
        ui.checkbox(&mut self.settings.lod_colors, "Colour by detail level")
            .on_hover_text(
                "By the level numbers in the file: red = L0 (finest), then orange, yellow, \
                 green, blue. Streamed detail shows as the finer colours.",
            );
        let mut load = self.sog.max_splats;
        egui::ComboBox::from_label("Load SOG scenes up to")
            .selected_text(fmt_short(load))
            .show_ui(ui, |ui| {
                for n in [2_500_000, 5_000_000, 10_000_000, 20_000_000, 40_000_000] {
                    ui.selectable_value(&mut load, n, fmt_short(n));
                }
            })
            .response
            .on_hover_text(
                "Streamed SOG (lod-meta.json) scenes: finer levels are loaded only while \
                 the total stays under this. Applies to the next file you open.",
            );
        self.sog.max_splats = load;
        let mut pool = self.stream_pool_records;
        let label = |n: u32| {
            if n == 0 {
                "off".to_string()
            } else {
                format!("{} splats", fmt_short(n as usize))
            }
        };
        egui::ComboBox::from_label("Streaming room")
            .selected_text(label(pool))
            .show_ui(ui, |ui| {
                for n in [0, 500_000, 1_000_000, 2_000_000, 4_000_000] {
                    ui.selectable_value(&mut pool, n, label(n));
                }
            })
            .response
            .on_hover_text(
                "GPU memory kept for the finer levels streamed in near the camera \
                 (40 bytes per splat, plus the same in RAM). Changing it uploads the \
                 scene again.",
            );
        if pool != self.stream_pool_records {
            self.stream_pool_records = pool;
            self.scene_gen += 1;
        }
    }

    fn look_section(&mut self, ui: &mut egui::Ui) {
        egui::ComboBox::from_label("Gaussian mode")
            .selected_text(self.settings.gaussian.label())
            .show_ui(ui, |ui| {
                for g in GaussianMode::ALL {
                    ui.selectable_value(&mut self.settings.gaussian, g, g.label());
                }
            })
            .response
            .on_hover_text(
                "Soft: plain falloff, every splat drawn.\n\
                 Defined (v2.15): + PlayCanvas 2 px minimum-size discard.\n\
                 PlayCanvas exact: + normalised falloff and 1/255 alpha clip.",
            );
        ui.checkbox(&mut self.settings.web_exact_tones, "Web-exact tones")
            .on_hover_text(
                "Blend in display (sRGB) space like SuperSplat and WebGL viewers. \
                 Off = classic linear-light blending.",
            );
        ui.checkbox(&mut self.settings.use_sh, "View-dependent colour (SH)");
        let (gpu_deg, file_deg) = self
            .scene_info
            .map(|i| (i.sh_degree, i.sh_degree_in_files))
            .unwrap_or((0, 0));
        ui.add_enabled_ui(self.settings.use_sh, |ui| {
            ui.add(
                egui::Slider::new(&mut self.settings.max_sh_degree, 0..=3).text("Max SH degree"),
            );
        });
        if gpu_deg < file_deg {
            ui.colored_label(
                ui.visuals().warn_fg_color,
                format!("SH reduced to degree {gpu_deg} (from {file_deg}) to fit GPU memory"),
            );
        }
        ui.checkbox(&mut self.settings.antialias_compensation, "AA compensation")
            .on_hover_text("Mip-Splatting style opacity compensation for the 0.3 px blur");
    }

    fn shape_section(&mut self, ui: &mut egui::Ui) {
        ui.add(egui::Slider::new(&mut self.settings.splat_scale, 0.1..=3.0).text("Splat scale"));
        ui.add(egui::Slider::new(&mut self.settings.sharpness, 0.5..=4.0).text("Sharpness"));
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.despike_on, "De-spike");
            ui.add_enabled(
                self.despike_on,
                egui::Slider::new(&mut self.despike_value, 1.5..=20.0).text("max stretch"),
            )
            .on_hover_text(
                "Limits needle-shaped splats: longest axis <= this x median axis. \
                 Lower removes more spikes.",
            );
        });
        ui.add(
            egui::Slider::new(&mut self.settings.max_splat_size, 0.0..=4.0)
                .text("Max splat size (0 = off)"),
        );
        ui.add(
            egui::Slider::new(&mut self.settings.opacity_cutoff, 0.0..=1.0).text("Opacity cutoff"),
        );
        ui.add(
            egui::Slider::new(&mut self.settings.density, 0.01..=1.0)
                .text("Density")
                .custom_formatter(|v, _| format!("{:.0}%", v * 100.0)),
        )
        .on_hover_text("Draw a fraction of the splats (fast preview of heavy scenes)");
        if ui.button("Reset shape settings").clicked() {
            let d = RenderSettings::default();
            self.settings.splat_scale = d.splat_scale;
            self.settings.sharpness = d.sharpness;
            self.settings.max_splat_size = d.max_splat_size;
            self.settings.opacity_cutoff = d.opacity_cutoff;
            self.settings.density = d.density;
            self.despike_on = true;
            self.despike_value = 4.0;
        }
    }

    fn image_section(&mut self, ui: &mut egui::Ui) {
        let label = |s: f32| {
            if s > 0.0 {
                format!("{:.0}%", s * 100.0)
            } else {
                "Auto".to_string()
            }
        };
        egui::ComboBox::from_label("Resolution")
            .selected_text(label(self.render_scale))
            .show_ui(ui, |ui| {
                for s in [0.0, 1.0, 0.75, 0.5] {
                    ui.selectable_value(&mut self.render_scale, s, label(s));
                }
            })
            .response
            .on_hover_text(
                "Share of the screen's pixels the splats are drawn at (then scaled up). \
                 Auto draws everything on computers and keeps phones, whose screens are \
                 very dense, under about 1.5 megapixels.",
            );
        ui.weak(format!(
            "Drawing {} × {} pixels",
            self.render_size[0], self.render_size[1]
        ));
        ui.add(egui::Slider::new(&mut self.settings.exposure, -3.0..=3.0).text("Exposure (EV)"));
        ui.horizontal(|ui| {
            ui.label("Background");
            let mut c = self.settings.background.map(|v| (v * 255.0).round() as u8);
            if ui.color_edit_button_srgb(&mut c).changed() {
                self.settings.background = c.map(|v| v as f32 / 255.0);
            }
        });
        #[cfg(not(target_arch = "wasm32"))]
        if ui.button("Save screenshot…").clicked() {
            self.save_screenshot();
        }
    }

    fn camera_section(&mut self, ui: &mut egui::Ui) {
        ui.add(
            egui::Slider::new(&mut self.camera.fov_y_deg, 20.0..=100.0).text("Field of view (°)"),
        );
        ui.add(
            egui::Slider::new(&mut self.fly_speed, 0.05..=10.0)
                .logarithmic(true)
                .text("Fly speed"),
        );
        ui.horizontal(|ui| {
            if ui.button("Frame all (F)").clicked() {
                self.frame_all();
            }
            if ui.button("Reset view").clicked() {
                let home = OrbitCamera::default().pose;
                self.camera.look_from(home.yaw, home.pitch);
                self.frame_all();
            }
        });
        // The view as text, for `--view` / `?view=` (to come back to it or share it).
        let text = self.view_values().map(|x| format!("{x:.3}")).join(",");
        ui.horizontal(|ui| {
            ui.weak(format!("View: {text}"))
                .on_hover_text("Orbit centre x, y, z, distance, yaw and pitch (degrees)");
            if ui
                .small_button("Copy")
                .on_hover_text("Copy for --view on the command line or ?view= in the page URL")
                .clicked()
            {
                ui.ctx().copy_text(text.clone());
            }
        });
    }

    fn stats_section(&mut self, ui: &mut egui::Ui) {
        ui.label(format!("GPU: {}", self.adapter));
        let fps_window: Vec<f32> = self.frame_times.iter().copied().collect();
        if fps_window.len() >= 5 {
            let avg = fps_window.iter().sum::<f32>() / fps_window.len() as f32;
            ui.label(format!(
                "Frame: {:.1} ms ({:.0} FPS)",
                avg * 1000.0,
                1.0 / avg.max(1e-6)
            ));
        } else {
            ui.label("Frame: idle (redraws only on change)");
        }
        ui.checkbox(&mut self.continuous, "Redraw continuously (benchmark)");
        if let Some(info) = self.scene_info {
            let copies: usize = self
                .objects
                .iter()
                .filter(|o| o.visible)
                .map(|o| o.copy_count())
                .sum();
            ui.label(format!(
                "Scene: {} objects · {} copies · {} splats stored",
                self.objects.len(),
                fmt_count(copies),
                fmt_count(info.splats as usize)
            ));
            if self.instances_cut {
                ui.colored_label(
                    ui.visuals().warn_fg_color,
                    format!(
                        "Only the first {} copies are drawn (GPU limit)",
                        fmt_count(self.instances.len())
                    ),
                );
            }
            ui.label(format!(
                "GPU memory: {:.0} MB · SH degree {}",
                info.gpu_bytes as f64 / 1_048_576.0,
                info.sh_degree
            ));
        }
        ui.label(format!(
            "Drawing: {} · {} instances",
            self.shown_mode.label(),
            fmt_count(self.drawn as usize)
        ));
        if self.light_motion {
            ui.weak(format!(
                "While moving: {:.0}% of the budget",
                self.motion_share * 100.0
            ));
        }
        let s = self.list_stats;
        ui.label(format!(
            "LOD + sort: {:.1} ms · {} splats · detail {:.2}",
            self.sort_time.as_secs_f64() * 1000.0,
            fmt_count(s.splats as usize),
            s.detail
        ));
        ui.label(format!(
            "Copies in view: {} of {} · {} tree nodes",
            s.instances_in_view, s.instances, s.nodes
        ));
        // Stats are per level as numbered in the files (L0 = finest).
        let levels = self
            .draw_assets
            .iter()
            .flat_map(|a| {
                let streamed = a.stream.iter().flat_map(|s| s.levels.iter());
                a.levels.iter().chain(streamed).copied()
            })
            .max()
            .map_or(1, |l| l as usize + 1)
            .min(8);
        if levels > 1 || s.thinned > 0 {
            let per: Vec<String> = s.per_level[..levels]
                .iter()
                .map(|&n| fmt_short(n as usize))
                .collect();
            ui.label(format!(
                "Per level (L0 first): {} · thinned {}",
                per.join(" / "),
                fmt_short(s.thinned as usize)
            ));
        }
        if let Some(st) = self.streamer.as_ref().map(|st| st.stats()) {
            let mb =
                |blocks: u32| blocks as f64 * gs_core::stream::BLOCK as f64 * 40.0 / 1_048_576.0;
            let loading = if st.queued > 0 {
                format!(" · loading {} chunk(s)", st.queued)
            } else {
                String::new()
            };
            ui.label(format!(
                "Streamed: {} pieces · {} splats · {:.0} of {:.0} MB{loading}",
                st.pool.runs,
                fmt_short(st.pool.splats as usize),
                mb(st.pool.blocks_used),
                mb(st.pool.blocks)
            ));
            ui.label(format!(
                "Streamed drawn: {} · pieces wanted {} ({} still coarser: loading or no room)",
                fmt_short(s.streamed as usize),
                s.stream_wanted,
                s.stream_missing
            ));
            if st.chunks_decoded > 0 {
                ui.weak(format!(
                    "Chunks decoded: {} ({:.0} ms each on average)",
                    st.chunks_decoded,
                    st.decode_time.as_secs_f64() * 1000.0 / st.chunks_decoded as f64
                ));
            }
            if let Some(e) = &st.last_error {
                ui.colored_label(egui::Color32::from_rgb(230, 120, 80), e);
            }
        }
    }
}

impl eframe::App for ViewerApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32();
        self.last_frame = now;
        // Only frames that follow each other closely say anything about FPS.
        if dt < 0.25 {
            self.frame_times.push_back(dt);
            if self.frame_times.len() > 60 {
                self.frame_times.pop_front();
            }
        } else {
            self.frame_times.clear();
        }

        let ctx = ui.ctx().clone();
        let screen = ctx.content_rect();
        self.compact = screen.width() < 640.0;
        if !self.layout_done {
            // Phone-sized screens start with the whole view; Menu opens the panel.
            self.layout_done = true;
            self.show_panel = screen.width() >= 640.0;
            if self.touch {
                touch_style(&ctx);
            }
        }
        if !self.touch && ui.input(|i| i.any_touches()) {
            self.touch = true;
            touch_style(&ctx);
        }
        self.poll_loads(&ctx);
        self.handle_shortcuts(&ctx);

        if self.show_panel {
            egui::Panel::left("controls")
                .resizable(true)
                .default_size(320.0f32.min(screen.width() * 0.88))
                .show(ui, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| self.side_panel(ui));
                });
        }
        egui::CentralPanel::no_frame().show(ui, |ui| self.viewport(ui, dt.min(0.1)));
    }
}

/// A button of the fly pad: label, direction (as W A S D, E Q) and tooltip.
type PadButton = (&'static str, Vec3, &'static str);

/// Bigger buttons, sliders and gaps for fingers.
fn touch_style(ctx: &egui::Context) {
    ctx.all_styles_mut(|s| {
        s.spacing.interact_size.y = s.spacing.interact_size.y.max(30.0);
        s.spacing.button_padding = egui::vec2(10.0, 6.0);
        s.spacing.item_spacing = egui::vec2(8.0, 7.0);
        s.spacing.slider_width = s.spacing.slider_width.max(150.0);
    });
}

/// Where the Forest demo's tree is: `demo/` next to the app (release
/// downloads), or `assets/demo/` in the repository.
#[cfg(not(target_arch = "wasm32"))]
fn forest_tree_path() -> Option<PathBuf> {
    let mut places = Vec::new();
    if let Some(dir) = std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(Path::to_path_buf))
    {
        places.push(dir.join("demo").join(FOREST_TREE));
    }
    places.push(Path::new("assets").join("demo").join(FOREST_TREE));
    places.push(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../assets/demo")
            .join(FOREST_TREE),
    );
    places.into_iter().find(|p| p.is_file())
}

/// 1.5M, 250k, 999.
fn fmt_short(n: usize) -> String {
    if n >= 1_000_000 {
        let m = n as f64 / 1e6;
        if m >= 10.0 || (m - m.round()).abs() < 0.05 {
            format!("{:.0}M", m)
        } else {
            format!("{:.1}M", m)
        }
    } else if n >= 1_000 {
        format!("{}k", n / 1000)
    } else {
        n.to_string()
    }
}

fn fmt_count(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

#[cfg(not(target_arch = "wasm32"))]
fn write_png(path: &Path, w: u32, h: u32, rgba: &[u8]) -> anyhow::Result<()> {
    let file = std::fs::File::create(path)?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()?.write_image_data(rgba)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::fmt_count;

    #[test]
    fn counts_get_thousands_separators() {
        assert_eq!(fmt_count(0), "0");
        assert_eq!(fmt_count(999), "999");
        assert_eq!(fmt_count(1000), "1,000");
        assert_eq!(fmt_count(899_123), "899,123");
        assert_eq!(fmt_count(12_345_678), "12,345,678");
    }
}
