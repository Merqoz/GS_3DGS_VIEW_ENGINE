//! The viewer application: scene management, UI, input, sorting and the
//! "point cloud while moving" switch.

use std::collections::VecDeque;
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{self, Receiver};

use web_time::{Duration, Instant};

use eframe::{egui, egui_wgpu, wgpu};
use glam::Vec3;
use gs_core::sort::{ObjectDepth, SortJob, SortParams, SortScene, SortWorker};
use gs_core::{Aabb, CloudKind, SceneObject, SplatCloud, UpAxis};
use gs_render::{
    DisplayMode, FrameInput, GaussianMode, ObjectInput, RenderSettings, Renderer, SceneInfo,
};

use crate::StartItem;
use crate::camera::OrbitCamera;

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

type LoadFn = Box<dyn FnOnce(&dyn Fn(f32)) -> Result<SplatCloud, String> + Send>;

/// A file being loaded (or a scene being generated).
struct LoadJob {
    name: String,
    up_axis: UpAxis,
    progress: Arc<AtomicU32>,
    state: LoadState,
}

enum LoadState {
    /// Running on a background thread.
    #[cfg(not(target_arch = "wasm32"))]
    Running(Receiver<Result<SplatCloud, String>>),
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
    fn poll(&mut self) -> Option<Result<SplatCloud, String>> {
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

/// Everything the draw order depends on. When this changes, a new sort is needed.
#[derive(Clone, PartialEq)]
struct SortKey {
    scene_gen: u64,
    view: [f32; 16],
    objects: Vec<([f32; 16], bool)>,
    params: SortParams,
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

    sort_scene: Arc<SortScene>,
    sorter: SortWorker,
    next_job: u64,
    in_flight: Option<(u64, SortKey)>,
    /// The key the uploaded draw order was computed for.
    sorted: Option<SortKey>,
    sort_time: Duration,
    sorted_count: usize,
    last_key: Option<SortKey>,

    camera: OrbitCamera,
    fly_speed: f32,
    settings: RenderSettings,
    despike_on: bool,
    despike_value: f32,
    motion: MotionSwitch,
    last_motion: Instant,
    shown_mode: DisplayMode,
    drawn: u32,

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
        let sorter = SortWorker::spawn(move || ctx.request_repaint());
        #[cfg(target_arch = "wasm32")]
        let incoming = mpsc::channel();
        #[cfg(target_arch = "wasm32")]
        let file_picker = crate::web::FilePicker::new(cc.egui_ctx.clone(), incoming.0.clone());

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
            sort_scene: Arc::new(SortScene::default()),
            sorter,
            next_job: 1,
            in_flight: None,
            sorted: None,
            sort_time: Duration::ZERO,
            sorted_count: 0,
            last_key: None,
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
            }
        }
        Ok(app)
    }

    fn load_demo(&mut self, ctx: &egui::Context) {
        self.start_job(
            ctx,
            "Demo scene".into(),
            UpAxis::PosY,
            Box::new(|_| Ok(gs_core::synthetic::demo_scene())),
        );
    }

    fn load_terrain(&mut self, ctx: &egui::Context, n: usize) {
        self.start_job(
            ctx,
            format!("Terrain ({})", fmt_count(n)),
            UpAxis::PosY,
            Box::new(move |_| Ok(gs_core::synthetic::terrain(n))),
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
        });
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn load_file(&mut self, ctx: &egui::Context, path: PathBuf) {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());
        self.start_job(
            ctx,
            name,
            UpAxis::NegY,
            Box::new(move |progress| {
                gs_core::load_path(&path, progress).map_err(|e| format!("{}: {e}", path.display()))
            }),
        );
    }

    /// Parses a file the browser has read.
    #[cfg(target_arch = "wasm32")]
    fn load_bytes(&mut self, ctx: &egui::Context, name: String, bytes: Vec<u8>) {
        let file_name = name.clone();
        self.start_job(
            ctx,
            name,
            UpAxis::NegY,
            Box::new(move |progress| {
                gs_core::load_bytes(&file_name, &bytes, progress)
                    .map_err(|e| format!("{file_name}: {e}"))
            }),
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn open_dialog(&mut self, ctx: &egui::Context) {
        if let Some(paths) = rfd::FileDialog::new()
            .add_filter("Splats and point clouds", &["ply", "splat"])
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
            match bytes {
                Ok(bytes) => self.load_bytes(ctx, name, bytes),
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
                Ok(cloud) if cloud.is_empty() => {
                    self.message(format!("{}: the file contains no splats", job.name))
                }
                Ok(cloud) => self.add_object(job.name, job.up_axis, cloud),
                Err(e) => self.message(e),
            }
        }
    }

    fn add_object(&mut self, name: String, up_axis: UpAxis, cloud: SplatCloud) {
        let mut object = SceneObject::new(self.next_id, name, Arc::new(cloud));
        object.transform.up_axis = up_axis;
        self.next_id += 1;
        let first = self.objects.is_empty();
        self.selected = Some(object.id);
        self.objects.push(object);
        self.scene_gen += 1;
        if first {
            self.frame_all();
        }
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
        let clouds: Vec<&SplatCloud> = self.objects.iter().map(|o| o.cloud.as_ref()).collect();
        match self.renderer.upload_scene(&clouds) {
            Ok(info) => self.scene_info = Some(info),
            Err(e) => {
                self.scene_info = None;
                self.message(e.to_string());
            }
        }
        self.sort_scene = Arc::new(SortScene::new(
            self.objects.iter().map(|o| o.cloud.clone()).collect(),
        ));
        self.uploaded_gen = self.scene_gen;
        self.sorted = None;
        self.sorted_count = 0;
    }

    fn sort_key(&self, frame: &FrameInput, objects: &[ObjectInput]) -> SortKey {
        SortKey {
            scene_gen: self.scene_gen,
            view: frame.view.to_cols_array(),
            objects: objects
                .iter()
                .map(|o| (o.model.to_cols_array(), o.visible))
                .collect(),
            params: SortParams {
                min_opacity: self.settings.opacity_cutoff,
                density: self.settings.density,
                near: frame.near,
            },
        }
    }

    fn poll_sort(&mut self) {
        if let Some(out) = self.sorter.poll()
            && let Some((id, key)) = self.in_flight.take()
            && id == out.id
            && key.scene_gen == self.uploaded_gen
        {
            self.renderer.upload_order(&out.indices);
            self.sorted_count = out.indices.len();
            self.sorted = Some(key);
            self.sort_time = out.elapsed;
        }
    }

    fn submit_sort(&mut self, key: &SortKey, frame: &FrameInput, objects: &[ObjectInput]) {
        let id = self.next_job;
        let job = SortJob {
            id,
            scene: self.sort_scene.clone(),
            objects: objects
                .iter()
                .enumerate()
                .map(|(k, o)| ObjectDepth {
                    object: k,
                    depth_row: frame.depth_row(&o.model),
                    visible: o.visible,
                })
                .collect(),
            params: key.params,
        };
        if self.sorter.submit(job) {
            self.next_job += 1;
            self.in_flight = Some((id, key.clone()));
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

        let dropped: Vec<egui::DroppedFileHandle> = ctx.input(|i| i.raw.dropped_files.clone());
        for f in dropped {
            #[cfg(not(target_arch = "wasm32"))]
            self.load_file(ctx, f.path().to_path_buf());
            #[cfg(target_arch = "wasm32")]
            crate::web::read_dropped(&f, ctx, &self.incoming.0);
        }
    }

    /// Returns true while the user is actively steering the camera.
    fn handle_camera_input(
        &mut self,
        ui: &egui::Ui,
        response: &egui::Response,
        rect: egui::Rect,
        dt: f32,
    ) -> bool {
        let shift = ui.input(|i| i.modifiers.shift);
        let d = response.drag_delta();
        let mut active = false;
        if response.dragged_by(egui::PointerButton::Primary)
            || response.dragged_by(egui::PointerButton::Middle)
        {
            if shift {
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
        if !ui.ctx().egui_wants_keyboard_input() {
            let dir = ui.input(|i| {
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
            });
            if dir != Vec3::ZERO {
                // Speed follows the orbit distance: slow up close, fast when zoomed out.
                let boost = if shift { 4.0 } else { 1.0 };
                let reach = self.camera.distance.max(self.camera.scene_radius * 1e-3);
                let speed = reach * 0.6 * self.fly_speed * boost;
                self.camera.fly(dir.normalize(), dt, speed);
                active = true;
            }
        }
        active
    }

    // ------------------------------------------------------------- viewport --

    fn viewport(&mut self, ui: &mut egui::Ui, dt: f32) {
        let (rect, response) =
            ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());
        let steering = self.handle_camera_input(ui, &response, rect, dt);

        if self.uploaded_gen != self.scene_gen {
            self.upload_scene();
        }

        let ppp = ui.ctx().pixels_per_point();
        let size = [
            (rect.width() * ppp).round().max(1.0) as u32,
            (rect.height() * ppp).round().max(1.0) as u32,
        ];
        let frame = self.camera.frame_input(size);
        let objects: Vec<ObjectInput> = self
            .objects
            .iter()
            .map(|o| ObjectInput {
                model: o.transform.matrix(),
                visible: o.visible,
            })
            .collect();

        // Motion detection: anything that changes the draw order counts.
        let key = self.sort_key(&frame, &objects);
        if steering || self.last_key.as_ref() != Some(&key) {
            self.last_motion = Instant::now();
        }
        self.last_key = Some(key.clone());
        let moving = self.last_motion.elapsed() < self.motion.settle;

        self.poll_sort();
        // While the motion switch shows points, skip sorting (saves CPU on laptops).
        let wants_sort = self.settings.mode.needs_sort() && !(self.motion.enabled && moving);
        let in_flight_matches = self.in_flight.as_ref().is_some_and(|(_, k)| *k == key);
        if wants_sort
            && self.sorted.as_ref() != Some(&key)
            && !in_flight_matches
            && !self.sorter.is_busy()
            && !self.objects.is_empty()
        {
            self.submit_sort(&key, &frame, &objects);
        }
        let sorted_now = self.sorted.as_ref() == Some(&key);

        let mode = if self.settings.mode == DisplayMode::Splats
            && self.motion.enabled
            && (moving || !sorted_now)
        {
            self.motion.mode
        } else {
            self.settings.mode
        };
        let settings = self.effective_settings(mode);
        let stats = self.renderer.render(&frame, &settings, &objects);
        self.shown_mode = mode;
        self.drawn = stats.instances;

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
        self.viewport_overlays(ui, rect, mode);

        let waiting_for_sort = wants_sort && !sorted_now;
        if moving
            || waiting_for_sort
            || self.sorter.is_busy()
            || !self.loads.is_empty()
            || self.continuous
        {
            ui.ctx().request_repaint();
        }
    }

    fn viewport_overlays(&self, ui: &egui::Ui, rect: egui::Rect, mode: DisplayMode) {
        let painter = ui.painter_at(rect);
        let text_color = egui::Color32::from_gray(200);
        if self.objects.is_empty() && self.loads.is_empty() {
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "Drop .ply or .splat files here\nor use Open… / Demo scene in the panel",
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
                rect.left_top() + egui::vec2(10.0, 10.0),
                egui::Align2::LEFT_TOP,
                format!("{} (moving)", mode.label()),
                egui::FontId::proportional(14.0),
                text_color,
            );
        }
    }

    // ---------------------------------------------------------------- panel --

    fn side_panel(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        ui.add_space(4.0);
        ui.heading("GS 3DGS View Engine");
        ui.horizontal_wrapped(|ui| {
            if ui
                .button("Open…")
                .on_hover_text("Ctrl+O, or drop files on the view")
                .clicked()
            {
                self.open_dialog(&ctx);
            }
            if ui.button("Demo scene").clicked() {
                self.load_demo(&ctx);
            }
            if ui
                .button("1M terrain")
                .on_hover_text("Generated 1,000,000-splat landscape for performance tests")
                .clicked()
            {
                self.load_terrain(&ctx, 1_000_000);
            }
        });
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
                     M: point cloud while moving   Ctrl+O: open",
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
                    .on_hover_text(format!("{} splats", fmt_count(o.cloud.len())))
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
        if let Some(o) = self
            .objects
            .iter_mut()
            .find(|o| Some(o.id) == self.selected)
        {
            ui.separator();
            let kind = match o.cloud.kind {
                CloudKind::Gaussian => "Gaussian splats",
                CloudKind::PointCloud => "point cloud",
            };
            ui.label(egui::RichText::new(&o.name).strong());
            ui.weak(format!(
                "{kind} · {} splats · SH degree {}",
                fmt_count(o.cloud.len()),
                o.cloud.sh_degree
            ));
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
                frame_clicked = ui.button("Frame").clicked();
            });
            if frame_clicked {
                frame_this = Some(o.world_bounds());
            }
        }
        if let Some(b) = frame_this {
            self.camera.frame_bounds(&b);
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
            let mut ms = self.motion.settle.as_millis() as u32;
            if ui
                .add(egui::Slider::new(&mut ms, 0..=600).text("Settle delay (ms)"))
                .changed()
            {
                self.motion.settle = Duration::from_millis(ms as u64);
            }
        });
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
                let fov = self.camera.fov_y_deg;
                self.camera = OrbitCamera {
                    fov_y_deg: fov,
                    ..Default::default()
                };
                self.frame_all();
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
            ui.label(format!(
                "Scene: {} objects · {} splats",
                info.objects,
                fmt_count(info.splats as usize)
            ));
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
        ui.label(format!(
            "Sort: {:.1} ms · {} splats in order",
            self.sort_time.as_secs_f64() * 1000.0,
            fmt_count(self.sorted_count)
        ));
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
        self.poll_loads(&ctx);
        self.handle_shortcuts(&ctx);

        egui::Panel::left("controls")
            .resizable(true)
            .default_size(320.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| self.side_panel(ui));
            });
        egui::CentralPanel::no_frame().show(ui, |ui| self.viewport(ui, dt.min(0.1)));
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
