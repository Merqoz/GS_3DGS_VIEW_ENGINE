//! Golden-image tests: render tiny known scenes on a real GPU device and check
//! pixel values against the maths. This is the Blender addon's calibration
//! self-test, automated. On machines without any GPU adapter the tests print a
//! note and pass; CI installs a software Vulkan driver (lavapipe) so they run.

use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use glam::{Mat4, Quat, Vec3};
use gs_core::lod::{DrawList, Instance, LodBuilder, LodParams};
use gs_core::record::NO_SH;
use gs_core::stream::{BLOCK, PoolWrite};
use gs_core::{CloudKind, SplatAsset, SplatCloud, UpAxis};
use gs_render::headless::{self, Headless};
use gs_render::{
    DisplayMode, FrameInput, GaussianMode, InstanceInput, RenderSettings, Renderer,
    StreamPoolRequest,
};

/// The GPU shared by all tests, plus a lock so they take turns. Software
/// drivers (lavapipe in CI) have crashed when several test threads created
/// devices and rendered at the same time.
struct Gpu {
    _turn: MutexGuard<'static, ()>,
    headless: &'static Headless,
}

impl std::ops::Deref for Gpu {
    type Target = Headless;
    fn deref(&self) -> &Headless {
        self.headless
    }
}

fn gpu() -> Option<Gpu> {
    static DEVICE: OnceLock<Option<Headless>> = OnceLock::new();
    static TURN: Mutex<()> = Mutex::new(());
    let turn = TURN.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let device = DEVICE.get_or_init(|| {
        let h = headless::create_device();
        match &h {
            Some(h) => eprintln!(
                "GPU: {} ({:?})",
                h.adapter_info.name, h.adapter_info.backend
            ),
            None => eprintln!("no GPU adapter found; skipping golden-image tests"),
        }
        h
    });
    device.as_ref().map(|headless| Gpu {
        _turn: turn,
        headless,
    })
}

struct Splat {
    pos: Vec3,
    scale: Vec3,
    rot: Quat,
    color: Vec3,
    opacity: f32,
    sh1: [f32; 9],
}

impl Splat {
    fn new(pos: Vec3, sigma: f32, color: Vec3, opacity: f32) -> Self {
        Self {
            pos,
            scale: Vec3::splat(sigma),
            rot: Quat::IDENTITY,
            color,
            opacity,
            sh1: [0.0; 9],
        }
    }
}

fn cloud(splats: &[Splat]) -> SplatCloud {
    let mut c = SplatCloud {
        kind: CloudKind::Gaussian,
        sh_degree: 1,
        ..Default::default()
    };
    for s in splats {
        c.positions.push(s.pos.to_array());
        c.log_scales.push(s.scale.to_array().map(f32::ln));
        c.rotations.push([s.rot.w, s.rot.x, s.rot.y, s.rot.z]);
        c.colors.push(s.color.to_array());
        c.opacities.push(s.opacity);
        c.sh_rest.extend_from_slice(&s.sh1);
    }
    c.validate().unwrap();
    c
}

struct Image {
    w: u32,
    px: Vec<u8>,
}

impl Image {
    fn at(&self, x: u32, y: u32) -> [u8; 3] {
        let i = ((y * self.w + x) * 4) as usize;
        [self.px[i], self.px[i + 1], self.px[i + 2]]
    }
}

/// Renders `c` (placed with `model`) from `eye` towards the origin.
fn render(
    gpu: &Headless,
    c: &SplatCloud,
    model: Mat4,
    eye: Vec3,
    size: u32,
    settings: &RenderSettings,
) -> Image {
    render_paged(gpu, c, model, eye, size, settings, None)
}

/// Like [`render`], with at most `page_limit` records per storage page.
fn render_paged(
    gpu: &Headless,
    c: &SplatCloud,
    model: Mat4,
    eye: Vec3,
    size: u32,
    settings: &RenderSettings,
    page_limit: Option<usize>,
) -> Image {
    let mut r = Renderer::new(&gpu.device, &gpu.queue);
    r.set_page_limit(page_limit);
    let asset = Arc::new(SplatAsset::from_cloud("test", c));
    r.upload_assets(&[&asset]).unwrap();
    let frame = FrameInput::look_at(eye, Vec3::ZERO, 60.0, [size, size]);
    // Everything at full detail: these tests check the rendering maths.
    let params = LodParams {
        detail: f32::MAX,
        budget: u32::MAX,
        sort: settings.mode.needs_sort(),
        ..Default::default()
    };
    let mut list = DrawList::default();
    LodBuilder::default().build(
        &[asset],
        &[Instance::new(0, model)],
        &frame.lod_view(),
        &params,
        &mut list,
    );
    r.upload_draw_list(&list.entries);
    r.render(&frame, settings, &[InstanceInput { asset: 0, model }]);
    let (w, _h, px) = r.capture_rgba8(settings).unwrap();
    Image { w, px }
}

fn settings(gaussian: GaussianMode, web_exact: bool) -> RenderSettings {
    RenderSettings {
        gaussian,
        web_exact_tones: web_exact,
        background: [0.0; 3],
        max_stretch: 0.0,
        ..Default::default()
    }
}

fn assert_near(got: [u8; 3], want: [f32; 3], tol: i32, what: &str) {
    for k in 0..3 {
        let w = (want[k].clamp(0.0, 1.0) * 255.0).round() as i32;
        assert!(
            (got[k] as i32 - w).abs() <= tol,
            "{what}: got {got:?}, expected {:?} (±{tol})",
            want.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as i32)
        );
    }
}

fn srgb(l: f32) -> f32 {
    if l <= 0.003_130_8 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    }
}

fn linear(c: f32) -> f32 {
    if c <= 0.040_45 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

const EYE: Vec3 = Vec3::new(0.0, 0.0, 5.0);

#[test]
fn opaque_centre_shows_the_splat_colour() {
    let Some(gpu) = gpu() else { return };
    let color = Vec3::new(0.5, 0.25, 0.75);
    let c = cloud(&[Splat::new(Vec3::ZERO, 0.5, color, 1.0)]);
    for web_exact in [true, false] {
        let img = render(
            &gpu,
            &c,
            Mat4::IDENTITY,
            EYE,
            128,
            &settings(GaussianMode::Soft, web_exact),
        );
        assert_near(img.at(64, 64), color.to_array(), 1, "centre pixel");
        assert_near(img.at(2, 2), [0.0; 3], 0, "corner pixel");
    }
}

#[test]
fn records_split_over_pages_render_the_same() {
    let Some(gpu) = gpu() else { return };
    let c = cloud(&[
        Splat::new(
            Vec3::new(-0.8, 0.0, 0.0),
            0.3,
            Vec3::new(1.0, 0.2, 0.2),
            1.0,
        ),
        Splat::new(
            Vec3::new(0.0, 0.5, -0.5),
            0.3,
            Vec3::new(0.2, 1.0, 0.2),
            0.8,
        ),
        Splat::new(Vec3::new(0.8, 0.0, 0.5), 0.3, Vec3::new(0.2, 0.2, 1.0), 0.6),
    ]);
    let set = settings(GaussianMode::Soft, false);
    let one_page = render(&gpu, &c, Mat4::IDENTITY, EYE, 96, &set);
    // One record per page: the three splats land in pages 0, 1 and 2.
    let paged = render_paged(&gpu, &c, Mat4::IDENTITY, EYE, 96, &set, Some(1));
    assert!(one_page.px.iter().any(|&v| v > 40), "scene rendered");
    assert_eq!(one_page.px, paged.px);
    // Too many records for four pages is an error, not a silent cut.
    let mut r = Renderer::new(&gpu.device, &gpu.queue);
    r.set_page_limit(Some(1));
    let five = cloud(&[
        Splat::new(Vec3::ZERO, 0.3, Vec3::ONE, 1.0),
        Splat::new(Vec3::ZERO, 0.3, Vec3::ONE, 1.0),
        Splat::new(Vec3::ZERO, 0.3, Vec3::ONE, 1.0),
        Splat::new(Vec3::ZERO, 0.3, Vec3::ONE, 1.0),
        Splat::new(Vec3::ZERO, 0.3, Vec3::ONE, 1.0),
    ]);
    assert!(
        r.upload_assets(&[&SplatAsset::from_cloud("five", &five)])
            .is_err()
    );
}

#[test]
fn streamed_pool_records_render_like_loaded_ones() {
    let Some(gpu) = gpu() else { return };
    let k = 0.6;
    let mut a = Splat::new(Vec3::new(-0.6, 0.0, 0.0), 0.35, Vec3::splat(0.5), 1.0);
    a.sh1 = [0.0, 0.0, 0.0, k, -k, k, 0.0, 0.0, 0.0];
    let b = Splat::new(
        Vec3::new(0.6, 0.2, -0.3),
        0.35,
        Vec3::new(0.2, 0.4, 0.9),
        0.8,
    );
    let c = cloud(&[a, b]);
    let set = settings(GaussianMode::Soft, true);
    let loaded = render(&gpu, &c, Mat4::IDENTITY, EYE, 96, &set);
    assert!(loaded.px.iter().any(|&v| v > 40), "scene rendered");

    // The same records again in the stream pool (in the last record page,
    // with one block per page), their SH rows in palette slot 1.
    let asset = Arc::new(SplatAsset::from_cloud("test", &c));
    let mut r = Renderer::new(&gpu.device, &gpu.queue);
    r.set_page_limit(Some(BLOCK as usize));
    let request = StreamPoolRequest {
        records: 4 * BLOCK,
        palette_slots: 2,
        rows_per_palette: 4,
    };
    let info = r.upload_scene(&[&asset], Some(request)).unwrap();
    let pool = r.stream_pool().expect("a stream pool");
    assert_eq!(pool.layout.blocks, 1, "capped at one page");
    assert_eq!(info.pool_records, BLOCK);
    assert_eq!(pool.record_start, 3 * BLOCK);
    let [base, sh_base] = r.asset_bases(0).unwrap();
    let mut records = asset.records.clone();
    for rec in &mut records {
        if rec.sh_row != NO_SH {
            rec.sh_row += pool.sh_start - sh_base + pool.layout.rows_per_palette;
        }
    }
    r.write_stream(&[
        PoolWrite::Block { block: 0, records },
        PoolWrite::Palette {
            slot: 1,
            rows: asset.sh_rows.clone(),
            degree: asset.sh_degree,
        },
    ]);
    let frame = FrameInput::look_at(EYE, Vec3::ZERO, 60.0, [96, 96]);
    let mut list = DrawList::default();
    LodBuilder::default().build(
        std::slice::from_ref(&asset),
        &[Instance::new(0, Mat4::IDENTITY)],
        &frame.lod_view(),
        &LodParams {
            detail: f32::MAX,
            budget: u32::MAX,
            ..Default::default()
        },
        &mut list,
    );
    let entries: Vec<[u32; 2]> = list
        .entries
        .iter()
        .map(|e| [pool.record_start - base + e[0], e[1]])
        .collect();
    r.upload_draw_list(&entries);
    r.render(
        &frame,
        &set,
        &[InstanceInput {
            asset: 0,
            model: Mat4::IDENTITY,
        }],
    );
    let (_w, _h, px) = r.capture_rgba8(&set).unwrap();
    assert_eq!(loaded.px, px);
}

#[test]
fn copies_far_from_the_origin_render_like_ones_at_the_origin() {
    let Some(gpu) = gpu() else { return };
    let mut a = Splat::new(
        Vec3::new(-0.4, 0.1, 0.0),
        0.25,
        Vec3::new(0.9, 0.5, 0.2),
        1.0,
    );
    a.sh1 = [0.0, 0.0, 0.0, 0.5, -0.5, 0.5, 0.0, 0.0, 0.0];
    let b = Splat::new(
        Vec3::new(0.5, -0.2, -0.3),
        0.3,
        Vec3::new(0.2, 0.4, 0.9),
        0.8,
    );
    let asset = Arc::new(SplatAsset::from_cloud("test", &cloud(&[a, b])));
    let set = settings(GaussianMode::Soft, true);
    // The same view of the same copy at the origin and 200 km away:
    // transforms are relative to the instances' middle (in f64), so nothing
    // is lost to f32 rounding.
    let shot = |offset: Vec3| {
        let mut r = Renderer::new(&gpu.device, &gpu.queue);
        r.upload_assets(&[&asset]).unwrap();
        let frame = FrameInput::look_at(EYE + offset, offset, 60.0, [96, 96]);
        let instances = [Instance::new(0, Mat4::from_translation(offset))];
        let mut list = DrawList::default();
        LodBuilder::default().build(
            std::slice::from_ref(&asset),
            &instances,
            &frame.lod_view(),
            &LodParams {
                detail: f32::MAX,
                budget: u32::MAX,
                ..Default::default()
            },
            &mut list,
        );
        r.upload_draw_list(&list.entries);
        let input = [InstanceInput {
            asset: 0,
            model: instances[0].model,
        }];
        r.render(&frame, &set, &input);
        r.capture_rgba8(&set).unwrap().2
    };
    let here = shot(Vec3::ZERO);
    let there = shot(Vec3::new(150_000.0, 300.0, -140_000.0));
    let worst = here
        .iter()
        .zip(&there)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert!(here.iter().any(|&v| v > 40), "scene rendered");
    assert!(worst <= 3, "largest difference {worst}");
}

#[test]
fn instances_stay_on_the_gpu_between_frames() {
    let Some(gpu) = gpu() else { return };
    let c = cloud(&[Splat::new(Vec3::ZERO, 0.3, Vec3::ONE, 1.0)]);
    let asset = Arc::new(SplatAsset::from_cloud("one", &c));
    let mut r = Renderer::new(&gpu.device, &gpu.queue);
    r.upload_assets(&[&asset]).unwrap();
    let set = settings(GaussianMode::Soft, true);
    let left = Mat4::from_translation(Vec3::new(-0.8, 0.0, 0.0));
    let right = Mat4::from_translation(Vec3::new(0.8, 0.0, 0.0));
    r.set_instances(&[
        InstanceInput {
            asset: 0,
            model: left,
        },
        InstanceInput {
            asset: 0,
            model: right,
        },
    ]);
    let instances = [Instance::new(0, left), Instance::new(0, right)];
    // Two frames from different cameras, instances set only once.
    for eye in [EYE, Vec3::new(0.0, 0.5, 4.0)] {
        let frame = FrameInput::look_at(eye, Vec3::ZERO, 60.0, [96, 96]);
        let mut list = DrawList::default();
        LodBuilder::default().build(
            std::slice::from_ref(&asset),
            &instances,
            &frame.lod_view(),
            &LodParams::default(),
            &mut list,
        );
        r.upload_draw_list(&list.entries);
        r.render_frame(&frame, &set);
        let (w, _h, px) = r.capture_rgba8(&set).unwrap();
        let lit = |x: u32| px[((48 * w + x) * 4) as usize] > 100;
        assert!(lit(48 - 16) && lit(48 + 16), "both copies drawn from {eye}");
    }
}

#[test]
fn many_instances_draw_every_copy() {
    let Some(gpu) = gpu() else { return };
    // 100 copies of one white splat on a 10 x 10 grid, seen from above.
    let c = cloud(&[Splat::new(Vec3::ZERO, 0.15, Vec3::ONE, 1.0)]);
    let asset = Arc::new(SplatAsset::from_cloud("dot", &c));
    let models: Vec<Mat4> = (0..100)
        .map(|k| {
            Mat4::from_translation(Vec3::new((k % 10) as f32 - 4.5, (k / 10) as f32 - 4.5, 0.0))
        })
        .collect();
    let mut r = Renderer::new(&gpu.device, &gpu.queue);
    r.upload_assets(&[&asset]).unwrap();
    let frame = FrameInput::look_at(Vec3::new(0.0, 0.0, 12.0), Vec3::ZERO, 60.0, [128, 128]);
    let instances: Vec<Instance> = models
        .iter()
        .map(|&model| Instance::new(0, model))
        .collect();
    let mut list = DrawList::default();
    let params = LodParams {
        detail: f32::MAX,
        budget: u32::MAX,
        ..Default::default()
    };
    LodBuilder::default().build(
        std::slice::from_ref(&asset),
        &instances,
        &frame.lod_view(),
        &params,
        &mut list,
    );
    assert_eq!(list.entries.len(), 100);
    r.upload_draw_list(&list.entries);
    let gpu_instances: Vec<InstanceInput> = models
        .iter()
        .map(|&model| InstanceInput { asset: 0, model })
        .collect();
    let set = settings(GaussianMode::Soft, true);
    r.render(&frame, &set, &gpu_instances);
    let (w, _h, px) = r.capture_rgba8(&set).unwrap();
    let img = Image { w, px };
    // Every grid point shows a bright dot.
    let f = frame.proj.y_axis.y * 64.0 / 12.0;
    for k in 0..100 {
        let (x, y) = ((k % 10) as f32 - 4.5, (k / 10) as f32 - 4.5);
        let (px, py) = ((64.0 + x * f).round() as u32, (64.0 - y * f).round() as u32);
        assert!(img.at(px, py)[0] > 128, "copy {k} missing at ({px}, {py})");
    }
}

#[test]
fn half_alpha_blends_in_the_selected_space() {
    let Some(gpu) = gpu() else { return };
    let c = cloud(&[Splat::new(Vec3::ZERO, 0.5, Vec3::ONE, 0.5)]);
    // Web-exact: blend display values -> 0.5.
    let img = render(
        &gpu,
        &c,
        Mat4::IDENTITY,
        EYE,
        128,
        &settings(GaussianMode::Soft, true),
    );
    assert_near(img.at(64, 64), [0.5; 3], 1, "web-exact");
    // Classic: blend linear light -> encode(0.5 * linear(1)) = 0.735.
    let img = render(
        &gpu,
        &c,
        Mat4::IDENTITY,
        EYE,
        128,
        &settings(GaussianMode::Soft, false),
    );
    assert_near(img.at(64, 64), [srgb(0.5); 3], 1, "classic");
}

#[test]
fn footprint_matches_the_projection_maths() {
    let Some(gpu) = gpu() else { return };
    // sigma = 0.1 at distance 5, fov 60°, 256 px: f = 128 / tan(30°).
    let size = 256u32;
    let f = 128.0 / 30f32.to_radians().tan();
    let sigma_px2 = (0.1 * f / 5.0).powi(2) + 0.3; // + low-pass filter
    let c = cloud(&[Splat::new(Vec3::ZERO, 0.1, Vec3::ONE, 1.0)]);
    let img = render(
        &gpu,
        &c,
        Mat4::IDENTITY,
        EYE,
        size,
        &settings(GaussianMode::Soft, true),
    );
    for dx in [2u32, 4, 6, 9] {
        let x = size / 2 + dx;
        let y = size / 2 - 1;
        let (ox, oy) = (x as f32 + 0.5 - 128.0, y as f32 + 0.5 - 128.0);
        let expect = (-(ox * ox + oy * oy) / (2.0 * sigma_px2)).exp();
        assert_near(img.at(x, y), [expect; 3], 2, &format!("offset {dx}px"));
    }
    // Beyond the quad (2*sqrt(2)*sigma ≈ 12.6 px) nothing is drawn.
    assert_near(img.at(size / 2 + 16, size / 2), [0.0; 3], 0, "outside quad");
}

#[test]
fn elongated_splat_follows_its_rotation() {
    let Some(gpu) = gpu() else { return };
    let mut s = Splat::new(Vec3::ZERO, 0.05, Vec3::ONE, 1.0);
    s.scale = Vec3::new(1.0, 0.05, 0.05);
    let horizontal = cloud(&[s]);
    let set = settings(GaussianMode::Soft, true);
    let img = render(&gpu, &horizontal, Mat4::IDENTITY, EYE, 128, &set);
    assert!(img.at(64 + 25, 63)[0] > 100, "along X should be lit");
    assert_eq!(img.at(64, 63 - 25)[0], 0, "along Y should be dark");

    let mut s = Splat::new(Vec3::ZERO, 0.05, Vec3::ONE, 1.0);
    s.scale = Vec3::new(1.0, 0.05, 0.05);
    s.rot = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
    let vertical = cloud(&[s]);
    let img = render(&gpu, &vertical, Mat4::IDENTITY, EYE, 128, &set);
    assert!(
        img.at(64, 63 - 25)[0] > 100,
        "rotated: along Y should be lit"
    );
    assert_eq!(img.at(64 + 25, 63)[0], 0, "rotated: along X should be dark");

    // 45° in the image plane must stay diagonal (catches covariance skew bugs).
    let mut s = Splat::new(Vec3::ZERO, 0.05, Vec3::ONE, 1.0);
    s.scale = Vec3::new(1.0, 0.05, 0.05);
    s.rot = Quat::from_rotation_z(std::f32::consts::FRAC_PI_4);
    let diagonal = cloud(&[s]);
    let img = render(&gpu, &diagonal, Mat4::IDENTITY, EYE, 128, &set);
    assert!(img.at(64 + 18, 63 - 18)[0] > 100, "up-right diagonal lit");
    assert_eq!(img.at(64 + 18, 63 + 18)[0], 0, "down-right diagonal dark");
}

#[test]
fn sorted_blending_puts_the_near_splat_in_front() {
    let Some(gpu) = gpu() else { return };
    let red = Vec3::new(1.0, 0.0, 0.0);
    let blue = Vec3::new(0.0, 0.0, 1.0);
    // Store the near one first so unsorted drawing would get it wrong.
    let c = cloud(&[
        Splat::new(Vec3::new(0.0, 0.0, 1.0), 0.3, red, 1.0),
        Splat::new(Vec3::new(0.0, 0.0, -1.0), 0.3, blue, 1.0),
    ]);
    let set = settings(GaussianMode::Soft, true);
    let img = render(&gpu, &c, Mat4::IDENTITY, EYE, 128, &set);
    assert_near(img.at(64, 64), red.to_array(), 2, "splats from +Z");
    // From the other side the blue one is in front.
    let img = render(&gpu, &c, Mat4::IDENTITY, -EYE, 128, &set);
    assert_near(img.at(64, 64), blue.to_array(), 2, "splats from -Z");

    // Point modes use the depth buffer instead of the sort.
    for mode in [DisplayMode::Points, DisplayMode::Solid] {
        let set = RenderSettings {
            mode,
            point_size: 20.0,
            ..settings(GaussianMode::Soft, true)
        };
        let img = render(&gpu, &c, Mat4::IDENTITY, -EYE, 128, &set);
        assert_near(
            img.at(64, 64),
            blue.to_array(),
            2,
            &format!("{mode:?} from -Z"),
        );
        let img = render(&gpu, &c, Mat4::IDENTITY, EYE, 128, &set);
        assert_near(
            img.at(64, 64),
            red.to_array(),
            2,
            &format!("{mode:?} from +Z"),
        );
    }
}

#[test]
fn spherical_harmonics_follow_the_view_direction() {
    let Some(gpu) = gpu() else { return };
    let k = 0.6;
    let mut s = Splat::new(Vec3::ZERO, 0.5, Vec3::splat(0.5), 1.0);
    s.sh1 = [0.0, 0.0, 0.0, k, -k, k, 0.0, 0.0, 0.0]; // z-term coefficient
    let c = cloud(&[s]);
    let set = settings(GaussianMode::Soft, true);
    let off = gs_core::synthetic::demo_sh_offset(1.0); // seen along +Z
    let green = (Vec3::splat(0.5) - off).to_array(); // camera at +Z looks along -Z
    let magenta = (Vec3::splat(0.5) + off).to_array();

    let img = render(&gpu, &c, Mat4::IDENTITY, EYE, 128, &set);
    assert_near(img.at(64, 64), green, 2, "from +Z");
    let img = render(&gpu, &c, Mat4::IDENTITY, -EYE, 128, &set);
    assert_near(img.at(64, 64), magenta, 2, "from -Z");

    // SH lives in the object's own frame: flipping the object (COLMAP -Y up)
    // turns its local +Z towards the viewer at world -Z.
    let flip = UpAxis::NegY.to_y_up();
    let img = render(&gpu, &c, flip, -EYE, 128, &set);
    assert_near(img.at(64, 64), green, 2, "flipped object from -Z");

    let no_sh = RenderSettings {
        use_sh: false,
        ..set
    };
    let img = render(&gpu, &c, Mat4::IDENTITY, EYE, 128, &no_sh);
    assert_near(img.at(64, 64), [0.5; 3], 1, "SH off");
}

#[test]
fn defined_mode_drops_sub_two_pixel_splats() {
    let Some(gpu) = gpu() else { return };
    // sigma 0.002 at distance 5 ~ 0.1 px: invisible in Defined, faint in Soft.
    let c = cloud(&[Splat::new(Vec3::ZERO, 0.002, Vec3::ONE, 1.0)]);
    let soft = render(
        &gpu,
        &c,
        Mat4::IDENTITY,
        EYE,
        128,
        &settings(GaussianMode::Soft, true),
    );
    let defined = render(
        &gpu,
        &c,
        Mat4::IDENTITY,
        EYE,
        128,
        &settings(GaussianMode::Defined, true),
    );
    let sum = |img: &Image| {
        img.px
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| p[0] as u32)
            .sum::<u32>()
    };
    assert!(sum(&soft) > 0, "soft mode draws tiny splats");
    assert_eq!(sum(&defined), 0, "defined mode drops them");
    // ...but the point cloud mode still shows them.
    let points = RenderSettings {
        mode: DisplayMode::Points,
        ..settings(GaussianMode::Defined, true)
    };
    assert!(sum(&render(&gpu, &c, Mat4::IDENTITY, EYE, 128, &points)) > 0);
}

#[test]
fn background_and_exposure() {
    let Some(gpu) = gpu() else { return };
    let c = cloud(&[Splat::new(Vec3::new(100.0, 0.0, 0.0), 0.1, Vec3::ONE, 1.0)]);
    for web_exact in [true, false] {
        let set = RenderSettings {
            background: [0.2, 0.4, 0.6],
            ..settings(GaussianMode::Defined, web_exact)
        };
        let img = render(&gpu, &c, Mat4::IDENTITY, EYE, 64, &set);
        assert_near(img.at(10, 10), [0.2, 0.4, 0.6], 1, "background");
        let brighter = RenderSettings {
            exposure: 1.0,
            ..set
        };
        let img = render(&gpu, &c, Mat4::IDENTITY, EYE, 64, &brighter);
        let want = [0.2f32, 0.4, 0.6].map(|v| srgb(linear(v) * 2.0));
        assert_near(img.at(10, 10), want, 1, "+1 EV");
    }
}
