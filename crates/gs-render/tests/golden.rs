//! Golden-image tests: render tiny known scenes on a real GPU device and check
//! pixel values against the maths. This is the Blender addon's calibration
//! self-test, automated. On machines without any GPU adapter the tests print a
//! note and pass; CI installs a software Vulkan driver (lavapipe) so they run.

use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use glam::{Mat4, Quat, Vec3};
use gs_core::sort::{DepthSorter, ObjectDepth, SortParams, SortScene};
use gs_core::{CloudKind, SplatCloud, UpAxis};
use gs_render::headless::{self, Headless};
use gs_render::{DisplayMode, FrameInput, GaussianMode, ObjectInput, RenderSettings, Renderer};

/// The GPU shared by all tests, plus a lock so they take turns. Software
/// drivers (lavapipe in CI) have crashed when several test threads created
/// devices and rendered at the same time.
struct Gpu {
    _turn: MutexGuard<'static, ()>,
    device: &'static Headless,
}

impl std::ops::Deref for Gpu {
    type Target = Headless;
    fn deref(&self) -> &Headless {
        self.device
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
    device.as_ref().map(|device| Gpu {
        _turn: turn,
        device,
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
    let mut r = Renderer::new(&gpu.device, &gpu.queue);
    r.upload_scene(&[c]).unwrap();
    let frame = FrameInput::look_at(eye, Vec3::ZERO, 60.0, [size, size]);
    if settings.mode == DisplayMode::Splats {
        let scene = SortScene::new(vec![Arc::new(c.clone())]);
        let mut order = Vec::new();
        DepthSorter::default().sort(
            &scene,
            &[ObjectDepth {
                object: 0,
                depth_row: frame.depth_row(&model),
                visible: true,
            }],
            &SortParams::default(),
            &mut order,
        );
        r.upload_order(&order);
    }
    r.render(
        &frame,
        settings,
        &[ObjectInput {
            model,
            visible: true,
        }],
    );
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
