//! wgpu renderer for 3D Gaussian splats and point clouds.
//!
//! Frame pipeline (see the README for the bigger picture):
//!
//! 1. **Preprocess** (compute, one thread per splat): cull, project each 3D
//!    Gaussian to a screen ellipse, evaluate spherical-harmonics colour.
//! 2. **Draw** into an offscreen image:
//!    * `Splats` – quads in back-to-front order (the order comes from the CPU
//!      sort in `gs_core::sort`), premultiplied alpha blending;
//!    * `Points` / `Solid` – opaque, depth-tested, no sort needed.
//! 3. **Resolve** the offscreen image to the window (or a PNG capture) with
//!    exposure and the right colour encoding.
//!
//! The renderer works without a window, which the golden-image tests and the
//! `snapshot` example use.

mod pack;
mod renderer;

pub mod headless;

pub use renderer::{FrameInput, FrameStats, ObjectInput, Renderer, SceneInfo, UploadError};

/// How splats are drawn.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DisplayMode {
    /// Real-time EWA Gaussian splatting: best quality, needs sorting.
    #[default]
    Splats,
    /// Opaque, depth-tested ellipses (the core of each splat).
    Solid,
    /// Fixed-size coloured points: fastest.
    Points,
}

impl DisplayMode {
    pub const ALL: [DisplayMode; 3] =
        [DisplayMode::Splats, DisplayMode::Solid, DisplayMode::Points];

    pub fn label(self) -> &'static str {
        match self {
            DisplayMode::Splats => "Gaussian splats",
            DisplayMode::Solid => "Solid",
            DisplayMode::Points => "Point cloud",
        }
    }

    /// Whether this mode needs the back-to-front sort.
    pub fn needs_sort(self) -> bool {
        self == DisplayMode::Splats
    }
}

/// The three Gaussian looks from the Blender addon.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GaussianMode {
    /// Plain `exp` falloff, every splat drawn however small (classic Blender).
    Soft,
    /// Plain falloff + PlayCanvas 2 px minimum-size discard (addon v2.15).
    #[default]
    Defined,
    /// PlayCanvas engine-exact: discard + normalised falloff + 1/255 alpha clip.
    PlayCanvasExact,
}

impl GaussianMode {
    pub const ALL: [GaussianMode; 3] = [
        GaussianMode::Soft,
        GaussianMode::Defined,
        GaussianMode::PlayCanvasExact,
    ];

    pub fn label(self) -> &'static str {
        match self {
            GaussianMode::Soft => "Soft (classic)",
            GaussianMode::Defined => "Defined (v2.15)",
            GaussianMode::PlayCanvasExact => "PlayCanvas exact",
        }
    }
}

/// Everything that changes how a frame looks.
#[derive(Clone, Debug, PartialEq)]
pub struct RenderSettings {
    pub mode: DisplayMode,
    pub gaussian: GaussianMode,
    /// Blend in display (sRGB) space like SuperSplat / WebGL canvases.
    /// Off = blend in linear light (the addon's "classic" tones).
    pub web_exact_tones: bool,
    /// Mip-Splatting style opacity compensation for the 0.3 px low-pass.
    pub antialias_compensation: bool,
    /// View-dependent colour from spherical harmonics.
    pub use_sh: bool,
    /// Highest SH degree to evaluate (0..=3).
    pub max_sh_degree: u8,
    /// Multiplies every splat's scale.
    pub splat_scale: f32,
    /// Tightens the falloff (1 = exact Gaussian).
    pub sharpness: f32,
    /// De-spike: longest axis is limited to this many times the median axis.
    /// 0 = off.
    pub max_stretch: f32,
    /// Upper splat size limit relative to the PlayCanvas default (1 = default,
    /// 0 = no limit).
    pub max_splat_size: f32,
    /// Fragments with alpha below this are discarded.
    pub opacity_cutoff: f32,
    /// Fraction of splats drawn (1 = all).
    pub density: f32,
    /// Point diameter in pixels (point cloud mode).
    pub point_size: f32,
    /// Splats below this opacity are skipped in the point / solid modes.
    pub point_min_opacity: f32,
    /// Size of the opaque core in solid mode, as a fraction of the splat quad.
    pub solid_scale: f32,
    /// Exposure in stops (EV).
    pub exposure: f32,
    /// Background colour (sRGB, 0..1).
    pub background: [f32; 3],
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            mode: DisplayMode::Splats,
            gaussian: GaussianMode::Defined,
            web_exact_tones: false,
            antialias_compensation: false,
            use_sh: true,
            max_sh_degree: 3,
            splat_scale: 1.0,
            sharpness: 1.0,
            max_stretch: 4.0,
            max_splat_size: 1.0,
            opacity_cutoff: 0.0,
            density: 1.0,
            point_size: 3.0,
            point_min_opacity: 0.2,
            solid_scale: 0.4,
            exposure: 0.0,
            background: [0.06, 0.06, 0.07],
        }
    }
}
