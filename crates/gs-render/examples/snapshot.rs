//! Renders a scene to a PNG without opening a window.
//!
//! ```text
//! cargo run --release -p gs-render --example snapshot -- [options]
//!
//!   --input FILE.ply|FILE.splat   scene to load (default: built-in demo scene)
//!   --terrain N                   generated landscape with N splats instead
//!   --out FILE.png                output (default: snapshot.png)
//!   --mode splats|solid|points    display mode (default: splats)
//!   --gaussian soft|defined|exact Gaussian look (default: defined)
//!   --web-exact                   blend in display space (default: classic)
//!   --size WxH                    image size (default: 1280x720)
//!   --yaw DEG --pitch DEG         orbit angles (default: 35, 20)
//!   --zoom F                      distance multiplier (default: 1)
//!   --up neg-y|pos-z|pos-y        input up axis (default: neg-y for files)
//! ```

use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, bail};
use glam::Vec3;
use gs_core::sort::{DepthSorter, ObjectDepth, SortParams, SortScene};
use gs_core::{SceneObject, UpAxis};
use gs_render::{DisplayMode, FrameInput, GaussianMode, ObjectInput, RenderSettings, Renderer};

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let mut input: Option<String> = None;
    let mut terrain: Option<usize> = None;
    let mut out = "snapshot.png".to_string();
    let mut settings = RenderSettings::default();
    let mut size = [1280u32, 720];
    let mut yaw = 35f32;
    let mut pitch = 20f32;
    let mut zoom = 1f32;
    let mut up: Option<UpAxis> = None;
    while let Some(a) = args.next() {
        let mut val = || args.next().with_context(|| format!("{a} needs a value"));
        match a.as_str() {
            "--input" => input = Some(val()?),
            "--terrain" => terrain = Some(val()?.parse()?),
            "--out" => out = val()?,
            "--mode" => {
                settings.mode = match val()?.as_str() {
                    "splats" => DisplayMode::Splats,
                    "solid" => DisplayMode::Solid,
                    "points" => DisplayMode::Points,
                    m => bail!("unknown mode {m}"),
                }
            }
            "--gaussian" => {
                settings.gaussian = match val()?.as_str() {
                    "soft" => GaussianMode::Soft,
                    "defined" => GaussianMode::Defined,
                    "exact" => GaussianMode::PlayCanvasExact,
                    m => bail!("unknown gaussian mode {m}"),
                }
            }
            "--web-exact" => settings.web_exact_tones = true,
            "--size" => {
                let v = val()?;
                let (w, h) = v.split_once('x').context("size must be WxH")?;
                size = [w.parse()?, h.parse()?];
            }
            "--yaw" => yaw = val()?.parse()?,
            "--pitch" => pitch = val()?.parse()?,
            "--zoom" => zoom = val()?.parse()?,
            "--up" => {
                up = Some(match val()?.as_str() {
                    "neg-y" => UpAxis::NegY,
                    "pos-z" => UpAxis::PosZ,
                    "pos-y" => UpAxis::PosY,
                    u => bail!("unknown up axis {u}"),
                })
            }
            other => bail!("unknown argument {other}"),
        }
    }

    let t = Instant::now();
    let (cloud, default_up) = if let Some(path) = &input {
        let c = gs_core::load_path(std::path::Path::new(path), &|_| {})?;
        (c, UpAxis::NegY)
    } else if let Some(n) = terrain {
        (gs_core::synthetic::terrain(n), UpAxis::PosY)
    } else {
        (gs_core::synthetic::demo_scene(), UpAxis::PosY)
    };
    eprintln!(
        "loaded {} splats (SH degree {}) in {:.2?}",
        cloud.len(),
        cloud.sh_degree,
        t.elapsed()
    );

    let mut object = SceneObject::new(0, "scene", Arc::new(cloud));
    object.transform.up_axis = up.unwrap_or(default_up);
    let model = object.transform.matrix();
    let bounds = object.world_bounds();

    let gpu = gs_render::headless::create_device().context("no GPU adapter available")?;
    eprintln!(
        "GPU: {} ({:?})",
        gpu.adapter_info.name, gpu.adapter_info.backend
    );
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
    let info = renderer.upload_scene(&[&object.cloud])?;
    eprintln!("uploaded: {info:?}");

    let fov = 50f32;
    let dist = bounds.radius() / (fov.to_radians() * 0.5).sin() * zoom;
    let (yr, pr) = (yaw.to_radians(), pitch.to_radians());
    let dir = Vec3::new(pr.cos() * yr.sin(), pr.sin(), pr.cos() * yr.cos());
    let target = bounds.center();
    let frame = FrameInput::look_at(target + dir * dist, target, fov, size);

    let t = Instant::now();
    let scene = SortScene::new(vec![object.cloud.clone()]);
    let mut order = Vec::new();
    DepthSorter::default().sort(
        &scene,
        &[ObjectDepth {
            object: 0,
            depth_row: frame.depth_row(&model),
            visible: true,
        }],
        &SortParams {
            near: frame.near,
            ..Default::default()
        },
        &mut order,
    );
    eprintln!("sorted {} splats in {:.2?}", order.len(), t.elapsed());
    renderer.upload_order(&order);

    let t = Instant::now();
    renderer.render(
        &frame,
        &settings,
        &[ObjectInput {
            model,
            visible: true,
        }],
    );
    let (w, h, rgba) = renderer
        .capture_rgba8(&settings)
        .context("capture failed")?;
    eprintln!("rendered {w}x{h} in {:.2?}", t.elapsed());

    let file = std::fs::File::create(&out)?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()?.write_image_data(&rgba)?;
    eprintln!("wrote {out}");
    Ok(())
}
