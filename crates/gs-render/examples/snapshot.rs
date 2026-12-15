//! Renders a scene to a PNG without opening a window.
//!
//! ```text
//! cargo run --release -p gs-render --example snapshot -- [options]
//!
//!   --input FILE                  .ply, .splat, .sog, a zipped SOG scene or a
//!                                 lod-meta.json (default: built-in demo scene)
//!   --terrain N                   generated landscape with N splats instead
//!   --copies N                    draw N copies on a grid (default: 1)
//!   --budget N                    most splats drawn, all copies together
//!                                 (default: 4000000)
//!   --max-load N                  SOG scenes: load detail up to N splats
//!   --lod-colors                  tint splats by detail level (red = finest)
//!   --crop                        draw only the main area (drops sky domes)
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
use gs_core::lod::{DrawList, Instance, LodBuilder, LodParams};
use gs_core::{SceneObject, SogOptions, SplatAsset, UpAxis};
use gs_render::{DisplayMode, FrameInput, GaussianMode, InstanceInput, RenderSettings, Renderer};

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let mut input: Option<String> = None;
    let mut terrain: Option<usize> = None;
    let mut copies = 1u32;
    let mut budget = 4_000_000u32;
    let mut sog = SogOptions::default();
    let mut out = "snapshot.png".to_string();
    let mut settings = RenderSettings::default();
    let mut size = [1280u32, 720];
    let mut yaw = 35f32;
    let mut pitch = 20f32;
    let mut zoom = 1f32;
    let mut up: Option<UpAxis> = None;
    let mut crop = false;
    while let Some(a) = args.next() {
        let mut val = || args.next().with_context(|| format!("{a} needs a value"));
        match a.as_str() {
            "--input" => input = Some(val()?),
            "--terrain" => terrain = Some(val()?.parse()?),
            "--copies" => copies = val()?.parse()?,
            "--budget" => budget = val()?.parse()?,
            "--max-load" => sog.max_splats = val()?.parse()?,
            "--lod-colors" => settings.lod_colors = true,
            "--crop" => crop = true,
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
    let (asset, default_up) = if let Some(path) = &input {
        let a = gs_core::load_asset_path(std::path::Path::new(path), &sog, &|_| {})?;
        (a, UpAxis::NegY)
    } else if let Some(n) = terrain {
        let c = gs_core::synthetic::terrain(n);
        (SplatAsset::from_cloud("terrain", &c), UpAxis::PosY)
    } else {
        let c = gs_core::synthetic::demo_scene();
        (SplatAsset::from_cloud("demo", &c), UpAxis::PosY)
    };
    eprintln!(
        "loaded {} splats in {} LOD level(s) {:?} (SH degree {}) in {:.2?}",
        asset.len(),
        asset.level_count(),
        asset.level_sizes(),
        asset.sh_degree,
        t.elapsed()
    );

    let mut object = SceneObject::new(0, asset.name.clone(), Arc::new(asset));
    object.transform.up_axis = up.unwrap_or(default_up);
    object.copies.count = copies.max(1);
    if crop {
        object.crop = Some(object.main_area_crop());
    }
    let bounds = object.world_bounds();

    let gpu = gs_render::headless::create_device().context("no GPU adapter available")?;
    eprintln!(
        "GPU: {} ({:?})",
        gpu.adapter_info.name, gpu.adapter_info.backend
    );
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
    let info = renderer.upload_assets(&[&object.asset])?;
    eprintln!("uploaded: {info:?}");

    let fov = 50f32;
    let dist = bounds.radius() / (fov.to_radians() * 0.5).sin() * zoom;
    let (yr, pr) = (yaw.to_radians(), pitch.to_radians());
    let dir = Vec3::new(pr.cos() * yr.sin(), pr.sin(), pr.cos() * yr.cos());
    let target = bounds.center();
    let frame = FrameInput::look_at(target + dir * dist, target, fov, size);

    let instances: Vec<Instance> = object
        .instance_matrices()
        .map(|model| Instance {
            crop: object.crop,
            ..Instance::new(0, model)
        })
        .collect();
    let params = LodParams {
        budget,
        sort: settings.mode.needs_sort(),
        density: settings.density,
        ..Default::default()
    };
    let t = Instant::now();
    let mut list = DrawList::default();
    LodBuilder::default().build(
        &[object.asset.clone()],
        &instances,
        &frame.lod_view(),
        &params,
        &mut list,
    );
    let s = list.stats;
    eprintln!(
        "LOD + sort in {:.2?}: {} splats from {}/{} copies, {} nodes, detail {:.3}, per level {:?}",
        t.elapsed(),
        s.splats,
        s.instances_in_view,
        s.instances,
        s.nodes,
        s.detail,
        &s.per_level[..object.asset.level_count().min(8)]
    );
    renderer.upload_draw_list(&list.entries);

    let t = Instant::now();
    let gpu_instances: Vec<InstanceInput> = instances
        .iter()
        .map(|i| InstanceInput {
            asset: i.asset,
            model: i.model,
        })
        .collect();
    renderer.render(&frame, &settings, &gpu_instances);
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
