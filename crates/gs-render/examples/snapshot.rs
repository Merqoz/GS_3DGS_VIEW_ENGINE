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
//!   --no-sh                       base colours only (no view-dependent colour)
//!   --fine-distance M             SOG scenes: stream the levels left out by
//!                                 --max-load for parts within M units of the
//!                                 camera (default: 0 = off)
//!   --pool N                      records the stream pool holds (default: 2000000)
//!   --near-priority K             close-up priority within --fine-distance
//!                                 (default: 1, 0 = off)
//!   --lod-colors                  tint splats by detail level (red = finest)
//!   --crop                        draw only the main area (drops sky domes)
//!   --out FILE.png                output (default: snapshot.png)
//!   --mode splats|solid|points    display mode (default: splats)
//!   --gaussian soft|defined|exact Gaussian look (default: defined)
//!   --web-exact                   blend in display space (default: classic)
//!   --size WxH                    image size (default: 1280x720)
//!   --yaw DEG --pitch DEG         orbit angles (default: 35, 20)
//!   --zoom F                      distance multiplier (default: 1)
//!   --eye X,Y,Z --target X,Y,Z    camera position and aim (world units;
//!                                 replace the orbit)
//!   --ground HALF                 add a generated ground plane from -HALF to
//!                                 HALF (x and z) at height 0
//!   --scatter N                   place N copies of the input over the ground
//!                                 (needs --ground), randomly turned and sized
//!   --scatter-half H              ... from -H to H instead (default: the ground)
//!   --woodland                    ... as woods with clearings (forest::woodland)
//!   --background R,G,B            background colour, 0..1 (default: near black)
//!   --up neg-y|pos-z|pos-y        input up axis (default: neg-y for files)
//! ```

use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, bail};
use glam::Vec3;
use gs_core::forest;
use gs_core::lod::{DrawList, Instance, LodBuilder, LodParams};
use gs_core::stream::StreamPool;
use gs_core::{SceneObject, SogOptions, SplatAsset, UpAxis};
use gs_render::{
    DisplayMode, FrameInput, GaussianMode, InstanceInput, RenderSettings, Renderer,
    StreamPoolRequest,
};

fn parse_vec3(v: &str) -> anyhow::Result<Vec3> {
    let p: Vec<f32> = v
        .split(',')
        .map(|x| x.trim().parse::<f32>())
        .collect::<Result<_, _>>()?;
    match p[..] {
        [x, y, z] => Ok(Vec3::new(x, y, z)),
        _ => bail!("expected X,Y,Z"),
    }
}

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
    let mut fine_distance = 0f32;
    let mut pool_records = 2_000_000u32;
    let mut near_priority = LodParams::default().near_priority;
    let mut eye: Option<Vec3> = None;
    let mut ground_half = 0f32;
    let mut scatter = 0usize;
    let mut scatter_half = 0f32;
    let mut woodland = false;
    let mut aim: Option<Vec3> = None;
    while let Some(a) = args.next() {
        let mut val = || args.next().with_context(|| format!("{a} needs a value"));
        match a.as_str() {
            "--input" => input = Some(val()?),
            "--terrain" => terrain = Some(val()?.parse()?),
            "--copies" => copies = val()?.parse()?,
            "--budget" => budget = val()?.parse()?,
            "--max-load" => sog.max_splats = val()?.parse()?,
            "--lod-colors" => settings.lod_colors = true,
            "--no-sh" => settings.use_sh = false,
            "--crop" => crop = true,
            "--fine-distance" => fine_distance = val()?.parse()?,
            "--pool" => pool_records = val()?.parse()?,
            "--near-priority" => near_priority = val()?.parse()?,
            "--eye" => eye = Some(parse_vec3(&val()?)?),
            "--ground" => ground_half = val()?.parse()?,
            "--scatter" => scatter = val()?.parse()?,
            "--scatter-half" => scatter_half = val()?.parse()?,
            "--woodland" => woodland = true,
            "--target" => aim = Some(parse_vec3(&val()?)?),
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
            "--background" => {
                let v = parse_vec3(&val()?)?;
                settings.background = [v.x, v.y, v.z];
            }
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
    object = object.with_ground_anchor();
    // A ground plane, and copies scattered over it.
    let ground = (ground_half > 0.0).then(|| {
        let t = Instant::now();
        let splats = ((ground_half * 2.0).powi(2) / 2.0).clamp(10_000.0, 4_000_000.0) as usize;
        let cloud = gs_core::synthetic::ground_plane(ground_half, splats);
        let mut g = SceneObject::new(
            1,
            "ground",
            Arc::new(SplatAsset::from_cloud("ground", &cloud)),
        );
        g.transform.up_axis = UpAxis::PosY;
        eprintln!(
            "ground plane: {} splats in {} leaves, made in {:.2?}",
            g.asset.len(),
            g.asset.leaves.len(),
            t.elapsed()
        );
        g
    });
    if scatter > 0 && ground_half > 0.0 {
        let t = Instant::now();
        let brush = object.brush;
        let edge = glam::Vec2::splat(if scatter_half > 0.0 {
            scatter_half
        } else {
            ground_half * 0.99
        });
        object.placements = if woodland {
            forest::scatter_where(-edge, edge, 0.0, scatter, &brush, 1, forest::woodland(7))
        } else {
            forest::scatter(-edge, edge, 0.0, scatter, &brush, 1)
        };
        eprintln!("scattered {scatter} copies in {:.2?}", t.elapsed());
    }
    let mut bounds = object.world_bounds();
    if let Some(g) = &ground {
        bounds = bounds.union(&g.world_bounds());
    }

    let gpu = gs_render::headless::create_device().context("no GPU adapter available")?;
    eprintln!(
        "GPU: {} ({:?})",
        gpu.adapter_info.name, gpu.adapter_info.backend
    );
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue);
    let stream = object.asset.stream.clone().filter(|_| fine_distance > 0.0);
    let request = stream.as_ref().map(|s| StreamPoolRequest {
        records: pool_records,
        palette_slots: 32,
        rows_per_palette: s.max_palette_rows.max(1),
    });
    let mut assets = vec![object.asset.clone()];
    if let Some(g) = &ground {
        assets.push(g.asset.clone());
    }
    let refs: Vec<&SplatAsset> = assets.iter().map(|a| a.as_ref()).collect();
    let info = renderer.upload_scene(&refs, request)?;
    eprintln!("uploaded: {info:?}");
    if let Some(s) = &stream {
        eprintln!(
            "streamable: levels {:?}, {} splats in {} chunks",
            s.levels,
            s.total_splats(),
            s.chunks.len()
        );
    }

    let fov = 50f32;
    let dist = bounds.radius() / (fov.to_radians() * 0.5).sin() * zoom;
    let (yr, pr) = (yaw.to_radians(), pitch.to_radians());
    let dir = Vec3::new(pr.cos() * yr.sin(), pr.sin(), pr.cos() * yr.cos());
    let target = aim.unwrap_or(bounds.center());
    let frame = FrameInput::look_at(eye.unwrap_or(target + dir * dist), target, fov, size);

    let mut instances: Vec<Instance> = object
        .instance_matrices()
        .map(|model| Instance {
            crop: object.crop,
            fine_distance,
            ..Instance::new(0, model)
        })
        .collect();
    if let Some(g) = &ground {
        instances.extend(g.instance_matrices().map(|model| Instance::new(1, model)));
    }
    let params = LodParams {
        budget,
        sort: settings.mode.needs_sort(),
        density: settings.density,
        near_priority,
        ..Default::default()
    };
    let gpu_pool = renderer.stream_pool();
    let mut pool = gpu_pool.map(|g| StreamPool::new(g.layout));
    let [_, sh_base] = renderer.asset_bases(0).unwrap_or_default();
    let mut builder = LodBuilder::default();
    let mut list = DrawList::default();
    // With streaming: build, load what the list wants, build again (twice
    // at most, as the budget may move detail once runs are resident).
    for round in 0..3 {
        let streams = match (&pool, gpu_pool) {
            (Some(p), Some(g)) => {
                let bases: Vec<u32> = (0..assets.len())
                    .map(|i| g.record_start - renderer.asset_bases(i).unwrap_or_default()[0])
                    .collect();
                p.views(&assets, &bases)
            }
            _ => Vec::new(),
        };
        let t = Instant::now();
        builder.build_streamed(
            &assets,
            &streams,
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
            &s.per_level[..5]
        );
        let (Some(pool), Some(g), Some(info)) = (pool.as_mut(), gpu_pool, &stream) else {
            break;
        };
        eprintln!(
            "  streamed: {} splats drawn; {} runs wanted, {} missing",
            s.streamed, s.stream_wanted, s.stream_missing
        );
        let infos: Vec<_> = assets.iter().map(|a| a.stream.clone()).collect();
        let requests = pool.plan(&list.wanted, &infos);
        if requests.is_empty() || round == 2 {
            break;
        }
        for req in &requests {
            let t = Instant::now();
            let decoded = info.decode_chunk(req.chunk)?;
            let decode_time = t.elapsed();
            let writes = pool.insert(0, req.chunk, info, &decoded, g.sh_start - sh_base);
            renderer.write_stream(&writes);
            eprintln!(
                "  chunk {} ({} splats): decoded in {decode_time:.2?}, kept {} runs at {:.0} m",
                req.chunk,
                decoded.records.len(),
                req.runs.len(),
                req.distance
            );
        }
        eprintln!("  pool: {:?}", pool.stats());
    }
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
