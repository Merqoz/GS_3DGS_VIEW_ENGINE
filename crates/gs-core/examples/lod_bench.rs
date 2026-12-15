//! Times LOD selection + sorting for many copies of one scene.
//!
//! `cargo run --release -p gs-core --example lod_bench -- FILE [--copies N] [--budget N]`

use std::path::PathBuf;
use std::sync::Arc;

use glam::{Mat4, Vec3};
use gs_core::lod::{DrawList, Instance, LodBuilder, LodParams, View};
use gs_core::{SogOptions, load_asset_path};

fn main() {
    let mut args = std::env::args().skip(1);
    let mut path = None;
    let mut copies = 500usize;
    let mut budget = 2_000_000u32;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--copies" => copies = args.next().and_then(|v| v.parse().ok()).unwrap_or(copies),
            "--budget" => budget = args.next().and_then(|v| v.parse().ok()).unwrap_or(budget),
            _ => path = Some(PathBuf::from(a)),
        }
    }
    let path = path.expect("usage: lod_bench FILE [--copies N] [--budget N]");
    let asset = load_asset_path(&path, &SogOptions::default(), &|_| {}).expect("load");
    let b = asset.bounds();
    let size = b.size();
    let spacing = size.x.max(size.z) * 1.1;
    let cols = (copies as f32).sqrt().ceil() as usize;
    // Y-down capture: rotate 180 degrees about X to make it upright.
    let fix = Mat4::from_rotation_x(std::f32::consts::PI);
    let instances: Vec<Instance> = (0..copies)
        .map(|i| {
            Instance::new(
                0,
                Mat4::from_translation(Vec3::new(
                    (i % cols) as f32 * spacing,
                    0.0,
                    (i / cols) as f32 * spacing,
                )) * fix,
            )
        })
        .collect();
    let rows = copies.div_ceil(cols);
    let world = Vec3::new(cols as f32 * spacing, 0.0, rows as f32 * spacing);
    println!(
        "{} copies of {} ({:.0} m wide, spacing {:.0} m): world {:.1} x {:.1} km, {:.1} billion splats stored per copy set",
        copies,
        asset.name,
        size.x,
        spacing,
        world.x / 1000.0,
        world.z / 1000.0,
        asset.len() as f64 * copies as f64 / 1e9
    );
    let assets = vec![Arc::new(asset)];
    let (w, h) = (1920.0f32, 1080.0f32);
    let proj = glam::camera::rh::proj::directx::perspective_infinite_reverse(
        50f32.to_radians(),
        w / h,
        0.1,
    );
    let center = world * 0.5;
    let views = [
        (
            "overview of all copies",
            center + Vec3::new(0.0, world.x * 0.9, world.z * 0.6),
            center,
        ),
        (
            "mid range, low angle",
            Vec3::new(-2000.0, 600.0, center.z),
            center,
        ),
        (
            "close to one copy",
            Vec3::new(150.0, 60.0, 250.0),
            Vec3::new(0.0, 0.0, 0.0),
        ),
        (
            "street level",
            Vec3::new(30.0, 4.0, 60.0),
            Vec3::new(-40.0, 2.0, -20.0),
        ),
    ];
    let mut builder = LodBuilder::default();
    let mut list = DrawList::default();
    for (name, eye, target) in views {
        let view = View {
            view: glam::camera::rh::view::look_at_mat4(eye, target, Vec3::Y),
            proj,
            camera_position: eye,
            height_px: h,
            near: 0.05,
        };
        let params = LodParams {
            budget,
            ..Default::default()
        };
        let mut best = f32::MAX;
        for _ in 0..3 {
            let t = web_time::Instant::now();
            builder.build(&assets, &instances, &view, &params, &mut list);
            best = best.min(t.elapsed().as_secs_f32() * 1000.0);
        }
        let s = list.stats;
        println!(
            "{name:24} {:7.1} ms  {:>9} splats  {:3}/{} copies in view  {:5} nodes  detail {:.3}  thinned {:>8}  per level {:?}",
            best,
            s.splats,
            s.instances_in_view,
            s.instances,
            s.nodes,
            s.detail,
            s.thinned,
            &s.per_level[..assets[0].levels.len()]
        );
    }
}
