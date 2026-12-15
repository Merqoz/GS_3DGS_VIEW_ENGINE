//! Prints what a scene file contains after loading it as an asset.
//!
//! `cargo run --release -p gs-core --example inspect -- FILE [--max-splats N]`

use std::path::PathBuf;

use gs_core::{SogOptions, load_asset_path};

fn main() {
    let mut args = std::env::args().skip(1);
    let mut path = None;
    let mut opts = SogOptions::default();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--max-splats" => {
                opts.max_splats = args
                    .next()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(opts.max_splats)
            }
            _ => path = Some(PathBuf::from(a)),
        }
    }
    let Some(path) = path else {
        eprintln!("usage: inspect FILE [--max-splats N]");
        std::process::exit(2);
    };
    let t = web_time::Instant::now();
    let asset = match load_asset_path(&path, &opts, &|_| {}) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    };
    println!(
        "{}: loaded in {:.2} s",
        asset.name,
        t.elapsed().as_secs_f32()
    );
    println!(
        "splats: {} ({} MB as records)",
        asset.len(),
        (asset.len() * 40) >> 20
    );
    println!(
        "levels: {:?} (sizes {:?}), skipped {:?}",
        asset.levels,
        asset.level_sizes(),
        asset.skipped_levels
    );
    let leaves = asset.nodes.iter().filter(|n| n.children.is_none()).count();
    println!("nodes: {} ({} leaves)", asset.nodes.len(), leaves);
    println!(
        "SH degree: {} ({} rows)",
        asset.sh_degree,
        asset.sh_rows.len() / gs_core::record::sh_words(asset.sh_degree).max(1)
    );
    let b = asset.bounds();
    println!("bounds: {:?} .. {:?}", b.min, b.max);
    let f = asset.framing_bounds;
    println!("framing bounds: {:?} .. {:?}", f.min, f.max);
    // Where is most of the content along Y? (helps to pick the up axis)
    let coarse = asset.range(0, asset.level_count() - 1);
    let mut ys: Vec<f32> = asset.records[coarse[0] as usize..(coarse[0] + coarse[1]) as usize]
        .iter()
        .map(|r| r.pos[1])
        .collect();
    ys.sort_by(f32::total_cmp);
    let q = |p: f32| ys[((ys.len() - 1) as f32 * p) as usize];
    println!(
        "y percentiles 5/50/95: {:.2} / {:.2} / {:.2}",
        q(0.05),
        q(0.5),
        q(0.95)
    );
    if let Some(stream) = &asset.stream {
        println!(
            "streamable: levels {:?}, {} splats in {} chunks (palettes up to {} rows)",
            stream.levels,
            stream.total_splats(),
            stream.chunks.len(),
            stream.max_palette_rows
        );
        // Run sizes of the finest level per leaf, and the densest leaves.
        let mut runs: Vec<(u32, usize)> = (0..asset.leaves.len())
            .map(|k| (stream.run_count(k, 0), k))
            .filter(|r| r.0 > 0)
            .collect();
        runs.sort_unstable();
        let q = |p: f32| runs[((runs.len() - 1) as f32 * p) as usize].0;
        println!(
            "finest runs per leaf: {} leaves, sizes 50/90/99/max: {} / {} / {} / {}",
            runs.len(),
            q(0.5),
            q(0.9),
            q(0.99),
            q(1.0)
        );
        let mut dense: Vec<(f32, usize)> = runs
            .iter()
            .map(|&(n, k)| {
                let node = &asset.nodes[asset.leaves[k] as usize];
                (n as f32 / node.area.max(1e-6), k)
            })
            .collect();
        dense.sort_by(|a, b| b.0.total_cmp(&a.0));
        for &(density, k) in dense.iter().take(5) {
            let node = &asset.nodes[asset.leaves[k] as usize];
            println!(
                "  dense leaf {k}: {} splats, centre {:.1?}, radius {:.1}, {:.0} splats/m2",
                stream.run_count(k, 0),
                node.center.to_array(),
                node.radius,
                density
            );
        }
    }
    asset.validate().expect("asset is consistent");
    println!("validate: ok");
}
