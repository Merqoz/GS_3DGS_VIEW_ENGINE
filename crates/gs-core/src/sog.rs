//! PlayCanvas SOG import.
//!
//! * A SOG dataset is a `meta.json` plus lossless WebP images with one pixel
//!   per splat, either as loose files or zipped into a `.sog` bundle.
//!   Versions 2 and 3 are read.
//! * A Streamed SOG scene (`lod-meta.json`) is a binary tree whose leaves
//!   point at runs of splats in SOG chunks, one set of chunks per level of
//!   detail. It loads into a [`SplatAsset`] with a matching LOD tree.
//!
//! Specs: <https://developer.playcanvas.com/user-manual/gaussian-splatting/formats/sog/>
//! and <https://developer.playcanvas.com/user-manual/gaussian-splatting/formats/streamed-sog/>.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use glam::Vec3;
use serde::Deserialize;
use serde_json::Value;

use crate::LoadError;
use crate::archive::{DirSource, FileSource, ZipSource};
use crate::asset::{LodNode, SplatAsset};
use crate::cloud::{Aabb, CloudKind, robust_bounds_of};
use crate::record::{self, NO_SH, SplatRecord};
use crate::sh::SH_C0;
use crate::stream::{NO_CHUNK, StreamChunkInfo, StreamInfo};

/// How much of a SOG scene to load.
#[derive(Clone, Copy, Debug)]
pub struct SogOptions {
    /// Streamed scenes: finer levels are loaded only while the total stays at
    /// or below this many splats. The coarsest level is always loaded.
    pub max_splats: usize,
    /// Highest SH degree kept (0 = base colour only).
    pub max_sh_degree: u8,
}

impl Default for SogOptions {
    fn default() -> Self {
        Self {
            max_splats: 10_000_000,
            max_sh_degree: 3,
        }
    }
}

#[derive(Deserialize)]
struct Meta {
    version: Option<u32>,
    count: usize,
    means: MeansMeta,
    scales: CodedMeta,
    quats: FilesMeta,
    sh0: CodedMeta,
    #[serde(rename = "shN")]
    sh_n: Option<ShNMeta>,
}

#[derive(Deserialize)]
struct MeansMeta {
    mins: [f64; 3],
    maxs: [f64; 3],
    files: Vec<String>,
}

#[derive(Deserialize)]
struct CodedMeta {
    codebook: Vec<f32>,
    files: Vec<String>,
}

#[derive(Deserialize)]
struct FilesMeta {
    files: Vec<String>,
}

#[derive(Deserialize)]
struct ShNMeta {
    /// Palette entries and SH bands. Older v2 files leave them out; then
    /// they come from the centroids image ([`read_meta`]).
    #[serde(default)]
    count: usize,
    #[serde(default)]
    bands: u32,
    codebook: Vec<f32>,
    files: Vec<String>,
}

fn malformed(msg: impl Into<String>) -> LoadError {
    LoadError::Malformed(msg.into())
}

/// Reads and parses a SOG `meta.json`, filling in what older files leave out.
fn read_meta(src: &dyn FileSource, meta_path: &str) -> Result<Meta, LoadError> {
    let mut meta = parse_meta(&src.read(meta_path)?, meta_path)?;
    if let Some(sh) = &mut meta.sh_n
        && (sh.count == 0 || sh.bands == 0)
        && let Some(file) = sh.files.first()
    {
        // 64 palette entries per row of the centroids image, `coeffs` pixels each.
        let path = format!("{}{file}", dir_of(meta_path));
        let bytes = src.read(&path)?;
        let dec = image_webp::WebPDecoder::new(std::io::Cursor::new(&bytes[..]))
            .map_err(|e| malformed(format!("{path}: {e}")))?;
        let (w, h) = dec.dimensions();
        if sh.bands == 0 {
            sh.bands = match w {
                192 => 1,
                512 => 2,
                960 => 3,
                1536 => 4,
                _ => 0,
            };
        }
        if sh.count == 0 && sh.bands > 0 {
            sh.count = 64 * h as usize;
        }
    }
    Ok(meta)
}

fn parse_meta(bytes: &[u8], path: &str) -> Result<Meta, LoadError> {
    let meta: Meta = serde_json::from_slice(bytes).map_err(|e| {
        if e.to_string().contains("codebook") {
            LoadError::Unsupported(format!(
                "{path}: this looks like the older SOGS format; re-export it as SOG \
                 (SuperSplat or splat-transform)"
            ))
        } else {
            malformed(format!("{path}: {e}"))
        }
    })?;
    let version = meta.version.unwrap_or(2);
    if !(2..=3).contains(&version) {
        return Err(LoadError::Unsupported(format!(
            "{path}: SOG version {version} (versions 2 and 3 are supported)"
        )));
    }
    let short = |cb: &[f32]| cb.len() < 256;
    if short(&meta.scales.codebook)
        || short(&meta.sh0.codebook)
        || meta.sh_n.as_ref().is_some_and(|s| short(&s.codebook))
    {
        return Err(malformed(format!(
            "{path}: a codebook has fewer than 256 entries"
        )));
    }
    Ok(meta)
}

/// The folder part of `path`, with a trailing `/` (empty for the root).
fn dir_of(path: &str) -> &str {
    match path.rfind('/') {
        Some(i) => &path[..=i],
        None => "",
    }
}

struct Image {
    width: usize,
    rgba: Vec<u8>,
}

fn read_image(src: &dyn FileSource, path: &str, min_pixels: usize) -> Result<Image, LoadError> {
    let bytes = src.read(path)?;
    let err = |e: image_webp::DecodingError| malformed(format!("{path}: {e}"));
    let mut dec = image_webp::WebPDecoder::new(std::io::Cursor::new(&bytes[..])).map_err(err)?;
    if dec.is_lossy() {
        log::warn!("{path} is lossy WebP; SOG data should be lossless");
    }
    let (w, h) = dec.dimensions();
    let size = dec
        .output_buffer_size()
        .ok_or_else(|| malformed(format!("{path}: image too large")))?;
    let mut buf = vec![0u8; size];
    dec.read_image(&mut buf).map_err(err)?;
    let pixels = w as usize * h as usize;
    if pixels < min_pixels {
        return Err(malformed(format!(
            "{path}: {pixels} pixels for {min_pixels} splats"
        )));
    }
    let rgba = if dec.has_alpha() {
        buf
    } else {
        let mut out = Vec::with_capacity(pixels * 4);
        for p in buf.as_chunks::<3>().0 {
            out.extend_from_slice(&[p[0], p[1], p[2], 255]);
        }
        out
    };
    Ok(Image {
        width: w as usize,
        rgba,
    })
}

/// SOG v3 rotation: a 24-bit exponential map.
fn quat_v3(r: u8, g: u8, b: u8) -> [f32; 4] {
    let p = Vec3::new(
        (r as f32 - 128.0) / 127.0,
        (g as f32 - 128.0) / 127.0,
        (b as f32 - 128.0) / 127.0,
    );
    let rho = p.length();
    let theta = std::f32::consts::FRAC_PI_2 * rho;
    let k = if rho > 0.0 { theta.sin() / rho } else { 0.0 };
    [theta.cos(), p.x * k, p.y * k, p.z * k]
}

/// SOG v2 rotation: smallest three components plus the index of the largest.
fn quat_v2(r: u8, g: u8, b: u8, a: u8) -> [f32; 4] {
    let comp = |c: u8| (c as f32 / 255.0 - 0.5) * std::f32::consts::SQRT_2;
    let small = [comp(r), comp(g), comp(b)];
    let largest = (a as i32 - 252).clamp(0, 3) as usize;
    let d = (1.0 - small.iter().map(|v| v * v).sum::<f32>())
        .max(0.0)
        .sqrt();
    let mut q = [0.0; 4];
    let mut rest = small.into_iter();
    for (k, v) in q.iter_mut().enumerate() {
        *v = if k == largest {
            d
        } else {
            rest.next().unwrap_or(0.0)
        };
    }
    q
}

fn normalized(q: [f32; 4]) -> [f32; 4] {
    let n = q.iter().map(|v| v * v).sum::<f32>().sqrt();
    if n > 1e-12 {
        q.map(|v| v / n)
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

/// SH coefficients per colour channel for a band count.
fn coeffs_for_bands(bands: u32) -> Option<usize> {
    match bands {
        0 => Some(0),
        1 => Some(3),
        2 => Some(8),
        3 => Some(15),
        4 => Some(24),
        _ => None,
    }
}

/// One decoded SOG dataset: records plus its SH palette rows.
struct Chunk {
    records: Vec<SplatRecord>,
    palette: Vec<u32>,
}

/// Decodes several images, on several threads when `parallel` (native).
fn read_images(
    src: &dyn FileSource,
    jobs: &[(String, usize)],
    parallel: bool,
) -> Result<Vec<Image>, LoadError> {
    #[cfg(not(target_arch = "wasm32"))]
    if parallel && jobs.len() > 1 {
        return std::thread::scope(|scope| {
            let handles: Vec<_> = jobs
                .iter()
                .map(|(path, min)| scope.spawn(move || read_image(src, path, *min)))
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err(malformed("decoding an image failed")))
                })
                .collect()
        });
    }
    let _ = parallel;
    jobs.iter()
        .map(|(path, min)| read_image(src, path, *min))
        .collect()
}

/// Decodes the SOG dataset described by `meta` (files relative to `dir`).
/// Records point at palette rows starting at `sh_row_base`. With `parallel`
/// (native only), the images and the records are decoded on several threads.
fn decode_chunk(
    src: &dyn FileSource,
    dir: &str,
    meta: &Meta,
    sh_degree: u8,
    sh_row_base: u32,
    parallel: bool,
) -> Result<Chunk, LoadError> {
    let n = meta.count;
    let version = meta.version.unwrap_or(2);
    let file = |files: &[String], k: usize, what: &str| -> Result<String, LoadError> {
        files
            .get(k)
            .map(|f| format!("{dir}{f}"))
            .ok_or_else(|| malformed(format!("{dir}meta.json: no {what} file")))
    };
    let mut jobs = vec![
        (file(&meta.means.files, 0, "means")?, n),
        (file(&meta.means.files, 1, "means")?, n),
        (file(&meta.quats.files, 0, "quats")?, n),
        (file(&meta.scales.files, 0, "scales")?, n),
        (file(&meta.sh0.files, 0, "sh0")?, n),
    ];
    // SH palette and per-splat labels.
    let mut sh_per_channel = 0;
    if let (Some(sh), true) = (&meta.sh_n, sh_degree > 0) {
        sh_per_channel = coeffs_for_bands(sh.bands)
            .ok_or_else(|| malformed(format!("{dir}meta.json: shN.bands = {}", sh.bands)))?;
        if sh_per_channel > 0 && sh.count > 0 {
            jobs.push((file(&sh.files, 0, "shN centroids")?, 0));
            jobs.push((file(&sh.files, 1, "shN labels")?, n));
        }
    }
    let mut images = read_images(src, &jobs, parallel)?.into_iter();
    let mut next = || images.next().ok_or_else(|| malformed("missing image"));
    let (means_l, means_u, quats, scales, sh0) = (next()?, next()?, next()?, next()?, next()?);

    let mut palette = Vec::new();
    let mut labels: Option<(Image, usize)> = None;
    if let (Some(sh), true) = (&meta.sh_n, jobs.len() > 5) {
        let per_channel = sh_per_channel;
        let centroids = next()?;
        let rows_needed = sh.count.div_ceil(64);
        if centroids.width < 64 * per_channel
            || centroids.rgba.len() < rows_needed * centroids.width * 4
        {
            return Err(malformed(format!(
                "{dir}: shN centroids image is too small"
            )));
        }
        let keep = per_channel.min(15);
        let mut values = vec![0f32; keep * 3];
        for entry in 0..sh.count {
            for c in 0..keep {
                let u = (entry % 64) * per_channel + c;
                let v = entry / 64;
                let px = (v * centroids.width + u) * 4;
                for ch in 0..3 {
                    values[c * 3 + ch] = sh.codebook[centroids.rgba[px + ch] as usize];
                }
            }
            record::push_sh_row(&values, sh_degree, &mut palette);
        }
        labels = Some((next()?, sh.count));
    }

    let mins = meta.means.mins;
    let maxs = meta.means.maxs;
    let cb_scale = &meta.scales.codebook;
    let cb_color = &meta.sh0.codebook;
    let decode = |i: usize| {
        let p = i * 4;
        let mut pos = [0f32; 3];
        for (k, out) in pos.iter_mut().enumerate() {
            let q = (((means_u.rgba[p + k] as u32) << 8) | means_l.rgba[p + k] as u32) as f64;
            let v = mins[k] + (maxs[k] - mins[k]) * (q / 65535.0);
            *out = (v.signum() * (v.abs().exp() - 1.0)) as f32;
        }
        let q = &quats.rgba[p..p + 4];
        let rot = normalized(if version >= 3 {
            quat_v3(q[0], q[1], q[2])
        } else {
            quat_v2(q[0], q[1], q[2], q[3])
        });
        let s = &scales.rgba[p..p + 3];
        let log_scale = [
            cb_scale[s[0] as usize],
            cb_scale[s[1] as usize],
            cb_scale[s[2] as usize],
        ];
        let c = &sh0.rgba[p..p + 4];
        let color = [
            0.5 + cb_color[c[0] as usize] * SH_C0,
            0.5 + cb_color[c[1] as usize] * SH_C0,
            0.5 + cb_color[c[2] as usize] * SH_C0,
        ];
        // v3 stores opacity with headroom above 1 (we clamp); v2 is linear.
        let opacity = if version >= 3 {
            let a = c[3] as f32 / 204.0;
            (a * a).min(1.0)
        } else {
            c[3] as f32 / 255.0
        };
        let sh_row = match &labels {
            Some((img, count)) => {
                let l = &img.rgba[p..p + 3];
                let mut label = l[0] as usize | ((l[1] as usize) << 8);
                if version >= 3 {
                    label |= (l[2] as usize) << 16;
                }
                if label < *count {
                    sh_row_base + label as u32
                } else {
                    NO_SH
                }
            }
            None => NO_SH,
        };
        SplatRecord::new(pos, rot, log_scale, opacity, color, sh_row)
    };
    let mut records = vec![SplatRecord::default(); n];
    let threads = if parallel && cfg!(not(target_arch = "wasm32")) {
        std::thread::available_parallelism().map_or(1, |t| t.get().min(4))
    } else {
        1
    };
    if threads > 1 && n > 65_536 {
        #[cfg(not(target_arch = "wasm32"))]
        std::thread::scope(|scope| {
            let part = n.div_ceil(threads);
            for (k, out) in records.chunks_mut(part).enumerate() {
                let decode = &decode;
                scope.spawn(move || {
                    for (j, r) in out.iter_mut().enumerate() {
                        *r = decode(k * part + j);
                    }
                });
            }
        });
    } else {
        for (i, r) in records.iter_mut().enumerate() {
            *r = decode(i);
        }
    }
    Ok(Chunk { records, palette })
}

/// Decodes the SOG dataset whose `meta.json` is at `meta_path`: records
/// (`sh_row` = palette entry or [`NO_SH`]) and palette rows at `sh_degree`.
pub(crate) fn decode_chunk_file(
    src: &dyn FileSource,
    meta_path: &str,
    sh_degree: u8,
) -> Result<(Vec<SplatRecord>, Vec<u32>), LoadError> {
    let meta = read_meta(src, meta_path)?;
    let degree = sh_degree.min(sh_degree_for(&meta, 3));
    let chunk = decode_chunk(src, dir_of(meta_path), &meta, degree, 0, true)?;
    if degree < sh_degree && !chunk.palette.is_empty() {
        let rows = record::convert_sh_rows(&chunk.palette, degree, sh_degree);
        return Ok((chunk.records, rows));
    }
    Ok((chunk.records, chunk.palette))
}

fn sh_degree_for(meta: &Meta, max: u8) -> u8 {
    match &meta.sh_n {
        Some(sh) if sh.count > 0 => (sh.bands.min(3) as u8).min(max),
        _ => 0,
    }
}

/// Loads a single SOG dataset (`meta_path` points at its `meta.json`).
pub fn load_single(
    src: &dyn FileSource,
    meta_path: &str,
    name: &str,
    opts: &SogOptions,
    progress: &dyn Fn(f32),
) -> Result<SplatAsset, LoadError> {
    let meta = read_meta(src, meta_path)?;
    progress(0.1);
    let sh_degree = sh_degree_for(&meta, opts.max_sh_degree.min(3));
    let chunk = decode_chunk(src, dir_of(meta_path), &meta, sh_degree, 0, true)?;
    progress(1.0);
    let n = chunk.records.len();
    let mut bounds = Aabb::EMPTY;
    for r in &chunk.records {
        bounds.extend(Vec3::from_array(r.pos));
    }
    let framing_bounds = robust_bounds_of(n, |i| chunk.records[i].pos, 0.02);
    let mut asset = SplatAsset {
        name: name.to_string(),
        kind: CloudKind::Gaussian,
        records: chunk.records,
        sh_degree,
        sh_rows: chunk.palette,
        levels: vec![0],
        skipped_levels: Vec::new(),
        nodes: vec![LodNode::new(bounds, None)],
        ranges: vec![[0, n as u32]],
        framing_bounds,
        leaves: Vec::new(),
        leaf_span: Vec::new(),
        stream: None,
    };
    asset.split_spatially(crate::asset::LEAF_SPLATS);
    asset.finish();
    asset.validate().map_err(malformed)?;
    Ok(asset)
}

/// A tree node while parsing `lod-meta.json`.
struct ParsedNode {
    bounds: Aabb,
    children: Option<[u32; 2]>,
    /// Per level: `[file, offset, count]`.
    lods: Vec<Option<[u32; 3]>>,
}

fn parse_vec3(v: &Value) -> Option<Vec3> {
    let a = v.as_array()?;
    if a.len() != 3 {
        return None;
    }
    Some(Vec3::new(
        a[0].as_f64()? as f32,
        a[1].as_f64()? as f32,
        a[2].as_f64()? as f32,
    ))
}

fn flatten(
    v: &Value,
    levels: usize,
    depth: usize,
    out: &mut Vec<ParsedNode>,
) -> Result<u32, LoadError> {
    if depth > 96 {
        return Err(malformed("lod-meta.json: tree is too deep"));
    }
    let bound = &v["bound"];
    let bounds = match (parse_vec3(&bound["min"]), parse_vec3(&bound["max"])) {
        (Some(min), Some(max)) => Aabb { min, max },
        _ => return Err(malformed("lod-meta.json: node without a valid bound")),
    };
    let index = out.len();
    out.push(ParsedNode {
        bounds,
        children: None,
        lods: vec![None; levels],
    });
    if let Some(children) = v.get("children").and_then(Value::as_array) {
        if children.len() != 2 {
            return Err(malformed(format!(
                "lod-meta.json: a node has {} children (expected 2)",
                children.len()
            )));
        }
        let a = flatten(&children[0], levels, depth + 1, out)?;
        let b = flatten(&children[1], levels, depth + 1, out)?;
        out[index].children = Some([a, b]);
    } else if let Some(lods) = v.get("lods").and_then(Value::as_object) {
        for (key, e) in lods {
            let level: usize = key
                .parse()
                .map_err(|_| malformed(format!("lod-meta.json: bad level key '{key}'")))?;
            let field = |k: &str| e.get(k).and_then(Value::as_u64).map(|x| x as u32);
            match (field("file"), field("offset"), field("count")) {
                (Some(f), Some(o), Some(c)) if level < levels => {
                    out[index].lods[level] = Some([f, o, c]);
                }
                (Some(_), Some(_), Some(_)) => {}
                _ => return Err(malformed("lod-meta.json: bad lods entry")),
            }
        }
    }
    Ok(index as u32)
}

/// Loads a Streamed SOG scene (`index_path` points at its `lod-meta.json`).
/// Levels that do not fit `opts.max_splats` stay in `source` and can be
/// streamed later (see `SplatAsset::stream`).
pub fn load_streamed(
    source: Arc<dyn FileSource>,
    index_path: &str,
    name: &str,
    opts: &SogOptions,
    progress: &dyn Fn(f32),
) -> Result<SplatAsset, LoadError> {
    let src = source.as_ref();
    let root: Value = serde_json::from_slice(&src.read(index_path)?)
        .map_err(|e| malformed(format!("{index_path}: {e}")))?;
    if let Some(v) = root.get("version").and_then(Value::as_u64)
        && v > 1
    {
        return Err(LoadError::Unsupported(format!(
            "Streamed SOG version {v} (version 1 is supported)"
        )));
    }
    let level_count =
        root.get("lodLevels")
            .and_then(Value::as_u64)
            .filter(|&l| (1..=32).contains(&l))
            .ok_or_else(|| malformed("lod-meta.json: missing lodLevels"))? as usize;
    let filenames: Vec<String> = root
        .get("filenames")
        .and_then(Value::as_array)
        .ok_or_else(|| malformed("lod-meta.json: missing filenames"))?
        .iter()
        .map(|f| f.as_str().unwrap_or_default().to_string())
        .collect();
    if root.get("environment").is_some() {
        log::warn!("{index_path}: the environment splats are not loaded yet");
    }
    let mut nodes = Vec::new();
    flatten(&root["tree"], level_count, 0, &mut nodes)?;

    // Splats per level, and which levels fit the budget (finest first).
    let mut totals = vec![0u64; level_count];
    for node in nodes.iter().filter(|n| n.children.is_none()) {
        for (level, lod) in node.lods.iter().enumerate() {
            if let Some([_, _, count]) = lod {
                totals[level] += *count as u64;
            }
        }
    }
    let coarsest = (0..level_count)
        .rev()
        .find(|&l| totals[l] > 0)
        .ok_or_else(|| malformed("lod-meta.json: the scene has no splats"))?;
    let mut finest = coarsest;
    while finest > 0 && totals[finest - 1..=coarsest].iter().sum::<u64>() <= opts.max_splats as u64
    {
        finest -= 1;
    }
    let levels: Vec<usize> = (finest..=coarsest).filter(|&l| totals[l] > 0).collect();
    let slots = levels.len();

    // Record ranges: leaves in depth-first order, level by level.
    let mut ranges = vec![[0u32; 2]; nodes.len() * slots];
    let mut runs: BTreeMap<u32, Vec<[u32; 3]>> = BTreeMap::new(); // file -> [src, dst, count]
    let mut cursor = 0u64;
    for (slot, &level) in levels.iter().enumerate() {
        for (i, node) in nodes.iter().enumerate() {
            if node.children.is_some() {
                continue;
            }
            let count = node.lods[level].map_or(0, |l| l[2]);
            ranges[i * slots + slot] = [cursor as u32, count];
            if let Some([file, offset, count]) = node.lods[level] {
                runs.entry(file)
                    .or_default()
                    .push([offset, cursor as u32, count]);
            }
            cursor += count as u64;
        }
        for i in (0..nodes.len()).rev() {
            if let Some([a, b]) = nodes[i].children {
                let ra = ranges[a as usize * slots + slot];
                let rb = ranges[b as usize * slots + slot];
                ranges[i * slots + slot] = [ra[0], ra[1] + rb[1]];
            }
        }
    }
    if cursor > u32::MAX as u64 / 2 {
        return Err(LoadError::Unsupported(format!(
            "{cursor} splats in one scene"
        )));
    }
    let total = cursor as usize;

    // Chunk metadata, SH degree and palette offsets.
    let index_dir = dir_of(index_path);
    let mut chunks = Vec::with_capacity(runs.len());
    for (&file, file_runs) in &runs {
        let rel = filenames
            .get(file as usize)
            .ok_or_else(|| malformed(format!("lod-meta.json: file index {file} out of range")))?;
        let meta_path = format!("{index_dir}{rel}");
        let meta = read_meta(src, &meta_path)?;
        if file_runs
            .iter()
            .any(|r| (r[0] + r[2]) as usize > meta.count)
        {
            return Err(malformed(format!(
                "{meta_path}: a run is outside the chunk"
            )));
        }
        chunks.push((meta_path, meta, file_runs.clone()));
    }
    let max_degree = opts.max_sh_degree.min(3);
    let sh_degree = chunks
        .iter()
        .map(|(_, m, _)| sh_degree_for(m, max_degree))
        .max()
        .unwrap_or(0);
    // The finer levels that were left out can be streamed later.
    let stream = stream_info(
        &nodes, &totals, finest, &filenames, index_dir, sh_degree, &source,
    )?;
    let mut sh_base = Vec::with_capacity(chunks.len());
    let mut palette_rows = 0u32;
    for (_, meta, _) in &chunks {
        sh_base.push(palette_rows);
        if sh_degree > 0 {
            palette_rows += meta.sh_n.as_ref().map_or(0, |s| s.count as u32);
        }
    }
    progress(0.02);

    let mut records = vec![SplatRecord::default(); total];
    let mut sh_rows = vec![0u32; palette_rows as usize * record::sh_words(sh_degree)];
    let words = record::sh_words(sh_degree);
    let n_chunks = chunks.len();
    let mut place = |k: usize, chunk: Chunk| {
        for &[src_at, dst, count] in &chunks[k].2 {
            let (s, d, c) = (src_at as usize, dst as usize, count as usize);
            records[d..d + c].copy_from_slice(&chunk.records[s..s + c]);
        }
        let at = sh_base[k] as usize * words;
        sh_rows[at..at + chunk.palette.len()].copy_from_slice(&chunk.palette);
    };
    let decode = |k: usize| {
        let (meta_path, meta, _) = &chunks[k];
        decode_chunk(src, dir_of(meta_path), meta, sh_degree, sh_base[k], false)
    };
    for_each_parallel(
        n_chunks,
        decode,
        |k, chunk| {
            place(k, chunk?);
            Ok(())
        },
        &|done| progress(0.02 + 0.96 * done as f32 / n_chunks.max(1) as f32),
    )?;

    let coarse = ranges[slots - 1];
    let framing_bounds = robust_bounds_of(
        coarse[1] as usize,
        |i| records[coarse[0] as usize + i].pos,
        0.02,
    );
    let mut asset = SplatAsset {
        name: name.to_string(),
        kind: CloudKind::Gaussian,
        records,
        sh_degree,
        sh_rows,
        levels: levels.iter().map(|&l| l as u8).collect(),
        skipped_levels: (0..finest).map(|l| l as u8).collect(),
        nodes: nodes
            .iter()
            .map(|n| LodNode::new(n.bounds, n.children))
            .collect(),
        ranges,
        framing_bounds,
        leaves: Vec::new(),
        leaf_span: Vec::new(),
        stream,
    };
    asset.finish();
    asset.validate().map_err(malformed)?;
    progress(1.0);
    Ok(asset)
}

/// Where the runs of the levels finer than `finest` are, per leaf (in
/// depth-first order, as `SplatAsset::leaves`).
fn stream_info(
    nodes: &[ParsedNode],
    totals: &[u64],
    finest: usize,
    filenames: &[String],
    index_dir: &str,
    sh_degree: u8,
    source: &Arc<dyn FileSource>,
) -> Result<Option<Arc<StreamInfo>>, LoadError> {
    let levels: Vec<usize> = (0..finest).filter(|&l| totals[l] > 0).collect();
    if levels.is_empty() {
        return Ok(None);
    }
    let n_leaves = nodes.iter().filter(|n| n.children.is_none()).count();
    let mut runs = vec![[NO_CHUNK, 0, 0]; n_leaves * levels.len()];
    let mut chunk_of_file: BTreeMap<u32, (u32, usize)> = BTreeMap::new(); // file -> (chunk, level)
    for (leaf, node) in nodes.iter().filter(|n| n.children.is_none()).enumerate() {
        for (slot, &level) in levels.iter().enumerate() {
            if let Some([file, offset, count]) = node.lods[level] {
                let next = chunk_of_file.len() as u32;
                let (chunk, _) = *chunk_of_file.entry(file).or_insert((next, level));
                runs[leaf * levels.len() + slot] = [chunk, offset, count];
            }
        }
    }
    let mut chunks = vec![None; chunk_of_file.len()];
    for (&file, &(chunk, level)) in &chunk_of_file {
        let rel = filenames
            .get(file as usize)
            .ok_or_else(|| malformed(format!("lod-meta.json: file index {file} out of range")))?;
        let meta_path = format!("{index_dir}{rel}");
        let meta = read_meta(source.as_ref(), &meta_path)?;
        chunks[chunk as usize] = Some(StreamChunkInfo {
            meta_path,
            level: level as u8,
            count: meta.count as u32,
            palette_rows: if sh_degree > 0 {
                meta.sh_n.as_ref().map_or(0, |s| s.count as u32)
            } else {
                0
            },
        });
    }
    let chunks: Vec<StreamChunkInfo> = chunks.into_iter().flatten().collect();
    if runs
        .iter()
        .any(|r| r[0] != NO_CHUNK && (r[1] + r[2]) > chunks[r[0] as usize].count)
    {
        return Err(malformed("lod-meta.json: a run is outside its chunk"));
    }
    let max_palette_rows = chunks.iter().map(|c| c.palette_rows).max().unwrap_or(0);
    Ok(Some(Arc::new(StreamInfo {
        levels: levels.iter().map(|&l| l as u8).collect(),
        chunks,
        runs,
        sh_degree,
        max_palette_rows,
        source: source.clone(),
    })))
}

/// Runs `work(k)` for `k in 0..n` (on several threads where available) and
/// hands each result to `done` on the calling thread, in completion order.
fn for_each_parallel<T: Send>(
    n: usize,
    work: impl Fn(usize) -> Result<T, LoadError> + Sync,
    mut done: impl FnMut(usize, Result<T, LoadError>) -> Result<(), LoadError>,
    progress: &dyn Fn(usize),
) -> Result<(), LoadError> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        let threads = std::thread::available_parallelism()
            .map_or(1, |t| t.get())
            .clamp(1, 8)
            .min(n.max(1));
        let next = AtomicUsize::new(0);
        let stop = AtomicBool::new(false);
        let (tx, rx) = std::sync::mpsc::channel::<(usize, Result<T, LoadError>)>();
        std::thread::scope(|scope| {
            for _ in 0..threads {
                let tx = tx.clone();
                let (next, stop, work) = (&next, &stop, &work);
                scope.spawn(move || {
                    loop {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        if k >= n || stop.load(Ordering::Relaxed) {
                            break;
                        }
                        if tx.send((k, work(k))).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(tx);
            let mut finished = 0;
            for (k, result) in rx {
                if let Err(e) = done(k, result) {
                    stop.store(true, Ordering::Relaxed);
                    return Err(e);
                }
                finished += 1;
                progress(finished);
            }
            Ok(())
        })
    }
    #[cfg(target_arch = "wasm32")]
    {
        for k in 0..n {
            done(k, work(k))?;
            progress(k + 1);
        }
        Ok(())
    }
}

/// Loads a SOG dataset or Streamed SOG scene from a zip archive in memory
/// (a `.sog` bundle, or a zipped folder with `lod-meta.json` or `meta.json`).
pub fn load_zip(
    name: &str,
    bytes: Arc<Vec<u8>>,
    opts: &SogOptions,
    progress: &dyn Fn(f32),
) -> Result<SplatAsset, LoadError> {
    load_zip_source(name, ZipSource::from_bytes(bytes)?, opts, progress)
}

/// Like [`load_zip`] for an archive on disk; streamed levels are read from
/// the file when needed, so the archive is never held in memory.
pub fn load_zip_path(
    path: &Path,
    opts: &SogOptions,
    progress: &dyn Fn(f32),
) -> Result<SplatAsset, LoadError> {
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("scene")
        .to_string();
    load_zip_source(&name, ZipSource::open(path)?, opts, progress)
}

fn load_zip_source(
    name: &str,
    zip: ZipSource,
    opts: &SogOptions,
    progress: &dyn Fn(f32),
) -> Result<SplatAsset, LoadError> {
    if let Some(index) = zip.find("lod-meta.json") {
        load_streamed(Arc::new(zip), &index, name, opts, progress)
    } else if let Some(meta) = zip.find("meta.json") {
        load_single(&zip, &meta, name, opts, progress)
    } else {
        Err(LoadError::Unsupported(
            "the archive has no lod-meta.json or meta.json, so it is not a SOG scene".into(),
        ))
    }
}

/// Loads from a folder: `path` is a `lod-meta.json` or a SOG `meta.json`.
pub fn load_dir(
    path: &Path,
    opts: &SogOptions,
    progress: &dyn Fn(f32),
) -> Result<SplatAsset, LoadError> {
    let root = path.parent().unwrap_or(Path::new(".")).to_path_buf();
    let file = path
        .file_name()
        .and_then(|f| f.to_str())
        .unwrap_or_default()
        .to_string();
    let name = root
        .file_name()
        .and_then(|f| f.to_str())
        .unwrap_or("scene")
        .to_string();
    let src = DirSource { root };
    if file.eq_ignore_ascii_case("lod-meta.json") {
        load_streamed(Arc::new(src), &file, &name, opts, progress)
    } else {
        load_single(&src, &file, &name, opts, progress)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::archive::tests::make_zip;

    fn webp(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        image_webp::WebPEncoder::new(&mut out)
            .encode(rgba, w, h, image_webp::ColorType::Rgba8)
            .unwrap();
        out
    }

    #[test]
    fn rotations_decode_to_unit_quaternions() {
        // v3: zero vector is the identity; a full +x vector is 180° about x.
        let q = quat_v3(128, 128, 128);
        assert!((q[0] - 1.0).abs() < 1e-6 && q[1].abs() < 1e-6);
        let q = quat_v3(255, 128, 128);
        assert!(q[0].abs() < 1e-3 && (q[1] - 1.0).abs() < 1e-3);
        // v2: largest = w (mode 0), others zero -> identity.
        let q = normalized(quat_v2(128, 128, 128, 252));
        assert!((q[0] - 1.0).abs() < 1e-2);
        // v2: largest = z (mode 3).
        let q = normalized(quat_v2(128, 128, 128, 255));
        assert!((q[3] - 1.0).abs() < 1e-2);
    }

    /// A 3-splat SOG v3 dataset with an SH palette of 2 entries.
    fn tiny_sog(dir: &str) -> Vec<(String, Vec<u8>)> {
        let (w, h) = (2u32, 2u32);
        let px = |vals: [[u8; 4]; 3]| {
            let mut v = vec![0u8; 16];
            for (i, p) in vals.iter().enumerate() {
                v[i * 4..i * 4 + 4].copy_from_slice(p);
            }
            v
        };
        let meta = serde_json::json!({
            "version": 3,
            "count": 3,
            "means": {"mins": [-1.0, -1.0, -1.0], "maxs": [1.0, 1.0, 1.0],
                      "files": ["means_l.webp", "means_u.webp"]},
            "scales": {"codebook": (0..256).map(|i| -5.0 + i as f32 * 0.02).collect::<Vec<_>>(),
                       "files": ["scales.webp"]},
            "quats": {"files": ["quats.webp"]},
            "sh0": {"codebook": (0..256).map(|i| (i as f32 - 128.0) / 64.0).collect::<Vec<_>>(),
                    "files": ["sh0.webp"]},
            "shN": {"count": 2, "bands": 1,
                    "codebook": (0..256).map(|i| (i as f32 - 128.0) / 128.0).collect::<Vec<_>>(),
                    "files": ["shN_centroids.webp", "shN_labels.webp"]},
        });
        // Means: splat 0 at the log-domain midpoint (0), splat 1 at max, splat 2 at min.
        let means_u = px([[127, 127, 127, 255], [255, 255, 255, 255], [0, 0, 0, 255]]);
        let means_l = px([[255, 255, 255, 255], [255, 255, 255, 255], [0, 0, 0, 255]]);
        let quats = px([[128, 128, 128, 255]; 3]);
        let scales = px([[0, 128, 255, 255]; 3]);
        // Colour index 128 -> f_dc 0 -> 0.5; alpha 204 -> opacity 1.
        let sh0 = px([
            [128, 192, 64, 204],
            [128, 128, 128, 102],
            [128, 128, 128, 0],
        ]);
        let labels = px([[1, 0, 0, 255], [0, 0, 0, 255], [7, 0, 0, 255]]);
        // 64 * 3 coefficients wide, one row; entry 1 has coefficient values 1.0 (index 255).
        let mut centroids = vec![128u8; 192 * 4];
        for c in 0..3 {
            let at = (3 + c) * 4;
            centroids[at..at + 3].copy_from_slice(&[255, 255, 255]);
        }
        vec![
            (
                format!("{dir}meta.json"),
                serde_json::to_vec(&meta).unwrap(),
            ),
            (format!("{dir}means_l.webp"), webp(w, h, &means_l)),
            (format!("{dir}means_u.webp"), webp(w, h, &means_u)),
            (format!("{dir}quats.webp"), webp(w, h, &quats)),
            (format!("{dir}scales.webp"), webp(w, h, &scales)),
            (format!("{dir}sh0.webp"), webp(w, h, &sh0)),
            (format!("{dir}shN_labels.webp"), webp(w, h, &labels)),
            (format!("{dir}shN_centroids.webp"), webp(192, 1, &centroids)),
        ]
    }

    fn zip_of(files: &[(String, Vec<u8>)]) -> Vec<u8> {
        let refs: Vec<(&str, &[u8], bool)> = files
            .iter()
            .map(|(n, d)| (n.as_str(), d.as_slice(), false))
            .collect();
        make_zip(&refs)
    }

    #[test]
    fn single_sog_decodes_per_the_spec() {
        let zip = zip_of(&tiny_sog(""));
        let a = load_zip("tiny", Arc::new(zip), &SogOptions::default(), &|_| {}).unwrap();
        assert_eq!(a.len(), 3);
        assert_eq!(a.sh_degree, 1);
        let e1 = std::f32::consts::E - 1.0;
        // Records are shuffled at load time: find them by position.
        let find = |x: f32| {
            *a.records
                .iter()
                .find(|r| (r.pos[0] - x).abs() < 1e-3)
                .expect("splat")
        };
        // q = 0x7fff -> just below the midpoint 0.
        let (r0, r1, r2) = (find(0.0), find(e1), find(-e1));
        assert!((r2.pos[2] + e1).abs() < 1e-3);
        let r = &r0;
        assert!((r.color()[0] - 0.5).abs() < 1e-3);
        assert!((r.color()[1] - (0.5 + SH_C0)).abs() < 1e-3);
        assert!((r.opacity() - 1.0).abs() < 1e-3);
        assert!((r1.opacity() - 0.25).abs() < 1e-3);
        assert!((r.log_scale()[0] + 5.0).abs() < 1e-2);
        assert!((r.rotation()[0] - 1.0).abs() < 1e-3);
        // Labels: splat 0 -> entry 1, splat 1 -> entry 0, splat 2 out of range.
        assert_eq!(r0.sh_row, 1);
        assert_eq!(r1.sh_row, 0);
        assert_eq!(r2.sh_row, NO_SH);
        let words = record::sh_words(1);
        let row1 = &a.sh_rows[words..2 * words];
        assert!((record::from_f16(row1[0] as u16) - 1.0).abs() < 1e-2);
        let row0 = &a.sh_rows[..words];
        assert!(record::from_f16(row0[0] as u16).abs() < 1e-2);
    }

    #[test]
    fn streamed_sog_builds_a_contiguous_lod_tree() {
        // Two levels: level 0 = chunk "0_0" (3 splats), level 1 = chunk "1_0".
        // Leaves: A has 2 splats at level 0 and 1 at level 1; B has 1 and 1.
        let mut files = tiny_sog("0_0/");
        files.extend(tiny_sog("1_0/"));
        let lod = serde_json::json!({
            "version": 1, "lodLevels": 2,
            "filenames": ["0_0/meta.json", "1_0/meta.json"],
            "tree": {"bound": {"min": [-2, -2, -2], "max": [2, 2, 2]}, "children": [
                {"bound": {"min": [-2, -2, -2], "max": [0, 2, 2]},
                 "lods": {"0": {"file": 0, "offset": 0, "count": 2},
                          "1": {"file": 1, "offset": 0, "count": 1}}},
                {"bound": {"min": [0, -2, -2], "max": [2, 2, 2]},
                 "lods": {"0": {"file": 0, "offset": 2, "count": 1},
                          "1": {"file": 1, "offset": 2, "count": 1}}}
            ]}
        });
        files.push(("lod-meta.json".into(), serde_json::to_vec(&lod).unwrap()));
        let zip = zip_of(&files);
        let zip = Arc::new(zip);
        let a = load_zip("scene", zip.clone(), &SogOptions::default(), &|_| {}).unwrap();
        assert_eq!(a.levels, vec![0, 1]);
        assert_eq!(a.level_sizes(), vec![3, 2]);
        assert_eq!(a.nodes.len(), 3);
        assert_eq!(a.range(1, 0), [0, 2]);
        assert_eq!(a.range(2, 0), [2, 1]);
        assert_eq!(a.range(1, 1), [3, 1]);
        assert_eq!(a.range(2, 1), [4, 1]);
        // Level 1, leaf B = chunk 1_0 splat 2 (at the minimum corner).
        assert!(a.records[4].pos[0] < -1.0);
        // Two palettes of 2 rows; chunk 1_0's rows start at 2.
        assert_eq!(a.sh_rows.len(), 4 * record::sh_words(1));
        assert_eq!(a.records[3].sh_row, 3); // chunk 1_0 splat 0 -> its entry 1
        assert_eq!(a.leaves, vec![1, 2]);
        assert_eq!(a.leaf_span[0], [0, 2]);
        // A budget of 2 splats keeps only the coarse level.
        let opts = SogOptions {
            max_splats: 2,
            ..Default::default()
        };
        let a = load_zip("scene", zip.clone(), &opts, &|_| {}).unwrap();
        assert_eq!(a.levels, vec![1]);
        assert_eq!(a.skipped_levels, vec![0]);
        assert_eq!(a.range(0, 0), [0, 2]);
        // The skipped level can be streamed, leaf by leaf.
        let stream = a.stream.clone().expect("level 0 is streamable");
        assert_eq!(stream.levels, vec![0]);
        assert_eq!(stream.chunks.len(), 1);
        assert_eq!(stream.run(0, 0), Some([0, 0, 2]));
        assert_eq!(stream.run(1, 0), Some([0, 2, 1]));
        let chunk = stream.decode_chunk(0).unwrap();
        assert_eq!(chunk.records.len(), 3);
        assert_eq!(chunk.palette.len(), 2 * record::sh_words(1));
        // Same splats as the fully loaded level 0 (records 0..2 = leaf A).
        let full = load_zip("scene", zip.clone(), &SogOptions::default(), &|_| {}).unwrap();
        let key = |r: &SplatRecord| r.pos.map(f32::to_bits);
        let mut streamed: Vec<_> = chunk.records[0..2].iter().map(key).collect();
        let mut loaded: Vec<_> = full.records[0..2].iter().map(key).collect();
        streamed.sort_unstable();
        loaded.sort_unstable();
        assert_eq!(streamed, loaded);

        // A streamer decodes the chunk on its worker and fills the pool.
        use crate::stream::{AssetPoolBases, PoolLayout, PoolWrite, Streamer, Wanted};
        let a = Arc::new(a);
        let layout = PoolLayout {
            blocks: 2,
            palette_slots: 1,
            rows_per_palette: 2,
        };
        let bases = vec![AssetPoolBases {
            records: 1000,
            sh_rows: 50,
        }];
        let mut streamer = Streamer::new(layout, vec![a.clone()], bases, 1, || {});
        let want = |leaf| Wanted {
            asset: 0,
            leaf,
            slot: 0,
            distance: 1.0,
            drawn: false,
        };
        streamer.plan(&[want(0), want(1)]);
        let mut writes = Vec::new();
        let start = web_time::Instant::now();
        while streamer.is_busy() {
            writes.extend(streamer.update(true));
            assert!(start.elapsed().as_secs() < 10, "decode timed out");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(streamer.stats().pool.runs, 2);
        assert_eq!(streamer.stats().chunks_decoded, 1);
        let blocks = writes
            .iter()
            .filter(|w| matches!(w, PoolWrite::Block { .. }))
            .count();
        assert_eq!(blocks, 2);
        assert!(
            writes
                .iter()
                .any(|w| matches!(w, PoolWrite::Palette { slot: 0, .. }))
        );
        let views = streamer.views();
        let view = views[0].as_ref().unwrap();
        assert_eq!(view.pool_base, 1000);
        let run = view.resident(0, 0).unwrap();
        assert_eq!(run.records.len(), 2);
        // SH rows point into palette slot 0 (rows 50 and 51 of the asset).
        assert!(
            run.records
                .iter()
                .all(|r| r.sh_row == NO_SH || (50..52).contains(&r.sh_row))
        );
        // Asking again: everything is resident, nothing to decode.
        streamer.plan(&[want(0), want(1)]);
        assert!(!streamer.is_busy());
    }
}
