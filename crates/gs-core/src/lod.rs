//! Level of detail: which splats of which instances to draw, back to front.
//!
//! Every instance walks its asset's LOD tree in the asset's own coordinates:
//!
//! * nodes outside the (slightly widened) view frustum are skipped;
//! * a node's projected size (its box as seen from the camera) decides its
//!   level: the coarsest level that has at least `detail` splats per pixel of
//!   projected area. Close-up priority multiplies that for parts within an
//!   instance's `fine_distance`, more the closer they are, so what is near
//!   the camera keeps its detail when the budget is tight;
//! * an interior node whose coarsest level is already detailed enough is
//!   drawn whole at that level, so a far-away instance costs only a few nodes;
//! * below the coarsest level, splats are thinned: each leaf contributes a
//!   prefix of its (shuffled) records, drawn larger to keep the coverage.
//!
//! One `detail` value is shared by all instances and lowered until the total
//! fits the splat budget, so the budget goes where it is most visible. The
//! chosen splats become a list of `(record, instance)` entries, sorted back to
//! front with a counting sort on 16-bit depth keys.
//!
//! Levels finer than the loaded ones can be streamed (`crate::stream`): a leaf
//! within an instance's `fine_distance` of the camera that wants more detail
//! than its finest loaded level asks for a streamed level ([`DrawList::wanted`])
//! and draws it once it is resident, the loaded level until then.

use std::sync::Arc;

use glam::{Mat4, Vec3, Vec4, Vec4Swizzles};

use crate::asset::SplatAsset;
use crate::cloud::Aabb;
use crate::record::SplatRecord;
use crate::stream::{BLOCK, StreamView, Wanted};

/// One splat to draw: `[record index in its asset, tag]`, where the tag packs
/// the instance (bits 0–19), a size boost code (20–27, see [`boost_of`]) and
/// the LOD level as numbered in the file (28–31, finest = 0, at most 15).
/// The same layout is unpacked in `preprocess.wgsl`.
pub type DrawEntry = [u32; 2];

/// Instances addressable by a [`DrawEntry`] (20 bits).
pub const MAX_INSTANCES: usize = 1 << 20;

/// Size multiplier for a boost code: `2^(code / 32)`.
pub fn boost_of(code: u32) -> f32 {
    (code as f32 / 32.0).exp2()
}

fn boost_code(keep: f32) -> u32 {
    if keep >= 1.0 {
        0
    } else {
        // 1/sqrt(keep) keeps the covered area when only `keep` of the splats remain.
        ((-0.5 * keep.max(1e-12).log2()) * 32.0)
            .round()
            .clamp(0.0, 255.0) as u32
    }
}

/// Pack a draw entry's tag (levels above 15 count as 15).
pub fn tag(instance: u32, boost_code: u32, level: u32) -> u32 {
    (instance & 0xf_ffff) | ((boost_code & 0xff) << 20) | (level.min(15) << 28)
}

/// The instance of a tag.
pub fn tag_instance(tag: u32) -> u32 {
    tag & 0xf_ffff
}

/// The size boost code of a tag.
pub fn tag_boost(tag: u32) -> u32 {
    (tag >> 20) & 0xff
}

/// The LOD level of a tag.
pub fn tag_level(tag: u32) -> u32 {
    tag >> 28
}

/// One placed copy of an asset.
#[derive(Clone, Copy, Debug)]
pub struct Instance {
    /// Index into the asset list passed with it.
    pub asset: u32,
    /// Asset-to-world transform.
    pub model: Mat4,
    /// Only splats inside this box (asset space) are drawn.
    pub crop: Option<Aabb>,
    /// Streamed (finer) levels are used only for the parts of the asset
    /// within this distance of the camera, in world units (0 = never).
    pub fine_distance: f32,
}

impl Instance {
    pub fn new(asset: u32, model: Mat4) -> Self {
        Self {
            asset,
            model,
            crop: None,
            fine_distance: 0.0,
        }
    }
}

/// The camera for LOD selection.
#[derive(Clone, Copy, Debug)]
pub struct View {
    /// World-to-view (right-handed, the camera looks down -Z).
    pub view: Mat4,
    /// Projection; only its x/y focal terms are used.
    pub proj: Mat4,
    pub camera_position: Vec3,
    /// Viewport height in pixels.
    pub height_px: f32,
    /// Splats closer than this (or behind the camera) are skipped.
    pub near: f32,
}

/// What to draw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LodParams {
    /// Most splats in the list, all instances together.
    pub budget: u32,
    /// Wanted splats per pixel of projected area (the budget may lower it).
    pub detail: f32,
    /// Splats with lower opacity are skipped.
    pub min_opacity: f32,
    /// Extra thinning for everything, `0..=1` (1 = none).
    pub density: f32,
    /// Sort back to front (needed for alpha blending, not for opaque points).
    pub sort: bool,
    /// Frustum widening for culling, as a fraction of the view size, so a
    /// slightly stale list still covers the screen while the camera turns.
    pub cull_margin: f32,
    /// Close-up priority: parts at distance `d` within an instance's
    /// `fine_distance` `D` want `(D / d)^near_priority` times the detail
    /// (at most 16x; 0 = every part alike).
    pub near_priority: f32,
}

impl Default for LodParams {
    fn default() -> Self {
        Self {
            budget: 2_000_000,
            detail: 1.0,
            min_opacity: 0.0,
            density: 1.0,
            sort: true,
            cull_margin: 0.15,
            near_priority: 1.0,
        }
    }
}

/// What a list contains.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LodStats {
    pub splats: u32,
    /// Instances with at least one node in view.
    pub instances_in_view: u32,
    pub instances: u32,
    /// Tree nodes drawn (each at one level).
    pub nodes: u32,
    /// The detail value used after fitting the budget.
    pub detail: f32,
    /// Entries per LOD level as numbered in the file (finest first; levels
    /// above 7 add to 7).
    pub per_level: [u32; 8],
    /// Entries from thinned nodes (below the coarsest level).
    pub thinned: u32,
    /// Entries from streamed runs.
    pub streamed: u32,
    /// Streamed runs wanted (one per leaf and copy), and how many of those
    /// are not resident yet (drawn from a loaded level meanwhile).
    pub stream_wanted: u32,
    pub stream_missing: u32,
}

/// A finished list.
#[derive(Clone, Debug, Default)]
pub struct DrawList {
    pub entries: Vec<DrawEntry>,
    pub stats: LodStats,
    /// Every streamed run the list would draw, resident or not (for
    /// `crate::stream::StreamPool::plan`).
    pub wanted: Vec<Wanted>,
}

/// Skip nodes smaller than this on screen (in square pixels).
const MIN_AREA_PX: f32 = 0.02;

/// Nodes wider than this on screen (radius in pixels) are always split, so
/// each part of something large and near gets detail for its own distance.
const SPLIT_RADIUS_PX: f32 = 160.0;

/// One instance, prepared for the tree walk (everything in asset space).
struct Prepared {
    asset: u32,
    instance: u32,
    planes: [Vec4; 5],
    camera: Vec3,
    near: f32,
    depth_row: Vec4,
    crop: Option<Aabb>,
    /// Largest asset-to-world scale factor.
    scale: f32,
    /// `Instance::fine_distance` in asset units.
    fine_local: f32,
}

#[derive(Clone, Copy)]
struct Pick {
    prepared: u32,
    node: u32,
    slot: u32,
    keep: f32,
    /// The node straddles the crop box: test every splat.
    clip: bool,
    /// Streamed level slot + 1 when drawn from a streamed run (0: loaded level `slot`).
    streamed: u32,
    /// Streamed level slot + 1 when a streamed run is wanted here (0: none).
    want: u32,
    /// World distance of the leaf (when `want` is set).
    distance: f32,
}

fn overlaps(a: &Aabb, b: &Aabb) -> bool {
    a.min.cmple(b.max).all() && b.min.cmple(a.max).all()
}

fn contains(outer: &Aabb, inner: &Aabb) -> bool {
    outer.min.cmple(inner.min).all() && inner.max.cmple(outer.max).all()
}

/// Builds draw lists; keeps its buffers between calls.
#[derive(Default)]
pub struct LodBuilder {
    prepared: Vec<Prepared>,
    picks: Vec<Pick>,
    best: Vec<Pick>,
    stack: Vec<u32>,
    keys: Vec<u32>,
    unsorted: Vec<DrawEntry>,
    counts: Vec<u32>,
}

fn sphere_visible(planes: &[Vec4; 5], center: Vec3, radius: f32) -> bool {
    planes
        .iter()
        .all(|p| p.xyz().dot(center) + p.w >= -radius * p.xyz().length())
}

impl LodBuilder {
    fn prepare(
        &mut self,
        assets: &[Arc<SplatAsset>],
        instances: &[Instance],
        view: &View,
        params: &LodParams,
    ) {
        self.prepared.clear();
        let m = 1.0 + params.cull_margin.max(0.0);
        let mut cull_proj = view.proj;
        cull_proj.x_axis.x /= m;
        cull_proj.y_axis.y /= m;
        let pv = cull_proj * view.view;
        let (r0, r1, r3) = (pv.row(0), pv.row(1), pv.row(3));
        let forward = -view.view.row(2); // view-space depth as a world-space plane
        let world_planes = [
            r3 + r0,
            r3 - r0,
            r3 + r1,
            r3 - r1,
            forward - Vec4::new(0.0, 0.0, 0.0, view.near),
        ];
        for (i, inst) in instances.iter().enumerate().take(MAX_INSTANCES) {
            let Some(asset) = assets.get(inst.asset as usize) else {
                continue;
            };
            if asset.is_empty() || inst.model.determinant().abs() < 1e-30 {
                continue;
            }
            let model = inst.model;
            let scale = model
                .x_axis
                .truncate()
                .length()
                .max(model.y_axis.truncate().length())
                .max(model.z_axis.truncate().length());
            let mt = model.transpose();
            let scale = scale.max(1e-12);
            self.prepared.push(Prepared {
                asset: inst.asset,
                instance: i as u32,
                planes: world_planes.map(|p| mt * p),
                camera: model.inverse().transform_point3(view.camera_position),
                near: view.near / scale,
                depth_row: -(view.view * model).row(2),
                crop: inst.crop.filter(Aabb::is_valid),
                scale,
                fine_local: inst.fine_distance.max(0.0) / scale,
            });
        }
    }

    /// Picks nodes and levels for `detail`; returns the estimated splat count.
    fn select(
        &mut self,
        assets: &[Arc<SplatAsset>],
        streams: &[Option<StreamView>],
        focal: f32,
        detail: f32,
        params: &LodParams,
    ) -> f64 {
        let density = params.density.clamp(0.0, 1.0);
        let near_priority = params.near_priority.max(0.0);
        self.picks.clear();
        let mut total = 0.0f64;
        for (pi, p) in self.prepared.iter().enumerate() {
            let asset = &assets[p.asset as usize];
            let stream = match streams.get(p.asset as usize) {
                Some(Some(s)) if p.fine_local > 0.0 => Some(s),
                _ => None,
            };
            let coarsest = asset.levels.len() - 1;
            self.stack.clear();
            self.stack.push(0);
            while let Some(ni) = self.stack.pop() {
                let node = &asset.nodes[ni as usize];
                if !sphere_visible(&p.planes, node.center, node.radius) {
                    continue;
                }
                let clip = match &p.crop {
                    Some(c) if !overlaps(c, &node.bounds) => continue,
                    Some(c) => !contains(c, &node.bounds),
                    None => false,
                };
                let to_node = node.center - p.camera;
                let dist = to_node.length();
                let d = (dist - node.radius).max(p.near);
                // The box as seen from the camera (any side when inside it).
                let area = if dist > node.radius {
                    node.area_from(to_node / dist)
                } else {
                    node.area
                };
                let area_px = area * (focal / d) * (focal / d);
                if area_px < MIN_AREA_PX {
                    continue;
                }
                let near = if near_priority > 0.0 && d < p.fine_local {
                    (p.fine_local / d).min(16.0).powf(near_priority).min(16.0)
                } else {
                    1.0
                };
                let target = detail * area_px * near;
                let coarse_n = asset.range(ni as usize, coarsest)[1] as f32;
                if let Some([a, b]) = node.children
                    && (coarse_n < target || node.radius * focal > SPLIT_RADIUS_PX * d)
                {
                    self.stack.push(b);
                    self.stack.push(a);
                    continue;
                }
                let (slot, keep) = if coarse_n >= target {
                    (coarsest, (target / coarse_n.max(1.0)).min(1.0) * density)
                } else {
                    let slot = (0..coarsest)
                        .rev()
                        .find(|&s| asset.range(ni as usize, s)[1] as f32 >= target)
                        .unwrap_or(0);
                    (slot, density)
                };
                let mut n = asset.range(ni as usize, slot)[1];
                let (mut streamed, mut want, mut distance) = (0, 0, 0.0);
                // A near leaf that wants more than its finest loaded level:
                // the coarsest streamed level that is detailed enough (or
                // the finest), if it is resident.
                if let Some(sv) = stream
                    && slot == 0
                    && (n as f32) < target
                    && node.children.is_none()
                    && d <= p.fine_local
                {
                    let leaf = asset.leaf_span[ni as usize][0] as usize;
                    let info = &sv.info;
                    let s = (0..info.level_count())
                        .rev()
                        .find(|&s| info.run_count(leaf, s) as f32 >= target)
                        .unwrap_or(0);
                    if info.run_count(leaf, s) > n {
                        want = s as u32 + 1;
                        distance = d * p.scale;
                        if let Some(run) = sv.resident(leaf, s) {
                            streamed = want;
                            n = run.records.len() as u32;
                        }
                    }
                }
                if n == 0 {
                    continue;
                }
                total += n as f64 * keep.min(1.0) as f64;
                self.picks.push(Pick {
                    prepared: pi as u32,
                    node: ni,
                    slot: slot as u32,
                    keep: keep.min(1.0),
                    clip,
                    streamed,
                    want,
                    distance,
                });
            }
        }
        total
    }

    /// Builds the draw list for `instances` of `assets` seen from `view`.
    pub fn build(
        &mut self,
        assets: &[Arc<SplatAsset>],
        instances: &[Instance],
        view: &View,
        params: &LodParams,
        out: &mut DrawList,
    ) {
        self.build_streamed(assets, &[], instances, view, params, out);
    }

    /// Like [`build`](Self::build), also drawing the resident streamed runs of
    /// `streams` (per asset; missing or `None` = nothing streamed).
    pub fn build_streamed(
        &mut self,
        assets: &[Arc<SplatAsset>],
        streams: &[Option<StreamView>],
        instances: &[Instance],
        view: &View,
        params: &LodParams,
        out: &mut DrawList,
    ) {
        out.entries.clear();
        out.wanted.clear();
        out.stats = LodStats {
            instances: instances.len() as u32,
            ..Default::default()
        };
        self.prepare(assets, instances, view, params);
        let focal = view.proj.y_axis.y * view.height_px * 0.5;
        if self.prepared.is_empty() || focal.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
        {
            return;
        }
        let budget = params.budget as f64;

        // Largest detail (up to the requested one) that fits the budget.
        let mut detail = params.detail.max(1e-6);
        if self.select(assets, streams, focal, detail, params) > budget {
            let (mut lo, mut hi) = (1e-7f32, detail);
            self.best.clear();
            for _ in 0..18 {
                let mid = (lo * hi).sqrt();
                if self.select(assets, streams, focal, mid, params) <= budget {
                    lo = mid;
                    std::mem::swap(&mut self.best, &mut self.picks);
                } else {
                    hi = mid;
                }
                if hi / lo < 1.02 {
                    break;
                }
            }
            detail = lo;
            if self.best.is_empty() {
                self.select(assets, streams, focal, detail, params);
            } else {
                std::mem::swap(&mut self.best, &mut self.picks);
            }
        }
        out.stats.detail = detail;
        out.stats.nodes = self.picks.len() as u32;

        // Emit entries (with depth keys when sorting).
        self.keys.clear();
        self.unsorted.clear();
        let target = if params.sort {
            &mut self.unsorted
        } else {
            &mut out.entries
        };
        let mut seen = vec![false; self.prepared.len()];
        let mut min_bits = u32::MAX;
        let mut max_bits = 0u32;
        for pick in &self.picks {
            let p = &self.prepared[pick.prepared as usize];
            seen[pick.prepared as usize] = true;
            let asset = &assets[p.asset as usize];
            let leaf = || asset.leaf_span[pick.node as usize][0];
            let stream = streams.get(p.asset as usize).and_then(Option::as_ref);
            if pick.want > 0 {
                out.stats.stream_wanted += 1;
                out.stats.stream_missing += (pick.streamed == 0) as u32;
                out.wanted.push(Wanted {
                    asset: p.asset,
                    leaf: leaf(),
                    slot: pick.want - 1,
                    distance: pick.distance,
                    drawn: pick.streamed > 0,
                });
            }
            let level = match (pick.streamed, stream) {
                (s, Some(sv)) if s > 0 => sv.info.levels[s as usize - 1],
                _ => asset.levels[pick.slot as usize],
            } as u32;
            let t = tag(p.instance, boost_code(pick.keep), level);
            let row = p.depth_row;
            let crop = if pick.clip { p.crop } else { None };
            let before = target.len();
            // Records `recs`, drawn as record indices `first..`.
            let mut emit = |recs: &[SplatRecord], first: u32| {
                for (j, r) in recs.iter().enumerate() {
                    if params.min_opacity > 0.0 && r.opacity() < params.min_opacity {
                        continue;
                    }
                    if let Some(c) = &crop {
                        let q = Vec3::from_array(r.pos);
                        if q.cmplt(c.min).any() || q.cmpgt(c.max).any() {
                            continue;
                        }
                    }
                    let d = row.x * r.pos[0] + row.y * r.pos[1] + row.z * r.pos[2] + row.w;
                    // Also rejects NaN depths.
                    if d.partial_cmp(&view.near) != Some(std::cmp::Ordering::Greater) {
                        continue;
                    }
                    if params.sort {
                        let bits = d.to_bits();
                        min_bits = min_bits.min(bits);
                        max_bits = max_bits.max(bits);
                        self.keys.push(bits);
                    }
                    target.push([first + j as u32, t]);
                }
            };
            let prefix = |count: u32| {
                if pick.keep >= 1.0 {
                    count
                } else {
                    ((count as f32 * pick.keep + 0.5) as u32).min(count)
                }
            };
            let streamed_run = match (pick.streamed, stream) {
                (s, Some(sv)) if s > 0 => sv
                    .resident(leaf() as usize, s as usize - 1)
                    .map(|run| (sv, run)),
                _ => None,
            };
            if let Some((sv, run)) = streamed_run {
                // Pool blocks: record k of the run is in block blocks[k / BLOCK].
                let k = prefix(run.records.len() as u32) as usize;
                for (b, &block) in run.blocks.iter().enumerate() {
                    let start = b * BLOCK as usize;
                    if start >= k {
                        break;
                    }
                    let end = (start + BLOCK as usize).min(k);
                    emit(&run.records[start..end], sv.pool_base + block * BLOCK);
                }
                out.stats.streamed += (target.len() - before) as u32;
            } else if pick.keep >= 1.0 {
                let [first, count] = asset.range(pick.node as usize, pick.slot as usize);
                emit(
                    &asset.records[first as usize..(first + count) as usize],
                    first,
                );
            } else {
                // Thinned: the node's share `keep`, spread over its leaves (a
                // prefix of each shuffled leaf run is an unbiased sample).
                let [start, end] = asset.leaf_span[pick.node as usize];
                let leaves = &asset.leaves[start as usize..end as usize];
                let slot = pick.slot as usize;
                let total = asset.range(pick.node as usize, slot)[1] as f32 * pick.keep;
                if total < leaves.len() as f32 {
                    // Fewer splats than leaves (far away): the first splat of
                    // evenly spread leaves.
                    let k = total.round() as usize;
                    for j in 0..k {
                        let leaf = leaves[j * leaves.len() / k];
                        let [first, count] = asset.range(leaf as usize, slot);
                        if count > 0 {
                            emit(&asset.records[first as usize..first as usize + 1], first);
                        }
                    }
                } else {
                    // Carry the fractions from leaf to leaf so they add up.
                    let mut carry = 0.0f32;
                    for &leaf in leaves {
                        let [first, count] = asset.range(leaf as usize, slot);
                        let exact = count as f32 * pick.keep + carry;
                        let k = (exact.floor().max(0.0) as u32).min(count);
                        carry = exact - k as f32;
                        emit(&asset.records[first as usize..(first + k) as usize], first);
                    }
                }
            }
            let added = (target.len() - before) as u32;
            out.stats.per_level[(level as usize).min(7)] += added;
            if pick.keep < 1.0 {
                out.stats.thinned += added;
            }
        }
        out.stats.instances_in_view = seen.iter().filter(|&&s| s).count() as u32;

        if params.sort && !self.unsorted.is_empty() {
            counting_sort_far_first(&mut self.keys, min_bits, max_bits, &mut self.counts);
            out.entries.resize(self.unsorted.len(), [0, 0]);
            for (&k, &e) in self.keys.iter().zip(&self.unsorted) {
                let slot = &mut self.counts[k as usize];
                out.entries[*slot as usize] = e;
                *slot += 1;
            }
        }
        out.stats.splats = out.entries.len() as u32;
    }
}

const BUCKETS: usize = 1 << 16;

/// Turns float-bit keys into 16-bit buckets (far first) and leaves the
/// starting offset of every bucket in `counts`.
///
/// Positive floats sort like their bits, and the bits are roughly
/// logarithmic, so near splats get fine depth resolution while kilometres of
/// background still fit in 65,536 buckets.
fn counting_sort_far_first(keys: &mut [u32], min_bits: u32, max_bits: u32, counts: &mut Vec<u32>) {
    let range = (max_bits - min_bits) as u64;
    let mut shift = 0u32;
    while (range >> shift) >= BUCKETS as u64 {
        shift += 1;
    }
    let top = (BUCKETS - 1) as u32;
    for k in keys.iter_mut() {
        *k = top - ((*k - min_bits) >> shift);
    }
    counts.clear();
    counts.resize(BUCKETS, 0);
    for &k in keys.iter() {
        counts[k as usize] += 1;
    }
    let mut sum = 0u32;
    for c in counts.iter_mut() {
        let n = *c;
        *c = sum;
        sum += n;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asset::LodNode;
    use crate::cloud::{Aabb, CloudKind};
    use crate::record::{NO_SH, SplatRecord};
    use crate::synthetic;

    fn look_at(eye: Vec3, target: Vec3, height: f32) -> View {
        View {
            view: glam::camera::rh::view::look_at_mat4(eye, target, Vec3::Y),
            proj: glam::camera::rh::proj::directx::perspective_infinite_reverse(
                60f32.to_radians(),
                1.0,
                0.01,
            ),
            camera_position: eye,
            height_px: height,
            near: 0.01,
        }
    }

    /// Two leaves (x < 0 and x > 0), two levels: 100/10 splats per leaf.
    fn two_level_asset() -> SplatAsset {
        let mut records = Vec::new();
        let mut push = |x0: f32, n: usize| {
            for i in 0..n {
                let t = i as f32 / n as f32;
                records.push(SplatRecord::new(
                    [x0 + t, 0.0, (i % 7) as f32 * 0.1],
                    [1.0, 0.0, 0.0, 0.0],
                    [-3.0; 3],
                    0.9,
                    [0.5; 3],
                    NO_SH,
                ));
            }
        };
        push(-1.0, 100); // level 0, leaf A: records 0..100
        push(0.0, 100); // level 0, leaf B: 100..200
        push(-1.0, 10); // level 1, leaf A: 200..210
        push(0.0, 10); // level 1, leaf B: 210..220
        let b = |x0: f32, x1: f32| Aabb {
            min: Vec3::new(x0, 0.0, 0.0),
            max: Vec3::new(x1, 0.1, 0.7),
        };
        let mut a = SplatAsset {
            name: "t".into(),
            kind: CloudKind::Gaussian,
            records,
            levels: vec![0, 1],
            nodes: vec![
                LodNode::new(b(-1.0, 1.0), Some([1, 2])),
                LodNode::new(b(-1.0, 0.0), None),
                LodNode::new(b(0.0, 1.0), None),
            ],
            ranges: vec![
                [0, 200],
                [200, 20],
                [0, 100],
                [200, 10],
                [100, 100],
                [210, 10],
            ],
            ..Default::default()
        };
        a.finish();
        a.validate().unwrap();
        a
    }

    fn build(
        assets: &[Arc<SplatAsset>],
        instances: &[Instance],
        view: &View,
        params: &LodParams,
    ) -> DrawList {
        let mut out = DrawList::default();
        LodBuilder::default().build(assets, instances, view, params, &mut out);
        out
    }

    #[test]
    fn sorts_far_to_near_across_instances() {
        let c = synthetic::line_along_z(50, 0.0, 1.0);
        let assets = vec![Arc::new(SplatAsset::from_cloud("line", &c))];
        let instances = [
            Instance::new(0, Mat4::IDENTITY),
            Instance::new(0, Mat4::from_translation(Vec3::new(0.0, 0.0, -0.5))),
        ];
        let view = look_at(Vec3::new(0.0, 0.0, 10.0), Vec3::ZERO, 1000.0);
        let list = build(&assets, &instances, &view, &LodParams::default());
        assert_eq!(list.entries.len(), 100);
        assert_eq!(list.stats.instances_in_view, 2);
        let depth = |e: &DrawEntry| {
            let inst = &instances[tag_instance(e[1]) as usize];
            let p = Vec3::from_array(assets[0].records[e[0] as usize].pos);
            10.0 - inst.model.transform_point3(p).z
        };
        let d: Vec<f32> = list.entries.iter().map(depth).collect();
        assert!(
            d.windows(2).all(|w| w[0] >= w[1] - 1e-3 * w[0]),
            "not far-to-near"
        );
    }

    #[test]
    fn culls_instances_outside_the_view_and_behind() {
        let c = synthetic::line_along_z(10, 0.0, 1.0);
        let assets = vec![Arc::new(SplatAsset::from_cloud("line", &c))];
        let at = |x: f32, z: f32| Instance::new(0, Mat4::from_translation(Vec3::new(x, 0.0, z)));
        let view = look_at(Vec3::new(0.0, 0.0, 10.0), Vec3::ZERO, 1000.0);
        let list = build(
            &assets,
            &[at(0.0, 0.0), at(100.0, 0.0), at(0.0, 30.0)],
            &view,
            &LodParams::default(),
        );
        assert_eq!(list.stats.instances_in_view, 1);
        assert!(list.entries.iter().all(|e| tag_instance(e[1]) == 0));
    }

    #[test]
    fn near_uses_fine_levels_far_uses_coarse_and_thins() {
        let assets = vec![Arc::new(two_level_asset())];
        let one = [Instance::new(0, Mat4::IDENTITY)];
        let params = LodParams {
            detail: 1.0,
            ..Default::default()
        };
        // Close: everything at the finest level.
        let near = build(
            &assets,
            &one,
            &look_at(Vec3::new(0.0, 3.0, 1.5), Vec3::ZERO, 1000.0),
            &params,
        );
        assert_eq!(near.stats.per_level[0], 200);
        assert_eq!(near.stats.thinned, 0);
        // Very far: the coarsest level, thinned, with a size boost.
        let far = build(
            &assets,
            &one,
            &look_at(Vec3::new(0.0, 300.0, 150.0), Vec3::ZERO, 1000.0),
            &params,
        );
        assert_eq!(far.stats.per_level[0], 0);
        assert!(far.stats.splats < 20);
        assert!(
            far.entries
                .iter()
                .all(|e| e[0] >= 200 && tag_level(e[1]) == 1)
        );
        if let Some(e) = far.entries.first() {
            assert!(tag_boost(e[1]) > 0, "thinned splats get a boost");
        }
    }

    #[test]
    fn budget_lowers_detail_and_is_respected() {
        let assets = vec![Arc::new(two_level_asset())];
        let one = [Instance::new(0, Mat4::IDENTITY)];
        let view = look_at(Vec3::new(0.0, 3.0, 1.5), Vec3::ZERO, 1000.0);
        let params = LodParams {
            budget: 50,
            ..Default::default()
        };
        let list = build(&assets, &one, &view, &params);
        assert!(list.stats.splats <= 50, "{} splats", list.stats.splats);
        assert!(list.stats.splats >= 10);
        assert!(list.stats.detail < 1.0);
    }

    #[test]
    fn many_instances_stay_within_budget() {
        let assets = vec![Arc::new(two_level_asset())];
        let instances: Vec<Instance> = (0..500)
            .map(|i| {
                Instance::new(
                    0,
                    Mat4::from_translation(Vec3::new(
                        (i % 25) as f32 * 3.0,
                        0.0,
                        -((i / 25) as f32) * 3.0,
                    )),
                )
            })
            .collect();
        let view = look_at(
            Vec3::new(36.0, 20.0, 15.0),
            Vec3::new(36.0, 0.0, -30.0),
            800.0,
        );
        let params = LodParams {
            budget: 20_000,
            ..Default::default()
        };
        let list = build(&assets, &instances, &view, &params);
        assert!(list.stats.splats <= 20_000);
        assert!(list.stats.instances_in_view > 100, "{:?}", list.stats);
        // Every entry's instance index is valid.
        assert!(list.entries.iter().all(|e| tag_instance(e[1]) < 500));
    }

    #[test]
    fn unsorted_lists_keep_the_same_splats() {
        let c = synthetic::demo_scene();
        let assets = vec![Arc::new(SplatAsset::from_cloud("demo", &c))];
        let one = [Instance::new(0, Mat4::IDENTITY)];
        let view = look_at(Vec3::new(0.0, 2.0, 6.0), Vec3::ZERO, 600.0);
        let sorted = build(&assets, &one, &view, &LodParams::default());
        let unsorted = build(
            &assets,
            &one,
            &view,
            &LodParams {
                sort: false,
                ..Default::default()
            },
        );
        let mut a: Vec<u32> = sorted.entries.iter().map(|e| e[0]).collect();
        let mut b: Vec<u32> = unsorted.entries.iter().map(|e| e[0]).collect();
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b);
        assert!(!a.is_empty());
    }

    #[test]
    fn crop_keeps_only_splats_inside_the_box() {
        let assets = vec![Arc::new(two_level_asset())];
        let view = look_at(Vec3::new(0.0, 3.0, 1.5), Vec3::ZERO, 1000.0);
        let crop = Aabb {
            min: Vec3::new(-0.5, -1.0, -1.0),
            max: Vec3::new(0.5, 1.0, 1.0),
        };
        let inst = [Instance {
            crop: Some(crop),
            ..Instance::new(0, Mat4::IDENTITY)
        }];
        let list = build(&assets, &inst, &view, &LodParams::default());
        assert!(list.stats.splats > 0 && list.stats.splats < 200);
        for e in &list.entries {
            let x = assets[0].records[e[0] as usize].pos[0];
            assert!((-0.5..=0.5).contains(&x), "x = {x}");
        }
        // A box beside the asset draws nothing.
        let away = [Instance {
            crop: Some(Aabb {
                min: Vec3::splat(5.0),
                max: Vec3::splat(6.0),
            }),
            ..Instance::new(0, Mat4::IDENTITY)
        }];
        assert_eq!(
            build(&assets, &away, &view, &LodParams::default())
                .stats
                .splats,
            0
        );
    }

    /// One loaded level (file level 1: 10 splats per leaf) and a streamable
    /// level 0 (100 splats per leaf) whose run for leaf A (x < 0) is resident.
    fn streamed_asset() -> (Arc<SplatAsset>, StreamView) {
        use crate::stream::{ResidentRun, StreamChunkInfo, StreamInfo};
        struct NoFiles;
        impl crate::archive::FileSource for NoFiles {
            fn read(&self, path: &str) -> Result<Vec<u8>, crate::LoadError> {
                Err(crate::LoadError::Malformed(path.into()))
            }
        }
        let splats = |x0: f32, n: usize| -> Vec<SplatRecord> {
            (0..n)
                .map(|i| {
                    let t = i as f32 / n as f32;
                    SplatRecord::new(
                        [x0 + t, 0.0, (i % 7) as f32 * 0.1],
                        [1.0, 0.0, 0.0, 0.0],
                        [-3.0; 3],
                        0.9,
                        [0.5; 3],
                        NO_SH,
                    )
                })
                .collect()
        };
        let mut records = splats(-1.0, 10);
        records.extend(splats(0.0, 10));
        let b = |x0: f32, x1: f32| Aabb {
            min: Vec3::new(x0, 0.0, 0.0),
            max: Vec3::new(x1, 0.1, 0.7),
        };
        let info = Arc::new(StreamInfo {
            levels: vec![0],
            chunks: vec![StreamChunkInfo {
                meta_path: "0_0/meta.json".into(),
                level: 0,
                count: 200,
                palette_rows: 0,
            }],
            runs: vec![[0, 0, 100], [0, 100, 100]],
            sh_degree: 0,
            max_palette_rows: 0,
            source: Arc::new(NoFiles),
        });
        let mut a = SplatAsset {
            name: "s".into(),
            kind: CloudKind::Gaussian,
            records,
            levels: vec![1],
            skipped_levels: vec![0],
            nodes: vec![
                LodNode::new(b(-1.0, 1.0), Some([1, 2])),
                LodNode::new(b(-1.0, 0.0), None),
                LodNode::new(b(0.0, 1.0), None),
            ],
            ranges: vec![[0, 20], [0, 10], [10, 10]],
            stream: Some(info.clone()),
            ..Default::default()
        };
        a.finish();
        a.validate().unwrap();
        let run_a = ResidentRun {
            blocks: vec![3],
            records: splats(-1.0, 100),
        };
        let view = StreamView {
            info,
            runs: Arc::new(vec![Some(Arc::new(run_a)), None]),
            pool_base: 1000,
        };
        (Arc::new(a), view)
    }

    #[test]
    fn near_leaves_draw_resident_streamed_runs_and_ask_for_missing_ones() {
        let (asset, stream) = streamed_asset();
        let assets = vec![asset];
        let streams = vec![Some(stream)];
        let view = look_at(Vec3::new(0.0, 3.0, 1.5), Vec3::ZERO, 1000.0);
        let list = |fine_distance: f32| {
            let inst = [Instance {
                fine_distance,
                ..Instance::new(0, Mat4::IDENTITY)
            }];
            let mut out = DrawList::default();
            LodBuilder::default().build_streamed(
                &assets,
                &streams,
                &inst,
                &view,
                &LodParams::default(),
                &mut out,
            );
            out
        };
        // Within the distance: leaf A from the pool (level 0), leaf B from
        // its loaded level while its run is missing.
        let near = list(100.0);
        assert_eq!(near.stats.streamed, 100);
        assert_eq!(near.stats.per_level[0], 100);
        assert_eq!(near.stats.per_level[1], 10);
        assert_eq!(
            (near.stats.stream_wanted, near.stats.stream_missing),
            (2, 1)
        );
        let pool = 1000 + 3 * BLOCK..1000 + 3 * BLOCK + 100;
        let from_pool = near.entries.iter().filter(|e| pool.contains(&e[0])).count();
        assert_eq!(from_pool, 100);
        assert!(
            near.entries
                .iter()
                .all(|e| pool.contains(&e[0]) == (tag_level(e[1]) == 0))
        );
        let mut wanted: Vec<u32> = near.wanted.iter().map(|w| w.leaf).collect();
        wanted.sort_unstable();
        assert_eq!(wanted, vec![0, 1]);
        assert!(
            near.wanted
                .iter()
                .all(|w| w.distance > 0.0 && w.distance < 4.0)
        );
        // Off, or the camera farther than the distance: loaded levels only.
        for off in [list(0.0), list(0.5)] {
            assert_eq!(off.stats.splats, 20);
            assert_eq!(off.stats.streamed, 0);
            assert!(off.wanted.is_empty());
        }
    }

    #[test]
    fn close_up_priority_gives_near_copies_more_of_the_budget() {
        let c = synthetic::terrain(20_000);
        let assets = vec![Arc::new(SplatAsset::from_cloud("ground", &c))];
        let b = assets[0].bounds();
        let r = b.radius();
        // A copy two radii in front of the camera and one ten radii away.
        let at = |z: f32| Instance {
            fine_distance: 2.0 * r,
            ..Instance::new(0, Mat4::from_translation(Vec3::new(0.0, 0.0, z)))
        };
        let instances = [at(0.0), at(-8.0 * r)];
        let eye = b.center() + Vec3::new(0.0, 0.5 * r, 2.0 * r);
        let view = look_at(eye, b.center() - Vec3::new(0.0, 0.0, 3.0 * r), 800.0);
        let split = |near_priority: f32| {
            let params = LodParams {
                budget: 8_000,
                near_priority,
                ..Default::default()
            };
            let list = build(&assets, &instances, &view, &params);
            assert!(list.stats.splats <= 8_000);
            let near_n = list
                .entries
                .iter()
                .filter(|e| tag_instance(e[1]) == 0)
                .count();
            (near_n, list.stats.splats as usize - near_n)
        };
        let (even, close_up) = (split(0.0), split(1.0));
        let share = |(near, far): (usize, usize)| near as f32 / (near + far).max(1) as f32;
        assert!(even.1 > 0, "the far copy is drawn: {even:?}");
        assert!(
            share(close_up) > share(even) && close_up.1 < even.1,
            "near/far {close_up:?} with priority, {even:?} without"
        );
    }

    #[test]
    fn ground_seen_at_a_grazing_angle_needs_less_detail() {
        let c = synthetic::terrain(20_000);
        let assets = vec![Arc::new(SplatAsset::from_cloud("ground", &c))];
        let b = assets[0].bounds();
        let one = [Instance::new(0, Mat4::IDENTITY)];
        let d = b.radius() * 3.0;
        let params = LodParams {
            detail: 0.002,
            ..Default::default()
        };
        let from = |eye: Vec3| build(&assets, &one, &look_at(eye, b.center(), 800.0), &params);
        let above = from(b.center() + Vec3::new(0.2 * d, d, 0.0));
        let grazing = from(b.center() + Vec3::new(d, d * 0.05, 0.0));
        assert!(above.stats.splats > 0);
        assert!(
            grazing.stats.splats < above.stats.splats,
            "grazing {} vs above {}",
            grazing.stats.splats,
            above.stats.splats
        );
    }

    #[test]
    fn a_large_one_level_asset_keeps_near_parts_and_thins_far_ones() {
        let c = synthetic::terrain(40_000);
        let a = Arc::new(SplatAsset::from_cloud_split("ground", &c, 2_000));
        a.validate().unwrap();
        assert!(a.leaves.len() >= 16, "split into {} leaves", a.leaves.len());
        assert!(a.leaves.iter().all(|&l| a.range(l as usize, 0)[1] <= 2_000));
        // Low over one corner, looking across the whole ground.
        let b = a.bounds();
        let eye = Vec3::new(b.min.x + 5.0, 8.0, b.min.z + 5.0);
        let view = look_at(eye, Vec3::new(b.max.x, 0.0, b.max.z), 900.0);
        let list = build(
            std::slice::from_ref(&a),
            &[Instance::new(0, Mat4::IDENTITY)],
            &view,
            &LodParams {
                detail: 0.01,
                ..Default::default()
            },
        );
        // Share of each leaf that is drawn, nearest and farthest leaf.
        let share = |leaf: u32| {
            let [first, count] = a.range(leaf as usize, 0);
            let drawn = list
                .entries
                .iter()
                .filter(|e| (first..first + count).contains(&e[0]))
                .count();
            drawn as f32 / count as f32
        };
        let dist = |leaf: &u32| (a.nodes[*leaf as usize].center - eye).length();
        let near = *a
            .leaves
            .iter()
            .min_by(|x, y| dist(x).total_cmp(&dist(y)))
            .unwrap();
        let far = *a
            .leaves
            .iter()
            .max_by(|x, y| dist(x).total_cmp(&dist(y)))
            .unwrap();
        assert!(share(near) > 0.9, "near leaf drawn {}", share(near));
        assert!(
            share(far) < share(near) / 4.0,
            "far leaf drawn {}",
            share(far)
        );
    }

    #[test]
    fn boost_codes_round_trip() {
        assert_eq!(boost_code(1.0), 0);
        let c = boost_code(0.25); // 1/sqrt(0.25) = 2 -> code 32
        assert_eq!(c, 32);
        assert!((boost_of(c) - 2.0).abs() < 1e-6);
        assert_eq!(tag(5, 32, 3), 5 | 32 << 20 | 3 << 28);
        let t = tag(700_000, 200, 9);
        assert_eq!(
            (tag_instance(t), tag_boost(t), tag_level(t)),
            (700_000, 200, 9)
        );
        assert_eq!(tag_level(tag(1, 0, 40)), 15);
    }
}
