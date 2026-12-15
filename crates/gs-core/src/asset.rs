//! Splat assets: the splat data of one model, shared by any number of
//! instances, organised as a level-of-detail (LOD) tree.
//!
//! * Splats are stored as [`SplatRecord`]s, grouped by LOD level (finest
//!   first). Within a level they follow the tree's depth-first leaf order, so
//!   every node's splats at a level form one contiguous range.
//! * Every node of the tree knows its bounds and, per resident level, its
//!   range of records. A renderer picks one level per node (see `crate::lod`).
//! * A plain PLY or `.splat` file becomes an asset with one level and one node.
//! * The records of every leaf (per level) are shuffled once at load time, so
//!   any prefix of a leaf's range is an unbiased sample of it. Far-away
//!   instances draw such prefixes: the cost follows the splats drawn, not the
//!   splats stored.

use std::sync::Arc;

use glam::Vec3;

use crate::cloud::{Aabb, CloudKind, SplatCloud};
use crate::record::{self, NO_SH, SplatRecord};
use crate::stream::StreamInfo;

/// One node of the LOD tree.
#[derive(Clone, Debug)]
pub struct LodNode {
    pub bounds: Aabb,
    /// Children (node indices), or `None` for a leaf.
    pub children: Option<[u32; 2]>,
    /// Bounding-sphere centre and radius (from `bounds`).
    pub center: Vec3,
    pub radius: f32,
    /// Largest face area of the bounds: the visible area of mostly flat
    /// content seen face-on (used when the view direction is unknown).
    pub area: f32,
    /// Face areas of the bounds, `[yz, xz, xy]` (see [`LodNode::area_from`]).
    pub face_areas: [f32; 3],
    /// Lines and planes of splats still cover some area on screen.
    pub area_floor: f32,
}

impl LodNode {
    pub fn new(bounds: Aabb, children: Option<[u32; 2]>) -> Self {
        let s = bounds.size().max(Vec3::splat(1e-6));
        let radius = bounds.radius().max(1e-6);
        let area_floor = 0.05 * radius * radius;
        let face_areas = [s.y * s.z, s.x * s.z, s.x * s.y];
        let area = face_areas[0]
            .max(face_areas[1])
            .max(face_areas[2])
            .max(area_floor);
        Self {
            bounds,
            children,
            center: bounds.center(),
            radius,
            area,
            face_areas,
            area_floor,
        }
    }

    /// Area of the bounds as seen along the unit direction `dir`: a box's
    /// outline covers `|dir.x|·yz + |dir.y|·xz + |dir.z|·xy`. Ground seen at
    /// a grazing angle covers far fewer pixels than seen from above.
    #[inline]
    pub fn area_from(&self, dir: Vec3) -> f32 {
        let f = self.face_areas;
        (dir.x.abs() * f[0] + dir.y.abs() * f[1] + dir.z.abs() * f[2]).max(self.area_floor)
    }
}

/// The splat data of one model.
#[derive(Clone, Debug, Default)]
pub struct SplatAsset {
    pub name: String,
    pub kind: CloudKind,
    /// All resident splats: level by level (finest first), tree order inside.
    pub records: Vec<SplatRecord>,
    /// SH degree of the rows in `sh_rows` (0 = no view-dependent colour).
    pub sh_degree: u8,
    /// SH table, `record::sh_words(sh_degree)` words per row. Records point
    /// into it with `sh_row` (one row per splat for PLY, a shared palette for SOG).
    pub sh_rows: Vec<u32>,
    /// The LOD levels held in `records` (as numbered in the file), finest first.
    pub levels: Vec<u8>,
    /// Levels in the source that were not loaded (finer than `levels[0]`).
    pub skipped_levels: Vec<u8>,
    /// The LOD tree; `nodes[0]` is the root.
    pub nodes: Vec<LodNode>,
    /// Record range per node and resident level: `ranges[node * levels.len() + slot]`
    /// = `[first, count]`.
    pub ranges: Vec<[u32; 2]>,
    /// Bounds of the bulk of the splats (floaters trimmed), for framing the camera.
    pub framing_bounds: Aabb,
    /// Leaf node indices in depth-first order.
    pub leaves: Vec<u32>,
    /// Per node: its leaves as a span `[start, end)` of `leaves`.
    pub leaf_span: Vec<[u32; 2]>,
    /// Finer levels that stay in the file and are loaded on demand for the
    /// leaves near the camera (Streamed SOG scenes; see `crate::stream`).
    pub stream: Option<Arc<StreamInfo>>,
}

/// Most splats per leaf when a one-level asset is split into a tree.
pub const LEAF_SPLATS: usize = 16_384;

/// Seed for shuffling the run of leaf `leaf` (position in `leaves`) at a level.
pub(crate) fn run_seed(leaf: usize, slot: usize) -> u64 {
    (leaf as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ slot as u64
}

/// Deterministic Fisher-Yates shuffle (xorshift64*).
pub(crate) fn shuffle(run: &mut [SplatRecord], seed: u64) {
    let mut state = seed | 1;
    for i in (1..run.len()).rev() {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let r = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
        run.swap(i, (r % (i as u64 + 1)) as usize);
    }
}

impl SplatAsset {
    /// Wraps a single cloud: one level, one node.
    pub fn from_cloud(name: impl Into<String>, cloud: &SplatCloud) -> Self {
        Self::from_cloud_split(name, cloud, LEAF_SPLATS)
    }

    /// [`from_cloud`](Self::from_cloud) with at most `max_leaf` splats per tree leaf.
    pub fn from_cloud_split(name: impl Into<String>, cloud: &SplatCloud, max_leaf: usize) -> Self {
        let n = cloud.len();
        let degree = cloud.sh_degree.min(3);
        let mut sh_rows = Vec::with_capacity(n * record::sh_words(degree));
        let records = (0..n)
            .map(|i| {
                let sh_row = if degree > 0 {
                    record::push_sh_row(cloud.sh_rest_of(i), degree, &mut sh_rows);
                    i as u32
                } else {
                    NO_SH
                };
                SplatRecord::new(
                    cloud.positions[i],
                    cloud.rotations[i],
                    cloud.log_scales[i],
                    cloud.opacities[i],
                    cloud.colors[i],
                    sh_row,
                )
            })
            .collect();
        // Node bounds include each splat's extent (3 sigma of its largest axis).
        let mut bounds = Aabb::EMPTY;
        for i in 0..n {
            let p = Vec3::from_array(cloud.positions[i]);
            let ls = cloud.log_scales[i];
            let r = 3.0 * ls[0].max(ls[1]).max(ls[2]).min(20.0).exp();
            if r.is_finite() {
                bounds.extend(p - Vec3::splat(r));
                bounds.extend(p + Vec3::splat(r));
            } else {
                bounds.extend(p);
            }
        }
        let mut asset = Self {
            name: name.into(),
            kind: cloud.kind,
            records,
            sh_degree: degree,
            sh_rows,
            levels: vec![0],
            skipped_levels: Vec::new(),
            nodes: vec![LodNode::new(bounds, None)],
            ranges: vec![[0, n as u32]],
            framing_bounds: cloud.robust_bounds(0.02),
            leaves: Vec::new(),
            leaf_span: Vec::new(),
            stream: None,
        };
        asset.split_spatially(max_leaf);
        asset.finish();
        asset
    }

    /// Splits a one-node, one-level asset into a tree (halving along the
    /// longest axis at the median) with at most `max_leaf` splats per leaf,
    /// so level of detail can thin its far parts and keep its near ones: a
    /// large PLY scan or a ground plane is no longer thinned as one piece.
    /// Call before [`finish`](Self::finish).
    pub fn split_spatially(&mut self, max_leaf: usize) {
        let n = self.records.len();
        if self.nodes.len() != 1 || self.levels.len() != 1 || n <= max_leaf.max(1) {
            return;
        }
        let mut order: Vec<u32> = (0..n as u32).collect();
        let mut nodes = Vec::new();
        let mut ranges = Vec::new();
        self.split_node(&mut order, 0, max_leaf.max(1), &mut nodes, &mut ranges);
        // Records in depth-first leaf order: every node's records are contiguous.
        self.records = order.iter().map(|&i| self.records[i as usize]).collect();
        self.nodes = nodes;
        self.ranges = ranges;
    }

    fn split_node(
        &self,
        order: &mut [u32],
        first: u32,
        max_leaf: usize,
        nodes: &mut Vec<LodNode>,
        ranges: &mut Vec<[u32; 2]>,
    ) -> u32 {
        let me = nodes.len() as u32;
        let placeholder = LodNode::new(Aabb::EMPTY, None);
        nodes.push(placeholder);
        ranges.push([first, order.len() as u32]);
        let pos = |i: u32| Vec3::from_array(self.records[i as usize].pos);
        if order.len() <= max_leaf {
            // Bounds include each splat's extent (3 sigma of its largest axis).
            let mut b = Aabb::EMPTY;
            for &i in order.iter() {
                let ls = self.records[i as usize].log_scale();
                let reach = 3.0 * ls[0].max(ls[1]).max(ls[2]).min(20.0).exp();
                let p = pos(i);
                if reach.is_finite() {
                    b.extend(p - Vec3::splat(reach));
                    b.extend(p + Vec3::splat(reach));
                } else {
                    b.extend(p);
                }
            }
            nodes[me as usize] = LodNode::new(b, None);
            return me;
        }
        let mut centers = Aabb::EMPTY;
        for &i in order.iter() {
            centers.extend(pos(i));
        }
        let size = centers.size();
        let axis = if size.x >= size.y && size.x >= size.z {
            0
        } else if size.y >= size.z {
            1
        } else {
            2
        };
        let mid = order.len() / 2;
        order.select_nth_unstable_by(mid, |&a, &b| pos(a)[axis].total_cmp(&pos(b)[axis]));
        let (left, right) = order.split_at_mut(mid);
        let a = self.split_node(left, first, max_leaf, nodes, ranges);
        let b = self.split_node(right, first + mid as u32, max_leaf, nodes, ranges);
        let bounds = nodes[a as usize].bounds.union(&nodes[b as usize].bounds);
        nodes[me as usize] = LodNode::new(bounds, Some([a, b]));
        me
    }

    /// Fills `leaves` / `leaf_span` and shuffles every leaf's records (per
    /// level). Loaders call this once the records and ranges are in place.
    pub fn finish(&mut self) {
        let n_nodes = self.nodes.len();
        self.leaves.clear();
        self.leaf_span = vec![[0, 0]; n_nodes];
        if n_nodes == 0 {
            return;
        }
        // Depth-first order (left child first), then spans bottom-up.
        let mut order = Vec::with_capacity(n_nodes);
        let mut stack = vec![0u32];
        while let Some(i) = stack.pop() {
            order.push(i);
            if let Some([a, b]) = self.nodes[i as usize].children {
                stack.push(b);
                stack.push(a);
            }
        }
        for &i in &order {
            if self.nodes[i as usize].children.is_none() {
                let at = self.leaves.len() as u32;
                self.leaf_span[i as usize] = [at, at + 1];
                self.leaves.push(i);
            }
        }
        for &i in order.iter().rev() {
            if let Some([a, b]) = self.nodes[i as usize].children {
                self.leaf_span[i as usize] =
                    [self.leaf_span[a as usize][0], self.leaf_span[b as usize][1]];
            }
        }
        // Deterministic shuffle of each leaf's run at each level.
        let slots = self.levels.len();
        for (k, &leaf) in self.leaves.iter().enumerate() {
            for slot in 0..slots {
                let [first, count] = self.ranges[leaf as usize * slots + slot];
                let run = &mut self.records[first as usize..(first + count) as usize];
                shuffle(run, run_seed(k, slot));
            }
        }
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Number of resident LOD levels.
    pub fn level_count(&self) -> usize {
        self.levels.len()
    }

    /// Record range `[first, count]` of `node` at resident level slot `slot`.
    #[inline]
    pub fn range(&self, node: usize, slot: usize) -> [u32; 2] {
        self.ranges[node * self.levels.len() + slot]
    }

    /// Splats per resident level (finest first).
    pub fn level_sizes(&self) -> Vec<u32> {
        (0..self.levels.len())
            .map(|s| self.range(0, s)[1])
            .collect()
    }

    /// Bounds of the whole tree (all splats, including floaters).
    pub fn bounds(&self) -> Aabb {
        self.nodes.first().map(|n| n.bounds).unwrap_or(Aabb::EMPTY)
    }

    /// Checks the internal invariants (used by tests and loaders).
    pub fn validate(&self) -> Result<(), String> {
        let levels = self.levels.len();
        if levels == 0 || self.nodes.is_empty() {
            return Err("asset has no levels or no nodes".into());
        }
        if self.ranges.len() != self.nodes.len() * levels {
            return Err("range table size does not match nodes x levels".into());
        }
        let words = record::sh_words(self.sh_degree);
        let sh_rows = self.sh_rows.len().checked_div(words).unwrap_or(0);
        for r in &self.records {
            if r.sh_row != NO_SH && r.sh_row as usize >= sh_rows {
                return Err(format!("SH row {} out of range ({sh_rows} rows)", r.sh_row));
            }
        }
        for (i, node) in self.nodes.iter().enumerate() {
            for slot in 0..levels {
                let [first, count] = self.range(i, slot);
                if (first + count) as usize > self.records.len() {
                    return Err(format!("node {i} level slot {slot} is out of range"));
                }
                if let Some([a, b]) = node.children {
                    let ra = self.range(a as usize, slot);
                    let rb = self.range(b as usize, slot);
                    if ra[0] != first || rb[0] != ra[0] + ra[1] || ra[1] + rb[1] != count {
                        return Err(format!(
                            "node {i} level slot {slot}: children are not contiguous"
                        ));
                    }
                }
            }
        }
        if self.leaf_span.len() != self.nodes.len()
            || self.leaf_span[0] != [0, self.leaves.len() as u32]
        {
            return Err("leaf spans are missing (call finish())".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthetic;

    #[test]
    fn cloud_becomes_a_one_node_asset() {
        let c = synthetic::demo_scene();
        let a = SplatAsset::from_cloud("demo", &c);
        a.validate().unwrap();
        assert_eq!(a.len(), c.len());
        assert_eq!(a.level_sizes(), vec![c.len() as u32]);
        assert_eq!(a.sh_degree, 1);
        assert_eq!(a.sh_rows.len(), c.len() * record::sh_words(1));
        assert_eq!(a.leaves, vec![0]);
        // Records are shuffled, but the multiset of positions is the same.
        let mut got: Vec<[u32; 3]> = a.records.iter().map(|r| r.pos.map(f32::to_bits)).collect();
        let mut want: Vec<[u32; 3]> = c.positions.iter().map(|p| p.map(f32::to_bits)).collect();
        assert_ne!(got, want);
        got.sort_unstable();
        want.sort_unstable();
        assert_eq!(got, want);
    }
}
