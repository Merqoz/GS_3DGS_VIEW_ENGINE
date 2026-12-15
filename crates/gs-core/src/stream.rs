//! Streaming the finest levels of detail.
//!
//! A Streamed SOG scene can have more detail than is worth keeping in memory
//! (Dolores: 10M splats in its finest level alone). Those levels stay in the
//! file and are loaded per tree leaf, only for leaves within a set distance
//! of the camera ("finest detail within" on each object):
//!
//! 1. LOD selection (`crate::lod`) lists the leaves that want a streamed
//!    level ([`Wanted`]) and draws the ones that are already resident.
//! 2. [`StreamPool::plan`] picks the nearest wanted runs that fit in the pool
//!    and returns the chunks to decode for the missing ones, nearest first.
//! 3. A decoded chunk ([`StreamInfo::decode_chunk`]) goes into the pool with
//!    [`StreamPool::insert`]: only the wanted leaves are kept, in fixed-size
//!    blocks of a GPU buffer. Runs that are no longer wanted, or are farther
//!    than what fits, make room once the list on screen stops drawing them.
//!
//! [`Streamer`] does steps 2 and 3 on a worker (decoding never blocks the
//! caller where there are threads). The pool is shared by all copies of an
//! asset, and by all assets.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use web_time::{Duration, Instant};

use crate::LoadError;
use crate::archive::FileSource;
use crate::asset::SplatAsset;
use crate::record::{NO_SH, SplatRecord};
use crate::worker::Worker;

/// Records per pool block.
pub const BLOCK: u32 = 16_384;

/// No run for this leaf at this level.
pub const NO_CHUNK: u32 = u32::MAX;

/// One chunk file of a streamable level.
#[derive(Clone, Debug)]
pub struct StreamChunkInfo {
    /// Path of the chunk's `meta.json` in the source.
    pub meta_path: String,
    /// LOD level (as numbered in the file).
    pub level: u8,
    pub count: u32,
    /// SH palette entries in the chunk (0 = none).
    pub palette_rows: u32,
}

/// What an asset can stream: the levels finer than the ones loaded up front.
pub struct StreamInfo {
    /// Streamable levels (as numbered in the file), finest first.
    pub levels: Vec<u8>,
    pub chunks: Vec<StreamChunkInfo>,
    /// Per leaf (position in `SplatAsset::leaves`) and streamable level slot:
    /// `[chunk, offset, count]`, chunk = [`NO_CHUNK`] when the leaf has none.
    pub runs: Vec<[u32; 3]>,
    /// SH degree of the asset; streamed palettes are decoded at this degree.
    pub sh_degree: u8,
    /// Most palette rows in one chunk.
    pub max_palette_rows: u32,
    pub source: Arc<dyn FileSource>,
}

impl std::fmt::Debug for StreamInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamInfo")
            .field("levels", &self.levels)
            .field("chunks", &self.chunks.len())
            .finish()
    }
}

/// A decoded chunk: records (each leaf run shuffled; `sh_row` = palette
/// entry or [`NO_SH`]) and palette rows at the asset's SH degree.
pub struct DecodedChunk {
    pub records: Vec<SplatRecord>,
    pub palette: Vec<u32>,
}

impl StreamInfo {
    pub fn level_count(&self) -> usize {
        self.levels.len()
    }

    /// The run of leaf `leaf` (position in `SplatAsset::leaves`) at streamable
    /// level slot `slot`.
    #[inline]
    pub fn run(&self, leaf: usize, slot: usize) -> Option<[u32; 3]> {
        let r = self.runs[leaf * self.levels.len() + slot];
        (r[0] != NO_CHUNK).then_some(r)
    }

    /// Splats of a leaf at a streamable level (0 if none).
    #[inline]
    pub fn run_count(&self, leaf: usize, slot: usize) -> u32 {
        self.run(leaf, slot).map_or(0, |r| r[2])
    }

    /// Splats in all streamable levels.
    pub fn total_splats(&self) -> u64 {
        self.chunks.iter().map(|c| c.count as u64).sum()
    }

    /// Reads and decodes one chunk.
    pub fn decode_chunk(&self, chunk: u32) -> Result<DecodedChunk, LoadError> {
        let info = self
            .chunks
            .get(chunk as usize)
            .ok_or_else(|| LoadError::Malformed(format!("no streamed chunk {chunk}")))?;
        let (mut records, palette) =
            crate::sog::decode_chunk_file(self.source.as_ref(), &info.meta_path, self.sh_degree)?;
        // Shuffle each leaf run the same way the loaded levels are shuffled,
        // so thinning by prefix stays unbiased.
        let slots = self.levels.len();
        for leaf in 0..self.runs.len() / slots.max(1) {
            for slot in 0..slots {
                let [c, offset, count] = self.runs[leaf * slots + slot];
                if c == chunk && (offset + count) as usize <= records.len() {
                    let seed = crate::asset::run_seed(leaf, 1000 + slot);
                    crate::asset::shuffle(
                        &mut records[offset as usize..(offset + count) as usize],
                        seed,
                    );
                }
            }
        }
        Ok(DecodedChunk { records, palette })
    }
}

/// A streamed run that is on the GPU.
#[derive(Debug)]
pub struct ResidentRun {
    /// Pool blocks holding the run, in order: record `k` is at
    /// `blocks[k / BLOCK] * BLOCK + k % BLOCK` in the pool.
    pub blocks: Vec<u32>,
    /// The same records, for sorting on the CPU.
    pub records: Vec<SplatRecord>,
}

/// An asset's streamed data as LOD selection sees it.
#[derive(Clone)]
pub struct StreamView {
    pub info: Arc<StreamInfo>,
    /// Per leaf and streamable level slot (same layout as `StreamInfo::runs`).
    pub runs: Arc<Vec<Option<Arc<ResidentRun>>>>,
    /// Record index of the pool's first record, relative to the asset's first record.
    pub pool_base: u32,
}

impl StreamView {
    #[inline]
    pub fn resident(&self, leaf: usize, slot: usize) -> Option<&Arc<ResidentRun>> {
        self.runs[leaf * self.info.levels.len() + slot].as_ref()
    }
}

/// A leaf that wants a streamed level (output of LOD selection).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wanted {
    pub asset: u32,
    /// Position in the asset's `leaves`.
    pub leaf: u32,
    /// Streamable level slot.
    pub slot: u32,
    /// World distance from the camera (nearest first).
    pub distance: f32,
    /// The list draws this run from the pool (else from a loaded level).
    pub drawn: bool,
}

/// Where the pool lives on the GPU (from the renderer).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoolLayout {
    pub blocks: u32,
    pub palette_slots: u32,
    /// SH rows reserved per palette slot.
    pub rows_per_palette: u32,
}

/// A write the GPU must receive.
pub enum PoolWrite {
    /// Records for one pool block (at most [`BLOCK`]).
    Block {
        block: u32,
        records: Vec<SplatRecord>,
    },
    /// Palette rows (at the asset's SH degree) for one palette slot.
    Palette {
        slot: u32,
        rows: Vec<u32>,
        degree: u8,
    },
}

/// A chunk to decode, with the wanted runs inside it (nearest first).
#[derive(Clone, Debug, PartialEq)]
pub struct ChunkRequest {
    pub asset: u32,
    pub chunk: u32,
    /// `(leaf, slot)` pairs.
    pub runs: Vec<(u32, u32)>,
    /// Distance of the nearest run.
    pub distance: f32,
}

type RunKey = (u32, u32, u32); // asset, leaf, slot

struct Entry {
    run: Arc<ResidentRun>,
    chunk: u32,
    /// The latest plan whose list drew this run (or that loaded it).
    last_drawn: u64,
    /// Wanted, but nearer runs need the room: left out of the views, so the
    /// next list stops drawing it and it can be evicted after that.
    released: bool,
}

struct Palette {
    slot: u32,
    refs: u32,
}

/// Pool statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PoolStats {
    pub runs: u32,
    pub splats: u64,
    pub blocks_used: u32,
    pub blocks: u32,
}

/// Bookkeeping for the GPU block pool (no GPU code here).
pub struct StreamPool {
    layout: PoolLayout,
    free_blocks: Vec<u32>,
    free_palettes: Vec<u32>,
    entries: HashMap<RunKey, Entry>,
    palettes: HashMap<(u32, u32), Palette>,
    /// Every run the latest plan wanted, with its distance.
    wanted: HashMap<RunKey, f32>,
    /// The wanted runs the pool should hold: the nearest that fit.
    keep: HashSet<RunKey>,
    round: u64,
    generation: u64,
    evictions: u64,
}

impl StreamPool {
    pub fn new(layout: PoolLayout) -> Self {
        Self {
            layout,
            free_blocks: (0..layout.blocks).rev().collect(),
            free_palettes: (0..layout.palette_slots).rev().collect(),
            entries: HashMap::new(),
            palettes: HashMap::new(),
            wanted: HashMap::new(),
            keep: HashSet::new(),
            round: 0,
            generation: 0,
            evictions: 0,
        }
    }

    pub fn layout(&self) -> PoolLayout {
        self.layout
    }

    /// Changes whenever runs come or go (a new draw list is due).
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Changes whenever runs are evicted. A draw list built from a view
    /// taken before the latest eviction may point at blocks that now hold
    /// other splats, so it must not be drawn.
    pub fn eviction_epoch(&self) -> u64 {
        self.evictions
    }

    pub fn stats(&self) -> PoolStats {
        PoolStats {
            runs: self.entries.len() as u32,
            splats: self
                .entries
                .values()
                .map(|e| e.run.records.len() as u64)
                .sum(),
            blocks_used: self.layout.blocks - self.free_blocks.len() as u32,
            blocks: self.layout.blocks,
        }
    }

    pub fn is_resident(&self, asset: u32, leaf: u32, slot: u32) -> bool {
        self.entries.contains_key(&(asset, leaf, slot))
    }

    /// Notes what the draw list now on screen wanted (every streamed run
    /// it would draw, resident or not) and returns the chunks to decode for
    /// the missing runs, nearest first, as many as there is room for now.
    ///
    /// The pool holds the nearest wanted runs that fit. Runs the list draws
    /// are never evicted before a later list stops drawing them; a wanted
    /// run that has to make room for nearer ones is first left out of the
    /// views (so the next list draws its loaded level instead), then evicted.
    pub fn plan(
        &mut self,
        wanted: &[Wanted],
        infos: &[Option<Arc<StreamInfo>>],
    ) -> Vec<ChunkRequest> {
        self.round += 1;
        self.wanted.clear();
        for w in wanted {
            let key = (w.asset, w.leaf, w.slot);
            if w.drawn
                && let Some(e) = self.entries.get_mut(&key)
            {
                e.last_drawn = self.round;
            }
            let d = self.wanted.entry(key).or_insert(w.distance);
            *d = d.min(w.distance);
        }

        // The nearest wanted runs that fit in the pool.
        let mut runs: Vec<(f32, RunKey, u32, u32)> = self
            .wanted
            .iter()
            .filter_map(|(&key, &d)| {
                let info = infos.get(key.0 as usize)?.as_ref()?;
                let [chunk, _, count] = info.run(key.1 as usize, key.2 as usize)?;
                (count > 0).then(|| (d, key, count.div_ceil(BLOCK), chunk))
            })
            .collect();
        runs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut room = self.layout.blocks;
        self.keep.clear();
        for &(_, key, need, _) in &runs {
            if need <= room {
                room -= need;
                self.keep.insert(key);
            }
        }
        let mut changed = false;
        for (key, e) in &mut self.entries {
            let release = self.wanted.contains_key(key) && !self.keep.contains(key);
            changed |= e.released != release;
            e.released = release;
        }
        if changed {
            self.generation += 1;
        }

        // Missing kept runs, as far as there is room now.
        let mut available = self.free_blocks.len() as u64 + self.evictable_blocks() as u64;
        let mut order: Vec<(u32, u32)> = Vec::new();
        let mut by_chunk: HashMap<(u32, u32), ChunkRequest> = HashMap::new();
        for (d, key, need, chunk) in runs {
            if !self.keep.contains(&key) || self.entries.contains_key(&key) {
                continue;
            }
            if need as u64 > available {
                continue; // a smaller run further away may still fit
            }
            available -= need as u64;
            let id = (key.0, chunk);
            let req = by_chunk.entry(id).or_insert_with(|| {
                order.push(id);
                ChunkRequest {
                    asset: key.0,
                    chunk,
                    runs: Vec::new(),
                    distance: d,
                }
            });
            req.runs.push((key.1, key.2));
        }
        order
            .into_iter()
            .filter_map(|k| by_chunk.remove(&k))
            .collect()
    }

    /// Runs that may be evicted: not drawn by the list on screen, not kept.
    fn evictable(&self) -> impl Iterator<Item = (&RunKey, &Entry)> {
        self.entries
            .iter()
            .filter(|(k, e)| e.last_drawn < self.round && !self.keep.contains(k))
    }

    fn evictable_blocks(&self) -> usize {
        self.evictable().map(|(_, e)| e.run.blocks.len()).sum()
    }

    /// Frees one run (and its palette when no other run uses it).
    fn evict(&mut self, key: RunKey) {
        if let Some(e) = self.entries.remove(&key) {
            self.free_blocks.extend(e.run.blocks.iter().copied());
            self.evictions += 1;
            if let Some(p) = self.palettes.get_mut(&(key.0, e.chunk)) {
                p.refs -= 1;
                if p.refs == 0 {
                    let slot = p.slot;
                    self.palettes.remove(&(key.0, e.chunk));
                    self.free_palettes.push(slot);
                }
            }
            self.generation += 1;
        }
    }

    /// Makes room for `blocks` blocks by evicting runs: unwanted ones
    /// first, least recently drawn first. False, with nothing evicted, if
    /// that cannot free enough.
    fn make_room(&mut self, blocks: usize) -> bool {
        if self.free_blocks.len() >= blocks {
            return true;
        }
        if self.free_blocks.len() + self.evictable_blocks() < blocks {
            return false;
        }
        let mut old: Vec<(bool, u64, RunKey)> = self
            .evictable()
            .map(|(k, e)| (self.wanted.contains_key(k), e.last_drawn, *k))
            .collect();
        old.sort_unstable();
        for (_, _, key) in old {
            if self.free_blocks.len() >= blocks {
                break;
            }
            self.evict(key);
        }
        self.free_blocks.len() >= blocks
    }

    /// The runs of chunk `chunk` of `asset` that the latest plan wants the
    /// pool to hold and that are not resident, nearest first.
    pub fn missing_runs(&self, asset: u32, chunk: u32, info: &StreamInfo) -> Vec<(u32, u32)> {
        let mut runs: Vec<(f32, u32, u32)> = self
            .wanted
            .iter()
            .filter(|&(&(a, leaf, slot), _)| {
                a == asset
                    && self.keep.contains(&(a, leaf, slot))
                    && !self.entries.contains_key(&(a, leaf, slot))
                    && info
                        .run(leaf as usize, slot as usize)
                        .is_some_and(|r| r[0] == chunk && r[2] > 0)
            })
            .map(|(&(_, leaf, slot), &d)| (d, leaf, slot))
            .collect();
        runs.sort_by(|a, b| a.0.total_cmp(&b.0).then((a.1, a.2).cmp(&(b.1, b.2))));
        runs.into_iter()
            .map(|(_, leaf, slot)| (leaf, slot))
            .collect()
    }

    /// Puts the runs of a decoded chunk that the latest plan wants the pool
    /// to hold into it (nearest first, as many as fit).
    ///
    /// `sh_base` is the SH row of palette slot 0, relative to the asset's
    /// first SH row. Returns the GPU writes to make.
    pub fn insert(
        &mut self,
        asset: u32,
        chunk: u32,
        info: &StreamInfo,
        decoded: &DecodedChunk,
        sh_base: u32,
    ) -> Vec<PoolWrite> {
        let mut writes = Vec::new();
        let runs = self.missing_runs(asset, chunk, info);
        if runs.is_empty() {
            return writes;
        }
        let key = (asset, chunk);
        // The chunk's palette, shared by its runs. Pin an existing one so the
        // evictions below cannot free it while runs are being added.
        if let Some(p) = self.palettes.get_mut(&key) {
            p.refs += 1;
        }
        let mut palette_slot = self.palettes.get(&key).map(|p| p.slot);
        let mut new_palette = false;
        let palette_rows = info
            .chunks
            .get(chunk as usize)
            .map_or(0, |c| c.palette_rows);
        if palette_slot.is_none()
            && palette_rows > 0
            && palette_rows <= self.layout.rows_per_palette
            && !decoded.palette.is_empty()
            && let Some(slot) = self.free_palettes.pop()
        {
            palette_slot = Some(slot);
            new_palette = true;
        }
        let mut placed = 0u32;
        for (leaf, slot) in runs {
            let Some([_, offset, count]) = info.run(leaf as usize, slot as usize) else {
                continue;
            };
            if (offset + count) as usize > decoded.records.len() {
                continue;
            }
            let need = count.div_ceil(BLOCK) as usize;
            if !self.make_room(need) {
                continue; // a smaller run may still fit
            }
            let blocks: Vec<u32> = (0..need).filter_map(|_| self.free_blocks.pop()).collect();
            let mut records = decoded.records[offset as usize..(offset + count) as usize].to_vec();
            for r in &mut records {
                r.sh_row = match palette_slot {
                    Some(p) if r.sh_row != NO_SH => {
                        sh_base + p * self.layout.rows_per_palette + r.sh_row
                    }
                    _ => NO_SH,
                };
            }
            for (k, &block) in blocks.iter().enumerate() {
                let start = k * BLOCK as usize;
                let end = (start + BLOCK as usize).min(records.len());
                writes.push(PoolWrite::Block {
                    block,
                    records: records[start..end].to_vec(),
                });
            }
            self.entries.insert(
                (asset, leaf, slot),
                Entry {
                    run: Arc::new(ResidentRun { blocks, records }),
                    chunk,
                    last_drawn: self.round,
                    released: false,
                },
            );
            placed += 1;
        }
        match self.palettes.get_mut(&key) {
            Some(p) => {
                p.refs = p.refs + placed - 1; // add the new runs, drop the pin
                if p.refs == 0 {
                    let slot = p.slot;
                    self.palettes.remove(&key);
                    self.free_palettes.push(slot);
                }
            }
            None => {
                if let (Some(slot), true) = (palette_slot, new_palette) {
                    if placed > 0 {
                        self.palettes.insert(key, Palette { slot, refs: placed });
                        writes.push(PoolWrite::Palette {
                            slot,
                            rows: decoded.palette.clone(),
                            degree: info.sh_degree,
                        });
                    } else {
                        self.free_palettes.push(slot);
                    }
                }
            }
        }
        if placed > 0 {
            self.generation += 1;
        }
        writes
    }

    /// The LOD-selection view of one asset's resident runs.
    pub fn view(&self, asset: u32, info: &Arc<StreamInfo>, pool_base: u32) -> StreamView {
        let mut runs = vec![None; info.runs.len()];
        let slots = info.levels.len();
        for (&(a, leaf, slot), e) in &self.entries {
            if a == asset && !e.released {
                runs[leaf as usize * slots + slot as usize] = Some(e.run.clone());
            }
        }
        StreamView {
            info: info.clone(),
            runs: Arc::new(runs),
            pool_base,
        }
    }

    /// [`view`](Self::view) for every asset that can stream; `pool_bases[i]` is
    /// the pool's first record relative to asset `i`'s first record.
    pub fn views(&self, assets: &[Arc<SplatAsset>], pool_bases: &[u32]) -> Vec<Option<StreamView>> {
        assets
            .iter()
            .zip(pool_bases)
            .enumerate()
            .map(|(i, (a, &base))| {
                a.stream
                    .as_ref()
                    .map(|info| self.view(i as u32, info, base))
            })
            .collect()
    }

    /// Forgets everything (the GPU pool was recreated).
    pub fn clear(&mut self) {
        let (generation, evictions) = (self.generation, self.evictions);
        *self = Self::new(self.layout);
        self.generation = generation + 1;
        self.evictions = evictions + 1;
    }
}

/// A chunk decode for the worker.
struct DecodeJob {
    asset: u32,
    chunk: u32,
    info: Arc<StreamInfo>,
}

struct DecodeOutput {
    asset: u32,
    chunk: u32,
    result: Result<Arc<DecodedChunk>, String>,
    elapsed: Duration,
}

/// What a [`Streamer`] has done so far.
#[derive(Clone, Debug, Default)]
pub struct StreamerStats {
    pub pool: PoolStats,
    /// Chunks waiting to be decoded, plus the one being decoded.
    pub queued: u32,
    pub decoding: bool,
    pub chunks_decoded: u64,
    /// Time spent decoding, all chunks together.
    pub decode_time: Duration,
    pub last_error: Option<String>,
}

/// Where an asset's streamed data goes on the GPU.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AssetPoolBases {
    /// The pool's first record, relative to the asset's first record.
    pub records: u32,
    /// Palette slot 0's first SH row, relative to the asset's first SH row.
    pub sh_rows: u32,
}

/// Streams the finer levels of a set of assets into one pool: plans what
/// the latest draw list wants, decodes chunks on a worker (nearest first),
/// and hands back the GPU writes for the results.
pub struct Streamer {
    pool: StreamPool,
    assets: Vec<Arc<SplatAsset>>,
    infos: Vec<Option<Arc<StreamInfo>>>,
    bases: Vec<AssetPoolBases>,
    queue: VecDeque<ChunkRequest>,
    worker: Worker<DecodeJob, DecodeOutput>,
    decoding: Option<(u32, u32)>,
    /// Recently decoded chunks (newest last).
    cache: VecDeque<((u32, u32), Arc<DecodedChunk>)>,
    cache_chunks: usize,
    views: Arc<Vec<Option<StreamView>>>,
    views_generation: Option<u64>,
    stats: StreamerStats,
}

impl Streamer {
    /// `bases[i]` says where asset `i`'s streamed data goes; `notify` is
    /// called when a decode finishes (e.g. to wake the UI); up to
    /// `cache_chunks` decoded chunks are kept for when the camera returns.
    pub fn new(
        layout: PoolLayout,
        assets: Vec<Arc<SplatAsset>>,
        bases: Vec<AssetPoolBases>,
        cache_chunks: usize,
        notify: impl Fn() + Send + 'static,
    ) -> Self {
        let infos = assets.iter().map(|a| a.stream.clone()).collect();
        let worker = Worker::spawn(
            "splat-stream",
            |job: DecodeJob| {
                let start = Instant::now();
                let result = job
                    .info
                    .decode_chunk(job.chunk)
                    .map(Arc::new)
                    .map_err(|e| e.to_string());
                DecodeOutput {
                    asset: job.asset,
                    chunk: job.chunk,
                    result,
                    elapsed: start.elapsed(),
                }
            },
            notify,
        );
        Self {
            pool: StreamPool::new(layout),
            assets,
            infos,
            bases,
            queue: VecDeque::new(),
            worker,
            decoding: None,
            cache: VecDeque::new(),
            cache_chunks,
            views: Arc::default(),
            views_generation: None,
            stats: StreamerStats::default(),
        }
    }

    /// Resident runs per asset, for `crate::lod::LodBuilder::build_streamed`.
    pub fn views(&mut self) -> Arc<Vec<Option<StreamView>>> {
        let generation = self.pool.generation();
        if self.views_generation != Some(generation) {
            let bases: Vec<u32> = self.bases.iter().map(|b| b.records).collect();
            self.views = Arc::new(self.pool.views(&self.assets, &bases));
            self.views_generation = Some(generation);
        }
        self.views.clone()
    }

    /// Changes when runs come or go: draw lists built before are out of date.
    pub fn generation(&self) -> u64 {
        self.pool.generation()
    }

    /// See [`StreamPool::eviction_epoch`]: a list built from views older
    /// than this must not be drawn.
    pub fn eviction_epoch(&self) -> u64 {
        self.pool.eviction_epoch()
    }

    /// True while chunks are queued or decoding.
    pub fn is_busy(&self) -> bool {
        self.decoding.is_some() || !self.queue.is_empty()
    }

    pub fn stats(&self) -> StreamerStats {
        StreamerStats {
            pool: self.pool.stats(),
            queued: self.queue.len() as u32 + self.decoding.is_some() as u32,
            decoding: self.decoding.is_some(),
            ..self.stats.clone()
        }
    }

    /// A draw list is now on screen: keep what it draws and queue the
    /// chunks of the runs it wants but lacks (replacing the old queue).
    pub fn plan(&mut self, wanted: &[Wanted]) {
        let requests = self.pool.plan(wanted, &self.infos);
        self.queue = requests
            .into_iter()
            .filter(|r| self.decoding != Some((r.asset, r.chunk)))
            .collect();
    }

    fn insert(&mut self, asset: u32, chunk: u32, decoded: &DecodedChunk) -> Vec<PoolWrite> {
        match (
            self.infos.get(asset as usize),
            self.bases.get(asset as usize),
        ) {
            (Some(Some(info)), Some(bases)) => {
                let info = info.clone();
                self.pool
                    .insert(asset, chunk, &info, decoded, bases.sh_rows)
            }
            _ => Vec::new(),
        }
    }

    /// Takes in finished decodes and, if `may_start`, starts the next one.
    /// Returns the GPU writes to make (before the next draw list is drawn).
    pub fn update(&mut self, may_start: bool) -> Vec<PoolWrite> {
        let mut writes = Vec::new();
        if let Some(out) = self.worker.poll() {
            self.decoding = None;
            self.stats.chunks_decoded += 1;
            self.stats.decode_time += out.elapsed;
            match out.result {
                Ok(decoded) => {
                    writes.extend(self.insert(out.asset, out.chunk, &decoded));
                    self.cache.push_back(((out.asset, out.chunk), decoded));
                    while self.cache.len() > self.cache_chunks {
                        self.cache.pop_front();
                    }
                }
                Err(e) => {
                    log::warn!("streaming chunk {} failed: {e}", out.chunk);
                    self.stats.last_error = Some(e);
                }
            }
        }
        while may_start && self.decoding.is_none() && !self.worker.is_busy() {
            let Some(req) = self.queue.pop_front() else {
                break;
            };
            let Some(Some(info)) = self.infos.get(req.asset as usize).cloned() else {
                continue;
            };
            if self
                .pool
                .missing_runs(req.asset, req.chunk, &info)
                .is_empty()
            {
                continue;
            }
            let cached = self
                .cache
                .iter()
                .find(|(k, _)| *k == (req.asset, req.chunk))
                .map(|(_, d)| d.clone());
            if let Some(decoded) = cached {
                writes.extend(self.insert(req.asset, req.chunk, &decoded));
                continue;
            }
            if self.worker.submit(DecodeJob {
                asset: req.asset,
                chunk: req.chunk,
                info,
            }) {
                self.decoding = Some((req.asset, req.chunk));
            }
        }
        writes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct NoFiles;
    impl FileSource for NoFiles {
        fn read(&self, path: &str) -> Result<Vec<u8>, LoadError> {
            Err(LoadError::Malformed(path.into()))
        }
    }

    /// Three leaves in one chunk of 3 * 20,000 records, one streamable level.
    fn info() -> Arc<StreamInfo> {
        Arc::new(StreamInfo {
            levels: vec![0],
            chunks: vec![StreamChunkInfo {
                meta_path: "0_0/meta.json".into(),
                level: 0,
                count: 60_000,
                palette_rows: 2,
            }],
            runs: vec![[0, 0, 20_000], [0, 20_000, 20_000], [0, 40_000, 20_000]],
            sh_degree: 1,
            max_palette_rows: 2,
            source: Arc::new(NoFiles),
        })
    }

    fn decoded() -> DecodedChunk {
        let mut records = vec![SplatRecord::default(); 60_000];
        for (i, r) in records.iter_mut().enumerate() {
            r.pos = [i as f32, 0.0, 0.0];
            r.sh_row = (i % 2) as u32;
        }
        DecodedChunk {
            records,
            palette: vec![7; 2 * crate::record::sh_words(1)],
        }
    }

    fn want(leaf: u32, distance: f32) -> Wanted {
        Wanted {
            asset: 0,
            leaf,
            slot: 0,
            distance,
            drawn: false,
        }
    }

    fn drawn(leaf: u32, distance: f32) -> Wanted {
        Wanted {
            drawn: true,
            ..want(leaf, distance)
        }
    }

    fn pool(blocks: u32) -> StreamPool {
        StreamPool::new(PoolLayout {
            blocks,
            palette_slots: 2,
            rows_per_palette: 4,
        })
    }

    #[test]
    fn plans_missing_runs_by_chunk_and_inserts_them() {
        let info = info();
        let infos = vec![Some(info.clone())];
        let mut pool = pool(8);
        let req = pool.plan(&[want(2, 5.0), want(0, 1.0)], &infos);
        assert_eq!(req.len(), 1);
        assert_eq!(req[0].runs, vec![(0, 0), (2, 0)], "nearest first");
        assert_eq!(req[0].distance, 1.0);
        let writes = pool.insert(0, req[0].chunk, &info, &decoded(), 100);
        // 2 runs x 2 blocks + 1 palette.
        let blocks = writes
            .iter()
            .filter(|w| matches!(w, PoolWrite::Block { .. }))
            .count();
        assert_eq!(blocks, 4);
        let palettes = writes
            .iter()
            .filter(|w| matches!(w, PoolWrite::Palette { .. }))
            .count();
        assert_eq!(palettes, 1);
        assert!(pool.is_resident(0, 0, 0) && pool.is_resident(0, 2, 0));
        assert_eq!(pool.stats().blocks_used, 4);
        let view = pool.view(0, &info, 5000);
        let run = view.resident(2, 0).unwrap();
        assert_eq!(run.records[0].pos[0], 40_000.0);
        // SH rows point into the palette slot (relative base 100).
        assert!(
            run.records
                .iter()
                .all(|r| r.sh_row >= 100 && r.sh_row < 108)
        );
        // Already resident: nothing more to load.
        assert!(pool.plan(&[drawn(0, 1.0)], &infos).is_empty());
    }

    #[test]
    fn plans_only_what_the_pool_can_hold() {
        let info = info();
        let infos = vec![Some(info.clone())];
        // Room for one run of 2 blocks.
        let mut pool = pool(3);
        let req = pool.plan(&[want(1, 9.0), want(0, 1.0), want(2, 5.0)], &infos);
        assert_eq!(req.len(), 1);
        assert_eq!(req[0].runs, vec![(0, 0)], "only the nearest run fits");
        pool.insert(0, req[0].chunk, &info, &decoded(), 0);
        assert_eq!(pool.stats().runs, 1);
        // The pool holds the nearest run: nothing more to decode.
        assert!(pool.plan(&[drawn(0, 1.0), want(1, 2.0)], &infos).is_empty());
        // Once leaf 0 is no longer wanted, its blocks can be reused.
        let req = pool.plan(&[want(1, 2.0)], &infos);
        assert_eq!(req[0].runs, vec![(1, 0)]);
        let epoch = pool.eviction_epoch();
        pool.insert(0, req[0].chunk, &info, &decoded(), 0);
        assert!(pool.is_resident(0, 1, 0) && !pool.is_resident(0, 0, 0));
        assert!(pool.eviction_epoch() > epoch);
    }

    #[test]
    fn nearer_runs_take_the_room_of_farther_ones_after_one_list() {
        let info = info();
        let infos = vec![Some(info.clone())];
        // Room for two runs (2 blocks each).
        let mut pool = pool(4);
        let r = pool.plan(&[want(0, 1.0), want(1, 2.0)], &infos);
        pool.insert(0, r[0].chunk, &info, &decoded(), 0);
        assert_eq!(pool.stats().runs, 2);
        // Leaf 2 is now nearest. Leaf 1 is still drawn by the list on screen:
        // it is released from the views but stays resident for now.
        let generation = pool.generation();
        let r = pool.plan(&[want(2, 1.0), drawn(0, 3.0), drawn(1, 4.0)], &infos);
        assert!(r.is_empty(), "no room until leaf 1 is no longer drawn");
        assert!(pool.generation() > generation);
        let view = pool.view(0, &info, 0);
        assert!(view.resident(0, 0).is_some());
        assert!(view.resident(1, 0).is_none(), "released");
        assert!(pool.is_resident(0, 1, 0));
        // The next list draws leaf 1 from its loaded level: now it goes.
        let r = pool.plan(&[want(2, 1.0), drawn(0, 3.0), want(1, 4.0)], &infos);
        assert_eq!(r[0].runs, vec![(2, 0)]);
        pool.insert(0, r[0].chunk, &info, &decoded(), 0);
        assert!(pool.is_resident(0, 2, 0) && pool.is_resident(0, 0, 0));
        assert!(!pool.is_resident(0, 1, 0));
    }
}
