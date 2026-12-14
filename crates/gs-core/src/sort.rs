//! Back-to-front depth sorting for alpha-blended splats.
//!
//! All objects are sorted together into one list, so splats of overlapping
//! objects interleave correctly. The sort is a single-pass counting sort on
//! 16-bit keys taken from the float bit pattern of the depth. Positive floats
//! sort like their bits, and the bits are roughly logarithmic, so near splats
//! get fine depth resolution while kilometres of background still fit in
//! 65,536 buckets (about 0.03 % relative depth per bucket on large scenes).
//!
//! [`SortWorker`] runs the sort on a background thread so the UI never waits.

use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::cloud::SplatCloud;

const BUCKETS: usize = 1 << 16;

/// Bit mixer shared with the GPU (`hash32` in `preprocess.wgsl`).
#[inline]
pub fn hash32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

/// Deterministic subsampling used by the density slider. The GPU uses the
/// same test, so sorted and unsorted display modes drop the same splats.
#[inline]
pub fn keep_for_density(global_index: u32, density: f32) -> bool {
    density >= 1.0 || ((hash32(global_index) >> 8) as f32) < density * 16_777_216.0
}

/// One object's part in a sort.
#[derive(Clone, Copy, Debug)]
pub struct ObjectDepth {
    /// Index of the object's cloud in [`SortScene::clouds`].
    pub object: usize,
    /// View-space depth row: `depth(p) = row.xyz · p + row.w`, the distance in
    /// front of the camera for an object-space point `p`.
    pub depth_row: [f32; 4],
    pub visible: bool,
}

/// Filters applied while sorting (same meaning as on the GPU).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SortParams {
    /// Splats with opacity below this are skipped.
    pub min_opacity: f32,
    /// Fraction of splats kept (1.0 = all).
    pub density: f32,
    /// Splats closer than this (or behind the camera) are skipped.
    pub near: f32,
}

impl Default for SortParams {
    fn default() -> Self {
        Self {
            min_opacity: 0.0,
            density: 1.0,
            near: 0.0,
        }
    }
}

/// The clouds of a scene in upload order. Global splat index of cloud `k`'s
/// splat `i` is `offsets[k] + i`.
#[derive(Clone, Debug, Default)]
pub struct SortScene {
    pub clouds: Vec<Arc<SplatCloud>>,
    pub offsets: Vec<u32>,
}

impl SortScene {
    pub fn new(clouds: Vec<Arc<SplatCloud>>) -> Self {
        let mut offsets = Vec::with_capacity(clouds.len());
        let mut total = 0u32;
        for c in &clouds {
            offsets.push(total);
            total += c.len() as u32;
        }
        Self { clouds, offsets }
    }

    pub fn total(&self) -> usize {
        self.clouds.iter().map(|c| c.len()).sum()
    }
}

/// Reusable scratch buffers for sorting.
#[derive(Default)]
pub struct DepthSorter {
    indices: Vec<u32>,
    keys: Vec<u32>,
    counts: Vec<u32>,
}

impl DepthSorter {
    /// Writes the global indices of all drawable splats, farthest first, to `out`.
    pub fn sort(
        &mut self,
        scene: &SortScene,
        objects: &[ObjectDepth],
        params: &SortParams,
        out: &mut Vec<u32>,
    ) {
        self.indices.clear();
        self.keys.clear();
        out.clear();

        let near = params.near.max(1e-9);
        let mut min_bits = u32::MAX;
        let mut max_bits = 0u32;
        for o in objects.iter().filter(|o| o.visible) {
            let Some(cloud) = scene.clouds.get(o.object) else {
                continue;
            };
            let base = scene.offsets[o.object];
            let [rx, ry, rz, rw] = o.depth_row;
            for (i, (p, &a)) in cloud.positions.iter().zip(&cloud.opacities).enumerate() {
                if a < params.min_opacity {
                    continue;
                }
                let global = base + i as u32;
                if !keep_for_density(global, params.density) {
                    continue;
                }
                let d = rx * p[0] + ry * p[1] + rz * p[2] + rw;
                // Also rejects NaN depths.
                if d.partial_cmp(&near) != Some(std::cmp::Ordering::Greater) {
                    continue;
                }
                let bits = d.to_bits();
                min_bits = min_bits.min(bits);
                max_bits = max_bits.max(bits);
                self.indices.push(global);
                self.keys.push(bits);
            }
        }
        if self.indices.is_empty() {
            return;
        }

        // Shift the bit range down to 16 bits.
        let range = (max_bits - min_bits) as u64;
        let mut shift = 0u32;
        while (range >> shift) >= BUCKETS as u64 {
            shift += 1;
        }
        // Far splats first: invert the key.
        let top = (BUCKETS - 1) as u32;
        for k in &mut self.keys {
            *k = top - ((*k - min_bits) >> shift);
        }

        self.counts.clear();
        self.counts.resize(BUCKETS, 0);
        for &k in &self.keys {
            self.counts[k as usize] += 1;
        }
        let mut sum = 0u32;
        for c in &mut self.counts {
            let n = *c;
            *c = sum;
            sum += n;
        }
        out.resize(self.indices.len(), 0);
        for (&k, &idx) in self.keys.iter().zip(&self.indices) {
            let slot = &mut self.counts[k as usize];
            out[*slot as usize] = idx;
            *slot += 1;
        }
    }
}

/// A sort request for the background worker.
pub struct SortJob {
    /// Caller-defined id, returned with the result.
    pub id: u64,
    pub scene: Arc<SortScene>,
    pub objects: Vec<ObjectDepth>,
    pub params: SortParams,
}

/// A finished sort.
pub struct SortOutput {
    pub id: u64,
    pub indices: Vec<u32>,
    pub elapsed: Duration,
}

/// Sorts on a background thread. Only one job is in flight at a time; if
/// several requests queue up, the worker skips straight to the newest.
pub struct SortWorker {
    jobs: Option<Sender<SortJob>>,
    results: Receiver<SortOutput>,
    in_flight: bool,
    thread: Option<JoinHandle<()>>,
}

impl SortWorker {
    /// `notify` is called from the worker thread after each finished sort
    /// (e.g. to wake the UI).
    pub fn spawn(notify: impl Fn() + Send + 'static) -> Self {
        let (job_tx, job_rx) = mpsc::channel::<SortJob>();
        let (out_tx, out_rx) = mpsc::channel::<SortOutput>();
        let thread = std::thread::Builder::new()
            .name("splat-sort".into())
            .spawn(move || {
                let mut sorter = DepthSorter::default();
                while let Ok(mut job) = job_rx.recv() {
                    loop {
                        match job_rx.try_recv() {
                            Ok(newer) => job = newer,
                            Err(TryRecvError::Empty) => break,
                            Err(TryRecvError::Disconnected) => return,
                        }
                    }
                    let start = Instant::now();
                    let mut indices = Vec::new();
                    sorter.sort(&job.scene, &job.objects, &job.params, &mut indices);
                    let out = SortOutput {
                        id: job.id,
                        indices,
                        elapsed: start.elapsed(),
                    };
                    if out_tx.send(out).is_err() {
                        return;
                    }
                    notify();
                }
            })
            .expect("failed to start the sort thread");
        Self {
            jobs: Some(job_tx),
            results: out_rx,
            in_flight: false,
            thread: Some(thread),
        }
    }

    pub fn is_busy(&self) -> bool {
        self.in_flight
    }

    /// Starts a sort. Returns `false` (and drops the job) while another sort
    /// is still running.
    pub fn submit(&mut self, job: SortJob) -> bool {
        if self.in_flight {
            return false;
        }
        if let Some(tx) = &self.jobs
            && tx.send(job).is_ok()
        {
            self.in_flight = true;
            return true;
        }
        false
    }

    /// Returns the finished sort, if any.
    pub fn poll(&mut self) -> Option<SortOutput> {
        match self.results.try_recv() {
            Ok(out) => {
                self.in_flight = false;
                Some(out)
            }
            Err(_) => None,
        }
    }
}

impl Drop for SortWorker {
    fn drop(&mut self) {
        self.jobs.take(); // closes the channel; the thread exits
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthetic;

    fn depth_row_looking_down_minus_z(cam_z: f32) -> [f32; 4] {
        // Camera at (0,0,cam_z) looking towards -Z: depth = cam_z - p.z
        [0.0, 0.0, -1.0, cam_z]
    }

    #[test]
    fn sorts_far_to_near_across_objects() {
        let a = Arc::new(synthetic::line_along_z(1000, -50.0, 50.0));
        let b = Arc::new(synthetic::line_along_z(777, -20.0, 30.0));
        let scene = SortScene::new(vec![a, b]);
        let objects: Vec<ObjectDepth> = (0..2)
            .map(|k| ObjectDepth {
                object: k,
                depth_row: depth_row_looking_down_minus_z(100.0),
                visible: true,
            })
            .collect();
        let mut out = Vec::new();
        DepthSorter::default().sort(&scene, &objects, &SortParams::default(), &mut out);
        assert_eq!(out.len(), 1777);

        let z_of = |g: u32| {
            let g = g as usize;
            if g < 1000 {
                scene.clouds[0].positions[g][2]
            } else {
                scene.clouds[1].positions[g - 1000][2]
            }
        };
        // Depth = 100 - z must never increase along the list (far first),
        // up to the key quantisation (a few hundred float ULPs, ~1e-4 relative).
        let depths: Vec<f32> = out.iter().map(|&g| 100.0 - z_of(g)).collect();
        for w in depths.windows(2) {
            assert!(w[0] >= w[1] * (1.0 - 1e-4), "{} then {}", w[0], w[1]);
        }
        assert!(depths[0] > 149.0 && depths[depths.len() - 1] < 51.0);
    }

    #[test]
    fn skips_hidden_behind_and_filtered() {
        let cloud = Arc::new(synthetic::line_along_z(100, -10.0, 10.0));
        let scene = SortScene::new(vec![cloud]);
        let objects = [ObjectDepth {
            object: 0,
            depth_row: depth_row_looking_down_minus_z(0.0),
            visible: true,
        }];
        let mut out = Vec::new();
        let mut sorter = DepthSorter::default();
        // Camera at z=0 looking down -Z: only the half with z < 0 is in front.
        sorter.sort(&scene, &objects, &SortParams::default(), &mut out);
        assert!(
            out.iter()
                .all(|&g| scene.clouds[0].positions[g as usize][2] < 0.0)
        );
        assert_eq!(out.len(), 50);

        let hidden = [ObjectDepth {
            visible: false,
            ..objects[0]
        }];
        sorter.sort(&scene, &hidden, &SortParams::default(), &mut out);
        assert!(out.is_empty());

        let params = SortParams {
            density: 0.5,
            ..Default::default()
        };
        sorter.sort(&scene, &objects, &params, &mut out);
        assert!(out.len() < 50);
        assert!(out.iter().all(|&g| keep_for_density(g, 0.5)));
    }

    #[test]
    fn density_hash_keeps_roughly_the_requested_fraction() {
        let kept = (0..100_000u32)
            .filter(|&i| keep_for_density(i, 0.25))
            .count();
        assert!((23_000..27_000).contains(&kept), "{kept}");
    }

    #[test]
    fn worker_returns_results() {
        let scene = Arc::new(SortScene::new(vec![Arc::new(synthetic::line_along_z(
            10, -5.0, -1.0,
        ))]));
        let mut w = SortWorker::spawn(|| {});
        assert!(w.submit(SortJob {
            id: 7,
            scene,
            objects: vec![ObjectDepth {
                object: 0,
                depth_row: depth_row_looking_down_minus_z(0.0),
                visible: true,
            }],
            params: SortParams::default(),
        }));
        let start = Instant::now();
        loop {
            if let Some(out) = w.poll() {
                assert_eq!(out.id, 7);
                assert_eq!(out.indices.len(), 10);
                assert_eq!(out.indices[0], 0); // z = -5 is farthest
                break;
            }
            assert!(start.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(!w.is_busy());
    }
}
