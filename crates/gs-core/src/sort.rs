//! Runs the LOD selection and depth sort off the UI thread.
//!
//! [`SortWorker`] builds draw lists ([`crate::lod`]) on a background thread so
//! the UI never waits (in the browser, where there are no threads, it builds
//! them inline).

use std::sync::Arc;

// `std::time::Instant` panics on wasm32-unknown-unknown; web-time re-exports
// the std types on native targets and uses `performance.now()` in browsers.
use web_time::{Duration, Instant};

use crate::asset::SplatAsset;
use crate::lod::{DrawList, Instance, LodBuilder, LodParams, View};
use crate::stream::StreamView;
use crate::worker::Worker;

/// A request for the worker.
pub struct SortJob {
    /// Caller-defined id, returned with the result.
    pub id: u64,
    pub assets: Arc<Vec<Arc<SplatAsset>>>,
    /// Resident streamed runs per asset (may be empty).
    pub streams: Arc<Vec<Option<StreamView>>>,
    /// Shared with the caller, who uploads the same instances with the list.
    pub instances: Arc<Vec<Instance>>,
    pub view: View,
    pub params: LodParams,
}

/// A finished draw list.
pub struct SortOutput {
    pub id: u64,
    pub list: DrawList,
    pub elapsed: Duration,
}

/// Runs one job and times it.
fn run_job(builder: &mut LodBuilder, job: SortJob) -> SortOutput {
    let start = Instant::now();
    let mut list = DrawList::default();
    builder.build_streamed(
        &job.assets,
        &job.streams,
        &job.instances,
        &job.view,
        &job.params,
        &mut list,
    );
    SortOutput {
        id: job.id,
        list,
        elapsed: start.elapsed(),
    }
}

/// Builds draw lists without blocking the caller where the platform allows
/// it (see [`Worker`]): on a background thread on native targets, inline in
/// the browser (resting after each sort for as long as it took, so sorting
/// takes at most about half of the main thread while the camera moves).
pub type SortWorker = Worker<SortJob, SortOutput>;

/// Starts a [`SortWorker`]. `notify` is called after each finished sort
/// (e.g. to wake the UI); on native targets it runs on the worker thread.
pub fn spawn_sort_worker(notify: impl Fn() + Send + 'static) -> SortWorker {
    let mut builder = LodBuilder::default();
    Worker::spawn("splat-sort", move |job| run_job(&mut builder, job), notify)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synthetic;
    use glam::{Mat4, Vec3};

    #[test]
    fn worker_returns_results() {
        let c = synthetic::demo_scene();
        let assets = Arc::new(vec![Arc::new(SplatAsset::from_cloud("demo", &c))]);
        let eye = Vec3::new(0.0, 2.0, 6.0);
        let view = View {
            view: glam::camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::Y),
            proj: glam::camera::rh::proj::directx::perspective_infinite_reverse(1.0, 1.5, 0.01),
            camera_position: eye,
            height_px: 600.0,
            near: 0.01,
        };
        let mut w = spawn_sort_worker(|| {});
        assert!(w.submit(SortJob {
            id: 7,
            assets,
            streams: Arc::default(),
            instances: Arc::new(vec![Instance::new(0, Mat4::IDENTITY)]),
            view,
            params: LodParams::default(),
        }));
        let start = Instant::now();
        loop {
            if let Some(out) = w.poll() {
                assert_eq!(out.id, 7);
                assert!(!out.list.entries.is_empty());
                break;
            }
            assert!(
                start.elapsed() < Duration::from_secs(10),
                "worker timed out"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(!w.is_busy());
    }
}
