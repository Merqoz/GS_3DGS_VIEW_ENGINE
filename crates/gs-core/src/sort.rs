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

/// A request for the worker.
pub struct SortJob {
    /// Caller-defined id, returned with the result.
    pub id: u64,
    pub assets: Arc<Vec<Arc<SplatAsset>>>,
    pub instances: Vec<Instance>,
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
    builder.build(
        &job.assets,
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

/// Sorts without blocking the caller where the platform allows it.
///
/// On native targets the sort runs on a background thread. Only one job is in
/// flight at a time; if several requests queue up, the worker skips straight
/// to the newest. In the browser (wasm32, no threads) `submit` sorts right
/// away and `poll` hands the result over, so the API is the same everywhere;
/// there the worker also rests after each sort for as long as the sort took,
/// so that sorting takes at most about half of the main thread while the
/// camera moves.
pub struct SortWorker {
    backend: Backend,
    in_flight: bool,
}

impl SortWorker {
    /// `notify` is called after each finished sort (e.g. to wake the UI). On
    /// native targets it runs on the worker thread.
    pub fn spawn(notify: impl Fn() + Send + 'static) -> Self {
        Self {
            backend: Backend::spawn(notify),
            in_flight: false,
        }
    }

    /// True while a sort runs (in the browser: or while the worker rests).
    pub fn is_busy(&self) -> bool {
        self.in_flight || self.backend.resting()
    }

    /// Starts a sort. Returns `false` (and drops the job) while the worker is
    /// busy.
    pub fn submit(&mut self, job: SortJob) -> bool {
        if self.is_busy() {
            return false;
        }
        self.in_flight = self.backend.submit(job);
        self.in_flight
    }

    /// Returns the finished sort, if any.
    pub fn poll(&mut self) -> Option<SortOutput> {
        let out = self.backend.poll();
        if out.is_some() {
            self.in_flight = false;
        }
        out
    }
}

#[cfg(not(target_arch = "wasm32"))]
use native::Backend;
#[cfg(target_arch = "wasm32")]
use web::Backend;

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
    use std::thread::JoinHandle;

    use super::{LodBuilder, SortJob, SortOutput, run_job};

    pub(super) struct Backend {
        jobs: Option<Sender<SortJob>>,
        results: Receiver<SortOutput>,
        thread: Option<JoinHandle<()>>,
    }

    impl Backend {
        pub(super) fn spawn(notify: impl Fn() + Send + 'static) -> Self {
            let (job_tx, job_rx) = mpsc::channel::<SortJob>();
            let (out_tx, out_rx) = mpsc::channel::<SortOutput>();
            let thread = std::thread::Builder::new()
                .name("splat-sort".into())
                .spawn(move || {
                    let mut builder = LodBuilder::default();
                    while let Ok(mut job) = job_rx.recv() {
                        loop {
                            match job_rx.try_recv() {
                                Ok(newer) => job = newer,
                                Err(TryRecvError::Empty) => break,
                                Err(TryRecvError::Disconnected) => return,
                            }
                        }
                        if out_tx.send(run_job(&mut builder, job)).is_err() {
                            return;
                        }
                        notify();
                    }
                })
                .expect("failed to start the sort thread");
            Self {
                jobs: Some(job_tx),
                results: out_rx,
                thread: Some(thread),
            }
        }

        pub(super) fn submit(&mut self, job: SortJob) -> bool {
            self.jobs.as_ref().is_some_and(|tx| tx.send(job).is_ok())
        }

        pub(super) fn resting(&self) -> bool {
            false
        }

        pub(super) fn poll(&mut self) -> Option<SortOutput> {
            self.results.try_recv().ok()
        }
    }

    impl Drop for Backend {
        fn drop(&mut self) {
            self.jobs.take(); // closes the channel; the thread exits
            if let Some(t) = self.thread.take() {
                let _ = t.join();
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod web {
    use super::{Instant, LodBuilder, SortJob, SortOutput, run_job};

    pub(super) struct Backend {
        builder: LodBuilder,
        ready: Option<SortOutput>,
        rest_until: Option<Instant>,
        notify: Box<dyn Fn()>,
    }

    impl Backend {
        pub(super) fn spawn(notify: impl Fn() + Send + 'static) -> Self {
            Self {
                builder: LodBuilder::default(),
                ready: None,
                rest_until: None,
                notify: Box::new(notify),
            }
        }

        pub(super) fn submit(&mut self, job: SortJob) -> bool {
            let out = run_job(&mut self.builder, job);
            self.rest_until = Some(Instant::now() + out.elapsed);
            self.ready = Some(out);
            // The result is picked up by the next `poll`; ask for that frame.
            (self.notify)();
            true
        }

        pub(super) fn resting(&self) -> bool {
            self.rest_until.is_some_and(|t| Instant::now() < t)
        }

        pub(super) fn poll(&mut self) -> Option<SortOutput> {
            self.ready.take()
        }
    }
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
        let mut w = SortWorker::spawn(|| {});
        assert!(w.submit(SortJob {
            id: 7,
            assets,
            instances: vec![Instance::new(0, Mat4::IDENTITY)],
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
