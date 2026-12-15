//! One background job at a time, on any platform.
//!
//! [`Worker`] runs jobs on a thread of its own on native targets. In the
//! browser (wasm32, no threads) `submit` runs the job right away and `poll`
//! hands the result over, so callers use the same code everywhere; there the
//! worker also rests after each job for as long as the job took, so that the
//! work takes at most about half of the main thread.

/// Runs jobs of type `J` into results of type `R`, one at a time.
pub struct Worker<J: Send + 'static, R: Send + 'static> {
    backend: Backend<J, R>,
    in_flight: bool,
}

impl<J: Send + 'static, R: Send + 'static> Worker<J, R> {
    /// `run` does the work (on the worker thread where there is one);
    /// `notify` is called after each finished job (e.g. to wake the UI).
    pub fn spawn(
        name: &str,
        run: impl FnMut(J) -> R + Send + 'static,
        notify: impl Fn() + Send + 'static,
    ) -> Self {
        Self {
            backend: Backend::spawn(name, run, notify),
            in_flight: false,
        }
    }

    /// True while a job runs (in the browser: or while the worker rests).
    pub fn is_busy(&self) -> bool {
        self.in_flight || self.backend.resting()
    }

    /// Starts a job. Returns `false` (and drops the job) while the worker is busy.
    pub fn submit(&mut self, job: J) -> bool {
        if self.is_busy() {
            return false;
        }
        self.in_flight = self.backend.submit(job);
        self.in_flight
    }

    /// Returns the finished job's result, if any.
    pub fn poll(&mut self) -> Option<R> {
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
    use std::sync::mpsc::{self, Receiver, Sender};
    use std::thread::JoinHandle;

    pub(super) struct Backend<J, R> {
        jobs: Option<Sender<J>>,
        results: Receiver<R>,
        thread: Option<JoinHandle<()>>,
    }

    impl<J: Send + 'static, R: Send + 'static> Backend<J, R> {
        pub(super) fn spawn(
            name: &str,
            mut run: impl FnMut(J) -> R + Send + 'static,
            notify: impl Fn() + Send + 'static,
        ) -> Self {
            let (job_tx, job_rx) = mpsc::channel::<J>();
            let (out_tx, out_rx) = mpsc::channel::<R>();
            let thread = std::thread::Builder::new()
                .name(name.into())
                .spawn(move || {
                    while let Ok(job) = job_rx.recv() {
                        if out_tx.send(run(job)).is_err() {
                            return;
                        }
                        notify();
                    }
                })
                .expect("failed to start a worker thread");
            Self {
                jobs: Some(job_tx),
                results: out_rx,
                thread: Some(thread),
            }
        }

        pub(super) fn submit(&mut self, job: J) -> bool {
            self.jobs.as_ref().is_some_and(|tx| tx.send(job).is_ok())
        }

        pub(super) fn resting(&self) -> bool {
            false
        }

        pub(super) fn poll(&mut self) -> Option<R> {
            self.results.try_recv().ok()
        }
    }

    impl<J, R> Drop for Backend<J, R> {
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
    // `std::time::Instant` panics on wasm32-unknown-unknown.
    use web_time::Instant;

    type Run<J, R> = Box<dyn FnMut(J) -> R>;

    pub(super) struct Backend<J, R> {
        run: Run<J, R>,
        ready: Option<R>,
        rest_until: Option<Instant>,
        notify: Box<dyn Fn()>,
    }

    impl<J: Send + 'static, R: Send + 'static> Backend<J, R> {
        pub(super) fn spawn(
            _name: &str,
            run: impl FnMut(J) -> R + Send + 'static,
            notify: impl Fn() + Send + 'static,
        ) -> Self {
            Self {
                run: Box::new(run),
                ready: None,
                rest_until: None,
                notify: Box::new(notify),
            }
        }

        pub(super) fn submit(&mut self, job: J) -> bool {
            let start = Instant::now();
            let out = (self.run)(job);
            self.rest_until = Some(Instant::now() + start.elapsed());
            self.ready = Some(out);
            // The result is picked up by the next `poll`; ask for that frame.
            (self.notify)();
            true
        }

        pub(super) fn resting(&self) -> bool {
            self.rest_until.is_some_and(|t| Instant::now() < t)
        }

        pub(super) fn poll(&mut self) -> Option<R> {
            self.ready.take()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use web_time::{Duration, Instant};

    #[test]
    fn runs_one_job_at_a_time() {
        let mut w = Worker::spawn("test", |x: u32| x * 2, || {});
        assert!(w.submit(21));
        assert!(!w.submit(1), "busy until the result is taken");
        let start = Instant::now();
        let out = loop {
            if let Some(out) = w.poll() {
                break out;
            }
            assert!(start.elapsed() < Duration::from_secs(10), "timed out");
            std::thread::sleep(Duration::from_millis(1));
        };
        assert_eq!(out, 42);
        assert!(!w.is_busy());
        assert!(w.submit(2));
    }
}
