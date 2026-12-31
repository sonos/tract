//! A persistent fork-join pool for tract's per-op parallel regions.
//!
//! Each region is a flat list of `n` tasks, claimed by index from a shared
//! counter. The calling thread claims tasks like any worker, so a pool of `n`
//! threads keeps `n` cores busy with `n - 1` spawned workers. Between regions,
//! workers spin for a while before parking, so the back-to-back regions of a
//! plan run reach running threads instead of waking parked ones. The spin
//! defaults to 500 µs, or to the short policy of [`SpinPool::narrow_spin`];
//! [`TRACT_SPIN_POOL_SPIN_US`] fixes it.
//!
//! A worker that has not picked a region up by the time the caller has claimed
//! every task is not waited for: the caller only waits for the workers that
//! attached to the region. A region submitted while another runs (a second
//! thread sharing the pool, or a task submitting from inside a region) runs
//! serially on the submitting thread.

use std::any::Any;
use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use tract_data::internal::TractResult;

tract_data::declare_knob!(
    global TRACT_SPIN_POOL_SPIN_US,
    Option<usize>,
    None,
    "Microseconds an idle spin-pool worker keeps polling for the next parallel region before parking. 0 parks at once. Unset lets the pool pick its spin."
);

tract_data::declare_knob!(
    global TRACT_SPIN_POOL_GAP_US,
    usize,
    10,
    "For pools of up to two threads on the short spin policy: microseconds under which the recent mean gap between regions makes workers spin for twice as long instead of parking at once. 0 always parks at once."
);

const COUNT_MASK: u64 = 0xFFFF;
const CLOSED: u64 = 1 << 16;
const EPOCH_SHIFT: u32 = 17;

type Task = dyn Fn(usize) + Sync;

thread_local! {
    static IN_REGION: Cell<bool> = const { Cell::new(false) };
}

struct Shared {
    /// `epoch << EPOCH_SHIFT | CLOSED? | attached workers`.
    state: AtomicU64,
    task: Mutex<Option<&'static Task>>,
    next: AtomicUsize,
    n_tasks: AtomicUsize,
    sleepers: AtomicUsize,
    sleep_lock: Mutex<()>,
    wake: Condvar,
    shutdown: AtomicBool,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
    spin_ns: AtomicU64,
}

impl Shared {
    fn claim_all(&self, task: &(dyn Fn(usize) + Sync + '_)) {
        let n = self.n_tasks.load(Ordering::Relaxed);
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            task(i);
        }
    }

    fn worker(&self) {
        IN_REGION.set(true);
        let mut seen = 0;
        while !self.shutdown.load(Ordering::Acquire) {
            let Some(epoch) = self.attach(seen) else {
                self.idle(seen);
                continue;
            };
            seen = epoch;
            let task = (*self.task.lock().unwrap()).expect("attached region has a task");
            if let Err(payload) = catch_unwind(AssertUnwindSafe(|| self.claim_all(task))) {
                self.panic.lock().unwrap().get_or_insert(payload);
                self.next.store(usize::MAX / 2, Ordering::Relaxed);
            }
            self.state.fetch_sub(1, Ordering::Release);
        }
    }

    /// Joins the open region newer than `seen`, if any, returning its epoch.
    fn attach(&self, seen: u64) -> Option<u64> {
        let mut s = self.state.load(Ordering::Acquire);
        loop {
            if s & CLOSED != 0 || s >> EPOCH_SHIFT == seen {
                return None;
            }
            match self.state.compare_exchange_weak(s, s + 1, Ordering::Acquire, Ordering::Acquire) {
                Ok(_) => return Some(s >> EPOCH_SHIFT),
                Err(now) => s = now,
            }
        }
    }

    fn fresh(&self, seen: u64) -> bool {
        let s = self.state.load(Ordering::Acquire);
        s & CLOSED == 0 && s >> EPOCH_SHIFT != seen
    }

    fn idle(&self, seen: u64) {
        let start = Instant::now();
        let spin = Duration::from_nanos(self.spin_ns.load(Ordering::Relaxed));
        while start.elapsed() < spin {
            for _ in 0..64 {
                if self.fresh(seen) || self.shutdown.load(Ordering::Relaxed) {
                    return;
                }
                std::hint::spin_loop();
            }
        }
        let guard = self.sleep_lock.lock().unwrap();
        self.sleepers.fetch_add(1, Ordering::SeqCst);
        let _guard = self
            .wake
            .wait_while(guard, |_| !self.fresh(seen) && !self.shutdown.load(Ordering::SeqCst))
            .unwrap();
        self.sleepers.fetch_sub(1, Ordering::SeqCst);
    }

    fn wake_sleepers(&self) {
        if self.sleepers.load(Ordering::SeqCst) > 0 {
            let _guard = self.sleep_lock.lock().unwrap();
            self.wake.notify_all();
        }
    }
}

/// The caller's moving mean of the serial gaps between regions, from which a
/// pool on the short policy sets its spin under [`TRACT_SPIN_POOL_GAP_US`]: twice the
/// limit while the mean stays under it, so back-to-back regions find the
/// workers awake, and none otherwise.
struct Gaps {
    limit: Option<Duration>,
    last_close: Option<Instant>,
    mean_ns: u64,
}

impl Gaps {
    const MAX_GAP_NS: u64 = 1_000_000;

    /// Records a region opening at `now`; returns the spin to use when the
    /// gap policy applies.
    fn on_open(&mut self, now: Instant) -> Option<Duration> {
        let limit = self.limit?;
        let last = self.last_close?;
        let gap = (now.saturating_duration_since(last).as_nanos() as u64).min(Self::MAX_GAP_NS);
        self.mean_ns = self.mean_ns - self.mean_ns / 8 + gap / 8;
        Some(if self.mean_ns < limit.as_nanos() as u64 { 2 * limit } else { Duration::ZERO })
    }
}

/// A fixed-size fork-join pool whose calling thread takes part in each region.
/// See the module documentation for the scheduling contract.
pub struct SpinPool {
    shared: Arc<Shared>,
    /// Serialises regions; holds the caller's record of the gaps between them.
    submit: Mutex<Gaps>,
    threads: usize,
    fixed_spin: bool,
    handles: Vec<JoinHandle<()>>,
}

impl std::fmt::Debug for SpinPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SpinPool({})", self.threads)
    }
}

impl SpinPool {
    /// A pool keeping `threads` cores busy: the caller plus `threads - 1`
    /// spawned workers named `{name}-{i}`. Fails where threads cannot be spawned.
    pub fn new(threads: usize, name: &str) -> std::io::Result<SpinPool> {
        let threads = threads.max(1);
        let shared = Arc::new(Shared {
            state: AtomicU64::new(CLOSED),
            task: Mutex::new(None),
            next: AtomicUsize::new(0),
            n_tasks: AtomicUsize::new(0),
            sleepers: AtomicUsize::new(0),
            sleep_lock: Mutex::new(()),
            wake: Condvar::new(),
            shutdown: AtomicBool::new(false),
            panic: Mutex::new(None),
            spin_ns: AtomicU64::new(0),
        });
        let fixed = TRACT_SPIN_POOL_SPIN_US.get().map(|us| Duration::from_micros(us as u64));
        let spin = fixed.unwrap_or(Duration::from_micros(500));
        shared.spin_ns.store(spin.as_nanos() as u64, Ordering::Relaxed);
        let gaps = Gaps { limit: None, last_close: None, mean_ns: 0 };
        let mut pool = SpinPool {
            shared,
            submit: Mutex::new(gaps),
            threads,
            fixed_spin: fixed.is_some(),
            handles: vec![],
        };
        for i in 1..threads {
            let shared = pool.shared.clone();
            let handle =
                std::thread::Builder::new().name(format!("{name}-{i}")).spawn(move || {
                    shared.worker();
                })?;
            pool.handles.push(handle);
        }
        Ok(pool)
    }

    /// Threads a region runs on, the caller included.
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Whether [`TRACT_SPIN_POOL_SPIN_US`] fixed the spin, leaving
    /// [`SpinPool::narrow_spin`] without effect.
    pub fn spin_is_fixed(&self) -> bool {
        self.fixed_spin
    }

    /// Switches to the short spin policy, for machines where a split matmul
    /// gains little, as when cores share one matrix unit: there a worker that
    /// stays awake joins every region, including matmuls too small to gain
    /// from it, which costs more than the wake-ups a spin saves. Pools of up to
    /// two threads park at once unless regions come back to back (see
    /// [`TRACT_SPIN_POOL_GAP_US`]); wider ones spin 20 µs. Does nothing when
    /// [`TRACT_SPIN_POOL_SPIN_US`] fixed the spin.
    pub fn narrow_spin(&self) {
        if self.fixed_spin {
            return;
        }
        let mut gaps = self.submit.lock().unwrap();
        let gap_us = TRACT_SPIN_POOL_GAP_US.get();
        let spin = if self.threads <= 2 {
            gaps.limit = (gap_us > 0).then(|| Duration::from_micros(gap_us as u64));
            Duration::ZERO
        } else {
            Duration::from_micros(20)
        };
        self.shared.spin_ns.store(spin.as_nanos() as u64, Ordering::Relaxed);
    }

    /// Runs `task(i)` for every `i` in `0..n` and returns once all have run.
    /// Tasks run concurrently in no particular order; the first error returned
    /// is the one reported, and tasks not yet started when it is seen still run.
    /// A panicking task is resumed on the caller once the region has drained.
    pub fn run(&self, n: usize, task: impl Fn(usize) -> TractResult<()> + Sync) -> TractResult<()> {
        let error = Mutex::new(None);
        let task = |i: usize| {
            if let Err(e) = task(i) {
                error.lock().unwrap().get_or_insert(e);
            }
        };
        self.run_infallible(n, &task);
        match error.into_inner().unwrap() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    fn run_infallible<'t>(&self, n: usize, task: &'t (dyn Fn(usize) + Sync + 't)) {
        let busy = IN_REGION.get();
        let guard =
            if n <= 1 || self.threads <= 1 || busy { None } else { self.submit.try_lock().ok() };
        let Some(mut gaps) = guard else {
            (0..n).for_each(task);
            return;
        };
        let shared = &*self.shared;
        if let Some(spin) = gaps.on_open(Instant::now()) {
            shared.spin_ns.store(spin.as_nanos() as u64, Ordering::Relaxed);
        }
        // SAFETY: the reference is published to workers only between the open
        // and the close below, and `run_infallible` does not return (nor unwind)
        // before every worker that attached in that window has detached, after
        // which no worker reads the slot until the next region overwrites it.
        let erased: &'static Task =
            unsafe { std::mem::transmute::<&'t (dyn Fn(usize) + Sync + 't), &'static Task>(task) };
        *shared.task.lock().unwrap() = Some(erased);
        shared.n_tasks.store(n, Ordering::Relaxed);
        shared.next.store(0, Ordering::Relaxed);
        let epoch = (shared.state.load(Ordering::Relaxed) >> EPOCH_SHIFT) + 1;
        shared.state.store(epoch << EPOCH_SHIFT, Ordering::SeqCst);
        shared.wake_sleepers();
        IN_REGION.set(true);
        let mine = catch_unwind(AssertUnwindSafe(|| shared.claim_all(task)));
        IN_REGION.set(false);
        if mine.is_err() {
            shared.next.store(usize::MAX / 2, Ordering::Relaxed);
        }
        shared.state.fetch_or(CLOSED, Ordering::AcqRel);
        while shared.state.load(Ordering::Acquire) & COUNT_MASK != 0 {
            std::hint::spin_loop();
        }
        *shared.task.lock().unwrap() = None;
        gaps.last_close = Some(Instant::now());
        let theirs = shared.panic.lock().unwrap().take();
        // Unwinding with the submission guard live would poison the lock and
        // leave every later region serial.
        drop(gaps);
        if let Some(payload) = mine.err().or(theirs) {
            resume_unwind(payload);
        }
    }

    /// Hands each item of `items` to `f` with its index, running across the pool.
    pub fn for_each_owned<I: Send>(
        &self,
        items: Vec<I>,
        f: impl Fn(usize, I) -> TractResult<()> + Sync,
    ) -> TractResult<()> {
        let slots: Vec<Mutex<Option<I>>> = items.into_iter().map(|i| Mutex::new(Some(i))).collect();
        self.run(slots.len(), |i| {
            let item = slots[i].lock().unwrap().take().expect("each slot runs once");
            f(i, item)
        })
    }
}

impl Drop for SpinPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        {
            let _guard = self.shared.sleep_lock.lock().unwrap();
            self.shared.wake.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn gaps_spin_only_while_regions_come_back_to_back() {
        let limit = Duration::from_micros(5);
        let mut gaps = Gaps { limit: Some(limit), last_close: None, mean_ns: 0 };
        let mut now = Instant::now();
        let mut spin = None;
        for gap_us in [1; 64] {
            gaps.last_close = Some(now);
            now += Duration::from_micros(gap_us);
            spin = gaps.on_open(now);
        }
        assert_eq!(spin, Some(2 * limit));
        for gap_us in [50; 64] {
            gaps.last_close = Some(now);
            now += Duration::from_micros(gap_us);
            spin = gaps.on_open(now);
        }
        assert_eq!(spin, Some(Duration::ZERO));
    }

    #[test]
    fn every_task_runs_once() {
        let pool = SpinPool::new(4, "test").unwrap();
        for n in [0, 1, 2, 3, 4, 7, 64, 1000] {
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            pool.run(n, |i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
                Ok(())
            })
            .unwrap();
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "n={n}");
        }
    }

    #[test]
    fn error_is_reported_and_pool_reusable() {
        let pool = SpinPool::new(3, "test").unwrap();
        let r = pool.run(16, |i| if i == 5 { tract_data::internal::bail!("five") } else { Ok(()) });
        assert!(r.is_err());
        let count = AtomicUsize::new(0);
        pool.run(16, |_| {
            count.fetch_add(1, Ordering::Relaxed);
            Ok(())
        })
        .unwrap();
        assert_eq!(count.load(Ordering::Relaxed), 16);
    }

    #[test]
    fn panics_are_resumed_on_caller_and_leave_the_pool_parallel() {
        let pool = SpinPool::new(2, "test").unwrap();
        let caller = std::thread::current().id();
        for (caller_panics, worker_panics) in [(true, false), (false, true), (true, true)] {
            // The barrier holds both tasks until each thread has one.
            let both = std::sync::Barrier::new(2);
            let r = catch_unwind(AssertUnwindSafe(|| {
                pool.run(2, |_| {
                    both.wait();
                    let on_caller = std::thread::current().id() == caller;
                    assert!(!if on_caller { caller_panics } else { worker_panics }, "boom");
                    Ok(())
                })
            }));
            assert!(r.is_err());
            assert!(!pool.submit.is_poisoned());
            assert!(pool.shared.panic.lock().unwrap().is_none());
            let count = AtomicUsize::new(0);
            pool.run(64, |_| {
                count.fetch_add(1, Ordering::Relaxed);
                Ok(())
            })
            .unwrap();
            assert_eq!(count.load(Ordering::Relaxed), 64);
        }
    }

    #[test]
    fn nested_and_concurrent_regions_run_serially() {
        let pool = Arc::new(SpinPool::new(4, "test").unwrap());
        let count = AtomicUsize::new(0);
        pool.run(8, |_| {
            pool.run(8, |_| {
                count.fetch_add(1, Ordering::Relaxed);
                Ok(())
            })
        })
        .unwrap();
        assert_eq!(count.load(Ordering::Relaxed), 64);
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let pool = pool.clone();
                std::thread::spawn(move || {
                    let c = AtomicUsize::new(0);
                    for _ in 0..200 {
                        pool.run(32, |_| {
                            c.fetch_add(1, Ordering::Relaxed);
                            Ok(())
                        })
                        .unwrap();
                    }
                    c.load(Ordering::Relaxed)
                })
            })
            .collect();
        for h in handles {
            assert_eq!(h.join().unwrap(), 200 * 32);
        }
    }

    #[test]
    fn regions_after_parking_still_run() {
        let pool = SpinPool::new(4, "test").unwrap();
        for _ in 0..3 {
            std::thread::sleep(Duration::from_millis(5));
            let count = AtomicUsize::new(0);
            pool.run(100, |_| {
                count.fetch_add(1, Ordering::Relaxed);
                Ok(())
            })
            .unwrap();
            assert_eq!(count.load(Ordering::Relaxed), 100);
        }
    }
}
