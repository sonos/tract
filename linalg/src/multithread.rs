use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
#[allow(unused_imports)]
use std::sync::{Arc, Mutex};

#[cfg(feature = "multithread-mm")]
use rayon::{ThreadPool, ThreadPoolBuilder};

use tract_data::internal::num_integer::Integer;
use tract_data::internal::vector_size;
use tract_data::internal::{Tensor, TensorView, TensorViewMut, TractResult, ensure};

use crate::BinFn;

#[derive(Debug, Clone, Default)]
pub enum Executor {
    #[default]
    SingleThread,
    #[cfg(feature = "multithread-mm")]
    MultiThread(Arc<ThreadPool>),
    /// Use rayon's GLOBAL thread pool — the one set up by
    /// `wasm_bindgen_rayon::init_thread_pool` on `wasm32-unknown-unknown`,
    /// or rayon's auto-initialised default on native.
    ///
    /// Exists because `Arc<rayon::ThreadPool>` cannot be constructed on
    /// `wasm32-unknown-unknown`: rayon's default `spawn_handler` calls
    /// `std::thread::spawn`, which is unsupported there. The only working
    /// route is rayon's global pool, accessed via `into_par_iter` directly.
    #[cfg(feature = "multithread-mm")]
    RayonGlobal,
}

impl Executor {
    #[cfg(feature = "multithread-mm")]
    pub fn multithread(n: usize) -> Executor {
        Executor::multithread_with_name(n, "tract-default")
    }

    /// A private `n`-thread rayon pool.
    ///
    /// On wasm targets that cannot spawn threads (`wasm32-wasip1`,
    /// `wasm32-unknown-unknown`) this quietly returns [`Executor::RayonGlobal`]
    /// instead: the pool `wasm_bindgen_rayon` set up if there is one, else
    /// rayon's current-thread fallback, so callers need no wasm special case.
    #[cfg(feature = "multithread-mm")]
    pub fn multithread_with_name(n: usize, name: &str) -> Executor {
        let name = name.to_string();
        match ThreadPoolBuilder::new()
            .thread_name(move |n| format!("{name}-{n}"))
            .num_threads(n)
            .build()
        {
            Ok(pool) => Executor::MultiThread(Arc::new(pool)),
            Err(_) if cfg!(target_family = "wasm") => Executor::RayonGlobal,
            Err(e) => panic!("Failed to build a {n}-thread pool: {e}"),
        }
    }
}

static DEFAULT_EXECUTOR: Mutex<Executor> = Mutex::new(Executor::SingleThread);
// Mirrors `DEFAULT_EXECUTOR` being `SingleThread`, so the common case reads no lock.
static DEFAULT_IS_SINGLE_THREAD: AtomicBool = AtomicBool::new(true);

thread_local! {
    static TLS_EXECUTOR_OVERRIDE: RefCell<Option<Executor>> = Default::default();
}

/// Threads in the executor that will run an op. One when tract is single-threaded.
///
/// Read at kernel-pick time, which is before the rayon install at dispatch, so
/// the Apple matrix policy can score a kernel by the pool that will run it.
/// The policy is macOS-only; other targets compile this and do not call it.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub fn current_executor_threads() -> usize {
    match current_tract_executor() {
        Executor::SingleThread => 1,
        #[cfg(feature = "multithread-mm")]
        Executor::MultiThread(pool) => pool.current_num_threads().max(1),
        #[cfg(feature = "multithread-mm")]
        Executor::RayonGlobal => rayon::current_num_threads().max(1),
    }
}

pub fn current_tract_executor() -> Executor {
    if let Some(over_ride) = TLS_EXECUTOR_OVERRIDE.with_borrow(|tls| tls.clone()) {
        over_ride
    } else if DEFAULT_IS_SINGLE_THREAD.load(Ordering::Acquire) {
        Executor::SingleThread
    } else {
        DEFAULT_EXECUTOR.lock().unwrap().clone()
    }
}

pub fn set_default_executor(executor: Executor) {
    let mut default = DEFAULT_EXECUTOR.lock().unwrap();
    DEFAULT_IS_SINGLE_THREAD.store(matches!(executor, Executor::SingleThread), Ordering::Release);
    *default = executor;
}

/// Run `f` with `pool` as this thread's executor, then restore the previous one, also when `f`
/// panics.
pub fn multithread_tract_scope<R, F: FnOnce() -> R>(pool: Executor, f: F) -> R {
    struct Restore(Option<Executor>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TLS_EXECUTOR_OVERRIDE.set(self.0.take());
        }
    }
    let _restore = Restore(TLS_EXECUTOR_OVERRIDE.replace(Some(pool)));
    f()
}

/// Threshold (in panels) below which the rayon MMM dispatcher skips
/// parallelism and runs inline single-threaded. Below this size,
/// per-call dispatch overhead (~5 µs native, ~50 µs wasm-bindgen-rayon
/// worker) exceeds the parallel speedup.
///
/// Default `64`. Tune higher for many-small-MMM workloads (mobile vision,
/// streaming RNN) or lower for transformer-class workloads where every MMM
/// is large. `0` disables the gate entirely (always thread).
#[cfg(feature = "multithread-mm")]
static THREADING_PANEL_THRESHOLD: AtomicUsize = AtomicUsize::new(64);

/// Read the current MMM panel-count threshold for the rayon path.
#[cfg(feature = "multithread-mm")]
pub fn current_threading_panel_threshold() -> usize {
    THREADING_PANEL_THRESHOLD.load(Ordering::Relaxed)
}

/// Set the MMM panel-count threshold for the rayon path. Default is `64`.
/// Pass `0` to thread regardless of size.
#[cfg(feature = "multithread-mm")]
pub fn set_threading_panel_threshold(panels: usize) {
    THREADING_PANEL_THRESHOLD.store(panels, Ordering::Relaxed);
}

/// Multiply-accumulate count at or above which the rayon MMM dispatcher
/// threads a matrix-vector product even when it has fewer panels than
/// [`current_threading_panel_threshold`]: a long-`k` GEMV over few panels
/// carries enough work per panel to amortise the dispatch. A matrix-matrix
/// product needs four times the count. It only ever adds threading on top of
/// the panel gate.
///
/// Default `2^21` on native targets; `usize::MAX` (off) on wasm, where the
/// per-dispatch cost is an order of magnitude higher.
#[cfg(feature = "multithread-mm")]
static THREADING_MAC_THRESHOLD: AtomicUsize =
    AtomicUsize::new(if cfg!(target_family = "wasm") { usize::MAX } else { 1 << 21 });

/// Read the current MMM multiply-accumulate threshold for the rayon path.
#[cfg(feature = "multithread-mm")]
pub fn current_threading_mac_threshold() -> usize {
    THREADING_MAC_THRESHOLD.load(Ordering::Relaxed)
}

/// Set the MMM multiply-accumulate threshold for the rayon path. Pass
/// `usize::MAX` to leave the decision to the panel gate alone.
#[cfg(feature = "multithread-mm")]
pub fn set_threading_mac_threshold(macs: usize) {
    THREADING_MAC_THRESHOLD.store(macs, Ordering::Relaxed);
}

/// Threshold (in tensor elements) below which [`par_chunks_mut`] skips
/// parallelism and runs its body inline single-threaded. Below this much work,
/// per-dispatch overhead exceeds the parallel speedup. Distinct from
/// `THREADING_PANEL_THRESHOLD`: this counts elements of work, not MMM panels.
///
/// Default `32768`. `0` disables the gate entirely (always thread).
static THREADING_ELEMENT_THRESHOLD: AtomicUsize = AtomicUsize::new(32768);

/// Read the current element-count threshold for the row-parallel path.
pub fn current_threading_element_threshold() -> usize {
    THREADING_ELEMENT_THRESHOLD.load(Ordering::Relaxed)
}

/// Set the element-count threshold for the row-parallel path. Default is
/// `32768`. Pass `0` to thread regardless of size.
#[cfg(feature = "multithread-mm")]
pub fn set_threading_element_threshold(elements: usize) {
    THREADING_ELEMENT_THRESHOLD.store(elements, Ordering::Relaxed);
}

/// Cost of one unit of a parallel loop, in the terms of ONNX Runtime's
/// `TensorOpCost` (Eigen's `TensorCostModel`): bytes it reads, bytes it writes
/// and the cycles it computes for.
///
/// Read by the element-parallel splitters when [`crate::knobs::TRACT_LOOP_COST_MODEL`]
/// is on; [`cost_model_block`] turns a loop's unit count and unit cost into a
/// go/no-go and a block size.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LoopCost {
    pub bytes_loaded: f64,
    pub bytes_stored: f64,
    pub compute_cycles: f64,
}

impl LoopCost {
    /// Cycles one unit is charged, Eigen-style: 11/64 of a cycle per byte
    /// moved, plus its compute cycles.
    pub fn cycles(&self) -> f64 {
        const CYCLES_PER_BYTE: f64 = 11.0 / 64.0;
        (self.bytes_loaded + self.bytes_stored) * CYCLES_PER_BYTE + self.compute_cycles
    }
}

/// [`crate::knobs::TRACT_LOOP_COST_MODEL`], resolved once: the splitters read it
/// on every element-parallel op, ahead of the gate it chooses.
pub fn loop_cost_model() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::knobs::TRACT_LOOP_COST_MODEL.get())
}

/// [`crate::knobs::TRACT_LOOP_STARTUP_CYCLES`], resolved once: the fixed price
/// of a parallel launch, Eigen's `kStartupCycles` by default.
fn loop_startup_cycles() -> f64 {
    static CYCLES: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *CYCLES.get_or_init(|| crate::knobs::TRACT_LOOP_STARTUP_CYCLES.get() as f64)
}
/// Eigen's `kPerThreadCycles`: work one more thread must bring to pay for itself.
const LOOP_PER_THREAD_CYCLES: f64 = 100_000.0;
/// Eigen's `kTaskSize`: the smallest block worth scheduling, in cycles.
const LOOP_TASK_CYCLES: f64 = 40_000.0;
/// ONNX Runtime's `max_oversharding_factor`: at most this many blocks per thread.
const LOOP_MAX_OVERSHARDING: usize = 4;

/// Block size, in units, for a loop of `n` units of `cost` each over `dop`
/// threads, or `None` when it should run inline on the caller.
///
/// ONNX Runtime's `ThreadPool::ParallelFor`: the loop stays inline when Eigen's
/// `TensorCostModel::numThreads` grants it a single thread (under about
/// 2.1 launches' worth of work in total, see [`crate::knobs::TRACT_LOOP_STARTUP_CYCLES`]). Otherwise
/// `CalculateParallelForBlock` picks the block: large enough to carry
/// `LOOP_TASK_CYCLES`, small enough for `LOOP_MAX_OVERSHARDING` blocks per thread,
/// then coarsened up to twice that while the blocks still spread as evenly over
/// the threads. A loop whose block covers all of it runs inline too.
///
/// Blocks are rounded up to multiples of `align` (at least one), as callers that
/// split on vector boundaries need; ORT's `block_align` hook.
pub fn cost_model_block(n: usize, cost: LoopCost, dop: usize, align: usize) -> Option<usize> {
    if n < 2 || dop < 2 {
        return None;
    }
    let unit = cost.cycles().max(f64::MIN_POSITIVE);
    let total = n as f64 * unit;
    let threads = ((total - loop_startup_cycles()) / LOOP_PER_THREAD_CYCLES + 0.9).max(1.0);
    if (threads as usize).min(dop) < 2 {
        return None;
    }
    let align = align.max(1);
    let aligned = |b: usize| b.next_multiple_of(align).min(n);
    let efficiency = |blocks: usize| blocks as f64 / (blocks.div_ceil(dop) * dop) as f64;
    let by_task = (LOOP_TASK_CYCLES / unit).min(n as f64) as usize;
    let mut block = aligned(n.div_ceil(LOOP_MAX_OVERSHARDING * dop).max(by_task).max(1));
    let max_block = (2 * block).min(n);
    let mut best = efficiency(n.div_ceil(block));
    let mut prev_count = n.div_ceil(block);
    while best < 1.0 && prev_count > 1 {
        let coarser = aligned(n.div_ceil(prev_count - 1));
        if coarser > max_block {
            break;
        }
        let count = n.div_ceil(coarser);
        prev_count = count;
        let eff = efficiency(count);
        if eff + 0.01 >= best {
            block = coarser;
            best = best.max(eff);
        }
    }
    (block < n).then_some(block)
}

/// Process `out` in parallel over its outer (row) axis, dispatching across the
/// executor installed by [`multithread_tract_scope`]. Falls back to a single
/// inline `f(0, out)` when the executor is single-threaded (including a
/// one-thread pool), when there are fewer than two rows, or when `total_elems`
/// is below [`current_threading_element_threshold`].
///
/// `out` is viewed as `out.len() / row_len` contiguous rows of `row_len`
/// elements (`row_len` must divide `out.len()`). Work is split only on row
/// boundaries, never inside a row, so any per-row reduction the closure runs
/// keeps its accumulation order and the output is bit-identical to the inline
/// path regardless of thread count.
///
/// The closure receives `(first_row, chunk)`: `chunk` is a contiguous block of
/// whole rows and `first_row` is the index of its first row within `out`, used
/// to index sibling buffers captured from the caller (e.g. an out-of-place
/// reduce whose input row is `reduced_dim` wide while `out` rows are width 1).
/// For such callers `total_elems` is the size of the data actually read, which
/// can exceed `out.len()`.
///
/// The signature is identical with or without the `multithread-mm` feature so
/// callers compile unchanged; without the feature the body is just `f(0, out)`.
///
/// A launch needs two full [`current_threading_element_threshold`]s of work. A
/// tensor that only just cleared one used to be cut into `4 * threads` pieces,
/// and that launch was slower than doing the work on the caller. Once launched,
/// the split gives every thread a chunk, since the launch is already paid and an
/// idle core is the larger loss on slow cores, and grows with the work up to
/// `4 * threads` for load balance.
///
/// Under [`crate::knobs::TRACT_LOOP_COST_MODEL`] the split is
/// [`par_chunks_mut_with_cost`]'s, at one compute cycle per element.
pub fn par_chunks_mut<T: Send>(
    out: &mut [T],
    row_len: usize,
    total_elems: usize,
    f: impl Fn(usize, &mut [T]) -> TractResult<()> + Sync + Send,
) -> TractResult<()> {
    par_chunks_mut_with_cost(out, row_len, total_elems, 1.0, f)
}

/// [`par_chunks_mut`] for a loop that spends `cycles_per_elem` compute cycles on
/// each of its `total_elems` input elements.
///
/// The cost is only read under [`crate::knobs::TRACT_LOOP_COST_MODEL`]: a row
/// is then charged its share of `total_elems` read and its `row_len` elements
/// written, at `size_of::<T>()` bytes each, plus its share of the compute, and
/// [`cost_model_block`] decides how many rows go to a block, or that the loop
/// runs inline. Without the knob the element-count threshold decides, whatever
/// the cost.
pub fn par_chunks_mut_with_cost<T: Send>(
    out: &mut [T],
    row_len: usize,
    total_elems: usize,
    cycles_per_elem: f64,
    f: impl Fn(usize, &mut [T]) -> TractResult<()> + Sync + Send,
) -> TractResult<()> {
    #[cfg(feature = "multithread-mm")]
    {
        use rayon::prelude::*;
        debug_assert!(row_len >= 1 && out.len() % row_len == 0);
        let n_rows = out.len() / row_len;
        if n_rows < 2 {
            return f(0, out);
        }
        let chunk_rows = if loop_cost_model() {
            let threads = current_executor_threads();
            let per_row = (total_elems / n_rows) as f64;
            let item = std::mem::size_of::<T>() as f64;
            let cost = LoopCost {
                bytes_loaded: per_row * item,
                bytes_stored: row_len as f64 * item,
                compute_cycles: per_row * cycles_per_elem,
            };
            match cost_model_block(n_rows, cost, threads, 1) {
                Some(rows) => rows,
                None => return f(0, out),
            }
        } else {
            // Checked before the executor lock. Hundreds of nodes sit under the threshold.
            let threshold = current_threading_element_threshold();
            if threshold > 0 && total_elems / threshold < 2 {
                return f(0, out);
            }
            let threads = current_executor_threads().max(1);
            let n_chunks = total_elems.checked_div(threshold).map_or_else(
                || n_rows.min(threads),
                |work| work.max(threads).min(4 * threads).min(n_rows),
            );
            if n_chunks < 2 {
                return f(0, out);
            }
            n_rows.div_ceil(n_chunks)
        };
        let run = |out: &mut [T]| -> TractResult<()> {
            out.par_chunks_mut(chunk_rows * row_len)
                .enumerate()
                .try_for_each(|(i, chunk)| f(i * chunk_rows, chunk))
        };
        match current_tract_executor() {
            Executor::MultiThread(pool) if pool.current_num_threads() > 1 => {
                pool.install(|| run(out))
            }
            Executor::RayonGlobal => run(out),
            // SingleThread, or a one-thread MultiThread pool, runs inline serially.
            _ => f(0, out),
        }
    }
    #[cfg(not(feature = "multithread-mm"))]
    {
        let _ = (row_len, total_elems, cycles_per_elem);
        f(0, out)
    }
}

/// How `b` maps onto the blocks [`par_bin`] splits `a` into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BShare {
    /// `b` is one `period`-element row that every block of `a` consumes in
    /// lockstep, as the unicast kernels do. Requires `b.len() == period`.
    Lockstep,
    /// `b` holds one scalar per block of `a`, as the by-scalar kernels do:
    /// block `i` reads `b[i]`. Requires `b.len() == a.len() / period`.
    PerBlock,
}

/// Apply the linalg binary kernel `eval_fn` to `a` in place, splitting the work
/// across the executor installed by [`multithread_tract_scope`].
///
/// `a` is `a.len() / period` blocks of `period` elements; `share` says how `b`
/// lines up with those blocks. Serially it is a single kernel call over all of `a`, which matches the
/// [`BinFn`] contract under both shares. A parallel split hands each call one
/// piece of one block, cut on `vector_size()`-element boundaries, which keeps
/// `a`'s and `b`'s offsets congruent modulo the kernel alignment —
/// `unicast_with_alignment` hard-asserts that congruence.
/// `OptBinUnicast::check_b_alignement` is what guarantees `period` itself is such
/// a multiple whenever there is more than one block.
///
/// An empty `a` is a no-op: the kernels cannot take one, as `as_slice_mut` would
/// build a slice from the null data pointer.
///
/// Both tensors must have natural C-order strides, which the callers' stride
/// guards establish, and plain storage, which holds because no linalg binary
/// kernel is registered for a datum type that lacks it. The byte offsets computed
/// here are only correct under both.
///
/// These kernels are pure elementwise, so no chunk boundary can change a result:
/// the output is bit-identical to the serial path at any thread count.
pub fn par_bin(
    eval_fn: &BinFn,
    a: &mut Tensor,
    b: &Tensor,
    period: usize,
    share: BShare,
) -> TractResult<()> {
    if a.len() == 0 {
        return Ok(());
    }
    ensure!(
        a.len().is_multiple_of(period),
        "par_bin: period {period} does not divide a.len() {}",
        a.len()
    );
    let n_blocks = a.len() / period;
    match share {
        BShare::Lockstep => ensure!(
            b.len() == period,
            "par_bin: Lockstep wants b.len() {} == period {period}",
            b.len()
        ),
        BShare::PerBlock => ensure!(
            b.len() == n_blocks,
            "par_bin: PerBlock wants b.len() {} == {n_blocks} blocks",
            b.len()
        ),
    }

    #[cfg(feature = "multithread-mm")]
    {
        use rayon::prelude::*;
        let dt = a.datum_type();
        let a_item = dt.size_of();
        let b_item = b.datum_type().size_of();
        // `a_part` is the piece of block `block` starting `offset` elements into it. Both
        // tensors are naturally strided, so b's matching flat element index is `offset`
        // (Lockstep) or `block` (PerBlock).
        let call = |block: usize, offset: usize, a_part: &mut [u8]| -> TractResult<()> {
            static STRIDES: [isize; 1] = [1];
            let len = a_part.len() / a_item;
            let a_shape = [len];
            let (b_offset, b_shape) = match share {
                BShare::Lockstep => (offset * b_item, [len]),
                BShare::PerBlock => (block * b_item, [1]),
            };
            let mut a_view = TensorViewMut::from_pod_bytes(dt, a_part, &a_shape, &STRIDES)?;
            let b_view = TensorView::from_bytes(b, b_offset, &b_shape, &STRIDES)?;
            eval_fn(&mut a_view, &b_view)
        };
        // Threshold first: reading the executor takes a global lock, and a graph
        // has hundreds of these nodes sitting below the threshold.
        let threshold = current_threading_element_threshold();
        let cost = LoopCost {
            bytes_loaded: (a_item + if share == BShare::Lockstep { b_item } else { 0 }) as f64,
            bytes_stored: a_item as f64,
            compute_cycles: 1.0,
        };
        let cost_model = loop_cost_model();
        // Two full thresholds, or the launch is larger than the work. The old
        // `4 * threads` split did that to every tensor that merely cleared one.
        let launch = if cost_model {
            a.len() as f64 * cost.cycles() >= 2.0 * loop_startup_cycles()
        } else {
            threshold == 0 || a.len() / threshold >= 2
        };
        if launch {
            let executor = current_tract_executor();
            let nth = match &executor {
                Executor::MultiThread(pool) => pool.current_num_threads(),
                Executor::RayonGlobal => rayon::current_num_threads(),
                Executor::SingleThread => 1,
            };
            let chunk = if !cost_model {
                // Every thread gets a block once launched; more with the work, up to `4 * nth`.
                let by_work =
                    a.len().checked_div(threshold).map_or(nth, |w| w.max(nth).min(4 * nth));
                let per_block = by_work.div_ceil(n_blocks).max(1);
                Some(period.div_ceil(per_block).next_multiple_of(vector_size()).min(period))
            } else {
                cost_model_block(a.len(), cost, nth, vector_size()).map(|b| b.min(period))
            };
            if let Some(chunk) = chunk.filter(|_| nth > 1) {
                let per_block = period.div_ceil(chunk);
                if n_blocks * per_block > 1 {
                    a.try_as_plain_ram_mut()?;
                    let a_bytes = a.as_bytes_mut().expect("binary kernels are float-only");
                    let run = |a_bytes: &mut [u8]| {
                        a_bytes.par_chunks_mut(period * a_item).enumerate().try_for_each(
                            |(block, block_bytes)| {
                                block_bytes
                                    .par_chunks_mut(chunk * a_item)
                                    .enumerate()
                                    .try_for_each(|(i, part)| call(block, i * chunk, part))
                            },
                        )
                    };
                    return match executor {
                        Executor::MultiThread(pool) => pool.install(|| run(a_bytes)),
                        _ => run(a_bytes),
                    };
                }
            }
        }
    }

    eval_fn(&mut a.view_mut(), &b.view())
}

/// One kernel application inside a [`par_bin_chain`] walk, with `b`, `period`
/// and `share` carrying the same contract as the [`par_bin`] arguments.
pub struct BinChainStep<'a> {
    pub eval_fn: &'a BinFn,
    pub b: &'a Tensor,
    pub period: usize,
    pub share: BShare,
}

/// Cost of one element of `a` through a [`par_bin_chain`] of `steps`: `a` is
/// read and written once, each step reads its `b` and computes for a cycle.
fn chain_cost(steps: &[BinChainStep], a_item: usize) -> LoopCost {
    LoopCost {
        bytes_loaded: (a_item
            + steps
                .iter()
                .filter(|s| s.share == BShare::Lockstep)
                .map(|s| s.b.datum_type().size_of())
                .sum::<usize>()) as f64,
        bytes_stored: a_item as f64,
        compute_cycles: steps.len() as f64,
    }
}

fn chain_workers(len: usize, cost: LoopCost) -> usize {
    #[cfg(feature = "multithread-mm")]
    {
        // Threshold first: reading the executor takes a global lock.
        let small = if loop_cost_model() {
            (len as f64) * cost.cycles() < 2.0 * loop_startup_cycles()
        } else {
            len < current_threading_element_threshold()
        };
        if small {
            return 1;
        }
        match current_tract_executor() {
            Executor::MultiThread(pool) => pool.current_num_threads(),
            Executor::RayonGlobal => rayon::current_num_threads(),
            Executor::SingleThread => 1,
        }
    }
    #[cfg(not(feature = "multithread-mm"))]
    {
        let _ = (len, cost);
        1
    }
}

/// Apply every step of `steps` to `a` in place, chunk by chunk, so each chunk
/// of `a` is still cache-hot when the next step's kernel runs over it instead
/// of streaming the whole tensor once per step. A chunk may not cross a
/// PerBlock step's block boundary, so its length must divide that step's
/// period; a Lockstep step whose period is a `vector_size()` multiple may span
/// several periods per chunk, its kernel then being called once per period
/// piece without copying `b`. Any `vector_size()` multiple dividing the gcd
/// of those spans works. The walk
/// picks the largest such chunk under `CHAIN_CHUNK` elements that still
/// splits `a` into `4 * threads` pieces — giving the same operand mapping
/// `par_bin` would produce and a bit-identical result.
///
/// Falls back to sequential `par_bin` calls when no usable chunk exists, and
/// launches like `par_bin` does, so a chain is never less parallel than the
/// steps it replaces.
pub fn par_bin_chain(steps: &[BinChainStep], a: &mut Tensor) -> TractResult<()> {
    /// Largest chunk that keeps `a` plus one operand slice inside L1/L2.
    const CHAIN_CHUNK: usize = 16384;
    if steps.is_empty() || a.len() == 0 {
        return Ok(());
    }
    let a_len = a.len();
    let a_item = a.datum_type().size_of();
    for s in steps {
        ensure!(
            a_len.is_multiple_of(s.period),
            "par_bin_chain: period {} does not divide a.len() {}",
            s.period,
            a_len
        );
        match s.share {
            BShare::Lockstep => ensure!(
                s.b.len() == s.period,
                "par_bin_chain: Lockstep wants b.len() {} == period {}",
                s.b.len(),
                s.period
            ),
            BShare::PerBlock => ensure!(
                s.b.len() == a_len / s.period,
                "par_bin_chain: PerBlock wants b.len() {} == {} blocks",
                s.b.len(),
                a_len / s.period
            ),
        }
    }
    let cost = chain_cost(steps, a_item);
    let workers = chain_workers(a_len, cost);
    let max_chunk = if workers > 1 { CHAIN_CHUNK.min(a_len / (4 * workers)) } else { CHAIN_CHUNK }
        .max(4 * vector_size());
    // A short Lockstep period (a per-channel operand over channel-last data)
    // would cap the chunk at one period; let the chunk span `k` whole periods
    // instead, the step kernel then running once per period inside it.
    let span = |s: &BinChainStep| -> usize {
        if s.share != BShare::Lockstep
            || s.period * 2 > max_chunk
            || !s.period.is_multiple_of(vector_size())
        {
            return s.period;
        }
        let blocks = a_len / s.period;
        let k = (1..=blocks.min(max_chunk / s.period))
            .rev()
            .find(|k| blocks.is_multiple_of(*k))
            .unwrap_or(1);
        k * s.period
    };
    let unit = steps.iter().fold(a_len, |u, s| u.gcd(&span(s)));
    if unit % vector_size() != 0 {
        for s in steps {
            par_bin(s.eval_fn, a, s.b, s.period, s.share)?;
        }
        return Ok(());
    }
    let q = unit / vector_size();
    // Largest `chunk = vector_size() * t` with `t | q` and `chunk <=
    // max_chunk`.
    let mut t = 1;
    let mut d = 1;
    while d * d <= q {
        if q % d == 0 {
            for cand in [d, q / d] {
                if cand <= max_chunk / vector_size() {
                    t = t.max(cand);
                }
            }
        }
        d += 1;
    }
    let chunk = t * vector_size();
    if chunk < 4 * vector_size() {
        for s in steps {
            par_bin(s.eval_fn, a, s.b, s.period, s.share)?;
        }
        return Ok(());
    }
    let dt = a.datum_type();
    a.try_as_plain_ram_mut()?;
    let a_bytes = a.as_bytes_mut().expect("binary kernels are float-only");
    let chunk_bytes = chunk * a_item;
    static STRIDES: [isize; 1] = [1];
    let a_shape = [chunk];
    // `chunk` divides every step's span, so a PerBlock step sees one block per
    // chunk, and a Lockstep step crosses its period boundaries only at
    // `vector_size()` multiples, where it restarts `b`.
    let call = |ix: usize, a_chunk: &mut [u8]| -> TractResult<()> {
        let g = ix * chunk;
        for s in steps {
            let b_item = s.b.datum_type().size_of();
            if s.share == BShare::PerBlock {
                let mut a_view = TensorViewMut::from_pod_bytes(dt, a_chunk, &a_shape, &STRIDES)?;
                let b_view = TensorView::from_bytes(s.b, (g / s.period) * b_item, &[1], &STRIDES)?;
                (s.eval_fn)(&mut a_view, &b_view)?;
                continue;
            }
            let mut pos = 0;
            while pos < chunk {
                let offset = (g + pos) % s.period;
                let rest = chunk - pos;
                let len = if offset == 0 && rest >= s.period {
                    rest - rest % s.period
                } else {
                    (s.period - offset).min(rest)
                };
                let part_shape = [len];
                let b_shape = [len.min(s.period)];
                let a_part = &mut a_chunk[pos * a_item..(pos + len) * a_item];
                let mut a_view = TensorViewMut::from_pod_bytes(dt, a_part, &part_shape, &STRIDES)?;
                let b_view = TensorView::from_bytes(s.b, offset * b_item, &b_shape, &STRIDES)?;
                (s.eval_fn)(&mut a_view, &b_view)?;
                pos += len;
            }
        }
        Ok(())
    };

    #[cfg(feature = "multithread-mm")]
    {
        use rayon::prelude::*;
        let n_chunks = a_len / chunk;
        if workers > 1 && n_chunks > 1 {
            let executor = current_tract_executor();
            let nth = match &executor {
                Executor::MultiThread(pool) => pool.current_num_threads(),
                Executor::RayonGlobal => rayon::current_num_threads(),
                Executor::SingleThread => 1,
            };
            let per_worker = if loop_cost_model() {
                let per_chunk = LoopCost {
                    bytes_loaded: cost.bytes_loaded * chunk as f64,
                    bytes_stored: cost.bytes_stored * chunk as f64,
                    compute_cycles: cost.compute_cycles * chunk as f64,
                };
                cost_model_block(n_chunks, per_chunk, nth, 1)
            } else {
                Some(n_chunks.div_ceil(nth))
            };
            if let Some(per_worker) = per_worker.filter(|_| nth > 1) {
                let run = |a_bytes: &mut [u8]| {
                    a_bytes.par_chunks_mut(per_worker * chunk_bytes).enumerate().try_for_each(
                        |(w, worker)| {
                            worker
                                .chunks_mut(chunk_bytes)
                                .enumerate()
                                .try_for_each(|(i, c)| call(w * per_worker + i, c))
                        },
                    )
                };
                return match executor {
                    Executor::MultiThread(pool) => pool.install(|| run(a_bytes)),
                    _ => run(a_bytes),
                };
            }
        }
    }
    a_bytes.chunks_mut(chunk_bytes).enumerate().try_for_each(|(ix, c)| call(ix, c))
}

// wasi has no thread spawning at all; other wasm targets run the shared rayon
// global pool instead of a private ThreadPool.
#[cfg(all(test, feature = "multithread-mm", not(target_os = "wasi")))]
mod chain_tests {
    use super::{BShare, BinChainStep, Executor, multithread_tract_scope, par_bin, par_bin_chain};
    use crate::BinFn;
    use tract_data::internal::{Tensor, TensorView, TensorViewMut, TractResult};

    fn add() -> impl Fn(&mut TensorViewMut, &TensorView) -> TractResult<()> + Send + Sync {
        |a: &mut TensorViewMut, b: &TensorView| {
            let av = a.as_slice_mut::<f32>()?;
            let bv = b.as_slice::<f32>()?;
            av.iter_mut().zip(bv.iter().cycle()).for_each(|(x, y)| *x += *y);
            Ok(())
        }
    }

    fn mul() -> impl Fn(&mut TensorViewMut, &TensorView) -> TractResult<()> + Send + Sync {
        |a: &mut TensorViewMut, b: &TensorView| {
            let av = a.as_slice_mut::<f32>()?;
            let bv = b.as_slice::<f32>()?;
            av.iter_mut().zip(bv.iter().cycle()).for_each(|(x, y)| *x *= *y);
            Ok(())
        }
    }

    fn add_per_block() -> impl Fn(&mut TensorViewMut, &TensorView) -> TractResult<()> + Send + Sync
    {
        |a: &mut TensorViewMut, b: &TensorView| {
            let av = a.as_slice_mut::<f32>()?;
            let bv = b.as_slice::<f32>()?;
            let block = av.len() / bv.len();
            av.chunks_mut(block).zip(bv).for_each(|(c, y)| c.iter_mut().for_each(|x| *x += *y));
            Ok(())
        }
    }

    /// Mixed Lockstep and PerBlock steps must produce the same bytes through
    /// `par_bin_chain` as through sequential `par_bin` calls, inline or on a
    /// pool, including a gcd of periods that is not vector-aligned.
    #[test]
    fn chain_matches_sequential_par_bin() {
        let add = add();
        let mul = mul();
        let add_per_block = add_per_block();
        let len = 12288usize;
        for periods in [
            [768usize, 256, 256],
            [768, 24, 768],
            [96, 96, 12288],
            [192, 192, 12288],
            [192, 384, 128],
        ] {
            let b0 = Tensor::from_shape(
                &[1, 1, periods[0]],
                &(0..periods[0]).map(|i| i as f32).collect::<Vec<_>>(),
            )
            .unwrap();
            let b1 = Tensor::from_shape(
                &[periods[1]],
                &(0..periods[1]).map(|i| 1.0 + i as f32 / 64.0).collect::<Vec<_>>(),
            )
            .unwrap();
            let b2 = Tensor::from_shape(
                &[len / periods[2]],
                &(0..len / periods[2]).map(|i| 0.5 + i as f32).collect::<Vec<_>>(),
            )
            .unwrap();
            let steps = vec![
                BinChainStep {
                    eval_fn: &add as &BinFn,
                    b: &b0,
                    period: periods[0],
                    share: BShare::Lockstep,
                },
                BinChainStep {
                    eval_fn: &mul as &BinFn,
                    b: &b1,
                    period: periods[1],
                    share: BShare::Lockstep,
                },
                BinChainStep {
                    eval_fn: &add_per_block as &BinFn,
                    b: &b2,
                    period: periods[2],
                    share: BShare::PerBlock,
                },
            ];
            let input = Tensor::from_shape(&[len], &(0..len).map(|i| i as f32).collect::<Vec<_>>())
                .unwrap();
            let mut reference = input.clone();
            for s in &steps {
                par_bin(s.eval_fn, &mut reference, s.b, s.period, s.share).unwrap();
            }
            for nth in [0usize, 4] {
                let mut a = input.clone();
                if nth == 0 {
                    par_bin_chain(&steps, &mut a).unwrap();
                } else {
                    #[cfg(target_family = "wasm")]
                    let pool = Executor::RayonGlobal;
                    #[cfg(not(target_family = "wasm"))]
                    let pool = Executor::multithread(nth);
                    multithread_tract_scope(pool, || par_bin_chain(&steps, &mut a).unwrap());
                }
                let got = a.try_as_plain_ram().unwrap().as_slice::<f32>().unwrap();
                let want = reference.try_as_plain_ram().unwrap().as_slice::<f32>().unwrap();
                assert_eq!(got, want, "len={len} periods={periods:?} nth={nth}");
            }
        }
    }
}

// wasi has no thread spawning at all; other wasm targets run the shared rayon
// global pool instead of a private ThreadPool.
#[cfg(all(test, feature = "multithread-mm", not(target_os = "wasi")))]
mod chunk_tests {
    use super::{
        Executor, current_executor_threads, current_threading_element_threshold,
        multithread_tract_scope, par_chunks_mut,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn pool() -> Executor {
        #[cfg(target_family = "wasm")]
        return Executor::RayonGlobal;
        #[cfg(not(target_family = "wasm"))]
        Executor::multithread(4)
    }

    #[test]
    #[cfg(not(target_family = "wasm"))]
    fn scope_restores_the_executor_after_a_panic() {
        let before = current_executor_threads();
        let caught = std::panic::catch_unwind(|| {
            multithread_tract_scope(pool(), || {
                assert_ne!(current_executor_threads(), before);
                panic!("unwind through the scope");
            })
        });
        assert!(caught.is_err());
        assert_eq!(current_executor_threads(), before);
    }

    /// A tensor that only just clears the element threshold stays one call on
    /// the caller. Cutting it into `4 * threads` pieces was slower than the work.
    #[test]
    fn one_threshold_stays_inline() {
        let threshold = current_threading_element_threshold();
        let mut data = vec![0u8; threshold + 1024];
        let len = data.len();
        let calls = AtomicUsize::new(0);
        multithread_tract_scope(pool(), || {
            par_chunks_mut(&mut data, 1, len, |_first, chunk| {
                calls.fetch_add(1, Ordering::Relaxed);
                chunk.fill(1);
                Ok(())
            })
            .unwrap();
        });
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(data.iter().all(|b| *b == 1));
    }

    /// Two thresholds of work on four threads still gives every thread a chunk.
    /// Splitting by work alone left half the cores idle once the launch was paid.
    #[test]
    fn two_thresholds_fill_every_thread() {
        let threshold = current_threading_element_threshold();
        let mut data = vec![0u8; threshold * 2];
        let len = data.len();
        let calls = AtomicUsize::new(0);
        let seen = AtomicUsize::new(0);
        let executor = pool();
        let threads = match &executor {
            Executor::MultiThread(pool) => pool.current_num_threads(),
            _ => rayon::current_num_threads(),
        };
        multithread_tract_scope(executor, || {
            par_chunks_mut(&mut data, 1, len, |_first, chunk| {
                calls.fetch_add(1, Ordering::Relaxed);
                seen.fetch_add(chunk.len(), Ordering::Relaxed);
                chunk.fill(1);
                Ok(())
            })
            .unwrap();
        });
        assert_eq!(calls.load(Ordering::Relaxed), threads.max(2));
        assert_eq!(seen.load(Ordering::Relaxed), len);
        assert!(data.iter().all(|b| *b == 1));
    }

    /// Eight thresholds of work gives eight chunks, and every element is
    /// visited once. The split is bounded by the work present, not threads.
    #[test]
    fn several_thresholds_split_once_per_thread() {
        let threshold = current_threading_element_threshold();
        let mut data = vec![0u8; threshold * 8];
        let len = data.len();
        let calls = AtomicUsize::new(0);
        let seen = AtomicUsize::new(0);
        multithread_tract_scope(pool(), || {
            par_chunks_mut(&mut data, 1, len, |_first, chunk| {
                calls.fetch_add(1, Ordering::Relaxed);
                seen.fetch_add(chunk.len(), Ordering::Relaxed);
                assert!(chunk.len() >= threshold);
                chunk.fill(1);
                Ok(())
            })
            .unwrap();
        });
        assert_eq!(calls.load(Ordering::Relaxed), 8);
        assert_eq!(seen.load(Ordering::Relaxed), len);
        assert!(data.iter().all(|b| *b == 1));
    }
}

#[cfg(test)]
mod cost_model_tests {
    use super::{LoopCost, cost_model_block};

    fn cycles(c: f64) -> LoopCost {
        LoopCost { compute_cycles: c, ..LoopCost::default() }
    }

    /// Under about 2.1 launches' worth of cycles, Eigen grants one thread.
    #[test]
    fn small_loop_stays_inline() {
        assert_eq!(cost_model_block(200_000, cycles(1.0), 4, 1), None);
        assert!(cost_model_block(220_000, cycles(1.0), 4, 1).is_some());
        assert_eq!(cost_model_block(1 << 20, cycles(1.0), 1, 1), None);
    }

    /// A costlier unit launches on fewer units.
    #[test]
    fn cost_moves_the_gate() {
        assert_eq!(cost_model_block(30_000, cycles(1.0), 4, 1), None);
        assert!(cost_model_block(30_000, cycles(10.0), 4, 1).is_some());
    }

    /// Blocks carry at least a task's worth of cycles, at most `4 * dop` of
    /// them cover the loop, and the split never leaves a thread short a block.
    #[test]
    fn block_bounds() {
        let n = 1 << 20;
        let block = cost_model_block(n, cycles(1.0), 4, 1).unwrap();
        assert!(block >= 40_000);
        assert!(n.div_ceil(block) <= 16);
        assert_eq!(n.div_ceil(block) % 4, 0);
        let block = cost_model_block(n, cycles(1000.0), 4, 1).unwrap();
        assert_eq!(n.div_ceil(block), 16);
    }

    #[test]
    fn block_is_aligned() {
        let block = cost_model_block(1_000_003, cycles(1.0), 3, 16).unwrap();
        assert_eq!(block % 16, 0);
    }
}
