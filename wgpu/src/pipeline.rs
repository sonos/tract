//! Compute pipelines, compiled on worker threads where the target has them.

use std::sync::{Arc, OnceLock};

#[cfg(not(target_arch = "wasm32"))]
tract_core::declare_knob!(
    scopable TRACT_DISABLE_WGPU_PARALLEL_COMPILE,
    bool,
    false,
    "Compile each shader on the thread that records its dispatch. By default shaders compile on \
     up to one thread per core, and a frame waits for its own before it is recorded."
);

/// A compute pipeline that may still be compiling.
pub struct Pipeline {
    compiled: OnceLock<wgpu::ComputePipeline>,
    compile: Box<dyn Fn() -> wgpu::ComputePipeline + Send + Sync>,
}

impl Pipeline {
    /// Starts compiling. On wasm, which has no threads to compile on, the pipeline is created
    /// before this returns.
    pub fn new(compile: impl Fn() -> wgpu::ComputePipeline + Send + Sync + 'static) -> Arc<Self> {
        let pipeline = Arc::new(Self { compiled: OnceLock::new(), compile: Box::new(compile) });
        #[cfg(target_arch = "wasm32")]
        pipeline.get();
        #[cfg(not(target_arch = "wasm32"))]
        if TRACT_DISABLE_WGPU_PARALLEL_COMPILE.get() {
            pipeline.get();
        } else {
            workers::compile(pipeline.clone());
        }
        pipeline
    }

    /// The compiled pipeline. Waits for the worker compiling it, or compiles it here if none has
    /// started.
    pub fn get(&self) -> &wgpu::ComputePipeline {
        self.compiled.get_or_init(|| (self.compile)())
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod workers {
    use std::collections::VecDeque;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::{Arc, Mutex, PoisonError};

    use super::Pipeline;

    struct Workers {
        waiting: VecDeque<Arc<Pipeline>>,
        running: usize,
    }

    static WORKERS: Mutex<Workers> = Mutex::new(Workers { waiting: VecDeque::new(), running: 0 });

    /// Hands `pipeline` to a worker. Workers exit once nothing is waiting.
    pub fn compile(pipeline: Arc<Pipeline>) {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        let mut workers = WORKERS.lock().unwrap_or_else(PoisonError::into_inner);
        workers.waiting.push_back(pipeline);
        if workers.running < cores
            && std::thread::Builder::new().name("tract-wgpu-compile".into()).spawn(work).is_ok()
        {
            workers.running += 1;
        }
    }

    fn work() {
        loop {
            let pipeline = {
                let mut workers = WORKERS.lock().unwrap_or_else(PoisonError::into_inner);
                match workers.waiting.pop_front() {
                    Some(pipeline) => pipeline,
                    None => {
                        workers.running -= 1;
                        return;
                    }
                }
            };
            // A panic here is raised again by the `get` of whoever needs the pipeline.
            let _ = catch_unwind(AssertUnwindSafe(|| {
                pipeline.get();
            }));
        }
    }
}
