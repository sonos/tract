mod context;
pub mod kernels;
mod launch_tape;
pub mod ops;
mod rewrite_rules;
mod tensor;
mod transform;
pub mod utils;

pub use context::with_cuda_stream;
use tract_core::internal::*;
use tract_core::transform::ModelTransform;
use tract_gpu::device::DeviceContext;
pub use transform::CudaTransform;

use crate::launch_tape::{TRACT_CUDA_LAUNCH_TAPE, TapedRunnable};
use crate::utils::ensure_cuda_runtime_dependencies;
const GGML_Q_ROW_PADDING: usize = 512;

#[derive(Debug)]
struct CudaRuntime;

impl Runtime for CudaRuntime {
    fn name(&self) -> StaticName {
        "cuda".into()
    }

    fn prepare_with_options(
        &self,
        mut model: TypedModel,
        options: &RunOptions,
    ) -> TractResult<Box<dyn Runnable>> {
        ensure_cuda_runtime_dependencies("cuda runtime supported dependencies not found.")?;
        context::cuda_context();
        CudaTransform.transform(&mut model)?;
        model.optimize()?;

        let options = RunOptions { skip_order_opt_ram: true, ..options.clone() };

        let mut runnable = TypedSimplePlan::build(model, &options)?;
        if let Some(turn_handler) = tract_gpu::turn_handler::DeviceTurnHandler::for_plan(
            &runnable,
            options.memory_sizing_hints.as_ref(),
        )? {
            runnable = runnable.with_turn_handler(turn_handler);
        }

        // Constants are uploaded to the device here on the preparing thread's stream via async
        // copies. Event tracking is disabled, so nothing else orders those uploads before the
        // per-thread streams that later read the constants; drain them now to establish that order.
        context::cuda_context().synchronize()?;

        let plan = Arc::new(runnable);
        plan.register_metrics();
        if TRACT_CUDA_LAUNCH_TAPE.get() && TapedRunnable::fits(&plan)? {
            return Ok(Box::new(TapedRunnable::new(plan)));
        }
        Ok(Box::new(plan))
    }

    fn check(&self) -> TractResult<()> {
        ensure_cuda_runtime_dependencies("cuda runtime supported dependencies not found.")
    }
}

register_runtime!(CudaRuntime = CudaRuntime);
