mod command_buffer;
mod completion;
mod context;
mod coverage;
mod encoder;
mod func_constants;
pub mod kernels;
pub mod ops;
mod profile;
mod rewrite_rules;
mod tensor;
mod tests;
mod transform;
mod tuning;
mod utils;

use tract_core::internal::*;
use tract_core::transform::ModelTransform;

use crate::func_constants::{ConstantValues, Value};
use crate::kernels::LibraryName;
pub use crate::kernels::matmul::MetalGemmImplKind;

pub use crate::completion::MetalCompletion;
pub use crate::context::{
    MetalContext, MetalStream, metal_supports_bf16, try_metal_context, with_metal_stream,
};
pub use crate::coverage::{UncoveredOp, ensure_metal_coverage, mid_graph_readbacks, uncovered_ops};
pub use crate::profile::MetalProfile;
pub use crate::transform::MetalTransform;

#[derive(Debug)]
struct MetalRuntime;

impl Runtime for MetalRuntime {
    fn name(&self) -> StaticName {
        "metal".into()
    }

    fn prepare_with_options(
        &self,
        mut model: TypedModel,
        options: &RunOptions,
    ) -> TractResult<Box<dyn Runnable>> {
        MetalTransform::default().transform(&mut model)?;
        model = model.into_optimized()?;
        if coverage::TRACT_METAL_DISALLOW_MID_GRAPH_READBACKS.get() {
            ensure_metal_coverage(&model)?;
        }

        let options = RunOptions { skip_order_opt_ram: true, ..options.clone() };
        let mut runnable = TypedSimplePlan::build(model, &options)?;
        if let Some(turn_handler) = tract_gpu::turn_handler::DeviceTurnHandler::for_plan(
            &runnable,
            options.memory_sizing_hints.as_ref(),
        )? {
            runnable = runnable.with_turn_handler(turn_handler);
        }

        runnable.register_metrics();
        Ok(Box::new(Arc::new(runnable)))
    }

    fn check(&self) -> TractResult<()> {
        try_metal_context().map(|_| ())
    }
}

register_runtime!(MetalRuntime = MetalRuntime);
