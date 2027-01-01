mod command_buffer;
mod completion;
mod context;
mod coverage;
mod encoder;
mod func_constants;
pub mod kernels;
mod launch_tape;
pub mod ops;
mod profile;
mod recording;
pub use recording::RecordedLaunches;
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

        let keep_outputs = transform::TRACT_METAL_KEEP_OUTPUTS_ON_DEVICE.get();
        if keep_outputs {
            let uncovered = uncovered_ops(&model)?;
            ensure!(
                uncovered.is_empty(),
                "Asynchronous Metal execution requires GPU operators; host nodes: {}",
                uncovered
                    .iter()
                    .map(|op| format!("{} ({})", op.node, op.op))
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            ensure_metal_coverage(&model)?;
            for outlet in model.output_outlets()? {
                ensure!(
                    tract_gpu::fact::DeviceTypedFactExt::as_device_fact(
                        model.outlet_fact(*outlet)?
                    )
                    .is_some(),
                    "Asynchronous Metal execution requires device outputs"
                );
            }
        }
        let options = RunOptions { skip_order_opt_ram: true, ..options.clone() };
        let mut runnable = TypedSimplePlan::build(model, &options)?;
        let handler = if keep_outputs {
            tract_gpu::turn_handler::schema_hints(&runnable, options.memory_sizing_hints.as_ref())
                .map(|hints| {
                    let mem_schema = tract_gpu::memory::DeviceMemSchema::build_with(
                        runnable.model(),
                        runnable.order_without_consts(),
                        &hints,
                        tract_gpu::memory::SchemaOptions {
                            exclude_outputs: true,
                            ..Default::default()
                        },
                    )?;
                    Ok::<_, anyhow::Error>(tract_gpu::turn_handler::DeviceTurnHandler {
                        mem_schema,
                        retain_arena: tract_gpu::turn_handler::TRACT_GPU_RETAIN_ARENA.get(),
                    })
                })
                .transpose()?
        } else {
            tract_gpu::turn_handler::DeviceTurnHandler::for_plan(
                &runnable,
                options.memory_sizing_hints.as_ref(),
            )?
        };
        if let Some(handler) = handler {
            runnable = runnable.with_turn_handler(handler);
        }

        runnable.register_metrics();
        let plan = Arc::new(runnable);
        if keep_outputs
            && launch_tape::TRACT_METAL_LAUNCH_TAPE.get()
            && launch_tape::TapedRunnable::fits(&plan)?
        {
            return Ok(Box::new(launch_tape::TapedRunnable::new(plan)));
        }
        Ok(Box::new(plan))
    }

    fn check(&self) -> TractResult<()> {
        try_metal_context().map(|_| ())
    }
}

register_runtime!(MetalRuntime = MetalRuntime);

/// Whether a device tensor uses Metal buffer storage, without reading or synchronizing its bytes.
pub fn is_metal_tensor(tensor: &tract_gpu::tensor::DeviceTensor) -> bool {
    tensor.device_buffer().downcast_ref::<context::MetalBuffer>().is_some()
}

pub use crate::kernels::ingest::{
    Normalization, TensorLayout, tensor_from_rgba8_normalized, tensor_from_texture,
};

pub use crate::kernels::export::tensor_to_texture;

pub use launch_tape::LaunchTapeStats;

/// Whether a runnable is the calling-thread Metal tape wrapper, without accepting pooled wrappers.
pub fn is_taped_runnable(runnable: &dyn Runnable) -> bool {
    runnable.is::<launch_tape::TapedRunnable>()
}

/// Recording and successful replay counts for the calling thread's Metal stream.
pub fn launch_tape_stats() -> TractResult<LaunchTapeStats> {
    with_metal_stream(|s| Ok(s.tape_stats.get()))
}
