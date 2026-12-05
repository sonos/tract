#![cfg(all(test, any(target_os = "macos", target_os = "ios")))]

use infra::device_runtime::{DeviceTestBackend, DeviceTestRuntime};
use pastey::paste;
use tract_core::floats::FloatPrecisionTranslator;
use tract_core::internal::*;
use tract_core::transform::ModelTransform;

#[path = "../suite.rs"]
mod suite;

/// The Metal runtime on the f32 suites translated to bf16: inputs and outputs stay f32, every
/// float in between is bf16.
#[derive(Debug)]
struct MetalBf16Backend;

impl DeviceTestBackend for MetalBf16Backend {
    fn transform(&self, model: &mut TypedModel) -> TractResult<()> {
        FloatPrecisionTranslator::new(DatumType::F32, DatumType::BF16)
            .keeping_io(true)
            .transform(model)?;
        tract_metal::MetalTransform::default().transform_up_to_phase(model, usize::MAX)
    }

    fn with_arena(
        &self,
        plan: TypedSimplePlan,
        memory_hint: &SymbolValues,
    ) -> TractResult<TypedSimplePlan> {
        let turn_handler =
            tract_gpu::turn_handler::DeviceTurnHandler::from_plan(&plan, memory_hint)?;
        Ok(plan.with_turn_handler(turn_handler))
    }

    fn check(&self) -> TractResult<()> {
        ensure!(tract_metal::metal_supports_bf16(), "This Metal device does not compile bfloat");
        Ok(())
    }
}

macro_rules! metal_bf16_test_suite {
    ($id: ident, $use_arena: ident) => {
        paste! {
            mod [<$id>] {
                use super::*;

                fn runtime() -> &'static DeviceTestRuntime<MetalBf16Backend> {
                    lazy_static::lazy_static! {
                        static ref RT: DeviceTestRuntime<MetalBf16Backend> = DeviceTestRuntime {
                            name: stringify!([<$id>]),
                            backend: MetalBf16Backend,
                            optimize: true,
                            transpose_inputs: false,
                            use_arena: $use_arena,
                        };
                    };
                    &RT
                }

                include!(concat!(env!("OUT_DIR"), "/tests/tests.rs"));
            }
        }
    };
}

metal_bf16_test_suite!(optimized_metal_bf16, false);
metal_bf16_test_suite!(optimized_metal_bf16_with_arena, true);
