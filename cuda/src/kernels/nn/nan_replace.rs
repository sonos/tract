use cudarc::driver::LaunchConfig;
use tract_core::internal::*;
use tract_core::ops::element_wise::ElementWiseOp;
use tract_core::ops::logic::Iff;
use tract_core::ops::math::IsNan;
use tract_gpu::tensor::DeviceTensor;

use crate::context::cuda_context;
use crate::kernels::launch_args::TractLaunchArgs;
use crate::kernels::{LibraryName, get_cuda_view};

pub fn is_supported_dt(dt: DatumType) -> bool {
    matches!(dt, DatumType::F32 | DatumType::F16 | DatumType::BF16)
}

pub fn kernel_name(dt: DatumType) -> TractResult<String> {
    ensure!(is_supported_dt(dt), "Unsupported dt {dt:?} for cuda nan_replace");
    Ok(format!("nan_replace_{}", DeviceTensor::tname(dt)?))
}

pub fn cuda_nan_replace_dispatch(
    value: f32,
    input: &DeviceTensor,
    output: &DeviceTensor,
) -> TractResult<()> {
    ensure!(output.shape() == input.shape() && output.datum_type() == input.datum_type());
    crate::with_cuda_stream(|stream| {
        let func =
            cuda_context().load_pipeline(LibraryName::NN, kernel_name(input.datum_type())?)?;
        let i_view = get_cuda_view(input);
        let o_view = get_cuda_view(output);
        let mut launch_args = TractLaunchArgs::new(stream, &func);
        launch_args.push_view(&i_view);
        launch_args.push_view(&o_view);
        launch_args.push_i32(input.len());
        launch_args.push::<f32>(value);
        launch_args.launch(LaunchConfig::for_num_elems(input.len() as _))
    })
}

/// The value `Iff(IsNan(x), value, x)` puts in place of each NaN of `x`, when `node` is that
/// pattern with a scalar float constant `value` and a float `x` the kernel takes.
pub fn nan_replace_fill(source: &TypedModel, node: &TypedNode) -> TractResult<Option<f32>> {
    rule_if!(node.op_is::<Iff>());
    let cond = source.node(node.inputs[0].node);
    rule_if!(
        cond.op_as::<ElementWiseOp>().is_some_and(|ew| ew.0.is::<IsNan>())
            && cond.inputs[0] == node.inputs[2]
    );
    rule_if!(is_supported_dt(source.outlet_fact(node.inputs[2])?.datum_type));
    rule_if_some!(fill = source.outlet_fact(node.inputs[1])?.konst.as_ref());
    rule_if!(fill.len() == 1 && fill.datum_type().is_float());
    Ok(Some(fill.cast_to_scalar::<f32>()?))
}
