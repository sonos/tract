use crate::rule_ensure;
use tract_core::internal::*;
use tract_core::ops::cnn::{Conv, KernelFormat};
use tract_core::ops::nn::DataFormat;

/// Whether GPU NHWC conv kernels (cuDNN tensor cores, MLX implicit GEMM) can run `conv`, a 2D conv with or without a
/// batch axis, in NHWC: a constant filter, a single group, no quantization and symmetric padding. Backends add their
/// own gates (datum type) and pin the selected convs to NHWC in the layout planner's costs.
pub fn nhwc_capable(model: &TypedModel, node: &TypedNode, conv: &Conv) -> TractResult<bool> {
    let input_fact = model.outlet_fact(node.inputs[0])?;
    if conv.pool_spec.rank() != 2
        || conv.group != 1
        || conv.q_params.is_some()
        || model.outlet_fact(node.inputs[1])?.konst.is_none()
    {
        return Ok(false);
    }
    let data_shape = conv.pool_spec.data_format.shape(input_fact.shape.to_tvec())?;
    Ok(conv
        .pool_spec
        .computed_padding(data_shape.hw_dims())
        .iter()
        .all(|p| p.pad_before == p.pad_after))
}

/// Reorders the constant OIHW filter of an NHWC conv `pin` selects to OHWI, the order GPU NHWC conv kernels read, once,
/// as a constant.
pub fn rewrite_nhwc_kernel_to_ohwi(
    pin: tract_core::optim::cnn_layout::mincut::ConvPin,
    model: &TypedModel,
    node: &TypedNode,
    name: &str,
    conv: &Conv,
) -> TractResult<Option<TypedModelPatch>> {
    rule_ensure!(conv.pool_spec.data_format == DataFormat::NHWC);
    rule_ensure!(pin(model, node)?);
    rule_ensure!(conv.kernel_fmt == KernelFormat::OIHW);
    rule_if_some!(kernel = &model.outlet_fact(node.inputs[1])?.konst);
    let mut patch = TypedModelPatch::default();
    let mut inputs = patch.taps(model, &node.inputs)?;
    inputs[1] =
        patch.add_const(format!("{name}.kernel_ohwi"), (**kernel).clone().move_axis(1, 3)?)?;
    let ohwi = Conv { kernel_fmt: KernelFormat::OHWI, ..conv.clone() };
    let wire = patch.wire_node(name, ohwi, &inputs)?;
    patch.shunt_outside(model, node.id.into(), wire[0])?;
    Ok(Some(patch))
}
