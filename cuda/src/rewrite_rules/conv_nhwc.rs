use tract_core::internal::*;
use tract_core::ops::cnn::Conv;
use tract_gpu::rewrite_rules::conv_nhwc::nhwc_capable;

/// Whether a 2D f16 conv must run NHWC. cuDNN's tensor-core convolutions work in NHWC; handed NCHW, they transpose the
/// data and reorder the filter on every call. The transform pins the selected convs to NHWC in the layout planner's
/// costs, and reorders their filter to OHWI after `rewrite_kernel_conv_in_oihw`, which would turn it back.
pub fn nhwc_conv(model: &TypedModel, node: &TypedNode) -> TractResult<bool> {
    let Some(conv) = node.op_as::<Conv>() else { return Ok(false) };
    Ok(model.outlet_fact(node.inputs[0])?.datum_type == f16::datum_type()
        && nhwc_capable(model, node, conv)?)
}

/// Reorders the filter of the NHWC convs [`nhwc_conv`] selects to OHWI.
pub fn nhwc_kernel_to_ohwi(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    name: &str,
    conv: &Conv,
) -> TractResult<Option<TypedModelPatch>> {
    tract_gpu::rewrite_rules::conv_nhwc::rewrite_nhwc_kernel_to_ohwi(
        nhwc_conv, model, node, name, conv,
    )
}
