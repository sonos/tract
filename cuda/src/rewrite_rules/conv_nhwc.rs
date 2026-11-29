use tract_core::internal::*;
use tract_core::ops::cnn::Conv;
use tract_gpu::rewrite_rules::conv_nhwc::nhwc_capable;

/// Whether to run a 2D f16 NCHW conv as NHWC. cuDNN's tensor-core convolutions work in NHWC; handed NCHW, they transpose
/// the data and reorder the filter on every call. The transform moves the selected convs with
/// `cnn_layout::flip_convs` after `rewrite_kernel_conv_in_oihw`, which would turn their OHWI filter back, and reorders
/// their filter to OHWI.
pub fn nhwc_conv(model: &TypedModel, node: &TypedNode) -> TractResult<bool> {
    let Some(conv) = node.op_as::<Conv>() else { return Ok(false) };
    Ok(model.outlet_fact(node.inputs[0])?.datum_type == f16::datum_type()
        && nhwc_capable(model, node, conv)?)
}
