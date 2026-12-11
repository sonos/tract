use tract_core::internal::*;
use tract_core::ops::array::{Pad, PadMode};
use tract_core::ops::cnn::PaddingSpec;
use tract_core::ops::cnn::conv::Conv;
use tract_gpu::rule_ensure;

/// A zero `Pad` that only touches the spatial axes of a stride-2 convolution
/// becomes that convolution's own padding, so the padded copy is not a
/// dispatch.
pub fn fold_zero_pad_into_stride2_conv(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    node_name: &str,
    conv: &Conv,
) -> TractResult<Option<TypedModelPatch>> {
    let strides = conv.pool_spec.strides();
    rule_ensure!(strides.as_ref() == [2, 2]);
    rule_ensure!(conv.pool_spec.rank() == 2);
    let pad_node = model.node(node.inputs[0].node);
    let Some(pad) = pad_node.op_as::<Pad>() else { return Ok(None) };
    rule_ensure!(model.single_succ(pad_node.id)?.is_some_and(|succ| succ.id == node.id));
    let zero = match &pad.mode {
        PadMode::Constant(value) if value.len() == 1 => {
            value.cast_to_scalar::<f32>().ok().is_some_and(|v| v == 0.0)
        }
        _ => false,
    };
    rule_ensure!(zero);
    let rank = model.outlet_fact(pad_node.inputs[0])?.rank();
    rule_ensure!(pad.pads.len() == rank);
    let h = conv.pool_spec.data_format.h_axis();
    rule_ensure!(h + 1 < rank);
    rule_ensure!(
        pad.pads.iter().enumerate().all(|(axis, &p)| axis == h || axis == h + 1 || p == (0, 0))
    );
    let (before, after) = (pad.pads[h].0, pad.pads[h + 1].0);
    let (after_h, after_w) = (pad.pads[h].1, pad.pads[h + 1].1);
    let padding = match &conv.pool_spec.padding {
        PaddingSpec::Valid => PaddingSpec::Explicit(tvec![before, after], tvec![after_h, after_w]),
        PaddingSpec::Explicit(b, a) if b.len() == 2 && a.len() == 2 => PaddingSpec::Explicit(
            tvec![b[0] + before, b[1] + after],
            tvec![a[0] + after_h, a[1] + after_w],
        ),
        _ => return Ok(None),
    };
    let mut op = conv.clone();
    op.pool_spec.padding = padding;
    let mut patch = TypedModelPatch::default();
    let mut inputs = tvec![];
    inputs.push(patch.tap_model(model, pad_node.inputs[0])?);
    for inlet in node.inputs.iter().skip(1) {
        inputs.push(patch.tap_model(model, *inlet)?);
    }
    let out = patch.wire_node(node_name, op, &inputs)?[0];
    patch.shunt_outside(model, node.id.into(), out)?;
    Ok(Some(patch))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::{fill, gpu_vs_cpu, transformed};
    use tract_core::ops::cnn::{KernelFormat, PaddingSpec, PoolSpec};
    use tract_core::ops::nn::DataFormat;

    #[test]
    fn zero_pad_folds_into_stride2_conv() -> TractResult<()> {
        let mut model = TypedModel::default();
        let x = model.add_source("x", f32::fact([1, 8, 7, 9]))?;
        let y = model.wire_node(
            "pad",
            Pad {
                pads: vec![(0, 0), (0, 0), (1, 0), (0, 2)],
                mode: PadMode::Constant(rctensor0(0f32)),
            },
            &[x],
        )?[0];
        let k = model.add_const("k", Tensor::from_shape(&[4, 8, 3, 3], &fill(1, 4 * 8 * 9))?)?;
        let b = model.add_const("b", rctensor0(0f32))?;
        let conv = Conv {
            pool_spec: PoolSpec {
                data_format: DataFormat::NCHW,
                kernel_shape: tvec![3, 3],
                padding: PaddingSpec::Valid,
                dilations: None,
                strides: Some(tvec![2, 2]),
                input_channels: 8,
                output_channels: 4,
            },
            kernel_fmt: KernelFormat::OIHW,
            group: 1,
            compute_dt: None,
            out_dt: f32::datum_type(),
            quantized: false,
        };
        let y = model.wire_node("conv", conv, &[y, k, b])?[0];
        model.select_output_outlets(&[y])?;
        let fused = transformed(model.clone())?;
        ensure!(fused.nodes().iter().all(|n| !n.op_is::<Pad>()));
        gpu_vs_cpu(model, Tensor::from_shape(&[1, 8, 7, 9], &fill(2, 8 * 7 * 9))?)
    }
}
