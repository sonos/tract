use tract_core::internal::*;
use tract_core::ops::array::Pad;
use tract_core::ops::array::PadMode;
use tract_core::ops::array::Slice;
use tract_core::ops::cnn::Conv;
use tract_core::ops::cnn::KernelFormat;
use tract_gpu::rule_ensure;

/// Channels the MLX implicit GEMM already accepts. `small` is the dedicated
/// specialization (4 input channels, 16 output channels); anything larger has
/// to be a multiple of 16 or the general kernel runs.
fn implicit_gemm_channels(n: usize, small: usize) -> usize {
    if n <= small || n.is_multiple_of(16) { n } else { n.div_ceil(16) * 16 }
}

/// Zero-extend `src` along `axis` to `new_len`. The new items are exact zeros,
/// so a convolution that only reads the original channels is unchanged.
fn pad_const_axis(src: &Tensor, axis: usize, new_len: usize) -> TractResult<Tensor> {
    let old = src.shape()[axis];
    if old == new_len {
        return Ok(src.clone());
    }
    let mut shape = src.shape().to_vec();
    shape[axis] = new_len;
    let mut dst = Tensor::zero_dt(src.datum_type(), &shape)?;
    dst.assign_slice(0..old, src, 0..old, axis)?;
    Ok(dst)
}

/// A bias that broadcasts, or one per output channel. Anything else is left
/// for a later rule: padding it on the wrong axis would change the convolution.
enum BiasAlign {
    Broadcast,
    PerChannel,
}

fn bias_align(shape: &[TDim], outputs: usize) -> Option<BiasAlign> {
    if shape.is_empty() || shape.iter().all(|d| d.to_usize().ok() == Some(1)) {
        Some(BiasAlign::Broadcast)
    } else if !shape.is_empty()
        && shape[..shape.len() - 1].iter().all(|d| d.to_usize().ok() == Some(1))
        && shape[shape.len() - 1].to_usize().ok() == Some(outputs)
    {
        Some(BiasAlign::PerChannel)
    } else {
        None
    }
}

/// Pad an NHWC grouped-1 conv onto the MLX implicit-GEMM channel alignment.
///
/// The general kernel is the one that runs when an input count above 4, or an
/// output count above 16, is not a multiple of 16. Padding the activation on
/// the channel axis and the `OHWI` kernel with exact zeros makes that kernel
/// legal; extra outputs are sliced back off. A constant kernel (and a constant
/// per-channel bias) is padded here. A wired axis op on a constant would stay
/// in the graph: the metal transform does not declutter afterwards.
///
/// A conv of at least 4096 pixels whose padded channels sum to 256 or more is
/// left as it is. That is the Winograd cutoff: a 3×3 there would leave implicit
/// GEMM for a path this rule does not measure.
pub fn align_implicit_gemm_channels(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    name: &str,
    conv: &Conv,
) -> TractResult<Option<TypedModelPatch>> {
    rule_ensure!(conv.group == 1 && !conv.quantized);
    rule_ensure!(conv.kernel_fmt == KernelFormat::OHWI);
    rule_ensure!(conv.pool_spec.rank() == 2);
    rule_ensure!(conv.pool_spec.data_format.c_is_last());
    rule_ensure!(node.inputs.len() == 2 || node.inputs.len() == 3);

    let input_fact = model.outlet_fact(node.inputs[0])?;
    let dt = input_fact.datum_type;
    rule_ensure!(crate::transform::is_metal_float(dt));
    let kernel_fact = model.outlet_fact(node.inputs[1])?;
    rule_ensure!(kernel_fact.datum_type == dt);
    rule_if_some!(kernel = &kernel_fact.konst);
    rule_ensure!(kernel.rank() == 4);
    rule_if_some!(in_shape = input_fact.shape.as_concrete());

    let (c, o) = (conv.pool_spec.input_channels, conv.pool_spec.output_channels);
    let data_shape = conv.pool_spec.data_format.shape(in_shape)?;
    rule_ensure!(*data_shape.c() == c);
    let c_pad = implicit_gemm_channels(c, 4);
    let o_pad = implicit_gemm_channels(o, 16);
    rule_ensure!(c_pad != c || o_pad != o);
    rule_ensure!(
        kernel.shape() == [o, conv.pool_spec.kernel_shape[0], conv.pool_spec.kernel_shape[1], c]
    );

    let n = data_shape.n().copied().unwrap_or(1);
    let hw = data_shape.hw_dims();
    let pixels = n * hw[0] * hw[1];
    rule_ensure!(pixels < 4096 || c_pad + o_pad < 256);

    let bias_fact =
        (node.inputs.len() == 3).then(|| model.outlet_fact(node.inputs[2])).transpose()?;
    let bias_kind = if o_pad > o
        && let Some(fact) = bias_fact
    {
        let Some(kind) = bias_align(&fact.shape, o) else { return Ok(None) };
        Some(kind)
    } else {
        None
    };

    let kernel = pad_const_axis(kernel, 3, c_pad)?;
    let kernel = pad_const_axis(&kernel, 0, o_pad)?;

    let mut patch = TypedModelPatch::default();
    // Replaced constants are not tapped: an unused inlet would keep the old tensor live.
    let mut wire = tvec!(patch.tap_model(model, node.inputs[0])?);
    if c_pad > c {
        let mut pads = vec![(0, 0); in_shape.len()];
        pads[data_shape.c_axis()] = (0, c_pad - c);
        let mode = PadMode::Constant(Tensor::zero_scalar_dt(dt)?.into_arc_tensor());
        wire[0] = patch.wire_node(format!("{name}.pad_c"), Pad { pads, mode }, &wire)?[0];
    }
    wire.push(patch.add_const(format!("{name}.kernel_aligned"), kernel)?);
    if let Some(fact) = bias_fact {
        let bias_wire = match bias_kind {
            Some(BiasAlign::PerChannel) => {
                if let Some(bias) = &fact.konst {
                    let padded = pad_const_axis(bias, bias.rank() - 1, o_pad)?;
                    patch.add_const(format!("{name}.bias_aligned"), padded)?
                } else {
                    let tapped = patch.tap_model(model, node.inputs[2])?;
                    let mut pads = vec![(0, 0); fact.rank()];
                    pads[fact.rank() - 1] = (0, o_pad - o);
                    let mode = PadMode::Constant(
                        Tensor::zero_scalar_dt(fact.datum_type)?.into_arc_tensor(),
                    );
                    patch.wire_node(format!("{name}.pad_bias"), Pad { pads, mode }, &[tapped])?[0]
                }
            }
            _ => patch.tap_model(model, node.inputs[2])?,
        };
        wire.push(bias_wire);
    }

    let mut op = conv.clone();
    op.pool_spec.input_channels = c_pad;
    op.pool_spec.output_channels = o_pad;
    wire = patch.wire_node(name, op, &wire)?;
    if o_pad > o {
        wire = patch.wire_node(
            format!("{name}.slice_o"),
            Slice::new(data_shape.c_axis(), 0, o),
            &wire,
        )?;
    }
    patch.shunt_outside(model, node.id.into(), wire[0])?;
    Ok(Some(patch))
}
