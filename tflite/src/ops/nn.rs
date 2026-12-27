use tract_core::internal::*;
use tract_core::ops as core;
use tract_core::ops::binary::TypedBinOp;
use tract_core::ops::cast::wire_cast;
use tract_core::ops::cast::Cast;
use tract_core::ops::change_axes::wire_with_rank_broadcast;
use tract_core::ops::einsum::prefix_matmul::PrefixMatMul;
use tract_core::ops::einsum::EinSum;
use tract_core::ops::math::add;
use tract_core::ops::nn::Softmax;
use tract_core::ops::nn::SoftmaxKind;
use tract_core::ops::nn::{CoordTransformer, Interpolator, Nearest, Reduce, Reducer, Resize};
use tract_core::prelude::tract_itertools::Itertools;

use crate::registry::{DeserOp, Registry};
use crate::ser::BuiltinOp;
use crate::ser::SubgraphBuilder;
use crate::tflite::ArgMaxOptions;
use crate::tflite::ArgMaxOptionsArgs;
use crate::tflite::ArgMinOptions;
use crate::tflite::ArgMinOptionsArgs;
use crate::tflite::BatchMatMulOptions;
use crate::tflite::BatchMatMulOptionsArgs;
use crate::tflite::BuiltinOptions;
use crate::tflite::ExpandDimsOptions;
use crate::tflite::ExpandDimsOptionsArgs;
use crate::tflite::LogSoftmaxOptions;
use crate::tflite::LogSoftmaxOptionsArgs;
use crate::tflite::ReducerOptions;
use crate::tflite::ReducerOptionsArgs;
use crate::tflite::ResizeBilinearOptions;
use crate::tflite::ResizeBilinearOptionsArgs;
use crate::tflite::ResizeNearestNeighborOptions;
use crate::tflite::ResizeNearestNeighborOptionsArgs;
use crate::tflite::SoftmaxOptions;
use crate::tflite::SoftmaxOptionsArgs;
use crate::tflite::TensorType;
use crate::tflite::{BuiltinOperator, FullyConnectedOptionsWeightsFormat};

pub fn register_all(reg: &mut Registry) {
    reg.reg_to_tflite(ser_matmul);
    reg.reg_to_tract(BuiltinOperator::BATCH_MATMUL, de_batch_matmul);

    reg.reg_to_tract(BuiltinOperator::FULLY_CONNECTED, de_fully_connected);
    reg.reg_to_tract(BuiltinOperator::MEAN, de_reduce_mean);
    reg.reg_to_tflite(ser_softmax);
    reg.reg_to_tract(BuiltinOperator::SOFTMAX, de_softmax);
    reg.reg_to_tract(BuiltinOperator::LOG_SOFTMAX, de_log_softmax);

    reg.reg_to_tflite(ser_resize);
    reg.reg_to_tract(BuiltinOperator::RESIZE_BILINEAR, de_resize_bilinear);
    reg.reg_to_tract(BuiltinOperator::RESIZE_NEAREST_NEIGHBOR, de_resize_nearest);

    reg.reg_to_tract(BuiltinOperator::RELU, de_relu);
    reg.reg_to_tract(BuiltinOperator::RELU6, de_relu6);
    reg.reg_to_tract(BuiltinOperator::PRELU, de_prelu);

    reg.reg_to_tract(BuiltinOperator::DEQUANTIZE, de_dequantize);

    reg.reg_to_tflite(ser_reduce);
    reg.reg_to_tract(BuiltinOperator::REDUCE_MAX, |op| de_reduce(op, Reducer::Max));
    reg.reg_to_tract(BuiltinOperator::REDUCE_MIN, |op| de_reduce(op, Reducer::Min));
    reg.reg_to_tract(BuiltinOperator::SUM, |op| de_reduce(op, Reducer::Sum));
    reg.reg_to_tract(BuiltinOperator::REDUCE_PROD, |op| de_reduce(op, Reducer::Prod));
    reg.reg_to_tract(BuiltinOperator::ARG_MAX, de_arg_max);
    reg.reg_to_tract(BuiltinOperator::ARG_MIN, de_arg_min);
}

fn de_batch_matmul(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    let (a, b) = args_2!(op.facts()?);
    let options = builtin!(op, builtin_options_as_batch_mat_mul_options);
    ensure!(a.datum_type.is_float());
    ensure!(!options.asymmetric_quantize_inputs());
    ensure!(a.rank() == b.rank());
    ensure!(a.rank() >= 2, "BATCH_MATMUL expects inputs of rank 2 or more");
    let rank = a.rank();
    let mut axes = tvec!(
        Axis::new('M', 2, 1).input(0, rank - 2 + options.adj_x() as usize).output(0, rank - 2),
        Axis::new('N', 2, 1).input(1, rank - 1 - options.adj_y() as usize).output(0, rank - 1),
        Axis::new('K', 2, 1)
            .input(0, rank - 1 - options.adj_x() as usize)
            .input(1, rank - 2 + options.adj_y() as usize)
    );
    for (ix, repr) in ('a'..).take(rank - 2).enumerate() {
        axes.push(Axis::new(repr, 2, 1).input(0, ix).input(1, ix).output(0, ix));
    }
    let axes: AxesMapping = AxesMapping::new(2, 1, axes)?;
    let einsum = EinSum::with_default_compute(axes, a.datum_type);
    op.ctx.target.wire_node(op.prefix, einsum, op.inputs)
}

fn de_fully_connected(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    op.ensure_inputs(2)?;
    let facts = op.facts()?;
    let (input, weights) = (&facts[0], &facts[1]);
    let options = builtin!(op, builtin_options_as_fully_connected_options);
    ensure!(options.weights_format() == FullyConnectedOptionsWeightsFormat::DEFAULT);
    ensure!(!options.asymmetric_quantize_inputs());
    ensure!(input.rank() == 2);
    ensure!(weights.rank() == 2);
    let output_channels = weights.shape[0].to_usize()?;
    let mut inputs = super::linearops_inputs(op, output_channels)?;
    let bias = op.ctx.target.outlet_fact(inputs[2])?.clone();
    ensure!(bias.rank() == 1);
    let wires = if input.datum_type.is_float() {
        let axes = "BI,OI->BO".parse()?;
        let einsum = EinSum::with_default_compute(axes, input.datum_type);
        let mut wires = op.ctx.target.wire_node(op.prefix, einsum, &inputs[0..2])?;
        if op.inputs.len() == 3 {
            let bias = op.ctx.target.wire_node(
                format!("{}.bias_rank", op.prefix),
                AxisOp::Add(0),
                &inputs[2..3],
            )?;
            wires = op.ctx.target.wire_node(
                format!("{}.bias", op.prefix),
                add(),
                &[wires[0], bias[0]],
            )?;
        }
        wires
    } else {
        if bias.datum_type.is_quantized() {
            inputs[2] = op.ctx.target.wire_node(
                op.ctx.target.unique_name(format!("{}.bias", op.prefix)),
                core::cast::cast(bias.datum_type.unquantized()),
                &[inputs[2]],
            )?[0];
        }
        let qp = super::linearops_quantization_suport(op, input, &mut inputs)?;
        let axes = "BI,OI,O,,,,,,->BO".parse()?;
        let einsum = match qp {
            Some(out_dt) => EinSum::newq(axes, i32::datum_type(), out_dt),
            None => EinSum::new(axes, i32::datum_type()),
        };
        op.ctx.target.wire_node(op.prefix, einsum, &inputs)?
    };
    super::wire_fused_activation(op, &wires, &options.fused_activation_function())
}

fn de_reduce(op: &mut DeserOp, reducer: Reducer) -> TractResult<TVec<OutletId>> {
    let (input, axes) = args_2!(op.facts()?);
    let options = builtin!(op, builtin_options_as_reducer_options);
    let axes: TVec<usize> = axes
        .konst
        .as_ref()
        .context("Dynamic reduction axes are not supported")?
        .try_as_plain_ram()?
        .as_slice::<i32>()?
        .iter()
        .map(|d| resolve_axis(*d as i64, input.rank()))
        .collect::<TractResult<TVec<usize>>>()?
        .into_iter()
        .sorted()
        .collect();
    let p = &op.prefix;
    let mut wire = op.ctx.target.wire_node(
        format!("{p}.reduce"),
        core::nn::Reduce::new(axes.clone(), reducer),
        &[op.inputs[0]],
    )?;
    if !options.keep_dims() {
        for axis in axes.iter().rev() {
            wire =
                op.ctx.target.wire_node(format!("{p}.rm_axis_{axis}"), AxisOp::Rm(*axis), &wire)?;
        }
    }
    Ok(wire)
}

fn de_arg_max(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    let output_type = builtin!(op, builtin_options_as_arg_max_options).output_type();
    de_arg_reduce(op, Reducer::ArgMax(false), output_type.try_into()?)
}

fn de_arg_min(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    let output_type = builtin!(op, builtin_options_as_arg_min_options).output_type();
    de_arg_reduce(op, Reducer::ArgMin(false), output_type.try_into()?)
}

fn de_arg_reduce(
    op: &mut DeserOp,
    reducer: Reducer,
    output_dt: DatumType,
) -> TractResult<TVec<OutletId>> {
    let (input, axis) = args_2!(op.facts()?);
    let axis = axis.konst.as_ref().context("ArgMax/ArgMin axis must be a constant")?;
    let axis = axis.cast_to_scalar::<i64>()?;
    let axis = resolve_axis(axis, input.rank())?;
    let p = &op.prefix;
    let mut wire = op.ctx.target.wire_node(
        format!("{p}.reduce"),
        core::nn::Reduce::new(tvec![axis], reducer),
        &[op.inputs[0]],
    )?;
    wire = op.ctx.target.wire_node(format!("{p}.rm_axis"), AxisOp::Rm(axis), &wire)?;
    if output_dt != i64::datum_type() {
        wire = op.ctx.target.wire_node(format!("{p}.cast"), Cast { to: output_dt }, &wire)?;
    }
    Ok(wire)
}

fn de_reduce_mean(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    let (input, axes) = args_2!(op.facts()?);
    let axes: TVec<usize> = axes
        .konst
        .as_ref()
        .context("Dynamic reduction axes are not supported")?
        .try_as_plain_ram()?
        .as_slice::<i32>()?
        .iter()
        .map(|d| resolve_axis(*d as i64, input.rank()))
        .collect::<TractResult<TVec<usize>>>()?
        .into_iter()
        .sorted()
        .collect();
    if input.datum_type.is_float() {
        return de_reduce(op, Reducer::Mean);
    }
    let norm: TDim = axes.iter().map(|d| &input.shape[*d]).product();
    let wire = de_reduce(op, Reducer::Sum)?;
    let p = &op.prefix;
    let norm = op.ctx.target.add_const(format!("{p}.card"), tensor0(norm))?;
    let norm = op.ctx.target.wire_node(
        format!("{p}.as_float"),
        Cast { to: f32::datum_type() },
        &[norm],
    )?;
    let norm = op.ctx.target.wire_node(format!("{p}.recip"), core::math::recip(), &norm)?;
    wire_with_rank_broadcast(op.prefix, op.ctx.target, core::quant::scale(), &[norm[0], wire[0]])
}

fn de_softmax(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    let input = args_1!(op.facts()?);
    let options = builtin!(op, builtin_options_as_softmax_options);
    ensure!(options.beta() == 1.0);
    ensure!(input.rank() > 0, "SOFTMAX expects a non-scalar input");
    let quant_output_dt = Some(op.output_fact(0)?.datum_type).filter(|dt| !dt.is_float());
    let softmax = Softmax { axes: tvec!(input.rank() - 1), quant_output_dt, ..Softmax::default() };
    op.ctx.target.wire_node(op.prefix, softmax, op.inputs)
}

fn de_log_softmax(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    let input = args_1!(op.facts()?);
    ensure!(input.datum_type.is_float());
    ensure!(input.rank() > 0, "LOG_SOFTMAX expects a non-scalar input");
    let softmax = Softmax {
        axes: tvec!(input.rank() - 1),
        kind: SoftmaxKind::LogSoftmax,
        ..Softmax::default()
    };
    op.ctx.target.wire_node(op.prefix, softmax, op.inputs)
}

/// The size input names the two spatial axes only, and the coordinate
/// transformation is spelled as two flags rather than a name: neither set is
/// TensorFlow's original mapping, where the output grid simply spans the input
/// one.
fn de_resize_bilinear(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    let options = builtin!(op, builtin_options_as_resize_bilinear_options);
    let coord_transformer = if options.align_corners() {
        CoordTransformer::AlignCorners
    } else if options.half_pixel_centers() {
        CoordTransformer::HalfPixel
    } else {
        CoordTransformer::Asymmetric
    };
    de_resize(op, coord_transformer, Interpolator::Linear, Nearest::Floor)
}

/// Nearest neighbour reads its half-pixel mode through a transformation of its
/// own, and truncates the source coordinate unless aligning corners, which
/// rounds it and so rounds up on a tie.
fn de_resize_nearest(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    let options = builtin!(op, builtin_options_as_resize_nearest_neighbor_options);
    let coord_transformer = if options.align_corners() {
        CoordTransformer::AlignCorners
    } else if options.half_pixel_centers() {
        CoordTransformer::TfHalfPixelForNn
    } else {
        CoordTransformer::Asymmetric
    };
    let nearest = if options.align_corners() { Nearest::RoundPreferCeil } else { Nearest::Floor };
    de_resize(op, coord_transformer, Interpolator::Nearest, nearest)
}

/// The size goes out as the two spatial extents, and the coordinate
/// transformation as the pair of flags that name it here. Anything tract can
/// express and tflite cannot — a non-spatial axis, an interpolator or a
/// transformation with no flag for it, a scale the output size does not
/// reproduce — is left for another serializer.
fn ser_resize(
    builder: &mut SubgraphBuilder,
    model: &TypedModel,
    node: &TypedNode,
    op: &Resize,
) -> TractResult<()> {
    let input = model.node_input_facts(node.id)?[0];
    let output = &node.outputs[0].fact;
    ensure!(input.rank() == 4, "tflite resizes NHWC only, got rank {}", input.rank());
    let (input_shape, output_shape) = (input.shape.as_concrete(), output.shape.as_concrete());
    let (input_shape, output_shape) = (
        input_shape.context("tflite resize needs a concrete input shape")?,
        output_shape.context("tflite resize needs a concrete output shape")?,
    );
    ensure!(
        input_shape[0] == output_shape[0] && input_shape[3] == output_shape[3],
        "tflite resizes the spatial axes only, {input_shape:?} to {output_shape:?}"
    );
    if let Some(slot) = op.optional_scales_input {
        let scales = model.node_input_facts(node.id)?[slot].konst.clone();
        if let Some(scales) = scales.filter(|scales| scales.len() == input.rank()) {
            let scales = scales.cast_to::<f32>()?;
            for (axis, scale) in scales.try_as_plain_ram()?.as_slice::<f32>()?.iter().enumerate() {
                ensure!(
                    *scale == output_shape[axis] as f32 / input_shape[axis] as f32,
                    "tflite resamples by the ratio of the sizes it carries, and scale {scale} on axis {axis} is not {} over {}",
                    output_shape[axis],
                    input_shape[axis]
                );
            }
        }
    }
    let (align_corners, half_pixel_centers) = match &op.coord_transformer {
        CoordTransformer::AlignCorners => (true, false),
        CoordTransformer::Asymmetric => (false, false),
        CoordTransformer::HalfPixel if op.interpolator == Interpolator::Linear => (false, true),
        CoordTransformer::TfHalfPixelForNn if op.interpolator == Interpolator::Nearest => {
            (false, true)
        }
        other => bail!("tflite has no flag for coordinate transformation {other:?}"),
    };

    let mut inputs = tvec!(builder.outlets_to_tensors[&node.inputs[0]]);
    let sizes: Vec<i32> = vec![output_shape[1] as i32, output_shape[2] as i32];
    inputs.push(
        builder.write_fact(format!("{}.size", node.name), TypedFact::try_from(tensor1(&sizes))?)?,
    );
    let out = builder.outlets_to_tensors[&node.id.into()];

    match &op.interpolator {
        Interpolator::Linear => {
            let options = ResizeBilinearOptions::create(
                builder.fb(),
                &ResizeBilinearOptionsArgs { align_corners, half_pixel_centers },
            );
            builder.write_op_with_options(
                &inputs,
                &[out],
                BuiltinOp::new(
                    23,
                    1,
                    BuiltinOperator::RESIZE_BILINEAR,
                    BuiltinOptions::ResizeBilinearOptions,
                ),
                options.as_union_value(),
            )
        }
        Interpolator::Nearest => {
            let expected = if align_corners { Nearest::RoundPreferCeil } else { Nearest::Floor };
            ensure!(
                op.nearest == expected,
                "tflite nearest resize rounds {expected:?}, this one rounds {:?}",
                op.nearest
            );
            let options = ResizeNearestNeighborOptions::create(
                builder.fb(),
                &ResizeNearestNeighborOptionsArgs { align_corners, half_pixel_centers },
            );
            builder.write_op_with_options(
                &inputs,
                &[out],
                BuiltinOp::new(
                    97,
                    1,
                    BuiltinOperator::RESIZE_NEAREST_NEIGHBOR,
                    BuiltinOptions::ResizeNearestNeighborOptions,
                ),
                options.as_union_value(),
            )
        }
        other => bail!("tflite has no resize with interpolator {other:?}"),
    }
}

fn de_resize(
    op: &mut DeserOp,
    coord_transformer: CoordTransformer,
    interpolator: Interpolator,
    nearest: Nearest,
) -> TractResult<TVec<OutletId>> {
    let (input, sizes) = args_2!(op.facts()?);
    ensure!(input.rank() == 4, "Resize expects NHWC, got rank {}", input.rank());
    let sizes = sizes.konst.clone().context("Dynamic resize size is not supported")?;
    let sizes = sizes.cast_to::<i64>()?;
    let sizes = sizes.try_as_plain_ram()?.as_slice::<i64>()?;
    ensure!(sizes.len() == 2, "Resize expects a size per spatial axis, got {sizes:?}");
    let shape = &input.shape;
    let full = tensor1(&[shape[0].clone(), sizes[0].to_dim(), sizes[1].to_dim(), shape[3].clone()]);
    let sizes = op.ctx.target.add_const(format!("{}.sizes", op.prefix), full)?;
    op.ctx.target.wire_node(
        op.prefix,
        Resize {
            coord_transformer,
            interpolator,
            nearest,
            optional_scales_input: None,
            optional_sizes_input: Some(1),
        },
        &[op.inputs[0], sizes],
    )
}

pub fn de_relu(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    op.ensure_inputs(1)?;
    if op.ctx.target.outlet_fact(op.inputs[0])?.datum_type.is_quantized() {
        return super::element_wise::deser_with_output_type(op, core::nn::leaky_relu(0.0));
    }
    let input = op.inputs[0];
    let zero = op.ctx.target.add_const(format!("{}.zero", op.prefix), tensor0(0f32))?;
    let wires = wire_cast(
        op.prefix,
        op.ctx.target,
        &[input, zero],
        op.ctx.target.outlet_fact(input)?.datum_type,
    )?;
    wire_with_rank_broadcast(
        format!("{}.relu", op.prefix),
        op.ctx.target,
        core::math::max(),
        &wires,
    )
}

pub fn de_relu6(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    op.ensure_inputs(1)?;
    if op.ctx.target.outlet_fact(op.inputs[0])?.datum_type.is_quantized() {
        return super::element_wise::deser_with_output_type(op, super::element_wise::relu6_f32());
    }
    let input = de_relu(op)?[0];
    let six = op.ctx.target.add_const(format!("{}.six", op.prefix), tensor0(6f32))?;
    let wires = wire_cast(
        op.prefix,
        op.ctx.target,
        &[input, six],
        op.ctx.target.outlet_fact(input)?.datum_type,
    )?;
    wire_with_rank_broadcast(
        format!("{}.relu6", op.prefix),
        op.ctx.target,
        core::math::min(),
        &wires,
    )
}

/// `x` where `x >= 0`, `x * alpha` elsewhere. `alpha` is broadcast against `x` the way TFLite does.
fn de_prelu(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    op.ensure_inputs(2)?;
    let (x, alpha) = (op.inputs[0], op.inputs[1]);
    let dt = op.ctx.target.outlet_fact(x)?.datum_type;
    ensure!(dt.is_float(), "PRELU is only supported on float inputs, got {dt:?}");
    let zero = op.ctx.target.add_const(format!("{}.zero", op.prefix), tensor0(0f32))?;
    let zero = wire_cast(format!("{}.zero", op.prefix), op.ctx.target, &[zero], dt)?[0];
    let positive = wire_with_rank_broadcast(
        format!("{}.positive", op.prefix),
        op.ctx.target,
        TypedBinOp(core::logic::comp_gte(), None),
        &[x, zero],
    )?[0];
    let scaled = wire_with_rank_broadcast(
        format!("{}.scaled", op.prefix),
        op.ctx.target,
        core::math::mul(),
        &[x, alpha],
    )?[0];
    wire_with_rank_broadcast(op.prefix, op.ctx.target, core::logic::Iff, &[positive, x, scaled])
}

/// Only the FLOAT16 to FLOAT32 form, which is an exact widening. Quantized inputs are refused.
fn de_dequantize(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    op.ensure_inputs(1)?;
    let dt = op.facts()?[0].datum_type;
    ensure!(dt == f16::datum_type(), "DEQUANTIZE is only supported from F16, got {dt:?}");
    wire_cast(op.prefix, op.ctx.target, op.inputs, f32::datum_type())
}

fn ser_matmul(
    builder: &mut SubgraphBuilder,
    model: &TypedModel,
    node: &TypedNode,
    op: &PrefixMatMul,
) -> TractResult<()> {
    let mut inputs =
        [builder.map_outlet(model, node.inputs[0])?, builder.map_outlet(model, node.inputs[1])?];
    let (adj_x, adj_y) = if op.transpose_c {
        inputs.swap(0, 1);
        (!op.transpose_b, !op.transpose_a)
    } else {
        (op.transpose_a, op.transpose_b)
    };
    let output = builder.map_outlets(model, [OutletId::from(node.id)])?;
    let options = BatchMatMulOptions::create(
        builder.fb(),
        &BatchMatMulOptionsArgs { adj_x, adj_y, asymmetric_quantize_inputs: false },
    );
    builder.write_op_with_options(
        &inputs,
        &output,
        BuiltinOp::new(126, 1, BuiltinOperator::BATCH_MATMUL, BuiltinOptions::BatchMatMulOptions),
        options.as_union_value(),
    )?;
    Ok(())
}

fn ser_reduce(
    builder: &mut SubgraphBuilder,
    model: &TypedModel,
    node: &TypedNode,
    op: &Reduce,
) -> TractResult<()> {
    let axes = builder.write_fact(
        format!("{}.axes", node.name),
        TypedFact::try_from(tensor1(&op.axes.iter().map(|axis| *axis as i32).collect_vec()))?,
    )?;
    let inputs = [builder.map_outlet(model, node.inputs[0])?, axes];
    let output = builder.map_outlets(model, [OutletId::from(node.id)])?;
    if matches!(op.reducer, Reducer::ArgMin(_) | Reducer::ArgMax(_)) {
        ensure!(op.axes.len() == 1, "tflite ArgMax/ArgMin reduce a single axis");
        let mut intermediate_shape = model.outlet_fact(node.inputs[0])?.shape.to_vec();
        for axis in op.axes.iter().sorted().rev() {
            intermediate_shape.remove(*axis);
        }
        let intermediate_fact = i64::fact(intermediate_shape);
        let intermediate_tensor =
            builder.write_fact(format!("{}.removed_axes", node.name), intermediate_fact)?;
        let (builtin, options) = match op.reducer {
            Reducer::ArgMax(false) => (
                BuiltinOp::new(56, 1, BuiltinOperator::ARG_MAX, BuiltinOptions::ArgMaxOptions),
                ArgMaxOptions::create(
                    builder.fb(),
                    &ArgMaxOptionsArgs { output_type: TensorType::INT64 },
                )
                .as_union_value(),
            ),
            Reducer::ArgMin(false) => (
                BuiltinOp::new(79, 1, BuiltinOperator::ARG_MIN, BuiltinOptions::ArgMinOptions),
                ArgMinOptions::create(
                    builder.fb(),
                    &ArgMinOptionsArgs { output_type: TensorType::INT64 },
                )
                .as_union_value(),
            ),
            _ => bail!("tflite has no last-index ArgMax/ArgMin"),
        };
        builder.write_op_with_options(&inputs, &[intermediate_tensor], builtin, options)?;
        let expand_dim_options = ExpandDimsOptions::create(builder.fb(), &ExpandDimsOptionsArgs {});
        builder.write_op_with_options(
            &[intermediate_tensor, axes],
            &output,
            BuiltinOp::new(70, 1, BuiltinOperator::EXPAND_DIMS, BuiltinOptions::ExpandDimsOptions),
            expand_dim_options.as_union_value(),
        )?;
        Ok(())
    } else {
        let options = ReducerOptions::create(builder.fb(), &ReducerOptionsArgs { keep_dims: true });
        ensure!(model.outlet_fact(node.inputs[0])?.datum_type != f64::datum_type());
        match op.reducer {
            Reducer::Max => builder.write_op_with_options(
                &inputs,
                &output,
                BuiltinOp::new(82, 1, BuiltinOperator::REDUCE_MAX, BuiltinOptions::ReducerOptions),
                options.as_union_value(),
            ),
            Reducer::Min => builder.write_op_with_options(
                &inputs,
                &output,
                BuiltinOp::new(89, 1, BuiltinOperator::REDUCE_MIN, BuiltinOptions::ReducerOptions),
                options.as_union_value(),
            ),
            Reducer::Prod => builder.write_op_with_options(
                &inputs,
                &output,
                BuiltinOp::new(81, 1, BuiltinOperator::REDUCE_PROD, BuiltinOptions::ReducerOptions),
                options.as_union_value(),
            ),
            Reducer::Sum => builder.write_op_with_options(
                &inputs,
                &output,
                BuiltinOp::new(74, 1, BuiltinOperator::SUM, BuiltinOptions::ReducerOptions),
                options.as_union_value(),
            ),
            Reducer::Mean => builder.write_op_with_options(
                &inputs,
                &output,
                BuiltinOp::new(40, 1, BuiltinOperator::MEAN, BuiltinOptions::ReducerOptions),
                options.as_union_value(),
            ),
            Reducer::All | Reducer::Any => todo!(),
            Reducer::ArgMin(_) | Reducer::ArgMax(_) | Reducer::MeanOfSquares => unreachable!(),
        }
    }
}

fn ser_softmax(
    builder: &mut SubgraphBuilder,
    model: &TypedModel,
    node: &TypedNode,
    op: &Softmax,
) -> TractResult<()> {
    let rank = model.outlet_fact(node.inputs[0])?.rank();
    let input = builder.map_outlet(model, node.inputs[0])?;
    let output = builder.map_outlet(model, node.id.into())?;
    ensure!(&*op.axes == &[rank - 1]);
    if op.kind == SoftmaxKind::LogSoftmax {
        ensure!(op.quant_output_dt.is_none());
        let options = LogSoftmaxOptions::create(builder.fb(), &LogSoftmaxOptionsArgs {});
        return builder.write_op_with_options(
            &[input],
            &[output],
            BuiltinOp::new(50, 1, BuiltinOperator::LOG_SOFTMAX, BuiltinOptions::LogSoftmaxOptions),
            options.as_union_value(),
        );
    }
    let options = SoftmaxOptions::create(builder.fb(), &SoftmaxOptionsArgs { beta: 1f32 });
    builder.write_op_with_options(
        &[input],
        &[output],
        BuiltinOp::new(25, 1, BuiltinOperator::SOFTMAX, BuiltinOptions::SoftmaxOptions),
        options.as_union_value(),
    )
}

/// Both directions of the resize mapping, without a TensorFlow toolchain: the
/// round-trip suite needs one, and the flags only make sense as a pair.
#[cfg(test)]
mod resize {
    use super::*;

    fn model(
        coord: CoordTransformer,
        interp: Interpolator,
        nearest: Nearest,
    ) -> TractResult<TypedModel> {
        let mut m = TypedModel::default();
        let x = m.add_source("x", f32::fact([1usize, 4, 6, 2]))?;
        let sizes = m.add_const("sizes", tensor1(&[1i64, 8, 12, 2]))?;
        let y = m.wire_node(
            "resize",
            Resize {
                coord_transformer: coord,
                interpolator: interp,
                nearest,
                optional_scales_input: None,
                optional_sizes_input: Some(1),
            },
            &[x, sizes],
        )?[0];
        m.select_output_outlets(&[y])?;
        m.into_decluttered()
    }

    #[test]
    fn survives_a_tflite_round_trip() -> TractResult<()> {
        for (coord, interp, nearest) in [
            (CoordTransformer::HalfPixel, Interpolator::Linear, Nearest::Floor),
            (CoordTransformer::AlignCorners, Interpolator::Linear, Nearest::Floor),
            (CoordTransformer::Asymmetric, Interpolator::Linear, Nearest::Floor),
            (CoordTransformer::TfHalfPixelForNn, Interpolator::Nearest, Nearest::Floor),
            (CoordTransformer::Asymmetric, Interpolator::Nearest, Nearest::Floor),
            (CoordTransformer::AlignCorners, Interpolator::Nearest, Nearest::RoundPreferCeil),
        ] {
            let m = model(coord.clone(), interp.clone(), nearest)?;
            let mut buf = vec![];
            crate::tflite().write(&m, &mut buf)?;
            let back = crate::tflite().model_for_read(&mut std::io::Cursor::new(&buf))?;
            let input = Tensor::from_shape(
                &[1, 4, 6, 2],
                &(0..48).map(|i| i as f32 * 0.25).collect::<Vec<_>>(),
            )?;
            let a = m.clone().into_runnable()?.run(tvec!(input.clone().into()))?;
            let b = back.into_runnable()?.run(tvec!(input.into()))?;
            a[0].close_enough(&b[0], Approximation::Exact)
                .with_context(|| format!("{coord:?} {interp:?} {nearest:?}"))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod reduce {
    use crate::tflite::{
        Buffer, BufferArgs, BuiltinOperator, BuiltinOptions, Model, ModelArgs, Operator,
        OperatorArgs, OperatorCode, OperatorCodeArgs, ReducerOptions, ReducerOptionsArgs, SubGraph,
        SubGraphArgs, Tensor as FlatTensor, TensorArgs, TensorType,
    };
    use flatbuffers::FlatBufferBuilder;
    use tract_core::internal::*;

    fn flat_tensor<'f>(
        fb: &mut FlatBufferBuilder<'f>,
        name: &str,
        type_: TensorType,
        shape: &[i32],
        buffer: u32,
    ) -> flatbuffers::WIPOffset<FlatTensor<'f>> {
        let name = Some(fb.create_string(name));
        let shape = Some(fb.create_vector(shape));
        FlatTensor::create(fb, &TensorArgs { name, shape, type_, buffer, ..TensorArgs::default() })
    }

    /// TFLite reduction axes may be negative, counting from the last axis.
    #[test]
    fn mean_over_a_negative_axis() -> TractResult<()> {
        let mut fb = FlatBufferBuilder::new();
        let empty = Buffer::create(&mut fb, &BufferArgs::default());
        let axes = fb.create_vector(&(-1i32).to_le_bytes());
        let axes = Buffer::create(&mut fb, &BufferArgs { data: Some(axes) });
        let buffers = fb.create_vector(&[empty, axes]);
        let tensors = [
            flat_tensor(&mut fb, "x", TensorType::FLOAT32, &[2, 3], 0),
            flat_tensor(&mut fb, "axes", TensorType::INT32, &[1], 1),
            flat_tensor(&mut fb, "y", TensorType::FLOAT32, &[2], 0),
        ];
        let tensors = fb.create_vector(&tensors);
        let options = ReducerOptions::create(&mut fb, &ReducerOptionsArgs { keep_dims: false });
        let (inputs, outputs) = (fb.create_vector(&[0, 1]), fb.create_vector(&[2]));
        let operator = Operator::create(
            &mut fb,
            &OperatorArgs {
                opcode_index: 0,
                inputs: Some(inputs),
                outputs: Some(outputs),
                builtin_options_type: BuiltinOptions::ReducerOptions,
                builtin_options: Some(options.as_union_value()),
                ..OperatorArgs::default()
            },
        );
        let operators = fb.create_vector(&[operator]);
        let (inputs, outputs) = (fb.create_vector(&[0]), fb.create_vector(&[2]));
        let subgraph = SubGraph::create(
            &mut fb,
            &SubGraphArgs {
                tensors: Some(tensors),
                inputs: Some(inputs),
                outputs: Some(outputs),
                operators: Some(operators),
                name: None,
            },
        );
        let subgraphs = fb.create_vector(&[subgraph]);
        let code = OperatorCode::create(
            &mut fb,
            &OperatorCodeArgs {
                deprecated_builtin_code: 40,
                builtin_code: BuiltinOperator::MEAN,
                version: 1,
                ..OperatorCodeArgs::default()
            },
        );
        let operator_codes = fb.create_vector(&[code]);
        let model = Model::create(
            &mut fb,
            &ModelArgs {
                version: 3,
                operator_codes: Some(operator_codes),
                subgraphs: Some(subgraphs),
                buffers: Some(buffers),
                ..ModelArgs::default()
            },
        );
        fb.finish(model, Some("TFL3"));
        let model = crate::tflite()
            .model_for_read(&mut std::io::Cursor::new(fb.finished_data()))?
            .into_runnable()?;
        let input = tensor2(&[[1f32, 2., 3.], [4., 5., 9.]]);
        let output = model.run(tvec!(input.into()))?;
        output[0].close_enough(&tensor1(&[2f32, 6.]), Approximation::Exact)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantized_fully_connected_bias() -> TractResult<()> {
        for (bytes, dynamic) in [
            (include_bytes!("../../testdata/fc_constant.tflite").as_slice(), false),
            (include_bytes!("../../testdata/fc_dynamic.tflite").as_slice(), true),
        ] {
            let model = crate::tflite().model_for_read(&mut &*bytes)?;
            let x = tensor2(&[[3i8]]).cast_to_dt(model.input_fact(0)?.datum_type)?.into_owned();
            let bias_dt = if dynamic { Some(model.input_fact(1)?.datum_type) } else { None };
            let plan = model.into_optimized()?.into_runnable()?;
            for bias in if dynamic { &[8i32, -4][..] } else { &[8][..] } {
                let mut inputs = tvec!(x.clone().into_tvalue());
                if let Some(dt) = bias_dt {
                    inputs.push(tensor1(&[*bias]).cast_to_dt(dt)?.into_owned().into_tvalue());
                }
                let output = plan.run(inputs)?;
                assert_eq!(output[0].try_as_plain_ram()?.as_slice::<i8>()?, &[(6 + bias) as i8]);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod omitted_bias {
    use crate::tflite::{
        ActivationFunctionType, Buffer, BufferArgs, BuiltinOperator, BuiltinOptions, Conv2DOptions,
        Conv2DOptionsArgs, DepthwiseConv2DOptions, DepthwiseConv2DOptionsArgs,
        FullyConnectedOptions, FullyConnectedOptionsArgs, Model, ModelArgs, Operator, OperatorArgs,
        OperatorCode, OperatorCodeArgs, Padding, QuantizationParameters,
        QuantizationParametersArgs, SubGraph, SubGraphArgs, Tensor as FlatTensor, TensorArgs,
        TensorType,
    };
    use flatbuffers::FlatBufferBuilder;
    use tract_core::internal::*;

    /// `y = op(x, kernel)`, reading `x` and the constant `kernel` as tensors 0 and 1.
    fn model(
        code: BuiltinOperator,
        inputs: &[i32],
        kernel: &Tensor,
        shapes: [&[i32]; 3],
    ) -> TractResult<TypedModel> {
        let quantized = kernel.datum_type() == i8::datum_type();
        let type_ = if quantized { TensorType::INT8 } else { TensorType::FLOAT32 };
        let mut fb = FlatBufferBuilder::new();
        let empty = Buffer::create(&mut fb, &BufferArgs::default());
        let data = fb.create_vector(kernel.try_as_plain_ram()?.as_bytes());
        let data = Buffer::create(&mut fb, &BufferArgs { data: Some(data) });
        let buffers = fb.create_vector(&[empty, data]);
        let mut tensors = vec![];
        for (ix, (name, shape)) in ["x", "kernel", "y"].into_iter().zip(shapes).enumerate() {
            let name = Some(fb.create_string(name));
            let shape = Some(fb.create_vector(shape));
            let quantization = quantized.then(|| {
                let zero_point = Some(fb.create_vector(&[0i64]));
                let scale = Some(fb.create_vector(&[1f32]));
                let args = QuantizationParametersArgs { zero_point, scale, ..Default::default() };
                QuantizationParameters::create(&mut fb, &args)
            });
            let buffer = (ix == 1) as u32;
            let args =
                TensorArgs { name, shape, type_, buffer, quantization, ..Default::default() };
            tensors.push(FlatTensor::create(&mut fb, &args));
        }
        let tensors = fb.create_vector(&tensors);
        let (padding, stride_h, stride_w) = (Padding::VALID, 1, 1);
        let fused_activation_function = ActivationFunctionType::NONE;
        let (builtin_options_type, options) = match code {
            BuiltinOperator::CONV_2D => {
                let args = Conv2DOptionsArgs { padding, stride_h, stride_w, ..Default::default() };
                let options = Conv2DOptions::create(&mut fb, &args).as_union_value();
                (BuiltinOptions::Conv2DOptions, options)
            }
            BuiltinOperator::DEPTHWISE_CONV_2D => {
                let args = DepthwiseConv2DOptionsArgs {
                    padding,
                    stride_h,
                    stride_w,
                    depth_multiplier: 1,
                    ..Default::default()
                };
                let options = DepthwiseConv2DOptions::create(&mut fb, &args).as_union_value();
                (BuiltinOptions::DepthwiseConv2DOptions, options)
            }
            _ => {
                let args =
                    FullyConnectedOptionsArgs { fused_activation_function, ..Default::default() };
                let options = FullyConnectedOptions::create(&mut fb, &args).as_union_value();
                (BuiltinOptions::FullyConnectedOptions, options)
            }
        };
        let (inputs, outputs) = (fb.create_vector(inputs), fb.create_vector(&[2]));
        let args = OperatorArgs {
            inputs: Some(inputs),
            outputs: Some(outputs),
            builtin_options_type,
            builtin_options: Some(options),
            ..Default::default()
        };
        let operator = Operator::create(&mut fb, &args);
        let operators = fb.create_vector(&[operator]);
        let (inputs, outputs) = (fb.create_vector(&[0]), fb.create_vector(&[2]));
        let args = SubGraphArgs {
            tensors: Some(tensors),
            inputs: Some(inputs),
            outputs: Some(outputs),
            operators: Some(operators),
            name: None,
        };
        let subgraph = SubGraph::create(&mut fb, &args);
        let subgraphs = fb.create_vector(&[subgraph]);
        let args = OperatorCodeArgs {
            deprecated_builtin_code: code.0 as i8,
            builtin_code: code,
            version: 1,
            ..Default::default()
        };
        let code = OperatorCode::create(&mut fb, &args);
        let operator_codes = fb.create_vector(&[code]);
        let args = ModelArgs {
            version: 3,
            operator_codes: Some(operator_codes),
            subgraphs: Some(subgraphs),
            buffers: Some(buffers),
            ..Default::default()
        };
        let model = Model::create(&mut fb, &args);
        fb.finish(model, Some("TFL3"));
        crate::tflite().model_for_read(&mut std::io::Cursor::new(fb.finished_data()))
    }

    /// Two channels in, two out, for one row or pixel: `x` is `[2, 3]`.
    fn check(code: BuiltinOperator, kernel: &[i8], expected: [i8; 2]) -> TractResult<()> {
        let fc = code == BuiltinOperator::FULLY_CONNECTED;
        let x_shape: &[i32] = if fc { &[1, 2] } else { &[1, 1, 1, 2] };
        let out = kernel.len() as i32 / 2;
        let k_shape: &[i32] = if fc { &[2, 2] } else { &[out, 1, 1, 2] };
        for dt in [f32::datum_type(), i8::datum_type()] {
            let kernel = tensor1(kernel).cast_to_dt(dt)?.into_owned();
            for inputs in [&[0, 1, -1][..], &[0, 1]] {
                let model = model(code, inputs, &kernel, [x_shape, k_shape, x_shape])?;
                let fact = model.input_fact(0)?.clone();
                let x = tensor1(&[2i8, 3]).cast_to_dt(fact.datum_type)?.into_owned();
                let x = x.into_shape(fact.shape.as_concrete().unwrap())?;
                for model in [model.clone(), model.into_optimized()?] {
                    let y = model.into_runnable()?.run(tvec!(x.clone().into_tvalue()))?;
                    let y = y[0].cast_to::<f32>()?.into_owned().into_shape(&[2])?;
                    y.close_enough(&tensor1(&expected.map(f32::from)), Approximation::Exact)
                        .with_context(|| format!("{code:?} {dt:?} {inputs:?}"))?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn fully_connected() -> TractResult<()> {
        check(BuiltinOperator::FULLY_CONNECTED, &[1, 2, 3, 4], [8, 18])
    }

    #[test]
    fn conv_2d() -> TractResult<()> {
        check(BuiltinOperator::CONV_2D, &[1, 2, 3, 4], [8, 18])
    }

    #[test]
    fn depthwise_conv_2d() -> TractResult<()> {
        check(BuiltinOperator::DEPTHWISE_CONV_2D, &[5, 7], [10, 21])
    }

    #[test]
    fn only_trailing_inputs_can_be_omitted() {
        let kernel = tensor1(&[1f32, 2., 3., 4.]);
        for inputs in [&[0, -1, 1][..], &[0, -1], &[-1, 1], &[-1, -1, -1], &[0, 1, -2]] {
            let shapes: [&[i32]; 3] = [&[1, 2], &[2, 2], &[1, 2]];
            let model = model(BuiltinOperator::FULLY_CONNECTED, inputs, &kernel, shapes);
            assert!(model.is_err(), "{inputs:?}");
        }
    }
}
