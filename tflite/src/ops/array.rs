use tract_core::internal::*;
use tract_core::ops::array::{GatherNd, MultiBroadcastTo, Slice, Tile, Topk, TypedConcat};
use tract_core::ops::cast::wire_cast;
use tract_core::ops::cast::Cast;
use tract_core::ops::Downsample;
use tract_core::prelude::tract_itertools::Itertools;
use tract_ndarray::ArrayView2;

use crate::registry::{DeserOp, Registry};
use crate::ser::{BuiltinOp, SubgraphBuilder};
use crate::tflite::{
    ActivationFunctionType, BuiltinOperator, BuiltinOptions, CastOptions, CastOptionsArgs,
    ConcatenationOptions, ConcatenationOptionsArgs, ExpandDimsOptions, ExpandDimsOptionsArgs,
    GatherNdOptions, GatherNdOptionsArgs, ReshapeOptions, ReshapeOptionsArgs, SliceOptions,
    SliceOptionsArgs, SqueezeOptions, SqueezeOptionsArgs, StridedSliceOptions,
    StridedSliceOptionsArgs, TensorType, TopKV2Options, TopKV2OptionsArgs, TransposeOptions,
    TransposeOptionsArgs,
};

use super::wire_fused_activation;

pub fn register_all(reg: &mut Registry) {
    reg.reg_to_tflite(ser_axisop);
    reg.reg_to_tflite(ser_broadcast_to);
    reg.reg_to_tflite(ser_concat);
    reg.reg_to_tflite(ser_downsample);
    reg.reg_to_tflite(ser_gather_nd);
    reg.reg_to_tflite(ser_slice);
    reg.reg_to_tflite(ser_tile);
    reg.reg_to_tflite(ser_topk);

    reg.reg_to_tract(BuiltinOperator::BROADCAST_TO, de_broadcast_to);
    reg.reg_to_tract(BuiltinOperator::CONCATENATION, de_concat);
    reg.reg_to_tract(BuiltinOperator::EXPAND_DIMS, de_expand_dims);
    reg.reg_to_tract(BuiltinOperator::GATHER_ND, de_gather_nd);
    reg.reg_to_tract(BuiltinOperator::PAD, de_pad);
    reg.reg_to_tract(BuiltinOperator::PADV2, de_padv2);
    reg.reg_to_tract(BuiltinOperator::RESHAPE, de_reshape);
    reg.reg_to_tract(BuiltinOperator::SHAPE, de_shape);
    reg.reg_to_tract(BuiltinOperator::SLICE, de_slice);
    reg.reg_to_tract(BuiltinOperator::SQUEEZE, de_squeeze);
    reg.reg_to_tract(BuiltinOperator::STRIDED_SLICE, de_strided_slice);
    reg.reg_to_tract(BuiltinOperator::TILE, de_tile);
    reg.reg_to_tract(BuiltinOperator::TOPK_V2, de_topk_v2);
    reg.reg_to_tract(BuiltinOperator::TRANSPOSE, de_transpose);
}

fn de_broadcast_to(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    let (_input, shape) = args_2!(op.facts()?);
    let shape = shape.konst.clone().context("Dynamic BROADCAST_TO is not supported")?;
    let shape = shape
        .cast_to::<i32>()?
        .try_as_plain_ram()?
        .as_slice::<i32>()?
        .iter()
        .map(|d| *d as usize)
        .collect();
    op.ctx.target.wire_node(op.prefix, MultiBroadcastTo { shape }, &op.inputs[0..1])
}

fn de_tile(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    let (_input, multiples) = args_2!(op.facts()?);
    let multiples = multiples.konst.clone().context("Dynamic TILE is not supported")?;
    let multipliers = multiples
        .cast_to::<i64>()?
        .try_as_plain_ram()?
        .as_slice::<i64>()?
        .iter()
        .map(|m| m.to_dim())
        .collect();
    op.ctx.target.wire_node(op.prefix, Tile::new(multipliers), &op.inputs[0..1])
}

/// TOPK_V2: the `k` largest entries along the last axis, sorted, ties to the lowest index.
/// Indices come out of tract's `Topk` as i64 and are cast to the declared index type.
fn de_topk_v2(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    let (input, k) = args_2!(op.facts()?);
    let p = &op.prefix;
    let fallback_k = if let Some(k) = &k.konst {
        k.cast_to_scalar::<i64>()?.to_dim()
    } else {
        op.ctx.target.symbols.new_with_prefix("k").into()
    };
    let topk = Topk { axis: input.rank() - 1, largest: true, fallback_k };
    let mut wires = op.ctx.target.wire_node(format!("{p}.topk"), topk, &op.inputs[0..2])?;
    let index_dt = op.output_fact(1)?.datum_type;
    if index_dt != i64::datum_type() {
        wires[1] =
            op.ctx.target.wire_node(format!("{p}.cast"), Cast { to: index_dt }, &[wires[1]])?[0];
    }
    Ok(wires)
}

fn de_concat(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    let options = builtin!(op, builtin_options_as_concatenation_options);
    op.ensure_inputs(1)?;
    let rank = op.facts()?[0].rank();
    let axis = resolve_axis(options.axis() as i64, rank)?;
    let dt = DatumType::super_type_for(op.facts()?.iter().map(|f| f.datum_type))
        .context("CONCATENATION inputs have no common type")?;
    let inputs = wire_cast(op.prefix, op.ctx.target, op.inputs, dt)?;
    let wires = op.ctx.target.wire_node(op.prefix, TypedConcat::new(axis), &inputs)?;
    wire_fused_activation(op, &wires, &options.fused_activation_function())
}

fn de_expand_dims(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    let (input, axes) = args_2!(op.facts()?);
    let axes = axes.konst.clone().context("Dynamic EXPAND_DIMS is not supported")?;
    let mut wire = tvec!(op.inputs[0]);
    let prefix = op.prefix;
    for (ix, &axis) in axes.try_as_plain_ram()?.as_slice::<i32>()?.iter().sorted().rev().enumerate()
    {
        let axis = resolve_axis(axis as i64, input.rank() + 1)?;
        wire = op.ctx.target.wire_node(format!("{prefix}.{ix}"), AxisOp::Add(axis), &wire)?;
    }
    Ok(wire)
}

fn de_gather_nd(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    let (input, indices) = args_2!(op.facts()?);
    ensure!(
        indices.datum_type.is_integer(),
        "GATHER_ND expects integer indices, got {:?}",
        indices.datum_type
    );
    let depth = indices.shape.last().context("GATHER_ND expects indices of rank 1 or more")?;
    let depth = depth.to_usize()?;
    ensure!(
        depth <= input.rank(),
        "GATHER_ND indexes {depth} axes of an input of rank {}",
        input.rank()
    );
    op.ctx.target.wire_node(op.prefix, GatherNd::new(0), op.inputs)
}

fn de_pad(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    let (input, pads) = args_2!(op.facts()?);
    let pads = pads.konst.as_ref().context("Dynamic PAD is not supported")?;
    let prefix = op.prefix;
    let pads: ArrayView2<i32> = pads.to_plain_array_view::<i32>()?.into_dimensionality()?;
    let pads = pads_from_rows(pads)?;
    let mode =
        tract_core::ops::array::PadMode::Constant(Tensor::zero_scalar_dt(input.datum_type)?.into());
    op.ctx.target.wire_node(prefix, tract_core::ops::array::Pad { pads, mode }, &op.inputs[0..1])
}

fn pads_from_rows(pads: ArrayView2<i32>) -> TractResult<Vec<(usize, usize)>> {
    ensure!(pads.ncols() == 2, "PAD expects (before, after) pairs, got {} columns", pads.ncols());
    pads.rows()
        .into_iter()
        .map(|row| {
            let before = usize::try_from(row[0]).context("Negative padding")?;
            let after = usize::try_from(row[1]).context("Negative padding")?;
            Ok((before, after))
        })
        .collect()
}

fn de_padv2(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    let (_input, pads, value) = args_3!(op.facts()?);
    let pads = pads.konst.as_ref().context("Dynamic PADV2 is not supported")?;
    let prefix = op.prefix;
    let pads: ArrayView2<i32> = pads.to_plain_array_view::<i32>()?.into_dimensionality()?;
    let pads = pads_from_rows(pads)?;
    let mode = tract_core::ops::array::PadMode::Constant(value.konst.context("Constant expected")?);
    op.ctx.target.wire_node(prefix, tract_core::ops::array::Pad { pads, mode }, &op.inputs[0..1])
}

fn de_reshape(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    op.ensure_inputs(1)?;
    let input_shape: TVec<TDim> = op.ctx.target.outlet_fact(op.inputs[0])?.shape.to_tvec();
    let shape = if let Some(outlet) = op.inputs.get(1) {
        op.ctx
            .target
            .outlet_fact(*outlet)?
            .konst
            .clone()
            .context("Dynamic RESHAPE is not supported")?
    } else {
        let options = builtin!(op, builtin_options_as_reshape_options);
        let new_shape = options.new_shape().context("RESHAPE without a shape")?;
        rctensor1(&new_shape.iter().collect::<Vec<i32>>())
    };
    let shape = shape.cast_to::<TDim>()?;
    let shape = shape.try_as_plain_ram()?.as_slice::<TDim>()?;
    let mut wire = tvec!(op.inputs[0]);
    let prefix = op.prefix;
    for (ix, axis_op) in to_axis_ops_with_tf_rules(&input_shape, shape)?.into_iter().enumerate() {
        wire = op.ctx.target.wire_node(format!("{prefix}.{ix}"), axis_op, &wire)?;
    }
    Ok(wire)
}

fn de_shape(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    let input = args_1!(op.facts()?);
    let wire = op.ctx.target.add_const(op.prefix, tensor1(&input.shape))?;
    Ok(tvec!(wire))
}

fn de_slice(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    let (input, begins, sizes) = args_3!(op.facts()?);
    let mut wire = tvec!(op.inputs[0]);
    if let (Some(begins), Some(sizes)) = (begins.konst, sizes.konst) {
        let begins = begins.try_as_plain_ram()?.as_slice::<i32>()?;
        let sizes = sizes.try_as_plain_ram()?.as_slice::<i32>()?;
        ensure!(
            begins.len() == input.rank() && sizes.len() == input.rank(),
            "SLICE expects one begin and size per axis"
        );
        for ix in 0..input.rank() {
            let start = usize::try_from(begins[ix]).context("Negative SLICE begin")?;
            let size = usize::try_from(sizes[ix]).context("Negative SLICE size")?;
            if start > 0 || size.to_dim() != input.shape[ix] {
                wire = op.ctx.target.wire_node(
                    format!("{}.{ix}", op.prefix),
                    Slice { axis: ix, start: start.to_dim(), end: (start + size).to_dim() },
                    &wire,
                )?
            }
        }
    }
    Ok(wire)
}

fn de_squeeze(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    let options = builtin!(op, builtin_options_as_squeeze_options);
    op.ensure_inputs(1)?;
    let mut wire = tvec!(op.inputs[0]);
    let prefix = op.prefix;
    let shape = op.facts()?[0].shape.clone();
    let axes: Vec<usize> = match options.squeeze_dims().filter(|dims| !dims.is_empty()) {
        Some(dims) => dims
            .iter()
            .map(|axis| resolve_axis(axis as i64, shape.rank()))
            .collect::<TractResult<_>>()?,
        None => (0..shape.rank()).filter(|&axis| shape[axis].is_one()).collect(),
    };
    for (ix, axis) in axes.into_iter().sorted_by(|a, b| b.cmp(a)).dedup().enumerate() {
        wire = op.ctx.target.wire_node(format!("{prefix}.{ix}"), AxisOp::Rm(axis), &wire)?;
    }
    Ok(wire)
}

fn de_strided_slice(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    let options = builtin!(op, builtin_options_as_strided_slice_options);
    ensure!(options.new_axis_mask() == 0 && options.shrink_axis_mask() == 0);
    op.ensure_inputs(4)?;
    let slice = tract_core::ops::array::StridedSlice {
        begin_mask: options.begin_mask() as _,
        end_mask: options.end_mask() as _,
        shrink_axis_mask: options.shrink_axis_mask() as _,
        optional_axes_input: None,
        optional_steps_input: Some(3),
    };
    slice.wire(op.prefix, op.ctx.target, op.inputs)
}

fn de_transpose(op: &mut DeserOp) -> TractResult<TVec<OutletId>> {
    op.ensure_inputs(2)?;
    let perm = op
        .ctx
        .target
        .outlet_fact(op.inputs[1])?
        .konst
        .as_ref()
        .context("Dynamic TRANSPOSE in not supported by tract")?;
    let perm = perm.try_as_plain_ram()?.as_slice::<i32>()?;
    let rank = op.ctx.target.outlet_fact(op.inputs[0])?.rank();
    ensure!(
        perm.len() == rank && perm.iter().sorted().copied().eq(0..rank as i32),
        "TRANSPOSE perm {perm:?} is not a permutation of the {rank} input axes"
    );
    let perm = perm.iter().map(|x| *x as usize).collect_vec();
    let mut wire = tvec!(op.inputs[0]);
    let prefix = op.prefix;
    for (ix, axis_op) in perm_to_ops(&perm).into_iter().enumerate() {
        wire = op.ctx.target.wire_node(format!("{prefix}.{ix}"), axis_op, &wire)?;
    }
    Ok(wire)
}

fn ser_axisop(
    builder: &mut SubgraphBuilder,
    model: &TypedModel,
    node: &TypedNode,
    op: &AxisOp,
) -> TractResult<()> {
    let mut inputs = tvec!(builder.outlets_to_tensors[&node.inputs[0]]);
    let output = builder.outlets_to_tensors[&node.id.into()];
    match op {
        AxisOp::Move(from, to) => {
            let rank = model.node_input_facts(node.id)?[0].rank();
            let mut permutation: Vec<i32> = (0..rank).map(|d| d as i32).collect();
            permutation.remove(*from);
            permutation.insert(*to, *from as _);
            inputs.push(builder.write_fact(
                format!("{}.perm", node.name),
                TypedFact::try_from(tensor1(&permutation))?,
            )?);
            let options = TransposeOptions::create(builder.fb(), &TransposeOptionsArgs {});
            builder.write_op_with_options(
                &inputs,
                &[output],
                BuiltinOp::new(39, 1, BuiltinOperator::TRANSPOSE, BuiltinOptions::TransposeOptions),
                options.as_union_value(),
            )
        }
        AxisOp::Add(a) => {
            inputs.push(builder.write_fact(
                format!("{}.axis", node.name),
                TypedFact::try_from(tensor0(*a as i32))?,
            )?);
            let options = ExpandDimsOptions::create(builder.fb(), &ExpandDimsOptionsArgs {});
            builder.write_op_with_options(
                &inputs,
                &[output],
                BuiltinOp::new(
                    70,
                    1,
                    BuiltinOperator::EXPAND_DIMS,
                    BuiltinOptions::ExpandDimsOptions,
                ),
                options.as_union_value(),
            )
        }
        AxisOp::Rm(a) => {
            let axes = builder.fb().create_vector(&[*a as i32]);
            let options = SqueezeOptions::create(
                builder.fb(),
                &SqueezeOptionsArgs { squeeze_dims: Some(axes) },
            );
            builder.write_op_with_options(
                &inputs,
                &[output],
                BuiltinOp::new(43, 1, BuiltinOperator::SQUEEZE, BuiltinOptions::SqueezeOptions),
                options.as_union_value(),
            )
        }
        AxisOp::Reshape(_, _, _) => {
            let new_shape = node.outputs[0]
                .fact
                .shape
                .iter()
                .map(|x| x.to_i32())
                .collect::<Result<Vec<i32>, _>>()?;
            let new_shape = builder.fb().create_vector(&new_shape);
            let options = ReshapeOptions::create(
                builder.fb(),
                &ReshapeOptionsArgs { new_shape: Some(new_shape) },
            );
            builder.write_op_with_options(
                &inputs,
                &[output],
                BuiltinOp::new(22, 1, BuiltinOperator::RESHAPE, BuiltinOptions::ReshapeOptions),
                options.as_union_value(),
            )
        }
    }
}

fn ser_broadcast_to(
    builder: &mut SubgraphBuilder,
    _model: &TypedModel,
    node: &TypedNode,
    _op: &MultiBroadcastTo,
) -> TractResult<()> {
    let mut inputs = tvec!(builder.outlets_to_tensors[&node.inputs[0]]);
    let output = builder.outlets_to_tensors[&node.id.into()];
    let shape =
        node.outputs[0].fact.shape.iter().map(|x| x.to_i32()).collect::<Result<Vec<i32>, _>>()?;
    let shape = builder
        .write_fact(format!("{}.shape", node.name), TypedFact::try_from(tensor1(&shape))?)?;
    inputs.push(shape);
    builder.write_op(&inputs, &[output], 130, 3, BuiltinOperator::BROADCAST_TO)
}

fn ser_tile(
    builder: &mut SubgraphBuilder,
    _model: &TypedModel,
    node: &TypedNode,
    op: &Tile,
) -> TractResult<()> {
    let mut inputs = tvec!(builder.outlets_to_tensors[&node.inputs[0]]);
    let output = builder.outlets_to_tensors[&node.id.into()];
    let multiples = op.multipliers.iter().map(|m| m.to_i32()).collect::<Result<Vec<i32>, _>>()?;
    let multiples = builder.write_fact(
        format!("{}.multiples", node.name),
        TypedFact::try_from(tensor1(&multiples))?,
    )?;
    inputs.push(multiples);
    builder.write_op(&inputs, &[output], 69, 1, BuiltinOperator::TILE)
}

/// Writes `Topk` as TOPK_V2 followed by a CAST of its i32 indices to i64. TOPK_V2 only
/// covers the largest entries along the last axis, with a constant `k`, and its kernel has
/// no f16 or f64 variant.
fn ser_topk(
    builder: &mut SubgraphBuilder,
    model: &TypedModel,
    node: &TypedNode,
    op: &Topk,
) -> TractResult<()> {
    let input = model.outlet_fact(node.inputs[0])?;
    ensure!(op.largest, "tflite TOPK_V2 only selects the largest entries");
    ensure!(op.axis + 1 == input.rank(), "tflite TOPK_V2 only works on the last axis");
    ensure!(
        ![f16::datum_type(), f64::datum_type()].contains(&input.datum_type),
        "tflite TOPK_V2 has no {:?} kernel",
        input.datum_type
    );
    let k = model.outlet_fact(node.inputs[1])?;
    let k = k.konst.as_ref().context("tflite TOPK_V2 serialization needs a constant k")?;
    let k = builder.write_fact(
        format!("{}.k", node.name),
        TypedFact::try_from(tensor0(k.cast_to_scalar::<i32>()?))?,
    )?;
    let inputs = [builder.map_outlet(model, node.inputs[0])?, k];
    let outputs =
        builder.map_outlets(model, [OutletId::new(node.id, 0), OutletId::new(node.id, 1)])?;
    let indices_i32 = builder.write_fact(
        format!("{}.indices_i32", node.name),
        i32::fact(node.outputs[1].fact.shape.to_vec()),
    )?;
    let options = TopKV2Options::create(builder.fb(), &TopKV2OptionsArgs {});
    builder.write_op_with_options(
        &inputs,
        &[outputs[0], indices_i32],
        BuiltinOp::new(48, 1, BuiltinOperator::TOPK_V2, BuiltinOptions::TopKV2Options),
        options.as_union_value(),
    )?;
    let options = CastOptions::create(
        builder.fb(),
        &CastOptionsArgs { in_data_type: TensorType::INT32, out_data_type: TensorType::INT64 },
    );
    builder.write_op_with_options(
        &[indices_i32],
        &[outputs[1]],
        BuiltinOp::new(53, 1, BuiltinOperator::CAST, BuiltinOptions::CastOptions),
        options.as_union_value(),
    )
}

fn ser_concat(
    builder: &mut SubgraphBuilder,
    _model: &TypedModel,
    node: &TypedNode,
    op: &TypedConcat,
) -> TractResult<()> {
    let options = ConcatenationOptions::create(
        builder.fb(),
        &ConcatenationOptionsArgs {
            axis: op.axis as i32,
            fused_activation_function: ActivationFunctionType::NONE,
        },
    );
    let inputs = node.inputs.iter().map(|outlet| builder.outlets_to_tensors[outlet]).collect_vec();
    let output = builder.outlets_to_tensors[&node.id.into()];
    builder.write_op_with_options(
        &inputs,
        &[output],
        BuiltinOp::new(2, 1, BuiltinOperator::CONCATENATION, BuiltinOptions::ConcatenationOptions),
        options.as_union_value(),
    )
}

fn ser_downsample(
    builder: &mut SubgraphBuilder,
    model: &TypedModel,
    node: &TypedNode,
    op: &Downsample,
) -> TractResult<()> {
    let input_fact = model.outlet_fact(node.inputs[0])?;
    let mut begins = tvec!(0i32; input_fact.rank());
    let mut ends = input_fact
        .shape
        .as_concrete()
        .context("Can not serialize symbolic dims to tflite")?
        .iter()
        .map(|d| *d as i32)
        .collect::<TVec<_>>();
    let mut strides = tvec!(1; input_fact.rank());
    strides[op.axis] = op.stride as i32;
    if op.modulo > 0 {
        begins[op.axis] = op.modulo as i32;
    } else if op.stride < 0 {
        begins[op.axis] = -1;
        ends[op.axis] = 0;
    }
    let mut inputs = tvec!(builder.outlets_to_tensors[&node.inputs[0]]);
    inputs.push(
        builder
            .write_fact(format!("{}.begins", node.name), TypedFact::try_from(tensor1(&begins))?)?,
    );
    inputs.push(
        builder.write_fact(format!("{}.ends", node.name), TypedFact::try_from(tensor1(&ends))?)?,
    );
    inputs.push(
        builder.write_fact(
            format!("{}.strides", node.name),
            TypedFact::try_from(tensor1(&strides))?,
        )?,
    );
    let output = builder.outlets_to_tensors[&OutletId::new(node.id, 0)];
    let options = StridedSliceOptions::create(
        builder.fb(),
        &StridedSliceOptionsArgs {
            begin_mask: 0,
            end_mask: 1 << op.axis,
            ellipsis_mask: 0,
            new_axis_mask: 0,
            shrink_axis_mask: 0,
        },
    );
    builder.write_op_with_options(
        &inputs,
        &[output],
        BuiltinOp::new(45, 1, BuiltinOperator::STRIDED_SLICE, BuiltinOptions::StridedSliceOptions),
        options.as_union_value(),
    )
}

/// GATHER_ND has no batch axes, does not count negative indices from the end, and its kernel
/// has no f64 or unsigned 16 to 64 bits variant. Indices are i16, i32 or i64.
fn ser_gather_nd(
    builder: &mut SubgraphBuilder,
    model: &TypedModel,
    node: &TypedNode,
    op: &GatherNd,
) -> TractResult<()> {
    ensure!(op.batch_dims == 0, "tflite GATHER_ND has no batch axes");
    let dt = model.outlet_fact(node.inputs[0])?.datum_type.unquantized();
    ensure!(
        ![DatumType::F64, DatumType::U16, DatumType::U32, DatumType::U64].contains(&dt),
        "tflite GATHER_ND has no {dt:?} kernel"
    );
    let indices = model.outlet_fact(node.inputs[1])?;
    ensure!(
        [DatumType::I16, DatumType::I32, DatumType::I64].contains(&indices.datum_type),
        "tflite GATHER_ND has no kernel for {:?} indices",
        indices.datum_type
    );
    if let Some(indices) = &indices.konst {
        let indices = indices.cast_to::<i64>()?;
        ensure!(
            indices.try_as_plain_ram()?.as_slice::<i64>()?.iter().all(|ix| *ix >= 0),
            "tflite GATHER_ND does not accept negative indices"
        );
    }
    let inputs = builder.map_outlets(model, &node.inputs)?;
    let output = builder.map_outlet(model, node.id.into())?;
    let options = GatherNdOptions::create(builder.fb(), &GatherNdOptionsArgs {});
    builder.write_op_with_options(
        &inputs,
        &[output],
        BuiltinOp::new(107, 1, BuiltinOperator::GATHER_ND, BuiltinOptions::GatherNdOptions),
        options.as_union_value(),
    )
}

fn ser_slice(
    builder: &mut SubgraphBuilder,
    model: &TypedModel,
    node: &TypedNode,
    op: &Slice,
) -> TractResult<()> {
    let input_fact = model.outlet_fact(node.inputs[0])?;
    let mut begins = tvec!(0i32; input_fact.rank());
    let mut sizes = input_fact
        .shape
        .as_concrete()
        .context("Can not serialize symbolic dims to tflite")?
        .iter()
        .map(|d| *d as i32)
        .collect::<TVec<_>>();
    let begin = op.start.as_i64().context("Can not serialize symbolic dims to tflite")? as i32;
    let end = op.end.as_i64().context("Can not serialize symbolic dims to tflite")? as i32;
    begins[op.axis] = begin;
    sizes[op.axis] = end - begin;
    let begins = tensor1(&begins);
    let sizes = tensor1(&sizes);
    let mut inputs = tvec!(builder.outlets_to_tensors[&node.inputs[0]]);
    inputs.push(builder.write_fact(format!("{}.begins", node.name), TypedFact::try_from(begins)?)?);
    inputs.push(builder.write_fact(format!("{}.sizes", node.name), TypedFact::try_from(sizes)?)?);
    let output = builder.outlets_to_tensors[&OutletId::new(node.id, 0)];
    let options = SliceOptions::create(builder.fb(), &SliceOptionsArgs {});
    builder.write_op_with_options(
        &inputs,
        &[output],
        BuiltinOp::new(65, 1, BuiltinOperator::SLICE, BuiltinOptions::SliceOptions),
        options.as_union_value(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gather_nd(
        batch_dims: usize,
        input: &Tensor,
        indices: &Tensor,
        const_indices: bool,
    ) -> TractResult<Vec<u8>> {
        let mut model = TypedModel::default();
        let x = model.add_source("x", input.datum_type().fact(input.shape()))?;
        let ix = if const_indices {
            model.add_const("ix", indices.clone())?
        } else {
            model.add_source("ix", indices.datum_type().fact(indices.shape()))?
        };
        let output = model.wire_node("gather", GatherNd::new(batch_dims), &[x, ix])?;
        model.select_output_outlets(&output)?;
        let mut buf = vec![];
        crate::tflite().write(&model, &mut buf)?;
        Ok(buf)
    }

    #[test]
    fn gather_nd_survives_a_tflite_round_trip() -> TractResult<()> {
        let x = tensor3(&[[[0f32, 1., 2.], [3., 4., 5.]], [[6., 7., 8.], [9., 10., 11.]]]);
        for (indices, expected) in [
            (tensor2(&[[1i32, 0, 2], [0, 1, 1]]), tensor1(&[8f32, 4.])),
            (tensor2(&[[1i64, 1], [0, 0]]), tensor2(&[[9f32, 10., 11.], [0., 1., 2.]])),
            (tensor3(&[[[0i32, 1]], [[1, 0]]]), tensor3(&[[[3f32, 4., 5.]], [[6., 7., 8.]]])),
            (tensor1(&[1i32]), tensor2(&[[6f32, 7., 8.], [9., 10., 11.]])),
        ] {
            for const_indices in [false, true] {
                let buf = gather_nd(0, &x, &indices, const_indices)?;
                let model = crate::tflite().model_for_read(&mut &*buf)?;
                for model in [model.clone(), model.into_optimized()?] {
                    let mut inputs = tvec!(x.clone().into_tvalue());
                    if !const_indices {
                        inputs.push(indices.clone().into_tvalue());
                    }
                    let output = model.into_runnable()?.run(inputs)?;
                    assert_eq!(*output[0], expected);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn gather_nd_refuses_what_tflite_can_not_express() {
        let x = tensor2(&[[0f32, 1.], [2., 3.]]);
        assert!(gather_nd(1, &x, &tensor2(&[[1i32], [0]]), true).is_err());
        assert!(gather_nd(0, &x, &tensor2(&[[-1i32, 0]]), true).is_err());
        for const_indices in [false, true] {
            assert!(gather_nd(0, &x, &tensor2(&[[1i8]]), const_indices).is_err());
            assert!(gather_nd(0, &x, &tensor2(&[[1u8]]), const_indices).is_err());
            assert!(gather_nd(0, &x, &tensor2(&[[1i16]]), const_indices).is_ok());
        }
        let x = tensor2(&[[0f64, 1.], [2., 3.]]);
        assert!(gather_nd(0, &x, &tensor2(&[[1i32, 0]]), true).is_err());
    }
}
