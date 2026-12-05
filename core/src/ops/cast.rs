use crate::internal::*;
use crate::ops::array::MultiBroadcastTo;
use tract_data::half::slice::HalfFloatSliceExt;
use tract_linalg::multithread::par_chunks_mut;

pub fn cast(to: DatumType) -> Cast {
    Cast { to }
}

pub fn wire_cast(
    prefix: impl AsRef<str>,
    target: &mut TypedModel,
    inputs: &[OutletId],
    operating_datum_type: DatumType,
) -> TractResult<TVec<OutletId>> {
    let prefix = prefix.as_ref();
    let mut wires = tvec!();
    for mut wire in inputs.iter().copied() {
        if target.outlet_fact(wire)?.datum_type != operating_datum_type {
            wire = target.wire_node(
                target.unique_name(format!("{prefix}.cast")),
                crate::ops::cast::cast(operating_datum_type),
                &[wire],
            )?[0];
        }
        wires.push(wire);
    }
    Ok(wires)
}

/// Evaluates a BF16 op through its F32 implementation. `eval` receives the type it must
/// produce: F32 in place of a BF16 `out_dt`, any other type unchanged (comparisons stay
/// bool). A BF16 result is rounded once, from the F32 output.
pub(crate) fn eval_bf16_through_f32(
    out_dt: DatumType,
    eval: impl FnOnce(DatumType) -> TractResult<Tensor>,
) -> TractResult<Tensor> {
    if out_dt == DatumType::BF16 {
        Ok(eval(DatumType::F32)?.cast_to::<bf16>()?.into_owned())
    } else {
        eval(out_dt)
    }
}

/// Evaluates an op whose output type follows its bf16 inputs through its f32 implementation:
/// bf16 inputs are widened to f32 and f32 outputs rounded back to bf16 once.
pub(crate) fn eval_op_bf16_through_f32(
    inputs: TVec<TValue>,
    eval: impl FnOnce(TVec<TValue>) -> TractResult<TVec<TValue>>,
) -> TractResult<TVec<TValue>> {
    let inputs = inputs
        .into_iter()
        .map(|t| {
            if t.datum_type() == DatumType::BF16 {
                Ok(t.cast_to::<f32>()?.into_owned().into_tvalue())
            } else {
                Ok(t)
            }
        })
        .collect::<TractResult<TVec<_>>>()?;
    eval(inputs)?
        .into_iter()
        .map(|t| {
            if t.datum_type() == DatumType::F32 {
                Ok(t.cast_to::<bf16>()?.into_owned().into_tvalue())
            } else {
                Ok(t)
            }
        })
        .collect()
}

/// Replaces `node` by `f32_op` on f32 copies of its bf16 inputs: the codegen route for ops
/// with no bf16 kernel. Inputs flagged in `keep_bf16` are wired as they are, for an `f32_op`
/// that reads them in bf16 itself. A bf16 output is rounded back once; an output declared in
/// another type (f32 accumulation of bf16 operands) is left as `f32_op` produces it.
pub(crate) fn wire_bf16_through_f32(
    model: &TypedModel,
    node: &TypedNode,
    f32_op: impl Into<Box<dyn TypedOp>>,
    keep_bf16: &[bool],
) -> TractResult<TypedModelPatch> {
    let mut patch = TypedModelPatch::new("bf16 through f32");
    let mut inputs = patch.taps(model, &node.inputs)?;
    for (ix, input) in inputs.iter_mut().enumerate() {
        if patch.outlet_fact(*input)?.datum_type == DatumType::BF16
            && !keep_bf16.get(ix).copied().unwrap_or(false)
        {
            *input = patch.wire_node(
                format!("{}.input_{ix}_as_f32", node.name),
                cast(f32::datum_type()),
                &[*input],
            )?[0];
        }
    }
    let output_dt = model.outlet_fact(node.id.into())?.datum_type;
    let mut output = patch.wire_node(format!("{}.f32", node.name), f32_op, &inputs)?[0];
    if output_dt == DatumType::BF16 {
        output = patch.wire_node(&node.name, cast(DatumType::BF16), &[output])?[0];
    }
    patch.shunt_outside(model, node.id.into(), output)?;
    Ok(patch)
}

#[derive(Debug, Clone, new, Hash, PartialEq, Eq)]
pub struct Cast {
    pub to: DatumType,
}

impl Op for Cast {
    fn name(&self) -> StaticName {
        "Cast".into()
    }

    op_as_typed_op!();
}

impl EvalOp for Cast {
    op_out_of_plan!();

    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let input = args_1!(inputs);
        if input.datum_type() == self.to {
            Ok(tvec!(input))
        } else if let Some(output) = par_half_cast(&input, self.to)? {
            Ok(tvec!(output.into_tvalue()))
        } else if input.datum_type() == TDim::datum_type() {
            let mut tmp = Tensor::zero_dt(i64::datum_type(), input.shape())?;
            let input_plain = input.try_as_plain_ram()?;
            let mut tmp_plain = tmp.try_as_plain_ram_mut()?;
            for (dim, i) in tract_itertools::izip!(
                input_plain.as_slice::<TDim>()?,
                tmp_plain.as_slice_mut::<i64>()?
            ) {
                *i = dim.eval(ctx.symbols).to_i64()?
            }
            Ok(tvec!(tmp.cast_to_dt(self.to)?.into_owned().into_tvalue()))
        } else {
            Ok(tvec!(input.cast_to_dt(self.to)?.into_owned().into_tvalue()))
        }
    }
}

/// An f16 to f32 or f32 to f16 cast, converted with the half slice conversions
/// across the executor's threads; `None` for any other pair of types.
pub(crate) fn par_half_cast(input: &Tensor, to: DatumType) -> TractResult<Option<Tensor>> {
    let from = input.datum_type();
    if !matches!((from, to), (DatumType::F16, DatumType::F32) | (DatumType::F32, DatumType::F16)) {
        return Ok(None);
    }
    let Ok(src) = input.try_as_plain_ram() else { return Ok(None) };
    let len = input.len();
    let mut output = Tensor::zero_dt(to, input.shape())?;
    {
        let mut dst = output.try_as_plain_ram_mut()?;
        if from == DatumType::F16 {
            let src = src.as_slice::<f16>()?;
            par_chunks_mut(dst.as_slice_mut::<f32>()?, 1, len, |first, chunk| {
                src[first..][..chunk.len()].convert_to_f32_slice(chunk);
                Ok(())
            })?;
        } else {
            let src = src.as_slice::<f32>()?;
            par_chunks_mut(dst.as_slice_mut::<f16>()?, 1, len, |first, chunk| {
                chunk.convert_from_f32_slice(&src[first..][..chunk.len()]);
                Ok(())
            })?;
        }
    }
    Ok(Some(output))
}

impl TypedOp for Cast {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        let mut fact = self.to.fact(inputs[0].shape.clone());
        fact.uniform_tdim = inputs[0].uniform_tdim.clone();
        if fact.uniform_tdim.is_none() {
            // a symbolic scalar konst or uniform keeps its value as metadata:
            // the concrete cast cannot evaluate it, but downstream consumers
            // (a Range limit, say) can still reason about it
            for t in
                [inputs[0].uniform.as_deref(), inputs[0].konst.as_deref()].into_iter().flatten()
            {
                if t.datum_type() == TDim::datum_type() && t.volume() == 1 {
                    fact.uniform_tdim = Some(
                        t.try_as_plain_ram()?.to_scalar::<TDim>()?.eval(&SymbolValues::default()),
                    );
                    break;
                }
            }
        }
        if let Some(u) = &inputs[0].uniform
            && let Ok(cast_u) = u.cast_to_dt(self.to)
        {
            fact.uniform = Some(std::sync::Arc::new(cast_u.into_owned()));
        }
        Ok(tvec!(fact))
    }

    fn input_roi(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TVec<Option<TDim>>>> {
        crate::optim::propagate_roi::bubble_roi(model, node)
    }

    fn declutter(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        if model.outlet_fact(node.inputs[0])?.datum_type == self.to {
            return TypedModelPatch::shunt_one_op(model, node);
        }
        // linear_prec (fan-in=1, fan-out=1) rather than single_prec: swapping
        // through a fan-out predecessor clones it, and the clone breaks
        // downstream pattern detectors (e.g. Square+Reduce<Sum>+Mul fusion into
        // Reduce<MeanOfSquares>, which then feeds RmsNorm detection).
        //
        // AxisOp is intentionally NOT in the predicate: pulling Cast above an
        // AxisOp (Reshape/Move/Add/Rm) prevents the CUDA conversion from
        // fusing the post-AxisOp Cast into the downstream GEMM-class kernel,
        // leaving ~64 standalone CudaCast ops on OpenELM-270M (TG128 -4%).
        if let Some(prec) = model.linear_prec(node.id)?
            && (prec.op_is::<IntoShape>() || prec.op_is::<MultiBroadcastTo>())
        {
            let mut patch = TypedModelPatch::default();
            let mut wire = tvec!(patch.tap_model(model, prec.inputs[0])?);
            wire = patch.wire_node(&node.name, &node.op, &wire)?;
            wire = patch.wire_node(&prec.name, &prec.op, &wire)?;
            patch.shunt_outside(model, node.id.into(), wire[0])?;
            return Ok(Some(patch));
        }
        Ok(None)
    }

    fn axes_mapping(
        &self,
        inputs: &[&TypedFact],
        outputs: &[&TypedFact],
    ) -> TractResult<AxesMapping> {
        AxesMapping::natural(inputs, outputs)
    }

    fn change_axes(
        &self,
        model: &TypedModel,
        node: &TypedNode,
        _io: InOut,
        change: &AxisOp,
    ) -> TractResult<Option<AxisChangeConsequence>> {
        Ok(Some(AxisChangeConsequence::new(model, node, None, change)))
    }

    fn slice(
        &self,
        patch: &mut TypedModelPatch,
        _model: &TypedModel,
        node: &TypedNode,
        _prefix: &str,
        inputs: &[OutletId],
        _output_axis: usize,
        _start: &TDim,
        _end: &TDim,
    ) -> TractResult<Option<TVec<OutletId>>> {
        patch.wire_node(&node.name, &node.op, inputs).map(Some)
    }

    as_op!();
}
