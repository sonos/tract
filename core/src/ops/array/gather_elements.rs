use crate::internal::*;
use crate::ops::array::{MultiBroadcastTo, Slice, TypedConcat};
use crate::ops::binary::TypedBinOp;
use crate::ops::cast::Cast;
use crate::ops::change_axes::AxisOp;
use crate::ops::element_wise::ElementWiseOp;
use crate::ops::identity::Identity;
use crate::ops::konst::Const;
use crate::ops::math::{Add, Max, Min, Mul, Neg, Sub};
use ndarray::*;
use tract_linalg::multithread::par_chunks_mut;

/// For every coordinate of `indices`, reads `data` at that same coordinate with
/// `axis` replaced by the index value found there. The output has `indices`'
/// shape. A negative index counts from the end of `axis`. `data` and `indices`
/// must have the same rank; off `axis`, `indices` may be smaller than `data`.
#[derive(Debug, Clone, new, Hash, PartialEq, Eq)]
pub struct GatherElements {
    pub axis: usize,
}

impl Op for GatherElements {
    fn name(&self) -> StaticName {
        "GatherElements".into()
    }

    op_as_typed_op!();
}

impl GatherElements {
    /// Gathers when `axis` is the last one and the leading dimensions of both
    /// operands are identical. Every leading coordinate then addresses one whole
    /// row of both operands, so the op is a flat per-row lookup and none of the
    /// per-element dynamic-rank stride arithmetic of the generic path is needed.
    /// `Ok(None)` means the operands do not qualify and the caller must use the
    /// generic path.
    ///
    /// Index resolution is identical to the generic path, but an out-of-range
    /// index is reported as an error instead of panicking inside `ndarray`.
    fn eval_contiguous_last_axis<T: Datum>(
        &self,
        data: &ArrayViewD<T>,
        indices: &ArrayViewD<i64>,
    ) -> TractResult<Option<ArrayD<T>>> {
        let rank = data.ndim();
        let Some(last_axis) = rank.checked_sub(1) else { return Ok(None) };
        if self.axis != last_axis
            || indices.ndim() != rank
            || data.shape()[..last_axis] != indices.shape()[..last_axis]
        {
            return Ok(None);
        }
        // Both views come from a plain tract tensor, so they are contiguous and
        // this never declines; it is handled rather than asserted.
        let (Some(data_slice), Some(index_slice)) = (data.as_slice(), indices.as_slice()) else {
            return Ok(None);
        };
        let row_len = data.shape()[last_axis];
        let gathered_len = indices.shape()[last_axis];
        let mut output = vec![T::default(); indices.len()];
        if !indices.is_empty() {
            par_chunks_mut(&mut output, gathered_len, indices.len(), |first_row, chunk| {
                for (ix, out_row) in chunk.chunks_exact_mut(gathered_len).enumerate() {
                    let row = first_row + ix;
                    let data_row = &data_slice[row * row_len..][..row_len];
                    let index_row = &index_slice[row * gathered_len..][..gathered_len];
                    for (out, &index) in out_row.iter_mut().zip(index_row) {
                        let resolved = if index < 0 { index + row_len as i64 } else { index };
                        *out = usize::try_from(resolved)
                            .ok()
                            .and_then(|resolved| data_row.get(resolved))
                            .with_context(|| {
                                format!(
                                    "Invalid GatherElements index {index} in row {row} on axis of len {row_len}"
                                )
                            })?
                            .clone();
                    }
                }
                Ok(())
            })?;
        }
        Ok(Some(ArrayD::from_shape_vec(indices.shape(), output)?))
    }

    unsafe fn eval_t<T: Datum>(
        &self,
        data: TValue,
        indices: &ArrayViewD<i64>,
    ) -> TractResult<TValue> {
        let data_plain = data.try_as_plain_ram()?;
        let data_view = unsafe { data_plain.to_array_view_unchecked::<T>() };
        let output = match self.eval_contiguous_last_axis::<T>(&data_view, indices)? {
            Some(output) => output,
            None => ArrayD::<T>::from_shape_fn(indices.shape(), |mut coords| {
                let index = indices[&coords];
                coords[self.axis] =
                    if index < 0 { index + data_view.shape()[self.axis] as i64 } else { index }
                        as usize;
                data_view[coords].clone()
            }),
        };
        let mut tensor = output.into_tensor();
        unsafe { tensor.set_datum_type(data.datum_type()) };
        Ok(tensor.into_tvalue())
    }
}

impl TypedOp for GatherElements {
    as_op!();

    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(
            inputs[0].rank() == inputs[1].rank(),
            "GatherElements data and indices must have the same rank, got {} and {}",
            inputs[0].rank(),
            inputs[1].rank()
        );
        ensure!(
            self.axis < inputs[0].rank(),
            "GatherElements axis {} is out of range for rank {}",
            self.axis,
            inputs[0].rank()
        );
        Ok(tvec!(inputs[0].datum_type.fact(&*inputs[1].shape)))
    }

    /// Computes TDim indices in i64. The ONNX loader makes a TDim of every integer cast, as it may
    /// end up in a shape, but a TDim is slow to compute with, and a device does not hold any.
    fn declutter(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        rule_if!(model.outlet_fact(node.inputs[1])?.datum_type.is_tdim());
        let mut patch = TypedModelPatch::new("indices in i64");
        let data = patch.tap_model(model, node.inputs[0])?;
        let indices = i64_twin(model, &mut patch, node.inputs[1], &mut HashMap::new())?;
        let gathered = patch.wire_node(&node.name, self.clone(), &[data, indices])?[0];
        patch.shunt_outside(model, node.id.into(), gathered)?;
        Ok(Some(patch))
    }

    /// Reads the indices before the broadcast that would copy them.
    fn codegen(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        let copies = model.node(node.inputs[1].node);
        rule_if!(copies.op_is::<MultiBroadcastTo>());
        let data = model.outlet_fact(node.inputs[0])?;
        rule_if!(data.datum_type.is_number());
        rule_if!(!data.datum_type.is_quantized());
        let shape = model.outlet_fact(node.inputs[1])?.shape.clone();
        let indices = &model.outlet_fact(copies.inputs[0])?.shape;
        let last = data.rank() - 1;
        rule_if!(self.axis == last);
        rule_if!(data.shape[..last] == shape[..last]);
        rule_if!(indices.rank() == data.rank());
        rule_if!(indices[last] == shape[last]);
        let op = OptGatherElements { shape, transposed: false };
        TypedModelPatch::replace_single_op(model, node, &[node.inputs[0], copies.inputs[0]], op)
            .map(Some)
    }
}

/// A [`GatherElements`] on the last axis, of indices which broadcast to `shape`, that of the
/// output, on the other axes. The two last axes of the output are swapped if `transposed`.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct OptGatherElements {
    pub shape: ShapeFact,
    pub transposed: bool,
}

impl Op for OptGatherElements {
    fn name(&self) -> StaticName {
        "OptGatherElements".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(if self.transposed { vec!["transposed".to_string()] } else { vec![] })
    }

    op_as_typed_op!();
}

impl OptGatherElements {
    fn eval_t<T: Datum + Copy>(
        &self,
        data: &Tensor,
        indices: &Tensor,
        shape: &[usize],
        output: &mut Tensor,
    ) -> TractResult<()> {
        const BLOCK: usize = 16;
        let last = shape.len() - 1;
        let (data_len, row_len) = (data.shape()[last], shape[last]);
        let index_shape = &indices.shape()[..last];
        let indices = resolve_indices(indices, data_len)?;
        let index_rows = Array1::from_iter(0..index_shape.iter().product());
        let index_rows = index_rows.to_shape(index_shape)?;
        let index_rows =
            index_rows.broadcast(&shape[..last]).context("Indices do not broadcast")?;
        let data = data.try_as_plain_ram()?.as_slice::<T>()?;
        let mut output = output.try_as_plain_ram_mut()?;
        let output = output.as_slice_mut::<T>()?;
        let len = output.len();
        let rows: Vec<(&[T], &[u32])> = data
            .chunks_exact(data_len)
            .zip(&index_rows)
            .map(|(data, &row)| (data, &indices[row * row_len..][..row_len]))
            .collect();
        if self.transposed {
            let height = shape[last - 1];
            par_chunks_mut(output, height, len, |mut first, mut chunk| {
                while !chunk.is_empty() {
                    let (matrix, column) = (first / row_len, first % row_len);
                    let columns = (row_len - column).min(chunk.len() / height);
                    let (now, later) = chunk.split_at_mut(columns * height);
                    for (block, rows) in rows[matrix * height..][..height].chunks(BLOCK).enumerate()
                    {
                        for (column, out) in (column..).zip(now.chunks_exact_mut(height)) {
                            for (out, (data, indices)) in out[block * BLOCK..].iter_mut().zip(rows)
                            {
                                *out = data[indices[column] as usize];
                            }
                        }
                    }
                    first += columns;
                    chunk = later;
                }
                Ok(())
            })
        } else {
            par_chunks_mut(output, row_len, len, |first, chunk| {
                for (out, (data, indices)) in chunk.chunks_exact_mut(row_len).zip(&rows[first..]) {
                    for (out, &ix) in out.iter_mut().zip(*indices) {
                        *out = data[ix as usize];
                    }
                }
                Ok(())
            })
        }
    }
}

/// The indices of a [`GatherElements`] on an axis of `len` elements, counted from its start.
fn resolve_indices(indices: &Tensor, len: usize) -> TractResult<Vec<u32>> {
    ensure!(len <= u32::MAX as usize, "GatherElements axis is too long: {len}");
    let indices = indices.cast_to::<i64>()?;
    let indices = indices.try_as_plain_ram()?.as_slice::<i64>()?;
    let end = len as i64;
    let in_range = indices.iter().fold(true, |ok, &ix| ok & (ix >= -end) & (ix < end));
    ensure!(in_range, "Invalid GatherElements index on axis of len {len}");
    Ok(indices.iter().map(|&ix| if ix < 0 { ix + end } else { ix } as u32).collect())
}

impl EvalOp for OptGatherElements {
    op_out_of_plan!();

    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let (data, indices) = args_2!(inputs);
        let shape = self.shape.eval_to_usize(ctx.symbols)?;
        let mut output_shape = shape.clone().into_owned();
        if self.transposed {
            output_shape.swap(shape.len() - 2, shape.len() - 1);
        }
        let mut output = Tensor::zero_dt(data.datum_type(), &output_shape)?;
        if output.len() > 0 {
            dispatch_numbers!(Self::eval_t(data.datum_type())(
                self,
                &data,
                &indices,
                &shape,
                &mut output
            ))?;
        }
        Ok(tvec!(output.into_tvalue()))
    }
}

impl TypedOp for OptGatherElements {
    as_op!();

    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        let mut shape = self.shape.to_tvec();
        if self.transposed {
            let rank = shape.len();
            shape.swap(rank - 2, rank - 1);
        }
        Ok(tvec!(inputs[0].datum_type.fact(shape)))
    }

    fn set_symbols(
        &self,
        _source: &TypedModel,
        node: &TypedNode,
        target: &mut TypedModel,
        mapping: &HashMap<OutletId, OutletId>,
        subs: &HashMap<Symbol, TDim>,
    ) -> TractResult<TVec<OutletId>> {
        let inputs: TVec<_> = node.inputs.iter().map(|i| mapping[i]).collect();
        let shape: TVec<_> =
            self.shape.iter().map(|d| d.substitute_all(subs)).collect::<TractResult<_>>()?;
        target.wire_node(&node.name, Self { shape: shape.into(), ..self.clone() }, &inputs)
    }

    /// Writes the output transposed rather than transpose it after.
    fn fuse(&self, model: &TypedModel, node: &TypedNode) -> TractResult<Option<TypedModelPatch>> {
        rule_if!(!self.transposed);
        rule_if!(self.shape.rank() > 1);
        rule_if!(!model.output_outlets()?.contains(&node.id.into()));
        rule_if_some!(succ = model.single_succ(node.id)?);
        rule_if_some!(axis_op = succ.op_as::<AxisOp>());
        let last = self.shape.rank() - 1;
        rule_if!(axis_op.canonical() == AxisOp::Move(last - 1, last).canonical());
        let op = OptGatherElements { transposed: true, ..self.clone() };
        TypedModelPatch::fuse_with_next(model, node, op).map(Some)
    }
}

/// Wires the TDim computation behind `outlet` again in i64, from the first values that are not
/// TDim. A step this does not know is computed as it is, then cast.
fn i64_twin(
    model: &TypedModel,
    patch: &mut TypedModelPatch,
    outlet: OutletId,
    wired: &mut HashMap<OutletId, OutletId>,
) -> TractResult<OutletId> {
    if let Some(wire) = wired.get(&outlet) {
        return Ok(*wire);
    }
    let node = model.node(outlet.node);
    let fact = model.outlet_fact(outlet)?;
    let cast = Cast::new(i64::datum_type());
    let wire = if let Some(konst) = fact.konst.as_ref().and_then(|k| k.cast_to::<i64>().ok()) {
        let konst = Const::new(konst.into_owned().into_arc_tensor())?;
        wire_once(model, patch, outlet, Box::new(konst), &[])?
    } else if node.op_is::<Cast>() && !model.outlet_fact(node.inputs[0])?.datum_type.is_tdim() {
        let input = patch.tap_model(model, node.inputs[0])?;
        if patch.outlet_fact(input)?.datum_type == i64::datum_type() {
            input
        } else {
            wire_once(model, patch, outlet, Box::new(cast), &[input])?
        }
    } else if is_the_same_in_i64(node)
        && model.node_input_facts(node.id)?.iter().all(|f| f.datum_type.is_tdim())
    {
        let inputs = node
            .inputs
            .iter()
            .map(|i| i64_twin(model, patch, *i, wired))
            .collect::<TractResult<TVec<_>>>()?;
        wire_once(model, patch, outlet, node.op.clone(), &inputs)?
    } else {
        let input = patch.tap_model(model, outlet)?;
        wire_once(model, patch, outlet, Box::new(cast), &[input])?
    };
    wired.insert(outlet, wire);
    Ok(wire)
}

/// Wires the i64 twin of `outlet`, or taps the node of the model that already computes it: the
/// gathers of a model often read the same indices.
fn wire_once(
    model: &TypedModel,
    patch: &mut TypedModelPatch,
    outlet: OutletId,
    op: Box<dyn TypedOp>,
    inputs: &[OutletId],
) -> TractResult<OutletId> {
    let tapped: Option<TVec<OutletId>> =
        inputs.iter().map(|i| patch.taps.get(i).copied()).collect();
    let same = tapped
        .and_then(|inputs| model.nodes.iter().find(|n| n.inputs[..] == inputs[..] && n.op == op));
    if let Some(same) = same {
        return patch.tap_model(model, same.id.into());
    }
    let name = format!("{}.{}.i64", model.node(outlet.node).name, outlet.slot);
    let name = model.unique_name(name).into_owned();
    Ok(patch.wire_node(name, op, inputs)?[0])
}

fn is_the_same_in_i64(node: &TypedNode) -> bool {
    if let Some(op) = node.op_as::<TypedBinOp>() {
        op.1.is_none()
            && (op.0.is::<Add>()
                || op.0.is::<Sub>()
                || op.0.is::<Mul>()
                || op.0.is::<Max>()
                || op.0.is::<Min>())
    } else if let Some(op) = node.op_as::<ElementWiseOp>() {
        op.1.is_none() && op.0.is::<Neg>()
    } else {
        node.op_is::<Identity>()
            || node.op_is::<AxisOp>()
            || node.op_is::<MultiBroadcastTo>()
            || node.op_is::<Slice>()
            || node.op_is::<TypedConcat>()
    }
}

impl EvalOp for GatherElements {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let (data, indices) = args_2!(inputs);
        let indices = indices.cast_to::<i64>()?;
        let indices = indices.to_plain_array_view::<i64>()?;
        unsafe {
            Ok(tvec!(dispatch_datum_by_size!(Self::eval_t(data.datum_type())(
                self, data, &indices
            ))?))
        }
    }
}

/// The out-of-range branches are only reachable on the contiguous last-axis path
/// (the generic path panics inside `ndarray` instead), so they cannot be covered
/// by the output-comparing `suite-unit` cases.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::math::{add, max, min, neg};

    fn gather(data_shape: &[usize], indices: &[i64]) -> TractResult<TValue> {
        let len = data_shape.iter().product::<usize>();
        let data = Tensor::from_shape(data_shape, &(0..len).map(|i| i as f32).collect::<Vec<_>>())?;
        let indices = Tensor::from_shape(&[1, indices.len()], indices)?;
        let mut outputs = GatherElements::new(data_shape.len() - 1)
            .eval(&EvalContext::out_of_plan(), tvec!(data.into_tvalue(), indices.into_tvalue()))?;
        Ok(outputs.remove(0))
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn last_axis_across_threads_matches_serial() -> TractResult<()> {
        let data: Vec<f32> = (0..12 * 90 * 50).map(|i| i as f32).collect();
        let indices: Vec<i64> = (0..12 * 90 * 100).map(|i| i * 7 % 100 - 50).collect();
        let data = Tensor::from_shape(&[12, 90, 50], &data)?.into_tvalue();
        let indices = Tensor::from_shape(&[12, 90, 100], &indices)?.into_tvalue();
        let eval = || {
            GatherElements::new(2)
                .eval(&EvalContext::out_of_plan(), tvec!(data.clone(), indices.clone()))
        };
        let expected = eval()?;
        let pool = tract_linalg::multithread::Executor::multithread(4);
        assert_eq!(tract_linalg::multithread::multithread_tract_scope(pool, eval)?, expected);
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn broadcast_indices_across_threads_match_serial() -> TractResult<()> {
        let data: Vec<f32> = (0..12 * 90 * 50).map(|i| i as f32).collect();
        let indices: Vec<i64> = (0..90 * 100).map(|i| i * 7 % 100 - 50).collect();
        let data = Tensor::from_shape(&[12, 90, 50], &data)?.into_tvalue();
        let indices = Tensor::from_shape(&[1, 90, 100], &indices)?.into_tvalue();
        for transposed in [false, true] {
            let op = OptGatherElements { shape: [12usize, 90, 100].into(), transposed };
            let eval =
                || op.eval(&EvalContext::out_of_plan(), tvec!(data.clone(), indices.clone()));
            let expected = eval()?;
            let pool = tract_linalg::multithread::Executor::multithread(4);
            assert_eq!(tract_linalg::multithread::multithread_tract_scope(pool, eval)?, expected);
        }
        Ok(())
    }

    #[test]
    fn last_axis_resolves_negative_indices() {
        let output = gather(&[1, 4], &[-1, 0, -4, 2]).unwrap();
        assert_eq!(output.try_as_plain_ram().unwrap().as_slice::<f32>().unwrap(), [3., 0., 0., 2.]);
    }

    #[test]
    fn last_axis_rejects_index_past_the_end() {
        assert!(gather(&[1, 4], &[0, 4]).is_err());
    }

    #[test]
    fn last_axis_rejects_index_before_the_start() {
        assert!(gather(&[1, 4], &[0, -5]).is_err());
    }

    #[test]
    fn last_axis_rejects_any_index_into_an_empty_axis() {
        assert!(gather(&[1, 0], &[0]).is_err());
    }

    /// The relative positions of an attention: bucketed in float, cast by the ONNX loader to
    /// TDim, then clipped and broadcast over the heads.
    #[test]
    fn relative_positions_are_computed_in_i64() -> TractResult<()> {
        let mut model = TypedModel::default();
        let s = model.symbols.sym("S");
        let scores = model.add_source("scores", f32::fact(dims!(3, s, 8)))?;
        let buckets = model.add_source("buckets", f32::fact(dims!(s, s)))?;
        let tdim = model.wire_node("cast", Cast::new(TDim::datum_type()), &[buckets])?;
        let ids = model.wire_node("heads", AxisOp::Add(0), &tdim)?[0];
        let same = model.wire_node("identity", Identity, &[ids])?;
        let opposite = model.wire_node("neg", neg(), &same)?[0];
        let konst = |model: &mut TypedModel, name: &str, v: i64| {
            model.add_const(name, tensor3(&[[[v.to_dim()]]]))
        };
        let shift = konst(&mut model, "shift", 4)?;
        let low = konst(&mut model, "low", 0)?;
        let high = konst(&mut model, "high", 7)?;
        let mut outputs = tvec!();
        for (ix, ids) in [(0, ids), (1, opposite), (2, ids)] {
            let name = |step: &str| format!("{step}.{ix}");
            let ids = model.wire_node(name("add"), add(), &[ids, shift])?[0];
            let ids = model.wire_node(name("max"), max(), &[ids, low])?[0];
            let ids = model.wire_node(name("min"), min(), &[ids, high])?[0];
            let shape = dims!(3, s, s);
            let ids = model.wire_node(name("expand"), MultiBroadcastTo { shape }, &[ids])?[0];
            for twice in 0..2 {
                let gather = format!("gather.{ix}.{twice}");
                outputs.push(model.wire_node(gather, GatherElements::new(2), &[scores, ids])?[0]);
            }
        }

        // A node that only has the name of a twin is not one.
        let decoy = model.wire_node("cast.0.i64", Cast::new(i64::datum_type()), &[scores])?[0];
        outputs.push(decoy);
        model.select_output_outlets(&outputs)?;

        let rewritten = model.clone().into_decluttered()?;
        assert!(
            rewritten.nodes.iter().all(|n| n.outputs.iter().all(|o| !o.fact.datum_type.is_tdim())),
            "{rewritten:#?}"
        );
        // The first and the last indices are the same.
        let expands = rewritten.nodes.iter().filter(|n| n.op_is::<MultiBroadcastTo>()).count();
        assert_eq!(expands, 2);

        let scores: Vec<f32> = (0..3 * 5 * 8).map(|i| i as f32).collect();
        let buckets: Vec<f32> = (0..5 * 5).map(|i| (i % 13) as f32 - 6.).collect();
        let inputs = tvec!(
            Tensor::from_shape(&[3, 5, 8], &scores)?.into_tvalue(),
            Tensor::from_shape(&[5, 5], &buckets)?.into_tvalue(),
        );
        let expected = model.into_runnable()?.run(inputs.clone())?;
        let found = rewritten.into_runnable()?.run(inputs)?;
        for (expected, found) in expected.iter().zip(found.iter()) {
            expected.close_enough(found, Approximation::Exact)?;
        }
        Ok(())
    }

    /// Indices that depend on the length only through a symbol are evaluated, then cast.
    #[test]
    fn a_symbolic_index_is_cast() -> TractResult<()> {
        let mut model = TypedModel::default();
        let s = model.symbols.sym("S");
        let data = model.add_source("data", f32::fact(dims!(s)))?;
        let last = model.add_const("last", tensor1(&[s.to_dim() - 1]))?;
        let output = model.wire_node("gather", GatherElements::new(0), &[data, last])?;
        model.select_output_outlets(&output)?;
        model.declutter()?;
        let gather = model.node_by_name("gather")?;
        assert_eq!(model.outlet_fact(gather.inputs[1])?.datum_type, i64::datum_type());
        let output = model.into_runnable()?.run(tvec!(tensor1(&[1f32, 2., 3.]).into_tvalue()))?;
        assert_eq!(*output[0], tensor1(&[3f32]));
        Ok(())
    }

    /// Indices shared by the heads of an attention, and transposed scores.
    #[test]
    fn indices_are_read_before_their_broadcast() -> TractResult<()> {
        for transposed in [false, true] {
            let mut model = TypedModel::default();
            let s = model.symbols.sym("S");
            let b = model.symbols.sym("B");
            let scores = model.add_source("scores", f32::fact(dims!(b, s, 8)))?;
            let ids = model.add_source("ids", i64::fact(dims!(1, s, 20)))?;
            let shape = dims!(b, s, 20);
            let ids = model.wire_node("expand", MultiBroadcastTo { shape }, &[ids])?[0];
            let mut output = model.wire_node("gather", GatherElements::new(2), &[scores, ids])?;
            if transposed {
                output = model.wire_node("transpose", AxisOp::Move(1, 2), &output)?;
            }
            model.select_output_outlets(&output)?;
            let optimized = model.clone().into_optimized()?;
            assert!(
                optimized.nodes.iter().all(|n| {
                    !n.op_is::<AxisOp>()
                        && !n.op_is::<MultiBroadcastTo>()
                        && !n.op_is::<GatherElements>()
                }),
                "{optimized}"
            );
            let five_rows = HashMap::from([(s, 5.to_dim())]);
            let five_rows = optimized.set_symbols(&five_rows)?.into_runnable()?;
            let (model, optimized) = (model.into_runnable()?, optimized.into_runnable()?);
            for (b, s) in [(0, 5), (3, 0), (3, 1), (1, 5), (3, 5), (3, 40)] {
                let scores: Vec<f32> = (0..b * s * 8).map(|i| i as f32).collect();
                let ids: Vec<i64> = (0..s as i64 * 20).map(|i| i * 7 % 16 - 8).collect();
                let inputs = tvec!(
                    Tensor::from_shape(&[b, s, 8], &scores)?.into_tvalue(),
                    Tensor::from_shape(&[1, s, 20], &ids)?.into_tvalue(),
                );
                let expected = model.run(inputs.clone())?;
                if s == 5 {
                    let found = five_rows.run(inputs.clone())?;
                    expected[0].close_enough(&found[0], Approximation::Exact)?;
                }
                expected[0].close_enough(&optimized.run(inputs)?[0], Approximation::Exact)?;
            }
            let scores = Tensor::zero::<f32>(&[3, 1, 8])?.into_tvalue();
            for wrong in [8, -9] {
                let ids = Tensor::from_shape(&[1, 1, 20], &[wrong; 20])?.into_tvalue();
                assert!(optimized.run(tvec!(scores.clone(), ids)).is_err());
            }
        }
        Ok(())
    }
}
