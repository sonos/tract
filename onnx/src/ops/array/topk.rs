use crate::model::ParsingContext;
use crate::pb::NodeProto;
use tract_hir::internal::*;

pub fn topk(
    ctx: &ParsingContext,
    node: &NodeProto,
) -> TractResult<(Box<dyn InferenceOp>, Vec<String>)> {
    let axis = node.get_attr_opt("axis")?.unwrap_or(-1i64);
    let largest = node.get_attr_opt("largest")?.unwrap_or(1i64) == 1;
    let k = if (1..10).contains(&ctx.onnx_operator_set_version) {
        let k: i64 = node.get_attr("k")?;
        ensure!(k > 0, "TopK expects a positive k, got {k}");
        Some(k)
    } else {
        None
    };
    Ok((expand(Topk { axis, largest, k }), vec![]))
}

#[derive(Debug, Clone, new, Default, Hash, PartialEq, Eq)]
struct Topk {
    axis: i64,
    largest: bool,
    k: Option<i64>,
}

impl Expansion for Topk {
    fn name(&self) -> StaticName {
        "Topk".into()
    }

    fn rules<'r, 'p: 'r, 's: 'r>(
        &'s self,
        solver: &mut Solver<'r>,
        inputs: &'p [TensorProxy],
        outputs: &'p [TensorProxy],
    ) -> InferenceResult {
        check_input_arity(inputs, if self.k.is_some() { 1 } else { 2 })?;
        check_output_arity(outputs, 2)?;

        solver.equals(&inputs[0].datum_type, &outputs[0].datum_type)?;
        solver.equals(&outputs[1].datum_type, i64::datum_type())?;

        solver.equals(&inputs[0].rank, &outputs[0].rank)?;
        solver.equals(&inputs[0].rank, &outputs[1].rank)?;
        if self.k.is_none() {
            solver.equals(&inputs[1].rank, 1)?;
            solver.equals(&inputs[1].shape[0], 1.to_dim())?;
        }

        solver.given(&inputs[0].rank, move |s, rank| {
            let axis = resolve_axis(self.axis, rank as usize)?;
            for ix in 0..rank as usize {
                if ix != axis {
                    s.equals(&inputs[0].shape[ix], &outputs[0].shape[ix])?;
                    s.equals(&inputs[0].shape[ix], &outputs[1].shape[ix])?;
                } else if let Some(k) = self.k {
                    s.equals(&outputs[0].shape[ix], k.to_dim())?;
                    s.equals(&outputs[1].shape[ix], k.to_dim())?;
                } else {
                    s.given(&inputs[1].value, move |s, k| {
                        if let Ok(k) = k
                            .cast_to::<TDim>()
                            .and_then(|t| t.try_as_plain_ram()?.to_scalar::<TDim>().cloned())
                        {
                            s.equals(&outputs[0].shape[ix], k.clone())?;
                            s.equals(&outputs[1].shape[ix], k)?;
                        }
                        Ok(())
                    })?;
                }
            }
            Ok(())
        })
    }

    fn wire(
        &self,
        prefix: &str,
        model: &mut TypedModel,
        inputs: &[OutletId],
    ) -> TractResult<TVec<OutletId>> {
        let input = model.outlet_fact(inputs[0])?;
        let rank = input.rank();
        let axis = resolve_axis(self.axis, rank)?;
        let k = if let Some(k) = self.k {
            model.add_const(format!("{prefix}.k"), tensor1(&[k]))?
        } else {
            inputs[1]
        };
        let fallback_k = model.symbols.new_with_prefix("k").into();
        model.wire_node(
            prefix,
            tract_core::ops::array::Topk { axis, fallback_k, largest: self.largest },
            &[inputs[0], k],
        )
    }

    fn nboutputs(&self) -> TractResult<usize> {
        Ok(2)
    }
}
