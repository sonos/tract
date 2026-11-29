use crate::model::ParsingContext;
use crate::pb::NodeProto;
use tract_hir::internal::*;
use tract_hir::ops::binary::InferenceBinOp;
use tract_hir::tract_core::ops::binary::BinMiniOp;
use tract_hir::tract_core::ops::change_axes::AxisOp;

pub(super) fn arithmetic(
    ctx: &ParsingContext,
    node: &NodeProto,
    op: impl BinMiniOp,
) -> TractResult<(Box<dyn InferenceOp>, Vec<String>)> {
    if (1..7).contains(&ctx.onnx_operator_set_version)
        && node.get_attr_opt::<i64>("broadcast")? == Some(1)
        && let Some(axis) = node.get_attr_opt::<i64>("axis")?
    {
        return Ok((
            expand(LegacyBroadcast { op: InferenceBinOp(Box::new(op)), axis: axis.try_into()? }),
            vec![],
        ));
    }
    Ok((op.into_hir(), vec![]))
}

#[derive(Debug, Clone)]
struct LegacyBroadcast {
    op: InferenceBinOp,
    axis: usize,
}

impl Expansion for LegacyBroadcast {
    fn name(&self) -> StaticName {
        self.op.name()
    }

    fn rules<'r, 'p: 'r, 's: 'r>(
        &'s self,
        s: &mut Solver<'r>,
        inputs: &'p [TensorProxy],
        outputs: &'p [TensorProxy],
    ) -> InferenceResult {
        check_input_arity(inputs, 2)?;
        check_output_arity(outputs, 1)?;
        s.equals(&inputs[0].datum_type, &inputs[1].datum_type)?;
        s.equals(&inputs[0].datum_type, &outputs[0].datum_type)?;
        s.equals(&inputs[0].shape, &outputs[0].shape)?;
        Ok(())
    }

    fn wire(
        &self,
        name: &str,
        model: &mut TypedModel,
        inputs: &[OutletId],
    ) -> TractResult<TVec<OutletId>> {
        let mut rhs = inputs[1];
        let lhs_rank = model.outlet_fact(inputs[0])?.rank();
        let rhs_rank = model.outlet_fact(rhs)?.rank();
        ensure!(rhs_rank <= lhs_rank && self.axis <= lhs_rank - rhs_rank, "Invalid broadcast axis");
        for axis in rhs_rank..lhs_rank - self.axis {
            rhs = model.wire_node(format!("{name}.append-{axis}"), AxisOp::Add(axis), &[rhs])?[0];
        }
        self.op.wire(name, model, &[inputs[0], rhs])
    }
}
