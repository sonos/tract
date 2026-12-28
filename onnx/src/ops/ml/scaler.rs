use crate::model::{OnnxOpRegister, ParsingContext};
use crate::pb::NodeProto;
use tract_hir::internal::*;
use tract_hir::ops::binary::wire_cast;
use tract_hir::ops::logic::wire_with_rank_broadcast;
use tract_hir::tract_core::ops::math::{mul, sub};

pub fn register_all_ops(reg: &mut OnnxOpRegister) {
    reg.insert("Scaler", scaler);
}

/// `(x - offset) * scale`, with a single coefficient or one per feature.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
struct Scaler {
    offset: Arc<Tensor>,
    scale: Arc<Tensor>,
}

fn scaler(
    _ctx: &ParsingContext,
    node: &NodeProto,
) -> TractResult<(Box<dyn InferenceOp>, Vec<String>)> {
    let offset: Vec<f32> = node.get_attr_vec("offset")?;
    let scale: Vec<f32> = node.get_attr_vec("scale")?;
    node.expect(offset.len() == scale.len(), "offset and scale of the same length")?;

    let op = Scaler { offset: rctensor1(&offset), scale: rctensor1(&scale) };
    Ok((expand(op), vec![]))
}

impl Expansion for Scaler {
    fn name(&self) -> StaticName {
        "Scaler".into()
    }

    fn rules<'r, 'p: 'r, 's: 'r>(
        &'s self,
        s: &mut Solver<'r>,
        inputs: &'p [TensorProxy],
        outputs: &'p [TensorProxy],
    ) -> InferenceResult {
        check_input_arity(inputs, 1)?;
        check_output_arity(outputs, 1)?;
        s.equals(&outputs[0].datum_type, DatumType::F32)?;
        s.equals(&outputs[0].shape, &inputs[0].shape)?;
        if self.offset.len() > 1 {
            s.given(&inputs[0].rank, move |s, rank| {
                ensure!(rank >= 1, "Scaler expects an input of rank 1 or more");
                let axis = (rank - 1) as usize;

                s.with(&inputs[0].shape[axis], move |s, width| {
                    if matches!(width, DimFact::Any) {
                        let features = self.offset.len().to_dim();
                        s.equals(&inputs[0].shape[axis], &features)?;
                        s.equals(&outputs[0].shape[axis], features)?;
                    }
                    Ok(())
                })
            })?;
        }
        Ok(())
    }

    fn wire(
        &self,
        prefix: &str,
        model: &mut TypedModel,
        inputs: &[OutletId],
    ) -> TractResult<TVec<OutletId>> {
        let input = model.outlet_fact(inputs[0])?;
        let dt = if input.datum_type == DatumType::F64 { DatumType::F64 } else { DatumType::F32 };
        let shape = &input.shape;
        ensure!(shape.rank() >= 1, "Scaler expects an input of rank 1 or more");
        let features = &shape[shape.rank() - 1];
        let len = self.offset.len();
        ensure!(
            len == 1 || *features == len.to_dim(),
            "Scaler has {len} coefficients for {features} features"
        );

        let offset = model.add_const(format!("{prefix}.offset"), self.offset.clone())?;
        let scale = model.add_const(format!("{prefix}.scale"), self.scale.clone())?;

        let wires = wire_cast(prefix, model, &[inputs[0], offset, scale], dt)?;
        let centered =
            wire_with_rank_broadcast(format!("{prefix}.sub"), model, sub(), &wires[..2])?[0];
        let scaled =
            wire_with_rank_broadcast(format!("{prefix}.mul"), model, mul(), &[centered, wires[2]])?;
        wire_cast(prefix, model, &scaled, DatumType::F32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infers_feature_count() -> TractResult<()> {
        let mut model = InferenceModel::default();
        let input = InferenceFact::dt_shape(f32::datum_type(), shapefactoid![1, _]);
        let source = model.add_source("x", input)?;
        let op = Scaler { offset: rctensor1(&[10f32, 200.]), scale: rctensor1(&[0.5f32, 0.25]) };
        let output = model.wire_node("scaler", expand(op), &[source])?[0];
        model.select_output_outlets(&[output])?;
        model.analyse(false)?;
        let expected = InferenceFact::dt_shape(f32::datum_type(), [1, 2]);
        assert_eq!(model.outlet_fact(source)?, &expected);
        assert_eq!(model.outlet_fact(output)?, &expected);
        model.into_typed()?;
        Ok(())
    }
}
