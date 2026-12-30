use crate::model::{OnnxOpRegister, ParsingContext};
use crate::pb::NodeProto;
use tract_core::ops::binary::TypedBinOp;
use tract_core::ops::logic::{Iff, comp_eq};
use tract_core::ops::math::{abs, div, mul, rsqrt, square};
use tract_core::ops::nn::{Reduce, Reducer};
use tract_hir::internal::*;
use tract_hir::ops::logic::wire_with_rank_broadcast;

pub fn register_all_ops(reg: &mut OnnxOpRegister) {
    reg.insert("Normalizer", normalizer);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum NormKind {
    Max,
    L1,
    L2,
}

fn parse_norm_kind(s: &str) -> TractResult<NormKind> {
    match s.to_ascii_uppercase().as_str() {
        "MAX" => Ok(NormKind::Max),
        "L1" => Ok(NormKind::L1),
        "L2" => Ok(NormKind::L2),
        other => bail!("Invalid norm kind: {}", other),
    }
}

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
struct Normalizer {
    kind: NormKind,
}

fn normalizer(
    _ctx: &ParsingContext,
    node: &NodeProto,
) -> TractResult<(Box<dyn InferenceOp>, Vec<String>)> {
    let norm: String = node.get_attr_opt("norm")?.unwrap_or_else(|| "MAX".to_string());
    let kind = parse_norm_kind(&norm)?;
    Ok((expand(Normalizer { kind }), vec![]))
}

impl Expansion for Normalizer {
    fn name(&self) -> StaticName {
        "Normalizer".into()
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
        s.equals(&inputs[0].shape, &outputs[0].shape)?;
        Ok(())
    }

    fn wire(
        &self,
        prefix: &str,
        model: &mut TypedModel,
        inputs: &[OutletId],
    ) -> TractResult<TVec<OutletId>> {
        let input_fact = model.outlet_fact(inputs[0])?.clone();
        let rank = input_fact.rank();
        ensure!(rank >= 1, "Normalizer expects rank 1 or 2 inputs");
        let axis = rank - 1;

        let mut x = inputs[0];
        let x_fact = model.outlet_fact(x)?.clone();

        if x_fact.datum_type != f32::datum_type() {
            x = model.wire_node(
                format!("{prefix}.to_f32"),
                tract_core::ops::cast::cast(f32::datum_type()),
                &[x],
            )?[0];
        }

        let (values, reducer) = match self.kind {
            NormKind::Max => (x, Reducer::Max),
            NormKind::L1 => {
                (model.wire_node(format!("{prefix}.abs"), abs(), &[x])?[0], Reducer::Sum)
            }
            NormKind::L2 => {
                (model.wire_node(format!("{prefix}.square"), square(), &[x])?[0], Reducer::Sum)
            }
        };
        let norm = model.wire_node(
            format!("{prefix}.reduce"),
            Reduce::new(tvec![axis], reducer),
            &[values],
        )?[0];

        let zero = model.add_const(format!("{prefix}.zero"), rctensor0(0f32))?;
        let one = model.add_const(format!("{prefix}.one"), rctensor0(1f32))?;
        let is_zero = wire_with_rank_broadcast(
            format!("{prefix}.is_zero"),
            model,
            TypedBinOp(comp_eq(), None),
            &[norm, zero],
        )?[0];
        let divisor = wire_with_rank_broadcast(
            format!("{prefix}.safe_norm"),
            model,
            Iff,
            &[is_zero, one, norm],
        )?[0];
        if self.kind == NormKind::L2 {
            let inv = model.wire_node(format!("{prefix}.rsqrt"), rsqrt(), &[divisor])?[0];
            model.wire_node(prefix, mul(), &[x, inv])
        } else {
            model.wire_node(prefix, div(), &[x, divisor])
        }
    }

    fn nboutputs(&self) -> TractResult<usize> {
        Ok(1)
    }
}
