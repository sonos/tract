use tract_core::ops::cast::wire_cast;

use crate::internal::*;

#[derive(Debug, Default, Clone, new, Hash, PartialEq, Eq)]
pub struct Range;

impl Expansion for Range {
    fn name(&self) -> StaticName {
        "Range".into()
    }

    fn rules<'r, 'p: 'r, 's: 'r>(
        &'s self,
        s: &mut Solver<'r>,
        inputs: &'p [TensorProxy],
        outputs: &'p [TensorProxy],
    ) -> InferenceResult {
        check_input_arity(inputs, 3)?;
        check_output_arity(outputs, 1)?;
        s.given_3(
            &inputs[0].datum_type,
            &inputs[1].datum_type,
            &inputs[2].datum_type,
            move |s, dt0, dt1, dt2| {
                let dt =
                    DatumType::super_type_for([dt0, dt1, dt2]).context("No supertype found")?;
                if dt.is_tdim() {
                    s.equals(&outputs[0].datum_type, i64::datum_type())
                } else {
                    s.equals(dt, &outputs[0].datum_type)
                }
            },
        )?;
        s.equals(&inputs[0].rank, 0)?;
        s.equals(&inputs[1].rank, 0)?;
        s.equals(&inputs[2].rank, 0)?;
        s.equals(&outputs[0].rank, 1)?;
        s.given_3(&inputs[0].value, &inputs[1].value, &inputs[2].value, move |s, v0, v1, v2| {
            if [&v0, &v1, &v2].iter().all(|v| v.datum_type().is_float()) {
                // TDim and i64 would drop the fraction of the bounds and of the step.
                let start = v0.cast_to_scalar::<f64>()?;
                let limit = v1.cast_to_scalar::<f64>()?;
                let step = v2.cast_to_scalar::<f64>()?;
                ensure!(step != 0.0, "Range with a zero delta");
                let len = ((limit - start) / step).ceil().max(0.0);
                ensure!(len < i64::MAX as f64, "Range is too long");
                return s.equals(&outputs[0].shape[0], (len as i64).to_dim());
            }
            let start = v0.cast_to::<TDim>()?.try_as_plain_ram()?.to_scalar::<TDim>()?.clone();
            let limit = v1.cast_to::<TDim>()?.try_as_plain_ram()?.to_scalar::<TDim>()?.clone();
            let step = *v2.cast_to::<i64>()?.try_as_plain_ram()?.to_scalar::<i64>()?;
            let len = range_len(start, limit, step).context("Range with a zero delta")?;
            s.equals(&outputs[0].shape[0], len)
        })?;
        Ok(())
    }

    fn wire(
        &self,
        prefix: &str,
        model: &mut TypedModel,
        inputs: &[OutletId],
    ) -> TractResult<TVec<OutletId>> {
        let dt: DatumType = DatumType::super_type_for(
            inputs.iter().map(|o| model.outlet_fact(*o).unwrap().datum_type),
        )
        .context("No supertype for inputs")?;
        let inputs = wire_cast(prefix, model, inputs, dt)?;
        // Prefer the limit's symbolic value when it has one: a length
        // re-derived from an earlier Range through Shape/Gather/Cast chains
        // then yields the *same* symbol instead of a fresh one, so downstream
        // volume checks match exactly.
        let limit = model.outlet_fact(inputs[1])?.uniform_tdim.clone();
        // A fractional step has no TDim length. With a whole step, rounding a fractional
        // start away from the limit does not change the number of elements.
        let step = scalar_tdim(model.outlet_fact(inputs[2])?, |v| v).and_then(|s| s.as_i64());
        // Core Range subtracts in f64, where a start just short of the next whole number can
        // round up to it (7 - -1e-20 == 7): the length of such a Range gets its own symbol.
        let round: fn(f64) -> f64 = if step.is_some_and(|s| s < 0) {
            |v| if v.fract() != 0.0 && v - v.floor() < 1e-6 { f64::NAN } else { v.ceil() }
        } else {
            |v| if v.fract() != 0.0 && v.ceil() - v < 1e-6 { f64::NAN } else { v.floor() }
        };
        let start = scalar_tdim(model.outlet_fact(inputs[0])?, round);
        let len = match (limit, start, step) {
            (Some(limit), Some(start), Some(step)) => range_len(start, limit, step),
            _ => None,
        }
        .unwrap_or_else(|| model.symbols.new_with_prefix("range").into());
        // Core Range yields i64 for TDim inputs (both the konst and the
        // dynamic branch of its output_facts), matching the i64 output our
        // inference rules promise for TDim inputs.
        model.wire_node(prefix, tract_core::ops::array::Range::new(len), &inputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infer::InferenceModelExt;

    // A dynamic-length Range whose limit comes from a cast-to-i64 wire (which we
    // translate as a cast to TDim, see onnx's Cast). The expansion's inferred
    // contract — an i64 output — must survive typed translation and evaluation.
    // Regression test for https://github.com/sonos/tract/issues/2928
    #[test]
    fn tdim_limit_dynamic_range() -> TractResult<()> {
        let mut model = InferenceModel::default();
        let limit =
            model.add_source("limit", InferenceFact::from(i64::datum_type().scalar_fact()))?;
        let limit = model.wire_node(
            "limit.tdim",
            tract_core::ops::cast::cast(DatumType::TDim),
            &[limit],
        )?;
        let start = model.add_const("start", tensor0(0i64))?;
        let step = model.add_const("step", tensor0(1i64))?;
        let range = model.wire_node("range", expand(Range), &[start, limit[0], step])?;
        model.select_output_outlets(&range)?;

        let typed = model.into_typed()?;
        let fact = typed.output_fact(0)?;
        assert_eq!(fact.datum_type, i64::datum_type());

        let plan = tract_core::plan::SimplePlan::new(typed.into_optimized()?)?;
        let found = plan.run(tvec!(tensor0(5i64).into_tvalue()))?;
        assert_eq!(*found[0], tensor1(&[0i64, 1, 2, 3, 4]));
        Ok(())
    }

    #[test]
    fn negative_step_constant_range() -> TractResult<()> {
        let mut model = InferenceModel::default();
        let start = model.add_const("start", tensor0(7i64))?;
        let limit = model.add_const("limit", tensor0(-1i64))?;
        let step = model.add_const("step", tensor0(-1i64))?;
        let range = model.wire_node("range", expand(Range), &[start, limit, step])?;
        model.select_output_outlets(&range)?;
        let found = model.into_optimized()?.into_runnable()?.run(tvec!())?;
        assert_eq!(*found[0], tensor1(&[7i64, 6, 5, 4, 3, 2, 1, 0]));
        Ok(())
    }

    #[test]
    fn fractional_step_constant_range() -> TractResult<()> {
        for (start, limit, step, expected) in [
            (0f32, 2f32, 0.5f32, vec![0f32, 0.5, 1.0, 1.5]),
            (1.0, 0.0, -0.25, vec![1.0, 0.75, 0.5, 0.25]),
            (0.0, 5.0, 1.5, vec![0.0, 1.5, 3.0, 4.5]),
            (0.5, 3.0, 1.0, vec![0.5, 1.5, 2.5]),
            (2.0, 0.0, 0.5, vec![]),
        ] {
            let mut model = InferenceModel::default();
            let start = model.add_const("start", tensor0(start))?;
            let limit = model.add_const("limit", tensor0(limit))?;
            let step = model.add_const("step", tensor0(step))?;
            let range = model.wire_node("range", expand(Range), &[start, limit, step])?;
            model.select_output_outlets(&range)?;
            let found = model.into_optimized()?.into_runnable()?.run(tvec!())?;
            assert_eq!(*found[0], tensor1(&expected));
        }
        Ok(())
    }

    // Range(T-1, -1, -1), as streaming zipformer encoders build relative positions.
    #[test]
    fn negative_step_symbolic_start() -> TractResult<()> {
        let mut model = InferenceModel::default();
        let t = model.symbols.sym("T");
        let start = model.add_const("start", tensor0(t.to_dim() - 1))?;
        let limit = model.add_const("limit", tensor0(-1i64))?;
        let step = model.add_const("step", tensor0(-1i64))?;
        let range = model.wire_node("range", expand(Range), &[start, limit, step])?;
        model.select_output_outlets(&range)?;
        let typed = model.into_typed()?;
        assert_eq!(typed.output_fact(0)?.shape.to_tvec(), tvec!(t.to_dim()));
        Ok(())
    }
}

#[cfg(test)]
mod uniform_tdim_tests {
    use super::*;
    use crate::infer::InferenceModelExt;

    // Shape -> Gather -> Cast(to=f32) as the limit, as torch.arange(0, x.shape[0], 1.5) exports.
    #[test]
    fn fractional_start_or_step_with_symbolic_limit() -> TractResult<()> {
        for (start, step, expected) in [
            (0f32, 1f32, 7),
            (0.0, 1.5, 5),
            (0.0, 2.5, 3),
            (-0.5, 1.0, 8),
            (-1e-20, 1.0, 7),
            (0.5, 1.0, 7),
            (0.5, 2.0, 4),
            (10.5, -1.0, 4),
            (10.5, -1.5, 3),
        ] {
            let mut model = InferenceModel::default();
            let len = model.symbols.sym("S");
            let x = model.add_source("x", f32::fact([len.to_dim()]).into())?;
            let shape = expand(crate::ops::array::Shape::new(DatumType::TDim));
            let shape = model.wire_node("shape", shape, &[x])?;
            let zero = model.add_const("zero", tensor0(0i64))?;
            let gather = expand(crate::ops::array::Gather::new(0));
            let limit = model.wire_node("limit", gather, &[shape[0], zero])?;
            let cast = tract_core::ops::cast::cast(f32::datum_type());
            let limit = model.wire_node("limit_f32", cast, &limit)?;
            let start_f = model.add_const("start", tensor0(start))?;
            let step_f = model.add_const("step", tensor0(step))?;
            let range = model.wire_node("range", expand(Range), &[start_f, limit[0], step_f])?;
            model.select_output_outlets(&range)?;

            // The length in the fact is either right for every S or a symbol of its own.
            let typed = model.into_typed()?;
            let dim = typed.output_fact(0)?.shape[0].clone();
            if let Ok(found) = dim.eval_to_i64(&SymbolValues::default().with(&len, 7)) {
                assert_eq!(found, expected, "start {start}, step {step}");
            }
            let plan = tract_core::plan::SimplePlan::new(typed.into_optimized()?)?;
            let found = plan.run(tvec!(tensor1(&[0f32; 7]).into_tvalue()))?;
            assert_eq!(found[0].len() as i64, expected, "start {start}, step {step}");
        }
        Ok(())
    }

    // The MMS shape chain: one data-dependent Range, its length re-derived
    // through Shape -> Gather -> Cast(to=f32) as the limit of a second Range.
    // The symbolic length must survive the Cast so both Ranges share one
    // symbol and the final Reshape matches exactly.
    #[test]
    fn range_length_survives_cast_chain() -> TractResult<()> {
        let mut model = InferenceModel::default();
        let limit =
            model.add_source("limit", InferenceFact::from(i64::datum_type().scalar_fact()))?;
        let limit = model.wire_node(
            "limit.tdim",
            tract_core::ops::cast::cast(DatumType::TDim),
            &[limit],
        )?;
        let start = model.add_const("start", tensor0(0i64))?;
        let step = model.add_const("step", tensor0(1i64))?;
        let range_a = model.wire_node("range_a", expand(Range), &[start, limit[0], step])?[0];

        // Shape of range_a's output materializes the dims as a TDim konst
        let shape = model.wire_node(
            "shape",
            expand(crate::ops::array::Shape::new(DatumType::TDim)),
            &[range_a],
        )?;
        let zero = model.add_const("gather_ix", tensor0(0i64))?;
        let limit_b = model.wire_node(
            "gather",
            expand(crate::ops::array::Gather::new(0)),
            &[shape[0], zero],
        )?;
        let limit_b = model.wire_node(
            "cast_f32",
            tract_core::ops::cast::cast(f32::datum_type()),
            &[limit_b[0]],
        )?;

        let start_f = model.add_const("start_f", tensor0(0f32))?;
        let step_f = model.add_const("step_f", tensor0(1f32))?;
        let range_b = model.wire_node("range_b", expand(Range), &[start_f, limit_b[0], step_f])?;

        // reshape range_a ([len_a]) to [len_b]: one shared symbol means the
        // volumes match exactly
        let target = model.wire_node(
            "target",
            expand(crate::ops::array::Shape::new(DatumType::TDim)),
            &[range_b[0]],
        )?;
        let reshaped = model.wire_node(
            "reshaped",
            expand(crate::ops::array::Reshape::default()),
            &[range_a, target[0]],
        )?;
        model.select_output_outlets(&[reshaped[0]])?;

        let typed = model.into_typed()?;
        let found = tract_core::internal::TypedSimplePlan::new(typed.into_optimized()?)?
            .run(tvec!(tensor0(5i64).into_tvalue()))?;
        assert_eq!(*found[0], tensor1(&[0i64, 1, 2, 3, 4]));
        Ok(())
    }
}

/// Number of elements of `Range(start, limit, step)`: `ceil((limit - start) / step)`, for either
/// sign of `step`, clamped at zero when it is a known value. `None` for a zero `step`.
fn range_len(start: TDim, limit: TDim, step: i64) -> Option<TDim> {
    let len = match step.signum() {
        1 => (limit - start).divceil(step as usize),
        -1 => (start - limit).divceil(step.unsigned_abs() as usize),
        _ => return None,
    };
    Some(if let Ok(v) = len.to_i64() { v.max(0).into() } else { len })
}

/// Value of a constant scalar, after `round` for a float. `None` if that is not a whole number.
fn scalar_tdim(fact: &TypedFact, round: fn(f64) -> f64) -> Option<TDim> {
    for t in [fact.uniform.as_deref(), fact.konst.as_deref()].into_iter().flatten() {
        if t.volume() == 1 {
            if t.datum_type().is_float() {
                let v = round(t.cast_to_scalar::<f64>().ok()?);
                return (v.fract() == 0.0 && v.abs() < i64::MAX as f64)
                    .then(|| (v as i64).to_dim());
            }
            if t.datum_type() == TDim::datum_type() {
                return Some(t.try_as_plain_ram().ok()?.to_scalar::<TDim>().ok()?.clone());
            } else if let Ok(d) = t.cast_to::<TDim>() {
                if let Ok(s) = d.try_as_plain_ram() {
                    if let Ok(v) = s.to_scalar::<TDim>() {
                        return Some(v.clone());
                    }
                }
            }
        }
    }
    None
}
