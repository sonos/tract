use std::iter::once;

use crate::params::Parameters;
use tract_hir::internal::*;
use tract_itertools::Itertools;
use tract_libcli::model::Model;

/// Compares the outputs of a node in tract and tensorflow.
pub fn check_outputs(got: &[Vec<TValue>], params: &Parameters) -> TractResult<()> {
    let mut error = None;
    // iter over all possible tract model outputs
    for (ix, output) in params.tract_model.output_outlets().iter().enumerate() {
        // get either name from outlet_label or from node_name
        let mut lookup_names: Vec<&str> = params
            .tract_model
            .outlet_label(*output)
            .into_iter()
            .chain(once(params.tract_model.node_name(output.node)))
            .collect_vec();
        lookup_names.dedup();
        let exp = lookup_names.iter().find_map(|name| params.tensors_values.by_name(name));
        if exp.is_none() {
            if params.assertions.allow_missing_outputs {
                debug!("Missing reference output in bundle for {}", lookup_names.join(" or "));
                continue;
            } else {
                bail!("Missing reference output in bundle for {}", lookup_names.join(" or "));
            }
        }
        let exp = exp.unwrap();
        debug!("Output {ix}, expects {exp:?}");
        let mut exp: TValue = exp.values.as_ref().with_context(|| {
            format!("Output {lookup_names:?}: found reference info without value: {exp:?}")
        })?[0]
            .clone();

        let props = params.interface.properties();

        let got: TValue = if got[ix].len() > 1 && props.get("pulse.output_axes").is_some() {
            let axis =
                props.get("pulse.output_axes").unwrap().try_as_plain_ram()?.as_slice::<i64>()?[ix]
                    as usize;
            let delay = props.get("pulse.delay").unwrap().try_as_plain_ram()?.as_slice::<i64>()?[ix]
                as usize;
            let stacked = Tensor::stack_tensors(axis, &got[ix])?;
            let available = stacked.shape()[axis] - delay;
            let len = available.min(exp.shape()[axis]);
            if len < exp.shape()[axis] {
                exp = exp.slice(axis, 0, len)?.into();
            }
            stacked.slice(axis, delay, delay + len)?.into()
        } else {
            // This handles LLM prompt-chunking output
            got[ix].last().unwrap().clone()
        };
        if (params.allow_float_casts
            && exp.datum_type() == f32::datum_type()
            && (got.datum_type() == f16::datum_type() || got.datum_type() == DatumType::BF16))
            || exp.datum_type().unquantized() == got.datum_type().unquantized()
        {
            exp = exp.cast_to_dt(got.datum_type())?.into_owned().into_tvalue();
        }
        #[allow(unused)]
        let result: TractResult<()> = if let Some(min_rbo) = params.assertions.assert_llm_rbo {
            #[cfg(not(feature = "transformers"))]
            {
                bail!("transformers feature is required for RBO metric")
            }
            #[cfg(feature = "transformers")]
            {
                let rbo = crate::llm::top_logits_rbo(
                    &exp,
                    &got,
                    params.assertions.assert_llm_rbo_p,
                    params.assertions.assert_llm_rbo_depth,
                )?;
                let rbo = (rbo * 100.0).floor() / 100.0;
                info!("LLM RBO: {rbo:.2}");
                if rbo >= min_rbo {
                    Ok(())
                } else {
                    TractResult::Err(anyhow!(
                        "RBO criteria not met: rbo={rbo:.2}, min required {min_rbo}"
                    ))
                }
            }
        } else {
            exp.close_enough(&got, params.assertions.approximation)
        };
        if let Err(e) = result.context(format!("Checking output {ix}")) {
            if error.is_some() {
                error!("{e:?}");
            } else {
                error = Some(e);
            }
        } else {
            info!("Checked output #{ix}, ok.");
        }
    }

    if let Some(e) = error { Err(e) } else { Ok(()) }
}

/// Compares the outputs of a node in tract and tensorflow.
pub fn check_inferred(got: &[InferenceFact], expected: &[InferenceFact]) -> TractResult<()> {
    if got.len() != expected.len() {
        bail!("Number of output differ: got:{}, expected:{}", got.len(), expected.len())
    }

    for (got, exp) in got.iter().zip(expected.iter()) {
        if exp.datum_type != got.datum_type {
            bail!("Failed to infer datum type: expected {:?}, got {:?}", exp, got);
        }
        if exp.shape != got.shape {
            bail!("Failed to infer shape: expected {:?}, got {:?}", exp, got);
        }
    }

    Ok(())
}

pub fn clarify_tvalue(t: &TValue) -> TractResult<TValue> {
    #[cfg(feature = "gpu")]
    {
        use tract_gpu::tensor::DeviceTensorExt;
        if let Some(device_tensor) = t.as_device_tensor() {
            // Pull the device-resident tensor back to host so the comparison
            // machinery (close_enough, cast_to_dt) can read it as plain storage.
            let host = device_tensor.to_host()?;
            return Ok(host.into_tensor().into_tvalue());
        }
    }
    Ok((*t).clone())
}

pub fn clarify_tvalues(values: &TVec<TValue>) -> TractResult<TVec<TValue>> {
    values.iter().map(clarify_tvalue).collect()
}

pub fn clarify_typed_fact<'a>(fact: impl Into<Cow<'a, TypedFact>>) -> Cow<'a, TypedFact> {
    let fact = fact.into();
    if fact.is_exotic() {
        fact.exotic_fact
            .as_ref()
            .and_then(|it| it.clarify_dt_shape())
            .map(|(dt, s)| Cow::Owned(TypedFact::dt_shape(dt, s)))
            .unwrap_or_else(|| fact)
    } else {
        fact
    }
}

fn matches_pattern(op_name: &str, pattern: &str) -> bool {
    if let Some(prefix) = pattern.strip_suffix('*') {
        op_name.starts_with(prefix)
    } else {
        op_name == pattern
    }
}

pub fn check_op_only(model: &dyn Model, patterns: &[String]) -> TractResult<()> {
    let mut unexpected = vec![];
    for node_id in model.eval_order()? {
        let op = model.node_op_name(node_id);
        if !patterns.iter().any(|p| matches_pattern(&op, p)) {
            let name = model.node_name(node_id);
            unexpected.push(format!("  {name} ({op})"));
        }
    }
    unexpected.sort();
    unexpected.dedup();
    if unexpected.is_empty() {
        Ok(())
    } else {
        bail!("Model has {} unexpected op(s):\n{}", unexpected.len(), unexpected.join("\n"))
    }
}

pub fn count_op(model: &dyn Model, name: &str) -> TractResult<usize> {
    Ok(model
        .eval_order()
        .context("Cannot assert op count without an eval order")?
        .into_iter()
        .map(|i| {
            if model.node_op_name(i) == name {
                1
            } else {
                model.nested_models(i).into_iter().flat_map(|(_, m)| count_op(m, name)).sum()
            }
        })
        .sum())
}
