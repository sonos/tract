use tract_nnef::internal::*;
use tract_nnef::ser::datum_type;
use tract_nnef::tract_core::tract_linalg::multithread::par_chunks_mut;
use tract_nnef::tract_core::tract_linalg::routines::selective_step_f32;

use super::cast_f32::{from_f32, to_f32_vec};

pub fn register(registry: &mut Registry) {
    fn deserialize(
        builder: &mut ModelBuilder,
        invocation: &ResolvedInvocation,
    ) -> TractResult<Value> {
        let inputs = ["x", "b", "c", "log_decay", "initial_state"]
            .map(|name| invocation.named_arg_as(builder, name))
            .into_iter()
            .collect::<TractResult<TVec<_>>>()?;
        let mut dt_arg = |name: &str| -> TractResult<Option<DatumType>> {
            invocation.get_named_arg_as::<String>(builder, name)?.map(|dt| dt.parse()).transpose()
        };
        let compute_dt = dt_arg("compute_dt")?;
        let out_dt = dt_arg("out_dt")?;
        builder.wire(Mamba2Recurrent { compute_dt, out_dt }, &inputs)
    }
    fn serialize(
        ast: &mut IntoAst,
        node: &TypedNode,
        op: &Mamba2Recurrent,
    ) -> TractResult<Option<Arc<RValue>>> {
        let inputs: Vec<Arc<RValue>> = node.inputs.iter().map(|i| ast.mapping[i].clone()).collect();
        let mut attrs = vec![];
        if let Some(dt) = op.compute_dt {
            attrs.push(("compute_dt", datum_type(dt)));
        }
        if let Some(dt) = op.out_dt {
            attrs.push(("out_dt", datum_type(dt)));
        }
        Ok(Some(invocation("tract_transformers_mamba2_recurrent", &inputs, &attrs)))
    }
    registry.register_dumper(serialize);
    registry.register_primitive(
        "tract_transformers_mamba2_recurrent",
        &[
            TypeName::Scalar.tensor().named("x"),
            TypeName::Scalar.tensor().named("b"),
            TypeName::Scalar.tensor().named("c"),
            TypeName::Scalar.tensor().named("log_decay"),
            TypeName::Scalar.tensor().named("initial_state"),
            TypeName::String.named("compute_dt"),
            TypeName::String.named("out_dt"),
        ],
        &[("output", TypeName::Scalar.tensor()), ("final_state", TypeName::Scalar.tensor())],
        deserialize,
    );
}

/// Mamba-2 selective state-space recurrence (SSD core), applied sequentially
/// over the S axis.
///
/// Per step and head h: `state = exp(log_decay) * state + x (x) b`, then
/// `output = state . c` (contracting the state axis). This is the core of
/// mamba_ssm `selective_state_update` with a per-head scalar A: the caller
/// supplies `x` already scaled by `dt` (post softplus and dt_bias) and
/// `log_decay = dt * A`. The `D * x` skip connection and the `silu(z)` gate
/// stay in the graph.
///
/// Layout: x `[b, S, H, P]`, b/c `[b, S, G, N]`, log_decay `[b, S, H]`,
/// initial_state `[b, H, P, N]`, with `H = R * G` for an integer R resolved
/// from the shapes: head h reads b/c group `h / R`, matching
/// `repeat_interleave` on the group axis. Outputs: `[b, S, H, P]` in `out_dt`,
/// `None` being the x datum type, and the final state in the initial_state
/// datum type. `compute_dt` is the type the recurrence runs in: `None` is f32.
/// Only these types are implemented: a `Some` must match them. Mamba-1 (decay
/// varying along N) is out of scope.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct Mamba2Recurrent {
    pub compute_dt: Option<DatumType>,
    pub out_dt: Option<DatumType>,
}

impl Op for Mamba2Recurrent {
    fn name(&self) -> StaticName {
        "Mamba2Recurrent".into()
    }
    op_as_typed_op!();
}

impl EvalOp for Mamba2Recurrent {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        ensure!(inputs.len() == 5, "Mamba2 expects x, b, c, log_decay, state");
        let x_shape: TVec<usize> = inputs[0].shape().into();
        let bc_shape: TVec<usize> = inputs[1].shape().into();
        let state_shape: TVec<usize> = inputs[4].shape().into();
        ensure!(x_shape.len() == 4, "Mamba2 x must be [b, S, H, P], got {x_shape:?}");
        let (batch, s_len, heads, head_dim) = (x_shape[0], x_shape[1], x_shape[2], x_shape[3]);
        ensure!(
            bc_shape.len() == 4
                && bc_shape[0] == batch
                && bc_shape[1] == s_len
                && heads.is_multiple_of(bc_shape[2]),
            "Mamba2 b must be [b, S, G, N] with H a multiple of G, got {bc_shape:?} for x {x_shape:?}"
        );
        ensure!(inputs[2].shape() == &*bc_shape, "Mamba2 b and c must have the same shape");
        let (groups, d_state) = (bc_shape[2], bc_shape[3]);
        let ratio = heads / groups;
        ensure!(
            inputs[3].len() == batch * s_len * heads,
            "Mamba2 log_decay must have b*S*H elements"
        );
        ensure!(
            *state_shape == [batch, heads, head_dim, d_state],
            "Mamba2 state must be [b, H, P, N], got {state_shape:?}"
        );

        let x = to_f32_vec(&inputs[0])?;
        let b = to_f32_vec(&inputs[1])?;
        let c = to_f32_vec(&inputs[2])?;
        let g = to_f32_vec(&inputs[3])?;
        let mut state = to_f32_vec(&inputs[4])?;

        // Heads do not depend on each other, so each one runs through all the steps by itself,
        // its state staying in cache.
        let mut by_head = vec![0f32; x.len()];
        let mut parts: Vec<(&mut [f32], &mut [f32])> = state
            .chunks_mut((head_dim * d_state).max(1))
            .zip(by_head.chunks_mut((s_len * head_dim).max(1)))
            .collect();
        let selective_step = selective_step_f32();
        // A single step is too short to pay for a launch.
        let work = if s_len > 1 { x.len() * d_state } else { 0 };
        par_chunks_mut(&mut parts, 1, work, |first, parts| {
            for (ix, (state, output)) in parts.iter_mut().enumerate() {
                let (bi, h) = ((first + ix) / heads, (first + ix) % heads);
                for si in 0..s_len {
                    let gi = (bi * s_len + si) * heads + h;
                    let bcb = ((bi * s_len + si) * groups + h / ratio) * d_state;
                    let x = &x[gi * head_dim..][..head_dim];
                    let (b, c) = (&b[bcb..][..d_state], &c[bcb..][..d_state]);
                    let output = &mut output[si * head_dim..][..head_dim];
                    selective_step(state, g[gi].exp(), x, b, c, output);
                }
            }
            Ok(())
        })?;
        let mut output = vec![0f32; x.len()];
        for (ix, from) in by_head.chunks((s_len * head_dim).max(1)).enumerate() {
            let (bi, h) = (ix / heads, ix % heads);
            for (si, row) in from.chunks(head_dim).enumerate() {
                output[((bi * s_len + si) * heads + h) * head_dim..][..head_dim]
                    .copy_from_slice(row);
            }
        }
        Ok(tvec![
            from_f32(output, &x_shape, self.out_dt.unwrap_or(inputs[0].datum_type()))?
                .into_tvalue(),
            from_f32(state, &state_shape, inputs[4].datum_type())?.into_tvalue(),
        ])
    }
}

impl TypedOp for Mamba2Recurrent {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(inputs.len() == 5);
        ensure!(
            inputs
                .iter()
                .all(|i| matches!(i.datum_type, DatumType::F16 | DatumType::BF16 | DatumType::F32)),
            "Mamba2 inputs must be f16, bf16 or f32"
        );
        ensure!(
            inputs[1].datum_type == inputs[0].datum_type
                && inputs[2].datum_type == inputs[0].datum_type,
            "Mamba2 x, b and c must share a datum type"
        );
        ensure!(self.compute_dt.is_none_or(|dt| dt == DatumType::F32), "Mamba2 computes in f32");
        ensure!(
            self.out_dt.is_none_or(|dt| dt == inputs[0].datum_type),
            "Mamba2 out_dt must be the x type"
        );
        ensure!(inputs[0].rank() == 4, "Mamba2 x must be [b, S, H, P]");
        ensure!(inputs[1].rank() == 4, "Mamba2 b must be [b, S, G, N]");
        ensure!(inputs[1].shape == inputs[2].shape, "Mamba2 b and c must have the same shape");
        ensure!(inputs[3].rank() == 3, "Mamba2 log_decay must be [b, S, H]");
        ensure!(inputs[4].rank() == 4, "Mamba2 state must be [b, H, P, N]");
        Ok(tvec![inputs[0].without_value(), inputs[4].without_value()])
    }
    as_op!();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heads_side_by_side_match_the_recurrence() -> TractResult<()> {
        let (batch, s_len, heads, groups, head_dim, d_state) = (2, 9, 6, 3, 5, 37);
        let tensor = |shape: &[usize], seed: usize| {
            let len = shape.iter().product::<usize>();
            let values = (0..len).map(|i| ((i * 37 + seed) % 101) as f32 / 101. - 0.5);
            Tensor::from_shape(shape, &values.collect::<Vec<_>>()).unwrap()
        };
        let x = tensor(&[batch, s_len, heads, head_dim], 1);
        let b = tensor(&[batch, s_len, groups, d_state], 2);
        let c = tensor(&[batch, s_len, groups, d_state], 3);
        let log_decay = tensor(&[batch, s_len, heads], 4);
        let state = tensor(&[batch, heads, head_dim, d_state], 5);

        let mut expected = Tensor::zero::<f32>(x.shape())?;
        let mut expected_state = state.clone();
        {
            let mut output = expected.to_plain_array_view_mut::<f32>()?;
            let mut state = expected_state.to_plain_array_view_mut::<f32>()?;
            let [x, b, c] = [&x, &b, &c].map(|t| t.to_plain_array_view::<f32>().unwrap());
            let log_decay = log_decay.to_plain_array_view::<f32>()?;
            for [bi, si, h, p] in tract_nnef::tract_ndarray::indices(x.shape())
                .into_iter()
                .map(|ix| [ix[0], ix[1], ix[2], ix[3]])
            {
                for n in 0..d_state {
                    let group = h / (heads / groups);
                    let state = &mut state[[bi, h, p, n]];
                    *state = *state * log_decay[[bi, si, h]].exp()
                        + x[[bi, si, h, p]] * b[[bi, si, group, n]];
                    output[[bi, si, h, p]] += *state * c[[bi, si, group, n]];
                }
            }
        }

        let inputs: TVec<TValue> =
            [x, b, c, log_decay, state].into_iter().map(|t| t.into_tvalue()).collect();
        let found = Mamba2Recurrent::default().eval_out_of_plan(inputs)?.unwrap();
        found[0].close_enough(&expected, Approximation::Approximate)?;
        found[1].close_enough(&expected_state, Approximation::Approximate)?;
        Ok(())
    }
}
