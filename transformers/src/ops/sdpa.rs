use std::str::FromStr;

use tract_core::ops::array::{MultiBroadcastTo, TypedConcat};
use tract_core::ops::cast::Cast;
use tract_core::ops::einsum::EinSum;
use tract_core::ops::logic::Iff;
use tract_core::ops::source::TypedSource;
use tract_core::ops::{change_axes, math};
use tract_nnef::internal::*;
use tract_nnef::ser::datum_type;
use tract_nnef::tract_core::ops::math::mul;
use tract_nnef::tract_core::ops::nn::{Softmax, SoftmaxKind};

use crate::ops::dyn_kv_cache::DynKeyValueCache;
use crate::ops::flash_sdpa::FlashSdpaOp;

use super::scaled_masked_softmax::ScaledMaskedSoftmax;

pub fn register(registry: &mut Registry) {
    registry.register_dumper(ser_sdpa);
    registry.register_primitive(
        "tract_transformers_sdpa",
        &[
            TypeName::Scalar.tensor().named("q"),
            TypeName::Scalar.tensor().named("k"),
            TypeName::Scalar.tensor().named("v"),
            TypeName::Scalar.tensor().named("mask"),
            TypeName::Scalar.named("scale"),
            TypeName::String.named("datum_type"),
            TypeName::String.named("acc_datum_type"),
            TypeName::Logical.named("is_causal"),
            TypeName::Scalar.tensor().named("sinks"),
            TypeName::String.named("out_dt"),
            TypeName::String.named("compute_dt"),
        ],
        &[("output", TypeName::Scalar.tensor())],
        deser_spda,
    );
}

fn ser_sdpa(ast: &mut IntoAst, node: &TypedNode, op: &Sdpa) -> TractResult<Option<Arc<RValue>>> {
    // Inputs settings
    let q = ast.mapping[&node.inputs[0]].clone();
    let k = ast.mapping[&node.inputs[1]].clone();
    let v = ast.mapping[&node.inputs[2]].clone();
    let mut inputs = vec![q, k, v];
    if let Some(mask) = node.inputs.get(3).as_ref().map(|it| ast.mapping[it].clone()) {
        inputs.push(mask);
    }

    // Attributes settings
    let mut attrs = vec![("is_causal", logical(op.is_causal)), ("out_dt", datum_type(op.out_dt))];
    if let Some(dt) = op.compute_dt {
        attrs.push(("compute_dt", datum_type(dt)));
    }
    if let Some(sinks) = node.inputs.get(4) {
        attrs.push(("sinks", (*ast.mapping[sinks]).clone()));
    }
    if let Some(scale) = op.scale.as_ref() {
        attrs.push(("scale", numeric(scale.cast_to_scalar::<f32>()?)));
    }

    Ok(Some(invocation("tract_transformers_sdpa", &inputs, &attrs)))
}

fn deser_spda(builder: &mut ModelBuilder, invocation: &ResolvedInvocation) -> TractResult<Value> {
    let q = invocation.named_arg_as(builder, "q")?;
    let k = invocation.named_arg_as(builder, "k")?;
    let v = invocation.named_arg_as(builder, "v")?;
    let mut inputs = vec![q, k, v];
    let q_rank = builder.model.outlet_fact(q)?.rank();
    if let Some(mut mask) = invocation.get_named_arg_as(builder, "mask")? {
        let mask_fact = builder.model.outlet_fact(mask)?;
        ensure!(mask_fact.rank() <= q_rank);
        for _ in mask_fact.rank()..q_rank {
            mask = builder.wire_as_outlets(AxisOp::Add(0), &[mask])?[0];
        }
        inputs.push(mask);
    };
    if let Some(sinks) = invocation.get_named_arg_as(builder, "sinks")? {
        ensure!(inputs.len() == 4, "Attention sinks require an explicit mask");
        inputs.push(sinks);
    }
    let scale: Option<f32> = invocation.get_named_arg_as(builder, "scale")?;
    let mut dt_arg = |name: &str, legacy: &str| -> TractResult<Option<DatumType>> {
        let dt = match invocation.get_named_arg_as::<String>(builder, name)? {
            Some(dt) => Some(dt),
            None => invocation.get_named_arg_as::<String>(builder, legacy)?,
        };
        dt.map(|dt| DatumType::from_str(&dt)).transpose()
    };
    let out_dt = dt_arg("out_dt", "datum_type")?.context("Expected an output type for sdpa")?;
    let compute_dt = dt_arg("compute_dt", "acc_datum_type")?;
    let is_causal = invocation.named_arg_as(builder, "is_causal")?;
    builder.wire(Sdpa { scale: scale.map(tensor0), out_dt, compute_dt, is_causal }, &inputs)
}

/// Scaled dot-product attention over Q, K, V and an optional additive or bool mask.
/// A fifth input supplies one f32 sink logit per query head; it contributes
/// only to the softmax denominator and requires a rank-4 query and a mask.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sdpa {
    pub scale: Option<Tensor>,
    pub out_dt: DatumType,
    /// Minimum precision of every hidden value: QK and PV products and accumulators, scores and
    /// probabilities. Implementations may compute higher. `None` leaves it to
    /// [`tract_core::ops::default_compute_dt`], see [`Sdpa::effective_compute_dt`].
    pub compute_dt: Option<DatumType>,
    pub is_causal: bool,
}

impl Sdpa {
    /// The declared compute type, or the default policy's choice for these inputs.
    pub fn effective_compute_dt(&self, inputs: &[&TypedFact]) -> TractResult<DatumType> {
        match self.compute_dt {
            Some(dt) => Ok(dt),
            None => tract_core::ops::default_compute_dt(inputs.iter().copied(), false),
        }
    }

    fn wire_einsum(&self, axes: &str, compute_dt: DatumType) -> TractResult<EinSum> {
        let axes = axes.parse()?;
        Ok(match self.compute_dt {
            Some(dt) => EinSum::new(axes, dt),
            None => EinSum::with_default_compute(axes, compute_dt),
        })
    }

    fn wire_softmax(
        &self,
        graph: &mut TypedModel,
        scores: OutletId,
        mask: Option<OutletId>,
        scale: f32,
        sinks: Option<OutletId>,
        compute_dt: DatumType,
    ) -> TractResult<OutletId> {
        let scores_fact = graph.outlet_fact(scores)?.clone();
        let rank = scores_fact.rank();
        ensure!(rank == 5);

        if let Some(sinks) = sinks {
            let scale = graph.add_const("sink_scale", tensor0(scale))?;
            let scores = wire_with_rank_broadcast(
                "sink_scores_scaled",
                graph,
                math::mul(),
                &[scores, scale],
            )?[0];
            let mask = mask.context("Sinks require a mask")?;
            let scores = if graph.outlet_fact(mask)?.datum_type == bool::datum_type() {
                let dropped = graph.add_const("sink_dropped_score", tensor0(f32::NEG_INFINITY))?;
                wire_with_rank_broadcast(
                    "sink_scores_masked",
                    graph,
                    Iff,
                    &[mask, scores, dropped],
                )?[0]
            } else {
                wire_with_rank_broadcast("sink_scores_masked", graph, math::add(), &[scores, mask])?
                    [0]
            };
            let shape = scores_fact.shape.to_tvec();
            let sinks = graph.wire_node(
                "sink_heads",
                AxisOp::Reshape(
                    0,
                    tvec![shape[1].clone() * &shape[2]],
                    tvec![1.to_dim(), shape[1].clone(), shape[2].clone(), 1.to_dim(), 1.to_dim()],
                ),
                &[sinks],
            )?[0];
            let mut sink_shape = shape.clone();
            sink_shape[4] = 1.to_dim();
            let sinks = graph.wire_node(
                "sink_broadcast",
                MultiBroadcastTo::new(sink_shape.into()),
                &[sinks],
            )?[0];
            let logits =
                graph.wire_node("sink_logits", TypedConcat { axis: 4 }, &[scores, sinks])?[0];
            let probabilities = graph.wire_node(
                "sink_softmax",
                Softmax::new(tvec![4], None, SoftmaxKind::Softmax),
                &[logits],
            )?[0];
            return Ok(graph.wire_node(
                "sink_drop",
                tract_core::ops::array::Slice { axis: 4, start: 0.to_dim(), end: shape[4].clone() },
                &[probabilities],
            )?[0]);
        }
        let scale = tensor0(scale).cast_to_dt(compute_dt)?.into_owned();
        if let Some(mask) = mask {
            ensure!(graph.outlet_fact(mask)?.rank() == 5);
            graph
                .wire_node(
                    "att_scaled_masked_softmax",
                    ScaledMaskedSoftmax { scale: scale.into(), post_softmax_mask: false },
                    &[scores, mask],
                )
                .map(|o| o[0])
        } else {
            graph
                .wire_node(
                    "att_softmax",
                    Softmax::new(tvec![rank - 1], None, SoftmaxKind::Softmax),
                    &[scores],
                )
                .map(|o| o[0])
        }
    }

    fn build_sdpa_graph(&self, input_facts: TVec<&TypedFact>) -> TractResult<TypedModel> {
        use change_axes::AxisOp::*;
        let compute_dt = self.effective_compute_dt(&input_facts)?;
        let mut graph = TypedModel::default();
        let mut q = graph.add_source("q", input_facts[0].clone())?;
        let mut k = graph.add_source("k", input_facts[1].clone())?;
        let mut v = graph.add_source("v", input_facts[2].clone())?;
        let mut mask =
            input_facts.get(3).map(|m| graph.add_source("mask", (*m).clone())).transpose()?;

        let sinks =
            input_facts.get(4).map(|s| graph.add_source("sinks", (*s).clone())).transpose()?;

        if input_facts[0].rank() == 3 {
            q = graph.wire_node("reshape_q_heads", Add(1), &[q])?[0];
            k = graph.wire_node("reshape_k_heads", Add(1), &[k])?[0];
            v = graph.wire_node("reshape_v_heads", Add(1), &[v])?[0];
            if let Some(m) = &mut mask {
                *m = graph.wire_node("reshape_m_heads", Add(1), &[*m])?[0];
            }
        }

        let [_, qh, att_rows, _qd] = &*graph.outlet_fact(q)?.shape.clone() else { unreachable!() };
        let [_b, kh, att_cols, kd] = &*graph.outlet_fact(k)?.shape.clone() else { unreachable!() };

        let num_qh = qh.to_usize()?;
        let num_kh = kh.to_usize()?;
        let num_kd = kd.to_usize()?;

        let g = num_qh / num_kh;

        q = graph.wire_node(
            "reshape_q_gha",
            Reshape(1, tvec!(qh.clone()), tvec!(kh.clone(), g.to_dim())),
            &[q],
        )?[0];
        k = graph.wire_node("reshape_k_gha", change_axes::AxisOp::Add(2), &[k])?[0];
        v = graph.wire_node("reshape_v_gha", change_axes::AxisOp::Add(2), &[v])?[0];
        if let Some(m) = &mut mask {
            if graph.outlet_fact(*m)?.shape[1].is_one() {
                *m = graph.wire_node("reshape_m_heads_groups", Add(2), &[*m])?[0];
            } else {
                *m = graph.wire_node(
                    "reshape_m_head_groups",
                    Reshape(1, tvec!(qh.clone()), tvec!(kh.clone(), g.to_dim())),
                    &[*m],
                )?[0];
            }
        }

        let mut scale = self
            .scale
            .as_ref()
            .map(|t| *t.try_as_plain_ram().unwrap().to_scalar::<f32>().unwrap())
            .unwrap_or_else(|| (num_kd as f32).sqrt().recip());

        if self.is_causal {
            mask = Some(
                wire_attention_mask(
                    &mut graph,
                    "sdpa",
                    compute_dt,
                    SdpaMaskMode::Causal,
                    5,
                    att_rows,
                    att_cols,
                )
                .context("Wiring causal mask")?,
            );
        };

        // Unmasked, the scale goes on Q rather than on the much larger score tensor. In f16 it always
        // does: scores can be in range and overflow before they are scaled.
        if mask.is_none() || compute_dt == f16::datum_type() {
            let on_q = tensor0(scale).cast_to_dt(input_facts[0].datum_type)?.into_owned();
            let on_q = graph.add_const("scale", on_q)?;
            q = wire_with_rank_broadcast("scale_q", &mut graph, math::mul(), &[q, on_q])?[0];
            scale = 1.0;
        }

        let scores_einsum = self.wire_einsum("bhgmk,bhgnk->bhgmn", compute_dt)?;
        let scores = graph.wire_node("scores", scores_einsum, &[q, k])?[0];
        if let Some(m) = &mut mask {
            let mdt = graph.outlet_fact(*m)?.datum_type;
            if mdt != compute_dt && mdt != bool::datum_type() {
                *m = graph.wire_node("cast_mask", Cast::new(compute_dt), &[*m])?[0];
            }
        }

        let attention_weights = self
            .wire_softmax(&mut graph, scores, mask, scale, sinks, compute_dt)
            .context("In wire_softmax")?;
        let mut output = graph.wire_node(
            "att_out",
            self.wire_einsum("bhgmn,bhgnv->bhgmv", compute_dt)?,
            &[attention_weights, v],
        )?[0];
        output = graph.wire_node(
            "reshape_out_gha",
            Reshape(1, tvec!(kh.clone(), g.to_dim()), tvec!(qh.clone())),
            &[output],
        )?[0];
        if input_facts[0].rank() == 3 {
            output = graph.wire_node("reshape_out_heads", Rm(1), &[output])?[0];
        }
        if graph.outlet_fact(output)?.datum_type != input_facts[0].datum_type {
            output =
                graph.wire_node("cast_output", Cast::new(input_facts[0].datum_type), &[output])?[0];
        }
        graph.select_output_outlets(&[output])?;
        Ok(graph)
    }

    pub fn patch_sdpa(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        let input_facts = model.node_input_facts(node.id)?;
        let subgraph = self.build_sdpa_graph(input_facts)?;

        let mut patch = TypedModelPatch::new(format!("Explode SDPA node {}", node.name));
        patch.model = subgraph.into_decluttered()?;

        let body_inputs = patch.model.input_outlets()?;
        for (i, body_input_outlet) in body_inputs.iter().enumerate() {
            patch.taps.insert(*body_input_outlet, node.inputs[i]);
        }

        let body_outputs = patch.model.output_outlets()?;
        patch.shunt_outside(model, node.id.into(), body_outputs[0])?;
        Ok(Some(patch))
    }
}

tract_core::declare_knob!(
    prepare TRACT_FLASH_SDPA_MIN_SEQ_LEN,
    usize,
    0,
    "Minimum K/V sequence length for head-parallel flash SDPA on CPU; below it the decomposed matmul+softmax path is used."
);

/// Minimum K/V sequence length at which an f32 `Sdpa` lowers to the (head-parallel)
/// `FlashSdpaOp` on CPU. Shorter sequences fall back to the decomposed matmul+softmax
/// path. Override with `TRACT_FLASH_SDPA_MIN_SEQ_LEN`; default `0` = always flash
/// (head-parallel flash beat the decomposed path at every sequence length measured on
/// Apple M1, 128–4096; raise this on low-core hosts where short-seq decompose wins).
fn flash_min_seq_len() -> usize {
    TRACT_FLASH_SDPA_MIN_SEQ_LEN.get()
}

impl Op for Sdpa {
    fn name(&self) -> StaticName {
        "SDPA".into()
    }
    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!("scale: {:?}", self.scale)])
    }
    op_as_typed_op!();
}

impl EvalOp for Sdpa {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let input_facts: TVec<TypedFact> = inputs
            .iter()
            .map(|tv| TypedFact::try_from(tv.clone().into_arc_tensor()))
            .collect::<TractResult<_>>()?;
        let input_fact_refs: TVec<&TypedFact> = input_facts.iter().collect();
        let body =
            self.build_sdpa_graph(input_fact_refs).context("Wiring adhoc fallback graph ")?;
        let plan = TypedSimplePlan::new(body)?;
        plan.run(inputs)
    }
}

impl TypedOp for Sdpa {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!((3..=5).contains(&inputs.len()));
        if let Some(sinks) = inputs.get(4) {
            ensure!(inputs[0].rank() == 4 && sinks.rank() == 1);
            ensure!(sinks.shape[0] == inputs[0].shape[1]);
            ensure!(
                sinks.datum_type == DatumType::F32
                    && self.effective_compute_dt(inputs)? == DatumType::F32
            );
        }
        if self.is_causal {
            ensure!(inputs.len() == 3, "Mask cannot be provided if is_causal=true")
        };
        let rank = inputs[0].rank();
        ensure!(rank == 3 || rank == 4, "Input tensors must be 3D or 4D");
        ensure!(
            inputs[..3].iter().map(|it| it.rank()).all(|r| r == rank),
            "Q, K and V should have the same rank {}",
            rank
        );
        let mask = inputs.get(3);
        ensure!(mask.is_none_or(|m| m.rank() == rank));

        let q_shape = &inputs[0].shape.dims();
        let k_shape = &inputs[1].shape.dims();
        let v_shape = &inputs[2].shape.dims();

        ensure!(
            q_shape[0] == k_shape[0]
                && q_shape[0] == v_shape[0]
                && mask.as_ref().is_none_or(|m| m.shape[0].is_one() || m.shape[0] == q_shape[0])
        );

        if rank == 4 {
            let q_heads = q_shape[1].to_i64()?;
            let k_heads = k_shape[1].to_i64()?;
            let v_heads = v_shape[1].to_i64()?;
            ensure!(k_heads == v_heads, "K and V must have the same number of heads.");
            ensure!(
                q_heads % k_heads == 0,
                "Q heads ({}) must be a multiple of K/V heads ({})",
                q_heads,
                k_heads
            );
            ensure!(
                mask.as_ref().is_none_or(|m| m.shape[1].is_one() || m.shape[1] == q_heads.into())
            );
        }

        let output_shape = match rank {
            3 => {
                if let (&[b, seq_len, _], &[_, _, out_dim]) = (q_shape, v_shape) {
                    tvec!(b.clone(), seq_len.clone(), out_dim.clone())
                } else {
                    unreachable!()
                }
            }
            4 => {
                if let (&[b, n_heads, seq_len, _], &[_, _, _, out_dim]) = (q_shape, v_shape) {
                    tvec!(b.clone(), n_heads.clone(), seq_len.clone(), out_dim.clone())
                } else {
                    unreachable!()
                }
            }
            _ => unreachable!(),
        };

        let out_fact = inputs[0].datum_type().unwrap().fact(output_shape);
        Ok(tvec!(out_fact))
    }

    fn cost(&self, inputs: &[&TypedFact]) -> TractResult<TVec<(Cost, TDim)>> {
        let dt = inputs[0].datum_type;
        let rank = inputs[0].rank();
        let q = &inputs[0].shape;
        let k = &inputs[1].shape;
        let v = &inputs[2].shape;
        // rank 3: [B, S_q, D_k], rank 4: [B, H, S_q, D_k]
        let (batch, heads, s_q, d_k) = if rank == 4 {
            (q[0].clone(), q[1].clone(), q[2].clone(), q[3].clone())
        } else {
            (q[0].clone(), 1.to_dim(), q[1].clone(), q[2].clone())
        };
        let s_k = k[rank - 2].clone();
        let d_v = v[rank - 1].clone();
        // Q*K^T: B*H*S_q*S_k*D_k, attn*V: B*H*S_q*S_k*D_v
        let fma = batch * &heads * &s_q * &s_k * (d_k + d_v);
        Ok(tvec!((Cost::FMA(dt), fma)))
    }

    fn codegen(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        // FlashSdpaOp accumulates in f32 whatever the input floats are, so an f16
        // accumulator request is satisfied (with extra precision) as well.
        let compute_dt = self.effective_compute_dt(&model.node_input_facts(node.id)?)?;
        if node.inputs.len() < 5 && (compute_dt.is::<f32>() || compute_dt.is::<f16>()) {
            // FlashSdpaOp requires Q and V to share the same head dim (last axis).
            // When they differ (MLA / diff-head-sizes attention), fall back to the
            // generic SDPA expansion instead.
            let q_head_dim = model.outlet_fact(node.inputs[0])?.shape.last().cloned();
            let v_head_dim = model.outlet_fact(node.inputs[2])?.shape.last().cloned();
            // Heuristic: very short K/V sequences are faster through the decomposed
            // matmul+softmax path (tract's optimized multipliers) than through the
            // block-wise flash kernel. The head-parallel FlashSdpaOp wins at longer
            // sequences (and always on memory). Threshold is tunable; default 0 keeps
            // flash for every sequence — see `flash_min_seq_len`.
            let k_fact = model.outlet_fact(node.inputs[1])?;
            let kv_len = k_fact.shape.get(k_fact.rank() - 2).and_then(|d| d.to_usize().ok());
            let too_short = kv_len.is_some_and(|n| n < flash_min_seq_len());
            if q_head_dim == v_head_dim && !too_short {
                // A cache feeding this attention and nothing else is grown in place
                // instead, the fused op running the same kernel over its own buffers.
                if let Some(patch) =
                    crate::ops::inplace_kv_cache::fuse_inplace_kv_sdpa(model, node, self)?
                {
                    return Ok(Some(patch));
                }
                let scale = self.scale.as_ref().map(|t| t.cast_to_scalar()).transpose()?;
                let op = FlashSdpaOp { causal: self.is_causal, scale };
                TypedModelPatch::replace_single_op(model, node, &node.inputs, op).map(Some)
            } else {
                self.patch_sdpa(model, node)
                    .context("Wiring fallback SDPA (short seq / diff head dims)")
            }
        } else {
            self.patch_sdpa(model, node).context("Wiring fallback SDPA")
        }
    }
    as_op!();
}

// KV cache broadcast is: input -> concat -> AddAxis -> Broadcast -> Reshape
pub fn match_broadcast_kv_cache_pattern(
    model: &TypedModel,
    start_outlet: OutletId,
) -> TractResult<Option<OutletId>> {
    // Find Reshape node
    let reshape_node = model.node(start_outlet.node);
    rule_if!(
        reshape_node.op_is::<change_axes::AxisOp>()
            && matches!(
                reshape_node.op_as::<change_axes::AxisOp>().unwrap(),
                change_axes::AxisOp::Reshape(1, _, _)
            )
    );

    // Find broadcast node
    rule_if_some!(broadcast_node = model.previous_node(reshape_node));
    rule_if!(broadcast_node.op_is::<MultiBroadcastTo>());

    // Find add axis node
    rule_if_some!(unsqueeze_node = model.previous_node(broadcast_node));
    rule_if!(
        unsqueeze_node.op_is::<change_axes::AxisOp>()
            && matches!(
                unsqueeze_node.op_as::<change_axes::AxisOp>().unwrap(),
                change_axes::AxisOp::Add(2)
            )
    );

    fn is_concat(model: &TypedModel, n: &Node<TypedFact, Box<dyn TypedOp>>) -> bool {
        n.op_is::<TypedConcat>()
            && n.inputs.len() == 2
            && n.outputs.len() == 1
            && model.outputs.contains(&n.id.into())
    }

    fn is_dynkv(n: &Node<TypedFact, Box<dyn TypedOp>>) -> bool {
        n.op_is::<DynKeyValueCache>() && n.inputs.len() == 1 && n.outputs.len() == 1
    }

    // Find concat or dyn kvcache node, looking through layout-preserving ops
    // (dtype casts, rope applied at cache-read time) on the unrepeated branch.
    let mut node = model.node(unsqueeze_node.inputs[0].node);
    while node.op_is::<Cast>() || node.op_is::<crate::ops::apply_rope::ApplyRope>() {
        node = model.node(node.inputs[0].node);
    }
    rule_if!(is_concat(model, node) || is_dynkv(node));

    let kv_outlet = unsqueeze_node.inputs[0];
    if is_dynkv(node) {
        return Ok(Some(kv_outlet));
    }

    // node is concat, we need to check one input is a source
    let input0_node = model.node(node.inputs[0].node);
    let input1_node = model.node(node.inputs[1].node);
    if input0_node.op_is::<TypedSource>() || input1_node.op_is::<TypedSource>() {
        return Ok(Some(kv_outlet));
    }

    Ok(None)
}

pub fn fuse_kv_cache_broadcast_rule(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    node_name: &str,
    op: &Sdpa,
) -> TractResult<Option<TypedModelPatch>> {
    rule_if_some!(new_k_outlet = match_broadcast_kv_cache_pattern(model, node.inputs[1])?);
    rule_if_some!(new_v_outlet = match_broadcast_kv_cache_pattern(model, node.inputs[2])?);

    let mut patch = TypedModelPatch::default();
    let mut new_sdpa_inputs = node.inputs.clone();
    new_sdpa_inputs[1] = new_k_outlet;
    new_sdpa_inputs[2] = new_v_outlet;

    let tapped_inputs = patch.taps(model, &new_sdpa_inputs)?;

    let new_sdpa_node = patch.wire_node(
        format!("{}.sdpa_fused_kv_broadcast", node_name),
        op.clone(),
        &tapped_inputs,
    )?;

    patch.shunt_outside(model, node.id.into(), new_sdpa_node[0])?;

    Ok(Some(patch))
}

pub enum SdpaMaskMode {
    Neutral,
    Causal,
}

pub fn wire_attention_mask(
    model: &mut TypedModel,
    prefix: &str,
    dt: DatumType,
    mode: SdpaMaskMode,
    rank: usize,
    q_len: &TDim,
    kv_len: &TDim,
) -> TractResult<OutletId> {
    let s_plus_p_outlet = model.add_const(prefix.to_string() + ".S_P", tensor0(kv_len.clone()))?;
    let p_outlet = model.add_const("P", tensor0(kv_len.clone() - q_len.clone()))?;

    let zero = model.add_const(prefix.to_string() + ".P", tensor0(TDim::Val(0)))?;
    let range_increment = model.add_const(prefix.to_string() + ".mask_s", tensor0(TDim::Val(1)))?;
    let s_range = model.wire_node(
        prefix.to_string() + ".mask_s_range",
        tract_core::ops::array::Range::new(q_len.clone()),
        &[p_outlet, s_plus_p_outlet, range_increment],
    )?;
    let s_plus_p_range = model.wire_node(
        prefix.to_string() + ".mask_s+p_range",
        tract_core::ops::array::Range::new(kv_len.clone()),
        &[zero, s_plus_p_outlet, range_increment],
    )?;
    let s_range_add_axis =
        model.wire_node(prefix.to_string() + ".mask_s_range.add_axis", AxisOp::Add(1), &s_range)?
            [0];
    let s_plus_p_range_add_axis = model.wire_node(
        prefix.to_string() + ".mask_s_plus_p_range.add_axis",
        AxisOp::Add(0),
        &s_plus_p_range,
    )?[0];

    let greater = model.wire_node(
        prefix.to_string() + ".mask.greater",
        tract_core::ops::binary::TypedBinOp(tract_core::ops::logic::comp_gt(), None),
        &[s_plus_p_range_add_axis, s_range_add_axis],
    )?[0];
    let cast_greater =
        model.wire_node(prefix.to_string() + ".mask.greater.cast", Cast::new(dt), &[greater])?[0];

    let multiplier = match mode {
        SdpaMaskMode::Causal => model.add_const("P", dt.min_value())?,
        SdpaMaskMode::Neutral => model.add_const("P", Tensor::zero_scalar_dt(dt)?)?,
    };
    let mask = wire_with_rank_broadcast(
        prefix.to_string() + ".2d",
        model,
        mul(),
        &[cast_greater, multiplier],
    )?[0];
    let reshaped_mask = model.wire_node(
        prefix,
        AxisOp::Reshape(0, tvec![], tvec![TDim::Val(1); rank - 2]),
        &[mask],
    )?[0];
    Ok(reshaped_mask)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::apply_rope::ApplyRope;
    use tract_core::ops::array::MultiBroadcastTo;
    use tract_core::ops::nn::Reduce;

    fn seq_tensor(shape: &[usize], seed: f32) -> Tensor {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37 + seed).sin() * 0.5).collect();
        Tensor::from_shape(shape, &v).unwrap()
    }

    /// The torch-exported GQA idiom: the repeat-interleave chain sits on top of
    /// cache-read Cast/ApplyRope ops. The fusion must look through them and hand
    /// the unrepeated K/V to the (GQA-aware) Sdpa.
    #[test]
    fn fuse_kv_broadcast_through_cast_and_rope() -> TractResult<()> {
        let (b, hq, hkv, s, d) = (1usize, 4usize, 2usize, 6usize, 8usize);
        let g = hq / hkv;
        let mut model = TypedModel::default();
        let dim = |x: usize| x.to_dim();
        let q = model.add_source("q", f32::fact([b, hq, s, d]))?;
        let knew = model.add_source("k", f32::fact([b, hkv, s, d]))?;
        let vnew = model.add_source("v", f32::fact([b, hkv, s, d]))?;
        let p_sym = model.sym("P");
        let mkcache = |nm: &str| DynKeyValueCache {
            name: nm.to_string(),
            axis: 2,
            past_sequence_fact: f32::fact([dim(b), dim(hkv), p_sym.clone().into(), dim(d)]),
            input_sequence_fact: f32::fact([b, hkv, s, d]),
        };
        let kc = model.wire_node("kc", mkcache("kc"), &[knew])?[0];
        let vc = model.wire_node("vc", mkcache("vc"), &[vnew])?[0];
        let cos = model
            .add_const("cos", seq_tensor(&[1, 1, s, d], 1.5).cast_to::<f16>()?.into_owned())?;
        let sin = model
            .add_const("sin", seq_tensor(&[1, 1, s, d], 2.5).cast_to::<f16>()?.into_owned())?;
        let k16 = model.wire_node("k.cast16", Cast::new(f16::datum_type()), &[kc])?[0];
        let kroped = model.wire_node("k.rope", ApplyRope, &[k16, cos, sin])?;
        let k32 = model.wire_node("k.cast32", Cast::new(f32::datum_type()), &kroped)?[0];

        let mut repeat = |name: &str, outlet: OutletId| -> TractResult<OutletId> {
            let unsq =
                model.wire_node(format!("{name}.unsq"), change_axes::AxisOp::Add(2), &[outlet])?[0];
            let bc = model.wire_node(
                format!("{name}.bc"),
                MultiBroadcastTo::new(tvec![dim(b), dim(hkv), dim(g), dim(s), dim(d)].into()),
                &[unsq],
            )?[0];
            Ok(model.wire_node(
                format!("{name}.reshape"),
                change_axes::AxisOp::Reshape(1, tvec![dim(hkv), dim(g)], tvec![dim(hkv * g)]),
                &[bc],
            )?[0])
        };
        let krep = repeat("k", k32)?;
        let vrep = repeat("v", vc)?;

        let sdpa = Sdpa {
            scale: None,
            out_dt: f32::datum_type(),
            compute_dt: Some(f32::datum_type()),
            is_causal: false,
        };
        let out = model.wire_node("sdpa", sdpa, &[q, krep, vrep])?;
        // keep a single output to compare
        let red = model.wire_node(
            "sum",
            Reduce::new(tvec![0, 1, 2, 3], tract_core::ops::nn::Reducer::Sum),
            &out,
        )?;
        model.select_output_outlets(&red)?;

        let reference = model.clone().into_runnable()?;
        let mut fused_model = model.clone();
        Rewriter::default()
            .with_rule_for("detect-sdpa-kv-cache-broadcast", fuse_kv_cache_broadcast_rule)
            .rewrite(&(), &mut fused_model)?;
        ensure!(
            fused_model.nodes().iter().filter(|n| n.op_is::<MultiBroadcastTo>()).count() == 0,
            "broadcasts should be fused away"
        );
        let fused = fused_model.into_runnable()?;

        let qv = seq_tensor(&[b, hq, s, d], 0.1);
        let kv = seq_tensor(&[b, hkv, s, d], 0.2);
        let vv = seq_tensor(&[b, hkv, s, d], 0.3);
        let r = reference
            .spawn()?
            .run(tvec![qv.clone().into(), kv.clone().into(), vv.clone().into()])?
            .remove(0);
        let f = fused.spawn()?.run(tvec![qv.into(), kv.into(), vv.into()])?.remove(0);
        r.close_enough(&f, Approximation::Approximate)?;
        Ok(())
    }

    /// With sinks, a bool mask drops the scores where it is false, as the
    /// additive mask that is 0 where it is true and -inf where it is false.
    #[test]
    fn sinks_bool_mask_matches_additive() -> TractResult<()> {
        let op = Sdpa {
            scale: None,
            out_dt: f32::datum_type(),
            compute_dt: Some(f32::datum_type()),
            is_causal: false,
        };
        let q = seq_tensor(&[1, 2, 4, 8], 1.0);
        let k = seq_tensor(&[1, 2, 5, 8], 2.0);
        let v = seq_tensor(&[1, 2, 5, 8], 3.0);
        let keep: Vec<bool> = (0..20).map(|i| i % 3 != 0).collect();
        let additive: Vec<f32> =
            keep.iter().map(|&k| if k { 0.0 } else { f32::NEG_INFINITY }).collect();
        let bool_mask = Tensor::from_shape(&[1, 1, 4, 5], &keep)?;
        let additive_mask = Tensor::from_shape(&[1, 1, 4, 5], &additive)?;
        let sinks = tensor1(&[0.5f32, -0.5]);
        let run = |mask: Tensor| {
            op.eval(
                &EvalContext::out_of_plan(),
                tvec![
                    q.clone().into(),
                    k.clone().into(),
                    v.clone().into(),
                    mask.into(),
                    sinks.clone().into()
                ],
            )
        };
        let b = run(bool_mask)?.remove(0);
        let a = run(additive_mask)?.remove(0);
        b.close_enough(&a, Approximation::Approximate)
    }
}
