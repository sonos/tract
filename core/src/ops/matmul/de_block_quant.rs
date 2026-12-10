use tract_linalg::block_quant::{
    BlockQuant, BlockQuantFact, BlockQuantStorage, Q2_0_T, Q4_0, ggml_formats,
};

use crate::internal::*;
use crate::ops::einsum::einsum_matmul::EinSumMatMul;
use crate::ops::konst::Const;
use crate::transform::ModelTransform;
use tract_itertools::Itertools;

/// `block_quant(format: "Q4_K")`: the block format the transform quantizes to, Q4_0 when
/// left out. One of Q4_0, Q2_0_T or the ggml formats (Q8_0, Q4_K, Q5_K, Q6_K, IQ2_S).
#[derive(Debug, serde::Deserialize)]
pub struct BlockQuantConfig {
    #[serde(default = "BlockQuantConfig::default_format")]
    pub format: String,
}

impl BlockQuantConfig {
    fn default_format() -> String {
        Q4_0.to_string()
    }
}

impl Default for BlockQuantConfig {
    fn default() -> Self {
        BlockQuantConfig { format: Self::default_format() }
    }
}

/// Quantizes every constant rank-2 matmul weight whose K is whole blocks to one block format,
/// with that format's reference quantizer. A uniform test facility, not a quantization recipe.
#[derive(Debug)]
pub struct BlockQuantTransform(pub Box<dyn BlockQuant>);

impl Default for BlockQuantTransform {
    fn default() -> Self {
        BlockQuantTransform(Box::new(Q4_0))
    }
}

impl BlockQuantTransform {
    pub fn from_config(config: BlockQuantConfig) -> TractResult<Self> {
        let name = config.format;
        let formats = [&Q4_0 as &dyn BlockQuant, &Q2_0_T].into_iter().chain(ggml_formats());
        let known = formats.clone().map(|f| f.to_string()).join(", ");
        let format = formats
            .into_iter()
            .find(|f| f.to_string() == name)
            .with_context(|| format!("Unknown block format {name:?}, expected one of {known}"))?;
        Ok(BlockQuantTransform(dyn_clone::clone_box(format)))
    }
}

impl ModelTransform for BlockQuantTransform {
    fn name(&self) -> StaticName {
        "block_quant".into()
    }

    fn transform(&self, model: &mut TypedModel) -> TractResult<()> {
        crate::ops::einsum::einsum_matmul::detect_all(model)?;
        Rewriter::<BlockQuantTransform>::default()
            .with_rule_for("block_quant_einsum_weights", block_quant_einsum_weights)
            .rewrite(self, model)?;
        crate::ops::einsum::einsum_matmul::flatten_all(model)?;
        Ok(())
    }
}

fn block_quant_einsum_weights(
    ctx: &BlockQuantTransform,
    model: &TypedModel,
    node: &TypedNode,
    prefix: &str,
    op: &EinSumMatMul,
) -> TractResult<Option<TypedModelPatch>> {
    rule_if!(node.inputs.len() == 2);
    let format = &*ctx.0;
    for (slot, fact) in model.node_input_facts(node.id)?.iter().enumerate() {
        let Some(a) = fact.konst.as_ref() else { continue };
        if a.rank() != 2 {
            continue;
        };
        if op.k_axis().inputs[slot][0] == 0 {
            let mut patch = TypedModelPatch::default();
            let mut taps = patch.taps(model, &node.inputs)?;
            taps[slot] = patch.wire_node(
                format!("{}.t_{}", node.name, slot),
                AxisOp::Move(1, 0),
                &[taps[slot]],
            )?[0];
            let mut new_op = op.clone();
            new_op.op.axes = op
                .op
                .axes
                .clone()
                .remove_axis_occurency(InOut::In(slot), 0)?
                .with_extra_axis_occurency(op.k_axis, InOut::In(slot), 1)?;
            let output = patch.wire_node(prefix, new_op, &taps)?;
            patch.shunt_outside(model, node.id.into(), output[0])?;
            return Ok(Some(patch));
        }
        if !a.shape()[1].is_multiple_of(format.block_len()) {
            continue;
        }
        let mut patch = TypedModelPatch::default();
        let weights = if a.datum_type() == f16::datum_type() {
            format.quant_f16(a.try_as_plain_ram()?.as_slice::<f16>()?)?
        } else {
            format.quant_f32(a.cast_to::<f32>()?.try_as_plain_ram()?.as_slice::<f32>()?)?
        };
        let act_slot = 1 - slot;
        let name = &model.node(node.inputs[slot].node).name;
        let m = a.shape()[0];
        let k = a.shape()[1];
        let bqs = BlockQuantStorage::new(dyn_clone::clone_box(format), m, k, Arc::new(weights))?;
        let fact =
            Box::new(BlockQuantFact::new(dyn_clone::clone_box(bqs.format()), tvec!(1, m, k)));
        let weights = patch.wire_node(
            format!("{name}.bq"),
            Const::new_with_exotic_fact(
                Arc::new(bqs.into_tensor_with_shape(a.datum_type(), &[1, m, k])),
                fact,
            )?,
            &[],
        )?;
        let tap = patch.tap_model(model, node.inputs[act_slot])?;
        // Block-quant tensor is rank 3 [G=1, M, K]; add a group dim to the weight's axes
        let mut new_op = op.op.clone();
        new_op.axes = new_op.axes.with_extra_axis('G', InOut::In(slot), 0)?;
        let inputs = if slot == 0 { [weights[0], tap] } else { [tap, weights[0]] };
        let wire = patch.wire_node(prefix, new_op, &inputs)?;
        patch.shunt_outside(model, node.id.into(), wire[0])?;
        return Ok(Some(patch));
    }
    Ok(None)
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::ops::einsum::EinSum;

    // Deterministic varied fill so quantization is actually exercised.
    fn fill(shape: &[usize], seed: usize) -> Tensor {
        let n: usize = shape.iter().product();
        let data: Vec<f32> =
            (0..n).map(|i| (((i * 13 + seed * 7) % 29) as f32 - 14.0) / 14.0).collect();
        Tensor::from_shape(shape, &data).unwrap()
    }

    fn build(axes: &str, x_shape: &[usize], w: &Tensor) -> TractResult<TypedModel> {
        let mut model = TypedModel::default();
        let x = model.add_source("x", f32::fact(x_shape))?;
        let w = model.wire_node("w", Const::new(w.clone().into_arc_tensor())?, &[])?[0];
        let out = model.wire_node("mm", EinSum::new(axes.parse()?, f32::datum_type()), &[x, w])?;
        model.select_output_outlets(&out)?;
        model.into_decluttered()
    }

    fn eval(model: TypedModel, x: &Tensor) -> TractResult<Tensor> {
        let out = model.into_runnable()?.run(tvec!(x.clone().into_tvalue()))?;
        Ok(out[0].clone().into_tensor())
    }

    // `X @ W` with W a rank-2 const (`w_k_axis` = contraction axis within W).
    // Asserts BlockQuantTransform both applies AND computes `X @ Q4_0(W)` correctly:
    // reference uses the same Q4_0-dequantized W, isolating operand wiring from quant error.
    fn check(axes: &str, x_shape: &[usize], w_shape: &[usize], w_k_axis: usize) -> TractResult<()> {
        check_format(&Q4_0, axes, x_shape, w_shape, w_k_axis)
    }

    fn check_format(
        format: &dyn BlockQuant,
        axes: &str,
        x_shape: &[usize],
        w_shape: &[usize],
        w_k_axis: usize,
    ) -> TractResult<()> {
        let x = fill(x_shape, 1);
        let w = fill(w_shape, 2);

        // Blocks run along the last axis, so dequantize with k moved last, then back.
        let last = w.rank() - 1;
        let w_deq = format
            .simulate_precision_loss(w.clone().move_axis(w_k_axis, last)?, last)?
            .move_axis(last, w_k_axis)?;
        let reference = eval(build(axes, x_shape, &w_deq)?, &x)?;

        let mut quant = build(axes, x_shape, &w)?;
        BlockQuantTransform(dyn_clone::clone_box(format)).transform(&mut quant)?;
        ensure!(
            quant.nodes().iter().any(|n| n.name.ends_with(".bq")),
            "{format}: no weight was quantized"
        );
        let got = eval(quant, &x)?;

        got.close_enough(&reference, Approximation::Approximate)
            .with_context(|| format!("{format}"))
    }

    #[test]
    fn block_quant_to_ggml_formats() -> TractResult<()> {
        for format in ggml_formats() {
            check_format(format, "mk,kn->mn", &[7, 256], &[256, 256], 0)?;
        }
        Ok(())
    }

    #[test]
    fn block_quant_to_q2_0_t() -> TractResult<()> {
        check_format(&Q2_0_T, "mk,kn->mn", &[7, 256], &[256, 256], 0)
    }

    #[test]
    fn block_quant_format_from_config() -> TractResult<()> {
        let parse = |format: &str| {
            BlockQuantTransform::from_config(BlockQuantConfig { format: format.into() })
        };
        assert_eq!(BlockQuantTransform::from_config(Default::default())?.0.to_string(), "Q4_0");
        assert_eq!(parse("Q4_K")?.0.to_string(), "Q4_K");
        assert_eq!(parse("Q2_0_T")?.0.to_string(), "Q2_0_T");
        assert!(parse("Q3_K").is_err());
        Ok(())
    }

    #[test]
    fn block_quant_xw_rank2() -> TractResult<()> {
        // plain 2D, ONNX X@W orientation: X[m,k] @ W[k,n], k is W axis 0
        check("mk,kn->mn", &[7, 256], &[256, 256], 0)
    }

    #[test]
    fn block_quant_xw_batched() -> TractResult<()> {
        // BERT-style: X[b,m,k] @ W[k,n] -> [b,m,n]
        check("bmk,kn->bmn", &[2, 7, 256], &[256, 256], 0)
    }

    #[test]
    fn block_quant_weights_already_nk() -> TractResult<()> {
        // canonical orientation (k inner on W): X[m,k] @ W[n,k], k is W axis 1
        check("mk,nk->mn", &[7, 256], &[256, 256], 1)
    }

    #[test]
    fn block_quant_leaves_partial_blocks() -> TractResult<()> {
        // a mel filter bank: k = 201 is not whole Q4_0 blocks, so W stays plain and exact
        let x = fill(&[7, 201], 1);
        let w = fill(&[128, 201], 2);
        let reference = eval(build("mk,nk->mn", &[7, 201], &w)?, &x)?;
        let mut model = build("mk,nk->mn", &[7, 201], &w)?;
        BlockQuantTransform::default().transform(&mut model)?;
        ensure!(
            model
                .nodes()
                .iter()
                .all(|n| n.op_as::<Const>().is_none_or(|c| c.exotic_fact().is_none()))
        );
        eval(model, &x)?.close_enough(&reference, Approximation::Exact)
    }
}
