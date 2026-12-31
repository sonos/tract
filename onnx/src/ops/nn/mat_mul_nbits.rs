use crate::model::ParsingContext;
use crate::pb::NodeProto;
use tract_core::ops::cast::cast;
use tract_core::ops::einsum::EinSum;
use tract_core::ops::konst::Const;
use tract_core::ops::math::add;
use tract_core::ops::nn::{Reduce, Reducer};
use tract_hir::internal::*;
use tract_hir::ops::logic::wire_with_rank_broadcast;
use tract_linalg::block_quant::{
    BlockQuant, BlockQuantFact, BlockQuantStorage, Q2_0_T, Q4_0, Q8_0,
};

/// Imports com.microsoft MatMulNBits with 2-, 4-, or 8-bit constant weights and optional
/// packed uint8 zero points and bias.
pub fn mat_mul_nbits(
    _ctx: &ParsingContext,
    node: &NodeProto,
) -> TractResult<(Box<dyn InferenceOp>, Vec<String>)> {
    let k: usize = node.get_attr("K")?;
    let n: usize = node.get_attr("N")?;
    let bits: usize = node.get_attr_opt("bits")?.unwrap_or(4);
    let block_size: usize = node.get_attr("block_size")?;
    ensure!(
        matches!(bits, 2 | 4 | 8),
        "MatMulNBits: only bits=2, bits=4, and bits=8 are supported (got {bits})"
    );
    ensure!(block_size > 0, "MatMulNBits: block_size must be positive");
    if bits == 8 {
        let weight_prepacked: i64 = node.get_attr_opt("weight_prepacked")?.unwrap_or(0);
        ensure!(weight_prepacked == 0, "MatMulNBits: prepacked 8-bit weights are unsupported");
    }
    let mut opt = crate::model::optional_inputs(node).skip(3);
    let zp_input = opt.next().unwrap();
    let gidx_input = opt.next().unwrap();
    let bias_input = opt.next().unwrap();
    ensure!(gidx_input.is_none(), "MatMulNBits: g_idx (act-order) is unsupported");
    Ok((expand(MatMulNBits { k, n, bits, block_size, zp_input, bias_input }), vec![]))
}

/// Evaluates the constant cone feeding `outlet`, so a weight reachable only through constant
/// ops reads back as a constant. `None` when the cone is not entirely constant: a node that
/// cannot be evaluated out of plan, or one whose inputs are not themselves constant, stops the
/// walk.
///
/// Reads the graph and never edits it: this runs mid-translation, where the model has no
/// outputs yet, so `ModelPatch::apply` would collect constants whose other consumers are still
/// to be translated. The cone left behind is dropped by the compaction after translation.
fn fold_const_cone(model: &TypedModel, outlet: OutletId) -> TractResult<Option<Arc<Tensor>>> {
    let order =
        tract_core::model::order::eval_order_for_nodes(&model.nodes, &[], &[outlet.node], &[])?;
    let mut values: HashMap<OutletId, Arc<Tensor>> = HashMap::default();
    for n in order {
        let node = model.node(n);
        for (slot, o) in node.outputs.iter().enumerate() {
            if let Some(k) = &o.fact.konst {
                values.insert(OutletId::new(n, slot), k.clone());
            }
        }
        if node.inputs.is_empty() || values.contains_key(&OutletId::new(n, 0)) {
            continue;
        }
        let Some(inputs) = node
            .inputs
            .iter()
            .map(|i| values.get(i).cloned().map(|t| t.into_tvalue()))
            .collect::<Option<TVec<_>>>()
        else {
            continue;
        };
        let Some(outputs) = node.op.eval_out_of_plan(inputs)? else { continue };
        for (slot, output) in outputs.into_iter().enumerate() {
            values.insert(OutletId::new(n, slot), output.into_arc_tensor());
        }
    }
    Ok(values.remove(&outlet))
}

#[derive(Debug, Clone)]
struct MatMulNBits {
    k: usize,
    n: usize,
    bits: usize,
    block_size: usize,
    zp_input: Option<usize>,
    bias_input: Option<usize>,
}

impl Expansion for MatMulNBits {
    fn name(&self) -> StaticName {
        "MatMulNBits".into()
    }

    fn rules<'r, 'p: 'r, 's: 'r>(
        &'s self,
        s: &mut Solver<'r>,
        inputs: &'p [TensorProxy],
        outputs: &'p [TensorProxy],
    ) -> InferenceResult {
        check_output_arity(outputs, 1)?;
        s.equals(&outputs[0].datum_type, &inputs[0].datum_type)?;
        let n = self.n.to_dim();
        s.given(&inputs[0].rank, move |s, rank| {
            let rank = rank as usize;
            s.equals(&outputs[0].rank, rank as i64)?;
            for ax in 0..rank - 1 {
                s.equals(&outputs[0].shape[ax], &inputs[0].shape[ax])?;
            }
            s.equals(&outputs[0].shape[rank - 1], n.clone())
        })?;
        Ok(())
    }

    fn wire(
        &self,
        prefix: &str,
        model: &mut TypedModel,
        inputs: &[OutletId],
    ) -> TractResult<TVec<OutletId>> {
        let (k, n, bits, block_size) = (self.k, self.n, self.bits, self.block_size);
        let n_blocks = k.div_ceil(block_size);
        let per_byte = 8 / bits;
        let blob = block_size.div_ceil(per_byte);
        let zp_blob = n_blocks.div_ceil(per_byte);
        let mask = ((1u16 << bits) - 1) as u8;
        let (default_zero, base) = match bits {
            2 => (2f32, 1f32),
            4 => (8f32, 8f32),
            8 => (128f32, 128f32),
            _ => unreachable!(),
        };

        // Read the constant quantized weight, scales and (optional) zero points. The weight
        // need not be an initializer: tied-embedding exports reach it through a reshape, and
        // 2-bit ones through a lookup table, both constant expressions.
        let b_k = match model.outlet_fact(inputs[1])?.konst.clone() {
            Some(k) => k,
            None => fold_const_cone(model, inputs[1])?
                .context("MatMulNBits: quantized weight B must be a constant")?,
        };
        let b_plain = b_k.try_as_plain_ram()?;
        let b: &[u8] = b_plain.as_slice()?;
        let scales_k = model
            .outlet_fact(inputs[2])?
            .konst
            .clone()
            .context("MatMulNBits: scales must be a constant")?;
        let scales_f = scales_k.cast_to::<f32>()?;
        let scales_plain = scales_f.try_as_plain_ram()?;
        let scales: &[f32] = scales_plain.as_slice()?;
        let zp_k = if let Some(i) = self.zp_input {
            Some(
                model
                    .outlet_fact(inputs[i])?
                    .konst
                    .clone()
                    .context("MatMulNBits: zero_points must be a constant")?,
            )
        } else {
            None
        };
        let zp_plain = match &zp_k {
            Some(t) => Some(t.try_as_plain_ram()?),
            None => None,
        };
        let zp: Option<&[u8]> = match &zp_plain {
            Some(p) => Some(p.as_slice::<u8>()?),
            None => None,
        };

        if bits == 8 {
            ensure!(b.len() == n * n_blocks * blob, "MatMulNBits: unexpected weight size");
            ensure!(scales.len() == n * n_blocks, "MatMulNBits: unexpected scales size");
            ensure!(
                zp.is_none_or(|zp| zp.len() == n * zp_blob),
                "MatMulNBits: unexpected zero_points size"
            );
        }

        let can_pack = block_size.is_multiple_of(32)
            && k.is_multiple_of(32)
            && match bits {
                2 => true,
                4 => block_size == 32,
                8 => {
                    k.is_multiple_of(block_size)
                        && scales.iter().all(|&s| s.is_finite() && f16::from_f32(s).to_f32() == s)
                }
                _ => unreachable!(),
            };
        // For Q4_0 with complete 32-value blocks, the ONNX bytes already contain
        // consecutive low-nibble-first weight codes. Do not expand the whole table
        // to one byte per value just to pack the same codes back into nibbles.
        let compact_q4 = can_pack && bits == 4;
        // Preserve the previous treatment of extra trailing weight bytes (ignored).
        let packed_q4 = if compact_q4 {
            Some(b.get(..n * n_blocks * blob).context("MatMulNBits: unexpected weight size")?)
        } else {
            None
        };
        // Unpack only the weight layouts that need logical codes, and all zero points.
        let mut q_logical = if compact_q4 { vec![] } else { vec![0u8; n * k] };
        let mut zeros = vec![0f32; n * n_blocks];
        for col in 0..n {
            for blk in 0..n_blocks {
                zeros[col * n_blocks + blk] = match zp {
                    Some(zp) => {
                        let byte = zp[col * zp_blob + blk / per_byte];
                        ((byte >> (bits * (blk % per_byte))) & mask) as f32
                    }
                    None => default_zero,
                };
                if !compact_q4 {
                    let row = col * n_blocks * blob + blk * blob;
                    for i in 0..block_size {
                        let kk = blk * block_size + i;
                        if kk >= k {
                            break;
                        }
                        let byte = b[row + i / per_byte];
                        q_logical[col * k + kk] = (byte >> (bits * (i % per_byte))) & mask;
                    }
                }
            }
        }
        // Y = A @ W^T, contracting K. Computed in f32, then cast to the input dtype.
        let dt = model.outlet_fact(inputs[0])?.datum_type;
        let rank = model.outlet_fact(inputs[0])?.rank();
        let a =
            model.wire_node(format!("{prefix}.cast_a"), cast(f32::datum_type()), &[inputs[0]])?[0];
        let lead: String = "abcdefgh".chars().take(rank - 1).collect();

        let y = if can_pack {
            // A wider quantization block repeats its scale across the packed 32-value blocks.
            let per_32: Vec<f32> = if block_size == 32 {
                scales.to_vec()
            } else {
                scales.iter().flat_map(|s| std::iter::repeat_n(*s, block_size / 32)).collect()
            };
            let (bq, weights): (Box<dyn BlockQuant>, _) = match bits {
                2 => (Box::new(Q2_0_T), Q2_0_T.pack_prequantized(&q_logical, &per_32, n, k)?),
                4 => (
                    Box::new(Q4_0),
                    Q4_0.pack_prequantized_nibbles(packed_q4.unwrap(), &per_32, n, k)?,
                ),
                8 => (Box::new(Q8_0), Q8_0.pack_prequantized(&q_logical, &per_32, n, k)?),
                _ => unreachable!(),
            };
            let bqs = BlockQuantStorage::new(bq.clone(), n, k, Arc::new(weights))?;
            let fact = Box::new(BlockQuantFact::new(bq, tvec!(1, n, k)));
            let wq = model.wire_node(
                format!("{prefix}.weight_bq"),
                Const::new_with_exotic_fact(
                    Arc::new(bqs.into_tensor_with_shape(f32::datum_type(), &[1, n, k])),
                    fact,
                )?,
                &[],
            )?[0];
            let axes = AxesMapping::from_strs(
                &[format!("{lead}k"), "gnk".to_string()],
                &[format!("{lead}n")],
            )?;
            let y = model.wire_node(
                format!("{prefix}.matmul"),
                EinSum::new(axes, f32::datum_type()),
                &[a, wq],
            )?[0];
            // The packed format uses its fixed zero point `base`. The per-block
            // correction (base - z) * s multiplies the sum of the activations in that block.
            let offsets: Vec<f32> = zeros
                .iter()
                .zip(scales)
                .map(|(z, s)| (base - z) * f16::from_f32(*s).to_f32())
                .collect();
            if offsets.iter().any(|o| *o != 0.) {
                let offsets = model.add_const(
                    format!("{prefix}.zp_offsets"),
                    Tensor::from_shape(&[n, n_blocks], &offsets)?,
                )?;
                let blocked = model.wire_node(
                    format!("{prefix}.a_blocked"),
                    AxisOp::Reshape(
                        rank - 1,
                        tvec![k.to_dim()],
                        tvec![n_blocks.to_dim(), block_size.to_dim()],
                    ),
                    &[a],
                )?[0];
                let summed = model.wire_node(
                    format!("{prefix}.a_block_sums"),
                    Reduce::new(tvec![rank], Reducer::Sum),
                    &[blocked],
                )?[0];
                let summed =
                    model.wire_node(format!("{prefix}.a_sums"), AxisOp::Rm(rank), &[summed])?[0];
                let axes = AxesMapping::from_strs(
                    &[format!("{lead}z"), "nz".to_string()],
                    &[format!("{lead}n")],
                )?;
                let correction = model.wire_node(
                    format!("{prefix}.zp_correction"),
                    EinSum::new(axes, f32::datum_type()),
                    &[summed, offsets],
                )?[0];
                wire_with_rank_broadcast(
                    format!("{prefix}.unbias"),
                    model,
                    add(),
                    &[y, correction],
                )?[0]
            } else {
                y
            }
        } else {
            let mut w = vec![0f32; n * k];
            for col in 0..n {
                for blk in 0..n_blocks {
                    let scale = scales[col * n_blocks + blk];
                    let zero = zeros[col * n_blocks + blk];
                    for i in 0..block_size {
                        let kk = blk * block_size + i;
                        if kk >= k {
                            break;
                        }
                        w[col * k + kk] = (q_logical[col * k + kk] as f32 - zero) * scale;
                    }
                }
            }
            let w =
                model.add_const(format!("{prefix}.weight"), Tensor::from_shape(&[n, k], &w)?)?;
            let axes = AxesMapping::from_strs(
                &[format!("{lead}k"), "nk".to_string()],
                &[format!("{lead}n")],
            )?;
            model.wire_node(
                format!("{prefix}.matmul"),
                EinSum::new(axes, f32::datum_type()),
                &[a, w],
            )?[0]
        };
        let mut y = model.wire_node(format!("{prefix}.cast_y"), cast(dt), &[y])?[0];

        if let Some(i) = self.bias_input {
            y = wire_with_rank_broadcast(format!("{prefix}.bias"), model, add(), &[y, inputs[i]])?
                [0];
        }
        Ok(tvec!(y))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packed_weight(n: usize, n_blocks: usize, blob: usize) -> TractResult<Tensor> {
        let mut t = Tensor::zero::<u8>(&[n, n_blocks, blob])?;
        for (ix, b) in t.try_as_plain_ram_mut()?.as_slice_mut::<u8>()?.iter_mut().enumerate() {
            *b = (ix % 251) as u8;
        }
        Ok(t)
    }

    /// Compare the compact ONNX import with the previous logical-nibble expansion,
    /// including odd numbers of blocks, asymmetric zero points, and f32 scales that
    /// round to the existing Q4_0 f16 scale representation.
    #[test]
    fn compact_q4_import_matches_logical_nibbles() -> TractResult<()> {
        for (n, k) in [(1usize, 32usize), (3, 64), (5, 96), (7, 512)] {
            let n_blocks = k / 32;
            let weight = packed_weight(n, n_blocks, 16)?;
            let plain = weight.try_as_plain_ram()?;
            let bytes = plain.as_slice::<u8>()?;
            let logical: Vec<u8> = bytes.iter().flat_map(|b| [b & 15, b >> 4]).collect();
            let scales: Vec<f32> = (0..n * n_blocks).map(|i| (i as f32 + 1.) * 0.12345).collect();
            let legacy = Q4_0.pack_prequantized(&logical, &scales, n, k)?;

            for asymmetric in [false, true] {
                let mut model = TypedModel::default();
                let a = model.add_source("a", f32::fact([k, k]))?;
                let b = model.add_const("b", weight.clone())?;
                let s = model.add_const("scales", Tensor::from_shape(&[n * n_blocks], &scales)?)?;
                let mut inputs = tvec!(a, b, s);
                let zero_points: Vec<u8> = (0..n * n_blocks)
                    .map(|i| if asymmetric { (i % 16) as u8 } else { 8 })
                    .collect();
                if asymmetric {
                    let zp_blob = n_blocks.div_ceil(2);
                    let mut packed_zp = vec![0u8; n * zp_blob];
                    for col in 0..n {
                        for blk in 0..n_blocks {
                            packed_zp[col * zp_blob + blk / 2] |=
                                zero_points[col * n_blocks + blk] << (4 * (blk % 2));
                        }
                    }
                    inputs.push(model.add_const(
                        "zero_points",
                        Tensor::from_shape(&[n, zp_blob], &packed_zp)?,
                    )?);
                }
                let op = MatMulNBits {
                    k,
                    n,
                    bits: 4,
                    block_size: 32,
                    zp_input: asymmetric.then_some(3),
                    bias_input: None,
                };
                let y = op.wire("mmnb", &mut model, &inputs)?;
                let w = model.node_by_name("mmnb.weight_bq")?;
                let fact = model.outlet_fact(w.id.into())?;
                let quantized =
                    fact.konst.as_ref().unwrap().try_storage_as::<BlockQuantStorage>()?;
                assert_eq!(quantized.value().as_bytes(), legacy.as_bytes());

                if asymmetric {
                    let offsets = model.node_by_name("mmnb.zp_offsets")?;
                    let fact = model.outlet_fact(offsets.id.into())?;
                    let offsets = fact.konst.as_ref().unwrap().try_as_plain_ram()?;
                    let expected: Vec<f32> = zero_points
                        .iter()
                        .zip(&scales)
                        .map(|(&z, &s)| (8. - z as f32) * f16::from_f32(s).to_f32())
                        .collect();
                    assert_eq!(offsets.as_slice::<f32>()?, expected);
                } else {
                    assert!(model.node_by_name("mmnb.zp_offsets").is_err());
                }

                // Probe every logical weight using an identity activation.
                // Products of a small integer and the rounded f16 scale are exact f32.
                let mut identity = vec![0f32; k * k];
                for i in 0..k {
                    identity[i * k + i] = 1.;
                }
                model.select_output_outlets(&y)?;
                let inputs = tvec!(Tensor::from_shape(&[k, k], &identity)?.into());
                let out = model.into_optimized()?.into_runnable()?.run(inputs)?;
                let actual_plain = out[0].try_as_plain_ram()?;
                let actual = actual_plain.as_slice::<f32>()?;
                for row in 0..k {
                    for col in 0..n {
                        let block = col * n_blocks + row / 32;
                        let expected = (logical[col * k + row] as f32 - zero_points[block] as f32)
                            * f16::from_f32(scales[block]).to_f32();
                        assert_eq!(actual[row * n + col], expected, "row {row}, col {col}");
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn compact_q4_import_keeps_dense_fallback() -> TractResult<()> {
        // Neither incomplete K blocks nor wider quantization blocks can use Q4_0.
        for (k, block_size) in [(33usize, 32usize), (64, 64)] {
            let n = 3;
            let n_blocks = k.div_ceil(block_size);
            let blob = block_size / 2;
            let weight = packed_weight(n, n_blocks, blob)?;
            let plain = weight.try_as_plain_ram()?;
            let bytes = plain.as_slice::<u8>()?;
            let scales: Vec<f32> = (0..n * n_blocks).map(|i| 0.12345 * (i as f32 + 1.)).collect();
            let op = MatMulNBits { k, n, bits: 4, block_size, zp_input: None, bias_input: None };
            let mut model = TypedModel::default();
            let a = model.add_source("a", f32::fact([1, k]))?;
            let b = model.add_const("b", weight.clone())?;
            let s = model.add_const("scales", Tensor::from_shape(&[n * n_blocks], &scales)?)?;
            op.wire("mmnb", &mut model, &[a, b, s])?;
            assert!(model.node_by_name("mmnb.weight_bq").is_err());
            let dense = model.node_by_name("mmnb.weight")?;
            let fact = model.outlet_fact(dense.id.into())?;
            let dense = fact.konst.as_ref().unwrap().try_as_plain_ram()?;
            let actual = dense.as_slice::<f32>()?;
            for col in 0..n {
                for row in 0..k {
                    let block = col * n_blocks + row / block_size;
                    let pos = row % block_size;
                    let q = (bytes[block * blob + pos / 2] >> (4 * (pos % 2))) & 15;
                    assert_eq!(
                        actual[col * k + row].to_bits(),
                        ((q as f32 - 8.) * scales[block]).to_bits()
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn compact_q4_import_weight_length() -> TractResult<()> {
        let (n, k) = (2usize, 32usize);
        let op = MatMulNBits { k, n, bits: 4, block_size: 32, zp_input: None, bias_input: None };
        let run = |length: usize| -> TractResult<Vec<u8>> {
            let mut model = TypedModel::default();
            let a = model.add_source("a", f32::fact([1, k]))?;
            let bytes: Vec<u8> = (0..length).map(|i| i as u8).collect();
            let b = model.add_const("b", Tensor::from_shape(&[length], &bytes)?)?;
            let s = model.add_const("scales", Tensor::from_shape(&[n], &[0.1f32, 0.75])?)?;
            op.wire("mmnb", &mut model, &[a, b, s])?;
            let w = model.node_by_name("mmnb.weight_bq")?;
            let fact = model.outlet_fact(w.id.into())?;
            let storage = fact.konst.as_ref().unwrap().try_storage_as::<BlockQuantStorage>()?;
            Ok(storage.value().as_bytes().to_vec())
        };
        assert_eq!(run(n * k / 2)?, run(n * k / 2 + 7)?);
        assert!(run(n * k / 2 - 1).is_err());
        Ok(())
    }

    /// The weight reaches `wire` through a constant expression instead of an initializer, as
    /// it does in a tied-embedding or sub-4-bit export. On a real model the analyser gives up
    /// on a cone over `CONST_FOLD_MEM_BUDGET`, which would mean shipping megabytes of weights
    /// to reproduce; a hand-built typed model arrives with the same unresolved fact for any
    /// cone over sixteen elements, and — as during translation — has no outputs yet.
    #[test]
    fn weight_behind_a_constant_expression() -> TractResult<()> {
        let (k, n, block_size) = (32usize, 8usize, 32usize);
        let (n_blocks, blob) = (k.div_ceil(block_size), block_size.div_ceil(2));
        let op = MatMulNBits { k, n, bits: 4, block_size, zp_input: None, bias_input: None };
        let weight = packed_weight(n, n_blocks, blob)?;
        let scales = Tensor::from_shape(
            &[n * n_blocks],
            &(0..n * n_blocks).map(|i| 0.1 + i as f32 / 32.).collect::<Vec<f32>>(),
        )?;

        let run = |through_a_cone: bool| -> TractResult<Tensor> {
            let mut model = TypedModel::default();
            let a = model.add_source("a", f32::fact([2, k]))?;
            let b = if through_a_cone {
                let flat = model
                    .add_const("b.flat", weight.clone().into_shape(&[n * n_blocks * blob])?)?;
                let wire = model.wire_node(
                    "b",
                    AxisOp::Reshape(
                        0,
                        tvec![(n * n_blocks * blob).to_dim()],
                        tvec![n.to_dim(), n_blocks.to_dim(), blob.to_dim()],
                    ),
                    &[flat],
                )?[0];
                assert!(model.outlet_fact(wire)?.konst.is_none(), "cone folded too early");
                wire
            } else {
                model.add_const("b", weight.clone())?
            };
            let s = model.add_const("scales", scales.clone())?;
            let y = op.wire("mmnb", &mut model, &[a, b, s])?;
            model.select_output_outlets(&y)?;
            let input = Tensor::from_shape(
                &[2, k],
                &(0..2 * k).map(|i| (i as f32 / 7.).sin()).collect::<Vec<f32>>(),
            )?;
            let mut out = model.into_optimized()?.into_runnable()?.run(tvec!(input.into()))?;
            Ok(out.remove(0).into_tensor())
        };

        let expected = run(false)?;
        let folded = run(true)?;
        expected.close_enough(&folded, false)?;
        Ok(())
    }

    /// Two weights folded off one shared constant, the second wired only after the first has
    /// been folded -- the topology of a sub-4-bit export, where every layer unpacks through the
    /// same lookup table and the later layers are still untranslated when the first one folds.
    ///
    /// This is why the fold reads the graph instead of patching it. `ModelPatch::apply` ends by
    /// collecting every node its shunt left without a successor, and mid-translation the model
    /// has no outputs to anchor anything, so folding the first weight retires the shared table
    /// and the next layer wires from a dead outlet.
    #[test]
    fn shared_cone_source_survives_the_fold() -> TractResult<()> {
        let (k, n, block_size) = (32usize, 8usize, 32usize);
        let (n_blocks, blob) = (k.div_ceil(block_size), block_size.div_ceil(2));
        let op = MatMulNBits { k, n, bits: 4, block_size, zp_input: None, bias_input: None };
        let weight = packed_weight(n, n_blocks, blob)?;
        let flat_shape = n * n_blocks * blob;

        let mut model = TypedModel::default();
        let a = model.add_source("a", f32::fact([2, k]))?;
        let flat = model.add_const("b.flat", weight.clone().into_shape(&[flat_shape])?)?;
        let scales = model.add_const(
            "scales",
            Tensor::from_shape(&[n * n_blocks], &vec![0.25f32; n * n_blocks])?,
        )?;
        let reshape = || {
            AxisOp::Reshape(
                0,
                tvec![flat_shape.to_dim()],
                tvec![n.to_dim(), n_blocks.to_dim(), blob.to_dim()],
            )
        };

        // first consumer folds the cone
        let b0 = model.wire_node("b0", reshape(), &[flat])?[0];
        op.wire("mmnb0", &mut model, &[a, b0, scales])?;

        // second consumer, translated after it, still needs the shared constant
        let b1 = model.wire_node("b1", reshape(), &[flat])?[0];
        op.wire("mmnb1", &mut model, &[a, b1, scales])?;
        Ok(())
    }
}
