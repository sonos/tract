#![allow(clippy::type_complexity)]

use dyn_clone::clone_box;
use tract_itertools::Itertools;
use tract_linalg::block_quant::PackedBlockQuantFormat;
use tract_linalg::mmm::{MMMInputFormat, Query, Suitable, pick_by_shape, retain_best};

use crate::internal::*;
use crate::ops::matmul::ModePicker;

use super::EinSum;
use super::einsum_matmul::EinSumMatMul;

pub type Impl = Suitable;
pub type Strat = (ModePicker, Box<dyn MMMInputFormat>, Vec<Impl>);

fn single_strat(it: Impl) -> Strat {
    let left =
        it.2.as_ref().map(|pe| pe.from.clone()).unwrap_or_else(|| it.0.packings()[it.1].0.clone());
    (ModePicker::Single, left, vec![it])
}

fn left_packing(it: &Impl) -> &dyn MMMInputFormat {
    it.2.as_ref().map(|pe| &*pe.from).unwrap_or(&*it.0.packings()[it.1].0)
}

/// The arch GEMV that multiplies block-quant weights straight from their packed panels, without
/// a panel extractor, if any.
fn native_block_quant_gemv(suitable: &[Impl]) -> Option<Impl> {
    suitable
        .iter()
        .filter(|(k, p, pe)| {
            k.arch().is_some()
                && k.nr() == 1
                && pe.is_none()
                && k.packings()[*p].0.downcast_ref::<PackedBlockQuantFormat>().is_some()
        })
        .max_by_key(|(k, _, _)| (k.preference(), k.mr()))
        .map(|(k, p, pe)| (k.clone(), *p, pe.clone()))
}

/// Keeps a native block-quant GEMV that `retain_best` dropped, for an `n` of 1 or symbolic. A
/// higher tier (Apple AMX, SVE, the Cortex-A53 kernels) that reaches block-quant weights only
/// through an extractor otherwise wins, and re-extracts the whole weight matrix on every
/// single-column call. With `n` = 1 the GEMV runs alone; with a symbolic `n` it is paired with
/// a matrix kernel reading the same packed panels, the widest of the highest-preference arch
/// kernels that do. `None` when the GEMV survived `retain_best`, or, for a symbolic `n`, no arch
/// matrix kernel shares its packing: the existing choice then stands.
fn block_quant_vec_vs_mat(
    query: &Query,
    gemv: Option<Impl>,
    kept: &[Impl],
    all: &[Impl],
) -> Option<Strat> {
    let gemv = gemv?;
    if kept.iter().any(|(k, p, _)| k.name() == gemv.0.name() && *p == gemv.1) {
        return None;
    }
    if query.n == Some(1) {
        return Some(single_strat(gemv));
    }
    let left = left_packing(&gemv);
    let mat = all
        .iter()
        .filter(|it| {
            it.0.arch().is_some() && it.0.nr() > 1 && left_packing(it).merge_with(left).is_some()
        })
        .max_by_key(|it| (it.0.preference(), it.0.nr() * it.0.mr(), it.0.nr()))?;
    let packing = clone_box(left_packing(mat).merge_with(left)?);
    let mat = (mat.0.clone(), mat.1, mat.2.clone());
    Some((ModePicker::VecVsMat, packing, vec![gemv, mat]))
}

/// True when C's n axis is the innermost non-unit axis, so a row-major SME
/// store hits its aligned bulk path (`col_byte_stride == item_size`).
fn n_axis_contiguous(model: &TypedModel, node: &TypedNode, op: &EinSumMatMul) -> bool {
    let Some(cn) = op.c_n() else {
        return true;
    };
    let Ok(fact) = model.outlet_fact(node.id.into()) else {
        return true;
    };
    fact.shape.iter().skip(cn + 1).all(|d| d.is_one())
}

/// SME 32×32 `st1w` writes a contiguous 128-byte row; a strided n axis would
/// need a scatter, which is illegal in streaming mode without
/// FEAT_SME_FA64, which Apple does not enable. `sme_mmm_f32_32x32` and
/// `sme_qmmm_i32_32x32` are the exception once M is the contiguous axis: they
/// store a vertical ZA slice with an ordinary `st1w` or `st1b`. GEMV (nr==1) is unaffected.
fn tile_store_needs_n_contiguous(name: &str, nr: usize) -> bool {
    nr > 1 && (name.starts_with("sme_mmm") || name.starts_with("sme_qmmm"))
}

/// AMX 32×32 `stz` writes a contiguous row, so with a strided n axis the tile
/// goes through a scatter whose cost grows with C while the arithmetic it saves
/// grows with K. NEON wins while K is short: up to 96 on any C, up to 256 once C
/// outgrows the caches. Symbolic shapes keep the AMX pick.
fn amx_scatter_dominates(name: &str, nr: usize, query: &Query) -> bool {
    let (Some(m), Some(k), Some(n)) = (query.m, query.k, query.n) else {
        return false;
    };
    nr > 1 && name.starts_with("apple_amx") && (k <= 96 || (k <= 256 && m * n >= 1 << 19))
}

/// True when C's m axis is the innermost non-unit axis, so a vertical SME
/// slice is a contiguous vector.
fn m_axis_contiguous(model: &TypedModel, node: &TypedNode, op: &EinSumMatMul) -> bool {
    let Some(cm) = op.c_m() else {
        return true;
    };
    let Ok(fact) = model.outlet_fact(node.id.into()) else {
        return true;
    };
    fact.shape.iter().skip(cm + 1).all(|d| d.is_one())
}

pub fn strategize(model: &TypedModel, node: &TypedNode, op: &EinSumMatMul) -> TractResult<Strat> {
    let query = query(model, node, op)?;
    let mut suitable = tract_linalg::MmmDispatch::native().suitable(&query);
    ensure!(suitable.len() > 0);
    // Only with `n` in hand: a symbolic `n` is what the packing-group reasoning below is for,
    // and it serves both roles at once, which a single pick cannot.
    if query.n.is_some()
        && let Some(chosen) = tract_linalg::MmmDispatch::native().preferred(&query, &suitable)
    {
        let n_ok = n_axis_contiguous(model, node, op);
        let m_ok = m_axis_contiguous(model, node, op);
        // A strided N is fine for the SME tiles when M is the contiguous
        // axis: the kernels store that direction as vertical slices. Every
        // other wide tile still scatters and stays out.
        let vertical_sme =
            |name: &str| m_ok && matches!(name, "sme_mmm_f32_32x32" | "sme_qmmm_i32_32x32");
        let scatters = |name: &str, nr: usize| {
            (tile_store_needs_n_contiguous(name, nr) && !vertical_sme(name))
                || amx_scatter_dominates(name, nr, &query)
        };
        if !n_ok && scatters(chosen.0.name(), chosen.0.nr()) {
            suitable.retain(|(k, _, _)| !scatters(k.name(), k.nr()));
            if let Some(fallback) = tract_linalg::MmmDispatch::native().preferred(&query, &suitable)
            {
                return Ok(single_strat(fallback));
            }
        } else {
            return Ok(single_strat(chosen));
        }
    }
    let gemv =
        matches!(query.n, None | Some(1)).then(|| native_block_quant_gemv(&suitable)).flatten();
    let all = if gemv.is_some() {
        suitable.iter().map(|(k, p, pe)| (k.clone(), *p, pe.clone())).collect()
    } else {
        vec![]
    };
    retain_best(&mut suitable);
    if let Some(strat) = block_quant_vec_vs_mat(&query, gemv, &suitable, &all) {
        return Ok(strat);
    }
    if suitable.len() == 1 {
        return Ok(single_strat(suitable.remove(0)));
    }
    if let Some(ix) = pick_by_shape(&query, &suitable) {
        return Ok(single_strat(suitable.swap_remove(ix)));
    }
    let mut grouped_by_left_packing = Vec::<(&dyn MMMInputFormat, Vec<_>)>::new();
    'mmm: for (m, p, pe) in &suitable {
        let left_packing: &dyn MMMInputFormat =
            pe.as_ref().map(|pe| &*pe.from).unwrap_or(&*m.packings()[*p].0);
        for group in &mut grouped_by_left_packing {
            if let Some(merged) = group.0.merge_with(left_packing) {
                group.0 = merged;
                group.1.push((m, p, pe));
                continue 'mmm;
            }
        }
        grouped_by_left_packing.push((left_packing, vec![(m, p, pe)]));
    }
    let (p, mmv, mmm) = grouped_by_left_packing
        .iter()
        .map(|(p, group)| {
            let best_for_mmv =
                group.iter().max_by_key(|(m, _, pe)| (m.nr() == 1, pe.is_none())).unwrap();
            let best_for_mmm = group.iter().max_by_key(|(m, _, _)| m.nr()).unwrap();
            (p, best_for_mmv, best_for_mmm)
        })
        .max_by_key(|(_, mmv, mmm)| {
            // When no group offers the ideal (true GEMV nr==1 + true matrix nr>1)
            // pair, still prefer a group whose matrix-role kernel is a real matrix
            // (nr > 1) over a GEMV-only group. Without this, int8 — whose GEMV
            // (64x1), SMLAL (8x8) and SDOT (8x8_dot) kernels each use a different
            // packing, so no single group is ideal — falls through to `mmm.mr` and
            // picks the 64x1 GEMV even for symbolic (dynamic) n. f32/f16/block-quant
            // are unaffected: they have a packing group that IS ideal (e.g. f32
            // 32x1/32x3, q40 32x1/32x3), so the first key already decides.
            (
                mmv.0.nr() == 1 && mmm.0.nr() > 1,
                mmv.2.is_none(),
                mmm.0.nr() > 1,
                mmm.0.mr(),
                mmm.0.nr(),
            )
        })
        .unwrap();

    if mmm == mmv {
        Ok((ModePicker::Single, clone_box(*p), vec![(mmv.0.clone(), *mmv.1, mmv.2.clone())]))
    } else {
        Ok((
            ModePicker::VecVsMat,
            clone_box(*p),
            vec![(mmv.0.clone(), *mmv.1, mmv.2.clone()), (mmm.0.clone(), *mmm.1, mmm.2.clone())],
        ))
    }
}

/// The node's matmul as kernel selection sees it: operand types from the input facts, dims
/// wherever they are already concrete.
pub fn query(model: &TypedModel, node: &TypedNode, op: &EinSumMatMul) -> TractResult<Query> {
    let (a_fact, b_fact) = model.node_input_facts(node.id)?.into_iter().collect_tuple().unwrap();
    let b_dt = b_fact.datum_type;
    let compute_dt = op.op.effective_compute_dt(&[a_fact, b_fact])?;

    let a_weight = a_fact
        .weight_type()
        .with_context(|| format!("Can not translate to matmul operand {a_fact:?}"))?;

    Ok(Query {
        weight: a_weight,
        activation: b_dt,
        accumulators: EinSum::acceptable_accumulators(compute_dt),
        store: Some(compute_dt.unquantized()),
        allow_extractor: true,
        m: op.m.as_i64().map(|d| d as usize),
        k: op.k.as_i64().map(|d| d as usize),
        n: op.n.as_i64().map(|d| d as usize),
    })
}

#[cfg(test)]
mod sme_strided_store {
    use super::*;
    use crate::ops::einsum::EinSum;
    use crate::ops::matmul::optimized::OptMatMul;

    fn optimize_mn(m: usize, k: usize, n: usize) -> TypedModel {
        optimize_in(TypedModel::default(), m.to_dim(), k.to_dim(), n.to_dim())
    }

    fn optimize_in(mut model: TypedModel, m: TDim, k: TDim, n: TDim) -> TypedModel {
        let a = model.add_source("a", f32::fact([m, k.clone()])).unwrap();
        let b = model.add_source("b", f32::fact([k, n])).unwrap();
        let out = model
            .wire_node(
                "gemm",
                EinSum::new("mk,kn->mn".parse().unwrap(), f32::datum_type()),
                &[a, b],
            )
            .unwrap();
        model.select_output_outlets(&out).unwrap();
        model.optimize().unwrap();
        model
    }

    fn has_tile_kernel() -> bool {
        tract_linalg::MmmDispatch::native()
            .runnable()
            .iter()
            .any(|k| tile_store_needs_n_contiguous(k.name(), k.nr()))
    }

    /// m<n transposes so n is no longer innermost and m is. The f32 SME tile
    /// stores that direction.
    #[test]
    fn strided_n_does_not_select_scattering_tile() {
        if !has_tile_kernel() {
            return;
        }
        let model = optimize_mn(64, 64, 160);
        let mm = model.nodes.iter().find_map(|n| n.op_as::<OptMatMul>()).expect("OptMatMul");
        let name = mm.mmm[0].name();
        let sme_f32 = tract_linalg::MmmDispatch::native()
            .runnable()
            .iter()
            .any(|k| k.name() == "sme_mmm_f32_32x32");
        if sme_f32 {
            assert_eq!(name, "sme_mmm_f32_32x32", "m-contiguous GEMM selected {name}");
        } else {
            assert!(
                !tile_store_needs_n_contiguous(name, mm.mmm[0].nr()),
                "strided-n GEMM selected {name}"
            );
        }
    }

    /// The int8 SME tile takes both output orders, and leaves the products too narrow for it.
    #[test]
    fn int8_selects_the_sme_tile_in_both_orders() -> TractResult<()> {
        let sme_tile = tract_linalg::MmmDispatch::native()
            .runnable()
            .iter()
            .any(|k| k.name() == "sme_qmmm_i32_32x32");
        for (m, k, n, wide) in [(64, 64, 160, true), (160, 64, 64, true), (160, 64, 8, false)] {
            let bytes = |len: usize| (0..len).map(|i| (i * 31 % 251) as u8 as i8);
            let a = tensor1(&bytes(m * k).collect::<Vec<_>>()).into_shape(&[m, k])?;
            let b = tensor1(&bytes(k * n).collect::<Vec<_>>()).into_shape(&[k, n])?;
            let mut model = TypedModel::default();
            let inputs = [
                model.add_source("a", i8::fact([m, k]))?,
                model.add_source("b", i8::fact([k, n]))?,
            ];
            let op = EinSum::new("mk,kn->mn".parse()?, i32::datum_type());
            let out = model.wire_node("gemm", op, &inputs)?;
            model.select_output_outlets(&out)?;
            let inputs = tvec!(a.into_tvalue(), b.into_tvalue());
            let reference = model.clone().into_runnable()?.run(inputs.clone())?;
            model.optimize()?;
            let mm =
                model.nodes.iter().find_map(|n| n.op_as::<OptMatMul>()).context("OptMatMul")?;
            let name = mm.mmm[0].name();
            if sme_tile {
                assert_eq!(name == "sme_qmmm_i32_32x32", wide, "{m}x{k}x{n} selected {name}");
            }
            assert_eq!(model.into_runnable()?.run(inputs)?, reference, "{m}x{k}x{n}");
        }
        Ok(())
    }

    /// m>n keeps n innermost, so the SME 32x32 tile is correct.
    #[test]
    fn contiguous_n_selects_wide_tile() {
        if !has_tile_kernel() {
            return;
        }
        let model = optimize_mn(160, 64, 64);
        let mm = model.nodes.iter().find_map(|n| n.op_as::<OptMatMul>()).expect("OptMatMul");
        assert!(
            tile_store_needs_n_contiguous(mm.mmm[0].name(), mm.mmm[0].nr()),
            "contiguous-n GEMM selected {}",
            mm.mmm[0].name()
        );
    }

    fn has_amx_tile() -> bool {
        tract_linalg::MmmDispatch::native()
            .runnable()
            .iter()
            .any(|k| k.nr() > 1 && k.name().starts_with("apple_amx"))
    }

    /// m<n leaves n strided; with a short K the AMX scatter costs more than NEON.
    #[test]
    fn short_k_strided_n_avoids_amx() {
        if !has_amx_tile() {
            return;
        }
        let model = optimize_mn(64, 64, 160);
        let mm = model.nodes.iter().find_map(|n| n.op_as::<OptMatMul>()).expect("OptMatMul");
        let name = mm.mmm[0].name();
        assert!(!name.starts_with("apple_amx"), "short-K strided-n GEMM selected {name}");
    }

    /// With a long K the AMX arithmetic outweighs its scatter, so AMX stays. Where the f32 SME
    /// tile runs, it takes the product: it stores along m without a scatter.
    #[test]
    fn long_k_strided_n_keeps_amx() {
        if !has_amx_tile() {
            return;
        }
        let model = optimize_mn(64, 512, 160);
        let mm = model.nodes.iter().find_map(|n| n.op_as::<OptMatMul>()).expect("OptMatMul");
        let name = mm.mmm[0].name();
        let sme_f32 = tract_linalg::MmmDispatch::native()
            .runnable()
            .iter()
            .any(|k| k.name() == "sme_mmm_f32_32x32");
        if sme_f32 {
            assert_eq!(name, "sme_mmm_f32_32x32", "long-K m-contiguous GEMM selected {name}");
        } else {
            assert!(name.starts_with("apple_amx"), "long-K strided-n GEMM selected {name}");
        }
    }

    /// m>n keeps the operands in place, unless the kernels would rather store along m and the
    /// product is shallow enough for the store to matter.
    #[test]
    fn only_a_shallow_product_is_swapped_for_its_store() {
        use tract_linalg::mmm::{StoreAxis, StorePreference};
        let prefer = tract_linalg::MmmDispatch::native().store_preference(f32::datum_type());
        let Some(StorePreference { axis: StoreAxis::M, max_k }) = prefer else {
            return;
        };
        for (k, m_axis) in [(max_k, 1), (max_k.saturating_add(1), 0)] {
            if k < usize::MAX {
                let model = optimize_mn(512, k, 64);
                let mm = model.nodes.iter().find_map(|n| n.op_as::<OptMatMul>()).unwrap();
                assert_eq!(mm.c_m_axis, Some(m_axis), "k = {k}");
            }
        }
    }

    /// The scores of an attention over a symbolic length are stored along m too.
    #[test]
    fn a_square_product_over_a_symbol_is_swapped_for_its_store() {
        use tract_linalg::mmm::{StoreAxis, StorePreference};
        let prefer = tract_linalg::MmmDispatch::native().store_preference(f32::datum_type());
        let Some(StorePreference { axis: StoreAxis::M, .. }) = prefer else {
            return;
        };
        let model = TypedModel::default();
        let s = model.symbols.sym("S").to_dim();
        let model = optimize_in(model, s.clone(), 64.to_dim(), s);
        let mm = model.nodes.iter().find_map(|n| n.op_as::<OptMatMul>()).unwrap();
        assert_eq!(mm.c_m_axis, Some(1));
    }
}

#[cfg(test)]
mod ggml_weights {
    use crate::internal::*;
    use crate::ops::einsum::EinSum;
    use crate::ops::konst::Const;
    use crate::ops::matmul::optimized::{OptMatMul, ProtoFusedSpec};
    use tract_linalg::block_quant::{
        BlockQuant, BlockQuantFact, BlockQuantStorage, PackedBlockQuantFormat, Q4_0, Q4_K,
        ggml_formats,
    };

    fn matmul(
        m: usize,
        k: usize,
        w: Tensor,
        fact: Option<BlockQuantFact>,
    ) -> TractResult<TypedModel> {
        let mut model = TypedModel::default();
        let x = model.add_source("x", f32::fact([m, k]))?;
        let konst = match fact {
            Some(fact) => Const::new_with_exotic_fact(w.into_arc_tensor(), Box::new(fact))?,
            None => Const::new(w.into_arc_tensor())?,
        };
        let w = model.wire_node("w", konst, &[])?[0];
        let out = model.wire_node(
            "mm",
            EinSum::new("mk,gnk->mn".parse()?, f32::datum_type()),
            &[x, w],
        )?;
        model.select_output_outlets(&out)?;
        Ok(model)
    }

    fn check(bq: &dyn BlockQuant, m: usize) -> TractResult<()> {
        let (k, n) = (512, 64);
        let w: Vec<f32> = (0..n * k).map(|i| ((i * 13 % 29) as f32 - 14.0) / 14.0).collect();
        let x: Vec<f32> = (0..m * k).map(|i| ((i * 7 % 23) as f32 - 11.0) / 11.0).collect();
        let x = tensor1(&x).into_shape(&[m, k])?;
        let q = bq.quant_f32(&w)?;
        let reference = matmul(m, k, bq.dequant_f32(&q)?.into_shape(&[1, n, k])?, None)?
            .into_runnable()?
            .run(tvec!(x.clone().into_tvalue()))?;
        let fact = BlockQuantFact::new(dyn_clone::clone_box(bq), tvec!(1, n, k));
        let w = BlockQuantStorage::new(dyn_clone::clone_box(bq), n, k, Arc::new(q))?
            .into_tensor_with_shape(f32::datum_type(), &[1, n, k]);
        let model = matmul(m, k, w, Some(fact))?.into_optimized()?;
        let mm = model.nodes().iter().find_map(|n| n.op_as::<OptMatMul>()).context("OptMatMul")?;
        let kernel = mm.mmm[0].name().to_string();
        let has_arch_kernel = tract_linalg::MmmDispatch::native()
            .runnable()
            .iter()
            .any(|k| k.arch().is_some() && k.internal_type() == f32::datum_type());
        if has_arch_kernel {
            let stays_quantized = mm.micro_ops.iter().any(|op| {
                matches!(op, ProtoFusedSpec::AddMatMul { packings, .. } if packings.iter().zip(&mm.mmm).any(|((ix, extractor), mmm)| {
                    extractor.is_some()
                        || mmm.packings()[*ix].0.downcast_ref::<PackedBlockQuantFormat>().is_some()
                }))
            });
            ensure!(mm.mmm[0].arch().is_some() && stays_quantized, "{bq} m={m} ran on {kernel}");
        }
        let got = model.into_runnable()?.run(tvec!(x.into_tvalue()))?;
        got[0]
            .close_enough(&reference[0], Approximation::Approximate)
            .with_context(|| format!("{bq} m={m} on {kernel}"))
    }

    #[test]
    fn constant_ggml_weights_reach_arch_kernels() -> TractResult<()> {
        for bq in ggml_formats() {
            check(bq, 1)?;
            check(bq, 8)?;
        }
        Ok(())
    }

    #[test]
    fn single_or_symbolic_n_keeps_native_block_quant_gemv() -> TractResult<()> {
        let (k, n) = (512, 64);
        let w: Vec<f32> = (0..n * k).map(|i| ((i * 13 % 29) as f32 - 14.0) / 14.0).collect();
        for (bq, symbolic) in
            [(&Q4_0 as &dyn BlockQuant, true), (&Q4_0, false), (&Q4_K, true), (&Q4_K, false)]
        {
            let native_gemv = tract_linalg::MmmDispatch::native().runnable().iter().any(|mmm| {
                mmm.arch().is_some()
                    && mmm.nr() == 1
                    && mmm.packings().iter().any(|(a, _)| {
                        a.downcast_ref::<PackedBlockQuantFormat>().is_some_and(|f| *f.bq == *bq)
                    })
            });
            if !native_gemv {
                continue;
            }
            let q = bq.quant_f32(&w)?;
            let fact = BlockQuantFact::new(dyn_clone::clone_box(bq), tvec!(1, n, k));
            let w = BlockQuantStorage::new(dyn_clone::clone_box(bq), n, k, Arc::new(q))?
                .into_tensor_with_shape(f32::datum_type(), &[1, n, k]);
            let mut model = TypedModel::default();
            let s = model.symbols.sym("S");
            let rows = if symbolic { s.to_dim() } else { 1.to_dim() };
            let x = model.add_source("x", f32::fact(dims![rows, k]))?;
            let konst = Const::new_with_exotic_fact(w.into_arc_tensor(), Box::new(fact))?;
            let w = model.wire_node("w", konst, &[])?[0];
            let out = model.wire_node(
                "mm",
                EinSum::new("mk,gnk->mn".parse()?, f32::datum_type()),
                &[x, w],
            )?;
            model.select_output_outlets(&out)?;
            let model = model.into_optimized()?;
            let mm =
                model.nodes().iter().find_map(|n| n.op_as::<OptMatMul>()).context("OptMatMul")?;
            let native_vec = mm.micro_ops.iter().any(|op| {
                matches!(op, ProtoFusedSpec::AddMatMul { packings, .. }
                    if packings.iter().zip(&mm.mmm).any(|((_, pe), mmm)| mmm.nr() == 1 && pe.is_none()))
            });
            let names = mm.mmm.iter().map(|m| m.name().to_string()).collect::<Vec<_>>();
            ensure!(
                native_vec,
                "{bq} (symbolic n: {symbolic}) runs on {names:?} without its native GEMV"
            );
        }
        Ok(())
    }
}
