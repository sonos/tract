use tract_ndarray::Ix2;
use tract_num_traits::One;

use super::einsum_matmul::EinSumMatMul;
use super::eval::dequant_inputs;
use crate::internal::*;
use crate::ops::einsum::block_quant_aware_input_shape;

/// What [`rewrite_einsum_to_prefix_matmul`] produces matmuls for, which decides the einsums it
/// rewrites. A standard matmul carries no compute type, so the serialization targets only take
/// einsums whose output type is the standard matmul one, and emit `compute_dt: None`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrefixMatMulTarget {
    /// Lowering for execution: every non-quantized matmul einsum, carrying its resolved compute
    /// type.
    #[default]
    Device,
    /// A format that writes a standard matmul or falls back to an einsum (NNEF): only einsums
    /// with an unspecified compute type, so a dump/load cycle keeps it unspecified.
    StandardMatMulOrEinSum,
    /// A format with no einsum fallback (tflite): unspecified compute types, or explicit ones
    /// equal to the standard matmul type of the inputs.
    StandardMatMulOnly,
}

/// Rewrites matmul-shaped [`EinSum`](super::EinSum)s as [`PrefixMatMul`]s for `target`. Einsums
/// the target cannot express are left untouched, so a serializer can still write them as
/// einsums.
pub fn rewrite_einsum_to_prefix_matmul(
    model: &mut TypedModel,
    target: PrefixMatMulTarget,
) -> TractResult<()> {
    super::einsum_matmul::merge_consecutive_same_role_axes(model)?;
    super::einsum_matmul::detect_all(model)?;
    Rewriter::default().with_rule_for("einsum-to-prefix-matmul", rule).rewrite(&target, model)
}

/// Whether the translation to [`PrefixMatMul`] sets the transpose flag of an interface whose axes are `order`: it
/// reads the interface as `{prefix}{second}{first}` rather than `{prefix}{first}{second}` when that takes fewer axis
/// ops. `output` is for the result, which the matmul produces rather than reads. Only reads its arguments, so the
/// layout planner can ask it how an `EinSum` in a given layout would be translated.
pub(crate) fn transposed(
    order: &str,
    prefix: &str,
    first: char,
    second: char,
    output: bool,
) -> TractResult<bool> {
    let ops = |mm: String| -> TractResult<usize> {
        let expr = if output { format!("{mm}->{order}") } else { format!("{order}->{mm}") };
        Ok(expr.parse::<AxesMapping>()?.translate_to_axis_ops()?.len())
    };
    Ok(ops(format!("{prefix}{first}{second}"))? > ops(format!("{prefix}{second}{first}"))?)
}

fn rule(
    target: &PrefixMatMulTarget,
    model: &TypedModel,
    node: &TypedNode,
    node_name: &str,
    op: &EinSumMatMul,
) -> TractResult<Option<TypedModelPatch>> {
    // PrefixMatMul cannot carry the bias and input quantization parameters of a quantized einsum.
    rule_if!(!op.quantized && node.inputs.len() == 2);
    let facts = model.node_input_facts(node.id)?;
    let compute_dt = op.effective_compute_dt(&facts)?;
    if *target != PrefixMatMulTarget::Device {
        let semantic_dt = matmul_semantic_output_dt(
            &facts[0].datum_type,
            facts[0].is_plain(),
            &facts[1].datum_type,
            facts[1].is_plain(),
        );
        rule_if!(compute_dt == semantic_dt);
        if *target == PrefixMatMulTarget::StandardMatMulOrEinSum {
            rule_if!(op.compute_dt.is_none());
        }
    }
    let prefix: String = op
        .axes
        .iter_all_axes()
        .filter(|a| ![op.m_axis, op.k_axis, op.n_axis].contains(&a.repr))
        .map(|a| a.repr)
        .collect();
    let mut patch = TypedModelPatch::default();
    let inputs = patch.taps(model, &node.inputs)?;
    let mut wire = tvec!(inputs[0], inputs[1]);

    let (m, k, n) = (op.m_axis, op.k_axis, op.n_axis);
    let a_order_es: String = op.axes.axes(InOut::In(0)).map(|a| a.repr).collect();
    let a_order_mm = format!("{prefix}{m}{k}");
    let a_order_mm_t = format!("{prefix}{k}{m}");
    let a_transform =
        format!("{a_order_es}->{a_order_mm}").parse::<AxesMapping>()?.translate_to_axis_ops()?;
    let a_transform_t =
        format!("{a_order_es}->{a_order_mm_t}").parse::<AxesMapping>()?.translate_to_axis_ops()?;
    let transpose_a = transposed(&a_order_es, &prefix, m, k, false)?;
    let a_transform = if transpose_a { a_transform_t } else { a_transform };
    let name = format!("{node_name}.fix_a");
    for op in a_transform {
        wire[0] = patch.wire_node(&name, op, &[wire[0]])?[0];
    }

    let b_order_es: String = op.axes.axes(InOut::In(1)).map(|a| a.repr).collect();
    let b_order_mm = format!("{prefix}{k}{n}");
    let b_order_mm_t = format!("{prefix}{n}{k}");
    let b_transform =
        format!("{b_order_es}->{b_order_mm}").parse::<AxesMapping>()?.translate_to_axis_ops()?;
    let b_transform_t =
        format!("{b_order_es}->{b_order_mm_t}").parse::<AxesMapping>()?.translate_to_axis_ops()?;
    let transpose_b = transposed(&b_order_es, &prefix, k, n, false)?;
    let b_transform = if transpose_b { b_transform_t } else { b_transform };
    let name = format!("{node_name}.fix_b");
    for op in b_transform {
        wire[1] = patch.wire_node(&name, op, &[wire[1]])?[0];
    }

    let c_order_es: String = op.axes.axes(InOut::Out(0)).map(|a| a.repr).collect();
    let c_order_mm = format!("{prefix}{m}{n}");
    let c_order_mm_t = format!("{prefix}{n}{m}");
    let c_transform =
        format!("{c_order_mm}->{c_order_es}").parse::<AxesMapping>()?.translate_to_axis_ops()?;
    let c_transform_t =
        format!("{c_order_mm_t}->{c_order_es}").parse::<AxesMapping>()?.translate_to_axis_ops()?;
    let transpose_c = transposed(&c_order_es, &prefix, m, n, true)?;
    let c_transform = if transpose_c { c_transform_t } else { c_transform };

    let compute_dt = (*target == PrefixMatMulTarget::Device).then_some(compute_dt);

    wire = patch.wire_node(
        node_name,
        PrefixMatMul { transpose_a, transpose_b, transpose_c, compute_dt },
        &wire,
    )?;

    for (ix, op) in c_transform.into_iter().enumerate() {
        wire = patch.wire_node(format!("{node_name}.fix_c.{ix}"), op, &wire)?;
    }
    patch.shunt_outside(model, node.id.into(), wire[0])?;
    Ok(Some(patch))
}

fn matmul_semantic_output_dt(
    a_dt: &DatumType,
    a_plain: bool,
    b_dt: &DatumType,
    b_plain: bool,
) -> DatumType {
    if a_plain && a_dt.is_number() {
        *a_dt
    } else if b_plain && b_dt.is_number() {
        *b_dt
    } else if a_dt.is_number() {
        *a_dt
    } else if b_dt.is_number() {
        *b_dt
    } else {
        f32::datum_type()
    }
}

/// Batched matmul over a common prefix of axes, broadcasting unit prefix axes.
///
/// `compute_dt` has [`EinSum`](super::EinSum)'s meaning and is also the output type. `None` is
/// the standard matmul semantics (output in the plain operand's type): it is what
/// serialization's strict rewrite produces, while lowering for a device sets the resolved type.
#[derive(Clone, Debug, Copy, PartialEq, Eq)]
pub struct PrefixMatMul {
    pub transpose_a: bool,
    pub transpose_b: bool,
    pub transpose_c: bool,
    pub compute_dt: Option<DatumType>,
}

impl PrefixMatMul {
    fn output_shape<D: DimLike + One>(&self, a: &[D], b: &[D]) -> TVec<D> {
        let rank = a.len();
        let mut output: TVec<D> = (0..rank - 2)
            .map(|ix| if a[ix].is_one() { b[ix].clone() } else { a[ix].clone() })
            .collect();
        output.push(a[rank - 2 + self.transpose_a as usize].clone());
        output.push(b[rank - 2 + !self.transpose_b as usize].clone());
        if self.transpose_c {
            output.swap(rank - 2, rank - 1);
        }
        output
    }

    fn mm<Acc: Datum + tract_ndarray::LinalgScalar>(
        &self,
        acc: &mut Tensor,
        a: &Tensor,
        b: &Tensor,
    ) -> TractResult<()> {
        use crate::ndarray::Dimension;
        let casted_a = a.cast_to::<Acc>()?;
        let a = casted_a.to_plain_array_view::<Acc>()?;
        let casted_b = b.cast_to::<Acc>()?;
        let b = casted_b.to_plain_array_view::<Acc>()?;
        let mut c_plain = acc.try_as_plain_ram_mut()?;
        let mut c = c_plain.to_array_view_mut::<Acc>()?;
        for prefix in tract_ndarray::indices(&c.shape()[..c.ndim() - 2]) {
            let mut a = a.view();
            let mut b = b.view();
            let mut c = c.view_mut();
            for &d in prefix.slice().iter() {
                a.index_axis_inplace(tract_ndarray::Axis(0), d.min(a.shape()[0] - 1));
                b.index_axis_inplace(tract_ndarray::Axis(0), d.min(b.shape()[0] - 1));
                c.index_axis_inplace(tract_ndarray::Axis(0), d);
            }
            let a = a.into_dimensionality::<Ix2>().unwrap();
            let b = b.into_dimensionality::<Ix2>().unwrap();
            let mut c = c.into_dimensionality::<Ix2>().unwrap();
            let a = if self.transpose_a { a.t() } else { a };
            let b = if self.transpose_b { b.t() } else { b };
            if self.transpose_c { c.assign(&b.t().dot(&a.t())) } else { c.assign(&a.dot(&b)) }
        }
        Ok(())
    }
}

impl Op for PrefixMatMul {
    fn name(&self) -> StaticName {
        "PrefixMatMul".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!(
            "transpose_a: {} transpose_b: {} transpose_c: {} compute: {:?}",
            self.transpose_a, self.transpose_b, self.transpose_c, self.compute_dt
        )])
    }

    op_as_typed_op!();
}

impl EvalOp for PrefixMatMul {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let c_dt = self.compute_dt.unwrap_or_else(|| {
            let a_dt = inputs[0].datum_type();
            let b_dt = inputs[1].datum_type();
            matmul_semantic_output_dt(&a_dt, inputs[0].is_plain(), &b_dt, inputs[1].is_plain())
        });

        // f16 and bf16 accumulate in f32 and round once: a sequential half-precision dot
        // product stops absorbing terms long before the K of a real matmul.
        let acc_dt = match c_dt {
            DatumType::F16 | DatumType::BF16 => DatumType::F32,
            dt => dt,
        };
        let inputs = dequant_inputs(acc_dt, inputs)?;

        let output_shape = self.output_shape(inputs[0].shape(), inputs[1].shape());

        let mut c = Tensor::zero_dt(acc_dt, &output_shape)?;
        dispatch_floatlike!(Self::mm(acc_dt)(self, &mut c, &inputs[0], &inputs[1]))?;
        let c = if acc_dt == c_dt { c } else { c.cast_to_dt(c_dt)?.into_owned() };
        Ok(tvec!(c.into_tvalue()))
    }
}

impl TypedOp for PrefixMatMul {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        let [a, b] = inputs else {
            bail!("Expects 2 inputs");
        };
        let a_shape = block_quant_aware_input_shape(a)?;
        let b_shape = block_quant_aware_input_shape(b)?;
        let dt = self.compute_dt.unwrap_or(matmul_semantic_output_dt(
            &a.datum_type,
            a.is_plain(),
            &b.datum_type,
            b.is_plain(),
        ));
        Ok(tvec!(dt.fact(self.output_shape(&a_shape, &b_shape))))
    }

    as_op!();
}

#[cfg(test)]
mod test {
    use crate::ops::einsum::EinSum;

    use super::*;
    use proptest::collection::vec;
    use proptest::prelude::*;
    use proptest::test_runner::{TestCaseResult, TestRunner};
    use tract_data::itertools::Itertools;

    pub fn tensor(shape: &[usize]) -> BoxedStrategy<Tensor> {
        let shape = shape.to_vec();
        let len = shape.iter().product::<usize>();
        vec((-10i8..=10i8).prop_map(|i| i as f32), len..=len)
            .prop_map(move |vec| tensor1(&vec).into_shape(&shape).unwrap())
            .boxed()
    }

    fn full_shapes(e: &AxesMapping) -> BoxedStrategy<(Vec<usize>, Vec<usize>)> {
        let e = e.clone();
        let inputs_axes = e
            .iter_all_axes()
            .filter(|axis| axis.inputs[0].len() + axis.inputs[1].len() > 0)
            .cloned()
            .collect_vec();
        let dims = vec![2usize..6; inputs_axes.len()];
        dims.prop_map(move |dims| {
            let a: Vec<usize> = e
                .axes(InOut::In(0))
                .map(|a| dims[inputs_axes.iter().position(|b| a == b).unwrap()])
                .collect_vec();
            let b: Vec<usize> = e
                .axes(InOut::In(1))
                .map(|a| dims[inputs_axes.iter().position(|b| a == b).unwrap()])
                .collect_vec();
            (a, b)
        })
        .boxed()
    }

    fn test_expr(expr: &str) -> TestCaseResult {
        let expr = expr.to_string();
        let mut runner = TestRunner::default();
        let axes: AxesMapping = expr.parse().unwrap();
        fn is_k(axes: &AxesMapping, input: usize, position: usize) -> bool {
            let axis = axes.axis((InOut::In(input), position)).unwrap();
            axis.inputs[1 - input].len() == 1 && axis.outputs[0].len() == 0
        }
        fn is_disapearing_axis(axes: &AxesMapping, input: usize, position: usize) -> bool {
            let axis = axes.axis((InOut::In(input), position)).unwrap();
            axis.outputs[0].len() == 0
        }
        let cases = full_shapes(&axes)
            .prop_flat_map(|(a, b)| {
                (
                    a.iter()
                        .enumerate()
                        .map(|(ix, d)| {
                            if is_k(&axes, 0, ix) {
                                prop_oneof![Just(*d)].boxed()
                            } else if is_disapearing_axis(&axes, 0, ix) {
                                Just(1).boxed()
                            } else {
                                prop_oneof![Just(1usize), Just(*d)].boxed()
                            }
                        })
                        .collect_vec(),
                    b.iter()
                        .enumerate()
                        .map(|(ix, d)| {
                            if is_k(&axes, 1, ix) {
                                prop_oneof![Just(*d)].boxed()
                            } else if is_disapearing_axis(&axes, 1, ix) {
                                Just(1).boxed()
                            } else {
                                prop_oneof![Just(1usize), Just(*d)].boxed()
                            }
                        })
                        .collect_vec(),
                )
            })
            .prop_flat_map(|(a_shape, b_shape)| (tensor(&a_shape), tensor(&b_shape)))
            .prop_map(|(a, b)| EinSumProblem { expr: expr.clone(), a, b });
        runner.run(&cases, |pb| pb.check().map_err(|e| TestCaseError::fail(e.to_string())))?;
        Ok(())
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct EinSumProblem {
        expr: String,
        a: Tensor,
        b: Tensor,
    }

    impl EinSumProblem {
        fn check(&self) -> TractResult<()> {
            let mut model = TypedModel::default();
            let sa = model.add_source("a", f32::fact(self.a.shape()))?;
            let sb = model.add_source("b", f32::fact(self.b.shape()))?;
            let einsum = model.wire_node(
                "einsum",
                EinSum::with_default_compute(self.expr.parse().unwrap(), f32::datum_type()),
                &[sa, sb],
            )?;
            model.select_output_outlets(&einsum)?;
            let a = self.a.clone().into_tvalue();
            let b = self.b.clone().into_tvalue();
            let inputs = tvec!(a, b);
            let reference = TypedRunnableModel::new(model.clone())?.run(inputs.clone())?.remove(0);
            rewrite_einsum_to_prefix_matmul(
                &mut model,
                PrefixMatMulTarget::StandardMatMulOrEinSum,
            )?;
            assert!(model.nodes.iter().all(|n| !n.op_is::<EinSum>()));
            let test = TypedRunnableModel::new(model)?.run(inputs)?.remove(0);
            reference.close_enough(&test, true)
        }
    }

    #[rustfmt::skip] #[test] fn prop_mk_kn_mn() -> TestCaseResult { test_expr("mk,kn->mn") }
    #[rustfmt::skip] #[test] fn prop_km_kn_mn() -> TestCaseResult { test_expr("km,kn->mn") }
    #[rustfmt::skip] #[test] fn prop_mk_nk_mn() -> TestCaseResult { test_expr("mk,nk->mn") }
    #[rustfmt::skip] #[test] fn prop_mk_kn_nm() -> TestCaseResult { test_expr("mk,kn->nm") }
    #[rustfmt::skip] #[test] fn prop_k_kn_mn() -> TestCaseResult { test_expr("k,kn->mn") }
    #[rustfmt::skip] #[test] fn prop_mk_k_mn() -> TestCaseResult { test_expr("mk,k->mn") }
    #[rustfmt::skip] #[test] fn prop_m_n_mn() -> TestCaseResult { test_expr("m,n->mn") }
    #[rustfmt::skip] #[test] fn prop_amk_akn_amn() -> TestCaseResult { test_expr("amk,akn->amn") }
    #[rustfmt::skip] #[test] fn prop_mk_akn_amn() -> TestCaseResult { test_expr("mk,akn->amn") }
    #[rustfmt::skip] #[test] fn prop_btgi_gih_tgh() -> TestCaseResult { test_expr("btgi,gih->tgh") }
    #[rustfmt::skip] #[test] fn prop_tgi_gih_btgh() -> TestCaseResult { test_expr("tgi,gih->btgh") }

    #[test]
    fn k_kn_mn_0() -> TractResult<()> {
        EinSumProblem {
            expr: "k,kn->mn".to_string(),
            a: tensor1(&[0f32, 0f32]),
            b: tensor2(&[[0f32, 0.], [0., 0.]]),
        }
        .check()
    }

    #[test]
    fn mk_k_mn_0() -> TractResult<()> {
        EinSumProblem {
            expr: "mk,k->mn".to_string(),
            a: Tensor::zero::<f32>(&[2, 2]).unwrap(),
            b: Tensor::zero::<f32>(&[2]).unwrap(),
        }
        .check()
    }

    #[test]
    fn mk_k_mn_1() -> TractResult<()> {
        EinSumProblem {
            expr: "mk,k->mn".to_string(),
            a: Tensor::zero::<f32>(&[1, 2]).unwrap(),
            b: Tensor::zero::<f32>(&[2]).unwrap(),
        }
        .check()
    }

    #[test]
    fn mk_kn_nm_0() -> TractResult<()> {
        EinSumProblem {
            expr: "mk,kn->mn".to_string(),
            a: Tensor::zero::<f32>(&[3, 2]).unwrap(),
            b: Tensor::zero::<f32>(&[2, 2]).unwrap(),
        }
        .check()
    }

    #[test]
    fn amk_akn_amn_0() -> TractResult<()> {
        EinSumProblem {
            expr: "amk,akn->amn".to_string(),
            a: Tensor::zero::<f32>(&[1, 1, 2]).unwrap(),
            b: Tensor::zero::<f32>(&[1, 2, 1]).unwrap(),
        }
        .check()
    }

    #[test]
    fn amk_akn_amn_1() -> TractResult<()> {
        EinSumProblem {
            expr: "amk,akn->amn".to_string(),
            a: Tensor::zero::<f32>(&[2, 1, 2]).unwrap(),
            b: Tensor::zero::<f32>(&[1, 2, 1]).unwrap(),
        }
        .check()
    }

    #[test]
    fn amk_akn_amn_2() -> TractResult<()> {
        EinSumProblem {
            expr: "amk,akn->amn".to_string(),
            a: Tensor::zero::<f32>(&[1, 1, 2]).unwrap(),
            b: Tensor::zero::<f32>(&[2, 2, 2]).unwrap(),
        }
        .check()
    }

    #[test]
    fn amk_akn_amn_3() -> TractResult<()> {
        EinSumProblem {
            expr: "amk,akn->amn".to_string(),
            a: Tensor::zero::<f32>(&[1, 1, 2]).unwrap(),
            b: Tensor::zero::<f32>(&[2, 2, 1]).unwrap(),
        }
        .check()
    }

    #[test]
    fn km_anbck_bmn_0() -> TractResult<()> {
        EinSumProblem {
            expr: "km,anbck->bmn".to_string(),
            a: Tensor::zero::<f32>(&[2, 1]).unwrap(),
            b: Tensor::zero::<f32>(&[1, 1, 1, 1, 2]).unwrap(),
        }
        .check()
    }

    fn check_k1(expr: &str, a_shape: &[usize], b_shape: &[usize]) -> TractResult<()> {
        let a_len = a_shape.iter().product::<usize>();
        let b_len = b_shape.iter().product::<usize>();
        let a =
            tensor1(&(0..a_len).map(|i| (i + 1) as f32).collect_vec()).into_shape(a_shape).unwrap();
        let b = tensor1(&(0..b_len).map(|i| (i + 7) as f32 * 0.5).collect_vec())
            .into_shape(b_shape)
            .unwrap();
        EinSumProblem { expr: expr.to_string(), a, b }.check()
    }

    // K=1 means the einsum's contraction degenerates to broadcast-mul. detect_rule
    // short-circuits to a Mul op rather than dispatching the GEMM kernel for a single
    // FMA per tile. The gmk,Ngnk->Ngmn pattern with k=1 is what depthwise ConvTranspose
    // lowers to, and the per-tile GEMM overhead dominates in that case.
    #[test]
    fn k1_amk_akn_amn() -> TractResult<()> {
        check_k1("amk,akn->amn", &[2, 3, 1], &[2, 1, 4])
    }

    #[test]
    fn k1_gmk_ngnk_ngmn() -> TractResult<()> {
        check_k1("gmk,Ngnk->Ngmn", &[3, 2, 1], &[1, 3, 4, 1])
    }

    #[test]
    fn k1_mk_kn_mn() -> TractResult<()> {
        check_k1("mk,kn->mn", &[2, 1], &[1, 3])
    }

    // The unit_k_to_broadcast_mul declutter rule is scoped to einsums whose output is
    // consumed by DeconvSum (the original ConvTranspose-K=1 target). For these isolated
    // einsum tests the rule won't fire — outputs still go through OptMatMul correctly,
    // just slower than a broadcast Mul would be. The end-to-end ConvTranspose case is
    // covered by integration tests (DFN3 erb_dec, GTCRN) and verified bit-exact in the
    // PR description.
    #[test]
    fn k1_no_k_axis_outer() -> TractResult<()> {
        check_k1("m,n->mn", &[3], &[4])
    }

    #[test]
    fn k1_high_rank_no_decov_sum() -> TractResult<()> {
        // From a CI proptest failure: a high-rank einsum with K=1, no DeconvSum
        // downstream → rule must not fire, OptMatMul handles it correctly.
        check_k1("wmexk,wxnk->ewnxm", &[2, 1, 2, 2, 1], &[2, 2, 1, 1])
    }

    #[test]
    fn k1_sdpa_shape_no_deconv_sum() -> TractResult<()> {
        // Regression for SDPA failure mode: when head_dim=1, SDPA's score einsum
        // looks like a K=1 case structurally, but it's followed by Softmax (not
        // DeconvSum). Rule must NOT fire — Metal's SDPA fusion would otherwise break.
        check_k1("bhmk,bhnk->bhmn", &[1, 3, 4, 1], &[1, 3, 4, 1])
    }

    #[test]
    fn bf16_accumulates_in_f32() -> TractResult<()> {
        let k = 4096;
        let a = Tensor::from_shape(&[1, k], &vec![bf16::ONE; k])?;
        let b = Tensor::from_shape(&[k, 1], &vec![bf16::ONE; k])?;
        let op = PrefixMatMul {
            transpose_a: false,
            transpose_b: false,
            transpose_c: false,
            compute_dt: Some(DatumType::BF16),
        };
        let c = args_1!(op.eval(&EvalContext::out_of_plan(), tvec!(a.into(), b.into()))?);
        assert_eq!(c.into_tensor(), tensor2(&[[bf16::from_f32(k as f32)]]));
        Ok(())
    }

    #[test]
    fn f16_accumulates_in_f32() -> TractResult<()> {
        let k = 4096;
        let a = Tensor::from_shape(&[1, k], &vec![f16::ONE; k])?;
        let b = Tensor::from_shape(&[k, 1], &vec![f16::ONE; k])?;
        let op = PrefixMatMul {
            transpose_a: false,
            transpose_b: false,
            transpose_c: false,
            compute_dt: Some(DatumType::F16),
        };
        let c = args_1!(op.eval(&EvalContext::out_of_plan(), tvec!(a.into(), b.into()))?);
        assert_eq!(c.into_tensor(), tensor2(&[[f16::from_f32(k as f32)]]));
        Ok(())
    }

    #[test]
    fn q() -> TractResult<()> {
        let qp = QParams::ZpScale { zero_point: 0, scale: 0.1 };
        let op = EinSum {
            axes: "mk,kn,m,,,,,,->mn".parse()?,
            compute_dt: Some(i32::datum_type()),
            out_dt: DatumType::QI8(qp),
            quantized: true,
        };
        let mut model = TypedModelPatch::default();
        let inputs = [
            model.add_source("a", DatumType::QI8(qp).fact([3, 2]))?,
            model.add_source("b", DatumType::QI8(qp).fact([2, 4]))?,
            model.add_source("bias", i32::datum_type().fact([3]))?,
            model.add_const("a0", tensor0(qp.zp_scale().0))?,
            model.add_const("a_scale", tensor0(qp.zp_scale().1))?,
            model.add_const("b0", tensor0(qp.zp_scale().0))?,
            model.add_const("b_scale", tensor0(qp.zp_scale().1))?,
            model.add_const("c0", tensor0(qp.zp_scale().0))?,
            model.add_const("c_scale", tensor0(qp.zp_scale().1))?,
        ];
        let wire = model.wire_node("einsum", op.clone(), &inputs)?;
        model.select_output_outlets(&wire)?;
        rewrite_einsum_to_prefix_matmul(&mut model, PrefixMatMulTarget::StandardMatMulOrEinSum)?;
        assert!(model.nodes.iter().all(|n| !n.op_is::<EinSum>()));
        Ok(())
    }
}
