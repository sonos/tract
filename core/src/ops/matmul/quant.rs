use anyhow::ensure;
use ops::change_axes::wire_with_rank_broadcast;

use crate::internal::*;
use crate::ops;
use crate::ops::cast::cast;

/// Wires the offsetting of a matrix and zero point node.
///
/// Only wires nodes of u8 type and leaves nodes of different type untouched. A constant
/// input is offset here and wired as a constant, so that codegen can see the weights of a
/// u8 quantized matmul or conv as constants (and precompute their zero-point sums).
pub fn wire_ensure_q8_flavour(
    model: &mut TypedModel,
    prefix: &str,
    input: &mut OutletId,
    input_name: &str,
    zero_point: &mut OutletId,
    wanted_raw_dt: DatumType,
) -> TractResult<()> {
    ensure!(wanted_raw_dt.qparams().is_none());
    ensure!(wanted_raw_dt.size_of() == 1);
    let current = model.outlet_fact(*input)?.datum_type.unquantized();
    ensure!(current.size_of() == 1);
    ensure!(wanted_raw_dt.size_of() == 1);
    if model.outlet_fact(*zero_point)?.datum_type != i32::datum_type() {
        *zero_point = model.wire_node(
            format!("{prefix}.{input_name}_zp.cast"),
            cast(i32::datum_type()),
            &[*zero_point],
        )?[0];
    }
    if current == wanted_raw_dt {
        return Ok(());
    }
    let zp_rank = model.outlet_fact(*zero_point)?.rank();
    let i32_128 = model.add_const(
        format!("{prefix}.{input_name}.128"),
        tensor0(128i32).broadcast_into_rank(zp_rank)?,
    )?;
    let (zp_op, offset, suffix) = if current.unquantized().is_signed() {
        (ops::math::add(), ops::quant::offset_i8_as_u8(), "u8")
    } else {
        (ops::math::sub(), ops::quant::offset_u8_as_i8(), "i8")
    };
    *zero_point = model.wire_node(
        format!("{prefix}.offset_{input_name}_zp_as_{suffix}"),
        zp_op,
        &[*zero_point, i32_128],
    )?[0];
    let name = format!("{prefix}.offset_{input_name}_as_{suffix}");
    *input = if let Some(konst) = model.outlet_fact(*input)?.konst.clone() {
        model.add_const(name, offset.0.eval_out_of_place(&konst, None)?)?
    } else {
        model.wire_node(name, offset, &[*input])?[0]
    };
    Ok(())
}

pub(crate) fn combine_scales(
    model: &mut TypedModel,
    name: &str,
    a_scale: OutletId,
    b_scale: OutletId,
    c_scale: OutletId,
) -> TractResult<OutletId> {
    let ab_scale = wire_with_rank_broadcast(
        format!("{name}.ab_scale"),
        model,
        ops::math::mul(),
        &[a_scale, b_scale],
    )?[0];
    let abc_scale = wire_with_rank_broadcast(
        format!("{name}.abc_scales"),
        model,
        ops::math::div(),
        &[ab_scale, c_scale],
    )?[0];
    Ok(abc_scale)
}

/// Turns the product of the stored values, `A.B`, into the product of the values less their zero
/// points: `(A - a0).(B - b0) = A.B - a0 * sum(B) + b0 * (a0 * k - sum(A))`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compensate_zero_points(
    model: &mut TypedModel,
    name: &str,
    result: OutletId,
    k: TDim,
    a0: OutletId,
    b0: OutletId,
    sum_a: OutletId,
    sum_b: OutletId,
) -> TractResult<OutletId> {
    let output_rank = model.outlet_fact(result)?.rank();
    ensure!(model.outlet_fact(sum_a)?.rank() == output_rank);
    ensure!(model.outlet_fact(sum_b)?.rank() == output_rank);

    let a0 =
        model.wire_node(format!("{name}.cast_a0"), ops::cast::cast(i32::datum_type()), &[a0])?[0];

    let b0 =
        model.wire_node(format!("{name}.cast_b0"), ops::cast::cast(i32::datum_type()), &[b0])?[0];

    let k = model.add_const(format!("{name}.k"), rctensor0(k))?;
    let k = model.wire_node(format!("{name}.cast_k"), ops::cast::cast(i32::datum_type()), &[k])?[0];

    let a0_sum_b = wire_with_rank_broadcast(
        format!("{name}.a0_sum_b"),
        model,
        ops::math::mul(),
        &[a0, sum_b],
    )?[0];

    let a0_k =
        wire_with_rank_broadcast(format!("{name}.a0_k"), model, ops::math::mul(), &[a0, k])?[0];

    let a0_k_minus_sum_a = wire_with_rank_broadcast(
        format!("{name}.a0_k_minus_sum_a"),
        model,
        ops::math::sub(),
        &[a0_k, sum_a],
    )?[0];

    let b0_term = wire_with_rank_broadcast(
        format!("{name}.b0_term"),
        model,
        ops::math::mul(),
        &[b0, a0_k_minus_sum_a],
    )?[0];

    let result = wire_with_rank_broadcast(
        format!("{name}.minus_a0_B"),
        model,
        ops::math::sub(),
        &[result, a0_sum_b],
    )?[0];

    let result = wire_with_rank_broadcast(
        format!("{name}.plus_b0_term"),
        model,
        ops::math::add(),
        &[result, b0_term],
    )?[0];

    Ok(result)
}

pub(crate) fn requant(
    model: &mut TypedModel,
    name: &str,
    wire: OutletId,
    dt: DatumType,
    scale: OutletId,
    zero_point: OutletId,
) -> TractResult<OutletId> {
    let wire = wire_with_rank_broadcast(
        format!("{name}.scale"),
        model,
        ops::quant::scale(),
        &[scale, wire],
    )?[0];

    let zero_point = model.wire_node(
        format!("{name}.cast_c0"),
        ops::cast::cast(i32::datum_type()),
        &[zero_point],
    )?[0];

    let wire = wire_with_rank_broadcast(
        format!("{name}.zeropoint"),
        model,
        ops::math::add(),
        &[wire, zero_point],
    )?[0];

    clamp_and_cast_to(model, name, dt, wire)
}

pub(crate) fn clamp_and_cast_to(
    model: &mut TypedModel,
    name: &str,
    dt: DatumType,
    wire: OutletId,
) -> TractResult<OutletId> {
    if dt == i32::datum_type() {
        return Ok(wire);
    }
    let rank = model.outlet_fact(wire)?.rank();
    let inf = dt
        .unquantized()
        .min_value()
        .cast_to_dt(DatumType::I32)?
        .into_owned()
        .broadcast_into_rank(rank)?
        .into_arc_tensor();
    let inf = model.add_const(format!("{name}.min.const"), inf)?;
    let sup = dt
        .unquantized()
        .max_value()
        .cast_to_dt(DatumType::I32)?
        .into_owned()
        .broadcast_into_rank(rank)?
        .into_arc_tensor();
    let sup = model.add_const(format!("{name}.max.const"), sup)?;
    let wire = model.wire_node(format!("{name}.min"), ops::math::min(), &[wire, sup])?;
    let wire = model.wire_node(format!("{name}.max"), ops::math::max(), &[wire[0], inf])?;
    let wire = model.wire_node(format!("{name}.cast"), ops::cast::cast(dt), &wire)?;
    Ok(wire[0])
}

#[cfg(test)]
mod test {
    use super::*;
    use proptest::collection::vec;
    use proptest::prelude::*;
    use tract_ndarray::prelude::*;

    /// Zero points known at run time only, one for `b` or one by column: the terms are right, and
    /// only two operators run over the whole product.
    #[test]
    fn zero_points_take_two_passes_over_the_product() -> TractResult<()> {
        use crate::ops::binary::TypedBinOp;
        let (h, m, k, n) = (2, 5, 7, 3);
        let a =
            Array3::from_shape_fn((h, m, k), |(h, i, j)| ((h * 91 + i * 31 + j * 7) % 256) as i32);
        let b =
            Array3::from_shape_fn((h, k, n), |(h, i, j)| ((h * 57 + i * 13 + j * 5) % 256) as i32);
        let a0 = 113;
        let product = |a: &Array3<i32>, b: &Array3<i32>| {
            Array3::from_shape_fn((h, m, n), |(h, i, j)| {
                (0..k).map(|k| a[[h, i, k]] * b[[h, k, j]]).sum::<i32>()
            })
        };
        for b0 in [tensor3(&[[[131]]]), tensor3(&[[[131, 0, 7]]])] {
            let mut model = TypedModel::default();
            let s = model.symbols.sym("S");
            let result = model.add_source("result", i32::fact(dims!(h, s, n)))?;
            let a0_wire = model.add_source("a0", i32::fact([1, 1, 1]))?;
            let b0_wire = model.add_source("b0", i32::fact(b0.shape()))?;
            let sum_a = model.add_source("sum_a", i32::fact(dims!(h, s, 1)))?;
            let sum_b = model.add_source("sum_b", i32::fact([h, 1, n]))?;
            let k = k.to_dim();
            let output = compensate_zero_points(
                &mut model, "zp", result, k, a0_wire, b0_wire, sum_a, sum_b,
            )?;
            model.select_output_outlets(&[output])?;
            let model = model.into_decluttered()?;
            let product_shape = &model.outlet_fact(result)?.shape;
            let passes = model.nodes.iter().filter(|n| {
                n.op_is::<TypedBinOp>()
                    && n.inputs
                        .iter()
                        .any(|i| &model.outlet_fact(*i).unwrap().shape == product_shape)
            });
            assert_eq!(passes.count(), 2, "{model}");

            let b0_values = b0.to_plain_array_view::<i32>()?.into_dimensionality::<Ix3>()?;
            let expected = product(&a.mapv(|a| a - a0), &(&b - &b0_values));
            let found = model.into_runnable()?.run(tvec!(
                product(&a, &b).into_tvalue(),
                tensor3(&[[[a0]]]).into_tvalue(),
                b0.clone().into_tvalue(),
                a.sum_axis(Axis(2)).insert_axis(Axis(2)).into_tvalue(),
                b.sum_axis(Axis(1)).insert_axis(Axis(1)).into_tvalue(),
            ))?;
            assert_eq!(*found[0], expected.into_tensor());
        }
        Ok(())
    }

    /// The weights of a quantized matmul (a constant `b` over `CONST_FOLD_MEM_BUDGET`)
    /// get their zero-point sum computed at codegen: the optimized plan sums no weight
    /// at run time and gives the reference answer.
    #[test]
    fn a_large_constant_b_is_not_summed_at_run_time() -> TractResult<()> {
        let b = Array2::<i8>::from_shape_fn((2048, 2560), |(i, j)| {
            (((i * 31 + j * 7) % 255) as i32 - 127) as i8
        });
        check_large_constant_b_is_not_summed_at_run_time(b.into_tensor(), tensor0(3i8))
    }

    /// Same with u8 weights, as onnxruntime's dynamic quantization exports them: they are
    /// offset to i8 before the sum, and must still be seen as constants.
    #[test]
    fn a_large_constant_u8_b_is_not_summed_at_run_time() -> TractResult<()> {
        let b = Array2::<u8>::from_shape_fn((2048, 2560), |(i, j)| ((i * 31 + j * 7) % 255) as u8);
        check_large_constant_b_is_not_summed_at_run_time(b.into_tensor(), tensor0(131u8))
    }

    fn check_large_constant_b_is_not_summed_at_run_time(b: Tensor, b0: Tensor) -> TractResult<()> {
        use crate::ops::einsum::EinSum;
        use crate::ops::nn::Reduce;
        let (k, m) = (b.shape()[0], 4);
        let a = Array2::<i8>::from_shape_fn((m, k), |(i, j)| ((i * 7 + j * 3) % 255) as i8);
        let mut model = TypedModel::default();
        let mut inputs = tvec![model.add_source("a", i8::fact([m, k]))?];
        inputs.push(model.add_const("b", b)?);
        inputs.push(model.add_const("bias", rctensor0(0i32))?);
        inputs.push(model.add_const("a0", rctensor0(1i8))?);
        inputs.push(model.add_const("a_scale", rctensor0(0.02f32))?);
        inputs.push(model.add_const("b0", b0)?);
        inputs.push(model.add_const("b_scale", rctensor0(0.01f32))?);
        inputs.push(model.add_const("c0", rctensor0(0i8))?);
        inputs.push(model.add_const("c_scale", rctensor0(50f32))?);
        let einsum = EinSum {
            axes: "mk,kn,,,,,,,->mn".parse()?,
            compute_dt: Some(i32::datum_type()),
            out_dt: i8::datum_type(),
            quantized: true,
        };
        let output = model.wire_node("einsum", einsum, &inputs)?;
        model.select_output_outlets(&output)?;
        let input = tvec!(a.into_tvalue());
        let reference = model.clone().into_runnable()?.run(input.clone())?.remove(0);
        let optimized = model.into_optimized()?;
        let summed: Vec<&str> = optimized
            .nodes()
            .iter()
            .filter(|n| n.op_is::<Reduce>() && n.name.ends_with(".sum_b"))
            .map(|n| n.name.as_str())
            .collect();
        assert!(summed.is_empty(), "weights summed at run time by {summed:?}");
        let got = optimized.into_runnable()?.run(input)?.remove(0);
        assert_eq!(got, reference);
        Ok(())
    }

    proptest! {
        #[test]
        fn prop_i8_i8_i8(pb in any::<QMatMulProblemI8I8I8>()) {
            pb.check();
        }

        #[test]
        fn prop_i8_i8_u8(pb in any::<QMatMulProblemI8I8U8>()) {
            pb.check();
        }

        #[test]
        fn prop_i8_u8_i8(pb in any::<QMatMulProblemI8U8I8>()) {
            pb.check();
        }

        #[test]
        fn prop_u8_i8_i8(pb in any::<QMatMulProblemU8I8I8>()) {
            pb.check();
        }

        #[test]
        fn prop_i8_u8_u8(pb in any::<QMatMulProblemI8U8U8>()) {
            pb.check();
        }

        #[test]
        fn prop_u8_i8_u8(pb in any::<QMatMulProblemU8I8U8>()) {
            pb.check();
        }

        #[test]
        fn prop_u8_u8_i8(pb in any::<QMatMulProblemU8U8I8>()) {
            pb.check();
        }

        #[test]
        fn prop_u8_u8_u8(pb in any::<QMatMulProblemU8U8U8>()) {
            pb.check();
        }
    }

    #[test]
    fn c0() {
        QMatMulProblemI8I8I8 {
            a: arr2(&[[0]]),
            b: arr2(&[[0]]),
            bias: tensor0(0i32),
            a0: 0,
            b0: 0,
            c0: 1,
            a_scale: 1.0,
            b_scale: 1.0,
            c_scale: 1.0,
        }
        .check();
    }

    #[test]
    fn b_scale() {
        QMatMulProblemI8I8I8 {
            a: arr2(&[[0]]),
            b: arr2(&[[0]]),
            bias: tensor0(0i32),
            a0: 0,
            b0: 0,
            c0: 1,
            a_scale: 1.0,
            b_scale: 2.0,
            c_scale: 1.0,
        }
        .check();
    }

    #[test]
    fn sat() {
        QMatMulProblemI8I8I8 {
            a: arr2(&[[0]]),
            b: arr2(&[[34]]),
            bias: tensor0(0i32),
            a0: -17,
            b0: 1,
            c0: 0,
            a_scale: 1.0,
            b_scale: 0.05,
            c_scale: 0.25,
        }
        .check();
    }

    #[test]
    fn rounding() {
        QMatMulProblemI8I8I8 {
            a: arr2(&[[26]]),
            b: arr2(&[[0]]),
            bias: tensor0(0i32),
            a0: 27,
            b0: -1,
            c0: 1,
            a_scale: 1.0,
            b_scale: 0.05,
            c_scale: 1.0,
        }
        .check();
    }

    #[test]
    fn neg_rounding() {
        QMatMulProblemI8I8I8 {
            a: arr2(&[[-23]]),
            b: arr2(&[[-2]]),
            bias: tensor0(0i32),
            a0: -11,
            b0: -45,
            c0: 0,
            a_scale: 0.1,
            b_scale: 1.0,
            c_scale: 1.0,
        }
        .check();
    }

    #[test]
    fn rounding_ties_2() {
        QMatMulProblemI8I8I8 {
            a: arr2(&[[47], [0]]),
            b: arr2(&[[1, 0, 30]]),
            bias: tensor0(0i32),
            a0: 86,
            b0: 19,
            c0: 0,
            a_scale: 0.1,
            b_scale: 1.0,
            c_scale: 0.6,
        }
        .check();
    }

    #[test]
    fn rounding_ties_3() {
        QMatMulProblemI8I8I8 {
            a: arr2(&[[-30]]),
            b: arr2(&[[0, 107, 0]]),
            bias: tensor0(0i32),
            a0: -59,
            b0: 117,
            c0: 0,
            a_scale: 1.0,
            b_scale: 0.15,
            c_scale: 0.6,
        }
        .check();
    }

    #[test]
    fn onnx_test_matmulinteger() {
        QMatMulProblemI8I8I8 {
            a: arr2(&[[11, 7, 3], [10, 6, 2], [9, 5, 1], [8, 4, 0]]),
            b: arr2(&[[1, 4], [2, 5], [3, 6]]),
            bias: tensor0(0i32),
            a0: 12,
            b0: 0,
            c0: 0,
            a_scale: 1.0,
            b_scale: 1.0,
            c_scale: 1.0,
        }
        .check();
    }

    fn round_ties_to_right(x: f32) -> i32 {
        (x + 0.5).floor() as i32
    }

    fn scale() -> BoxedStrategy<f32> {
        prop_oneof![Just(1.0), (1i32..=20).prop_map(|x| x as f32 / 20.0)].boxed()
    }

    macro_rules! impl_qmmp {
        ($name:ident, $a:ty, $b:ty, $c:ty $(,)?) => {
            #[derive(Debug)]
            struct $name {
                a: Array2<$a>,
                b: Array2<$b>,
                bias: Tensor,
                a0: $a,
                b0: $b,
                c0: $c,
                a_scale: f32,
                b_scale: f32,
                c_scale: f32,
            }

            impl $name {
                fn check(&self) {
                    let check_with = |r: &Array2<$c>, opt: bool, qp: bool| {
                        let t = self.tract(opt, qp);
                        assert!(
                            r.iter().zip(t.iter()).all(|(r, t)| r.max(t) - r.min(t) <= 1),
                            "mismatch! optimized plan: {}, dynamic qparams: {}, reference: {:?}, tract: {:?}",
                            opt,
                            qp,
                            r,
                            t,
                            );
                    };

                    let r = self.reference();
                    check_with(&r, false, false);
                    check_with(&r, false, true);
                    check_with(&r, true, false);
                    check_with(&r, true, true);
                }

                fn reference(&self) -> Array2<$c> {
                    let a = self.a.map(|&x| (x as f32 - self.a0 as f32) * self.a_scale);
                    let b = self.b.map(|&x| (x as f32 - self.b0 as f32) * self.b_scale);
                    let c = a.dot(&b);
                    let c = c.map(|&x| round_ties_to_right(x / self.c_scale) + self.c0 as i32);
                    c.map(|&x| x.max(<$c>::MIN as i32).min(<$c>::MAX as i32) as $c)
                }

                fn tract(&self, opt: bool, qp: bool) -> Array2<$c> {
                    let mut model = TypedModel::default();
                    let mut inputs = tvec![];
                    inputs.push(
                        model
                        .add_source("a", <$a>::fact( &[self.a.nrows(), self.a.ncols()]))
                        .unwrap(),
                        );
                    inputs.push(
                        model
                        .add_source("b", <$b>::fact(&[self.b.nrows(), self.b.ncols()]))
                        .unwrap(),
                        );
                    inputs.push(
                        model
                        .add_source("bias", i32::fact(self.bias.shape()))
                        .unwrap(),
                        );
                    if qp {
                        inputs.push(model.add_source("a0", TypedFact::scalar::<$a>()).unwrap());
                        inputs
                            .push(model.add_source("a_scale", TypedFact::scalar::<f32>()).unwrap());
                        inputs.push(model.add_source("b0", TypedFact::scalar::<$b>()).unwrap());
                        inputs
                            .push(model.add_source("b_scale", TypedFact::scalar::<f32>()).unwrap());
                        inputs.push(model.add_source("c0", TypedFact::scalar::<$c>()).unwrap());
                        inputs
                            .push(model.add_source("c_scale", TypedFact::scalar::<f32>()).unwrap());
                    } else {
                        inputs.push(model.add_const("a0", rctensor0(self.a0)).unwrap());
                        inputs
                            .push(model.add_const("a_scale", rctensor0(self.a_scale)).unwrap());
                        inputs.push(model.add_const("b0", rctensor0(self.b0)).unwrap());
                        inputs
                            .push(model.add_const("b_scale", rctensor0(self.b_scale)).unwrap());
                        inputs.push(model.add_const("c0", rctensor0(self.c0)).unwrap());
                        inputs
                            .push(model.add_const("c_scale", rctensor0(self.c_scale)).unwrap());
                    };
                    let result = model
                        .wire_node(
                            "einsum",
                            crate::ops::einsum::EinSum {
                                axes: "mk,kn,,,,,,,->mn".parse().unwrap(),
                                compute_dt: Some(i32::datum_type()),
                                out_dt: <$c>::datum_type(),
                                quantized: true,
                            },
                            &inputs,
                        ).unwrap();
                    model.select_output_outlets(&result).unwrap();

                    let inputs = if qp {
                        tvec![
                            self.a.clone().into_tensor(),
                            self.b.clone().into_tensor(),
                            self.bias.clone(),
                            self.a0.into(),
                            self.a_scale.into(),
                            self.b0.into(),
                            self.b_scale.into(),
                            self.c0.into(),
                            self.c_scale.into(),
                        ]
                    } else {
                        tvec![
                            self.a.clone().into_tensor(),
                            self.b.clone().into_tensor(),
                            self.bias.clone(),
                        ]
                    };
                    let inputs = inputs.into_iter().map(|t| t.into_tvalue()).collect();
                    let optimized = if opt { model.into_optimized().unwrap() } else { model };
                    let mut outputs = optimized.into_runnable()
                        .unwrap()
                        .run(inputs)
                        .unwrap();
                    outputs
                        .remove(0)
                        .into_tensor()
                        .into_plain_array::<$c>()
                        .unwrap()
                        .into_dimensionality()
                        .unwrap()
                }
            }

            impl Arbitrary for $name {
                type Parameters = ();
                type Strategy = BoxedStrategy<$name>;
                fn arbitrary_with(_args: Self::Parameters) -> Self::Strategy {
                    (1usize..=4, 1usize..=4, 1usize..=4)
                        .prop_flat_map(|(m, k, n)| {
                            (
                                Just((m, k, n)),
                                vec(any::<$a>(), m * k..=m * k),
                                vec(any::<$b>(), k * n..=k * n),
                                any::<$a>(),
                                any::<$b>(),
                                any::<$c>(),
                                scale(),
                                scale(),
                                scale(),
                                )
                        })
                    .prop_map(|((m, k, n), a, b, a0, b0, c0, a_scale, b_scale, c_scale)| {
                        $name {
                            a: Array2::from_shape_vec((m, k), a).unwrap(),
                            b: Array2::from_shape_vec((k, n), b).unwrap(),
                            bias: tensor0(0i32),
                            a0,
                            b0,
                            c0,
                            a_scale,
                            b_scale,
                            c_scale,
                        }
                    })
                    .boxed()
                }
            }
        };
    }

    impl_qmmp! { QMatMulProblemI8I8I8, i8, i8, i8 }
    impl_qmmp! { QMatMulProblemI8I8U8, i8, i8, u8 }
    impl_qmmp! { QMatMulProblemI8U8I8, i8, u8, i8 }
    impl_qmmp! { QMatMulProblemU8I8I8, u8, i8, i8 }
    impl_qmmp! { QMatMulProblemI8U8U8, i8, u8, u8 }
    impl_qmmp! { QMatMulProblemU8I8U8, u8, i8, u8 }
    impl_qmmp! { QMatMulProblemU8U8I8, u8, u8, i8 }
    impl_qmmp! { QMatMulProblemU8U8U8, u8, u8, u8 }

    #[test]
    fn test_qmmp_i8_i8_i8_0() {
        QMatMulProblemI8I8I8 {
            a: arr2(&[[76, 76, 76], [127, -127, 102]]),
            b: arr2(&[[25, 51, 76, 102, 127], [-51, -25, 0, 25, 51], [-25, -51, -76, -102, -127]]),
            bias: tensor0(0i32),
            a0: 51,
            b0: 0,
            c0: -31,
            a_scale: 0.039215688,
            b_scale: 0.039215688,
            c_scale: 0.09411765,
        }
        .check(); // c: [[-52, -41, -31, -21, -10], [127, 64, 0, -62, -126]]
    }

    #[test]
    fn test_qmmp_i8_i8_i8_1() {
        QMatMulProblemI8I8I8 {
            a: arr2(&[[-34, -2]]),
            b: arr2(&[[-79], [21]]),
            bias: tensor0(0i32),
            a0: -87,
            b0: -17,
            c0: 0,
            a_scale: 1.0,
            b_scale: 1.0,
            c_scale: 1.0,
        }
        .check(); // c: [[-52, -41, -31, -21, -10], [127, 64, 0, -62, -126]]
    }

    #[test]
    fn test_qmmp_i8_i8_u8() {
        QMatMulProblemI8I8U8 {
            a: arr2(&[[76, 76, 76], [127, -127, 102]]),
            b: arr2(&[[25, 51, 76, 102, 127], [-51, -25, 0, 25, 51], [-25, -51, -76, -102, -127]]),
            bias: tensor0(0i32),
            a0: 51,
            b0: 0,
            c0: 96,
            a_scale: 0.039215688,
            b_scale: 0.039215688,
            c_scale: 0.09411765,
        }
        .check(); // c: [[75, 86, 96, 106, 117], [255, 191, 127, 65, 1]]
    }

    #[test]
    fn test_qmmp_i8_u8_i8() {
        QMatMulProblemI8U8I8 {
            a: arr2(&[[76, 76, 76], [127, -127, 102]]),
            b: arr2(&[[152, 178, 203, 229, 254], [76, 102, 127, 152, 178], [102, 76, 51, 25, 0]]),
            bias: tensor0(0i32),
            a0: 51,
            b0: 127,
            c0: -31,
            a_scale: 0.039215688,
            b_scale: 0.039215688,
            c_scale: 0.09411765,
        }
        .check(); // c: [[-52, -41, -31, -21, -10], [127, 64, 0, -62, -126]]
    }

    #[test]
    fn test_qmmp_u8_i8_i8() {
        QMatMulProblemU8I8I8 {
            a: arr2(&[[204, 204, 204], [255, 1, 230]]),
            b: arr2(&[[25, 51, 76, 102, 127], [-51, -25, 0, 25, 51], [-25, -51, -76, -102, -127]]),
            bias: tensor0(0i32),
            a0: 179,
            b0: 0,
            c0: -31,
            a_scale: 0.039215688,
            b_scale: 0.039215688,
            c_scale: 0.09411765,
        }
        .check(); // c: [[-52, -41, -31, -21, -10], [127, 64, 0, -62, -126]]
    }

    #[test]
    fn test_qmmp_i8_u8_u8() {
        QMatMulProblemI8U8U8 {
            a: arr2(&[[76, 76, 76], [127, -127, 102]]),
            b: arr2(&[[152, 178, 203, 229, 254], [76, 102, 127, 152, 178], [102, 76, 51, 25, 0]]),
            bias: tensor0(0i32),
            a0: 51,
            b0: 127,
            c0: 96,
            a_scale: 0.039215688,
            b_scale: 0.039215688,
            c_scale: 0.09411765,
        }
        .check(); // c: [[75, 86, 96, 106, 117], [255, 191, 127, 65, 1]]
    }

    #[test]
    fn test_qmmp_u8_i8_u8() {
        QMatMulProblemU8I8U8 {
            a: arr2(&[[204, 204, 204], [255, 1, 230]]),
            b: arr2(&[[25, 51, 76, 102, 127], [-51, -25, 0, 25, 51], [-25, -51, -76, -102, -127]]),
            bias: tensor0(0i32),
            a0: 179,
            b0: 0,
            c0: 96,
            a_scale: 0.039215688,
            b_scale: 0.039215688,
            c_scale: 0.09411765,
        }
        .check(); // c: [[75, 86, 96, 106, 117], [255, 191, 127, 65, 1]]
    }

    #[test]
    fn test_qmmp_u8_u8_i8() {
        QMatMulProblemU8U8I8 {
            a: arr2(&[[204, 204, 204], [255, 1, 230]]),
            b: arr2(&[[152, 178, 203, 229, 254], [76, 102, 127, 152, 178], [102, 76, 51, 25, 0]]),
            bias: tensor0(0i32),
            a0: 179,
            b0: 127,
            c0: -31,
            a_scale: 0.039215688,
            b_scale: 0.039215688,
            c_scale: 0.09411765,
        }
        .check(); // c: [[-52, -41, -31, -21, -10], [127, 64, 0, -62, -126]]
    }

    #[test]
    fn test_qmmp_u8_u8_u8() {
        QMatMulProblemU8U8U8 {
            a: arr2(&[[204, 204, 204], [255, 1, 230]]),
            b: arr2(&[[152, 178, 203, 229, 254], [76, 102, 127, 152, 178], [102, 76, 51, 25, 0]]),
            bias: tensor0(0i32),
            a0: 179,
            b0: 127,
            c0: 96,
            a_scale: 0.039215688,
            b_scale: 0.039215688,
            c_scale: 0.09411765,
        }
        .check(); // c: [[75, 86, 96, 106, 117], [255, 191, 127, 65, 1]]
    }
}
