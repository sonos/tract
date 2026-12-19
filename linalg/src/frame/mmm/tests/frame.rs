use crate::frame::mmm::*;
use crate::{BinOp, LADatum};
use num_traits::AsPrimitive;
use std::ops::Neg;
use tests::display_error;
use tract_data::internal::*;

#[macro_export]
macro_rules! mmm_frame_tests {
    ($ker:expr, $ta:ty, $tb:ty, $tc:ty, $ti:ty) => {
        mod frame {
            use tract_data::internal::*;
            #[allow(unused_imports)]
            use $crate::frame::mmm::tests::frame::*;

            #[test]
            fn row_mul_2_1_3() -> TractResult<()> {
                unsafe { row_mul::<_, $ta, $tb, $tc, $ti>($ker, 2, 3)? }
                Ok(())
            }

            #[test]
            fn row_add_2_1_3() -> TractResult<()> {
                unsafe { row_add::<_, $ta, $tb, $tc, $ti>($ker, 2, 3)? }
                Ok(())
            }

            #[test]
            fn col_mul_2_1_3() -> TractResult<()> {
                unsafe { col_mul::<_, $ta, $tb, $tc, $ti>($ker, 2, 3)? }
                Ok(())
            }

            #[test]
            fn col_add_2_1_3() -> TractResult<()> {
                unsafe { col_add::<_, $ta, $tb, $tc, $ti>($ker, 2, 3)? }
                Ok(())
            }

            #[test]
            fn max_2_1_3() -> TractResult<()> {
                unsafe { max::<_, $ta, $tb, $tc, $ti>($ker, 2, 3)? }
                Ok(())
            }

            #[test]
            fn min_2_1_3() -> TractResult<()> {
                unsafe { min::<_, $ta, $tb, $tc, $ti>($ker, 2, 3)? }
                Ok(())
            }

            #[test]
            fn add_d_2_1_3() -> TractResult<()> {
                unsafe { add_d::<_, $ta, $tb, $tc, $ti>($ker, 2, 3)? }
                Ok(())
            }

            #[test]
            fn add_d_big() -> TractResult<()> {
                unsafe { add_d::<_, $ta, $tb, $tc, $ti>($ker, 197, 1)? }
                Ok(())
            }

            #[test]
            fn lazy_a() -> TractResult<()> {
                $crate::frame::mmm::tests::frame::lazy_a::<_, $ta>($ker)
            }
        }
    };
}

pub unsafe fn fused_ops<
    K: MatMatMulKer<Acc = TI> + 'static,
    TA,
    TB,
    TC,
    TI,
    F: Fn(usize, usize) -> TC,
>(
    ker: &K,
    m: usize,
    n: usize,
    spec: &[FusedSpec],
    expect: F,
) -> TractResult<()>
where
    TA: LADatum + AsPrimitive<TI> + 'static,
    TB: LADatum + AsPrimitive<TI> + 'static,
    TC: LADatum + AsPrimitive<TI> + 'static,
    TI: LADatum + AsPrimitive<TC> + 'static,
    i32: AsPrimitive<TI>,
    usize: AsPrimitive<TI>,
{
    if !ker.runnable() {
        return Ok(());
    };
    crate::setup_test_logger();

    let mut found = Tensor::zero::<TC>(&[m, n])?;
    let c_store = unsafe {
        ker.c_from_data_and_strides(TC::datum_type().size_of(), n as isize, 1)
            .wrap(&mut found.view_mut())
    };
    let mut spec: TVec<FusedSpec> = spec.into();
    spec.push(FusedSpec::Store(c_store));

    unsafe { ker.run(m, n, &spec) }?;
    let expected =
        tract_ndarray::prelude::Array2::from_shape_fn((m, n), |(r, c)| expect(r, c)).into_tensor();
    let err = found.close_enough(&expected, true);
    if err.is_err() {
        display_error(
            found.try_as_plain_ram()?.as_slice::<TC>()?,
            expected.try_as_plain_ram()?.as_slice::<TC>()?,
            m,
            n,
        );
    }
    err
}

pub unsafe fn row_add<K: MatMatMulKer<Acc = TI> + 'static, TA, TB, TC, TI>(
    ker: &K,
    m: usize,
    n: usize,
) -> TractResult<()>
where
    TA: LADatum + AsPrimitive<TI> + 'static,
    TB: LADatum + AsPrimitive<TI> + 'static,
    TC: LADatum + AsPrimitive<TI> + 'static,
    TI: LADatum + AsPrimitive<TC> + 'static + Neg<Output = TI>,
    i32: AsPrimitive<TI>,
    usize: AsPrimitive<TI>,
{
    let bias = (0..m).map(|i| i.as_()).collect::<Vec<TI>>();
    unsafe {
        fused_ops::<K, TA, TB, TC, TI, _>(
            ker,
            m,
            n,
            &[FusedSpec::BinPerRow(tensor1(&bias).view(), BinOp::Add)],
            |r, _| bias[r].as_(),
        )
    }
}

pub unsafe fn row_mul<K: MatMatMulKer<Acc = TI> + 'static, TA, TB, TC, TI>(
    ker: &K,
    m: usize,
    n: usize,
) -> TractResult<()>
where
    TA: LADatum + AsPrimitive<TI> + 'static,
    TB: LADatum + AsPrimitive<TI> + 'static,
    TC: LADatum + AsPrimitive<TI> + 'static,
    TI: LADatum + AsPrimitive<TC> + 'static + Neg<Output = TI>,
    i32: AsPrimitive<TI>,
    usize: AsPrimitive<TI>,
{
    let bias = (0..m).map(|i| i.as_()).collect::<Vec<TI>>();
    unsafe {
        fused_ops::<K, TA, TB, TC, TI, _>(
            ker,
            m,
            n,
            &[
                FusedSpec::BinScalar(&tensor0(1i32.as_()), BinOp::Add),
                FusedSpec::BinPerRow(tensor1(&bias).view(), BinOp::Mul),
            ],
            |r, _| bias[r].as_(),
        )
    }
}

pub unsafe fn col_add<K: MatMatMulKer<Acc = TI> + 'static, TA, TB, TC, TI>(
    ker: &K,
    m: usize,
    n: usize,
) -> TractResult<()>
where
    TA: LADatum + AsPrimitive<TI> + 'static,
    TB: LADatum + AsPrimitive<TI> + 'static,
    TC: LADatum + AsPrimitive<TI> + 'static,
    TI: LADatum + AsPrimitive<TC> + 'static + Neg<Output = TI>,
    i32: AsPrimitive<TI>,
    usize: AsPrimitive<TI>,
{
    let bias = (0..n).map(|i| i.as_()).collect::<Vec<TI>>();
    unsafe {
        fused_ops::<K, TA, TB, TC, TI, _>(
            ker,
            m,
            n,
            &[FusedSpec::BinPerCol(tensor1(&bias).view(), BinOp::Add)],
            |_, c| bias[c].as_(),
        )
    }
}

pub unsafe fn col_mul<K: MatMatMulKer<Acc = TI> + 'static, TA, TB, TC, TI>(
    ker: &K,
    m: usize,
    n: usize,
) -> TractResult<()>
where
    TA: LADatum + AsPrimitive<TI> + 'static,
    TB: LADatum + AsPrimitive<TI> + 'static,
    TC: LADatum + AsPrimitive<TI> + 'static,
    TI: LADatum + AsPrimitive<TC> + 'static + Neg<Output = TI>,
    i32: AsPrimitive<TI>,
    usize: AsPrimitive<TI>,
{
    let bias = (0..n).map(|i| i.as_()).collect::<Vec<TI>>();
    unsafe {
        fused_ops::<K, TA, TB, TC, TI, _>(
            ker,
            m,
            n,
            &[
                FusedSpec::BinScalar(&tensor0(1i32.as_()), BinOp::Add),
                FusedSpec::BinPerCol(tensor1(&bias).view(), BinOp::Mul),
            ],
            |_, c| bias[c].as_(),
        )
    }
}

pub unsafe fn add_d<K: MatMatMulKer<Acc = TI> + 'static, TA, TB, TC, TI>(
    ker: &K,
    m: usize,
    n: usize,
) -> TractResult<()>
where
    TA: LADatum + AsPrimitive<TI> + 'static,
    TB: LADatum + AsPrimitive<TI> + 'static,
    TC: LADatum + AsPrimitive<TI> + 'static,
    TI: LADatum + AsPrimitive<TC> + 'static + Neg<Output = TI>,
    i32: AsPrimitive<TI>,
    usize: AsPrimitive<TI>,
{
    let d = (0..m * n).map(|i| i.as_()).collect::<Vec<TI>>();
    let d = tensor1(&d).into_shape(&[m, n])?;
    let store_spec =
        OutputStoreSpec::View { m_axis: Some(0), n_axis: Some(1), mr: ker.mr(), nr: ker.nr() };
    let view_d = d.to_plain_array_view::<TI>()?.into_dimensionality()?;
    unsafe {
        fused_ops::<K, TA, TB, TC, TI, _>(
            ker,
            m,
            n,
            &[FusedSpec::AddUnicast(store_spec.wrap_read(&d.view()))],
            |r, c| view_d[(r, c)].as_(),
        )
    }
}

pub unsafe fn max<K: MatMatMulKer<Acc = TI>, TA, TB, TC, TI>(
    ker: &K,
    m: usize,
    n: usize,
) -> TractResult<()>
where
    TA: LADatum + AsPrimitive<TI> + 'static,
    TB: LADatum + AsPrimitive<TI> + 'static,
    TC: LADatum + AsPrimitive<TI> + 'static,
    TI: LADatum + AsPrimitive<TC> + 'static + Neg<Output = TI>,
    i32: AsPrimitive<TI>,
    usize: AsPrimitive<TI>,
{
    let five: TI = 5.as_();
    unsafe {
        fused_ops::<K, TA, TB, TC, TI, _>(
            ker,
            m,
            n,
            &[FusedSpec::BinScalar(&tensor0(five), BinOp::Max)],
            |_, _| five.as_(),
        )
    }
}

pub unsafe fn min<K: MatMatMulKer<Acc = TI>, TA, TB, TC, TI>(
    ker: &K,
    m: usize,
    n: usize,
) -> TractResult<()>
where
    TA: LADatum + AsPrimitive<TI> + 'static,
    TB: LADatum + AsPrimitive<TI> + 'static,
    TC: LADatum + AsPrimitive<TI> + 'static,
    TI: LADatum + AsPrimitive<TC> + 'static + Neg<Output = TI>,
    i32: AsPrimitive<TI>,
    usize: AsPrimitive<TI>,
{
    let five: TI = 5.as_();
    unsafe {
        fused_ops::<K, TA, TB, TC, TI, _>(
            ker,
            m,
            n,
            &[FusedSpec::BinScalar(&tensor0(five), BinOp::Min)],
            |_, _| TC::zero(),
        )
    }
}

/// A [`crate::lazy_pack::LazyPackedInput`] A operand runs through the kernel exactly like
/// its eager pack: same packed bytes, same results, partial and multiple panels included.
pub fn lazy_a<K: MatMatMulKer, TA: LADatum>(ker: &K) -> TractResult<()> {
    if !ker.runnable() {
        return Ok(());
    }
    let Some(format) = ker.packings()[0].0.downcast_ref::<crate::pack::PackedFormat>() else {
        return Ok(());
    };
    if format.dt != TA::datum_type() {
        return Ok(());
    }
    let (mr, nr) = (ker.mr(), ker.nr());
    for (k, m, n) in [(3, 2 * mr + 1, nr + 1), (17, mr, 2 * nr), (1, 1, 1), (8, 3 * mr, nr)] {
        let a = tensor1(&(0..k * m).map(|i| (i % 23) as f32 * 0.125 - 1.0).collect::<Vec<_>>())
            .into_shape(&[k, m])?
            .cast_to_dt(TA::datum_type())?
            .into_owned();
        let b = tensor1(&(0..k * n).map(|i| (i % 19) as f32 * 0.25 - 2.0).collect::<Vec<_>>())
            .into_shape(&[k, n])?
            .cast_to_dt(TA::datum_type())?
            .into_owned();
        let pb = ker.packings()[0].1.prepare_one(&b, 0, 1)?;
        let eager = format.prepare_one(&a, 0, 1)?;
        let lazy = crate::lazy_pack::LazyPackedInput::new(format, std::sync::Arc::new(a), 0, 0, 1)?
            .context("contiguous mn should pack lazily")?;
        let run = |pa: &dyn MMMInputValue| -> TractResult<Tensor> {
            let mut c = Tensor::zero_dt(TA::datum_type(), &[m, n])?;
            unsafe {
                let store = ker.c_view(Some(0), Some(1)).wrap(&mut c.view_mut());
                ker.run(
                    m,
                    n,
                    &[
                        FusedSpec::AddMatMul {
                            a: AsInputValue::Borrowed(pa),
                            b: AsInputValue::Borrowed(&*pb),
                            packing: 0,
                        },
                        FusedSpec::Store(store),
                    ],
                )?;
            }
            Ok(c)
        };
        assert_eq!(run(&lazy)?, run(&*eager)?, "lazy A k={k} m={m} n={n}");
    }
    Ok(())
}

/// Exercise the mixed-precision fused residual on complete and border tiles.
/// The half residual's backing storage is padded by one element along its
/// contiguous axis, so even the old erroneous 4-byte read stays in bounds.
pub fn f16_unicast_f32_accumulator(
    ker: &dyn MatMatMul,
    packing: usize,
    m: usize,
    k: usize,
    n: usize,
) -> TractResult<()> {
    if !ker.runnable() {
        return Ok(());
    }
    assert_eq!(ker.internal_type(), DatumType::F32);
    let a = Tensor::from_shape(&[m, k], &vec![f16::from_f32(0.25); m * k])?;
    let b = Tensor::from_shape(&[k, n], &vec![f16::from_f32(0.5); k * n])?;
    let (pack_a, pack_b) = &ker.packings()[packing];
    let pa = pack_a.prepare_one(&a, 1, 0)?;
    let pb = pack_b.prepare_one(&b, 0, 1)?;
    let bias: Vec<f32> = (0..n).map(|c| (c % 5) as f32 * 0.25).collect();
    let bias_t = tensor1(&bias);
    let residual = |r: usize, c: usize| 8.0 + ((r + c) % 9) as f32;
    for transposed in [false, true] {
        let shape = if transposed { [n, m + 1] } else { [m, n + 1] };
        let data: Vec<f16> = (0..shape[0] * shape[1])
            .map(|i| {
                let (r, c) = if transposed {
                    (i % shape[1], i / shape[1])
                } else {
                    (i / shape[1], i % shape[1])
                };
                f16::from_f32(residual(r, c))
            })
            .collect();
        let d = Tensor::from_shape(&shape, &data)?;
        let mut found = Tensor::zero::<f16>(&[m, n])?;
        unsafe {
            let (ma, na) = if transposed { (1, 0) } else { (0, 1) };
            let unicast = ker.c_view(Some(ma), Some(na)).wrap_read(&d.view());
            let store = ker.c_view(Some(0), Some(1)).wrap(&mut found.view_mut());
            ker.run(
                m,
                n,
                &[
                    FusedSpec::AddMatMul {
                        a: AsInputValue::Borrowed(&*pa),
                        b: AsInputValue::Borrowed(&*pb),
                        packing,
                    },
                    FusedSpec::BinPerCol(bias_t.view(), BinOp::Add),
                    FusedSpec::AddUnicast(unicast),
                    FusedSpec::Store(store),
                ],
            )?;
        }
        let got = found.to_plain_array_view::<f16>()?;
        for r in 0..m {
            for c in 0..n {
                let expected = f16::from_f32(k as f32 * 0.125 + bias[c] + residual(r, c));
                assert_eq!(
                    got[[r, c]],
                    expected,
                    "{} {m}x{k}x{n} transposed={transposed} ({r},{c})",
                    ker.name()
                );
            }
        }
    }
    Ok(())
}

#[test]
fn generic_f16_unicast_f32_accumulator() -> TractResult<()> {
    let ker = &*crate::generic::mmm::generic_f32_4x4;
    for (m, n) in [(8, 8), (8, 7), (7, 8), (7, 7)] {
        f16_unicast_f32_accumulator(ker, 1, m, 5, n)?;
    }
    Ok(())
}

#[test]
fn float_kernel_refuses_bf16_stores() -> TractResult<()> {
    let ker = &*crate::generic::mmm::generic_f32_4x4;
    let mut c = Tensor::zero_dt(DatumType::BF16, &[4, 4])?;
    let operand = Tensor::zero_dt(DatumType::BF16, &[4, 4])?;
    let mut f32_c = Tensor::zero::<f32>(&[4, 4])?;
    unsafe {
        let store = ker.c_view(Some(0), Some(1)).wrap(&mut c.view_mut());
        assert!(ker.run(4, 4, &[FusedSpec::Store(store)]).is_err());
        let unicast = ker.c_view(Some(0), Some(1)).wrap_read(&operand.view());
        let f32_store = ker.c_view(Some(0), Some(1)).wrap(&mut f32_c.view_mut());
        assert!(
            ker.run(4, 4, &[FusedSpec::AddUnicast(unicast), FusedSpec::Store(f32_store)]).is_err()
        );
    }
    Ok(())
}
