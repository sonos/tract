use crate::DatumType;
use crate::WeightType;
use crate::mmm::ker_item_size;
use crate::mmm::tests::display_error;
use crate::mmm::{AsInputValue, FusedKerSpec, FusedSpec, MatMatMul, MatMatMulKer, OutputStoreKer};
use proptest::collection::vec;
use proptest::prelude::*;
use std::fmt::Debug;
use tract_data::internal::*;

#[macro_export]
macro_rules! mmm_packed_packed_tests {
    ($ker:expr, $packing_id:ident : $packing: expr) => {
        mod $packing_id {
            use super::*;
            #[allow(unused_imports)]
            use proptest::prelude::*;
            #[allow(unused_imports)]
            use tract_data::prelude::f16;
            use tract_data::prelude::*;
            use tract_itertools::Itertools;
            use $crate::frame::mmm::kernel::MatMatMulKer;
            #[allow(unused_imports)]
            use $crate::frame::mmm::tests::packed_packed::*;

            mod fuse {
                use super::*;

                proptest::proptest! {
                    #[test]
                    fn prop(pb in arbitrary_problem(false, $ker, $packing)) {
                        pb.check().unwrap()
                    }
                }

                fn t(a: impl Into<Vec<f32>>, b: impl Into<Vec<f32>>) -> TractResult<()> {
                    PackedPackedProblem::kernel($ker, $packing, a, b).check()
                }

                #[test]
                fn packed_packed_1() -> TractResult<()> {
                    t(vec![1f32; $ker.mr()], vec![1f32; $ker.nr()])
                }

                #[test]
                fn packed_packed_2() -> TractResult<()> {
                    t(vec![1f32; $ker.mr() * 2], vec![1f32; $ker.nr() * 2])
                }

                #[test]
                fn packed_packed_13() -> TractResult<()> {
                    t(vec![1f32; $ker.mr() * 13], vec![1f32; $ker.nr() * 13])
                }

                #[test]
                fn packed_packed_a_scale() -> TractResult<()> {
                    t((1..=$ker.mr() as i64).map(|x| x as f32).collect_vec(), vec![1f32; $ker.nr()])
                }

                #[test]
                fn packed_packed_a_scale_times_2() -> TractResult<()> {
                    t(
                        (1..=2 * $ker.mr() as i64).map(|x| x as f32).collect_vec(),
                        vec![1f32; $ker.nr() * 2],
                    )
                }

                #[test]
                fn packed_packed_empty() -> TractResult<()> {
                    t(vec![0f32; 0], vec![0f32; 0])
                }

                #[test]
                fn packed_packed_bug_1() -> TractResult<()> {
                    t(vec![0f32; $ker.mr()], vec![0f32; $ker.nr()])
                }

                #[test]
                fn packed_packed_bug_2() -> TractResult<()> {
                    let mut a = vec![0f32; $ker.mr()];
                    a[0] = 1.;
                    let mut b = vec![0f32; $ker.nr()];
                    b[0] = 1.;
                    t(a, b)
                }

                #[test]
                fn packed_packed_bug_3() -> TractResult<()> {
                    if $ker.mr() >= 4 {
                        let mut a = vec![0f32; 2 * $ker.mr()];
                        let mut b = vec![0f32; 2 * $ker.nr()];
                        a[2] = -0.7548828f32;
                        a[3] = 0.23547363f32;
                        b[2 * $ker.nr() - 1] = 0.93603516;
                        t(a, b)?;
                    }
                    Ok(())
                }

                #[test]
                fn packed_packed_bug_4() -> TractResult<()> {
                    if $ker.mr() > 16 {
                        let mut a = vec![0f32; $ker.mr()];
                        let mut b = vec![0f32; $ker.nr()];
                        a[16] = 1.;
                        b[0] = 1.;
                        t(a, b)?;
                    }
                    Ok(())
                }

                #[test]
                fn two_products() -> TractResult<()> {
                    let a = (0..13 * $ker.mr()).map(|i| (i % 5 + 1) as f32).collect_vec();
                    let b = (0..13 * $ker.nr()).map(|i| (i % 3 + 1) as f32).collect_vec();
                    PackedPackedProblem::kernel($ker, $packing, a, b).with_products(2).check()
                }

                #[test]
                fn deep_k() -> TractResult<()> {
                    let k = 769;
                    let a = (0..k * $ker.mr()).map(|i| (i % 5) as f32 - 2.).collect_vec();
                    let b = (0..k * $ker.nr()).map(|i| (i % 3) as f32 - 1.).collect_vec();
                    t(a, b)
                }
            }

            mod frame {
                use super::*;

                proptest::proptest! {
                    #[test]
                    fn prop(pb in arbitrary_problem(true, $ker, $packing)) {
                        pb.check().unwrap()
                    }
                }

                fn t(
                    m: usize,
                    n: usize,
                    a: impl Into<Vec<f32>>,
                    b: impl Into<Vec<f32>>,
                ) -> TractResult<()> {
                    PackedPackedProblem::frame($ker, $packing, m, n, a, b).check()
                }

                fn ti(
                    m: usize,
                    n: usize,
                    a: impl Into<Vec<i32>>,
                    b: impl Into<Vec<i32>>,
                ) -> TractResult<()> {
                    let a = a.into().into_iter().map(|i| i as f32).collect_vec();
                    let b = b.into().into_iter().map(|i| i as f32).collect_vec();
                    t(m, n, a, b)
                }

                #[test]
                fn trivial_1x2() -> TractResult<()> {
                    ti(1, 2, [0], [0, 0])
                }

                #[test]
                fn packed_packed_empty() -> TractResult<()> {
                    t($ker.mr(), $ker.nr(), [], [])
                }

                #[test]
                fn packed_packed_empty_2() -> TractResult<()> {
                    t(2 * $ker.mr(), 2 * $ker.nr(), [], [])
                }

                #[test]
                fn mat_mul_1() -> TractResult<()> {
                    ti(3, 2, [-3, 3, 5, -5, 6, 0, -6, -5, 0, 0, 9, 7], [-8, 5, 5, -3, 5, 7, -8, -1])
                }

                #[test]
                fn mat_mul_2() -> TractResult<()> {
                    ti(1, 3, [122, 82], [0, 0, 37, 0, 0, 57])
                }

                #[test]
                fn two_products() -> TractResult<()> {
                    let (m, n) = ($ker.mr() + 1, $ker.nr() + 1);
                    let a = (0..13 * m).map(|i| (i % 5 + 1) as f32).collect_vec();
                    let b = (0..13 * n).map(|i| (i % 3 + 1) as f32).collect_vec();
                    PackedPackedProblem::frame($ker, $packing, m, n, a, b).with_products(2).check()
                }
            }
        }
    };
}

#[derive(Debug, new)]
pub struct PackedPackedProblem<K>
where
    K: MatMatMulKer,
{
    pub frame_test: Option<(usize, usize)>,
    pub ker: K,
    pub packing: usize,
    pub output_dt: DatumType,
    /// How many `AddMatMul` of `a` by `b` one kernel run accumulates before the store.
    pub products: usize,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

pub fn arbitrary_problem<K: MatMatMulKer>(
    frame_test: bool,
    ker: &K,
    packing: usize,
) -> BoxedStrategy<PackedPackedProblem<K>> {
    let (mr, nr) = (ker.mr(), ker.nr());
    let item_range = if ker.internal_type().is_integer() { (-5f32)..5f32 } else { (-1f32)..1f32 };
    let (m_range, n_range) =
        if frame_test { (1usize..3 * mr, 1usize..3 * nr) } else { (mr..mr + 1, nr..nr + 1) };
    let ker = ker.clone();
    (m_range, 0usize..40, n_range)
        .prop_flat_map(move |(m, k, n)| {
            (
                vec(item_range.clone(), k * m..=k * m),
                vec(item_range.clone(), k * n..=k * n),
                Just((m, n)),
            )
        })
        .prop_map(move |(mut a, mut b, mn)| {
            a.reverse();
            b.reverse();
            PackedPackedProblem {
                frame_test: frame_test.then_some(mn),
                ker: ker.clone(),
                packing,
                output_dt: K::Acc::datum_type(),
                products: 1,
                a,
                b,
            }
        })
        .boxed()
}

impl<K: MatMatMulKer> PackedPackedProblem<K> {
    pub fn kernel(
        ker: &K,
        packing: usize,
        a: impl Into<Vec<f32>>,
        b: impl Into<Vec<f32>>,
    ) -> PackedPackedProblem<K> {
        PackedPackedProblem {
            frame_test: None,
            ker: ker.clone(),
            packing,
            output_dt: K::Acc::datum_type(),
            products: 1,
            a: a.into(),
            b: b.into(),
        }
    }

    pub fn frame(
        ker: &K,
        packing: usize,
        m: usize,
        n: usize,
        a: impl Into<Vec<f32>>,
        b: impl Into<Vec<f32>>,
    ) -> PackedPackedProblem<K> {
        PackedPackedProblem {
            frame_test: Some((m, n)),
            ker: ker.clone(),
            packing,
            output_dt: K::Acc::datum_type(),
            products: 1,
            a: a.into(),
            b: b.into(),
        }
    }

    /// Selects the store dtype for a packed-matmul test; it must be supported by the kernel.
    pub fn with_output_type(mut self, output_dt: DatumType) -> Self {
        assert!(self.ker.stores().contains(&output_dt));
        self.output_dt = output_dt;
        self
    }

    /// Accumulates the product `products` times in one kernel run, as that many `AddMatMul`.
    pub fn with_products(mut self, products: usize) -> Self {
        self.products = products;
        self
    }

    pub fn mkn(&self) -> (usize, usize, usize) {
        let (m, n) = self.frame_test.unwrap_or((self.ker.mr(), self.ker.nr()));
        assert!(m != 0 && n != 0);
        let k = self.a.len() / m;
        assert_eq!(self.b.len() / n, k);
        (m, k, n)
    }

    pub fn padded_inputs(&self) -> TractResult<(Tensor, Tensor)> {
        let (pack_a, pack_b) = &self.ker.packings()[self.packing];
        let (m, k, n) = self.mkn();
        let k_aligned = k.next_multiple_of(pack_a.k_alignment().max(pack_b.k_alignment()));

        let mut a = Tensor::zero::<f32>(&[m, k_aligned])?;
        for row in 0..m {
            for col in 0..k {
                a.try_as_plain_ram_mut()?.to_array_view_mut()?[[row, col]] = self.a[col + k * row];
            }
        }
        if let WeightType::Plain(dt) = pack_a.precursor() {
            a = a.cast_to_dt(dt)?.into_owned();
        }
        let mut b = Tensor::zero::<f32>(&[k_aligned, n])?;
        for row in 0..k {
            for col in 0..n {
                b.try_as_plain_ram_mut()?.to_array_view_mut()?[[row, col]] = self.b[col + n * row];
            }
        }
        if let WeightType::Plain(dt) = pack_b.precursor() {
            b = b.cast_to_dt(dt)?.into_owned();
        }

        Ok((a, b))
    }

    pub fn reference(&self) -> TractResult<Tensor> {
        let (m, k, n) = self.mkn();
        let (pack_a, pack_b) = &self.ker.packings()[self.packing];
        let (mut a, mut b) = self.padded_inputs()?;
        let k_aligned = k.next_multiple_of(pack_a.k_alignment().max(pack_b.k_alignment()));
        a = pack_a.simulate_precision_loss(a)?;
        b = pack_b.simulate_precision_loss(b)?;
        let mut c = Tensor::zero::<K::Acc>(&[m, n])?;

        let a = a.cast_to::<K::Acc>()?;
        let a = a.try_as_plain_ram()?.as_slice::<K::Acc>()?;
        let b = b.cast_to::<K::Acc>()?;
        let b = b.try_as_plain_ram()?.as_slice::<K::Acc>()?;
        let mut c_plain = c.try_as_plain_ram_mut()?;
        let mut view = c_plain.to_array_view_mut::<K::Acc>()?.into_dimensionality()?;
        for ix_m in 0..m {
            for ix_n in 0..n {
                for ix_k in 0..k {
                    let a = a[ix_k + k_aligned * ix_m];
                    let b = b[ix_n + n * ix_k];
                    for _ in 0..self.products {
                        view[(ix_m, ix_n)] += a * b;
                    }
                }
            }
        }
        Ok(c.cast_to_dt(self.output_dt)?.into_owned())
    }

    pub fn run(&self) -> TractResult<Tensor> {
        let (m, k, n) = self.mkn();
        let (pack_a, pack_b) = &self.ker.packings()[self.packing];
        let k_aligned = k.next_multiple_of(pack_a.k_alignment().max(pack_b.k_alignment()));

        let (a, b) = self.padded_inputs()?;
        let pa = pack_a.prepare_one(&a, 1, 0)?;
        let pb = pack_b.prepare_one(&b, 0, 1)?;

        let mut v = unsafe { Tensor::uninitialized_dt(self.output_dt, &[m, n])? };
        let item_size = self.output_dt.size_of();

        if self.frame_test.is_some() {
            unsafe {
                let c = self.ker.c_view(Some(0), Some(1)).wrap(&mut v.view_mut());
                let mut ops: TVec<FusedSpec> = (0..self.products)
                    .map(|_| FusedSpec::AddMatMul {
                        a: AsInputValue::Borrowed(&*pa),
                        b: AsInputValue::Borrowed(&*pb),
                        packing: self.packing,
                    })
                    .collect();
                ops.push(FusedSpec::Store(c));
                self.ker.run(m, n, &ops)?;
            }
        } else {
            let c = OutputStoreKer {
                ptr: v.as_bytes_mut()?.as_mut_ptr(),
                row_byte_stride: (item_size * self.ker.nr()) as isize,
                col_byte_stride: item_size as isize,
                item_size: ker_item_size(self.output_dt),
            };

            let add_mat_mul = FusedKerSpec::AddMatMul {
                k: k_aligned,
                pa: pa.panel_bytes(0, None)?,
                pb: pb.panel_bytes(0, None)?,
                packing: self.packing,
            };
            let mut non_linear_ops = tvec!(FusedKerSpec::Clear);
            non_linear_ops.extend(std::iter::repeat_n(add_mat_mul, self.products));
            non_linear_ops.push(FusedKerSpec::Store(c));
            non_linear_ops.push(FusedKerSpec::Done);
            // SAFETY: kernel tests run only where the host offers the kernel's instruction set, over
            // buffers they own and size for the tile.
            let err = unsafe { self.ker.kernel(&non_linear_ops) };
            assert_eq!(err, 0);
        }
        Ok(v)
    }

    pub fn check(&self) -> TractResult<()> {
        if !self.ker.runnable() {
            return Ok(());
        }
        let expected = self.reference()?;
        let found = self.run()?;
        let app = if K::Acc::datum_type() == f16::datum_type() {
            Approximation::SuperApproximate
        } else {
            Approximation::Approximate
        };
        let result = found.close_enough(&expected, app);
        if result.is_err() {
            let expected_acc = expected.cast_to::<K::Acc>()?;
            let found_acc = found.cast_to::<K::Acc>()?;
            let exp = expected_acc.try_as_plain_ram()?.as_slice::<K::Acc>()?;
            let found = found_acc.try_as_plain_ram()?.as_slice::<K::Acc>()?;
            let (m, _, n) = self.mkn();
            display_error(found, exp, m, n);
        }
        result
    }
}

// Large-shape frame tests that exercise the 2D-blocked tile walk (`run_blocked`):
// the existing `arbitrary_problem` frame proptests only reach 3 panels per dim
// (m,n < 3·mr), below the BLK_MAX=16 blocking
// threshold, so the blocked path was otherwise uncovered. generic_f32_4x4 has
// mr=nr=4, so m,n=80 → 20×20 panels → multiple blocks. Compares the frame
// output against the naive reference (must be bit/approx-exact).
#[cfg(test)]
mod single_thread_blocking {
    use super::PackedPackedProblem;
    use crate::generic::mmm::generic_f32_4x4;
    use tract_data::internal::TractResult;

    fn check_large(m: usize, n: usize, k: usize) -> TractResult<()> {
        let a: Vec<f32> = (0..m * k).map(|i| ((i * 7 + 3) % 13) as f32 - 6.0).collect();
        let b: Vec<f32> = (0..k * n).map(|i| ((i * 5 + 1) % 11) as f32 - 5.0).collect();
        PackedPackedProblem::frame(&*generic_f32_4x4, 0, m, n, a, b).check()
    }

    #[test]
    fn blocked_80x80() -> TractResult<()> {
        check_large(80, 80, 24) // 20×20 panels, multiple BLK_MAX blocks
    }
    #[test]
    fn blocked_skew_200x40() -> TractResult<()> {
        check_large(200, 40, 8) // 50×10 panels (m-axis chunked)
    }
    #[test]
    fn blocked_40x200() -> TractResult<()> {
        check_large(40, 200, 8) // 10×50 panels (n-axis chunked)
    }
    #[test]
    fn blocked_64x64_exact() -> TractResult<()> {
        check_large(64, 64, 16) // exactly 16×16 panels (block boundary)
    }
    #[test]
    fn blocked_68x68_offset() -> TractResult<()> {
        check_large(68, 68, 10) // 17×17 panels (one full block + a 1-panel remainder)
    }
}

#[cfg(test)]
mod quantized_output {
    use super::PackedPackedProblem;
    use crate::generic::mmm::generic_i32_4x4;
    use tract_data::internal::TractResult;
    use tract_data::prelude::DatumType;

    #[test]
    fn packed_i8_output() -> TractResult<()> {
        let a = vec![7.0; 4 * 8];
        let b = vec![5.0; 8 * 4];
        PackedPackedProblem::kernel(&*generic_i32_4x4, 1, a, b)
            .with_output_type(DatumType::I8)
            .check()
    }

    #[test]
    fn framed_i8_output() -> TractResult<()> {
        let a: Vec<f32> = (0..5 * 8).map(|i| (i % 5) as f32 - 2.0).collect();
        let b: Vec<f32> = (0..8 * 6).map(|i| (i % 7) as f32 - 3.0).collect();
        PackedPackedProblem::frame(&*generic_i32_4x4, 1, 5, 6, a, b)
            .with_output_type(DatumType::I8)
            .check()
    }
}
