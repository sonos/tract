use std::cell::RefCell;
use std::sync::Arc;

use tract_linalg::dyn_quant::{DynQuantElem, DynQuantGemm, DynQuantScratch, MatrixLayout};

use crate::internal::*;

thread_local! {
    static SCRATCH: RefCell<Vec<DynQuantScratch>> = const { RefCell::new(Vec::new()) };
}

/// A linear layer on a dynamically quantised f32 activation.
///
/// The input is a batch of `k x n` matrices whose `k` axis is `k_axis`. When `k_axis` is the last
/// axis the matrices are the last two axes read as `n x k`, and the leading axes are batches;
/// otherwise every axis after `k_axis` is flattened into `n` and the leading axes are batches. Each
/// matrix is quantised to i8 with an asymmetric scale and zero point per column, multiplied by the per-row
/// quantised weights held in `gemm` and dequantised, with the bias, into an f32 output of the
/// input's shape with the `k` axis replaced by the weights' row count.
#[derive(Clone, Debug)]
pub struct DynQuantLinear {
    pub gemm: Arc<DynQuantGemm>,
    pub k_axis: usize,
}

impl PartialEq for DynQuantLinear {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.gemm, &other.gemm) && self.k_axis == other.k_axis
    }
}
impl Eq for DynQuantLinear {}

impl Op for DynQuantLinear {
    fn name(&self) -> StaticName {
        "DynQuantLinear".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!(
            "k axis: {}, m: {}, k: {}, kernel: {}",
            self.k_axis,
            self.gemm.m(),
            self.gemm.k(),
            self.gemm.kernel_name()
        )])
    }

    op_as_typed_op!();
}

impl DynQuantLinear {
    fn geometry<D: DimLike>(&self, shape: &[D]) -> (D, D) {
        if self.k_axis + 1 == shape.len() {
            let batch = shape[..shape.len() - 2].iter().cloned().product();
            (batch, shape[shape.len() - 2].clone())
        } else {
            let batch = shape[..self.k_axis].iter().cloned().product();
            (batch, shape[self.k_axis + 1..].iter().cloned().product())
        }
    }

    /// True when every axis after `k_axis` is 1: the batches are then the columns of one matrix.
    fn batches_are_columns(&self, shape: &[usize]) -> bool {
        self.k_axis + 1 < shape.len() && shape[self.k_axis + 1..].iter().all(|d| *d == 1)
    }

    fn layout(&self, columns_contiguous: bool, rows: usize, n: usize) -> MatrixLayout {
        if columns_contiguous {
            MatrixLayout { row_stride: 1, col_stride: rows }
        } else {
            MatrixLayout { row_stride: n, col_stride: 1 }
        }
    }
}

impl DynQuantLinear {
    fn run<T: Datum + DynQuantElem>(&self, input: &Tensor) -> TractResult<Tensor> {
        let x = input.try_as_plain_ram()?;
        let x = x.as_slice::<T>()?;
        let shape = input.shape();
        let (k, m) = (self.gemm.k(), self.gemm.m());
        ensure!(
            self.k_axis < shape.len(),
            "k_axis {} out of range for rank {}",
            self.k_axis,
            shape.len()
        );
        ensure!(
            shape[self.k_axis] == k,
            "input has {} on its k axis, expected {k}",
            shape[self.k_axis]
        );
        let (mut batch, mut n) = self.geometry(shape);
        let columns_contiguous = self.k_axis + 1 == shape.len() || self.batches_are_columns(shape);
        if self.batches_are_columns(shape) {
            (batch, n) = (1, shape[..self.k_axis].iter().product());
        }
        let mut out_shape: TVec<usize> = shape.into();
        out_shape[self.k_axis] = m;
        let mut output = unsafe { Tensor::uninitialized::<T>(&out_shape)? };
        let mut plain = output.try_as_plain_ram_mut()?;
        let y = plain.as_slice_mut::<T>()?;
        let x_layout = self.layout(columns_contiguous, k, n);
        let y_layout = self.layout(columns_contiguous, m, n);
        let mut scratch = SCRATCH.with_borrow_mut(|pool| pool.pop()).unwrap_or_default();
        let result = (0..batch).try_for_each(|b| {
            self.gemm.run(
                &mut scratch,
                &x[b * k * n..][..k * n],
                x_layout,
                n,
                &mut y[b * m * n..][..m * n],
                y_layout,
            )
        });
        SCRATCH.with_borrow_mut(|pool| pool.push(scratch));
        result?;
        Ok(output)
    }
}

impl EvalOp for DynQuantLinear {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let output = match inputs[0].datum_type() {
            DatumType::F32 => self.run::<f32>(&inputs[0])?,
            DatumType::F16 => self.run::<f16>(&inputs[0])?,
            dt => bail!("DynQuantLinear takes f32 or f16, got {dt:?}"),
        };
        Ok(tvec!(output.into_tvalue()))
    }
}

impl TypedOp for DynQuantLinear {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(inputs.len() == 1);
        ensure!(
            inputs[0].datum_type == f32::datum_type() || inputs[0].datum_type == f16::datum_type(),
            "DynQuantLinear takes f32 or f16, got {:?}",
            inputs[0].datum_type
        );
        ensure!(self.k_axis < inputs[0].rank() && inputs[0].rank() >= 2);
        if let Ok(k) = inputs[0].shape[self.k_axis].to_usize() {
            ensure!(
                k == self.gemm.k(),
                "DynQuantLinear input has {k} on its k axis, expected {}",
                self.gemm.k()
            );
        }
        let mut shape = inputs[0].shape.clone();
        shape.set(self.k_axis, self.gemm.m().to_dim());
        Ok(tvec!(inputs[0].datum_type.fact(shape)))
    }

    fn cost(&self, inputs: &[&TypedFact]) -> TractResult<TVec<(Cost, TDim)>> {
        let (batch, n) = self.geometry(&inputs[0].shape);
        Ok(tvec!((
            Cost::FMA(i8::datum_type()),
            batch * n * (self.gemm.m() * self.gemm.k()).to_dim()
        )))
    }

    as_op!();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weights(m: usize, k: usize, seed: usize) -> Vec<i8> {
        (0..m * k).map(|i| (((i * 37 + seed * 11 + 3) % 255) as i32 as i8) / 2).collect()
    }

    fn gemm(m: usize, k: usize, seed: usize) -> Arc<DynQuantGemm> {
        let scale: Vec<f32> = (0..m).map(|i| 0.011 + i as f32 * 0.0017).collect();
        let bias: Vec<f32> = (0..m).map(|i| i as f32 * 0.07 - 0.4).collect();
        let offset: Vec<f32> = (0..m).map(|i| 0.13 - i as f32 * 0.011).collect();
        Arc::new(
            DynQuantGemm::new(&weights(m, k, seed), m, k, scale, Some(bias))
                .unwrap()
                .with_offset(offset)
                .unwrap(),
        )
    }

    /// A single unfused `DynQuantLinear` against the quantisation spec computed per
    /// element in the test.
    #[test]
    fn plain_eval_matches_spec() -> TractResult<()> {
        for (shape, k_axis, m) in [
            (&[1usize, 4, 3, 5][..], 1usize, 8usize),
            (&[2, 3, 4][..], 2, 6),
            (&[4, 1, 1][..], 0, 5),
        ] {
            let k = shape[k_axis];
            let w = weights(m, k, 3);
            let scale: Vec<f32> = (0..m).map(|i| 0.011 + i as f32 * 0.0017).collect();
            let bias: Vec<f32> = (0..m).map(|i| i as f32 * 0.07 - 0.4).collect();
            let offset: Vec<f32> = (0..m).map(|i| 0.13 - i as f32 * 0.011).collect();
            let nx: usize = shape.iter().product();
            let xv: Vec<f32> = (0..nx).map(|i| ((i * 53 + 7) % 201) as f32 / 40.0 - 2.5).collect();
            let mut out_shape = shape.to_vec();
            out_shape[k_axis] = m;
            let strides = |s: &[usize]| -> Vec<usize> {
                let mut st = vec![1usize; s.len()];
                for i in (0..s.len().saturating_sub(1)).rev() {
                    st[i] = st[i + 1] * s[i + 1];
                }
                st
            };
            let (in_st, out_st) = (strides(&shape), strides(&out_shape));
            let no: usize = out_shape.iter().product();
            let mut want = vec![0f32; no];
            for idx in 0..no {
                let mut coords = vec![0usize; shape.len()];
                let mut rem = idx;
                for a in 0..shape.len() {
                    coords[a] = rem / out_st[a];
                    rem %= out_st[a];
                }
                let mi = coords[k_axis];
                let col: Vec<f32> = (0..k)
                    .map(|r| {
                        let mut c = coords.clone();
                        c[k_axis] = r;
                        xv[c.iter().zip(&in_st).map(|(c, s)| c * s).sum::<usize>()]
                    })
                    .collect();
                let (mut lo, mut hi) = (
                    col.iter().cloned().fold(f32::INFINITY, f32::min),
                    col.iter().cloned().fold(f32::NEG_INFINITY, f32::max),
                );
                if lo == hi {
                    lo = lo.min(0.0);
                    hi = hi.max(0.0);
                }
                let (qs, zp, sx) = if hi > lo {
                    let qs = 255.0 / (hi - lo);
                    (qs, (-lo * qs).round() - 128.0, (hi - lo) / 255.0)
                } else {
                    (0.0, 0.0, 0.0)
                };
                let sum: f64 = (0..k)
                    .map(|r| {
                        let q = (col[r] * qs + zp).round_ties_even().clamp(-128.0, 127.0);
                        (scale[mi] as f64 * w[mi * k + r] as f64 + offset[mi] as f64)
                            * sx as f64
                            * (q as f64 - zp as f64)
                    })
                    .sum();
                want[idx] = (sum + bias[mi] as f64) as f32;
            }
            let want = Tensor::from_shape(&out_shape, &want)?;
            for dt in [DatumType::F32, DatumType::F16] {
                let mut model = TypedModel::default();
                let x = model.add_source("x", dt.fact(shape))?;
                let out =
                    model.wire_node("dql", DynQuantLinear { gemm: gemm(m, k, 3), k_axis }, &[x])?;
                model.select_output_outlets(&out)?;
                let input = Tensor::from_shape(&shape, &xv)?.cast_to_dt(dt)?.into_owned();
                let got = SimplePlan::new(model)?.run(tvec!(input.into()))?.remove(0).into_tensor();
                let got = got.cast_to::<f32>()?;
                let tol = if dt == DatumType::F16 { 2e-2 } else { 1e-4 };
                for (g, w) in got
                    .try_as_plain_ram()?
                    .as_slice::<f32>()?
                    .iter()
                    .zip(want.try_as_plain_ram()?.as_slice::<f32>()?)
                {
                    assert!(
                        (g - w).abs() <= tol * w.abs().max(1.0),
                        "{dt:?} shape {shape:?} k_axis {k_axis}: {g} != {w}"
                    );
                }
            }
        }
        Ok(())
    }
}
