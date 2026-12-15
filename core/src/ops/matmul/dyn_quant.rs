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
