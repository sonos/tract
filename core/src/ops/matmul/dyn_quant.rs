use std::cell::RefCell;
use std::sync::Arc;

use tract_linalg::dyn_quant::lean::LeanStore;
use tract_linalg::dyn_quant::{
    DynQuantElem, DynQuantGemm, DynQuantScratch, MatrixLayout, PostAct, PostBin, PostOp,
};

use crate::internal::*;
use crate::ops::binary::{BinMiniOp, TypedBinOp};
use crate::ops::dummy::Dummy;
use crate::ops::element_wise::ElementWiseOp;
use crate::ops::math::{Add, Mul};

thread_local! {
    static SCRATCH: RefCell<Vec<DynQuantScratch>> = const { RefCell::new(Vec::new()) };
}

/// Element-wise epilogue folded into the dequantisation of a [`DynQuantLinear`]: optional per-row
/// affine (`row_scale`, `row_shift`), an activation, then an optional binary operation with a
/// second tensor input of the same shape.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct DynQuantEpilogue {
    pub row_scale: Option<Vec<f32>>,
    pub row_shift: Option<Vec<f32>>,
    pub act: PostAct,
    pub bin: PostBin,
}

impl DynQuantEpilogue {
    pub fn is_identity(&self) -> bool {
        self.row_scale.is_none()
            && self.row_shift.is_none()
            && self.act == PostAct::None
            && self.bin == PostBin::None
    }

    fn arity(&self) -> usize {
        1 + (self.bin != PostBin::None) as usize
    }
}

/// A linear layer on a dynamically quantised f32 activation.
///
/// The input is a batch of `k x n` matrices whose `k` axis is `k_axis`. When `k_axis` is the last
/// axis the matrices are the last two axes read as `n x k`, and the leading axes are batches;
/// otherwise every axis after `k_axis` is flattened into `n` and the leading axes are batches. Each
/// matrix is quantised to i8 with an asymmetric scale and zero point per column, multiplied by the per-row
/// quantised weights held in `gemm` and dequantised, with the bias, into an f32 output of the
/// input's shape with the `k` axis replaced by the weights' row count.
///
/// An optional [epilogue](DynQuantEpilogue) runs on the dequantised values before they are
/// rounded to the output type. With `second`, the layer is chained to a second linear layer: the
/// first output is kept as f32, `mid_act` is applied and the second layer quantises it directly,
/// without materialising the intermediate tensor.
#[derive(Clone, Debug)]
pub struct DynQuantLinear {
    pub gemm: Arc<DynQuantGemm>,
    pub second: Option<Arc<DynQuantGemm>>,
    pub k_axis: usize,
    pub mid_act: PostAct,
    pub epilogue: DynQuantEpilogue,
}

impl DynQuantLinear {
    pub fn new(gemm: Arc<DynQuantGemm>, k_axis: usize) -> Self {
        DynQuantLinear {
            gemm,
            second: None,
            k_axis,
            mid_act: PostAct::None,
            epilogue: DynQuantEpilogue::default(),
        }
    }

    fn output_m(&self) -> usize {
        self.second.as_ref().map_or(self.gemm.m(), |g| g.m())
    }
}

impl PartialEq for DynQuantLinear {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.gemm, &other.gemm)
            && match (&self.second, &other.second) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            }
            && self.k_axis == other.k_axis
            && self.mid_act == other.mid_act
            && self.epilogue == other.epilogue
    }
}
impl Eq for DynQuantLinear {}

impl Op for DynQuantLinear {
    fn name(&self) -> StaticName {
        "DynQuantLinear".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        let mut info = vec![format!(
            "k axis: {}, m: {}, k: {}, kernel: {}",
            self.k_axis,
            self.gemm.m(),
            self.gemm.k(),
            self.gemm.kernel_name()
        )];
        if let Some(second) = &self.second {
            info.push(format!(
                "chained with m: {}, k: {}, kernel: {}",
                second.m(),
                second.k(),
                second.kernel_name()
            ));
        }
        if !self.epilogue.is_identity() {
            info.push(format!("epilogue: {:?}", self.epilogue));
        }
        Ok(info)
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

    /// Concrete `(batch, n)` when the matrices of `shape` use the plain row-major layout.
    fn row_major_geometry(&self, shape: &[usize]) -> Option<(usize, usize)> {
        if self.k_axis + 1 == shape.len() || self.batches_are_columns(shape) {
            return None;
        }
        let batch = shape[..self.k_axis].iter().product();
        let n = shape[self.k_axis + 1..].iter().product();
        Some((batch, n))
    }
}

impl DynQuantLinear {
    fn run<T: Datum + DynQuantElem + LeanStore>(
        &self,
        input: &Tensor,
        other: Option<&Tensor>,
    ) -> TractResult<Tensor> {
        let x = input.try_as_plain_ram()?;
        let x = x.as_slice::<T>()?;
        let shape = input.shape();
        let k = self.gemm.k();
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
        let m = self.output_m();
        let mut out_shape: TVec<usize> = shape.into();
        out_shape[self.k_axis] = m;
        let other_ram = other.map(|o| o.try_as_plain_ram()).transpose()?;
        let other_slice = if let Some(other) = other {
            ensure!(
                other.shape() == out_shape.as_slice(),
                "epilogue operand shape {:?} differs from output {:?}",
                other.shape(),
                out_shape
            );
            ensure!(
                other.datum_type() == input.datum_type(),
                "epilogue operand type {:?} differs from input {:?}",
                other.datum_type(),
                input.datum_type()
            );
            let ram = other_ram.as_ref().unwrap();
            Some(ram.as_slice::<T>()?)
        } else {
            if self.epilogue.bin != PostBin::None {
                bail!("DynQuantLinear epilogue needs a second input");
            }
            None
        };
        let mut output = unsafe { Tensor::uninitialized::<T>(&out_shape)? };
        let mut plain = output.try_as_plain_ram_mut()?;
        let y = plain.as_slice_mut::<T>()?;
        let x_layout = self.layout(columns_contiguous, k, n);
        let y_layout = self.layout(columns_contiguous, m, n);
        if self.second.is_some() {
            ensure!(!columns_contiguous, "chained DynQuantLinear requires row-major matrices");
            let second = self.second.as_ref().unwrap();
            let mut scratch1 = SCRATCH.with_borrow_mut(|pool| pool.pop()).unwrap_or_default();
            let mut scratch2 = SCRATCH.with_borrow_mut(|pool| pool.pop()).unwrap_or_default();
            let result = (0..batch).try_for_each(|b| {
                let other_b = other_slice.map(|o| &o[b * m * n..][..m * n]);
                let post = PostOp::<T> {
                    row_scale: self.epilogue.row_scale.as_deref(),
                    row_shift: self.epilogue.row_shift.as_deref(),
                    act: self.epilogue.act,
                    bin: self.epilogue.bin,
                    other: other_b,
                };
                self.gemm.run_chain(
                    second,
                    &mut scratch1,
                    &mut scratch2,
                    &x[b * k * n..][..k * n],
                    x_layout,
                    n,
                    &mut y[b * m * n..][..m * n],
                    y_layout,
                    self.mid_act,
                    &post,
                )
            });
            SCRATCH.with_borrow_mut(|pool| {
                pool.push(scratch1);
                pool.push(scratch2);
            });
            result?;
        } else {
            let mut scratch = SCRATCH.with_borrow_mut(|pool| pool.pop()).unwrap_or_default();
            let result = (0..batch).try_for_each(|b| {
                let other_b = other_slice.map(|o| &o[b * m * n..][..m * n]);
                let post = PostOp::<T> {
                    row_scale: self.epilogue.row_scale.as_deref(),
                    row_shift: self.epilogue.row_shift.as_deref(),
                    act: self.epilogue.act,
                    bin: self.epilogue.bin,
                    other: other_b,
                };
                self.gemm.run_with_post(
                    &mut scratch,
                    &x[b * k * n..][..k * n],
                    x_layout,
                    n,
                    &mut y[b * m * n..][..m * n],
                    y_layout,
                    &post,
                )
            });
            SCRATCH.with_borrow_mut(|pool| pool.push(scratch));
            result?;
        }
        Ok(output)
    }
}

impl EvalOp for DynQuantLinear {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let other = inputs.get(1).map(|t| &**t);
        let output = match inputs[0].datum_type() {
            DatumType::F32 => self.run::<f32>(&inputs[0], other)?,
            DatumType::F16 => self.run::<f16>(&inputs[0], other)?,
            dt => bail!("DynQuantLinear takes f32 or f16, got {dt:?}"),
        };
        Ok(tvec!(output.into_tvalue()))
    }
}

impl TypedOp for DynQuantLinear {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(
            inputs.len() == self.epilogue.arity(),
            "DynQuantLinear expects {} inputs, got {}",
            self.epilogue.arity(),
            inputs.len()
        );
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
        shape.set(self.k_axis, self.output_m().to_dim());
        if let Some(other) = inputs.get(1) {
            ensure!(
                other.datum_type == inputs[0].datum_type,
                "DynQuantLinear epilogue operand type differs from input"
            );
            ensure!(
                other.shape == shape,
                "DynQuantLinear epilogue operand shape {:?} differs from output {shape:?}",
                other.shape
            );
        }
        Ok(tvec!(inputs[0].datum_type.fact(shape)))
    }

    fn cost(&self, inputs: &[&TypedFact]) -> TractResult<TVec<(Cost, TDim)>> {
        let (batch, n) = self.geometry(&inputs[0].shape);
        let macs =
            self.gemm.m() * self.gemm.k() + self.second.as_ref().map_or(0, |g| g.m() * g.k());
        Ok(tvec!((Cost::FMA(i8::datum_type()), batch * n * macs.to_dim())))
    }

    fn declutter(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        if let Some(patch) = self.try_fuse_epilogue(model, node)? {
            return Ok(Some(patch));
        }
        if let Some(patch) = self.try_fuse_chain(model, node)? {
            return Ok(Some(patch));
        }
        Ok(None)
    }

    as_op!();
}

fn is_hard_swish(node: &TypedNode) -> bool {
    node.op_as::<ElementWiseOp>()
        .is_some_and(|op| op.0.downcast_ref::<crate::ops::nn::HardSwish>().is_some())
}

fn is_binop<B: BinMiniOp>(node: &TypedNode) -> bool {
    node.op_as::<TypedBinOp>().is_some_and(|op| op.0.is::<B>())
}

impl DynQuantLinear {
    fn with_epilogue(&self, epilogue: DynQuantEpilogue) -> DynQuantLinear {
        DynQuantLinear { epilogue, ..self.clone() }
    }

    fn try_fuse_epilogue(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        let our_outlet = OutletId::new(node.id, 0);
        if model.outputs.iter().any(|o| *o == our_outlet) {
            return Ok(None);
        }
        let succs = model.outlet_successors(our_outlet);
        if succs.len() != 1 {
            return Ok(None);
        }
        let inlet = succs[0];
        let succ = &model.nodes()[inlet.node];
        if succ.op_is::<Dummy>() || succ.outputs.len() != 1 {
            return Ok(None);
        }
        let out_fact = model.outlet_fact(our_outlet)?;
        let succ_outlet = OutletId::new(succ.id, 0);
        let succ_fact = model.outlet_fact(succ_outlet)?;

        // Unary HardSwish right after the linear layer.
        if inlet.slot == 0 && succ.inputs.len() == 1 && is_hard_swish(succ) {
            if self.epilogue.act != PostAct::None || self.epilogue.bin != PostBin::None {
                return Ok(None);
            }
            if succ_fact.datum_type != out_fact.datum_type || succ_fact.shape != out_fact.shape {
                return Ok(None);
            }
            let mut epilogue = self.epilogue.clone();
            epilogue.act = PostAct::HardSwish;
            let mut patch = TypedModelPatch::default();
            let inputs = patch.taps(model, &node.inputs)?;
            let out = patch.wire_node(&node.name, self.with_epilogue(epilogue), &inputs)?;
            patch.shunt_outside(model, succ_outlet, out[0])?;
            return Ok(Some(patch));
        }

        // Residual-like same-shape Add/Mul.
        if succ.inputs.len() == 2 && (is_binop::<Add>(succ) || is_binop::<Mul>(succ)) {
            if self.epilogue.bin != PostBin::None {
                return Ok(None);
            }
            let other_outlet = succ.inputs[1 - inlet.slot];
            if other_outlet == our_outlet {
                return Ok(None);
            }
            let other_fact = model.outlet_fact(other_outlet)?;
            if other_fact.datum_type != out_fact.datum_type
                || other_fact.shape != out_fact.shape
                || succ_fact.datum_type != out_fact.datum_type
                || succ_fact.shape != out_fact.shape
            {
                return Ok(None);
            }
            let mut epilogue = self.epilogue.clone();
            epilogue.bin = if is_binop::<Add>(succ) { PostBin::Add } else { PostBin::Mul };
            let mut patch = TypedModelPatch::default();
            let mut inputs = patch.taps(model, &node.inputs)?;
            inputs.push(patch.tap_model(model, other_outlet)?);
            let out = patch.wire_node(&node.name, self.with_epilogue(epilogue), &inputs)?;
            patch.shunt_outside(model, succ_outlet, out[0])?;
            return Ok(Some(patch));
        }
        Ok(None)
    }

    fn try_fuse_chain(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        if self.second.is_some()
            || self.epilogue.row_scale.is_some()
            || self.epilogue.row_shift.is_some()
            || self.epilogue.bin != PostBin::None
        {
            return Ok(None);
        }
        let our_outlet = OutletId::new(node.id, 0);
        if model.outputs.iter().any(|o| *o == our_outlet) {
            return Ok(None);
        }
        let succs = model.outlet_successors(our_outlet);
        if succs.len() != 1 || succs[0].slot != 0 {
            return Ok(None);
        }
        let succ = &model.nodes()[succs[0].node];
        let Some(succ_op) = succ.op_as::<DynQuantLinear>() else { return Ok(None) };
        if succ_op.second.is_some()
            || succ_op.k_axis != self.k_axis
            || succ.inputs[0] != our_outlet
            || succ.inputs.len() != succ_op.epilogue.arity()
            || !self.gemm.can_chain(&succ_op.gemm)
            || succ_op.gemm.k() != self.gemm.m()
        {
            return Ok(None);
        }
        let input_fact = model.outlet_fact(node.inputs[0])?;
        let mid_fact = model.outlet_fact(our_outlet)?;
        let input_shape: Option<TVec<usize>> =
            input_fact.shape.iter().map(|d| d.to_usize().ok()).collect();
        let mid_shape: Option<TVec<usize>> =
            mid_fact.shape.iter().map(|d| d.to_usize().ok()).collect();
        let (Some(input_shape), Some(mid_shape)) = (input_shape, mid_shape) else {
            return Ok(None);
        };
        let Some((batch, n)) = self.row_major_geometry(&input_shape) else { return Ok(None) };
        let Some((mid_batch, mid_n)) = self.row_major_geometry(&mid_shape) else {
            return Ok(None);
        };
        if batch != mid_batch
            || n != mid_n
            || self.k_axis >= input_shape.len()
            || input_shape[self.k_axis] != self.gemm.k()
            || mid_shape[self.k_axis] != self.gemm.m()
        {
            return Ok(None);
        }
        let Some(out_shape) = model
            .outlet_fact(OutletId::new(succ.id, 0))?
            .shape
            .iter()
            .map(|d| d.to_usize().ok())
            .collect::<Option<TVec<usize>>>()
        else {
            return Ok(None);
        };
        let mut expected = mid_shape.clone();
        expected[self.k_axis] = succ_op.gemm.m();
        if out_shape != expected {
            return Ok(None);
        }
        let mut patch = TypedModelPatch::default();
        let mut inputs = vec![patch.tap_model(model, node.inputs[0])?];
        if succ_op.epilogue.bin != PostBin::None {
            inputs.push(patch.tap_model(model, succ.inputs[1])?);
        }
        let chain = DynQuantLinear {
            gemm: self.gemm.clone(),
            second: Some(succ_op.gemm.clone()),
            k_axis: self.k_axis,
            mid_act: self.epilogue.act,
            epilogue: succ_op.epilogue.clone(),
        };
        let out = patch.wire_node(&node.name, chain, &inputs)?;
        patch.shunt_outside(model, OutletId::new(succ.id, 0), out[0])?;
        Ok(Some(patch))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::math::{Add, add};
    use crate::ops::nn::hard_swish;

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
                    model.wire_node("dql", DynQuantLinear::new(gemm(m, k, 3), k_axis), &[x])?;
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

    #[test]
    fn fuses_hard_swish_chain_and_residual_add() -> TractResult<()> {
        let shape = [1, 4, 3, 5];
        for dt in [DatumType::F32, DatumType::F16] {
            let build = || -> TractResult<TypedModel> {
                let mut model = TypedModel::default();
                let x = model.add_source("x", dt.fact(shape))?;
                let skip = model.add_source("skip", dt.fact(shape))?;
                let y1 = model.wire_node("dql1", DynQuantLinear::new(gemm(8, 4, 1), 1), &[x])?;
                let hs = model.wire_node("hs", hard_swish(), &[y1[0]])?;
                let y2 =
                    model.wire_node("dql2", DynQuantLinear::new(gemm(4, 8, 2), 1), &[hs[0]])?;
                let out = model.wire_node("res", add(), &[skip, y2[0]])?;
                model.select_output_outlets(&out)?;
                Ok(model)
            };
            let raw = build()?;
            let mut fused = build()?;
            fused.declutter()?;
            let dql: Vec<_> =
                fused.nodes().iter().filter_map(|n| n.op_as::<DynQuantLinear>()).collect();
            assert_eq!(dql.len(), 1, "{dt:?}: expected one fused DynQuantLinear");
            assert!(dql[0].second.is_some(), "{dt:?}: chain not fused");
            assert_eq!(dql[0].mid_act, PostAct::HardSwish);
            assert_eq!(dql[0].epilogue.bin, PostBin::Add);
            assert!(fused.nodes().iter().all(|n| !is_hard_swish(n)), "{dt:?}: HardSwish left");
            assert!(
                fused
                    .nodes()
                    .iter()
                    .all(|n| n.op_as::<TypedBinOp>().is_none_or(|op| !op.0.is::<Add>())),
                "{dt:?}: Add left"
            );
            let nx = shape.iter().product::<usize>();
            let xv: Vec<f32> = (0..nx).map(|i| ((i * 53 + 7) % 201) as f32 / 40.0 - 2.5).collect();
            let sv: Vec<f32> = (0..nx).map(|i| ((i * 29 + 5) % 97) as f32 / 50.0 - 0.8).collect();
            let x = Tensor::from_shape(&shape, &xv)?.cast_to_dt(dt)?.into_owned();
            let skip = Tensor::from_shape(&shape, &sv)?.cast_to_dt(dt)?.into_owned();
            let want =
                SimplePlan::new(raw)?.run(tvec!(x.clone().into(), skip.clone().into()))?.remove(0);
            let got = SimplePlan::new(fused)?.run(tvec!(x.into(), skip.into()))?.remove(0);
            let tol = if dt == DatumType::F16 { 2e-2 } else { 1e-4 };
            let got_t = got.into_tensor();
            let want_t = want.into_tensor();
            let got_f = got_t.cast_to::<f32>()?;
            let want_f = want_t.cast_to::<f32>()?;
            for (g, w) in got_f
                .try_as_plain_ram()?
                .as_slice::<f32>()?
                .iter()
                .zip(want_f.try_as_plain_ram()?.as_slice::<f32>()?.iter())
            {
                assert!(
                    (g - w).abs() <= tol * w.abs().max(1.0),
                    "{dt:?}: fused {g} != reference {w}"
                );
            }
        }
        Ok(())
    }
}
