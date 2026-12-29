use crate::internal::*;
use tract_linalg::MmmDispatch;
use tract_linalg::mmm::{AsInputValue, FusedSpec, MMMInputValue, MatMatMul, Query};
use tract_linalg::pack::PackedFormat;
use tract_linalg::routines::Func;
use tract_ndarray::linalg::general_mat_mul;
use tract_ndarray::prelude::*;

/// The recurrent weight `R`, packed once and reused for every timestep of every
/// call. The `usize` is which of the kernel's packings `R` was prepared in.
type PackedR = (Box<dyn MatMatMul>, usize, Box<dyn MMMInputValue>);

/// Up to this hidden size the input-side product stays in the op: the graph
/// nodes projecting it out cost more to dispatch than the platform kernel saves.
const MAX_UNPROJECTED_HIDDEN: usize = 64;

/// Whole-sequence GRU: the ONNX GRU with `linear_before_reset != 0`, run as one op
/// instead of a `Scan` that dispatches its body once per timestep.
///
/// Valid exactly where [`crate::ops::gru_cell::GruEpilogue`] is: sigmoid `f`, tanh
/// `g`, no peepholes, no extra cell state, no `sequence_lens`. `R` must be a
/// constant. Codegen packs it into the op when the batch size is known, so every
/// state spawned from the plan shares that packing; otherwise each state packs it
/// on its first call.
///
/// The input-side product `X.Wt` does not depend on the recurrent state, so it is
/// taken once over the whole sequence rather than once per step. Above a hidden size
/// of 64, declutter moves it out of the op into the graph -- an `EinSum` plus the
/// `W`-side bias -- so it gets
/// the platform's matmul kernel with `W` packed once, and marks the op `projected`:
/// input 0 is then `X.Wt + Wb`, `[batch, T, 3*hidden]`, and there is no `W` input.
///
/// State: the op works both ways, as the `Scan` it replaces does. By default the
/// hidden state lives in the session and persists across calls -- `initial_h`
/// seeds the first call only -- so models keep their current behaviour bit for
/// bit. With `reset_every_turn` the state is re-seeded from `initial_h` on every
/// call instead, which is the ONNX contract and what a caller managing its own
/// state wants. The flag is named after and means the same as `Scan`'s.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct GruSeq {
    pub hidden: usize,
    pub has_bias: bool,
    /// -1 runs the sequence backwards (the `.back` side of a bidirectional GRU).
    pub chunk: isize,
    /// Fill the `Y` output with the whole sequence. False leaves it empty, for a
    /// caller that only reads `Y_h`.
    pub emit_y: bool,
    /// Re-seed the hidden state from `initial_h` on every call instead of
    /// carrying it in the session. Same meaning as `Scan::reset_every_turn`.
    pub reset_every_turn: bool,
    /// Input 0 is the input-side product `X.Wt + Wb` rather than `X`, and `W` is not
    /// an input. Set by declutter; see the type's docs.
    pub projected: bool,
    /// `R` packed by codegen. `None` until then, or when the batch size is symbolic.
    pub packed_r: Option<PackedR>,
}

#[derive(Default)]
struct GruSeqState {
    h: Option<Tensor>,
    /// R packed on the first call, for an op codegen did not pack it into. Sound
    /// only because the wiring requires `R` to be a constant.
    packed_r: Option<PackedR>,
}

impl std::fmt::Debug for GruSeqState {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.debug_struct("GruSeqState").field("h", &self.h).finish()
    }
}

impl Clone for GruSeqState {
    fn clone(&self) -> Self {
        // The packed weight is a cache; a clone rebuilds it on first use.
        GruSeqState { h: self.h.clone(), packed_r: None }
    }
}

impl Op for GruSeq {
    fn name(&self) -> StaticName {
        "GruSeq".into()
    }
    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!(
            "hidden={} bias={} chunk={} reset_every_turn={} emit_y={} projected={}",
            self.hidden,
            self.has_bias,
            self.chunk,
            self.reset_every_turn,
            self.emit_y,
            self.projected
        )])
    }
    op_as_typed_op!();
}

impl EvalOp for GruSeq {
    not_out_of_plan!();

    /// Stateful even with `reset_every_turn`: the state also holds the packed `R`,
    /// which is a per-run cache rather than part of the recurrence.
    fn state(&self, _ctx: &EvalContext) -> TractResult<Option<Box<dyn OpState>>> {
        Ok(Some(Box::<GruSeqState>::default()))
    }
}

impl OpState for GruSeqState {
    fn eval(
        &mut self,
        _ctx: &EvalContext,
        op: &dyn Op,
        inputs: TVec<TValue>,
    ) -> TractResult<TVec<TValue>> {
        let op = op.downcast_ref::<GruSeq>().context("wrong op")?;
        op.eval_with(&mut self.h, &mut self.packed_r, inputs)
    }

    fn save_to(&self, states: &mut Vec<TValue>) -> TractResult<()> {
        if let Some(h) = &self.h {
            states.push(h.clone().into());
        }
        Ok(())
    }

    fn load_from(
        &mut self,
        _: &mut TurnState,
        states: &mut dyn Iterator<Item = TValue>,
    ) -> TractResult<()> {
        if let Some(h) = states.next() {
            self.h = Some(h.into_tensor());
        } else {
            self.h = None;
        }
        Ok(())
    }

    /// GruSeq carries a single hidden state, not one per lane, so it cannot
    /// be split across lanes -- same stance as the `Scan` it replaces.
    fn reset_lanes(&mut self, _lanes: &[LaneId]) -> TractResult<()> {
        bail!("GruSeq is not lane-aware: it carries a single hidden state")
    }
}

impl GruSeq {
    fn eval_with(
        &self,
        carry: &mut Option<Tensor>,
        packed_r: &mut Option<PackedR>,
        inputs: TVec<TValue>,
    ) -> TractResult<TVec<TValue>> {
        let r_slot = if self.projected { 1 } else { 2 };
        let r = &inputs[r_slot];
        let b = if self.has_bias { Some(&inputs[r_slot + 1]) } else { None };
        let h0 = &inputs[inputs.len() - 1];
        let h = self.hidden;

        // [batch, T, in], or [batch, T, 3*hidden] once projected.
        let x = inputs[0].to_plain_array_view::<f32>()?.into_dimensionality::<Ix3>()?;
        let (batch, t_len, in_size) = x.dim();

        let (wb, rb) = match b {
            Some(b) => {
                // B keeps its direction axis: [1, 6*hidden], unlike W and R.
                let v = b.to_plain_array_view::<f32>()?;
                let b = match v.ndim() {
                    2 => v.into_dimensionality::<Ix2>()?.index_axis_move(Axis(0), 0).to_owned(),
                    _ => v.into_dimensionality::<Ix1>()?.to_owned(),
                };
                (Some(b.slice(s![0..3 * h]).to_owned()), Some(b.slice(s![3 * h..6 * h]).to_owned()))
            }
            None => (None, None),
        };

        // The step loop reads one timestep's rows at a time, so the rows are ordered
        // by timestep, not by batch element.
        let x_permuted = x.permuted_axes([1, 0, 2]);
        let x_by_step = x_permuted.as_standard_layout();
        let x_by_step = x_by_step.to_shape((t_len * batch, in_size))?;
        let mut xw = if self.projected {
            x_by_step.to_owned()
        } else {
            // One GEMM for the whole sequence, the W-side bias folded in once here.
            let w = inputs[1].to_plain_array_view::<f32>()?.into_dimensionality::<Ix2>()?;
            // `dot` would return a column-major product for a single input feature.
            let mut xw = Array2::zeros((t_len * batch, 3 * h));
            general_mat_mul(1.0, &x_by_step, &w.t(), 0.0, &mut xw);
            if let Some(wb) = &wb {
                xw += &wb.view().insert_axis(Axis(0));
            }
            xw
        };

        // Pack R once for the whole model's life, then run tract's own MMM per step
        // -- the same kernel the Scan body dispatches, so the arithmetic matches, but
        // without re-packing or re-dispatching a graph node each timestep.
        if self.packed_r.is_none() && packed_r.is_none() {
            *packed_r = Some(pack_r(&r.clone().into_tensor(), h, batch)?);
        }
        let (mmm, packing, pa) = self.packed_r.as_ref().or(packed_r.as_ref()).unwrap();
        let (_, pack_b) = &mmm.packings()[*packing];

        // With reset_every_turn the initializer wins every call; otherwise the
        // session's carry seeds every call but the first.
        let mut ht: Tensor = match carry.as_ref().filter(|_| !self.reset_every_turn) {
            Some(c) => squeeze_state(c, batch, h)?,
            None => squeeze_state(h0, batch, h)?,
        };

        let sigmoid = Func::Sigmoid.ew_f32()?;
        let tanh = Func::Tanh.ew_f32()?;

        // Everything the loop needs, allocated once -- including the packed form of
        // the per-step state. `prepare_one` would allocate a fresh panel buffer on
        // every timestep; the buffer's size depends only on `h` and `batch`, so it
        // is built here and refilled in place instead.
        let pf = pack_b
            .downcast_ref::<PackedFormat>()
            .context("recurrent product expects a plainly packed B side")?;
        let mut packed_ht = pf.new_packed_buffer(h, batch)?;
        // The recurrent product is stored straight into its [batch, 3*h] layout by
        // stride, so the step needs no transposing copy out of a [3*h, batch] temp.
        let mut rh = Tensor::zero::<f32>(&[batch, 3 * h])?;
        let mut h_next = Tensor::zero::<f32>(&[batch, h])?;
        let mut y = Array3::<f32>::zeros((batch, if self.emit_y { t_len } else { 0 }, h));

        #[cfg(feature = "portable-simd")]
        let r_view = (batch == 1 && h > 0).then(|| r.to_plain_array_view::<f32>().ok()).flatten();
        #[cfg(feature = "portable-simd")]
        let r_rows = r_view.as_ref().and_then(|r| r.as_slice()).filter(|r| r.len() == 3 * h * h);

        for step in 0..t_len {
            let t = if self.chunk < 0 { t_len - 1 - step } else { step };

            // rh = h_prev . R^T (+ R-side bias), written into the same buffer each step.
            #[cfg(feature = "portable-simd")]
            let direct = match r_rows {
                Some(r_rows) => {
                    let bias = rb
                        .as_ref()
                        .map(|b| b.as_slice().context("R-side bias not contiguous"))
                        .transpose()?;
                    simd::mat_vec(
                        r_rows,
                        ht.try_as_plain_ram()?.as_slice::<f32>()?,
                        bias,
                        rh.try_as_plain_ram_mut()?.as_slice_mut::<f32>()?,
                    );
                    true
                }
                None => false,
            };
            #[cfg(not(feature = "portable-simd"))]
            let direct = false;
            if !direct {
                // ht is [batch, h]; the product wants [h, batch], which the packer
                // reaches by stride, so the state never needs transposing into a
                // temporary.
                pf.repack_tensor_view(&mut packed_ht, &ht.view(), 1, 0)?;
                let pb = &packed_ht;
                unsafe {
                    let c = mmm.c_view(Some(1), Some(0)).wrap(&mut rh.view_mut());
                    mmm.run(
                        3 * h,
                        batch,
                        &[
                            FusedSpec::AddMatMul {
                                a: AsInputValue::Borrowed(&**pa),
                                b: AsInputValue::Borrowed(pb),
                                packing: 0,
                            },
                            FusedSpec::Store(c),
                        ],
                    )?;
                }
                if let Some(rb) = &rb {
                    let rb = rb.as_slice().context("R-side bias not contiguous")?;
                    for row in rh.try_as_plain_ram_mut()?.as_slice_mut::<f32>()?.chunks_mut(3 * h) {
                        for (o, b) in row.iter_mut().zip(rb) {
                            *o += b;
                        }
                    }
                }
            }

            let xh_row = &mut xw.as_slice_mut().context("xw not contiguous")?
                [t * batch * 3 * h..(t + 1) * batch * 3 * h];
            crate::ops::gru_cell::gru_cell_rows(
                h,
                batch,
                xh_row,
                rh.try_as_plain_ram()?.as_slice::<f32>()?,
                ht.try_as_plain_ram()?.as_slice::<f32>()?,
                h_next.try_as_plain_ram_mut()?.as_slice_mut::<f32>()?,
                &*sigmoid,
                &*tanh,
            )?;
            std::mem::swap(&mut ht, &mut h_next);
            if self.emit_y {
                y.slice_mut(s![.., t, ..])
                    .assign(&ht.to_plain_array_view::<f32>()?.into_dimensionality::<Ix2>()?);
            }
        }

        *carry = if self.reset_every_turn { None } else { Some(ht.clone()) };
        let mut h_out = ht;
        h_out.insert_axis(1)?; // back to [batch, 1, hidden]
        Ok(tvec!(y.into_tensor().into(), h_out.into()))
    }
}

/// The recurrent product of a single sequence, taken in std::simd straight on the
/// rows of `R`, so that a step neither packs the state nor goes through the matmul
/// dispatch. Behind the `portable-simd` feature, which needs a nightly compiler.
#[cfg(feature = "portable-simd")]
mod simd {
    use std::simd::StdFloat;
    use std::simd::prelude::*;

    /// Whether `mul_add` is one instruction where the kernel is compiled for the
    /// baseline target. Elsewhere it is a library call per lane, so the baseline
    /// kernel multiplies and adds separately.
    const BASELINE_FMA: bool = cfg!(any(target_feature = "fma", target_arch = "aarch64"));

    /// `out = r . v (+ bias)`, `r` row-major with `v.len()` columns: eight rows at a
    /// time, each row's dot product in a vector of its own, the eight summed across
    /// at the end into one vector of eight results.
    #[inline(always)]
    fn body<const FMA: bool>(r: &[f32], v: &[f32], bias: Option<&[f32]>, out: &mut [f32]) {
        let k = v.len();
        let (v8, v_rest) = v.as_chunks::<8>();
        let n = v8.len();
        let dot = |row: &[f32], v: &[f32]| row.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
        let blocks = r.chunks_exact(8 * k).zip(out.as_chunks_mut::<8>().0);
        for (b, (block, sums_out)) in blocks.enumerate() {
            let rows: [&[[f32; 8]]; 8] =
                std::array::from_fn(|j| block[j * k..][..n * 8].as_chunks().0);
            let mut acc = [f32x8::splat(0.0); 8];
            for (c, x) in v8.iter().enumerate() {
                let x = f32x8::from_array(*x);
                for (a, row) in acc.iter_mut().zip(&rows) {
                    // Resliced to `n` where it is read, so that `c` is known to be in
                    // range and the loop keeps no bounds check.
                    let w = f32x8::from_array(row[..n][c]);
                    *a = if FMA { w.mul_add(x, *a) } else { w * x + *a };
                }
            }
            let mut sums = sum_across(acc);
            if !v_rest.is_empty() {
                let tail: [f32; 8] =
                    std::array::from_fn(|j| dot(&block[j * k + n * 8..(j + 1) * k], v_rest));
                sums += f32x8::from_array(tail);
            }
            if let Some(bias) = bias {
                sums += f32x8::from_slice(&bias[b * 8..b * 8 + 8]);
            }
            *sums_out = sums.to_array();
        }
        let done = out.len() / 8 * 8;
        for (i, row) in (done..).zip(r[done * k..].chunks_exact(k)) {
            out[i] = dot(row, v) + bias.map_or(0.0, |b| b[i]);
        }
    }

    /// Lane `j` of the result is the sum of the lanes of `acc[j]`. The pairing steps
    /// shuffle within each 128-bit half (`vhaddps` on x86, `uzp` on Arm), so only the
    /// last step crosses halves.
    #[inline(always)]
    fn sum_across(acc: [f32x8; 8]) -> f32x8 {
        /// Per half: [a0+a1, a2+a3, b0+b1, b2+b3].
        #[inline(always)]
        fn pair(a: f32x8, b: f32x8) -> f32x8 {
            let even = simd_swizzle!(a, b, [0, 2, 8, 10, 4, 6, 12, 14]);
            let odd = simd_swizzle!(a, b, [1, 3, 9, 11, 5, 7, 13, 15]);
            even + odd
        }
        let p01 = pair(acc[0], acc[1]);
        let p23 = pair(acc[2], acc[3]);
        let p45 = pair(acc[4], acc[5]);
        let p67 = pair(acc[6], acc[7]);
        // Lower half: the first four lanes of rows 0-3, upper half: the last four.
        let q0123 = pair(p01, p23);
        let q4567 = pair(p45, p67);
        let low = simd_swizzle!(q0123, q4567, [0, 1, 2, 3, 8, 9, 10, 11]);
        let high = simd_swizzle!(q0123, q4567, [4, 5, 6, 7, 12, 13, 14, 15]);
        low + high
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn body_avx2(r: &[f32], v: &[f32], bias: Option<&[f32]>, out: &mut [f32]) {
        body::<true>(r, v, bias, out)
    }

    /// `out = r . v (+ bias)`, `r` being `out.len()` rows of `v.len()` columns.
    pub fn mat_vec(r: &[f32], v: &[f32], bias: Option<&[f32]>, out: &mut [f32]) {
        assert!(!v.is_empty() && r.len() == out.len() * v.len());
        assert!(bias.is_none_or(|b| b.len() == out.len()));
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("fma") && std::arch::is_x86_feature_detected!("avx2")
        {
            // SAFETY: the CPU has AVX2 and FMA.
            return unsafe { body_avx2(r, v, bias, out) };
        }
        body::<BASELINE_FMA>(r, v, bias, out)
    }

    #[cfg(test)]
    mod tests {
        type Kernel = fn(&[f32], &[f32], Option<&[f32]>, &mut [f32]);

        /// The kernel picked for this machine and both baseline forms against the
        /// plain product, over whole blocks of eight rows and rows left over, whole
        /// chunks of eight columns and columns left over.
        #[test]
        fn mat_vec_is_the_plain_product() {
            let kernels: [(&str, Kernel); 3] = [
                ("picked", super::mat_vec),
                ("fused", super::body::<true>),
                ("unfused", super::body::<false>),
            ];
            for (rows, k) in [(192, 64), (24, 16), (13, 7), (9, 70), (3, 3), (16, 1)] {
                let r: Vec<f32> =
                    (0..rows * k).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
                let v: Vec<f32> = (0..k).map(|i| ((i * 13 % 17) as f32 - 8.0) / 8.0).collect();
                let b: Vec<f32> = (0..rows).map(|i| i as f32 * 0.01).collect();
                for (name, kernel) in kernels {
                    for bias in [Some(&b[..]), None] {
                        let mut out = vec![f32::NAN; rows];
                        kernel(&r, &v, bias, &mut out);
                        for i in 0..rows {
                            let want = (0..k).map(|c| r[i * k + c] * v[c]).sum::<f32>()
                                + bias.map_or(0.0, |b| b[i]);
                            assert!(
                                (out[i] - want).abs() < 1e-4,
                                "{name} {rows}x{k} row {i}: {} instead of {want}",
                                out[i]
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Packs `R` for the recurrent product, computed transposed: R[3h, h] . h_prev[h, batch]
/// -> [3h, batch]. With batch == 1 that is n == 1, which is how tract selects its
/// matrix-vector kernel -- the side that gets packed is R, and the per-step vector is
/// never packed. No extractor: R is packed once, so an extractor would re-run on every
/// panel of every step.
fn pack_r(r: &Tensor, h: usize, batch: usize) -> TractResult<PackedR> {
    let query = Query {
        allow_extractor: false,
        ..Query::plain(f32::datum_type(), Some(3 * h), Some(h), Some(batch))
    };
    let (mmm, packing, _) =
        MmmDispatch::native().pick(&query).context("no matmul kernel for the recurrent product")?;
    let (pack_a, _) = &mmm.packings()[packing];
    let pa = pack_a.prepare_one(r, 1, 0)?;
    Ok((mmm, packing, pa))
}

/// initial_h and the state slot are chunk-shaped [batch, 1, hidden].
fn squeeze_state(t: &Tensor, batch: usize, h: usize) -> TractResult<Tensor> {
    let mut t = t.clone().into_tensor();
    ensure!(
        t.len() == batch * h,
        "GruSeq state holds {} elements, expected batch {batch} x hidden {h}",
        t.len()
    );
    t.set_shape(&[batch, h])?;
    Ok(t)
}

impl TypedOp for GruSeq {
    /// Moves the input-side product into the graph above a hidden size of 64, so it
    /// runs on the platform's matmul kernel with `W` packed once rather than as a
    /// generic GEMM per call.
    fn declutter(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        if self.projected || self.hidden <= MAX_UNPROJECTED_HIDDEN {
            return Ok(None);
        }
        let h = self.hidden;
        let mut patch = TypedModelPatch::default();
        let taps = patch.taps(model, &node.inputs)?;
        let name = &node.name;
        let mut xw = patch.wire_node(
            format!("{name}.xw"),
            crate::ops::einsum::EinSum::with_default_compute(
                "btk,gk->btg".parse()?,
                f32::datum_type(),
            ),
            &[taps[0], taps[1]],
        )?[0];
        if self.has_bias {
            let b_rank = patch.outlet_fact(taps[3])?.rank();
            let mut wb = patch.wire_node(
                format!("{name}.wb"),
                crate::ops::array::Slice::new(b_rank - 1, 0, 3 * h),
                &[taps[3]],
            )?[0];
            for axis in 0..(3 - b_rank) {
                wb =
                    patch.wire_node(format!("{name}.wb.add_axis{axis}"), AxisOp::Add(0), &[wb])?[0];
            }
            xw = patch.wire_node(format!("{name}.xw_b"), crate::ops::math::add(), &[xw, wb])?[0];
        }
        let mut inputs = tvec!(xw);
        inputs.extend(taps[2..].iter().copied());
        let op = GruSeq { projected: true, ..self.clone() };
        let outputs = patch.wire_node(name, op, &inputs)?;
        for (ix, o) in outputs.iter().enumerate() {
            patch.shunt_outside(model, OutletId::new(node.id, ix), *o)?;
        }
        Ok(Some(patch))
    }

    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        let x = inputs[0];
        let batch = x.shape[0].clone();
        let t = x.shape[1].clone();
        let y_len = if self.emit_y { t } else { 0.to_dim() };
        Ok(tvec!(
            f32::fact([batch.clone(), y_len, self.hidden.to_dim()]),
            f32::fact([batch, 1.to_dim(), self.hidden.to_dim()])
        ))
    }
    /// Packs a constant `R` into the op, so states spawned from the plan do not each
    /// pack it on their first call. Needs a concrete batch size: the kernel is picked
    /// for it.
    fn codegen(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        if self.packed_r.is_some() {
            return Ok(None);
        }
        let r_slot = if self.projected { 1 } else { 2 };
        let Some(r) = model.outlet_fact(node.inputs[r_slot])?.konst.clone() else {
            return Ok(None);
        };
        let Ok(batch) = model.outlet_fact(node.inputs[0])?.shape[0].to_usize() else {
            return Ok(None);
        };
        let op = GruSeq { packed_r: Some(pack_r(&r, self.hidden, batch)?), ..self.clone() };
        Ok(Some(TypedModelPatch::replace_single_op(model, node, &node.inputs, op)?))
    }

    as_op!();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::gru_cell::GruEpilogue;

    /// The fused op must reproduce the per-timestep recurrence exactly: same gate
    /// maths, same order, so the only difference from a `Scan` is how often tract
    /// dispatches. Checked against a plain reference loop here; checked against the
    /// real `Scan` lowering end to end on GTCRN.
    fn reference(
        x: &Array3<f32>,
        w: &Array2<f32>,
        r: &Array2<f32>,
        b: Option<&Array1<f32>>,
        h0: &Array2<f32>,
        hidden: usize,
        backward: bool,
    ) -> (Array3<f32>, Array2<f32>) {
        let (batch, t_len, _) = x.dim();
        let mut ht = h0.clone();
        let mut y = Array3::<f32>::zeros((batch, t_len, hidden));
        for step in 0..t_len {
            let t = if backward { t_len - 1 - step } else { step };
            let mut xh = x.slice(s![.., t, ..]).to_owned().dot(&w.t());
            let mut rh = ht.dot(&r.t());
            if let Some(b) = b {
                xh += &b.slice(s![0..3 * hidden]).insert_axis(Axis(0));
                rh += &b.slice(s![3 * hidden..6 * hidden]).insert_axis(Axis(0));
            }
            let out = GruEpilogue { hidden }
                .eval(
                    &EvalContext::out_of_plan(),
                    tvec!(
                        xh.into_tensor().into(),
                        rh.into_tensor().into(),
                        ht.clone().into_tensor().into()
                    ),
                )
                .unwrap();
            ht = out[0]
                .to_plain_array_view::<f32>()
                .unwrap()
                .into_dimensionality::<Ix2>()
                .unwrap()
                .to_owned();
            y.slice_mut(s![.., t, ..]).assign(&ht);
        }
        (y, ht)
    }

    fn run_case(input: usize, batch: usize, t_len: usize, backward: bool, bias: bool) {
        let hidden = 16usize;
        let f = |n: usize, k: f32| Array1::from_iter((0..n).map(|i| ((i as f32) * k).sin() * 0.3));
        let x = f(batch * t_len * input, 0.7).into_shape_with_order((batch, t_len, input)).unwrap();
        let w = f(3 * hidden * input, 0.31).into_shape_with_order((3 * hidden, input)).unwrap();
        let r = f(3 * hidden * hidden, 0.17).into_shape_with_order((3 * hidden, hidden)).unwrap();
        let b = bias.then(|| f(6 * hidden, 0.11));
        let h0 = Array2::<f32>::zeros((batch, hidden));

        let (want_y, want_h) = reference(&x, &w, &r, b.as_ref(), &h0, hidden, backward);

        let op = GruSeq {
            hidden,
            has_bias: bias,
            chunk: if backward { -1 } else { 1 },
            reset_every_turn: false,
            emit_y: true,
            projected: false,
            packed_r: None,
        };
        let mut inputs: TVec<TValue> = tvec!(
            x.clone().into_tensor().into(),
            w.clone().into_tensor().into(),
            r.clone().into_tensor().into()
        );
        if let Some(b) = &b {
            inputs.push(b.clone().into_tensor().into());
        }
        inputs.push(h0.clone().into_tensor().into());
        let mut carry = None;
        let mut packed = None;
        let got = op.eval_with(&mut carry, &mut packed, inputs).unwrap();

        let got_y = got[0].clone().into_tensor();
        let got_h = got[1]
            .to_plain_array_view::<f32>()
            .unwrap()
            .into_dimensionality::<Ix3>()
            .unwrap()
            .index_axis_move(Axis(1), 0)
            .to_owned();

        // Tolerance, not equality: the reference GEMMs through `matrixmultiply` and
        // the op through tract's MMM. Their last bits differ on targets with no SIMD
        // mmm kernel, and the gap compounds over a 33-step recurrence. Bit-exactness
        // holds against the `Scan` this replaces, which shares the MMM path, and is
        // checked e2e.
        got_y.close_enough(&want_y.into_tensor(), Approximation::Approximate).unwrap_or_else(|e| {
            panic!(
                "Y mismatch input={input} b={batch} t={t_len} backward={backward} bias={bias}: {e}"
            )
        });
        got_h
            .into_tensor()
            .close_enough(&want_h.into_tensor(), Approximation::Approximate)
            .unwrap_or_else(|e| {
                panic!("Y_h mismatch input={input} b={batch} t={t_len} backward={backward} bias={bias}: {e}")
            });
    }

    #[test]
    fn matches_the_step_by_step_recurrence() {
        for &input in &[1usize, 12] {
            for &batch in &[1usize, 2, 3] {
                for &t in &[1usize, 2, 5, 33] {
                    for &backward in &[false, true] {
                        for &bias in &[false, true] {
                            run_case(input, batch, t, backward, bias);
                        }
                    }
                }
            }
        }
    }

    /// The hidden state persists across calls, as the `Scan` it replaces does.
    #[test]
    fn carries_state_across_calls() {
        let op = GruSeq {
            hidden: 4,
            has_bias: false,
            chunk: 1,
            reset_every_turn: false,
            emit_y: true,
            projected: false,
            packed_r: None,
        };
        let x = Array3::<f32>::from_elem((1, 3, 2), 0.5);
        let w = Array2::<f32>::from_elem((12, 2), 0.1);
        let r = Array2::<f32>::from_elem((12, 4), 0.1);
        let h0 = Array2::<f32>::zeros((1, 4));
        let mk = || -> TVec<TValue> {
            tvec!(
                x.clone().into_tensor().into(),
                w.clone().into_tensor().into(),
                r.clone().into_tensor().into(),
                h0.clone().into_tensor().into()
            )
        };
        let mut carry = None;
        let mut packed = None;
        let first = op.eval_with(&mut carry, &mut packed, mk()).unwrap();
        assert!(carry.is_some(), "state must be retained");
        let second = op.eval_with(&mut carry, &mut packed, mk()).unwrap();
        assert_ne!(
            first[1].to_plain_array_view::<f32>().unwrap(),
            second[1].to_plain_array_view::<f32>().unwrap(),
            "second call must continue from the carried state, not restart from initial_h"
        );
    }

    /// With reset_every_turn the initializer wins every call, so identical inputs
    /// give identical outputs -- the ONNX contract, and what a caller managing its
    /// own state across calls needs.
    #[test]
    fn reset_every_turn_restarts_from_initial_h() {
        let op = GruSeq {
            hidden: 4,
            has_bias: false,
            chunk: 1,
            reset_every_turn: true,
            emit_y: true,
            projected: false,
            packed_r: None,
        };
        let x = Array3::<f32>::from_elem((1, 3, 2), 0.5);
        let w = Array2::<f32>::from_elem((12, 2), 0.1);
        let r = Array2::<f32>::from_elem((12, 4), 0.1);
        let h0 = Array2::<f32>::zeros((1, 4));
        let mk = || -> TVec<TValue> {
            tvec!(
                x.clone().into_tensor().into(),
                w.clone().into_tensor().into(),
                r.clone().into_tensor().into(),
                h0.clone().into_tensor().into()
            )
        };
        let mut carry = None;
        let mut packed = None;
        let first = op.eval_with(&mut carry, &mut packed, mk()).unwrap();
        assert!(carry.is_none(), "state must not be retained");
        let second = op.eval_with(&mut carry, &mut packed, mk()).unwrap();
        for slot in 0..2 {
            assert_eq!(
                first[slot].to_plain_array_view::<f32>().unwrap(),
                second[slot].to_plain_array_view::<f32>().unwrap(),
                "output {slot} must not drift between identical calls"
            );
        }
    }

    /// One `GruSeq` over a batch of two sequences, or a symbolic one, optimized, with an
    /// input of two sequences and what the unoptimized op computes for it.
    fn optimized_gru(symbolic_batch: bool) -> (TypedModel, TValue, TVec<TValue>) {
        let (input, hidden, t_len) = (12usize, 16usize, 7usize);
        let f = |n: usize, k: f32| Array1::from_iter((0..n).map(|i| ((i as f32) * k).sin() * 0.3));
        let x = f(2 * t_len * input, 0.7).into_shape_with_order((2, t_len, input)).unwrap();
        let w = f(3 * hidden * input, 0.31).into_shape_with_order((3 * hidden, input)).unwrap();
        let r = f(3 * hidden * hidden, 0.17).into_shape_with_order((3 * hidden, hidden)).unwrap();
        let h0 = Array3::<f32>::zeros((2, 1, hidden));
        let op = GruSeq {
            hidden,
            has_bias: false,
            chunk: 1,
            reset_every_turn: true,
            emit_y: true,
            projected: false,
            packed_r: None,
        };
        let x: TValue = x.into_tensor().into();
        let want = op
            .eval_with(
                &mut None,
                &mut None,
                tvec!(
                    x.clone(),
                    w.clone().into_tensor().into(),
                    r.clone().into_tensor().into(),
                    h0.clone().into_tensor().into()
                ),
            )
            .unwrap();

        let mut model = TypedModel::default();
        let batch = if symbolic_batch { model.symbols.sym("B").to_dim() } else { 2.to_dim() };
        let source =
            model.add_source("x", f32::fact(&[batch, t_len.to_dim(), input.to_dim()])).unwrap();
        let w_c = model.add_const("w", w.into_tensor()).unwrap();
        let r_c = model.add_const("r", r.into_tensor()).unwrap();
        let h0_c = model.add_const("h0", h0.into_tensor()).unwrap();
        let outputs = model.wire_node("gru", op, &[source, w_c, r_c, h0_c]).unwrap();
        model.select_output_outlets(&outputs).unwrap();
        (model.into_optimized().unwrap(), x, want)
    }

    fn packed_in_op(model: &TypedModel) -> bool {
        model.nodes.iter().find_map(|n| n.op_as::<GruSeq>()).unwrap().packed_r.is_some()
    }

    /// Codegen packs a constant `R` into the op, and the result matches the op packing
    /// it on its first call, bit for bit: both pick the same kernel for the same shape.
    #[test]
    fn codegen_packs_r_into_the_op() {
        let (model, x, want) = optimized_gru(false);
        assert!(packed_in_op(&model), "codegen left R unpacked");
        let got = model.into_runnable().unwrap().run(tvec!(x)).unwrap();
        assert_eq!(got, want);
    }

    /// With a symbolic batch codegen cannot pick the kernel, so it leaves `R` to the
    /// state, which packs it on its first call and reuses it on the next.
    #[test]
    fn symbolic_batch_packs_on_first_call() {
        let (model, x, want) = optimized_gru(true);
        assert!(!packed_in_op(&model), "codegen packed R for a symbolic batch");
        let plan = model.into_runnable().unwrap();
        let mut state = plan.spawn().unwrap();
        for _ in 0..2 {
            assert_eq!(state.run(tvec!(x.clone())).unwrap(), want);
        }
    }

    /// States spawned from one plan share the packed `R`; running them on several
    /// threads at once gives the single-state result every time.
    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn packed_r_is_shared_by_concurrent_states() {
        let (model, x, want) = optimized_gru(false);
        assert!(packed_in_op(&model));
        let plan = model.into_runnable().unwrap();
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..10 {
                        assert_eq!(plan.run(tvec!(x.clone())).unwrap(), want);
                    }
                });
            }
        });
    }

    /// Above a hidden size of 64 declutter moves the input-side product into the
    /// graph and codegen packs `R` into the projected op (the state packs it when the
    /// batch is symbolic); the result still follows the step-by-step recurrence,
    /// forwards and backwards, with and without bias.
    #[test]
    fn large_hidden_is_projected_and_packed() {
        let (batch, input, hidden, t_len) = (2usize, 12usize, 80usize, 6usize);
        let f = |n: usize, k: f32| Array1::from_iter((0..n).map(|i| ((i as f32) * k).sin() * 0.3));
        for case in 0..8 {
            let (backward, bias, symbolic) = (case & 1 != 0, case & 2 != 0, case & 4 != 0);
            let x =
                f(batch * t_len * input, 0.7).into_shape_with_order((batch, t_len, input)).unwrap();
            let w = f(3 * hidden * input, 0.31).into_shape_with_order((3 * hidden, input)).unwrap();
            let r =
                f(3 * hidden * hidden, 0.17).into_shape_with_order((3 * hidden, hidden)).unwrap();
            let b = bias.then(|| f(6 * hidden, 0.11));
            let h0 = Array2::<f32>::zeros((batch, hidden));
            let (want_y, want_h) = reference(&x, &w, &r, b.as_ref(), &h0, hidden, backward);

            let mut model = TypedModel::default();
            let batch_dim = if symbolic { model.symbols.sym("B").to_dim() } else { batch.to_dim() };
            let source = model
                .add_source("x", f32::fact(&[batch_dim, t_len.to_dim(), input.to_dim()]))
                .unwrap();
            let mut inputs = tvec!(
                source,
                model.add_const("w", w.into_tensor()).unwrap(),
                model.add_const("r", r.into_tensor()).unwrap()
            );
            if let Some(b) = b {
                inputs.push(model.add_const("b", b.into_tensor()).unwrap());
            }
            let h0_3 = h0.clone().insert_axis(Axis(1));
            inputs.push(model.add_const("h0", h0_3.into_tensor()).unwrap());
            let op = GruSeq {
                hidden,
                has_bias: bias,
                chunk: if backward { -1 } else { 1 },
                reset_every_turn: true,
                emit_y: true,
                projected: false,
                packed_r: None,
            };
            let outputs = model.wire_node("gru", op, &inputs).unwrap();
            model.select_output_outlets(&outputs).unwrap();
            let model = model.into_optimized().unwrap();
            let fused = model.nodes.iter().find_map(|n| n.op_as::<GruSeq>()).unwrap();
            assert!(fused.projected, "declutter left the input-side product in the op");
            assert_eq!(fused.packed_r.is_some(), !symbolic, "R packed by codegen iff batch known");

            let got = model.into_runnable().unwrap().run(tvec!(x.into_tensor().into())).unwrap();
            got[0]
                .clone()
                .into_tensor()
                .close_enough(&want_y.into_tensor(), Approximation::Approximate)
                .unwrap();
            let got_h = got[1]
                .to_plain_array_view::<f32>()
                .unwrap()
                .into_dimensionality::<Ix3>()
                .unwrap()
                .index_axis_move(Axis(1), 0)
                .to_owned();
            got_h
                .into_tensor()
                .close_enough(&want_h.into_tensor(), Approximation::Approximate)
                .unwrap();
        }
    }

    #[test]
    fn export_import_state_matches_continuing_session() {
        let (model, x, _) = optimized_gru(false);
        let plan = model.into_runnable().unwrap();
        let mut a = plan.spawn().unwrap();
        let _ = a.run(tvec!(x.clone())).unwrap();
        let blob = a.export_state().unwrap();
        let after_a = a.run(tvec!(x.clone())).unwrap();

        let mut b = plan.spawn().unwrap();
        b.import_state(&blob).unwrap();
        let after_b = b.run(tvec!(x.clone())).unwrap();
        assert_eq!(after_a, after_b);

        b.reset_state().unwrap();
        let mut fresh = plan.spawn().unwrap();
        assert_eq!(b.run(tvec!(x.clone())).unwrap(), fresh.run(tvec!(x.clone())).unwrap());
    }

    #[test]
    fn import_rejects_a_blob_from_another_plan() {
        let (m1, x, _) = optimized_gru(false);
        let (m2, _, _) = optimized_gru(false);
        let p1 = m1.into_runnable().unwrap();
        let p2 = m2.into_runnable().unwrap();
        let mut a = p1.spawn().unwrap();
        let _ = a.run(tvec!(x.clone())).unwrap();
        let blob = a.export_state().unwrap();
        let mut b = p2.spawn().unwrap();
        assert!(b.import_state(&blob).is_err());
    }
}
