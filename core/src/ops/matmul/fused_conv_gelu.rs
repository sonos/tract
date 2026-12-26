//! Fused chain of two f16 1x1 convolutions (matmuls) with an optional activation between them.
//!
//! A pair `MatMulPack -> OptMatMul -> [GeluApproximate|HardSwish] -> OptMatMulPack -> OptMatMul`
//! (or the same without an activation) computes an intermediate activation that is only read
//! again by the next matmul's activation pack. Executed as separate nodes, the intermediate is
//! materialised as a full NCHW tensor, passed through the activation, then packed back into the
//! kernel's panel layout: several full-tensor read/write passes over a tensor that can be many
//! megabytes.
//!
//! This op tiles the spatial (`m`) axis and keeps the intermediate in NCHW panel
//! chunks that fit in L1/L2: the first matmul writes a small chunk, the activation runs
//! on it in place, the chunk is packed to the kernel's panels, and the second matmul consumes
//! those panels directly. The intermediate never touches DRAM as a whole tensor.
//!
//! The computation order of every element is unchanged, so results are byte-identical
//! to the unfused chain: the matmul kernels, activation, and biases are the exact ones
//! selected for the two `OptMatMul` nodes, and chunking only changes where the
//! intermediate bytes live.

use std::sync::Arc;

use crate::internal::*;
use crate::ops::element_wise::ElementWiseOp;
use crate::ops::matmul::optimized::{MatMulOperand, OptMatMul, ProtoFusedSpec};
use crate::ops::matmul::pack::OptMatMulPack;
use crate::ops::nn::GeluApproximate;
use tract_data::half::f16;
use tract_linalg::BinOp;
use tract_linalg::mmm::{
    AsInputValue, EagerPackedInput, FusedSpec, MMMInputValue, MatMatMul, OutputStoreSpec,
};
use tract_linalg::pack::PackedFormat;

crate::declare_knob!(
    prepare TRACT_DISABLE_FUSED_MATMUL_GELU,
    bool,
    false,
    "Do not fuse a pair of f16 1x1 matmuls around a GeluApproximate into one spatially tiled op."
);

crate::declare_knob!(
    prepare TRACT_FUSED_MATMUL_GELU_CHUNK,
    usize,
    128,
    "Spatial tile width (rounded down to a panel multiple) used by the fused f16 matmul-GELU-matmul op."
);

/// Activation applied to the intermediate tensor between the two matmuls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FusedActivation {
    /// The shared f16 GELU kernel runs over the intermediate chunk.
    Gelu,
    /// The shared f16 HardSwish kernel runs over the intermediate chunk.
    HardSwish,
    /// No additional activation: any ReLU/activation epilogue was already
    /// applied by the first matmul kernel.
    None,
}

/// An element-wise epilogue carried over from the original `OptMatMul`'s
/// micro-ops. `usize` is the index of the operand in the fused op inputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FusedEpi {
    /// Per-column (channel) binary op, normally the conv bias add.
    PerCol(usize, BinOp),
    /// Scalar binary op, normally a fused ReLU (`Max` with 0).
    Scalar(usize, BinOp),
}

#[derive(Clone, Debug)]
pub struct OptFusedMatMulGeluMatMul {
    pub c_fact: TypedFact,
    pub a_mmm: Box<dyn MatMatMul>,
    pub b_mmm: Box<dyn MatMatMul>,
    pub a_packing: usize,
    pub b_packing: usize,
    pub weight_a: Box<dyn MMMInputValue>,
    pub weight_b: Box<dyn MMMInputValue>,
    pub a_epilogue: Vec<FusedEpi>,
    pub b_epilogue: Vec<FusedEpi>,
    pub activation: FusedActivation,
    pub k_a: usize,
    pub n_a: usize,
    pub k_b: usize,
    pub n_b: usize,
    pub mn: usize,
    pub chunk: usize,
    pub a_format: PackedFormat,
    pub mid_format: PackedFormat,
    pub nhwc_input: bool,
    pub nhwc_output: bool,
}

impl PartialEq for OptFusedMatMulGeluMatMul {
    fn eq(&self, other: &Self) -> bool {
        self.c_fact == other.c_fact
            && self.a_mmm.name() == other.a_mmm.name()
            && self.b_mmm.name() == other.b_mmm.name()
            && self.a_packing == other.a_packing
            && self.b_packing == other.b_packing
            && self.weight_a.k() == other.weight_a.k()
            && self.weight_a.mn() == other.weight_a.mn()
            && self.weight_b.k() == other.weight_b.k()
            && self.weight_b.mn() == other.weight_b.mn()
            && self.a_epilogue == other.a_epilogue
            && self.b_epilogue == other.b_epilogue
            && self.activation == other.activation
            && self.k_a == other.k_a
            && self.n_a == other.n_a
            && self.k_b == other.k_b
            && self.n_b == other.n_b
            && self.mn == other.mn
            && self.chunk == other.chunk
            && self.a_format == other.a_format
            && self.mid_format == other.mid_format
            && self.nhwc_input == other.nhwc_input
            && self.nhwc_output == other.nhwc_output
    }
}
impl Eq for OptFusedMatMulGeluMatMul {}

impl Op for OptFusedMatMulGeluMatMul {
    fn name(&self) -> StaticName {
        "OptFusedMatMulGeluMatMul".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!(
            "fused 1x1 conv chain: k_a={} n_a={} {} k_b={} n_b={} mn={} chunk={} in={} out={}",
            self.k_a,
            self.n_a,
            match self.activation {
                FusedActivation::Gelu => "gelu",
                FusedActivation::HardSwish => "hardswish",
                FusedActivation::None => "noact",
            },
            self.k_b,
            self.n_b,
            self.mn,
            self.chunk,
            if self.nhwc_input { "nhwc" } else { "nchw" },
            if self.nhwc_output { "nhwc" } else { "nchw" }
        )])
    }

    op_as_typed_op!();
}

impl EvalOp for OptFusedMatMulGeluMatMul {
    not_out_of_plan!();

    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        ensure!(self.k_b == self.n_a);
        ensure!(inputs.len() >= 1);
        let activation = &inputs[0];
        let shape = self.c_fact.shape.eval_to_usize(ctx.symbols)?;
        let want_out = if self.nhwc_output { [self.mn, self.n_b] } else { [self.n_b, self.mn] };
        let out_rank = shape.len();
        ensure!(
            out_rank >= 2
                && shape[..out_rank - 2].iter().all(|&d| d == 1)
                && shape[out_rank - 2] == want_out[0]
                && shape[out_rank - 1] == want_out[1],
            "unexpected fused output shape {shape:?}"
        );
        let in_shape = activation.shape();
        let in_rank = in_shape.len();
        let want_tail = if self.nhwc_input { [self.mn, self.k_a] } else { [self.k_a, self.mn] };
        ensure!(
            activation.datum_type() == f16::datum_type()
                && in_rank >= 2
                && in_shape[..in_rank - 2].iter().all(|&d| d == 1)
                && in_shape[in_rank - 2] == want_tail[0]
                && in_shape[in_rank - 1] == want_tail[1]
                && activation.strides() == &*Tensor::natural_strides(in_shape),
            "unexpected fused activation {:?} {:?}",
            activation.datum_type(),
            activation.shape()
        );
        ensure!(activation.is_plain_ram(), "fused activation must be plain RAM");
        for (epi, n) in [(&self.a_epilogue, self.n_a), (&self.b_epilogue, self.n_b)] {
            for e in epi {
                match e {
                    FusedEpi::PerCol(idx, _) => {
                        let t = inputs.get(*idx).context("bias input missing")?;
                        ensure!(
                            t.datum_type() == f16::datum_type()
                                && t.is_plain_ram()
                                && t.shape().iter().product::<usize>() == n
                                && t.strides().iter().eq(Tensor::natural_strides(t.shape()).iter()),
                            "unexpected fused bias input {idx}: {:?} {:?}",
                            t.datum_type(),
                            t.shape()
                        );
                    }
                    FusedEpi::Scalar(idx, _) => {
                        let t = inputs.get(*idx).context("scalar input missing")?;
                        ensure!(
                            t.is_plain_ram() && t.len() == 1,
                            "unexpected fused scalar input {idx}: {:?} {:?}",
                            t.datum_type(),
                            t.shape()
                        );
                    }
                }
            }
        }
        let mn = self.mn;
        let chunk = self.chunk.min(mn).max(1);
        ensure!(self.chunk >= 1);
        let valid_chunk = |start: usize| chunk.min(mn - start);
        let mut mid = Tensor::zero_dt(f16::datum_type(), &[self.n_a, chunk])?;
        let mut packed_in = self.a_format.new_packed_buffer(self.k_a, chunk)?;
        let mut packed_mid = self.mid_format.new_packed_buffer(self.k_b, chunk)?;
        let mut scratch_a = unsafe { self.a_mmm.allocate_scratch_space() };
        let mut scratch_b = unsafe { self.b_mmm.allocate_scratch_space() };
        let hardswish = if self.activation == FusedActivation::HardSwish {
            Some(tract_linalg::routines::Func::Hardswish.ew_f16()?)
        } else {
            None
        };
        let mut coords = tvec![0usize; out_rank];
        let mut output = unsafe { Tensor::uninitialized_dt(f16::datum_type(), &shape)? };

        let elem_size = f16::datum_type().size_of();
        let src_input = unsafe { activation.as_ptr_unchecked::<f16>() };
        let mut start = 0;
        while start < mn {
            let valid = valid_chunk(start);
            // Pack this spatial slice of the input activation into the first kernel's
            // A panels.
            if self.nhwc_input {
                pack_into_k_contig(
                    &mut packed_in,
                    &self.a_format,
                    src_input,
                    self.k_a as isize,
                    self.k_a,
                    self.mn,
                    start,
                    valid,
                );
            } else {
                pack_into(
                    &mut packed_in,
                    &self.a_format,
                    unsafe { src_input.add(start) },
                    self.mn as isize,
                    self.k_a,
                    valid,
                );
            }
            {
                let mut mid_view = mid.view_mut();
                let store = OutputStoreSpec::Strides {
                    row_byte_stride: elem_size as isize,
                    col_byte_stride: (chunk * elem_size) as isize,
                    mr: self.a_mmm.mr(),
                    nr: self.a_mmm.nr(),
                };
                let mut specs = Vec::with_capacity(3);
                specs.push(FusedSpec::AddMatMul {
                    a: AsInputValue::Borrowed(&packed_in),
                    b: AsInputValue::Borrowed(&*self.weight_a),
                    packing: self.a_packing,
                });
                push_epilogue(&mut specs, &self.a_epilogue, &inputs);
                specs.push(FusedSpec::Store(unsafe { store.wrap(&mut mid_view) }));
                unsafe {
                    self.a_mmm.run_with_scratch_space(valid, self.n_a, &mut *scratch_a, &specs)?;
                }
            }
            if self.activation != FusedActivation::None {
                let mid_slice = unsafe { mid.as_slice_mut_unchecked::<f16>() };
                match self.activation {
                    FusedActivation::Gelu => {
                        tract_linalg::routines::gelu_approx_f16(mid_slice)?;
                    }
                    FusedActivation::HardSwish => {
                        hardswish.as_ref().expect("hardswish kernel resolved").run(mid_slice)?;
                    }
                    FusedActivation::None => unreachable!(),
                }
            }
            pack_into(
                &mut packed_mid,
                &self.mid_format,
                unsafe { mid.as_ptr_unchecked::<f16>() },
                chunk as isize,
                self.k_b,
                valid,
            );
            {
                if self.nhwc_output {
                    coords[out_rank - 2] = start;
                } else {
                    coords[out_rank - 1] = start;
                }
                let (mut out_view, row_byte_stride, col_byte_stride) = if self.nhwc_output {
                    let view = unsafe { output.view_offsetting_mut_unchecked(&coords) };
                    (view, (self.n_b * elem_size) as isize, elem_size as isize)
                } else {
                    let view = unsafe { output.view_offsetting_mut_unchecked(&coords) };
                    (view, elem_size as isize, (mn * elem_size) as isize)
                };
                let store = OutputStoreSpec::Strides {
                    row_byte_stride,
                    col_byte_stride,
                    mr: self.b_mmm.mr(),
                    nr: self.b_mmm.nr(),
                };
                let mut specs = Vec::with_capacity(3);
                specs.push(FusedSpec::AddMatMul {
                    a: AsInputValue::Borrowed(&packed_mid),
                    b: AsInputValue::Borrowed(&*self.weight_b),
                    packing: self.b_packing,
                });
                push_epilogue(&mut specs, &self.b_epilogue, &inputs);
                specs.push(FusedSpec::Store(unsafe { store.wrap(&mut out_view) }));
                unsafe {
                    self.b_mmm.run_with_scratch_space(valid, self.n_b, &mut *scratch_b, &specs)?;
                }
            }
            start += valid;
        }
        Ok(tvec!(output.into_tvalue()))
    }
}

fn push_epilogue<'t>(specs: &mut Vec<FusedSpec<'t>>, epi: &[FusedEpi], inputs: &'t [TValue]) {
    for e in epi {
        match e {
            FusedEpi::PerCol(idx, op) => specs.push(FusedSpec::BinPerCol(inputs[*idx].view(), *op)),
            FusedEpi::Scalar(idx, op) => specs.push(FusedSpec::BinScalar(&inputs[*idx], *op)),
        }
    }
}

/// Pack `k` rows of `valid` spatial columns from a row-major source (row stride
/// `k_stride`, `valid` columns from `src`) into `dst`'s `PackedFormat` panels.
fn pack_into(
    dst: &mut EagerPackedInput,
    format: &PackedFormat,
    src: *const f16,
    k_stride: isize,
    k: usize,
    valid: usize,
) {
    let blob = Arc::get_mut(&mut dst.packed).expect("packed scratch buffer must be unique");
    let bytes = blob.as_bytes_mut();
    if !valid.is_multiple_of(format.r) {
        let last_panel = valid / format.r;
        let start = last_panel * dst.panel_bytes;
        let end = (start + dst.panel_bytes).min(bytes.len());
        if start < end {
            bytes[start..end].fill(0);
        }
    }
    unsafe {
        format.pack_t::<f16>(
            bytes.as_mut_ptr() as *mut f16,
            src,
            valid,
            k_stride,
            1,
            0..k,
            0..valid,
        );
    }
}

/// Pack `k` channels of spatial columns `start..start+valid` from a k-contiguous
/// activation (`[mn, k]` row-major, e.g. NHWC) into `dst`'s `PackedFormat` panels.
#[allow(clippy::too_many_arguments)]
fn pack_into_k_contig(
    dst: &mut EagerPackedInput,
    format: &PackedFormat,
    src: *const f16,
    mn_stride: isize,
    k: usize,
    full_mn: usize,
    start: usize,
    valid: usize,
) {
    let blob = Arc::get_mut(&mut dst.packed).expect("packed scratch buffer must be unique");
    let bytes = blob.as_bytes_mut();
    if !valid.is_multiple_of(format.r) {
        let last_panel = valid / format.r;
        let begin = last_panel * dst.panel_bytes;
        let end = (begin + dst.panel_bytes).min(bytes.len());
        if begin < end {
            bytes[begin..end].fill(0);
        }
    }
    unsafe {
        format.pack_t::<f16>(
            bytes.as_mut_ptr() as *mut f16,
            src,
            full_mn,
            1,
            mn_stride,
            0..k,
            start..start + valid,
        );
    }
}

impl TypedOp for OptFusedMatMulGeluMatMul {
    fn output_facts(&self, _inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        Ok(tvec!(self.c_fact.clone()))
    }

    as_op!();
}

struct ConvParts {
    mmm: Box<dyn MatMatMul>,
    packing: usize,
    weight: Box<dyn MMMInputValue>,
    k: usize,
    n: usize,
    epilogue: Vec<(ConvEpi, BinOp)>,
    format: PackedFormat,
}

enum ConvEpi {
    Bias(usize),
    Scalar(usize),
}

fn parse_conv(op: &OptMatMul) -> TractResult<Option<ConvParts>> {
    if op.mmm.len() != 1 || op.c_m_axis.is_none() || op.c_n_axis.is_none() {
        return Ok(None);
    }
    if op.micro_ops.len() < 2 {
        return Ok(None);
    }
    let ProtoFusedSpec::AddMatMul { geo, a, b, packings } = &op.micro_ops[0] else {
        return Ok(None);
    };
    if !geo.c_to_a_axis_mapping.0.is_empty() || !geo.c_to_b_axis_mapping.0.is_empty() {
        return Ok(None);
    }
    if !matches!(a, MatMulOperand::Input(0)) {
        return Ok(None);
    }
    let MatMulOperand::Const(weight) = b else { return Ok(None) };
    if packings.len() != 1 || packings[0].1.is_some() {
        return Ok(None);
    }
    let packing = packings[0].0;
    let c_n_axis = op.c_n_axis.unwrap();
    let mut epilogue = vec![];
    for spec in &op.micro_ops[1..op.micro_ops.len() - 1] {
        match spec {
            ProtoFusedSpec::BinPerCol(v, binop, map) => {
                if *binop != BinOp::Add || map.0.as_slice() != [(c_n_axis, c_n_axis)] {
                    return Ok(None);
                }
                if epilogue.iter().any(|(e, _)| matches!(e, ConvEpi::Bias(_))) {
                    return Ok(None);
                }
                epilogue.push((ConvEpi::Bias(*v), *binop));
            }
            ProtoFusedSpec::BinScalar(v, binop) => {
                if epilogue.iter().any(|(e, _)| matches!(e, ConvEpi::Scalar(_))) {
                    return Ok(None);
                }
                epilogue.push((ConvEpi::Scalar(*v), *binop));
            }
            _ => return Ok(None),
        }
    }
    let ProtoFusedSpec::Store(stores) = &op.micro_ops[op.micro_ops.len() - 1] else {
        return Ok(None);
    };
    if stores.len() != 1 || !matches!(stores[0], OutputStoreSpec::View { .. }) {
        return Ok(None);
    }
    let mmm = op.mmm[0].clone();
    if mmm.internal_type() != f16::datum_type() {
        return Ok(None);
    }
    let Some((a_packing, b_packing)) = mmm.packings().get(packing) else { return Ok(None) };
    let Some(format) = a_packing.downcast_ref::<PackedFormat>().cloned() else { return Ok(None) };
    if format.dt != f16::datum_type() || format.r != mmm.mr() {
        return Ok(None);
    }
    let Some(wfmt) = b_packing.downcast_ref::<PackedFormat>() else { return Ok(None) };
    if wfmt.dt != f16::datum_type() || wfmt.r != mmm.nr() {
        return Ok(None);
    }
    if weight.k() == 0 || weight.mn() == 0 {
        return Ok(None);
    }
    Ok(Some(ConvParts {
        mmm,
        packing,
        weight: dyn_clone::clone_box(&**weight),
        k: weight.k(),
        n: weight.mn(),
        epilogue,
        format,
    }))
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn lcm(a: usize, b: usize) -> usize {
    a / gcd(a, b) * b
}

fn bias_input_ok(model: &TypedModel, node: &TypedNode, idx: usize, n: usize) -> TractResult<bool> {
    let Some(outlet) = node.inputs.get(idx) else { return Ok(false) };
    let fact = model.outlet_fact(*outlet)?;
    Ok(fact.konst.is_some()
        && fact.exotic_fact.is_none()
        && fact.datum_type == f16::datum_type()
        && fact.shape.iter().try_fold(1usize, |acc, d| d.to_usize().ok().map(|x| acc * x))
            == Some(n))
}

fn scalar_input_ok(model: &TypedModel, node: &TypedNode, idx: usize) -> TractResult<bool> {
    let Some(outlet) = node.inputs.get(idx) else { return Ok(false) };
    let fact = model.outlet_fact(*outlet)?;
    Ok(fact.exotic_fact.is_none()
        && fact.datum_type == f16::datum_type()
        && fact.shape.iter().try_fold(1usize, |acc, d| d.to_usize().ok().map(|x| acc * x))
            == Some(1))
}

/// Match `OptMatMul(pack_a) -> [GeluApproximate|HardSwish] -> OptMatMulPack -> OptMatMul`
/// starting at `node` (the first OptMatMul) and replace the whole chain by a single
/// fused op. The activation is optional (channels-first activation epilogues stay in
/// the first matmul), and the per-channel bias and scalar epilogues of both matmuls are
/// carried over to the fused op.
pub fn fuse_conv_gelu_conv(
    model: &TypedModel,
    node: &TypedNode,
    op: &OptMatMul,
) -> TractResult<Option<TypedModelPatch>> {
    if TRACT_DISABLE_FUSED_MATMUL_GELU.get() {
        return Ok(None);
    }
    let Some(part_a) = parse_conv(op)? else { return Ok(None) };
    if node.outputs.len() != 1 || node.outputs[0].successors.len() != 1 {
        return Ok(None);
    }
    if node.inputs.is_empty() {
        return Ok(None);
    }
    // The first conv's input is its activation pack node; the pack's input is the raw
    // activation tensor whose spatial slices we will pack ourselves.
    let pack_a_id = node.inputs[0].node;
    if node.inputs[0] != OutletId::new(pack_a_id, 0) {
        return Ok(None);
    }
    let pack_a = model.node(pack_a_id);
    let Some(pack_a_op) = pack_a.op_as::<OptMatMulPack>() else { return Ok(None) };
    if pack_a.inputs.len() != 1
        || pack_a.outputs.len() != 1
        || pack_a.outputs[0].successors.len() != 1
        || model.output_outlets()?.contains(&OutletId::new(pack_a_id, 0))
    {
        return Ok(None);
    }
    let act_outlet = pack_a.inputs[0];
    let act_fact = model.outlet_fact(act_outlet)?;
    if act_fact.datum_type != f16::datum_type()
        || act_fact.konst.is_some()
        || act_fact.exotic_fact.is_some()
        || act_fact.shape.len() < 2
        || act_fact.shape[..act_fact.shape.len() - 2].iter().any(|d| d.to_usize().ok() != Some(1))
    {
        return Ok(None);
    }
    let act_rank = act_fact.shape.len();
    let nhwc_input = match (pack_a_op.k_axis, pack_a_op.mn_axis) {
        (k, m) if k == act_rank - 2 && m == act_rank - 1 => false,
        (k, m) if k == act_rank - 1 && m == act_rank - 2 => true,
        _ => return Ok(None),
    };

    let first_succ_id = node.outputs[0].successors[0].node;
    let first_succ = model.node(first_succ_id);
    let (activation, pack_b_id) = if first_succ.op_as::<OptMatMulPack>().is_some() {
        if first_succ.inputs.len() != 1
            || first_succ.inputs[0] != OutletId::new(node.id, 0)
            || first_succ.outputs.len() != 1
            || first_succ.outputs[0].successors.len() != 1
            || model.output_outlets()?.contains(&OutletId::new(first_succ_id, 0))
        {
            return Ok(None);
        }
        (FusedActivation::None, first_succ_id)
    } else {
        let gelu = first_succ;
        if gelu.inputs.len() != 1
            || gelu.inputs[0] != OutletId::new(node.id, 0)
            || gelu.outputs.len() != 1
            || gelu.outputs[0].successors.len() != 1
            || model.output_outlets()?.contains(&OutletId::new(first_succ_id, 0))
        {
            return Ok(None);
        }
        let Some(ew) = gelu.op_as::<ElementWiseOp>() else { return Ok(None) };
        let activation = if let Some(gelu_op) = ew.0.as_ref().downcast_ref::<GeluApproximate>() {
            if gelu_op.fast_impl {
                return Ok(None);
            }
            FusedActivation::Gelu
        } else if ew.0.as_ref().downcast_ref::<crate::ops::nn::HardSwish>().is_some() {
            FusedActivation::HardSwish
        } else {
            return Ok(None);
        };
        let pack_b_id = gelu.outputs[0].successors[0].node;
        let pack_b = model.node(pack_b_id);
        if pack_b.op_as::<OptMatMulPack>().is_none()
            || pack_b.inputs.len() != 1
            || pack_b.inputs[0] != OutletId::new(first_succ_id, 0)
            || pack_b.outputs.len() != 1
            || pack_b.outputs[0].successors.len() != 1
            || model.output_outlets()?.contains(&OutletId::new(pack_b_id, 0))
        {
            return Ok(None);
        }
        (activation, pack_b_id)
    };
    let pack_b = model.node(pack_b_id);
    let conv_b_id = pack_b.outputs[0].successors[0].node;
    let conv_b_node = model.node(conv_b_id);
    if conv_b_node.inputs.is_empty() || conv_b_node.inputs[0] != OutletId::new(pack_b_id, 0) {
        return Ok(None);
    }
    let Some(conv_b_op) = conv_b_node.op_as::<OptMatMul>() else { return Ok(None) };
    let Some(part_b) = parse_conv(conv_b_op)? else { return Ok(None) };

    let (Some(dim0), Some(dim1)) = (
        act_fact.shape[act_rank - 2].to_usize().ok(),
        act_fact.shape[act_rank - 1].to_usize().ok(),
    ) else {
        return Ok(None);
    };
    let (k_a, mn) = if nhwc_input { (dim1, dim0) } else { (dim0, dim1) };
    if k_a != part_a.k || part_b.k != part_a.n || part_a.n == 0 || part_b.n == 0 {
        return Ok(None);
    }
    let out_fact = &conv_b_op.c_fact;
    let out_rank = out_fact.shape.len();
    if out_fact.datum_type != f16::datum_type()
        || out_rank < 2
        || out_fact.shape[..out_rank - 2].iter().any(|d| d.to_usize().ok() != Some(1))
    {
        return Ok(None);
    }
    let nhwc_output = match (conv_b_op.c_m_axis, conv_b_op.c_n_axis) {
        (Some(m), Some(n)) if m == out_rank - 1 && n == out_rank - 2 => false,
        (Some(m), Some(n)) if m == out_rank - 2 && n == out_rank - 1 => true,
        _ => return Ok(None),
    };
    let want_out = if nhwc_output { [mn, part_b.n] } else { [part_b.n, mn] };
    if out_fact.shape[out_rank - 2].to_usize().ok() != Some(want_out[0])
        || out_fact.shape[out_rank - 1].to_usize().ok() != Some(want_out[1])
    {
        return Ok(None);
    }
    // The first conv's output (and the GELU tensor) must be channels-first: our chunk
    // buffer and the second conv's activation packing assume `[channels, spatial]`.
    let a_out_fact = &op.c_fact;
    let a_out_rank = a_out_fact.shape.len();
    if a_out_rank < 2
        || a_out_fact.shape[..a_out_rank - 2].iter().any(|d| d.to_usize().ok() != Some(1))
        || op.c_m_axis != Some(a_out_rank - 1)
        || op.c_n_axis != Some(a_out_rank - 2)
        || a_out_fact.shape[a_out_rank - 2].to_usize().ok() != Some(part_a.n)
        || a_out_fact.shape[a_out_rank - 1].to_usize().ok() != Some(mn)
    {
        return Ok(None);
    }
    for (part, src) in [(&part_a, node), (&part_b, conv_b_node)] {
        for (e, _) in &part.epilogue {
            match e {
                ConvEpi::Bias(idx) => {
                    if !bias_input_ok(model, src, *idx, part.n)? {
                        return Ok(None);
                    }
                }
                ConvEpi::Scalar(idx) => {
                    if !scalar_input_ok(model, src, *idx)? {
                        return Ok(None);
                    }
                }
            }
        }
    }

    let shunt_id = conv_b_id;

    // Spatial chunk: multiple of both kernels' A panel width and 8 so the GELU
    // kernel sees a whole number of vectors.
    let step = lcm(lcm(part_a.format.r, part_b.format.r), 8);
    let knob = TRACT_FUSED_MATMUL_GELU_CHUNK.get();
    let base = if knob == 0 { 256 } else { knob };
    let mut chunk = (base / step).max(1) * step;
    if chunk > mn {
        chunk = mn;
    }
    if !(part_a.n * chunk).is_multiple_of(8) {
        return Ok(None);
    }
    if activation == FusedActivation::HardSwish && !(part_a.n * chunk).is_multiple_of(16) {
        return Ok(None);
    }

    let mut patch = TypedModelPatch::default();
    let mut taps = tvec![patch.tap_model(model, act_outlet)?];
    let map_epi = |part: &ConvParts,
                   src: &TypedNode,
                   taps: &mut TVec<OutletId>,
                   patch: &mut TypedModelPatch|
     -> TractResult<Vec<FusedEpi>> {
        part.epilogue
            .iter()
            .map(|(e, op)| -> TractResult<FusedEpi> {
                Ok(match e {
                    ConvEpi::Bias(orig_idx) => {
                        let idx = taps.len();
                        taps.push(patch.tap_model(model, src.inputs[*orig_idx])?);
                        FusedEpi::PerCol(idx, *op)
                    }
                    ConvEpi::Scalar(orig_idx) => {
                        let idx = taps.len();
                        taps.push(patch.tap_model(model, src.inputs[*orig_idx])?);
                        FusedEpi::Scalar(idx, *op)
                    }
                })
            })
            .collect()
    };
    let a_epilogue = map_epi(&part_a, node, &mut taps, &mut patch)?;
    let b_epilogue = map_epi(&part_b, conv_b_node, &mut taps, &mut patch)?;
    let fused = OptFusedMatMulGeluMatMul {
        c_fact: out_fact.clone(),
        a_mmm: part_a.mmm,
        b_mmm: part_b.mmm,
        a_packing: part_a.packing,
        b_packing: part_b.packing,
        weight_a: part_a.weight,
        weight_b: part_b.weight,
        a_epilogue,
        b_epilogue,
        activation,
        k_a,
        n_a: part_a.n,
        k_b: part_b.k,
        n_b: part_b.n,
        mn,
        chunk,
        a_format: part_a.format,
        mid_format: part_b.format,
        nhwc_input,
        nhwc_output,
    };
    let out = patch.wire_node(conv_b_node.name.clone(), fused, &taps)?;
    patch.shunt_outside(model, OutletId::new(shunt_id, 0), out[0])?;
    Ok(Some(patch))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::knobs::KnobScope;
    use crate::ops::einsum::EinSum;
    use crate::ops::math::add;
    use crate::ops::math::max;
    use crate::ops::nn::gelu_approximate::gelu_approximate;

    fn f16_const(shape: &[usize], seed: usize) -> TractResult<Tensor> {
        let len: usize = shape.iter().product();
        let data: Vec<f32> =
            (0..len).map(|i| (((i * 37 + seed * 11) % 29) as f32 - 14.0) * 0.03125).collect();
        Ok(Tensor::from_shape(shape, &data)?.cast_to_dt(f16::datum_type())?.into_owned())
    }

    /// Build `x -> einsum1 (+ bias) -> gelu -> einsum2 (+ bias)` in f16, with NCHW
    /// (`[c, s]`) or NHWC (`[s, c]`) activation/output layouts.
    fn build(
        k_a: usize,
        n_a: usize,
        n_b: usize,
        mn: usize,
        nhwc_input: bool,
        nhwc_output: bool,
        bias: bool,
    ) -> TractResult<TypedModel> {
        let mut model = TypedModel::default();
        let in_shape = if nhwc_input { tvec!(mn, k_a) } else { tvec!(k_a, mn) };
        let x = model.add_source("x", f16::fact(in_shape))?;
        let w1 = model.add_const("w1", f16_const(&[k_a, n_a], 1)?)?;
        let expr1 = if nhwc_input { "sc,co->os" } else { "cs,co->os" };
        let y1 =
            model.wire_node("conv1", EinSum::new(expr1.parse()?, f16::datum_type()), &[x, w1])?;
        let mut cur = y1[0];
        if bias {
            let b1 = model.add_const("b1", f16_const(&[n_a, 1], 2)?)?;
            cur = model.wire_node("bias1", add(), &[cur, b1])?[0];
        }
        cur = model.wire_node("gelu", gelu_approximate(false), &[cur])?[0];
        let w2 = model.add_const("w2", f16_const(&[n_a, n_b], 3)?)?;
        let expr2 = if nhwc_output { "os,op->sp" } else { "os,op->ps" };
        cur =
            model.wire_node("conv2", EinSum::new(expr2.parse()?, f16::datum_type()), &[cur, w2])?
                [0];
        if bias {
            let b2_shape = if nhwc_output { [1, n_b] } else { [n_b, 1] };
            let b2 = model.add_const("b2", f16_const(&b2_shape, 4)?)?;
            cur = model.wire_node("bias2", add(), &[cur, b2])?[0];
        }
        model.select_output_outlets(&[cur])?;
        Ok(model)
    }

    fn check_identity(
        k_a: usize,
        n_a: usize,
        n_b: usize,
        mn: usize,
        nhwc_input: bool,
        nhwc_output: bool,
        bias: bool,
    ) -> TractResult<()> {
        let mut base = build(k_a, n_a, n_b, mn, nhwc_input, nhwc_output, bias)?;
        let off = KnobScope::new([("TRACT_DISABLE_FUSED_MATMUL_GELU", "1")])?;
        off.enter(|| base.optimize())?;
        assert_eq!(
            base.nodes().iter().filter(|n| n.op_is::<OptFusedMatMulGeluMatMul>()).count(),
            0
        );
        let base_plan = base.into_runnable()?;

        let mut fused = build(k_a, n_a, n_b, mn, nhwc_input, nhwc_output, bias)?;
        fused.optimize()?;
        let fused_count =
            fused.nodes().iter().filter(|n| n.op_is::<OptFusedMatMulGeluMatMul>()).count();
        if fused_count == 0 {
            // Host with no plain-packed f16 mmm kernel: fusion is intentionally off.
            return Ok(());
        }
        assert_eq!(fused_count, 1);
        let fused_plan = fused.into_runnable()?;

        let in_len = k_a * mn;
        let in_shape = if nhwc_input { tvec!(mn, k_a) } else { tvec!(k_a, mn) };
        let data: Vec<f32> = (0..in_len).map(|i| ((i * 17) % 23) as f32 / 4.0 - 2.5).collect();
        let input =
            Tensor::from_shape(&in_shape, &data)?.cast_to_dt(f16::datum_type())?.into_owned();
        let a = base_plan.run(tvec!(input.clone().into_tvalue()))?;
        let b = fused_plan.run(tvec!(input.into_tvalue()))?;
        assert_eq!(a[0].shape(), b[0].shape());
        assert_eq!(a[0].as_bytes(), b[0].as_bytes());
        Ok(())
    }

    #[test]
    fn fused_chain_matches_separate_ops_nchw() -> TractResult<()> {
        check_identity(32, 64, 32, 300, false, false, true)
    }

    #[test]
    fn fused_chain_matches_separate_ops_nhwc_layouts() -> TractResult<()> {
        check_identity(48, 64, 32, 73, true, true, true)
    }
    fn build_variant(
        k_a: usize,
        n_a: usize,
        n_b: usize,
        mn: usize,
        activation: FusedActivation,
    ) -> TractResult<TypedModel> {
        let mut model = TypedModel::default();
        let x = model.add_source("x", f16::fact(tvec!(k_a, mn)))?;
        let w1 = model.add_const("w1", f16_const(&[k_a, n_a], 1)?)?;
        let y1 = model.wire_node(
            "conv1",
            EinSum::new("cs,co->os".parse()?, f16::datum_type()),
            &[x, w1],
        )?;
        let b1 = model.add_const("b1", f16_const(&[n_a, 1], 2)?)?;
        let cur = model.wire_node("bias1", add(), &[y1[0], b1])?[0];
        let cur = match activation {
            FusedActivation::Gelu => model.wire_node("act", gelu_approximate(false), &[cur])?[0],
            FusedActivation::HardSwish => {
                model.wire_node("act", crate::ops::nn::hard_swish(), &[cur])?[0]
            }
            FusedActivation::None => cur,
        };
        let w2 = model.add_const("w2", f16_const(&[n_a, n_b], 3)?)?;
        let cur = model.wire_node(
            "conv2",
            EinSum::new("os,op->ps".parse()?, f16::datum_type()),
            &[cur, w2],
        )?[0];
        let b2 = model.add_const("b2", f16_const(&[n_b, 1], 4)?)?;
        let cur = model.wire_node("bias2", add(), &[cur, b2])?[0];
        model.select_output_outlets(&[cur])?;
        Ok(model)
    }

    fn check_variant(
        k_a: usize,
        n_a: usize,
        n_b: usize,
        mn: usize,
        activation: FusedActivation,
    ) -> TractResult<()> {
        let mut base = build_variant(k_a, n_a, n_b, mn, activation)?;
        let off = KnobScope::new([("TRACT_DISABLE_FUSED_MATMUL_GELU", "1")])?;
        off.enter(|| base.optimize())?;
        assert_eq!(
            base.nodes().iter().filter(|n| n.op_is::<OptFusedMatMulGeluMatMul>()).count(),
            0
        );
        let base_plan = base.into_runnable()?;
        let mut fused = build_variant(k_a, n_a, n_b, mn, activation)?;
        fused.optimize()?;
        let fused_count =
            fused.nodes().iter().filter(|n| n.op_is::<OptFusedMatMulGeluMatMul>()).count();
        if fused_count == 0 {
            return Ok(());
        }
        assert_eq!(fused_count, 1);
        let fused_plan = fused.into_runnable()?;
        let in_len = k_a * mn;
        let data: Vec<f32> = (0..in_len).map(|i| ((i * 17) % 23) as f32 / 4.0 - 2.5).collect();
        let input =
            Tensor::from_shape(&[k_a, mn], &data)?.cast_to_dt(f16::datum_type())?.into_owned();
        let args = tvec!(input.into_tvalue());
        let a = base_plan.run(args.clone())?;
        let b = fused_plan.run(args)?;
        assert_eq!(a[0].shape(), b[0].shape());
        assert_eq!(a[0].as_bytes(), b[0].as_bytes());
        Ok(())
    }

    #[test]
    fn fused_hardswish_chain_matches_separate_ops() -> TractResult<()> {
        check_variant(48, 64, 32, 73, FusedActivation::HardSwish)
    }

    #[test]
    fn fused_noact_chain_matches_separate_ops() -> TractResult<()> {
        check_variant(32, 64, 32, 300, FusedActivation::None)
    }

    fn build_rank3(
        k_a: usize,
        n_a: usize,
        n_b: usize,
        mn: usize,
        nhwc_input: bool,
        nhwc_output: bool,
    ) -> TractResult<TypedModel> {
        let mut model = TypedModel::default();
        let in_shape = if nhwc_input { tvec!(1, mn, k_a) } else { tvec!(1, k_a, mn) };
        let x = model.add_source("x", f16::fact(in_shape))?;
        let w1 = model.add_const("w1", f16_const(&[k_a, n_a], 1)?)?;
        let expr1 = if nhwc_input { "bsc,co->bos" } else { "bcs,co->bos" };
        let y1 =
            model.wire_node("conv1", EinSum::new(expr1.parse()?, f16::datum_type()), &[x, w1])?;
        let b1 = model.add_const("b1", f16_const(&[1, n_a, 1], 2)?)?;
        let cur = model.wire_node("bias1", add(), &[y1[0], b1])?[0];
        let cur = model.wire_node("gelu", gelu_approximate(false), &[cur])?[0];
        let w2 = model.add_const("w2", f16_const(&[n_a, n_b], 3)?)?;
        let expr2 = if nhwc_output { "bos,op->bsp" } else { "bos,op->bps" };
        let cur =
            model.wire_node("conv2", EinSum::new(expr2.parse()?, f16::datum_type()), &[cur, w2])?
                [0];
        let b2_shape = if nhwc_output { [1, 1, n_b] } else { [1, n_b, 1] };
        let b2 = model.add_const("b2", f16_const(&b2_shape, 4)?)?;
        let cur = model.wire_node("bias2", add(), &[cur, b2])?[0];
        model.select_output_outlets(&[cur])?;
        Ok(model)
    }

    #[test]
    fn fused_chain_matches_separate_ops_rank3_leading_unit_axes() -> TractResult<()> {
        for (nhwc_input, nhwc_output) in
            [(false, false), (true, false), (false, true), (true, true)]
        {
            let mut base = build_rank3(48, 64, 32, 73, nhwc_input, nhwc_output)?;
            let off = KnobScope::new([("TRACT_DISABLE_FUSED_MATMUL_GELU", "1")])?;
            off.enter(|| base.optimize())?;
            assert_eq!(
                base.nodes().iter().filter(|n| n.op_is::<OptFusedMatMulGeluMatMul>()).count(),
                0
            );
            let base_plan = base.into_runnable()?;

            let mut fused = build_rank3(48, 64, 32, 73, nhwc_input, nhwc_output)?;
            fused.optimize()?;
            let fused_count =
                fused.nodes().iter().filter(|n| n.op_is::<OptFusedMatMulGeluMatMul>()).count();
            if fused_count == 0 {
                continue;
            }
            assert_eq!(fused_count, 1);
            let fused_plan = fused.into_runnable()?;

            let in_shape = if nhwc_input { tvec!(1, 73, 48) } else { tvec!(1, 48, 73) };
            let data: Vec<f32> = (0..48 * 73).map(|i| ((i * 17) % 23) as f32 / 4.0 - 2.5).collect();
            let input =
                Tensor::from_shape(&in_shape, &data)?.cast_to_dt(f16::datum_type())?.into_owned();
            let a = base_plan.run(tvec!(input.clone().into_tvalue()))?;
            let b = fused_plan.run(tvec!(input.into_tvalue()))?;
            assert_eq!(a[0].shape(), b[0].shape());
            assert_eq!(a[0].as_bytes(), b[0].as_bytes());
        }
        Ok(())
    }

    fn build_scalar_epilogue(
        k_a: usize,
        n_a: usize,
        n_b: usize,
        mn: usize,
    ) -> TractResult<TypedModel> {
        let mut model = TypedModel::default();
        let x = model.add_source("x", f16::fact(tvec!(k_a, mn)))?;
        let w1 = model.add_const("w1", f16_const(&[k_a, n_a], 1)?)?;
        let y1 = model.wire_node(
            "conv1",
            EinSum::new("cs,co->os".parse()?, f16::datum_type()),
            &[x, w1],
        )?;
        let b1 = model.add_const("b1", f16_const(&[n_a, 1], 2)?)?;
        let cur = model.wire_node("bias1", add(), &[y1[0], b1])?[0];
        let zero = model.add_const("zero", f16_const(&[1, 1], 5)?)?;
        let cur = model.wire_node("relu1", max(), &[cur, zero])?[0];
        let cur = model.wire_node("gelu", gelu_approximate(false), &[cur])?[0];
        let w2 = model.add_const("w2", f16_const(&[n_a, n_b], 3)?)?;
        let cur = model.wire_node(
            "conv2",
            EinSum::new("os,op->ps".parse()?, f16::datum_type()),
            &[cur, w2],
        )?[0];
        let b2 = model.add_const("b2", f16_const(&[n_b, 1], 4)?)?;
        let cur = model.wire_node("bias2", add(), &[cur, b2])?[0];
        model.select_output_outlets(&[cur])?;
        Ok(model)
    }

    #[test]
    fn fused_chain_with_scalar_epilogue_matches_separate_ops() -> TractResult<()> {
        let mut base = build_scalar_epilogue(32, 64, 32, 300)?;
        let off = KnobScope::new([("TRACT_DISABLE_FUSED_MATMUL_GELU", "1")])?;
        off.enter(|| base.optimize())?;
        assert_eq!(
            base.nodes().iter().filter(|n| n.op_is::<OptFusedMatMulGeluMatMul>()).count(),
            0
        );
        let base_plan = base.into_runnable()?;

        let mut fused = build_scalar_epilogue(32, 64, 32, 300)?;
        fused.optimize()?;
        let fused_count =
            fused.nodes().iter().filter(|n| n.op_is::<OptFusedMatMulGeluMatMul>()).count();
        if fused_count == 0 {
            return Ok(());
        }
        assert_eq!(fused_count, 1);
        let fused_op = fused
            .nodes()
            .iter()
            .find_map(|n| n.op_as::<OptFusedMatMulGeluMatMul>())
            .context("fused op missing")?;
        assert!(fused_op.a_epilogue.iter().any(|e| matches!(e, FusedEpi::Scalar(..))));
        let fused_plan = fused.into_runnable()?;

        let data: Vec<f32> = (0..32 * 300).map(|i| ((i * 17) % 23) as f32 / 4.0 - 2.5).collect();
        let input =
            Tensor::from_shape(&[32, 300], &data)?.cast_to_dt(f16::datum_type())?.into_owned();
        let a = base_plan.run(tvec!(input.clone().into_tvalue()))?;
        let b = fused_plan.run(tvec!(input.into_tvalue()))?;
        assert_eq!(a[0].shape(), b[0].shape());
        assert_eq!(a[0].as_bytes(), b[0].as_bytes());
        Ok(())
    }
}
