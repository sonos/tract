use crate::internal::*;
use crate::ops::binary::TypedBinOp;
use crate::ops::element_wise::ElementWiseOp;
use crate::ops::math::Add;
use crate::ops::nn::GeluExact;

use super::EinSum;

crate::declare_knob!(
    prepare TRACT_ENABLE_OCR_PRUNED_FFN,
    Option<bool>,
    None,
    "Override exact hidden-channel compaction for narrow FP32 pointwise GELU chains."
);

fn proven_amd_host() -> bool {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        static PROVEN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *PROVEN.get_or_init(|| {
            use std::arch::x86_64::__cpuid;
            // `__cpuid` is an `unsafe fn` on the MSRV toolchain but safe on current stable.
            #[allow(unused_unsafe)]
            let (vendor, version) = unsafe { (__cpuid(0), __cpuid(1)) };
            let amd =
                (vendor.ebx, vendor.edx, vendor.ecx) == (0x6874_7541, 0x6974_6e65, 0x444d_4163);
            // AMD Family 19h, Zen 4 server Model 11h (EPYC 9004).
            amd && (version.eax & 0x0fff_3ff0) == 0x00a1_0f10
        })
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    false
}

fn enabled() -> bool {
    TRACT_ENABLE_OCR_PRUNED_FFN.get().unwrap_or_else(proven_amd_host)
}

const IN: usize = 896;
const HIDDEN: usize = 1792;
const BODY_PROPERTY: &str = "tract.ocr_pruned_ffn.body";

fn einsum_supported(op: &EinSum, axes: &AxesMapping) -> bool {
    op.axes == *axes
        && !op.quantized
        && op.out_dt == DatumType::F32
        && op.compute_dt.is_none_or(|dt| dt == DatumType::F32)
}

fn finite_const(f: &TypedFact, shape: &[usize]) -> Option<Arc<Tensor>> {
    if f.datum_type != DatumType::F32 || f.shape.as_concrete() != Some(shape) {
        return None;
    }
    let c = f.konst.as_ref()?;
    c.as_plain_ram()?.as_slice::<f32>().ok()?.iter().all(|v| v.is_finite()).then(|| c.clone())
}

fn unique_use(
    model: &TypedModel,
    from: OutletId,
    to: &TypedNode,
    slot: usize,
) -> TractResult<bool> {
    let v = &model.nodes()[from.node].outputs[from.slot].successors;
    Ok(!model.output_outlets()?.contains(&from)
        && v.len() == 1
        && v[0].node == to.id
        && v[0].slot == slot)
}

fn bias_add(node: &TypedNode) -> bool {
    node.inputs.len() == 2
        && node
            .op_as::<TypedBinOp>()
            .is_some_and(|op| op.0.is::<Add>() && op.1.is_none_or(|dt| dt == DatumType::F32))
}

// Run only in the CPU optimizer, not the shared declutter stage or GPU export.
pub(crate) fn rewrite_cpu(model: &mut TypedModel) -> TractResult<()> {
    // Device runtimes lower before calling TypedModel::optimize too.
    // Avoid replacing any portion of an already device-lowered graph.
    if !enabled()
        || model.properties.contains_key(BODY_PROPERTY)
        || model.nodes().iter().any(|node| node.outputs.iter().any(|out| out.fact.is_exotic()))
    {
        return Ok(());
    }
    loop {
        let mut next = None;
        for node in model.nodes() {
            if let Some(op) = node.op_as::<EinSum>()
                && let Some(patch) = rewrite(op, model, node)?
            {
                next = Some(patch);
                break;
            }
        }
        let Some(patch) = next else { return Ok(()) };
        patch.apply(model)?;
        model.compact()?;
    }
}

fn rewrite(
    op: &EinSum,
    model: &TypedModel,
    second: &TypedNode,
) -> TractResult<Option<TypedModelPatch>> {
    if second.inputs.len() != 2 {
        return Ok(None);
    }
    let gelu = &model.nodes()[second.inputs[0].node];
    if gelu.inputs.len() != 1
        || !gelu
            .op_as::<ElementWiseOp>()
            .is_some_and(|g| g.0.is::<GeluExact>() && g.1.is_none_or(|dt| dt == DatumType::F32))
        || !unique_use(model, second.inputs[0], second, 0)?
    {
        return Ok(None);
    }
    let Some(gelu_op) = gelu.op_as::<ElementWiseOp>() else {
        return Ok(None);
    };
    let axes: AxesMapping = "IHW,OI->OHW".parse()?;
    if !einsum_supported(op, &axes) {
        return Ok(None);
    }
    let bias1 = &model.nodes()[gelu.inputs[0].node];
    if !bias_add(bias1) || !unique_use(model, gelu.inputs[0], gelu, 0)? {
        return Ok(None);
    }
    let first = &model.nodes()[bias1.inputs[0].node];
    let Some(first_op) = first.op_as::<EinSum>() else {
        return Ok(None);
    };
    if first.inputs.len() != 2
        || !einsum_supported(first_op, &axes)
        || !unique_use(model, bias1.inputs[0], bias1, 0)?
    {
        return Ok(None);
    }
    let Some(bias2) = model.single_succ(second.id)? else {
        return Ok(None);
    };
    if !bias_add(bias2)
        || bias2.inputs[0] != second.id.into()
        || !unique_use(model, bias2.inputs[0], bias2, 0)?
    {
        return Ok(None);
    }

    let x = first.inputs[0];
    let x_fact = model.outlet_fact(x)?;
    let Some(shape) = x_fact.shape.as_concrete() else {
        return Ok(None);
    };
    if x_fact.datum_type != DatumType::F32
        || x_fact.konst.is_some()
        || !matches!(shape, [IN, 10, 10] | [IN, 18, 18])
    {
        return Ok(None);
    }

    let Some(w1) = finite_const(model.outlet_fact(first.inputs[1])?, &[HIDDEN, IN]) else {
        return Ok(None);
    };
    let Some(b1) = finite_const(model.outlet_fact(bias1.inputs[1])?, &[HIDDEN, 1, 1]) else {
        return Ok(None);
    };
    let Some(w2) = finite_const(model.outlet_fact(second.inputs[1])?, &[IN, HIDDEN]) else {
        return Ok(None);
    };
    let Some(b2) = finite_const(model.outlet_fact(bias2.inputs[1])?, &[IN, 1, 1]) else {
        return Ok(None);
    };

    let w1v = w1.try_as_plain_ram()?.as_slice::<f32>()?;
    let b1v = b1.try_as_plain_ram()?.as_slice::<f32>()?;
    let w2v = w2.try_as_plain_ram()?.as_slice::<f32>()?;
    let mut keep = vec![];
    for h in 0..HIDDEN {
        if (0..IN).any(|o| w2v[o * HIDDEN + h] != 0.0) {
            keep.push(h);
        } else if w1v[h * IN..][..IN].iter().any(|&v| v != 0.0) {
            // With finite input, an all-zero producer row makes omitted GeLU values finite.
            return Ok(None);
        }
    }
    let n = keep.len();
    if !matches!(n, 74 | 205) {
        return Ok(None);
    }
    let pw1 = keep.iter().flat_map(|&i| w1v[i * IN..][..IN].iter().copied()).collect::<Vec<_>>();
    let pb1 = keep.iter().map(|&i| b1v[i]).collect::<Vec<_>>();
    let pw2 = w2v
        .as_chunks::<HIDDEN>()
        .0
        .iter()
        .flat_map(|row| keep.iter().map(|&i| row[i]))
        .collect::<Vec<_>>();

    let dense = [w1, b1, w2, b2.clone()];
    let compact = [
        Arc::new(Tensor::from_shape(&[n, IN], &pw1)?),
        Arc::new(Tensor::from_shape(&[n, 1, 1], &pb1)?),
        Arc::new(Tensor::from_shape(&[IN, n], &pw2)?),
        b2,
    ];
    let build = |params| plan(shape, first_op, gelu_op, op, params);
    let op = PrunedFfn { full: build(dense)?, compact: build(compact)?, hidden: n };
    let mut patch = TypedModelPatch::new("ocr-pruned-ffn");
    let input = patch.tap_model(model, x)?;
    let output = patch.wire_node(&bias2.name, op, &[input])?[0];
    patch.shunt_outside(model, bias2.id.into(), output)?;
    patch.obliterate(bias2.id)?;
    Ok(Some(patch))
}

fn plan(
    shape: &[usize],
    first: &EinSum,
    gelu: &ElementWiseOp,
    second: &EinSum,
    params: [Arc<Tensor>; 4],
) -> TractResult<Arc<TypedRunnableModel>> {
    let mut m = TypedModel::default();
    // The full fallback is intentionally identical to the pattern matched in the parent.
    m.properties.insert(BODY_PROPERTY.to_owned(), tensor0(true).into_arc_tensor());
    let x = m.add_source("x", DatumType::F32.fact(shape))?;
    let [w1, b1, w2, b2] = params;
    let w1 = m.add_const("w1", w1)?;
    let b1 = m.add_const("b1", b1)?;
    let w2 = m.add_const("w2", w2)?;
    let b2 = m.add_const("b2", b2)?;
    let h = m.wire_node("first", first.clone(), &[x, w1])?[0];
    let h = m.wire_node("bias1", crate::ops::math::add(), &[h, b1])?[0];
    let h = m.wire_node("gelu", gelu.clone(), &[h])?[0];
    let y = m.wire_node("second", second.clone(), &[h, w2])?[0];
    let y = m.wire_node("bias2", crate::ops::math::add(), &[y, b2])?;
    m.select_output_outlets(&y)?;
    m.into_optimized()?.into_runnable()
}

#[derive(Clone, Debug)]
struct PrunedFfn {
    full: Arc<TypedRunnableModel>,
    compact: Arc<TypedRunnableModel>,
    hidden: usize,
}

impl PartialEq for PrunedFfn {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.full, &other.full) && Arc::ptr_eq(&self.compact, &other.compact)
    }
}
impl Eq for PrunedFfn {}

impl Op for PrunedFfn {
    fn name(&self) -> StaticName {
        "OcrPrunedFfn".into()
    }
    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!("GELU width {HIDDEN} -> {} for finite input", self.hidden)])
    }
    fn validation(&self) -> Validation {
        Validation::Rounding
    }
    op_as_typed_op!();
}

impl EvalOp for PrunedFfn {
    not_out_of_plan!();
    fn state(&self, _: &EvalContext) -> TractResult<Option<Box<dyn OpState>>> {
        Ok(Some(Box::new(PrunedState { full: self.full.spawn()?, compact: self.compact.spawn()? })))
    }
}

impl TypedOp for PrunedFfn {
    as_op!();
    fn output_facts(&self, input: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(input.len() == 1);
        Ok(tvec!(DatumType::F32.fact(input[0].shape.clone())))
    }
}

#[derive(Clone, Debug)]
struct PrunedState {
    full: TypedSimpleState,
    compact: TypedSimpleState,
}

impl OpState for PrunedState {
    fn reset_lanes(&mut self, _: &[LaneId]) -> TractResult<()> {
        Ok(())
    }

    fn eval(
        &mut self,
        _: &EvalContext,
        _: &dyn Op,
        input: TVec<TValue>,
    ) -> TractResult<TVec<TValue>> {
        let finite = input[0]
            .as_plain_ram()
            .and_then(|v| v.as_slice::<f32>().ok())
            .is_some_and(|s| s.iter().all(|v| v.is_finite()));
        if finite && tract_linalg::multithread::current_executor_threads() == 1 {
            self.compact.run(input)
        } else {
            self.full.run(input)
        }
    }
}
