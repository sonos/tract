use super::Conv;
use super::KernelFormat;
use crate::internal::*;
use crate::ops::cnn::PaddingSpec;
use crate::ops::nn::DataFormat;
use crate::plan::LaneId;
use tract_linalg::isa::Isa;
use tract_linalg::x86_64::ocr_winograd_avx2 as kernel;

crate::declare_knob!(
    prepare TRACT_ENABLE_PACKED_OCR_WINOGRAD_AVX2,
    Option<bool>,
    None,
    "Use packed AVX2/FMA FP32 Winograd. Auto on the validated AMD family/model."
);

/// Keep automatic dispatch to the tested Zen 4 EPYC family/model. Vendor
/// overrides used in cost models must not change this physical CPUID guard.
fn auto_cpu() -> bool {
    use std::arch::x86_64::__cpuid;
    #[allow(unused_unsafe)]
    let (vendor, version) = unsafe { (__cpuid(0), __cpuid(1)) };
    vendor.ebx == u32::from_le_bytes(*b"Auth")
        && vendor.edx == u32::from_le_bytes(*b"enti")
        && vendor.ecx == u32::from_le_bytes(*b"cAMD")
        && version.eax & 0x0fff_3ff0 == 0x00a1_0f10
}

pub(super) fn try_wire(
    conv: &Conv,
    model: &TypedModel,
    node: &TypedNode,
    x: &TypedFact,
) -> TractResult<Option<TypedModelPatch>> {
    let s = &conv.pool_spec;
    let isa = tract_linalg::isa::native();
    if !TRACT_ENABLE_PACKED_OCR_WINOGRAD_AVX2.get().unwrap_or_else(auto_cpu)
        || tract_linalg::multithread::current_executor_threads() != 1
        || !isa.has(Isa::X86_64Avx2)
        || !isa.has(Isa::X86_64Fma)
        || conv.quantized
        || conv.group != 1
        || conv.kernel_fmt != KernelFormat::OIHW
        || conv.out_dt != DatumType::F32
        || conv.compute_dt.is_some_and(|d| d != DatumType::F32)
        || x.datum_type != DatumType::F32
        || s.strides().as_ref() != [1, 1]
        || s.dilations().as_ref() != [1, 1]
    {
        return Ok(None);
    }
    let Some(shape) = x.shape.as_concrete() else {
        return Ok(None);
    };
    let (batched, c, h, w) = match (s.data_format, shape) {
        (DataFormat::NCHW, [1, c, h, w]) => (true, *c, *h, *w),
        (DataFormat::CHW, [c, h, w]) => (false, *c, *h, *w),
        _ => return Ok(None),
    };
    if s.kernel_shape.as_slice() != [3, 3]
        || !matches!(&s.padding, PaddingSpec::Explicit(a,b) if a.as_slice()==[1,1] && b.as_slice()==[1,1])
        || c != 256
        || c != s.input_channels
        || s.output_channels != 64
        || h != w
        || h != 144
    {
        return Ok(None);
    }
    let r = 3;
    let co = s.output_channels;
    let Some(plan) = kernel::Shape::new(c, co, h, 6) else {
        return Ok(None);
    };
    let Some(w) = model.outlet_fact(node.inputs[1])?.konst.as_ref() else {
        return Ok(None);
    };
    let Some(b) = model.outlet_fact(node.inputs[2])?.konst.as_ref() else {
        return Ok(None);
    };
    if w.shape() != [co, c, r, r]
        || w.datum_type() != DatumType::F32
        || b.datum_type() != DatumType::F32
        || ![1, co].contains(&b.len())
    {
        return Ok(None);
    }
    let w = w.try_as_plain_ram()?.as_slice::<f32>()?;
    let b = b.try_as_plain_ram()?.as_slice::<f32>()?;
    if !w.iter().chain(b).all(|x| x.abs() <= 1.0e12) {
        return Ok(None);
    }
    let weight = plan.pack(w);
    if !weight.iter().all(|x| x.is_finite()) {
        return Ok(None);
    }
    let bias = if b.len() == 1 { vec![b[0]; co] } else { b.to_vec() };
    let output = if batched { tvec![1, co, h, h] } else { tvec![co, h, h] };
    let op = Winograd {
        plan,
        fallback: conv.clone(),
        input: shape.iter().copied().collect(),
        output,
        weight: Arc::new(weight),
        bias: Arc::new(bias),
    };
    TypedModelPatch::replace_single_op(model, node, &node.inputs, op).map(Some)
}
/// Static Winograd with one reusable scratch per session state.
#[derive(Clone, Debug)]
struct Winograd {
    plan: kernel::Shape,
    fallback: Conv,
    input: TVec<usize>,
    output: TVec<usize>,
    weight: Arc<Vec<f32>>,
    bias: Arc<Vec<f32>>,
}
impl PartialEq for Winograd {
    fn eq(&self, o: &Self) -> bool {
        self.plan == o.plan
            && self.fallback == o.fallback
            && self.input == o.input
            && Arc::ptr_eq(&self.weight, &o.weight)
            && Arc::ptr_eq(&self.bias, &o.bias)
    }
}
impl Eq for Winograd {}
impl Winograd {
    fn run(
        &self,
        ctx: &EvalContext,
        inputs: TVec<TValue>,
        s: &mut kernel::Scratch,
    ) -> TractResult<TVec<TValue>> {
        if tract_linalg::multithread::current_executor_threads() != 1 {
            return self.fallback.eval(ctx, inputs);
        }
        let x = &inputs[0];
        ensure!(x.shape() == self.input.as_slice());
        let Some(data) = x.as_plain_ram() else {
            return self.fallback.eval(ctx, inputs);
        };
        let data = data.as_slice::<f32>()?;
        let mut y = Tensor::zero::<f32>(&self.output)?;
        if self.plan.run(
            data,
            &self.weight,
            &self.bias,
            y.try_as_plain_ram_mut()?.as_slice_mut::<f32>()?,
            s,
        ) {
            Ok(tvec![y.into_tvalue()])
        } else {
            self.fallback.eval(ctx, inputs)
        }
    }
}
impl Op for Winograd {
    fn name(&self) -> StaticName {
        "OcrPackedWinogradAvx2F32".into()
    }
    fn validation(&self) -> Validation {
        Validation::Rounding
    }
    op_as_typed_op!();
}
impl EvalOp for Winograd {
    op_out_of_plan!();
    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        self.run(ctx, inputs, &mut self.plan.scratch())
    }
    fn state(&self, _: &EvalContext) -> TractResult<Option<Box<dyn OpState>>> {
        Ok(Some(Box::new(SessionScratch(self.plan.scratch()))))
    }
}
#[derive(Clone, Debug)]
struct SessionScratch(kernel::Scratch);
impl OpState for SessionScratch {
    fn eval(
        &mut self,
        ctx: &EvalContext,
        op: &dyn Op,
        inputs: TVec<TValue>,
    ) -> TractResult<TVec<TValue>> {
        op.downcast_ref::<Winograd>().context("Winograd scratch on wrong op")?.run(
            ctx,
            inputs,
            &mut self.0,
        )
    }
    fn reset_lanes(&mut self, _: &[LaneId]) -> TractResult<()> {
        Ok(())
    }
}
impl TypedOp for Winograd {
    as_op!();
    fn output_facts(&self, _: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        Ok(tvec![f32::fact(&self.output).into()])
    }
}
