use super::Conv;
use super::KernelFormat;
use crate::internal::*;
use crate::ops::nn::DataFormat;
use crate::plan::LaneId;
use tract_linalg::isa::Isa;
use tract_linalg::x86_64::winograd as kernel;

crate::declare_knob!(
    prepare TRACT_ENABLE_WINOGRAD,
    bool,
    false,
    "Compute f32 stride-1 square convolutions of 2 to 7 taps with output-preserving padding and at least 16 input and output channels, multiples of 8, by Winograd over 8x8 tiles on AVX2: fewer multiplications, different rounding than the direct convolution."
);

/// Replaces `node`, a [`Conv`], by a [`Winograd`] when `TRACT_ENABLE_WINOGRAD` is set and the
/// convolution fits the kernel: single-threaded executor, AVX2 and FMA, f32, one group, OIHW
/// constant weights and bias, NCHW with a batch of one or CHW, a square kernel of 2 to 7 taps,
/// unit strides and dilations, the same padding on both axes, summing to one less than the kernel.
pub(super) fn try_wire(
    conv: &Conv,
    model: &TypedModel,
    node: &TypedNode,
    x: &TypedFact,
) -> TractResult<Option<TypedModelPatch>> {
    let s = &conv.pool_spec;
    let isa = tract_linalg::isa::native();
    if !TRACT_ENABLE_WINOGRAD.get()
        || tract_linalg::multithread::current_executor_threads() != 1
        || !isa.has(Isa::X86_64Avx2)
        || !isa.has(Isa::X86_64Fma)
        || conv.quantized
        || conv.out_dt != DatumType::F32
        || conv.compute_dt.is_some_and(|dt| dt != DatumType::F32)
        || conv.group != 1
        || conv.kernel_fmt != KernelFormat::OIHW
        || x.datum_type != DatumType::F32
        || s.kernel_shape.len() != 2
        || s.kernel_shape[0] != s.kernel_shape[1]
        || s.strides().as_ref() != [1, 1]
        || s.dilations().as_ref() != [1, 1]
    {
        return Ok(None);
    }
    let Some(shape) = x.shape.as_concrete() else { return Ok(None) };
    let (batched, c, h, w) = match (s.data_format, shape) {
        (DataFormat::NCHW, [1, c, h, w]) => (true, *c, *h, *w),
        (DataFormat::CHW, [c, h, w]) => (false, *c, *h, *w),
        _ => return Ok(None),
    };
    let co = s.output_channels;
    let r = s.kernel_shape[0];
    let padding = s.computed_padding(&[h, w]);
    let pad = padding[0].pad_before;
    if c != s.input_channels
        || c < 16
        || co < 16
        || padding.iter().any(|p| p.pad_before != pad || p.pad_before + p.pad_after + 1 != r)
    {
        return Ok(None);
    }
    let Some(plan) = kernel::Shape::new(c, co, h, w, r, pad) else { return Ok(None) };
    let Some(weights) = model.outlet_fact(node.inputs[1])?.konst.as_ref() else {
        return Ok(None);
    };
    let Some(bias) = model.outlet_fact(node.inputs[2])?.konst.as_ref() else {
        return Ok(None);
    };
    if weights.shape() != [co, c, r, r]
        || weights.datum_type() != DatumType::F32
        || bias.datum_type() != DatumType::F32
        || ![1, co].contains(&bias.len())
    {
        return Ok(None);
    }
    let weights = weights.try_as_plain_ram()?.as_slice::<f32>()?;
    let bias = bias.try_as_plain_ram()?.as_slice::<f32>()?;
    if !weights.iter().chain(bias).all(|x| x.abs() <= kernel::MAX_MAGNITUDE) {
        return Ok(None);
    }
    let packed = plan.pack(weights);
    if !packed.iter().all(|x| x.is_finite()) {
        return Ok(None);
    }
    let bias = if bias.len() == 1 { vec![bias[0]; co] } else { bias.to_vec() };
    let output = if batched { tvec![1, co, h, w] } else { tvec![co, h, w] };
    let op = Winograd {
        plan,
        fallback: conv.clone(),
        input: shape.iter().copied().collect(),
        output,
        weights: Arc::new(packed),
        bias: Arc::new(bias),
    };
    TypedModelPatch::replace_single_op(model, node, &node.inputs, op).map(Some)
}

/// A convolution evaluated by Winograd over 8x8 tiles, falling back to the direct
/// convolution on inputs the transform declines (non-finite or too large).
#[derive(Clone, Debug)]
pub struct Winograd {
    plan: kernel::Shape,
    fallback: Conv,
    input: TVec<usize>,
    output: TVec<usize>,
    weights: Arc<Vec<f32>>,
    bias: Arc<Vec<f32>>,
}

impl PartialEq for Winograd {
    fn eq(&self, o: &Self) -> bool {
        self.plan == o.plan
            && self.fallback == o.fallback
            && self.input == o.input
            && self.weights == o.weights
            && self.bias == o.bias
    }
}

impl Eq for Winograd {}

impl Winograd {
    fn run(
        &self,
        ctx: &EvalContext,
        inputs: TVec<TValue>,
        scratch: &mut kernel::Scratch,
    ) -> TractResult<TVec<TValue>> {
        let x = &inputs[0];
        ensure!(x.shape() == self.input.as_slice());
        let Some(data) = x.as_plain_ram() else { return self.fallback.eval(ctx, inputs) };
        let data = data.as_slice::<f32>()?;
        let mut y = unsafe { Tensor::uninitialized::<f32>(&self.output)? };
        if self.plan.run(
            data,
            &self.weights,
            &self.bias,
            y.try_as_plain_ram_mut()?.as_slice_mut::<f32>()?,
            scratch,
        ) {
            Ok(tvec![y.into_tvalue()])
        } else {
            self.fallback.eval(ctx, inputs)
        }
    }
}

impl Op for Winograd {
    fn name(&self) -> StaticName {
        "Winograd".into()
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
        Ok(Some(Box::new(WinogradScratch(self.plan.scratch()))))
    }
}

#[derive(Clone, Debug)]
struct WinogradScratch(kernel::Scratch);

impl OpState for WinogradScratch {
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
        Ok(tvec![f32::fact(&self.output)])
    }
}
