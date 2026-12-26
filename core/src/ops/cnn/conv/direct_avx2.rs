use super::Conv;
use super::KernelFormat;
use crate::internal::*;
use crate::ops::nn::DataFormat;
use crate::plan::LaneId;
use tract_linalg::isa::Isa;
use tract_linalg::x86_64::direct_conv::DirectConv;

crate::declare_knob!(
    prepare TRACT_DISABLE_DIRECT_CONV,
    bool,
    false,
    "Keep lazy im2col for the f32 convolutions the AVX2 direct convolution would compute from a padded copy of the input."
);
crate::declare_knob!(
    prepare TRACT_DIRECT_CONV_STRIDED_MAX_CHANNELS,
    usize,
    64,
    "Most input channels of a stride-2 convolution computed by the AVX2 direct convolution; 0 keeps every stride-2 convolution on lazy im2col."
);

/// Replaces `node`, a [`Conv`] headed for lazy im2col, by a [`DirectConvAvx2`] computing the
/// same bits: single-threaded executor, AVX2 and FMA, f32, one group, OIHW plain constant weights and
/// plain constant bias, NCHW with a batch of one or CHW, a 2D kernel of more than one tap, equal strides
/// of 1, or of 2 over at most `TRACT_DIRECT_CONV_STRIDED_MAX_CHANNELS` input channels, and unit
/// dilations. The bias is added only when the matrix product would add it.
pub(super) fn try_wire(
    conv: &Conv,
    model: &TypedModel,
    node: &TypedNode,
    x: &TypedFact,
) -> TractResult<Option<TypedModelPatch>> {
    let s = &conv.pool_spec;
    let isa = tract_linalg::isa::native();
    if TRACT_DISABLE_DIRECT_CONV.get()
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
        || s.kernel_shape.iter().product::<usize>() < 2
        || s.dilations().as_ref() != [1, 1]
    {
        return Ok(None);
    }
    let stride = s.strides()[0];
    if s.strides()[1] != stride
        || !(1..=2).contains(&stride)
        || (stride == 2 && s.input_channels > TRACT_DIRECT_CONV_STRIDED_MAX_CHANNELS.get())
    {
        return Ok(None);
    }
    let Some(shape) = x.shape.as_concrete() else { return Ok(None) };
    let (batched, ci, ih, iw) = match (s.data_format, shape) {
        (DataFormat::NCHW, [1, c, h, w]) => (true, *c, *h, *w),
        (DataFormat::CHW, [c, h, w]) => (false, *c, *h, *w),
        _ => return Ok(None),
    };
    let co = s.output_channels;
    let (kh, kw) = (s.kernel_shape[0], s.kernel_shape[1]);
    let padding = s.computed_padding(&[ih, iw]);
    let geometry = DirectConv {
        ci,
        co,
        ih,
        iw,
        kh,
        kw,
        stride,
        pad_top: padding[0].pad_before,
        pad_left: padding[1].pad_before,
        oh: padding[0].convoluted,
        ow: padding[1].convoluted,
    };
    let Some(weights) = model.outlet_fact(node.inputs[1])?.konst.as_ref() else {
        return Ok(None);
    };
    let Some(bias) = model.outlet_fact(node.inputs[2])?.konst.as_ref() else {
        return Ok(None);
    };
    if ci != s.input_channels
        || !weights.is_plain_ram()
        || !bias.is_plain_ram()
        || weights.shape() != [co, ci, kh, kw]
        || weights.datum_type() != DatumType::F32
        || bias.datum_type() != DatumType::F32
        || ![1, co].contains(&bias.len())
    {
        return Ok(None);
    }
    let packed = geometry.pack(weights.try_as_plain_ram()?.as_slice::<f32>()?);
    let bias = if bias.is_all_zero()? {
        None
    } else {
        let bias = bias.try_as_plain_ram()?.as_slice::<f32>()?;
        Some(Arc::new(if bias.len() == 1 { vec![bias[0]; co] } else { bias.to_vec() }))
    };
    let (oh, ow) = (geometry.oh, geometry.ow);
    let output = if batched { tvec![1, co, oh, ow] } else { tvec![co, oh, ow] };
    let op = DirectConvAvx2 { geometry, output, weights: Arc::new(packed), bias };
    TypedModelPatch::replace_single_op(model, node, &node.inputs[..1], op).map(Some)
}

/// A single-group f32 convolution computed directly from a zero-padded copy of its input, with
/// the summation order and rounding of the lazy im2col matrix product it replaces.
#[derive(Clone, Debug, PartialEq)]
pub struct DirectConvAvx2 {
    geometry: DirectConv,
    output: TVec<usize>,
    weights: Arc<Vec<f32>>,
    bias: Option<Arc<Vec<f32>>>,
}

impl Eq for DirectConvAvx2 {}

impl DirectConvAvx2 {
    fn run(&self, inputs: TVec<TValue>, scratch: &mut Vec<f32>) -> TractResult<TVec<TValue>> {
        let x = inputs[0].try_as_plain_ram()?;
        let mut y = unsafe { Tensor::uninitialized::<f32>(&self.output)? };
        self.geometry.run(
            x.as_slice::<f32>()?,
            &self.weights,
            self.bias.as_deref().map(|b| b.as_slice()),
            y.try_as_plain_ram_mut()?.as_slice_mut::<f32>()?,
            scratch,
        );
        Ok(tvec![y.into_tvalue()])
    }
}

impl Op for DirectConvAvx2 {
    fn name(&self) -> StaticName {
        "DirectConvAvx2".into()
    }

    op_as_typed_op!();
}

impl EvalOp for DirectConvAvx2 {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        self.run(inputs, &mut vec![])
    }

    fn state(&self, _: &EvalContext) -> TractResult<Option<Box<dyn OpState>>> {
        Ok(Some(Box::new(DirectConvScratch(vec![]))))
    }
}

#[derive(Clone, Debug)]
struct DirectConvScratch(Vec<f32>);

impl OpState for DirectConvScratch {
    fn eval(
        &mut self,
        _ctx: &EvalContext,
        op: &dyn Op,
        inputs: TVec<TValue>,
    ) -> TractResult<TVec<TValue>> {
        op.downcast_ref::<DirectConvAvx2>()
            .context("DirectConvAvx2 scratch on wrong op")?
            .run(inputs, &mut self.0)
    }

    fn reset_lanes(&mut self, _: &[LaneId]) -> TractResult<()> {
        Ok(())
    }
}

impl TypedOp for DirectConvAvx2 {
    as_op!();

    fn output_facts(&self, _: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        Ok(tvec![f32::fact(&self.output)])
    }
}
