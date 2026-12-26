#![allow(clippy::manual_is_multiple_of)]
use infra::TestSuite;
use proptest::collection::vec;
use proptest::prelude::*;
use tract_core::internal::*;
use tract_core::num_traits::Float;
use tract_core::ops::cnn::*;
use tract_core::ops::nn::*;
use tract_ndarray::*;

pub mod apply_rope;
pub mod bin_einsum;
pub mod binary;
pub mod causal_conv1d_update;
pub mod clamped_swiglu;
pub mod conv_binary;
pub mod conv_f16;
pub mod conv_f32;
pub mod conv_q;
pub mod cumsum;
pub mod decoder_gate;
pub mod deconv;
pub mod diag_gather;
pub mod downsample;
pub mod elmwise;
pub mod gather_elements;
pub mod gdn_recurrent;
pub mod gelu_approximate;
pub mod gelu_exact;
pub mod group_norm;
pub mod layer_norm;
pub mod mamba2_recurrent;
pub mod matmul_block_quant;
pub mod matmul_f16;
pub mod max_pool;
pub mod moe_ffn;
pub mod move_axis;
pub mod nan_replace;
pub mod pad;
pub mod q_binary;
pub mod q_elmwise;
pub mod q_flavours;
pub mod q_helpers;
pub mod reduce_arg;
pub mod resize;
pub mod rms_norm;
pub mod rotate_half;
pub mod route_topk;
pub mod routed_combine;
pub mod routed_linear;
pub mod scaled_masked_softmax;
pub mod sdpa;
pub mod silu;
pub mod slice;
pub mod sum_pool;
pub mod tile;
pub mod topk;

pub fn suite() -> TractResult<TestSuite> {
    let mut suite: TestSuite = Default::default();
    suite.add("routed_linear", routed_linear::suite()?);
    suite.add("routed_combine", routed_combine::suite()?);
    suite.add("route_topk", route_topk::suite()?);
    suite.add("bin_einsum", bin_einsum::suite()?);
    suite.add("causal_conv1d_update", causal_conv1d_update::suite()?);
    suite.add("clamped_swiglu", clamped_swiglu::suite()?);
    suite.add("conv_binary", conv_binary::suite()?);
    suite.add("conv_f16", conv_f16::suite()?);
    suite.add("conv_f32", conv_f32::suite()?);
    suite.add("conv_q", conv_q::suite()?);
    suite.add("cumsum", cumsum::suite()?);
    suite.add("decoder_gate", decoder_gate::suite());
    suite.add("deconv", deconv::suite()?);
    suite.add("diag_gather", diag_gather::suite()?);
    suite.add("downsample", downsample::suite()?);
    suite.add("gather_elements", gather_elements::suite()?);
    suite.add("gdn_recurrent", gdn_recurrent::suite()?);
    suite.add("matmul_q40", matmul_block_quant::suite_q40()?);
    suite.add("matmul_q20t", matmul_block_quant::suite_q20t()?);
    suite.add("max_pool", max_pool::suite()?);
    suite.add("moe_ffn", moe_ffn::suite()?);
    suite.add("move_axis", move_axis::suite()?);
    suite.add("nan_replace", nan_replace::suite()?);
    suite.add("pad", pad::suite()?);
    suite.add("q_flavours", q_flavours::suite()?);
    suite.add("reduce_arg", reduce_arg::suite()?);
    suite.add("resize", resize::suite()?);
    suite.add("rms_norm", rms_norm::suite()?);
    suite.add("apply_rope", apply_rope::suite()?);
    suite.add("rotate_half", rotate_half::suite()?);
    suite.add("gelu_approximate", gelu_approximate::suite()?);
    suite.add("gelu_exact", gelu_exact::suite()?);
    suite.add("group_norm", group_norm::suite()?);
    suite.add("layer_norm", layer_norm::suite()?);
    suite.add("mamba2_recurrent", mamba2_recurrent::suite()?);
    suite.add("scaled_masked_softmax", scaled_masked_softmax::suite()?);
    suite.add("sdpa", sdpa::suite()?);
    suite.add("silu", silu::suite()?);
    suite.add("slice", slice::suite()?);
    suite.add("tile", tile::suite()?);
    suite.add("topk", topk::suite()?);
    suite.add("sum_pool", sum_pool::suite()?);
    suite.add("q_binary", q_binary::suite()?);
    suite.add("q_elmwise", q_elmwise::suite()?);
    suite.add("binary", binary::suite()?);
    suite.add("elmwise", elmwise::suite()?);
    Ok(suite)
}

pub fn tensor<'a, F: Datum + Float>(
    shape: impl IntoIterator<Item = &'a usize>,
) -> BoxedStrategy<ArrayD<F>> {
    let shape = shape.into_iter().copied().collect::<Vec<_>>();
    let len = shape.iter().product::<usize>();
    vec((-10i8..=10i8).prop_map(|i| F::from(i).unwrap()), len..=len)
        .prop_map(move |vec| ArrayD::from_shape_vec(shape.to_vec(), vec).unwrap())
        .boxed()
}
pub fn qtensor(shape: Vec<usize>) -> BoxedStrategy<ArrayD<i8>> {
    let len = shape.iter().product::<usize>();
    vec(any::<i8>(), len..=len)
        .prop_map(move |vec| ArrayD::from_shape_vec(shape.clone(), vec).unwrap())
        .boxed()
}

pub fn shapes(rank: usize) -> BoxedStrategy<(Vec<usize>, Vec<usize>)> {
    vec((1usize..5, 0usize..5).prop_map(|(k, exceed)| (k, k + exceed)), rank..=rank)
        .prop_map(|v| v.into_iter().unzip())
        .boxed()
}

pub fn data_format() -> impl Strategy<Value = DataFormat> {
    prop_oneof![
        Just(DataFormat::CHW),
        Just(DataFormat::HWC),
        Just(DataFormat::NCHW),
        Just(DataFormat::NHWC)
    ]
}

pub fn kernel_format() -> impl Strategy<Value = KernelFormat> {
    prop_oneof![
        Just(KernelFormat::OIHW),
        /* Just(KernelFormat::OHWI), */ Just(KernelFormat::HWIO)
    ]
}
