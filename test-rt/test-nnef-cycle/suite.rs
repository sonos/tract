use infra::Test;
use suite_unit::bin_einsum::{BinEinsumProblem, BinEinsumProblemParams};
use suite_unit::conv_q::{QConvProblem, QConvProblemParams};
use suite_unit::gdn_recurrent::{GdnRecurrentParams, GdnRecurrentProblem};
use suite_unit::max_pool::{MaxPoolProblem, MaxPoolProblemParams};
use suite_unit::sum_pool::{SumPoolProblem, SumPoolProblemParams};
use tract_core::ops::cnn::PaddingSpec;

pub fn suite() -> &'static infra::TestSuite {
    lazy_static::lazy_static! {
        static ref SUITE: infra::TestSuite  = mk_suite();
    };
    &SUITE
}

/// Serialization cases requiring only the default core NNEF registry.
pub fn core_suite() -> infra::TestSuite {
    let mut suite = infra::TestSuite::default()
        .with("clamped_swiglu", suite_unit::clamped_swiglu::suite().unwrap());
    suite.skip(&|path| path.last().is_some_and(|name| name == "contract"));
    suite
}

#[allow(clippy::needless_update)]
fn mk_suite() -> infra::TestSuite {
    let mut onnx = suite_onnx::suite().clone();
    onnx.ignore(&ignore_onnx);

    let mut unit = suite_unit::suite().unwrap().clone();
    unit.ignore(&|name| name.len() == 2 && name[0] == "bin_einsum" && name[1] == "proptest");
    unit.get_sub_mut("bin_einsum").add_arbitrary::<BinEinsumProblem>(
        "proptest",
        BinEinsumProblemParams { max_dims: 7, ..Default::default() },
    );
    unit.ignore_case(&ignore_unit);
    unit.get_sub_mut("gdn_recurrent").add_arbitrary_with_filter::<GdnRecurrentProblem>(
        "proptest_f32",
        GdnRecurrentParams { dt: Some(tract_core::internal::DatumType::F32) },
        |p| !p.sigmoid_beta,
    );
    unit.get_sub_mut("conv_q").add_arbitrary_with_filter::<QConvProblem>(
        "proptest",
        QConvProblemParams::default(),
        compatible_conv_q,
    );
    unit.get_sub_mut("max_pool").add_arbitrary_with_filter::<MaxPoolProblem>(
        "proptest",
        MaxPoolProblemParams::default(),
        compatible_max_pool,
    );
    unit.get_sub_mut("sum_pool").add_arbitrary_with_filter::<SumPoolProblem>(
        "proptest",
        SumPoolProblemParams::default(),
        |sp| compatible_max_pool(&sp.pool),
    );

    infra::TestSuite::default().with("onnx", onnx).with("unit", unit)
}

fn ignore_onnx(t: &[String]) -> bool {
    r#"
test_averagepool_2d_ceil
test_averagepool_2d_pads_count_include_pad
test_averagepool_2d_precomputed_pads_count_include_pad
test_averagepool_2d_same_lower
test_averagepool_3d_dilations_large_count_include_pad_is_0_ceil_mode_is_True
test_averagepool_3d_dilations_large_count_include_pad_is_1_ceil_mode_is_True
test_cast_STRING_to_FLOAT
test_castlike_STRING_to_FLOAT_expanded
test_constantlike_ones_with_input
test_constantlike_threes_with_shape_and_dtype
test_constantlike_zeros_without_input_dtype
test_gelu_default_1
test_gelu_default_1_expanded
test_gelu_default_2
test_gelu_default_2_expanded
test_dequantizelinear
test_dropout_random
test_dynamicquantizelinear
test_dynamicquantizelinear_max_adjusted
test_dynamicquantizelinear_min_adjusted
test_if
test_gemm_broadcast
test_gemm_nobroadcast
test_maxpool_2d_ceil
test_maxpool_2d_same_lower
test_maxpool_3d_dilations_use_ref_impl_large
test_maxpool_with_argmax_2d_precomputed_pads
test_maxpool_with_argmax_2d_precomputed_strides
test_mod_broadcast
test_mod_int64_fmod
test_mod_mixed_sign_float16
test_mod_mixed_sign_float32
test_mod_mixed_sign_float64
test_mod_mixed_sign_int16
test_mod_mixed_sign_int32
test_mod_mixed_sign_int64
test_mod_mixed_sign_int8
test_mod_uint16
test_mod_uint32
test_mod_uint64
test_mod_uint8
test_matmulinteger
test_nllloss_NCd1d2d3_none_no_weight_negative_ii_expanded
test_quantizelinear
test_qlinearmatmul_2D
test_qlinearmatmul_3D
test_reshape_reordered_dims
test_unsqueeze
"#
    .trim()
    .lines()
    .any(|s| t.last().unwrap() == s.trim())
}

/// Routing ops are MoE lowering products without NNEF serializers.
fn ignore_unit(t: &[String], tc: &dyn Test) -> bool {
    if let Some(gdn) = tc.downcast_ref::<GdnRecurrentProblem>()
        && gdn.sigmoid_beta
    {
        return true;
    }
    if ["q_flavours", "routed_linear", "routed_combine", "route_topk"].contains(&&*t[0]) {
        return true;
    }
    if let Some(qcp) = tc.downcast_ref::<QConvProblem>() {
        return !compatible_conv_q(qcp);
    }
    if let Some(mp) = tc.downcast_ref::<MaxPoolProblem>() {
        return !compatible_max_pool(mp);
    }
    false
}

fn compatible_conv_q(qcp: &QConvProblem) -> bool {
    qcp.qp.iter().all(|qp| qp.len() == 1)
}

/// The NNEF dumper bails on SameLower, as test_maxpool_2d_same_lower above shows.
fn compatible_max_pool(mp: &MaxPoolProblem) -> bool {
    mp.padding != PaddingSpec::SameLower
}
