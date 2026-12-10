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

#[allow(clippy::needless_update)]
fn mk_suite() -> infra::TestSuite {
    let mut onnx = suite_onnx::suite().clone();
    onnx.ignore(&ignore_onnx);
    let mut unit = suite_unit::suite().unwrap().clone();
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

/// Routing scores require f32 ordering and the routing ops have no NNEF serializers.
fn ignore_unit(t: &[String], case: &dyn Test) -> bool {
    if let Some(gdn) = case.downcast_ref::<GdnRecurrentProblem>()
        && gdn.sigmoid_beta
    {
        return true;
    }
    #[allow(clippy::collapsible_if)]
    if let Some(qcp) = case.downcast_ref::<QConvProblem>() {
        if !compatible_conv_q(qcp) {
            return true;
        }
    }
    #[allow(clippy::collapsible_if)]
    if let Some(mp) = case.downcast_ref::<MaxPoolProblem>() {
        if !compatible_max_pool(mp) {
            return true;
        }
    }

    let [section, unit] = t else { return false };
    // Reductions of 2-7k terms over integer ramps reach thousands: past 2048, f16 accumulation
    // drifts by whole units. These cases exercise the wgpu split-K path, not f16.
    if section == "conv_f32" && unit.starts_with("long_reduction_") {
        return true;
    }
    ["q_flavours", "routed_linear", "routed_combine", "route_topk"].contains(&&**section)
}

fn ignore_onnx(t: &[String]) -> bool {
    if matches!(t, [suite, op, case] if suite == "generated" && op == "selu"
        && matches!(case.as_str(), "opset_1" | "opset_6"))
    {
        return true;
    }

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
test_gemm_broadcast
test_gemm_nobroadcast
test_if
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
test_reduce_prod_default_axes_keepdims_example
test_reshape_reordered_dims
test_resize_upsample_scales_linear_align_corners
test_resize_downsample_scales_linear
test_unsqueeze
"#
    .trim()
    .lines()
    .any(|s| t.last().unwrap() == s.trim())
        || t.last().unwrap().starts_with("test_logsoftmax_large_number")
        || t.last().unwrap().starts_with("test_softmax_large_number")
        || t.last().unwrap().starts_with("test_resize")
}

fn compatible_conv_q(qcp: &QConvProblem) -> bool {
    qcp.qp.iter().all(|t| t.len() == 1)
}

/// nnef_f16 goes through the NNEF dumper, which bails on SameLower.
fn compatible_max_pool(mp: &MaxPoolProblem) -> bool {
    mp.padding != PaddingSpec::SameLower
}
