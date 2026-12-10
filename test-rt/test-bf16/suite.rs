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

fn ignore_unit(t: &[String], case: &dyn Test) -> bool {
    if let Some(gdn) = case.downcast_ref::<GdnRecurrentProblem>()
        && gdn.sigmoid_beta
    {
        return true;
    }
    // f16 cases mix f16 inputs with the f32 ones the bf16 translation rewrites.
    if t[0] == "gdn_recurrent" && t.last().unwrap().ends_with("_f16") {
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
    let (Some(section), Some(unit)) = (t.first(), t.last()) else { return false };
    // Routing scores require f32 ordering and the routing ops have no NNEF serializers.
    if ["q_flavours", "routed_linear", "routed_combine", "route_topk"].contains(&&**section) {
        return true;
    }
    // Exact comparisons on integers past 256, which bf16 can not hold.
    section == "topk" && (unit.starts_with("row_") || unit == "consumed_outputs")
}

fn ignore_onnx(t: &[String]) -> bool {
    // Generated selu cases ask for a 1e-6 tolerance.
    if matches!(t, [suite, op, case] if suite == "generated" && op == "selu"
        && matches!(case.as_str(), "opset_1" | "opset_6"))
    {
        return true;
    }
    let name = t.last().unwrap();
    // The NNEF dumper has no serializer or bails for these, whatever the float type.
    let nnef_unsupported = r#"
test_averagepool_2d_ceil
test_averagepool_2d_same_lower
test_averagepool_3d_dilations_large_count_include_pad_is_0_ceil_mode_is_True
test_averagepool_3d_dilations_large_count_include_pad_is_1_ceil_mode_is_True
test_dequantizelinear
test_dynamicquantizelinear
test_dynamicquantizelinear_max_adjusted
test_dynamicquantizelinear_min_adjusted
test_if
test_maxpool_2d_ceil
test_maxpool_2d_same_lower
test_maxpool_3d_dilations_use_ref_impl_large
test_maxpool_with_argmax_2d_precomputed_pads
test_maxpool_with_argmax_2d_precomputed_strides
test_quantizelinear
"#;
    nnef_unsupported.trim().lines().any(|s| name == s.trim())
        || name.starts_with("test_mod_")
        // Fft, Stft and the LSTM cell take f16 or f32 only.
        || name.starts_with("test_dft")
        || name.starts_with("test_stft")
        || name.starts_with("test_lstm_")
        // Inputs 1 apart around 10000 collapse to one bf16 value; tan amplifies the input
        // rounding near pi/2.
        || name.starts_with("test_logsoftmax_large_number")
        || name.starts_with("test_softmax_large_number")
        || name == "test_tan"
}

fn compatible_conv_q(qcp: &QConvProblem) -> bool {
    qcp.qp.iter().all(|t| t.len() == 1)
}

/// nnef_bf16 goes through the NNEF dumper, which bails on SameLower.
fn compatible_max_pool(mp: &MaxPoolProblem) -> bool {
    mp.padding != PaddingSpec::SameLower
}
