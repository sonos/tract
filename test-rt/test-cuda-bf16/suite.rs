use infra::Test;
use suite_unit::bin_einsum::{BinEinsumProblem, BinEinsumProblemParams};
use suite_unit::sdpa::SdpaProblem;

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
    unit.ignore_case(&ignore_unit);

    unit.get_sub_mut("bin_einsum").add_arbitrary::<BinEinsumProblem>(
        "proptest",
        BinEinsumProblemParams {
            force_unique_non_trivial_m_n: true,
            max_dims: 6,
            ..BinEinsumProblemParams::default()
        },
    );

    infra::TestSuite::default().with("onnx", onnx).with("unit", unit)
}

fn ignore_unit(t: &[String], case: &dyn Test) -> bool {
    if let Some(sdpap) = case.downcast_ref::<SdpaProblem<f32>>() {
        return !matches!(sdpap.k.shape().last().unwrap(), 64 | 80 | 96 | 112 | 128 | 256);
    }
    let (Some(section), Some(unit)) = (t.first(), t.last()) else { return false };
    // Routing scores require f32 ordering.
    if ["q_flavours", "routed_linear", "routed_combine", "route_topk"].contains(&&**section) {
        return true;
    }
    // bf16 rounding of a 256-wide Mamba2 state, compounded over the steps, passes the CPU
    // suite's SuperApproximate but not VeryApproximate.
    if section == "mamba2_recurrent" && unit == "state_256_f32" {
        return true;
    }
    // f16 cases mix f16 inputs with the f32 ones the bf16 translation rewrites.
    if section == "gdn_recurrent" && unit.ends_with("_f16") {
        return true;
    }
    // Exact comparisons on integers past 256, which bf16 can not hold.
    (section == "topk" && (unit.starts_with("row_") || unit == "consumed_outputs"))
        || (section == "sdpa" && unit == "proptest_f32")
}

/// The CUDA runtime declines small SDPA head dims and broadcast GEMM batches; the rest are
/// bf16 limits shared with the CPU runtime.
fn ignore_onnx(t: &[String]) -> bool {
    if matches!(t, [suite, op, case] if suite == "generated" && op == "selu"
        && matches!(case.as_str(), "opset_1" | "opset_6"))
    {
        return true;
    }
    let name = t.last().unwrap();
    let cuda_unsupported = r#"
    test_slice_start_out_of_bounds
    test_nllloss_NCd1d2d3d4d5_mean_weight_expanded
    test_nllloss_NCd1d2d3d4d5_none_no_weight_expanded
    test_tril_zero
    test_triu_zero
    test_matmul_bcast
    "#;
    cuda_unsupported.trim().lines().any(|s| name == s.trim())
        || name.starts_with("test_attention_")
        // Fft, Stft and the LSTM cell take f16 or f32 only.
        || name.starts_with("test_dft")
        || name.starts_with("test_stft")
        || name.starts_with("test_lstm_")
        // Inputs 1 apart around 10000 collapse to one bf16 value; tan amplifies the input
        // rounding near pi/2.
        || name.starts_with("test_logsoftmax_large_number")
        || name.starts_with("test_softmax_large_number")
        || name == "test_tan"
        // pow amplifies the input rounding past the f32-side tolerance; the requantized u8 of
        // qlinearmatmul moves by one when its f32 scale goes through bf16.
        || name == "test_pow"
        || name.starts_with("test_qlinearmatmul_")
}
