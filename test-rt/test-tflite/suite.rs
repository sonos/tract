use infra::Test;
use regex::Regex;
use suite_unit::bin_einsum::{BinEinsumProblem, BinEinsumProblemParams};
use suite_unit::conv_f32::{ConvProblem, ConvProblemParams};
use suite_unit::conv_q::{QConvProblem, QConvProblemParams};
use suite_unit::max_pool::{MaxPoolProblem, MaxPoolProblemParams};
use suite_unit::move_axis::MoveAxisProblem;
use suite_unit::reduce_arg::ReduceArgProblem;
use suite_unit::reduce_arg::ReduceArgProblemParams;
use suite_unit::topk::TopkProblem;
use tract_core::internal::*;
use tract_core::ops::cnn::PaddingSpec;
use tract_core::ops::nn::Reducer;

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
    onnx.skip(&skip_onnx);

    let mut unit = suite_unit::suite().unwrap().clone();
    unit.ignore_case(&ignore_unit);
    let cv = ConvProblemParams {
        no_group: true,
        no_dilations: true,
        geo_rank: Some(1..3),
        ..ConvProblemParams::default()
    };
    unit.get_sub_mut("conv_f32").add_arbitrary::<ConvProblem>("proptest", cv.clone());
    unit.get_sub_mut("conv_q").add_arbitrary_with_filter::<QConvProblem>(
        "proptest",
        QConvProblemParams { conv: cv, tflite_rules: true, ..QConvProblemParams::default() },
        compatible_conv_q,
    );
    unit.get_sub_mut("max_pool").add_arbitrary_with_filter::<MaxPoolProblem>(
        "proptest",
        MaxPoolProblemParams::default(),
        compatible_max_pool,
    );
    unit.get_sub_mut("move_axis").add_arbitrary_with_filter::<MoveAxisProblem>(
        "proptest",
        (),
        compatible_move_axis,
    );
    unit.get_sub_mut("reduce_arg").add_arbitrary::<ReduceArgProblem>(
        "proptest",
        ReduceArgProblemParams { no_nan: true, no_last: true },
    );

    let einsum_params = BinEinsumProblemParams { max_dims: 4, ..BinEinsumProblemParams::default() };
    unit.get_sub_mut("bin_einsum")
        .add_arbitrary::<BinEinsumProblem>("proptest", einsum_params.clone());
    infra::TestSuite::default().with("onnx", onnx).with("unit", unit)
}

fn patterns(s: &str) -> Vec<Regex> {
    s.trim()
        .lines()
        .map(|s| s.split_once('#').map(|(left, _)| left).unwrap_or(s).trim())
        .filter(|s| !s.is_empty())
        .map(|pat| Regex::new(pat).unwrap())
        .collect()
}

fn ignore_onnx(t: &[String]) -> bool {
    let name = t.last().unwrap();
    let included = patterns(
        "
        _conv_
        Conv1d
        Conv2d

        test_averagepool_2d
        test_maxpool_2d

        squeeze
        _transpose_
        test_concat
        test_flatten
        test_reshape
        test_slice
        test_split
        test_tile_precomputed
        test_edge_pad
        test_gathernd

        test_where
        test_less
        test_greater
        test_equal
        test_not

        test_add
        test_mul
        test_sub
        test_div
        test_and
        test_or

        test_reduce
        # tflite resamples by the ratio of the sizes it carries, with neither a
        # cubic kernel, an antialias filter, a roi nor an aspect-ratio policy
        test_resize_upsample_scales_linear
        test_resize_upsample_scales_nearest$
        test_softmax

        test_abs
        test_neg
        test_ceil
        test_exp
        test_floor
        test_log
        test_reciprocal
        test_square
        test_sqrt
        test_rsqrt

        test_cos
        test_sin
        # lol, no tan :)

        test_clip
        test_batchnorm
        test_hardswish
        test_leakyrelu
        test_prelu
        test_relu
        test_selu
        test_sigmoid
        test_tanh
        test_thresholdrelu
        ",
    );
    let excluded = patterns(
        "
            test_slice_start_out_of_bounds
            test_Conv1d_groups
            test_Conv2d_groups
            test_Conv1d_depthwise_with_multiplier
            test_Conv2d_depthwise_with_multiplier
            test_Conv2d_groups_thnn
            test_reshape_allowzero_reordered
            test_split_zero_size
            test_gathernd_example_int32_batch_dim1  # tflite has no batch_dims
            test_mul_uint8
            test_div_uint8
            test_reduce_log_sum_exp.*           # tflite does not support f64 reducers 🤷
            pool_2d_ceil
            pool_2d_dilations                   # tflite pools have no dilation
            pool_2d_pads
            pool_2d_precomputed_pads_count_include_pad
            pool_2d_same_lower
            test_cosh.*
            test_sinh.*

            # tflite has no kernel for these element types. The 8-bit
            # comparisons and int16 add/sub abort the runtime, see skip_onnx.
            test_(add|sub|mul|div)_uint(16|32|64)
            test_mul_int16
            test_div_int16
            test_div_int8
            test_div_int32_trunc
            test_(equal|greater|less)(_equal)?_(int16|uint16|uint32|uint64)(_expanded)?$
            test_equal_string

            # the CausalConvWithState decomposition reaches ops the tflite
            # writer cannot express
            test_causal_conv_with_state_b1_c1_degenerate_expanded
            test_causal_conv_with_state_basic_expanded
            test_causal_conv_with_state_fp16_expanded
            test_causal_conv_with_state_kernel_size_one_expanded
            test_causal_conv_with_state_short_input_no_past_state_expanded
            test_causal_conv_with_state_silu_expanded
            test_causal_conv_with_state_silu_fp16_expanded
            test_causal_conv_with_state_silu_with_past_state_expanded
            test_causal_conv_with_state_swish_alias_expanded
            test_causal_conv_with_state_with_bias_expanded

            test_attention_3d_transpose_verification$   # an Attention case, not a transpose one
            test_reduce_sum_empty_axes_input_noop$
            test_resize_upsample_scales_linear_half_pixel_symmetric
            ",
    );
    !included.iter().any(|pat| pat.is_match(name)) || excluded.iter().any(|pat| pat.is_match(name))
}

// We must *never* run these, even in --ignored mode, as they trigger buggy aborts in tflite runtime!
fn skip_onnx(t: &[String]) -> bool {
    let name = t.last().unwrap();
    let excluded = "
            test_clip_default_int8_max_expanded
            test_clip_default_int8_min_expanded
            test_BatchNorm3d_eval
            test_BatchNorm3d_momentum_eval
            test_PReLU_3d

            test_add_int16
            test_sub_int16
            test_equal_int8
            test_equal_uint8
            test_greater_int8
            test_greater_uint8
            test_greater_equal_int8
            test_greater_equal_int8_expanded
            test_greater_equal_uint8
            test_greater_equal_uint8_expanded
            test_less_int8
            test_less_uint8
            test_less_equal_int8
            test_less_equal_int8_expanded
            test_less_equal_uint8
            test_less_equal_uint8_expanded
            ";
    excluded.split_whitespace().any(|s| s == name)
}

fn ignore_unit(t: &[String], case: &dyn Test) -> bool {
    #[allow(clippy::collapsible_if)]
    if let Some(cp) = case.downcast_ref::<ConvProblem>() {
        if !compatible_conv_f32(cp) {
            return true;
        }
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
    #[allow(clippy::collapsible_if)]
    if let Some(ma) = case.downcast_ref::<MoveAxisProblem>() {
        if !compatible_move_axis(ma) {
            return true;
        }
    }

    #[allow(clippy::collapsible_if)]
    if let Some(ra) = case.downcast_ref::<ReduceArgProblem>() {
        if !compatible_reduce_arg(ra) {
            return true;
        }
    }

    #[allow(clippy::collapsible_if)]
    if let Some(tp) = case.downcast_ref::<TopkProblem>() {
        if !compatible_topk(tp) {
            return true;
        }
    }

    if (t[0] == "bin_einsum" || t[0] == "topk") && t[1] == "proptest" {
        return true;
    }

    // The multiples of a TILE are written as constants.
    if t[0] == "tile" && t[1].starts_with("symbolic") {
        return true;
    }

    [
        "apply_rope",
        "binary",
        "causal_conv1d_update",
        "clamped_swiglu",
        "conv_f16",
        "cumsum",
        "decoder_gate",
        "deconv",
        "diag_gather",
        "elmwise",
        "gather_elements",
        "gdn_recurrent",
        "gelu_approximate",
        "gelu_exact",
        "group_norm",
        "layer_norm",
        "mamba2_recurrent",
        "q_flavours",
        "q_binary",
        "q_elmwise",
        "matmul_q40",
        "matmul_q20t",
        "moe_ffn",
        "nan_replace",
        "resize",
        "rms_norm",
        "rotate_half",
        "route_topk",
        "routed_combine",
        "routed_linear",
        "scaled_masked_softmax",
        "sdpa",
        "silu",
        "sum_pool",
    ]
    .contains(&&*t[0])
}

fn compatible_conv_f32(qcp: &ConvProblem) -> bool {
    qcp.group == 1
        && (qcp.kernel.ndim() == 4 || qcp.kernel.ndim() == 3)
        && qcp.dilations.iter().all(|d| *d == 1)
}

/// What `pool_2d_options` can express: 2D, VALID or SAME (upper), and a batch axis, since
/// the rewriter moves NCHW to NHWC but nothing adds a missing N. It drops a dilation
/// silently rather than refusing it.
fn compatible_max_pool(mp: &MaxPoolProblem) -> bool {
    mp.data_format.has_n()
        && mp.kernel_shape.len() == 2
        && mp.dilations.iter().all(|d| *d == 1)
        && (mp.padding == PaddingSpec::Valid || mp.padding == PaddingSpec::SameUpper)
}

/// tflite's TRANSPOSE has no FLOAT16 kernel and stops at rank 5.
fn compatible_move_axis(ma: &MoveAxisProblem) -> bool {
    ma.dt != DatumType::F16 && ma.input_shape.len() <= 5
}

fn compatible_conv_q(qcp: &QConvProblem) -> bool {
    if qcp.group != 1 {
        return false;
    }
    let idt = qcp.data.datum_type();
    let kdt = qcp.kernel.datum_type();
    let odt = qcp.raw_output_dt;
    if odt != idt.unquantized() {
        return false;
    }

    // all u8 and per-layer
    if idt.unquantized() == u8::datum_type()
        && kdt.unquantized() == u8::datum_type()
        && qcp.qp.iter().all(|qp| qp.is_uniform())
    {
        return true;
    }
    // all i8 and no zero_point
    if idt.unquantized() == i8::datum_type()
        && kdt.unquantized() == i8::datum_type()
        && qcp.qp[0].is_zero().unwrap()
        && qcp.qp[2].is_zero().unwrap()
        && qcp.qp[4].is_zero().unwrap()
    {
        return true;
    }
    false
}

/// What TOPK_V2 can express: the largest entries along the last axis, on a type its
/// kernel has. Its comparator gives no defined order to NaN. The writer has no NEG, which
/// the consumed-outputs case feeds the values into.
fn compatible_topk(tp: &TopkProblem) -> bool {
    tp.largest
        && !tp.consumed
        && tp.axis + 1 == tp.input.ndim()
        && tp.dt == DatumType::F32
        && !tp.input.iter().any(|x| x.is_nan())
}

fn compatible_reduce_arg(ra: &ReduceArgProblem) -> bool {
    !matches!(ra.reducer, Reducer::ArgMax(true) | Reducer::ArgMin(true))
        && !ra.input.iter().any(|x| x.is_nan())
}
