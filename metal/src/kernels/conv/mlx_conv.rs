//! Implicit-GEMM 2D convolution via the ported MLX kernel (see mlx_conv.metal).
//!
//! Covers NHWC f16/f32 2D convolutions with a single group and an `OHWI`
//! kernel — the layout the kernel indexes directly. Everything else is left to
//! the direct kernel by `mlx_conv_supported`.

use crate::encoder::EncoderExt;
use crate::transform::is_metal_float;
use crate::{ConstantValues, LibraryName, MetalStream, Value};
use anyhow::ensure;
use metal::MTLSize;
use tract_core::internal::*;
use tract_core::ops::cnn::{Conv, KernelFormat};
use tract_gpu::tensor::DeviceTensor;

/// Mirror of MLX `MLXConvParams<2>` (steel/conv/params.h) — keep field order in sync.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct MlxConvParams2D {
    n: i32,
    c: i32,
    o: i32,
    i_s: [i32; 2],
    w_s: [i32; 2],
    o_s: [i32; 2],
    str: [i32; 2],
    pad: [i32; 2],
    kdil: [i32; 2],
    idil: [i32; 2],
    in_strides: [i64; 4],
    wt_strides: [i64; 4],
    out_strides: [i64; 4],
    groups: i32,
    flip: bool,
    /// Channels stored in the activation. `c` is the count the GEMM walks, and
    /// it is larger when the kernel was zero-padded instead of the activation.
    c_real: i32,
}

/// Mirror of MLX `ImplicitGemmConv2DParams`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct ImplicitGemmConv2DParams {
    m: i32,
    n: i32,
    k: i32,
    gemm_k_iterations: i32,
    inp_jump_w: i32,
    inp_jump_h: i32,
    inp_jump_c: i32,
    tiles_n: i32,
    tiles_m: i32,
    swizzle_log: i32,
}

/// Mirror of MLX `Conv2DGeneralJumpParams`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Conv2DGeneralJumpParams {
    f_wgt_jump_h: i32,
    f_wgt_jump_w: i32,
    f_out_jump_h: i32,
    f_out_jump_w: i32,
    adj_out_h: i32,
    adj_out_w: i32,
    adj_out_hw: i32,
    adj_implicit_m: i32,
}

/// Mirror of MLX `Conv2DGeneralBaseInfo`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Conv2DGeneralBaseInfo {
    weight_base: i32,
    weight_size: i32,
}

fn gcd(a: i32, b: i32) -> i32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

fn lcm(a: i32, b: i32) -> i32 {
    a / gcd(a, b) * b
}

/// Whether the ported kernel can take this convolution: NHWC f16/f32, one
/// group, rank-2 spatial, `OHWI` weights, no output padding tricks.
pub fn mlx_conv_eligible(op: &Conv, in_facts: &[&TypedFact]) -> bool {
    if op.group != 1 || op.quantized {
        return false;
    }
    if !is_metal_float(in_facts[0].datum_type) {
        return false;
    }
    if in_facts[0].datum_type != in_facts[1].datum_type {
        return false;
    }
    let Ok(shape) = op.pool_spec.data_format.shape(in_facts[0].shape.to_tvec()) else {
        return false;
    };
    if shape.hw_rank() != 2 || !op.pool_spec.data_format.c_is_last() {
        return false;
    }
    in_facts.iter().all(|f| f.shape.as_concrete().is_some())
}

fn conv_params(
    op: &Conv,
    input: &DeviceTensor,
    weights: &DeviceTensor,
    output: &DeviceTensor,
) -> TractResult<MlxConvParams2D> {
    let in_shape = op.pool_spec.data_format.shape(input.shape())?;
    let out_shape = op.pool_spec.data_format.shape(output.shape())?;
    ensure!(in_shape.hw_rank() == 2, "MLX conv is 2D only");
    let strides = op.pool_spec.strides();
    let dilations = op.pool_spec.dilations();
    let padding = op.pool_spec.computed_padding(in_shape.hw_dims());
    let to4 = |s: &[isize]| -> [i64; 4] { [s[0] as i64, s[1] as i64, s[2] as i64, s[3] as i64] };
    let input_c = *in_shape.c();
    // OHWI: the last axis is the input channels. A zero-padded kernel is wider
    // than the activation by exactly the implicit-GEMM alignment.
    let weight_c = weights.shape()[3];
    let aligned = if input_c <= 4 || input_c.is_multiple_of(16) {
        input_c
    } else {
        input_c.div_ceil(16) * 16
    };
    let (c, c_real) = if weight_c == aligned && aligned != input_c {
        (weight_c as i32, input_c as i32)
    } else {
        ensure!(
            weight_c == input_c,
            "MLX conv kernel has {weight_c} channels and the input has {input_c}"
        );
        let c = input_c as i32;
        (c, c)
    };
    Ok(MlxConvParams2D {
        n: *in_shape.n().unwrap_or(&1) as i32,
        c,
        o: *out_shape.c() as i32,
        i_s: [in_shape.hw_dims()[0] as i32, in_shape.hw_dims()[1] as i32],
        w_s: [weights.shape()[1] as i32, weights.shape()[2] as i32],
        o_s: [out_shape.hw_dims()[0] as i32, out_shape.hw_dims()[1] as i32],
        str: [strides[0] as i32, strides[1] as i32],
        pad: [padding[0].pad_before as i32, padding[1].pad_before as i32],
        kdil: [dilations[0] as i32, dilations[1] as i32],
        idil: [1, 1],
        in_strides: to4(input.strides()),
        wt_strides: to4(weights.strides()),
        out_strides: to4(output.strides()),
        groups: 1,
        flip: false,
        c_real,
    })
}

fn mlx_tname(dt: DatumType) -> TractResult<&'static str> {
    match dt {
        DatumType::F32 => Ok("float32"),
        DatumType::F16 => Ok("float16"),
        DatumType::BF16 => Ok("bfloat16"),
        _ => bail!("MLX conv: F32/F16/BF16 only, got {dt:?}"),
    }
}

/// `out[N, oH, oW, O] = conv(in[N, iH, iW, C], wt[O, kH, kW, C])`, picking the
/// kernel mlx picks: the specialized implicit GEMM when the channels allow it
/// (see mlx_conv_implicit.metal), the general one otherwise.
pub fn dispatch_mlx_conv_2d(
    stream: &MetalStream,
    op: &Conv,
    input: &DeviceTensor,
    weights: &DeviceTensor,
    output: &DeviceTensor,
) -> TractResult<()> {
    let conv_params = conv_params(op, input, weights, output)?;
    let (c, o) = (conv_params.c, conv_params.o);
    if (c <= 4 || c % 16 == 0) && (o <= 16 || o % 16 == 0) {
        dispatch_implicit_conv_2d(stream, &conv_params, input, weights, output)
    } else {
        dispatch_general_conv_2d(stream, &conv_params, input, weights, output)
    }
}

/// Mirrors mlx `implicit_gemm_conv_2D_gpu`.
fn dispatch_implicit_conv_2d(
    stream: &MetalStream,
    conv_params: &MlxConvParams2D,
    input: &DeviceTensor,
    weights: &DeviceTensor,
    output: &DeviceTensor,
) -> TractResult<()> {
    let p = conv_params;
    let implicit_m = p.n * p.o_s[0] * p.o_s[1];
    let implicit_n = p.o;
    let implicit_k = p.w_s[0] * p.w_s[1] * p.c;
    let (mut wm, mut wn) = (2i32, 2i32);
    let bm = if implicit_m >= 8192 && p.c >= 64 { 64 } else { 32 };
    let mut bn = if bm == 64 || implicit_n >= 64 { 64 } else { 32 };
    let bk = 16i32;
    if implicit_n <= 16 {
        bn = 8;
        wm = 4;
        wn = 1;
    }
    let ceil_div = |a: i32, b: i32| (a + b - 1) / b;
    let tn = ceil_div(implicit_n, bn);
    let tm = ceil_div(implicit_m, bm);
    let mut gemm_k_iterations = p.w_s[0] * p.w_s[1] * ceil_div(p.c, bk);
    let n_channel_specialization = if p.c <= 2 {
        gemm_k_iterations = ceil_div(implicit_k, bk);
        p.c
    } else if p.c <= 4 {
        gemm_k_iterations = ceil_div(p.w_s[0] * p.w_s[1] * 4, bk);
        p.c
    } else {
        0
    };
    let small_filter = n_channel_specialization == 0 && p.w_s[0] <= 16 && p.w_s[1] <= 16;
    let ijw = p.in_strides[2] as i32 * p.kdil[1];
    let ijh = p.in_strides[1] as i32 * p.kdil[0];
    let gemm_params = ImplicitGemmConv2DParams {
        m: implicit_m,
        n: implicit_n,
        k: implicit_k,
        gemm_k_iterations,
        inp_jump_w: ijw,
        inp_jump_h: ijh - (p.w_s[1] - 1) * ijw,
        inp_jump_c: bk - (p.w_s[0] - 1) * ijh - (p.w_s[1] - 1) * ijw,
        tiles_n: tn,
        tiles_m: tm,
        swizzle_log: 0,
    };
    let channel = if n_channel_specialization == 0 {
        "l".to_string()
    } else {
        n_channel_specialization.to_string()
    };
    let tail = if p.c_real < p.c {
        ensure!(
            n_channel_specialization == 0,
            "folded channel pad needs the general implicit GEMM"
        );
        "_tail"
    } else {
        ""
    };
    let name = format!(
        "implicit_gemm_conv_2d_{}_bm{bm}_bn{bn}_bk{bk}_wm{wm}_wn{wn}_channel_{channel}_filter_{}{tail}",
        mlx_tname(input.datum_type())?,
        if small_filter { "s" } else { "l" }
    );
    let pipeline = stream.load_pipeline(LibraryName::MlxConvImplicit, &name)?;
    stream.retain_tensor(input);
    stream.retain_tensor(weights);
    stream.retain_tensor(output);
    stream.command_buffer().encode(|encoder| {
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_metal_tensor(0, input, metal::MTLResourceUsage::Read);
        encoder.set_metal_tensor(1, weights, metal::MTLResourceUsage::Read);
        encoder.set_metal_tensor(2, output, metal::MTLResourceUsage::Write);
        encoder.set_slice(3, std::slice::from_ref(conv_params));
        encoder.set_slice(4, std::slice::from_ref(&gemm_params));
        encoder.dispatch_thread_groups(
            MTLSize { width: tn as _, height: tm as _, depth: 1 },
            MTLSize { width: 32, height: wn as _, depth: wm as _ },
        );
    });
    Ok(())
}

/// Mirrors mlx `implicit_gemm_conv_2D_general_gpu`.
fn dispatch_general_conv_2d(
    stream: &MetalStream,
    conv_params: &MlxConvParams2D,
    input: &DeviceTensor,
    weights: &DeviceTensor,
    output: &DeviceTensor,
) -> TractResult<()> {
    let conv_params = *conv_params;
    let tname = mlx_tname(input.datum_type())?;
    let MlxConvParams2D { n, c, o, o_s, w_s, str, pad, kdil, idil, .. } = conv_params;
    let ceil_div = |a: i32, b: i32| (a + b - 1) / b;
    let implicit_m = n * o_s[0] * o_s[1];
    let implicit_n = o;
    let (wm, wn) = (2i32, 2i32);

    let f_wgt_jump_h = lcm(idil[0], kdil[0]) / kdil[0];
    let f_wgt_jump_w = lcm(idil[1], kdil[1]) / kdil[1];
    let f_out_jump_h = lcm(idil[0], str[0]) / str[0];
    let f_out_jump_w = lcm(idil[1], str[1]) / str[1];
    let adj_out_h = ceil_div(o_s[0], f_out_jump_h);
    let adj_out_w = ceil_div(o_s[1], f_out_jump_w);
    let adj_out_hw = adj_out_h * adj_out_w;
    let adj_implicit_m = n * adj_out_hw;
    let jump_params = Conv2DGeneralJumpParams {
        f_wgt_jump_h,
        f_wgt_jump_w,
        f_out_jump_h,
        f_out_jump_w,
        adj_out_h,
        adj_out_w,
        adj_out_hw,
        adj_implicit_m,
    };

    let base_of = |jumps: i32, stride: i32, pad: i32, ws: i32, kdil: i32, wgt_jump: i32| {
        (0..jumps)
            .map(|i| {
                let mut loop_pos = i * stride - pad;
                let mut base = 0;
                while base < ws && loop_pos % idil[0] != 0 {
                    base += 1;
                    loop_pos += kdil;
                }
                Conv2DGeneralBaseInfo {
                    weight_base: base,
                    weight_size: (ws - base + wgt_jump - 1) / wgt_jump,
                }
            })
            .collect::<Vec<_>>()
    };
    let base_h = base_of(f_out_jump_h, str[0], pad[0], w_s[0], kdil[0], f_wgt_jump_h);
    let base_w = base_of(f_out_jump_w, str[1], pad[1], w_s[1], kdil[1], f_wgt_jump_w);

    let bm = if adj_implicit_m >= 8192 && c >= 64 { 64 } else { 32 };
    let bn = if bm == 64 && implicit_n >= 64 { 64 } else { 32 };
    let bk = 16i32;
    let tn = ceil_div(implicit_n, bn);
    let tm = ceil_div(adj_implicit_m, bm);
    let swizzle_log = 0i32;
    let align_c = c % bk == 0;

    let ijw = conv_params.in_strides[2] as i32 * kdil[1];
    let ijh = conv_params.in_strides[1] as i32 * kdil[0];
    let gemm_params = ImplicitGemmConv2DParams {
        m: implicit_m,
        n: implicit_n,
        k: w_s[0] * w_s[1] * c,
        gemm_k_iterations: ceil_div(c, bk),
        inp_jump_w: ijw,
        inp_jump_h: ijh - (w_s[1] - 1) * ijw,
        inp_jump_c: bk - (w_s[0] - 1) * ijh - (w_s[1] - 1) * ijw,
        tiles_n: tn,
        tiles_m: tm,
        swizzle_log,
    };

    let name = format!("implicit_gemm_conv_2d_general_{tname}_bm{bm}_bn{bn}_bk{bk}_wm{wm}_wn{wn}");
    let constants = Some(ConstantValues::new(vec![(200, Value::Bool(align_c))]));
    let pipeline = stream.load_pipeline_with_constants(LibraryName::MlxConv, &name, constants)?;

    stream.retain_tensor(input);
    stream.retain_tensor(weights);
    stream.retain_tensor(output);

    let command_buffer = stream.command_buffer();
    command_buffer.encode(|encoder| {
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_metal_tensor(0, input, metal::MTLResourceUsage::Read);
        encoder.set_metal_tensor(1, weights, metal::MTLResourceUsage::Read);
        encoder.set_metal_tensor(2, output, metal::MTLResourceUsage::Write);
        encoder.set_slice(3, std::slice::from_ref(&conv_params));
        encoder.set_slice(4, std::slice::from_ref(&gemm_params));
        encoder.set_slice(5, std::slice::from_ref(&jump_params));
        encoder.set_slice(6, &base_h);
        encoder.set_slice(7, &base_w);
        let tile = 1 << swizzle_log;
        let grid = MTLSize {
            width: (tn * tile) as _,
            height: ceil_div(tm, tile) as _,
            depth: (f_out_jump_h * f_out_jump_w) as _,
        };
        let group = MTLSize { width: 32, height: wn as _, depth: wm as _ };
        encoder.dispatch_thread_groups(grid, group);
    });
    Ok(())
}

/// Runtime counterpart of `mlx_conv_supported`, checked against the device
/// tensors actually being dispatched.
pub fn mlx_conv_dispatchable(op: &Conv, input: &DeviceTensor, weights: &DeviceTensor) -> bool {
    if op.group != 1 || op.quantized || op.kernel_fmt != KernelFormat::OHWI {
        return false;
    }
    if !is_metal_float(input.datum_type()) || input.datum_type() != weights.datum_type() {
        return false;
    }
    if !op.pool_spec.data_format.c_is_last() || input.rank() != 4 || weights.rank() != 4 {
        return false;
    }
    let natural = |t: &DeviceTensor| {
        let mut s = 1isize;
        t.shape().iter().rev().zip(t.strides().iter().rev()).all(|(&d, &st)| {
            let ok = st == s;
            s *= d as isize;
            ok
        })
    };
    natural(input) && natural(weights)
}

/// Whether the ported depthwise kernel can take this convolution: one channel
/// per group in and out, kernel up to 7×7, stride up to 2, and a channel count
/// the kernel's 8-wide threadgroup covers exactly. Activations are NHWC.
pub fn mlx_depthwise_eligible(op: &Conv, in_facts: &[&TypedFact]) -> bool {
    if op.quantized || op.group < 2 {
        return false;
    }
    let (c, o) = (op.pool_spec.input_channels, op.pool_spec.output_channels);
    if c != o || op.group != c || !c.is_multiple_of(8) {
        return false;
    }
    if !is_metal_float(in_facts[0].datum_type) || in_facts[0].datum_type != in_facts[1].datum_type {
        return false;
    }
    if !op.pool_spec.data_format.c_is_last() || in_facts[0].rank() != 4 {
        return false;
    }
    let k = op.pool_spec.kernel_shape.as_slice();
    if k.len() != 2 || k.iter().any(|&x| x > 7) {
        return false;
    }
    if op.pool_spec.strides().iter().any(|&s| s > 2) {
        return false;
    }
    let dilations = op.pool_spec.dilations();
    if dilations.contains(&0) {
        return false;
    }
    if dilations.iter().any(|&d| d != 1)
        && !dilated_depthwise_tile_fits(k, &op.pool_spec.strides(), &dilations)
    {
        return false;
    }
    in_facts.iter().all(|f| f.shape.as_concrete().is_some())
}

/// The dilated kernel reuses the depthwise threadgroup array. Its window is
/// `(tile - 1) * stride + (kernel - 1) * dilation + 1`, and the array is 14 by 22.
fn dilated_depthwise_tile_fits(kernel: &[usize], strides: &[usize], dilations: &[usize]) -> bool {
    let span = |tile: usize, stride: usize, k: usize, dil: usize| {
        (tile - 1).saturating_mul(stride) + (k - 1).saturating_mul(dil) + 1
    };
    let span_h = span(4, strides[0], kernel[0], dilations[0]);
    let span_w = span(8, strides[1], kernel[1], dilations[1]);
    span_h <= 14 && span_w <= 22
}

/// Runtime counterpart of `mlx_depthwise_eligible`.
pub fn mlx_depthwise_dispatchable(op: &Conv, input: &DeviceTensor, weights: &DeviceTensor) -> bool {
    let c = op.pool_spec.input_channels;
    !op.quantized
        && op.group == c
        && op.pool_spec.output_channels == c
        && c.is_multiple_of(8)
        && op.kernel_fmt == KernelFormat::OIHW
        && is_metal_float(input.datum_type())
        && input.datum_type() == weights.datum_type()
        && op.pool_spec.data_format.c_is_last()
        && input.rank() == 4
        && weights.rank() == 4
        && op.pool_spec.kernel_shape.iter().all(|&k| k <= 7)
        && op.pool_spec.dilations().iter().all(|&d| d >= 1)
        && op.pool_spec.strides().iter().all(|&s| s <= 2)
        && (op.pool_spec.dilations().iter().all(|&d| d == 1)
            || dilated_depthwise_tile_fits(
                op.pool_spec.kernel_shape.as_slice(),
                &op.pool_spec.strides(),
                &op.pool_spec.dilations(),
            ))
}

/// Depthwise `out[N, oH, oW, C] = conv(in[N, iH, iW, C], wt[C, kH, kW, 1])`,
/// mirroring mlx `depthwise_conv_2D_gpu`.
pub fn dispatch_mlx_depthwise_conv_2d(
    stream: &MetalStream,
    op: &Conv,
    input: &DeviceTensor,
    weights: &DeviceTensor,
    output: &DeviceTensor,
) -> TractResult<()> {
    let dt = input.datum_type();
    let tname = match dt {
        DatumType::F32 => "float32",
        DatumType::F16 => "float16",
        DatumType::BF16 => "bfloat16",
        _ => bail!("MLX depthwise conv: F32/F16/BF16 only, got {dt:?}"),
    };
    let in_shape = op.pool_spec.data_format.shape(input.shape())?;
    let out_shape = op.pool_spec.data_format.shape(output.shape())?;
    let n = *in_shape.n().unwrap_or(&1) as i32;
    let c = *in_shape.c() as i32;
    let i_s = [in_shape.hw_dims()[0] as i32, in_shape.hw_dims()[1] as i32];
    let o_s = [out_shape.hw_dims()[0] as i32, out_shape.hw_dims()[1] as i32];
    // tract hands depthwise kernels over as OIHW [C, 1, kH, kW], which is the
    // same bytes as the [C, kH, kW, 1] the kernel indexes.
    let w_s = [weights.shape()[2] as i32, weights.shape()[3] as i32];
    let strides = op.pool_spec.strides();
    let str = [strides[0] as i32, strides[1] as i32];
    let dilations = op.pool_spec.dilations();
    let kdil = [dilations[0] as i32, dilations[1] as i32];
    let dilated = kdil != [1, 1];
    if dilated
        && !dilated_depthwise_tile_fits(
            &[w_s[0] as usize, w_s[1] as usize],
            &[strides[0], strides[1]],
            &[dilations[0], dilations[1]],
        )
    {
        bail!("MLX dilated depthwise window does not fit the threadgroup tile");
    }
    let padding = op.pool_spec.computed_padding(in_shape.hw_dims());
    let pad = [padding[0].pad_before as i32, padding[1].pad_before as i32];

    let to4 = |s: &[isize]| -> [i64; 4] { [s[0] as i64, s[1] as i64, s[2] as i64, s[3] as i64] };
    let wt_strides = [(w_s[0] * w_s[1]) as i64, w_s[1] as i64, 1, 1];
    let conv_params = MlxConvParams2D {
        n,
        c,
        o: c,
        i_s,
        w_s,
        o_s,
        str,
        pad,
        kdil,
        idil: [1, 1],
        in_strides: to4(input.strides()),
        wt_strides,
        out_strides: to4(output.strides()),
        groups: c,
        flip: false,
        c_real: c,
    };

    let (tc, tw, th) = (8i32, 8i32, 4i32);
    let mut constant_values = vec![
        (0, Value::I32(w_s[0])),   // ker_h
        (1, Value::I32(w_s[1])),   // ker_w
        (10, Value::I32(str[0])),  // str_h
        (11, Value::I32(str[1])),  // str_w
        (100, Value::I32(th)),     // tgp_h
        (101, Value::I32(tw)),     // tgp_w
        (200, Value::Bool(false)), // do_flip
    ];
    if dilated {
        constant_values.push((20, Value::I32(kdil[0])));
        constant_values.push((21, Value::I32(kdil[1])));
    }
    let constants = Some(ConstantValues::new(constant_values));
    let name = if dilated {
        format!("depthwise_conv_2d_dilated_{tname}")
    } else {
        format!("depthwise_conv_2d_{tname}")
    };
    let pipeline = stream.load_pipeline_with_constants(LibraryName::MlxConvDw, &name, constants)?;

    stream.retain_tensor(input);
    stream.retain_tensor(weights);
    stream.retain_tensor(output);

    let command_buffer = stream.command_buffer();
    command_buffer.encode(|encoder| {
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_metal_tensor(0, input, metal::MTLResourceUsage::Read);
        encoder.set_metal_tensor(1, weights, metal::MTLResourceUsage::Read);
        encoder.set_metal_tensor(2, output, metal::MTLResourceUsage::Write);
        encoder.set_slice(3, std::slice::from_ref(&conv_params));
        let ceil_div = |a: i32, b: i32| (a + b - 1) / b;
        let grid = MTLSize {
            width: (c / tc) as _,
            height: ceil_div(o_s[1], tw) as _,
            depth: (ceil_div(o_s[0], th) * n) as _,
        };
        let group = MTLSize { width: tc as _, height: tw as _, depth: th as _ };
        encoder.dispatch_thread_groups(grid, group);
    });
    Ok(())
}
