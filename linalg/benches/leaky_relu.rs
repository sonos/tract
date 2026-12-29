use criterion::*;
use tract_data::prelude::*;

use tract_linalg::element_wise::ElementWiseKer;

fn leaky_relu_f16(c: &mut Criterion) {
    let mut group = c.benchmark_group("leaky_relu_f16");
    group.throughput(Throughput::Elements(1024));
    let mut input = Tensor::zero_aligned::<f16>(&[1024], 16).unwrap();
    let mut input = input.try_as_plain_ram_mut().unwrap();
    let input = input.as_slice_mut::<f16>().unwrap();
    let alpha = f16::from_f32(0.1);
    group.bench_function("rust", |b| b.iter(|| rust_fp16(input, alpha)));
    group.bench_function("linalg", |b| b.iter(|| linalg16(input, alpha)));
    if tract_linalg::arm64::has_fp16() {
        // SAFETY: both run fp16 instructions, which this host has.
        group.bench_function("rust_with_f16", |b| {
            b.iter(|| unsafe { rust_with_fp16(input, alpha) })
        });
        group.bench_function("linalg-asm", |b| {
            b.iter(|| unsafe {
                tract_linalg::arm64::arm64fp16_leaky_relu_f16_16n::run(input, alpha)
            })
        });
    }
}

#[inline(never)]
fn rust_fp16(input: &mut [f16], alpha: f16) {
    for x in input {
        *x = if *x > f16::ZERO { *x } else { *x * alpha }
    }
}

#[target_feature(enable = "fp16")]
#[inline(never)]
unsafe fn rust_with_fp16(input: &mut [f16], alpha: f16) {
    for x in input {
        *x = if *x > f16::ZERO { *x } else { *x * alpha }
    }
}

#[inline(never)]
fn linalg16(input: &mut [f16], alpha: f16) {
    tract_linalg::routines::LEAKY_RELU_F16.ew().run_with_params(input, alpha);
}

fn leaky_relu_f32(c: &mut Criterion) {
    let mut group = c.benchmark_group("leaky_relu_f32");
    group.throughput(Throughput::Elements(1024));
    let mut input = Tensor::zero_aligned::<f32>(&[1024], 16).unwrap();
    let mut input = input.try_as_plain_ram_mut().unwrap();
    let input = input.as_slice_mut::<f32>().unwrap();
    let alpha = 0.1f32;
    group.bench_function("rust", |b| b.iter(|| rust_fp32(input, alpha)));
    group.bench_function("linalg", |b| b.iter(|| linalg32(input, alpha)));
    group.bench_function("linalg-asm", |b| {
        // SAFETY: NEON is part of every aarch64 host.
        b.iter(|| unsafe { tract_linalg::arm64::arm64simd_leaky_relu_f32_8n::run(input, alpha) })
    });
}

#[inline(never)]
fn rust_fp32(input: &mut [f32], alpha: f32) {
    for x in input {
        *x = if *x > 0.0 { *x } else { *x * alpha }
    }
}

#[inline(never)]
fn linalg32(input: &mut [f32], alpha: f32) {
    tract_linalg::routines::LEAKY_RELU_F32.ew().run_with_params(input, alpha);
}

criterion_group!(benches, leaky_relu_f32, leaky_relu_f16);
criterion_main!(benches);
