//! Microbenchmark: legacy MMM-based DQL vs the lean fused SDOT path.
//! Usage: lean_dq_bench m k n [m k n ...]  (env: ITERS, DQ_F16, DQ_OFFSET, DQ_HEAD)
use tract_data::prelude::f16;
use tract_linalg::dyn_quant::lean::LeanStore;
use tract_linalg::dyn_quant::{DynQuantElem, DynQuantGemm, MatrixLayout, PostAct, PostBin, PostOp};

fn run<T: DynQuantElem + LeanStore>(m: usize, k: usize, n: usize, iters: usize) {
    let mut seed = 0x9e3779b97f4a7c15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    let w: Vec<i8> = (0..m * k).map(|_| (rnd() * 254.0 - 127.0) as i8).collect();
    let scale: Vec<f32> = (0..m).map(|_| 0.01 + rnd() * 0.01).collect();
    let bias: Vec<f32> = (0..m).map(|_| rnd() - 0.5).collect();
    let xf: Vec<f32> = (0..k * n).map(|_| rnd() * 8.0 - 4.0).collect();
    let xl = MatrixLayout { row_stride: n, col_stride: 1 };
    let yl = MatrixLayout { row_stride: n, col_stride: 1 };
    let mut gemm_legacy =
        DynQuantGemm::new(&w, m, k, scale.clone(), Some(bias.clone())).unwrap().with_lean(false);
    let mut gemm_lean =
        DynQuantGemm::new(&w, m, k, scale.clone(), Some(bias.clone())).unwrap().with_lean(true);

    if std::env::var("DQ_OFFSET").is_ok() {
        let off: Vec<f32> = (0..m).map(|_| rnd() - 0.5).collect();
        gemm_legacy = gemm_legacy.with_offset(off.clone()).unwrap();
        gemm_lean = gemm_lean.with_offset(off).unwrap();
    }
    let x: Vec<T> = xf.iter().map(|&v| T::from_f32(v)).collect();
    let dtn = if std::mem::size_of::<T>() == 2 { "f16" } else { "f32" };
    let macs = (m * k * n) as f64;
    println!("{{SHAPE m={m} k={k} n={n} dt={dtn} macs={} }}", macs);

    // correctness: legacy vs lean, plain and HardSwish, plus Add epilogue
    for (name, post_kind) in [("plain", 0u8), ("hs", 1), ("add", 2), ("hs_add", 3)] {
        let mut yl_out = vec![T::from_f32(0.0); m * n];
        let mut ye_out = vec![T::from_f32(0.0); m * n];
        let other: Vec<T> = (0..m * n).map(|i| T::from_f32((i % 97) as f32 / 50.0 - 0.9)).collect();
        let post = PostOp::<T> {
            row_scale: None,
            row_shift: None,
            act: if post_kind == 1 || post_kind == 3 { PostAct::HardSwish } else { PostAct::None },
            bin: if post_kind == 2 || post_kind == 3 { PostBin::Add } else { PostBin::None },
            other: if post_kind == 2 || post_kind == 3 { Some(&other) } else { None },
        };
        let mut s1 = Default::default();
        let mut s2 = Default::default();
        gemm_legacy.run_with_post(&mut s1, &x, xl, n, &mut yl_out, yl, &post).unwrap();
        gemm_lean.run_with_post(&mut s2, &x, xl, n, &mut ye_out, yl, &post).unwrap();
        let mut bad = 0usize;
        let mut maxd = 0f32;
        for (a, b) in yl_out.iter().zip(ye_out.iter()) {
            let (fa, fb) = (a.to_f32(), b.to_f32());
            if fa.to_bits() != fb.to_bits() && !(fa.is_nan() && fb.is_nan()) {
                bad += 1;
                maxd = maxd.max((fa - fb).abs());
            }
        }
        println!("{{CHECK kind={name} diff={bad} maxd={maxd:.6e} }}");
    }

    let phases = gemm_legacy.time_phases(&x, xl, yl, n, iters).unwrap();
    let mut legacy_whole_ns = 0.0f64;
    for (name, ns) in &phases {
        if name == "whole run" {
            legacy_whole_ns = *ns;
        }
        println!("{{LEGACY phase=\"{name}\" ns={ns:.0} gmac_s={:.2} }}", macs / ns.max(1.0));
    }
    let lph = gemm_lean.time_lean_phases(&x, xl, yl, n, iters).unwrap();
    let mut lean_whole = 0.0f64;
    let mut lean_pack = 0.0f64;
    for (name, ns) in &lph {
        if name == "whole run (lean)" {
            lean_whole = *ns;
        }
        if name == "range+quantise+pack (lean)" {
            lean_pack = *ns;
        }
        println!("{{LEAN phase=\"{name}\" ns={ns:.0} gmac_s={:.2} }}", macs / ns.max(1.0));
    }
    let gemm_ns = (lean_whole - lean_pack).max(1.0);
    println!(
        "{{SUMMARY legacy_ms={:.3} lean_ms={:.3} speedup={:.3} lean_gmac_s={:.2} gemm_gmac_s={:.2} }}",
        legacy_whole_ns / 1e6,
        lean_whole / 1e6,
        legacy_whole_ns / lean_whole.max(1.0),
        macs / lean_whole.max(1.0),
        macs / gemm_ns
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let iters: usize = std::env::var("ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(100);
    let shapes: Vec<(usize, usize, usize)> = if args.len() >= 3 {
        args.chunks_exact(3)
            .map(|c| (c[0].parse().unwrap(), c[1].parse().unwrap(), c[2].parse().unwrap()))
            .collect()
    } else {
        vec![(320, 160, 618), (160, 320, 618), (96, 48, 1854)]
    };
    let f16m = std::env::var("DQ_F16").is_ok();
    for (m, k, n) in shapes {
        if f16m {
            run::<f16>(m, k, n, iters);
        } else {
            run::<f32>(m, k, n, iters);
        }
    }
}
