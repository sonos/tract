use tract_data::prelude::f16;
use tract_linalg::dyn_quant::DynQuantElem;
use tract_linalg::dyn_quant::DynQuantGemm;
use tract_linalg::dyn_quant::MatrixLayout;
use tract_linalg::dyn_quant::lean::LeanStore;

fn run<T: DynQuantElem + LeanStore>(m: usize, k: usize, n: usize, head: bool, iters: usize) {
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
    let (xl, yl) = if head {
        (
            MatrixLayout { row_stride: 1, col_stride: k },
            MatrixLayout { row_stride: 1, col_stride: m },
        )
    } else {
        (
            MatrixLayout { row_stride: n, col_stride: 1 },
            MatrixLayout { row_stride: n, col_stride: 1 },
        )
    };
    let mut gemm = DynQuantGemm::new(&w, m, k, scale, Some(bias)).unwrap();
    if std::env::var("DQ_OFFSET").is_ok() {
        gemm = gemm.with_offset((0..m).map(|_| rnd() - 0.5).collect()).unwrap();
    }
    let macs = (m * k * n) as f64;
    let x: Vec<T> = xf.iter().map(|&v| T::from_f32(v)).collect();
    println!(
        "m={m} k={k} n={n} {} {} kernel={}",
        std::any::type_name::<T>().rsplit("::").next().unwrap(),
        if head { "head" } else { "row" },
        gemm.kernel_name()
    );
    for (name, ns) in gemm.time_phases(&x, xl, yl, n, iters).unwrap() {
        println!("  {name:<58} {:>10.0} ns  {:>7.1} GMAC/s", ns, macs / ns);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let iters: usize = std::env::var("ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
    let shapes: Vec<(usize, usize, usize)> = if args.len() >= 3 {
        args.chunks_exact(3)
            .map(|c| (c[0].parse().unwrap(), c[1].parse().unwrap(), c[2].parse().unwrap()))
            .collect()
    } else {
        vec![(320, 160, 618), (160, 320, 618), (96, 48, 1854)]
    };
    let f16 = std::env::var("DQ_F16").is_ok();
    let head = std::env::var("DQ_HEAD").is_ok();
    for (m, k, n) in shapes {
        if f16 {
            run::<f16>(m, k, n, head, iters);
        } else {
            run::<f32>(m, k, n, head, iters);
        }
    }
}
