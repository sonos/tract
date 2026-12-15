use tract_linalg::dyn_quant::DynQuantGemm;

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
    let mut seed = 0x9e3779b97f4a7c15u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    for (m, k, n) in shapes {
        let w: Vec<i8> = (0..m * k).map(|_| (rnd() * 254.0 - 127.0) as i8).collect();
        let scale: Vec<f32> = (0..m).map(|_| 0.01 + rnd() * 0.01).collect();
        let bias: Vec<f32> = (0..m).map(|_| rnd() - 0.5).collect();
        let x: Vec<f32> = (0..k * n).map(|_| rnd() * 8.0 - 4.0).collect();
        let mut gemm = DynQuantGemm::new(&w, m, k, scale, Some(bias)).unwrap();
        if std::env::var("DQ_OFFSET").is_ok() {
            gemm = gemm.with_offset((0..m).map(|_| rnd() - 0.5).collect()).unwrap();
        }
        let macs = (m * k * n) as f64;
        println!("m={m} k={k} n={n} kernel={}", gemm.kernel_name());
        for (name, ns) in gemm.time_phases(&x, n, iters).unwrap() {
            println!("  {name:<58} {:>10.0} ns  {:>7.1} GMAC/s", ns, macs / ns);
        }
    }
}
