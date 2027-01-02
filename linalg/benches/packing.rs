//! Activation packing with inline and four-worker executors, from small to bandwidth-sized inputs.
//! Compare revisions with `cargo bench -p tract-linalg --features multithread-mm --bench packing`
//! and Criterion's `--save-baseline` / `--baseline` options.

use std::hint::black_box;
use std::time::Duration;

use criterion::*;
use tract_data::internal::*;
use tract_linalg::multithread::{Executor, multithread_tract_scope};
use tract_linalg::pack::PackedFormat;
use tract_linalg::pack::PackedI8K4;

fn packing(c: &mut Criterion) {
    for (k, mn) in [(64, 600), (128, 1024), (288, 21609), (256, 65536)] {
        let mut group = c.benchmark_group(format!("packing/{k}x{mn}"));
        group.throughput(Throughput::Bytes((k * mn * 4) as u64));
        let format = PackedFormat::new(DatumType::F32, 8, 16);
        for (layout, shape, k_axis, mn_axis) in [("mn", [k, mn], 0, 1), ("k", [mn, k], 1, 0)] {
            let input = Tensor::from_shape(&shape, &vec![1f32; k * mn]).unwrap();
            for nth in [1, 4] {
                let executor = Executor::multithread(nth);
                group.bench_function(format!("{layout}/t{nth}"), |b| {
                    multithread_tract_scope(executor.clone(), || {
                        b.iter(|| {
                            black_box(
                                format.pack_tensor_view(&input.view(), k_axis, mn_axis).unwrap(),
                            )
                        });
                    });
                });
            }
        }
        group.finish();
    }
}

fn packing_i8k4(c: &mut Criterion) {
    let format = PackedI8K4::new(8);
    for (k, mn) in [(768, 512), (3072, 512), (4096, 2048)] {
        let mut group = c.benchmark_group(format!("packing_i8k4/{k}x{mn}"));
        group.throughput(Throughput::Bytes((k * mn) as u64));
        for (layout, shape, k_axis, mn_axis) in [("mn", [k, mn], 0, 1), ("k", [mn, k], 1, 0)] {
            let input = Tensor::from_shape(&shape, &vec![1i8; k * mn]).unwrap();
            for nth in [1, 4] {
                let executor = Executor::multithread(nth);
                group.bench_function(format!("{layout}/t{nth}"), |b| {
                    multithread_tract_scope(executor.clone(), || {
                        b.iter(|| {
                            black_box(format.pack_view(&input.view(), k_axis, mn_axis).unwrap())
                        });
                    });
                });
            }
        }
        group.finish();
    }
}

criterion_group! {
    name = benches;
    config = Criterion::default().sample_size(30)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(1));
    targets = packing, packing_i8k4
}
criterion_main!(benches);
