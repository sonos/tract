# Metal release profiling baseline

Apple M1 Pro, macOS 26.7.3. Release profile with LTO, debug information disabled, stripped symbols. Three process batches per case, five actual warmup turns followed by 50 measured turns per batch. The table gives the median of batch medians. Each measured turn waits for its completion; these are serialized model latencies, not throughput or end-to-end video latency. Initial image ingest and mask texture export are excluded. Explicit recurrent outputs feed the next turn.

| Model | Encode p50 (ms) | Completion latency p50 (ms) | Median batch p95 (ms) |
|---|---:|---:|---:|
| mediapipe_selfie_landscape | 0.493 | 2.913 | 3.743 |
| mediapipe_selfie_256 | 0.544 | 3.536 | 4.743 |
| pp_humanseg_v2 | 0.917 | 5.540 | 6.561 |
| modnet_webcam | 1.226 | 40.455 | 43.271 |
| rvm-720p-r0.4 | 1.378 | 40.200 | 41.852 |
| rvm-720p-r0.25 | 1.343 | 22.577 | 24.151 |

Per-node GPU counters were collected separately after each latency batch, with a fresh state and a separate compute pass per encode callback. A callback may contain multiple launches, so counter sample counts are not exact kernel counts. Instrumentation changes scheduling: do not subtract these durations from normal latency or use their sum as an end-to-end time.

| Model | Leading profiled operator families |
|---|---|
| mediapipe_selfie_landscape | MetalAdd, MetalMppGemm, MetalMax |
| mediapipe_selfie_256 | MetalAdd, MetalMax, MetalMppGemm |
| pp_humanseg_v2 | MetalConv, MetalMppGemm, MetalAdd |
| modnet_webcam | MetalConv, MetalMax, MetalMin |
| rvm-720p-r0.4 | MetalConv, MetalMax, MetalAdd |
| rvm-720p-r0.25 | MetalConv, MetalAdd, MetalMax |

The RVM and MODNet profiles are led by convolutions. Launch tape targets host graph evaluation and command binding; it leaves kernel arithmetic unchanged and should not be presented as a replacement for convolution optimization. This baseline does not meet the roadmap’s RVM latency targets.

The reproducible public facade runner is:

```sh
cargo run --release -p tract --example metal_profile --no-default-features \
  --features unstable-metal,flate2 -- model.nnef.tgz 50
```

RVM was specialized with the CLI: bind `src` to `[1,3,720,1280]` f32, recurrent inputs to f16 shapes for the selected ratio, constantize `downsample_ratio`, bind `H`, `W`, `resize` and `resize_0`, then export at `--pass set-declutter dump --nnef`. Ratios 0.4 and 0.25 use downsampled dimensions 288×512 and 180×320. The source archive’s name contains fp16, but its RGB input and mask output are f32; the model’s declared internal and recurrent types were preserved.

Measured binary SHA-256: `b4daf22ba4b5b01184cb6a351be54fad0637f882cfb07dd779c92fa3a02d5eb1`.

These results use deterministic input pixels and are a performance baseline, not a moving-video accuracy test or a controlled wgpu comparison.

## Inactive recording comparison

The capture infrastructure was compared with the saved pre-recorder binary, with recording inactive in both. Three paired batches of 50 turns per case, alternating process order on the middle batch. Values are medians of batch medians. These differences are not a speedup or a guarantee of zero overhead.

| Model | Encode before / after (ms) | Latency before / after (ms) | Latency change |
|---|---:|---:|---:|
| mediapipe_selfie_landscape | 0.537 / 0.526 | 2.754 / 2.815 | +2.2% |
| mediapipe_selfie_256 | 0.525 / 0.513 | 3.413 / 3.527 | +3.3% |
| pp_humanseg_v2 | 0.897 / 0.952 | 5.355 / 5.475 | +2.2% |
| modnet_webcam | 1.246 / 1.176 | 40.026 / 39.317 | -1.8% |
| rvm-720p-r0.4 | 1.434 / 1.512 | 39.762 / 41.267 | +3.8% |
| rvm-720p-r0.25 | 1.329 / 1.353 | 22.906 / 23.308 | +1.8% |

Kernel arithmetic and dispatch parameters are unchanged when capture is inactive. The measured latency differences range from −1.8% to +3.8%; the new recording checks have not demonstrated a steady-state gain. Capture is plumbing for opt-in replay, whose before/after measurement is a separate step.

## Opt-in launch tape comparison

Three paired process batches per case, 50 serialized latency samples and a separate 50-turn queued throughput batch. Five ordinary warmup turns precede measurement. Process order is reversed for the middle batch. Values below are medians of batch medians; throughput is the median of measured completed batches, not the reciprocal of latency. Ingest, texture export and compositing are excluded.

| Model | Encode off / on (ms) | Latency off / on (ms) | Latency improvement | Masks/s off / on |
|---|---:|---:|---:|---:|
| mediapipe_selfie_landscape | 0.528 / 0.155 | 2.890 / 2.420 | 16.3% | 526.9 / 522.7 |
| mediapipe_selfie_256 | 0.575 / 0.168 | 3.576 / 3.055 | 14.6% | 385.0 / 374.1 |
| pp_humanseg_v2 | 0.902 / 0.191 | 5.474 / 4.612 | 15.7% | 243.4 / 249.7 |
| modnet_webcam | 1.305 / 0.330 | 39.832 / 37.118 | 6.8% | 27.6 / 27.5 |
| rvm-720p-r0.4 | 1.454 / 0.430 | 39.518 / 38.927 | 1.5% | 27.4 / 26.7 |
| rvm-720p-r0.25 | 1.365 / 0.435 | 23.264 / 21.727 | 6.6% | 49.9 / 50.1 |

Tape reduced serialized latency and host encoding, but queued throughput stayed approximately flat (small gains or regressions by model). It remains opt-in. These results do not establish superiority over wgpu, nor do they meet the RVM roadmap latency targets.

Each real model case also passed eight verification frames with exact host-visible tensor equality between taped and ordinary Metal execution. RVM verification feeds all four recurrent outputs back on both paths. Eighteen facade tests cover f16/f32 layouts, shape replacement, per-thread isolation, retained recurrent outputs, warmup/profile bypass, and replay returning while its GPU producer is blocked. Ten MLX GEMM/GEMV tests passed after changing scalar uniform bindings to typed snapshots.
