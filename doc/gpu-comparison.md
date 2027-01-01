# Native Metal and WGPU model comparison

On an Apple device, build one release executable containing both runtimes:

```sh
cargo build -p tract --release --example gpu_compare --features unstable-metal,unstable-wgpu-async
target/release/examples/gpu_compare metal model.nnef.tgz 50 '{}'
target/release/examples/gpu_compare wgpu model.nnef.tgz 50 '{}'
```

Use the same static NNEF archive for both invocations. The example preserves its
input shapes and dtypes. It uploads the same host values before timing: the
first input is `128 / 255`, and the remaining inputs are zero. Inputs named
`r1i`, for example, receive the previous `r1o` output. Outputs remain on the GPU;
each run rejects a host-materialized output. Both plans reject mid-graph
readbacks. Native WGPU terminal lazy-host wrappers retain their device storage.

Each process prepares and precompiles a fresh runnable. After five warmup
turns, it measures one GPU-completed turn at a time, then separately measures
a queued batch of completed turns. The backends apply their own submission
and memory-budget policies. Throughput is not the reciprocal of p50 latency.
JSON includes every latency sample, adapter identity, enabled WGPU features,
shapes, dtypes, recurrence count and timing scope.

Repeat both invocations, reverse their order between repeats, and stop builds
and other GPU workloads during measurement. Measure tape separately:

```sh
target/release/examples/gpu_compare metal model.nnef.tgz 50 '{"TRACT_METAL_LAUNCH_TAPE":"true"}'
target/release/examples/gpu_compare wgpu model.nnef.tgz 50 '{"TRACT_WGPU_LAUNCH_TAPE":"true"}'
```

An optional final directory argument saves raw outputs from fresh runs at
frames one and eight, after the timed loops. Snapshot metadata names the
outputs, dtypes and shapes. Compare these bytes numerically across backends;
their presence alone does not establish numerical equivalence. They use a
constant synthetic input, so they do not replace real-video quality testing.

This is a native model-only comparison. On macOS, WGPU generally also uses
Metal; inspect the recorded adapter. It does not measure browser/Dawn overhead,
per-frame ingest, mask texture export, compositing, or cold first-effect
latency. Precompile durations are reported for diagnostics, with the current
driver cache state, and are not controlled cold-start measurements.

Pass `--profile` instead of an output directory to collect GPU counters after
the ordinary timing loops:

```sh
target/release/examples/gpu_compare metal model.nnef.tgz 50 '{}' --profile
target/release/examples/gpu_compare wgpu model.nnef.tgz 50 '{}' --profile
```

The `gpu_profile` field includes graph node identities, descriptions, input
edges, tensor shapes and dtypes, host evaluation times, and per-node GPU time.
WGPU also reports the ordered kernel labels. Both use fresh direct-plan
states with the explicit recurrent inputs left by the ordinary timing loops;
the profile bypasses a launch-tape wrapper. WGPU requires timestamp support
and fewer than 2048 dispatches per profile.

Each timestamped dispatch has its own compute pass, which changes scheduling.
Use these counters for attribution and the separate ordinary loops for
latency and throughput acceptance. Host time around a node includes any
blocking submission or GPU wait. In particular, native WGPU terminal lazy-host
wrappers wait for their producers while retaining the tensors on device, so
the `encode` field is host wall time around `State::run`, not pure CPU encoding.
