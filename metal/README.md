# tract-metal

## Asynchronous device outputs

Prepare with `TRACT_METAL_KEEP_OUTPUTS_ON_DEVICE=true` through `RunOptions` to
require GPU operators and keep plain outputs in owned device storage. Output
allocations are excluded from the reusable arena; views and state-owned buffers
are copied on the GPU when needed. Host operators and host output boundaries are
rejected during preparation. The default output policy is unchanged.

With the Rust facade's `unstable-metal` feature, `Runnable::run_metal` and
`State::run_metal` return a `metal::Run` containing output handles and their
completion. These methods require a direct plan running on the calling thread.
`Run::outputs` only exposes device handles and metadata; `Run::to_host` explicitly
waits and returns host-readable tensors. Before consuming outputs on a different
Tract stream, call `Run::enqueue_wait` or `Run::into_inputs` there. External queues
can start with `run.completion().command_buffer(queue)` to insert a GPU dependency.
Keep external backing owners alive until their consuming command buffer completes.

## Pipeline warmup

`Runnable::compile_metal_pipelines(inputs)` compiles the pipelines reached for
these input shapes without encoding GPU dispatches. Prepare a stateless direct
plan with device outputs first. Explicit recurrent inputs are supported; hidden
operator state is rejected. Warmup drains earlier work on the calling thread,
uses a disposable state, and returns no dry-run outputs. Errors and unwinding
restore ordinary dispatch. Warmup does not initialize recurrent inputs, compile
unvisited shape-dependent paths, or populate a state's retained arena.

## Profiling

`Runnable::profile_metal(inputs)` runs a direct device-output plan with a fresh
state, waits for it, and returns its owned outputs plus per-node CPU evaluation
and GPU timestamp durations. It restores ordinary execution after errors and
unwinding. The GPU counters bracket separate compute passes per dispatch;
this instrumentation changes scheduling and is not a normal latency measurement.
A device without stage-boundary counters returns an error.

The `metal_profile` public-facade example reports separate warmed, uninstrumented
encode and completion latency distributions, then takes one instrumented node
profile. It accepts static f16/f32 models, keeps device outputs and a state's
arena, and feeds `rNi` inputs from matching `rNo` outputs. Initial image upload
and ingest are outside the measured model run. A completion wait ends each
iteration, so the latency distribution is serialized. A separate bounded batch
queues turns without waiting for each current turn and reports completed masks
per second. Both measurements exclude initial image ingest and texture export.

```sh
cargo run --release -p tract --example metal_profile --no-default-features \
  --features unstable-metal,flate2 -- model.nnef.tgz 50
```

An optional third argument is a JSON map of prepare knobs. RVM must first be
specialized to its image size and constant downsample ratio; use the CLI's
`--constantize`, `--set`, and `--pass set-declutter dump --nnef` for that step.

## Launch tape

Prepare with `TRACT_METAL_LAUNCH_TAPE=true` and device outputs to enable capture
for a stateless f16/f32 plan. The first run is ordinary, the second consecutive
run on the same input shapes records, and later runs replay the captured compute
commands in one pass instead of evaluating the graph. Inputs are copied into
private GPU storage and returned outputs into fresh GPU storage; caller-owned
inputs and older outputs are not overwritten. Explicit recurrent inputs remain
ordinary input tensors and must be fed back in the model's input order.

A tape belongs to one runnable and calling thread. Changing input shapes replaces
it; dead runnable entries are reaped on later tape access or stream drop. Hidden
operator state is not wrapped. Explicit symbol/seating changes use ordinary state
execution. Unsupported native encoder access refuses capture and keeps normal
execution. Warmup and scoped profiling bypass capture and replay. A tape retains
input, output and intermediate storage per active runnable per thread, so memory
use increases; a long-idle thread can retain a dead runnable's tape until its next
access. `metal::launch_tape_stats()` reports successful captures/replays and capture
refusals on the current thread. A fallback run is not evidence of replay speed.

```sh
cargo run --release -p tract --example metal_profile --no-default-features \
  --features unstable-metal,flate2 -- model.nnef.tgz 50 \
  '{"TRACT_METAL_LAUNCH_TAPE":"true"}'
```

## Texture ingest

The Rust `unstable-metal` facade exposes `metal::tensor_from_texture` for
non-sRGB `RGBA8Unorm` and `BGRA8Unorm` 2D textures created on `metal::device()`.
It queues one GPU pass producing owned RGB storage in NCHW or NHWC order,
with batch one and f16 or f32 elements. Alpha is ignored. Normalization is
`(rgb / 255 - mean) / std`, computed in f32 before casting to the chosen type.
The input size is preserved; there is no implicit resize or color-space transform.

`metal::tensor_from_rgba8_normalized` accepts tightly packed CPU RGBA8 bytes,
uploads them once, and uses the same GPU normalization without a CPU float tensor.
Both functions queue work on the calling thread. Pass the resulting tensor to
`run_metal` on that thread, or call `metal::submit` and enqueue its completion on
the consumer thread before using it. Order external texture producers before
ingest; retain CVPixelBuffer/IOSurface or other external backing owners until the
consuming completion, including when the native texture handle is dropped.

## Mask texture export

`metal::Run::write_mask(index, texture, layout)` inserts the producer's GPU
dependency on the calling thread, queues export, and returns an export completion.
The selected owned output must be a dense f16/f32, batch-one, single-channel
NCHW or NHWC mask. The caller supplies an equally sized shader-writable
`R8Unorm` or `RGBA8Unorm` texture on `metal::device()`. Values clamp to [0, 1];
RGBA repeats the mask in RGB and sets alpha to one. No resize is implicit.

Use the export completion's `command_buffer(queue)` to order an external GPU
consumer. Retain external texture backing owners until that consumer completes.
A successful GPU wait does not replace checking the producer completion for errors.
`Run::write_mask` works across threads without a host wait. Older submissions may
still apply the stream's bounded in-flight backpressure.

The public-facade example accepts a static NCHW f32 RGB-to-mask NNEF model, runs
sixteen texture-backed frames, hands off to an external queue, and compares the
final quantized texture with a CPU reference after explicit completion:

```sh
cargo run -p tract --example metal_texture_mask --no-default-features \
  --features unstable-metal,flate2 -- model.nnef.tgz
```

## Coverage checks

Metal permits CPU fallback by default. To reject prepared graphs that pass device
activations to an in-graph host consumer, set the prepare knob
`TRACT_METAL_DISALLOW_MID_GRAPH_READBACKS=true`. Through the Rust facade, pass
`RunOptions::new().knob("TRACT_METAL_DISALLOW_MID_GRAPH_READBACKS", "true")`
to `Runtime::prepare_with_options`.

For example, the CLI can check and export the prepared graph without running it:

```sh
TRACT_METAL_DISALLOW_MID_GRAPH_READBACKS=true tract model.nnef.tgz --metal dump --audit-json
```

The backend also exposes `uncovered_ops`, `mid_graph_readbacks`, and
`ensure_metal_coverage` for prepared `TypedModel` graphs. Host-only prologues and
terminal output synchronization are allowed by the strict check. Passing it does
not establish that output handling avoids host materialization or CPU waits.

## Updating Metal Flash Attention library

```
git clone https://github.com/philipturner/metal-flash-attention.git
cd metal-flash-attention

# for iOS
swift build.swift --platform iOS --xcode-path /Applications/Xcode.app
cp build/lib/libMetalFlashAttention.metallib path/to/tract/metal/src/kernels/libMetalFlashAttention-ios.metallib

# for MacOS
swift build.swift --platform macOS --xcode-path /Applications/Xcode.app
cp build/lib/libMetalFlashAttention.metallib path/to/tract/metal/src/kernels/libMetalFlashAttention-macos.metallib
```
