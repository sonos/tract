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
