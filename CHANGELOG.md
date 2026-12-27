
# 0.22.x → 0.23 in a nutshell

- **`tract` facade is now the recommended public API.** Renamed from `tract-rs`; sole crate under semver, one curated surface (`Model`/`Runnable`/`State`/`Tensor`/`TDim` + `nnef()`/`onnx()`/`runtime_for_name`). `ndarray` removed from public types in favour of opt-in `impl_ndarray_interop!()`. Most other API renames in this release fall out of this consolidation (`Value`→`Tensor`, `concretize_symbols`→`set_symbols`, `default` runtime → `cpu`, …).
- **GPU is first-class.** `cuda` + `metal` `Runtime` impls with f16 conv + cuDNN, CUDA 13 (CUDA 12 dropped), automatic per-node CPU fallback when GPU rejects a shape; virtual `gpu` / `gpu-or-cpu` names for portable downstream code.
- **Supply-chain hardening.** ` Cargo.lock` tracked; CDX + SPDX SBOMs on release binaries plus PEP 770 SBOMs in wheels (`cargo-auditable` + GitHub attestations);

## Migrating from 0.22.x to 0.23

For normal usage we recommend adopting the **`tract` facade crate** (the public API at `api/rs`) instead of wiring `tract-core`, `tract-nnef`, `tract-onnx`, `tract-pulse`, `tract-cuda`, `tract-metal`, etc. directly. The facade exposes one stable surface — `nnef()`, `onnx()`, `runtime_for_name("cpu" | "gpu" | "gpu-or-cpu" | "cuda" | "metal" | ...)`, plus `Model`, `Runnable`, `State`, `Tensor`, `TDim`, and a `SetSymbols` transform builder — with all the backends curated behind it. `impl_ndarray_interop!()` (0.23.0-dev.5) keeps `ndarray` interop opt-in without leaking an `ndarray` version into the public API. Downstream code that pinned `tract-core` + `tract-onnx` directly can usually drop those deps in favour of `tract = "0.23"` and `use tract::prelude::*;`. Examples are now organised around this facade — see `examples/onnx-mobilenet-v2`, `examples/nnef-mobilenet-v2`, and `examples/causal_llm`.

# 0.23.13 - unreleased

### Errors instead of panics

- **A malformed model, input or argument returns an error instead of panicking.** This is not a policy change: tract has always meant to be panic-free for whatever a caller controls through the `tract` facade and the C and Python bindings. The rule is now written down (a panic a model file, an input or an argument can trigger is a bug; invariants tract establishes itself stay assertions), and the places that strayed from it are fixed. Loaders now validate what they read:
  - ONNX: axes from attributes and constant inputs are range-checked, Squeeze and Unsqueeze refuse repeated axes, Pad and opset-1 Slice check the lengths of their pads, starts and ends, and Pow refuses operands with no common type.
  - NNEF: negative values for unsigned arguments are refused (`concat` or `unstack` with `axis = -1` panicked), and so are out-of-range reshape, pad, conv, unstack and scan arguments and a `.dat` header with no payload.
  - TFLite: every index the file holds (tensors, buffers, operator codes, operator inputs and outputs) is bounds-checked; axes, pads, slices, strides and filter sizes are range-checked; unsupported paddings and constant types are reported. An omitted optional input (`-1`) is refused, except at the end of the input list.
  - The inference solver reports an unresolvable shape or value path as an error. <!-- #4050, open -->
- Facade: `input_name`, `output_name` and the input and output fact accessors with an out-of-range index, `Tensor::from_bytes` with a shape whose byte size overflows (and null pointers in the C `tract_tensor_from_bytes`), and a `FloatPrecision` transform between non-float types return errors.
- `TDim` sums of constants that would overflow `i64` stay unfolded, and evaluating them returns an error; they panicked in debug builds and wrapped to a wrong dimension in release.
- `tract-linalg`: `ElementWise::run`, `Reduce::run` and `MapReduce::run` return their result directly instead of a `TractResult` that could not fail. Max and Min reductions and f16 softmax resolve their kernels once per evaluation instead of once per output cell or row. <!-- #4051 and #4052, open -->

### CUDA

- **CUDA runs on Turing cards (compute capability 7.5: T4, RTX 20xx).** Creating a CUDA context failed there, as the flash attention kernels did not compile for sm_75; they now do, with plain loads and stores in place of `cp.async` and two m16n8k8 MMAs in place of each m16n8k16. bf16 kernels stay 8.0 and up. Nothing changes on 8.0 and later. (Contributed by HikmaAI.)

# 0.23.12 - 2026-12-18

**0.21.x reaches its end of life on 2027-03-31.** Until then it gets security fixes only, like 0.22.x; after that date it gets no more releases. Users of 0.21 should move to 0.23. See [SECURITY.md](SECURITY.md) for the supported lines.

### Security

- Fixes: Scan outputs are zero-initialized, so the slots of iterations skipped by `skip` no longer return uninitialized memory; a matmul whose operands do not fit its product, or that contracts over an empty axis, no longer reads past its packed operands; tree ensemble tables are validated when the ensemble is built; quantized element-wise ops and softmax refuse an output type of a different size; OneHot, and the LSTM and GRU epilogues, refuse operands of different datum types. (Contributed by Nandor Kracser.) 0.21.21 and 0.22.7 carry the same fixes, except the LSTM and GRU epilogue checks: those ops are new in 0.23.

### CNN layouts

- **One layout planner for every backend: the minimum cut.** CPU, CUDA, Metal and wgpu decide which convolutions run channels-last (NHWC) by a minimum cut over the cost of each layout and of the transposes between them, instead of a per-convolution vote that could not place a transpose where it is cheap. Declutter stays layout-neutral.
- Depthwise convolutions prefer NHWC from 64 channels instead of 128: PP-OCR's recognizer matches the all-NHWC layout on Apple M1, Cortex-A76 gains 7 to 10% on PP-HumanSeg, LP-XS and RVM (multi-thread), at a 3 to 5% cost on MobileNetV2 on Cortex-A76.
- `TRACT_CNN_LAYOUT=nhwc` (every depthwise convolution NHWC) and `nchw` (every convolution NCHW) force a layout whatever the transposes cost. **The `conv_nhwc` model transform is removed**: `TRACT_CNN_LAYOUT=nhwc` replaces it.

### ggml block formats

- **Q8_0, Q4_K, Q5_K and Q6_K weights run on every backend**: on the CPU through the arch matmul kernels (each native f32 and f16 packing gets an extractor from these formats, IQ2_S too) with fused matvecs in the x86 FMA and arm64 32x1 kernels, and a NEON Q4_K extractor into the Apple AMX packing; dedicated matmul and matvec kernels on CUDA and Metal; block-quant matmuls on wgpu. Q2_0_T gets fused matvecs on x86 and arm64.
- The `block_quant` transform quantizes to any of these formats: `block_quant(format: "Q4_K")`, one of Q4_0, Q8_0, Q4_K, Q5_K, Q6_K or IQ2_S (Q4_0 when left out).
- Fixes: a matmul with one of these weights failed codegen (contributed by Ckristian Zoli); CUDA gathers Q4_0 embeddings on the device, so a model with tied embedding and LM head holds the weight once.

### Core

- **f16 matmuls accumulate in f32 when evaluated.** `PrefixMatMul` and the generic EinSum evaluation summed f16 products in f16 (bf16 too, for the latter), losing about 1% relative precision at K = 512 and 8% at K = 4096; both now accumulate in f32 and round once. See [`doc/precision-policy.md`](doc/precision-policy.md), the numerical precision policy tract now follows.
- **ONNX LSTM runs as one `LstmSeq` op** instead of a Scan dispatching seven body nodes per timestep: the input-side product is taken once over the sequence, the recurrent weights packed once at codegen and the state repacked in place, like GruSeq. (Contributed by Ckristian Zoli.)
- **`Istft`**: inverse STFT with overlap-add, periodic Hann, sqrt-Hann and Vorbis windows, in NNEF (`tract_core_istft`) and pulsed along the frames axis. (Contributed by Ckristian Zoli.)
- A session's op states move to another session of the same plan: `SimpleState::export_state`, `import_state` and `reset_state` in `tract-core`, for GruSeq, Scan and the pulse ops. (Contributed by Ckristian Zoli.)
- **Host tensor buffers are reused within a run**: a plan run keeps the buffers its thread frees for its next allocations, by size class, below `TRACT_BUFFER_CACHE_MAX_BLOCK` (32 KiB; 0 disables it). `TRACT_BLOB_CACHE_BYTES` opts in to a process-wide cache of freed buffers of 256 KiB and more, which helps where the allocator returns large buffers to the system between runs at the cost of resident memory.
- EinSum, PrefixMatMul and Sdpa name their accumulation type `compute_dt` (formerly `operating_dt`, and `acc_datum_type` on Sdpa) and their output type `out_dt`, which may be left unspecified and inferred at lowering.

### bf16

- **bf16 runs end to end on the CPU, CUDA and Metal.** Models trained in bf16 (LLMs, DiTs, the ones that overflow in f16) load and run as declared, at half the memory of f32 and without requantization: native bf16 matmul kernels on x86 and arm64 CPUs, and the ops of transformer, diffusion, MoE and recurrent models on the device on CUDA and Metal, all accumulating in f32.
- **bf16 is a first-class float type.** `DatumType::BF16` loads from safetensors (`BF16`), ONNX (`BFLOAT16`) and NNEF (`.dat` item type 0x0100), and is exposed in the API, the C header and the Python bindings (0x62). Models declared in bf16 run in bf16 as declared; converting from or to f32 is an explicit `float_precision` transform. bf16 and f16 promote to f32, not to each other. See [`doc/bf16.md`](doc/bf16.md).
- **CUDA runs bf16 models on the device**, with f32 accumulation in matmuls, attention, norms, softmax and reductions: cuBLAS GEMMs and a bf16 matvec for decode-sized products, flash attention on the bf16 tensor cores (head dims 64, 80, 128 and 256; 40 and 160 unmasked), cuDNN convolutions, pools and group norm, and the element-wise, norm, softmax, rope and gather kernels. On a 5090, Mistral-Nemo 12B, Gemma-3 12B and Z-Image-Turbo run resident in bf16 within 1.2x of torch bf16, decode at torch speed or faster.
- **CPU bf16 matmul kernels**, accumulating in f32 and storing bf16 directly: AVX512_BF16 (`VDPBF16PS`) GEMM and GEMV on x86, BFDOT on arm64 cores with FEAT_BF16, BFMOPA on SME, SVE bf16, and the Apple AMX bf16 tile. Constant bf16 weights stay bf16, with no f32 copy; on x86 hosts without AVX512_BF16 they unpack to the f32 kernels one panel at a time. Element-wise, binary, reduce, softmax, convolution and deconvolution evaluate through their f32 implementation and round once to bf16.
- **Metal runs bf16 models on the device** on macOS 14 and later: MLX and MPP GEMM and GEMV, MLX attention, convolution, pooling, group norm, the fused RmsNorm, the element-wise, norm, rope and gather kernels, all with f32 accumulation. On an M4, bf16 matches f16 speed and outruns f32 on large GEMMs; the M1 has no bf16 hardware: it runs bf16 models correctly, large GEMMs at f32 speed.
- **MoE, Mamba-2, GDN and the causal conv update run bf16 on CUDA and Metal**, as do ClampedSwiGlu, resize, and CUDA's fused GEMM bias. wgpu does not take bf16 yet: a bf16 model falls back to the CPU there.
- **Transformer fusions accept bf16**: exporter-style decomposed attention is detected as Sdpa, split-half RoPE as ApplyRope, x·sigmoid(x) as SiLU, and the GPU RmsNorm rules fold the f32 upcast, the bf16 rounding, the scale and the residual add. CUDA folds the casts around an f32-table ApplyRope and replaces the NaN guard after the attention softmax on the device.
- `--save-outputs-npz` writes bf16 outputs widened to f32, and `--allow-float-casts` feeds bf16 inputs from f32 bundles.
- Fixes: CUDA's rotate_half ran one thread per block and failed past 65535 rows; a GEMM over an empty contraction left its output unwritten, and cuBLAS errors were dropped.

### GPU

- **CUDA's GDN recurrence runs a whole sequence in one launch**, its state in registers, and takes batch, grouped heads (GQA), widths up to 1024 and f32 inputs: on a 5090, a 512-token Qwen3.5-sized prefill takes 1.5 ms instead of 6 ms, and grouped models no longer fall back to the CPU. CUDA folds the beta sigmoid into the op, like Metal (`TRACT_GPU_DISABLE_GDN_BETA_SIGMOID`, formerly `TRACT_METAL_DISABLE_GDN_BETA_SIGMOID`).
- ClampedSwiGlu runs on the device on CUDA, and in f16 on Metal; the GDN recurrence and causal conv update take f32 on Metal, and the causal conv update on CUDA.
- CUDA: a direct kernel for channels-last depthwise convolutions instead of cuDNN's grouped call (about 30 us whatever the size); SiLU fused into the multiply it gates; flash attention for head dim 256 and on strided Q, K and V; unit spatial axes dropped from convolutions.
- Fix: CUDA accepted GDN widths other than 128 and failed at run time.

### WebGPU (wgpu)

- **Shaders compile in the background**: on native, each on a worker thread (`TRACT_DISABLE_WGPU_PARALLEL_COMPILE` turns it off), and only when a kernel first needs it instead of all at device open; `compile_pipelines` compiles a run's pipelines without running it, concurrently in a browser, so a page can do it while loading. (Contributed by Ckristian Zoli.)
- `TRACT_WGPU_LAUNCH_TAPE` records the launches of a stateless model's second run and replays them from the third on, for models run over and over on one input shape. (Contributed by Ckristian Zoli.)
- `Tensor::from_video_frame` imports a browser `VideoFrame` with `importExternalTexture` and samples a crop of it into a normalized NCHW tensor in one dispatch. (Contributed by Ckristian Zoli.)
- A lost device can be replaced: `clear_wgpu_context` and `wgpu_context_rebind`. (Contributed by Ckristian Zoli.)
- Flash attention runs grouped-query, boolean-mask, additive-mask and causal attention, and f16 for head dims 64 and 128; cooperative reductions, softmax and max pool, vec4 loads across element-wise, copy, layer norm and RoPE kernels, and a fused one-split group norm. (Largely contributed by Ckristian Zoli.)
- wgpu 31.0.1.
- On Linux, the NVIDIA Vulkan driver's shader disk cache can put a wgpu process in a slow mode (a third slower on Stable Diffusion's UNet, from one process to the next): `__GL_SHADER_DISK_CACHE=0` avoids it.

### CPU / linalg

- **Fix: int8 matmuls ran more than ten times slower than they should on AMD Zen 2 and Zen 3**: the AVX2 i8 kernel loaded A with a legacy SSE `movq`, which stalls next to live AVX registers (a quantized CLIP ViT-B/32 on a Zen 2: 5.1 s to 0.4 s). Reported by TerrorSquad.
- Fix: Apple AMX was reported on every Mac, and its kernels died with SIGILL on the M6; it is now used on the M1 to M4 only.
- An SME2 f32 GEMV for matrix-vector products on SME hosts without Apple AMX, and f16 matmuls of 32 columns and more go to the SME tile rather than the AMX one on hosts with both (M4, 4096x4096x128: 2.9 instead of 5.6 ms).
- AMD cache sizes missing from Linux are read through CPUID (contributed by Ckristian Zoli); f16 GELU and HardSwish run vectorized on arm64 (contributed by Nikolai V.); a packed AVX2 Winograd F(6,3) for the convolution geometry validated on EPYC (contributed by Ckristian Zoli).

### Named weights and lazy loading

- **GPU runtimes stream named weights to the device.** CUDA reads a weight known by its name straight into pinned staging buffers sized to the weights uploaded (up to 64 MB each, two in flight), and wgpu writes it to the queue in pieces under the frame budget: the host never holds the whole weight, nor the whole model. The Nemotron 3.5 ASR encoder peaks at 0.75 GB of host memory on CUDA instead of 4.1 GB; Stable Diffusion 1.5 in the browser needs 580 MB of wasm memory instead of 3.45 GB.
- **Every weight source reads lazily.** ONNX external tensors loaded with `lazy_external_data` are read from their file when needed, and NNEF reads the `.dat` weights of a directory or an uncompressed tar from their file on request (`Nnef::with_lazy_weights`, `--nnef-lazy-weights`). Small weights, and payloads that need decoding (block-quantized, bit-packed, strings), load as before.
- **Lazy weights no longer cost speed.** A weight of at most `TRACT_EAGER_WEIGHT_MAX_BYTES` (64 KiB by default; 0 keeps every weight named, as when dumping a graph whose weights live elsewhere) is read when linked or loaded, so declutter folds biases and norm parameters as usual; the larger ones fold at codegen, once a GPU runtime has them on the device, so the prepared model is the one an eager load gives.
- wgpu's Winograd convolutions compute their transformed weights while uploading them, one convolution at a time, instead of holding all of them, four times their kernels' size, on the host.
- Constant folding also folds a consumer that shrinks a large constant shared with other consumers, such as a device slice of a weight, instead of computing it at every run.
- Fixes: `cast_to_dt` returns an error on a weight it cannot read instead of panicking; a lazy scalar weight keeps its stored shape through axis changes; the CLI links named weights before decluttering.

### API

- **Knobs in the public API.** `RunOptions::knob` sets a knob for one model, while it is prepared and when it is autobatched; `set_global_knob` sets one for the process. Both work in Rust, C (`tract_set_global_knob`) and Python, so hosts without an environment, such as the browser, can tune tract. A model's knobs beat the environment, which beats a deployment config (`TRACT_CONFIG`), which beats `set_global_knob`; knob scopes nest. Knob names are not covered by semver.
- Every knob declares when it is read (`global`, `load` or `prepare`), and `RunOptions` refuses the knobs it cannot reach. `list-knobs` shows each knob's reach and where its current value comes from.
- Fix: `TRACT_DISABLE_WGPU_CONV_VEC4` and `TRACT_WGPU_FRAME_BUDGET_MB` now hold per model; `TRACT_DISABLE_WGPU_SUBGROUPS` and `TRACT_DISABLE_WGPU_PARALLEL_COMPILE` are process-wide.
- **Plan runs are reported through `metrics`**: a model run through `State::run`, on any runtime, records its duration in the `tract_plan_run_seconds` histogram (whose count is the run count), labelled `runnable` with the model's `tract.name`, next to the pool's and autobatch's metrics. Runtimes register it when preparing. Not on `wasm32-unknown-unknown`, which has no clock.

### NNEF / ONNX / TFLite

- ONNX fixes: the Attention causal mask now offsets by the past key length, and unannotated Attention outputs are inferred from the query and value shapes; Swish honours a non-default alpha; binary tree ensembles select class labels from the raw score; GlobalLpPool computes over absolute powers without averaging; pre-opset-7 arithmetic honours the explicit broadcast axis; batch-first bidirectional recurrent outputs join along the direction axis (contributed by JarvisDing-sdu). Single-direction reverse recurrences run in reverse (contributed by Nakamura). LogSoftmax uses the stable log-sum-exp kernel, OneHot leaves rows with an out-of-range index off, and Resize inverts its coordinate transform with the exact size ratio (contributed by sohailshk). A Range with a negative delta infers its length; ConvTranspose infers its output shape from a symbolic input; MatMulNBits accepts a weight that is a constant expression (contributed by Ckristian Zoli).
- TFLite fixes: quantized Softmax, Logistic, Tanh and ReLU6 honour their output quantization, and quantized fully-connected layers their int32 bias (contributed by Nakamura and JarvisDing-sdu); quantized arithmetic loads with a scale per tensor (contributed by Ckristian Zoli).
- Quantization fixes: lookup-table folding is limited to pointwise operators, so softmax keeps its axis (contributed by Ravi); quantizing casts round before adding the zero point (contributed by Julien Balian).
- `TempBuffer`'s fields are private, so a safe caller can no longer hand it a mismatched pointer and layout (contributed by Bhargav Kumar Nath).

### Examples and web demos

- The README points to [demo.tract.rs](https://demo.tract.rs), the browser demos built from the examples.
- New examples: Nemotron 3 Nano Omni; Cohere Transcribe 2 speech recognition, with its web demo (450M and 2B); tyger-voicechat, a full-duplex voice agent. `causal_llm` prefills a fixed prompt prefix ahead of generation (`CausalLlmState::prefill`). Pixel Lab reads camera frames in place on the GPU and gains MediaPipe's multiclass selfie model (contributed by Ckristian Zoli).

### Dependencies

- serde_json bumped for RUSTSEC-2026-0650, pin-project-lite off a yanked version, walkdir 3 (contributed by Paul Mabileau).


# 0.23.11 - 2026-11-27

### Mixture of experts

- **Routed MoE ops in any weight format.** `RouteSelect`, `RoutedLinear` and `RoutedCombine` replace the Q4_0-only routed matmul: route selection with softmax, softmax-over-top-k, sigmoid and `sigmoid_norm` gates, per-expert projections over plain, f16, Q4_0 and Q2_0_T weights, and the weighted combine, with SwiGLU, clamped SwiGLU and `relu2` expert activations. On the CPU, block-quantized experts run through per-expert plans. `MoeFfn` lowers through them on every backend.
- **CUDA, Metal and wgpu run the whole MoE block on the device**: top-k route selection, GEMVs for decode-sized route lists, sorted tiled matmuls for prefill, a fused gate/up pair kernel for single-token decode, expert bias applied in the routed outputs, and one weight-format enum (`GpuWeightFormat`) shared by the dense and routed GGML kernels of all three backends. (Metal routing, expert kernels and fusions largely contributed by Julien Balian.)

### Attention and recurrent ops

- **Sdpa carries per-head attention sinks**, in the core op, in NNEF and on Metal, vector and prefill paths. Opt-in transforms recognize split-half rotary graphs as ApplyRope, and grouped-query, multi-head and split-QK (sink) attention graphs as Sdpa. (Contributed by Julien Balian.)
- **Mamba-2:** `Mamba2Recurrent`, the Mamba-2 state-space recurrence, on the CPU, CUDA, Metal and wgpu; `CausalConv1dUpdate` takes an optional bias, on every backend.
- Fixes: Metal's MLX attention indexed batched additive masks wrongly, and now accepts masks with symbolic dimensions (contributed by Julien Balian); CUDA flash attention honours a mask broadcast along the query axis; Metal softmax stays finite on rows masked with `-inf`.

### GPU

- **More ops on the device:** TopK over the last axis (CUDA, Metal, wgpu), ArgMax and ArgMin (CUDA, Metal), LogSoftmax (CUDA, Metal, wgpu), Tile and edge-mode Pad as shared tract-gpu copy ops, pools in every data format on Metal and wgpu, 1D transposed convolutions as a matmul on Metal, broadcast matmul batches the Metal GEMMs cannot take. Softmax rows run across several simdgroups on Metal, in one pass (split over several blocks for long rows) on CUDA, one workgroup per row on wgpu; a multi-axis softmax stays on the CPU.
- **Metal submission is bounded:** at most `TRACT_METAL_MAX_IN_FLIGHT` (8) command buffers are outstanding, `TRACT_METAL_COMMIT_EVERY_N_DISPATCHES` submits by kernel launches, and an asynchronous command failure is reported instead of lost. Shape-only host branches no longer round-trip through the device. (Contributed by Julien Balian.)
- Fix: the Metal and CUDA gather and gather_nd kernels read out of bounds on an out-of-range index, and the wgpu ones clamped or aliased it. Every device kernel now writes 0 for an index or coordinate outside its axis, NaN included (the CPU ops still reject it).
- Fix: cloning a GPU state shared the device buffers of its delay, pulse pad, deconv delay, KV cache and ring states, so the clone wrote into the original's buffers.
- KV caches carrying fused input axis ops are windowed on the device; Metal holds a pulsed attention window as a ring its GEMM turns.

### WebGPU (wgpu)

- **Cooperative-matrix GEMM and 3x3 convolution**, natively and in the browser, with subgroup GEMVs; `TRACT_DISABLE_WGPU_SUBGROUPS` turns them off. (Largely contributed by Ckristian Zoli.)
- **`TRACT_WGPU_ALLOW_F16_ACCUMULATION`** lets f16 convolutions and matmuls accumulate in f16 in the blocked, split-K and direct kernels; f32 accumulation stays the default. (Contributed by Ckristian Zoli.)
- **Faster kernels:** vec4 lanes in the tiled GEMM core and the per-pixel convolution, vec4 staging of contiguous operands, register-blocked depthwise and a channel-walking channels-last depthwise (3x3 and 5x5), direct 3x3 tiled over two output rows with packed weights, split-K for long reductions on small maps, lane-parallel GEMVs (with vec4 loads for strided activations, and taking weight-first skinny products), coalesced skinny matmuls, Q4 row walking for few-row activations, the block-quant GEMV for a single transposed row, and a tiled block-quant matmul for f16 activations, past rank 3. Bilinear resize writes straight into the concat that follows, trailing f16 means fuse, and `Iff` of a float comparison is one device op. (Largely contributed by Ckristian Zoli.)
- f16 matmuls computed in f32 run on the device; the tanh of the f16 and fast GELU paths is clamped.

### CPU / linalg

- **Lazy packing:** large activation operands are packed one panel at a time inside the matmul (`LazyPackedInput`, from `TRACT_LAZY_PACK_MIN_BYTES`), and lazy im2col reads padded convolutions' input unpadded, gathering runs of points with vector loads.
- **f16 on aarch64:** f16 depthwise kernels with a vectorised tail, f16 softmax through the f32 kernels, f16 nearest upsample on the plane-walking path, f16 max pooling as ordered integers, 16x8 tiles stored to column-contiguous outputs, short-K f16 products kept off AMX, and a packed f16 SiLU table lookup.
- x86: an f16-weights path for the AVX-512 128x1 mat-vec kernel and the 16x1 kernel kept up to m = 64 off Intel (contributed by nemec.jiri); panel extractors targeting the FMA kernels' f32 packing. aarch64: a NEON panel extractor from Q2_0_T to f32.
- By-scalar and unicast Div kernels; heavy products below the MMM panel gate are threaded; max pooling splits row spans across threads and folds kernel rows then columns; a matrix kernel behind an extractor beats a GEMV for n > 1.
- Fixes: AMX kernels overwrote instead of accumulating into an existing tile; the SME `sme_qmmm_i32_32x32` add_unicast read its operand at the wrong item size, the AVX-512 16x1 kernel did not zero its partial sums, and `pick_by_shape` could pick a mat-vec tile that padded m to twice its size (contributed by nemec.jiri). Assembly kernels are marked as not needing an executable stack.

### Core

- **Layout propagation:** MaxPool, SumPool, Deconv, NearestUpsample, Resize, Downsample and Iff carry channel moves and batch-axis changes, and an op can hand new values for its constant inputs on an axis change. `TRACT_DISABLE_DEPTHWISE_CHANNEL_LAST` stops depthwise convolutions from asking for a channel-last layout.
- **Symbolic shapes:** Pow evaluates on symbolic dimensions, Max and Min are bounded, ONNX Pad accepts symbolic constant-mode amounts, StridedSlice takes ONNX open-ended sentinels in symbolic ends, depthwise convolutions handle symbolic shapes, and ONNX reshape checks compare expanded polynomials.
- The tanh GELU is detected from its Tanh, and an expanded hard-swish folds into one op (contributed by Ckristian Zoli). The float precision transforms gain `keep_io`, and keep Resize scales at their declared type (contributed by Ckristian Zoli). A constant quantized matmul operand is summed at codegen instead of at run time (contributed by Øystein Krog). TopK orders totally, NaN after every number. Weights whose k is not whole Q4 blocks stay unquantized. Concat einsums with narrow slices stay whole (`TRACT_CONCAT_EINSUM_MIN_SLICE`).
- tract-data: `TensorView` is split into a byte-slice `TensorView` and `TensorViewMut`, its slice and element accesses are bounded to the tensor's storage, and unsafe code current Rust no longer needs is gone.
- Fixes: EinSum dropped a broadcast its output depends on; Conv's data-input rules moved the bias axis (contributed by Amlandeep Bhadra); a product assertion could prove facts about its symbols.

### Streaming / pulse

- Edge padding is absorbed into the convolution it feeds. `tract compare --stream` streams whole Blockify chunks.

### NNEF / ONNX / TFLite

- ONNX fixes: CELU omitted its outer alpha factor (contributed by Nakamura); negative ScatterND and GatherND coordinates were not normalized, Softplus overflowed for large finite inputs, negative Pad entries were not cropped, Resize coordinate transforms ignored output lengths and singleton rules, a division before round-to-even could cross an integer boundary, and Selu ignored opset-specific defaults (contributed by JarvisDing-sdu). EinSum handles an ellipsis missing from an input or appearing only in the output (contributed by sohailshk).
- NNEF counts negative slice bounds from the axis end, and loads `tract_core_topk`'s k as i64.
- TFLite reads and writes TopK as TOPK_V2, ArgMin as ARG_MIN (and reads ARG_MAX/ARG_MIN back), NEG, TILE, edge-mode Pad and RSQRT; reads SQUARED_DIFFERENCE (contributed by Simon Elsbrock).

### API

- **`prepare_with_options`** takes `RunOptions` (a serde struct or its JSON), currently memory sizing hints for GPU arenas, in Rust, C (`tract_runtime_prepare_with_options`) and Python. (Contributed by Julien Balian.)
- `Nnef::load_read` loads a model from any reader, under `unstable-load-read`.
- Python: `State.clone`; `State.freeze` and `FrozenState` are removed.

### CLI

- `layout-report` shows where a model could switch convolution layout.

### Examples and web demos

- New examples: Kyutai's Moshi (full duplex over WAVs or live, with the mic on another machine, `--q4`), Kyutai's Mimi codec streamed a frame at a time, Voxtral Mini 4B Realtime streaming transcription, NVIDIA NemotronLabs VoiceChat, Supertonic text to speech in the browser, Bonsai Image in the browser and natively (contributed by Ckristian Zoli), and Bezier Piano, a webcam instrument whose hand tracking runs MediaPipe's palm detector and hand landmark model on WebGPU or the wasm CPU (contributed by Ckristian Zoli).
- Pixel Lab: masks follow the current camera frame, f16 RVM, MediaPipe and MODNet, new models, tract's GPU device shared with the compositor, and cooperative matrices where the browser has them. (Contributed by Ckristian Zoli.)

### Build and dependencies

- wgpu 30.0.2 (a mapped-buffer use-after-free on device loss in 30.0.1), wasm-bindgen 0.2.130, url bump, routine dependency bumps. proxy-sys builds bindgen without prettyplease. ARM64 Windows builds no longer hard-code `clang` when `clang-cl` is in use (contributed by Paul Mabileau). Release SBOMs are built from the tract binary rather than the checkout (contributed by Matthew Charles Busel).

# 0.23.10 - 2026-11-05

### Web demos

- **[demo.tract.rs](https://demo.tract.rs/) runs tract in the browser**, on the public `tract` crate only, with weights fetched from Hugging Face at pinned revisions into the browser's storage. Five demos, each under `examples/<example>/web`: Stable Diffusion 1.5 and Nemotron streaming speech recognition on WebGPU, Pixel Lab live background replacement on WebGPU (contributed by Ckristian Zoli), PP-OCRv6 on the CPU or WebGPU (contributed by Ckristian Zoli), and the Hey Snips wake word on the CPU as one pulsed graph that resamples and featurizes in-graph.

### WebGPU (wgpu)

- **The public crate reaches WebGPU.** An opt-in `wgpu` feature links tract-wgpu natively and on wasm32. `unstable-wgpu-async` adds `tract::wgpu::init().await` and `Tensor::to_host_async().await` for the browser, where the device can only be requested asynchronously; a blocking read of a GPU-resident tensor on wasm32 fails with a pointer to them. On wasm, `Tensor` can also ingest a canvas (optionally normalizing channels in the same pass), NV12 and RGB565 frames on the GPU, share the device with a page, and write a mask texture. (Contributed by Ckristian Zoli.) The backend requires core WebGPU: OpenGL ES 3.1 and Direct3D 11 devices cannot run it.
- **Tiled GEMM core** shared by the matmul and an implicit-GEMM dense convolution: f16 tiles in the tensor type, vec4 staging along k, 8x4 blocks per thread, row tiles sized to the rows, and split-K for convolutions that fill too few tiles. Dedicated GEMV kernels for m = 1 and n = 1, a register-blocked direct 3x3 kernel for decoder convolutions, Winograd F(4,3) for wide dense 3x3 convolutions (f16 and named-weight kernels included, weights broadcast over the batch), and a flash attention kernel for unmasked Sdpa with head dims up to 48. (Largely contributed by Ckristian Zoli.)
- **Many more ops stay on the device:** GroupNorm, LayerNorm, RmsNorm (with the residual add fused), ScaledMaskedSoftmax with float and bool masks, ApplyRope and RotateHalf, Gather by i64 indices, GatherNd for deformable convolutions, DiagGather, Mean reduce, Leaky ReLU, exact and approximate GELU, 1D convolutions (as 2D), channels-last depthwise convolutions, global average pooling, large 1D transposed convolutions (as a matmul and an overlap-add), and Q4_0/Q2_0_T matmuls dequantized in the shader with a word-aligned upload layout. (Contributions by Ckristian Zoli and Evan Carroll.)
- **Memory:** a model with known shapes runs on tract-gpu's memory plan, one buffer per partition, small tensors in partitions of their own; a run past `TRACT_WGPU_FRAME_BUDGET_MB` (256 by default) is submitted in frames so buffers are reused (an SD f32 UNet went from 12.8 GB to 7 GB); bind groups are evicted with the buffers they bind. (Contributions by Evan Carroll.)

### Named weights and lazy loading

- **A graph can refer to weights it does not carry.** `NamedStorage` is a weight known by its name, read from a `WeightSource` the first time its bytes are needed, and kept out of constant folding. ONNX can load external tensors that way (`lazy_external_data`, `--onnx-lazy-external-data`), NNEF writes them as `tract_core_named_weight(label, shape, datum_type)`, and `LinkWeights` / `SafetensorsSource` link them to a safetensors file read on demand (`--link-safetensors` in the CLI, `Model::link_weights` and `link_safetensors` under `unstable-named-weights` in the API).
- The NNEF safetensors loader streams tensor by tensor instead of holding the file twice, handles every integer and float dtype, and no longer depends on the safetensors crate.
- The ONNX data resolver receives external locations as the model names them, so a resolver with no file system behind it can serve them.

### Core

- **GroupNorm and LayerNorm are core ops**, detected from their ONNX decompositions (with LayerNorm's affine part folded in), with NNEF forms `tract_core_group_norm`, `tract_core_layer_norm` and `tract_core_affine_layer_norm`. ONNX InstanceNormalization loads as a GroupNorm with one group per channel. The CPU LayerNorm runs through the linalg sum and RmsNorm kernels, and a last-axis LayerNorm keeps its axis last.
- **`Reducer::Mean` accumulates in f32**: an f16 mean was a sum then a scale, which overflowed on SD-sized group norms. Sum followed by 1/N declutters into it, Mean(Square) into MeanOfSquares; hir's float Mean and tflite's float MEAN load as it.
- **Axis ops move through the graph more freely:** a Move commutes with a Reshape it leaves alone or jumps over, `sink_axis_op` / `hoist_axis_op` move an AxisOp or IntoShape past its neighbour through `change_axes`, replacing hand-written swaps in OptMatMul and MultiBroadcastTo. A MoveAxis that keeps memory order becomes an alias. (Contributions by Ckristian Zoli.)
- Exported attention (EinSum, Softmax, EinSum) is detected as `Sdpa`, and the unmasked fallback scales Q instead of the scores. GeluExact is detected in SD's spelling and serializes as `tract_core_gelu_exact`. A running-sum Scan folds into CumSum. A gather by a constant scalar index is a slice, and a resize to the input's own shape is dropped. (Contributions by Evan Carroll.)
- Packs kept between turns are bounded by `TRACT_KEPT_PACK_BYTES` (64 MiB by default), and the per-session caches of a session dropped on another thread are reaped. (Contributions by Evan Carroll and Ckristian Zoli.)
- f16/f32 casts and GroupNorm's conversions run across the executor's threads, f32/f16 tensor casts use half's slice conversion (F16C, aarch64 fp16), constant Pad copies contiguous runs, nearest upsample copies rows for every datum type, and an einsum with m == n keeps its constant operand on A. (Contributions by Evan Carroll and Ckristian Zoli.)

### Streaming / pulse

- **Blockify covers more attention masks:** sliding-window masks, pulses finer than the mask chunk (as behind an upsample), and chained attention blocks sharing one mask.
- A Range whose slope is a fraction of the streaming symbol pulsifies when a pulse holds a whole number of its elements. Pulsed transposed convolutions keep DeconvDelay and PulseMask on CUDA, Metal and wgpu, and integer comparisons against NNEF literals no longer go through TDim on the host.

### Transformers / LLM

- **ggml block formats** Q8_0, Q4_K, Q5_K, Q6_K and IQ2_S, with llama.cpp's reference quantizers and NNEF `.dat` item types; Q2_0_T gets its NNEF item type, and CUDA and Metal multiply it on their GGML kernels. Fix: Q8_1 blobs could not be read back. (Contributed by Ckristian Zoli.)
- DiagGather and RotateHalf serialize to NNEF (`tract_transformers_diag_gather`, `tract_transformers_rotate_half`).

### Deployment

- **The deploy runtime can pool a model** behind `TRACT_POOL_WORKERS` worker threads with a bounded queue (`TRACT_POOL_QUEUE`), so a host on an unbounded thread pool no longer grows device memory with its concurrency. A full queue fails a call at once with `tract::Overloaded` (under `unstable-autobatch`), and a worker survives a panicking call.

### CPU / linalg

- **Direct spatial convolution:** NEON `conv_w4` with sixteen accumulators, strides up to 4 and one tap load for four channels, an AVX-512 `conv_w4`, and the op limited to 64 inputs and a W stride of 2 where it wins. (Contributed by Evan Carroll.)
- NEON `depthwise_w` vectorises any tap count at strides 1 to 4 (contributed by Evan Carroll), and the x86 depthwise kernel runs stride-two rows with AVX (contributed by Reza Sayar).
- Parallel launches size their chunks by the work, so a tensor barely over the threshold is no longer shredded and every thread gets a chunk. A packed operand's buffer is reused across turns. `par_bin_chain` no longer copies short operands every eval. mmm runs inline on a one-thread pool instead of the global pool (contributed by Dundy Pasupuleti). (Contributions by Ckristian Zoli.)

### GPU

- **TF32 is opt-in for f32 cuDNN convolutions** (`TRACT_CUDA_ALLOW_TF32`); cuDNN's default ran them on TF32 tensor cores. This follows the precision policy now stated in `AGENTS.md`: lowering below the declared type needs a knob or an explicit transform.
- **Convolutions run channels-last on CUDA and Metal** for f16/f32 2D NCHW models, with the NHWC layout propagated between convolutions so the transposes cancel, symbolic batch included. f16 cuDNN convolutions accumulate in f32 on tensor cores with a per-stream workspace. Metal ports mlx's specialized implicit-GEMM conv, runs large 3x3 convolutions as F(6x6, 3x3) Winograd, and runs GEMMs through Metal 4's `matmul2d` where it compiles (macOS 26.2+).
- **More ops on CUDA and Metal:** GroupNorm, LayerNorm with its affine part, Mean reduce, CumSum, GeluExact, deconvolution, GatherNd for deformable convolutions, FFT/STFT of any length up to 2048; on CUDA alone, resize, max and sum pooling, flash attention for head dims 40, 80 and 160, a GEMM bias in the cuBLASLt epilogue, an f32 GEMM for 9 to 16 rows, and large 1D transposed convolutions as a matmul and an overlap-add. Copies swapping the innermost axes take a tiled transpose.
- GPU arena storage can be retained across evaluations behind `TRACT_GPU_RETAIN_ARENA` (contributed by Julien Balian).

### NNEF / ONNX / TFLite

- ONNX: `OnnxOptions::constant_input` names inputs replaced by constants after parsing, through Rust, C and Python (contributed by Ckristian Zoli). com.microsoft MultiHeadAttention takes `attention_bias` as Sdpa's mask (contributed by Evan Carroll). Gemm builds alpha and beta in the matmul's type. A Resize at scale 1 declutters away.
- NNEF reads and writes the edge padding border as `replicate`, still reading `replicated`.
- TFLite reads PRELU and float16 DEQUANTIZE (contributed by Nicolas Falesy). Fix: a tensor without a shape vector and reductions with a negative axis panicked (contributed by WannaBeKratos).

### API

- `unstable-npyz` reads and writes numpy `.npy` and `.npz` in the Rust, C and Python APIs, on an in-tree parser that replaces ndarray-npy.
- `tract.h` is regenerated and checked against tract-ffi on every PR.

### CLI

- `wgpu` runtime feature, and tract-gpu is only linked with a GPU runtime. Once a wgpu device exists the CLI exits without running exit handlers, which NVIDIA's Vulkan driver could crash or hang in.

### Dependencies

- ndarray-npy, whose header parser backtracked exponentially on nested input, is replaced by an in-tree parser, and zip moves to 9 (RUSTSEC-2026-0367/0368/0369). basic-toml is dropped (RUSTSEC-2026-0374), webpki updated (RUSTSEC-2026-0381).
- tract-wgpu is published. parking_lot 0.12 or 0.13 (contributed by Paul Mabileau), minijinja 3, routine dependency bumps.

# 0.23.9 - 2026-10-15

### Core

- **Elementwise binary chains fuse into one pass.** A sole-consumer chain of float binary ops (a scale then an offset, a clip after an add) becomes an `OptBinChain` that applies each step to a cache-resident chunk while it is still hot. Results are bit-identical. A chain right after a matmul leaves the epilogue ops for the matmul to absorb.
- **CumSum is a core op**, with any numeric type, exclusive and reverse, and a `tract_core_cumsum` NNEF form. Before, ONNX lowered it to a Scan adding one element per iteration. It pulsifies along the streaming axis into a stateful `PulsedCumSum`, and a CumSum over a length-1 axis folds away.
- **Runtime symbols are ordered in the plan.** A node that uses a symbol bound at runtime (a dynamic `Range` length, a `NonZero` count) but has no tensor edge to the node defining it now runs after that node, through a new `required_bound_symbols` op declaration that covers Scan bodies too. A node that still fails before its symbol is bound waits and is retried. Symbolic lengths also flow through `Cast` and `Gather`, so a `Range` that re-derives an earlier length gets the same symbol. (Contributed by willwade.)
- **A GRU of any hidden size fuses into `GruSeq`.** Above 64 the input-side product moves out of the op into an EinSum that runs on the platform kernel with W packed once, and a constant `R` is packed at codegen rather than in every new state.
- A fresh session's first turn costs less: the plan lists its constants once, and a matmul's scratch buffer is passed on to the next session on the same thread.
- `MoveAxis` copies once through a tiled transpose. `broadcast_to_shape` writes contiguous runs when the innermost source axis is broadcast (6.2 ms to 0.12 ms for a per-channel bias spread over 320x320).
- Fix: **signed integer `Div` by a power of two was rewritten to a right shift**, which rounds negative quotients down instead of toward zero. The shift is now kept for unsigned types only (#3003).
- Fix: `MultiBroadcastTo` passed axis changes to a broadcast input and re-paired input axes. `TypedSource::change_axes` errored instead of blocking. Axis changes can now cross `Gather` ahead of the gathered axis.

### Streaming / pulse

- **A pulse can cover several attention chunks.** A model with a chunked attention mask used to pulsify only at exactly one chunk per pulse.
- An attention mask built from a band ANDed with a runtime-length padding mask is bounded by its known factor, so rel-pos attention blockifies for pulsing.
- Fix: `PulsePad` and `AffineChunkTrim` refused every axis change, and claimed their input's value. A delayed constant was reported as that same constant.

### Transformers / LLM

- **A `tract_moe_ffn` operator for Mixture-of-Experts FFN blocks**: router top-k, softmax/sigmoid/raw gating, grouped expert GEMMs with SwiGLU and weighted scatter-add, covering the Mixtral, OLMoE, GPT-OSS, Qwen3 and Granite variants. Experts run through per-expert subplans, so f16/bf16/Q40 and biased or clamped exports work, and block-quantized weights take a routed-matmul fast path. The op has a portable NNEF form, and `ClampedSwiGlu` is a core op on its own. (Contributed by Julien Balian.)
- **CPU decode updates its KV cache in place.** The fusion was only reachable through a transform nobody applied, so every turn copied the whole past. `Sdpa::codegen` now decides it.
- **The GPU KV cache is no longer rebuilt every turn.** It is a buffer with spare capacity written at the cursor, so appending is amortized O(1) instead of O(T) a turn, and truncation and rollback stay on the device.

### [WIP] Deployment / autobatch

- **A `deploy` runtime prepares models from a TOML deployment config.** `runtime_for_name("deploy")` reads `TRACT_CONFIG` and `TRACT_<MODEL>__<KEY>` variables, with one section per model keyed by its name, and for each model applies that section's transforms, prepares the model on the section's runtime, sizes device memory from its `hints` table and autobatches it. A model the config batchifies keeps the input and output contract it was handed over with. Available behind `unstable-autobatch`.
- **Knobs can be scoped to a model.** Knobs read while a model is transformed or prepared can be overridden per model, under the environment; the LLC, mmm chunk and GPU RmsNorm settings become knobs.
- **Models and runnables have names.** `TypedModel::name` and `Runnable::name` read the `tract.name` property, and NNEF stores it as the graph id instead of dropping it for the constant `"network"`. A `set_property` transform names a model whose export did not.
- Autobatch reports turns, seats, lanes, queue wait and turn time through the `metrics` facade, labelled by runnable name.
- `batchify` keeps the model properties (pulse delay and axes, blockify chunking, provenance), accepts an export whose batch axis was collapsed into an `AddAxis(0)`, and runs before or after pulsification.

### CPU / linalg

- **Depthwise convolution is vectorised and threaded everywhere.** A channel-last NEON kernel is suggested to depthwise convs of 16+ channels. Zones of more than four taps (up to 128, so 9x9) are vectorised on aarch64. x86_64 gets an AVX `depthwise_w` and wasm gets simd128 kernels. The (n, c) planes split across the executor (32.5 ms to 8.8 ms on a detection model).
- **Direct spatial convolution along W** for group-1 NCHW f32 convolutions with a small kernel over a long row, skipping im2col through a new `conv_w4` routine (AVX2/FMA, NEON). Threaded over (batch, channel-group). `TRACT_DISABLE_DIRECT_SPATIAL` turns it off.
- More work spread across threads: activation packing, f32 reductions over leading axes, NCHW 2x2 maxpool, and GEMVs with a long k, which used to run on one thread below the panel gate (every projection of a 1B LLM decode step).
- Deconvolution whose kernel extent equals its stride adds the bias per channel in one write, replacing the NCHW 2x2 special case. Generic NCHW deconvolution accumulates contiguous input rows. NCHW and channel-last max pools walk by plane and row span.
- A softmax over every row runs in one call on arm64 and wasm, bit-identical to the per-row kernels.
- Apple SME: the f32 kernel stores straight from ZA to C, and reads an A that is already K-major in place instead of packing it. AMX is skipped on a strided n axis when K is short.
- The SDOT i8 kernel is enabled with binutils 2.32–2.37 and pre-4.15 kernels; Cortex-A55/A75 are trusted by part number.
- SpacemiT X60 (RISC-V): a TLB flush before matmuls of 8M+ multiply-adds keeps the L1 prefetcher working; `TRACT_RISCV64_TLB_REFRESH_FMAS` sets the threshold, and 0 turns it off.
- wasm: the 8x8 GEMM broadcasts A from vector loads and is picked at every N; simd128 max and min by scalar; a target that cannot build a thread pool falls back to rayon's global pool.
- Fix: f16 hardswish overflowed to +inf for x >= 10920. armv7 mmm prefetch addresses were wrong.

### GPU

- **A model with concrete shapes gets its memory arena without hints** on CUDA and Metal. Before, every intermediate had its own buffer, held until the stream committed; an SDXL VAE decoder needed ~61 GB instead of a 2.9 GB arena.
- A batched attention softmax at rank 6 stays on the device, copies merge axes before checking rank, and a CUDA binary merges adjacent axes instead of refusing rank 6.
- Slicing a tensor still on the device, or asking for its shape, no longer reads it back to host.
- `Gather` on i64 data runs on CUDA and Metal.
- CUDA: kernel launch errors are reported instead of ignored on seven launch sites (Q4_0, Q8_1, leaky ReLU, GELU). The cubin cache is keyed on architecture, NVRTC version, options and the common header, and written atomically. Shared-memory attributes are set once.
- Metal: failed command buffers report why; autoreleased command buffers and encoders are drained; a barrier fixes a masked-softmax scratch race; a binary merging two axes that broadcast opposite ways is fixed.
- Fix: outputs synced to host through a fused axis op were placed in the arena.
- wgpu: blocked matmul over repacked weights, a per-pixel 3x3 convolution kernel, residual reads and elementwise ops after a transposed convolution folded into epilogues, single-launch resize, large dispatches spread over two grid dimensions, and a pool of staging buffers. (Contributed by Ckristian Zoli.)

### NNEF / ONNX

- Quantized convolution infers activation, filter and output types independently and aligns grouped per-channel zero points.
- ONNX `Cast` wires core `Cast` for everything but string parsing.
- NNEF warns when serializing an optimized model.
- Fix: `ScatterND` with an out-of-bounds index now returns an error instead of failing an ndarray assertion.

### CLI

- **The CLI uses jemalloc** (feature `jemalloc`, enabled by bench-suite, not on Apple targets) with `retain:false`, after glibc settled into an mmap/munmap per eval on some graphs. `doc/` explains how an application should choose and configure its allocator.
- `--set` symbols are bound before inference analysis; `@file` tensor specs are rejected instead of misparsed; `dump --mm` no longer panics on a matmul with fewer than two input facts.

### Security

- ONNX external data paths could follow symlinks out of the model directory. The model root and each candidate path are now canonicalized and the path must stay inside the root.

### Dependencies / footprint

- **`tract-libcli` is optional in the facade.** `Runnable::profile_json`/`cost_json` are behind a new default `profile` feature, and the ONNX fact spec parser moves to `InferenceFact::from_spec` in `tract-hir`, so `default-features = false` no longer pulls clap.
- rustls 0.23.46, cargo-deny 0.20.2, routine dependency bumps.

# 0.23.8 - 2026-09-21

### Platforms

- [ALPHA] **A WebGPU backend, `tract-wgpu`.** A new crate giving tract a wgpu device for its tensors, and kernels for element-wise and binary ops, matrix multiplication, convolution / pooling / transposed convolution, reduction, softmax and resize. Element-wise chains, epilogues and axis ops fuse into their producer, a squeeze-excitation gate lowers to a single kernel, and the gemv pair folds its normalisation and trailing activation in and unrolls both reductions. On wasm a compute pass is recorded in one JS call; a `web` feature covers browser WebGPU and a `jspi` feature lets uncovered ops fall back to the CPU kernels mid-graph. (Contributed by Ckristian Zoli, #2811.)
- `wasm32-unknown-emscripten` is covered by cross CI now that the `tar` crate builds there.

### Core

- Storage is a two-axis question — plain/exotic layout and in-RAM placement — and says so at its call sites; storage produces its own bytes and slices itself where it can.
- **`Delay` holds its buffer as a ring.** It kept the buffer in stream order and shifted the whole of it down by a pulse every turn — on the GPU through a scratch copy, a device memcpy being undefined over overlapping regions — so retiring one frame of a 15-frame attention window rewrote 27 of them. Each lane now keeps the index of its oldest frame and the window is read in the one or two runs that spells (#2819).
- Fix: **`PulsedSameAxisConcat` kept one position for the whole state**, so a turn seating several streams shared the counter saying whether the arriving pulse still overlaps the leading context, and an autobatched model refused every lane reset rather than serve a stream at all. Positions are per lane now.
- A causal `WindowOnAxis` no longer pulsifies into a `Delay` followed by a `PulsePad` zero-filling the leading window, which is what the `Delay`'s zeroed buffer already returns.
- `Delay` asks the optimiser for its axis only where that axis is not the batch axis a laned turn seats on.
- **A laned turn seats several streams per call.** A call is exploded into one seat per slice of its batched inputs, so a caller feeding several at once — a beam handing its k hypotheses to a stateless model in one go — fills free lanes from the head of a seat queue instead of failing the turn's shape check; a call wider than the free lanes is split at the boundary.
- **A `batchify` transform puts the batch axis where a laned turn can seat it** — axis 0 of every input and output — asking each op the axis reaches to host it through `change_axes` and refusing by name where it cannot. Models exported for a single stream, or with the batch buried inside, are seatable.

### GPU

- **CUDA fuses a pulsed attention window into its GEMM.** The window reached the GEMM as a fresh copy of 15 slots of which 14 were history the `Delay` already held — 507 MiB a turn on the pulsed nemotron encoder. `CudaRingGemm` holds one slot more, laid out as the GEMM reads it, and takes each seat's rotation instead of the window.
- **Axis ops between a copy-based op and its consumer no longer each materialise a copy.** A copy-based op writes through `copy_nd`, so it takes the chain on its output: `FusedOutputLayout` carries it and the op writes through a view of the consumer's arena layout.
- Fix: **an `Sdpa` node went straight into `CudaFlashAttention`**, which takes only a head dim of 64 or 128, so a model with any other head dim failed to load on CUDA instead of running. Nodes the kernel cannot take are exploded into primitives before translation, as the metal transform already does.
- The CUDA matvec kernel takes the weights as a ring, so a caller holding a window no longer unrolls it into a fresh tensor per call.
- A device output is brought back to host only if someone reads it, the host bytes a readback hands back are shared rather than copied, and the device is waited on by the thread that queued the work.
- `Not` has a kernel on both CUDA and Metal — a graph negating a bool left the device and came back, which on the pulsed nemotron encoder was the attention mask going host and back every turn.
- Metal `dump --profile` reports accelerator time, matching what CUDA records with events, and the profile JSON carries per-node accelerator time alongside CPU time.
- Fix: the output-side arena rule took axis-op chains the input-side pass already folds, and the schema recognised a forwarding op by a downcast that never matched through a fused-axis op.
- Fix: `GpuMultiBroadcastTo` on rank-0 input; `fuse_axis_op` hanging on multi-output ops (#2812).

### NNEF / ONNX

- **Integer nearest upsample declutters to one `NearestUpsample` op** rather than a reshape, a broadcast and a reshape back, and is evaluated in one pass; the op is expanded again for targets with no kernel for it, so tflite can still write those graphs and the GPU backends keep the stable-diffusion decoder's upsamples on device.
- **The ONNX test suite runs 1.20.1, 1.21.0 and 1.22.0**, with 1.22.0 the default — it had stopped at 1.19.1 while the reference scoreboard ran 1.22.0, so three opsets of new operators were never exercised. A new `until:` qualifier mirrors `since:`, and 38 cases that already passed unclaimed are listed.
- Fix: **`DFT` with both `inverse` and `onesided` is an irfft**, but the two flags were handled independently, so a 6-bin spectrum came back as 4 complex bins instead of the 10-sample real signal it encodes. The Hermitian spectrum is rebuilt first, then inverted, normalised and taken real.
- Fix: **`QuantizeLinear` / `DequantizeLinear` read only the first element of `y_scale` and `y_zero_point`**, so per-axis quantization silently used channel 0's parameters for every channel.
- Fix: `QuantizeLinearU8/I8` rounded ties away from zero where ONNX rounds ties to even.
- Fix: **`MaxPool` and `AveragePool` passed no dilations to `PoolSpec`**, so dilated pools ran undilated.
- Fix: **`SumPool` with `count_include_pad` divided every window by the full kernel size**, but under ceil mode the last window can run past the explicit padding, which ONNX does not count.
- Fix: `MaxPool`'s `Indices` output flattens over the whole input, and `storage_order=1` makes the spatial part column-major.
- Fix: **`InstanceNorm` reduced over the batch axis**, sharing the mean and variance across samples.
- Fix: `LpNormalization` divided by the norm unconditionally, returning NaN for an all-zero slice where ONNX asks for zero from 1.21 on.
- Fix: `Scan` ignored `scan_input_directions` / `scan_output_directions`, cast negative scan axes to `usize` (aborting on a huge allocation), and read output chunks from the wrong place.
- Fix: `Shape` with a start past its end built an inverted range and panicked.
- Fix: `Dropout` with a mask output declared a single output fact and panicked on translation; `SimplifiedLayerNormalization`'s optional `inv_std_var` output failed analysis.
- Fix: missing sign checks on loader dimension casts (ONNX and tflite).
- **`GroupQueryAttention` accepts a past key/value and an internal rotary** (#2645).
- **`MatMulNBits` at 2 bits**, and asymmetric int4 stays block-quantized instead of falling back to a dense f32 weight eight times the size — the ORT-GenAI exports could not be imported otherwise. **`GatherBlockQuantized`** is supported, and its constant block-32 case folds onto Q4_0 and core's `Gather`.
- tflite reads and writes `RESIZE_BILINEAR` and `RESIZE_NEAREST_NEIGHBOR` (#2817).
- Fix: `Delay`'s NNEF dumper wrote `zero_pad` unconditionally, so every pulsed graph gained an attribute on an op whose reader has only just learned it.

### CPU / linalg

- **A GRU runs as one op instead of a per-timestep scan**, with its packed state no longer reallocated every timestep, correct behaviour for batch > 1, and per-turn state reset. `R` must be constant.
- 2x2 stride-2 NCHW deconvolution is unpacked along W; NCHW 2x2 MaxPool is vectorised.

### Dependencies / footprint

- **The last copyleft crate is gone.** `dyn-eq` (MPL-2.0) sat under `tract-data`, so every tract build linked it and integrator license reviews kept flagging it; it is replaced by a `DynEq` trait and an `eq_trait_object!` macro. `dirs`, which dragged in `option-ext` (also MPL-2.0) for one `cache_dir()` call, is replaced by reading XDG directly.
- **Template engines are out of the default build.** The CUDA convolution kernels expanded a fixed cross product through minijinja at runtime, linking a parser and VM — 899 KiB of `.text` — into every CUDA-enabled binary; they use askama now, which compiles to code. NNEF ran every `graph.nnef` through a template engine whether or not it held markers, 1.18 MB of `.text` in a library that only loads models; that is behind an off-by-default `unstable-jinja` feature.
- **The facade's ONNX support is a default-on `onnx` feature**, so a consumer loading only NNEF no longer builds and links `tract-onnx` and its operator register. Fact specs are parsed by a new `TypedFact::from_spec` rather than through `tract-libcli`, which dragged the CLI's dependencies into any library linking the facade.
- `regex` is dropped from `tract-cli`, `tract-data` and `tract-linalg`; `tract-libcli` no longer declares `tract-tflite` and `tract-gpu` (#2804).
- Lockfile refreshed; rustls bumped to 0.23.45 for RUSTSEC-2026-0285; cargo-deny configs cleaned; the crates' repository metadata points at `sonos/tract` rather than the old `snipsco/tract`.
- Fix: `nnef` and `libcli` did not compile with default features off, and CI now checks the crate subsets a downstream library links.

### Python

- Fix: `from_numpy` ran every array through `ascontiguousarray`, which returns at least rank 1, so a 0-d input reached tract as a rank-1 tensor and never matched a scalar.

# 0.23.7 - 2026-09-08

### CPU / linalg

- **f32 `ln` and `exp` are linalg routines.** They went through libm one element at a time, which is most of what a log-mel featurizer costs. Scalar fits and shared coefficients live in `generic/{ln,exp}.rs`, with FMA and AVX-512 kernels on x86_64, NEON on aarch64, and simd128 on wasm (four lanes at a time through `madd_f32x4!`, so a relaxed-simd build fuses them); the f32 arms of the core ops dispatch to them.
- **AVX2/FMA `erf` kernel**, and the erf-flavoured GELU is now detected with the half factored out.
- Matmul chunking slack is gated on the problem rather than the machine alone, with the boundary at the 1.5 MB knee, and taken only where the cache absorbs it. The generic i32 4x4 tile is demoted off x86_64.
- Input validation added to the packing functions.
- **Depthwise convolution is vectorised along W.** NCHW W-inner `DepthWiseConv` ran `process_zone_n` scalar; consecutive output points are now computed together when the output stride is 1, by splatting each kernel tap and FMA-ing a 4/8-wide load, with `vld2q`/`vld3q` for the stride 2/3 paths the DPDFNet 48 kHz encoder uses. Padded and non-unit-output-stride zones stay scalar, and `BlockedConv` is untouched. The kernel lives in linalg as a `DepthwiseW` routine rather than as aarch64 intrinsics inside core.

### Core

- **`Stft::eval_t` addresses frames by offset.** It walked contiguous tensors one element at a time through dynamic-rank ndarray views, re-resolving the window and branching on the pad offset per sample. Whole frames are now gathered and stored as slices when contiguous, the zero-padded window is computed once per eval, and an element-wise path is kept for a time axis not adjacent to the complex pair.

### NNEF / ONNX

- Fix: **ONNX `SimplifiedLayerNormalization` lowered to a full LayerNorm** instead of an RMS norm, so it subtracted a mean the operator does not have (#2646).

### GPU / transformers

- **Metal convolution goes through an implicit GEMM.** The direct kernel computed one output position per thread and left most of the GPU idle — a 56x56x64 -> 128 3x3 layer ran at about 20 GFLOP/s on an M1 Pro. MLX's tiled implicit-GEMM conv is ported as owned `.metal` source and takes NHWC f16/f32 single-group 2D convolutions; every other shape stays on the direct kernel. A metal-local rule reorders eligible kernels from the shared rewrite's OIHW into the OHWI layout the ported kernel wants, as a constant, since the metal transform does not declutter afterwards.
- **GatedDeltaNet recurrent and causal-conv1d-update CUDA kernels**, matching the Metal implementation, with CPU-vs-GPU criterion benches on both backends.
- **RMSNorm fusions**: residual absorption and scaled-norm fusion across nn/gpu/cuda/metal, a CUDA fused scale/residual kernel matching Metal, support for a fused in/out dtype cast, end-to-end coverage through the real backend pipeline, and a before/after latency bench on Metal. `ScaledRmsNorm` evaluation moved to the ctx-based `EvalOp` API.
- Fix: **the fused norms came out more precise than the graphs they replace**, which cost accuracy on q40ef16 LLMs. The scale fusions multiplied gamma against the raw f32 accumulator where the graph rounds first (`weight * hidden.to(input_dtype)`) — the rounding target is now recorded as `ScaledRmsNorm::scale_dt`, carried through the cast folds and applied before scaling; `fuse_scaled_rms_norm_out_cast` folded widening casts as well as narrowing ones, deleting a rounding step and flipping the top-1 token on OpenELM q40ef16; and the CUDA kernel normalized an unrounded f32 residual sum, diverging from Metal and from the standalone `Add` it claims to replace. The OpenELM f16 Metal top-1 expectations relaxed while the fusions were in flight are restored to their pre-fusion values.
- Fix: `GpuMultiBroadcastTo` panicked on a rank-0 input, whose strides are empty.

### Security

- **`SECURITY.md`**: private reporting through GitHub advisories, the supported release lines, the trust boundary between developer-supplied models and untrusted inference inputs, and the `api/rs` facade (the `tract` crate) as the supported surface.
- Fix: **NNEF tensor and resource labels could escape the destination directory.** Only a leading slash was stripped, so a label carrying a `..` component resolved outside the directory a model is written to. Labels are checked to be plain relative paths in both writers and in the CLI output dump.
- Fix: **a tensor's shape arithmetic overflowed before it was allocated**, both ways, from a model file. `uninitialized_aligned_dt` multiplied the shape product by the datum size in wrapping arithmetic: wrapped large, `from_raw_dt_align` allocates before comparing against the payload, so a 4-byte payload made tract ask the allocator for 16 EiB (dims `[-1]` on 0.23.6); wrapped small, the length check passed and the tensor claimed far more elements than its buffer held, with `as_slice_unchecked()` handing out the oversized slice. The arithmetic is now checked, `isize::MAX` bound included, before allocating.
- Fix: malformed TensorFlow `TensorProto`s return an error instead of panicking (CWE-248).
- Fix: `read_tensor` is hardened against an untrusted NNEF string length (CWE-770).

### Docs / infra

- **`AGENTS.md` is the single normative contributor file**; the descriptive material moves to `doc/overview.md`, and `CLAUDE.md`, `GEMINI.md` and `.github/copilot-instructions.md` are symlinks to it. The rules had drifted between the two copies.
- The test infra runtime reports the interface facts a transposing device runtime actually takes; the harness `causal-conv1d-update` case declares shapes the op accepts.
- Dependency and action group bumps.

### [WIP] Autobatch / streaming

- **One prepared model can serve many concurrent sessions.** A laned state holds its lanes in a table, so several streams share one prepared model and one set of weights; a model whose state cannot be laned is refused up front, and a laned runnable counts the turns it runs and the seats they fill. `OptMatMul`'s output stores are keyed on the shape they were built for.
- **Unstable exposition on the public API** as `Runnable::autobatch(max_sessions)` behind the `unstable-autobatch` feature, which wraps a prepared model and fails there when it carries no batch axis. The streaming ASR example takes a session count and checks that batching leaves the transcript alone.
- Fix: **a laned turn served every seat the shared inputs of seat 0.** Inputs with no batch axis — one value for the whole turn — were read from seat 0 with no check on the others, so streams disagreeing about one were silently served seat 0's value (for the nemotron encoder's `lang_id`, every seat of the turn transcribed in seat 0's language). The shared inputs are now compared across seats and the turn fails when they disagree.
- Fix: **a blockified mask read the absolute chunk index**, so its band predicate held only while every turn advanced every stream; a laned runtime seating a stream on some turns and not others inflated the older window slots past the band and masked real context out. The predicate now reads the window's own slot offsets, leaving the per-lane `PulsePad` as the only positional input.
- Fix: a blockified mask wired its position-free zeros as a scalar, so an axis change reaching the broadcast in front of them asserted on a rank-0 tensor.
- `PulsedRange` says what its counter counts when it refuses lanes; `PulsePad`'s pad constant is cast to the datum type it fills, and the harness runs the pulsified pad case in f16 too.

### [WIP] CLI / diagnostics for Autobatch

- **`run` and `bench` take `--streams`.** `run` feeds each stream the turns rotated by its own index — so no two seats of a turn carry the same values — and checks each against the same sequence run alone; `bench` saturates a thread per stream and reports what they served together. Input facts resolve against `--set`, so a pulsed model whose batch axis stays symbolic can be fed at all.
- **Real-time capacity, not just saturation.** `bench --turn-period` paces the streams against the wall clock and times a turn from the arrival of its input, and `--capacity` doubles the load until the deadline breaks at a quantile, then bisects back to the largest load that holds.
- **Session churn.** Under `--session-duration` a stream is a seat in a steady population: it holds a session for an exponential draw around that mean, gives it up and admits another, joining a fixed lattice of slots so churn costs what admitting a session costs. Reports admissions per second, the share that waited for a lane, and the wait at a quantile.
- `--lanes` is renamed **`--autobatch-sessions`**, matching the public API surface; messages and help say *sessions* for what a caller asks for and keep *lane* for where one session's state sits. The paced and saturating multi-session benches move to a `profile_autobatch` module gated once instead of twelve wasm gates.
- Fix: **`--override-fact` reported success and changed nothing** on an NNEF model input — it set only the outlet fact, which a `TypedSource` puts back from the fact held in the op. It now rewires the model from the new fact (re-deriving downstream facts and failing on an op that cannot take it), refuses a node that is not a source, and reads the fact in the model's own symbol scope.

# 0.23.6 - 2026-09-02

### Platforms

- **RISC-V 64 is a supported target.** RVV 1.0 f32 matmul kernels, i8/i32 kernels, f16 kernels behind `Zvfh`, and RVV element-wise and reduction kernels. Vector support is detected through `hwprobe` rather than the `AT_HWCAP` V bit. CI cross-tests riscv64 under qemu with a Bootlin musl toolchain.
- **WASM**: fused simd128 f32 gelu, silu and erf kernels; a 4x16 f32 GEMM kernel picked by N; the relaxed-simd int8 dot path is now bit-exact across engines; BlockedConv's inner loop is SIMD-vectorized. CI runs the WASM kernel invariants against relaxed-simd, and the CLI builds for `wasm32-wasip1`.
- Fix: Windows ARM64 linalg assembly builds.

### CPU / linalg

- **Kernel declaration and dispatch reworked.** Every kernel — matmul, element-wise, reduction, unicast, by-scalar, look-up table, panel extractor — is now declared once by macro and registered where it is defined, and dispatch reads one inventory instead of hand-plugged tables. A kernel declares its instruction set, ranking and gating follow from that declaration, and each platform registers a single dispatch policy that picks from a shared candidate list (`candidates()` takes one query, shared with core). The `kit`/`plug`/quality-label vocabulary is retired.
- **Every kernel tree compiles on every host.** arm32, arm64, x86_64 and wasm kernels build anywhere via bail stubs (foreign trees behind a feature), so CI runs linalg's tests with all kernel trees compiled in — which surfaced dotprod and SME tiers no local build had ever compiled.
- **Accuracy fixes across activations and reductions**: f32 tanh and sigmoid are kept in range by their input clamp alone (wasm, x86, arm32); the generic GELU is computed with the tanh polynomial and the generic SiLU with the sigmoid polynomial; f16 silu and erf are served from tables instead of widening every chunk to f32; aarch64 cores without `FEAT_FP16` get an f32-roundtrip f16 tanh kernel; softmax and the generic reduce accumulate f16 row sums in f32.
- **Accurate softmax exp.** The fast-compact exp path is gone; the accurate f32 exp is backed by vectorized hand-written kernels on aarch64, wasm, x86_64 FMA and AVX-512, while GPUs keep the hardware fast path.
- Matmul selection: the aarch64 mat-vec kernel is picked by m rather than unconditionally; the AMX bf16 opt-in is a ranking boost rather than a capability; FMA f32 kernels rank as peers of the AVX-512 ones; conv's block-quant candidates rank like everything else; kernel return codes are checked in release builds.
- Any pack format can now be packed from a view.
- Fix: integer `Div` and `Mod` wrap at `MIN / -1` instead of panicking.
- Fix: dropping of uninitialised memory in `tensor0`, `nth` and `Range`.

### Core

- **Turn/state model reworked.** Ops receive an `EvalContext` rather than the whole `TurnState`; the per-turn scope is named `turn`, op scratch lives in one place, the state freeze/unfreeze roundtrip is gone, and a `State` can resolve a symbol for the coming turn. Every state names the lane it sits in and is addressed by it. `PinConst`, the parked variable-based state ops and the two states that carried nothing are deleted.
- **ONNX: Symbolic dimensions use rationals.** `dim_expr` is backed by num-rational with a nom parser, `floor` is out of the TDim parser, and ONNX `dim_param` is parsed as a rational and translated to a TDim explicitly. TDim "floor" is retired.
- **Tensor data paths**: `Tensor::fill_slice`, the `at_prefix` slice variants, slicing and broadcasting by contiguous runs instead of ndarray views/copies, one-datum blocks copied inline in `stack_tensors`, and tiling by slice assignment.
- Perf: 1x1 convolutions stay on eager im2col, lazy im2col is preferred when the matmul has a single row panel, depthwise deconvolution is fused into a `DepthwiseDeconv` op instead of an outer-product einsum, `Pow` against a uniform exponent lowers to a `PowConst` unary op (with NNEF serialization), binary by-scalar reads the scalar in place for short groups, `Gather`'s block copy skips slice copies for one-datum blocks, and `LstmEpilogue` sizes its row loop from the state.
- Perf: `OptScan` passes the input handle through and hands the body output out directly when a single iteration covers the whole axis.
- **ONNX GRU**: the standard cell is fused into one `GruEpilogue` op.

### Streaming / pulse

- Perf: `PulsePad` skips its copy and symbol re-resolution on pass-through pulses.
- Work-in-progress: Laned/batch execution for increased parallelism.
- `PulsedAxisSlice` is a typed op; `Delay` and `PulsePad` state (CPU and GPU) is addressed by lane; GPU pulses are edge-padded from the right frame.
- The pulse proptests are a suite, CI repeats the pulsed cases over `TRACT_RUNTIMES` and runs the pulsed NNEF cases on device, and the CLI brings a node's pulse output to host before slicing it.
- BatchifyDataTree transoform: A model's data-free wires now get the batch axis.

### GPU

- **Metal**: skinny f16 matmuls route through a port of MLX's `gemv_wide`; contiguous `softmax_nd3` gets a fast path.
- CUDA is optional in the Rust facade and in `tract-ffi`.

### NNEF / ONNX

- ONNX loader options are carried as JSON and can be passed from the facade.
- Fix: **average pooling round-trips lost `count_include_pad`.** The serializer wrote every border as `ignore` and the deserializer built every `SumPool` with the flag false, so a pool that counts its padding came back dividing by the real elements alone (a 9/4 error on a 3x3 window holding four values), silently. The flag now rides the NNEF `border` argument: `constant` counts the pad, `ignore` leaves it out of both sum and divisor.
- Fix: ONNX `Reshape` honours `allowzero`, rejects a `-1` that divides a zero remainder, and rejects a target shape keeping a negative dimension.
- Fix: `GatherNd` output shape inference; GRU keeps the cell shape on the output update.

### CLI / diagnostics

- `hwbench` can bench the portable kernels; a new dump reports what mmm selection answers for every machine at once, drawn as a kernel matrix with one coloured cell per machine, with the cells that are closed on purpose marked as such.

# 0.23.5 - 2026-08-19

### GPU

- **Metal Sdpa**: fused attention via ported MLX kernels.
- **Metal pooling**: max/average pooling kernels, including channels-first tensors.
- **Metal Resize** runs on GPU; multi-axis `Reduce` split into single-axis reduces; `reduce_nd3` threadgroups sized from the reduced axis; missing bool `BitAnd`/`BitOr`/`BitXor` kernel instantiations added.
- **CUDA Gated DeltaNet.** Recurrent decode kernels for Qwen3.5, shared with the Metal implementation; legacy Qwen3.5 primitive names accepted on import; example decoder runner in `examples`.
- Fix: `CudaGgmlGemm`'s contraction-dim check relaxed from strict equality to `compatible_with`.
- Fix: cuDNN conv scratch kept off the `Send` boundary (`State`/`OpState` are now `Send + Clone` directly).

### CPU / linalg

- **Matmul kernel picker replaced with a per-architecture `LinearCostModel`**, fit with non-negative least squares from on-device measurements — x86 vendor cohorts, per-Apple-chip models, and small/large seed classes for cortex-a53/a55/a7/a9. The old MLP picker is retired. New `cost-model gather/fit/regen` and `hwbench` CLI subcommands support calibrating and auditing kernel choice on new hardware; matrix-vector (n=1) dispatch gets its own dedicated cost model.
- **New kernels**: AVX-512 and AVX2+FMA SiLU; a full AVX (no-FMA/no-AVX2) f32 tile family plus sigmoid/tanh, covering Sandy/Ivy Bridge and Bulldozer-era x86_64 (1.9–2.6x over the generic fallback); a 128-bit VEX int8 kernel for that same no-FMA tier; ARMv7 NEON fused SiLU; ARMv7 NEON int8 matmul kernels wired into the picker; NEON/generic `silu_f16` and `sigmoid_f16` fallbacks for non-fp16 aarch64; `Q4_0::w4a8_gemv` (int8-dot decode GEMV).
- **ARMv7 NEON pack transpose** for k-contiguous tiles (skipped below a small-block threshold to avoid regressing tiny shapes).
- **Row-major output store tile**, opt-in for aligned bulk stores and used by the Apple AMX f16 kernel.
- Squeeze/reshape ops fuse directly into `OptMatMul`'s store instead of running as separate ops.
- Cache-block budgets for the L2/L3 tiers now account for cluster-shared caches and are decoupled from parallel chunking; parallelized `OptBin*` binary fast paths.
- Fix: **activation range bugs across every backend.** Tanh, Sigmoid, and the fused SiLU/GELU kernels could produce values outside their mathematical range on saturating tails — fixed on x86_64 (AVX, AVX-no-FMA), ARM32/ARM64 NEON, WASM, and the scalar generic path, with new range-assertion tests.

### Transformers / LLM

- **Quantized KV-cache storage** (`QuantizedDynKeyValueCache`, int8/int4 packed) with cache-cost reporting; attention-sink tokens stay unquantized.
- Flash Sdpa (f16-accumulator) now also covers grouped-query attention, and the GQA broadcast fusion looks through cache-read `Cast`/`ApplyRope` ops instead of requiring the KV cache directly under the repeat-interleave chain.
- `examples`: nemotron-3.5 multilingual streaming ASR example (batch encoder support, `t2n>=0.24` exports)

### Core / NNEF / ONNX

- **ONNX Resize**: opset 18/19 completed, opset-10 asymmetric coordinates, and the `tf_half_pixel_for_nn` coordinate mode; nearest-mode now only lowers to `Tile` when that actually replicates pixels.
- `NonZero` moved to `onnx-opl` with NNEF serialization.
- `GatherElements` gets a last-axis fast path; `ScatterNd` and `Gather` block-copy paths now handle a non-trivial outer dimension.
- `nnef` patch transforms can rewire any named wire, not just graph inputs.
- Const-fold memory budget halved to 4 MiB and is now bounded by memory rather than element count.
- Fix: `DequantizeLinearF32` no longer leaks the input's integer constant onto the F32 output fact, which tripped the outlet fact-consistency check inside a `Scan` body.
- Fix: quantized pointwise (1x1) convs on the Metal/CUDA exec path keep their bias — the einsum→`PrefixMatMul` fusion dropped it, so that fold is now skipped there in favour of the standard requant chain.
- Fix: `DatumType::with_qparams` no longer flips `QU8` to `QI8`; a requantized unsigned tensor stays unsigned.
- Fix: quantized `Sign` returns 0 at the zero point.
- Fix: malformed ONNX `TensorProto`/`GraphProto` attributes return an error instead of panicking; minimum-arity checks for `Concat`/`Squeeze`/`Gemm`; shape inference no longer panics when operands are missing; raw tensor data whose length doesn't match its declared shape is rejected.

### CLI / diagnostics

- **`hwbench`**: M,K,N[,dt] matmul shape probing, `--json` output, an `--assert` gate for CI, a curated default battery, and real memory-bandwidth measurement.
- **`cost-model gather` / `fit` / `regen`** subcommands for the new `LinearCostModel` (see CPU/linalg above).
- **`bench-diff`** subcommand and `bench-compare.sh` for comparing two bench runs.

# 0.23.4 - 2026-07-08

### Security / deps

* RUSTSEC-2026-0204: bump crossbeam-epoch to 0.9.20 (invalid pointer deref in
  `fmt::Display` for `Atomic`/`Shared`) (#2454).
* RUSTSEC-2026-0190: bump anyhow to 1.0.103.
* RUSTSEC-2026-0186: dependency refresh.
* Drop the `ggml` dev-dependency, removing the memmap2 0.5 RustSec advisory.

### GPU

- **CUDA per-thread streams.** Each thread gets its own non-blocking stream;
  cudarc cross-stream event tracking is disabled and constant uploads are
  drained at prepare, cutting cross-stream synchronization overhead.
- **Metal GGML matmul runs in f16.** f16 activations/output for the GGML matmul
  (no more f32 round-trips), with the f16/f32 branch hoisted out of the hot loop
  and activation selection done at runtime rather than by template.

### CPU / linalg

- **Intel AMX GEMM kernels (x86_64).** int8 (`avx512amx_mmm_i32_8x8` / `16x16`)
  and bf16→f32 (`avx512amx_mmm_f32_16x16`, TDPBF16PS) matmul micro-kernels with
  shape-adaptive dispatch (16x16 for large, 8x8 for small), CPUID cache-size
  detection, and oneDNN-style prefetch. The AMX bf16 f32 path is opt-in via
  `TRACT_AMX_BF16`.
- **AVX-VNNI int8 GEMM kernels.** `avxvnni_mmm_i32_8x8` (ymm) and a zmm 16x16
  AVX-512-VNNI kernel, the latter gated on runtime-probed dual 512-bit FMA
  presence (`TRACT_AVX512_FMA_UNITS`).
- **Cache-aware L3 blocking.** LLC/SLC-aware budget for the L3 outer blocking
  tier, gated on the working set actually spilling the LLC (#2352).
- **Q1_58 ternary block-quant (BitNet b1.58)** and `Q4_0::w4a8_gemv` (W4A8
  int8-dot decode GEMV). (The former Q1_58 label was renamed to `Q2_0_T`.)
- **Separable average pool.** Concrete-geometry pool codegen plus an opt-in
  separable avg-pool, with an NHWC kernel.
- **SIMD ReduceMin** mirroring the existing max reducer.

### Transformers / LLM

- **In-place KV cache.** Opt-in runtime-fused `InPlaceKvSdpa` op.
- **Fused int4 MatMulNBits.** ONNX `MatMulNBits` int4 now routes through the
  fused Q4_0 block-quant matmul.
- **Speculative decoding example.** `examples/causal_llm` gains n-gram + draft-
  model speculative decoding.

### Core / NNEF / ONNX

- **NeMo FastConformer streaming.** ONNX loader support for cache-aware
  streaming FastConformer graphs.
- **ONNX model metadata** exposed in `Graph.properties` (#2408).
- **ONNX DFT**: fix onesided DFT shape inference and slice axis
- Fix: `SimplifiedLayerNormalization` now maps to RMSNorm instead of LayerNorm
  (#2409).
- Fix: `Iff` constant-condition declutter broadcasts the selected branch to the
  op's output shape when it is narrower than the broadcast result.
- Fix: `MultiBroadcastTo` swap-with-`AxisOp` declutter no longer panics when the
  broadcast adds leading axes (rank-mismatch and out-of-range guards).
- Fix: `ScatterNd::eval` mutates in place instead of round-tripping the
  destination through an owned ndarray (two fewer full copies per eval).
- NNEF: warn on assertions bounding symbols absent from every tensor shape.

### CLI / diagnostics

- **`list-knobs` subcommand** listing all tunable env-var knobs, backed by a new
  central knob registry in `tract-data`; every knob static is now named after
  its `TRACT_`-prefixed env var.

# 0.23.3 - 2026-06-19

### GPU

- **Native STFT / FFT on GPU.** Backend-agnostic `GpuStft` (CUDA + Metal) backed
  by a 512-point Stockham FFT kernel, generalized to power-of-two frames
  (256/512/1024/2048), plus inverse FFT and lowering of the standalone `Fft` op.

### CPU / linalg

- **SVE2 RmsNorm.** VLA SVE2 `rms_norm_f32` kernel for aarch64 SVE2 hosts.

### Transformers / LLM

- **KV-cache quantization (KIVI-style).** `QuantizedKvSdpa` op with packed u8
  storage and configurable bit-width, an auto-wiring transform, and NNEF
  de/serialization round-trip.

### Core / NNEF / ONNX

- **Resize / GridSample in core.** A clean `Resize` subset and `GridSample` moved
  into `tract-core`: f16 resize, a `sizes` input on `tract_core_resize`, a clamped
  resize floor for negative source coordinates, and a retained `grid_sample` alias.

# 0.23.2 - 2026-06-16

### Security
* fix for  [CVE-2026-55832](https://github.com/sonos/tract/security/advisories/GHSA-h668-6x6g-f8r5) in tract-onnx (moderate): lack of sanitation in ONNX split tensor file paths.

# 0.23.1 - 2026-06-10

### Security
 * fix for [CVE-2026-55093](https://github.com/sonos/tract/security/advisories/GHSA-x5mv-8wgw-29hg) in tract-nnef (moderate): validation of tensor shapes in NNEF .dat files to prevent of multiplication overflow in buffer size computation.

### CPU / linalg

- **int8 GEMM kernels across backends.** aarch64 SDOT (`FEAT_DotProd`), x86_64
  AVX-512-VNNI (`avx512vnni_mmm_i32_8x8`), and ARM SME2 SMOPA
  (`sme_qmmm_i32_32x32`) int8→i32 matmul micro-kernels.
- **AVX-512 element-wise + reduction kernels.** Dedicated AVX-512 kernels for the
  f32 and f16 activations (sigmoid, tanh, hardswish, silu, gelu, leaky_relu),
  `erf`, `max`, and fastcompact `softmax` (f32 + f16). On AVX-512-FP16 hosts, a
  native-f16 `hardswish` kernel is plugged in where it wins.
- **Fused RmsNorm.** A single 2-pass kernel replaces the
  MeanOfSquares+Add+Rsqrt+Mul composition for trailing-axis f32/f16 RmsNorm —
  AVX-512 on x86_64, NEON on aarch64, scalar generic elsewhere.

### GPU

- **Constant `Pad` on GPU.** Backend-agnostic `GpuPad` (CUDA + Metal) via the
  generic `copy_nd` path; constant mode only (Reflect/Edge stay on host).

### Transformers / LLM

- **Sliding-window attention.** Bounded sliding-window KV cache (ring buffer) and
  a fused `WindowKvSdpa` op for windowed decode, with an auto-wiring transform
  and NNEF ser/de.
- **CPU FlashSdpa**: contiguous P·V GEMM, head-parallel execution, and a
  sequence-length lowering heuristic.

### ONNX

- **GroupQueryAttention**: accept `local_window_size` (banded mask).
- **RotaryEmbedding**: handle the `com.microsoft` contrib op.

### Pulse / streaming

- **FFT/STFT pulsification on non-FFT axes** via `Fft::axes_mapping` /
  `Stft::axes_mapping` (dedicated pulsifier dropped).
- **Scan**: caller-managed recurrent state is now detected by graph reachability
  (and auto-enabled from ONNX) rather than an import flag;
  `force_scan_external_state` decoupled from sequence concretization; stream
  symbol substituted in the Scan body during pulsification.
- **MultiBroadcastTo**: linearity-checked per-pulse size on the stream axis.

### Build / CI

- Toolchain consolidated on `rust-toolchain.toml` (stable channel); MSRV derived
  from `Cargo.toml` `rust-version`; `cargo fmt` checked with stable.
- Contributor docs added (`CLAUDE.md` / `AGENTS.md`).

# 0.23.0 - 2026-05-1

This section lists changes since 0.23.0-dev.5 only; the dev.2…dev.5 sections below cover the rest of the 0.22.x→0.23.0 delta.

### API — breaking

- **`concretize_symbols` / `substitute_symbols` renamed to `set_symbols`.** Affects `TypedModel::set_symbols`, the `SetSymbols` transform (was `ConcretizeSymbols`), and the `--transform set_symbols=...` CLI form. No deprecation aliases — call sites must be updated.
- **`default` runtime renamed to `cpu`.** `runtime_for_name("default")` still resolves to the CPU runtime (ad-hoc alias), but `Runtime::name()` returns `"cpu"`. JSON loading configs and `--loading-config-path` payloads that pin `"default"` keep working.
- **`nnef().with_tract_core()` removed.** The `tract_core` extension is opt-out since 0.23.0-pre — call `disable_tract_core()` instead, or just drop the `with_tract_core()?` line.


### CPU / linalg

- **ARM SME backend (ARMv9.2-A).** New `linalg/arm64/sme` module provides SME GEMM (Phase 1) and SME2 GEMV (`sme_mmv_f32_64x1`, Phase 2A) micro-kernels for Apple M4+, Cortex-X4, and other ARMv9.2-A+ chips. Dispatch is gated on a 512-bit streaming vector length at runtime; SME2 assembler detection skips kernels when the assembler lacks support. Force via `TRACT_CPU_AARCH64_KIND=applem` (or `generic` to disable).
- **ARMv9 SVE**: f32/f16 GEMM+GEMV and int8→i32 GEMM+GEMV kernels
- **Apple AMX: shape-aware dispatch.** AMX kernel selection is now M/N/K-aware at runtime, yielding 5–43% wins across canary models.
- **NEON element-wise kernels.** `HardSwish`, `SiLU`, and `GELU` get dedicated aarch64 NEON kernels wired as single graph ops.
- **x86_64.** M-aware kernel picker; AVX-512 GEMM routed to the 16×8 / 32×5 / 32×6 kernels.
- **WASM SIMD.** Relaxed-SIMD FMA in all MMM kernels; 32×1 GEMV kernel (8 v128 accumulators, 8-way ILP); vectorised sigmoid and tanh; `rustfft wasm_simd` enabled. Low-accumulator MMM paths recover 8–23% under `+relaxed-simd`; M-band GEMV dispatch woken up (30–37% on small-M). `Executor::RayonGlobal` for `wasm-bindgen-rayon`.
- **WASM**: relaxed-dot int8 fast path + PackedI8K4 + SIMD int8 matmul.
- **Multithreaded GEMM.** TLS borrow and sync hoisted out of the per-tile inner loop; 2D chunked dispatch with a small-MMM threshold avoids rayon overhead on small operands.
- **im2col.** Contiguous-x fast path for valid (zero-padding, unit stride) convolutions; grouped lazy im2col extended; depthwise convolutions excluded from lazy im2col path; N=1/2/3 zone dispatch for depthwise.
- **General.** Same-shape fast path in `BinMiniOp::generic_eval`; `rbytes=96/128` fast paths for mn-major packing.
- **EinSum** Fold contiguous same-role axes in standard codegen.
- **BLAS / SGemm integration dropped.**
- **Cache-adaptive 2D-blocking** for the single-thread MMM tile walk; per-OS L2-size detection on Linux.

### ONNX

- `Resize`: `pytorch_half_pixel` coordinate transformer.
- `Reshape` with 0-dims and rank change fixed (issue #2104).
-  Support for GroupQueryAttention, MultiHeadAttention, MatMulNBits (4-bit), SkipLayerNormalization, SimplifiedLayerNormalization, BiasGelu / FastGelu /
  QuickGelu, LpNormalization, MeanVarianceNormalization, GroupNormalization, RotaryEmbedding, opset-24 Attention, Swish, Mish, Gelu, RMSNormalization.
- LayerNorm: fixed output dtype mismatch with F16 inputs.

### NNEF

- Fix serialisation cycle for `ConvInteger`, `SameLower` padding convolution, and `QLinearConv`.
- `tract_core` NNEF extension is now **opt-out**: the operator set is registered unconditionally; `--nnef-tract-core` is accepted as a no-op for backwards compatibility.

### Pulse for chunked attention layers (experimental)

- **`pulse::Blockify` rewrite pass.** Translates block-diagonal multi-time-axis subgraphs into chunk-parallel form: recognises quadratic sections (EinSum terminators, `DiagGather` initiators, banded masks, Softmax body chains) and rewrites each into a per-chunk section. Covered by ex01–ex10 synthetic harness cases.
- **`DiagGather` op**: causal skew-trick gather with ROI-driven narrowing and re-anchoring.
- **`WindowOnAxis` op**: windowed gather over the streaming axis with configurable pad value.
- **`AxisOp::Reshape` pulsifier**: auto-inserts alignment `Delay` on streaming-axis size change.
- Stream-axis LCM merge + slope-based per-pulse sizing for `Range`.
- **Scan body state reused across iterations** instead of reallocated per step.
- **`scaled_masked_softmax`** gains a `bool`-mask variant and a `post_softmax_mask` variant on both cuda and metal.
- **`GpuPulsePad`**: stride-aware initial copy fixes 26% drift on pulsified encoders where a fused move axis fed a non-contiguous view to the pad.

### Runtime / plan

- Per-node shape resolve skipped once all symbols are bound.
- `TDim::Sym` fast-path in shape resolve; lock-free `guess_scenario` on empty scope.
- `PropagateRoi` iterates to fixed point and simplifies.
- **Virtual runtime names `gpu` and `gpu-or-cpu`.** `runtime_for_name("gpu")` returns the first available GPU backend (cuda or metal) or errors; `"gpu-or-cpu"` falls back to CPU if none is present.

### Scan

- No longer auto-sets `external_state` on RNN / LSTM / GRU import.
- `force_scan_external_state` ad-hoc transform added; `seq` symbol concretized before forcing.
- Single-loop `Scan` not inlined unless state management is external.

### CLI

- `--set X=value` now accepts full TDim expressions (symbols, arithmetic), not just integer literals.

### Documentation

- `doc/pipeline.md`: Declutter vs Lowering breakdown; per-runtime variations; timing pitfalls.
- `doc/symbolic-shapes.md`: TDim, Symbol, and how to bind them.
- `doc/op.md`: working with a `Tensor`'s data.
- `doc/cli-recipe.md`: `--audit-json`, `--save-outputs`, timing pitfalls, environment-variable table.
- `README.md`: refreshed — current runtimes, modern examples table, Python bindings section, torch-to-nnef pointer.

### Supply chain / build / CI

- **`Cargo.lock` tracked.** All workspace + binary builds are now reproducible against the same dependency snapshot.
- **SBOMs on release binaries (CycloneDX + SPDX).** `tract-cli` release binaries are built with `cargo-auditable` (Rust dep tree embedded in the `.dep-v0` section) and shipped alongside CDX + SPDX SBOMs generated by `syft`. Both SBOMs are signed via GitHub attestations (`actions/attest-sbom` + `actions/attest-build-provenance`).
- **PEP 770 SBOMs in Python wheels.** Wheels are built with `cargo-auditable` and have `sbom.cdx.json` + `sbom.spdx.json` injected into `.dist-info/sboms/` per PEP 770.
- **Release builds pinned to current stable rustc** via `dtolnay/rust-toolchain@stable`.
- **`cargo-deny` lints wired up for `tract-cli`.**
- **zizmor SARIF upload** to GitHub's security tab.


# 0.23.0-dev.5 - 2026-04-22

### API — breaking

- **`ndarray` removed from the `tract` and `tract-proxy` public APIs.** `tract::prelude::tract_ndarray`, the `Tensor::view*()` methods, and the automatic `TryFrom<ndarray::Array> for Tensor` impls are gone; neither crate drags an `ndarray` version into its public surface. Downstream crates that want `ndarray` ergonomics invoke **`tract::impl_ndarray_interop!()`** (or **`tract_proxy::impl_ndarray_interop!()`** for the FFI-backed API) at their crate root — the macro expands in the user's scope, so the `ndarray::*` types it references resolve against the *user's* `ndarray` dependency. It generates a `Tract` trait (`arr.tract()? -> tract::Tensor`) and an `Ndarray` trait (`tensor.ndarray::<T>()?` for dynamic-rank view, plus `ndarray0..ndarray6` for rank-specialised views — `ndarray0` is new and covers scalars). The macro also accepts an optional path argument — `tract::impl_ndarray_interop!(ndarray_017)` — for Cargo renames or multi-version setups. Migration: replace `view()` with `ndarray()`, `view1..view6` with `ndarray1..ndarray6`, `tensor(arr)?` / `arr.try_into()?` with `arr.tract()?`.

 ### Examples

  - **Examples migrated to the `tract` facade and reorganised.**
  - **TensorFlow and TFLite examples moved to a dedicated Legacy section** — the `tract` facade intentionally doesn't expose those formats.

  ### GPU runtimes

  - **CUDA setup diagnostics.** `tract-cuda` now logs the CUDA driver library path + API version, resolved `CUDA_HOME`, CCCL
  root, NVRTC target arch, full NVRTC opts, device name + compute capability + global memory, cudart / cuBLAS / cuDNN versions —
  all at INFO level (`RUST_LOG=tract_cuda=info`). Per-library cudarc presence probe names the missing sub-library (driver,
  cudart, nvrtc, cublas, cudnn) on failure, and cuDNN is now covered (was previously deferred to first op). The initial
  driver+probe check is cached so `Runtime::check()` and `Runtime::prepare_with_options()` don't re-run it. The toolkit
  include-dir resolver also probes `<cuda_home>/targets/<arch>-<os>/include/` so CUDA 13 installs without the legacy `include/`
  symlink resolve. Error messages name the matching NVIDIA apt package at the host's actual runtime version (e.g.
  `cuda-cccl-13-0`, `cuda-cudart-dev-13-0`).
  - **CUDA** locked runtime dependency:`cuda-cccl-13-0`, `cuda-cudart-dev-13-0`, `libcudnn9-cuda-13`, on top of "standard" nvidia/cuda `runtime` base ships)

  ### TDim

  - **TDim: distribute division over `Add` when every term divides.** Simplification now pushes `(a + b + c) / d` through to `a/d
   + b/d + c/d` when each term is divisible, catching shapes that previously stayed as opaque `Div` nodes.

# 0.23.0-dev.4 — 2026-04-20

### API

- [MSRV] **MSRV bumped to 1.91.0** (for `const TypeId::of`).
- **`patch` transform** — generic NNEF-syntax model surgery.
- **`select_outputs` transform** — rewire model outputs via transform config.
- **`freeze_into`** — zero-copy `State` freezing; `FrozenState` wrapped in the public API.

### Examples

- **Stable Diffusion 1.5** (txt2img), **Stable Diffusion XL**, **Stable Diffusion 3 Medium** end-to-end examples, with GPU validation on cuda-lovelace CI.
- **nemo-nemotron-asr** example and harness, including a pulsified preprocessor. (WIP)

### GPU runtimes

- **CUDA 12** support is dropped.
- **CUDA 13** support. (cudarc 0.19, `cuda-13000` feature gate, NVRTC `include/cccl` paths, cubin cache namespaced by `REQUIRED_CUDA_API`).
- **f16 CUDA conv** (generic + cuDNN 2D) with LayerNorm/Gemm f16 fixes; group restriction lifted.
- **CUDA copy kernels**: repack grid axes to avoid `gridDim.z` overflow. Multi-axis Reduce split into sequential single-axis reduces.
- **Generic direct convolution kernel for Metal.**
- **GPU factorization**: binary/element-wise/array/pulse ops factored into the shared `gpu` crate (`GpuDelay`, `GpuPulsePad`, cast, rotate_half, softmax, rms_norm, gelu_approximate). `BinOp/UnaryOps` enums replaced by `&dyn BinMiniOp / ElementWiseMiniOp`. Sync helpers extracted from CUDA/Metal.
- **`--assert-all-gpu` CLI flag**, enabled in CI.

### Notable internals changes

- **`DatumType::Opaque` removed.** Exotic storage now flows through `TypedFact::exotic_fact` and the `TensorStorage` trait. `OpaqueFact` → `ExoticFact`, `data/src/opaque.rs` → `data/src/exotic.rs`. `is_opaque()` split into `is_plain()` / `is_exotic()` at both tensor and fact level.
- **`Dense` terminology renamed to `Plain`** (`StorageKind::Dense`→`Plain`, `Other`→`Exotic`; `try_as_dense()` boolean checks → `is_plain()`).
- **Graph output-selection API renamed**: `set_output_outlets` → `select_output_outlets`, `set_output_names` → `select_outputs_by_name`, `with_output_names` → `with_outputs_by_name`. Public `set_output_names` dropped.
- **liquid → minijinja** migration across linalg, nnef and cuda; `liquid` dropped from the workspace.

### Symbolic shapes / TDim

- TDim simplification: flatten `MulInt` into `Mul`, distribute `Mul` over `Add`, fix `Min/Max inclusive_bound` dropping unknown terms.
- Fix i64 overflow panics in TDim arithmetic.
- Reduce TDim comparison variants to `Ge` + `Eq`.
- **Symbolic value propagation** via `TypedFact.uniform_tdim` — folds `Iff` in preprocessors via uniform_tdim.
- STFT pulsifier; fixes for `Slice` with symbolic start, `PulsedAxisSlice` preserving symbolic stream dim, `PulsedSameAxisConcat` source-model stream input detection, `MultiBroadcastTo` per-pulse size with multi-axis pad.
- Pulsify `Slice` when the input is non-streaming but `end` contains the stream symbol.
- CLI: `compare --stream` skips intermediate nodes whose streaming axis was optimised away. new `--drop-partial-pulse` flag for last partial pulse.

### New ops / op enhancements

- **Resize**: cubic interpolation mode, `exclude_outside`, `AlignCorners` for non-integer scales, 9 new ONNX test cases; NNEF serialization for sizes-based Resize; nearest-neighbor integer-scale decluttered to `Reshape+Tile+Reshape`. Moved to `onnx-opl`.
- **ScatterNd / ScatterElements**: `reduction` attribute support.
- **ONNX Constant**: `value_ints`, `value_floats`, `value_string(s)` attributes.
- Neutral/absorbing elements added for boolean and bitwise ops.

### CLI additions

- **`dump --audit-json`** — machine-readable model dump.
- **`dump --summary` / `-s`** — condensed dump mode.
- **`--timeout`** — process watchdog on the `tract` CLI.

# 0.23.0-dev.3 — 2026-03-20

### Breaking changes

- **`Value` renamed to `Tensor`** across the entire public API surface (Rust, C, Python). The deprecated `Value` alias has been removed.
- **Crate renamed: `tract-rs` → `tract`** — update your `Cargo.toml` dependency accordingly. The CLI binary is now `tract-cli` (previously `tract`).
- **`into_tract()` renamed to `into_model()`** in all API layers.
- **`DatumType` variant names shortened** — the `TRACT_DATUM_TYPE_` prefix is dropped (C API).
- **Deprecated state methods removed**: `init_states()`, `state_initializers`, and the `n_states` parameter are gone from `State` trait and `RunTensors`.
- **Python**: `set_symbols` and `pulse` methods replaced by typed transform classes; `TransformSpec` is now an abstract base class.

### Improvements

- **`UnfoldKeyValueCacheTransform`** — explicit KV-cache I/O mode now available as a first-class transform (CLI: `--transform unfold-kv-cache`).
- **Structured `NodeFilter`** for `FloatPrecisionTranslator` — replaces raw filter strings.
- Python docs migrated from mkdocs to **Sphinx** (hosted on GitHub Pages with version switcher).
- New GPU inference section (CUDA example, `Runtime` usage).

# 0.23.0-dev.2 - 2026-02-18
* This is a pre-release release. It will be a pretty big one, here are some hilights.
  * New public api: tract-rs should be the main point of entry for any new project. A caveat: it does support most of tract simple uses as is, but some specialized sections like state management and model transforms are not satisfactory yet, so the real 0.23.0 will presumably break these again. The plan is that this facade will be tract public API, and that it will be the only surface under semver rules. Up to there is was essentially everything `pub`, which boils down to mostly "everything".
  * GPU: The new API puts forward the Runtime trait. It allows running models on GPU (runtimes "cuda" and "metal" offser some support, while "default" is the CPU runtime). See https://github.com/sonos/tract/blob/main/examples/nemo-parakeet-asr/src/main.rs#L21 for an example. Instead of calling into_runnable(), use Runtime::prepare().
  * Additionally, the internal API compatibility is broken in many places (e.g. RunnableModel always takes the model as an Arc<TypedModel> while it was accepting AsRef before). As you're going to need to fix code to upgrade, it is recommended to try and use the new "tract-rs" facade (please tell us if the current API coverage is not enough, or awkward to use).
* [Breaking][MSRV] MSRV bumped to 1.89.0
* [linalg] Avoid panic in Apple sysctl-based feature probing (AMX detection).

# 0.22.1 - 2026-02-23
* [backport] Small bug fixes release (Slice decluttering bug)

# 0.22.0 - 2025-08-25
* [Breaking][MSRV] MSRV bumped to 1.85.0
* port to edition 2024
* bump virtuaally each and every dependency
* (wip, experimental) cuda support for llm

# 0.21.14 - 2026-02-23
* [backport] Small bug fixes release (Slice decluttering bug)

# 0.21.12 - 2025-04-10

* multithread matmul is feature gated now ("multithread-mm" on linal)
* full hand made arm64 f32-accumulator matmul kit
* more auditing improvment around einsum and its matmul translations
* bugfix in matmul translation and gather
* more test-rt-level coverage of low-level matmuls (metal and cpu)
* memory arena improvements (metal)
* q40 for convolution weights


# 0.21.11 - 2025-03-19

* [cli] augment audit capabilities for mm implementation choices
* revisit matmul kernel selection
* improve gather with compressed inputs
* revisit slice bubbling up to unlock optimisations
* fix a bug around flipping substractions
* support for left q40 input in arm64 f32 accumulating kernels (unlocks q40f32 compression on arm64)

# 0.21.10 - 2025-02-21
* WIP llm testability (--approx-custom)
* [metal] ggml-ported kernels
* WIP einsum-to-matmul testability
* optimisation around reduce<sum> impacting some modern/exotic normalisation layers
* WIP towards better handling of shared weights (e.g. embeddings duplication)

# 0.21.9 - 2025-01-08
* [metal] experimental profile
* [cpu] new versatile (mmm/mmmv) kernels combinations for various architectures
* [metal] scaled-masked-softmax detector and impl


# 0.21.8 - 2024-12-05
* [linalg, compression] introduce mmm kits
* [linalg] (wip) rework f16 on non-f16 machines
* [linalg] element-wise binary operators optimisation
* [core, compression] gather with compressed weights
* [metal] new kernels
* [metal] new memory management
* [nnef] opt-in deterministic tar encoding

# 0.21.7 - 2024-09-23
* [metal] (experimental) introduce partial support for Apple Metal
* [core] Potential internal API breaking changes (operator names, comparison ops refactored)
* [data] (experimental) Smarter TDim simplification, handling of Min and Max. TDim assertions for simplifications.
* [data] (experimental) WIP around multiple scenarios (modes) for LLM inference
* Extra examples
* [linalg] (experimental) kernels targetting LLM block-quantized tasks (inc. intel 32x1 q40f32)

# 0.21.6 - 2024-07-24
* [data] Rework tdim and symbols, introduce inequalities assertions, min and max operators
* [data] Generalize Blob usage in Tensor
* [linalg] Rework reduce implementation, introduce more generic binary ops support (wip)
* [linalg] Introduce multithreaded matrix multiplication runner
* [linalg] Introduce Q4_0 block quantization for weights (wip)
* [linalg] Introduce AMX f16 kernels, Neon Q40F16 kernel (experimental)
* [linalg] wasm f32 4x4 kernel 
* [core] Introduce Opaque and OpaqueFact to escape Tensor and TValue formalism
* [core] generalize/improve float precision translator, with translation filter
* [core] Introduce garbage collecting in patch application, new compact algo, and rework constant propagation to spare memory
* [core] Rework packed format and packing metadata
* [linalg/core] Introduce multiple packing format for matmul kernels
* [core] Work In Progress refactoring binary, towards more optimized execution strategies
* [nnef] inequalities assertions extension, q4_0 extension
* [tflite] plug in tanh and sigmoid

# 0.21.5 - 2024-05-11
* [TFLite] fixes for fully connected and max pool layers
* Allow opting out of new memory friendly execution order optimisation

# 0.21.4 - 2024-04-23
* More memory/cache friendly execution order
* Several fixes around symbolic dimensions computation (some should help with attention models)

# 0.21.3 - 2024-04-03
* [AMX] Put AMX for iOS behind a feature gate ("tract-linalg/apple-amx-ios").

# 0.21.2 - 2024-03-29 (yanked)
* [ONNX] Support for external storage of tensors with offset and length
* [ONNX] Lots of fixes around binary quantized operators (add, mul, etc)
* [PY] Fix python source distribution
* [AMX] Activate AMX on iOS
* [API] Introduce transforms in external api
* [BLAS] Introduce a simple BLAS transform for Matrix multiplication
* [F16] Introduce a Reduce<MeanOfSquares> that solves many L2 normalization errors in f16

This version has been yanked to revert systematic activation of AMX on iOS. AMX is a private API and Apple may reject an App that performs AMX instructions.

# 0.21.1 - 2024-02-08
* [ONNX] Support for external storage of tensors with offset and length

# 0.21.0 - 2024-01-16
* MSRV is now 1.75.0
* [internal] ConvUnary and MatmulUnary are replaced by binary, potentially dynamic equivalent

# 0.20.22 - 2023-11-28
* [ONNX] LayerNormalization support

# 0.20.21 - 2023-10-31
* [ONNX] ignoring output shapes is now the default
* 

# 0.20.18 - 2023-08-30
* [intel] fix in AVX512F matrix vector product
* [tflite] alpha, embryonic support. some convolutional models working.
* [kaldi] remove abandonned kaldi experimental support
* [refactoring] Runtime abstraction and runtime-targetting tests
* [refactoring] Refactoring Python and C API around a possible tract-api. Introducing dylib support.
* [pytorch compat] fixes around node names starting by / (bug triggered by recent pytorch versions)

0.20.7 to 0.20.17 are misfires

# 0.20.6 - 2023-06-09
* Bug fixes, fix display of If operator

# 0.20.5 - 2023-05-26
* Various bugfix around Einsum
* Einsum now has functions to translate to MatMul and other axes manipulations

# 0.20.0, 0.20.1, 0,20.2, 0.20.3 - 2023-04-25
* [optim] 32x32 f32 AMX kernel (for Apple Silicon M family)
* [optim] bunch of AMX512F kernels (square, skinny, vector)
* [ONNX] introduce Trilu, TopK
* [NNEF/OPL] submodel loader
* [ONNX] support alternative layout for LSTM (layout=1, batch becomes first axis)
* [ONNX] If operators with dynamic condition (very basic optimisations, no nnef support yet).

# 0.19.9 & 0.19.10 - 2023-04-17
* HardSwiwh ONNX, tract_core_hard_swish in NNEF/OPL
* introducing tract_core_submodel in NNEF/OPL
* JSON resource loader in NNEF/OPL
* Profiling API tweaks
* `--folded` view for model command line dump (hide Scan loops)

# 0.19.8 - 2023-03-27
* Various bug fixes

# 0.19.7 & 0.19.6 - 2023-02-24
* more bug fixes
* wip on python doc auto-deploy

# 0.19.5 - 2023-02-22
* 0.19.3 and 0.19.4 are release misfires
* lots of bugfixes following 0.19 big changes
* introducing the JSON NNEF resource

# 0.19.2 - 2023-01-30
* [NNEF/OPL] introduce json resource loader
* extend Complex number support (under a feature flag)

# 0.19.1 - 2023-01-23
* [nnef] new identifier syntax is now opt-in for serialization (both accepted at loading)
* alpha-level C interface. how and how to deploy it (where to put the .h, whether or not to build and ship dylibs)
* alpha-level python interface. deployed on pypi as "tract". At this stage, API is undocumented and may still change significantly.

# 0.19.0 - 2023-01-11
* [BREAKING] TValue are now used in run() instead of the previous mix of Tensor and Arc<Tensor>
* internal API breaking changes: no more op_families, libcli split away. State is no longer Send (but can be "frozen" to a Send counterpart).
* Symbols can now be String instead of char. They are not shared globally anymore, but scoped in the Model instead.
* [pulse] S symbol is no longer magic. The time dimension symbol must be provided at pulsification time.
* [pulse] In most cases, we can now pulsify without an explicit pulse len (pulse len can be expression).
* [cli] deprecated "x" syntax for shape is removed
* [nnef/opl] new i"..." syntax for escaping identifiers: i"some arbitrary string". Allow serialization of any ONNX model with any kind of string as node names.
* [ONNX] Signal processing operators (DTF, STFT, MelWeightMatrix, BlackmanWindow, HammingWindow, HannWindow)
* [ONNX] bitwise operations
* [ONNX] Compatibility target raised to operator set 18

# 0.18.3 - 2022-10-27
* [NNEF] Introduce a "resource" extension for loading values from a separate source (as a config file)
* Workaround for cpu detection failure on FreeBSD / arm64
* Various bug fixes

# 0.18.2 - 2022-10-18
* [pulse] improve convolution (and others) pulsification to avoid some unecessary buffering delay
* [cli] support multiple streaming inputs and outputs
* [ONNX] more relaxed Clip operator rules

# 0.18.1 - 2022-10-06
* prepare NNEF for further tract-opl extension (resource support)
* more generic matmul
* optimise some EinSum cases as matmul

# 0.18.0 - 2022-09-21
* [ONNX Breaking] Several changes to move towards supporting ONNX symbolic dimensions (actual fixes, but they may break stuff that was working more or less by accident). It may be required to erase output shapes explicitely when input shape is overriden on models that were working before.
* [CLI breaking] ONXN symbolic dimensions has some impact here too. --input-bundle is deprecated, is was overriden and ambiguous. Instead, there is a  --input-facts-from-bundle global option, and a --input-from-bundle option in the subcommands run, profile, dump. --allow-random-input is also moved to subcommands. We think all previously supported behaviours are still there. Please open issues if not.

# 0.17.7 - 2022-09-05
* clippy up all tract code
* various fixes
* 0.17.5 and 0.17.6 are misfired

# 0.17.4 - 2022-08-11
* [cli] global --set (as a somehat cleaner --concretize successor) allow to set a symbol value after decluttering
* [cli] run --save-outputs output.npz to save execution outputs
* dozens of fixs and code cleanup (clippy-fication in progress)

# 0.17.3 - 2022-07-25
* [License] Allowing https://spdx.org/licenses/Unicode-DFS-2016.html (no tldr yet, but pretty similar to BSD-2)
* [Breaking] CLI --json option reports costs as strings instead of numbers (in order to allow symbolic values).
* Sigmoid/Tanh f32 reimpl, plus new f16 impl.

# 0.17.1 - 2022-07-11
* Sanitiser=address in the CI. Fixed a couple of overflow/memleaks. (Nothing looked too awful.)
* ONNX NonMaxSuppression

# 0.17.0 - 2022-06-13
* [Breaking] [ONNX-ML] TreeEnsembleClassifier with binary output (single class) now mimicks scikit-learn output layout.

# 0.16.9 - 2022-06-10
* bump ONNX protobuf file and support external tensors format
* new "skinny" kernels for avx2/fma f32 multiplication (positive impact on low, non 1 batch size for DNN-heavy loads)

# 0.16.7 - 2022-05-16
* Softmax is now an operator in core, coming with a direct quantized implementation
* new TypedFact constructor API ( f32::fact(&[1, 4, 12]), f32::fact(shape!(Symbol::from('N'), 12)))
* fixes and optimisation of re-quantization pipeline
* fixes around symbols in NNEF/OPL

# 0.16.6 - 2022-05-03
* Various changes around quantization support (qi32 appearance)

# 0.16.5 - 2022-04-27
* Intel optimisation are back
* Range is now more flexible, should unlock some BERT models with symbolic dimensions.

# 0.16.4 - 2022-04-14
* some optimisations in depthwise convolutions
* various bugfixes
* [Breaking] Fixed nnef "tile" operator definition ("repeats" is plural). As a consequence models using "tile" serialized with tract with prior versions can not be loaded anymore (and vice-versa).

# 0.16.3 - 2022-03-30
* [Breaking] tract-opl models Scan syntax changed a bit. Models exported by <0.16.2 are loadable in >=0.16.2, but not the other way around.
* Optimisation in deconv

# 0.16.1 - 2022-03-02
* [Breaking] Minimum Rust Supported Version is now 1.59.0
* [Breaking] Small API changes in model api: .compact(), .optimize(), .declutter() now take &mut self and work in place.
* [LICENSE] Only the licensing for dependencies of the top-level library crates (tensorflow, onnx, kaldi, pulse) will now be monitored. The command line tool (tract crate in cli folder) is for developpers (tract developpers or tract integrators), is not meant to be shipped to end-user, and it concentrates most of the license and dependency complexity.
* [LICENSE] BSD-3-Clause is now accepted in tract.
* Optimisations around convolutions and deconvolution
* Optimisation on Cortex-A53, first round of Cortex-A55 optimisation too.

# 0.15.8 - 2021-11-18
* Fix brand new ArrayFeatureExtractor inference

# 0.15.7 - 2021-11-16
* ONNX ArrayFeatureExtractor
* ConvTranspose/deconv optimisation

# 0.15.6 - yanked 
* just a release script failure

# 0.15.5 - 2021-10-26
* hold half at 1.7.x for compat with rust 1.50

# 0.15.4 - 2021-10-21
* ConvTranspose/deconv pulse support
* ONNX SpaceToDepth/DepthToSpace

# 0.15.3 - 2021-07-29
* optimise i8*u8, u8*i8 and u8*u8 matrix products (and convo)

# 0.15.2 - 2021-07-09
* bump prost dep

# 0.15.1 - 2021-07-08
* some optimisations for arm32 (cortex-a7 and a9)

# 0.15.0 - 2021-06-24

* Switched the order of item_type and item_type_vendor in the NNEF tendor format to be consistent with NNEF-tools, and changed the item_type of integers due to an error in the specification. Breaking for tensor files containing integers or strings.
* Scan output batching optimisation
* Concat pulsification over a secondary axis
* new aarch64 16x4 f32 kernel

## 0.14.2 - 2021-05-27

* better handling of errors in ONNX parser
* fix/workaround some performance regressions bubling from recent ndarray changes

## 0.14.1 - 2021-05-18

* ONNX ConvTranspose, Gather, GatherND, GatherElements, Scatter, ScatterND, ScatterElements support (and NNEF deconv)
* Fixes around integer serialisation in NNEF
* workaround subtle breaking changes in ndarray (between 0.15.1 and 0.15.2)

## 0.14.0 - 2021-04-19

* low-level functions in linalg are now version tagged: two versions of tract can now co-exist in the same binary
* rustc minimal version is now 1.50
* dependencies version bumps (ndarray, itertools, and others)

## 0.13.2

* fix sigmoid and tanh variability on intel

## 0.13.1

* temporary disable binary unicast add fusing (too many bugs)

## 0.13.0

* Release are now "in sync": all tract crate versions on a build *must* be aligned
* optimisations, with a focus on aarch64

## 0.12.5 - 2021-01-12

* Dependency bumps

## 0.12.4 - 2021-01-06

* 0.12.3 is a misfire
* hotfixes on 0.12.2 new tree classifier
* fix X compilation from macos/aarch64 to macos/intel

## 0.12.2 - 2021-01-05

* ONNX-ML: CategoryMapper and TreeEnsembleClassifier (partial, SoftmaxZero and Probits are missing). With NNEF support.
* cargo-deny enforces licences choices

## 0.12.1 - 2020-12-11

* 0.12.0 is a misfire.

* API BREAKING: TypedFact::dt_shape & friends can not fail anymore, no longer return a result (remove `?`)
* Breaking: Rust minimal version bumped to 1.42

* Early, basic, correct but slow support for i8 by u8 matrix mult.
* Support for Apple Silicon, aka M1, aka aarch64 darwin (but not in CI yet)
* dynamic quantization convolution support
* release now ships cli musl builds for linux
* optimizations targetting small Cortex-A (like 7, 8, and 9)
* command line dump --profile --cost now computes flops
* ONNX: OneHot op support

## 0.11.2 - 2020-10-26

* ONNX: new op: DynamicQuantizeLinear
* tract-data crate split from core, containing tensor, dim, and datum types.

## 0.11.1 - 2020-10-20

* switch from error_chain to anyhow
* simplify trivial gathers to a slice
* generalize symbolic dimension a bit: support "2S" and the like
* deprecate "x" syntax in CLI, please use `,`  instead

## 0.11.0

### Breaking 

* NNEF: tract-nnef no longer performs gunziping, but expect an uncompressed tar
    stream. We found out is it counter-productive (weights matrices are more or
    less random, they do not compress easily, and decompression is expensive).
    NNEF networks in the wild are .tgz file. Using flate2, decompression is a
    one-liner, but it must be done by the client code now.
* bumped extended nnef compat version (unchecked at this stage) to "alpha1"
* move pulse operators and translation to their own crate and nnef registry
* generalize TDim to support an arbitrary number of symbols
* concretize_stream_dim is superseded by concrentize_dims

### Notable

* new crates, building on tract-opl introduction:
    * *tract-pulse-opl*: pulse runtime (handful of ops, including Delay) is now separated from core
    * *tract-onnx-opl*: onnx runtime (4 ops not belonging in core)
    * *tract-pulse*: pulsification of models (model-translation time)
    * tract-onnx is now limited to onnx model loading and conversion

## 0.10.10 - 2020-08-30

* load a NNEF as a TypedModel using tract_nnef, and from the CLI
* dump a tract TypedModel to NNEF (with extensions for op not nnef compatbile)
* not a full coverage of nnef, but enough for most CNN (image categorizers zoo working)
* 80% of onnx tests are surviving a NNEF dump and reload at this stage

## 0.10.0 - 2020-07-28

### ONNX

* covered operators compatible with Operator Sets 9, 10, 11 (new) and 12 (new)

### API Breaking

* Tensor::l1 method is gone

### Windows

* Support for -gnu targets (non-mvsc).

### Notable

* --cost now gives the number of parameters in the model
* SimpleState is clonable again (actually useful !)

## 0.9.2 - 2020-06-16

* introduce `TypedModel::method.concretize_stream_dim`
* various pulsification bugfixes

## 0.9.1 - 2020-06-16

* fix Reshape with TDim

## 0.9.0 - 2020-06-15

Still no shortage of version numbers...

### API Breakage

* NormalizedModel (and friends) are gone. They were only useful as a pre-pulse transformation pre-requisite that the current TypedModel (& co) meets.
* TypedModel::into_optimized() is gone. InferenceModel::into_optimized() stays as an end-to-end shortcut for simple cases. It does .into_typed()?.declutter()?.optimize()).
* TypedModel::codegen() is now ::optimize()

## 0.8.0 - 2020-06-13

I wish I had seen these issues yesterday. Anyway, version numbers are cheap.

* Bumping minimum rust to 1.41

## 0.7.0 - 2020-06-12

* CLI refactoring (hopefully stabilizing a bit?)
    * `profile --bench` is now bench
    * profile is now `dump --profile`
    * cost is now `dump --cost`
    * profiling is now done during a full net instead of per op
    * new "compact" graph dumper, profile visual hints
    * `dump --cost --profile --json` output profiling and cost information
    * show logical names for ops instead of the Op struct names (not 100% sure it's right)
    * criterion integration
* WASM support for tract-onnx and tract-tensorflow targets (CI)
* Convenience methods added to Models to allow model building in fluent style, up to Plan instantiation (SimplePlan now nicknamed RunnableModel). Non breaking.
* Support for ONNX bidi LSTM (CI), GRU and RNN (untested, consider alpha)
* Fixes around nets with a non trivial batch size (axis simplification code, matmul op fusion)

## 0.6.3 - 2020-04-25

* Lock ndarray version to dodge rustc/llvm issue (https://github.com/rust-lang/rust/issues/71506)

## 0.6.2 - 2020-04-15

* Use http://gihub.com/kali/readings for instrumentation.

## 0.6.0 - 2020-02-19

### Notable

* New jupyter/keras/tf example
* ARMv8 tanh / sigmoid optimisation

### API Breaking

* refactor exports and dependencies
    * preferred way to use tract is now to `use tract_tensorflow::prelude::*;`
    * singleton framework is built by `let tensorflow = tensorflow()`. The Framework trait is in the prelude too.
    * the prelude contains a reexport of `tract_core`, and of ndarray as `tract_ndarray`
    * no more need to declare dependency on `tract-core` and/or `tract-linalg` in Cargo.toml
    * same goes for `tract_onnx`

## 0.5.9 - 2020-02-07

### Breaking

* Rustc minimum version is now 1.39

### Onnx

* Support for MatMulInteger, ConvInteger
* Support for QuantizeLinear DequantizeLinear
* Basic support for QLinearMatMul, QLinearConv

## 0.5.6 - 2019-10-30

### Tensorflow

* Initial support for GatherV2

### Onnx

* Fix PReLu normalization

## 0.5.5 - 2019-10-25

### Tensorflow

* Initial support for AddV2, Mean, Min, Prod, Sum

## 0.5.4 - 2019-09-30

### Notable

* Make Onnx loader operator set aware, and Slice-10 support.
* Cost now reports Delay ops buffer size
* Bump dependencies (protobuf) and fix codegen
* Windows CI now performs a top-level "cargo check"

## 0.5.1 - 2019-09-24

### Bugfix

* remove the no_panic checks, as too fragile (breaking non-lto builds)

## 0.5.0 - 2019-09-20

### Breaking

* Change tensor facts names for consistency: TensorFact is now InferenceFact.

### Notable

* Introduce Windows support, including CI coverage for linalg
* Switch from Travis to GitHub Actions
* Internal refactoring around tract-core canonic opset
* Tract CLI can now compute a FLOP number for networks ("cost" subcommand). 
    Furthermore the CI asserts its value for a few networks to prevent optimisation regressions.
* Fix: handling of -1 in ONNX Reshape op

## 0.4.2 - 2019-09-10

* Fix release script after 0.4.1 release disaster.

## 0.4.1 - 2019-09-09 [YANKED]

* Fix for OS where CARGO_CFG_TARGET_FAMILY is undefined
* Linear Algebra package refactor
* tract-core canonic operator set introduction
* significant performance boost (up to 20% on some real-life networks)

## 0.4.0 - 2019-07-30

* Start Kaldi networks support (LSTM, Renorm, Affine, downsample)

## Before...

This Changelog started way too late. But better late than never.
