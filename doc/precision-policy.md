# RFC: numerical precision policy

**Status: accepted, being implemented.** Section 2 is the policy. Its short form
(2.1) is the "Numerical precision" section of [`AGENTS.md`](../AGENTS.md), in an
interim form until the mechanism of section 4 lands. The rest of this document is
the rationale, the inventory of where tract deviates today, and the migration.

## 1. Why

The current rules are short: no lower precision than declared unless a knob or an
explicit transform asks for it; higher precision is always fine; the platform's
native behaviour for the declared type is the baseline; special values stay
correct. They break down in four places.

- **"Declared" is ambiguous for linear ops.** A matmul with f16 activations and
  Q4_0 weights has an activation type, a weight format, an output type, and a
  compute type the source usually leaves unspecified. A kernel also makes choices
  the model never states: the type weights are unpacked to, whether activations are
  re-quantised, the accumulator, and the epilogue. Whether a Metal kernel that unpacks Q4_0 into
  f16 tiles is "lowering" depends on which declared type you compare against.
- **Opt-ins are process-global.** `TRACT_CUDA_ALLOW_TF32` and `TRACT_AMX_BF16` apply
  to every model in the process and are read at eval or kernel-dispatch time. Two
  models served from one process cannot differ, and the knowledge that "this model
  tolerates TF32" lives in someone's environment rather than with the model.
- **Several kernels already deviate silently.** See the inventory in section 5.
- **The special-values rule is stricter than the code.** Every Metal shader is
  compiled with fast math (`CompileOptions::new()`), while Metal kernels rely on
  `-INFINITY` as a mask and reduction starting value.

## 2. Proposed policy

> 1. **Speed first.** Above the precision floor, the fastest path wins.
> 2. **The model sets the floor.** The types it declares, and tract's documented
>    default where it says nothing; lowered only by a tolerance it carries or its
>    deployer grants. A backend never lowers it on its own.
> 3. **Footgun rules.** A short list of places where the obvious fast path breaks
>    real models.
>
> Applies to every backend and kernel. f64 is out of scope: it stays supported where
> it is, and these rules do not cover it.
>
> **The floor.**
>
> **Compute type.** Every op has one, and every hidden value of the op stays at or
> above it: weights and activations as fed to the arithmetic, accumulators,
> epilogues. It is either declared by the model or inferred by tract:
> - linear and attention ops (EinSum, PrefixMatMul, Conv, Deconv, Sdpa, MoeFfn, the
>   recurrent ops) carry `compute_dt`, next to `out_dt`. Declared (`Some`): the floor
>   as stated. Unspecified (`None`, the source did not say): inferred when the op is
>   lowered for execution (`default_compute_dt`), at least f32 for f16 and bf16
>   inputs, the input type otherwise (i32 when quantised);
> - reductions (sums, means, norm statistics, softmax denominators): inferred, at
>   least f32;
> - other ops: inferred, their input type.
>
> The f32 defaults dodge the most common footgun: in half precision, running sums
> overflow (f16) or stop absorbing terms (bf16).
>
> Rewrites keep a declared compute type and leave an unspecified one unspecified; a
> lowered op carries the resolved type.
>
> **Tolerances.** Going below the compute type requires a tolerance,
> `tract.tolerate.<family>.<role> = <formats>`. It is set as a model property, per
> model in a deploy config, or with the knob `TRACT_TOLERATE_<FAMILY>_<ROLE>`. Every
> kernel declares its signature in this vocabulary. A kernel that goes below the
> compute type is selected only when tolerated; otherwise the op is unsupported on
> that backend and placed like any other unsupported op.
>
> **Precision transforms.** `f32_to_f16` and `float_precision` rewrite the model's
> declared types: tensors, and declared compute and output types. They make a new
> model with its own floor rather than going below the old one, so they need no
> tolerance. An unspecified compute type stays unspecified and is inferred again from
> the new types: a transformed f16 matmul still accumulates in at least f32, unless it
> declares `compute_dt = f16` or is granted `mm.acc=f16`.
>
> **Fair game.**
> - Computing wider than the floor, the declared output type unchanged.
> - Reassociation, FMA, fused epilogues. No bit-level matching with other frameworks
>   or with IEEE evaluation order.
> - Approximations of transcendental functions and division whose error is bounded
>   and well below the resolution of the declared type.
> - Assuming values are normal: finite, with subnormals allowed to flush to zero.
>   Apart from `IsNaN` and `IsInf`, what a kernel produces after an emergent inf or
>   NaN (overflow, 0/0) is unspecified.
>
> **Footguns.** Besides the f32 defaults above, these always hold, whatever the
> tolerances.
> - `-inf` used as an additive mask or a reduction starting value keeps its meaning:
>   masked positions contribute nothing. A finite sentinel is fine if adding masks
>   together stays finite (half the type's lowest value, not the lowest value
>   itself); it must never produce NaN.
> - `IsNaN` / `IsInf` and their inputs keep IEEE semantics. The plain CPU reference
>   evaluation keeps IEEE semantics.
> - Integer arithmetic, quantized included, is exact.
> - tract never changes the floating-point environment (FTZ/DAZ, rounding mode) of
>   threads it does not own.
>
> **Consistency.** The floor is promised on every backend; identical results across
> backends or platforms are not, and neither are identical results run to run:
> kernels may be chosen by timing, and reductions may combine partials in any order.
> Reproducibility is opt-in, for validation: with `TRACT_REPRODUCIBLE`, read at
> prepare time, the same build, hardware, software stack (driver, vendor libraries,
> OS), configuration and batch composition give bit-identical results. Results are
> never promised to be independent of batch composition (autobatching may pick other
> kernels). The CLI and every API binding share the same defaults.

Transitional clause, removed in 0.25:

> Code declared as a section 5 deviation may deviate under the `legacy-0.23` profile
> (`TRACT_TOLERATE_PROFILE`): the default through 0.23.x, one knob away in 0.24.x.
> It warns once per deviation, naming the tolerance that makes it compliant. No new
> deviations.

### 2.1 AGENTS.md wording

AGENTS.md is read in full on every task, so it carries only what a kernel or
lowering author must not miss, and points here for the rest. Until the mechanism of
section 4 exists, it names only what exists today:

> ## Numerical precision
> Speed first, within the precision the model declares; a few rules dodge known
> footguns. Details: [`doc/precision-policy.md`](doc/precision-policy.md), to read
> before changing a kernel's arithmetic or a lowering. f64 is out of scope.
> - Every op has a compute type, declared or inferred: `compute_dt` on linear and
>   attention ops (unspecified: `default_compute_dt` infers it at lowering), at
>   least f32 for reductions, the input type otherwise. Rewrites and lowerings
>   carry it.
> - No hidden value (weights and activations as fed, accumulators, epilogues) goes
>   below it, except behind an opt-in knob (e.g. `TRACT_CUDA_ALLOW_TF32`) or a
>   precision transform (`f32_to_f16`, `float_precision`).
> - Fair game: computing wider, reassociation, FMA, fused epilogues, bounded
>   approximations, flush-to-zero.
> - `-inf` masks and starting values keep their meaning; `IsNaN` / `IsInf` and the
>   CPU reference evaluation stay IEEE. After an emergent inf or NaN, anything goes.
> - Integer arithmetic is exact.
> - Identical results across backends or run to run are not promised.
> - The deviations listed in `doc/precision-policy.md` section 5 are known: fix them
>   where the fix is free, add no new ones.

As the mechanism lands, the wording follows:

- L6: the inferred `compute_dt` is at least f32 for f16 and bf16;
- I1: the opt-in becomes a tolerance (`tract.tolerate.<family>.<role>`), and an
  untolerated kernel is not selected;
- I6: `TRACT_REPRODUCIBLE` opts into run-to-run reproducibility;
- I3: the last bullet becomes the transitional clause above, until 0.25.

## 3. Concepts

### 3.1 Compute type

| op | compute type | state on main |
|---|---|---|
| EinSum, PrefixMatMul, Conv, Deconv, Sdpa, MoeFfn, GatedDeltaNetRecurrent, Mamba2Recurrent | `compute_dt: Option`, plus `out_dt` | in place (#3761 to #3828); explicit values must still equal the default |
| RoutedLinear, RoutedMatMul, OptMoeFfn | none: internal lowered forms, f32 in their kernels | the field comes with their kernels |
| PrefixMatMul lowered for a device | resolved `compute_dt` | in place (#3810) |
| other GPU device ops (conv, deconv, GDN, Mamba2, MoE) | none read | translators must honour a non-default `compute_dt` or refuse (I4) |
| reductions, norm statistics, softmax denominators | at least f32 | new rule (3.4) |
| element-wise | input type | implicit |

**Unspecified compute type.** `None` means the source did not say: ONNX
MatMul/Gemm/Einsum/RNNs, tflite, NNEF standard `matmul` / `conv`. It survives NNEF
dump and load, and is resolved only when the op is lowered for execution, by one
function, `default_compute_dt` (`core/src/ops/mod.rs`). Today it returns the first
plain input's type (`i32` when quantised). Under the policy it returns at least f32 for
f16 and bf16 inputs (L6, section 5). Sources that know their reference runtime computes
in f32 (ONNX Attention, `MatMulNBits`) state it. `out_dt` never follows the default: an
unspecified output type is the input type, so the default can change without changing
graph types.

Without a single reference type per op, verdicts on mixed ops are arbitrary:

- f32 activations × Q4_0 weights, kernel unpacks to f16 tiles: compute type f32,
  so this is a deviation.
- f16 activations × Q4_0 weights, same kernel, explicit `compute_dt = f16`: compliant.
  Q4_0 values need up to 14 significant bits, so the tiles round, but to the compute
  type: that is the floor, not below it. With the compute type unspecified, it
  resolves to f32 and the f16 tiles are a deviation.
- An f16 MoE model: unspecified, its compute type resolves to f32, and tract's cast of
  x to f32 is right. With an explicit `compute_dt = f16`, the cast is a needless
  widening and f16 routed kernels are compliant (F6).

### 3.2 Hidden values and the role vocabulary

A *hidden value* is one that is not a tensor in the declared model: kernel
registers and tiles, plus casts that a backend translator inserts. Graph edges are
typed by the IR, and transforms own them. Tolerances only name hidden values.

| family | roles |
|---|---|
| `mm`: matmul, einsum, conv, deconv, routed linear | `w`, `act` (operands as fed to the multiply), `acc`, `epi` (fused epilogue before the final rounding) |
| `attn`: fused SDPA | `qk.{w,act,acc}`, `pv.{w,act,acc}`, `p` (probabilities fed to P·V), `sum` (softmax denominator) |
| `red`: sums, means, norm statistics, unfused softmax | `acc` |
| `approx`: not a type | `exp`, `tanh`, `div`, …, values `precise` / `fast`, for approximations beyond the bar in 3.5 |

Formats: `f32 tf32 f16 bf16 fp8 mxfp8 q8_1 q4_0 … i32`, using ggml names for
block formats and OCP names for MX formats. A scale scheme is part of the format
name.

- **Values are sets, not thresholds,** because f16 and bf16 are not ordered (range
  vs precision). The source format is not part of the key: it is the op's
  compute type. So `tract.tolerate.mm.acc = f16`, not `mm_acc_f32_to_f16`.
- **Coupled modes need every role they touch.** TF32 needs both `mm.w` and `mm.act`
  to tolerate `tf32`.
- **Kernel signatures.** Each kernel declares its tuple, e.g. Metal ggml f32 GEMM
  `{w: f16, act: f32, acc: f32}`, CUDA GGML dense `{w: q4_0, act: q8_1, acc: i32}`,
  cuDNN TF32 `{w: tf32, act: tf32, acc: f32}`. With signatures, the policy becomes a
  test: with no tolerance, every reachable kernel's signature is ≥ the
  compute type. They also give `dump --audit-json` a per-node `relaxed` field.

### 3.3 Tolerances

A tolerance is a model-scoped *permission* to compute below the compute
type, optionally restricted to some nodes.

- **It is a permission, not a command.** A backend with no faster kernel ignores it.
  Where it is granted, the backend should take the fastest permitted path.
- **The same key is also a preference at the floor.** A backend may default above
  the compute type; wgpu, for instance, accumulates f16 matmuls and convs in
  f32. Its f16-accumulation path is then fair game but not taken unless asked.
  `mm.acc=f16` on an op whose compute type is already f16 asks for it.
- **It is read at transform, codegen or prepare time, never at eval.** Optimised
  models bake the decision in.
- **One declaration gives two names:** a scopable knob (`TRACT_TOLERATE_MM_ACC`) and
  a model property (`tract.tolerate.mm.acc`). The property travels in NNEF.
- **Resolution, from highest priority:**
  1. programmatic override;
  2. the knob scope (a deploy section's `[model.knobs]`, CLI `--tolerate`);
  3. environment;
  4. the model property;
  5. deploy-config global;
  6. off.

  So a deployer can grant or revoke per model. The environment knobs set to `none`
  override every model property: that is the bisection switch for accuracy bugs. A
  deploy-config global only applies to models that say nothing.
- **Node scope:** a compact string, e.g. `"all"` or `"all,-lm_head,-attn.qk"`. It is
  parsed into the existing `NodeFilter`.
- **Ways to set one:** an exporter writes the property; the `tolerate` transform
  (sugar over `set_property` that validates); deploy `[model.knobs]`; CLI
  `--tolerate`.

### 3.4 Accumulators default to at least f32

Reductions have no compute type of their own to declare, so the floor is fixed:

- **Range.** An f16 sum of squares overflows when rms > √(65504/n): 4.0 at n=4096,
  2.8 at n=8192. LLM residual streams routinely exceed that.
- **Precision.** Simulated f16 sums: a 32-lane f16 accumulator (the arm64fp16 sum
  kernel's scheme) gives 5e-4 relative error on |N(0,1)| data with n=4096, and about
  1e-2 on a softmax-like denominator with n=32768. A sequential f16 sum gives
  8.5e-2 and 7.5e-1 on the same data, and returns 2048 instead of 4096 when summing
  4096 ones.
- **Cost.** Reductions are bandwidth-bound, so f32 accumulation is essentially free.
  Matmul f16 accumulation, by contrast, pays (1.5–2×), hence the opt-in below.
- **Prior art.** torch accumulates half reductions in float (`acc_type`). TensorRT
  normalisation accumulates in f32 regardless of builder flags. ONNX LogCumSumExp
  requires at least f32.

Linear and attention ops do declare one, `compute_dt`, and it is honoured as stated,
f16 and bf16 alike. The footgun is the *default*: an unspecified compute type on f16 or
bf16 inputs resolves to at least f32, because that is what the model was almost
certainly validated with. torch computes f16 and bf16 matmuls with f32 accumulation
(cuBLAS `CUBLAS_COMPUTE_32F`). No hardware accumulates bf16 in bf16: NVIDIA bf16 MMA,
x86 `VDPBF16PS` and AMX `TDPBF16PS`, Arm `BFDOT` / `BFMMLA` and TPU MXUs all widen into
f32, and oneDNN, XLA, MLX and ggml (`ggml_vec_dot_bf16`) accumulate bf16 dots in f32.
With 8 mantissa bits, a bf16 running sum stops absorbing terms once it is about 256
times larger than them: 4096 ones sum to 256. f16 accumulation, on the other hand, is a
native fast mode (arm64 `FMLA` on halves, NVIDIA HMMA with an f16 accumulator): a model
that wants it says `compute_dt = f16`, or its deployer grants `mm.acc=f16`.
[`bf16.md`](bf16.md) describes the bf16 side.

Compound ops split into roles. Statistics are `red.acc` (floor f32). Per-element
steps (exp, normalise, affine) are element-wise (floor = input type). So the
following are compliant:

- softmax storing exp as half before rescaling;
- RmsNorm rounding the normalised value to the input type before gamma;
- fused residual x+r computed in the input type.

### 3.5 Special values and approximations

In a neural network, an emergent inf or NaN means the model is already broken.
"Assume normal" makes overflow behaviour unspecified and legalises
finite-math compilation, flush-to-zero, saturating casts and fp8 e4m3 (which has no
inf). Three carve-outs keep what models actually rely on:

1. **`-inf` masks and reduction starting values.** Metal kernels inject
   `-INFINITY` in 4 shader files while being compiled assume-finite. That is a bug
   under the new rule; the fix is finite sentinels.
2. **`IsNaN` / `IsInf`.**
3. **The reference evaluation stays IEEE.** f16 overflow, the usual failure of
   `f32_to_f16`, then stays visible in `compare`.

Known casualty: a model that produces `-inf` on purpose and clamps it later
(`log(x)` then `clamp`). A declutter rewrite can absorb that pattern if one shows up.

Approximations: tract's CPU tanh, sigmoid, exp and erf are already approximations
with a few ulps of error. Metal fast math is documented and bounded. The bar
("bounded and well below the resolution of the declared type") must be checked for
each function the Metal kernels call. Watch `pow` (its error scales with the
exponent), `log` near 1, and `sin`/`cos` (absolute bounds). A failing call site
switches to `precise::`.

## 4. Mechanism to build

| id | what |
|---|---|
| I1 | Tolerance infrastructure: `declare_tolerance!` (scopable knob + property), resolution (3.3), node scope, `tolerate` transform, CLI `--tolerate`, `--list-tolerances`. |
| I2 | Kernel signatures. CPU MMM kernels already expose an internal type and packings; GPU kernels need annotating. A CI test checks signatures against the compute type. The audit gets a `relaxed` field. |
| I3 | The `legacy-0.23` profile (section 6): the `TRACT_TOLERATE_PROFILE` knob, and `declare_deviation!` at each deviating site, collected by `inventory` and checked against the section 5 table, so the list may only shrink. In place: the profile knob, `declare_tolerance!`, `declare_deviation!`, `Deviation::allowed` (`tract_data::precision`). |
| I4 | Compute-type plumbing. In place: `compute_dt: Option` / `out_dt` on EinSum, PrefixMatMul, Conv, Deconv, Sdpa, MoeFfn and the recurrent ops, `default_compute_dt` in core, `None` kept across NNEF dump and load, device PrefixMatMul resolved. Left: core ops accept a non-default `compute_dt` (they refuse one today); GPU translators honour it or refuse translation, leaving the op on the CPU; RoutedLinear, RoutedMatMul and OptMoeFfn get the field with their kernels. PrefixMatMul's compute type is mandatory once lowered for a device; `None` stays legal in its serialisation role (standard NNEF `matmul`, tflite `BATCH_MATMUL`). |
| I5 | Test tolerances tied to the compute type (and to active tolerances) in `Approximation`, ULP-based where possible. |
| I6 | `TRACT_REPRODUCIBLE` (bool, off, read at prepare time). A no-op until a backend gains a timed kernel choice or an order-free reduction; each such path comes with its reproducible fallback. |
| I7 | `TRACT_DISABLE_PROMOTION` (bool, off). Where a platform lacks the resolved compute type and computes wider (f16 on x86, through f32), emulate the narrow type instead, so a host reproduces what a native target (armv8.2 f16) computes. Implementation only: never changes resolved types. |

## 5. Inventory of current deviations

Classes:
- **BUG**: violates even the current rules; fixed directly.
- **FIX**: free or near-free; restores consistency directly.
- **LEGACY**: has a cost; frozen under `legacy-0.23` until a strict path exists.
- **PORT**: an existing global knob becomes a tolerance.

Every FIX and LEGACY row changes results when it goes, so each is declared in code where it
deviates (`declare_deviation!`, `tract_data::precision`) and follows section 6 rather than being
fixed in a 0.23 patch release. The `tolerance` column names the tolerance that makes it compliant;
a test checks the declarations against this table.

| id | deviation | where | class | tolerance | way out |
|---|---|---|---|---|---|
| B1 | MeanOfSquares squares and sums in half (overflows) | CUDA `nn.cu`, `MeanOfSquaresOp` (MeanOp next to it uses float) | BUG | — | `acc_t = float` |
| B2 | f16 sums on non-last axes are sequential half | CPU `core/src/ops/nn/reduce.rs` | BUG | — | folded into F4, the same site |
| B3 | NNEF export fails for a matmul-shaped EinSum with acc ≠ input type | strict lowering in `prefix_matmul.rs` | BUG | — | done: falls back to `tract_core_einsum` (`a3a10320d`) |
| B4 | `-INFINITY` masks and starting values under fast-math compilation | Metal, 4 `.metal` files | BUG | — | finite sentinels, mask addition safe |
| B5 | `PrefixMatMul::eval` accumulates bf16 in bf16 (ndarray `dot` in the operating type); it is what runs a matmul a GPU backend leaves on the CPU | CPU `core/src/ops/einsum/prefix_matmul.rs` | BUG | — | done: evaluated through f32, rounded once (`aaec92953`) |
| B6 | `PrefixMatMul::eval` and the generic `EinSum` eval accumulate f16 in f16, and the latter bf16 too, sequentially: past K = 2048 a sum of ones stops growing | CPU `core/src/ops/einsum/prefix_matmul.rs`, `core/src/ops/einsum/mod.rs` | BUG | — | done: f16 and bf16 evaluated through f32, rounded once |
| F1 | Sum / Prod accumulate in half | CUDA `nn.cu` `AddOp` / `MulOp` | FIX | `red.acc=f16` | f32 acc |
| F2 | Sum / Prod accumulate in half | Metal `nn_ops.metal` | FIX | `red.acc=f16` | f32 acc |
| F3 | non-contiguous softmax sums in half | CPU `softmax` generic path | FIX | `red.acc=f16` | f32 sum |
| F4 | f16 `Reduce<Sum>` rounds in half: partials combined in f16 on every CPU, sequential half on non-last axes (B2), and the `arm64fp16_sum_f16_32n` kernel accumulates in half lanes | CPU `core/src/ops/nn/reduce.rs` | LEGACY | `red.acc=f16` | `Reduce::compute_floor_dt`, resolved at codegen: f32 sums through f32. A fast f32 kernel is not free: 2.7x slower on a Cortex-A76 (FCVTL-bound, no FHM) |
| F5 | f16 matvec accumulates `half2` partials, ignoring an f32 `compute_dt` | CUDA `mm_mv.cu` | FIX (measure) | `mm.acc=f16` | f32 partials |
| F6 | MoeFfn casts x to f32 whatever its compute type | `MoeFfn::routed_linear_patch` | FIX | — | right for an unspecified f16/bf16 MoE once L6 lands; honour an explicit `compute_dt = f16` with f16 routed kernels (I4) |
| L1 | dense ggml f32 / Q4_0 GEMM uses f16 tiles at f32 compute | Metal `ggml_mm_mv.metal` | LEGACY | `mm.w=f16, mm.act=f16` | f32-tile instantiation |
| L2 | routed prefill puts Q4_0 in f16 tiles at f32 compute | Metal routed grouped GEMM | LEGACY | `mm.w=f16, mm.act=f16` | f32 tiles; re-enable the cases skipped in the routed suite |
| L3 | f32 weights cast to f16 when activations are f16 | CUDA `convert_matmul_to_cuda` | LEGACY | `mm.w=f16` | follow `compute_dt`: cast activations up when it is f32 |
| L4 | GGML dense quantises activations to Q8_1 | CUDA dense GGML path | LEGACY | `mm.act=q8_1` | dequant + f16/f32 GEMM/GEMV; q4 models carry `mm.act=q8_1` (decided, section 9) |
| L5 | flash attention casts Q, K, V and the mask to f16, f32 models included | CUDA `convert_sdpa_to_cuda_flash_attn` | LEGACY | `attn.qk.act=f16, attn.pv.act=f16` | f32 flash path or decomposed SDPA; f32 models opt in with `attn.*.act=f16` |
| L6 | an unspecified compute type on f16/bf16 inputs resolves to the input type, so f16 models accumulate in f16 (arm64fp16 matmul kernels) | `default_compute_dt` | LEGACY | `mm.acc=f16` | at least f32 for f16/bf16 under `strict`; f16 exporters write `compute_dt = f16` when they mean it, deployers grant `mm.acc=f16`. Needs before/after numbers on ARM (Pi 5, R6S, M-series) and an audit of what the GPU f16/bf16 kernels accumulate in |
| P1 | `TRACT_CUDA_ALLOW_TF32` (global, read at eval) | CUDA cuDNN conv | PORT | — | `mm.{w,act}=tf32`, decided at lowering as a per-op math type (cuDNN descriptor, cuBLASLt compute type, not per-handle math mode) |
| P2 | `TRACT_AMX_BF16` (global, read in linalg) | x86 AMX | PORT | — | `mm.{w,act}=bf16`, passed through the kernel-selection query |
| P3 | `TRACT_WGPU_ALLOW_F16_ACCUMULATION` (PR #3316: scopable, read when the op is lowered, stored on the op, kept through epilogue fusion) | wgpu f16 conv / matmul kernels | PORT | — | `mm.{acc,epi}=f16`. Not a deviation: the default stays f32, above the floor; the knob asks for the floor (3.3). |

L5 measured on VoxCPM2 (f32 export, relative max error against PyTorch, flash attention cast to
f16 / decomposed SDPA in f32): LM `dit_mu` 2.4e-5 / 1e-7 with the stop logits unchanged, local
encoder 6.9e-5 / 1.5e-7, DiT 3.6e-4 / 3.9e-7, 10-step CFM 1.8e-3 / 4.6e-6. A degradation, not a
failure. The decomposed path costs 2–3 % on these short sequences; f32 LLMs at long context are
unmeasured. Over the full autoregressive generation (23 patches, same text and CFM noise as
PyTorch) the per-step error is amplified: with f16 attention the latents drift to O(1) relative
error and the audio to 0.71, against 3e-4 and 6.4e-4 with f32 attention. The f16 run is a
different realisation of the same utterance, like another noise seed: same length, and an ASR
transcribes all of them to the same text.

Compliant under the proposal, no change:
- Metal fast math (after B4 and the approximation check);
- softmax exp stored as half before rescaling;
- RmsNorm r16 rounding before gamma;
- fused-residual x+r in the input type;
- arm64fp16 f16 matmul accumulation at an explicit f16 compute type;
- FlashSdpa computing in f32;
- `f32_to_f16` narrowing declared types (precision transform).

## 6. Migration

Patch releases ship every 2–4 weeks and minors about 9 months apart. The default
flips with the 0.24 minor; 0.23.x builds the mechanism, declares every deviation
where it happens, warns about it, and makes strict available to try. Results in
0.23.x do not change unless a profile or a tolerance asks.

A declared deviation, at codegen or prepare time:

| | not tolerated | tolerated |
|---|---|---|
| 0.23.x, `legacy-0.23` (default) | deviates; warns once per id, naming its tolerance | deviates silently |
| 0.23.x, `strict` | compliant path | deviates silently |
| 0.24.x, `strict` (default) | compliant path | deviates silently |
| 0.24.x, `legacy-0.23` | deviates; warns once per id | deviates silently |
| 0.25 | compliant path | deviates silently |

**`legacy-0.23` freezes; it does not grant.** The profile does not expand into broad
tolerances such as `mm.w=f16`, which would let new kernels take the same shortcuts.
It admits exactly the declared deviations, and the CI-checked list may only shrink.

- **P0, 0.23.12: no behaviour change except bug fixes.**
  - AGENTS.md rewording: done early, in the interim form of 2.1.
  - I1, then I2 + I3. The profile defaults to `legacy-0.23`, so `--audit-json` is
    unchanged and benches are neutral.
  - B1–B4, one PR each: these are bugs (overflow, NaN), fixed directly.
  - The Metal approximation check.
- **P1, 0.23.13 onwards: consistency.**
  - F1–F6 and L1–L6 declared at their site, one PR each: the strict path behind the
    profile, the warning under `legacy-0.23`, before/after numbers under `strict`.
  - P1–P3, one PR each.
  - The rest of I4 lands before F6.
  - `default_compute_dt` follows the profile (L6): today's rule under `legacy-0.23`,
    at least f32 for f16/bf16 under `strict`. ARM and GPU numbers for both.
  - `strict` is one knob away (`TRACT_TOLERATE_PROFILE=strict`); benches run it
    alongside legacy (per-bench `knobs`).
- **P2, 0.24.0, announced in the 0.23.x release notes.**
  - The default becomes `strict`; `legacy-0.23` is one knob away and still warns once
    per deviation.
  - `--print-profile legacy-0.23` emits the equivalent explicit tolerances.
- **P3, 0.25.0.**
  - Profile, deviation declarations, alias knobs and the transitional clause removed;
    tolerances stay.

## 7. What tolerances enable afterwards

cuBLASLt TN GEMM on an RTX 5090, random operands, TFLOPS:

| operands → compute | 8192³ | 32×8192×8192 |
|---|---|---|
| f32, strict | 56 | 21 |
| f32, TF32 | 108 | 25 |
| f32, truncated to bf16 inside the kernel | 111 | 25 |
| f16 or bf16, f32 accumulator | ~215 | 46 |
| f16, f16 accumulator | 314 | 48 |
| fp8 e4m3 (per-tensor scale), f32 accumulator | 518 | 120 |

- **Change the kernel's compute mode** (TF32, f16 accumulator): fits a tolerance
  exactly. TF32 gives 1.9× when compute-bound. f16 accumulation gives 1.47× on
  GeForce parts (half-rate f32 accumulation); expect ~1× on data-centre parts.
- **Truncating to bf16 inside the kernel** buys nothing over TF32 on CUDA.
- **Cast to 16 bits around the matmul** (the output type stays f32): 3.8× for f32
  models when compute-bound, 2.2× on decode. Works with f16 and bf16; for bf16 it is
  what `TRACT_AMX_BF16` does today on x86, and what P2 turns into a tolerance.
- **fp8 / Q8 activations** need a scale scheme. Dynamic scaling (per token, MXFP8
  blocks) fits a tolerance. Calibrated scales belong to the exporter.
- **Storing the whole model in bf16** changes types between ops, so it is a
  transform, not a tolerance.
- **Apple GPUs before M5** have no TF32, fp8 or bf16 matrix hardware, and f16 runs at
  the f32 rate. There, tolerances buy bandwidth and register pressure only.

## 8. Prior art

| runtime | how precision is stated |
|---|---|
| ggml | `ggml_prec_set_acc`: "the minimum required accumulator type". `ggml_prec_set_src(op, prec, idx)`: per-source floor, e.g. Q8 allows quantising activations to Q8_0. Floors per role, stored in op params. |
| StableHLO | `DotAlgorithm`: lhs/rhs precision types "independent from the storage types", `accumulation_type`, component counts for emulation (bf16_6x), `allow_imprecise_accumulation`. An unsupported algorithm raises an error rather than falling back. |
| ONNX Runtime | MatMulNBits `accuracy_level`: "the minimum accuracy level of input A". It defaults to 4 (int8 activations) when fusing DQ + MatMul. CUDA TF32 is on by default. bf16 GEMM fast math is opt-in per session. |
| NNAPI | fp32 "must be calculated using at least the range and precision of" IEEE fp32. Relaxation to fp16 is set per model. Conformance tolerance is 5 ULP of the declared type. |
| XNNPACK / LiteRT | fp16 only when the model's `reduced_precision_support` metadata names a supported accumulation type. Forced fp16 fails rather than falls back. A consistent-arithmetic flag exists. |
| TensorRT | Strongly typed networks: the graph's types are the contract. Normalisation accumulates in f32 regardless of flags. Determinism is tied to batch slot and neighbouring inputs. |
| PyTorch / JAX / MLX / OpenVINO / Core ML | All lower f32 by default somewhere: cuDNN conv TF32; JAX GPU `DEFAULT` = TF32; MLX f32 matmul; OpenVINO bf16/f16 in PERFORMANCE mode; Core ML fp16. Each has a global or per-op opt-out. |

Floors per role, permissions carried by the model, and f32 reductions match
existing practice. The end state is stricter than most runtimes' defaults.

## 9. Decisions and open questions

Decided:

- **The default flips with 0.24** (section 6), not in a 0.23 patch release.
- **Q8 activations for 4-bit weights (L4)** stay behind a tolerance, although ORT and
  ggml do this by default. q4 exporters (torch-to-nnef) write
  `tract.tolerate.mm.act=q8_1` into the model; the node scope keeps sensitive linear
  layers exact.
- **Names** as proposed: `tolerate`, `legacy-0.23`, `TRACT_TOLERATE_PROFILE`, the
  family/role keys.
- **F4 is LEGACY:** widening the arm64fp16 sum to f32 is not free on cores without FHM.
- **f64 is out of scope.** It stays supported where it is; the policy covers f32, f16,
  bf16 and the quantised formats.
- **Linear and attention ops accumulate in their compute type**, declared or
  inferred, f16 and bf16 alike: no matmul exemption, no bf16 special case. An
  unspecified compute type is inferred as at least f32 for f16/bf16 inputs (L6). Exporters (torch-to-nnef) write
  `compute_dt` only when they mean it; omitting it gives torch semantics.
- **Reproducibility is opt-in** (`TRACT_REPRODUCIBLE`), not a goal: it serves
  validation, while production use is often random anyway (sampling temperature). It
  leaves the door open to the speed-ups that break it: kernel choice by timing at run
  time (autotuning, `cudnnFind`), atomic split-K or stream-K, atomic split-KV
  combines. Under the knob, a backend picks without timing (or from bit-identical
  candidates) and reduces in a fixed order. Today it costs nothing: tract has no float
  atomics, its split paths combine in a fixed second pass, the CPU cost model is
  fitted offline, cuDNN's algorithm is pinned, and the one timing probe (x86 FMA width)
  only picks between int8 tiles, which are exact.

Open:

1. **f32 attention on CUDA (L5).** Leaning towards an f32 flash path rather than
   falling back to the decomposed path: the VoxCPM2 numbers in section 5 show f16
   attention changing long generations. Does it also beat decomposed f32 attention on
   GPUs without fast f16?
2. **Vocabulary for later:** imprecise partial accumulation (`mm.acc=f32_fast`, fp8
   `FAST_ACCUM`) and emulated formats (bf16x3, bf16x9, tf32x3) as formats with their
   effective precision.
