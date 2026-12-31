# Z-Image-Turbo with tract

Text to image with Tongyi-MAI's [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo)
(Apache-2.0): a Qwen3-4B text encoder, a 6B single-stream diffusion transformer and the FLUX.1 VAE
decoder, exported to ONNX with bf16 weights and run by tract on the GPU. Turbo is distilled to make
a 1024×1024 image in 8 steps, without classifier-free guidance.

## Quick start

```bash
# Export the three models and the tokenizer to assets/ (one-time; downloads ~31 GB, writes ~20 GB)
python3 -m venv .venv && source .venv/bin/activate
pip install torch "diffusers>=0.36" transformers accelerate onnxscript onnx Pillow protobuf
python export.py

# Generate an image
cargo run --release -p z-image --bin z-image -- -p "a photo of a cat" -o cat.png
```

`export.py --model <dir>` takes a local copy of the Hugging Face repository instead of downloading it.

## Usage

```
z-image [OPTIONS]

Options:
  -p, --prompt <PROMPT>  Text prompt [default: "a photo of a cat"]
  -s, --steps <STEPS>    Denoising steps (Turbo is distilled for 8) [default: 8]
      --seed <SEED>      Random seed [default: 42]
  -o, --output <OUTPUT>  Output filename [default: output.png]
      --assets <ASSETS>  Model assets directory [default: assets]
```

Prompts are limited to 1024 tokens once chat-templated.

## Web page

The `serve` binary loads the models once and serves a page to generate images from a browser:

```bash
cargo run --release -p z-image --bin serve -- --listen 127.0.0.1:8080
```

Then open <http://127.0.0.1:8080>. The page posts to `POST /generate`, which takes
`{"prompt": "...", "seed": 42, "steps": 8}` and answers the PNG; generations run one at a time,
the others wait. There is no authentication: only listen on a trusted network.

```bash
curl -H 'content-type: application/json' -d '{"prompt":"a photo of a cat","seed":42,"steps":8}' \
    http://127.0.0.1:8080/generate -o cat.png
```

A seed gives the same image from the command line and from the server.

## Performance

On an RTX 5090 with CUDA, the models take ~22 GB of GPU memory and about 40 s to load. Once loaded,
an 8-step 1024×1024 image takes about 2.5 s, most of it in the transformer (~0.3 s per step).

The binaries pick the GPU runtime (CUDA, or Metal on Apple silicon) and fall back to the CPU.
Only CUDA has been run at this size.

## Architecture

```
Prompt → [chat template + Qwen3 tokenizer] → [Qwen3-4B, penultimate layer] → caption states
                                                                                   ↓
Seeded noise → [flow-matching Euler, shift 3 + DiT × steps] → denoised 128×128×16 latent
                                                                                   ↓
                                                  [FLUX.1 VAE decoder] → 1024×1024 RGB image
```

- **Text encoder**: Qwen3-4B up to its penultimate hidden state, the one the pipeline feeds the
  transformer, on the unpadded prompt (attention is causal, so no mask is needed).
- **Transformer**: the single-stream DiT for one image, on plain tensors. Caption states are padded
  to a multiple of 32 rows, the padding flagged by `cap_pad`.
- **VAE decoder**: FLUX.1's, on the latent with the VAE's scaling and shift undone.
- **Scheduler**: shifted flow-matching sigmas, computed in Rust.

All three go through `transformers_detect_all`, which fuses the rotary embeddings and attention;
tract detects RMS norm and SiLU on its own.

## Model export

`export.py` exports each component with `torch.onnx.export` (dynamo), with bf16 weights and f32
inputs and outputs. Two rewrites make the transformer tract-friendly:

- each head's q and k projections (and their RMS norm gains) are permuted from interleaved
  (re, im) pairs to rotate-half layout, so the rotary embedding is a plain rotate-half RoPE that
  tract detects, without complex tensors; attention scores are unchanged;
- `torch.chunk` exports to `SplitToSequence`, which tract-onnx does not support: it is rewritten to
  a `Split`.

`reference.py` runs the diffusers pipeline and saves each component's inputs and outputs from a
real generation. `runme.sh` does the whole round trip: export, reference, a check of each component
against its reference with `tract --assert-output-bundle`, then an image from Rust.

The starting noise comes from Rust's `StdRng`, not torch's generator, so the same seed does not
give the same image as diffusers.

## Files

| File | Description |
|------|-------------|
| `src/lib.rs` | `Pipeline`: loads the models, tokenizes, encodes, denoises, decodes |
| `src/main.rs` | Command line: one image to a file |
| `src/bin/serve.rs` | Web server around one loaded `Pipeline` |
| `static/index.html` | The page `serve` embeds |
| `export.py` | Export Z-Image-Turbo to ONNX |
| `reference.py` | Generate the per-component reference data |
| `runme.sh` | Export, validate each component, generate an image |
| `assets/` | Models and tokenizer (generated, not checked in) |
