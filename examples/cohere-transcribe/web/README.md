# Cohere Transcribe 2 in the browser

Transcription of a recording, an audio file or a sample with Cohere's
[Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
(450M parameters) or [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
(2B), Apache-2.0, in 14 languages, verbatim or clean, the encoder and the decoder on the visitor's
GPU through WebGPU and tract's `wgpu` runtime. The audio never leaves the machine.

## How it works

The page downloads the chosen model's `model.safetensors` (bf16: 0.9 GB for Nano, 4.3 GB for 2B)
straight from Hugging Face, at a pinned revision, into the browser's origin private file system,
and keeps it there for later visits; the vocabulary comes from the same revision's
`tokenizer.json`, and the samples from its `tests/audio` (FLEURS). The site serves the three NNEF
graphs of each model (preprocessor, encoder, decoder), 1.6 MB and 3.4 MB, whose weights are
`tract_core_named_weight` references to the bf16 tensors of that file, cast to f32 in the graph.
Each model runs in its own worker: switching models ends the current one and frees its GPU
memory. What the file does not hold as such stays in the graphs: the
mel filter bank, the window, and some 0.3 MB of normalization parameters.

The worker runs the model as the native example [`../src/main.rs`](../src/main.rs) does:

- the page decodes and resamples the audio to 16 kHz with an `OfflineAudioContext`;
- audio over 30 s is cut at quiet points into clips of at most 35 s, as Hugging Face's processor
  does;
- the preprocessor (log-mel features) runs on the CPU;
- the encoder runs over the whole clip on WebGPU, and also computes every decoder layer's
  cross-attention keys and values, which stay on the GPU;
- the decoder runs greedily, one token at a time, on WebGPU with its KV cache on the GPU; only the
  logits come back, and the transcript shows as it grows.

When the GPU offers `shader-f16`, the encoder and the decoder compute in f16 (`f32_to_f16`, the
inputs and outputs kept f32), which halves their memory; otherwise in f32, which only Nano is
offered in: 2B would take 8.6 GB of GPU memory. Loading streams the weights to the GPU: the host
side peaks under 1 GB for either model, well within WebAssembly's 4 GB.

Everything goes through the public `tract` crate, with these features:

- `wgpu`, and `unstable-wgpu-async` for `tract::wgpu::init().await` and `to_host_async().await`:
  a browser cannot block on the GPU;
- `unstable-named-weights` for `Model::link_safetensors`, over a `ReadAt` reading the cached file;
- `transformers` for the attention, RMS norm and rotary embedding detection.

## Building the site

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version <the version Cargo.lock pins>
./build.sh
```

`dist/` is then the whole site, to serve as static files over HTTPS (or on localhost) for
microphone access. `build.sh` takes the graphs from `GRAPHS_URL` (the published tars on R2), or
from a local directory with `GRAPHS_DIR=<dir>` holding `nano/` and `2b/`, and writes
`build.json`, the commit and date the page shows next to its source link.

## Checking it natively

`cohere-transcribe-native` runs the same code natively on a WebGPU device (Vulkan, Metal or
DX12), from the graphs and a Hugging Face snapshot of the model:

```sh
cargo run --release -p cohere-transcribe-web --bin cohere-transcribe-native -- \
    <graphs dir> <snapshot dir> en verbatim f16 <clip.wav>...
```

## Making the graphs

```sh
./export.sh <export dir> <model.safetensors> <out dir>
```

for each model, from [`../export.py`](../export.py)'s export of it, as [`../ci.sh`](../ci.sh) makes it
(`assets/model`), and the `model.safetensors` of the revision `site/manifest.json` pins.
`export.py` finds each NNEF tensor among the safetensors file's bf16 tensors, by its values and its
shape, and replaces it with a named weight; the rest stays in the tars.
