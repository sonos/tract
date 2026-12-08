# Cohere Transcribe 2

Speech recognition with [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
(Apache-2.0, 14 languages, language detection, verbatim or clean transcripts), exported to NNEF
and run by tract. The 2B [cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
shares the architecture and exports with the same script.

```
./ci.sh
```

exports the model, then transcribes a LibriSpeech sample and checks the transcript. Once
`assets/` exists:

```
cargo run --release [file.wav] [language|auto] [verbatim|clean]
```

Input is 16 kHz mono PCM. `language` is one of `ar de el en es fr it ja ko nl pl pt vi zh`
(default `en`), or `auto` to let the model detect it. Add `--features cuda` or
`--features metal` to run the encoder and decoder on a GPU. `COHERE_TRANSCRIBE_MODEL` points
to another export directory, such as one of the 2B model.

## Model

`export.py` writes three graphs and the tokenizer to `assets/model/`:

- `preprocessor.nnef.tgz`: the NeMo front-end, from the signal to normalized log mel features
  (preemphasis, 512-point centered STFT with a 400-sample Hann window, 128 slaney mel bins, 10 ms
  hop, per-utterance mean and variance normalization). The reference adds a 1e-5 dither; this
  graph does not.
- `encoder.nnef.tgz`: the FastConformer encoder (8x subsampling, RoPE, QK-norm, SwiGLU, RMSNorm),
  its projection to the decoder width, and the cross-attention keys and values of every decoder
  layer, computed once per clip.
- `decoder.nnef.tgz`: one step of the Transformer decoder over new tokens, with its self-attention
  KV cache as stacked inputs and outputs.

The encoder attends to the whole clip, up to 35 s. Longer audio is cut at the quietest 100 ms
of the last 5 s of each 35 s, as the reference processor does, and the transcripts joined.

The decoder prompt is `▁<|startofcontext|><|startoftranscript|><|pnc|><|verbatim|><|en|>`
(`<|clean|>` for clean transcripts, `<|unklang|>` for detection); decoding is greedy.

Word timestamps (the model's two alignment heads) are not exported.
