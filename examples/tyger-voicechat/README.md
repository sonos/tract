# tyger voice chat

A full-duplex voice agent: it listens while it talks, answers when you are done, stops when
you talk over it, and says "mm-hm" when you leave a gap mid-thought. The turn-taking is
[tyger](https://huggingface.co/nineninesix/tyger) from NineNineSix's
[tyger-s2s](https://github.com/nineninesix-ai/tyger-s2s); every model runs in tract:

- **Ears**: every 320 ms, the last 8 s of both sides of the conversation (the user's
  microphone and the agent's own voice) go through nemotron-3.5's encoder cut at layer 15;
  tyger's GRU reads those features frame by frame (80 ms) and decides when the user's turn
  ends, when they barge in, and when a backchannel fits. tyger's rules turn its heads into
  those events.
- **Transcription**: [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3),
  on the user's whole turn at its end, and on the words so far for backchannels.
- **Brain**: [Qwen3 1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) with q4 weights, given
  tyger's persona and few-shot prompts, greedy and streamed. One KV cache per conversation;
  the prompt is prefilled when the conversation opens.
- **Voice**: [Supertonic 3](https://huggingface.co/supertone-oss-archive/supertonic-3), one
  sentence at a time as the reply streams in.

The server speaks tyger's WebSocket protocol; `tyger-client` brings the microphone and
speakers, on the same machine or another one.

## Running it

```sh
pip install "torch_to_nnef[nemo_tract]>=0.25" huggingface_hub safetensors
pip install "nemo_toolkit[asr] @ https://github.com/NVIDIA/NeMo/archive/refs/heads/main.tar.gz"
python export.py assets
cargo run --release --features cuda
```

nemotron-3.5's NeMo class is not in a NeMo release yet, hence NeMo from its main branch.
`export.py` downloads about 9 GB (three 2.5 GB checkpoints, Qwen3 and Supertonic) and writes
6 GB of graphs.

On Apple GPUs, build with `--features metal`. The server loads `assets` (`--assets`), listens
on port 9002 (`--port`) and holds one conversation at a time. `--voice` picks one of
Supertonic's voices, F1 to F5 and M1 to M5.

On the machine with the microphone:

```sh
cargo run --release --features live --bin tyger-client -- --server <gpu-host>:9002
```

Use headphones, or pass `--aec` to cancel the agent's voice from the microphone (WebRTC's
AEC3, through [sonora](https://crates.io/crates/sonora)): through speakers without it, the
agent hears itself and barges in on its own answers. The client prints both sides of the
conversation as they come.

Without the `live` feature, `--input user.wav --output conversation.wav` streams a WAV in real
time instead of the microphone and records the conversation, the user on the left, the agent
on the right.

The protocol is bare PCM over a trusted network, with no authentication or encryption.

## What it needs

About 6 GB of GPU memory. The ears re-encode two 8 s windows every 320 ms hop, which is most
of the steady load: about 25 ms per hop on an RTX 5090, 130 ms on an M4. On the 5090 the
models load in about 10 s, and the agent starts speaking 60 to 140 ms after the user's turn
ends; the prompt prefill when a conversation opens takes about 100 ms.

## What it does like tyger, and what it does not

The turn rules, thresholds and prompts are tyger's, with these changes:

- A barge needs the yield head at 0.25 (tyger deploys 0.4) on two frames in a row, which
  catches people talking over the agent mid-sentence; under 0.5 it also needs 0.4 s of the
  user's sound, so a short cough does not stop the agent.
- When a barge turns out to have no words (its turn transcribes to nothing: a cough, a laugh),
  the agent picks its answer back up instead of falling silent: the history keeps the lines
  the user heard, then the brain gets a short "Sorry, go on." turn.
- The brain is greedy (tyger samples at temperature 0.7).

Otherwise the reply chat keeps what the user heard of a barged answer, as tyger does, when the
barge comes while the answer is still being generated; a barge during playback only stops the
audio.

tyger itself transcribes with nemotron-3.5; Parakeet does better on short turns. Qwen3 1.7B
stands in for tyger's larger LLM: it keeps the persona and answers quickly, but it is not a
deep conversationalist.

## Licences

tyger's weights and nemotron-3.5 are under OpenMDW-1.1, Parakeet under CC-BY-4.0, Qwen3 under
Apache-2.0, Supertonic under the BigScience OpenRAIL-M licence; see their model cards. The
turn-taker's module in `export.py` and the rules, prompts and protocol in `src/` follow
tyger-s2s, Apache-2.0.
