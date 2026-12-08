"""Export Cohere Transcribe 2 (cohere_asr_v2) to NNEF as three graphs and a tokenizer.

- preprocessor: 16 kHz signal [1, N] -> normalized log-mel features [1, T, 128], T = N / 160
  (NeMo front-end: preemphasis, centered STFT, slaney mel, log, per-utterance mean/std; no dither)
- encoder: features [1, T, 128] -> cross-attention keys and values of every decoder layer,
  [L, H, E, D] each, E = T / 8
- decoder: one step over S new tokens with a self-attention KV cache [L, KV, P, D]; outputs the
  logits of the last token and the extended cache [L, KV, P + S, D]

Usage: python export.py <model_id_or_dir> <export_dir> <sample.wav> [tract_binary]
"""

import subprocess
import sys
from pathlib import Path

import soundfile as sf
import torch
import torch.nn.functional as F
from torch_to_nnef import export_model_to_nnef
from torch_to_nnef.inference_target import TractNNEF
from torch_to_nnef.inference_target.tract import TractCheckTolerance
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
from transformers.models.cohere_asr.feature_extraction_cohere_asr import EPSILON, LOG_ZERO_GUARD_VALUE
from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import apply_rotary_pos_emb, repeat_kv

MAX_SAMPLES = 35 * 16000
MAX_FRAMES = MAX_SAMPLES // 160
MAX_POSITIONS = 4096


class Preprocessor(torch.nn.Module):
    def __init__(self, fe):
        super().__init__()
        self.n_fft = fe.n_fft
        self.hop = fe.hop_length
        self.preemphasis = fe.preemphasis
        pad = (fe.n_fft - fe.win_length) // 2
        self.register_buffer("window", F.pad(torch.hann_window(fe.win_length, periodic=False), (pad, pad)))
        self.register_buffer("mel_filters", fe.mel_filters.float().contiguous())

    def forward(self, signal):
        x = signal[0]
        x = torch.cat([x[:1], x[1:] - self.preemphasis * x[:-1]])
        x = F.pad(x[None, None], (self.n_fft // 2, self.n_fft // 2))[0, 0]
        stft = torch.stft(x, self.n_fft, self.hop, window=self.window, center=False, return_complex=True)
        mel = torch.log(self.mel_filters @ (stft.abs() ** 2) + LOG_ZERO_GUARD_VALUE)[:, :-1]
        mean = mel.mean(1, keepdim=True)
        count = torch.ones_like(mel[:1]).sum(1, keepdim=True)
        std = (((mel - mean) ** 2).sum(1, keepdim=True) / (count - 1)).sqrt()
        return ((mel - mean) / (std + EPSILON)).transpose(0, 1)[None]


class Encoder(torch.nn.Module):
    """Conformer encoder, projector to the decoder width, then every decoder layer's cross K/V."""

    def __init__(self, model):
        super().__init__()
        self.enc = model.model.encoder
        self.proj = model.model.multi_modal_projector
        self.cross = torch.nn.ModuleList(layer.encoder_attn for layer in model.model.decoder.layers)

    def forward(self, features):
        e = self.enc
        h = e.subsampler(features)
        cos, sin = e.rotary_emb(h, torch.arange(h.shape[1])[None])
        for layer in e.layers:
            h = layer(h, attention_mask=None, conv_mask=None, position_embeddings=(cos, sin))
        h = self.proj(e.out_norm(h))
        ks, vs = [], []
        for c in self.cross:
            ks.append(c.k_norm(c.k_proj(h).view(h.shape[1], -1, c.head_dim)).transpose(0, 1)[None])
            vs.append(c.v_proj(h).view(h.shape[1], -1, c.head_dim).transpose(0, 1)[None])
        return torch.cat(ks), torch.cat(vs)


class Decoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.dec = model.model.decoder
        self.proj_out = model.proj_out

    def forward(self, input_ids, past_k, past_v, cross_k, cross_v):
        d = self.dec
        s = input_ids.shape[1]
        p = past_k.shape[2]
        x = d.embed_tokens(input_ids)
        pos = torch.arange(s) + p
        cos, sin = d.rotary_emb(x, pos[None])
        mask = torch.where(
            torch.arange(p + s)[None, :] <= pos[:, None],
            torch.zeros((), dtype=x.dtype),
            torch.full((), torch.finfo(x.dtype).min, dtype=x.dtype),
        )
        new_k, new_v = [], []
        for i, layer in enumerate(d.layers):
            a = layer.self_attn
            h = layer.input_layernorm(x)
            q = a.q_norm(a.q_proj(h).view(1, s, -1, a.head_dim)).transpose(1, 2)
            k = a.k_norm(a.k_proj(h).view(1, s, -1, a.head_dim)).transpose(1, 2)
            v = a.v_proj(h).view(1, s, -1, a.head_dim).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            k = torch.cat([past_k[i : i + 1], k], 2)
            v = torch.cat([past_v[i : i + 1], v], 2)
            new_k.append(k)
            new_v.append(v)
            k = repeat_kv(k, a.num_key_value_groups)
            v = repeat_kv(v, a.num_key_value_groups)
            w = torch.softmax(q @ k.transpose(-1, -2) * a.scaling + mask, dim=-1)
            x = x + a.o_proj((w @ v).transpose(1, 2).reshape(1, s, -1))

            c = layer.encoder_attn
            h = layer.post_attention_layernorm(x)
            q = c.q_norm(c.q_proj(h).view(1, s, -1, c.head_dim)).transpose(1, 2)
            w = torch.softmax(q @ cross_k[i : i + 1].transpose(-1, -2) * c.scaling, dim=-1)
            x = x + c.o_proj((w @ cross_v[i : i + 1]).transpose(1, 2).reshape(1, s, -1))

            x = x + layer.mlp(layer.final_layernorm(x))
        logits = self.proj_out(d.norm(x[:, -1]))
        return logits, torch.cat(new_k), torch.cat(new_v)


def target(tract, dynamic_axes, tolerance=TractCheckTolerance.APPROXIMATE):
    version = TractNNEF.latest_version()
    if tract is not None:
        version = subprocess.check_output([tract, "--version"], text=True).split()[-1]
    return TractNNEF(
        version,
        dynamic_axes=dynamic_axes,
        specific_tract_binary_path=tract,
        check_io_tolerance=tolerance,
    )


def main(model_dir: str, export_dir: Path, wav: Path, tract: Path | None):
    proc = AutoProcessor.from_pretrained(model_dir)
    proc.feature_extractor.dither = 0.0
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    export_dir.mkdir(parents=True, exist_ok=True)

    audio, sr = sf.read(wav, dtype="float32")
    assert sr == 16000 and audio.ndim == 1
    signal = torch.from_numpy(audio)[None]
    inputs = proc.apply_transcription_request(
        audio=audio, language="en", transcript_mode="verbatim", return_tensors="pt", sampling_rate=16000
    )
    pre = Preprocessor(proc.feature_extractor).eval()
    with torch.no_grad():
        features = pre(signal)
    ref = inputs["input_features"][:, : features.shape[1]]
    assert int(inputs["attention_mask"].sum()) == features.shape[1]
    print("preprocessor max abs diff vs transformers", (features - ref).abs().max().item())

    export_model_to_nnef(
        model=pre,
        args=(signal,),
        file_path_export=export_dir / "preprocessor.nnef.tgz",
        input_names=["signal"],
        output_names=["features"],
        # log of near-silent top mel bins amplifies STFT rounding
        inference_target=target(tract, {"signal": {1: "N"}}, TractCheckTolerance.VERY),
        custom_extensions=[f"tract_assert N >= 1600", f"tract_assert N <= {MAX_SAMPLES}"],
    )

    encoder = Encoder(model).eval()
    with torch.no_grad():
        cross_k, cross_v = encoder(features)
        ref_enc = model.model.encoder(inputs["input_features"], attention_mask=inputs["attention_mask"])
        ref_h = model.model.multi_modal_projector(ref_enc.last_hidden_state)
        c0 = model.model.decoder.layers[0].encoder_attn
        ref_k0 = c0.k_norm(c0.k_proj(ref_h).view(1, ref_h.shape[1], -1, c0.head_dim)).transpose(1, 2)
    print("encoder frames", cross_k.shape[2], "vs masked", ref_k0.shape[2])
    print("cross k0 max abs diff vs masked transformers", (cross_k[0] - ref_k0[0, :, : cross_k.shape[2]]).abs().max().item())
    export_model_to_nnef(
        model=encoder,
        args=(features,),
        file_path_export=export_dir / "encoder.nnef.tgz",
        input_names=["features"],
        output_names=["cross_k", "cross_v"],
        # 48 f32 conformer layers drift past the default tolerance
        inference_target=target(tract, {"features": {1: "T"}}, TractCheckTolerance.VERY),
        custom_extensions=["tract_assert T >= 10", f"tract_assert T <= {MAX_FRAMES}"],
    )

    decoder = Decoder(model).eval()
    prompt = inputs["decoder_input_ids"]
    conf = model.config.decoder_config
    empty = torch.zeros(conf.num_hidden_layers, conf.num_key_value_heads, 0, conf.head_dim)
    with torch.no_grad():
        _, past_k, past_v = decoder(prompt[:, :3], empty, empty, cross_k, cross_v)
        logits, _, _ = decoder(prompt[:, 3:], past_k, past_v, cross_k, cross_v)
        ref = model(
            encoder_outputs=(model.model.encoder(features).last_hidden_state,), decoder_input_ids=prompt
        ).logits[:, -1]
    print("decoder logits max abs diff vs transformers", (logits - ref).abs().max().item(), "argmax", logits.argmax().item(), ref.argmax().item())
    export_model_to_nnef(
        model=decoder,
        args=(prompt[:, 3:], past_k, past_v, cross_k, cross_v),
        file_path_export=export_dir / "decoder.nnef.tgz",
        input_names=["input_ids", "past_k", "past_v", "cross_k", "cross_v"],
        output_names=["logits", "present_k", "present_v"],
        inference_target=target(
            tract,
            {
                "input_ids": {1: "S"},
                "past_k": {2: "P"},
                "past_v": {2: "P"},
                "cross_k": {2: "E"},
                "cross_v": {2: "E"},
            },
        ),
        custom_extensions=[
            "tract_assert S >= 1",
            f"tract_assert P + S <= {MAX_POSITIONS}",
            "tract_assert E >= 1",
            f"tract_assert E <= {MAX_FRAMES // 8 + 1}",
        ],
    )
    proc.tokenizer.backend_tokenizer.save(str(export_dir / "tokenizer.json"))


if __name__ == "__main__":
    main(
        sys.argv[1],
        Path(sys.argv[2]),
        Path(sys.argv[3]),
        Path(sys.argv[4]) if len(sys.argv) > 4 else None,
    )
