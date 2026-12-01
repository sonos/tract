"""Writes the models tyger-voicechat runs into an assets folder.

    tyger/       nemotron-3.5's preprocessor and encoder cut at layer 15, tyger's turn-taker GRU
    parakeet/    Parakeet TDT 0.6B v3 (preprocessor, encoder, decoder, joint, model_config.json)
    qwen3/       Qwen3 1.7B, q4 weights, f16 activations (tract's test asset) and its tokenizer
    supertonic/  Supertonic 3's ONNX graphs and voice styles

What is already there is kept: delete a folder to export it again. --nemotron, --tyger and
--parakeet take local copies of the checkpoints instead of downloading them.
"""

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download, snapshot_download

TYGER_REPO, TYGER_REV = "nineninesix/tyger", "a5d4d73bb74fa4a7082dcd4387e44a1e5ac151b6"
NEMOTRON_REPO, NEMOTRON_REV = "nvidia/nemotron-3.5-asr-streaming-0.6b", "ea30d66debe3740a08b573244286791d423d6b3e"
NEMOTRON_FILE = "nemotron-3.5-asr-streaming-0.6b.nemo"
PARAKEET = "nvidia/parakeet-tdt-0.6b-v3"
SUPERTONIC_REPO, SUPERTONIC_REV = "supertone-oss-archive/supertonic-3", "aafc6e32416a594460b32413efc49d7fe4ce6d46"
QWEN3_URL = "https://tract-test-assets.tract.rs/llm/541/Qwen--Qwen3-1.7B-q40ef16/Qwen--Qwen3-1.7B-q40ef16.nnef.tgz"
QWEN3_TOKENIZER = "Qwen/Qwen3-1.7B"

L15_SHAPES = """
encoder:
  inputs:
    audio_signal:
      original_shape: [AUDIO_SIGNAL__BATCH, 128, AUDIO_SIGNAL__TIME]
      collapse_dims: [AUDIO_SIGNAL__BATCH]
    length:
      original_shape: [LENGTH__BATCH]
      collapse_dims: [LENGTH__BATCH]
      bind_scalar_to_dim_size: audio_signal.AUDIO_SIGNAL__TIME
  outputs_keep: [outputs]
  renamed_symbols:
    S: [AUDIO_SIGNAL__TIME]
"""


class TurnTaker(nn.Module):
    """tyger's turn-taking controller (tyger-s2s app/plugins/ears/tyger/controller.py, Apache-2.0):
    a 3-layer GRU over the user's and the agent's layer-15 features, the user's frame energy and
    the previous state; heads: 4 state logits, hazard, yield, backchannel, endpoint."""

    def __init__(self, width=768, layers=3, enc_hidden=1024, n_state=4):
        super().__init__()
        d = width

        def mlp_head():
            return nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1))

        self.core = nn.GRU(d, d, layers, batch_first=True)
        self.out_norm = nn.LayerNorm(d)
        self.proj_user = nn.Linear(enc_hidden, d)
        self.proj_agent = nn.Linear(enc_hidden, d)
        self.proj_energy = nn.Linear(1, d)
        self.state_emb = nn.Embedding(n_state + 1, d)
        self.in_norm = nn.LayerNorm(d)
        self.state_head = nn.Linear(d, n_state)
        self.hazard_head = nn.Linear(d, 1)
        self.yield_head = mlp_head()
        self.bc_head = mlp_head()
        self.ep_head = mlp_head()

    def forward(self, h_user, h_agent, act, prev_state, state):
        x = self.in_norm(self.proj_user(h_user) + self.proj_agent(h_agent) + self.proj_energy(act.unsqueeze(-1))
                         + self.state_emb(prev_state))
        z, state = self.core(x, state)
        z = self.out_norm(z)
        out = torch.cat([self.state_head(z), torch.sigmoid(self.hazard_head(z)), torch.sigmoid(self.yield_head(z)),
                         torch.sigmoid(self.bc_head(z)), torch.sigmoid(self.ep_head(z))], -1)
        return out, state


class Step(nn.Module):
    """One 80 ms frame: the energy in dB is normalised as tyger does, then one GRU step."""

    def __init__(self, tt):
        super().__init__()
        self.tt = tt

    def forward(self, hu, ha, act_db, prev_state, h):
        act = ((act_db + 50.0) / 25.0).clamp(-3.0, 3.0)
        return self.tt(hu, ha, act, prev_state, h)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def export_turn_taker(tyger_dir, out):
    from safetensors.torch import load_file
    from torch_to_nnef import export_model_to_nnef
    from torch_to_nnef.inference_target import TractNNEF

    config = json.loads((tyger_dir / "config.json").read_text())
    weights = tyger_dir / "model.safetensors"
    if sha256(weights) != config["weights_sha256"]:
        sys.exit(f"{weights} does not match tyger's config.json checksum")
    arch = config["controller"]["architecture"]
    tt = TurnTaker(arch["width"], arch["layers"])
    state = {k.partition(".")[2]: v for k, v in load_file(str(weights)).items() if k.startswith("turn_taker.")}
    tt.load_state_dict(state, strict=True)
    step = Step(tt.eval()).eval()
    args = (torch.zeros(1, 1, 1024), torch.zeros(1, 1, 1024), torch.zeros(1, 1), torch.zeros(1, 1, dtype=torch.long),
            torch.zeros(arch["layers"], 1, arch["width"]))
    target = TractNNEF.latest()
    target.check_io = False
    export_model_to_nnef(model=step, args=args, file_path_export=out, inference_target=target,
                         input_names=["hu", "ha", "act_db", "prev_state", "h"], output_names=["out", "h_out"])


def t2n_export_nemo(argv, prepare=None):
    import torch_to_nnef_nemo.cli as cli

    original = cli._prepare_model_for_export
    if prepare is not None:
        cli._prepare_model_for_export = lambda m, cfg: prepare(original(m, cfg))
    sys.argv = ["t2n_export_nemo", *argv]
    try:
        cli.main()
    except SystemExit as e:
        if e.code:
            raise
    finally:
        cli._prepare_model_for_export = original


def cut_at_layer_15(model):
    """tyger reads layer 15 of nemotron's encoder, attention context [56, 0] (no lookahead)."""
    enc = model.encoder
    enc.set_default_att_context_size([56, 0])
    enc.layers = enc.layers[:15]
    enc.n_layers = 15
    return model


def export_tyger(out, nemotron, tyger_dir):
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        shapes = Path(tmp) / "shapes.yaml"
        shapes.write_text(L15_SHAPES)
        export = Path(tmp) / "l15"
        t2n_export_nemo(["-p", str(nemotron), "-e", str(export), "-tt", "skip", "--only-subnet",
                         "preprocessor,encoder", "--shape-config", str(shapes)], prepare=cut_at_layer_15)
        shutil.move(export / "preprocessor.nnef.tgz", out / "preprocessor.nnef.tgz")
        shutil.move(export / "encoder.nnef.tgz", out / "encoder_l15.nnef.tgz")
    export_turn_taker(tyger_dir, out / "turn_taker.nnef.tgz")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("assets", nargs="?", default="assets", type=Path)
    parser.add_argument("--nemotron", type=Path, help=f"local {NEMOTRON_FILE}")
    parser.add_argument("--tyger", type=Path, help=f"local {TYGER_REPO} folder (model.safetensors, config.json)")
    parser.add_argument("--parakeet", type=Path, help="local parakeet-tdt-0.6b-v3.nemo")
    args = parser.parse_args()
    assets = args.assets

    if not (assets / "tyger").exists():
        tyger_dir = args.tyger
        if tyger_dir is None:
            for name in ["model.safetensors", "config.json"]:
                path = hf_hub_download(TYGER_REPO, name, revision=TYGER_REV)
            tyger_dir = Path(path).parent
        nemotron = args.nemotron or hf_hub_download(NEMOTRON_REPO, NEMOTRON_FILE, revision=NEMOTRON_REV)
        export_tyger(assets / "tyger", nemotron, tyger_dir)

    if not (assets / "parakeet").exists():
        source = ["-p", str(args.parakeet)] if args.parakeet else ["-s", PARAKEET]
        t2n_export_nemo([*source, "-e", str(assets / "parakeet"), "-tt", "skip", "--split-joint-decoder"])

    if not (assets / "qwen3").exists():
        (assets / "qwen3").mkdir(parents=True)
        shutil.copy(hf_hub_download(QWEN3_TOKENIZER, "tokenizer.json"), assets / "qwen3" / "tokenizer.json")
        urllib.request.urlretrieve(QWEN3_URL, assets / "qwen3" / "model.nnef.tgz")

    if not (assets / "supertonic").exists():
        snapshot_download(SUPERTONIC_REPO, revision=SUPERTONIC_REV, local_dir=assets / "supertonic",
                          allow_patterns=["onnx/*", "voice_styles/*", "LICENSE"])


if __name__ == "__main__":
    main()
