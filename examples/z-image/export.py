#!/usr/bin/env python3
"""Export Z-Image-Turbo components to ONNX."""

import argparse
import gc
from pathlib import Path

import numpy as np
import onnx
import onnx.inliner
import torch
import torch.nn.functional as F

ASSETS = Path("assets")
MODEL_ID = "Tongyi-MAI/Z-Image-Turbo"
SEQ_MULTI_OF = 32


class TextEncoder(torch.nn.Module):
    """Qwen3 up to the penultimate hidden state, which is what the pipeline feeds the transformer.

    The pipeline right-pads prompts and keeps only the unpadded positions; attention is causal, so
    running on the unpadded ids alone gives the same states without a mask.
    """

    def __init__(self, qwen3):
        super().__init__()
        qwen3.config.num_hidden_layers -= 1
        qwen3.layers = qwen3.layers[: qwen3.config.num_hidden_layers]
        qwen3.norm = torch.nn.Identity()
        self.qwen3 = qwen3

    def forward(self, input_ids):
        pos = torch.arange(input_ids.shape[1])
        causal = (pos[None, :] <= pos[:, None])[None, None]
        return self.qwen3(
            input_ids=input_ids, attention_mask={"full_attention": causal}, use_cache=False
        ).last_hidden_state.float()


class RotateHalfRopeAttnProcessor:
    """Z-Image single-stream attention with the rotary embedding in rotate-half form.

    Same math as diffusers' ZSingleStreamAttnProcessor once `to_rotate_half_layout` has moved
    each head's interleaved (re, im) pairs to (all re, all im), without complex tensors.
    """

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, freqs_cis=None):
        q = attn.to_q(hidden_states).unflatten(-1, (attn.heads, -1))
        k = attn.to_k(hidden_states).unflatten(-1, (attn.heads, -1))
        v = attn.to_v(hidden_states).unflatten(-1, (attn.heads, -1))
        q = attn.norm_q(q)
        k = attn.norm_k(k)
        cos, sin = freqs_cis
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return attn.to_out[0](out.transpose(1, 2).flatten(2, 3))


def to_rotate_half_layout(attn):
    """Permutes each head of q and k from interleaved (re, im) pairs to (all re, all im).

    q and k get the same permutation, so attention scores are unchanged; v is left alone.
    """
    head_dim = attn.to_q.out_features // attn.heads
    perm = torch.cat([torch.arange(0, head_dim, 2), torch.arange(1, head_dim, 2)])
    with torch.no_grad():
        for proj, norm in [(attn.to_q, attn.norm_q), (attn.to_k, attn.norm_k)]:
            w = proj.weight.unflatten(0, (attn.heads, head_dim))
            proj.weight.copy_(w[:, perm].flatten(0, 1))
            norm.weight.copy_(norm.weight[perm])


def apply_rope(x, cos, sin):
    # x: (B, S, H, D) in rotate-half layout; cos, sin: (B, S, 1, D), f32
    xf = x.float()
    half = xf.shape[-1] // 2
    rotated = torch.cat([-xf[..., half:], xf[..., :half]], dim=-1)
    return (xf * cos + rotated * sin).type_as(x)


def rope_cos_sin(transformer, ids):
    """ids: (S, 3) integer positions -> cos, sin of shape (1, S, 1, head_dim), halves repeated."""
    angles = []
    for axis, dim in enumerate(transformer.axes_dims):
        inv_freq = 1.0 / (
            transformer.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim)
        ).float()
        angles.append(ids[:, axis : axis + 1].float() * inv_freq[None, :])
    angles = torch.cat(angles, dim=-1)
    angles = torch.cat([angles, angles], dim=-1)[None, :, None, :]
    return angles.cos(), angles.sin()


class Transformer(torch.nn.Module):
    """ZImageTransformer2DModel forward for one image without guidance, on plain tensors.

    latent: (1, 16, H, W) with (H/2)*(W/2) a multiple of 32.
    t: (1,) in [0, 1], 1 being clean.
    cap_feats: (L, 2560) text-encoder states padded to a multiple of 32 rows.
    cap_pad: (L, 1) bool, true on padding rows.
    Returns the velocity, (1, 16, H, W).
    """

    def __init__(self, transformer):
        super().__init__()
        for module in transformer.modules():
            if hasattr(module, "set_processor") and hasattr(module, "to_q"):
                to_rotate_half_layout(module)
                module.set_processor(RotateHalfRopeAttnProcessor())
        self.m = transformer

    def forward(self, latent, t, cap_feats, cap_pad):
        m = self.m
        dtype = m.x_pad_token.dtype
        latent, cap_feats = latent.to(dtype), cap_feats.to(dtype)
        _, c, h, w = latent.shape
        ht, wt = h // 2, w // 2
        cap_len = cap_feats.shape[0]

        adaln = m.t_embedder(t * m.t_scale)

        x = latent[0].reshape(c, ht, 2, wt, 2).permute(1, 3, 2, 4, 0).reshape(ht * wt, 4 * c)
        x = m.all_x_embedder["2-1"](x)[None]
        x_ids = torch.stack(
            torch.meshgrid(
                torch.full((1,), 0, dtype=torch.int64) + cap_len + 1,
                torch.arange(ht),
                torch.arange(wt),
                indexing="ij",
            ),
            dim=-1,
        ).reshape(-1, 3)
        x_rope = rope_cos_sin(m, x_ids)
        for layer in m.noise_refiner:
            x = layer(x, None, x_rope, adaln)

        cap = m.cap_embedder(cap_feats)
        cap = torch.where(cap_pad, m.cap_pad_token, cap)[None]
        cap_ids = torch.zeros(cap_len, 3, dtype=torch.int64)
        cap_ids[:, 0] = torch.arange(cap_len) + 1
        cap_rope = rope_cos_sin(m, cap_ids)
        for layer in m.context_refiner:
            cap = layer(cap, None, cap_rope)

        u = torch.cat([x, cap], dim=1)
        u_rope = tuple(torch.cat([a, b], dim=1) for a, b in zip(x_rope, cap_rope))
        for layer in m.layers:
            u = layer(u, None, u_rope, adaln)
        u = m.all_final_layer["2-1"](u, c=adaln)

        out = u[0, : ht * wt].reshape(ht, wt, 2, 2, c).permute(4, 0, 2, 1, 3)
        return out.reshape(1, c, h, w).float()


class VaeDecoder(torch.nn.Module):
    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, latent):
        return self.vae.decode(latent.to(self.vae.dtype)).sample.float()


def split_sequences(model):
    """Rewrites SplitToSequence read back only by constant-index SequenceAt, which is what
    torch.chunk exports to, as one Split."""
    g = model.graph
    prod = {o: n for n in g.node for o in n.output}
    users = {}
    for n in g.node:
        for i in n.input:
            users.setdefault(i, []).append(n)
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in g.value_info}

    def const(name):
        return int(onnx.numpy_helper.to_array(prod[name].attribute[0].t))

    nodes = []
    for n in g.node:
        if n.op_type == "SequenceAt" and prod[n.input[0]].op_type == "SplitToSequence":
            continue
        if n.op_type != "SplitToSequence":
            nodes.append(n)
            continue
        axis = next(a.i for a in n.attribute if a.name == "axis")
        chunk = const(n.input[1])
        dim = shapes[n.input[0]][axis]
        assert dim % chunk == 0, f"{n.name}: {dim} does not split in chunks of {chunk}"
        reads = users[n.output[0]]
        assert all(u.op_type == "SequenceAt" for u in reads), f"{n.name}: read by more than SequenceAt"
        outputs = [f"{n.name}_unused_{k}" for k in range(dim // chunk)]
        for u in reads:
            outputs[const(u.input[1])] = u.output[0]
        sizes = onnx.numpy_helper.from_array(np.array([chunk] * (dim // chunk), dtype=np.int64))
        nodes.append(onnx.helper.make_node("Constant", [], [f"{n.name}_sizes"], value=sizes))
        nodes.append(onnx.helper.make_node("Split", [n.input[0], f"{n.name}_sizes"], outputs, name=n.name, axis=axis))
    del g.node[:]
    g.node.extend(nodes)


def export(module, args, path, input_names, output_names, dynamic_shapes=None):
    print(f"Exporting {path}...")
    with torch.no_grad():
        torch.onnx.export(
            module.eval(),
            args,
            str(path),
            input_names=input_names,
            output_names=output_names,
            dynamic_shapes=dynamic_shapes,
            opset_version=18,
            dynamo=True,
            external_data=True,
            optimize=False,
        )
    model = onnx.load(str(path), load_external_data=False)
    model = onnx.inliner.inline_local_functions(model)
    split_sequences(model)
    onnx.save(model, str(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL_ID, help="Hugging Face id or local directory")
    parser.add_argument("--only", choices=["text_encoder", "transformer", "vae_decoder"])
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16", help="weights and compute")
    args = parser.parse_args()
    dtype = getattr(torch, args.dtype)

    from diffusers import AutoencoderKL, ZImageTransformer2DModel
    from transformers import AutoTokenizer, Qwen3Model

    ASSETS.mkdir(parents=True, exist_ok=True)
    seq = torch.export.Dim("seq", min=1, max=1024)

    if args.only in (None, "text_encoder"):
        qwen3 = Qwen3Model.from_pretrained(args.model, subfolder="text_encoder", torch_dtype=dtype)
        export(
            TextEncoder(qwen3.eval()),
            (torch.zeros(1, 16, dtype=torch.int64),),
            ASSETS / "text_encoder.onnx",
            ["input_ids"],
            ["prompt_embeds"],
            {"input_ids": {1: seq}},
        )
        del qwen3
        gc.collect()
        AutoTokenizer.from_pretrained(args.model, subfolder="tokenizer").save_pretrained(
            str(ASSETS / "tokenizer")
        )

    if args.only in (None, "transformer"):
        transformer = ZImageTransformer2DModel.from_pretrained(
            args.model, subfolder="transformer", torch_dtype=dtype
        )
        cap_len = torch.export.Dim("cap_len_div32", min=1, max=32) * SEQ_MULTI_OF
        cap_pad = torch.zeros(64, 1, dtype=torch.bool)
        cap_pad[40:] = True
        export(
            Transformer(transformer.eval()),
            (torch.randn(1, 16, 128, 128), torch.tensor([0.5]), torch.randn(64, 2560), cap_pad),
            ASSETS / "transformer.onnx",
            ["latent", "t", "cap_feats", "cap_pad"],
            ["velocity"],
            {"latent": None, "t": None, "cap_feats": {0: cap_len}, "cap_pad": {0: cap_len}},
        )
        del transformer
        gc.collect()

    if args.only in (None, "vae_decoder"):
        vae = AutoencoderKL.from_pretrained(args.model, subfolder="vae", torch_dtype=dtype)
        export(
            VaeDecoder(vae.eval()),
            (torch.randn(1, 16, 128, 128),),
            ASSETS / "vae_decoder.onnx",
            ["latent"],
            ["image"],
        )


if __name__ == "__main__":
    main()
