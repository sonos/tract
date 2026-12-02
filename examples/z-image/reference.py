#!/usr/bin/env python3
"""Generate reference I/O bundles and a reference image with the diffusers Z-Image pipeline."""

import argparse
from pathlib import Path

import numpy as np
import torch

ASSETS = Path("assets")
MODEL_ID = "Tongyi-MAI/Z-Image-Turbo"
PROMPT = "a photo of a cat"
SEED = 42
STEPS = 8
SIZE = 1024
SEQ_MULTI_OF = 32


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL_ID, help="Hugging Face id or local directory")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16", help="weights and compute")
    args = parser.parse_args()

    from diffusers import ZImagePipeline

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = ZImagePipeline.from_pretrained(args.model, torch_dtype=getattr(torch, args.dtype))
    if device == "cuda":
        pipe.enable_model_cpu_offload()
    ASSETS.mkdir(parents=True, exist_ok=True)

    templated = pipe.tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT}], tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    print(f"templated prompt: {templated!r}")
    input_ids = pipe.tokenizer(templated, return_tensors="pt").input_ids
    with torch.no_grad():
        prompt_embeds = pipe.encode_prompt(PROMPT, device=device, do_classifier_free_guidance=False)[0][0]
    np.savez(
        ASSETS / "text_encoder.io.npz",
        input_ids=input_ids.numpy(),
        prompt_embeds=prompt_embeds[None].float().cpu().numpy(),
    )

    captured = {}

    def capture_first_step(module, inputs, output):
        if "velocity" not in captured:
            x, t, cap = inputs[0], inputs[1], inputs[2]
            captured.update(latent=x[0][:, 0][None], t=t, cap=cap[0], velocity=output[0][0][:, 0][None])

    hook = pipe.transformer.register_forward_hook(capture_first_step)
    decoded = {}
    pipe.vae.decode = wrap_decode(pipe.vae.decode, decoded)
    image = pipe(
        PROMPT,
        height=SIZE,
        width=SIZE,
        num_inference_steps=STEPS,
        guidance_scale=0.0,
        generator=torch.Generator("cpu").manual_seed(SEED),
    ).images[0]
    hook.remove()
    image.save(ASSETS / "reference.png")

    cap = captured["cap"].float().cpu()
    cap_len = cap.shape[0]
    padded_len = cap_len + (-cap_len) % SEQ_MULTI_OF
    cap_feats = torch.cat([cap, cap[-1:].repeat(padded_len - cap_len, 1)])
    cap_pad = torch.zeros(padded_len, 1, dtype=torch.bool)
    cap_pad[cap_len:] = True
    np.savez(
        ASSETS / "transformer.io.npz",
        latent=captured["latent"].float().cpu().numpy(),
        t=captured["t"].float().cpu().numpy(),
        cap_feats=cap_feats.numpy(),
        cap_pad=cap_pad.numpy(),
        velocity=captured["velocity"].float().cpu().numpy(),
    )
    np.savez(
        ASSETS / "vae_decoder.io.npz",
        latent=decoded["latent"].float().cpu().numpy(),
        image=decoded["image"].float().cpu().numpy(),
    )
    print(f"caption tokens: {cap_len}, padded to {padded_len}; reference image saved")


def wrap_decode(decode, store):
    def wrapped(latent, *args, **kwargs):
        out = decode(latent, *args, **kwargs)
        store.update(latent=latent, image=out[0] if isinstance(out, tuple) else out.sample)
        return out

    return wrapped


if __name__ == "__main__":
    main()
