#!/usr/bin/env python3
"""Kandinsky ImageSR 2.0 reference dumps from the release's own pipeline
(github.com/kandinskylab/kandinsky-image-sr: `kandinsky_image_sr.KandinskyImageSRPipeline`), for
the stage-by-stage comparison of docs/kandinsky-sr.md. Needs torch, diffusers >= 0.41, pillow,
numpy and the `kandinsky_image_sr` package (pip install --no-deps of a checkout is enough).

  ref_kandinsky_sr.py run MODEL INPUT.png OUT [--scale 4] [--creativity N | --one-step-t F]
                          [--overlap F] [--dtype f32|bf16] [--no-qk-round] [--threads N]
  ref_kandinsky_sr.py compare REF OURS

`run` writes into OUT (float32 little-endian; the stages are those of the first tile):

  pixels.bin    the tile as the VAE sees it, [3, 1024, 1024] in [0, 1] (bicubic from the input)
  lq.bin        its latent, [16, 128, 128] (the posterior's mean times scaling_factor)
  block0.bin    the tokens after the first transformer block, [4096, 2560]
  blocks.bin    the tokens after the last block
  v.bin         the transformer's prediction, [16, 128, 128]
  latent.bin    the corrected latent lq - t v
  tile.bin      the decoded tile, [3, 1024, 1024] in [0, 1]
  image.bin     the blended output, [3, H, W] in [0, 1]; ref.png the same as 8-bit
  run.json      the timestep, the tile count, sizes and times

--dtype bf16 is the release as it runs (weights and activations in bfloat16 under autocast,
which the baked transformer insists on). --dtype f32 runs the same modules in float32: the
weights are the stored bf16 values, exactly, and the transformer's own `forward` (which refuses
anything but bf16 autocast) is replaced by the same sequence of calls on its submodules. That
is the reference oxinfer's float32 activations are compared with; the bf16 run shows how far
the release's own arithmetic is from it.

--no-qk-round (with f32) removes the one place where the model rounds activations to bfloat16
whatever the precision: `apply_rotary` in diffusers' Kandinsky5AttnProcessor returns q and k as
bfloat16. With it the float32 model moves its own output by 2e-3 when its input moves by 1e-7,
so two implementations cannot agree more closely than that; without it (and with
OXINFER_KANDINSKY_SR_QK_ROUND=0 on oxinfer's side) everything else is compared to float32
rounding.

oxinfer writes the same stages with OXINFER_KANDINSKY_SR_DUMP=DIR (src/kandinsky_sr/mod.rs) as
our_pixels.bin, our_lq.bin, our_block0.bin, our_blocks.bin, our_v.bin, our_tile.bin and
our_image.bin, and reads `lq_in.bin` (the first tile's latent) and `latent_in.bin` (its
corrected latent) from there: copy lq.bin / latent.bin to those names to compare the
transformer and the decoder on the reference's input. `compare` prints, per stage, the relative
L2 difference, the largest absolute difference and the largest reference value, and for images
the PSNR (peak 1) and the 8-bit differences.
"""
import argparse
import json
import os
import sys
import time

import numpy as np


def compare(ref, ours):
    def load(d, n):
        p = os.path.join(d, n)
        return np.fromfile(p, dtype="<f4").astype(np.float64) if os.path.exists(p) else None

    for stage in ["pixels", "lq", "block0", "blocks", "v", "tile", "image"]:
        a, b = load(ref, f"{stage}.bin"), load(ours, f"our_{stage}.bin")
        if a is None or b is None:
            continue
        if a.shape != b.shape:
            print(f"{stage}: {a.size} reference values, {b.size} of ours")
            continue
        d = a - b
        line = f"{stage}: rel {np.linalg.norm(d) / np.linalg.norm(a):.3g}, max abs {np.abs(d).max():.3g} of {np.abs(a).max():.3g}"
        if stage in ("pixels", "tile", "image"):
            mse = float((d * d).mean())
            line += f", PSNR {10 * np.log10(1 / mse):.1f} dB" if mse > 0 else ", identical"
            # As the pipeline's tensor_to_pil: truncated to 8 bits.
            a8, b8 = np.clip(a * 255, 0, 255).astype(np.uint8), np.clip(b * 255, 0, 255).astype(np.uint8)
            d8 = np.abs(a8.astype(int) - b8.astype(int))
            m8 = float((d8.astype(np.float64) ** 2).mean())
            line += f"; 8-bit: {100 * (d8 > 0).mean():.2f}% of the bytes differ, by at most {d8.max()}"
            line += f", PSNR {10 * np.log10(255 * 255 / m8):.1f} dB" if m8 > 0 else ""
        print(line)


def run(a):
    import torch
    from diffusers.models.transformers.transformer_kandinsky import fractal_flatten, fractal_unflatten
    from kandinsky_image_sr import KandinskyImageSRPipeline

    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(a.threads)

    def save(name, t):
        t.detach().to(torch.float32).cpu().numpy().astype("<f4").tofile(os.path.join(a.out, name))

    dtype = torch.float32 if a.dtype == "f32" else torch.bfloat16
    t0 = time.time()
    pipe = KandinskyImageSRPipeline.from_pretrained(a.model, torch_dtype=dtype)
    load_s = time.time() - t0
    print("loaded", load_s, flush=True)
    tr = pipe.transformer
    if a.no_qk_round:
        if a.dtype != "f32":
            sys.exit("--no-qk-round needs --dtype f32")
        import types

        from diffusers.models.transformers import transformer_kandinsky as tk

        # `apply_rotary` is a closure over the module's `torch`: give it one whose bfloat16 is float32.
        tk.torch = types.SimpleNamespace(**{k: getattr(torch, k) for k in dir(torch) if not k.startswith("__")})
        tk.torch.bfloat16 = torch.float32
    if a.dtype == "f32":
        # `from_pretrained` keeps the fp32 modules and casts the rest; make every buffer float32.
        tr.to(torch.float32)
        pipe.vae.to(torch.float32)

        def forward_f32(hidden_states, timestep, visual_rope_pos, scale_factor=(1.0, 1.0, 1.0), baked_timestep_indices=None, **_):
            # The body of KandinskyImageSRBakedTransformer3DModel.forward without its checks.
            idx = tr._timestep_indices(timestep) if baked_timestep_indices is None else baked_timestep_indices
            time_embed = tr.time_embed_table.index_select(0, idx)
            x = tr.visual_embeddings(hidden_states)
            shape = x.shape[:-1]
            rope = tr.visual_rope_embeddings(shape, visual_rope_pos, scale_factor)
            x, rope = fractal_flatten(x, rope, shape, block_mask=False)
            for block in tr.visual_transformer_blocks:
                x = block(x, time_embed, rope, None, idx)
            x = fractal_unflatten(x, shape, block_mask=False)
            return tr.out_layer(x, None, time_embed)

        tr.forward = forward_f32

    seen = set()

    def once(name, t):
        if name not in seen:
            seen.add(name)
            save(name, t)

    times = {"encode": 0.0, "transformer": 0.0, "decode": 0.0}
    encode, decode, infer = pipe._encode, pipe._decode, pipe._infer_tiles

    def _encode(pixels, device):
        once("pixels.bin", pixels[0])
        t0 = time.time()
        out = encode(pixels, device)
        times["encode"] += time.time() - t0
        once("lq.bin", out[0])
        return out

    def _decode(latents):
        once("latent.bin", latents[0])
        t0 = time.time()
        out = decode(latents)
        times["decode"] += time.time() - t0
        once("tile.bin", out[0])
        return out

    def _infer_tiles(*args, **kwargs):
        t0 = time.time()
        out = infer(*args, **kwargs)
        times["tiles"] = times.get("tiles", 0.0) + time.time() - t0
        return out

    pipe._encode, pipe._decode, pipe._infer_tiles = _encode, _decode, _infer_tiles
    blocks = tr.visual_transformer_blocks
    blocks[0].register_forward_hook(lambda m, i, o: once("block0.bin", o[0]))
    blocks[len(blocks) - 1].register_forward_hook(lambda m, i, o: once("blocks.bin", o[0]))

    def out_hook(m, i, o):
        o = o[0] if isinstance(o, tuple) else getattr(o, "sample", o)
        once("v.bin", o[0, 0].permute(2, 0, 1))

    tr.register_forward_hook(out_hook)
    kw = {}
    if a.creativity is not None:
        kw["creativity"] = a.creativity
    if a.one_step_t is not None:
        kw["one_step_t"] = a.one_step_t
    if a.overlap is not None:
        kw["overlap"] = a.overlap
    t0 = time.time()
    img = pipe(a.input, upscale_factor=a.scale, output_type="pt", **kw).images
    total = time.time() - t0
    save("image.bin", img[0])
    from kandinsky_image_sr.image_processor import tensor_to_pil

    tensor_to_pil(img).save(os.path.join(a.out, "ref.png"))
    t = pipe._resolve_timestep(a.scale, a.one_step_t, a.creativity)
    times["transformer"] = times.get("tiles", 0.0) - times["encode"] - times["decode"]
    info = {
        "dtype": a.dtype,
        "qk_round": not a.no_qk_round,
        "scale": a.scale,
        "t": t,
        "size": [int(img.shape[-1]), int(img.shape[-2])],
        "load_s": load_s,
        "total_s": total,
        "times": times,
        "torch": torch.__version__,
        "threads": a.threads,
    }
    json.dump(info, open(os.path.join(a.out, "run.json"), "w"), indent=1)
    print(info, flush=True)


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
r = sub.add_parser("run")
r.add_argument("model")
r.add_argument("input")
r.add_argument("out")
r.add_argument("--scale", type=int, default=4)
r.add_argument("--creativity", type=int)
r.add_argument("--one-step-t", type=float)
r.add_argument("--overlap", type=float)
r.add_argument("--dtype", choices=["f32", "bf16"], default="f32")
r.add_argument("--no-qk-round", action="store_true")
r.add_argument("--threads", type=int, default=32)
c = sub.add_parser("compare")
c.add_argument("ref")
c.add_argument("ours")
a = ap.parse_args()
if a.cmd == "compare":
    compare(a.ref, a.ours)
else:
    sys.exit(run(a))
