#!/usr/bin/env python3
"""The release's Kandinsky ImageSR pipeline on oxinfer's tiny random bundle: the values the
test `kandinsky_sr::tests::tiny_bundle_as_the_reference_runs_it` holds.

    OXINFER_KANDINSKY_SR_TINY=DIR cargo test --lib kandinsky_sr::tests::write_tiny_bundle -- --ignored
    python tools/kandinsky_sr_tiny.py DIR

The first writes the bundle of `oxinfer::kandinsky_sr::tiny` (2 blocks of 64, 64-pixel tiles;
every weight deterministic noise) to DIR; the script runs the reference on it in float32
(`kandinsky_image_sr.KandinskyImageSRPipeline`, the transformer's `forward` replaced by the
same calls on its submodules since it refuses anything but bf16 autocast, as
tools/ref_kandinsky_sr.py does) and prints, for each case, every 97th byte of the 8-bit output
as a Rust array. The input is the test's pattern, 30 x 16 pixels (three tiles at x4, one padded
tile at x2).

The cases run with the model's rounding of q and k to bfloat16 (`apply_rotary`) and without:
the test compares without it closely and with it loosely (a value on a rounding boundary moves
by 0.4%). Needs torch, diffusers >= 0.41, pillow, numpy and the `kandinsky_image_sr` package.
"""
import sys
import types

import numpy as np
import torch
from diffusers.models.transformers import transformer_kandinsky as tk
from diffusers.models.transformers.transformer_kandinsky import fractal_flatten, fractal_unflatten
from kandinsky_image_sr import KandinskyImageSRPipeline
from PIL import Image

bundle = sys.argv[1]
W, H = 30, 16
data = np.array([(i * 7 + i // (3 * W) * 13) % 251 for i in range(W * H * 3)], dtype=np.uint8).reshape(H, W, 3)
image = Image.fromarray(data, mode="RGB")
pipe = KandinskyImageSRPipeline.from_pretrained(bundle, torch_dtype=torch.float32)
tr = pipe.transformer
tr.to(torch.float32)
pipe.vae.to(torch.float32)


def forward_f32(hidden_states, timestep, visual_rope_pos, scale_factor=(1.0, 1.0, 1.0), baked_timestep_indices=None, **_):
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
real_torch = tk.torch
no_round = types.SimpleNamespace(**{k: getattr(torch, k) for k in dir(torch) if not k.startswith("__")})
no_round.bfloat16 = torch.float32
for name, kw in (("X4", {"upscale_factor": 4}), ("X2_C6", {"upscale_factor": 2, "creativity": 6}), ("X1", {"upscale_factor": 1})):
    for tag, mod in (("", real_torch), ("_NO_ROUND", no_round)):
        tk.torch = mod
        out = pipe(image, output_type="pt", **kw).images[0]
        # As the pipeline's tensor_to_pil: [H, W, 3] bytes, truncated.
        b = out.mul(255.0).clamp(0.0, 255.0).to(torch.uint8).permute(1, 2, 0).reshape(-1).numpy()
        s = b[::97]
        print(f"// {out.shape[2]} x {out.shape[1]}, mean {b.astype(np.float64).mean():.3f}")
        print(f"const {name}{tag}: [u8; {len(s)}] = [{', '.join(str(int(v)) for v in s)}];")
tk.torch = real_torch
