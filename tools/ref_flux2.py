#!/usr/bin/env python3
"""FLUX.2 [klein] reference dumps from diffusers' Flux2KleinPipeline, for the stage-by-stage
comparison of docs/flux2.md (float32 on the CPU; diffusers from git, transformers, torch).

  ref_flux2.py OUT SIZE STEPS t2i|edit|cfg [INPUT.png] [--model REPO] [--prompt TEXT] [--seed N]

writes into OUT (float32 little-endian):

  tokens.json     the templated prompt, its 512 token ids, the number of prompt tokens
  cond_text.bin   the conditioning, [512, 3 hidden] (hidden_states 9, 18, 27 side by side)
  noise.bin       the initial latents, [128, SIZE/16, SIZE/16], torch.Generator("cpu").manual_seed(seed)
  tr_in.bin       the transformer's first input tokens (with the reference tokens when editing)
  tr_ids.bin      their [t, y, x, l] position ids
  v0.bin          the transformer's first output (the conditional pass), the output's tokens
  latent.bin      the pipeline's output_type="latent": [32, SIZE/8, SIZE/8], de-normalized
  image.bin       the decoded image, [3, SIZE, SIZE] in [-1, 1]; ref.png the same as 8-bit
  run.json        the timestep of every transformer call (sigma), the denoising time
  ref_pixels.bin, ref_latent.bin   (edit) the preprocessed reference image and its normalized
                  patchified latents, [128, h/16, w/16]

`edit` conditions on INPUT.png (the output takes SIZE x SIZE); `cfg` runs the pipeline as a base
model's (is_distilled=False, guidance 4 against the empty prompt: two passes per step) whatever
the weights, to check the guidance arithmetic without the base model's download.

oxinfer reads and writes the same stages with OXINFER_FLUX2_DUMP=DIR (src/flux2/mod.rs):
`cond_text_in.bin`, `noise_in.bin` and `latent_in.bin` there replace its own text encoder output,
noise and final latents (copy cond_text.bin, noise.bin, latent.bin to those names), and it
writes `our_cond_text.bin`, `our_ref_tokens.bin` ([tokens, 128]), `our_v0.bin`, `our_latent.bin`
and `our_image.bin`.
"""
import argparse, json, os, time

import torch
from PIL import Image
from diffusers import Flux2KleinPipeline

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("size", type=int)
ap.add_argument("steps", type=int)
ap.add_argument("mode", choices=["t2i", "edit", "cfg"])
ap.add_argument("input", nargs="?")
ap.add_argument("--model", default="black-forest-labs/FLUX.2-klein-4B")
ap.add_argument("--prompt")
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--threads", type=int, default=32)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.set_num_threads(a.threads)


def save(name, t):
    t.detach().to(torch.float32).cpu().numpy().astype("<f4").tofile(os.path.join(a.out, name))


prompt = a.prompt or (
    "turn the blue circle into a red apple"
    if a.mode == "edit"
    else "a red fox sitting in a snowy forest, holding a wooden sign that says FLUX"
)
t0 = time.time()
pipe = Flux2KleinPipeline.from_pretrained(a.model, torch_dtype=torch.float32)
print("loaded", time.time() - t0, flush=True)
text = pipe.tokenizer.apply_chat_template(
    [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False
)
ids = pipe.tokenizer(text, return_tensors="pt", padding="max_length", truncation=True, max_length=512)
json.dump(
    {"prompt": prompt, "text": text, "ids": ids["input_ids"][0].tolist(), "mask_sum": int(ids["attention_mask"].sum())},
    open(os.path.join(a.out, "tokens.json"), "w"),
)
t0 = time.time()
with torch.no_grad():
    pe, _ = pipe.encode_prompt(prompt)
print("text", time.time() - t0, tuple(pe.shape), flush=True)
save("cond_text.bin", pe[0])
lh = a.size // 16
noise = torch.randn((1, 128, lh, lh), generator=torch.Generator("cpu").manual_seed(a.seed), dtype=torch.float32)
save("noise.bin", noise[0])
calls = []


def hook(mod, args, kwargs, output):
    if not calls:
        save("tr_in.bin", kwargs["hidden_states"][0])
        save("tr_ids.bin", kwargs["img_ids"].float().reshape(-1, 4))
        save("v0.bin", output[0][0, : lh * lh])
    calls.append(float(kwargs["timestep"][0]))


pipe.transformer.register_forward_hook(hook, with_kwargs=True)
kw = {}
guidance = 1.0
if a.mode == "cfg":
    pipe.register_to_config(is_distilled=False)
    guidance = 4.0
if a.mode == "edit":
    kw["image"] = Image.open(a.input).convert("RGB")
t0 = time.time()
lat = pipe(
    prompt_embeds=pe,
    height=a.size,
    width=a.size,
    num_inference_steps=a.steps,
    guidance_scale=guidance,
    latents=noise.clone(),
    output_type="latent",
    **kw,
).images
dt = time.time() - t0
print("denoise", dt, "per step", dt / a.steps, calls, flush=True)
save("latent.bin", lat[0])
t0 = time.time()
with torch.no_grad():
    img = pipe.vae.decode(lat, return_dict=False)[0]
print("decode", time.time() - t0, flush=True)
save("image.bin", img[0])
pipe.image_processor.postprocess(img, output_type="pil")[0].save(os.path.join(a.out, "ref.png"))
json.dump({"timesteps": calls, "denoise_s": dt}, open(os.path.join(a.out, "run.json"), "w"))
if a.mode == "edit":
    with torch.no_grad():
        # As the pipeline prepares it: scaled down to 1024^2 pixels when larger, cropped to 16.
        ref = kw["image"]
        if ref.width * ref.height > 1024 * 1024:
            ref = pipe.image_processor._resize_to_target_area(ref, 1024 * 1024)
        w, h = ref.size
        im = pipe.image_processor.preprocess(ref, height=h // 16 * 16, width=w // 16 * 16, resize_mode="crop")
        save("ref_pixels.bin", im[0])
        save("ref_latent.bin", pipe._encode_vae_image(im, None)[0])
