#!/usr/bin/env python3
# Reference outputs of a Gemma 3 multimodal checkpoint (Gemma3ForConditionalGeneration) on a
# prompt with an image, from transformers in float32 (eager attention), for
# `examples/gemma3_vision_check.rs`.
#
# usage: ref_gemma3_vision.py MODEL_DIR IMAGE OUT.safetensors [--prompt TEXT] [--last N] [--gen N]
#                             [--pan-and-scan]
#
# A release folder (with its processor files): the chat template with the image then TEXT
# (default "Describe this image."), the Pillow image processor (`Gemma3ImageProcessorPil` in
# transformers 5, the slow `Gemma3ImageProcessor` before: Pillow's bilinear filter); with
# --pan-and-scan its `do_pan_and_scan` (the image and its crops: `pixels` [1 + crops, 3, s, s]).
# A tiny checkpoint of `oxinfer::gemma3_tiny` (no processor files): its ids written out (bos,
# `<start_of_turn>`, a few tokens, the image as the processor expands it, a few tokens) and the
# image processor built from its vision config.
#
# Writes `ids` (I64), `image_token` (I64, the placeholder's id), `vocab` (the logits' width), `pixels` (the processor's pixel values), `soft` (the projector's soft
# tokens, [tokens, text hidden]), `logits` ([n, vocab] at every position, the last N with
# --last), `logits_causal` (the same with the text model's plain causal mask: what a reader
# without the image blocks' bidirectional attention gives), and with --gen N `gen` (greedy
# tokens) and `decode_logits` (the logits after each of them).
import argparse, json, os, sys

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import Gemma3ForConditionalGeneration
try:  # (transformers 5: the Pillow backend under its own name; 4.x: the slow processor.)
    from transformers.models.gemma3.image_processing_pil_gemma3 import Gemma3ImageProcessorPil as Gemma3ImageProcessor
except ImportError:
    from transformers.models.gemma3.image_processing_gemma3 import Gemma3ImageProcessor

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("image")
ap.add_argument("out")
ap.add_argument("--prompt", default="Describe this image.")
ap.add_argument("--last", type=int, default=0)
ap.add_argument("--gen", type=int, default=0)
ap.add_argument("--pan-and-scan", action="store_true")
a = ap.parse_args()

torch.manual_seed(0)
cfg = json.load(open(os.path.join(a.model, "config.json")))
model = Gemma3ForConditionalGeneration.from_pretrained(a.model, dtype=torch.float32, attn_implementation="eager")
model.eval()
image = Image.open(a.image).convert("RGB")

if os.path.exists(os.path.join(a.model, "preprocessor_config.json")):
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(a.model, use_fast=False)
    # (Pillow's bilinear filter, as the release's slow processor; transformers 5's default
    # backend is torchvision's.)
    proc.image_processor = Gemma3ImageProcessor.from_pretrained(a.model)
    print(type(proc.image_processor).__name__, file=sys.stderr)
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": a.prompt}]}]
    text = proc.apply_chat_template(messages, add_generation_prompt=True)
    inputs = proc(text=text, images=[image], return_tensors="pt", do_pan_and_scan=a.pan_and_scan)
    ids, pixels, tti = inputs["input_ids"], inputs["pixel_values"], inputs["token_type_ids"]
    print(repr(text[:200]), file=sys.stderr)
else:
    v = cfg["vision_config"]
    s = v["image_size"]
    ip = Gemma3ImageProcessor(size={"height": s, "width": s}, resample=2, do_rescale=True, rescale_factor=1 / 255,
                              do_normalize=True, image_mean=[0.5] * 3, image_std=[0.5] * 3)
    pixels = ip(images=[image], return_tensors="pt")["pixel_values"]
    n, boi, eoi, img = cfg["mm_tokens_per_image"], cfg["boi_token_index"], cfg["eoi_token_index"], cfg["image_token_index"]
    # bos, <start_of_turn>, "user\n"-like tokens, "\n\n", the image, "\n\n", text, <end_of_turn>
    head = [2, 105, 300, 301, 107, 108]
    tail = [108, 310, 320, 330, 340, 350, 106, 107, 105, 360]
    ids = torch.tensor([head + [boi] + [img] * n + [eoi] + tail])
    tti = (ids == img).long()

with torch.no_grad():
    soft = model.model.get_image_features(pixels, return_dict=True).pooler_output
    soft = soft.reshape(-1, soft.shape[-1])
    out = model(input_ids=ids, pixel_values=pixels, token_type_ids=tti)
    causal = model(input_ids=ids, pixel_values=pixels)
logits, logits_c = out.logits[0], causal.logits[0]
if a.last:
    logits, logits_c = logits[-a.last:], logits_c[-a.last:]
res = {
    "ids": ids[0].to(torch.int64).contiguous(),
    "pixels": pixels.float().contiguous(),
    "soft": soft.float().contiguous(),
    "logits": logits.float().contiguous(),
    "logits_causal": logits_c.float().contiguous(),
    "image_token": torch.tensor([model.config.image_token_id], dtype=torch.int64),
    "vocab": torch.tensor([out.logits.shape[-1]], dtype=torch.int64),
}
d = (out.logits[0] - causal.logits[0]).abs().max().item()
print(f"[{ids.shape[1]} tokens, {soft.shape[0]} soft tokens; bidirectional vs causal logits differ by {d:.3e}]", file=sys.stderr)
if a.gen:
    with torch.no_grad():
        g = model.generate(input_ids=ids, pixel_values=pixels, token_type_ids=tti, max_new_tokens=a.gen, do_sample=False,
                           output_logits=True, return_dict_in_generate=True)
    gen = g.sequences[0, ids.shape[1]:]
    res["gen"] = gen.to(torch.int64).contiguous()
    res["decode_logits"] = torch.stack([l[0] for l in g.logits]).float().contiguous()
    print("[greedy:", gen.tolist(), "]", file=sys.stderr)
save_file(res, a.out)
