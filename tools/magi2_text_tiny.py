#!/usr/bin/env python3
"""The fixture of `magi2::text::tests` and `magi2::pipeline::tests` (tests/data/magi2_text/).

    USE_HUB_KERNELS=0 python -I tools/magi2_text_tiny.py --ref ~/oxinfer-work/ref/MAGI-2-preview \
        --out tests/data/magi2_text

(transformers==5.5.0 as the reference pins it, diffusers, tokenizers, Pillow.) Writes:

- a tiny random Qwen3.5 in the text encoder's layout (`Qwen3_5ForConditionalGeneration`, a
  `qwen3_5` config with `text_config` / `vision_config`, the language model under
  `model.language_model.`): 8 layers (three Gated DeltaNet layers then a gated full-attention
  one, twice), width 64, bf16, beside a byte-level BPE `tokenizer.json` (Qwen's pre-tokenizer,
  512 tokens trained on a few sentences);
- `ref.json`: what the preview reference (`SandAI-org/MAGI-2-preview`, Apache-2.0) makes of it,
  its own code on the CPU in float32:
  * `Qwen35TextEncoder(skip_layer=2)` (`inference/model/qwen35.py`): the token ids and
    `hidden_states[-3]` of a few prompts (plain, CJK, the image-to-video prompt), and for the
    image-to-video prompts `get_target_token_indices` / `get_special_token` of `<Figure 1>`;
    `hidden_states[-2]` and `[-1]` (the final norm) of the first prompt, to show which one is
    taken;
  * `Magi2InferenceEngine._ensure_figure_tokens` (`inference/pipeline/inference_engine.py`) on a
    plain and a structured prompt;
  * `_encode_image`'s preprocessing (`resizepad`, diffusers' `VideoProcessor(vae_scale_factor=32)
    .preprocess`, the cast to bfloat16) of a small random image for two generation sizes, with
    the VAE replaced by the identity (the Wan2.2 encoder has its own tests).
"""
import argparse
import ast
import json
import os
import sys
import types

sys.modules["kernels"] = None  # the venv's `kernels` is newer than transformers 5.5 takes
import numpy as np
import torch
from PIL import Image


def load_module(path, name):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def engine_functions(path):
    """`resizepad`, and `_ensure_figure_tokens` / `_encode_image` of `Magi2InferenceEngine`,
    taken from the reference's source (its module imports the whole stack)."""
    src = open(path).read()
    tree = ast.parse(src)
    out = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "resizepad":
            out["resizepad"] = ast.get_source_segment(src, node)
        if isinstance(node, ast.ClassDef) and node.name == "Magi2InferenceEngine":
            for f in node.body:
                if isinstance(f, ast.FunctionDef) and f.name in ("_ensure_figure_tokens", "_encode_image"):
                    seg = ast.get_source_segment(src, f)
                    lines = seg.splitlines()
                    # Drop the decorators and dedent.
                    lines = [line[4:] if line.startswith("    ") else line for line in lines]
                    lines = [line for line in lines if not line.strip().startswith("@staticmethod")]
                    out[f.name] = "\n".join(lines)
    from diffusers.utils import load_image
    from typing import Literal

    class OffloadUtils:
        maybe_load = staticmethod(lambda *a, **k: None)
        maybe_offload = staticmethod(lambda *a, **k: None)

    ns = {"Image": Image, "json": json, "torch": torch, "load_image": load_image, "OffloadUtils": OffloadUtils,
          "Literal": Literal}
    for k in ("resizepad", "_ensure_figure_tokens", "_encode_image"):
        exec(out[k], ns)
    return ns


def tokenizer(out):
    from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    pat = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
           r"|\s*[\r\n]+|\s+(?!\S)|\s+")
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(pat), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False)
    corpus = [
        "A red fox trots through fresh snow in a quiet pine forest at dawn.",
        "reference_layer:The first frame refers to <Figure 1>",
        "The first frame refers to <Figure 2> and <Figure 1>.",
        "context: a quiet street; aesthetics: style=cinematic; mood=calm",
        "subjects: - fox | a red fox (center; facing left) :: appearance_details=bushy tail",
        "timeline: - 0-2s the fox looks up   - dialogue: hello there",
    ] * 20
    trainer = trainers.BpeTrainer(vocab_size=512, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(corpus, trainer)
    tok.save(os.path.join(out, "tokenizer.json"))
    json.dump({"tokenizer_class": "TokenizersBackend", "model_max_length": 262144, "eos_token": "<|endoftext|>",
               "pad_token": "<|endoftext|>"}, open(os.path.join(out, "tokenizer_config.json"), "w"), indent=1)
    return tok.get_vocab_size()


def model(out, vocab):
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    torch.manual_seed(0)
    text = dict(
        vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=8,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32, attn_output_gate=True,
        linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=4, rms_norm_eps=1e-6,
        layer_types=["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 3 + ["full_attention"],
        full_attention_interval=4, max_position_embeddings=4096, tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25,
                         "mrope_section": [2, 1, 1], "mrope_interleaved": True},
        eos_token_id=0, mamba_ssm_dtype="float32",
    )
    vision = dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64, patch_size=16,
                  spatial_merge_size=2, temporal_patch_size=2, num_position_embeddings=64,
                  deepstack_visual_indexes=[])
    cfg = Qwen3_5Config(text_config=text, vision_config=vision, image_token_id=500, video_token_id=501,
                        vision_start_token_id=502, vision_end_token_id=503, tie_word_embeddings=False)
    m = Qwen3_5ForConditionalGeneration(cfg).eval()
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith("A_log"):
                p.copy_(torch.empty_like(p).uniform_(-1.0, 1.0, generator=g))
            elif name.endswith("dt_bias"):
                p.copy_(torch.empty_like(p).uniform_(-0.5, 0.5, generator=g))
            elif "norm" in name:
                p.copy_(torch.randn(p.shape, generator=g) * 0.2 + (1.0 if p.mean().abs() > 0.5 else 0.0))
            elif p.ndim >= 2:
                p.copy_(torch.randn(p.shape, generator=g) * (1.0 / p.shape[-1] ** 0.5))
            else:
                p.copy_(torch.randn(p.shape, generator=g) * 0.1)
    m = m.to(torch.bfloat16)
    # The release's names (transformers 5.5's `save_pretrained` nests the prefixes).
    from safetensors.torch import save_file
    sd = {f"model.language_model.{k}": v for k, v in m.model.language_model.state_dict().items()}
    sd.update({f"model.visual.{k}": v for k, v in m.model.visual.state_dict().items()})
    sd["lm_head.weight"] = m.lm_head.weight
    save_file({k: v.contiguous() for k, v in sd.items()}, os.path.join(out, "model.safetensors"),
              metadata={"format": "pt"})
    cfg.architectures = ["Qwen3_5ForConditionalGeneration"]
    cfg.save_pretrained(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    vocab = tokenizer(a.out)
    model(a.out, vocab)
    for f in ("generation_config.json",):
        p = os.path.join(a.out, f)
        if os.path.exists(p):
            os.remove(p)

    q = load_module(os.path.join(a.ref, "inference/model/qwen35.py"), "magi2_qwen35")
    enc = q.Qwen35TextEncoder(a.out, device="cpu", precision=torch.float32, skip_layer=2)
    # The text model loaded the checkpoint's language model (not a random one).
    from safetensors.torch import load_file
    sd = load_file(os.path.join(a.out, "model.safetensors"))
    w = sd["model.language_model.layers.0.mlp.down_proj.weight"].float()
    assert torch.equal(enc.text_model.layers[0].mlp.down_proj.weight, w), "text model weights not loaded"

    eng = engine_functions(os.path.join(a.ref, "inference/pipeline/inference_engine.py"))
    structured = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "data",
                                   "magi2_prompt.json")).read()
    plain = "A red fox trots through fresh snow."
    figures = {
        "plain": eng["_ensure_figure_tokens"](plain, [1]),
        "structured": eng["_ensure_figure_tokens"](structured, [1]),
    }
    prompts = {
        "plain": plain,
        "cjk": "一只红狐狸 trots through 雪 <Figure 1> at dawn",
        "i2v": figures["plain"],
        "i2v_structured": figures["structured"],
    }
    ref = {"figure_prompts": figures, "prompts": {}}
    for k, p in prompts.items():
        norm = enc._normalize_prompt(p)
        ids = enc.tokenizer([norm], max_length=enc.max_length, truncation=True)["input_ids"][0]
        with torch.no_grad():
            h = enc.encode(p)[0]
        e = {"prompt": p, "ids": list(ids)}
        if k != "i2v_structured":
            e["hidden"] = h.flatten().tolist()
        if "<Figure 1>" in norm:
            e["figure_rows"] = enc.get_target_token_indices(p, "<Figure 1>")
            e["figure_token"] = enc.get_special_token(p, ["<Figure 1>"], h[None])[0].tolist()
        ref["prompts"][k] = e
    with torch.no_grad():
        ids = enc.tokenizer([plain], return_tensors="pt")
        o = enc.text_model(**ids, output_hidden_states=True, return_dict=True)
    hs = o.hidden_states
    ref["num_hidden_states"] = len(hs)
    ref["plain_hidden_m2"] = hs[-2][0].flatten().tolist()
    ref["plain_hidden_m1"] = hs[-1][0].flatten().tolist()

    # The image preprocessing: a random 50 x 31 image, for a 80 x 48 and a 48 x 80 generation.
    rng = np.random.default_rng(3)
    rgb = rng.integers(0, 256, size=(31, 50, 3), dtype=np.uint8)
    img = Image.fromarray(rgb, "RGB")
    from diffusers.video_processor import VideoProcessor

    class Vae:
        def encode(self, x):
            return x

    class Bc:
        is_src_rank = True

        def broadcast(self, x):
            return x

    me = types.SimpleNamespace(image_broadcaster=Bc(), video_processor=VideoProcessor(vae_scale_factor=32),
                               device="cpu", dtype=torch.bfloat16, vae=Vae(), _vae_mode=None)
    ref["image"] = {"width": 50, "height": 31, "rgb": rgb.flatten().tolist(), "cases": []}
    for gw, gh, im in ((80, 48, img), (48, 80, img), (80, 48, img.transpose(Image.Transpose.TRANSPOSE))):
        x = eng["_encode_image"](me, im, "original", gh, gw)  # [1, 3, 1, h, w], float32 of bf16
        ref["image"]["cases"].append({
            "gen_width": gw, "gen_height": gh, "transposed": im is not img,
            "shape": list(x.shape[-2:]), "pixels": x[0, :, 0].flatten().tolist(),
        })
    json.dump(ref, open(os.path.join(a.out, "ref.json"), "w"))
    print("wrote", a.out, {k: len(v["ids"]) for k, v in ref["prompts"].items()}, len(hs))


if __name__ == "__main__":
    main()
