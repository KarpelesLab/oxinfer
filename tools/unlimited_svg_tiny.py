#!/usr/bin/env python3
# Builds a tiny random checkpoint of Unlimited-SVG's decoder in the layout of baidu/Unlimited-SVG
# (config.json with its keys, `model.safetensors` with its tensor names: bf16 matrices, float32
# norms and routers) and prints what the unit tests of oxinfer hold it to:
#
# - `src/unlimited_svg.rs`, `tiny_matches_reference`: the logits after 12 tokens and 8 greedy
#   tokens of `ref_unlimited_svg.decoder` (3 layers: a dense one and two MoE ones with 3 of 8
#   experts and a shared expert; dense attention, plain rotary positions). The Rust test writes
#   the same checkpoint from the same generator.
# - `src/unlimited_ocr.rs`, `position_tables_upsampled`: PyTorch's resampling of the encoder's
#   position tables to a larger grid (antialiased bicubic for the embeddings, linear for SAM's
#   relative positions), which only views larger than 1024 pixels use.
#
# The encoder itself has fixed sizes (a SAM ViT-B and a CLIP ViT-L) and is not part of the tiny
# checkpoint.
#
# usage: unlimited_svg_tiny.py OUT_DIR      (needs torch and numpy)
import json, os, sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ref_unlimited_svg import greedy


class Lcg:
    def __init__(self, seed):
        self.s = seed

    def next(self):
        self.s = (self.s * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        return self.s >> 40

    def units(self, n):
        return np.array([self.next() for _ in range(n)], np.float32) / np.float32(1 << 23) - np.float32(1.0)


CFG = {
    "architectures": ["UnlimitedSVGForCausalLM", "DeepseekOCRForCausalLM"], "model_type": "deepseek_vl_v2",
    "bos_token_id": 0, "eos_token_id": 1, "first_k_dense_replace": 1, "hidden_size": 64, "intermediate_size": 96,
    "moe_intermediate_size": 32, "n_routed_experts": 8, "n_shared_experts": 2, "num_attention_heads": 4,
    "num_experts_per_tok": 3, "num_hidden_layers": 3, "num_key_value_heads": 4, "topk_method": "greedy",
    "use_mla": False, "vocab_size": 96, "max_position_embeddings": 32768,
}


def checkpoint(c):
    g = Lcg(0x737667)
    stored, W = {}, {}

    def bf16(name, shape, scale):
        x = (np.float32(scale) * g.units(int(np.prod(shape)))).astype(np.float32)
        bits = (x.view(np.uint32) >> 16).astype(np.uint16)
        stored[name] = bits.reshape(shape)
        W[name] = torch.from_numpy((bits.astype(np.uint32) << 16).view(np.float32).reshape(shape).copy())

    def f32(name, shape, scale, bias):
        x = (np.float32(bias) + np.float32(scale) * g.units(int(np.prod(shape)))).astype(np.float32).reshape(shape)
        stored[name] = x
        W[name] = torch.from_numpy(x.copy())

    v, h = c["vocab_size"], c["hidden_size"]
    inter, mi, ne, ns = c["intermediate_size"], c["moe_intermediate_size"], c["n_routed_experts"], c["n_shared_experts"]
    bf16("model.embed_tokens.weight", [v, h], 1.0)
    bf16("lm_head.weight", [v, h], 0.25)
    f32("model.norm.weight", [h], 0.25, 1.0)
    for l in range(c["num_hidden_layers"]):
        p = f"model.layers.{l}."
        f32(p + "input_layernorm.weight", [h], 0.25, 1.0)
        f32(p + "post_attention_layernorm.weight", [h], 0.25, 1.0)
        for n in "qkvo":
            bf16(f"{p}self_attn.{n}_proj.weight", [h, h], 0.25)
        if l >= c["first_k_dense_replace"]:
            f32(p + "mlp.gate.weight", [ne, h], 0.5, 0.0)
            for e in range(ne):
                bf16(f"{p}mlp.experts.{e}.gate_proj.weight", [mi, h], 0.25)
                bf16(f"{p}mlp.experts.{e}.up_proj.weight", [mi, h], 0.25)
                bf16(f"{p}mlp.experts.{e}.down_proj.weight", [h, mi], 0.25)
            bf16(p + "mlp.shared_experts.gate_proj.weight", [mi * ns, h], 0.25)
            bf16(p + "mlp.shared_experts.up_proj.weight", [mi * ns, h], 0.25)
            bf16(p + "mlp.shared_experts.down_proj.weight", [h, mi * ns], 0.25)
        else:
            bf16(p + "mlp.gate_proj.weight", [inter, h], 0.25)
            bf16(p + "mlp.up_proj.weight", [inter, h], 0.25)
            bf16(p + "mlp.down_proj.weight", [h, inter], 0.25)
    return stored, W


def rows(name, values, per=8):
    print(f"{name} ({len(values)}):")
    for i in range(0, len(values), per):
        print("    " + " ".join(f"{x:.5f}," for x in values[i : i + per]))


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    torch.set_grad_enabled(False)
    stored, W = checkpoint(CFG)
    json.dump(CFG, open(os.path.join(out, "config.json"), "w"), indent=1)
    # bfloat16 has no numpy dtype: the file is written by hand in the safetensors layout.
    head, data = {}, b""
    for name, x in stored.items():
        raw = x.tobytes()
        head[name] = {"dtype": "F32" if x.dtype == np.float32 else "BF16", "shape": list(x.shape), "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    hj = json.dumps(head)
    hj += " " * (-len(hj) % 8)
    with open(os.path.join(out, "model.safetensors"), "wb") as f:
        f.write(len(hj).to_bytes(8, "little") + hj.encode() + data)

    ids = [(i * 7 + 3) % CFG["vocab_size"] for i in range(12)]
    logits, gen = greedy(W, CFG, W["model.embed_tokens.weight"][torch.tensor(ids)], 8, -1)
    rows("logits after the 12 tokens", logits.tolist())
    print("greedy:", gen)

    # The encoder's position tables on a larger grid.
    g = Lcg(11)
    table = torch.from_numpy(g.units(4 * 4 * 2).reshape(1, 4, 4, 2))
    up = F.interpolate(table.permute(0, 3, 1, 2), size=(8, 8), mode="bicubic", antialias=True, align_corners=False).permute(0, 2, 3, 1)
    rows("bicubic (antialias) of a 4x4x2 table to 8x8", up.reshape(-1).tolist())
    rel = torch.from_numpy(g.units(7 * 2).reshape(7, 2))
    lin = F.interpolate(rel.reshape(1, 7, -1).permute(0, 2, 1), size=15, mode="linear").reshape(-1, 15).permute(1, 0)
    rows("linear of a 7x2 table to 15", lin.reshape(-1).tolist())


if __name__ == "__main__":
    main()
