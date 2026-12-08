#!/usr/bin/env python3
"""A float32 reference of MiniCPM5 MoE (openbmb/MiniCPM5-15B-A2.5B) for checking oxinfer.

transformers' MiniCPM5MoeForCausalLM (modeling_minicpm5_moe.py, transformers >= 5.25) written out
with torch alone, reading the checkpoint's safetensors one layer at a time (a few GB resident):
gated attention (q_proj holds each head's query rows then its gate rows), RoPE on the halves, a
dense first layer, then sigmoid-routed experts with the selection bias, renormalized weights times
routed_scaling_factor, plus the shared expert.

    python tools/ref_minicpm5.py MODEL_DIR --prompt "What is 17*23?" [--think] --out logits.f32
    python tools/ref_minicpm5.py MODEL_DIR --ids 0,130072,... --out logits.f32

Prints the prompt's token ids (tokenized with `tokenizers`, the chat template rendered as the
model's), the top 10 next tokens, and writes the last position's logits (f32 LE) to --out:
compare with `oxinfer -m MODEL_DIR -p ... --dump-logits FILE`.
"""

import argparse
import json
import os
import struct

import torch
from safetensors import safe_open


def gguf_getter(path, nh, hd):
    """Tensors of a llama.cpp `minicpm5_moe` GGUF under the checkpoint's names, dequantized to
    float32 (`attn_q` / `attn_gate` interleaved back per head into `q_proj`)."""
    import re

    import numpy as np
    from gguf import GGUFReader
    from gguf.quants import dequantize

    r = GGUFReader(path)
    by = {t.name: t for t in r.tensors}

    def deq(n):
        t = by[n]
        v = dequantize(t.data, t.tensor_type)
        return torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)).reshape([int(d) for d in reversed(t.shape)])

    names = {
        "input_layernorm.weight": "attn_norm.weight",
        "post_attention_layernorm.weight": "ffn_norm.weight",
        "self_attn.k_proj.weight": "attn_k.weight",
        "self_attn.v_proj.weight": "attn_v.weight",
        "self_attn.o_proj.weight": "attn_output.weight",
        "mlp.gate_proj.weight": "ffn_gate.weight",
        "mlp.up_proj.weight": "ffn_up.weight",
        "mlp.down_proj.weight": "ffn_down.weight",
        "mlp.gate.weight": "ffn_gate_inp.weight",
        "mlp.gate.e_score_correction_bias": "exp_probs_b.bias",
        "mlp.shared_experts.gate_proj.weight": "ffn_gate_shexp.weight",
        "mlp.shared_experts.up_proj.weight": "ffn_up_shexp.weight",
        "mlp.shared_experts.down_proj.weight": "ffn_down_shexp.weight",
    }
    cache = {}

    def get(name):
        top = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight", "lm_head.weight": "output.weight"}
        if name in top:
            return deq(top[name])
        l, rest = re.match(r"model\.layers\.(\d+)\.(.*)", name).groups()
        b = f"blk.{l}."
        if rest == "self_attn.q_proj.weight":
            q, g = deq(b + "attn_q.weight"), deq(b + "attn_gate.weight")
            return torch.cat([q.view(nh, hd, -1), g.view(nh, hd, -1)], 1).reshape(2 * nh * hd, -1)
        m = re.match(r"mlp\.experts\.(\d+)\.(\w+)_proj\.weight", rest)
        if m:
            key = (l, m.group(2))
            if key not in cache:
                if any(k[0] != l for k in cache):
                    cache.clear()
                cache[key] = deq(f"{b}ffn_{m.group(2)}_exps.weight")
            return cache[key][int(m.group(1))]
        return deq(b + names[rest])

    return get


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--prompt")
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--ids")
    ap.add_argument("--out")
    ap.add_argument("--gguf", help="read the weights from this llama.cpp GGUF (dequantized; gguf-py on PYTHONPATH)")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.model, "config.json")))
    if a.ids:
        ids = [int(x) for x in a.ids.split(",")]
    else:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
        tail = "<think>\n" if a.think else "<think>\n\n</think>\n\n"
        text = f"<s><|im_start|>user\n{a.prompt}<|im_end|>\n<|im_start|>assistant\n{tail}"
        ids = tok.encode(text, add_special_tokens=False).ids
    print("ids", ",".join(map(str, ids)))

    if a.gguf:
        get = gguf_getter(a.gguf, cfg["num_attention_heads"], cfg.get("head_dim", 128))
    else:
        index = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]
        handles = {}

        def get(name):
            f = index[name]
            if f not in handles:
                handles[f] = safe_open(os.path.join(a.model, f), "pt")
            return handles[f].get_tensor(name).float()

    h = cfg["hidden_size"]
    nh, nkv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg.get("head_dim", 128)
    eps = cfg["rms_norm_eps"]
    theta = cfg.get("rope_theta", 5e6)
    n_exp, k = cfg["n_routed_experts"], cfg["num_experts_per_tok"]
    scale = cfg["routed_scaling_factor"]
    dense = cfg.get("first_k_dense_replace", 1)
    t = len(ids)

    def norm(x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w

    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
    ang = torch.arange(t, dtype=torch.float64)[:, None] * inv[None, :]
    cos = torch.cat([ang.cos(), ang.cos()], -1).float()
    sin = torch.cat([ang.sin(), ang.sin()], -1).float()

    def rope(x):  # [heads, t, hd]
        x1, x2 = x[..., : hd // 2], x[..., hd // 2 :]
        return x * cos + torch.cat([-x2, x1], -1) * sin

    def mlp(p, x):
        return (torch.nn.functional.silu(x @ get(p + "gate_proj.weight").T) * (x @ get(p + "up_proj.weight").T)) @ get(
            p + "down_proj.weight"
        ).T

    with torch.no_grad():
        x = get("model.embed_tokens.weight")[torch.tensor(ids)]
        mask = torch.full((t, t), float("-inf")).triu(1)
        for l in range(cfg["num_hidden_layers"]):
            p = f"model.layers.{l}."
            hn = norm(x, get(p + "input_layernorm.weight"))
            qg = (hn @ get(p + "self_attn.q_proj.weight").T).view(t, nh, 2 * hd)
            q, g = qg[..., :hd].transpose(0, 1), qg[..., hd:].reshape(t, nh * hd)
            kk = (hn @ get(p + "self_attn.k_proj.weight").T).view(t, nkv, hd).transpose(0, 1)
            v = (hn @ get(p + "self_attn.v_proj.weight").T).view(t, nkv, hd).transpose(0, 1)
            q, kk = rope(q), rope(kk)
            kk = kk.repeat_interleave(nh // nkv, 0)
            v = v.repeat_interleave(nh // nkv, 0)
            s = (q @ kk.transpose(1, 2)) / hd**0.5 + mask
            o = (s.softmax(-1) @ v).transpose(0, 1).reshape(t, nh * hd)
            x = x + (o * g.sigmoid()) @ get(p + "self_attn.o_proj.weight").T
            hn = norm(x, get(p + "post_attention_layernorm.weight"))
            if l < dense:
                x = x + mlp(p + "mlp.", hn)
                continue
            sc = (hn @ get(p + "mlp.gate.weight").T).sigmoid()
            choice = sc + get(p + "mlp.gate.e_score_correction_bias")
            idx = choice.topk(k, -1).indices
            w = sc.gather(1, idx)
            w = w / (w.sum(-1, keepdim=True) + 1e-20) * scale
            y = mlp(p + "mlp.shared_experts.", hn)
            for e in idx.unique().tolist():
                rows, slot = (idx == e).nonzero(as_tuple=True)
                y[rows] += w[rows, slot, None] * mlp(f"{p}mlp.experts.{e}.", hn[rows])
            x = x + y
            print(f"layer {l} done", flush=True)
        hn = norm(x[-1:], get("model.norm.weight"))
        logits = (hn @ get("lm_head.weight").T)[0]
    top = logits.topk(10)
    print("top10", [(i, round(v, 4)) for v, i in zip(top.values.tolist(), top.indices.tolist())])
    if a.out:
        with open(a.out, "wb") as f:
            f.write(struct.pack(f"<{logits.numel()}f", *logits.tolist()))


if __name__ == "__main__":
    main()
