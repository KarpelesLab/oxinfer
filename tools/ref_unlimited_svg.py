#!/usr/bin/env python3
"""Reference outputs for baidu/Unlimited-SVG in float32 on the CPU, compared with oxinfer's dumps.

    M=~/.cache/oxinfer/hub/baidu--Unlimited-SVG
    oxinfer --model $M --image picture.png --device cpu --dump-mm ours --dump-logits ours.bin
    oxinfer --model $M --image picture.png --device cpu --show-tokens -n 64 2> ours.log
    python tools/ref_unlimited_svg.py $M --image picture.png --ours ours --ours-logits ours.bin \
        --ours-log ours.log --generate 64

This is NOT the checkpoint's own code: the Python files of the model repository are not executed
(they are downloaded data). It is a transcription of them into plain PyTorch, written from
reading `modeling_unlimitedsvg.py` (`infer()` with `crop_mode=False`, the feature packing),
`deepencoder.py` (the SAM ViT-B, the CLIP ViT-L, the projector), `modeling_deepseekv2.py` (the
decoder layer, its MoE) and transformers 4.46.3's `LlamaAttention` (the attention that code
selects with `use_mla: false`), with the preprocessing of the model card's `infer_hf.py`. What
it shares with the release is therefore PyTorch's and Pillow's own operations (the resampling of
images and of position tables, convolutions, attention, normalizations) and the tokenizer; a
misreading of the model's code common to this file and to oxinfer would not show.

The checks, in order: the prompt's token ids (with --ours-log), pixel values, encoder features,
the packed image embeddings, the logits after the prompt, the greedy tokens.

Needs torch, numpy, pillow, safetensors, tokenizers. `decoder()` is also what
`unlimited_svg_tiny.py` runs on a tiny random checkpoint.
"""
import argparse
import json
import math
import os
import re

import numpy as np
import torch
import torch.nn.functional as F

IMAGE_TOKEN = 128815


def diff(name, ours, ref):
    ours, ref = np.asarray(ours, np.float32).ravel(), np.asarray(ref, np.float32).ravel()
    if ours.shape != ref.shape:
        print(f"{name}: SHAPE MISMATCH ours {ours.shape} ref {ref.shape}")
        return
    d = np.abs(ours - ref)
    cos = float(ours @ ref / (np.linalg.norm(ours) * np.linalg.norm(ref) + 1e-30))
    print(f"{name}: n={ref.size} max|diff|={d.max():.3e} mean|diff|={d.mean():.3e} max|ref|={np.abs(ref).max():.3e} cos={cos:.8f}")


# ---- preprocessing (the model card's infer_hf.py, then infer(crop_mode=False)) -----------------


def load_view(path, side):
    from PIL import Image, ImageOps

    def flatten_alpha(image):
        if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
            return image.convert("RGB")
        rgba = image.convert("RGBA")
        white = Image.new("RGB", rgba.size, (255, 255, 255))
        white.paste(rgba, mask=rgba.getchannel("A"))
        return white

    with Image.open(path) as image:
        view = ImageOps.pad(
            flatten_alpha(ImageOps.exif_transpose(image)), (side, side), method=Image.Resampling.BICUBIC, color=(127, 127, 127)
        )
    # torchvision's ToTensor and Normalize(0.5, 0.5), then `.to(torch.bfloat16)`.
    x = torch.from_numpy(np.asarray(view, np.uint8).copy()).permute(2, 0, 1).float().div(255)
    return ((x - 0.5) / 0.5).to(torch.bfloat16).float()


# ---- the encoder (deepencoder.py) ---------------------------------------------------------------


def layer_norm(x, W, name, eps):
    return F.layer_norm(x, (x.shape[-1],), W[name + ".weight"], W[name + ".bias"], eps)


def layer_norm_2d(x, W, name, eps=1e-6):
    u = x.mean(1, keepdim=True)
    s = (x - u).pow(2).mean(1, keepdim=True)
    x = (x - u) / torch.sqrt(s + eps)
    return W[name + ".weight"][:, None, None] * x + W[name + ".bias"][:, None, None]


def get_rel_pos(size, rel_pos):
    dist = 2 * size - 1
    if rel_pos.shape[0] != dist:
        rel_pos = F.interpolate(rel_pos.reshape(1, rel_pos.shape[0], -1).permute(0, 2, 1), size=dist, mode="linear")
        rel_pos = rel_pos.reshape(-1, dist).permute(1, 0)
    coords = torch.arange(size)[:, None] - torch.arange(size)[None, :] + (size - 1)
    return rel_pos[coords.long()]


def sam_attention(x, W, p, heads=12):
    """`Attention.forward` over `[B, H, W, C]`, one head at a time (the global blocks of a
    2048-pixel view have 16384 tokens: a 1 GB score matrix per head)."""
    B, H, Wd, C = x.shape
    qkv = F.linear(x, W[p + "qkv.weight"], W[p + "qkv.bias"]).reshape(B, H * Wd, 3, heads, -1).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)  # [B, heads, HW, hd]
    Rh, Rw = get_rel_pos(H, W[p + "rel_pos_h"]), get_rel_pos(Wd, W[p + "rel_pos_w"])
    scale = q.shape[-1] ** -0.5
    out = torch.empty_like(q)
    for b in range(B):
        for h in range(heads):
            r_q = q[b, h].reshape(H, Wd, -1)
            rel_h = torch.einsum("hwc,hkc->hwk", r_q, Rh).reshape(H * Wd, H, 1)
            rel_w = torch.einsum("hwc,wkc->hwk", r_q, Rw).reshape(H * Wd, 1, Wd)
            att = (q[b, h] * scale) @ k[b, h].T
            att += (rel_h + rel_w).reshape(H * Wd, H * Wd)
            out[b, h] = att.softmax(-1) @ v[b, h]
            del att
    x = out.view(B, heads, H, Wd, -1).permute(0, 2, 3, 1, 4).reshape(B, H, Wd, -1)
    return F.linear(x, W[p + "proj.weight"], W[p + "proj.bias"])


def sam(px, W):
    """`ImageEncoderViT.forward`: `[1, 3, S, S]` to `[1, 1024, S / 64, S / 64]`."""
    p = "model.sam_model."
    x = F.conv2d(px, W[p + "patch_embed.proj.weight"], W[p + "patch_embed.proj.bias"], stride=16).permute(0, 2, 3, 1)
    pos = W[p + "pos_embed"]
    if pos.shape[1] != x.shape[1]:
        pos = F.interpolate(pos.permute(0, 3, 1, 2), size=(x.shape[1], x.shape[1]), mode="bicubic", antialias=True, align_corners=False)
        pos = pos.permute(0, 2, 3, 1)
    x = x + pos
    for i in range(12):
        b = f"{p}blocks.{i}."
        shortcut = x
        x = layer_norm(x, W, b + "norm1", 1e-6)
        if i not in (2, 5, 8, 11):
            ws = 14
            _, H, Wd, C = x.shape
            ph, pw = (ws - H % ws) % ws, (ws - Wd % ws) % ws
            x = F.pad(x, (0, 0, 0, pw, 0, ph))
            Hp, Wp = H + ph, Wd + pw
            x = x.view(1, Hp // ws, ws, Wp // ws, ws, C).permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, ws, ws, C)
            x = sam_attention(x, W, b + "attn.")
            x = x.view(1, Hp // ws, Wp // ws, ws, ws, -1).permute(0, 1, 3, 2, 4, 5).contiguous().view(1, Hp, Wp, -1)
            x = x[:, :H, :Wd, :].contiguous()
        else:
            x = sam_attention(x, W, b + "attn.")
        x = shortcut + x
        y = layer_norm(x, W, b + "norm2", 1e-6)
        y = F.linear(F.gelu(F.linear(y, W[b + "mlp.lin1.weight"], W[b + "mlp.lin1.bias"])), W[b + "mlp.lin2.weight"], W[b + "mlp.lin2.bias"])
        x = x + y
    x = F.conv2d(x.permute(0, 3, 1, 2), W[p + "neck.0.weight"])
    x = layer_norm_2d(x, W, p + "neck.1")
    x = F.conv2d(x, W[p + "neck.2.weight"], padding=1)
    x = layer_norm_2d(x, W, p + "neck.3")
    x = F.conv2d(x, W[p + "net_2.weight"], stride=2, padding=1)
    return F.conv2d(x, W[p + "net_3.weight"], stride=2, padding=1)


def clip(patch_embeds, W, heads=16):
    """`VitModel.forward` with SAM's features as the patch embeddings: `[1, 1 + n, 1024]`."""
    p = "model.vision_model."
    x = patch_embeds.flatten(2).transpose(1, 2)
    x = torch.cat([W[p + "embeddings.class_embedding"].expand(1, 1, -1), x], dim=1)
    pos = W[p + "embeddings.position_embedding.weight"]
    src, tgt = int(math.sqrt(pos.shape[0] - 1)), int(math.sqrt(x.shape[1]))
    if src != tgt:
        grid = pos[1:].view(1, src, src, -1).permute(0, 3, 1, 2).contiguous()
        grid = F.interpolate(grid, size=(tgt, tgt), mode="bicubic", antialias=True, align_corners=False)
        pos = torch.cat([pos[:1], grid.permute(0, 2, 3, 1).view(tgt * tgt, -1)], dim=0)
    x = x + pos[None]
    x = layer_norm(x, W, p + "pre_layrnorm", 1e-5)
    n = x.shape[1]
    for i in range(24):
        b = f"{p}transformer.layers.{i}."
        y = layer_norm(x, W, b + "layer_norm1", 1e-5)
        qkv = F.linear(y, W[b + "self_attn.qkv_proj.weight"], W[b + "self_attn.qkv_proj.bias"]).view(1, n, 3, heads, -1)
        q, k, v = (qkv[:, :, j].permute(0, 2, 1, 3) for j in range(3))
        y = F.scaled_dot_product_attention(q, k, v).permute(0, 2, 1, 3).reshape(1, n, -1)
        x = x + F.linear(y, W[b + "self_attn.out_proj.weight"], W[b + "self_attn.out_proj.bias"])
        y = layer_norm(x, W, b + "layer_norm2", 1e-5)
        y = F.linear(y, W[b + "mlp.fc1.weight"], W[b + "mlp.fc1.bias"])
        x = x + F.linear(y * torch.sigmoid(1.702 * y), W[b + "mlp.fc2.weight"], W[b + "mlp.fc2.bias"])
    return x


def encode(px, W):
    """`UnlimitedSVGModel.forward` without tiles: the encoder features `[n, 2048]` and the packed
    embeddings `[(g + 1) * g + 1, hidden]` (a newline after each row, then the separator)."""
    f1 = sam(px[None], W)
    f2 = clip(f1, W)
    feats = torch.cat((f2[:, 1:], f1.flatten(2).permute(0, 2, 1)), dim=-1)
    emb = F.linear(feats, W["model.projector.layers.weight"], W["model.projector.layers.bias"])
    g = int(emb.shape[1] ** 0.5)
    emb = emb.view(g, g, -1)
    emb = torch.cat([emb, W["model.image_newline"][None, None, :].expand(g, 1, -1)], dim=1).view(-1, emb.shape[-1])
    return feats[0], torch.cat([emb, W["model.view_seperator"][None, :]], dim=0)


# ---- the decoder (modeling_deepseekv2.py, transformers' LlamaAttention) -------------------------


def rms_norm(x, w, eps):
    return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))


def mlp(x, W, p):
    return F.linear(F.silu(F.linear(x, W[p + "gate_proj.weight"])) * F.linear(x, W[p + "up_proj.weight"]), W[p + "down_proj.weight"])


def moe(x, W, p, cfg):
    scores = F.linear(x, W[p + "gate.weight"]).softmax(dim=-1)
    weight, idx = torch.topk(scores, k=cfg["num_experts_per_tok"], dim=-1, sorted=False)
    if cfg["num_experts_per_tok"] > 1 and cfg.get("norm_topk_prob", False):
        weight = weight / (weight.sum(dim=-1, keepdim=True) + 1e-20)
    weight = weight * cfg.get("routed_scaling_factor", 1.0)
    y = torch.zeros_like(x)
    for t in range(x.shape[0]):
        for w, e in zip(weight[t], idx[t]):
            y[t] += w * mlp(x[t], W, f"{p}experts.{int(e)}.")
    if cfg.get("n_shared_experts") is not None:
        y = y + mlp(x, W, p + "shared_experts.")
    return y


def is_moe(cfg, l):
    return cfg.get("n_routed_experts") is not None and l >= cfg.get("first_k_dense_replace", 0) and l % cfg.get("moe_layer_freq", 1) == 0


def decoder(W, cfg, embeds, cache):
    """The decoder over `embeds` (`[t, hidden]`) after the positions in `cache` (a list of
    per-layer `[keys, values]`, extended in place): the final-normed hidden states."""
    heads, eps = cfg["num_attention_heads"], float(cfg.get("rms_norm_eps", 1e-6))
    t, h = embeds.shape
    hd = h // heads
    start = cache[0][0].shape[1] if cache[0] else 0
    inv_freq = 1.0 / (cfg.get("rope_theta", 10000.0) ** (torch.arange(0, hd, 2).float() / hd))
    freqs = torch.outer(torch.arange(start, start + t).float(), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos, sin = emb.cos()[None], emb.sin()[None]

    def rot(v):
        half = torch.cat((-v[..., hd // 2 :], v[..., : hd // 2]), dim=-1)
        return v * cos + half * sin

    mask = torch.full((t, start + t), float("-inf")).triu(start + 1)
    x = embeds
    for l in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{l}."
        y = rms_norm(x, W[p + "input_layernorm.weight"], eps)
        q, k, v = (F.linear(y, W[f"{p}self_attn.{n}_proj.weight"]).view(t, heads, hd).transpose(0, 1) for n in "qkv")
        q, k = rot(q), rot(k)
        if cache[l]:
            k, v = torch.cat([cache[l][0], k], dim=1), torch.cat([cache[l][1], v], dim=1)
        cache[l][:] = [k, v]
        att = (q @ k.transpose(1, 2)) / math.sqrt(hd) + mask
        y = (att.softmax(-1) @ v).transpose(0, 1).reshape(t, h)
        x = x + F.linear(y, W[p + "self_attn.o_proj.weight"])
        y = rms_norm(x, W[p + "post_attention_layernorm.weight"], eps)
        x = x + (moe(y, W, p + "mlp.", cfg) if is_moe(cfg, l) else mlp(y, W, p + "mlp."))
    return rms_norm(x, W["model.norm.weight"], eps)


def logits_of(W, hidden):
    return F.linear(hidden, W["lm_head.weight"])


def greedy(W, cfg, embeds, n, eos):
    """The logits after `embeds` and up to `n` greedy tokens (stopping after `eos`)."""
    cache = [[] for _ in range(cfg["num_hidden_layers"])]
    first = logits_of(W, decoder(W, cfg, embeds, cache)[-1])
    out, logits = [], first
    for _ in range(n):
        tok = int(logits.argmax())
        out.append(tok)
        if tok == eos:
            break
        logits = logits_of(W, decoder(W, cfg, W["model.embed_tokens.weight"][tok][None], cache)[-1])
    return first, out


def load_weights(model):
    from safetensors import safe_open

    W = {}
    for name in sorted(os.listdir(model)):
        if name.endswith(".safetensors"):
            with safe_open(os.path.join(model, name), framework="pt", device="cpu") as f:
                for key in f.keys():
                    W[key] = f.get_tensor(key).float()
    return W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--image")
    ap.add_argument("--prompt", default="<image> SVG:")
    ap.add_argument("--view", type=int, default=2048)
    ap.add_argument("--ours", help="prefix of --dump-mm")
    ap.add_argument("--ours-logits")
    ap.add_argument("--ours-log", help="stderr of a --show-tokens run (prompt and output ids)")
    ap.add_argument("--generate", type=int, default=0)
    ap.add_argument("--dump", help="prefix to write the reference tensors to")
    a = ap.parse_args()

    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    from tokenizers import Tokenizer

    cfg = json.load(open(os.path.join(a.model, "config.json")))
    tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    W = load_weights(a.model)
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids

    # infer(): the `plain` template is the prompt itself, stripped; BOS, then the text around
    # the image's tokens.
    prompt = a.prompt.strip()
    g = math.ceil((a.view // 16) / 4)
    n_image = (g + 1) * g + 1
    if a.image:
        before, after = prompt.split("<image>")
        ids = [0] + enc(before) + [IMAGE_TOKEN] * n_image + enc(after)
    else:
        ids = [0] + enc(prompt)
    print(f"prompt: {len(ids)} tokens, {n_image if a.image else 0} image tokens")

    ours_ids = ours_out = None
    if a.ours_log:
        log = open(a.ours_log).read()
        m = re.search(r"\[prompt ids \(\d+\): \[([^\]]*)\]", log)
        ours_ids = [int(x) for x in m.group(1).split(",")] if m else None
        m = re.search(r"\[output ids: \[([^\]]*)\]", log)
        ours_out = [int(x) for x in m.group(1).split(",") if x.strip()] if m else None
        if ours_ids is not None:
            print("prompt ids:", "identical" if ours_ids == ids else f"DIFFERENT (ours {len(ours_ids)}, ref {len(ids)})")

    embeds = W["model.embed_tokens.weight"][torch.tensor(ids)].clone()
    if a.image:
        px = load_view(a.image, a.view)
        feats, packed = encode(px, W)
        embeds[torch.tensor(ids) == IMAGE_TOKEN] = packed
        if a.dump:
            px.numpy().tofile(a.dump + "_pixels.bin")
            feats.numpy().tofile(a.dump + "_features.bin")
            packed.numpy().tofile(a.dump + "_image.bin")
        if a.ours:
            diff("pixel values", np.fromfile(a.ours + "_pixels.bin", np.float32), px.numpy())
            diff("encoder features", np.fromfile(a.ours + "_features.bin", np.float32), feats.numpy())
            diff("image embeddings (packed)", np.fromfile(a.ours + "_image.bin", np.float32), packed.numpy())

    logits, gen = greedy(W, cfg, embeds, a.generate, cfg.get("eos_token_id", 1))
    logits = logits.numpy()
    top = np.argsort(-logits)[:10]
    print("ref top10:", " ".join(f"{i}:{logits[i]:.3f}" for i in top))
    if a.dump:
        logits.astype(np.float32).tofile(a.dump + "_logits.bin")
    if a.ours_logits:
        ours = np.fromfile(a.ours_logits, np.float32)
        diff("logits after the prompt", ours, logits)
        otop = np.argsort(-ours)[:10]
        print("ours top10:", " ".join(f"{i}:{ours[i]:.3f}" for i in otop))
        print("top10:", "same tokens, same order" if list(otop) == list(top) else "DIFFERENT")
    if a.generate > 0:
        print(f"ref greedy ({len(gen)} tokens): {gen}")
        print(repr(tok.decode(gen, skip_special_tokens=False)))
        if ours_out is not None:
            n = min(len(ours_out), len(gen))
            same = next((i for i in range(n) if ours_out[i] != gen[i]), n)
            if same == len(gen) == len(ours_out):
                print(f"greedy tokens: identical ({same})")
            else:
                print(f"greedy tokens: first {same} identical (ours {len(ours_out)}, ref {len(gen)})")


if __name__ == "__main__":
    main()
