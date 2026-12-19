#!/usr/bin/env python3
# Reference outputs of a Muse Glimmer checkpoint (meta-models/Muse-Glimmer-1.5-30B: `config.json`
# with `model_type: muse_glimmer`, `model*.safetensors`), computed with numpy from the stored
# weights: an implementation independent of oxinfer's (and of transformers'
# `modeling_muse_glimmer.py`, which is not run), for a tiny checkpoint (src/glimmer_tiny.rs) or
# a few tokens of a real one.
#
#   usage: ref_glimmer.py MODEL_DIR OUT.safetensors N_PROMPT N_DECODE [SEED] [--ids a,b,c]
#                         [--f32] [--feats l0,l1,..] [--image H,W[,SEED]] [--draft DRAFT_DIR]
#
# Writes: ids (I64), logits [N_PROMPT, vocab] (every prompt position; with more than 64 prompt
# tokens only the last 8), hidden (the final normed hidden states of the same rows), gen (I64:
# greedy tokens), decode_logits [N_DECODE, vocab] (the logits after feeding each of them); with
# --feats the residual stream entering those layers at every prompt position (feats [N_PROMPT,
# layers * hidden]; the layer count stands for the last layer's output before the final norm);
# with --image the soft tokens of a random image of H x W patches (pixels [H*W, 2*3*14*14],
# image [H*W/4, hidden]), which then stand before the prompt; with --draft the DFlash-2 draft's
# candidates after the prompt (see `Draft`).
#
# The text decoder (52 layers of 6656 in the release):
# - the token embedding goes through an RMS norm without a gain;
# - a layer is `x + norm(attn(norm(x)))`, `x + norm(mlp(norm(x)))`, every norm an RMS norm
#   scaling by `1 + weight`, the two after a sublayer with `post_norm_eps`;
# - queries and keys are RMS-normed per head without a gain, queries then times
#   `qk_scale_factor`; a rotary embedding (halves) on the sliding layers only, whose queries
#   see themselves and the `sliding_window - 1` positions before; nothing at all tells a global
#   layer a position;
# - the attended values of every query head are gated, `sigmoid(gate_proj(x))` per channel on
#   the layer's normed input, before the output projection;
# - SwiGLU with SiLU; a final RMS norm with a plain gain; logits
#   `cap tanh(lm_head(h) output_multiplier / cap)`.
#
# Weights are bf16 / f32 as stored, or the INT4 release's packed codes (`*.weight_packed`,
# `weight_scale`, `weight_offset` per 256 for the decoder: `(q + offset) scale`;
# `weight_scale`, `weight_min` per 32 for the vision tower: `q scale + min`; int8 `weight`
# with `weight_scale` per 32: `q scale`), each rounded to bf16 as the release says they are.
#
# Float64 unless --f32 (a real checkpoint: 30B weights, read one matrix at a time). Only the
# standard library and numpy; the checkpoint is read as data (the safetensors header is JSON,
# the tensors are memory-mapped).
import json
import mmap
import os
import struct
import sys

import numpy as np

F = np.float64


def bf16_round(a):
    """Rounds float32 values to the nearest bfloat16 (ties to even), as float32."""
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32)


class Files:
    def __init__(self, d):
        self.t = {}
        names = sorted(n for n in os.listdir(d) if n.endswith(".safetensors"))
        if not names:
            raise SystemExit("no *.safetensors in " + d)
        for n in names:
            f = open(os.path.join(d, n), "rb")
            (hl,) = struct.unpack("<Q", f.read(8))
            head = json.loads(f.read(hl))
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            for k, v in head.items():
                if k != "__metadata__":
                    self.t[k] = (mm, 8 + hl + v["data_offsets"][0], v["dtype"], v["shape"])

    def has(self, n):
        return n in self.t

    def raw(self, n):
        mm, off, dtype, shape = self.t[n]
        count = int(np.prod(shape)) if shape else 1
        if dtype == "BF16":
            u = np.frombuffer(mm, dtype="<u2", count=count, offset=off).astype(np.uint32) << 16
            a = u.view(np.float32)
        elif dtype == "F32":
            a = np.frombuffer(mm, dtype="<f4", count=count, offset=off)
        elif dtype == "F16":
            a = np.frombuffer(mm, dtype="<f2", count=count, offset=off).astype(np.float32)
        elif dtype == "U8":
            a = np.frombuffer(mm, dtype=np.uint8, count=count, offset=off)
        elif dtype == "I8":
            a = np.frombuffer(mm, dtype=np.int8, count=count, offset=off)
        else:
            raise SystemExit(f"{n}: dtype {dtype}")
        return a.reshape(shape)

    def get(self, n):
        return self.raw(n).astype(F)

    def codes(self, n, rows=None):
        p = self.raw(n + "_packed")
        if rows is not None:
            p = p[rows]
        q = np.stack([p & 0xF, p >> 4], axis=-1).reshape(p.shape[0], -1)
        return q.astype(np.float32)

    # A matrix [out, in] (or the rows `rows` of it): floats, or the INT4 release's packed forms.
    def lin(self, n, rows=None):
        cut = (lambda a: a) if rows is None else (lambda a: a[rows])
        if self.has(n):
            w = cut(self.raw(n))
            if self.t[n][2] == "I8":
                s = cut(self.raw(n + "_scale"))
                w = bf16_round(w.astype(np.float32) * np.repeat(s, w.shape[1] // s.shape[1], axis=1))
            return w.astype(F)
        q = self.codes(n, rows)
        s = cut(self.raw(n + "_scale"))
        g = q.shape[1] // s.shape[1]
        s = np.repeat(s, g, axis=1)
        if self.has(n + "_offset"):
            w = (q + np.repeat(cut(self.raw(n + "_offset")), g, axis=1)) * s
        else:
            w = q * s + np.repeat(cut(self.raw(n + "_min")), g, axis=1)
        return bf16_round(w).astype(F)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def gelu(x):
    from math import erf

    return x * 0.5 * (1.0 + np.vectorize(erf)(x / np.sqrt(2.0)))


def rms(x, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)


def layer_norm(x, w, b, eps):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


class Model:
    def __init__(self, d):
        self.cfg = json.load(open(os.path.join(d, "config.json")))
        self.f = Files(d)
        c = self.c = self.cfg["text_config"]
        self.dim, self.nl = c["hidden_size"], c["num_hidden_layers"]
        self.nh, self.nkv, self.hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.eps, self.post_eps = c["rms_norm_eps"], c["post_norm_eps"]
        self.window = c["sliding_window"]
        self.sliding = [t == "sliding_attention" for t in c["layer_types"]]
        self.rope = [bool(t) for t in c["layer_rope_theta"]]
        self.theta = c["rope_parameters"]["rope_theta"]
        self.inv = 1.0 / self.theta ** (np.arange(0, self.hd, 2, dtype=F) / self.hd)
        self.reset()

    def reset(self):
        self.pos = 0
        self.k = [np.zeros((0, self.nkv, self.hd), F) for _ in range(self.nl)]
        self.v = [np.zeros((0, self.nkv, self.hd), F) for _ in range(self.nl)]

    def embed(self, ids):
        return rms(self.f.lin("model.language_model.embed_tokens.weight", rows=np.array(ids)), self.eps)

    def rot(self, x, pos):
        # x [t, heads, hd]: `x cos + rotate_half(x) sin`, the angles of pair i at dims i and i + hd/2.
        a = np.asarray(pos, F)[:, None] * self.inv[None, :]
        cos = np.concatenate([np.cos(a), np.cos(a)], -1)[:, None, :]
        sin = np.concatenate([np.sin(a), np.sin(a)], -1)[:, None, :]
        h = self.hd // 2
        return x * cos + np.concatenate([-x[..., h:], x[..., :h]], -1) * sin

    def layer(self, i, x, feats=None):
        f, p = self.f, f"model.language_model.layers.{i}."
        t = x.shape[0]
        pos = np.arange(self.pos, self.pos + t)
        a = rms(x, self.eps) * (1.0 + f.get(p + "input_layernorm.weight"))
        q = (a @ f.lin(p + "self_attn.q_proj.weight").T).reshape(t, self.nh, self.hd)
        k = (a @ f.lin(p + "self_attn.k_proj.weight").T).reshape(t, self.nkv, self.hd)
        v = (a @ f.lin(p + "self_attn.v_proj.weight").T).reshape(t, self.nkv, self.hd)
        q = rms(q, self.eps) * self.c["qk_scale_factor"]
        k = rms(k, self.eps)
        if self.rope[i]:
            q, k = self.rot(q, pos), self.rot(k, pos)
        self.k[i] = np.concatenate([self.k[i], k])
        self.v[i] = np.concatenate([self.v[i], v])
        K, V = self.k[i], self.v[i]
        g = self.nh // self.nkv
        o = np.zeros((t, self.nh, self.hd), F)
        kpos = np.arange(K.shape[0])
        for r in range(t):
            see = kpos <= pos[r]
            if self.sliding[i]:
                see &= kpos > pos[r] - self.window
            for h in range(self.nh):
                s = (K[see, h // g] @ q[r, h]) * self.hd**-0.5
                o[r, h] = softmax(s) @ V[see, h // g]
        o = o.reshape(t, -1) * sigmoid(a @ f.lin(p + "self_attn.gate_proj.weight").T)
        o = o @ f.lin(p + "self_attn.o_proj.weight").T
        x = x + rms(o, self.post_eps) * (1.0 + f.get(p + "post_attention_layernorm.weight"))
        m = rms(x, self.eps) * (1.0 + f.get(p + "pre_feedforward_layernorm.weight"))
        m = silu(m @ f.lin(p + "mlp.gate_proj.weight").T) * (m @ f.lin(p + "mlp.up_proj.weight").T)
        m = m @ f.lin(p + "mlp.down_proj.weight").T
        return x + rms(m, self.post_eps) * (1.0 + f.get(p + "post_feedforward_layernorm.weight"))

    # Runs embeddings [t, dim]; the final normed states. `taps`: layers whose input is kept.
    def run(self, x, taps=()):
        kept = {}
        for i in range(self.nl):
            if i in taps:
                kept[i] = x
            x = self.layer(i, x)
            if os.environ.get("REF_GLIMMER_PROGRESS"):
                print("layer", i, file=sys.stderr, flush=True)
        if self.nl in taps:
            kept[self.nl] = x
        self.pos += x.shape[0]
        self.taps = np.concatenate([kept[i] for i in taps], -1) if taps else None
        return rms(x, self.eps) * self.f.get("model.language_model.norm.weight")

    def logits(self, h):
        c = self.c
        z = h @ self.f.lin("lm_head.weight").T * c["output_multiplier"]
        cap = c.get("final_logit_softcapping")
        return np.tanh(z / cap) * cap if cap else z

    # --- vision -------------------------------------------------------------------------
    # pixels [gh * gw, 2 * 3 * 14 * 14] (one image: the frame twice, each (channel, y, x)), the
    # grid in patches (both even). Returns the soft tokens [gh * gw / 4, dim].
    def image(self, pixels, gh, gw):
        f, v, p = self.f, self.cfg["vision_config"], "model.vision_tower."
        d, nh = v["hidden_size"], v["num_attention_heads"]
        hd = d // nh
        eps = v["layer_norm_eps"]
        side = v["pos_emb_height"]
        x = pixels @ f.lin(p + "patch_embedder.patch_embedding.weight").T
        # The position table, a `side` x `side` grid, resampled to the image's grid: patch
        # (y, x) samples it at column y and row x (the reference's grid_sample takes the first
        # coordinate as the width), bilinear, corners not aligned, zeros outside.
        tab = f.get(p + "patch_embedder.position_embedding_table.weight").reshape(side, side, d)

        def taps(n):
            c = (np.arange(n, dtype=F) + 0.5) * side / n - 0.5
            lo = np.floor(c)
            return lo.astype(int), c - lo

        (ylo, yw), (xlo, xw) = taps(gh), taps(gw)
        pe = np.zeros((gh, gw, d), F)
        for dy in (0, 1):
            for dx in (0, 1):
                col, row = ylo + dy, xlo + dx
                wy = yw if dy else 1.0 - yw
                wx = xw if dx else 1.0 - xw
                ok = ((col >= 0) & (col < side))[:, None] & ((row >= 0) & (row < side))[None, :]
                g = tab[np.clip(row, 0, side - 1)[None, :], np.clip(col, 0, side - 1)[:, None]]
                pe += g * (wy[:, None] * wx[None, :] * ok)[..., None]
        x = x + pe.reshape(gh * gw, d)
        x = layer_norm(x, f.get(p + "ln_pre.weight"), f.get(p + "ln_pre.bias"), eps)
        # Rotary angles over the whole head: the y angles on the first quarter, the x angles on
        # the second, the same again on the other half (positions from 1; y is the row).
        inv = 1.0 / v["rope_parameters"]["rope_theta"] ** (np.arange(0, hd // 2, 2, dtype=F) / (hd // 2))
        yy, xx = np.meshgrid(np.arange(gh, dtype=F) + 1, np.arange(gw, dtype=F) + 1, indexing="ij")
        ang = np.concatenate([xx.reshape(-1, 1) * inv, yy.reshape(-1, 1) * inv], -1)
        cos = np.concatenate([np.cos(ang), np.cos(ang)], -1)[:, None, :]
        sin = np.concatenate([np.sin(ang), np.sin(ang)], -1)[:, None, :]

        def rot(t):
            h = hd // 2
            return t * cos + np.concatenate([-t[..., h:], t[..., :h]], -1) * sin

        # Windows of `side` x `side` patches (in rows, then columns, ragged at the far edges):
        # a "window" layer attends inside its window, a "full" one over the image.
        win = (np.arange(gh)[:, None] // side) * ((gw + side - 1) // side) + np.arange(gw)[None, :] // side
        win = win.reshape(-1)
        for i, kind in enumerate(v["layer_types"]):
            q_ = f"{p}layers.{i}."
            a = layer_norm(x, f.get(q_ + "norm1.weight"), f.get(q_ + "norm1.bias"), 1e-5)
            q = rot((a @ f.lin(q_ + "attn.q_proj.weight").T + f.get(q_ + "attn.q_proj.bias")).reshape(-1, nh, hd))
            k = rot((a @ f.lin(q_ + "attn.k_proj.weight").T + f.get(q_ + "attn.k_proj.bias")).reshape(-1, nh, hd))
            val = (a @ f.lin(q_ + "attn.v_proj.weight").T + f.get(q_ + "attn.v_proj.bias")).reshape(-1, nh, hd)
            s = np.einsum("qhd,khd->hqk", q, k) * hd**-0.5
            if kind == "window_attention":
                s = np.where(win[None, :, None] == win[None, None, :], s, -np.inf)
            o = np.einsum("hqk,khd->qhd", softmax(s), val).reshape(-1, d)
            x = x + o @ f.lin(q_ + "attn.proj.weight").T + f.get(q_ + "attn.proj.bias")
            a = layer_norm(x, f.get(q_ + "norm2.weight"), f.get(q_ + "norm2.bias"), 1e-5)
            a = gelu(a @ f.lin(q_ + "mlp.fc1.weight").T + f.get(q_ + "mlp.fc1.bias"))
            x = x + a @ f.lin(q_ + "mlp.fc2.weight").T + f.get(q_ + "mlp.fc2.bias")
        x = layer_norm(x, f.get(p + "ln_post.weight"), f.get(p + "ln_post.bias"), eps)
        # 2 x 2 patches into one token: the channels of the four interleaved (channel-major).
        m = v["merge_size"]
        x = x.reshape(gh // m, m, gw // m, m, d).transpose(0, 2, 4, 1, 3).reshape(gh * gw // (m * m), d * m * m)
        x = gelu(x @ f.lin("model.vision_adapter.fc1.weight").T)
        x = gelu(x @ f.lin("model.vision_adapter.fc2.weight").T)
        return rms(x @ f.lin("model.vision_projection.weight").T, self.eps)


def save(path, tensors):
    head, data = {}, b""
    for k, v in tensors.items():
        if v.dtype == np.int64:
            dt, raw = "I64", v.astype("<i8").tobytes()
        else:
            dt, raw = "F32", v.astype("<f4").tobytes()
        head[k] = {"dtype": dt, "shape": list(v.shape), "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    h = json.dumps(head)
    h += " " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h.encode() + data)


def main():
    global F
    a = sys.argv[1:]
    valued = ("--ids", "--feats", "--image", "--draft")
    opt = {x: a[i + 1] for i, x in enumerate(a) if x in valued}
    if "--f32" in a:
        F = np.float32
    a = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or a[i - 1] not in valued)]
    d, out, n, nd = a[0], a[1], int(a[2]), int(a[3])
    seed = int(a[4]) if len(a) > 4 else 0
    m = Model(d)
    vocab = m.c["vocab_size"]
    if "--ids" in opt:
        ids = [int(x) for x in opt["--ids"].split(",")]
    else:
        rng = np.random.default_rng(seed)
        ids = [int(x) for x in rng.integers(0, vocab, n)]
    res = {"ids": np.array(ids, np.int64)}
    x = m.embed(ids)
    if "--image" in opt:
        v = [int(t) for t in opt["--image"].split(",")]
        gh, gw = v[0], v[1]
        rng = np.random.default_rng(v[2] if len(v) > 2 else 1)
        px = rng.uniform(-1.0, 1.0, (gh * gw, 3 * 14 * 14)).astype(np.float32)
        px = np.concatenate([px, px], -1)
        res["pixels"] = px
        img = m.image(px.astype(F), gh, gw)
        res["image"] = img
        x = np.concatenate([img, x])
    taps = tuple(int(t) for t in opt["--feats"].split(",")) if "--feats" in opt else ()
    h = m.run(x, taps)
    if taps:
        res["feats"] = m.taps
    keep = h if len(ids) <= 64 else h[-8:]
    logits = m.logits(keep)
    res["hidden"], res["logits"] = keep, logits
    gen, steps = [], []
    nxt = int(np.argmax(logits[-1]))
    for _ in range(nd):
        gen.append(nxt)
        lg = m.logits(m.run(m.embed([nxt])))[0]
        steps.append(lg)
        nxt = int(np.argmax(lg))
    res["gen"] = np.array(gen, np.int64)
    if steps:
        res["decode_logits"] = np.stack(steps)
    save(out, res)
    print("prompt", len(ids), "gen", gen)
    print("top5 last", np.argsort(-logits[-1])[:5], np.sort(logits[-1])[::-1][:5])


main()
