#!/usr/bin/env python3
# Reference outputs of a Mistral 5 ("NemoChonk") checkpoint in Mistral's layout (params.json,
# consolidated*.safetensors), computed with numpy in float64 from the stored weights: an
# implementation independent of oxinfer's (and of Mistral's serving code, which is not run),
# for a tiny checkpoint (src/mistral5_tiny.rs) or a few tokens of a real one.
#
#   usage: ref_mistral5.py MODEL_DIR OUT.safetensors N_PROMPT N_DECODE [SEED] [--ids a,b,c] [--mtp]
#
# Writes: ids (I64), logits [N_PROMPT, vocab] (every prompt position), hidden [N_PROMPT, dim]
# (the final normed hidden states), gen (I64: greedy tokens), decode_logits [N_DECODE, vocab]
# (the logits after feeding each of them), topk.{block} (I64 [rows, topk]: the positions the
# indexer chose for each prompt position past topk, sorted), and with --mtp mtp_logits
# [depth, vocab]: the draft head's logits after the prompt (see `mtp` below).
#
# Only the standard library and numpy; the checkpoint is read as data (the safetensors header
# is JSON, the tensors are memory-mapped).
import json
import mmap
import os
import struct
import sys

import numpy as np

F = np.float64


class Files:
    def __init__(self, d):
        self.t = {}
        names = sorted(n for n in os.listdir(d) if n.startswith("consolidated") and n.endswith(".safetensors"))
        if not names:
            raise SystemExit("no consolidated*.safetensors in " + d)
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
        elif dtype == "U8":
            return np.frombuffer(mm, dtype=np.uint8, count=count, offset=off).reshape(shape)
        else:
            raise SystemExit(f"{n}: dtype {dtype}")
        return a.reshape(shape)

    def get(self, n):
        return self.raw(n).astype(F)

    # A linear weight [out, in]: bf16, or MXFP4 (OCP Microscaling: 4-bit E2M1 elements, two a
    # byte with the first in the low nibble, and one E8M0 scale 2^(e - 127) per 32 elements).
    def lin(self, n):
        if self.t[n][2] != "U8":
            return self.get(n)
        codes = self.raw(n)
        e = self.raw(n + "_scale").astype(np.int64)
        lo, hi = codes & 0xF, codes >> 4
        nib = np.stack([lo, hi], axis=-1).reshape(codes.shape[0], -1)
        mag = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])[nib & 7]
        val = np.where(nib & 8, -mag, mag)
        scale = np.ldexp(1.0, e - 127)
        return val * np.repeat(scale, 32, axis=1)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def rms_norm(x, w, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def layer_norm(x, w, b, eps):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


class Model:
    def __init__(self, d):
        self.p = json.load(open(os.path.join(d, "params.json")))
        self.f = Files(d)
        p = self.p
        self.dim, self.eps = p["dim"], p["norm_eps"]
        self.clamp = p["squared_relu_tanh_clamp_scale"]
        self.max_forget = p["residual"]["wide_residual"]["retention"]["max_forget"]
        self.ns = p["residual"]["wide_residual"]["num_residuals"]
        # Blocks: (mixer char, mixer sublayer, ffn char or None, ffn name index).
        pat = p["hybrid_layer_pattern"]
        self.blocks = []
        i = 0
        while i < len(pat):
            assert pat[i] in "M*", pat
            ffn = pat[i + 1] if i + 1 < len(pat) and pat[i + 1] in "-E" else None
            # A mixture's tensors are named by its mixer's sublayer, a dense feed-forward's by its own.
            self.blocks.append((pat[i], i, ffn, i + 1 if ffn == "-" else i))
            i += 2 if ffn else 1
        self.reset()

    def reset(self):
        g = self.p["gdp"]
        self.pos = 0
        self.conv = {}
        self.state = {}
        self.kv = {}
        self.topk = {}
        for b, (m, l, _, _) in enumerate(self.blocks):
            if m == "M":
                ch = g["n_qk_heads"] * (g["qk_head_dim"] + g["num_householder"] * (g["qk_head_dim"] + g["v_head_dim"]))
                self.conv[b] = np.zeros((g["conv_kernel_size"] - 1, ch), F)
                self.state[b] = np.zeros((g["n_qk_heads"], g["v_head_dim"], g["qk_head_dim"]), F)
            else:
                self.kv[b] = ([], [], [])
        self.mtp_kv = ([], [], [])

    def act(self, x):
        return (self.clamp * np.tanh(np.maximum(x, 0.0) / self.clamp)) ** 2

    def read(self, streams, logit, norm):
        w = sigmoid(self.f.get(logit))
        return rms_norm((streams * w[:, None]).sum(0), self.f.get(norm), self.eps)

    def write(self, streams, p, y):
        keep = 1.0 - self.max_forget * sigmoid(-self.f.get(p + "writer.discount.retention_logit"))
        w = 2.0 * sigmoid(self.f.get(p + "writer.write_logit"))
        return streams * keep[:, None] + w[:, None] * y[None, :]

    def gdp(self, b, p, x):
        g = self.p["gdp"]
        nh, dk, dv, r = g["n_qk_heads"], g["qk_head_dim"], g["v_head_dim"], g["num_householder"]
        f = self.f
        qkv = np.concatenate([f.lin(p + "wq.weight") @ x, f.lin(p + "wk.weight") @ x, f.lin(p + "wv.weight") @ x])
        kern = np.concatenate([f.get(p + n + "_conv1d.weight") for n in "qkv"])  # [channels, kernel]
        window = np.concatenate([self.conv[b], qkv[None, :]])  # oldest first
        self.conv[b] = window[1:]
        mixed = silu((window.T * kern).sum(-1))
        q = mixed[: nh * dk].reshape(nh, dk)
        k = mixed[nh * dk : nh * dk * (1 + r)].reshape(nh, r, dk)
        v = mixed[nh * dk * (1 + r) :].reshape(nh, r, dv)
        beta = sigmoid(f.lin(p + "w_beta.weight") @ x).reshape(nh, r)
        logdec = -np.exp(f.get(p + "decay.A_log")) * softplus(f.lin(p + "w_decay.weight") @ x + f.get(p + "decay.dt_bias"))
        lo = g["decay"].get("lower_bound")
        if lo is not None:
            logdec = np.maximum(logdec, lo)
        out = np.zeros((nh, dv), F)
        for h in range(nh):
            s = self.state[b][h] * np.exp(logdec[h])
            for j in range(r):
                kn = k[h, j] / np.sqrt((k[h, j] ** 2).sum() + 1e-6)
                s = s + np.outer((v[h, j] - s @ kn) * beta[h, j], kn)
            self.state[b][h] = s
            qn = q[h] / np.sqrt((q[h] ** 2).sum() + 1e-6)
            out[h] = s @ qn * dk**-0.5
        out = out * silu(f.lin(p + "wo_gate.weight") @ x).reshape(nh, dv)
        out = out / np.sqrt((out * out).mean(-1, keepdims=True) + self.eps)
        return f.lin(p + "wo.weight") @ (out.reshape(-1) * f.get(p + "o_norm.weight"))

    def attention(self, cache, p, x, dsa, record=None):
        pr = self.p
        nh, hd = pr["n_heads"], pr["head_dim"]
        f = self.f
        keys, vals, ikeys = cache
        keys.append(f.lin(p + "wk.weight") @ x)
        vals.append(f.lin(p + "wv.weight") @ x)
        ip = p + "indexer."
        ikeys.append(layer_norm(f.lin(ip + "wk.weight") @ x, f.get(ip + "k_norm.weight"), f.get(ip + "k_norm.bias"), dsa["norm_eps"]))
        n = len(keys)
        sel = np.arange(n)
        if n > dsa["topk"]:
            ih, idim = dsa["n_heads"], dsa["head_dim"]
            qi = f.lin(ip + "wq_b.weight") @ layer_norm(x, f.get(ip + "q_input_norm.weight"), f.get(ip + "q_input_norm.bias"), dsa["norm_eps"])
            w = (f.lin(ip + "weights_proj.weight") @ x) * (ih * idim) ** -0.5
            sc = np.maximum(np.stack(ikeys) @ qi.reshape(ih, idim).T, 0.0) @ w  # [n]
            # The topk highest, ties to the lower position.
            order = sorted(range(n), key=lambda i: (-sc[i], i))[: dsa["topk"]]
            sel = np.array(sorted(order))
            if record is not None:
                record.append(sel.astype(np.int64))
        q = (f.lin(p + "wq.weight") @ x).reshape(nh, hd)
        kk = np.stack(keys)[sel]  # [n, n_kv * hd], one key / value head
        vv = np.stack(vals)[sel]
        s = q @ kk.T * hd**-0.5
        s = np.exp(s - s.max(-1, keepdims=True))
        a = s / s.sum(-1, keepdims=True)
        return f.lin(p + "wo.weight") @ (a @ vv).reshape(-1)

    def mlp(self, p, x):
        return self.f.lin(p + "w2.weight") @ self.act(self.f.lin(p + "w1.weight") @ x)

    def moe(self, p, x, routed):
        m = self.p["moe"]
        f = self.f
        logits = f.get(p + "gate.weight") @ routed
        score = sigmoid(logits)
        bias = f.get(p + "router_biases")
        key = logits + bias if m["router_bias_space"] == "logit" else score + bias
        top = sorted(range(len(key)), key=lambda i: (-key[i], i))[: m["num_experts_per_tok"]]
        w = score[top] / score[top].sum() * m["routed_scale"]
        lat = f.lin(p + "routed_expert_down_proj.weight") @ routed
        acc = np.zeros_like(lat)
        for e, we in zip(top, w):
            ep = f"{p}experts.{e}."
            acc += we * (f.lin(ep + "w2.weight") @ self.act(f.lin(ep + "w1.weight") @ lat))
        acc = rms_norm(acc, f.get(p + "routed_expert_norm.weight"), self.eps)
        return self.mlp(p + "shared_experts.", x) + f.lin(p + "routed_expert_up_proj.weight") @ acc

    # One token: its final normed hidden state.
    def step(self, tok, embedding=None):
        f = self.f
        e = f.get("tok_embeddings.weight")[tok] if embedding is None else embedding
        streams = np.tile(e, (self.ns, 1))
        for b, (mixer, l, ffn, fl) in enumerate(self.blocks):
            lp, fp = f"layers.{l}.", f"layers.{fl}."
            x = self.read(streams, lp + "attention_connection.reader.read_logit", lp + "attention_norm.weight")
            if ffn == "E":
                shortcut = self.read(streams, fp + "shortcut_moe_reader.read_logit", fp + "shortcut_moe_pre_norm.weight")
            if mixer == "M":
                y = self.gdp(b, lp + "attention.", x)
            else:
                y = self.attention(self.kv[b], lp + "attention.", x, self.p["dsa"], self.topk.setdefault(b, []))
            streams = self.write(streams, lp + "attention_connection.", y)
            if ffn:
                x = self.read(streams, fp + "ffn_connection.reader.read_logit", fp + "ffn_norm.weight")
                y = self.mlp(fp + "ffn.ffn.", x) if ffn == "-" else self.moe(fp, x, shortcut)
                streams = self.write(streams, fp + "ffn_connection.", y)
        self.pos += 1
        return self.read(streams, "wide_residual_readout.read_logit", "norm.weight")

    def logits(self, hidden):
        return self.f.get("output.weight") @ hidden

    # One step of the multi-token prediction head: from the hidden state `hidden` of the
    # previous step (the trunk's final normed state first) and the token `tok` that followed
    # it, the hidden state whose logits predict the token after `tok`. The layer has its own
    # attention cache with an entry per call: the head runs over every position the trunk read
    # (that position's state and the token that really followed), as Mistral's vLLM model keeps
    # it, and the draft steps add theirs after those.
    def mtp(self, tok, hidden):
        f = self.f
        t = self.p["mtp"]
        p = "mtp_layers.0."
        e = rms_norm(f.get("tok_embeddings.weight")[tok], f.get("mtp_norm_e.weight"), self.eps)
        h = rms_norm(hidden, f.get("mtp_norm_h.weight"), self.eps)
        x = f.lin("mtp_linear.weight") @ np.concatenate([e, h])
        cur = rms_norm(x, f.get(p + "attention_norm.weight"), self.eps)
        residual = x + self.attention(self.mtp_kv, p + "attention.", cur, t["dsa"])
        cur = rms_norm(residual, f.get(p + "ffn_norm.weight"), self.eps)
        routed = rms_norm(x, f.get(p + "shortcut_moe_pre_norm.weight"), self.eps) if t.get("shortcut_moe") else cur
        return rms_norm(residual + self.moe(p, cur, routed), f.get("mtp_norm.weight"), self.eps)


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
    a = sys.argv[1:]
    flags = [x for x in a if x.startswith("--")]
    ids_arg = a[a.index("--ids") + 1] if "--ids" in a else None
    a = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or a[i - 1] != "--ids")]
    d, out, n, nd = a[0], a[1], int(a[2]), int(a[3])
    seed = int(a[4]) if len(a) > 4 else 0
    m = Model(d)
    vocab = m.p["vocab_size"]
    if ids_arg:
        ids = [int(x) for x in ids_arg.split(",")]
    else:
        rng = np.random.default_rng(seed)
        ids = [int(x) for x in rng.integers(0, vocab, n)]
    res = {"ids": np.array(ids, np.int64)}
    hidden, logits = [], []
    for t in ids:
        h = m.step(t)
        hidden.append(h)
        logits.append(m.logits(h))
    res["hidden"] = np.stack(hidden)
    res["logits"] = np.stack(logits)
    for b, rows in m.topk.items():
        if rows:
            res[f"topk.{b}"] = np.stack(rows)
    if "--mtp" in flags and m.p.get("mtp"):
        # The head's cache over the prompt, then the drafts after it: the head applied `depth`
        # times, each on its own greedy token.
        for i in range(len(ids) - 1):
            m.mtp(ids[i + 1], hidden[i])
        h, tok, rows = hidden[-1], int(np.argmax(logits[-1])), []
        for _ in range(m.p["mtp"]["depth"]):
            h = m.mtp(tok, h)
            lg = m.logits(h)
            rows.append(lg)
            tok = int(np.argmax(lg))
        res["mtp_logits"] = np.stack(rows)
    gen, steps = [], []
    nxt = int(np.argmax(logits[-1]))
    for _ in range(nd):
        gen.append(nxt)
        lg = m.logits(m.step(nxt))
        steps.append(lg)
        nxt = int(np.argmax(lg))
    res["gen"] = np.array(gen, np.int64)
    if steps:
        res["decode_logits"] = np.stack(steps)
    save(out, res)
    print("prompt", len(ids), "gen", gen)
    print("top5 last", np.argsort(-logits[-1])[:5], np.sort(logits[-1])[::-1][:5])


main()
