#!/usr/bin/env python3
"""A numpy reference for a released Nemotron-H checkpoint (`nemotron_h`: Nemotron 3 Nano,
Nemotron-Cascade 2, Nemotron-Labs Cascade 3, Nemotron 3.5 Lightning), written from the model's
definition and independent of oxinfer and of PyTorch: the weights are read from the release's
safetensors shards as they are stored (bf16) and every operation runs in float32.

    python -I tools/ref_nemotron_h.py MODEL_DIR OUT.safetensors
        (--ids IDS.json | --text FILE | --chat CONVERSATION.json [--no-think])
        [--gen N] [--keep N] [--prompt-out FILE]

MODEL_DIR is read as data: `config.json`, `model.safetensors.index.json` and its shards, and for
--text and --chat `tokenizer.json` (the `tokenizers` library, no special tokens added, as
transformers tokenizes a rendered chat prompt) and `chat_template.jinja` (jinja2 as transformers
sets it up; the conversation is a JSON list of messages, or an object with `messages` and
`tools`). --prompt-out writes the prompt's text.

OUT is what `examples/nemotron_check.rs` reads: `ids` (I64), `logits` (the last --keep
positions of the prompt, default all of them, `[keep, vocab]`), `gen` (I64: --gen greedy tokens,
default 16) and `decode_logits` (`[gen, vocab]`: the logits after feeding each of them).

The model, per block `x += mixer(rms_norm(x))`:

- Mamba-2: `in_proj` gives the gate, the convolution input `x | B | C` and a time step per
  head; a causal depthwise convolution with bias, then SiLU; per head the recurrence
  `S <- exp(dt A) S + dt x B^T`, `y = S C + D x`, with `dt = softplus(dt + dt_bias)` clamped to
  the config's `time_step_limit` (`[0, inf]` when the config has none: no clamp) and
  `A = -exp(A_log)`; the heads of a group share `B` and `C` (head `h` is of group
  `h // (heads / groups)`, as the Mamba kernels and the release's own cached step have it; the
  release's PyTorch fallback for several tokens tiles the groups instead, see docs/nemotron.md);
  `y silu(gate)`, RMS-normed per group, through `out_proj`. This is the recurrence itself, one
  token after the other: the chunked scan of the release computes the same sums.
- attention: grouped-query causal attention without positions.
- MoE: a sigmoid router, the `num_experts_per_tok` best scores (after the selection bias)
  renormalized and scaled, experts `down(relu(up x)^2)`, plus the shared expert.
- MLP (`-` in the pattern; no 30B release has one): the same two-layer MLP, dense.

`nemotron_check --write-tiny DIR` writes a tiny random checkpoint in the release's layout to try
this file on without the weights.
"""
import json
import os
import struct
import sys

import numpy as np

F = np.float32


class Shards:
    """The tensors of a sharded safetensors checkpoint, mapped."""

    def __init__(self, folder):
        index = os.path.join(folder, "model.safetensors.index.json")
        if os.path.exists(index):
            with open(index) as f:
                files = sorted(set(json.load(f)["weight_map"].values()))
        else:
            files = ["model.safetensors"]
        self.where = {}
        for name in files:
            path = os.path.join(folder, name)
            with open(path, "rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                head = json.loads(f.read(n))
            data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)
            for k, v in head.items():
                if k != "__metadata__":
                    self.where[k] = (data, v)

    def get(self, name):
        """The tensor as float32 (bf16 values are exact in it)."""
        data, v = self.where[name]
        a, b = v["data_offsets"]
        raw = data[a:b]
        if v["dtype"] == "BF16":
            out = (raw.view(np.uint16).astype(np.uint32) << 16).view(F)
        elif v["dtype"] == "F32":
            out = np.array(raw.view(F))
        else:
            raise ValueError(f"{name}: dtype {v['dtype']}")
        return out.reshape(v["shape"])


def silu(x):
    return x / (F(1) + np.exp(-x))


def softplus(x):
    # (torch's: the identity above 20.)
    return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, F(20))))).astype(F)


def rms_norm(x, weight, eps):
    return x * (F(1) / np.sqrt((x * x).mean(-1, keepdims=True) + F(eps))) * weight


class Model:
    def __init__(self, folder):
        with open(os.path.join(folder, "config.json")) as f:
            c = json.load(f)
        if c["model_type"] != "nemotron_h":
            raise ValueError(c["model_type"])
        self.c = c
        self.w = Shards(folder)
        kinds = {"M": "mamba", "*": "attention", "E": "moe", "-": "dense"}
        self.blocks = c.get("layers_block_type") or [kinds[ch] for ch in c["hybrid_override_pattern"]]
        self.eps = c.get("layer_norm_epsilon", 1e-5)
        limit = c.get("time_step_limit") or c.get("mamba_dt_limit") or [0.0, float("inf")]
        self.dt_limit = (F(limit[0]), F(limit[1]))
        self.cache = {}
        self.experts = {}
        # The states: per Mamba block the last inputs of the convolution and the state matrices;
        # per attention block the keys and values.
        self.state = [None] * len(self.blocks)

    def t(self, name):
        if name not in self.cache:
            self.cache[name] = self.w.get(name)
        return self.cache[name]

    def expert(self, layer, e):
        """An expert's two matrices (kept: a prompt comes back to the same ones)."""
        key = (layer, e)
        if key not in self.experts:
            if len(self.experts) >= 1024:
                self.experts.pop(next(iter(self.experts)))
            p = f"backbone.layers.{layer}.mixer.experts.{e}."
            self.experts[key] = (self.w.get(p + "up_proj.weight"), self.w.get(p + "down_proj.weight"))
        return self.experts[key]

    def mamba(self, l, x):
        c, p = self.c, f"backbone.layers.{l}.mixer."
        heads, hd, groups, n = c["mamba_num_heads"], c["mamba_head_dim"], c["n_groups"], c["ssm_state_size"]
        inner, k = heads * hd, c.get("conv_kernel", 4)
        conv_dim = inner + 2 * groups * n
        proj = x @ self.t(p + "in_proj.weight").T
        assert proj.shape[1] == inner + conv_dim + heads
        gate, xbc, dt = proj[:, :inner], proj[:, inner : inner + conv_dim], proj[:, inner + conv_dim :]
        if self.state[l] is None:
            self.state[l] = [np.zeros((k - 1, conv_dim), F), np.zeros((heads, hd, n), F)]
        tail, s = self.state[l]
        # The convolution: position t sees the inputs t-k+1 .. t.
        padded = np.concatenate([tail, xbc])
        weight = self.t(p + "conv1d.weight")[:, 0, :]  # [conv_dim, k]
        conv = sum(padded[j : j + len(x)] * weight[:, j] for j in range(k)) + self.t(p + "conv1d.bias")
        self.state[l][0] = padded[len(padded) - (k - 1) :].copy()
        conv = silu(conv.astype(F))
        xs = conv[:, :inner].reshape(-1, heads, hd)
        per = heads // groups
        b = np.repeat(conv[:, inner : inner + groups * n].reshape(-1, groups, n), per, axis=1)
        cc = np.repeat(conv[:, inner + groups * n :].reshape(-1, groups, n), per, axis=1)
        a = -np.exp(self.t(p + "A_log").astype(F))
        d = self.t(p + "D")
        dt = np.clip(softplus(dt + self.t(p + "dt_bias")), self.dt_limit[0], self.dt_limit[1])
        y = np.empty((len(x), heads, hd), F)
        for i in range(len(x)):
            decay = np.exp(dt[i] * a)
            s = s * decay[:, None, None] + (dt[i][:, None] * xs[i])[:, :, None] * b[i][:, None, :]
            y[i] = np.einsum("hpn,hn->hp", s, cc[i]) + d[:, None] * xs[i]
        self.state[l][1] = s
        y = y.reshape(len(x), inner) * silu(gate)
        grouped = y.reshape(len(x), groups, inner // groups)
        grouped = grouped * (F(1) / np.sqrt((grouped * grouped).mean(-1, keepdims=True) + F(self.eps)))
        y = grouped.reshape(len(x), inner) * self.t(p + "norm.weight")
        return y @ self.t(p + "out_proj.weight").T

    def attention(self, l, x):
        c, p = self.c, f"backbone.layers.{l}.mixer."
        heads, kv, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        q = (x @ self.t(p + "q_proj.weight").T).reshape(len(x), heads, hd)
        k = (x @ self.t(p + "k_proj.weight").T).reshape(len(x), kv, hd)
        v = (x @ self.t(p + "v_proj.weight").T).reshape(len(x), kv, hd)
        if self.state[l] is not None:
            k = np.concatenate([self.state[l][0], k])
            v = np.concatenate([self.state[l][1], v])
        self.state[l] = [k, v]
        past = len(k) - len(x)
        out = np.empty((len(x), heads, hd), F)
        mask = np.triu(np.ones((len(x), len(k)), bool), past + 1)
        for h in range(heads):
            g = h // (heads // kv)
            scores = (q[:, h] @ k[:, g].T) * F(hd**-0.5)
            scores[mask] = -np.inf
            scores = scores - scores.max(-1, keepdims=True)
            prob = np.exp(scores)
            prob /= prob.sum(-1, keepdims=True)
            out[:, h] = prob @ v[:, g]
        return out.reshape(len(x), heads * hd) @ self.t(p + "o_proj.weight").T

    def mlp(self, up, down, x):
        h = np.maximum(x @ up.T, F(0))
        return (h * h) @ down.T

    def dense(self, l, x):
        p = f"backbone.layers.{l}.mixer."
        return self.mlp(self.t(p + "up_proj.weight"), self.t(p + "down_proj.weight"), x)

    def moe(self, l, x):
        c, p = self.c, f"backbone.layers.{l}.mixer."
        top = c["num_experts_per_tok"]
        scores = F(1) / (F(1) + np.exp(-(x @ self.t(p + "gate.weight").astype(F).T)))
        choice = scores + self.t(p + "gate.e_score_correction_bias")
        out = self.mlp(self.t(p + "shared_experts.up_proj.weight"), self.t(p + "shared_experts.down_proj.weight"), x)
        picked = np.argsort(-choice, axis=-1, kind="stable")[:, :top]
        weights = np.take_along_axis(scores, picked, -1)
        weights = weights / (weights.sum(-1, keepdims=True) + F(1e-20)) * F(c["routed_scaling_factor"])
        for e in np.unique(picked):
            rows, cols = np.nonzero(picked == e)
            up, down = self.expert(l, int(e))
            out[rows] += self.mlp(up, down, x[rows]) * weights[rows, cols][:, None]
        return out

    def forward(self, ids):
        """The logits of `ids`, which follow the tokens fed so far."""
        x = self.t("backbone.embeddings.weight")[np.asarray(ids)]
        for l, kind in enumerate(self.blocks):
            h = rms_norm(x, self.t(f"backbone.layers.{l}.norm.weight"), self.eps)
            x = x + getattr(self, kind)(l, h.astype(F)).astype(F)
        x = rms_norm(x, self.t("backbone.norm_f.weight"), self.eps)
        return (x @ self.t("lm_head.weight").T).astype(F)


def chat_prompt(folder, path, think):
    import jinja2
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    with open(path) as f:
        conv = json.load(f)
    messages, tools = (conv, None) if isinstance(conv, list) else (conv["messages"], conv.get("tools"))
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False, **kw)
    with open(os.path.join(folder, "chat_template.jinja"), encoding="utf-8") as f:
        template = env.from_string(f.read())
    return template.render(messages=messages, tools=tools, add_generation_prompt=True, enable_thinking=think)


def tokenize(folder, text):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(os.path.join(folder, "tokenizer.json")).encode(text, add_special_tokens=False).ids


def save(path, tensors):
    head, data = {}, b""
    for name, a in tensors.items():
        dtype = {"int64": "I64", "float32": "F32"}[str(a.dtype)]
        raw = a.tobytes()
        head[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    h = json.dumps(head).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + data)


def main():
    folder, out = sys.argv[1], sys.argv[2]
    a = sys.argv[3:]
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    gen, keep = int(opt("--gen", 16)), opt("--keep")
    text = None
    if "--ids" in a:
        with open(opt("--ids")) as f:
            ids = json.load(f)
    else:
        if "--chat" in a:
            text = chat_prompt(folder, opt("--chat"), "--no-think" not in a)
        else:
            with open(opt("--text"), encoding="utf-8") as f:
                text = f.read()
        ids = tokenize(folder, text)
    if text is not None and opt("--prompt-out"):
        with open(opt("--prompt-out"), "w", encoding="utf-8") as f:
            f.write(text)
    print(f"{len(ids)} tokens: {ids[:48]}{' ...' if len(ids) > 48 else ''}", file=sys.stderr)
    m = Model(folder)
    logits = m.forward(ids)
    keep = len(ids) if keep is None else min(int(keep), len(ids))
    produced, steps = [], []
    nxt = int(logits[-1].argmax())
    for _ in range(gen):
        produced.append(nxt)
        steps.append(m.forward([nxt])[0])
        nxt = int(steps[-1].argmax())
    print(f"greedy: {produced}", file=sys.stderr)
    tensors = {"ids": np.asarray(ids, np.int64), "logits": np.ascontiguousarray(logits[len(ids) - keep :])}
    if gen:
        tensors["gen"] = np.asarray(produced, np.int64)
        tensors["decode_logits"] = np.stack(steps)
    save(out, tensors)


main()
