#!/usr/bin/env python3
"""Reference values for the Clef-2 joint schema head test in `src/clef_tests.rs`.

  python3 tools/clef_head_ref.py            # numpy port of JointSchemaHead.forward on the tiny head
  python3 tools/clef_head_ref.py --torch DIR  # also the release's own class (DIR holds
                                              # joint_schema_model.py; needs torch)

The tiny head (hidden 24, width 16, 4 heads, feed-forward 20, 2 routing and 2 decoder layers),
its inputs (30 hidden states, token ids, an LM head of 50 rows) and its three questions follow
closed-form patterns that the Rust test builds the same way (`pattern`), so no data file is
needed. Every weight is a multiple of 1/64 (exact in bf16).

The numpy port follows `JointSchemaHead.forward` of `joint_schema_model.py` line by line, in
float64: LayerNorm (eps 1e-5), nn.MultiheadAttention (in_proj split q, k, v; scale 1/sqrt(head
dim)), TransformerDecoderLayer with norm_first (self attention, attention to the unnormed memory,
feed-forward), exact GELU.
"""
import argparse
import math
import sys

import numpy as np

HIDDEN, WIDTH, HEADS, FF, ROUTING, LAYERS = 24, 16, 4, 20, 2, 2
N, VOCAB = 30, 50
# (type, question span, option spans)
QUESTIONS = [
    (0, (2, 5), [(6, 9), (9, 12)]),
    (1, (12, 14), [(14, 16), (16, 19), (19, 22)]),
    (2, (22, 25), [(25, 27), (27, 28), (28, 30)]),
]


def pattern(salt, shape, offset=0.0, scale=1.0):
    n = int(np.prod(shape)) if shape else 1
    k = np.arange(n, dtype=np.int64)
    v = (((k * 37 + salt * 101) % 23) - 11) / 64.0
    return (offset + scale * v).reshape(shape)


def shapes():
    h, w, f = HIDDEN, WIDTH, FF
    s = {
        "hidden_norm.weight": [h], "hidden_norm.bias": [h],
        "memory_projection.weight": [w, h], "question_projection.weight": [w, h],
        "option_question_projection.weight": [w, h], "global_projection.weight": [w, h],
        "option_context_projection.weight": [w, h], "option_lexical_projection.weight": [w, h],
        "type_embedding.weight": [3, w],
        "option_summary_norm.weight": [w], "option_summary_norm.bias": [w],
        "field_norm.weight": [w], "field_norm.bias": [w],
        "option_norm.weight": [w], "option_norm.bias": [w],
        "residual_scorer.0.weight": [w, 4 * w], "residual_scorer.0.bias": [w],
        "residual_scorer.3.weight": [1, w], "residual_scorer.3.bias": [1],
        "prior_logit_scale": [], "joint_logit_scale": [], "residual_gate": [],
    }
    def attn(p):
        s[p + ".in_proj_weight"] = [3 * w, w]
        s[p + ".in_proj_bias"] = [3 * w]
        s[p + ".out_proj.weight"] = [w, w]
        s[p + ".out_proj.bias"] = [w]
    for i in range(ROUTING):
        p = f"evidence_layers.{i}"
        for n in ("query_norm", "memory_norm", "feedforward_norm"):
            s[f"{p}.{n}.weight"] = [w]
            s[f"{p}.{n}.bias"] = [w]
        attn(p + ".attention")
        s[p + ".feedforward.0.weight"] = [f, w]
        s[p + ".feedforward.0.bias"] = [f]
        s[p + ".feedforward.3.weight"] = [w, f]
        s[p + ".feedforward.3.bias"] = [w]
    for i in range(LAYERS):
        p = f"layers.{i}"
        for n in ("norm1", "norm2", "norm3"):
            s[f"{p}.{n}.weight"] = [w]
            s[f"{p}.{n}.bias"] = [w]
        attn(p + ".self_attn")
        attn(p + ".multihead_attn")
        s[p + ".linear1.weight"] = [f, w]
        s[p + ".linear1.bias"] = [f]
        s[p + ".linear2.weight"] = [w, f]
        s[p + ".linear2.bias"] = [w]
    return s


def tiny_head():
    out = {}
    for salt, (name, shape) in enumerate(sorted(shapes().items())):
        is_norm_weight = "norm" in name and name.endswith(".weight")
        out[name] = pattern(salt, shape, offset=1.0 if is_norm_weight else 0.0)
    return out


def tiny_inputs():
    hidden = pattern(2000, [N, HIDDEN], scale=8.0)
    lm_head = pattern(1000, [VOCAB, HIDDEN])
    ids = (np.arange(N) * 7 + 3) % VOCAB
    return hidden, ids, lm_head


# ---- numpy port of JointSchemaHead.forward ------------------------------------------------------

def layer_norm(x, p, g):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + 1e-5) * g[p + ".weight"] + g[p + ".bias"]


def linear(x, p, g, bias=True):
    y = x @ g[p + ".weight"].T
    return y + g[p + ".bias"] if bias else y


def gelu(x):
    erf = np.vectorize(math.erf)
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def mha(q_in, kv_in, p, g):
    e = WIDTH
    w, b = g[p + ".in_proj_weight"], g[p + ".in_proj_bias"]
    q = q_in @ w[:e].T + b[:e]
    k = kv_in @ w[e:2 * e].T + b[e:2 * e]
    v = kv_in @ w[2 * e:].T + b[2 * e:]
    hd = e // HEADS
    out = np.zeros((q.shape[0], e))
    for h in range(HEADS):
        sl = slice(h * hd, (h + 1) * hd)
        s = q[:, sl] @ k[:, sl].T / math.sqrt(hd)
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        out[:, sl] = s @ v[:, sl]
    return linear(out, p + ".out_proj", g)


def evidence_layer(queries, memory, p, g):
    nq = layer_norm(queries, p + ".query_norm", g)
    nm = layer_norm(memory, p + ".memory_norm", g)
    queries = queries + mha(nq, nm, p + ".attention", g)
    x = layer_norm(queries, p + ".feedforward_norm", g)
    return queries + linear(gelu(linear(x, p + ".feedforward.0", g)), p + ".feedforward.3", g)


def decoder_layer(x, memory, p, g):
    n1 = layer_norm(x, p + ".norm1", g)
    x = x + mha(n1, n1, p + ".self_attn", g)
    x = x + mha(layer_norm(x, p + ".norm2", g), memory, p + ".multihead_attn", g)
    n3 = layer_norm(x, p + ".norm3", g)
    return x + linear(gelu(linear(n3, p + ".linear1", g)), p + ".linear2", g)


def normalize(x):
    return x / max(np.linalg.norm(x), 1e-12)


def forward(g, hidden, ids, lm_head, questions):
    sh = layer_norm(hidden, "hidden_norm", g)
    memory = linear(sh, "memory_projection", g, bias=False)
    global_vector = sh[-1]
    qv = np.stack([sh[s:e].mean(0) for _, (s, e), _ in questions])
    contexts, lexicals = [], []
    for _, _, spans in questions:
        contexts.append(np.stack([sh[s:e].mean(0) for s, e in spans]))
        lexicals.append(np.stack([lm_head[ids[s:e]].mean(0) for s, e in spans]))
    queries = [
        linear(c, "option_context_projection", g, False) + linear(l, "option_lexical_projection", g, False)
        + linear(qv[i], "option_question_projection", g, False)[None]
        for i, (c, l) in enumerate(zip(contexts, lexicals))
    ]
    routed = np.concatenate(queries, 0)
    for i in range(ROUTING):
        routed = evidence_layer(routed, memory, f"evidence_layers.{i}", g)
    counts = np.cumsum([len(spans) for _, _, spans in questions])[:-1]
    split = np.split(routed, counts, 0)
    base = linear(qv, "question_projection", g, False)
    summaries = []
    for field, options in zip(base, split):
        s = options @ field / math.sqrt(options.shape[-1])
        s = np.exp(s - s.max())
        s /= s.sum()
        summaries.append((s[:, None] * options).sum(0))
    types = np.array([t for t, _, _ in questions])
    fields = (base + layer_norm(np.stack(summaries), "option_summary_norm", g)
              + linear(global_vector, "global_projection", g, False)[None] + g["type_embedding.weight"][types])
    for i in range(LAYERS):
        fields = decoder_layer(fields, memory, f"layers.{i}", g)
    fields = layer_norm(fields, "field_norm", g)
    out = []
    for qi, (field, lexical, options) in enumerate(zip(fields, lexicals, split)):
        anchor = normalize(qv[qi] + global_vector)
        lexical_anchor = np.stack([normalize(l) for l in lexical])
        prior = math.exp(min(float(g["prior_logit_scale"]), math.log(100.0))) * (lexical_anchor @ anchor)
        options = layer_norm(options, "option_norm", g)
        f = np.broadcast_to(field, options.shape)
        cosine = (f * options).sum(-1) / np.sqrt(np.maximum((f * f).sum(-1) * (options * options).sum(-1), 1e-16))
        features = np.concatenate([f, options, f * options, np.abs(f - options)], -1)
        residual = linear(gelu(linear(features, "residual_scorer.0", g)), "residual_scorer.3", g)[:, 0]
        joint = math.exp(min(float(g["joint_logit_scale"]), math.log(100.0))) * cosine + residual
        gate = 1.0 / (1.0 + math.exp(-float(g["residual_gate"])))
        out.append(prior + gate * joint)
    return out


def torch_forward(ref_dir, g, hidden, ids, lm_head):
    """The release's own JointSchemaHead (float64) on the same head and inputs."""
    import torch
    sys.path.insert(0, ref_dir)
    from joint_schema_model import EncodedQuestion, EncodedRecord, JointSchemaHead

    head = JointSchemaHead(hidden_size=HIDDEN, width=WIDTH, routing_layers=ROUTING, layers=LAYERS,
                           heads=HEADS, feedforward=FF).double().eval()
    head.load_state_dict({k: torch.tensor(np.asarray(v)) for k, v in g.items()}, strict=True)
    record = EncodedRecord(
        input_ids=tuple(int(i) for i in ids),
        questions=tuple(EncodedQuestion(str(i), t, q, tuple(o), tuple(str(j) for j in range(len(o))))
                        for i, (t, q, o) in enumerate(QUESTIONS)),
        record_id="tiny",
    )
    with torch.no_grad():
        out = head(torch.tensor(hidden)[None], torch.tensor(ids)[None], torch.ones(1, N, dtype=torch.long),
                   [record], torch.tensor(lm_head))
    return [x.numpy() for x in out[0]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--torch", metavar="DIR", help="also run the release's JointSchemaHead from DIR")
    a = ap.parse_args()
    g = tiny_head()
    hidden, ids, lm_head = tiny_inputs()
    out = forward(g, hidden, ids, lm_head, QUESTIONS)
    for q in out:
        print("[" + ", ".join(f"{x:.9}" for x in q) + "]")
    if a.torch:
        ref = torch_forward(a.torch, g, hidden, ids, lm_head)
        diff = max(float(np.abs(x - y).max()) for x, y in zip(out, ref))
        print("torch JointSchemaHead (float64):")
        for q in ref:
            print("[" + ", ".join(f"{x:.9}" for x in q) + "]")
        print(f"max |numpy - torch| = {diff:.3g}")


if __name__ == "__main__":
    main()
