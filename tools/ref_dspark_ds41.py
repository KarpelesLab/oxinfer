#!/usr/bin/env python3
# Reference DeepSeek V4.1 DSpark draft from DeepSeek's own inference code (`inference/model.py`
# of deepseek-ai/DeepSeek-V4.1-Flash-1214: `Transformer.forward`, which returns the target
# features, and `forward_spec` with `DSparkBlock`, `DSparkAttention`, the Markov and confidence
# heads), in float32 on the CPU (tools/ref_deepseek41.py: TileLang kernels replaced by PyTorch,
# the quantization simulations off), on a tiny float checkpoint with draft stages
# (tools/deepseek41_tiny.py --dspark), to check oxinfer's target features, draft logits and
# confidences. The whole reference runs: the target on the prompt oxinfer ran (one prefill of all
# but the last token, then that token as a step, as `model.py` drafts), the stages on the
# reference's own features.
#
# usage: ref_dspark_ds41.py MODEL_DIR INFERENCE_DIR DUMP_DIR
#   DUMP_DIR: written by `cargo run --release --example dspark_check -- MODEL_DIR DRAFT.gguf
#     PROMPT DUMP_DIR --k 5 [--raw]` (DRAFT.gguf: tools/dspark_ds4_gguf.py MODEL_DIR ...):
#     meta.json {"n", "anchor", "k", "drafts", "ids", "conf"}, feats.f32 [n, n_feat],
#     logits.f32 [k, vocab].
# Prints the features' relative error and, per slot: max |diff|, relative error, argmax
# agreement, KL, and the confidences.
import json, os, sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ref_deepseek41 import load_weights, model_args, reference, tokenizer

d, inference, dump = sys.argv[1], sys.argv[2], sys.argv[3]
torch.set_num_threads(8)
torch.set_default_dtype(torch.float32)
M = reference(inference)
cfg = json.load(open(f"{d}/config.json"))
meta = json.load(open(f"{dump}/meta.json"))
n, anchor, k = meta["n"], meta["anchor"], meta["k"]
args = model_args(M, cfg, max(1024, n + 64))
assert args.dspark_block_size and args.n_mtp_layers, "the checkpoint has no DSpark stages"
model = M.Transformer(args, tokenizer(d))
model.float()
load_weights(model, d)

ids = torch.tensor(meta["ids"]).view(1, n)
ours_feats = torch.from_numpy(np.fromfile(f"{dump}/feats.f32", dtype=np.float32)).view(n, -1)
ours = torch.from_numpy(np.fromfile(f"{dump}/logits.f32", dtype=np.float32)).view(k, -1)
with torch.no_grad():
    # The prompt but its last token: the stages' window keys from its features.
    out, _, hid0 = model(ids[:, : n - 1], 0)
    assert model.forward_spec(out, hid0, 0) is None
    # The last token as a step: the anchor, then the block.
    out, _, hid1 = model(ids[:, n - 1:], n - 1)
    drafts, logits, conf = model.forward_spec(out, hid1, n - 1)
feats = torch.cat([hid0[0], hid1[0]]).float()
fd = (ours_feats - feats).abs().max().item()
print(f"target features [{n}, {feats.shape[1]}]: max |diff| {fd:.3e} (rel {fd / feats.abs().max().item():.2e})")
print("anchor: reference", out.item(), "ours", anchor)
ref = logits[0].float()
rc = torch.sigmoid(conf[0]).tolist()
print("reference drafts", drafts[0, 1:].tolist(), "ours", meta["drafts"])
for i in range(k):
    x, y = ours[i], ref[i]
    dd = (x - y).abs().max().item()
    rel = dd / y.abs().max().item()
    lx, ly = F.log_softmax(x.double(), -1), F.log_softmax(y.double(), -1)
    kl = (ly.exp() * (ly - lx)).sum().item()
    oc = meta["conf"][i] if i < len(meta.get("conf", [])) else float("nan")
    print(f"slot {i}: max |diff| {dd:.3e} (rel {rel:.2e}), argmax ours {x.argmax().item()} ref {y.argmax().item()}, "
          f"KL {kl:.2e}, confidence ours {oc:.6f} ref {rc[i]:.6f}")
