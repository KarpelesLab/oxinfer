#!/usr/bin/env python3
"""Compares two folders written by `examples/qwen35_train.rs dump` for the same adapter and episode
on two copies of a model (docs/learning.md, "Qwen3.5"): a GGUF file and the safetensors release
it was converted from, or two precisions.

    python -I tools/lora_dump_compare.py DUMP_A DUMP_B

Checks that both ran the same tokens, that their adapter folders hold the same tensors (the
adapter `DUMP_B` was dumped with `--adapter DUMP_A/adapter`, so a GGUF-trained adapter read back
by the safetensors model), and prints the largest differences of the logits (the trainer's with
the adapter, the inference forward's with the folder attached, without the adapter) and the
relative L2 error of each gradient tensor, B taken as the reference.

Needs numpy and safetensors.
"""

import json
import os
import sys

import numpy as np
from safetensors.numpy import load_file


def main():
    a, b = sys.argv[1], sys.argv[2]
    ia = json.load(open(os.path.join(a, "episode.json")))
    ib = json.load(open(os.path.join(b, "episode.json")))
    if ia["tokens"] != ib["tokens"]:
        sys.exit("the two dumps ran different tokens")
    t, v = len(ia["tokens"]), ia["vocab"]
    print(f"{t} tokens, loss {ia['loss']:.6f} / {ib['loss']:.6f}, base loss {ia['base_loss']:.6f} / {ib['base_loss']:.6f}")
    aa = load_file(os.path.join(a, "adapter", "adapter_model.safetensors"))
    ab = load_file(os.path.join(b, "adapter", "adapter_model.safetensors"))
    same = set(aa) == set(ab) and all(np.array_equal(aa[k], ab[k]) for k in aa)
    print(f"adapter folders: {len(aa)} / {len(ab)} tensors, identical: {same}")

    def logits(d, name):
        return np.fromfile(os.path.join(d, name), dtype="<f4").reshape(t, v)

    base = logits(b, "logits_base.f32")
    moved = float(np.abs(logits(b, "logits_attached.f32") - base).max())
    for name in ["logits.f32", "logits_attached.f32", "logits_base.f32"]:
        x, y = logits(a, name), logits(b, name)
        d = float(np.abs(x - y).max())
        agree = float((x.argmax(1) == y.argmax(1)).mean() * 100)
        print(f"{name}: max |A - B| {d:.3e}, argmax agreement {agree:.1f}%")
    print(f"(the adapter moves B's logits by up to {moved:.3f}; logits up to {float(np.abs(base).max()):.2f})")
    ga = load_file(os.path.join(a, "grads", "adapter_model.safetensors"))
    gb = load_file(os.path.join(b, "grads", "adapter_model.safetensors"))
    errs = []
    for k in sorted(gb):
        x, y = ga[k], gb[k]
        errs.append((float(np.linalg.norm(x - y)) / max(float(np.linalg.norm(y)), 1e-30), k, float(np.linalg.norm(y))))
    errs.sort()
    e = np.array([x[0] for x in errs])
    print(f"{len(errs)} gradient tensors: relative L2 error median {np.median(e):.2e}, 90th percentile {np.percentile(e, 90):.2e}, worst {e.max():.2e}")
    for err, k, n in errs[-5:]:
        print(f"  {k}: {err:.2e} (|g| {n:.3e})")


if __name__ == "__main__":
    main()
