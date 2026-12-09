#!/usr/bin/env python3
"""Compares two `OXINFER_TOWER_TRACE` dumps of the Qwen vision tower op by op.

    tools/tower_trace_compare.py PREFIX_A PREFIX_B

For each op in the order the tower runs them: the largest absolute difference, the rms of the
differences, the fraction of values that differ at all, and the largest magnitude, so the first op
whose output differs on equal inputs stands out.
"""
import glob
import os
import sys

import numpy as np


def order(name):
    if name in ("embed", "cos", "sin"):
        return (0, ("embed", "cos", "sin").index(name), "")
    if name.startswith("b"):
        blk, op = name.split("_", 1)
        ops = ["norm1", "qkv", "q_rope", "k_rope", "att", "proj", "norm2", "fc1", "gelu", "fc2", "x"]
        return (1, int(blk[1:]), ops.index(op) if op in ops else 99)
    return (2, 0, name)


def main():
    a, b = sys.argv[1], sys.argv[2]
    names = sorted((os.path.basename(p)[len(os.path.basename(a)) + 1 : -4] for p in glob.glob(a + "_*.bin")), key=order)
    print(f"{'op':<16} {'max |d|':>10} {'rms d':>10} {'differ':>8} {'max |a|':>9}")
    for n in names:
        pb = f"{b}_{n}.bin"
        if not os.path.exists(pb):
            continue
        x = np.fromfile(f"{a}_{n}.bin", dtype=np.float32)
        y = np.fromfile(pb, dtype=np.float32)
        m = min(len(x), len(y))
        x, y = x[:m], y[:m]
        d = np.abs(x.astype(np.float64) - y)
        print(f"{n:<16} {d.max():10.3e} {np.sqrt((d * d).mean()):10.3e} {(x != y).mean():8.2%} {np.abs(x).max():9.3g}")


if __name__ == "__main__":
    main()
