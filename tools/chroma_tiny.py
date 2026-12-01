#!/usr/bin/env python3
"""Reference values for the Chroma unit tests in `src/flux/chroma.rs` (no checkpoint needed).

  python tools/chroma_tiny.py --print

prints, from diffusers' own modules in float32:
  - `ChromaCombinedTimestepTextProjEmbeddings(num_channels=16, out_dim=5)` at timestep 637.5
    (the approximator's input rows);
  - a tiny `ChromaApproximator(in_dim=64, out_dim=8, hidden_dim=16, n_layers=2)` whose weights
    follow the closed-form patterns of the Rust test (`pat`), on those rows;
  - the `FlowMatchEulerDiscreteScheduler` sigmas of the Chroma1-HD scheduler config as
    `ChromaPipeline` sets them (4 steps), and the pipeline's text mask for a short prompt.
"""
import argparse

import numpy as np
import torch


def pat(a, m, den):
    return ((a % m) - (m // 2)) / den


def fill(lin, w, b):
    n_out, n_in = lin.weight.shape
    with torch.no_grad():
        lin.weight.copy_(torch.tensor([[w(i, j) for j in range(n_in)] for i in range(n_out)], dtype=torch.float32))
        lin.bias.copy_(torch.tensor([b(i) for i in range(n_out)], dtype=torch.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--print", action="store_true")
    ap.parse_args()
    torch.set_grad_enabled(False)
    torch.set_printoptions(precision=9, linewidth=200)
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.models.transformers.transformer_chroma import (
        ChromaApproximator,
        ChromaCombinedTimestepTextProjEmbeddings,
    )

    emb = ChromaCombinedTimestepTextProjEmbeddings(num_channels=16, out_dim=5)
    x = emb(torch.tensor([637.5], dtype=torch.float32))[0]  # [5, 64]
    print("input", tuple(x.shape))
    print("row0[:12]", x[0, :12].tolist())
    print("row0[16:32]", x[0, 16:32].tolist())
    print("row3 cos[:4]", x[3, 32:36].tolist(), "sin[:4]", x[3, 48:52].tolist())

    c, h, o = 64, 16, 8
    a = ChromaApproximator(in_dim=c, out_dim=o, hidden_dim=h, n_layers=2)
    fill(a.in_proj, lambda i, j: pat(5 * i + 3 * j, 17, 64.0), lambda i: pat(i, 9, 32.0))
    fill(a.out_proj, lambda i, j: pat(2 * i + 7 * j, 19, 32.0), lambda i: pat(3 * i, 7, 16.0))
    for l in range(2):
        with torch.no_grad():
            a.norms[l].weight.copy_(torch.tensor([1.0 + pat(i + l, 5, 16.0) for i in range(h)]))
        fill(a.layers[l].linear_1, lambda i, j: pat(3 * i + 5 * j + l, 13, 32.0), lambda i: pat(i + l, 7, 64.0))
        fill(a.layers[l].linear_2, lambda i, j: pat(7 * i + 2 * j + l + 1, 11, 32.0), lambda i: pat(2 * i + l, 5, 64.0))
    y = a(x[None])[0]
    print("approximator row0", y[0].tolist())
    print("approximator row4", y[4].tolist())

    cfg = dict(num_train_timesteps=1000, shift=3.0, use_dynamic_shifting=False, base_shift=0.5, max_shift=1.15,
               base_image_seq_len=256, max_image_seq_len=4096)
    s = FlowMatchEulerDiscreteScheduler(**cfg)
    # ChromaPipeline: sigmas = linspace(1, 1/steps, steps), mu = calculate_shift(...) (unused
    # without dynamic shifting).
    s.set_timesteps(sigmas=np.linspace(1.0, 1 / 4, 4), mu=1.15)
    print("sigmas", s.sigmas.tolist())
    print("timesteps", s.timesteps.tolist())

    # The pipeline's text mask: tokens up to and including the first padding token.
    tok_mask = torch.tensor([[1, 1, 1, 0, 0, 0, 0, 0]])
    seq = tok_mask.sum(dim=1)
    idx = torch.arange(tok_mask.size(1)).unsqueeze(0)
    print("text mask", (idx <= seq.unsqueeze(1)).float()[0].tolist())


if __name__ == "__main__":
    main()
