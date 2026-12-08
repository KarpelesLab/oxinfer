#!/usr/bin/env python3
"""CellGemma's decoding pipeline as the model card writes it, against oxinfer's output.

usage:
  ref_cellgemma.py MODEL_DIR OURS.json [--cell N]
      OURS.json: oxinfer's /v1/perturbations response (with vectors) for decoder D and sample
      cell N of controls_sample.json. Rebuilds the prompt, runs the card's ExpressionDecoder on
      oxinfer's text and compares the baseline, predicted expression and log-fold change.
  ref_cellgemma.py --tiny
      Prints the numbers of src/cellgemma_tests.rs (the tiny decoder of src/cellgemma_tiny.rs).

Needs torch, numpy, safetensors. Model files are read, never executed.
"""
import json, math, sys
import numpy as np
import torch
from torch import nn

# ---- the model card's code, verbatim but for the loading ----------------------------------

class ExpressionDecoder(nn.Module):
    def __init__(self, input_dim, hidden_dims, max_exp_arg=88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers, d = [self.bn0], input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features, control_expression):
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)


def top_genes(v, genes, k=1000, stable=False):
    # The card's np.argsort(v)[::-1] orders equal values its own way; stable=True orders them
    # as oxinfer does (the gene list's order).
    order = sorted(range(len(v)), key=lambda i: (-v[i], i)) if stable else np.argsort(v)[::-1]
    ranked = [genes[i] for i in order if v[i] > 0]
    return " ".join(ranked[:k])


def build_prompt(perturbation_text, genes, ctrl_expr, baseline, stable=False):
    return (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {top_genes(ctrl_expr, genes, stable=stable)}\n\n"
        f"Mean Global prediction: {top_genes(baseline, genes, stable=stable)}\n"
        "Target: "
    )


def parse_genes(text, gene_to_idx):
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+")]
    down = [t[1:].upper() for t in tokens if t.startswith("-")]
    up = [g for g in up if g in gene_to_idx]
    down = [g for g in down if g in gene_to_idx]
    return up, down


def reconstruct(text, genes, ctrl_expr, baseline, decoder):
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    up, down = parse_genes(text, gene_to_idx)
    residual_vec = np.zeros_like(baseline)
    if up or down:
        task_oh = [0.0] * 7 + [1.0]
        feats, ctrl_vals, idxs = [], [], []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                ctrl_vals.append(baseline[idx])
                idxs.append(idx)
        with torch.no_grad():
            deltas = decoder(torch.tensor(feats), torch.tensor(ctrl_vals))
        residual_vec[idxs] = deltas.cpu().numpy().flatten()
    predicted_expr = baseline + residual_vec
    return predicted_expr, predicted_expr - ctrl_expr

# ---- checks ---------------------------------------------------------------------------------


def load_decoder(d):
    import safetensors.torch
    cfg = json.load(open(f"{d}/config.json"))
    dec = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    dec.load_state_dict(safetensors.torch.load_file(f"{d}/model.safetensors"))
    return dec.eval(), json.load(open(f"{d}/mean_delta_global.json"))


def control(genes, expression, mean_deltas):
    genes = [g.upper() for g in genes]
    ctrl = np.array(expression, dtype=np.float32)
    md = {k.upper(): float(v) for k, v in mean_deltas.items()}
    mean_vec = np.array([md[g] for g in genes], dtype=np.float32)
    return genes, ctrl, np.maximum(0.0, ctrl + mean_vec)


def check(model_dir, ours_file, cell):
    ours = json.load(open(ours_file))
    name = ours["decoder"]
    dec, md = load_decoder(f"{model_dir}/decoders/{name}")
    cs = json.load(open(f"{model_dir}/controls_sample.json"))[name]
    genes, ctrl, base = control(cs["genes"], cs["cells"][cell]["expression"], md)
    p_card = build_prompt(ours["perturbation"], genes, ctrl, base)
    p_stable = build_prompt(ours["perturbation"], genes, ctrl, base, stable=True)
    print("prompt identical (ties in the gene list's order):", p_stable == ours["prompt"])
    a, b = p_card.split("Source: ")[1].split(), ours["prompt"].split("Source: ")[1].split()
    print(f"card's np.argsort prompt: same words {sum(x == y for x, y in zip(a, b))}/{len(a)} at the same place"
          " (the rest are ties ordered otherwise)")
    expr, lfc = reconstruct(ours["text"], genes, ctrl, base, dec)
    up, down = parse_genes(ours["text"], {g: i for i, g in enumerate(genes)})
    print("genes up / down:", len(up), len(down), "same lists:", up == ours["up"] and down == ours["down"])
    for k, ref in (("baseline", base), ("expression", expr), ("lfc", lfc)):
        o = np.array(ours[k], dtype=np.float32)
        print(f"{k}: max abs diff {np.abs(o - ref).max():.3g} (max |ref| {np.abs(ref).max():.3g})")
    changed = np.abs(expr - base) > 0
    print("genes the decoder changed:", int(changed.sum()))
    top = np.argsort(-np.abs(lfc), kind="stable")[:5]
    print("ref top |lfc|:", [(genes[i], round(float(lfc[i]), 4)) for i in top])
    print("our top |lfc|:", [(t["gene"], round(t["lfc"], 4)) for t in ours["top"][:5]])


def tiny():
    # src/cellgemma_tiny.rs: decoder_tensors(seed), GENES, sample_expression.
    genes = ["MYC", "GAPDH", "ACTB", "TP53", "IFNG", "CD4", "MT-CO1", "RPL3"]

    def tensors(seed):
        def f(shape, k):
            n = int(np.prod(shape))
            i = np.arange(n, dtype=np.float32)
            return torch.tensor((np.sin(i * np.float32(0.37) + np.float32(k) + np.float32(seed * 0.11)) * 0.5).astype(np.float32)).view(*shape)
        d0 = 13
        t = {"bn0.weight": f([d0], 1.0), "bn0.bias": f([d0], 2.0), "bn0.running_mean": f([d0], 3.0),
             "bn0.running_var": torch.tensor([0.5 + 0.1 * i + seed * 0.01 for i in range(d0)], dtype=torch.float32),
             "bn0.num_batches_tracked": torch.tensor(0)}
        d = d0
        for k, h in enumerate([32, 32, 32, 1]):
            i = 2 * k + 1
            t[f"mlp.{i}.weight"] = f([h, d], 4.0 + i)
            t[f"mlp.{i}.bias"] = f([h], 5.0 + i)
            d = h
        # The output straddles 0 (both branches of the activation).
        t["mlp.7.bias"] = torch.tensor([-1.862 if seed == 1 else -2.5])
        for k in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
            t[f"mlp.0.{k}"] = t[f"bn0.{k}"]
        return t

    def sample(cell):
        out = []
        for i in range(len(genes)):
            r = (i + cell) % 4
            out.append(0.0 if r == 0 else 1.5 if r == 1 else 0.25 + 0.5 * ((i * 7 + cell * 3) % 5))
        return out

    for seed in (1, 2):
        dec = ExpressionDecoder(12, [32, 32, 32]).eval()
        dec.load_state_dict(tensors(seed))
        md = {g.lower(): math.cos(i * 0.9 + seed) * 0.8 for i, g in enumerate(genes)}
        print(f"-- decoder seed {seed}")
        with torch.no_grad():
            feats = torch.tensor([[1.0, 0, 2, 1] + [0.0] * 7 + [1.0], [0.0, 3, 2, 5] + [0.0] * 7 + [1.0],
                                  [1.0, 1, 2, 1] + [0.0] * 7 + [1.0]])
            print("forward:", dec(feats, torch.tensor([0.75, 0.2, 0.0])).flatten().tolist())
        genes_, ctrl, base = control(genes, sample(1), md)
        print("baseline cell 1:", base.tolist())
        if seed == 1:
            print("prompt cell 1:", repr(build_prompt("Gene knockdown: X", genes_, ctrl, base, stable=True)))
        text = "+MYC +tp53 -GAPDH +NOTAGENE -ACTB +MYC -"
        expr, lfc = reconstruct(text, genes_, ctrl, base, dec)
        print("expression:", expr.tolist())
        print("lfc:", lfc.tolist())

if __name__ == "__main__":
    if "--tiny" in sys.argv:
        tiny()
    else:
        cell = int(sys.argv[sys.argv.index("--cell") + 1]) if "--cell" in sys.argv else 0
        check(sys.argv[1], sys.argv[2], cell)
