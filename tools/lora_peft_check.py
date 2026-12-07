#!/usr/bin/env python3
"""Checks oxinfer's Qwen3.5 LoRA trainer against PyTorch + transformers + peft
(docs/learning.md, "Qwen3.5"), from what `examples/qwen35_train.rs dump` wrote:

    python -I tools/lora_peft_check.py MODEL_DIR DUMP_DIR

MODEL_DIR is the checkpoint's folder (config.json, *.safetensors), DUMP_DIR holds `adapter/`,
`grads/`, `episode.json` and the logits. The script
- loads the model in f32 with transformers (eager attention; the Gated DeltaNet layers on
  transformers' PyTorch path when the fla kernels are absent), and oxinfer's adapter folder with
  `peft.PeftModel.from_pretrained`, then checks that peft made exactly the folder's modules and
  read their values unchanged;
- compares the logits of the episode's tokens with the adapter (peft) against oxinfer's trainer
  and against oxinfer's inference forward with the folder attached, and without it (peft's
  `disable_adapter`) against oxinfer's base logits;
- computes the mean cross-entropy of the completion tokens and its gradient with respect to every
  `lora_A` / `lora_B` and compares them, tensor by tensor, with oxinfer's (`grads/`).

Needs torch, transformers, peft, safetensors, numpy. Prints one line per check and a summary.
"""

import json
import os
import sys

import numpy as np
import torch
from safetensors.numpy import load_file


def rel(a, b):
    """||a - b|| / ||b|| and max|a - b| / max|b|."""
    d = a - b
    nb = float(np.linalg.norm(b))
    mb = float(np.abs(b).max())
    return float(np.linalg.norm(d)) / max(nb, 1e-30), float(np.abs(d).max()) / max(mb, 1e-30)


def main():
    model_dir, dump = sys.argv[1], sys.argv[2]
    torch.set_num_threads(int(os.environ.get("THREADS", "16")))
    import transformers
    from peft import PeftModel

    info = json.load(open(os.path.join(dump, "episode.json")))
    cfg = transformers.AutoConfig.from_pretrained(model_dir)
    cls = transformers.AutoModelForImageTextToText if hasattr(cfg, "vision_config") else transformers.AutoModelForCausalLM
    model = cls.from_pretrained(model_dir, dtype=torch.float32, attn_implementation="eager")
    model.eval()
    print(f"transformers {transformers.__version__}, torch {torch.__version__}, {type(model).__name__}")

    adir = os.path.join(dump, "adapter")
    pm = PeftModel.from_pretrained(model, adir, is_trainable=True)
    pm.eval()  # no dropout (the folder says 0 anyway)
    want = load_file(os.path.join(adir, "adapter_model.safetensors"))
    got = {}
    for n, p in pm.named_parameters():
        if ".lora_" in n:
            got[n.replace(".default.weight", ".weight")] = p
    missing = sorted(set(want) - set(got))
    extra = sorted(set(got) - set(want))
    exact = all(np.array_equal(got[k].detach().numpy(), want[k]) for k in want if k in got)
    print(
        f"peft load: {len(want)} tensors in the folder, {len(got)} LoRA parameters made; "
        f"missing {len(missing)}, extra {len(extra)}, values read unchanged: {exact}"
    )
    for k in (missing + extra)[:10]:
        print("  mismatch:", k)

    tokens = torch.tensor([info["tokens"]], dtype=torch.long)
    t, vocab, p0 = tokens.shape[1], info["vocab"], info["prompt_len"]
    ours = lambda name: np.fromfile(os.path.join(dump, name), dtype="<f4").reshape(t, vocab)

    labels = tokens.clone()
    labels[0, :p0] = -100
    out = pm(input_ids=tokens, labels=labels, use_cache=False)
    logits = out.logits[0].detach().float().numpy()
    with torch.no_grad(), pm.disable_adapter():
        base = pm(input_ids=tokens, use_cache=False).logits[0].float().numpy()
    md = lambda a, b: float(np.abs(a - b).max())
    lo, la, lb = ours("logits.f32"), ours("logits_attached.f32"), ours("logits_base.f32")
    print(
        f"logits, {t} tokens: |peft - oxinfer trainer| <= {md(logits, lo):.3e}, "
        f"|peft - oxinfer --lora| <= {md(logits, la):.3e}, base |transformers - oxinfer| <= {md(base, lb):.3e}; "
        f"the adapter moves peft's logits by up to {md(logits, base):.3f}, logits up to {float(np.abs(logits).max()):.2f}"
    )
    agree = float((logits.argmax(-1) == lo.argmax(-1)).mean())
    print(f"argmax agreement peft / oxinfer: {agree * 100:.1f}%")

    loss = out.loss
    loss.backward()
    print(f"loss: torch {loss.item():.6f}, oxinfer {info['loss']:.6f}, difference {abs(loss.item() - info['loss']):.2e}")

    grads = load_file(os.path.join(dump, "grads", "adapter_model.safetensors"))
    rows = []
    for k in sorted(want):
        g = got[k].grad
        if g is None:
            print("  no gradient in torch for", k)
            continue
        a, b = grads[k].astype(np.float64), g.detach().numpy().astype(np.float64)
        rows.append((k, *rel(a, b), float(np.linalg.norm(b))))
    rows.sort(key=lambda r: -r[1])
    print("worst tensors (relative L2 error, max abs error / max |g|, |g|):")
    for k, r2, rm, n in rows[:8]:
        print(f"  {k}: {r2:.2e} {rm:.2e} {n:.3e}")
    r2s = np.array([r[1] for r in rows])
    rms = np.array([r[2] for r in rows])
    print(
        f"{len(rows)} gradient tensors: relative L2 error median {np.median(r2s):.2e}, worst {r2s.max():.2e}; "
        f"max abs error / max |g|: median {np.median(rms):.2e}, worst {rms.max():.2e}"
    )


if __name__ == "__main__":
    main()
