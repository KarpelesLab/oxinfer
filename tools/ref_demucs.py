#!/usr/bin/env python3
"""Reference outputs of Demucs (the `demucs` package, github.com/adefossez/demucs) for
`examples/demucs_check.rs`, and the comparison of what that example wrote.

    # a deterministic stereo clip (raw f32, interleaved, 44.1 kHz)
    python tools/ref_demucs.py clip clip.f32 --seconds 25
    # one forward pass, every stage: the reference's tensors against OUT_DIR of `demucs_check stages`
    python tools/ref_demucs.py stages CKPT.th clip.f32 OUT_DIR
    # the whole track (apply_model: split, overlap, shifts) against `demucs_check track`
    python tools/ref_demucs.py track CKPT.th[,CKPT.th...] clip.f32 OUT.f32 [--shift-offsets 0,11025]
    # a tiny random HTDemucs checkpoint and its output on a fixed input (tests/data)
    python tools/ref_demucs.py tiny OUT.th OUT.json

`--demucs DIR` adds a checkout of the reference to the import path (otherwise the installed
package is used). Needs torch, einops, julius, tqdm, numpy.
"""
import argparse
import json
import math
import sys
from fractions import Fraction

import numpy as np


def load_demucs(path):
    if path:
        sys.path.insert(0, path)
    import torch
    from demucs import apply, htdemucs, states  # noqa: F401
    return torch, apply, htdemucs, states


def clip(seconds, sr=44100):
    """A deterministic stereo mix: a bass line, a chord pad, a vibrato lead, a sawtooth, kicks,
    noise bursts and a noise floor, panned differently."""
    n = int(seconds * sr)
    t = np.arange(n) / sr
    rng = np.random.RandomState(1234)
    bass = 0.25 * np.sin(2 * np.pi * 55 * (1 + (np.floor(t * 2) % 4) / 4) * t)
    pad = sum(0.06 * np.sin(2 * np.pi * f * t + i) for i, f in enumerate([220, 277.18, 329.63, 440]))
    lead = 0.15 * np.sin(2 * np.pi * 660 * t + 5 * np.sin(2 * np.pi * 5.5 * t)) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.7 * t))
    beat = (t * 2) % 1
    kick = 0.5 * np.sin(2 * np.pi * 50 * beat * np.exp(-beat * 8) * 4) * np.exp(-beat * 12)
    hat = 0.08 * rng.randn(n) * np.exp(-((t * 4) % 1) * 30)
    saw = 0.1 * (2 * ((t * 147 * (1 + (np.floor(t) % 3) / 3)) % 1) - 1)
    snare = 0.2 * rng.randn(n) * np.exp(-((t + 0.5) % 1) * 18)
    floor = 0.01 * rng.randn(2, n)
    left = bass + 0.7 * pad + 0.4 * lead + 0.8 * saw + kick + 0.6 * hat + snare + floor[0]
    right = bass + 0.4 * pad + 0.8 * lead + 0.3 * saw + kick + 0.9 * hat + snare + floor[1]
    return np.stack([left, right]).astype(np.float32)


def read_clip(path):
    return np.fromfile(path, dtype="<f4").reshape(-1, 2).T.copy()


def report(name, got, ref):
    got = got.astype(np.float64).reshape(-1)
    ref = ref.astype(np.float64).reshape(-1)
    if got.shape != ref.shape:
        print(f"{name:14s} SHAPE MISMATCH {got.shape} vs {ref.shape}")
        return
    d = np.abs(got - ref)
    peak = np.abs(ref).max()
    rms = math.sqrt((ref ** 2).mean())
    snr = 10 * math.log10((ref ** 2).sum() / max((d ** 2).sum(), 1e-300))
    print(f"{name:14s} max abs {d.max():.3e}  rel to peak {d.max() / max(peak, 1e-30):.3e}  "
          f"rel to rms {d.max() / max(rms, 1e-30):.3e}  snr {snr:6.1f} dB  (ref peak {peak:.3e})")


def stages(args):
    torch, apply, htdemucs, states = load_demucs(args.demucs)
    torch.set_num_threads(args.threads)
    model = states.load_model(args.ckpt)
    model.eval()
    mix = torch.from_numpy(read_clip(args.clip))[None]
    ref = {}

    def hook(name):
        def f(_m, _i, out):
            ref[name] = (out[0] if isinstance(out, tuple) else out)[0].detach().numpy()
        return f

    for i, m in enumerate(model.encoder):
        m.register_forward_hook(hook(f"enc{i}"))
    for i, m in enumerate(model.tencoder):
        m.register_forward_hook(hook(f"tenc{i}"))
    for i, m in enumerate(model.decoder):
        m.register_forward_hook(hook(f"dec{i}"))
    for i, m in enumerate(model.tdecoder):
        m.register_forward_hook(hook(f"tdec{i}"))
    if model.crosstransformer is not None:
        # both branches after the transformer, back at their own width
        def tr(_m, _i, out):
            ref["transformer"] = out[0][0].detach().numpy()
            ref["ttransformer"] = out[1][0].detach().numpy()

        def down(_m, _i, out):
            ref["transformer"] = out[0].detach().numpy().reshape(out.shape[1], model.nfft // 2 // model.stride ** model.depth, -1)

        def down_t(_m, _i, out):
            ref["ttransformer"] = out[0].detach().numpy()
        if model.bottom_channels:
            model.channel_downsampler.register_forward_hook(down)
            model.channel_downsampler_t.register_forward_hook(down_t)
        else:
            model.crosstransformer.register_forward_hook(tr)
    with torch.no_grad():
        length = mix.shape[-1]
        training = int(model.segment * model.samplerate)
        padded = torch.nn.functional.pad(mix, (0, training - length)) if length < training else mix
        z = model._spec(padded)
        ref["spec"] = model._magnitude(z)[0].numpy()
        out = model(mix)
    # the frequency embedding is added after the first encoder layer's hook
    if model.freq_emb is not None:
        frs = torch.arange(ref["enc0"].shape[-2])
        emb = model.freq_emb(frs).t()[:, :, None].detach().numpy()
        ref["enc0"] = ref["enc0"] + model.freq_emb_scale * emb
    ref["out"] = out[0].reshape(-1, out.shape[-1]).numpy()
    shapes = json.load(open(f"{args.out}/shapes.json"))
    order = ["spec"]
    n = len(model.encoder)
    for i in range(n):
        order += [f"tenc{i}", f"enc{i}"]
    order += ["transformer", "ttransformer"]
    for i in range(n):
        order += [f"dec{i}", f"tdec{i}"]
    order += ["out"]
    for name in order:
        if name not in ref:
            continue
        got = np.fromfile(f"{args.out}/{name}.f32", dtype="<f4")
        if list(ref[name].shape) != shapes[name]:
            print(f"{name:14s} SHAPE {shapes[name]} vs reference {list(ref[name].shape)}")
            continue
        report(name, got, ref[name])


def track(args):
    torch, apply, htdemucs, states = load_demucs(args.demucs)
    import random
    import time
    torch.set_num_threads(args.threads)
    models = [states.load_model(p) for p in args.ckpt.split(",")]
    weights = None
    if len(models) > 1:
        weights = [[1.0 if i == j else 0.0 for j in range(len(models[0].sources))] for i in range(len(models))]
    model = apply.BagOfModels(models, weights) if len(models) > 1 else models[0]
    wav = torch.from_numpy(read_clip(args.clip))
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    shifts = 0
    if args.shift_offsets:
        offs = [int(x) for x in args.shift_offsets.split(",")]
        shifts = len(offs)
        seq = iter(offs * len(models))
        random.randint = lambda a, b: next(seq)
    t0 = time.time()
    out = apply.apply_model(model, ((wav - mean) / std)[None], shifts=shifts, split=not args.no_split,
                            overlap=args.overlap, segment=args.segment, device="cpu")
    el = time.time() - t0
    out = (out * std + mean)[0].numpy()
    secs = wav.shape[-1] / 44100
    print(f"reference: {secs:.2f}s of audio in {el:.2f}s ({secs / el:.1f}x real time), "
          f"{torch.get_num_threads()} threads, torch {torch.__version__}")
    if args.save:
        out.astype("<f4").tofile(args.save)
    if args.out == "-":
        return
    got = np.fromfile(args.out, dtype="<f4").reshape(out.shape)
    for i, name in enumerate(models[0].sources):
        report(name, got[i], out[i])
    report("all stems", got, out)


def tiny(args):
    torch, apply, htdemucs, states = load_demucs(args.demucs)
    torch.manual_seed(7)
    kw = dict(sources=["drums", "bass", "other", "vocals"], channels=4, nfft=1024, depth=3, bottom_channels=16,
              t_layers=2, t_heads=4, norm_starts=1, segment=Fraction(1, 2), t_hidden_scale=2.0, dconv_comp=4)
    kw.update(json.loads(args.kwargs))
    model = htdemucs.HTDemucs(**kw)
    model.eval()
    # the scales start near zero: give every residual branch something to do
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith(".scale"):
                p.copy_(0.3 + 0.4 * torch.rand_like(p))
            elif "norm" in n and n.endswith(".bias"):
                p.copy_(0.1 * torch.randn_like(p))
    pkg = {"klass": htdemucs.HTDemucs, "args": (), "kwargs": kw,
           "state": {k: v.half() for k, v in model.state_dict().items()}}
    torch.save(pkg, args.out)
    model = states.load_model(args.out)
    model.eval()
    sr = model.samplerate
    n = int(args.seconds * sr)
    t = torch.arange(n) / sr
    wav = torch.stack([0.4 * torch.sin(2 * math.pi * 220 * t) + 0.2 * torch.sin(2 * math.pi * 1870 * t + 1),
                       0.3 * torch.sin(2 * math.pi * 331 * t + 0.5) + 0.1 * torch.cos(2 * math.pi * 5000 * t)])
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        out = apply.apply_model(model, ((wav - mean) / std)[None], shifts=0, split=True, overlap=0.25, device="cpu")
    out = (out * std + mean)[0]
    step = max(1, n // 24)
    json.dump({"seconds": args.seconds, "sources": kw["sources"], "step": step,
               "rms": [[float(c.pow(2).mean().sqrt()) for c in s] for s in out],
               "samples": [[[float(v) for v in c[::step]] for c in s] for s in out]}, open(args.json, "w"))
    print("wrote", args.out, args.json, "params", sum(p.numel() for p in model.parameters()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demucs", default=None, help="a checkout of the reference package")
    ap.add_argument("--threads", type=int, default=8)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("clip")
    p.add_argument("out")
    p.add_argument("--seconds", type=float, default=25.0)
    p = sub.add_parser("stages")
    p.add_argument("ckpt")
    p.add_argument("clip")
    p.add_argument("out")
    p = sub.add_parser("track")
    p.add_argument("ckpt")
    p.add_argument("clip")
    p.add_argument("out")
    p.add_argument("--shift-offsets", default=None)
    p.add_argument("--overlap", type=float, default=0.25)
    p.add_argument("--segment", type=float, default=None)
    p.add_argument("--no-split", action="store_true")
    p.add_argument("--save", default=None)
    p = sub.add_parser("tiny")
    p.add_argument("out")
    p.add_argument("json")
    p.add_argument("--kwargs", default="{}")
    p.add_argument("--seconds", type=float, default=0.8)
    args = ap.parse_args()
    if args.cmd == "clip":
        clip(args.seconds).T.astype("<f4").tofile(args.out)
    else:
        {"stages": stages, "track": track, "tiny": tiny}[args.cmd](args)


if __name__ == "__main__":
    main()
