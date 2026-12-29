#!/usr/bin/env python3
"""Tiny random GigaAM checkpoints and the reference's outputs on them, for oxinfer's parity
tests (src/gigaam/tests.rs).

Runs the reference package (salute-developers/GigaAM, `gigaam/`) on CPU in float32:

    python -I tools/gigaam_tiny.py ~/oxinfer-work/ref/GigaAM tests/data

writes `gigaam_tiny_<name>.ckpt` (torch.save({"cfg": dict, "state_dict": ...}), the CDN
checkpoints' layout), `gigaam_tiny.wav` (0.7 s of 16-bit audio) and `gigaam_tiny.json` (per
model: the features, the encoder output, the head's logits and the decoded tokens / frames /
text, or the emotion probabilities, or the VAD's speech probabilities).
"""
import json
import math
import sys
import wave

import numpy as np
import torch

sys.path.insert(0, sys.argv[1])
from gigaam.decoder import CTCHead, RNNTHead  # noqa: E402
from gigaam.decoding import CTCGreedyDecoding, RNNTGreedyDecoding  # noqa: E402
from gigaam.encoder import ConformerEncoder  # noqa: E402
from gigaam.preprocess import FeatureExtractor  # noqa: E402

OUT = sys.argv[2]
torch.manual_seed(0)
VOCAB = [" ", "а", "б", "в", "г", "д", "е"]

PRE_V3 = {"sample_rate": 16000, "features": 64, "win_length": 320, "hop_length": 160, "n_fft": 320,
          "mel_scale": "htk", "mel_norm": None, "center": False}
PRE_V1 = {"sample_rate": 16000, "features": 64}  # 400-sample window, centered

def enc(**kw):
    base = {"_target_": "gigaam.encoder.ConformerEncoder", "feat_in": 64, "n_layers": 2, "d_model": 16,
            "subsampling_factor": 4, "ff_expansion_factor": 2, "n_heads": 2, "pos_emb_max_len": 5000}
    base.update(kw)
    return base

MODELS = {
    # v3 layout: rotary before the projections, conv1d subsampling, layer norm, CTC.
    "rotary_ctc": {
        "preprocessor": PRE_V3,
        "encoder": enc(self_attention_model="rotary", subsampling="conv1d", subs_kernel_size=5,
                       conv_kernel_size=5, conv_norm_type="layer_norm"),
        "head": {"_target_": "gigaam.decoder.CTCHead", "feat_in": 16, "num_classes": len(VOCAB) + 1},
        "decoding": {"_target_": "gigaam.decoding.CTCGreedyDecoding", "vocabulary": VOCAB},
        "model_name": "tiny_ctc",
    },
    # v1 layout: relative positions, conv2d subsampling, batch norm, RNN-T.
    "relpos_rnnt": {
        "preprocessor": PRE_V1,
        "encoder": enc(self_attention_model="rel_pos", subsampling="conv2d", subs_kernel_size=3,
                       conv_kernel_size=7, conv_norm_type="batch_norm"),
        "head": {"_target_": "gigaam.decoder.RNNTHead",
                 "decoder": {"pred_hidden": 12, "pred_rnn_layers": 1, "num_classes": len(VOCAB) + 1},
                 "joint": {"enc_hidden": 16, "pred_hidden": 12, "joint_hidden": 10,
                           "num_classes": len(VOCAB) + 1}},
        "decoding": {"_target_": "gigaam.decoding.RNNTGreedyDecoding", "vocabulary": VOCAB,
                     "max_symbols_per_step": 3},
        "model_name": "tiny_rnnt",
    },
    # Rotary after the projections with its own base, an SSL encoder.
    "rotary_after_ssl": {
        "preprocessor": PRE_V3,
        "encoder": enc(self_attention_model="rotary", subsampling="conv1d", subs_kernel_size=3,
                       conv_kernel_size=3, conv_norm_type="batch_norm",
                       apply_rope_before_projections=False, rope_base=10000),
        "model_name": "tiny_ssl",
    },
    # The VAD's layout (one class).
    "vad": {
        "preprocessor": PRE_V3,
        "encoder": enc(self_attention_model="rotary", subsampling="conv1d", subs_kernel_size=3,
                       conv_kernel_size=5, conv_norm_type="layer_norm", pos_emb_max_len=10000),
        "head": {"_target_": "gigaam.decoder.CTCHead", "feat_in": 16, "num_classes": 1},
        "vad": {"window_sec": 0.4},
        "model_name": "vad",
    },
}


def kwargs(section):
    return {k: v for k, v in section.items() if k != "_target_"}


def randomize(module):
    """Every parameter and buffer from N(0, s): wide enough for decisive argmaxes."""
    with torch.no_grad():
        for name, p in module.named_parameters():
            p.copy_(torch.randn_like(p) * (0.5 if p.dim() > 1 else 0.2))
        for name, b in module.named_buffers():
            if name.endswith("running_mean"):
                b.copy_(torch.randn_like(b) * 0.3)
            elif name.endswith("running_var"):
                b.copy_(torch.rand_like(b) + 0.5)


def audio():
    n = int(0.7 * 16000)
    t = np.arange(n) / 16000.0
    rng = np.random.default_rng(1)
    x = 0.4 * np.sin(2 * np.pi * (220 + 300 * t) * t) + 0.2 * np.sin(2 * np.pi * 1250 * t) + 0.05 * rng.standard_normal(n)
    q = np.clip(np.round(x * 32767), -32768, 32767).astype(np.int16)
    with wave.open(f"{OUT}/gigaam_tiny.wav", "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(q.tobytes())
    return torch.from_numpy(q.astype(np.float32) / 32768.0)


def r(t):
    return [round(float(v), 7) for v in t.reshape(-1).tolist()]


wav = audio()
ref = {}
for name, cfg in MODELS.items():
    pre = FeatureExtractor(**kwargs(cfg["preprocessor"]))
    encoder = ConformerEncoder(**kwargs(cfg["encoder"]))
    modules = {"preprocessor": pre, "encoder": encoder}
    head = None
    if "head" in cfg:
        target = cfg["head"]["_target_"]
        head = CTCHead(**kwargs(cfg["head"])) if target.endswith("CTCHead") else RNNTHead(**kwargs(cfg["head"]))
        modules["head"] = head
    for m in modules.values():
        randomize(m) if m is not pre else None
    state = {}
    for prefix, m in modules.items():
        for k, v in m.state_dict().items():
            state[f"{prefix}.{k}"] = v.clone()
    torch.save({"cfg": cfg, "state_dict": state}, f"{OUT}/gigaam_tiny_{name}.ckpt")
    with torch.inference_mode():
        for m in modules.values():
            m.eval()
        x = wav[None]
        length = torch.tensor([x.shape[-1]])
        if name == "vad":
            # Independent windows of window_sec (10 frames of 40 ms here), as speech_probabilities.
            feats, _ = pre(x, length)
            window = round(cfg["vad"]["window_sec"] * 16000 / 640) * 4
            probs = []
            for s in range(0, feats.shape[-1], window):
                f = feats[:, :, s:s + window]
                e, _ = encoder(f, torch.tensor([f.shape[-1]]))
                probs.append(torch.sigmoid(head.decoder_layers(e)[:, 0]).reshape(-1))
            ref[name] = {"probs": r(torch.cat(probs))}
            continue
        feats, flen = pre(x, length)
        encoded, elen = encoder(feats, flen)
        out = {"features": r(feats[0].T), "frames": int(feats.shape[-1]), "encoded": r(encoded[0].T),
               "encoded_frames": int(encoded.shape[-1])}
        if head is not None and isinstance(head, CTCHead):
            dec = CTCGreedyDecoding(VOCAB)
            out["logits"] = r(head.decoder_layers(encoded).transpose(1, 2)[0])
            text, tokens, frames = dec.decode(head, encoded, elen)[0]
            out.update(text=text, tokens=tokens, token_frames=frames)
        elif head is not None:
            dec = RNNTGreedyDecoding(VOCAB, max_symbols_per_step=cfg["decoding"]["max_symbols_per_step"])
            text, tokens, frames = dec.decode(head, encoded, elen)[0]
            out.update(text=text, tokens=tokens, token_frames=frames)
            g, _ = head.decoder.predict(None, None)
            out["first_joint"] = r(head.joint.joint(encoded.transpose(1, 2)[:, :1], g)[0, 0, 0])
        ref[name] = out
json.dump(ref, open(f"{OUT}/gigaam_tiny.json", "w"))
print({k: (v.get("text"), v.get("encoded_frames")) for k, v in ref.items()})
