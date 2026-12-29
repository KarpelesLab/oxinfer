#!/usr/bin/env python3
"""The reference's outputs on real GigaAM checkpoints, for `gigaam::tests::real_checkpoints`.

    python -I tools/gigaam_ref.py REF_REPO OUT.json AUDIO.wav [LONG.wav] -- NAME=DIR ...

REF_REPO is a checkout of salute-developers/GigaAM. Each NAME=DIR is a model folder as oxinfer
loads it: a Hugging Face snapshot (config.json + pytorch_model.bin / model.safetensors, a
tokenizer.model beside it), a CDN checkpoint's folder (`<name>.ckpt`, its tokenizer), or a
VAD folder (`vad_config.json` + `vad.safetensors`). Everything runs on the CPU in float32.
"""
import json
import os
import sys

import torch

ref, out_path, *rest = sys.argv[1:]
sys.path.insert(0, ref)
sep = rest.index("--")
audios, models = rest[:sep], rest[sep + 1:]

import gigaam  # noqa: E402
import gigaam.vad_utils as vu  # noqa: E402
from gigaam.model import GigaAM, GigaAMASR, GigaAMEmo  # noqa: E402
from gigaam.preprocess import load_audio  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

torch.set_grad_enabled(False)


def wav_audio(path, sample_rate=16000):
    """16-bit mono 16 kHz WAV as ffmpeg's f32le conversion gives it (int16 / 32768), for
    machines without ffmpeg."""
    import wave
    import numpy as np
    with wave.open(path) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, sample_rate), path
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return torch.from_numpy(x.astype(np.float32) / 32768.0)


import gigaam.model  # noqa: E402
import gigaam.preprocess  # noqa: E402

for mod in (gigaam, gigaam.preprocess, gigaam.model, vu):
    mod.load_audio = wav_audio
load_audio = wav_audio
TARGETS = {
    "FeatureExtractor": "gigaam.preprocess.FeatureExtractor",
    "ConformerEncoder": "gigaam.encoder.ConformerEncoder",
    "ZapformerEncoder": "gigaam.encoder.ZapformerEncoder",
    "CTCHead": "gigaam.decoder.CTCHead",
    "RNNTHead": "gigaam.decoder.RNNTHead",
    "CTCGreedyDecoding": "gigaam.decoding.CTCGreedyDecoding",
    "RNNTGreedyDecoding": "gigaam.decoding.RNNTGreedyDecoding",
}


def retarget(v, d):
    if isinstance(v, dict):
        v = {k: retarget(x, d) for k, x in v.items()}
        t = v.get("_target_")
        if isinstance(t, str):
            v["_target_"] = TARGETS.get(t.rsplit(".", 1)[-1], t)
        if isinstance(v.get("model_path"), str):
            v["model_path"] = os.path.join(d, os.path.basename(v["model_path"]))
        return v
    if isinstance(v, list):
        return [retarget(x, d) for x in v]
    return v


def load(d):
    """The reference model of a folder (and whether it is the VAD)."""
    if os.path.exists(f"{d}/vad_config.json"):
        from safetensors.torch import load_file
        cfg = json.load(open(f"{d}/vad_config.json"))
        m = vu.GigaAMVAD(cfg)
        m.load_state_dict(load_file(f"{d}/vad.safetensors"))
        return m.eval(), True
    raw = json.load(open(f"{d}/config.json"))
    if "checkpoint" in raw:
        name = raw["model_name"]
        m = gigaam.load_model(name, fp16_encoder=False, device="cpu", download_root=d)
        return m.eval(), False
    cfg = raw["cfg"]
    cfg = cfg["model"]["cfg"] if "model" in cfg else cfg
    cfg = OmegaConf.create(retarget(cfg, d))
    name = cfg.get("model_name", "")
    if cfg.get("heads"):
        from gigaam.model import GigaAMDualASR
        m = GigaAMDualASR(cfg)
    elif "head" in cfg and "decoding" in cfg:
        m = GigaAMASR(cfg)
    elif "emo" in name:
        m = GigaAMEmo(cfg)
    else:
        m = GigaAM(cfg)
    if os.path.exists(f"{d}/model.safetensors"):
        from safetensors.torch import load_file
        sd = load_file(f"{d}/model.safetensors")
    else:
        sd = torch.load(f"{d}/pytorch_model.bin", map_location="cpu", weights_only=True)
    sd = {k[len("model."):] if k.startswith("model.") else k: v for k, v in sd.items()}
    m.load_state_dict(sd)
    return m.eval(), False


def flat(t, n):
    return [round(float(x), 7) for x in t.reshape(-1)[:n].tolist()]


out = {}
for spec in models:
    name, d = spec.split("=", 1)
    m, is_vad = load(d)
    entry = {"dir": d, "cases": []}
    if is_vad:
        entry["vad"] = True
        vu.get_vad_model = lambda device, model_path=None, m=m: m
    for a in audios:
        wav = load_audio(a)
        case = {"audio": a}
        if is_vad:
            probs = m.speech_probs(wav)
            case["probs"] = flat(probs, probs.numel())
            _, bounds = vu.segment_audio_file(a, 16000)
            case["boundaries"] = [list(b) for b in bounds]
            entry["cases"].append(case)
            continue
        x = wav[None]
        length = torch.tensor([x.shape[-1]])
        enc, elen = m.forward(x, length)
        case["encoded_head"] = flat(enc[0].T, 2 * enc.shape[1])
        if isinstance(m, GigaAMEmo):
            case["probs"] = list(m.get_probs(a).values())
        elif hasattr(m, "heads"):
            if wav.numel() <= 30 * 16000:
                for h, r in m.transcribe(a).items():
                    case[f"text_{h}"] = r.text
            else:
                for h, r in m.transcribe_longform(a).items():
                    case[f"segments_{h}"] = [[s.start, s.end, s.text] for s in r.segments]
        elif isinstance(m, GigaAMASR):
            if wav.numel() <= 30 * 16000:
                r = m.transcribe(a, word_timestamps=True)
                case["text"] = r.text
                case["words"] = [[w.text, w.start, w.end] for w in r.words or []]
                if hasattr(m.head, "decoder_layers"):
                    case["log_probs_head"] = flat(m.head(enc), 3 * m.head(enc).shape[-1])
            else:
                r = m.transcribe_longform(a, word_timestamps=True)
                case["segments"] = [[s.start, s.end, s.text] for s in r.segments]
        entry["cases"].append(case)
        print(name, a, {k: v for k, v in case.items() if k.startswith(("text", "segments"))}, flush=True)
    out[name] = entry
    del m
json.dump(out, open(out_path, "w"), ensure_ascii=False, indent=1)
