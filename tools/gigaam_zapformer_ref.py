#!/usr/bin/env python3
# The reference's outputs for a real Zapformer checkpoint (GigaAM-v4 rnnt / ctc / ssl,
# GigaAM-Multilingual-v2 rnnt / ssl) on a WAV file, with Sber's own code
# (github.com/salute-developers/GigaAM at 323ca69) on the CPU in float32: the checkpoint is a
# Hugging Face revision folder (config.json's `cfg`, model.safetensors with `model.` names, the
# tokenizers), loaded into `GigaAMDualASR` (or `GigaAM` for ssl) with `load_state_dict`.
#
# usage: GIGAAM_REF=~/oxinfer-work/ref/GigaAM gigaam_zapformer_ref.py REPO_DIR AUDIO.wav OUT_PREFIX
#        [--language TAG] [--piece MS]
# Writes OUT_PREFIX.safetensors (features [frames, mels], `full` [t, d], `chunked<ms>` for each
# trained future context) and OUT_PREFIX.json: per head the full-context and chunked
# transcripts, and the streamed partial texts (`GigaAMStreaming.transcribe_partial` on pieces of
# `--piece` ms, default 100, then `flush`) at each future context.
import json, os, sys, time

import numpy as np
import soundfile as sf
import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file, save_file

sys.path.insert(0, os.path.expanduser(os.environ.get("GIGAAM_REF", "~/oxinfer-work/ref/GigaAM")))
from gigaam.model import GigaAM, GigaAMDualASR  # noqa: E402
from gigaam.streaming import GigaAMStreaming  # noqa: E402

repo, audio, prefix = sys.argv[1:4]
arg = lambda f, d: type(d)(sys.argv[sys.argv.index(f) + 1]) if f in sys.argv else d
language = arg("--language", "")
language = language or None
piece_ms = arg("--piece", 100)
torch.set_num_threads(int(os.environ.get("REF_THREADS", "8")))

cfg = OmegaConf.create(json.load(open(f"{repo}/config.json"))["cfg"])
for name in cfg.get("decodings", {}) or {}:
    path = cfg.decodings[name].get("model_path")
    if path:
        cfg.decodings[name].model_path = os.path.join(repo, os.path.basename(path))
dual = bool(cfg.get("heads"))
model = GigaAMDualASR(cfg) if dual else GigaAM(cfg)
state = {k[len("model."):]: v.float() for k, v in load_file(f"{repo}/model.safetensors").items()}
missing, unexpected = model.load_state_dict(state, strict=False)
missing = [m for m in missing if "rope_bank" not in m]
assert not missing and not unexpected, (missing, unexpected)
model = model.eval()
if dual:
    model.default_language = language

wav, sr = sf.read(audio, dtype="float32")
assert sr == 16000 and wav.ndim == 1, (sr, wav.shape)
wav = torch.from_numpy(wav)[None]
length = torch.tensor([wav.shape[-1]])
out, meta = {}, {"audio_seconds": wav.shape[-1] / 16000, "language": language}
with torch.inference_mode():
    feats, flen = model.preprocessor(wav, length)
    out["features"] = feats[0].T.contiguous()
    t0 = time.perf_counter()
    enc, elen = model.forward(wav, length, language) if dual else model.forward(wav, length)
    meta["full_seconds"] = time.perf_counter() - t0
    out["full"] = enc[0].T.contiguous()
    if dual:
        meta["full"] = {k: v[0] for k, v in model.decode(enc, elen).items()}
    contexts = [int(c.future_context_ms) for c in cfg.get("streaming", {}).get("contexts", [])]
    for ms in contexts:
        enc, elen = (model.forward(wav, length, language, future_context_ms=ms) if dual
                     else model.forward(wav, length, future_context_ms=ms))
        out[f"chunked{ms}"] = enc[0].T.contiguous()
        if dual:
            meta[f"chunked{ms}"] = {k: v[0] for k, v in model.decode(enc, elen).items()}
        # The encoder's own stream on the same features, 10 frames (100 ms) per call.
        emb = model.encode_language(language, 1) if dual else None
        kw = {"lang_embedding": emb} if emb is not None else {}
        context = {int(c.future_context_ms): c for c in cfg.streaming.contexts}[ms]
        st = model.encoder.create_stream_state(int(ms / model.encoder.frame_shift_ms), int(context.left_context))
        parts, n = [], feats.shape[-1]
        for s in list(range(0, n, 10)) + [n]:
            y, _, st = model.encoder(feats[:, :, s : s + 10], torch.tensor([min(10, max(n - s, 0))]), state=st, final=s >= n, **kw)
            if model.language_fusion is not None:
                y = model.language_fusion(y, emb)
            parts.append(y[0].T)
        out[f"encstream{ms}"] = torch.cat(parts).contiguous()
if dual:
    step = 16 * piece_ms
    for ms in contexts:
        stream = GigaAMStreaming(model, ms, language)
        parts = []
        t0 = time.perf_counter()
        for s in range(0, wav.shape[-1], step):
            r = stream.transcribe_partial(wav[0, s : s + step])
            parts.append({k: v.text for k, v in r.items()})
        r = stream.flush()
        parts.append({k: v.text for k, v in r.items()})
        meta[f"stream{ms}_seconds"] = time.perf_counter() - t0
        meta[f"stream{ms}"] = parts
save_file(out, f"{prefix}.safetensors")
json.dump(meta, open(f"{prefix}.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in meta.items() if not k.startswith("stream") or k.endswith("seconds")}, ensure_ascii=False))
