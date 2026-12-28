#!/usr/bin/env python3
"""Reference outputs of MAGI-2's real audio VAEs on a real clip, for examples/magi2_audio_check.rs.

usage: magi2_audio_ref.py sao SA_AUDIO_VAE_PY SAO_DIR AUDIO OUT_DIR [START_S SECONDS]
       magi2_audio_ref.py ear EAR_VAE_CODE_DIR EAR_PYT AUDIO OUT_DIR [START_S SECONDS]

  sao: SA_AUDIO_VAE_PY is MAGI-2-preview's inference/model/sa_audio_vae.py, SAO_DIR the
       `stable-audio-open-1.0/` folder (model_config.json + model.safetensors; the whole checkpoint
       or only its pretransform.model.* tensors), loaded as `SAAudioFeatureExtractor` does.
  ear: EAR_VAE_CODE_DIR is earlab's code (the folder holding model/ and config/), EAR_PYT the
       checkpoint (ear_vae_44k.pyt); DAC's WNConv1d is stubbed as in magi2_audio_tiny.py.

AUDIO is any file soundfile reads, at the VAE's 44.1 kHz, stereo (mono is duplicated). SECONDS
(10 by default) from START_S (0) are cut to whole latents. Writes to OUT_DIR, little-endian
float32: wave.f32 ([2, n]), enc_mean.f32 (the posterior mean, [64, t]), decoded.f32 (the decoder
on that mean, [2, n]) and for sao preview.f32 (`decode_audio`'s 441 / 512 FFT stretch of it),
plus meta.json; prints the round trip's SNR and the reference's CPU decode time.
"""
import importlib.util
import json
import os
import sys
import time
import types

import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.nn.utils import weight_norm

kind, code, model_path, audio_path, out = sys.argv[1:6]
start = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
seconds = float(sys.argv[7]) if len(sys.argv) > 7 else 10.0
torch.set_grad_enabled(False)

if kind == "sao":
    spec = importlib.util.spec_from_file_location("sa_audio_vae", code)
    sa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sa)
    from safetensors.torch import load_file

    full = json.load(open(os.path.join(model_path, "model_config.json")))
    vae_cfg = full["model"]["pretransform"]["config"]
    model = sa.create_model_from_config({"model_type": "autoencoder", "sample_rate": full["sample_rate"], "model": vae_cfg})
    sd = load_file(os.path.join(model_path, "model.safetensors"))
    model.load_state_dict({k[len("pretransform.model."):]: v for k, v in sd.items() if k.startswith("pretransform.model.")})
    hop, rate = vae_cfg["downsampling_ratio"], full["sample_rate"]
    encode = lambda w: model.encoder(w).chunk(2, dim=1)[0]  # noqa: E731 (the bottleneck's mean)
    decode = model.decode
else:
    dac = types.ModuleType("dac")
    dac_nn = types.ModuleType("dac.nn")
    dac_layers = types.ModuleType("dac.nn.layers")
    dac_layers.WNConv1d = lambda *a, **k: weight_norm(nn.Conv1d(*a, **k))
    dac_layers.WNConvTranspose1d = lambda *a, **k: weight_norm(nn.ConvTranspose1d(*a, **k))
    dac.nn, dac_nn.layers = dac_nn, dac_layers
    aft = types.ModuleType("alias_free_torch")
    aft.Activation1d = None
    sys.modules.update({"dac": dac, "dac.nn": dac_nn, "dac.nn.layers": dac_layers, "alias_free_torch": aft})
    sys.path.insert(0, code)
    from model.ear_vae import EAR_VAE

    cfg = json.load(open(os.path.join(code, "config", "model_config.json")))
    model = EAR_VAE(model_config=cfg)
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    hop, rate = cfg["downsampling_ratio"], 44100
    encode = lambda w: model.encode(w, use_sample=False)  # noqa: E731
    decode = model.decode
model.eval()

data, sr = sf.read(audio_path, dtype="float32", always_2d=True)
assert sr == rate, f"{audio_path}: {sr} Hz, the VAE runs at {rate}"
if data.shape[1] == 1:
    data = np.repeat(data, 2, axis=1)
a = int(start * sr)
n = int(seconds * sr) // hop * hop
wave = torch.from_numpy(np.ascontiguousarray(data[a:a + n, :2].T)).unsqueeze(0)
mean = encode(wave)
t0 = time.perf_counter()
dec = decode(mean)
dt = time.perf_counter() - t0
snr = 10 * np.log10((wave ** 2).sum().item() / ((dec - wave) ** 2).sum().item())
os.makedirs(out, exist_ok=True)
wave[0].numpy().astype("<f4").tofile(os.path.join(out, "wave.f32"))
mean[0].numpy().astype("<f4").tofile(os.path.join(out, "enc_mean.f32"))
dec[0].numpy().astype("<f4").tofile(os.path.join(out, "decoded.f32"))
meta = {"kind": kind, "samples": n, "latents": mean.shape[2], "channels": mean.shape[1], "hop": hop,
        "torch_decode_s": dt, "torch_threads": torch.get_num_threads(), "roundtrip_snr_db": snr}
if kind == "sao":
    from scipy.signal import resample

    audio_np = dec[0].T.numpy()
    st = resample(audio_np, int(audio_np.shape[0] * (441 / 512)))
    np.ascontiguousarray(st.T).astype("<f4").tofile(os.path.join(out, "preview.f32"))
    meta["preview_samples"] = st.shape[0]
json.dump(meta, open(os.path.join(out, "meta.json"), "w"))
print(json.dumps(meta))
