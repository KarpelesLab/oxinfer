#!/usr/bin/env python3
"""Tiny random audio VAEs of MAGI-2 and their reference outputs, for the tests of
`src/magi2/audio_vae.rs` and `src/magi2/ear_vae.rs`.

usage: magi2_audio_tiny.py SA_AUDIO_VAE_PY EAR_VAE_DIR OUT_DIR

  SA_AUDIO_VAE_PY  MAGI-2-preview's inference/model/sa_audio_vae.py (Apache-2.0)
  EAR_VAE_DIR      earlab's εar-VAE code (github.com/Eps-Acoustic-Revolution-Lab/EAR_VAE or the
                   earlab/EAR_VAE model repo, Apache-2.0): the folder holding model/
  OUT_DIR          gets magi2_audio_sao_tiny.safetensors and magi2_audio_ear_tiny.safetensors
                   (tests/data/ in the repository)

Pure torch on the CPU in float32. εar-VAE's `autoencoders.py` imports `alias_free_torch` (unused
without anti-aliasing) and DAC's `WNConv1d` / `WNConvTranspose1d`, which are
`weight_norm(nn.Conv1d(...))` / `weight_norm(nn.ConvTranspose1d(...))`: both are stubbed here
with those definitions, so neither package is needed.

Each file holds the tiny model's state dict (the release's names), its configuration in the
header (`config`) and `test.*` tensors: seeded latents and the decoder's output on them, a seeded
waveform and the encoder's posterior mean and standard deviation on it; for Stable Audio Open the
preview's time stretch (`scipy.signal.resample` by 441 / 512) of the decoded audio and an ELU /
tanh variant (`elu.*`); for εar-VAE MAGI-2-style latent statistics and the decode of
`x * std + mean`.
"""
import importlib.util
import json
import os
import sys
import types

import numpy as np
import torch
from safetensors.torch import save_file
from scipy.signal import resample
from torch import nn
from torch.nn.utils import weight_norm

sa_path, ear_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
torch.manual_seed(0)
torch.set_grad_enabled(False)


def randomize(model):
    for name, p in model.state_dict().items():
        if name.endswith("weight_g"):
            p.copy_(torch.rand_like(p) * 0.5 + 0.25)
        elif name.endswith(("alpha", "beta")) and "norm" not in name:
            p.copy_(torch.randn_like(p) * 0.5)
        elif name.endswith("gamma"):
            p.copy_(1.0 + torch.randn_like(p) * 0.2)
        elif name.endswith("inv_freq"):
            pass
        else:
            p.copy_(torch.randn_like(p) * 0.3)


def tensors(model, prefix=""):
    return {prefix + k: v.contiguous().clone() for k, v in model.state_dict().items()}


# Stable Audio Open (MAGI-2-preview).
spec = importlib.util.spec_from_file_location("sa_audio_vae", sa_path)
sa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sa)


def sao_config(snake, tanh):
    enc = {"in_channels": 2, "channels": 4, "c_mults": [1, 2], "strides": [2, 4], "latent_dim": 6, "use_snake": snake}
    dec = {"out_channels": 2, "channels": 4, "c_mults": [1, 2], "strides": [2, 4], "latent_dim": 3, "use_snake": snake,
           "final_tanh": tanh}
    vae = {"encoder": {"type": "oobleck", "config": enc}, "decoder": {"type": "oobleck", "config": dec},
           "bottleneck": {"type": "vae"}, "latent_dim": 3, "downsampling_ratio": 8, "io_channels": 2}
    return {"sample_rate": 44100, "model": {"pretransform": {"type": "autoencoder", "config": vae}}}


def sao_model(cfg):
    vae = cfg["model"]["pretransform"]["config"]
    m = sa.create_model_from_config({"model_type": "autoencoder", "sample_rate": cfg["sample_rate"], "model": vae})
    randomize(m)
    return m.eval()


def posterior(model, wave, eps_out):
    h = model.encoder(wave)
    mean, scale = h.chunk(2, dim=1)
    return mean[0], eps_out(scale)[0]


cfg = sao_config(True, False)
m = sao_model(cfg)
t = {}
t.update(tensors(m, "pretransform.model."))
lat = torch.randn(1, 3, 64)
dec = m.decode(lat)
t["test.latents"] = lat[0].contiguous()
t["test.decoded"] = dec[0].contiguous()
# inference_engine.decode_audio: [n, 2] through scipy, back to channel-major.
audio_np = dec[0].T.numpy()
st = resample(audio_np, int(audio_np.shape[0] * (441 / 512)))
t["test.stretched"] = torch.from_numpy(np.ascontiguousarray(st.T)).float()
wave = torch.randn(1, 2, 160) * 0.5
mean, std = posterior(m, wave, lambda s: torch.nn.functional.softplus(s) + 1e-4)
t["test.wave"] = wave[0].contiguous()
t["test.enc_mean"] = mean.contiguous()
t["test.enc_std"] = std.contiguous()

elu_cfg = sao_config(False, True)
e = sao_model(elu_cfg)
t.update(tensors(e, "elu.pretransform.model."))
t["elu.test.decoded"] = e.decode(lat)[0].contiguous()
t["elu.test.enc_mean"] = posterior(e, wave, lambda s: s)[0].contiguous()
os.makedirs(out, exist_ok=True)
save_file(t, os.path.join(out, "magi2_audio_sao_tiny.safetensors"),
          metadata={"config": json.dumps(cfg), "elu_config": json.dumps(elu_cfg)})
print("sao: decoded", tuple(dec.shape), "stretched", tuple(t["test.stretched"].shape), "latents", tuple(mean.shape))

# εar-VAE (MAGI-2).
dac = types.ModuleType("dac")
dac_nn = types.ModuleType("dac.nn")
dac_layers = types.ModuleType("dac.nn.layers")
dac_layers.WNConv1d = lambda *a, **k: weight_norm(nn.Conv1d(*a, **k))
dac_layers.WNConvTranspose1d = lambda *a, **k: weight_norm(nn.ConvTranspose1d(*a, **k))
dac.nn, dac_nn.layers = dac_nn, dac_layers
aft = types.ModuleType("alias_free_torch")
aft.Activation1d = None
sys.modules.update({"dac": dac, "dac.nn": dac_nn, "dac.nn.layers": dac_layers, "alias_free_torch": aft})
sys.path.insert(0, ear_dir)
from model.ear_vae import EAR_VAE  # noqa: E402

ear_cfg = {
    "transformer": {"depth": 2, "config": {"rotary_pos_emb": True, "dim_heads": 32, "ff_kwargs": {"mult": 1}}},
    "encoder": {"config": {"in_channels": 2, "channels": 4, "c_mults": [1, 2], "strides": [2, 4], "latent_dim": 64,
                           "use_snake": True}},
    "decoder": {"config": {"out_channels": 2, "channels": 4, "c_mults": [1, 2], "strides": [2, 4], "latent_dim": 32,
                           "use_nearest_upsample": False, "use_snake": True, "final_tanh": False}},
    "latent_dim": 32, "downsampling_ratio": 8, "io_channels": 2,
}
m = EAR_VAE(model_config=ear_cfg)
randomize(m)
m.eval()
t = tensors(m)
lat = torch.randn(1, 32, 16)
dec = m.decode(lat)
t["test.latents"] = lat[0].contiguous()
t["test.decoded"] = dec[0].contiguous()
mean_s = torch.randn(32) * 0.5
std_s = torch.rand(32) + 0.5
t["test.stats.mean"], t["test.stats.std"] = mean_s, std_s
t["test.decoded_norm"] = m.decode(lat * std_s.view(1, -1, 1) + mean_s.view(1, -1, 1))[0].contiguous()
wave = torch.randn(1, 2, 96) * 0.5
z = m.encode(wave, use_sample=False)
mean, std = posterior(m, wave, torch.nn.functional.softplus)
assert torch.equal(z[0], mean)
t["test.wave"] = wave[0].contiguous()
t["test.enc_mean"] = mean.contiguous()
t["test.enc_std"] = std.contiguous()
# The transformer alone on the latents (its output before the decoder).
t["test.transformed"] = m.transformers(lat.permute(0, 2, 1))[0].contiguous()
save_file(t, os.path.join(out, "magi2_audio_ear_tiny.safetensors"), metadata={"config": json.dumps(ear_cfg)})
print("ear: decoded", tuple(dec.shape), "latents", tuple(mean.shape))
