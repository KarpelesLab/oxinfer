#!/usr/bin/env python3
"""Tiny random MAGI-2 video VAEs built with Sand AI's own modules (MAGI-2-preview, Apache-2.0:
inference/model/vae2_2.py and inference/model/turbo_vaed.py) and their outputs, for the tests of
src/magi2/wan_vae.rs and src/magi2/turbo_vaed.rs.

usage: magi2_vae_tiny.py REF_REPO OUT_DIR

REF_REPO is a checkout of github.com/SandAI-org/MAGI-2-preview (or the hub repo's code), OUT_DIR
receives (tests/data/magi2_vae in the repository):

- wan22_tiny.pth: a Wan2.2 VAE (`WanVAE_`, the layout of `vae/Wan2.2_VAE.pth`) of base width 2,
  decoder width 2, 4 latent channels, float32 (a `torch.save` state dict, as the release ships);
- turbo_tiny.json + turbo_tiny.safetensors: a TurboVAED decoder in the diffusers layout of
  sand-ai/MAGI-2-TurboVAED (`decoder.*`), first chunk 3 and step 2 so that the sliding window
  decode has several windows; turbo_tiny.ckpt: the same weights in the preview's training
  checkpoint layout (`ema_state_dict` -> `module.decoder.*`, plus optimizer state);
- ref.bin (little-endian float32) and ref.json (name -> [offset in floats, shape]).

Everything runs in float32 on the CPU. The weights are rounded to bfloat16 first (stored as
float32): the pipeline runs TurboVAED in bfloat16, and the Wan2.2 VAE's float32 products are bf16
pairs on the Rust side (about 16 significant bits), so that bf16 weights make both sides exact and
the tests tight. Inputs are made of integers in float32 arithmetic, so that the Rust tests rebuild them
bit for bit: `wave(n, salt)[i] = ((i * 7919 + salt) % 2001) / 1000 - 1`.

torch.compile, diffusers' ModelMixin / ConfigMixin and magi_compiler are replaced by stand-ins
(plain nn.Module and identity decorators); turbo_vaed.py's `device="cuda"` mean / std are made
on the CPU. vae2_2.py in MAGI-2-preview has no decode: the decode below is upstream Wan2.2's
`WanVAE_.decode` (Wan-Video/Wan2.2, Apache-2.0), clamped to [-1, 1] like `Wan2_2_VAE.decode`.
"""
import importlib.util, json, os, sys, types

import numpy as np
import torch

ref, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)

torch.compile = lambda f=None, **k: f if f is not None else (lambda g: g)
cu = types.ModuleType("diffusers.configuration_utils")
cu.ConfigMixin = object
cu.register_to_config = lambda f: f
mu = types.ModuleType("diffusers.models.modeling_utils")
mu.ModelMixin = torch.nn.Module
mc = types.ModuleType("magi_compiler.api")
mc.magi_compile = lambda *a, **k: (lambda f: f)
for name, m in [
    ("diffusers", types.ModuleType("diffusers")),
    ("diffusers.configuration_utils", cu),
    ("diffusers.models", types.ModuleType("diffusers.models")),
    ("diffusers.models.modeling_utils", mu),
    ("magi_compiler", types.ModuleType("magi_compiler")),
    ("magi_compiler.api", mc),
]:
    sys.modules[name] = m


def load(name, path, patch=None):
    src = open(path).read()
    if patch:
        src = patch(src)
    m = types.ModuleType(name)
    m.__file__ = path
    exec(compile(src, path, "exec"), m.__dict__)
    sys.modules[name] = m
    return m


model_dir = os.path.join(ref, "inference", "model")
wan = load("vae2_2", os.path.join(model_dir, "vae2_2.py"))
turbo = load("turbo_vaed", os.path.join(model_dir, "turbo_vaed.py"), lambda s: s.replace('device="cuda"', 'device="cpu"'))


def wan_decode(self, z, scale):
    # Upstream Wan2.2 (wan/modules/vae2_2.py, WanVAE_.decode).
    self.clear_cache()
    z = z / scale[1].view(1, self.z_dim, 1, 1, 1) + scale[0].view(1, self.z_dim, 1, 1, 1)
    iter_ = z.shape[2]
    x = self.conv2(z)
    for i in range(iter_):
        self._conv_idx = [0]
        o = self.decoder(x[:, :, i : i + 1], feat_cache=self._feat_map, feat_idx=self._conv_idx, first_chunk=i == 0)
        out = o if i == 0 else torch.cat([out, o], 2)
    out = wan.unpatchify(out, patch_size=2)
    self.clear_cache()
    return out


def wave(n, salt):
    i = np.arange(n, dtype=np.int64)
    return ((i * 7919 + salt) % 2001).astype(np.float32) / np.float32(1000) - np.float32(1)


refs, chunks, at = {}, [], 0


def save(name, t):
    global at
    a = t.detach().float().cpu().numpy().astype(np.float32)
    refs[name] = [at, list(a.shape)]
    chunks.append(a.reshape(-1))
    at += a.size


torch.manual_seed(0)


def randomize(m, scale, bf16):
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith("gamma"):
                p.copy_(1.0 + torch.randn_like(p) * 0.2)
            elif n.endswith("bias"):
                p.copy_(torch.randn_like(p) * 0.1)
            else:
                fan_in = p[0].numel()
                p.copy_(torch.randn_like(p) * scale / fan_in**0.5)
            if bf16:
                p.copy_(p.to(torch.bfloat16).float())


# ---- Wan2.2 VAE ------------------------------------------------------------------------------
Z = 4
vae = wan.WanVAE_(dim=2, dec_dim=2, z_dim=Z, dim_mult=[1, 2, 4, 4], num_res_blocks=2, temporal_downsample=[False, True, True]).float().eval()
randomize(vae, 1.0, True)
torch.save(vae.state_dict(), os.path.join(out, "wan22_tiny.pth"))
# The release's first Z latent means / stds (Wan2_2_VAE.mean / .std).
mean = torch.tensor([-0.2289, -0.0052, -0.1323, -0.2339])
std = torch.tensor([0.4765, 1.0364, 0.4514, 1.1677])
scale = [mean, 1.0 / std]
with torch.no_grad():
    for name, (t, h, w) in {"wan_enc_video": (9, 32, 48), "wan_enc_image": (1, 32, 48)}.items():
        x = torch.from_numpy(wave(3 * t * h * w, 11).reshape(1, 3, t, h, w))
        save(name, vae.encode(x, scale)[0])
    z = torch.from_numpy(wave(Z * 3 * 1 * 2, 5).reshape(1, Z, 3, 1, 2)) * 2
    save("wan_dec", wan_decode(vae, z, scale).clamp(-1, 1)[0])

# ---- TurboVAED -------------------------------------------------------------------------------
cfg = {
    "_class_name": "AutoencoderKLTurboVAED",
    "decoder_block_out_channels": [4, 4, 8, 8],
    "decoder_causal": False,
    "in_channels": 3,
    "latent_channels": Z,
    "decoder_layers_per_block": [1, 1, 2, 1, 2],
    "out_channels": 3,
    "patch_size": 2,
    "patch_size_t": 1,
    "resnet_norm_eps": 1e-06,
    "scaling_factor": 1.0,
    "decoder_spatio_temporal_scaling": [False, True, True, True],
    "decoder_spatio_only": [False, True, False, False],
    "decoder_is_dw_conv": [False, False, False, False, False],
    "decoder_dw_kernel_size": 5,
    "spatial_compression_ratio": 16,
    "temporal_compression_ratio": 4,
    "first_chunk_size": 3,
    "step_size": 2,
    "use_unpatchify": True,
}
with open(os.path.join(out, "turbo_tiny.json"), "w") as f:
    json.dump(cfg, f, indent=2)
tv = turbo.TurboVAED(**{k: v for k, v in cfg.items() if not k.startswith("_")}).float().eval()
randomize(tv, 1.0, True)
tv.mean, tv.std = mean, std
tv.scale = [mean, 1.0 / std]
sd = {k: v.contiguous() for k, v in tv.state_dict().items()}
from safetensors.torch import save_file  # noqa: E402

save_file(sd, os.path.join(out, "turbo_tiny.safetensors"), metadata={"format": "pt"})
torch.save(
    {
        "epoch": 1,
        "current_step": 10,
        "optimizer_state": {"state": {0: {"step": torch.tensor(10.0)}}, "param_groups": [{"lr": 1e-4, "params": [0]}]},
        "ema_state_dict": {"module." + k: v for k, v in sd.items()},
    },
    os.path.join(out, "turbo_tiny.ckpt"),
)
with torch.no_grad():
    # 5 latent frames: windows 0..4 and 2..5; 2 frames: one window, padded by a frame.
    for name, t in {"turbo_dec5": 5, "turbo_dec2": 2}.items():
        z = torch.from_numpy(wave(Z * t * 1 * 2, 3 + t).reshape(1, Z, t, 1, 2)) * 2
        save(name, tv.decode(z)[0])

np.concatenate(chunks).astype("<f4").tofile(os.path.join(out, "ref.bin"))
with open(os.path.join(out, "ref.json"), "w") as f:
    json.dump(refs, f, indent=1)
for n in sorted(os.listdir(out)):
    print(n, os.path.getsize(os.path.join(out, n)))
