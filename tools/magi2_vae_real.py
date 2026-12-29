#!/usr/bin/env python3
"""Reference outputs of MAGI-2's video VAEs on the released weights, for
examples/magi2_vae_check.rs (docs/magi2.md, "Video VAE").

usage: magi2_vae_real.py REF_REPO WAN_PTH TURBO_JSON TURBO_WEIGHTS OUT_DIR [FRAMES [H W]]

REF_REPO is a checkout of MAGI-2-preview's code, WAN_PTH its `vae/Wan2.2_VAE.pth`, TURBO_JSON and
TURBO_WEIGHTS the preview's `turbo_vae/TurboV3-Wan22-TinyShallow_7_7.json` and
`checkpoint.ckpt` (or sand-ai/MAGI-2-TurboVAED's config.json and model.safetensors). A synthetic
clip of FRAMES (33) frames of H x W (256 x 256) is encoded with the Wan2.2 VAE (float32, as the
pipeline runs it), and its latents decoded by the Wan2.2 decoder (float32, upstream Wan2.2's
decode) and by TurboVAED: in float32 on the bfloat16-rounded weights (what the Rust port computes)
and in bfloat16 throughout (what the pipeline runs). OUT_DIR gets clip.bin, wan_latents.bin,
wan_decode.bin, turbo_f32.bin, turbo_bf16.bin (little-endian float32, the reference's layouts:
clips [3, T, H, W], latents [48, T, H / 16, W / 16]) and case.json (shapes and timings).

Same stand-ins as tools/magi2_vae_tiny.py (torch.compile, diffusers, magi_compiler, CPU mean / std).
"""
import json, os, sys, time, types

import numpy as np
import torch

ref, wan_pth, turbo_json, turbo_w, out = sys.argv[1:6]
frames = int(sys.argv[6]) if len(sys.argv) > 6 else 33
h, w = (int(sys.argv[7]), int(sys.argv[8])) if len(sys.argv) > 8 else (256, 256)
os.makedirs(out, exist_ok=True)
torch.set_num_threads(int(os.environ.get("THREADS", "16")))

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
    x = self.conv2(z)
    for i in range(z.shape[2]):
        self._conv_idx = [0]
        o = self.decoder(x[:, :, i : i + 1], feat_cache=self._feat_map, feat_idx=self._conv_idx, first_chunk=i == 0)
        out = o if i == 0 else torch.cat([out, o], 2)
    out = wan.unpatchify(out, patch_size=2)
    self.clear_cache()
    return out


case = {}


def save(name, t):
    a = t.detach().float().cpu().numpy().astype("<f4")
    a.tofile(os.path.join(out, name + ".bin"))
    case[name] = list(a.shape)


# A synthetic clip: soft colour gradients that drift, a moving disc and some fine stripes.
t_ = np.arange(frames, dtype=np.float32)[:, None, None]
y = np.linspace(-1, 1, h, dtype=np.float32)[None, :, None]
x = np.linspace(-1, 1, w, dtype=np.float32)[None, None, :]
r = 0.6 * np.sin(2.0 * x + 0.15 * t_) * np.cos(1.5 * y)
g = 0.5 * np.cos(3.0 * y - 0.1 * t_) + 0.2 * np.sin(20 * x)
b = 0.7 * np.sin(1.2 * (x + y) + 0.2 * t_)
cx, cy = 0.5 * np.sin(0.2 * t_), 0.4 * np.cos(0.17 * t_)
disc = ((x - cx) ** 2 + (y - cy) ** 2 < 0.1).astype(np.float32)
clip = np.stack([np.clip(r + 0.8 * disc, -1, 1), np.clip(g - 0.6 * disc, -1, 1), np.clip(b + 0.3 * disc, -1, 1)])
clip = torch.from_numpy(clip.astype(np.float32))[None]
save("clip", clip[0])

with open(turbo_json) as f:
    cfg = json.load(f)
tv = turbo.TurboVAED(**{k: v for k, v in cfg.items() if not k.startswith("_")})
# Wan2_2_VAE's mean / std (the same 48 values as TurboVAED's).
scale = [tv.mean, 1.0 / tv.std]
with torch.no_grad():
    vae = wan._video_vae(pretrained_path=wan_pth, z_dim=48, dim=160, dim_mult=[1, 2, 4, 4], temporal_downsample=[False, True, True]).float().eval()
    t0 = time.time()
    lat = vae.encode(clip, scale)
    case["wan_encode_s"] = time.time() - t0
    save("wan_latents", lat[0])
    t0 = time.time()
    save("wan_decode", wan_decode(vae, lat, scale).clamp(-1, 1)[0])
    case["wan_decode_s"] = time.time() - t0
    del vae

    if turbo_w.endswith(".safetensors"):
        from safetensors.torch import load_file

        sd = load_file(turbo_w)
    else:
        # get_turbo_vaed's choice: the EMA weights, "module." dropped.
        ck = torch.load(turbo_w, map_location="cpu", mmap=True, weights_only=True)
        sd = ck["ema_state_dict"] if "ema_state_dict" in ck else ck.get("state_dict", ck)
        sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    missing, unexpected = tv.load_state_dict(sd, strict=False)
    assert not missing, missing
    tv = tv.eval()
    tv.to(torch.bfloat16).float()
    t0 = time.time()
    save("turbo_f32", tv.decode(lat)[0])
    case["turbo_f32_s"] = time.time() - t0
    tv.to(torch.bfloat16)
    t0 = time.time()
    save("turbo_bf16", tv.decode(lat.to(torch.bfloat16))[0])
    case["turbo_bf16_s"] = time.time() - t0
with open(os.path.join(out, "case.json"), "w") as f:
    json.dump(case, f, indent=1)
print(json.dumps(case))
