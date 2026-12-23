"""GLM-5.4's vision tower on its real weights, without the 754 GB: fetches `model.visual.*`
(1.3 GB, bf16) from a release with HTTP range requests into OUT_DIR/model (model.safetensors,
config.json, processor_config.json), runs transformers' GlmLoopVisionModel on a picture through
the release's image processor (torchvision backend), and writes OUT_DIR/ref.safetensors:
`image_rgb` [h, w, 3] uint8, `pixel_values`, `image_grid_thw`, `image_features` (the merger's
output, float32 from bf16 weights computed in float32).

usage: glm_loop_vision_real.py OUT_DIR [--repo zai-org/GLM-5.4-BF16] [--image FILE] [--h H --w W]
Then: glm_loop_vision_check OUT_DIR/model OUT_DIR/ref.safetensors
"""
import json, os, struct, sys, urllib.request

import numpy as np
import torch
from safetensors.torch import save_file

out = sys.argv[1]
a = sys.argv[2:]
arg = lambda f, d: type(d)(a[a.index(f) + 1]) if f in a else d
repo = arg("--repo", "zai-org/GLM-5.4-BF16")
base = f"https://huggingface.co/{repo}/resolve/main/"
mdir = os.path.join(out, "model")
os.makedirs(mdir, exist_ok=True)


def get(url, start=None, end=None):
    headers = {} if start is None else {"Range": f"bytes={start}-{end}"}
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=600).read()


for f in ["config.json", "processor_config.json"]:
    if not os.path.exists(os.path.join(mdir, f)):
        open(os.path.join(mdir, f), "wb").write(get(base + f))
wpath = os.path.join(mdir, "model.safetensors")
if not os.path.exists(wpath):
    index = json.loads(get(base + "model.safetensors.index.json"))["weight_map"]
    shards = sorted({s for k, s in index.items() if k.startswith("model.visual.")})
    tensors = {}
    dtypes = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}
    for sh in shards:
        n = struct.unpack("<Q", get(base + sh, 0, 7))[0]
        head = json.loads(get(base + sh, 8, 7 + n))
        for k, v in head.items():
            if not k.startswith("model.visual."):
                continue
            lo, hi = v["data_offsets"]
            raw = get(base + sh, 8 + n + lo, 8 + n + hi - 1)
            t = torch.frombuffer(bytearray(raw), dtype=dtypes[v["dtype"]]).reshape(v["shape"])
            tensors[k] = t.clone()
        print(sh, len(tensors), "tensors so far", flush=True)
    save_file(tensors, wpath, metadata={"format": "pt"})

from safetensors.torch import load_file
from transformers.models.glm_loop.configuration_glm_loop import GlmLoopConfig
from transformers.models.glm_loop.modeling_glm_loop import GlmLoopVisionModel
from transformers.models.glm5_next.image_processing_glm5_next import Glm5NextImageProcessor

cfg = GlmLoopConfig.from_pretrained(mdir)
vc = cfg.vision_config
vc._attn_implementation = "eager"
tower = GlmLoopVisionModel(vc).eval()
sd = {k[len("model.visual."):]: v.float() for k, v in load_file(wpath).items()}
missing, unexpected = tower.load_state_dict(sd, strict=False)
assert not unexpected and all("rotary" in m or "inv_freq" in m for m in missing), (missing, unexpected)
tower = tower.float()

if "--image" in a:
    from PIL import Image

    img = np.asarray(Image.open(arg("--image", "")).convert("RGB"))
else:
    hgt, wid = arg("--h", 333), arg("--w", 500)
    yy, xx = np.mgrid[0:hgt, 0:wid]
    img = np.stack(
        [(128 + 127 * np.sin(xx / 17.0 + yy / 29.0)), (xx * 255 // wid), ((xx // 40 + yy // 40) % 2) * 255], -1
    ).astype(np.uint8)
pc = json.load(open(os.path.join(mdir, "processor_config.json")))["image_processor"]
ip = Glm5NextImageProcessor(min_image_tokens=pc["min_image_tokens"], max_image_tokens=pc["max_image_tokens"])
px = ip(images=torch.from_numpy(img).permute(2, 0, 1), return_tensors="pt")
with torch.no_grad():
    feats = tower(px["pixel_values"].float(), grid_thw=px["image_grid_thw"]).pooler_output
save_file(
    {
        "image_rgb": torch.from_numpy(np.ascontiguousarray(img)),
        "pixel_values": px["pixel_values"].float().contiguous(),
        "image_grid_thw": px["image_grid_thw"].to(torch.int64),
        "image_features": feats.float().contiguous(),
    },
    os.path.join(out, "ref.safetensors"),
)
print("image", img.shape, "grid", px["image_grid_thw"].tolist(), "features", tuple(feats.shape), "rms", float(feats.pow(2).mean().sqrt()))
