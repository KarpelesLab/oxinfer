#!/usr/bin/env python3
# Makes a folder that has the layout of Amazon-FMR/Ergo without its 626 GB: each safetensors
# shard as a sparse file of its real size holding its real header (fetched with HTTP range
# requests, 1 MB a shard), the small files whole, and the bytes of chosen tensors fetched into
# place. oxinfer's loader then runs against the release's real names, dtypes and shapes
# (`ergo::released::layout`), and its checks read the tensors that were fetched
# (`ergo::released::expert_statistics`). Tensors not fetched read as zeros.
#
# usage: ergo_headers.py OUT_DIR [--small] [--experts LAYER:EXPERT,...] [--repo Amazon-FMR/Ergo]
#   --small:   also every tensor of at most 64 KB (norm weights, residual gates, router biases)
#   --experts: also these experts' `up_proj` / `down_proj` rows and scales (36 MB an expert) and
#              their layers' routers
# Then: OXINFER_ERGO_DIR=OUT_DIR cargo test --profile ci --lib ergo::released::layout -- --ignored --nocapture
import json, os, struct, sys, urllib.request

out = sys.argv[1]
arg = lambda f, d: sys.argv[sys.argv.index(f) + 1] if f in sys.argv else d
repo = arg("--repo", "Amazon-FMR/Ergo")
base = f"https://huggingface.co/{repo}/resolve/main/"
os.makedirs(out, exist_ok=True)


def get(url, start=None, end=None):
    headers = {} if start is None else {"Range": f"bytes={start}-{end}"}
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=300).read()


tree = json.loads(get(f"https://huggingface.co/api/models/{repo}/tree/main?recursive=1"))
shards = {}
for e in tree:
    name = e["path"]
    path = os.path.join(out, name)
    if name.endswith(".safetensors"):
        if os.path.exists(path + ".header.json"):
            shards[name] = json.load(open(path + ".header.json"))
            continue
        n = struct.unpack("<Q", get(base + name, 0, 7))[0]
        head = get(base + name, 8, 7 + n)
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", n) + head)
            f.truncate(e["size"])
        shards[name] = {"n": n, "tensors": json.loads(head)}
        json.dump(shards[name], open(path + ".header.json", "w"))
        print(name, e["size"], len(shards[name]["tensors"]) - 1, "tensors")
    elif name.endswith((".json", ".jinja")) and not os.path.exists(path):
        open(path, "wb").write(get(base + name))

where = {t: (s, v) for s, h in shards.items() for t, v in h["tensors"].items() if t != "__metadata__"}
total = 0


def fill(tensor, lo=0, hi=None):
    """Fetches bytes lo..hi of a tensor into its place in its shard."""
    global total
    shard, info = where[tensor]
    a, b = info["data_offsets"]
    hi = b - a if hi is None else hi
    off = 8 + shards[shard]["n"] + a + lo
    data = get(base + shard, off, off + (hi - lo) - 1)
    assert len(data) == hi - lo
    with open(os.path.join(out, shard), "r+b") as f:
        f.seek(off)
        f.write(data)
    total += len(data)


if "--small" in sys.argv:
    for t, (s, info) in sorted(where.items()):
        if info["data_offsets"][1] - info["data_offsets"][0] <= 65536:
            fill(t)
    print("small tensors:", total, "bytes")
for item in filter(None, arg("--experts", "").split(",")):
    layer, e = map(int, item.split(":"))
    p = f"layers.{layer}.feed_forward."
    fill(p + "gate_kernel")
    for t in ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale", "expert_output_norm.scale"):
        shape = where[p + t][1]["shape"]
        per = (where[p + t][1]["data_offsets"][1] - where[p + t][1]["data_offsets"][0]) // shape[0]
        fill(p + t, e * per, (e + 1) * per)
    print("expert", item, "fetched;", total, "bytes so far")
