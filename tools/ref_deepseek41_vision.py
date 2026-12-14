#!/usr/bin/env python3
# Reference outputs of DeepSeek V4.1's vision tower from DeepSeek's own code (`inference/vision.py`
# and `image_processor.py` of deepseek-ai/DeepSeek-V4.1-Flash): for each image, the pixels as
# Pillow decodes them, the patches `load_image` makes of them (resize, gray padding, normalization,
# rounded to bf16 as the reference stores them), and the embeddings of its whole span as
# `Transformer.merge_image_embeddings` writes them (start, the aligner's rows each closed by a
# newline, end), the tower run in float32 on the CPU.
# usage: ref_deepseek41_vision.py INFERENCE_DIR MODEL_DIR OUT.safetensors IMAGE...
#        ref_deepseek41_vision.py INFERENCE_DIR MODEL_DIR --plan WxH...
#   INFERENCE_DIR: the release's inference/ folder. MODEL_DIR: config.json (the official one, with
#   vision_config) and safetensors files holding the tower in the official names (`vision.*`,
#   `aligner.*`, `image_start`, `image_end`, `image_newline`); other tensors are not read.
#   IMAGE: a file, or WxH[:SEED] for a generated picture (smooth noise, passed as PNG bytes).
#   --golden (last): also print, per image, the values the unit test
#   `deepseek41_vision::tests::tiny_tower_matches_the_reference` holds.
#   --plan: only print `plan_image_grid` of each size, as (width, height, (n_llm_h, n_llm_w,
#   best_height, best_width)).
# Per image I: rgbI (U8 [h, w, 3]), gridI (I64: n_vit_h, n_vit_w, n_llm_h, n_llm_w), patchesI
# (F32 [n_vit_h * n_vit_w, 3 * p * p]), typesI (I64, the span's token types), embedsI (F32
# [span, dim]).
# Then: cargo run --release --example deepseek41_vision_check -- MODEL_DIR|MMPROJ.gguf OUT.safetensors
import glob, io, json, os, sys, types

import numpy as np
import torch


def main():
    inference, d = sys.argv[1], sys.argv[2]
    sys.path.insert(0, inference)  # vision.py, image_processor.py
    import image_processor as IP
    import vision as V
    from PIL import Image

    cfg = json.load(open(os.path.join(d, "config.json")))
    v = cfg["vision_config"]
    args = types.SimpleNamespace(
        dim=cfg["text_config"]["hidden_size"], vision_n_layers=v["num_hidden_layers"], vision_dim=v["hidden_size"],
        vision_n_heads=v["num_attention_heads"], vision_inter_dim=v["intermediate_size"],
        vision_patch_size=v["patch_size"], vision_rope_theta=v.get("rope_theta", 10000.0),
        vision_downsample_ratio=v["downsample_ratio"], vision_max_n_token=v["max_image_tokens"],
        vision_min_pixels=v.get("min_pixels", 0), vision_max_wh_ratio=v.get("max_wh_ratio"),
    )
    if sys.argv[3] == "--plan":
        for s in sys.argv[4:]:
            w, h = (int(x) for x in s.split("x"))
            print(f"({w}, {h}, {tuple(IP.plan_image_grid(w, h, args))}),")
        return
    out, images = sys.argv[3], [a for a in sys.argv[4:] if a != "--golden"]
    golden = "--golden" in sys.argv

    from safetensors import safe_open
    from safetensors.torch import save_file

    torch.set_num_threads(8)
    torch.set_default_dtype(torch.float32)
    sd = {}
    for fn in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        with safe_open(fn, "pt") as f:
            for k in f.keys():
                if k.startswith(("vision.", "aligner.", "image_")):
                    sd[k] = f.get_tensor(k).float()
    vit, aligner = V.ViT(args).float(), V.Aligner(args).float()
    vit.load_state_dict({k[len("vision."):]: t for k, t in sd.items() if k.startswith("vision.")})
    aligner.load_state_dict({k[len("aligner."):]: t for k, t in sd.items() if k.startswith("aligner.")})

    res = {}
    for i, spec in enumerate(images):
        if os.path.exists(spec):
            data = open(spec, "rb").read()
        else:
            size, _, seed = spec.partition(":")
            w, h = (int(x) for x in size.split("x"))
            g = np.random.default_rng(int(seed or 0))
            # Smooth noise with some hard edges: a coarse grid upsampled, plus fine noise.
            coarse = Image.fromarray(g.integers(0, 256, (max(2, h // 37 + 2), max(2, w // 37 + 2), 3), dtype=np.uint8))
            px = np.asarray(coarse.resize((w, h), Image.BILINEAR), dtype=np.int16)
            px = np.clip(px + g.integers(-24, 25, (h, w, 3)), 0, 255).astype(np.uint8)
            px[h // 3: h // 3 + max(1, h // 9), :, :] = 255 - px[h // 3: h // 3 + max(1, h // 9), :, :]
            buf = io.BytesIO()
            Image.fromarray(px).save(buf, format="PNG")
            data = buf.getvalue()
        with Image.open(io.BytesIO(data)) as source:
            rgb = np.asarray(source.convert("RGB"), dtype=np.uint8).copy()
        patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = IP.load_image({"data": data}, args)
        tt = IP.image_token_types(n_llm_h, n_llm_w)
        assert tt.numel() == IP.num_image_tokens(n_llm_h, n_llm_w)
        with torch.no_grad():
            grid = aligner(vit(patches.float(), n_vit_h, n_vit_w), n_vit_h, n_vit_w)
            # Transformer.merge_image_embeddings, on a span of its own.
            span = torch.zeros(tt.numel(), args.dim)
            span[tt == IP.IMAGE_START] = sd["image_start"]
            span[tt == IP.IMAGE_END] = sd["image_end"]
            span[tt == IP.IMAGE_NEW_LINE] = sd["image_newline"]
            span[tt == IP.IMAGE] = grid
        res[f"rgb{i}"] = torch.from_numpy(rgb)
        res[f"grid{i}"] = torch.tensor([n_vit_h, n_vit_w, n_llm_h, n_llm_w], dtype=torch.int64)
        res[f"patches{i}"] = patches.float().flatten(1).contiguous()
        res[f"types{i}"] = tt
        res[f"embeds{i}"] = span.contiguous()
        if golden:
            flat, e = res[f"patches{i}"].flatten(), span.flatten()
            pk = [0, flat.numel() // 2 + 1, flat.numel() - 1]
            # A value of the start, of the first cell, of a middle cell, of the last newline, of the end.
            dim = args.dim
            ek = [1, dim + 2, (tt.numel() // 2) * dim + 3, (tt.numel() - 2) * dim + 4, (tt.numel() - 1) * dim + 5]
            print("        Golden {")
            print(f"            grid: [{n_vit_h}, {n_vit_w}, {n_llm_h}, {n_llm_w}],")
            print(f"            patch_sum: {flat.double().sum().item()!r},")
            print("            patches: &[" + ", ".join(f"({k}, {flat[k].item()!r})" for k in pk) + "],")
            print("            embeds: &[" + ", ".join(f"({k}, {e[k].item():.6f})" for k in ek) + "],")
            print("        },")
        print(f"{spec}: {rgb.shape[1]}x{rgb.shape[0]} -> {n_vit_w}x{n_vit_h} patches, {n_llm_w}x{n_llm_h} cells, "
              f"{tt.numel()} positions; |embeds| max {span.abs().max():.3f}", flush=True)
    save_file(res, out)


if __name__ == "__main__":
    main()
