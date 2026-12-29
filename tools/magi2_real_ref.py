#!/usr/bin/env python3
"""Real-weight reference for `examples/magi2_check.rs`: a few layers of MAGI-2-preview.

    python -I tools/magi2_real_ref.py --ref ~/oxinfer-work/ref/MAGI-2-preview \
        --model ~/.cache/oxinfer/hub/sand-ai--MAGI-2-preview/preview --layers 0,2,39 --out ref.safetensors

builds the reference's `Transformer` (`inference/model/magi2_preview.py`, Apache-2.0) with the
preview's config but only the layers named (in order, each with its own index's weights and
kind), loads them from the checkpoint as float32, and runs one guided packed batch (random
video / audio latents, random text rows for the prompt and the negative prompt, a timestep)
through `Magi2DataProxy` on the CPU with the stand-ins of `tools/magi2_tiny_ref.py`. Writes the
inputs and the output rows.
"""
import argparse
import importlib.util
import json
import os
import sys

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--model", required=True, help="the preview/ folder")
    ap.add_argument("--layers", default="0,2,39")
    ap.add_argument("--out", required=True)
    ap.add_argument("--t", type=int, default=2)
    ap.add_argument("--h", type=int, default=4)
    ap.add_argument("--w", type=int, default=6)
    ap.add_argument("--timestep", type=int, default=882)
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location("tiny_ref", os.path.join(here, "magi2_tiny_ref.py"))
    tiny = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tiny)
    sys.path.insert(0, os.path.abspath(os.path.expanduser(args.ref)))
    torch.set_grad_enabled(False)
    torch.set_num_threads(min(64, os.cpu_count() or 1))
    # (Before bfloat16 is mapped to float32: safetensors builds its dtype tables at import.)
    from safetensors import safe_open
    from safetensors.torch import save_file

    attn_lse = tiny.install_stubs()
    real_bf16 = torch.bfloat16
    torch.bfloat16 = torch.float32

    import inference.model.magi2_preview as P
    from inference.common.magi2_config import DataProxyConfig, ModelConfig
    from inference.pipeline.preview_data_proxy import Magi2DataProxy, ModelInput

    # The same stand-ins as the tiny reference.
    def flash_attn_with_sink(q, k, v, varlen_handler, cp_split_sizes, attn_softcap, attn_sinks):
        q, k, v = q.squeeze(0), k.squeeze(0), v.squeeze(0)
        cu = varlen_handler.cu_seqlens_q.tolist()
        out = torch.zeros_like(q)
        for a, b in zip(cu[:-1], cu[1:]):
            o, lse = attn_lse(q[a:b], k[a:b], v[a:b])
            tot = torch.logsumexp(torch.cat([lse[None], attn_sinks[:, :, None].expand(-1, -1, lse.shape[1])], 0), 0)
            out[a:b] = o * torch.exp(lse - tot).transpose(0, 1)[:, :, None]
        return out

    P.flash_attn_with_sink = flash_attn_with_sink

    def moe_fwd(self, x_heads, topk_probs, topk_indices):
        gather_ids, probs, offs = P._mh_moe_global_sort(topk_probs=topk_probs, topk_indices=topk_indices,
                                                         num_experts=self.num_experts)
        y = torch.zeros_like(x_heads)
        for e in range(offs.numel() - 1):
            a, b = int(offs[e]), int(offs[e + 1])
            if a == b:
                continue
            head = e // self.num_experts
            ids = gather_ids[a:b].long()
            x = x_heads[ids, head]
            g = (x @ self.W_gate[e]).clamp(max=7.0)
            u = (x @ self.W_up[e]).clamp(-7.0, 7.0)
            h = g * torch.sigmoid(1.702 * g) * (u + 1)
            y[:, head].index_add_(0, ids, (h @ self.W_down[e]) * probs[a:b, None])
        return y

    P.CoreMultiHeadMoE._flash_forward = moe_fwd

    layers = [int(x) for x in args.layers.split(",")]
    cfg = ModelConfig(params_dtype="float32")
    cfg.num_heads_q = cfg.hidden_size // cfg.head_dim
    cfg.num_heads_kv = cfg.num_query_groups
    keep = cfg.num_layers
    cfg.num_layers = 0
    model = P.Transformer(cfg)
    cfg.num_layers = keep
    model.block.layers = torch.nn.ModuleList([P.TransformerLayer(cfg, i) for i in layers])
    model = model.float().eval()
    idx = json.load(open(os.path.join(args.model, "model.safetensors.index.json")))["weight_map"]
    sd = {}
    want = {}
    for name in model.state_dict():
        src = name
        if name.startswith("block.layers."):
            parts = name.split(".")
            parts[2] = str(layers[int(parts[2])])
            src = ".".join(parts)
        want[src] = name
    by_file = {}
    for src in want:
        by_file.setdefault(idx[src], []).append(src)
    # (safetensors maps BF16 through torch.bfloat16, mapped to float32 for the model above.)
    torch.bfloat16 = real_bf16
    for f, names in by_file.items():
        with safe_open(os.path.join(args.model, f), "pt") as h:
            for n in names:
                sd[want[n]] = h.get_tensor(n).float()
    torch.bfloat16 = torch.float32
    model.load_state_dict(sd, strict=True)
    del sd

    g = torch.Generator().manual_seed(5)
    T, H, W = args.t, args.h, args.w
    video = torch.randn(1, 48, T, H, W, generator=g)
    audio = torch.randn(1, 5, 64, generator=g)
    text = torch.randn(1, 7, 5120, generator=g)
    null = torch.randn(1, 4, 5120, generator=g)
    t = torch.tensor(args.timestep / 1000.0)
    tv = t.view(1, 1, 1, 1, 1).expand(2, 1, T, H, W).clone()
    ta = t.view(1, 1, 1).expand(2, 5, 1).clone()
    nt = max(text.shape[1], null.shape[1])
    pad = lambda x: torch.nn.functional.pad(x, (0, 0, 0, nt - x.shape[1]))
    mi = ModelInput(
        x_t=torch.cat([video, video]), audio_x_t=torch.cat([audio, audio]), audio_feat_len=torch.tensor([5, 5]),
        txt_feat=torch.cat([pad(text), pad(null)]), txt_feat_len=torch.tensor([7, 4]), t=torch.stack([t, t]),
        per_token_video_t=tv, per_token_audio_t=ta,
    )
    dp = Magi2DataProxy(DataProxyConfig(time_channel_dim=64))
    out = model(*dp.process_input(mi))
    torch.bfloat16 = real_bf16
    save_file({"video": video[0].contiguous(), "audio": audio[0].contiguous(), "text": text[0].contiguous(),
               "null": null[0].contiguous(), "t": t.reshape(1), "out": out.contiguous()}, args.out)
    print("wrote", args.out, tuple(out.shape), float(out.abs().max()))


if __name__ == "__main__":
    main()
