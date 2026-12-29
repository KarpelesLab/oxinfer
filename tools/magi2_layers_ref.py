#!/usr/bin/env python3
"""Layer-by-layer reference for `examples/magi2_parity.rs`: all 40 layers of MAGI-2-preview.

    python -I tools/magi2_layers_ref.py --ref ~/oxinfer-work/ref/MAGI-2-preview \
        --model ~/.cache/oxinfer/hub/sand-ai--MAGI-2-preview/preview \
        --inputs steps.safetensors --step 0 --out refdir [--dtype float32|bfloat16]

runs one guided packed batch (`s{step}.video` / `.audio` / `.t` and the `text` / `null` rows of
`magi2_parity prep`'s file) through the reference's own modules (`inference/model/magi2_preview.py`,
Apache-2.0) on the CPU, one `TransformerLayer` at a time: each layer is built, loaded from the
checkpoint (its own shards only), run and freed, so memory stays at about one layer (an MoE
layer's experts are 12 GB in float32). Writes, in token order (the order `Magi2DataProxy` packs):

- `embed.safetensors`: `x`, the residual after the pre-adapter (`[t, 4 * 3072]`);
- `layer_{k:02}.safetensors`: `x` after layer k; for an MoE layer `routes` (`[t, 12, 6]` as float32, each
  head-row's experts within its head, the reference's top-k order) and `margin` (`[t, 12]`: the
  6th selection score minus the 7th, score = sigmoid(logit) + expert_bias, what decides a flip);
- `out.safetensors`: `out`, the post-adapter's rows (`[t, 64]`).

`--dtype float32` (default) maps the model's bfloat16 casts to float32 (the stand-ins of
`tools/magi2_tiny_ref.py`, the weights as stored); `bfloat16` keeps the reference's own casts
(the residual and the layers in bfloat16 as on its GPUs; the stand-ins accumulate in float32).
"""
import argparse
import importlib.util
import json
import os
import resource
import sys
import time

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--model", required=True, help="the preview/ folder")
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--step", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="", help="first,last (default: all)")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--max-rss", type=float, default=48.0, help="GB: stop past it")
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location("tiny_ref", os.path.join(here, "magi2_tiny_ref.py"))
    tiny = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tiny)
    sys.path.insert(0, os.path.abspath(os.path.expanduser(args.ref)))
    torch.set_grad_enabled(False)
    torch.set_num_threads(min(64, os.cpu_count() or 1))
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    os.makedirs(args.out, exist_ok=True)
    inp = load_file(args.inputs)
    attn_lse = tiny.install_stubs()
    real_bf16 = torch.bfloat16
    f32 = args.dtype == "float32"
    if f32:
        torch.bfloat16 = torch.float32

    import inference.model.magi2_preview as P
    from inference.common.magi2_config import DataProxyConfig, ModelConfig
    from inference.pipeline.preview_data_proxy import Magi2DataProxy, ModelInput

    sys.modules["flash_attn.layers.rotary"].apply_rotary_emb = P.apply_rotary_emb_torch

    def flash_attn_with_sink(q, k, v, varlen_handler, cp_split_sizes, attn_softcap, attn_sinks):
        q, k, v = q.squeeze(0), k.squeeze(0), v.squeeze(0)
        cu = varlen_handler.cu_seqlens_q.tolist()
        out = torch.zeros(q.shape, dtype=torch.float32)
        for a, b in zip(cu[:-1], cu[1:]):
            o, lse = attn_lse(q[a:b], k[a:b], v[a:b])
            sk = attn_sinks.float()[:, :, None].expand(-1, -1, lse.shape[1])
            tot = torch.logsumexp(torch.cat([lse[None], sk], 0), 0)
            out[a:b] = o * torch.exp(lse - tot).transpose(0, 1)[:, :, None]
        return out.to(q.dtype)

    P.flash_attn_with_sink = flash_attn_with_sink

    def moe_fwd(self, x_heads, topk_probs, topk_indices):
        gather_ids, probs, offs = P._mh_moe_global_sort(topk_probs=topk_probs, topk_indices=topk_indices,
                                                         num_experts=self.num_experts)
        y = torch.zeros(x_heads.shape, dtype=torch.float32)
        offs = offs.tolist()
        for e in range(len(offs) - 1):
            a, b = offs[e], offs[e + 1]
            if a == b:
                continue
            head = e // self.num_experts
            ids = gather_ids[a:b].long()
            x = x_heads[ids, head]
            g = (x @ self.W_gate[e]).float().clamp(max=7.0)
            u = (x @ self.W_up[e]).float().clamp(-7.0, 7.0)
            h = (g * torch.sigmoid(1.702 * g) * (u + 1)).to(x.dtype)
            y[:, head].index_add_(0, ids, (h @ self.W_down[e]).float() * probs[a:b, None].float())
        return y.to(x_heads.dtype)

    P.CoreMultiHeadMoE._flash_forward = moe_fwd

    # Each MoE layer's selections and margins (head-major from `_route`: [H, S, K]).
    captured = {}
    route0 = P.CoreMultiHeadMoE._route

    def route(self, x_heads):
        probs, idx = route0(self, x_heads)
        nh = x_heads.size(1)
        gate = self.gate.view(nh, self.num_experts, self.d_head).float()
        logits = torch.einsum("shd,hed->hse", x_heads.float(), gate)
        sc = torch.sigmoid(logits) + self.router.expert_bias.view(nh, 1, self.num_experts).float()
        top = sc.topk(self.topk + 1, dim=-1).values
        captured["routes"] = idx.permute(1, 0, 2).contiguous()
        captured["margin"] = (top[..., self.topk - 1] - top[..., self.topk]).transpose(0, 1).contiguous()
        return probs, idx

    P.CoreMultiHeadMoE._route = route

    cfg = ModelConfig(params_dtype="float32" if f32 else "bfloat16")
    cfg.num_heads_q = cfg.hidden_size // cfg.head_dim
    cfg.num_heads_kv = cfg.num_query_groups
    nlayers = cfg.num_layers
    cfg.num_layers = 0
    shell = P.Transformer(cfg).float().eval()
    cfg.num_layers = nlayers
    idx = json.load(open(os.path.join(args.model, "model.safetensors.index.json")))["weight_map"]

    def load(names_map):
        """{checkpoint name: tensor name in the module}: the tensors, by shard."""
        by_file = {}
        for src in names_map:
            by_file.setdefault(idx[src], []).append(src)
        sd = {}
        torch.bfloat16 = real_bf16
        for f, names in by_file.items():
            with safe_open(os.path.join(args.model, f), "pt") as h:
                for n in names:
                    t = h.get_tensor(n)
                    sd[names_map[n]] = t.float() if f32 or t.dtype == torch.float32 else t
        if f32:
            torch.bfloat16 = torch.float32
        return sd

    shell_names = {n: n for n in shell.state_dict()}
    shell.load_state_dict(load(shell_names), strict=True)

    # The guided batch, as `magi2_parity` packs it.
    s = args.step
    video = inp[f"s{s}.video"][None]
    audio = inp[f"s{s}.audio"][None]
    t = inp[f"s{s}.t"].reshape(())
    text = inp["text"][None]
    null = inp["null"][None]
    T, H, W = video.shape[2:]
    na = audio.shape[1]
    tv = t.view(1, 1, 1, 1, 1).expand(2, 1, T, H, W).clone()
    ta = t.view(1, 1, 1).expand(2, na, 1).clone()
    nt = max(text.shape[1], null.shape[1])
    pad = lambda x: torch.nn.functional.pad(x, (0, 0, 0, nt - x.shape[1]))
    mi = ModelInput(
        x_t=torch.cat([video, video]), audio_x_t=torch.cat([audio, audio]),
        audio_feat_len=torch.tensor([na, na]), txt_feat=torch.cat([pad(text), pad(null)]),
        txt_feat_len=torch.tensor([text.shape[1], null.shape[1]]), t=torch.stack([t, t]),
        per_token_video_t=tv, per_token_audio_t=ta,
    )
    dp = Magi2DataProxy(DataProxyConfig(time_channel_dim=64))
    x, coords_mapping, modality_mapping, varlen_handler, time_seq = dp.process_input(mi)

    # `Transformer.forward` up to the block, then the block one layer at a time.
    from inference.infra.parallelism.context_parallel import ulysses_scheduler

    us = ulysses_scheduler()
    x, coords_mapping, modality_mapping = us.dispatch(x), us.dispatch(coords_mapping), us.dispatch(modality_mapping)
    if time_seq is not None:
        time_seq = us.dispatch(time_seq)
    cp = torch.tensor(us.cp_split_sizes, dtype=torch.long)
    time_mask = modality_mapping == P.Modality.TIME
    modality_mapping = modality_mapping.clone()
    modality_mapping[time_mask] = P.Modality.TEXT
    md = P.ModalityDispatcher(modality_mapping, 3)
    video_idx = (modality_mapping == P.Modality.VIDEO).nonzero().flatten()
    audio_idx = (modality_mapping == P.Modality.AUDIO).nonzero().flatten()
    text_idx = (modality_mapping == P.Modality.TEXT).nonzero().flatten()
    time_idx = time_mask.nonzero().flatten()
    x, rope = shell.pre_adapter(x, coords_mapping, video_idx, audio_idx, text_idx, time_idx)
    if time_seq is not None and time_seq.shape[-1] > 0:
        x[:, : time_seq.shape[-1]] = time_seq.to(x.dtype)
    save_file({"x": x.float().contiguous()}, os.path.join(args.out, "embed.safetensors"))
    print(f"[{x.shape[0]} tokens; {len(varlen_handler.cu_seqlens_q) - 1} sequences]", flush=True)
    x = md._permute(x.to(torch.bfloat16))
    first, last = (0, nlayers - 1)
    if args.layers:
        first, last = (int(v) for v in args.layers.split(","))
    if first > 0:
        prev = load_file(os.path.join(args.out, f"layer_{first - 1:02}.safetensors"))["x"]
        x = md._permute(prev.to(torch.bfloat16))
    for i in range(first, last + 1):
        t0 = time.time()
        layer = P.TransformerLayer(cfg, i)
        layer = (layer.float() if f32 else layer).eval()
        names = {f"block.layers.{i}.{n}": n for n in layer.state_dict()}
        layer.load_state_dict(load(names), strict=True)
        t1 = time.time()
        captured.clear()
        x = layer(x, rope, varlen_handler, md, cp)
        rec = {"x": md._inv_permute(x).float().contiguous()}
        if captured:
            rec["routes"] = md._inv_permute(captured["routes"]).float().contiguous()
            rec["margin"] = md._inv_permute(captured["margin"]).float().contiguous()
        save_file(rec, os.path.join(args.out, f"layer_{i:02}.safetensors"))
        # (The reference's MoE registry keeps every CoreMultiHeadMoE alive: drop this layer's.)
        P._magi2_moe_registry.clear()
        del layer
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        print(f"[layer {i}: load {t1 - t0:.1f}s, run {time.time() - t1:.1f}s, peak RSS {rss:.1f} GB]", flush=True)
        if rss > args.max_rss:
            sys.exit(f"peak RSS {rss:.1f} GB over --max-rss {args.max_rss}")
    if last == nlayers - 1:
        out = shell.post_adapter(md._inv_permute(x), video_idx, audio_idx)
        save_file({"out": out.float().contiguous()}, os.path.join(args.out, "out.safetensors"))
        print("wrote", args.out, tuple(out.shape), float(out.abs().max()))


if __name__ == "__main__":
    main()
