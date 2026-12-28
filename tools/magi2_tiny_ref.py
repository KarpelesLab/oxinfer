#!/usr/bin/env python3
"""Reference outputs for the MAGI-2 parity tests in `src/magi2/tiny.rs`.

    cargo test --lib magi2::tiny::tests::write_tiny_fixture -- --ignored   # MAGI2_TINY_DIR=DIR
    python -I tools/magi2_tiny_ref.py --ref ~/oxinfer-work/ref/MAGI-2-preview --dir DIR \
        --out tests/data/magi2_tiny_ref.json

runs the preview reference's own modules (`SandAI-org/MAGI-2-preview`, Apache-2.0) on the tiny
checkpoints and inputs the Rust test wrote, on the CPU in float32:

- the preview transformer (`inference/model/magi2_preview.py`) through its data proxy and
  sampler (`Magi2DataProxy`, `Magi2PreviewSampler`, `FlowUniPCMultistepScheduler`): the first
  packed forward of a guided batch with a reference image, and three guided steps;
- the refiner (`magi2_refiner.py`, `Magi2RefinerDataProxy` with its block-grid window): one
  forward and two guided steps; the trilinear upscale;
- the schedules (100 steps at shift 7, 5 at shift 5) and the zero-SNR sigma at 220.

The reference's Triton and FlashAttention kernels are not available on the CPU: they are replaced
by pure-torch stand-ins of what they compute (attention with sink logits, `FA3VarlenFuncWithSink`'s
correction `out * exp(lse - logsumexp([lse, sinks]))`; the multi-head MoE kernel's gather /
SwiGLU7 / scatter; flash-attn's `flash_attn_func` with its log-sum-exp for the refiner's range
merging). bfloat16 is mapped to float32 so the comparison is not limited by rounding.
"""
import argparse
import ast
import json
import math
import os
import sys
import types

import torch
import torch._dynamo  # noqa: F401  (before the triton stub: torch's own imports probe triton)
import torch._inductor.utils  # noqa: F401
import torch.nn.functional as F


def mod(name, **attrs):
    import importlib.machinery
    m = types.ModuleType(name)
    m.__spec__ = importlib.machinery.ModuleSpec(name, None)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


def install_stubs():
    torch.compile = lambda *a, **k: (a[0] if a and callable(a[0]) else (lambda f: f))

    class TL:
        constexpr = staticmethod(lambda x=None: x)
        float32 = torch.float32

        def __getattr__(self, n):
            return None

    mod("triton", jit=lambda f=None, **k: f if f else (lambda g: g), cdiv=lambda a, b: (a + b - 1) // b,
        next_power_of_2=lambda n: 1 << (n - 1).bit_length())
    sys.modules["triton"].language = TL()
    sys.modules["triton.language"] = sys.modules["triton"].language
    mod("flash_attn_interface", flash_attn_3_cuda=None)
    mod("magi_attn_extensions")
    mod("magi_attn_extensions.fa3_interface_with_sink", FA3VarlenFuncWithSink=None, fa3_func_with_sink=None,
        fa3_varlen_func_with_sink=None)
    mod("magi_compiler", magi_compile=lambda *a, **k: (a[0] if a and isinstance(a[0], type) else (lambda c: c)),
        magi_register_custom_op=lambda *a, **k: (lambda f: f))
    mod("magi_compiler.api", magi_register_custom_op=lambda *a, **k: (lambda f: f))
    mod("magi_compiler.config", CompileConfig=type("CompileConfig", (), {}))
    from torch import library as tlib
    tlib.triton_op = lambda *a, **k: (lambda f: f)
    tlib.wrap_triton = lambda f: f

    def attn_lse(q, k, v):
        """q [S, H, D], k / v [S, Hk, D] -> out [S, H, D], lse [H, S]."""
        rep = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        s = torch.einsum("qhd,khd->hqk", q.float(), k.float()) / math.sqrt(q.shape[-1])
        lse = torch.logsumexp(s, dim=-1)
        o = torch.einsum("hqk,khd->qhd", torch.softmax(s, dim=-1), v.float())
        return o, lse

    def flash_attn_func(q, k, v, return_attn_probs=False, **kw):
        o, lse = attn_lse(q[0], k[0], v[0])
        if return_attn_probs:
            return o[None], lse[None], None
        return o[None]

    mod("flash_attn")
    mod("flash_attn.flash_attn_interface", flash_attn_func=flash_attn_func)
    mod("flash_attn.layers")
    mod("flash_attn.layers.rotary", apply_rotary_emb=None)

    class UnfoldNd:
        def __init__(self, kernel_size, stride):
            assert tuple(kernel_size) == (1, 1, 1)

        def __call__(self, x):
            return x.flatten(2)

    mod("unfoldNd", UnfoldNd=UnfoldNd)
    torch.Tensor.cuda = lambda self, *a, **k: self
    return attn_lse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="the MAGI-2-preview reference checkout")
    ap.add_argument("--dir", required=True, help="the fixture the Rust test wrote")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sys.path.insert(0, os.path.abspath(os.path.expanduser(args.ref)))
    torch.set_grad_enabled(False)
    attn_lse = install_stubs()
    torch.bfloat16 = torch.float32
    from safetensors.torch import load_file

    import inference.model.magi2_preview as P
    import inference.model.magi2_refiner as R
    sys.modules["flash_attn.layers.rotary"].apply_rotary_emb = P.apply_rotary_emb_torch
    R.apply_rotary_emb = P.apply_rotary_emb_torch
    from inference.common.magi2_config import (DataProxyConfig, Magi2RefinerDataProxyConfig,
                                               Magi2RefinerModelConfig, MHCConfig, ModelConfig, MoEConfig)
    from inference.infra.parallelism.context_parallel import ulysses_scheduler
    from inference.pipeline.preview_data_proxy import CFGConfig, Magi2DataProxy, SamplerInput
    from inference.pipeline.refiner_data_proxy import Magi2RefinerDataProxy
    from inference.pipeline.sampler import FlowUniPCMultistepScheduler, Magi2PreviewSampler

    # ---- pure-torch kernels ----
    def flash_attn_with_sink(q, k, v, varlen_handler, cp_split_sizes, attn_softcap, attn_sinks):
        q, k, v = q.squeeze(0), k.squeeze(0), v.squeeze(0)
        cu = varlen_handler.cu_seqlens_q.tolist()
        out = torch.zeros_like(q)
        for a, b in zip(cu[:-1], cu[1:]):
            o, lse = attn_lse(q[a:b], k[a:b], v[a:b])
            if attn_sinks is not None and attn_sinks.numel() > 0:
                # [sinks, H] -> per head: lse' = logsumexp(lse, sinks)
                tot = torch.logsumexp(torch.cat([lse[None], attn_sinks[:, :, None].expand(-1, -1, lse.shape[1])], 0), 0)
                o = o * torch.exp(lse - tot).transpose(0, 1)[:, :, None]
            out[a:b] = o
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
            g = x @ self.W_gate[e]
            u = x @ self.W_up[e]
            g = g.clamp(max=7.0)
            u = u.clamp(-7.0, 7.0)
            h = g * torch.sigmoid(1.702 * g) * (u + 1)
            out = (h @ self.W_down[e]) * probs[a:b, None]
            y[:, head].index_add_(0, ids, out)
        return y

    P.CoreMultiHeadMoE._flash_forward = moe_fwd

    def flex(q, k, v, q_ranges, k_ranges, attn_type_map, max_seqlen_q, auto_range_merge, sparse_load, cp_split_sizes):
        out, _ = R._custom_flex_flash_attn_func(q.squeeze(0), k.squeeze(0), v.squeeze(0), q_ranges, k_ranges)
        return out

    R.flex_flash_attn_with_cp = flex

    def reset_cp():
        ulysses_scheduler()._cp_split_sizes = None

    flat = lambda t: [float(x) for x in t.reshape(-1).tolist()]
    out = {}

    # ---- schedules ----
    for steps, shift in [(100, 7.0), (5, 5.0)]:
        s = FlowUniPCMultistepScheduler()
        s.set_timesteps(steps, device="cpu", shift=shift)
        out[f"unipc_{steps}_{int(shift)}"] = {"timesteps": [int(x) for x in s.timesteps.tolist()],
                                              "sigmas": flat(s.sigmas)}
    src = open(os.path.join(args.ref, "inference/pipeline/inference_engine.py")).read()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "ZeroSNRDDPMDiscretization")
    ns = {"torch": torch, "np": __import__("numpy")}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "inference_engine.py", "exec"), ns)
    out["zero_snr_220"] = float(ns["ZeroSNRDDPMDiscretization"]()(1000, do_append_zero=False, flip=True)[220])

    inp = load_file(os.path.join(args.dir, "inputs", "model.safetensors"))

    # ---- preview ----
    cfg = ModelConfig(num_layers=4, hidden_size=64, head_dim=16, num_query_groups=2, video_in_channels=8,
                      audio_in_channels=6, text_in_channels=12, params_dtype="float32", intermediate_factor=4,
                      mm_layers=[0, 3], mhc_config=MHCConfig(num_stream=4),
                      moe_config=MoEConfig(num_experts=4, top_k=2, route_scale=2.5, moe_layers=[1, 2],
                                           expert_intermediate_size=16, shared_expert_intermediate_size=16,
                                           modality_specific_expert_intermediate_size=16, num_heads=2))
    cfg.num_heads_q = cfg.hidden_size // cfg.head_dim
    cfg.num_heads_kv = cfg.num_query_groups
    model = P.Transformer(cfg).float()
    model.load_state_dict(load_file(os.path.join(args.dir, "preview", "model.safetensors")), strict=True)
    model.eval()
    dp = Magi2DataProxy(DataProxyConfig(time_channel_dim=16))
    sampler = Magi2PreviewSampler(model, dp, "cpu", torch.float32)
    first = {}

    def forward(model_input):
        reset_cp()
        mi = dp.process_input(model_input)
        o = model(*mi)
        if not first:
            first["coords"] = flat(mi[1])
            first["out"] = flat(o)
        return dp.process_output(o)

    sampler.forward = forward
    vs, as_ = FlowUniPCMultistepScheduler(), FlowUniPCMultistepScheduler()
    vs.set_timesteps(3, device="cpu", shift=7.0)
    as_.set_timesteps(3, device="cpu", shift=7.0)
    si = SamplerInput(
        video_t_list=vs.timesteps, audio_t_list=as_.timesteps,
        latent=inp["video"][None], audio_latent=inp["audio"][None],
        txt_feat=inp["text"][None], null_txt_feat=inp["null"][None],
        ref_audio_feat=torch.zeros(1, 0, 6), ref_video_feat=None,
        video_scheduler=vs, audio_scheduler=as_,
        cfg_config=CFGConfig(video_txt_guidance_scale=5.0, audio_txt_guidance_scale=7.0, use_ref_for_uncond=True),
        ref_image_feat=inp["image"][None, None, :, None], ref_image_feat_len=torch.tensor([[[2, 2]]]),
        ref_image_special_token_embedding=inp["token"][None, None],
    )
    lat, aud = sampler.sample(si)
    out["preview"] = {"coords": first["coords"], "first_out": first["out"], "latent": flat(lat), "audio": flat(aud)}

    # ---- refiner ----
    rcfg = Magi2RefinerModelConfig(num_layers=3, hidden_size=64, head_dim=16, num_query_groups=2, video_in_channels=8,
                                   audio_in_channels=6, text_in_channels=12, mm_layers=[0, 2], local_attn_layers=[0, 1, 2],
                                   enable_attn_gating=True, params_dtype="float32")
    rcfg.num_heads_q = rcfg.hidden_size // rcfg.head_dim
    rcfg.num_heads_kv = rcfg.num_query_groups
    refiner = R.Transformer(rcfg).float()
    refiner.load_state_dict(load_file(os.path.join(args.dir, "refiner", "model.safetensors")), strict=True)
    refiner.eval()
    rdp = Magi2RefinerDataProxy(Magi2RefinerDataProxyConfig(patch_size=1, attn_config={
        "mode": "window", "block_t_size": 2, "block_size": 2,
        "window": {"level": "block", "block_mode": "grid", "block_t_radius": 1, "block_h_radius": 1, "block_w_radius": 1}}))

    def rforward(x, txt):
        reset_cp()
        ei = types.SimpleNamespace(
            x_t=x[None], audio_x_t=torch.zeros(1, 0, 6), audio_feat_len=torch.tensor([0]),
            txt_feat=txt[None], txt_feat_len=torch.tensor([txt.shape[0]]),
            ref_audio_feat=torch.zeros(1, 0, 6), ref_audio_feat_len=torch.tensor([0]),
            ref_video_feat=torch.zeros_like(x[None]), ref_video_feat_len=torch.tensor([0]))
        mi = rdp.process_input(ei)
        o = refiner(*mi)
        restore = rdp.get_saved_data("token_restore_order")
        natural = o[restore.long()] if restore is not None else o
        v, _ = rdp.process_output(o)
        return natural, v[0]

    first_out, _ = rforward(inp["rnoise"], inp["text"])
    s = FlowUniPCMultistepScheduler()
    s.set_timesteps(2, device="cpu", shift=5.0)
    lat = inp["rnoise"][None]
    for t in s.timesteps:
        _, c = rforward(lat[0], inp["text"])
        _, u = rforward(lat[0], inp["null"])
        lat = s.step((u + 2.0 * (c - u))[None], t, lat, return_dict=False)[0]
    up = F.interpolate(inp["video"][None], size=(3, 4, 6), mode="trilinear", align_corners=True)[0]
    out["refiner"] = {"first_out": flat(first_out), "latent": flat(lat), "upscaled": flat(up)}
    with open(args.out, "w") as f:
        json.dump(out, f)
    print("wrote", args.out)

if __name__ == "__main__":
    main()
