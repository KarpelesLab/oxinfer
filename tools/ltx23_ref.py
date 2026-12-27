"""LTX-2.3 reference dumps for examples/ltx_check.rs, from the release's ltx-core (CPU, float32;
github.com/Lightricks/LTX-2 at c3a7efb installed with `pip install -e packages/ltx-core`).
docs/ltx.md's LTX-2.3 verification table comes from these against `ltx_check`.

usage: python tools/ltx23_ref.py PART CKPT OUT [ARGS]
  (REF_CTX=DIR: pipe's contexts from oxinfer's dump; REF_F64_STAGE=N[,M]: pipe's stages N, M in float64; REF_LOAD=DIR: pipe's upsampled latents from DIR;
  REF_JITTER=EPS: pipe's upsampled latents times 1 +- EPS; REF_STREAM=1: dit streams each block's weights; REF_LORA=FILE[:S]: a LoRA fused; REF_F64=1:
  float64 everywhere; REF_BF16W=1: bf16 linear weights upcast at use -- not exact for the
  transformer, whose modules cast some inputs to the weights' dtype: use REF_STREAM there; the
  Gemma 3 states of `text` are computed so and match float64 to float32 rounding)
  dit CKPT OUT [BLOCKS]          two transformer blocks (and the STG / isolated passes)
  tinycfg TINY REAL OUT          oxinfer's tiny transformer file with REAL's config resized to it
  ditmask CKPT OUT               the transformer over a clip with IC-LoRA's conditioning items and
                                 the attention mask their wrappers build (`ltx_check dit` reads it)
  conn CKPT GEMMA OUT            the text connectors (EmbeddingsProcessor.create_embeddings)
  text CKPT GEMMA OUT PROMPT     Gemma 3 hidden states, features and connectors of a prompt
  feat CKPT GEMMA OUT            `text`'s features and connectors from its saved states
  vae CKPT OUT                   video VAE decoder (3 x 4 x 6 latents) and encoder (an image)
  audio CKPT OUT                 audio decoder (20 latents) and the vocoder with BWE
  up UPSAMPLER CKPT OUT T H W    a latent upsampler with the checkpoint's VAE statistics
  pipe KIND CKPT GEMMA UPSAMPLER OUT NOISE PROMPT WxH FRAMES SEED [IMAGE|LORA] [STEPS]
                                 the release's own pipeline classes (KIND distilled: DistilledPipeline,
                                 t2v, or i2v with IMAGE at frame 0, crf 0; dev: TI2VidTwoStagesPipeline
                                 with LORA as the distilled LoRA at strength 1, STEPS guided steps; ic:
                                 ICLoraPipeline, EXTRA LORA,REFERENCE (REF_STAGE2, REF_TILE, REF_ATTN,
                                 REF_MASK, REF_AUDIO, REF_NO_REFINE); dubit: DubItPipeline, EXTRA
                                 LORA,VIDEO) in
                                 float32: the transformer streamed block by block (`stream_model`, the
                                 LoRAs fused per block in float32), Gemma 3 on bf16 weights upcast at
                                 use; the noise read from NOISE/noise_{seed}.f32 in draw order (as
                                 oxinfer's `--noise files:NOISE`); the states written as
                                 OXINFER_LTX_DUMP writes oxinfer's (ctx_*, stage1_*, upsampled_video,
                                 stage2_*, pixels, waveform)
  cmp OURS REF                   oxinfer's OXINFER_LTX_DUMP folder against `pipe`'s: rel L2 of each
                                 state, PSNR of the frames (8-bit, as written), SNR of the soundtrack
"""

import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

torch.manual_seed(0)
torch.set_grad_enabled(False)
# (oneDNN's aarch64 JIT fails on the vocoder's long depthwise convolutions on macOS.)
torch.backends.mkldnn.enabled = os.environ.get("REF_MKLDNN") == "1"
# REF_F64=1: every tensor in float64 (how far float32 rounding moves the reference itself).
DT = torch.float64 if os.environ.get("REF_F64") == "1" else torch.float32
try:
    # On macOS ltx-core picks Apple's `mps-sdpa` attention (MPS only): torch's SDPA on the CPU.
    import ltx_core.model.transformer.attention as _attention

    _attention._mps_sdpa_opt = None
except ImportError:
    pass


def save(out: Path, name: str, t: torch.Tensor) -> None:
    out.mkdir(parents=True, exist_ok=True)
    t.detach().to(torch.float32).contiguous().cpu().numpy().tofile(out / f"{name}.f32")


def metadata(ckpt: str) -> dict:
    with safe_open(ckpt, framework="pt") as f:
        md = f.metadata() or {}
    return {k: (json.loads(v) if k == "config" else v) for k, v in md.items()}


def build(configurator, paths, sd_ops=()):
    from ltx_core.loader.simple_builder import SimpleBuilder

    return SimpleBuilder(configurator, tuple(Path(p) for p in paths), tuple(sd_ops)).build(
        device=torch.device("cpu"), dtype=DT
    ).eval()


E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])


def unblock(ws: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """The inverse of comfy_kitchen's ``to_blocked`` (cuBLAS's 128 x 4 tiles of E4M3 scales)."""
    rp, cp = (rows + 127) // 128 * 128, (cols + 3) // 4 * 4
    nrb, ncb = rp // 128, cp // 4
    t = ws.flatten()[: rp * cp].view(nrb * ncb, 32, 4, 4).transpose(1, 2).reshape(nrb, ncb, 128, 4)
    return t.permute(0, 2, 1, 3).reshape(rp, cp)[:rows, :cols]


def tensor(f, k: str) -> torch.Tensor:
    """A weight dequantized as the checkpoint stores it: FP8 times its scalar ``weight_scale``,
    NVFP4 (E2M1 pairs, high nibble first; E4M3 scales per 16 in cuBLAS's tiled order; times
    ``weight_scale_2``), else as it is."""
    t = f.get_tensor(k)
    base = k[: -len(".weight")] if k.endswith(".weight") else None
    keys = set(f.keys())
    if t.dtype == torch.float8_e4m3fn and base and f"{base}.weight_scale" in keys:
        return t.float() * f.get_tensor(f"{base}.weight_scale").float()
    if t.dtype == torch.uint8 and base and f"{base}.weight_scale_2" in keys:
        rows, half = t.shape
        codes = torch.stack([t >> 4, t & 15], -1).reshape(rows, 2 * half).long()
        vals = E2M1[codes]
        s = unblock(f.get_tensor(f"{base}.weight_scale").view(torch.uint8).view(torch.float8_e4m3fn), rows, 2 * half // 16)
        return (vals.view(rows, -1, 16) * s.float()[..., None]).reshape(rows, -1) * f.get_tensor(f"{base}.weight_scale_2").float()
    return t.float()


def dit(ckpt: str, out: Path, nb: int) -> None:
    from ltx_core.components.patchifiers import AudioPatchifier, VideoLatentPatchifier
    from ltx_core.guidance.perturbations import (
        BatchedPerturbationConfig,
        Perturbation,
        PerturbationConfig,
        PerturbationType,
    )
    from ltx_core.model.transformer.modality import Modality, TokenTimesteps
    from ltx_core.model.transformer.model_configurator import LTXModelConfigurator
    from ltx_core.tools import AudioLatentTools, VideoLatentTools
    from ltx_core.types import AudioLatentShape, VideoLatentShape

    import types

    import torch.nn.functional as F

    md = metadata(ckpt)
    md2 = copy.deepcopy(md)
    md2["config"]["transformer"]["num_layers"] = nb
    # REF_BF16W=1 (bf16 files, many blocks): the linear layers' weights kept bf16 and upcast at
    # use (exact), everything else float32.
    bf16w = os.environ.get("REF_BF16W") == "1"
    if os.environ.get("REF_STREAM") == "1":
        # (REF_LORA=FILE[:S] fused per block as `pipe` does.)
        lf, _, st = os.environ.get("REF_LORA", "").partition(":")
        model = stream_model(ckpt, md2, [(lf, float(st or 1.0))] if lf else [])
        return dit_run(model, out, nb)
    if bf16w:
        torch.set_default_dtype(torch.bfloat16)
    model = LTXModelConfigurator.from_metadata(md2)
    torch.set_default_dtype(torch.float32)
    if not bf16w:
        model = model.to(torch.float32)
    want = model.state_dict()
    lins = {f"{n}.weight" for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    with safe_open(ckpt, framework="pt") as f:
        for k in f.keys():
            if not k.startswith("model.diffusion_model."):
                continue
            n = k[len("model.diffusion_model.") :]
            if n in want:
                t = f.get_tensor(k) if bf16w and n in lins else tensor(f, k)
                want[n].copy_(t)
                want[n] = None
    missing = [k for k, v in want.items() if v is not None]
    print("missing", missing[:10], len(missing))
    # REF_LORA=FILE[:STRENGTH]: the LoRA fused as `LoRAFuser` does (`W += strength B A`).
    if os.environ.get("REF_LORA"):
        lf, _, st = os.environ["REF_LORA"].partition(":")
        st = float(st or 1.0)
        params = dict(model.named_parameters())
        fused = 0
        with safe_open(lf, framework="pt") as f:
            keys = set(f.keys())
            for k in keys:
                if not k.endswith(".lora_A.weight"):
                    continue
                mod = k[len("diffusion_model.") : -len(".lora_A.weight")]
                w = params.get(f"{mod}.weight")
                if w is None:
                    continue
                a_ = f.get_tensor(k).float()
                b_ = f.get_tensor(k.replace("lora_A", "lora_B")).float()
                w.data = (w.data.float() + st * (b_ @ a_)).to(w.dtype)
                fused += 1
        print("fused", fused)
    if bf16w:

        def lin(self, x):
            return F.linear(x, self.weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))

        for m in model.modules():
            if isinstance(m, torch.nn.Linear):
                m.forward = types.MethodType(lin, m)
                if m.bias is not None:
                    m.bias.data = m.bias.data.float()
            else:
                for p in m.parameters(recurse=False):
                    p.data = p.data.float()
                for bn, b in list(m.named_buffers(recurse=False)):
                    if b.is_floating_point():
                        setattr(m, bn, b.float())
    model.eval()
    dit_run(model, out, nb)


def stream_model(ckpt: str, md: dict, loras=(), dt=None):
    """The transformer in float32 with each block's weights read just before it runs and dropped
    after (every block of a 46 GB checkpoint in a few GB): built on the meta device, the
    blocks' parameters materialized by forward hooks. The checkpoint (and each LoRA of `loras`,
    `(path, strength)` pairs, fused in float32 as `LoRAFuser` does: `W += strength B A`) is opened
    for each block and closed after, so that its mapped pages do not stay in the resident set."""
    from ltx_core.model.transformer.model_configurator import LTXModelConfigurator

    DT = dt or globals()["DT"]
    with torch.device("meta"):
        model = LTXModelConfigurator.from_metadata(md)
    pre = "model.diffusion_model."

    def load(mod, prefix):
        with safe_open(ckpt, framework="pt") as f:
            ws = {n: tensor(f, pre + prefix + n).to(DT) for n, _ in mod.named_parameters()}
        for lf, st in loras:
            with safe_open(lf, framework="pt") as g:
                keys = set(g.keys())
                for n, w in ws.items():
                    # (The full name: a direct Linear child's own parameter is just `weight`.)
                    full = prefix + n
                    if not full.endswith(".weight"):
                        continue
                    a = f"diffusion_model.{full[: -len('.weight')]}.lora_A.weight"
                    if a in keys:
                        b = g.get_tensor(a.replace("lora_A", "lora_B")).to(DT)
                        ws[n] = w + st * (b @ g.get_tensor(a).to(DT))
        for n, w in ws.items():
            path, _, leaf = n.rpartition(".")
            owner = mod.get_submodule(path) if path else mod
            setattr(owner, leaf, torch.nn.Parameter(w, requires_grad=False))

    def drop(mod):
        for n, p in list(mod.named_parameters()):
            path, _, leaf = n.rpartition(".")
            owner = mod.get_submodule(path) if path else mod
            setattr(owner, leaf, torch.nn.Parameter(torch.empty(p.shape, device="meta"), requires_grad=False))

    for name, child in model.named_children():
        if name != "transformer_blocks":
            load(child, name + ".")
    with safe_open(ckpt, framework="pt") as f:
        for n, p in list(model.named_parameters(recurse=False)):
            setattr(model, n, torch.nn.Parameter(tensor(f, pre + n).to(DT), requires_grad=False))
    for i, b in enumerate(model.transformer_blocks):
        b.register_forward_pre_hook(lambda m, a, i=i: load(m, f"transformer_blocks.{i}."))
        b.register_forward_hook(lambda m, a, o: drop(m))
    return model.eval()


def dit_run(model, out: Path, nb: int) -> None:
    from ltx_core.components.patchifiers import AudioPatchifier, VideoLatentPatchifier
    from ltx_core.guidance.perturbations import (
        BatchedPerturbationConfig,
        Perturbation,
        PerturbationConfig,
        PerturbationType,
    )
    from ltx_core.model.transformer.modality import Modality, TokenTimesteps
    from ltx_core.tools import AudioLatentTools, VideoLatentTools
    from ltx_core.types import AudioLatentShape, VideoLatentShape

    lt, lh, lw, na, fps, sigma = 2, 4, 6, 10, 24.0, 0.8
    vtools = VideoLatentTools(VideoLatentPatchifier(patch_size=1), VideoLatentShape(1, 128, lt, lh, lw), fps)
    vs = vtools.create_initial_state("cpu", torch.float32)
    atools = AudioLatentTools(AudioPatchifier(patch_size=1), AudioLatentShape(1, 8, na, 16))
    as_ = atools.create_initial_state("cpu", torch.float32)
    nv = lt * lh * lw
    vx = torch.randn(1, nv, 128)
    ax = torch.randn(1, na, 128)
    vctx = torch.randn(1, 1024, 4096)
    actx = torch.randn(1, 1024, 2048)
    # i2v-style: the first latent frame clean (timestep 0), the rest at sigma.
    vt = torch.full((1, nv), sigma)
    vt[:, : lh * lw] = 0.0
    at = torch.full((1, na), sigma)

    def mod(x, t, pos, ctx, kf):
        # (REF_F64=1: the inputs in float64 too; the dumps stay the float32 values.)
        return Modality(
            latent=x.to(DT),
            sigma=torch.tensor([sigma], dtype=DT),
            timesteps=TokenTimesteps(t.to(DT)),
            positions=pos,
            context=ctx.to(DT),
            keyframes_mask=kf,
        )

    v = mod(vx, vt, vs.positions, vctx, vs.keyframes_mask)
    a = mod(ax, at, as_.positions, actx, None)
    vo, ao = model(v, a, None)
    save(out, "vx", vx)
    save(out, "ax", ax)
    save(out, "vctx", vctx)
    save(out, "actx", actx)
    save(out, "vt", vt)
    save(out, "at", at)
    save(out, "vpos", vs.positions[0].mean(-1).T)
    save(out, "apos", as_.positions[0].mean(-1).T)
    save(out, "vout", vo)
    save(out, "aout", ao)
    ptb = BatchedPerturbationConfig(
        [
            PerturbationConfig(
                [
                    Perturbation(PerturbationType.SKIP_VIDEO_SELF_ATTN, [1]),
                    Perturbation(PerturbationType.SKIP_AUDIO_SELF_ATTN, [0]),
                ]
            )
        ],
        nb,
        "cpu",
        DT,
    )
    vo, ao = model(v, a, ptb)
    save(out, "vout_ptb", vo)
    save(out, "aout_ptb", ao)
    iso = BatchedPerturbationConfig(
        [
            PerturbationConfig(
                [
                    Perturbation(PerturbationType.SKIP_A2V_CROSS_ATTN, None),
                    Perturbation(PerturbationType.SKIP_V2A_CROSS_ATTN, None),
                ]
            )
        ],
        nb,
        "cpu",
        DT,
    )
    vo, ao = model(v, a, iso)
    save(out, "vout_mod", vo)
    save(out, "aout_mod", ao)
    (out / "meta.json").write_text(
        json.dumps({"lt": lt, "lh": lh, "lw": lw, "na": na, "fps": fps, "sigma": sigma, "blocks": nb})
    )


def tiny_config(tiny: str, real: str, out: str) -> None:
    """`tiny` (oxinfer's `ltx::tiny` transformer: 2 blocks) with the transformer config of the real
    checkpoint `real` (LTX-2.3's: gated attention, cross-attention AdaLN, ...) resized to it, as
    `out`: the reference builds its own model from that file."""
    from safetensors.torch import save_file

    rc = metadata(real)["config"]
    with safe_open(tiny, framework="pt") as f:
        tc = json.loads(f.metadata()["config"])["transformer"]
        ts = {k: f.get_tensor(k) for k in f.keys()}
    c = copy.deepcopy(rc)
    for k in ("num_layers", "num_attention_heads", "attention_head_dim", "audio_num_attention_heads",
              "audio_attention_head_dim", "in_channels", "out_channels", "audio_in_channels", "audio_out_channels",
              "cross_attention_dim", "audio_cross_attention_dim", "connector_num_layers", "connector_num_attention_heads",
              "connector_attention_head_dim", "audio_connector_num_attention_heads", "audio_connector_attention_head_dim",
              "connector_num_learnable_registers"):
        if k in tc:
            c["transformer"][k] = tc[k]
    c["transformer"]["caption_channels"] = tc["cross_attention_dim"]
    save_file(ts, out, metadata={"config": json.dumps(c), "model_version": "2.3.0"})


def dit_mask(ckpt: str, out: Path) -> None:
    """The transformer (all its blocks, float32) over a clip's rows with IC-LoRA's conditioning
    items appended through the reference's own classes: a keyframe guide (no mask), a reference
    at half the size wrapped in `ConditioningItemAttentionStrengthWrapper` with a per-row mask
    (zeros among it), a second reference without a mask after it; the self-attention mask the
    wrappers build (`modality.attention_mask`). Dumps the rows, timesteps, positions (middles),
    contexts, outputs, and the items (`mask_items.json`) oxinfer builds its mask from."""
    from ltx_core.components.patchifiers import AudioPatchifier, VideoLatentPatchifier
    from ltx_core.conditioning import ConditioningItemAttentionStrengthWrapper, VideoConditionByReferenceLatent
    from ltx_core.conditioning.types.keyframe_cond import VideoConditionByKeyframeIndex
    from ltx_core.model.transformer.modality import Modality, TokenTimesteps
    from ltx_core.tools import AudioLatentTools, VideoLatentTools
    from ltx_core.types import AudioLatentShape, VideoLatentShape

    md = metadata(ckpt)
    tc = md["config"]["transformer"]
    model = stream_model(ckpt, md)
    ch, ach = tc["in_channels"], tc["audio_in_channels"]
    d, ad = tc["cross_attention_dim"], tc["audio_cross_attention_dim"]
    lt, lh, lw, na, fps, sigma = 2, 4, 6, 10, 24.0, 0.8
    vtools = VideoLatentTools(VideoLatentPatchifier(patch_size=1), VideoLatentShape(1, ch, lt, lh, lw), fps)
    vs = vtools.create_initial_state("cpu", torch.float32)
    nclip = lt * lh * lw
    items = []
    kf = VideoConditionByKeyframeIndex(torch.randn(1, ch, 1, lh, lw), frame_idx=9, strength=1.0)
    vs = kf.apply_to(vs, vtools)
    items.append([lh * lw, None])
    ref = torch.randn(1, ch, lt, lh // 2, lw // 2)
    nref = lt * (lh // 2) * (lw // 2)
    w = torch.rand(1, nref)
    w[0, ::5] = 0.0
    vs = ConditioningItemAttentionStrengthWrapper(VideoConditionByReferenceLatent(ref, downscale_factor=2, strength=1.0),
                                                 attention_mask=w).apply_to(vs, vtools)
    items.append([nref, w[0].tolist()])
    ref2 = torch.randn(1, ch, 1, lh // 2, lw // 2)
    vs = VideoConditionByReferenceLatent(ref2, downscale_factor=2, strength=0.7).apply_to(vs, vtools)
    items.append([(lh // 2) * (lw // 2), None])
    nv = vs.latent.shape[1]
    vx = torch.randn(1, nv, ch)
    vt = sigma * vs.denoise_mask.tensor[..., 0]
    atools = AudioLatentTools(AudioPatchifier(patch_size=1), AudioLatentShape(1, ach // 16, na, 16))
    as_ = atools.create_initial_state("cpu", torch.float32)
    ax = torch.randn(1, na, ach)
    at = torch.full((1, na), sigma)
    vctx, actx = torch.randn(1, 64, d), torch.randn(1, 64, ad)
    v = Modality(latent=vx, sigma=torch.tensor([sigma]), timesteps=TokenTimesteps(vt), positions=vs.positions,
                 context=vctx, attention_mask=vs.attention_mask)
    a = Modality(latent=ax, sigma=torch.tensor([sigma]), timesteps=TokenTimesteps(at), positions=as_.positions, context=actx)
    vo, ao = model(v, a, None)
    vo0, _ = model(replace_mod(v, attention_mask=None), a, None)
    for n, t in (("vx", vx), ("ax", ax), ("vctx", vctx), ("actx", actx), ("vt", vt), ("at", at),
                 ("vpos", vs.positions[0].mean(-1).T), ("apos", as_.positions[0].mean(-1).T), ("vout", vo), ("aout", ao),
                 ("vout_nomask", vo0), ("attn_mask", vs.attention_mask)):
        save(out, n, t)
    (out / "mask_items.json").write_text(json.dumps(items))
    # REF_TILE=HxW: the same pass through `TiledDiffusionModel` (windows of H x W pixels, half of
    # each side shared, rounded down to 32) over `X0Model`: the denoised rows.
    if os.environ.get("REF_TILE"):
        from ltx_core.model.transformer import X0Model
        from ltx_pipelines.utils.tiled_diffusion import FixedSizeSpatialTiling, TiledDiffusionModel

        th, tw = map(int, os.environ["REF_TILE"].split("x"))
        tiling = FixedSizeSpatialTiling(height=th, width=tw, height_overlap=int(th * 0.5) // 32 * 32,
                                        width_overlap=int(tw * 0.5) // 32 * 32)
        tiled = TiledDiffusionModel(X0Model(model), video_tools=vtools, tiling=tiling)
        vd, ad = tiled(v, a, None)
        save(out, "vx0_tiled", vd)
        save(out, "ax0_tiled", ad)
        print("tiles", len(tiled.tiles))
        # Each item's grid and scale (oxinfer's pixel boxes of its rows).
        (out / "tile.json").write_text(json.dumps({"tile": [th, tw], "grids": [[-9, lh, lw, 1], [lt, lh // 2, lw // 2, 2],
                                                                                [1, lh // 2, lw // 2, 2]]}))
    (out / "meta.json").write_text(json.dumps({"lt": lt, "lh": lh, "lw": lw, "na": na, "fps": fps, "sigma": sigma,
                                              "blocks": tc["num_layers"], "rows": nv, "clip": nclip}))


def replace_mod(m, **k):
    import dataclasses

    return dataclasses.replace(m, **k)


def processor(ckpt: str, gemma: str):
    from ltx_core.text_encoders.gemma.encoders.encoder_configurator import (
        EMBEDDINGS_PROCESSOR_KEY_OPS,
        EmbeddingsProcessorConfigurator,
    )

    return build(EmbeddingsProcessorConfigurator.with_gemma_model_path(gemma), [ckpt], [EMBEDDINGS_PROCESSOR_KEY_OPS])


def conn(ckpt: str, gemma: str, out: Path) -> None:
    from ltx_core.text_encoders.gemma.embeddings_processor import convert_to_additive_mask

    proc = processor(ckpt, gemma)
    n = 20
    vf = torch.randn(1, n, 4096)
    af = torch.randn(1, n, 2048)
    # Left-padded as the tokenizer pads, the valid rows last.
    vpad = torch.cat([torch.zeros(1, 1024 - n, 4096), vf], 1)
    apad = torch.cat([torch.zeros(1, 1024 - n, 2048), af], 1)
    mask = torch.cat([torch.zeros(1, 1024 - n), torch.ones(1, n)], 1).long()
    v, a, _ = proc.create_embeddings(vpad.to(DT), apad.to(DT), convert_to_additive_mask(mask, DT))
    save(out, "vfeat", vf)
    save(out, "afeat", af)
    save(out, "vconn", v)
    save(out, "aconn", a)


def text(ckpt: str, gemma: str, out: Path, prompt: str) -> None:
    from ltx_core.loader.simple_builder import SimpleBuilder
    from ltx_core.text_encoders.gemma.encoders.encoder_configurator import (
        GemmaTextEncoderConfigurator,
        get_gemma_ops,
    )
    from ltx_core.text_encoders.gemma.gemma_assets import resolve_gemma_weight_paths

    import types

    import torch.nn.functional as F

    sd_ops, module_ops = get_gemma_ops(gemma)
    # bf16 weights kept bf16 (half the memory), every product in float32: the linear layers'
    # weights upcast at use (exact), everything else float32.
    enc = SimpleBuilder(
        GemmaTextEncoderConfigurator.with_gemma_model_path(gemma),
        tuple(Path(p) for p in resolve_gemma_weight_paths(gemma)),
        (sd_ops,),
        module_ops,
    ).build(device=torch.device("cpu"), dtype=torch.bfloat16).eval()

    def lin(self, x):
        return F.linear(x, self.weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))

    for m in enc.model.modules():
        if isinstance(m, torch.nn.Linear):
            m.forward = types.MethodType(lin, m)
        else:
            for n, p in list(m.named_parameters(recurse=False)):
                p.data = p.data.float()
            for n, b in list(m.named_buffers(recurse=False)):
                if b.is_floating_point():
                    setattr(m, n, b.float())
    ((hs, mask),) = enc.encode([prompt])
    n = int(mask.sum())
    ids = enc.tokenizer.tokenize_with_weights(prompt)["gemma"]
    ids = [int(t) for t, w in ids if int(w) == 1]
    out.mkdir(parents=True, exist_ok=True)
    np.array(ids, dtype=np.int32).tofile(out / "ids.i32")
    (out / "prompt.txt").write_text(prompt)
    for i, h in enumerate(hs):
        save(out, f"hs{i}", h[0, -n:])
    del enc
    torch.save({"hs": hs, "mask": mask}, out / "states.pt")
    (out / "meta.json").write_text(json.dumps({"tokens": n, "states": len(hs)}))
    if Path(ckpt).is_file():
        feat(ckpt, gemma, out)


def feat(ckpt: str, gemma: str, out: Path) -> None:
    """The feature extractor and the connectors over `text`'s saved hidden states."""
    st = torch.load(out / "states.pt")
    hs, mask = tuple(h.to(DT) for h in st["hs"]), st["mask"]
    n = int(mask.sum())
    proc = processor(ckpt, gemma)
    vfe, afe = proc.feature_extractor(hs, mask, "left")
    save(out, "vfeat", vfe[0, -n:])
    save(out, "afeat", afe[0, -n:])
    o = proc.process_hidden_states(hs, mask, "left")
    save(out, "vconn", o.video_encoding)
    save(out, "aconn", o.audio_encoding)


def vae(ckpt: str, out: Path) -> None:
    from ltx_core.model.video_vae.model_configurator import (
        VAE_DECODER_COMFY_KEYS_FILTER,
        VAE_ENCODER_COMFY_KEYS_FILTER,
        VideoDecoderConfigurator,
        VideoEncoderConfigurator,
    )

    dec = build(VideoDecoderConfigurator, [ckpt], [VAE_DECODER_COMFY_KEYS_FILTER])
    t, h, w = 3, 4, 6
    lat = torch.randn(1, 128, t, h, w)
    px = dec(lat)
    save(out, "lat", lat)
    save(out, "px", px)
    enc = build(VideoEncoderConfigurator, [ckpt], [VAE_ENCODER_COMFY_KEYS_FILTER])
    ih, iw = 128, 192
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, ih), torch.linspace(-1, 1, iw), indexing="ij")
    img = torch.stack([torch.sin(3 * xx + yy), torch.cos(2 * yy - xx), xx * yy], 0)[None, :, None]
    img = (img + 0.05 * torch.randn_like(img)).clamp(-1, 1)
    z = enc(img)
    save(out, "img", img)
    save(out, "z", z)
    (out / "meta.json").write_text(json.dumps({"t": t, "h": h, "w": w, "ih": ih, "iw": iw}))


def audio(ckpt: str, out: Path) -> None:
    from ltx_core.model.audio_vae.model_configurator import (
        AUDIO_VAE_DECODER_COMFY_KEYS_FILTER,
        VOCODER_COMFY_KEYS_FILTER,
        AudioDecoderConfigurator,
        VocoderConfigurator,
    )

    dec = build(AudioDecoderConfigurator, [ckpt], [AUDIO_VAE_DECODER_COMFY_KEYS_FILTER])
    voc = build(VocoderConfigurator, [ckpt], [VOCODER_COMFY_KEYS_FILTER])
    na = 20
    lat = torch.randn(1, 8, na, 16)
    mel = dec(lat)
    wave = voc(mel)
    save(out, "rows", lat.permute(0, 2, 1, 3).reshape(na, 128))
    save(out, "mel", mel)
    save(out, "wave", wave)
    (out / "meta.json").write_text(json.dumps({"na": na, "mel": list(mel.shape), "wave": list(wave.shape)}))


def up(upsampler: str, ckpt: str, out: Path, t: int, h: int, w: int) -> None:
    from ltx_core.model.upsampler.model import upsample_video
    from ltx_core.model.upsampler.model_configurator import LatentUpsamplerConfigurator
    from ltx_core.model.video_vae.model_configurator import VAE_ENCODER_COMFY_KEYS_FILTER, VideoEncoderConfigurator

    enc = build(VideoEncoderConfigurator, [ckpt], [VAE_ENCODER_COMFY_KEYS_FILTER])
    ups = build(LatentUpsamplerConfigurator, [upsampler])
    lat = torch.randn(1, 128, t, h, w)
    y = upsample_video(lat, enc, ups)
    save(out, "lat", lat)
    save(out, "out", y)
    (out / "meta.json").write_text(json.dumps({"t": t, "h": h, "w": w, "out": list(y.shape)}))


def bf16_upcast(model) -> None:
    """Linear layers keep their bf16 weights, upcast at use (exact); everything else float32."""
    import types

    import torch.nn.functional as F

    def lin(self, x):
        return F.linear(x, self.weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))

    for m in model.modules():
        if isinstance(m, torch.nn.Linear):
            m.forward = types.MethodType(lin, m)
        else:
            for n, p in list(m.named_parameters(recurse=False)):
                p.data = p.data.float()
            for n, b in list(m.named_buffers(recurse=False)):
                if b.is_floating_point():
                    setattr(m, n, b.float())


def pipe(kind: str, ckpt: str, gemma: str, upsampler: str, out: Path, noise: Path, prompt: str, size: str,
         frames: int, seed: int, extra: str | None, steps: int) -> None:
    import contextlib

    from ltx_core.components import noisers
    from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps
    from ltx_core.model.transformer import X0Model
    from ltx_core.loader.simple_builder import SimpleBuilder
    from ltx_pipelines.utils.blocks import AudioDecoder, DiffusionStage, PromptEncoder, VideoDecoder, VideoUpsampler
    from ltx_pipelines.utils.model_paths import ModelPaths

    # The pipelines' bfloat16 (their latents, contexts and builders) as float32: a stand-in for
    # `torch` in every ltx_pipelines module.
    class F32Torch:
        def __getattr__(self, k):
            return torch.float32 if k == "bfloat16" else getattr(torch, k)

    import ltx_pipelines.distilled  # noqa: F401  (imported first: every module below patched)
    import ltx_pipelines.dubit  # noqa: F401
    import ltx_pipelines.ic_lora  # noqa: F401
    import ltx_pipelines.ti2vid_two_stages  # noqa: F401

    for name, mod in list(sys.modules.items()):
        if name.startswith("ltx_pipelines") and getattr(mod, "torch", None) is torch:
            mod.torch = F32Torch()

    # The noise from the files, each generator from the start of its seed's file.
    drawn: dict[int, int] = {}

    def sample(self, latent_state):
        s = self.generator.initial_seed()
        vals = np.fromfile(noise / f"noise_{s}.f32", dtype=np.float32)
        n = latent_state.latent.numel()
        at = drawn.get(id(self.generator), 0)
        assert at + n <= len(vals), f"noise_{s}.f32: {len(vals)} values, {at + n} drawn"
        drawn[id(self.generator)] = at + n
        return torch.from_numpy(vals[at : at + n].copy()).view(latent_state.latent.shape).to(latent_state.latent.dtype)

    noisers.GaussianNoiser._sample_noise = sample

    def build_text_encoder(self):
        return_ = self._text_encoder_builder.build(device=self._device, dtype=torch.bfloat16).eval()
        bf16_upcast(return_.model if hasattr(return_, "model") else return_)
        return return_

    PromptEncoder._build_text_encoder = build_text_encoder
    md = metadata(ckpt)

    @contextlib.contextmanager
    def transformer_ctx(self, **kwargs):
        b = self._transformer_builder
        loras = [(str(r.paths[0]), float(r.strength)) for r in b.loras if r.strength]
        print("transformer: LoRAs", loras, flush=True)
        if loras:
            with safe_open(loras[0][0], framework="pt") as g:
                n = sum(1 for k in g.keys() if k.endswith(".lora_A.weight"))
            print("transformer: LoRA pairs in the first file", n, flush=True)
        # REF_F64_STAGE=N: stage N's transformer and its denoising loop in float64.
        f64 = str(calls[0] + 1) in os.environ.get("REF_F64_STAGE", "").split(",")
        vm = stream_model(ckpt, md, loras, torch.float64 if f64 else None)
        # REF_DUMP_CALL=STAGE:CALL: that transformer call's inputs and velocities written to
        # OUT/call_STAGE_CALL in `ltx_check dit`'s layout (positions and both sigmas in the dump).
        # (A comma list dumps several calls: 2:1,2:2,2:3.)
        dcs = [c for c in os.environ.get("REF_DUMP_CALL", "").split(",") if c.split(":")[0] == str(calls[0] + 1)]
        if dcs:
            wants, seen = {int(c.split(":")[1]): c for c in dcs}, [0]
            fwd = vm.forward

            def dump_forward(video, audio, perturbations=None, *a, **k):
                r = fwd(video, audio, perturbations, *a, **k)
                seen[0] += 1
                if seen[0] in wants:
                    d = out / f"call_{wants[seen[0]].replace(':', '_')}"
                    for n, t in (("vx", video.latent), ("ax", audio.latent), ("vctx", video.context), ("actx", audio.context),
                                 ("vt", video.timesteps.per_token()), ("at", audio.timesteps.per_token()),
                                 ("vpos", video.positions[0].mean(-1).T), ("apos", audio.positions[0].mean(-1).T),
                                 ("vout", r[0]), ("aout", r[1])):
                        save(d, n, t)
                    (d / "meta.json").write_text(json.dumps({"vsigma": float(video.sigma.flatten()[0]), "asigma": float(audio.sigma.flatten()[0]),
                                                             "positions": "dump", "perturbed": perturbations is not None,
                                                             "blocks": md["config"]["transformer"]["num_layers"]}))
                    print("dumped", d, flush=True)
                return r

            vm.forward = dump_forward
        yield X0Model(vm).eval()

    DiffusionStage._transformer_ctx = transformer_ctx
    import dataclasses

    import ltx_pipelines.utils.blocks.diffusion_stage as _ds
    from ltx_core.types import DenoiseMask

    loop_call = _ds.euler_denoising_loop

    def loop(*args, **kw):
        if str(calls[0] + 1) not in os.environ.get("REF_F64_STAGE", "").split(","):
            return loop_call(*args, **kw)
        print(f"stage {calls[0] + 1}: float64", flush=True)
        names = ["sigmas", "video_state", "audio_state", "transformer", "denoiser", "v_context", "a_context"]
        kw = {**dict(zip(names, args)), **kw}

        def cast(st, dt):
            if st is None:
                return None
            m = st.denoise_mask
            mask = DenoiseMask(m.tensor.to(dt), None if m.values is None else m.values.to(dt), m.zero_index)
            return dataclasses.replace(st, latent=st.latent.to(dt), clean_latent=st.clean_latent.to(dt), denoise_mask=mask)

        d = torch.float64
        kw["sigmas"] = kw["sigmas"].to(d)
        for k in ("video_state", "audio_state"):
            kw[k] = cast(kw.get(k), d)
        for k in ("v_context", "a_context"):
            if kw.get(k) is not None:
                kw[k] = kw[k].to(d)
        r = loop_call(**kw)
        return type(r)(cast(r.video, torch.float32), cast(r.audio, torch.float32))

    _ds.euler_denoising_loop = loop

    def rows_v(x):
        return x[0].permute(1, 2, 3, 0).reshape(-1, x.shape[1])

    def rows_a(x):
        return x[0].permute(1, 0, 2).reshape(x.shape[2], -1)

    calls = [0]
    stage_call = DiffusionStage.__call__

    def stage(self, *a, **k):
        r = stage_call(self, *a, **k)
        calls[0] += 1
        i = calls[0]
        if r.video is not None:
            save(out, f"stage{i}_video", rows_v(r.video.latent))
        if r.audio is not None:
            save(out, f"stage{i}_audio", rows_a(r.audio.latent))
        print(f"stage {i} done", flush=True)
        return r

    DiffusionStage.__call__ = stage
    up_call = VideoUpsampler.__call__

    def up(self, latent):
        y = up_call(self, latent)
        # REF_LOAD=DIR: the upsampled latents from DIR/upsampled_video.f32 (rows), as oxinfer's
        # OXINFER_LTX_LOAD: the second stage from the same input.
        if os.environ.get("REF_LOAD"):
            f = Path(os.environ["REF_LOAD"]) / "upsampled_video.f32"
            v = torch.from_numpy(np.fromfile(f, dtype=np.float32).copy())
            b, c, t, h, w = y.shape
            y = v.view(t, h, w, c).permute(3, 0, 1, 2)[None].to(y.dtype).contiguous()
            print(f"upsampled latents from {f}", flush=True)
        # REF_JITTER=EPS: the upsampled latents times 1 +- EPS (alternating), the reference's own
        # sensitivity.
        if os.environ.get("REF_JITTER"):
            e = float(os.environ["REF_JITTER"])
            r = rows_v(y).clone()
            sign = torch.ones(r.numel())
            sign[1::2] = -1
            r = (r.flatten() * (1 + e * sign)).view(r.shape)
            b, c, t, h, w = y.shape
            y = r.view(t, h, w, c).permute(3, 0, 1, 2)[None].to(y.dtype).contiguous()
        save(out, "upsampled_video", rows_v(y))
        return y

    VideoUpsampler.__call__ = up
    pe_call = PromptEncoder.__call__

    def pe(self, prompts, **k):
        r = pe_call(self, prompts, **k)
        save(out, "ctx_video", r[0].video_encoding[0])
        save(out, "ctx_audio", r[0].audio_encoding[0])
        print("text done", flush=True)
        return r

    # REF_CTX=DIR: the contexts oxinfer dumped (`ctx_video` / `ctx_audio`, the negative prompt's
    # `ctx_neg_*`; OXINFER_LTX_FEATURES' random features through its connectors) in place of the
    # text encoder's.
    if os.environ.get("REF_CTX"):
        from types import SimpleNamespace

        cd = Path(os.environ["REF_CTX"])

        def pe_files(self, prompts, **k):
            outs = []
            for i, _ in enumerate(prompts):
                tag = "ctx" if i == 0 else "ctx_neg"
                v = torch.from_numpy(np.fromfile(cd / f"{tag}_video.f32", dtype=np.float32)).view(1, -1, 4096)
                a = torch.from_numpy(np.fromfile(cd / f"{tag}_audio.f32", dtype=np.float32)).view(1, -1, 2048)
                outs.append(SimpleNamespace(video_encoding=v, audio_encoding=a, attention_mask=None))
            save(out, "ctx_video", outs[0].video_encoding[0])
            save(out, "ctx_audio", outs[0].audio_encoding[0])
            print("contexts from", cd, flush=True)
            return outs

        PromptEncoder.__call__ = pe_files
    else:
        PromptEncoder.__call__ = pe
    vd_call = VideoDecoder.__call__

    def vd(self, latent, *a, **k):
        chunks = list(vd_call(self, latent, *a, **k))
        px = torch.cat(chunks, 0) if len(chunks) > 1 else chunks[0]
        info = {"shape": list(px.shape), "dtype": str(px.dtype), "min": float(px.float().min()), "max": float(px.float().max())}
        print("pixels", info, flush=True)
        save(out, "pixels", px.float())
        (out / "pixels.json").write_text(json.dumps(info))
        return iter(chunks)

    VideoDecoder.__call__ = vd
    ad_call = AudioDecoder.__call__

    def ad(self, latent):
        a = ad_call(self, latent)
        print("waveform", tuple(a.waveform.shape), a.sampling_rate, flush=True)
        save(out, "waveform", a.waveform.float())
        return a

    AudioDecoder.__call__ = ad

    w, h = map(int, size.split("x"))
    paths = ModelPaths.from_monolith(ckpt, gemma)
    from ltx_pipelines.utils.types import ImageConditioningInput

    images = [ImageConditioningInput.at(extra, 0, 1.0, crf=0)] if kind == "distilled" and extra else []
    if kind == "ic":
        # IC-LoRA: EXTRA is LORA,REFERENCE (a video file, or frames as an ffmpeg pattern such as
        # dir/%03d.png: the same pixels as oxinfer's folder of frames).
        from ltx_pipelines.ic_lora import ICLoraPipeline

        # REF_STAGE2=1: --stage-2-ic-lora; REF_TILE=HxW: --tile (windows of H x W pixels);
        # REF_ATTN=S: the conditioning attention strength; REF_MASK=FILE: the mask video
        # (`_load_mask_video` at half the size, times REF_ATTN); REF_AUDIO=FILE: the source audio
        # (REF_NO_REFINE=1: --no-refine-audio).
        from ltx_pipelines.ic_lora import _load_mask_video, resolve_ic_lora_stages
        from ltx_pipelines.utils.media_io import AudioInput

        lf, ref = extra.split(",", 1)
        lora = [LoraPathStrengthAndSDOps(lf, 1.0, LTXV_LORA_COMFY_RENAMING_MAP)]
        env = os.environ.get
        tile = env("REF_TILE")
        th, tw = map(int, tile.split("x")) if tile else (None, None)
        stages = resolve_ic_lora_stages(height=h, width=w, tile=bool(tile), tile_height=th, tile_width=tw,
                                        stage_2_ic_lora=env("REF_STAGE2") == "1")
        pl = ICLoraPipeline(paths, upsampler, lora, device=torch.device("cpu"), stages=stages)
        attn = float(env("REF_ATTN", "1"))
        mask = _load_mask_video(env("REF_MASK"), h // 2, w // 2, frames) if env("REF_MASK") else None
        audio = AudioInput(Path(env("REF_AUDIO")), 0.0) if env("REF_AUDIO") else None
        o = pl(prompt, seed, h, w, frames, 24.0, [], [(ref, 1.0)], tiling_config=None,
               conditioning_attention_strength=attn, conditioning_attention_mask=mask, audio=audio,
               refine_audio=env("REF_NO_REFINE") != "1")
    elif kind == "dubit":
        # DubIt with EXTRA LORA,VIDEO (the video with its soundtrack; any IC-LoRA stands in for
        # DubIt's own to check the pipeline).
        import ltx_pipelines.dubit as dubit_mod
        from ltx_pipelines.dubit import DubItPipeline

        lf, ref = extra.split(",", 1)
        # REF_VIDEO_DUMP=DIR (`ltx_check videoin VIDEO DIR`): the video's frames and soundtrack as
        # oxinfer decodes them, in place of PyAV's decode (the same input in both programs).
        if os.environ.get("REF_VIDEO_DUMP"):
            from ltx_core.types import Audio, VideoPixelShape

            vd = Path(os.environ["REF_VIDEO_DUMP"])
            vm = json.loads((vd / "meta.json").read_text())
            vframes = np.fromfile(vd / "frames.u8", dtype=np.uint8).reshape(vm["frames"], vm["height"], vm["width"], 3)
            wave = np.fromfile(vd / "audio.f32", dtype=np.float32).reshape(vm["channels"], -1)

            class Frames:
                def __init__(self, path, device):
                    pass

                def take(self, start, count):
                    return iter(torch.from_numpy(vframes[i].copy())[None] for i in range(start, min(start + count, len(vframes))))

                def close(self):
                    pass

            dubit_mod.SequentialVideoFrameSource = Frames
            dubit_mod.get_videostream_metadata = lambda path, fps=None: VideoPixelShape(
                batch=1, frames=vm["frames"], height=vm["height"], width=vm["width"], fps=vm["fps"])
            dubit_mod.decode_audio_from_file = lambda path, device, *a, **k: Audio(
                waveform=torch.from_numpy(wave.copy())[None], sampling_rate=vm["rate"])
        pl = DubItPipeline(paths, upsampler, LoraPathStrengthAndSDOps(lf, 1.0, LTXV_LORA_COMFY_RENAMING_MAP),
                           device=torch.device("cpu"))
        o = pl(prompt, seed, h, w, [], ref, 1.0, tiling_config=None)
    elif kind == "distilled":
        from ltx_pipelines.distilled import DistilledPipeline

        pl = DistilledPipeline(paths, upsampler, [], device=torch.device("cpu"))
        o = pl(prompt, seed, h, w, 24.0, images, num_frames=frames, tiling_config=None)
    else:
        from ltx_pipelines.ti2vid_two_stages import TI2VidTwoStagesPipeline
        from ltx_pipelines.utils.constants import DEFAULT_NEGATIVE_PROMPT, LTX_2_3_PARAMS

        # REF_LORA_STRENGTH: the distilled LoRA's strength (default 1).
        st = float(os.environ.get("REF_LORA_STRENGTH", "1"))
        lora = [LoraPathStrengthAndSDOps(extra, st, LTXV_LORA_COMFY_RENAMING_MAP)]
        pl = TI2VidTwoStagesPipeline(paths, lora, upsampler, [], device=torch.device("cpu"))
        o = pl(prompt, DEFAULT_NEGATIVE_PROMPT, seed, h, w, 24.0, steps, LTX_2_3_PARAMS.video_guider_params,
               LTX_2_3_PARAMS.audio_guider_params, [], num_frames=frames, tiling_config=None)
    for k in ("video", "frames"):
        v = getattr(o, k, None)
        if isinstance(v, torch.Tensor):
            print("output", k, tuple(v.shape), v.dtype, flush=True)
    (out / "meta.json").write_text(json.dumps({"kind": kind, "prompt": prompt, "size": size, "frames": frames,
                                              "seed": seed, "steps": steps, "extra": extra}))


def cmp(ours: Path, ref: Path) -> None:
    def rd(d, n):
        f = d / f"{n}.f32"
        return np.fromfile(f, dtype=np.float32) if f.exists() else None

    for n in ("ctx_video", "ctx_audio", "stage1_video", "stage1_audio", "upsampled_video", "stage2_video", "stage2_audio"):
        a, b = rd(ours, n), rd(ref, n)
        if a is None or b is None:
            print(f"{n}: missing ({'ours' if a is None else 'ref'})")
            continue
        if a.size != b.size and n.startswith("ctx"):
            # The context's valid (last) rows against the reference's left-padded ones.
            w = 4096 if n == "ctx_video" else 2048
            k = min(a.size, b.size) // w
            a, b = a[-k * w :], b[-k * w :]
        if a.size != b.size:
            print(f"{n}: {a.size} values vs {b.size}")
            continue
        print(f"{n}: rel L2 {np.linalg.norm(a - b) / np.linalg.norm(b):.2e}")
    a, b = rd(ours, "pixels"), rd(ref, "pixels")
    if a is not None and b is not None and a.size == b.size:
        # oxinfer's frames are [t, h, w, 3] in [-1, 1]; the reference's decoder's as `pipe` saved
        # them (meta.json's `pixels` shape), mapped the same way.
        meta = json.loads((ref / "pixels.json").read_text()) if (ref / "pixels.json").exists() else {}
        shp, lo = meta.get("shape"), meta.get("min", -1.0)
        if shp and len(shp) == 4 and shp[-1] != 3:
            b = b.reshape(shp).transpose(1, 2, 3, 0) if shp[0] == 3 else b.reshape(shp).transpose(0, 2, 3, 1)
            b = b.reshape(-1)
        if lo >= 0 and meta.get("max", 1) > 1.5:
            b = b / 127.5 - 1.0
        elif lo >= 0:
            b = b * 2 - 1
        q = lambda v: np.round(np.clip((v + 1) / 2, 0, 1) * 255)
        mse = np.mean((q(a) - q(b)) ** 2)
        print(f"pixels: rel L2 {np.linalg.norm(a - b) / np.linalg.norm(b):.2e}, PSNR {10 * np.log10(255**2 / max(mse, 1e-12)):.1f} dB")
    elif a is not None or b is not None:
        print(f"pixels: {None if a is None else a.size} vs {None if b is None else b.size}")
    a, b = rd(ours, "waveform"), rd(ref, "waveform")
    if a is not None and b is not None:
        k = min(a.size, b.size)
        if a.size != b.size:
            print(f"waveform: {a.size} vs {b.size} samples, the first {k} compared")
        a, b = a[:k], b[:k]
        print(f"waveform: rel L2 {np.linalg.norm(a - b) / np.linalg.norm(b):.2e}, SNR {10 * np.log10(np.sum(b**2) / max(np.sum((a - b) ** 2), 1e-30)):.1f} dB")


if __name__ == "__main__":
    part = sys.argv[1]
    torch.set_num_threads(int(os.environ.get("REF_THREADS", "16")))
    if part == "dit":
        dit(sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 2)
    elif part == "tinycfg":
        tiny_config(sys.argv[2], sys.argv[3], sys.argv[4])
    elif part == "ditmask":
        dit_mask(sys.argv[2], Path(sys.argv[3]))
    elif part == "conn":
        conn(sys.argv[2], sys.argv[3], Path(sys.argv[4]))
    elif part == "text":
        text(sys.argv[2], sys.argv[3], Path(sys.argv[4]), sys.argv[5])
    elif part == "feat":
        feat(sys.argv[2], sys.argv[3], Path(sys.argv[4]))
    elif part == "vae":
        vae(sys.argv[2], Path(sys.argv[3]))
    elif part == "audio":
        audio(sys.argv[2], Path(sys.argv[3]))
    elif part == "up":
        up(sys.argv[2], sys.argv[3], Path(sys.argv[4]), *map(int, sys.argv[5:8]))
    elif part == "cmp":
        cmp(Path(sys.argv[2]), Path(sys.argv[3]))
    elif part == "pipe":
        a = sys.argv[2:]
        torch.set_grad_enabled(False)
        with torch.inference_mode():
            pipe(a[0], a[1], a[2], a[3], Path(a[4]), Path(a[5]), a[6], a[7], int(a[8]), int(a[9]),
                 a[10] if len(a) > 10 and a[10] else None, int(a[11]) if len(a) > 11 else 30)
    else:
        raise SystemExit(__doc__)
