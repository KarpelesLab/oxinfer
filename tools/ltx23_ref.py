"""LTX-2.3 reference dumps for examples/ltx_check.rs, from the release's ltx-core (CPU, float32;
github.com/Lightricks/LTX-2 at c3a7efb installed with `pip install -e packages/ltx-core`).
docs/ltx.md's LTX-2.3 verification table comes from these against `ltx_check`.

usage: python tools/ltx23_ref.py PART CKPT OUT [ARGS]
  (REF_STREAM=1: dit streams each block's weights; REF_LORA=FILE[:S]: a LoRA fused; REF_F64=1:
  float64 everywhere; REF_BF16W=1: bf16 linear weights upcast at use -- not exact for the
  transformer, whose modules cast some inputs to the weights' dtype: use REF_STREAM there; the
  Gemma 3 states of `text` are computed so and match float64 to float32 rounding)
  dit CKPT OUT [BLOCKS]          two transformer blocks (and the STG / isolated passes)
  conn CKPT GEMMA OUT            the text connectors (EmbeddingsProcessor.create_embeddings)
  text CKPT GEMMA OUT PROMPT     Gemma 3 hidden states, features and connectors of a prompt
  feat CKPT GEMMA OUT            `text`'s features and connectors from its saved states
  vae CKPT OUT                   video VAE decoder (3 x 4 x 6 latents) and encoder (an image)
  audio CKPT OUT                 audio decoder (20 latents) and the vocoder with BWE
  up UPSAMPLER CKPT OUT T H W    a latent upsampler with the checkpoint's VAE statistics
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
        model = stream_model(ckpt, md2)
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


def stream_model(ckpt: str, md: dict):
    """The transformer in float32 with each block's weights read just before it runs and dropped
    after (every block of a 46 GB checkpoint in a few GB): built on the meta device, the
    blocks' parameters materialized by forward hooks."""
    from ltx_core.model.transformer.model_configurator import LTXModelConfigurator

    with torch.device("meta"):
        model = LTXModelConfigurator.from_metadata(md)
    f = safe_open(ckpt, framework="pt")
    pre = "model.diffusion_model."

    def load(mod, prefix):
        for n, p in list(mod.named_parameters()):
            path, _, leaf = n.rpartition(".")
            owner = mod.get_submodule(path) if path else mod
            setattr(owner, leaf, torch.nn.Parameter(tensor(f, pre + prefix + n), requires_grad=False))

    def drop(mod):
        for n, p in list(mod.named_parameters()):
            path, _, leaf = n.rpartition(".")
            owner = mod.get_submodule(path) if path else mod
            setattr(owner, leaf, torch.nn.Parameter(torch.empty(p.shape, device="meta"), requires_grad=False))

    for name, child in model.named_children():
        if name != "transformer_blocks":
            load(child, name + ".")
    for n, p in list(model.named_parameters(recurse=False)):
        setattr(model, n, torch.nn.Parameter(tensor(f, pre + n), requires_grad=False))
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
        return Modality(
            latent=x,
            sigma=torch.tensor([sigma]),
            timesteps=TokenTimesteps(t),
            positions=pos,
            context=ctx,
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
        torch.float32,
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
        torch.float32,
    )
    vo, ao = model(v, a, iso)
    save(out, "vout_mod", vo)
    save(out, "aout_mod", ao)
    (out / "meta.json").write_text(
        json.dumps({"lt": lt, "lh": lh, "lw": lw, "na": na, "fps": fps, "sigma": sigma, "blocks": nb})
    )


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


if __name__ == "__main__":
    part = sys.argv[1]
    torch.set_num_threads(int(os.environ.get("REF_THREADS", "16")))
    if part == "dit":
        dit(sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 2)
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
    else:
        raise SystemExit(__doc__)
