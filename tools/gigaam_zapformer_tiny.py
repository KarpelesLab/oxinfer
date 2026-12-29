#!/usr/bin/env python3
# Builds two tiny random Zapformer checkpoints (GigaAM-v4's layout: SiLU, a middle stack without
# convolution modules; GigaAM-Multilingual-v2's: the "swish" activations, convolution modules
# everywhere, query and value heads of different widths, the language FiLM and late fusion)
# with the reference's own modules (gigaam/encoder.py `ZapformerEncoder`, gigaam/language.py)
# from github.com/salute-developers/GigaAM at 323ca69, and records their outputs on fixed
# random features: full context, chunked (`chunk_size` 4 and 8 through `_forward_batch`) and
# streamed in uneven pieces (`state=`, then `final=True`), for `src/gigaam/zapformer_tests.rs`.
#
# Every parameter is replaced by seeded noise (the reference zero-initializes the FiLM, the
# fusion's output and the convolution mean weights, which would test nothing). The window is
# 8 frames instead of 32 and the left context 8, so that the short input crosses it.
#
# usage: GIGAAM_REF=~/oxinfer-work/ref/GigaAM python3 tools/gigaam_zapformer_tiny.py tests/data/gigaam_zap
# Writes OUT/{v4,ml}_tiny.json (the config sections), OUT/{v4,ml}_tiny.safetensors (the weights
# with the HF checkpoints' `model.` names) and OUT/{v4,ml}_ref.safetensors (input and outputs).
import json, os, sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.expanduser(os.environ.get("GIGAAM_REF", "~/oxinfer-work/ref/GigaAM")))
from gigaam.encoder import ZapformerEncoder  # noqa: E402
from gigaam.language import LanguageEmbedding, LanguageFiLM, LanguageLateFusion  # noqa: E402

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
torch.set_num_threads(1)

WINDOW = [[-1, -1], [8, 0], [8, 0], [8, 0]]
LEFT = 8
FRAMES = 147  # feature frames: 37 encoder frames, odd (the middle stack pads one)
PIECES = [5, 17, 1, 40, 33, 2, 30]  # feature frames per stream call (sum 128), then the rest

configs = {
    "v4": dict(
        in_channels=16, frontend_channels="4,8,8", downsampling_factor="1,2,1",
        encoder_dim="16,24,16", num_encoder_layers="2,2,2", num_heads="2,3,2",
        query_head_dim="8,8,8", value_head_dim="8,8,8", feedforward_multiple="2,2,2",
        conv_params="5,0,5", causal_frontend=True, chunk_size=[-1, 4, 8, 16],
        window_size=WINDOW, dual_mode=True, activation="SiLU", max_seq_len=200,
    ),
    "ml": dict(
        in_channels=16, frontend_channels="4,8,8", downsampling_factor="1,2,1",
        encoder_dim="16,24,16", num_encoder_layers="3,2,3", num_heads="2,2,2",
        query_head_dim="8,8,8", value_head_dim="6,10,6", feedforward_multiple="2,3,2",
        conv_params="5,3,5", causal_frontend=True, chunk_size=[-1, 4, 8, 16],
        window_size=WINDOW, dual_mode=True, max_seq_len=200,
    ),
}
language = {
    "default_tag": None, "embedding_dim": 6, "num_slots": 8, "init": "normal",
    "languages": ["ru", "en", "kk", "de"],
    "film": {"enabled": True, "every_n": 2, "layers": None, "placement": "every_n"},
    "late_fusion": {"activation": "relu", "dropout": 0.0, "enabled": True, "fusion": "mlp", "hidden": 12},
    "unknown_policy": "raise",
}
TAG = "ru-en"


def randomize(module, gen):
    for name, p in module.named_parameters():
        if "rope_bank" in name:
            continue
        with torch.no_grad():
            n = torch.randn(p.shape, generator=gen)
            if name.endswith("residual_scales"):
                p.copy_(p + 0.2 * n)
            elif name.endswith(("input_scale", "norm.weight", "in_norm.weight")):
                p.copy_(1.0 + 0.2 * n)
            elif name.endswith("out_norm.scale"):
                p.copy_(0.5 + 0.1 * n)
            elif name.endswith("out_norm.eps"):
                p.copy_(0.1 + 0.05 * n.abs())
            elif p.ndim >= 2:
                fan_in = p[0].numel()
                p.copy_(n * (1.5 / fan_in**0.5))
            else:
                p.copy_(0.3 * n)


for name, cfg in configs.items():
    gen = torch.Generator().manual_seed(1234 + len(name))
    enc = ZapformerEncoder(**cfg).eval()
    state = {"encoder." + k: v for k, v in enc.state_dict().items()}
    modules = {"encoder": enc}
    lang = fusion = None
    if name == "ml":
        lang = LanguageEmbedding(language)
        enc.language_film = LanguageFiLM(enc.layer_dims, language["embedding_dim"], language["film"])
        fusion = LanguageLateFusion(enc.feat_out, language["embedding_dim"], language["late_fusion"])
        modules.update(language_embedding=lang, language_fusion=fusion)
    for m in modules.values():
        randomize(m, gen)
    state = {}
    for prefix, m in modules.items():
        for k, v in m.state_dict().items():
            state[f"model.{prefix}.{k}"] = v.detach().clone().contiguous()
    save_file(state, f"{out}/{name}_tiny.safetensors")
    section = {"encoder": cfg}
    if name == "ml":
        section["language_conditioning"] = language
    section["streaming"] = {"contexts": [{"future_context_ms": 160 * c // 4, "left_context": LEFT} for c in (4, 8, 16)]}
    json.dump(section, open(f"{out}/{name}_tiny.json", "w"), indent=1)

    feats = torch.randn(1, cfg["in_channels"], FRAMES, generator=gen)
    lengths = torch.tensor([FRAMES])
    kw = {}
    emb = None
    if lang is not None:
        emb = lang(TAG, 1)
        kw["lang_embedding"] = emb

    def finish(x):
        return fusion(x, emb) if fusion is not None else x

    ref = {"features": feats[0].T.contiguous()}  # [frames, mels]
    with torch.inference_mode():
        full, flen = enc(feats, lengths, **kw)
        ref["full"] = finish(full)[0].T.contiguous()
        # A shorter valid length inside the padded batch row.
        part, plen = enc(feats, torch.tensor([FRAMES - 22]), **kw)
        ref["full_valid125"] = finish(part)[0].T.contiguous()
        for chunk in (4, 8):
            x, _ = enc(feats, lengths, chunk_size=chunk, left_context=LEFT, **kw)
            ref[f"chunked{chunk}"] = finish(x)[0].T.contiguous()
            st = enc.create_stream_state(chunk, LEFT)
            outs, counts, start = [], [], 0
            for n in PIECES + [FRAMES]:
                piece = feats[:, :, start : start + n]
                start += piece.shape[-1]
                last = start >= FRAMES
                y, ylen, st = enc(piece, torch.tensor([piece.shape[-1]]), state=st, final=last, **kw)
                outs.append(finish(y)[0].T)
                counts.append(int(y.shape[-1]))
                if last:
                    break
            ref[f"stream{chunk}"] = torch.cat(outs).contiguous()
            ref[f"stream{chunk}_counts"] = torch.tensor(counts, dtype=torch.int64)
    if emb is not None:
        ref["embedding"] = emb[0].contiguous()
    save_file({k: v.contiguous() for k, v in ref.items()}, f"{out}/{name}_ref.safetensors")
    print(name, {k: tuple(v.shape) for k, v in ref.items()}, "full len", int(flen[0]))
