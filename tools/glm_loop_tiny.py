"""Tiny random GLM-5.4 (`glm_loop`) checkpoint + transformers reference outputs, every feature of
the text model on: a prelude, a looped region run `loop_cycles` times (later cycles attend to
cycle 0's selected keys and to their own keys within `loop_swa_window`, in one softmax), the
learned damp gates between cycles, a coda; MLA with interleaved RoPE, the per-token DSA indexer
with "shared" layers in every region (a small `index_topk`, so most queries are sparse), dense
and MoE layers.

usage: glm_loop_tiny.py OUT_DIR [--len N] [--gen N] [--seed S] [--cycles K] [--window W]
                        [--topk K] [--mtp] [--vision] [--bf16]
                        [--tokenizer RELEASE_DIR [--chat CONVERSATION.json]]

--mtp adds an MTP layer (`layers.{n}`: `enorm`, `hnorm`, `eh_proj`, a decoder layer with an
indexer, `shared_head.norm`) and writes `mtp_logits` [len, vocab]: the DeepSeek-V3.2 predictor
(vLLM's `GlmLoopMTP`) run over the prompt, row `i` from the target's pre-norm hidden state at
`i` and the embedding of token `i + 1` (row `len - 1` from the first greedy token), position 0's
embedding zeroed, as one uncached pass. transformers does not run it; this script does, from its
modules.
--vision keeps the vision tower and writes an image's reference (`image_*`, `mm_*`; see below);
--img-h / --img-w / --min-tokens / --max-tokens set the image and the processor's budget;
--video (with --vision) adds an 11-frame clip at 4 fps (`video_*`; --frames N).
--bf16 runs the reference in bfloat16 (the damp gates' RMS epsilon is then bf16's).

Writes OUT_DIR/model (save_pretrained: the release's names, `loop_region_gate_1_{i}` for the
damp gates, one module per expert) and OUT_DIR/ref.safetensors: `ids` (I64), `logits` [len,
vocab] (one uncached forward), `hidden` [effective layers, len, hidden] (the residual stream
after each executed layer), `gen` (I64, greedy tokens) and `decode_logits` [gen, vocab] (after
feeding each of them through the cache). Needs transformers with `glm_loop` (5.28; float32,
CPU, eager attention).
"""
import os, sys
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

out = sys.argv[1]
a = sys.argv[2:]
arg = lambda f, d: type(d)(a[a.index(f) + 1]) if f in a else d
plen, gen, seed = arg("--len", 150), arg("--gen", 16), arg("--seed", 0)
cycles, window, topk = arg("--cycles", 2), arg("--window", 8), arg("--topk", 24)
tokdir, chat = arg("--tokenizer", ""), arg("--chat", "")
mtp, vision, bf16 = "--mtp" in a, "--vision" in a, "--bf16" in a
torch.manual_seed(seed)
V, PAD, EOS = (154880, 154820, [154820, 154827, 154829]) if tokdir else (512, 0, [1, 2])

from transformers.models.glm_loop.configuration_glm_loop import GlmLoopConfig
from transformers.models.glm_loop.modeling_glm_loop import GlmLoopForConditionalGeneration

prelude, loop, coda = 2, 3, 2
n = prelude + loop + coda
# Full indexers at 0, 2 (the loop's first), 5 (the coda's first); the others share.
itypes = ["full", "shared", "full", "shared", "shared", "full", "shared"]
text = dict(
    vocab_size=V,
    hidden_size=64,
    intermediate_size=96,
    moe_intermediate_size=32,
    num_hidden_layers=n,
    num_attention_heads=4,
    num_key_value_heads=4,
    n_shared_experts=1,
    n_routed_experts=8,
    num_experts_per_tok=3,
    routed_scaling_factor=2.5,
    kv_lora_rank=24,
    q_lora_rank=32,
    qk_rope_head_dim=8,
    qk_nope_head_dim=16,
    v_head_dim=16,
    index_topk=topk,
    index_head_dim=16,
    # (16 heads: a query rarely has keys of score exactly 0 (all heads negative), whose order
    # among themselves torch.topk leaves open.)
    index_n_heads=16,
    first_k_dense_replace=1,
    mlp_layer_types=["dense"] + ["sparse"] * (n - 1),
    indexer_types=itypes,
    loop_prelude_layers=prelude,
    loop_layers=loop,
    loop_cycles=cycles,
    loop_coda_layers=coda,
    loop_swa_window=window,
    num_nextn_predict_layers=1 if mtp else 0,
    rms_norm_eps=1e-5,
    pad_token_id=PAD,
    eos_token_id=EOS,
    initializer_range=0.08,
    max_position_embeddings=4096,
    rope_parameters={"rope_type": "default", "rope_theta": 8000000.0, "mrope_section": [1, 2, 1]},
)
vis = dict(depth=2, hidden_size=32, num_heads=2, intermediate_size=48, out_hidden_size=64,
           projection_intermediate_size=80, patch_size=14, image_size=56, spatial_merge_size=2,
           temporal_patch_size=2, rms_norm_eps=1e-5)
cfg = GlmLoopConfig(text_config=text, vision_config=vis, image_token_id=V - 2, video_token_id=V - 1,
                    image_start_token_id=V - 4, image_end_token_id=V - 3, video_start_token_id=V - 6,
                    video_end_token_id=V - 5)
cfg._attn_implementation = "eager"
cfg.text_config._attn_implementation = "eager"
cfg.vision_config._attn_implementation = "eager"
m = GlmLoopForConditionalGeneration(cfg).float().eval()
lm = m.model.language_model

with torch.no_grad():
    for name, p in m.named_parameters():
        if name.endswith("norm.weight") or "layernorm" in name or name.endswith(("norm1.weight", "norm2.weight")):
            p.copy_(1.0 + torch.randn_like(p) * 0.2)
        elif name.endswith("norm.bias"):
            p.copy_(torch.randn_like(p) * 0.2)
        elif "visual" in name and p.dim() >= 2:
            # (Unit-gain matrices: transformers' 0.02 would leave the tower's attention flat.)
            p.copy_(torch.randn_like(p) * p[0].numel() ** -0.5)
        elif "visual" in name and name.endswith("bias"):
            p.copy_(torch.randn_like(p) * 0.1)
        elif "loop_damp_gates" in name:
            # Gates that differ by token: beta spans much of (0, 1).
            p.copy_(torch.randn_like(p) * (0.5 if name.endswith("weight") else 1.0))
    for name, b in m.named_buffers():
        if name.endswith("e_score_correction_bias"):
            b.copy_(torch.randn_like(b) * 0.1)
    for name, p in m.state_dict().items():
        if p.is_floating_point():
            p.copy_(p.to(torch.bfloat16).float())

# The MTP layer: transformers builds none; one more decoder layer (with an indexer) and the
# DeepSeek-V3.2 predictor's modules, saved as `layers.{n}`.
mtp_mod = None
if mtp:
    from transformers.models.glm_loop.modeling_glm_loop import GlmLoopDecoderLayer, GlmLoopRMSNorm
    import copy

    tc = copy.deepcopy(cfg.text_config)
    tc.indexer_types = itypes + ["full"]
    tc.mlp_layer_types = text["mlp_layer_types"] + ["sparse"]
    tc.num_hidden_layers = n + 1
    tc.loop_coda_layers = coda + 1
    torch.manual_seed(seed + 7)
    mtp_mod = torch.nn.Module()
    mtp_mod.layer = GlmLoopDecoderLayer(tc, n).float().eval()
    mtp_mod.enorm = GlmLoopRMSNorm(64, 1e-5)
    mtp_mod.hnorm = GlmLoopRMSNorm(64, 1e-5)
    mtp_mod.eh_proj = torch.nn.Linear(128, 64, bias=False)
    mtp_mod.head_norm = GlmLoopRMSNorm(64, 1e-5)
    with torch.no_grad():
        for name, p in mtp_mod.named_parameters():
            if "norm" in name and name.endswith("weight"):
                p.copy_(1.0 + torch.randn_like(p) * 0.2)
            elif name.endswith("norm.bias"):
                p.copy_(torch.randn_like(p) * 0.2)
            elif p.dim() >= 2:
                p.copy_(torch.randn_like(p) * 0.08)
            p.copy_(p.to(torch.bfloat16).float())
        b = mtp_mod.layer.mlp.gate.e_score_correction_bias
        b.copy_(torch.randn_like(b) * 0.1)
        for e in [mtp_mod.layer.mlp.experts.gate_up_proj, mtp_mod.layer.mlp.experts.down_proj]:
            e.copy_((torch.randn_like(e) * 0.08).to(torch.bfloat16).float())

if bf16:
    m = m.to(torch.bfloat16)
    if mtp_mod is not None:
        mtp_mod = mtp_mod.to(torch.bfloat16)
dt = torch.bfloat16 if bf16 else torch.float32

os.makedirs(out, exist_ok=True)
mdir = os.path.join(out, "model")
if not vision:
    del m.model.visual
m.save_pretrained(mdir)
if not vision:
    import json

    c = json.load(open(os.path.join(mdir, "config.json")))
    c.pop("vision_config", None)
    json.dump(c, open(os.path.join(mdir, "config.json"), "w"), indent=1)
if mtp:
    # Into its own shard, in the release's naming.
    from safetensors.torch import save_file as sf

    w = {}
    p = f"model.language_model.layers.{n}."
    for k, v in mtp_mod.layer.state_dict().items():
        if k.endswith("experts.gate_up_proj"):
            for e in range(v.shape[0]):
                g, u = v[e].chunk(2, dim=0)
                w[f"{p}mlp.experts.{e}.gate_proj.weight"] = g.contiguous()
                w[f"{p}mlp.experts.{e}.up_proj.weight"] = u.contiguous()
        elif k.endswith("experts.down_proj"):
            for e in range(v.shape[0]):
                w[f"{p}mlp.experts.{e}.down_proj.weight"] = v[e].contiguous()
        else:
            w[p + k] = v.contiguous()
    w[p + "enorm.weight"] = mtp_mod.enorm.weight.data
    w[p + "hnorm.weight"] = mtp_mod.hnorm.weight.data
    w[p + "eh_proj.weight"] = mtp_mod.eh_proj.weight.data
    w[p + "shared_head.norm.weight"] = mtp_mod.head_norm.weight.data
    # Into the checkpoint's own file (save_pretrained wrote one, without an index).
    from safetensors.torch import load_file as lf
    import json

    mp = os.path.join(mdir, "model.safetensors")
    allw = lf(mp)
    allw.update({k: v.contiguous() for k, v in w.items()})
    sf(allw, mp, metadata={"format": "pt"})
    c = json.load(open(os.path.join(mdir, "config.json")))
    c["text_config"]["num_nextn_predict_layers"] = 1
    json.dump(c, open(os.path.join(mdir, "config.json"), "w"), indent=1)

g = torch.Generator().manual_seed(seed + 1)
ids = torch.randint(8, V - 8, (1, plen), generator=g)
if tokdir:
    import json, shutil
    from transformers import AutoTokenizer

    for f in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]:
        shutil.copy(os.path.join(tokdir, f), mdir)
    json.dump({"eos_token_id": EOS, "pad_token_id": PAD}, open(os.path.join(mdir, "generation_config.json"), "w"))
    if chat:
        tk = AutoTokenizer.from_pretrained(mdir)
        conv = json.load(open(chat))
        text_ = tk.apply_chat_template(conv["messages"], tools=conv.get("tools"), add_generation_prompt=True, tokenize=False)
        ids = torch.tensor([tk(text_, add_special_tokens=False)["input_ids"]])
        open(os.path.join(out, "prompt.txt"), "w").write(text_)

res = {}
with torch.no_grad():
    o = m(ids, use_cache=False, output_hidden_states=True)
    full = o.logits[0].float()
    eff = prelude + cycles * loop + coda
    hidden = torch.stack([x[0] for x in o.hidden_states[-eff:]]).float()
    # The pre-norm hidden state after the last layer (what the MTP layer reads).
    pre = o.hidden_states[-1][0]
    o = m(ids, use_cache=True)
    cache = o.cache if hasattr(o, "cache") else o.past_key_values
    last = o.logits[0, -1].float()
    toks, rows = [], []
    for i in range(gen):
        t = int(last.argmax())
        toks.append(t)
        o = m(torch.tensor([[t]]), cache=cache, use_cache=True)
        cache = o.cache if hasattr(o, "cache") else o.past_key_values
        last = o.logits[0, -1].float()
        rows.append(last)
    if mtp:
        # vLLM's DeepseekV32 MTP: [enorm(embed(next)), hnorm(h)] -> eh_proj -> layer -> norm -> head.
        nxt = torch.cat([ids[0, 1:], torch.tensor([toks[0]])])
        e = lm.embed_tokens(nxt[None])
        pos = torch.arange(plen)
        e = torch.where((pos == 0)[None, :, None], torch.zeros_like(e), e)
        x = mtp_mod.eh_proj(torch.cat([mtp_mod.enorm(e), mtp_mod.hnorm(pre[None])], dim=-1))
        pe = lm.rotary_emb(x, pos[None])
        mask = torch.full((plen, plen), torch.finfo(dt).min, dtype=dt).triu(1)[None, None]
        y, _, _ = mtp_mod.layer(x, attention_mask=mask, position_embeddings=pe, position_ids=pos[None])
        res["mtp_logits"] = m.lm_head(mtp_mod.head_norm(y))[0].float().contiguous()
if vision:
    # An image (a deterministic pattern, `image_rgb` [h, w, 3] uint8) through the release's
    # image processor (torchvision backend) and the tower (`pixel_values`, `image_grid_thw`,
    # `image_features`), then in a prompt: `mm_ids` (text, `<|begin_of_image|>`, the image
    # tokens, `<|end_of_image|>`, text) and its logits `mm_logits` (MRoPE positions from the
    # processor's token types). The processor's settings are the release's (processor_config).
    import numpy as np
    from transformers.models.glm5_next.image_processing_glm5_next import Glm5NextImageProcessor

    hgt, wid = arg("--img-h", 100), arg("--img-w", 77)
    yy, xx = np.mgrid[0:hgt, 0:wid]
    img = np.stack([(xx * 3 + yy) % 256, (yy * 5) % 256, ((xx * yy) // 7) % 256], -1).astype(np.uint8)
    ip = Glm5NextImageProcessor(min_image_tokens=arg("--min-tokens", 16), max_image_tokens=arg("--max-tokens", 8000))
    import json

    # The release's processor_config.json with this budget.
    json.dump(
        {"image_processor": {"image_processor_type": "Glm5NextImageProcessor", "patch_size": 14, "merge_size": 2,
                             "temporal_patch_size": 2, "min_image_tokens": ip.min_image_tokens,
                             "max_image_tokens": ip.max_image_tokens, "image_mean": list(ip.image_mean),
                             "image_std": list(ip.image_std)},
         "processor_class": "Glm5NextProcessor"},
        open(os.path.join(mdir, "processor_config.json"), "w"),
    )
    px = ip(images=torch.from_numpy(img).permute(2, 0, 1), return_tensors="pt")
    with torch.no_grad():
        feats = m.model.get_image_features(px["pixel_values"].to(dt), px["image_grid_thw"]).pooler_output
        feats = torch.cat(list(feats)) if isinstance(feats, (list, tuple)) else feats
    nimg = feats.shape[0]
    pre_ids = ids[0, :20].tolist()
    post_ids = ids[0, 20:40].tolist()
    mm = pre_ids + [cfg.image_start_token_id] + [cfg.image_token_id] * nimg + [cfg.image_end_token_id] + post_ids
    tt = [0] * (len(pre_ids) + 1) + [1] * nimg + [0] * (1 + len(post_ids))
    with torch.no_grad():
        o = m(
            input_ids=torch.tensor([mm]),
            pixel_values=px["pixel_values"].to(dt),
            image_grid_thw=px["image_grid_thw"],
            mm_token_type_ids=torch.tensor([tt]),
            use_cache=False,
        )
    res.update(
        {
            "image_rgb": torch.from_numpy(img),
            "pixel_values": px["pixel_values"].float().contiguous(),
            "image_grid_thw": px["image_grid_thw"].to(torch.int64),
            "image_features": feats.float().contiguous(),
            "mm_ids": torch.tensor(mm, dtype=torch.int64),
            "mm_logits": o.logits[0].float().contiguous(),
        }
    )
    print("image", img.shape, "grid", px["image_grid_thw"].tolist(), "tokens", nimg)
if "--video" in a:
    # A clip (`video_rgb` [frames, h, w, 3] uint8 at `video_fps`) through the release's video
    # processor (frames sampled at 2 a second), the tower and a prompt: `video_ids` (text, the
    # processor's frames, each `<|begin_of_image|>`, its tokens, `<|end_of_image|>`, then its
    # time, between `<|begin_of_video|>` and `<|end_of_video|>`, text), `video_indices`,
    # `video_pixels`, `video_features`, `video_logits`.
    import numpy as np
    from transformers.models.glm5_next.video_processing_glm5_next import Glm5NextVideoProcessor
    from transformers.video_utils import VideoMetadata
    from transformers import AutoTokenizer

    nf, vfps, vh, vw = arg("--frames", 11), 4.0, 60, 90
    ff, yy, xx = np.mgrid[0:nf, 0:vh, 0:vw]
    vid = np.stack([(xx * 3 + ff * 20) % 256, (yy * 4 + ff * 7) % 256, ((xx + yy) * ff) % 256], -1).astype(np.uint8)
    vp = Glm5NextVideoProcessor(min_image_tokens=16, max_image_tokens=arg("--max-tokens", 8000))
    meta = VideoMetadata(total_num_frames=nf, fps=vfps, duration=nf / vfps)
    out_v = vp(videos=[torch.from_numpy(vid).permute(0, 3, 1, 2)], video_metadata=[meta], do_sample_frames=True,
               return_metadata=True, return_tensors="pt")
    md = out_v["video_metadata"][0]
    pv, vg = out_v["pixel_values_videos"], out_v["video_grid_thw"]
    with torch.no_grad():
        vf = m.model.get_video_features(pv.to(dt), vg).pooler_output
        vf = torch.cat(list(vf)) if isinstance(vf, (list, tuple)) else vf
    gt, gh, gw = vg[0].tolist()
    per = gh * gw // 4
    ts = md.timestamps[::2]
    # The template's markup and the processor's expansion, through a byte tokenizer-free path:
    # token ids of the timestamps' text are the prompt's own tokens here (random ids), so the
    # text is given as ids: each frame's time is two text tokens.
    frames = []
    for g in range(gt):
        frames += [cfg.image_start_token_id] + [cfg.image_token_id] * per + [cfg.image_end_token_id, 100 + g, 200 + g]
    vids = ids[0, :10].tolist() + [cfg.video_start_token_id] + frames + [cfg.video_end_token_id] + ids[0, 10:20].tolist()
    tt = []
    inside = False
    for t_ in vids:
        if t_ == cfg.video_start_token_id:
            inside = True
        if t_ == cfg.video_end_token_id:
            inside = False
        tt.append(2 if (t_ == cfg.image_token_id and inside) else 0)
    with torch.no_grad():
        o = m(input_ids=torch.tensor([vids]), pixel_values_videos=pv.to(dt), video_grid_thw=vg,
              mm_token_type_ids=torch.tensor([tt]), use_cache=False)
    res.update(
        {
            "video_rgb": torch.from_numpy(vid),
            "video_fps": torch.tensor([vfps], dtype=torch.float64),
            "video_indices": torch.tensor(list(md.frames_indices), dtype=torch.int64),
            "video_times": torch.tensor(ts, dtype=torch.float64),
            "video_pixels": pv.float().contiguous(),
            "video_grid_thw": vg.to(torch.int64),
            "video_features": vf.float().contiguous(),
            "video_ids": torch.tensor(vids, dtype=torch.int64),
            "video_logits": o.logits[0].float().contiguous(),
        }
    )
    print("video", vid.shape, "frames", list(md.frames_indices), "grid", vg.tolist(), "times", ts)
res.update(
    {
        "ids": ids[0].to(torch.int64),
        "logits": full.contiguous(),
        "hidden": hidden.contiguous(),
        "gen": torch.tensor(toks, dtype=torch.int64),
        "decode_logits": torch.stack(rows).contiguous(),
    }
)
save_file(res, os.path.join(out, "ref.safetensors"))
print("gen", toks)
if tokdir:
    open(os.path.join(out, "gen.txt"), "w").write(AutoTokenizer.from_pretrained(mdir).decode(toks))
