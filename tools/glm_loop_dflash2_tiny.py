"""Tiny random DFlash-2 draft of a tiny GLM-5.4 (Inferact/GLM-5.4-DFlash2's layout) + a reference
draft from vLLM's Speculators modules (`speculators.models.dflash2`: `DFlash2Backbone`,
`CandidateSelector`), run on the target features transformers computes.

usage: glm_loop_dflash2_tiny.py OUT_DIR [--aux 2,5,8,10] [--window W] [--block B] [--topk K]
                                [--seed S] [--anchor-at N]

OUT_DIR is `tools/glm_loop_tiny.py`'s (OUT_DIR/model, OUT_DIR/ref.safetensors). Writes
OUT_DIR/draft (config.json as the release writes it, model.safetensors in bf16 with the
release's names: `fc`, `hidden_norm`, `layers.*` with `attention_conv` / `mlp_conv`, `norm`,
`candidate_selector.*`; no embeddings and no head: the target's) and OUT_DIR/draft_ref.safetensors:

- `draft_feats` [n, len(aux) * hidden]: the target's residual stream entering each slot of
  `aux` (GLM-5.4's looped layers counted once per cycle; the slot count stands for the
  stream before the final norm) at the prompt's first n positions, captured by pre-hooks on
  the decoder layers (so a cycle's input is after the previous cycle's damp gate);
- `draft_anchor` (I64): the token at position n (the prompt's own, or the first greedy token
  when n is the prompt's length);
- `draft_cand` (I64) [B - 1, K], `draft_scores` [B - 1, K]: each mask row's candidates (its
  unary logits' top K, through the target's LM head) and their selector scores, the chain
  following each row's best; `draft_tokens` (I64) [B - 1]: that chain; `draft_logits`
  [B - 1, vocab]: the unary logits.

The block `[anchor, mask x (B - 1)]` sits at positions n..n+B-1; every row sees the context
positions less than `sliding_window` before its own (speculators' `create_anchor_block_mask_mod`
for a single anchor) and the whole block (`sliding_window_non_causal`). Float32, CPU.
"""
import json, os, sys
import torch
from safetensors.torch import load_file, save_file

out = sys.argv[1]
a = sys.argv[2:]
arg = lambda f, d: type(d)(a[a.index(f) + 1]) if f in a else d
aux = [int(x) for x in arg("--aux", "2,5,8,10").split(",")]
window, block, topk, seed = arg("--window", 32), arg("--block", 8), arg("--topk", 4), arg("--seed", 3)
torch.manual_seed(seed)
torch.set_grad_enabled(False)

from transformers.models.glm_loop.modeling_glm_loop import GlmLoopForConditionalGeneration
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from speculators.models.dflash2.backbone import DFlash2Backbone
from speculators.models.dflash2.model_definitions import CandidateSelector

mdir = os.path.join(out, "model")
m = GlmLoopForConditionalGeneration.from_pretrained(mdir, dtype=torch.float32, attn_implementation="eager").eval()
lm = m.model.language_model
tc = m.config.text_config
H, V = tc.hidden_size, tc.vocab_size
ref = load_file(os.path.join(out, "ref.safetensors"))
ids = ref["ids"]
n = arg("--anchor-at", len(ids))

# The target's residual stream entering every slot, and before the final norm.
streams = []
hooks = [l.register_forward_pre_hook(lambda mod, args: streams.append(args[0][0].clone())) for l in lm.layers]
hooks.append(lm.norm.register_forward_pre_hook(lambda mod, args: streams.append(args[0][0].clone())))
m(ids[None], use_cache=False)
for h in hooks:
    h.remove()
slots = tc.loop_prelude_layers + tc.loop_cycles * tc.loop_layers + tc.loop_coda_layers
assert len(streams) == slots + 1, (len(streams), slots)
assert max(aux) <= slots
feats = torch.cat([streams[i] for i in aux], dim=-1)[:n]
anchor = int(ids[n]) if n < len(ids) else int(ref["gen"][0])

# The draft: the release's config with tiny sizes.
heads, kv, hd, inter, layers = 4, 2, 16, 128, 2
mask_id = V - 7
tl = dict(
    architectures=["Qwen3ForCausalLM"], attention_bias=False, attention_dropout=0.0, head_dim=hd, hidden_act="silu",
    hidden_size=H, intermediate_size=inter, layer_types=["sliding_attention"] * layers, max_position_embeddings=4096,
    max_window_layers=28, model_type="qwen3", num_attention_heads=heads, num_hidden_layers=layers,
    num_key_value_heads=kv, rms_norm_eps=1e-5, rope_parameters={"rope_theta": 8000000.0, "rope_type": "default"},
    sliding_window=window, tie_word_embeddings=False, use_cache=True, use_sliding_window=True, vocab_size=V,
)
config = {
    "architectures": ["DFlash2DraftModel"], "auto_map": {"": "config.DFlash2SpeculatorConfig"},
    "aux_hidden_state_layer_ids": aux, "block_size": block, "conv_group_size": 16, "conv_kernel_size": 2,
    "draft_vocab_size": V, "dtype": "bfloat16", "mask_token_id": mask_id, "sample_from_anchor": False,
    "selector_rank": 16, "selector_top_k": topk, "sliding_window_non_causal": True,
    "speculators_config": {
        "algorithm": "dflash2", "default_proposal_method": "greedy",
        "proposal_methods": [{"accept_tolerance": 0.0, "proposal_type": "greedy", "speculative_tokens": block - 1,
                              "verifier_accept_k": 1}],
        "verifier": {"architectures": ["GlmLoopForConditionalGeneration"], "name_or_path": "tiny"},
    },
    "speculators_model_type": "dflash2", "speculators_version": "0.10.0a21", "target_hidden_size": None,
    "tie_word_embeddings": False, "transformer_layer_config": tl, "transformers_version": "5.19.0",
}
qc = Qwen3Config(**tl)
qc._attn_implementation = "eager"
bb = DFlash2Backbone(qc, len(aux), block_size=block, conv_kernel_size=2, conv_group_size=16).float().eval()
sel = CandidateSelector(vocab_size=V, hidden_size=H, rank=config["selector_rank"], top_k=topk).float().eval()
for name, p in list(bb.named_parameters()) + [("cs." + k, v) for k, v in sel.named_parameters()]:
    if name.endswith("norm.weight"):
        p.copy_(1.0 + torch.randn_like(p) * 0.2)
    elif name.endswith("base_kernel"):
        # Around the identity (tap 0 = 1, the others 0), as trained drafts are.
        p.copy_(torch.randn_like(p) * 0.3)
        p[:, 0] += 1.0
    elif name.endswith("kernel_projection.weight"):
        p.copy_(torch.randn_like(p) * 0.1)
    elif "codebook" in name:
        p.copy_(torch.randn_like(p) * 0.5)
    else:
        p.copy_(torch.randn_like(p) * p.shape[-1] ** -0.5)
    p.copy_(p.to(torch.bfloat16).float())

ddir = os.path.join(out, "draft")
os.makedirs(ddir, exist_ok=True)
w = {k: v.to(torch.bfloat16).contiguous() for k, v in bb.state_dict().items() if "rotary_emb" not in k}
w.update({"candidate_selector." + k: v.to(torch.bfloat16).contiguous() for k, v in sel.state_dict().items()})
save_file(w, os.path.join(ddir, "model.safetensors"), metadata={"format": "pt"})
json.dump(config, open(os.path.join(ddir, "config.json"), "w"), indent=2)

# One draft pass for the anchor at n.
emb = lm.embed_tokens(torch.tensor([[anchor] + [mask_id] * (block - 1)]))
pos = torch.cat([torch.arange(n), n + torch.arange(block)])[None]
q = n + torch.arange(block)[:, None]
k = torch.arange(n + block)[None, :]
see = ((k < n) & (k > q - window)) | (k >= n)
mask = torch.zeros(block, n + block).masked_fill(~see, torch.finfo(torch.float32).min)[None, None]
hid = bb(emb, feats[None], pos, sliding_window_attn_mask=mask, full_attn_mask=mask).hidden[0, 1:]
logits = m.lm_head(hid)
prev, cands, scores, toks = anchor, [], [], []
for r in range(block - 1):
    c, s = sel.select(logits[r][None], hid[r][None], torch.tensor([prev]))
    prev = int(c[0, int(s[0].argmax())])
    cands.append(c[0])
    scores.append(s[0])
    toks.append(prev)
save_file(
    {
        "draft_feats": feats.float().contiguous(),
        "draft_anchor": torch.tensor([anchor], dtype=torch.int64),
        "draft_n": torch.tensor([n], dtype=torch.int64),
        "draft_cand": torch.stack(cands).to(torch.int64),
        "draft_scores": torch.stack(scores).float().contiguous(),
        "draft_tokens": torch.tensor(toks, dtype=torch.int64),
        "draft_logits": logits.float().contiguous(),
    },
    os.path.join(out, "draft_ref.safetensors"),
)
print("aux", aux, "n", n, "anchor", anchor, "drafts", toks)
