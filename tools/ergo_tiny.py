#!/usr/bin/env python3
# Builds a tiny Amazon Ergo checkpoint in the layout of Amazon-FMR/Ergo (config.json with the
# release's keys, `model.safetensors` with its tensor names, dtypes and orientations: float32
# embeddings and norms, bf16 matrices, the shared expert and the router stored [in, out], the
# routed experts as MXFP4 `[experts, out, in / 2]` + `_scale` `[experts, out, in / 32]`) and runs
# the reference on it: transformers' `ErgoForCausalLM` (main, 2026-12-01), loaded with its own
# `from_pretrained` from a copy of the checkpoint whose experts are dequantized to bf16
# `[experts, in, out]` (transformers has no loader for Ergo's MXFP4 tensors), in float32.
#
# The weights come from a linear congruential generator, so `src/ergo.rs` builds the very same
# checkpoint in its tests (`tiny_checkpoint`) and pins the numbers printed here. MXFP4 tensors
# are random codes and scale bytes (any byte string is a valid MXFP4 tensor); they are decoded
# for the reference with SGLang's decoder (`_dequant_mxfp4_to_bf16_torch`, copied below), and its
# quantizer (`quantize_to_mxfp4`) is checked to give the codes back.
#
# usage: ergo_tiny.py OUT_DIR [--bf16] [--big] [--global-scale X] [--tokens N] [--greedy N]
#                     [--tokenizer DIR --chat TEXT]
#   --bf16: the routed experts in bf16 `[experts, in, out]` (the layout of Amazon-FMR/Ergo-bf16)
#   --big:  12 layers of 256, 16 experts (4 per token), a window of 16, vocabulary 512
#   --tokenizer DIR --chat TEXT: the release's vocabulary (262,144) and its small files copied
#     from DIR (tokenizer.json, tokenizer_config.json, generation_config.json,
#     chat_template.jinja), so that oxinfer's command line runs on OUT_DIR; the reference then
#     decodes greedily from TEXT as a user message through the release's chat template
#     (thinking off), stopping as generation_config.json says, and writes OUT_DIR/chat.json.
# Writes OUT_DIR/{config.json,model.safetensors,ref.json} (and OUT_DIR/ref/ for transformers).
# Then: OXINFER_ERGO_REF=OUT_DIR cargo test --profile ci --lib ergo::tests::reference_dir -- --ignored --nocapture
#   or: oxinfer --model OUT_DIR -p TEXT -n N   (the text of chat.json)
import json, os, sys

import numpy as np
import torch

out = sys.argv[1]
flag = lambda f: f in sys.argv
arg = lambda f, d: type(d)(sys.argv[sys.argv.index(f) + 1]) if f in sys.argv else d
bf16_experts, big = flag("--bf16"), flag("--big")
gscale = float(sys.argv[sys.argv.index("--global-scale") + 1]) if flag("--global-scale") else None
n_tokens, n_greedy = arg("--tokens", 12), arg("--greedy", 8)

cfg = {
    "architectures": ["ErgoForCausalLM"], "model_type": "ergo", "bos_token_id": 2, "eos_token_id": 1, "pad_token_id": 0,
    "vocab_size": 64, "hidden_size": 64, "num_hidden_layers": 5, "num_attention_heads": 4, "num_key_value_heads": 2,
    "head_dim": 16, "local_attention_window": 4, "global_attention_every_n_layers": 4, "global_attention_scale": gscale,
    "num_dense_blocks": 1, "first_dense_intermediate_size": 96, "num_experts": 6, "num_experts_per_tok": 2,
    "moe_intermediate_size": 32, "intermediate_size": 32, "shared_intermediate_size": 48,
    "moe_routing_method": "sigmoid_topk", "moe_routed_scaling_factor": 2 ** 0.5, "moe_expert_output_rms_norm": True,
    "moe_latent_size": 0, "moe_load_balance_strategy": "deepseek", "rms_norm_eps": 1e-12, "rope_theta": 1000000.0,
    "max_position_embeddings": 1048576, "tie_word_embeddings": False, "torch_dtype": "bfloat16",
}
if big:
    cfg.update({
        "vocab_size": 512, "hidden_size": 256, "num_hidden_layers": 12, "num_attention_heads": 8, "num_key_value_heads": 2,
        "head_dim": 32, "local_attention_window": 16, "first_dense_intermediate_size": 512, "num_experts": 16,
        "num_experts_per_tok": 4, "moe_intermediate_size": 96, "intermediate_size": 96, "shared_intermediate_size": 160,
        "moe_routed_scaling_factor": 2.0,
    })
if not bf16_experts:
    cfg["quantization_config"] = {"quant_method": "mxfp4"}
tok_dir, chat = arg("--tokenizer", ""), arg("--chat", "")
if tok_dir:
    cfg["vocab_size"] = 262144

V, H, L = cfg["vocab_size"], cfg["hidden_size"], cfg["num_hidden_layers"]
nh, nkv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
fd, E, mi, si = cfg["first_dense_intermediate_size"], cfg["num_experts"], cfg["moe_intermediate_size"], cfg["shared_intermediate_size"]

# --- the generator `src/ergo.rs` repeats (`tests::tiny_checkpoint`) ---
MASK = (1 << 64) - 1
seed = 0x6572676F


def draws(n):
    global seed
    r = np.empty(n, dtype=np.uint32)
    s = seed
    for i in range(n):
        s = (s * 6364136223846793005 + 1442695040888963407) & MASK
        r[i] = s >> 40
    seed = s
    return r


def f32(shape, scale, bias=0.0):
    u = (draws(int(np.prod(shape))).astype(np.float64) / (1 << 23) - 1.0).astype(np.float32)
    return (np.float32(bias) + np.float32(scale) * u).astype(np.float32).reshape(shape)


def bf16(shape, scale):
    # Float32 values with their low 16 bits cleared: exactly representable in bf16.
    return (f32(shape, scale).view(np.uint32) >> 16).astype(np.uint16).reshape(shape)


def bf16_file(a):
    # numpy has no bf16: the bits travel as float16 and `write` names them BF16.
    return a.view(np.float16)


def codes(shape):
    return (draws(int(np.prod(shape))) & 0xFF).astype(np.uint8).reshape(shape)


def scales(shape):
    return (120 + draws(int(np.prod(shape))) % 6).astype(np.uint8).reshape(shape)


tensors, is_bf16 = {}, set()


def add_f32(name, shape, scale, bias=0.0):
    tensors[name] = f32(shape, scale, bias)


def add_bf16(name, shape, scale):
    tensors[name] = bf16_file(bf16(shape, scale))
    is_bf16.add(name)


add_f32("tok_embeddings.weight", (V, H), 1.0)
add_bf16("output.weight", (V, H), 0.25)
add_f32("norm.weight", (H,), 0.25, 1.0)
for l in range(L):
    p = f"layers.{l}."
    add_f32(p + "attention.k_norm.weight", (hd,), 0.25, 1.0)
    add_f32(p + "attention.q_norm.weight", (hd,), 0.25, 1.0)
    add_bf16(p + "attention.wo.weight", (H, nh * hd), 0.25)
    add_bf16(p + "attention.wqkv.weight", ((nh + 2 * nkv) * hd, H), 0.25)
    add_f32(p + "attention_norm.weight", (H,), 0.25, 1.0)
    f = p + "feed_forward."
    if l < cfg["num_dense_blocks"]:
        add_bf16(f + "down.weight", (H, fd), 0.25)
        add_bf16(f + "up.weight", (fd, H), 0.25)
    else:
        if bf16_experts:
            add_bf16(f + "down_proj", (E, mi, H), 0.25)
        else:
            tensors[f + "down_proj"] = codes((E, H, mi // 2))
            tensors[f + "down_proj_scale"] = scales((E, H, mi // 32))
        add_f32(f + "expert_output_norm.scale", (E, H), 0.25, 1.0)
        add_bf16(f + "gate_kernel", (H, E), 0.5)
        add_f32(f + "router_bias", (E,), 0.125)
        add_bf16(f + "shared_down_proj", (si, H), 0.25)
        add_f32(f + "shared_expert_output_norm.scale", (H,), 0.25, 1.0)
        add_bf16(f + "shared_up_proj", (H, si), 0.25)
        if bf16_experts:
            add_bf16(f + "up_proj", (E, H, mi), 0.25)
        else:
            tensors[f + "up_proj"] = codes((E, mi, H // 2))
            tensors[f + "up_proj_scale"] = scales((E, mi, H // 32))
    add_f32(p + "ffn_norm.weight", (H,), 0.25, 1.0)
    add_f32(p + "post_attention_norm.weight", (H,), 0.25, 1.0)
    add_f32(p + "post_attention_residual.scale", (H,), 1.0, 0.25)
    add_f32(p + "post_ffn_norm.weight", (H,), 0.25, 1.0)
    add_f32(p + "post_ffn_residual.scale", (H,), 1.0, 0.25)


def write(dir, tensors, config):
    os.makedirs(dir, exist_ok=True)
    # (Written by hand: safetensors' numpy writer has no bf16.)
    head, data = {"__metadata__": {"format": "pt"}}, b""
    for name, a in tensors.items():
        dtype = "BF16" if name in is_bf16 else {"float32": "F32", "uint8": "U8"}[str(a.dtype)]
        b = a.tobytes()
        head[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [len(data), len(data) + len(b)]}
        data += b
    head = json.dumps(head, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 8)
    with open(os.path.join(dir, "model.safetensors"), "wb") as f:
        f.write(len(head).to_bytes(8, "little") + head + data)
    json.dump(config, open(os.path.join(dir, "config.json"), "w"), indent=2)


write(out, tensors, cfg)


# --- SGLang's MXFP4 functions (python/sglang/srt/layers/quantization/mxfp4.py of its Ergo pull
# request, sgl-project/sglang#54467, Apache-2.0), unchanged but for the CUDA branch ---
def quantize_to_mxfp4(weight):
    *lead, k = weight.shape
    blocks = weight.float().reshape(-1, k // 32, 32)
    mantissa, exponent = torch.frexp(blocks.abs().amax(dim=-1).clamp(min=1e-30) / 6.0)
    exponent = torch.where(mantissa == 0.5, exponent - 1, exponent)
    magnitude = torch.ldexp(blocks.abs(), -exponent.unsqueeze(-1))
    code = (
        (magnitude > 0.25).to(torch.uint8)
        + (magnitude >= 0.75)
        + (magnitude > 1.25)
        + (magnitude >= 1.75)
        + (magnitude > 2.5)
        + (magnitude >= 3.5)
        + (magnitude > 5.0)
    )
    code = code | (((blocks < 0) & (code != 0)).to(torch.uint8) << 3)
    nibbles = code.reshape(-1, k // 2, 2)
    packed = nibbles[..., 0] | (nibbles[..., 1] << 4)
    scale = (exponent + 127).to(torch.uint8)
    return packed.reshape(*lead, k // 2), scale.reshape(*lead, k // 32)


def dequant_mxfp4(packed, scale):
    *lead, packed_k = packed.shape
    k = packed_k * 2
    e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0] + [-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32)
    bf16_max = torch.finfo(torch.bfloat16).max
    p = packed.reshape(-1, packed_k).long()
    s = scale.reshape(-1, k // 32)
    values = torch.stack((e2m1[p & 0xF], e2m1[p >> 4]), dim=-1).view(-1, k // 32, 32)
    block_scale = (s.to(torch.int32) << 23).view(torch.float32).unsqueeze(-1)
    dq = (values * block_scale).clamp(-bf16_max, bf16_max)
    dq = torch.where((s == 0xFF).unsqueeze(-1), float("nan"), dq)
    return dq.view(-1, k).to(torch.bfloat16).view(*lead, k)


# --- the reference's copy: experts dequantized to bf16, inputs first ---
ref_tensors, ref_cfg = dict(tensors), {k: v for k, v in cfg.items() if k != "quantization_config"}
if not bf16_experts:
    for name in [n for n in tensors if n.endswith(("up_proj", "down_proj")) and "shared" not in n]:
        w = dequant_mxfp4(torch.from_numpy(tensors[name]), torch.from_numpy(tensors[name + "_scale"]))
        # Every decoded value is a bf16 value, and the quantizer gives the stored bytes back
        # (but for the sign of a zero and for blocks of small codes, which it scales up).
        assert torch.equal(w.float(), dequant_mxfp4(*quantize_to_mxfp4(w)).float())
        del ref_tensors[name + "_scale"]
        ref_tensors[name] = w.transpose(1, 2).contiguous().view(torch.int16).numpy().view(np.float16)
        is_bf16.add(name)
write(os.path.join(out, "ref"), ref_tensors, ref_cfg)

from transformers import ErgoForCausalLM

if tok_dir:
    import shutil
    from transformers import PreTrainedTokenizerFast

    for fn in ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja"):
        shutil.copy(os.path.join(tok_dir, fn), os.path.join(out, fn))
    tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(tok_dir, "tokenizer.json"))
    tok.chat_template = open(os.path.join(tok_dir, "chat_template.jinja")).read()
    conversation = [{"role": "user", "content": chat}]
    text = tok.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    stop = json.load(open(os.path.join(tok_dir, "generation_config.json")))["eos_token_id"]
    model = ErgoForCausalLM.from_pretrained(os.path.join(out, "ref"), dtype=torch.float32).eval()
    seq = list(ids)
    with torch.no_grad():
        for _ in range(n_greedy):
            seq.append(int(model(torch.tensor([seq])).logits[0, -1].argmax()))
            if seq[-1] in stop:
                break
    new = seq[len(ids):]
    json.dump({"prompt": text, "ids": ids, "greedy": new, "text": tok.decode(new)}, open(os.path.join(out, "chat.json"), "w"))
    print("prompt:", repr(text))
    print("prompt ids:", ids)
    print("greedy:", new)
    print("text:", repr(tok.decode(new)))
    sys.exit(0)

ids = [(i * 7 + 3) % V for i in range(n_tokens)]
result = {"ids": ids}
for name, dtype in (("f32", torch.float32), ("bf16", torch.bfloat16)):
    model, info = ErgoForCausalLM.from_pretrained(os.path.join(out, "ref"), dtype=dtype, output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"] and not info["mismatched_keys"], info
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor([ids])).logits[0].float()
        seq = list(ids)
        for _ in range(n_greedy):
            seq.append(int(model(torch.tensor([seq])).logits[0, -1].float().argmax()))
    result[name] = {"logits": [[float(x) for x in row] for row in logits], "greedy": seq[len(ids):]}
json.dump(result, open(os.path.join(out, "ref.json"), "w"))
last = result["f32"]["logits"][-1]
print("ids:", ids)
print("greedy (f32):", result["f32"]["greedy"])
print("greedy (bf16):", result["bf16"]["greedy"])
print("last-position logits (f32):")
for i in range(0, len(last), 8):
    print("    " + " ".join(f"{x:.5f}," for x in last[i:i + 8]))
