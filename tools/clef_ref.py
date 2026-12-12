#!/usr/bin/env python3
"""The release's Clef-2 code (`joint_schema_model.py`, transformers' Qwen4 classes) on a checkpoint,
for comparing oxinfer's logits with the reference's.

  # a tiny checkpoint written by `cargo test -- clef::tests::write_tiny_clef --ignored`
  # (OXINFER_CLEF_TINY=DIR): the ids and spans of DIR/record.json, logits compared
  python3 tools/clef_ref.py --model DIR --code DIR_WITH_joint_schema_model.py --record DIR/record.json

  # Cloudflare/clef-2: SystemOne requests (one JSON object per line), encoded by the reference
  python3 tools/clef_ref.py --model CLEF_DIR --code CLEF_DIR --requests reqs.jsonl --out ref.jsonl

`--code` is the folder holding `joint_schema_model.py` (the release's, read before running it).
The model runs on the CPU (`--dtype` float32 or bfloat16); its weights are loaded by
transformers, or with `--mmap` (bfloat16 only) mapped from the safetensors files in place, the
n-gram table's 128 row shards read as they are (transformers would concatenate them into one
41 GB tensor): the model then fits in less memory than its 114 GB. For each request, the output line has the reference's input ids, question and
option spans, logits and SystemOne response, and the backbone's last hidden state of the last
token and its norm.
"""
import argparse
import json
import sys
import time

import torch


class ShardedEmbedding(torch.nn.Module):
    """`nn.Embedding` over row shards (the checkpoint's `ngram_embedding.shard_N.weight`)."""

    def __init__(self, shards):
        super().__init__()
        self.shards = shards
        self.rows = shards[0].shape[0]
        self.weight = shards[0]  # (the module reads `.weight.device`)

    def forward(self, ids):
        flat = ids.reshape(-1)
        out = torch.empty(flat.shape[0], self.shards[0].shape[1], dtype=self.shards[0].dtype)
        part = torch.div(flat, self.rows, rounding_mode="floor")
        for p in part.unique().tolist():
            sel = part == p
            out[sel] = self.shards[p][flat[sel] - p * self.rows]
        return out.reshape(*ids.shape, -1)


def mmap_model(path):
    """The model with its weights mapped from the files (no copy), on the CPU in bfloat16."""
    import mmap
    import os
    import struct

    from transformers import AutoConfig, Qwen4MoeForConditionalGeneration
    from transformers.models.qwen4_moe import modeling_qwen4_moe as mq

    dtypes = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16, "I64": torch.int64,
              "I32": torch.int32}
    tensors = {}
    for f in sorted(os.listdir(path)):
        if not (f.startswith("model") and f.endswith(".safetensors")):
            continue
        fh = open(os.path.join(path, f), "rb")
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        n = struct.unpack("<Q", mm[:8])[0]
        header = json.loads(mm[8:8 + n])
        for name, info in header.items():
            if name == "__metadata__":
                continue
            s, e = info["data_offsets"]
            dt = dtypes[info["dtype"]]
            count = (e - s) // torch.empty((), dtype=dt).element_size()
            t = torch.frombuffer(mm, dtype=dt, count=count, offset=8 + n + s) if count else torch.empty(0, dtype=dt)
            tensors[name] = t.reshape(info["shape"])
    config = AutoConfig.from_pretrained(path)
    with torch.device("meta"):
        model = Qwen4MoeForConditionalGeneration(config)
    shards = {}
    for name in list(tensors):
        if ".ngram_embedding.shard_" in name:
            prefix, rest = name.split(".ngram_embedding.shard_")
            shards.setdefault(prefix, {})[int(rest.split(".")[0])] = tensors.pop(name)
    wanted = model.state_dict()
    state = {k: v for k, v in tensors.items() if k in wanted}
    missing, _ = model.load_state_dict(state, strict=False, assign=True)
    for prefix, parts in shards.items():
        module = model.get_submodule(prefix)
        module.ngram_embedding = ShardedEmbedding([parts[i] for i in range(len(parts))])
    missing = [k for k in missing if ".ngram_embedding." not in k and not k.startswith("model.visual.")]
    if missing:
        raise RuntimeError(f"not in the checkpoint: {missing[:10]}")
    # Buffers outside the state dict (rotary frequencies) are made again on the CPU.
    model.model.language_model.rotary_emb = mq.Qwen4MoeTextRotaryEmbedding(config=config.text_config)
    model.model.visual.rotary_emb = mq.Qwen4MoeVisionRotaryEmbedding(config.vision_config)
    left = [n for n, b in list(model.named_parameters()) + list(model.named_buffers())
            if b.device.type == "meta" and not n.startswith("model.visual.")]
    if left:
        raise RuntimeError(f"still on meta: {left[:10]}")
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--record")
    ap.add_argument("--requests")
    ap.add_argument("--out")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--mmap", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    import joint_schema_model as jsm
    from safetensors.torch import load_file
    from transformers import Qwen4MoeForConditionalGeneration

    dtype = getattr(torch, a.dtype)
    t0 = time.time()
    if a.mmap:
        dtype = torch.bfloat16
        backbone = mmap_model(a.model)
    else:
        backbone = Qwen4MoeForConditionalGeneration.from_pretrained(a.model, dtype=dtype, device_map={"": "cpu"},
                                                                   attn_implementation="sdpa")
    backbone.eval().requires_grad_(False)
    head_config = json.load(open(f"{a.model}/joint_head_config.json"))
    head = jsm.JointSchemaHead(**head_config)
    head.load_state_dict(load_file(f"{a.model}/joint_head.safetensors"), strict=True)
    head = head.to(dtype=dtype).eval().requires_grad_(False)
    model = jsm.ClefModel(backbone, head).eval()
    print(f"loaded in {time.time() - t0:.1f}s", file=sys.stderr)

    if a.record:
        rec = json.load(open(a.record))
        encoded = jsm.EncodedRecord(
            input_ids=tuple(rec["input_ids"]),
            questions=tuple(
                jsm.EncodedQuestion(q["id"], q["type"], tuple(q["question_span"]),
                                    tuple(tuple(s) for s in q["option_spans"]), tuple(q["option_ids"]))
                for q in rec["questions"]),
            record_id="tiny",
        )
        with torch.inference_mode():
            logits = model(jsm.collate_records([encoded], 0, torch.device("cpu")))[0]
        diff = 0.0
        for q, ref, ours in zip(rec["questions"], logits, rec["logits"]):
            ref = ref.float().tolist()
            diff = max(diff, max(abs(x - y) for x, y in zip(ref, ours)))
            print(q["id"], "reference", [round(x, 6) for x in ref], "oxinfer", [round(x, 6) for x in ours])
        print(f"max |reference - oxinfer| = {diff:.3g}")
        return

    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(a.model, trust_remote_code=True, local_files_only=True)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    out = open(a.out, "w") if a.out else sys.stdout
    for line in open(a.requests):
        if not line.strip():
            continue
        request = json.loads(line)
        if request.get("images"):
            from PIL import Image
            request["images"] = [Image.open(f).convert("RGB") for f in request["images"]]
        t = time.time()
        encoded = jsm.encode_record(processor.tokenizer, request, processor=processor)
        media = encoded.media is not None
        with torch.inference_mode():
            batch = jsm.collate_records([encoded], processor.tokenizer.pad_token_id, torch.device("cpu"))
            logits = model(batch)[0]
            response = jsm.systemone(model, processor, request)
            row = {
                "input_ids": list(encoded.input_ids),
                "questions": [{"id": q.question_id, "question_span": q.question_span,
                               "option_spans": q.option_spans, "option_ids": q.option_ids}
                              for q in encoded.questions],
                "logits": [x.float().tolist() for x in logits],
                "response": response,
            }
            if not media:
                # The head in float32 on the same hidden states (oxinfer's head runs in f32).
                hidden = backbone.model.language_model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                                                       use_cache=False, return_dict=True).last_hidden_state
                head32 = jsm.JointSchemaHead(**head_config)
                head32.load_state_dict(load_file(f"{a.model}/joint_head.safetensors"), strict=True)
                head32 = head32.float().eval()
                logits32 = head32(hidden.float(), batch["input_ids"], batch["attention_mask"], batch["records"],
                                  backbone.get_output_embeddings().weight.float())[0]
                row["logits_head_f32"] = [x.tolist() for x in logits32]
                row["last_hidden"] = hidden[0, -1].float().tolist()
            else:
                row["logits_head_f32"] = row["logits"]
                row["image_grid_thw"] = encoded.media["image_grid_thw"].tolist()
        row["seconds"] = time.time() - t
        out.write(json.dumps(row) + "\n")
        out.flush()
        print(json.dumps(response), file=sys.stderr)


if __name__ == "__main__":
    main()
