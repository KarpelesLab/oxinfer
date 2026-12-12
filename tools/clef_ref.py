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
transformers. For each request, the output line has the reference's input ids, question and
option spans, logits and SystemOne response, and the backbone's last hidden state of the last
token and its norm.
"""
import argparse
import json
import sys
import time

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--record")
    ap.add_argument("--requests")
    ap.add_argument("--out")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    import joint_schema_model as jsm
    from safetensors.torch import load_file
    from transformers import Qwen4MoeForConditionalGeneration

    dtype = getattr(torch, a.dtype)
    t0 = time.time()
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
        t = time.time()
        encoded = jsm.encode_record(processor.tokenizer, request, processor=processor)
        with torch.inference_mode():
            batch = jsm.collate_records([encoded], processor.tokenizer.pad_token_id, torch.device("cpu"))
            hidden = backbone.model.language_model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                                                   use_cache=False, return_dict=True).last_hidden_state
            logits = model(batch)[0]
            response = jsm.systemone(model, processor, request)
        last = hidden[0, -1].float()
        out.write(json.dumps({
            "input_ids": list(encoded.input_ids),
            "questions": [{"id": q.question_id, "question_span": q.question_span, "option_spans": q.option_spans,
                           "option_ids": q.option_ids} for q in encoded.questions],
            "logits": [x.float().tolist() for x in logits],
            "response": response,
            "last_hidden": last.tolist(),
            "seconds": time.time() - t,
        }) + "\n")
        out.flush()
        print(json.dumps(response), file=sys.stderr)


if __name__ == "__main__":
    main()
