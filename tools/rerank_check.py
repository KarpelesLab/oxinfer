#!/usr/bin/env python3
"""Compare a local Qwen3-Reranker with Transformers on 14 query-document pairs.

Requires PyTorch and Transformers 5. Run from the repository root after a release build.
    python3 tools/rerank_check.py /path/to/Qwen3-Reranker-0.6B --device cpu
Use --save to write the reference scores, then --reference to replay on another machine
with the same checkpoint and only the Python standard library.
"""

import argparse
import json
import math
from pathlib import Path
import subprocess


DEFAULT_TASK = "Given a web search query, retrieve relevant passages that answer the query"
PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
    'and the Instruct provided. Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n<|im_start|>user\n"
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
CASES = [
    ("What is the capital of Japan?", [
        "Paris is the capital of France.", "Tokyo is the capital of Japan.",
        "The capital was moved from Kyoto.", "Bicycles are quiet.", "Japan is in East Asia.",
    ], None),
    ("フランスの首都はどこですか？", [
        "パリはフランスの首都です。", "バナナは黄色いです。", "Tokyo is the capital of Japan.",
    ], None),
    ("solar power", [
        "A photovoltaic panel turns sunlight into electricity.", "Power from the sun can serve homes.",
        "A car accelerates on a highway.",
    ], "Rank documents on their relevance to renewable energy."),
    ("How many states are there in the US?", [
        "The United States consists of 50 states.", "There are forty-eight contiguous states in America.",
        "US states are organized into counties.",
    ], None),
]


def reference(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="eager", local_files_only=True,
    ).eval()

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    labels = tokenizer.convert_tokens_to_ids(["no", "yes"])
    rows = []
    with torch.inference_mode():
        for query, docs, instruction in CASES:
            scores = []
            tokens = 0
            for doc in docs:
                body = f"<Instruct>: {instruction or DEFAULT_TASK}\n<Query>: {query}\n<Document>: {doc}"
                ids = encode(PREFIX) + encode(body) + encode(SUFFIX)
                tokens += len(ids)
                logits = model(input_ids=torch.tensor([ids]), logits_to_keep=1).logits
                scores.append(logits[0, -1, labels].softmax(0)[1].item())
            rows.append(dict(query=query, tokens=tokens, scores=scores))
    return rows


def check(args, case, expected):
    query, docs, instruction = case
    if expected["query"] != query or len(expected["scores"]) != len(docs):
        raise ValueError(f"wrong reference for {query!r}")
    cmd = [
        args.bin, "--model", str(args.model), "--device", args.device, "--quant", "bf16",
        "--threads", str(args.threads), "--no-draft", "--prompt-cache", "none", "--rerank", query,
    ]
    if instruction:
        cmd.extend(["--rank-instruction", instruction])
    result = subprocess.run(cmd, input="\n".join(docs) + "\n", stdout=subprocess.PIPE, encoding="utf-8", check=True)
    response = json.loads(result.stdout)
    order = sorted(range(len(docs)), key=lambda i: -expected["scores"][i])
    got = [r["index"] for r in response["results"]]
    if got != order:
        raise AssertionError(f"{query!r}: got {got}, expected {order}")
    if response["usage"]["total_tokens"] != expected["tokens"]:
        raise AssertionError(f"{query!r}: token count mismatch: {response['usage']}")
    diffs = [abs(r["relevance_score"] - expected["scores"][r["index"]]) for r in response["results"]]
    if not all(math.isfinite(d) and d <= args.atol for d in diffs):
        raise AssertionError(f"{query!r}: score differences {diffs}")
    print(f"{query!r}: order {order}, {expected['tokens']} tokens, max absolute error {max(diffs):.8g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="local model directory")
    parser.add_argument("--bin", default="target/release/oxinfer")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--atol", type=float, default=0.001)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--reference", type=Path, help="read saved scores instead of running PyTorch")
    group.add_argument("--save", type=Path, help="save the PyTorch scores")
    args = parser.parse_args()
    args.model = args.model.resolve(strict=True)
    if not (args.model / "modules.json").is_file():
        parser.error("expected a Qwen3-Reranker directory containing modules.json")
    rows = json.loads(args.reference.read_text(encoding="utf-8")) if args.reference else reference(args)
    if args.save:
        args.save.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for case, expected in zip(CASES, rows, strict=True):
        check(args, case, expected)


if __name__ == "__main__":
    main()
