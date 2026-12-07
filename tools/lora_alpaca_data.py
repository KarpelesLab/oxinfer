#!/usr/bin/env python3
"""A slice of a public instruction dataset (tatsu-lab/alpaca, CC BY-NC 4.0) as lines for
`examples/qwen35_train.rs episodes` (docs/learning.md, "Qwen3.5"):

    python -I tools/lora_alpaca_data.py N [OFFSET] > data.jsonl

Reads rows from OFFSET on (default 0) through the Hugging Face datasets server (no account) and
keeps the first N whose instruction and input fit in 300 characters and whose output fits in 400,
as `{"id", "prompt", "completion", "reward": 1}` with Alpaca's prompt without its preamble:

    prompt:     "### Instruction:\\n{instruction}\\n\\n[### Input:\\n{input}\\n\\n]### Response:\\n"
    completion: "{output}<|endoftext|>"

(The end-of-text token in the completion teaches a base model to stop.)
"""

import json
import sys
import urllib.request

URL = "https://datasets-server.huggingface.co/rows?dataset=tatsu-lab/alpaca&config=default&split=train&offset={}&length=100"


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    offset = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    kept = 0
    while kept < n:
        with urllib.request.urlopen(URL.format(offset), timeout=60) as r:
            rows = json.load(r)["rows"]
        if not rows:
            break
        for row in rows:
            x = row["row"]
            ins, inp, out = x["instruction"].strip(), x["input"].strip(), x["output"].strip()
            if len(ins) + len(inp) > 300 or len(out) > 400 or not out:
                continue
            prompt = f"### Instruction:\n{ins}\n\n" + (f"### Input:\n{inp}\n\n" if inp else "") + "### Response:\n"
            line = {"id": f"alpaca{row['row_idx']:05d}", "prompt": prompt, "completion": out + "<|endoftext|>", "reward": 1}
            print(json.dumps(line))
            kept += 1
            if kept == n:
                break
        offset += len(rows)


if __name__ == "__main__":
    main()
