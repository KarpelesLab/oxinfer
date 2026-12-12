#!/usr/bin/env python3
"""Token ids of the release's Qwen4 tokenizer (`tokenization_qwen4.py` over `tiktoken.model`, as
`joint_schema_model._tokens` calls it) for the Clef-2 tokenizer check in `src/clef_tests.rs`
(`tiktoken_against_the_release`, ignored: it needs the vocabulary).

  python3 tools/clef_tokens.py --tokenizer DIR --code DIR_WITH_joint_schema_model.py \
      --requests reqs.jsonl > cases.json

DIR holds tiktoken.model, tokenizer_config.json, tokenization_qwen4.py and encoding_qwen4.py.
Writes {"texts": [[text, ids], ...], "records": [[request, ids], ...]}: sample texts (prose,
code, JSON, numbers, CJK, emoji, combining marks, whitespace runs, special tokens) and the whole
records `encode_record` makes of the requests.
"""
import argparse
import json
import sys

TEXTS = [
    "Why is the sky blue?",
    "Our checkout started returning errors and orders are blocked.",
    "{\"invoice\":{\"currency\":\"USD\",\"status\":\"overdue\",\"total\":1250.0,\"vendor\":\"Acme\"}}",
    "def f(x):\n    return x ** 2  # square\n\n\n\tprint(f(12345678))",
    "東京は日本の首都です。서울은 한국의 수도입니다.",
    "naïve café — é ñ Ångström 🙂👍🏽 ﬁ",
    "   leading and trailing   \n\n  \r\n  ",
    "<|im_start|>user\nhi<|im_end|>\n<think>\n\n</think>\n\n<|vision_start|><|image_pad|><|vision_end|>",
    "I'm sure it's they'll WE'VE you'D",
    "3.14159 1,000,000 2026-12-13 0x1F 1e-05",
    "OPTION 12: {\"description\":\"Bugs or outages\",\"option_id\":\"technical\"}\n",
    "\nFIELD 1\nID: department\nTYPE: choice\nINSTRUCTION: ",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--requests")
    a = ap.parse_args()
    sys.path.insert(0, a.code)
    import joint_schema_model as jsm
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True, local_files_only=True)
    out = {"texts": [[t, tok(t, add_special_tokens=False).input_ids] for t in TEXTS], "records": []}
    if a.requests:
        for line in open(a.requests):
            if line.strip():
                r = json.loads(line)
                out["records"].append([r, list(jsm.encode_record(tok, r).input_ids)])
    json.dump(out, sys.stdout, ensure_ascii=False)


if __name__ == "__main__":
    main()
