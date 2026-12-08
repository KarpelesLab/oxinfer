#!/usr/bin/env python3
"""compel 2.5.1 references for oxinfer's compel prompt syntax (`src/sd/compel.rs`).

Needs torch, transformers, diffusers and compel==2.5.1 (pyparsing 3.3). Run with `python -I`.

Parser (the fixture of the `parses_like_compel` test, tests/data/compel_parse.json):

    python -I tools/ref_compel.py parse OUT.json [--fuzz N --seed S [--with-curated]]

Conditioning: the tensors CompelForSDXL (SDXL folders) or CompelForSD (SD 1.x / 2.x) gives for
each case of CASES.json ([{"prompt": ..., "negative": ... or null}, ...]), compared with what
oxinfer's ignored `dump_conditionings` test wrote for the same cases:

    OXINFER_COMPEL_MODEL=DIR OXINFER_COMPEL_CASES=CASES.json OXINFER_COMPEL_OUT=OURS \\
        cargo test --release --lib sd::compel::tests::dump_conditionings -- --ignored
    python -I tools/ref_compel.py embed DIR CASES.json OURS [--truncate]

`--bf16` rounds the reference's linear weights to bf16 first, as oxinfer stores them (without
it the comparison includes that rounding, about 1e-3). `--truncate` compares with `Compel(..., truncate_long_prompts=True)` (oxinfer's
`compel-truncate`; set OXINFER_COMPEL_TRUNCATE=1 for the dump too).
"""
import json
import os
import random
import sys


def num(x):
    x = float(x)
    if x != x:
        return "nan"
    if x in (float("inf"), float("-inf")):
        return "inf" if x > 0 else "-inf"
    return x


# ---- parser ------------------------------------------------------------------------------------

CURATED = [
    "", "   ", "a cat", "a cat, a dog", "a cat,a dog", "a cat.a dog", "cat+", "cat++", "cat+++", "cat-", "cat--",
    "a cat++ sitting on a mat-", "cat+ dog-", "cat+dog", "cat-dog", "cat++,", "cat++.", "a red cat++ ",
    "(a red cat)+", "(a red cat)++", "(a red cat)-", "(a red cat)1.3", "(a red cat)0.5", "(a red cat)2", "(a red cat).5",
    "(a red cat) 1.3", "(a red cat)+ on a mat", "((a red cat)1.2 on a mat)0.8", "(((nested)1.1)1.1)1.1",
    "(a (red)++ cat)", "(cat)", "(cat) dog", "a (cat) dog", "\"a red cat\"1.4", "\"a red cat\"+", "\"a, red. cat\"0.7",
    "a \"quoted\" word", "\\(literal parens\\)", "a \\(b\\) c", "a \\\"b\\\" c", "a\\,b", "a\\+b+", "price \\= 5",
    "(cat).attend(1.4)", "cat.attend(0.6)", "\"cat\".attend(+)", "(cat).attend(--)",
    "(cat, dog).blend(0.3, 0.7)", "(\"a cat\", \"a dog\").blend(0.3, 0.7)", "(\"a cat\", \"a dog\").blend(1, 1)",
    "(\"a cat\", \"a dog\").blend(1, 2, no_normalize)", "(\"a cat\", \"a dog\").blend()",
    "(\"a cat++\", \"a (dog)0.5\").blend(0.6, 0.4)",
    "(\"a cat\", \"a dog\").blend(0.3)", "(\"a cat\", \"a dog\").blend(0.5, 0.5) extra",
    "(\"a cat\", \"a dog\", \"a bird\").blend(1,1,1)",
    "(\"a cat\", \"a dog\").and()", "(\"a cat\", \"a dog\").and(1, 0.5)", "(\"a cat\", \"a dog\").and(1)",
    "(cat, dog).and()", "(\"a cat\", \"a dog\").add(1, 2)", "(\"a cat\", \"a dog\").and() trailing",
    "(\"a cat++\", \"(a dog)0.5 in a forest\").and(0.8, 1.2)",
    "a cat.swap(dog)", "a (red cat).swap(blue dog) on a mat", "a cat.swap(dog, t_start=0.3)", "a cat.swap()",
    "(\"a cat.swap(dog)\", \"b\").blend(1, 1)", "(a.swap(b), c).blend(1, 1)",
    "withLora(foo, 0.5) a cat", "a cat withLora(foo)", "useLora(bar) a (cat)1.2", "withLora(foo)",
    "a cat (", "a cat )", "a (cat", "a cat)", "a ( cat ) dog", "a \"cat", "a cat\"", "a = b", "(a = b)", "(a = b)1.2",
    "+", "-", "++", "a + b", "a - b", "-5 degrees", "a -5", "(1.5)", "1.5", "cat1.5", "(cat)1.", "(cat)-1", "(cat)+1.5",
    "a\tcat", "a\ncat", "a  cat", "\"a\\tb\"1.2", "\"a\\x41b\"", "\"a\\101b\"", "\"a\\x412b\"", "\"a\\13b\"",
    "a, b, c,d,e", ",,a", "a,,b", "a.,b",
    "masterpiece, best quality, (photorealistic)1.3, a portrait of a woman++ with (red hair)1.2, (blurry)0.5",
    "(masterpiece)1.2, (best quality)++, 1girl, solo, (long hair:1.3)",
    "(a cat)+ (a dog)- (a bird)1.0", "a (cat)1.0 dog", "(cat)1 (dog)1.0", "(\"cat\")1.2", "((cat))1.2", "(\"(cat)\")1.2",
    "(cat)1.1(dog)1.2", "cat++dog", "cat++ dog++", "(cat)++(dog)--", "\"cat\"\"dog\"", "(cat)\"dog\"1.2",
    "an image of (a cat)0.0", "(cat)0.00001", "(cat)100", "(cat)-0.5", "(nan)1.2", "(\"a\", \"b\").blend(inf, 1)",
    "(\"a\", \"b\").blend(nan, 1)", "(\"a\", \"b\").blend(x, 1)", "(\"a\", \"b\").blend(k=1, 1)", "(\"a\",\"b\").blend(1,1)",
    "a (b, c). d", "(b. c)1.2", "\"\"1.2 cat", "()1.2 cat", "( )", "\"\"", "\"   \"", "(\"a\", ).blend(1)",
    "( \"a\" , \"b\" ) .blend( 1 , 2 )", "(\"a\", \"b\") .and()", "cat .attend(1.2)", "(cat) .attend(1.2)",
    "élève++ café", "猫++ 犬-", "a cat+", "(a cat)1.2", "emoji \U0001F600++",
]

WORDS = ["a", "cat", "dog", "red", "1.2", "0.5", "2", "x", "foo_bar", "no_normalize", "t_start=0.2", "猫"]
SYMS = ["(", ")", "\"", ",", ".", "+", "++", "-", "--", "=", "\\(", "\\)", "\\\"", "\\,", " ", " ", " ", "  ",
        ".blend(", ".and(", ".swap(", ".attend(", "withLora(", "\t", "\n"]


def fuzz(n, seed):
    rnd = random.Random(seed)
    return ["".join(rnd.choice(WORDS) if rnd.random() < 0.45 else rnd.choice(SYMS) for _ in range(rnd.randint(1, 14)))
            for _ in range(n)]


def parse_main(args):
    from compel.prompt_parser import Blend, CrossAttentionControlSubstitute, FlattenedPrompt, Fragment, PromptParser

    def frags(items):
        out = []
        for f in items:
            if isinstance(f, CrossAttentionControlSubstitute):
                out.append({"swap": [frags(f.original), frags(f.edited)]})
            elif isinstance(f, Fragment):
                out.append({"t": f.text, "w": num(f.weight)})
            else:
                raise TypeError(f"unexpected {type(f)}")
        return out

    def describe(prompt):
        try:
            c = PromptParser().parse_conjunction(prompt)
            parts = []
            for p in c.prompts:
                if isinstance(p, Blend):
                    parts.append({"blend": [frags(fp.children) for fp in p.prompts],
                                  "bw": [num(w) for w in p.weights], "norm": bool(p.normalize_weights)})
                elif isinstance(p, FlattenedPrompt):
                    parts.append({"frags": frags(p.children)})
                else:
                    raise TypeError(f"unexpected part {type(p)}")
            if not parts:
                return None  # compel fails later on an empty conjunction
            return {"prompt": prompt, "parts": parts, "weights": [num(w) for w in c.weights]}
        except RecursionError:
            return None
        except Exception as e:  # noqa: BLE001 - any failure is an error for the comparison
            return {"prompt": prompt, "error": f"{type(e).__name__}: {e}"[:200]}

    out = args[0]
    prompts = list(CURATED)
    if "--fuzz" in args:
        n = int(args[args.index("--fuzz") + 1])
        seed = int(args[args.index("--seed") + 1]) if "--seed" in args else 1
        prompts = (prompts if "--with-curated" in args else []) + fuzz(n, seed)
    results = [r for r in (describe(p) for p in prompts) if r is not None]
    with open(out, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=0)
    print(len(results), "prompts,", sum("error" in r for r in results), "errors")


# ---- conditioning ------------------------------------------------------------------------------

def embed_main(args):
    import types

    import numpy as np
    import torch
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

    model, cases_path, ours = args[0], args[1], args[2]
    truncate = "--truncate" in args
    torch.set_grad_enabled(False)
    cases = json.load(open(cases_path))
    xl = os.path.isdir(os.path.join(model, "text_encoder_2"))
    pipe = types.SimpleNamespace(
        tokenizer=CLIPTokenizer.from_pretrained(os.path.join(model, "tokenizer")),
        text_encoder=CLIPTextModel.from_pretrained(os.path.join(model, "text_encoder"), torch_dtype=torch.float32))
    if xl:
        pipe.tokenizer_2 = CLIPTokenizer.from_pretrained(os.path.join(model, "tokenizer_2"))
        pipe.text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(
            os.path.join(model, "text_encoder_2"), torch_dtype=torch.float32)
    if "--bf16" in args:
        # oxinfer holds the linear layers' weights in bf16: round the reference's the same way.
        for te in [pipe.text_encoder] + ([pipe.text_encoder_2] if xl else []):
            for m in te.modules():
                if isinstance(m, torch.nn.Linear):
                    m.weight.data = m.weight.data.bfloat16().float()
    from compel import Compel, CompelForSD, CompelForSDXL, ReturnedEmbeddingsType

    if truncate:
        if xl:
            compel = Compel(tokenizer=[pipe.tokenizer, pipe.tokenizer_2],
                            text_encoder=[pipe.text_encoder, pipe.text_encoder_2],
                            returned_embeddings_type=ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED,
                            requires_pooled=[False, True])
        else:
            compel = Compel(tokenizer=pipe.tokenizer, text_encoder=pipe.text_encoder)

        def run(prompt, negative):
            out = []
            for t in [prompt] + ([negative] if negative is not None else []):
                r = compel(t)
                out.append(r if isinstance(r, tuple) else (r, None))
            if len(out) == 2 and out[0][0].shape != out[1][0].shape:
                raise RuntimeError("lengths differ (truncated prompts are 77 tokens)")
            return [(c[0], None if p is None else p[0]) for c, p in out]
    else:
        wrapper = CompelForSDXL(pipe) if xl else CompelForSD(pipe)

        def run(prompt, negative):
            r = wrapper(prompt, negative_prompt=negative)
            out = [(r.embeds[0], None if r.pooled_embeds is None else r.pooled_embeds[0])]
            if negative is not None:
                out.append((r.negative_embeds[0], None if r.negative_pooled_embeds is None else r.negative_pooled_embeds[0]))
            return out

    worst = 0.0
    worst_rest = [0.0]
    for i, case in enumerate(cases):
        try:
            got = run(case["prompt"], case.get("negative"))
        except Exception as e:  # noqa: BLE001
            print(f"{i}: compel fails: {type(e).__name__}: {e}"[:200])
            continue
        line = []
        for (ctx, pooled), name in zip(got, ["pos", "neg"]):
            path = os.path.join(ours, f"{i}_{name}.f32")
            if not os.path.exists(path):
                line.append(f"{name}: no dump")
                continue
            mine = np.fromfile(path, dtype=np.float32).reshape(-1, ctx.shape[-1]) if os.path.getsize(path) else None
            ref = ctx.float().numpy()
            if mine is None or mine.shape != ref.shape:
                line.append(f"{name}: shape {None if mine is None else mine.shape} vs {ref.shape}")
                worst = float("inf")
                continue
            d = float(np.abs(mine - ref).max())
            worst = max(worst, d)
            # The start token's rows are large (hundreds): also the largest difference elsewhere.
            d_rest = float(np.abs(mine - ref)[np.abs(ref).max(axis=1) < 100].max())
            worst_rest[0] = max(worst_rest[0], d_rest)
            line.append(f"{name} {ref.shape[0]} tokens max|d| {d:.2e} (max|ref| {float(np.abs(ref).max()):.0f}; "
                        f"rows under 100: {d_rest:.2e})")
            if pooled is not None:
                mp = np.fromfile(os.path.join(ours, f"{i}_{name}_pooled.f32"), dtype=np.float32)
                dp = float(np.abs(mp - pooled.float().numpy()).max())
                worst = max(worst, dp)
                line.append(f"pooled {dp:.2e}")
        print(f"{i}: {case['prompt'][:60]!r}: " + ", ".join(line))
    print(f"worst max|d| {worst:.2e}, {worst_rest[0]:.2e} outside the start tokens' rows")


if __name__ == "__main__":
    {"parse": parse_main, "embed": embed_main}[sys.argv[1]](sys.argv[2:])
