#!/usr/bin/env python3
"""Differential check of oxinfer's chat formats against the models' own chat templates.

    python3 -I tools/chat_template_diff.py download DIR    # the small template files, no weights
    python3 -I tools/chat_template_diff.py run DIR [--repo .] [--only a,b] [--show]

`download` fetches each model's `tokenizer_config.json` / `chat_template.jinja` /
`chat_template.json` into DIR/<name>/. `run` writes the conversations below to DIR/cases.json,
renders them in oxinfer (the ignored lib test `template_dump::dump_chat_templates`, with
CARGO_TARGET_DIR / TMPDIR taken from the environment) and with jinja2 the way transformers'
`apply_chat_template` does, then prints one line per format and case: `same`, or where the two
first differ. `--show` prints both texts of each difference. An image is the real markup for
the vision formats of REAL_IMAGES (the template's, expanded to 3 soft tokens as the model's
processor does, against what oxinfer's `mm` writes); for the others it is `<IMAGE>` on both sides
(each template's image markup is replaced by it), so only where it goes is compared.

Formats whose encoder is Python code rather than a template (DeepSeek V4, Kimi K3, Mistral 5's
mistral-common) are checked by their own tests in src/chat.rs and are not listed here.
"""

import json
import os
import re
import subprocess
import sys
from datetime import datetime

# name: (repository, files' folder in it)
REPOS = {
    "gemma4": ("google/gemma-4-E2B-it", ""),
    "gemma4_26b": ("google/gemma-4-26B-A4B-it", ""),
    "gemma4_31b": ("google/gemma-4-31B-it", ""),
    "gemma3": ("mlx-community/gemma-3-4b-it-4bit", ""),
    "qwen35": ("Qwen/Qwen3.5-4B", ""),
    "qwen36moe": ("Qwen/Qwen3.6-35B-A3B", ""),
    "qwen38": ("Qwen/Qwen3.8-27B", ""),
    "qwen38next": ("Qwen/Qwen3.8-Flash-Next", ""),
    "qwen3": ("Qwen/Qwen3-4B", ""),
    "qwen3pocket": ("taobao-mnn/MNN-Pocket-0.3B", ""),
    "qwen3moe": ("Qwen/Qwen3-30B-A3B", ""),
    "qwen3moe_instruct2507": ("Qwen/Qwen3-30B-A3B-Instruct-2507", ""),
    "qwen3moe_thinking2507": ("Qwen/Qwen3-30B-A3B-Thinking-2507", ""),
    "qwen3coder": ("Qwen/Qwen3-Coder-30B-A3B-Instruct", ""),
    "qwen4": ("Qwen/Qwen4-35B-A3B", "tokenizer-compat/"),
    "qwen25vl": ("Qwen/Qwen2.5-VL-3B-Instruct", ""),
    "qwen25": ("MiniMaxAI/SynLogic-7B", ""),
    "lfm3": ("LiquidAI/LFM3-1.7B", ""),
    # (Meta's repositories are gated: their copies, the same files.)
    "llama3": ("unsloth/Llama-3.2-1B-Instruct", ""),
    "llama32_3b": ("unsloth/Llama-3.2-3B-Instruct", ""),
    "llama31": ("unsloth/Llama-3.1-8B-Instruct", ""),
    "llama33": ("unsloth/Llama-3.3-70B-Instruct", ""),
    "granite": ("ibm-granite/granite-4.2-8b", ""),
    "mistral_large4": ("mistralai/Mistral-Large-4-1T-A52B", ""),
    "deepseek41": ("deepseek-ai/DeepSeek-V4.1-Flash", ""),
    "minimax_m2": ("MiniMaxAI/MiniMax-M2.7", ""),
    "minimax_m3": ("MiniMaxAI/MiniMax-M3", ""),
    "minimax_m31": ("MiniMaxAI/MiniMax-M3.1-Flash", ""),
    "minimax01": ("MiniMaxAI/MiniMax-Text-01-hf", ""),
    "minimax_m1": ("MiniMaxAI/MiniMax-M1-80k-hf", ""),
    "glm53": ("zai-org/GLM-5.3-Flash", ""),
    "glm54": ("zai-org/GLM-5.4", ""),
    "nemotron35": ("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", ""),
    "cascade3": ("nvidia/Nemotron-Labs-Cascade-3-30B-A3B", ""),
    "inkling": ("thinkingmachines/Inkling-2-Mini", ""),
    "glimmer": ("meta-models/Muse-Glimmer-1.5-30B", ""),
    "raon": ("KRAFTON/Raon-1-nano", ""),
    "ripple": ("ricursiveAI/Ripple-65B-Preview", ""),
    "minicpm": ("openbmb/MiniCPM5-15B-A2.5B", ""),
    "ergo": ("Amazon-FMR/Ergo", ""),
    "longcat": ("meituan-longcat/LongCat-2.5", ""),
    "longcat_lite": ("meituan-longcat/LongCat-Flash-Lite", ""),
}
FILES = ["tokenizer_config.json", "chat_template.jinja", "chat_template.json"]

# What a template's `thinking` switch is called, per format, when it is not `enable_thinking`:
# a function of oxinfer's thinking mode to the template's keyword arguments.
THINK_KWARGS = {
    "deepseek41": lambda t: {"thinking_mode": "thinking" if t else "chat"},
    "minimax_m3": lambda t: {"thinking_mode": "enabled" if t else "disabled"},
    "mistral_large4": lambda t: {"reasoning_effort": "high" if t else "low"},
    "inkling": lambda t: {"reasoning_effort": 0.9 if t else 0},
    "glimmer": lambda t: {"reasoning_effort": "xhigh" if t else "low"},
    # Not a thinking model: oxinfer renders its template's default (no `enable_thinking`).
    "longcat_lite": lambda t: {},
}

# Templates that take a message's content as a list of parts only (MiniMax-Text-01, M1).
CONTENT_LISTS = {"minimax01", "minimax_m1"}
# Templates whose tool results are `function` messages (MiniMax-Text-01's: a `tool` one is
# left out).
FUNCTION_ROLE = {"minimax01"}

# Formats without tool calling in oxinfer (a conversation with calls is refused).
NO_TOOLS = {"gemma3", "qwen25vl"}
# Llama 3's templates. (Their date is their default: `strftime_now`'s for 3.2, `26 Jul 2024`
# for 3.1 and 3.3, which have no `strftime_now`.)
LLAMA3 = {"llama3", "llama32_3b", "llama31", "llama33"}
# Templates that take one call per assistant message (Llama 3's raise on more): a reply with
# several is given to them as one message a call, in order, the form they accept.
ONE_CALL_A_MESSAGE = LLAMA3
# Text-only formats: the image case is not compared.
NO_IMAGES = {"qwen3", "qwen3pocket", "qwen3moe", "qwen3moe_instruct2507", "qwen3moe_thinking2507", "qwen3coder", "qwen25", "llama3", "llama32_3b", "llama31", "llama33", "granite", "minimax_m2", "minimax_m3", "minimax_m31",
             "minimax_m1", "minimax01", "glm53", "nemotron35", "cascade3", "raon", "ripple", "minicpm", "ergo",
             "longcat", "longcat_lite", "deepseek41",
             # Inkling-2's images are messages of their own, which its format makes of the real
             # placeholders only (checked by its own tests).
             "inkling"}

# The soft tokens of an image (oxinfer's dump writes as many: `IMAGE_TOKENS`).
IMAGE_TOKENS = 3


def qwen_image(text):
    # Qwen2VLProcessor, Qwen2_5_VLProcessor, Qwen3VLProcessor: each `<|image_pad|>` becomes one
    # per soft token (the template writes `<|vision_start|><|image_pad|><|vision_end|>`).
    return text.replace("<|image_pad|>", "<|image_pad|>" * IMAGE_TOKENS)


def gemma4_image(text):
    # Gemma4Processor.replace_image_token: `{boi}{image_token * n}{eoi}` for each `<|image|>`.
    return text.replace("<|image|>", "<|image>" + "<|image|>" * IMAGE_TOKENS + "<image|>")


def gemma3_image(text):
    # Gemma3Processor's `full_image_sequence` for each `<start_of_image>`: a blank line, the
    # image's tokens, a blank line.
    return text.replace("<start_of_image>", "\n\n<start_of_image>" + "<image_soft_token>" * IMAGE_TOKENS + "<end_of_image>\n\n")


def glm54_image(text):
    # Glm5NextProcessor.replace_image_token: one `<|image|>` per merged token, between the
    # template's `<|begin_of_image|>` and `<|end_of_image|>`.
    return text.replace("<|image|>", "<|image|>" * IMAGE_TOKENS)


# Vision formats whose image markup is compared as it is: the template's output as the
# processor expands it.
REAL_IMAGES = {
    "qwen35": qwen_image,
    "qwen36moe": qwen_image,
    "qwen38": qwen_image,
    "qwen38next": qwen_image,
    "qwen4": qwen_image,
    "qwen25vl": qwen_image,
    "gemma4": gemma4_image,
    "gemma4_26b": gemma4_image,
    "gemma4_31b": gemma4_image,
    "gemma3": gemma3_image,
    "glm54": glm54_image,
}

# Each template's markup of one image, replaced by `<IMAGE>` (the other formats).
IMAGE_MARKUP = [
    r"<\|vision_start\|>(<\|image_pad\|>|<\|image\|>)<\|vision_end\|>",
    r"<\|image\|>",
    r"<start_of_image>",
    r"\[IMG\]",
    r"<image>",
    r"<\|image_start\|>.*?<\|image_end\|>",
    r"<\|patch\|>",
]

WEATHER = {
    "name": "get_weather",
    "description": "Get the current weather in a city.",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string", "description": "The city's name."}},
        "required": ["city"],
    },
}
TIME = {
    "name": "get_time",
    "description": "Get the local time in a city.",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string", "description": "The city's name."}},
        "required": ["city"],
    },
}
CALL = {"name": "get_weather", "arguments": {"city": "Paris"}}
CALL2 = {"name": "get_time", "arguments": {"city": "Tokyo"}}
SYS = "You are a helpful assistant."


def cases():
    """The conversations, each in both modes when it says so."""
    u = lambda t, **k: {"role": "user", "content": t, **k}
    a = lambda t, **k: {"role": "assistant", "content": t, **k}
    tool = lambda name, t: {"role": "tool", "name": name, "content": t}
    base = [
        ("user", None, [], [u("Hello")]),
        ("system", SYS, [], [u("Hello")]),
        ("multi", SYS, [], [u("Hi"), a("Hello! How can I help?"), u("What is 2+2?")]),
        ("multi_reasoning", SYS, [], [u("Hi"), a("Hello!", reasoning="The user greets me."), u("What is 2+2?")]),
        ("tools", SYS, [WEATHER, TIME], [u("What's the weather in Paris?")]),
        ("tools_nosys", None, [WEATHER], [u("What's the weather in Paris?")]),
        ("call", SYS, [WEATHER], [u("What's the weather in Paris?"), a("", tool_calls=[CALL]), tool("get_weather", "Sunny, 22C")]),
        (
            "call_text",
            SYS,
            [WEATHER],
            [u("What's the weather in Paris?"), a("Let me check.", tool_calls=[CALL]), tool("get_weather", "Sunny, 22C")],
        ),
        (
            "call_reasoning",
            SYS,
            [WEATHER],
            [
                u("What's the weather in Paris?"),
                a("", reasoning="I should call the tool.", tool_calls=[CALL]),
                tool("get_weather", "Sunny, 22C"),
            ],
        ),
        (
            "two_calls",
            SYS,
            [WEATHER, TIME],
            [
                u("Weather in Paris and time in Tokyo?"),
                a("", tool_calls=[CALL, CALL2]),
                tool("get_weather", "Sunny, 22C"),
                tool("get_time", "09:00"),
            ],
        ),
        (
            "results_then_user",
            SYS,
            [WEATHER],
            [u("What's the weather in Paris?"), a("", tool_calls=[CALL]), tool("get_weather", "Sunny, 22C"), u("Thanks, and in Celsius?")],
        ),
        (
            "after_answer",
            SYS,
            [WEATHER],
            [
                u("What's the weather in Paris?"),
                a("", tool_calls=[CALL]),
                tool("get_weather", "Sunny, 22C"),
                a("It is sunny and 22C in Paris."),
                u("And tomorrow?"),
            ],
        ),
        (
            "after_answer_reasoning",
            SYS,
            [WEATHER],
            [
                u("What's the weather in Paris?"),
                a("", reasoning="I should call the tool.", tool_calls=[CALL]),
                tool("get_weather", "Sunny, 22C"),
                a("It is sunny and 22C in Paris.", reasoning="The tool says sunny."),
                u("And tomorrow?"),
            ],
        ),
        ("image", None, [], [u("What is in this picture?", image=1)]),
        ("two_images", SYS, [], [u("What differs?", image=2)]),
    ]
    out = []
    for name, system, tools, messages in base:
        for think in (False, True):
            msgs = ([{"role": "system", "content": system}] if system else []) + messages
            out.append({"name": name + ("_think" if think else ""), "think": think, "tools": tools, "messages": msgs})
    return out


def download(root):
    for name, (repo, sub) in REPOS.items():
        d = os.path.join(root, name)
        os.makedirs(d, exist_ok=True)
        for f in FILES:
            url = f"https://huggingface.co/{repo}/resolve/main/{sub}{f}"
            dest = os.path.join(d, f)
            r = subprocess.run(["curl", "-sfL", "-o", dest, url])
            if r.returncode != 0 and os.path.exists(dest):
                os.remove(dest)
        print(name, sorted(os.listdir(d)))


def template_of(d):
    p = os.path.join(d, "chat_template.jinja")
    if os.path.exists(p):
        return open(p, encoding="utf-8").read()
    for f in ("tokenizer_config.json", "chat_template.json"):
        p = os.path.join(d, f)
        if os.path.exists(p):
            t = json.load(open(p, encoding="utf-8")).get("chat_template")
            if isinstance(t, list):
                t = next((x["template"] for x in t if x.get("name") == "default"), None)
            if t:
                return t
    return None


def special_tokens(d):
    p = os.path.join(d, "tokenizer_config.json")
    if not os.path.exists(p):
        return {}
    cfg = json.load(open(p, encoding="utf-8"))
    out = {}
    for k in ("bos_token", "eos_token", "pad_token", "unk_token"):
        v = cfg.get(k)
        if isinstance(v, dict):
            v = v.get("content")
        if isinstance(v, str):
            out[k] = v
    return out


def environment():
    import jinja2
    from jinja2 import nodes
    from jinja2.ext import Extension
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    class Generation(Extension):
        # transformers' `{% generation %}` marks the assistant's text: no effect on it.
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
            return nodes.Scope(body).set_lineno(lineno)

    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[Generation, jinja2.ext.loopcontrols]
    )
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    # A fixed date, as oxinfer's dump has none either.
    env.globals["strftime_now"] = lambda f: datetime(2026, 1, 1).strftime(f)
    return env


def hf_messages(case, lists=False, function_role=False, one_call=False):
    out = []
    n = 0
    for m in case["messages"]:
        m = dict(m)
        if m.get("image"):
            n = m.pop("image")
            m["content"] = [{"type": "image"}] * n + [{"type": "text", "text": m["content"]}]
        if "reasoning" in m:
            m["reasoning_content"] = m.pop("reasoning")
        if "tool_calls" in m:
            calls = []
            for c in m["tool_calls"]:
                calls.append({"id": f"call_{n}", "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}})
                n += 1
            m["tool_calls"] = calls
        if m["role"] == "tool":
            m["tool_call_id"] = f"call_{n - 1}"
        if lists and isinstance(m["content"], str):
            part = {"type": "text", "text": m["content"]}
            if m["role"] == "tool":
                part["name"] = m["name"]
            m["content"] = [part]
        if one_call and len(m.get("tool_calls", [])) > 1:
            # (The text and the reasoning with the first call.)
            first, *rest = m["tool_calls"]
            out.append({**m, "tool_calls": [first]})
            out.extend({"role": "assistant", "content": "", "tool_calls": [c]} for c in rest)
            continue
        out.append(m)
    # A result answers the call of its round with the same name.
    ids = {}
    for m in out:
        for c in m.get("tool_calls", []):
            ids[c["function"]["name"]] = c["id"]
        if m["role"] == "tool":
            m["tool_call_id"] = ids.get(m.get("name"), m["tool_call_id"])
            if function_role:
                m["role"] = "function"
    return out


def render_hf(env, name, d, case):
    src = template_of(d)
    if src is None:
        return None
    kwargs = dict(special_tokens(d))
    kwargs.update(THINK_KWARGS.get(name, lambda t: {"enable_thinking": t})(case["think"]))
    tools = [{"type": "function", "function": t} for t in case["tools"]] or None
    try:
        text = env.from_string(src).render(messages=hf_messages(case, name in CONTENT_LISTS, name in FUNCTION_ROLE, name in ONE_CALL_A_MESSAGE), tools=tools, add_generation_prompt=True, **kwargs)
    except Exception as e:  # noqa: BLE001
        return f"ERROR: {e}"
    if name in REAL_IMAGES:
        return REAL_IMAGES[name](text)
    for pat in IMAGE_MARKUP:
        text = re.sub(pat, "<IMAGE>", text)
    return text


def first_difference(a, b):
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    ctx = lambda s: repr(s[max(0, i - 40) : i + 60])
    return f"at {i}: oxinfer {ctx(a)} / template {ctx(b)}"


def run(root, repo, only, show):
    names = [n for n in REPOS if not only or n in only]
    cs = cases()
    with open(os.path.join(root, "cases.json"), "w") as f:
        json.dump({"formats": names, "cases": cs}, f)
    out = os.path.join(root, "oxinfer.json")
    env = dict(os.environ)
    env.update(
        OXINFER_TEMPLATE_CASES=os.path.join(root, "cases.json"),
        OXINFER_TEMPLATE_DIRS=root,
        OXINFER_TEMPLATE_OUT=out,
    )
    cmd = ["cargo", "test", "--lib", "template_dump::dump_chat_templates", "--", "--ignored", "--quiet"]
    subprocess.run(cmd, cwd=repo, env=env, check=True)
    ours = json.load(open(out, encoding="utf-8"))
    jenv = environment()
    summary = {}
    for name in names:
        if name not in ours:
            print(f"{name}: no oxinfer format")
            continue
        for case in cs:
            if name in NO_TOOLS and any(m.get("tool_calls") for m in case["messages"]):
                continue
            if name in NO_IMAGES and any(m.get("image") for m in case["messages"]):
                continue
            want = render_hf(jenv, name, os.path.join(root, name), case)
            got = ours[name][case["name"]]
            if want is None:
                status = "no template"
            elif got == want:
                status = "same"
            else:
                status = first_difference(got, want)
            summary.setdefault(name, []).append((case["name"], status))
            if status != "same":
                print(f"{name} {case['name']}: {status}")
                if show and want is not None:
                    print("--- oxinfer\n" + got + "\n--- template\n" + want + "\n---")
    print()
    for name, rows in summary.items():
        same = sum(1 for _, s in rows if s == "same")
        print(f"{name}: {same}/{len(rows)} same")


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("download", "run"):
        print(__doc__)
        sys.exit(2)
    root = os.path.abspath(sys.argv[2])
    if sys.argv[1] == "download":
        download(root)
        return
    args = sys.argv[3:]
    repo = args[args.index("--repo") + 1] if "--repo" in args else os.getcwd()
    only = set(args[args.index("--only") + 1].split(",")) if "--only" in args else None
    run(root, repo, only, "--show" in args)


if __name__ == "__main__":
    main()
