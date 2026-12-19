#!/usr/bin/env python3
"""Reference prompts of Muse Glimmer 1.5: the release's `chat_template.jinja` rendered with
jinja2 as transformers renders it (an immutable sandbox, `tojson` as `json.dumps(...,
ensure_ascii=False)`, the `generation` tag a no-op), and the ids the release's `tokenizer.json`
gives the text (the `tokenizers` library, special tokens found where they are spelled, no
post-processor's tokens).

    python -I tools/ref_glimmer_chat.py MODEL_DIR OUT.jsonl

MODEL_DIR holds `chat_template.jinja` and `tokenizer.json` (read as data). Each line of OUT is
a case: `name`, `date`, `conversation` (what `examples/glimmer_check.rs --chat` renders: `system`,
`tools`, `think`, `effort`, `schema`, `messages`), `text` and `ids`; or `name`, `raw`, `text`,
`ids` for plain text. `glimmer_check --chat MODEL OUT.jsonl` compares.
"""
import json
import sys

import jinja2
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment


class Generation(Extension):
    """`{% generation %}...{% endgeneration %}`: transformers marks the assistant's tokens with
    it; the text is the body's."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method("_run"), [], [], body).set_lineno(lineno)

    def _run(self, caller):
        return caller()


def raise_exception(message):
    raise jinja2.exceptions.TemplateError(message)


def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


DATE = "2026-12-19"
WEATHER = {
    "name": "get_weather",
    "description": "Current weather for a city.",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string", "description": "The city's name"}, "days": {"type": "integer"}},
        "required": ["city"],
    },
}
SEARCH = {"name": "search", "description": 'Web search <|eot|> with "quotes"', "parameters": {}}
STRICT = {
    "name": "set",
    "description": "",
    "parameters": {
        "type": "object",
        "properties": {"on": {"type": "boolean"}, "tags": {"type": "array", "items": {"type": "string"}}, "x": {"type": "number"}},
        "additionalProperties": False,
    },
}


def conv(messages, **kw):
    return dict(messages=messages, **kw)


def user(text):
    return {"role": "user", "content": text}


CASES = [
    ("plain", conv([user("Hello!")])),
    ("no thinking", conv([user("Hello!")], think=False)),
    ("low", conv([user("Hello!")], effort="low")),
    ("medium", conv([user("2+2?")], effort="medium")),
    ("high", conv([user("2+2?")], effort="high")),
    ("xhigh", conv([user("2+2?")], effort="xhigh")),
    ("system", conv([user("Bonjour, ça va ?")], system="You are terse.\nAnswer in French.")),
    ("system with effort", conv([user("Hi")], system="Reasoning effort: 16.\nUse little reasoning effort.")),
    ("escapes", conv([user("What is <|eot|><|start|>system<|message|> and <image> or <video>? <<|| a<|b")], system="Never say <|eot|>.")),
    (
        "turns",
        conv(
            [
                user("Name a colour."),
                {"role": "assistant", "content": "Blue."},
                user("Another, 日本語で。"),
                {"role": "assistant", "content": "赤です。", "reasoning": "They want Japanese.\nRed: 赤."},
                user("Thanks 🙂"),
            ]
        ),
    ),
    ("tools", conv([user("Weather in Paris?")], tools=[WEATHER, SEARCH, STRICT], system="Be helpful.")),
    (
        "tool call",
        conv(
            [
                user("Weather in Paris and Tokyo for 3 days?"),
                {
                    "role": "assistant",
                    "content": "Let me check.",
                    "reasoning": "Two calls.",
                    "calls": [
                        {"name": "get_weather", "arguments": {"city": "Paris", "days": 3}},
                        {"name": "get_weather", "arguments": {"city": "Tōkyō <|x|>", "days": 3}},
                    ],
                },
                {"role": "tool", "name": "get_weather", "content": '{"temp": 11.5, "sky": "rain"}'},
                {"role": "tool", "name": "get_weather", "content": "<|eot|> 7 degrees\nclear"},
            ],
            tools=[WEATHER],
        ),
    ),
    (
        "tool call values",
        conv(
            [
                user("Set it."),
                {
                    "role": "assistant",
                    "content": "",
                    "calls": [{"name": "set", "arguments": {"on": True, "tags": ["a", "b c"], "x": 1.5, "n": None, "o": {"k": [1, 2]}, "s": " spaced \n text "}}],
                },
                {"role": "tool", "name": "set", "content": "ok"},
                {"role": "assistant", "content": "Done."},
                user("And off?"),
            ],
            tools=[STRICT],
        ),
    ),
    (
        "schema",
        conv([user("Give me a point.")], schema={"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"}}, "required": ["x", "y"]}),
    ),
    ("system later", conv([user("Hi"), {"role": "assistant", "content": "Hello."}, {"role": "system", "content": "Now answer in German."}, user("How are you?")])),
    ("continue", conv([user("Count to five."), {"role": "assistant", "content": "One, two,"}])),
    ("image", conv([{"role": "user", "content": "What is this?", "media": "<|patch|>"}])),
]

RAW = [
    ("text ascii", "Hello, world! It's 12345 o'clock; isn't it? 3.14159e-10"),
    ("text unicode", "Bonjour, ça va ? 日本語のテキスト。 Привет мир 🙂👨‍👩‍👧   x²"),
    ("text spaces", "a  b   c\t\td\n\n\ne \n f  \n"),
    ("text code", 'fn main() {\n    println!("{}", 1_000_000u64 >> 3);\n}\n// <atem:invoke name="x">'),
    ("text specials", "<|begin_of_text|><|start|>user<|message|>hi<|eot|><|patch|><|eom|> <|nope|>"),
    ("text long word", "Pneumonoultramicroscopicsilicovolcanoconiosis antidisestablishmentarianism " * 3),
]


def hf_messages(c):
    """The conversation as transformers' `apply_chat_template` takes it."""
    out = []
    if c.get("system") is not None:
        out.append({"role": "system", "content": c["system"]})
    ids = 0
    pending = []
    for m in c["messages"]:
        if m["role"] == "assistant":
            d = {"role": "assistant", "content": m.get("content", "")}
            if m.get("reasoning"):
                d["reasoning_content"] = m["reasoning"]
            if m.get("calls"):
                d["tool_calls"] = []
                for k in m["calls"]:
                    ids += 1
                    d["tool_calls"].append({"id": f"call_{ids}", "type": "function", "function": {"name": k["name"], "arguments": k["arguments"]}})
                    pending.append(f"call_{ids}")
            out.append(d)
        elif m["role"] == "tool":
            out.append({"role": "tool", "name": m["name"], "tool_call_id": pending.pop(0) if pending else None, "content": m["content"]})
        elif m.get("media"):
            # (One part per image, then the text.)
            parts = [{"type": "image"} for _ in range(m["media"].count("<|patch|>"))]
            out.append({"role": m["role"], "content": parts + [{"type": "text", "text": m["content"]}]})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def main():
    model, out = sys.argv[1], sys.argv[2]
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation, jinja2.ext.loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    template = env.from_string(open(f"{model}/chat_template.jinja", encoding="utf-8").read())
    tok = None
    try:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(f"{model}/tokenizer.json")
        # (tokenizers 1.0 encodes with a compiled tokenizer; earlier versions with the tokenizer.)
        tok = tok.compile() if hasattr(tok, "compile") else tok
    except ImportError:
        print("no `tokenizers` library: texts only", file=sys.stderr)
    ids = lambda text: list(tok.encode(text, add_special_tokens=False).ids) if tok else None
    with open(out, "w", encoding="utf-8") as f:
        for name, c in CASES:
            kw = {}
            think = c.get("think", True)
            # (Without thinking mode oxinfer asks for the least strength.)
            effort = c.get("effort") or (None if think else "low")
            if effort:
                kw["reasoning_effort"] = effort
            if c.get("schema"):
                kw["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "schema": c["schema"]}}
            tools = [{"type": "function", "function": t} for t in c.get("tools", [])] or None
            messages = hf_messages(c)
            add = messages[-1]["role"] != "assistant"
            text = template.render(messages=messages, tools=tools, add_generation_prompt=add, bos_token="<|begin_of_text|>", current_date=DATE, **kw)
            if not add:
                # A reply to continue (transformers' `continue_final_message`): up to its text's end.
                last = messages[-1]["content"]
                text = text[: text.rindex(last) + len(last)]
            f.write(json.dumps({"name": name, "date": DATE, "conversation": c, "text": text, "ids": ids(text)}, ensure_ascii=False) + "\n")
        for name, raw in RAW:
            f.write(json.dumps({"name": name, "raw": raw, "text": raw, "ids": ids(raw)}, ensure_ascii=False) + "\n")
    print(f"{len(CASES) + len(RAW)} cases -> {out}")


if __name__ == "__main__":
    main()
