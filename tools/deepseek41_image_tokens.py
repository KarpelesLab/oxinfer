#!/usr/bin/env python3
"""Token ids of DeepSeek V4.1's own encoder (`encoding/encoding.py` of `-1214`:
`encode_messages` then `tokenize_prompt`) for chat requests with images among their content
blocks, for the check of the order the server and the engine keep them in
(`server::openai::tests::deepseek41_content_blocks_match_encoder`).

  python3 -I tools/deepseek41_image_tokens.py --encoding DIR/encoding/encoding.py \
      --tokenizer DIR/tokenizer.json --small tests/data/deepseek41_tokenizer_small.json \
      > tests/data/deepseek41_image_tokens.json

Needs `tokenizers`. `--small` is the cut-down tokenizer `tools/deepseek41_tokens.py` writes.
On stdout `{"cases": [...], "rejected": [...]}`:

- `cases`: a request body of the OpenAI chat API or of the Anthropic Messages API (`api`,
  `body`) and what the encoder makes of its messages in chat mode, or thinking mode when the
  body says `"think": true`: the text (an image is one `<｜deepseek_image｜>`; the model widens
  it to the positions of its span), the control tokens' byte ranges (`spans`), the ids with the
  real tokenizer (`ids`) and the small one (`small`), and whether the ids differ from the text
  encoded as one string (`differs`).
- `rejected`: message lists the encoder refuses, with its error: the image placeholder spelled
  in text.
"""
import argparse
import importlib.util
import json
import sys

from tokenizers import Tokenizer

PNG = "data:image/png;base64,AAAA"
IMAGE = "<｜deepseek_image｜>"


def text(t):
    return {"type": "text", "text": t}


def image_url():
    return {"type": "image_url", "image_url": {"url": PNG}}


def image():
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}


def user(content):
    return {"role": "user", "content": content}


def assistant(content):
    return {"role": "assistant", "content": content}


def openai(name, messages, think=False, tools=None):
    body = {"model": "m", "think": think, "messages": messages}
    if tools:
        body["tools"] = [{"type": "function", "function": t} for t in tools]
    return {"name": name, "api": "openai", "body": body}


def anthropic(name, messages, system=None, tools=None):
    body = {"model": "m", "max_tokens": 8, "messages": messages}
    if system is not None:
        body["system"] = system
    if tools:
        body["tools"] = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tools]
    return {"name": name, "api": "anthropic", "body": body}


WEATHER = {
    "name": "get_weather",
    "description": "Weather of a city.",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
        "required": ["city"],
    },
}


def calling(text, city, call_id="call_1", reasoning=None):
    """An assistant message of the OpenAI API that calls the weather tool."""
    call = {"id": call_id, "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": city})}}
    m = {"role": "assistant", "content": text, "tool_calls": [call]}
    if reasoning is not None:
        m["reasoning_content"] = reasoning
    return m


def result(text, call_id="call_1"):
    return {"role": "tool", "tool_call_id": call_id, "content": text}


CASES = [
    openai("image, text", [user([image_url(), text("What is this?")])]),
    openai("text, image", [user([text("What is this?"), image_url()])]),
    openai("text, image, text", [user([text("Look at this picture."), image_url(), text("What is in it?")])]),
    openai("text, image, text, thinking", [user([text("Look at this picture."), image_url(), text("What is in it?")])], think=True),
    openai("image alone", [user([image_url()])]),
    openai("two images", [user([image_url(), image_url()])]),
    openai(
        "image, text, image, text; system",
        [
            {"role": "system", "content": "Be brief."},
            user([image_url(), text("The first.\n"), image_url(), text("\nAnd the second: what differs?")]),
        ],
    ),
    openai("text parts only", [user([text("One."), text("Two."), text("")])]),
    openai("text starting with newlines after an image", [user([image_url(), text("\n\n  What?")])]),
    openai(
        "two turns, an image in each",
        [
            user([text("First:"), image_url()]),
            assistant("A carrot."),
            user([image_url(), text("and this one?"), image_url(), text("Compare the three.")]),
        ],
    ),
    openai("consecutive user messages", [user("Here is a picture."), user([image_url()]), user("What is it?")]),
    openai("the placeholder spelled in an earlier reply's turn", [user([image_url(), text("ok?")]), assistant("yes"), user("and <think> now?")]),
    anthropic("anthropic: text, image, text", [user([text("Look at this picture."), image(), text("What is in it?")])], system="Be brief."),
    anthropic("anthropic: image alone, then text in a second message", [user([image()]), user("What is it?")]),
    anthropic(
        "anthropic: two turns",
        [user([image(), text("What is it?")]), assistant([text("A carrot.")]), user([text("And this?"), image()])],
    ),
    # Through the whole conversation: tool results and the user message after them are one
    # message's blocks, a system message stands where it is, past reasoning is kept or dropped.
    openai(
        "a tool result, then an image and a question",
        [user("Paris?"), calling("", "Paris"), result("sunny"), user([image_url(), text("Like this picture?")])],
        tools=[WEATHER],
    ),
    openai(
        "a tool result, then text, an image and text, thinking",
        [
            user([text("Here:"), image_url()]),
            calling("Let me check.", "Paris", reasoning="A city."),
            result("sunny"),
            user([text("Compare with"), image_url(), text("please.")]),
        ],
        think=True,
        tools=[WEATHER],
    ),
    openai(
        "a tool result, then an image, without declared tools",
        [user("Paris?"), calling("", "Paris"), result("sunny"), user([image_url()])],
    ),
    openai(
        "a system message among the others, then text and an image",
        [
            user([image_url(), text("What is it?")]),
            assistant("A carrot."),
            {"role": "system", "content": "Be exact."},
            user([text("And this?"), image_url()]),
        ],
    ),
    openai(
        "thinking, two turns with images, the reasoning sent back",
        [
            {"role": "system", "content": "Be brief."},
            user([text("First:"), image_url()]),
            {"role": "assistant", "content": "A carrot.", "reasoning_content": "Orange."},
            user([image_url(), text("and this one?")]),
        ],
        think=True,
    ),
    openai(
        "consecutive user messages around an image, after a reply",
        [user("Hi"), assistant("Hello."), user("Look."), user([image_url(), text("And")]), user([text("this:"), image_url()])],
    ),
    anthropic(
        "anthropic: a tool result with an image and text in one message",
        [
            user("Paris?"),
            assistant([text("Checking."), {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}]),
            user([{"type": "tool_result", "tool_use_id": "toolu_1", "content": "sunny"}, image(), text("Like this?")]),
        ],
        system="Be brief.",
        tools=[WEATHER],
    ),
]

REJECTED = [
    ("the placeholder in a string content", [user(f"What is {IMAGE}?")]),
    ("the placeholder in a text block", [user([text(f"What is {IMAGE}?"), image_url()])]),
]


def reference_messages(c):
    """The request's messages as the encoder takes them: content blocks as they are (it reads
    OpenAI's and Anthropic's image blocks), Anthropic's `system` as a system message, the tools
    declared in the system message that opens the conversation (an empty one without a system
    prompt), an assistant message's text blocks as their text, its calls with their arguments
    as an object, and Anthropic's `tool_result` blocks as tool messages before the rest of
    their message."""
    body = c["body"]
    out = []
    if body.get("system") is not None:
        out.append({"role": "system", "content": body["system"]})
    for m in body["messages"]:
        if m["role"] == "assistant":
            r = {"role": "assistant", "content": m["content"]}
            calls = []
            if isinstance(m["content"], list):
                r["content"] = "".join(b["text"] for b in m["content"] if b["type"] == "text")
                for b in m["content"]:
                    if b["type"] == "tool_use":
                        calls.append({"id": b["id"], "type": "function", "function": {"name": b["name"], "arguments": b["input"]}})
            for t in m.get("tool_calls", []):
                f = t["function"]
                calls.append({"id": t["id"], "type": "function", "function": {"name": f["name"], "arguments": json.loads(f["arguments"])}})
            if calls:
                r["tool_calls"] = calls
            if "reasoning_content" in m:
                r["reasoning_content"] = m["reasoning_content"]
            out.append(r)
        elif m["role"] == "user" and isinstance(m["content"], list):
            rest = []
            for b in m["content"]:
                if b["type"] == "tool_result":
                    out.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": b["content"]})
                else:
                    rest.append(b)
            if rest:
                out.append({"role": "user", "content": rest})
        else:
            out.append(m)
    tools = []
    for t in body.get("tools", []):
        f = t.get("function") or {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}
        tools.append({"type": "function", "function": f})
    if tools:
        if not out or out[0]["role"] != "system":
            out.insert(0, {"role": "system", "content": ""})
        out[0] = dict(out[0], tools=tools)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoding", required=True, help="encoding/encoding.py of the checkpoint")
    ap.add_argument("--tokenizer", required=True, help="the checkpoint's tokenizer.json")
    ap.add_argument("--small", required=True, help="the cut-down tokenizer of tools/deepseek41_tokens.py")
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("encoding", a.encoding)
    enc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(enc)

    class Fast:
        """What `tokenize_prompt` asks of a transformers fast tokenizer."""

        def __init__(self, backend):
            self.backend_tokenizer = backend

    real = Fast(Tokenizer.from_file(a.tokenizer))
    small = Fast(Tokenizer.from_file(a.small))

    cases = []
    for c in CASES:
        mode = "thinking" if c["body"].get("think") else "chat"
        prompt, media = enc.encode_messages(reference_messages(c), thinking_mode=mode, return_multi_modal_data=True)
        s = str(prompt)
        at = lambda i: len(s[:i].encode("utf-8"))
        ids = enc.tokenize_prompt(prompt, real)
        assert s.count(IMAGE) == len(media["images"]) == ids.count(real.backend_tokenizer.token_to_id(IMAGE)), c["name"]
        cases.append(
            {
                **c,
                "text": s,
                "spans": [[at(b), at(e)] for b, e in prompt.special_spans],
                "ids": ids,
                "small": enc.tokenize_prompt(prompt, small),
                "differs": ids != real.backend_tokenizer.encode(s, add_special_tokens=False).ids,
            }
        )

    rejected = []
    for name, messages in REJECTED:
        try:
            enc.encode_messages(messages, thinking_mode="chat")
        except ValueError as e:
            rejected.append({"name": name, "messages": messages, "error": str(e)})
        else:
            raise AssertionError(f"{name}: the encoder took it")

    json.dump({"cases": cases, "rejected": rejected}, sys.stdout, ensure_ascii=False, separators=(",", ":"))
    sys.stdout.write("\n")
    n = sum(len(c["ids"]) for c in cases)
    d = sum(c["differs"] for c in cases)
    print(f"{len(cases)} cases, {n} tokens; {d} differ from the text encoded whole; {len(rejected)} rejected", file=sys.stderr)


if __name__ == "__main__":
    main()
