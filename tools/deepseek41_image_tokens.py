#!/usr/bin/env python3
"""Token ids of DeepSeek V4.1's own encoder (`encoding/encoding.py` of `-1214`:
`encode_messages` then `tokenize_prompt`) for chat requests as the servers take them: images
among the content blocks of user messages and of tool results, `latest_reminder` messages, a
message's `task`, `response_format` and `drop_thinking`. For the check of what the server and
the engine make of a request (`server::openai::tests::deepseek41_content_blocks_match_encoder`,
and over HTTP `deepseek41_requests_follow_the_encoder` of `tests/server.rs`).

  python3 -I tools/deepseek41_image_tokens.py --encoding DIR/encoding/encoding.py \
      --tokenizer DIR/tokenizer.json --small tests/data/deepseek41_tokenizer_small.json \
      > tests/data/deepseek41_image_tokens.json

Needs `tokenizers`. `--small` is the cut-down tokenizer `tools/deepseek41_tokens.py` writes.
On stdout `{"cases": [...], "rejected": [...]}`:

- `cases`: a request body of the OpenAI chat API or of the Anthropic Messages API (`api`,
  `body`) and what the encoder makes of its messages (`reference_messages`) in chat mode, or
  thinking mode when the body says `"think": true` (Anthropic: `"thinking"` enabled): the text (an image is one `<｜deepseek_image｜>`; the model widens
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


def openai(name, messages, think=False, tools=None, **fields):
    body = {"model": "m", "think": think, "messages": messages, **fields}
    if tools:
        body["tools"] = [{"type": "function", "function": t} for t in tools]
    return {"name": name, "api": "openai", "body": body}


def anthropic(name, messages, system=None, tools=None, think=False, **fields):
    body = {"model": "m", "max_tokens": 8, "messages": messages, **fields}
    if system is not None:
        body["system"] = system
    if think:
        body["thinking"] = {"type": "enabled", "budget_tokens": 1024}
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

# Images inside tool results: the blocks of a result in their order, the results in the order
# of the calls.
TWO_CALLS = {
    "role": "assistant",
    "content": "",
    "tool_calls": [
        {"id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "Paris"})}},
        {"id": "call_b", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "Rome"})}},
    ],
}
CASES += [
    openai(
        "a tool result with text and an image",
        [user("Paris?"), calling("", "Paris"), {"role": "tool", "tool_call_id": "call_1", "content": [text("A chart:"), image_url()]}],
        tools=[WEATHER],
    ),
    openai(
        "a tool result of an image alone, thinking, without declared tools",
        [user("Paris?"), calling("Checking.", "Paris", reasoning="A city."), {"role": "tool", "tool_call_id": "call_1", "content": [image_url()]}],
        think=True,
    ),
    openai(
        "two tool results with images in another order than the calls, then an image and a question",
        [
            user([text("Here:"), image_url()]),
            TWO_CALLS,
            {"role": "tool", "tool_call_id": "call_b", "content": [text("result b"), image_url(), text("(Rome)")]},
            {"role": "tool", "tool_call_id": "call_a", "content": [image_url(), text("result a")]},
            user([image_url(), text("Which is warmer?")]),
        ],
        tools=[WEATHER],
    ),
    openai(
        "a tool result of text blocks alone",
        [user("Paris?"), calling("", "Paris"), {"role": "tool", "tool_call_id": "call_1", "content": [text("sunny"), text("22 degrees")]}],
        tools=[WEATHER],
    ),
    anthropic(
        "anthropic: a tool result with an image, then text",
        [
            user("Paris?"),
            assistant([text("Checking."), {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}]),
            user([{"type": "tool_result", "tool_use_id": "toolu_1", "content": [text("A chart:"), image()]}, text("What does it show?")]),
        ],
        system="Be brief.",
        tools=[WEATHER],
    ),
    anthropic(
        "anthropic: two tool results, one with images, thinking",
        [
            user("Paris and Rome?"),
            assistant(
                [
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}},
                    {"type": "tool_use", "id": "toolu_2", "name": "get_weather", "input": {"city": "Rome"}},
                ]
            ),
            user(
                [
                    {"type": "tool_result", "tool_use_id": "toolu_2", "content": "rain"},
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": [image(), text("sunny"), image()]},
                ]
            ),
        ],
        tools=[WEATHER],
        think=True,
    ),
]

# `latest_reminder` messages, a message's task, the response format and `drop_thinking`.
REMINDER = {"role": "latest_reminder", "content": "2026-02-21,星期六,广州,App,中文"}
SCHEMA = {
    "type": "object",
    "properties": {
        "city": {"type": "string", "description": "La ville: é <｜User｜>"},
        "temp": {"type": "number"},
        "sky": {"type": "string", "enum": ["sunny", "rain"]},
    },
    "required": ["city", "temp"],
    "additionalProperties": False,
}
JSON_SCHEMA = {"type": "json_schema", "json_schema": {"name": "weather", "strict": True, "schema": SCHEMA}}
SYSTEM = {"role": "system", "content": "Be brief."}
THOUGHT = {"role": "assistant", "content": "Hello.", "reasoning_content": "A greeting."}
CASES += [
    openai("a latest_reminder message", [SYSTEM, REMINDER, user("Hi")]),
    openai("a latest_reminder message, an image, thinking", [REMINDER, user([image_url(), text("What is this?")])], think=True),
    openai("a latest_reminder message after a reply, tools", [SYSTEM, user("Hi"), assistant("Hello."), REMINDER, user("Paris?")], tools=[WEATHER]),
    anthropic("anthropic: a latest_reminder message", [REMINDER, user("Hi")], system="Be brief."),
    openai("a task: query", [SYSTEM, dict(user("世界著名温泉有哪些"), task="query")]),
    openai("a task: action, thinking", [dict(user("Famous hot springs?"), task="action")], think=True),
    openai("a task: action, answered, then a turn", [dict(user("Famous hot springs?"), task="action"), assistant("Search"), user("Go on")], think=True),
    openai("a task: title on a reply", [user("Hello"), dict(assistant("Hi there!"), task="title")]),
    openai("a task on a message with an image", [dict(user([image_url(), text("What is this?")]), task="domain")]),
    anthropic("anthropic: a task", [dict(user("Famous hot springs?"), task="read_url")], system="Be brief."),
    anthropic("anthropic: a task on a reply", [user("Hello"), dict(assistant([text("Hi there!")]), task="title")]),
    openai("a response format: a schema", [SYSTEM, user("Paris?")], response_format=JSON_SCHEMA),
    openai("a response format: a schema, no system message, thinking", [user("Paris?")], think=True, response_format=JSON_SCHEMA),
    openai("a response format: a schema, tools", [SYSTEM, user("Paris?")], tools=[WEATHER], response_format=JSON_SCHEMA),
    openai("a response format: a JSON object", [SYSTEM, user("Paris?")], response_format={"type": "json_object"}),
    openai("a response format: text", [SYSTEM, user("Paris?")], response_format={"type": "text"}),
    anthropic("anthropic: a response format", [user("Paris?")], system="Be brief.", response_format=JSON_SCHEMA),
    openai("past reasoning dropped", [SYSTEM, user("Hi"), THOUGHT, user("Bye")], think=True),
    openai("past reasoning kept: drop_thinking false", [SYSTEM, user("Hi"), THOUGHT, user("Bye")], think=True, drop_thinking=False),
    openai("past reasoning kept: drop_thinking false in chat_template_kwargs", [user("Hi"), THOUGHT, user("Bye")], think=True, chat_template_kwargs={"drop_thinking": False}),
    openai("drop_thinking true", [user("Hi"), THOUGHT, user("Bye")], think=True, drop_thinking=True),
    openai("drop_thinking false, chat mode", [user("Hi"), THOUGHT, user("Bye")], drop_thinking=False),
    openai(
        "everything: a reminder, a response format, kept reasoning, a tool result with an image",
        [
            SYSTEM,
            REMINDER,
            user("Hi"),
            THOUGHT,
            user([text("Paris?"), image_url()]),
            calling("Checking.", "Paris", reasoning="A city."),
            {"role": "tool", "tool_call_id": "call_1", "content": [text("A chart:"), image_url()]},
        ],
        think=True,
        drop_thinking=False,
        response_format=JSON_SCHEMA,
    ),
]

REJECTED = [
    ("the placeholder in a string content", [user(f"What is {IMAGE}?")]),
    ("the placeholder in a text block", [user([text(f"What is {IMAGE}?"), image_url()])]),
]


def response_format(body):
    """The request's `response_format` as the encoder's (a system message's field, written as
    JSON after "the following schema"): the schema of a `json_schema` format; for
    `json_object`, which names no schema, the schema of any object (oxinfer's choice: the
    encoder defines no such form); nothing for `text`."""
    f = body.get("response_format")
    if f is None or f["type"] == "text":
        return None
    return f["json_schema"]["schema"] if f["type"] == "json_schema" else {"type": "object"}


def drop_thinking(body):
    """The encoder's `drop_thinking`: the request's, or its `chat_template_kwargs`' (the
    argument of the checkpoint's `chat_template.jinja`); true by default."""
    return body.get("drop_thinking", body.get("chat_template_kwargs", {}).get("drop_thinking", True))


def reference_messages(c):
    """The request's messages as the encoder takes them: content blocks as they are (it reads
    OpenAI's and Anthropic's image blocks, in user messages and in tool results), Anthropic's
    `system` as a system message, the tools and the response format declared in the system
    message that opens the conversation (an empty one without a system prompt), an assistant
    message's text blocks as their text, its calls with their arguments as an object,
    Anthropic's `tool_result` blocks as tool messages before the rest of their message, and
    `latest_reminder` messages and a message's `task` as they are."""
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
            if "task" in m:
                r["task"] = m["task"]
            out.append(r)
        elif m["role"] == "user" and isinstance(m["content"], list):
            rest = []
            for b in m["content"]:
                if b["type"] == "tool_result":
                    out.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": b["content"]})
                else:
                    rest.append(b)
            if rest:
                out.append({k: v for k, v in dict(m, content=rest).items() if k in ("role", "content", "task")})
        else:
            out.append(m)
    tools = []
    for t in body.get("tools", []):
        f = t.get("function") or {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}
        tools.append({"type": "function", "function": f})
    fields = {}
    if tools:
        fields["tools"] = tools
    if response_format(body) is not None:
        fields["response_format"] = response_format(body)
    if fields:
        if not out or out[0]["role"] != "system":
            out.insert(0, {"role": "system", "content": ""})
        out[0] = dict(out[0], **fields)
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
        body = c["body"]
        mode = "thinking" if body.get("think") or body.get("thinking", {}).get("type") == "enabled" else "chat"
        prompt, media = enc.encode_messages(
            reference_messages(c), thinking_mode=mode, drop_thinking=drop_thinking(body), return_multi_modal_data=True
        )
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
