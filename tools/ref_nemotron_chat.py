#!/usr/bin/env python3
"""Reference prompts of the Nemotron-H chat templates: each release's `chat_template.jinja`
rendered with jinja2 as transformers renders it (an immutable sandbox with `trim_blocks` and
`lstrip_blocks`, `tojson` as `json.dumps(..., ensure_ascii=False)`), over one set of
conversations.

    python -I tools/ref_nemotron_chat.py OUT.json NAME=TEMPLATE.jinja [NAME=TEMPLATE.jinja ...]

The templates are read as data. NAME is one of `chat::NemotronChat`'s formats: `v35`
(NVIDIA-Nemotron-3.5-Lightning and Transcribe), `nano3` (NVIDIA-Nemotron-3-Nano), `cascade2`
(Nemotron-Cascade-2) and `cascade3` (Nemotron-Labs-Cascade-3). OUT (tests/data/nemotron_chat.json)
holds, per name, `digest` (the template's lines that tell the formats apart, which
`NemotronChat::for_template` is tested on) and `cases`: `name`, `think`, `keep` (null: the
template's default of `truncate_history_thinking`; else its negation), `tools`, `messages` (as
`engine::Message::from_json` reads them), `continue` (the last message is a reply to continue,
transformers' `continue_final_message`) and `text`, the rendering.
"""
import json
import re
import sys

import jinja2
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment


def raise_exception(message):
    raise jinja2.exceptions.TemplateError(message)


def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


TIME = {
    "name": "get_time",
    "description": " Current time ",
    "parameters": {
        "type": "object",
        "properties": {
            "tz": {"type": "string", "description": " Zone ", "enum": ["UTC", "JST"]},
            "n": {"type": "integer", "minimum": 1, "default": None},
            "opts": {"type": "object", "properties": {"x": {"type": "boolean"}}, "nullable": True},
        },
        "required": ["tz"],
        "additionalProperties": False,
    },
}
RUN = {
    "name": "run",
    "description": "Runs a shell command.",
    "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}, "timeout": {"type": "number"}}, "required": ["cmd"]},
}
BARE = {"name": "ping", "description": "Ping.", "parameters": {"type": "object", "properties": {}}}

CALL_TIME = {"name": "get_time", "arguments": {"tz": "UTC", "n": 3, "opts": {"x": True, "y": [1, 2.5, None]}}}
CALL_RUN = {"name": "run", "arguments": {"cmd": "ls -la\necho 'done'  ", "timeout": 2.5, "dry": False, "env": None}}
CALL_PING = {"name": "ping", "arguments": {}}


def u(text):
    return {"role": "user", "content": text}


def a(text, reasoning=None, calls=None):
    m = {"role": "assistant", "content": text}
    if reasoning is not None:
        m["reasoning_content"] = reasoning
    if calls:
        m["tool_calls"] = calls
    return m


def t(text, name=None):
    m = {"role": "tool", "content": text}
    if name:
        m["name"] = name
    return m


def s(text):
    return {"role": "system", "content": text}


def case(name, messages, think=False, tools=(), keep=None, cont=False):
    return {"name": name, "think": think, "keep": keep, "tools": list(tools), "messages": messages, "continue": cont}


def cases():
    out = []
    for think in (False, True):
        k = "think" if think else "plain"
        out += [
            case(f"{k}: one message", [u("Hi")], think),
            case(f"{k}: a system prompt, text kept as written", [s(" Be brief. \n"), u(" Hi \n")], think),
            case(f"{k}: tools", [u("Time?")], think, [TIME, RUN, BARE]),
            case(f"{k}: a system prompt and tools", [s("Be brief."), u("Time?")], think, [TIME]),
            case(f"{k}: a second turn", [u("Hi"), a(" Hello! \n"), u("And?")], think),
            case(
                f"{k}: a past reply with its reasoning",
                [u("2+2?"), a("\n\n4.\n", "\nTwo and two.\n\n"), u("Sure?")],
                think,
            ),
            case(
                f"{k}: two past replies with their reasoning",
                [u("2+2?"), a("4.", "Two and two."), u("Sure?"), a("Yes.", " Checked. "), u("Thanks")],
                think,
            ),
            case(
                f"{k}: a past reply with its reasoning in the text",
                [u("2+2?"), a("<think>\nTwo and two.\n</think>\n\n4."), u("Sure?")],
                think,
            ),
            case(f"{k}: a past reply with blank reasoning", [u("2+2?"), a("4.", " \n"), u("Sure?")], think),
            case(f"{k}: a past reply with a thinking block left open", [u("2+2?"), a("<think>Two and"), u("Sure?")], think),
            case(
                f"{k}: calls and their results",
                [u("Time?"), a("Let me check.", "I need the time.", [CALL_TIME, CALL_RUN]), t("12:00", "get_time"), t("ok\n", "run")],
                think,
                [TIME, RUN],
            ),
            case(
                f"{k}: calls alone, then the answer and a new turn",
                [u("Ping"), a("", None, [CALL_PING]), t("pong"), a("Pong.", "It answered."), u("Again")],
                think,
                [BARE],
            ),
            case(
                f"{k}: calls with reasoning alone, two rounds",
                [
                    u("Time?"),
                    a("", " Which zone? UTC. ", [CALL_TIME]),
                    t("12:00"),
                    a(" Now the shell. ", "Then run.", [CALL_RUN]),
                    t("done"),
                ],
                think,
                [TIME, RUN],
            ),
            case(
                f"{k}: a call round before the last user message",
                [
                    u("Time?"),
                    a("Let me check.\n", "\nI need the time.\n", [CALL_TIME]),
                    t("12:00"),
                    a("Noon.", "It says noon."),
                    u("Thanks"),
                    a("<think>They thank me.</think>\n\nWelcome."),
                    u("Bye"),
                ],
                think,
                [TIME],
            ),
            case(
                f"{k}: a call whose text holds its reasoning, before the last user message",
                [u("Ping"), a("<think>ping it</think> Pinging. ", None, [CALL_PING]), t("pong"), a("<think>open", None, [CALL_PING]), t("pong"), u("Ok")],
                think,
                [BARE],
            ),
            case(f"{k}: system messages among the others", [s("Be brief."), u("Hi"), s("Now in French."), u("Bye")], think),
            case(f"{k}: a system message after the first user message", [u("Hi"), s("Now in French."), u("Bye")], think),
            case(f"{k}: consecutive user messages", [u("Hi"), u("Anyone?"), a("Yes."), u("Good")], think),
            case(f"{k}: a reply to continue", [u("Count."), a("One, two,")], think, cont=True),
        ]
        for keep in (False, True):
            out.append(
                case(
                    f"{k}: past reasoning {'kept' if keep else 'dropped'}",
                    [
                        u("Time?"),
                        a("Let me check.", "I need the time.", [CALL_TIME]),
                        t("12:00"),
                        a("Noon.", "It says noon."),
                        u("Sure?"),
                        a("Checking.", "Again.", [CALL_TIME]),
                        t("12:01"),
                    ],
                    think,
                    [TIME],
                    keep=keep,
                )
            )
    return out


def jinja_message(m):
    m = dict(m)
    m.pop("name", None)
    if "tool_calls" in m:
        m["tool_calls"] = [{"type": "function", "function": c} for c in m["tool_calls"]]
    return m


def render(template, c):
    kwargs = {"enable_thinking": c["think"]}
    if c["keep"] is not None:
        kwargs["truncate_history_thinking"] = not c["keep"]
    messages = [jinja_message(m) for m in c["messages"]]
    text = template.render(
        messages=messages,
        tools=[{"type": "function", "function": f} for f in c["tools"]] or None,
        add_generation_prompt=not c["continue"],
        **kwargs,
    )
    if c["continue"]:
        # transformers' continue_final_message: the prompt ends with the last message's text.
        final = c["messages"][-1]["content"].strip()
        text = text[: text.rindex(final) + len(final)]
    return text


DIGEST = re.compile(r'system_message = "|<think>|render_tool_as_user|truncate_history_thinking =|im_start\|>user')


def main():
    out, pairs = sys.argv[1], sys.argv[2:]
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    doc = {}
    for pair in pairs:
        name, path = pair.split("=", 1)
        with open(path, encoding="utf-8") as f:
            source = f.read()
        template = env.from_string(source)
        rendered = []
        for c in cases():
            c["text"] = render(template, c)
            rendered.append(c)
        doc[name] = {"digest": "\n".join(l.strip() for l in source.splitlines() if DIGEST.search(l)), "cases": rendered}
    with open(out, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
        f.write("\n")


main()
