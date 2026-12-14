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


def openai(name, messages, think=False):
    return {"name": name, "api": "openai", "body": {"model": "m", "think": think, "messages": messages}}


def anthropic(name, messages, system=None):
    body = {"model": "m", "max_tokens": 8, "messages": messages}
    if system is not None:
        body["system"] = system
    return {"name": name, "api": "anthropic", "body": body}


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
]

REJECTED = [
    ("the placeholder in a string content", [user(f"What is {IMAGE}?")]),
    ("the placeholder in a text block", [user([text(f"What is {IMAGE}?"), image_url()])]),
]


def reference_messages(c):
    """The request's messages as the encoder takes them: content blocks as they are (it reads
    OpenAI's and Anthropic's image blocks), Anthropic's `system` as a system message, and an
    assistant message's text blocks as their text."""
    body = c["body"]
    out = []
    if body.get("system") is not None:
        out.append({"role": "system", "content": body["system"]})
    for m in body["messages"]:
        if m["role"] == "assistant" and isinstance(m["content"], list):
            m = {"role": "assistant", "content": "".join(b["text"] for b in m["content"])}
        out.append(m)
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
