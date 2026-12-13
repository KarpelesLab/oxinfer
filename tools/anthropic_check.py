#!/usr/bin/env python3
"""Exercise /v1/messages with the official Anthropic client (pip install anthropic).

Start oxinfer serve --model chat=Qwen/Qwen3-0.6B and run
python3 tools/anthropic_check.py http://127.0.0.1:8080 --chat chat
"""
import argparse

import anthropic


def check(client, model):
    base = dict(model=model, messages=[{"role": "user", "content": "What is the weather in Paris?"}])
    tools = [dict(name="weather", description="The weather in a city", input_schema={
        "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]
    })]
    counted = client.messages.count_tokens(**base, tools=tools)
    assert counted.input_tokens > 0, counted
    print("ok  count_tokens", counted.input_tokens)

    params = dict(**base, max_tokens=200, extra_body={"temperature": 0}, tools=tools,
                  tool_choice={"type": "tool", "name": "weather"})
    for stream in (False, True):
        if stream:
            with client.messages.stream(**params) as events:
                reply = events.get_final_message()
        else:
            reply = client.messages.create(**params)
        assert reply.stop_reason == "tool_use", reply
        call = reply.content[-1]
        assert call.type == "tool_use" and call.name == "weather" and call.input.get("city"), call
        used = reply.usage
        assert used.output_tokens > 0 and used.input_tokens + (used.cache_read_input_tokens or 0) > 0, used
        print("ok  tool_use", "stream" if stream else "plain", call.input)

    messages = base["messages"] + [
        {"role": "assistant", "content": reply.content},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call.id, "content": "Sunny, 21 C"}]},
    ]
    with client.messages.stream(model=model, messages=messages, tools=tools, extra_body={"temperature": 0}, max_tokens=100) as events:
        text = "".join(events.text_stream)
        reply = events.get_final_message()
    assert "21" in text or "sunny" in text.lower(), text
    assert reply.stop_reason == "end_turn", reply
    print("ok  streamed tool result", text)

    for stream in (False, True):
        params = dict(model=model, max_tokens=50, extra_body={"temperature": 0}, stop_sequences=["3"],
                      messages=[{"role": "user", "content": "Count from 1 to 5, comma separated."}])
        if stream:
            with client.messages.stream(**params) as events:
                reply = events.get_final_message()
        else:
            reply = client.messages.create(**params)
        assert reply.stop_reason == "stop_sequence" and reply.stop_sequence == "3", reply
        assert "3" not in reply.content[0].text, reply
        print("ok  stop_sequence", "stream" if stream else "plain", repr(reply.content[0].text))

    try:
        client.messages.create(**base, max_tokens=0)
        raise AssertionError("expected an error")
    except anthropic.BadRequestError as error:
        assert error.status_code == 400 and "max_tokens" in str(error), error
        print("ok  invalid max_tokens -> 400")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url", help="Origin without /v1")
    parser.add_argument("--chat", required=True)
    parser.add_argument("--api-key", default="none")
    args = parser.parse_args()
    check(anthropic.Anthropic(api_key=args.api_key, base_url=args.base_url), args.chat)
