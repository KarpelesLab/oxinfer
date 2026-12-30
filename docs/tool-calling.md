# Tool calling

Both model families can call tools, in the format each was trained on: Gemma 4 declares them in
its system turn (`<|tool>declaration:...<tool|>`) and calls `<|tool_call>call:NAME{...}<tool_call|>`;
Qwen 3.5 / 3.8 lists JSON schemas in `<tools>` and answers with `<tool_call><function=...>`.
`src/tools.rs` formats the declarations, parses the calls and feeds results back the way each
template does, and the rendered prompts are byte-identical to `transformers`'
`apply_chat_template(..., tools=...)` for both families.

On the command line `--tools` enables two built-in tools, the local date and time
(`get_current_datetime`: the default system prompt has the date, not the time of day) and an exact
calculator:

```sh
./target/release/oxinfer --model google/gemma-4-E4B-it --quant q4 --tools -p "What is 1234.5 * 6789 - 2^20?"
# [tool calculate({"expression":"1234.5 * 6789 - 2^20"}) -> 7332444.5]
# The result of 1234.5 x 6789 - 2^20 is **7332444.5**.
```

The calculator keeps integers exact: integer operands of `+`, `-`, `*`, `%`, `^` and of a
division without a remainder are 128-bit integers, so `987654321 * 123456789` is
`121932631112635269` (as doubles it was `121932631112635260`). A fraction, a function, or a
result past 128 bits falls back to double precision.

In the browser the model gets `get_datetime` and `run_javascript`, which runs the code it writes in
a Web Worker with the network and storage APIs removed and a 5 s limit (hardening, not a security
boundary). Its system prompt describes where it runs: browser, operating system, language, time
zone, local time, screen, CPU cores and GPU. Both can be changed under Settings.

## The chat formats against the models' templates

`tools/chat_template_diff.py` checks every chat format that has a Jinja template against the
checkpoint's own: it downloads the templates of 37 checkpoints (`tokenizer_config.json`,
`chat_template.jinja`, `chat_template.json` only, no weights), renders 30 conversations with
jinja2 as transformers' `apply_chat_template` does and compares them with oxinfer's rendering
of the same messages (the ignored lib test `template_dump::dump_chat_templates`, which the
script runs):

```sh
python3 -I tools/chat_template_diff.py download /tmp/oxinfer/templates/hf
CARGO_TARGET_DIR=... python3 -I tools/chat_template_diff.py run /tmp/oxinfer/templates/hf [--only gemma4,qwen35] [--show]
```

The conversations: a user message alone, with a system prompt, multi-turn, a past reply with its
reasoning sent back, tools declared (with and without a system prompt), a call and its result
(without text, with text, with reasoning), two calls and two results, results followed by a user
message, a past answer after the results and a new question (with and without reasoning), an
image, two images; each with thinking off and on (the template's own switch: `enable_thinking`,
or its `thinking_mode` / `reasoning_effort`; Llama 3's date is the template's default, see
below). A reply with two calls is given to Llama 3's templates as two replies of one call
each, the only form they take; MiniMax-Text-01's results are `function` messages, as its
template reads them. For Qwen2.5-VL,
Qwen3.5 / 3.6 / 3.8, Qwen4 and Gemma 4 an image is compared as the model reads it: the template's
markup expanded as the model's processor does (`<|vision_start|>` and one `<|image_pad|>` per
soft token for Qwen's processors, `<|image>`, one `<|image|>` per soft token, `<image|>` for
`Gemma4Processor`) against what oxinfer's `mm` writes; for the other formats an image is a
marker on both sides, and only where it goes is compared. The real markup matched for all of
them, one image or two. Formats whose encoder is Python code (DeepSeek V4, Kimi K3,
Mistral 5's mistral-common) are checked against it by their own tests in `src/chat.rs`.

Cases rendered the same, December 2026 (`run`, after the fixes below; the counts leave out the
cases a format does not take: tool calls for Gemma 3 and Qwen2.5-VL, images for text models).
23 of the 37 checkpoints render every case as their template does; the other 14 differ only
where the notes under the table say, on purpose:

| format (checkpoint) | same | what differs |
|---|---|---|
| Gemma 4 (`google/gemma-4-E2B-it`) | 28 / 30 | a reply's text before its calls (1) |
| Gemma 4 12B / 31B / 26B-A4B (`google/gemma-4-26B-A4B-it`, `-31B-it`) | 21 / 30 | (1); without thinking, the generation prompt's empty channel before a past reply (2) |
| Gemma 3 (`mlx-community/gemma-3-4b-it-4bit`) | 16 / 16 | |
| Qwen3.5 / 3.6 (`Qwen/Qwen3.5-4B`, `Qwen/Qwen3.6-35B-A3B`) | 20 / 30 | before the last user message, the generation prompt's empty block before a past reply (2) |
| Qwen3.8 (`Qwen/Qwen3.8-27B`, `-Flash-Next`) | 30 / 30 | |
| Qwen3 (`Qwen/Qwen3-4B`) | 18 / 26 | without thinking, the generation prompt's empty block before a past reply (2) |
| Qwen3 without thinking (`taobao-mnn/MNN-Pocket-0.3B`) | 26 / 26 | |
| Qwen4 (`Qwen/Qwen4-35B-A3B`, `tokenizer-compat/`) | 30 / 30 | |
| Qwen2.5 (`MiniMaxAI/SynLogic-7B`) | 26 / 26 | |
| Qwen2.5-VL (`Qwen/Qwen2.5-VL-3B-Instruct`) | 16 / 16 | |
| LFM3 (`LiquidAI/LFM3-1.7B`) | 30 / 30 | |
| Llama 3.1 / 3.2 / 3.3 (`unsloth/Llama-3.1-8B-Instruct`, `-3.2-1B-Instruct`, `-3.2-3B-Instruct`, `-3.3-70B-Instruct`) | 26 / 26 | |
| Granite 4.2 (`ibm-granite/granite-4.2-8b`) | 16 / 26 | in thinking mode, the generation prompt's `<think>\n` before a past reply (2); a newline the template keeps after a dropped block only when there was reasoning (3) |
| Mistral Large 4 (`mistralai/Mistral-Large-4-1T-A52B`) | 30 / 30 | |
| DeepSeek V4.1 (`deepseek-ai/DeepSeek-V4.1-Flash`) | 26 / 26 | |
| MiniMax M2.7 (`MiniMaxAI/MiniMax-M2.7`) | 5 / 26 | oxinfer's thinking-off mode (4); in thinking mode the generation prompt's `<think>\n` before a past reply (2) |
| MiniMax M3 (`MiniMaxAI/MiniMax-M3`) | 20 / 26 | in thinking mode the generation prompt's `<mm:think>` before a past reply (2) |
| MiniMax M3.1 (`MiniMaxAI/MiniMax-M3.1-Flash`) | 13 / 26 | oxinfer's thinking-off mode (4) |
| MiniMax-Text-01 / M1 (`MiniMaxAI/MiniMax-Text-01-hf`, `-M1-80k-hf`) | 12 / 26 | the calls of a past reply (5); Text-01: where the tools are declared after the first turn (6) |
| GLM-5.3 (`zai-org/GLM-5.3-Flash`) | 13 / 26 | oxinfer's thinking-off mode (4) |
| Nemotron 3.5, Nemotron-Labs Cascade 3 | 26 / 26 | |
| Inkling-2 (`thinkingmachines/Inkling-2-Mini`) | 26 / 26 | |
| Muse Glimmer 1.5 (`meta-models/Muse-Glimmer-1.5-30B`) | 30 / 30 | |
| Raon-1 (`KRAFTON/Raon-1-nano`) | 20 / 26 | in thinking mode the generation prompt's `<think>\n` before a past reply (2) |
| Ripple, MiniCPM5, Ergo, LongCat-2.5, LongCat-Flash-Lite | 26 / 26 | |

The differences left are deliberate:

1. Gemma 4's template moves a reply's text after the tool responses
   (`<|tool_call>...<tool_response|>Let me check.`); oxinfer keeps it where the model wrote it,
   before its calls.
2. A past reply whose reasoning is not known is rendered after the generation prompt it was
   generated after, the thinking block that prompt opened closed empty (`<think>\n\n</think>\n\n`
   for Qwen3.5), where the templates write the reply with no block (or a block of their own
   spelling) before the last user message. The conversation's earlier prompt then stays a prefix
   of the next one up to the reply, which a model with recurrent state (Qwen3.5 / 3.6, the
   hybrid families) could not otherwise keep in its cache: every new user message would read the
   whole conversation again. In thinking mode too: the generation prompt ends in the open block
   (`<think>\n`), and the state cached at its end is reused only when the next prompt has it.
3. Granite's template leaves `<think></think>\n` before a reply whose reasoning it drops when
   there was reasoning, `<think></think>` when there was none; oxinfer writes the latter for
   both. A reply's past reasoning dropping out changes nothing else in the prompt.
4. MiniMax M2.x, M3.1 and GLM-5.3 have no thinking-off mode in their templates (they always
   think, or M3.1 decides); oxinfer's off closes the block in the generation prompt
   (`<think>\n\n</think>\n\n`, `</mm:think>`, `<think></think>`).
5. MiniMax-Text-01's and M1's templates write only the text parts of an assistant message;
   oxinfer writes a past reply's calls as the model writes them.
6. MiniMax-Text-01's template declares the tools after the whole conversation, just before the
   generation prompt, so they move at every turn; oxinfer declares them after the first user
   turn (where the template has them in a conversation's first prompt) and leaves them there,
   so that a conversation's prompt stays a prefix of its next one. Its results are `function`
   messages; a `tool` message, which oxinfer's API takes, is dropped by the template.

Found and fixed by this check (December 2026): Mistral's `</s>` between tool results and a
following user message and its call arguments' JSON spacing; Gemma 4's thought channel left open
after tool results in thinking mode; Inkling-2's and LongCat's end of turn between results and a
user message; the reasoning a client sends back with a past reply (`reasoning_content`, a signed
thinking block), written where each template keeps it (the current tool loop: Qwen3.5 / 3.6,
Qwen3, LFM3, Granite, MiniMax M2, Gemma 4; every past reply: Qwen3.8, Qwen4, MiniMax M3 / M3.1,
GLM-5.3, Raon, Ripple, MiniCPM5, Ergo, Mistral Large 4, Inkling-2, LongCat-2.5 in thinking mode);
Qwen3's line between a reply's text and its first call; MiniMax M3's system turn (no
`<model_id>`) and M3.1's `</mm:think>` before a past reply without reasoning; MiniMax-M1's results
(a turn per result, not one for all); Llama 3.1's and 3.3's date (the templates' `26 Jul 2024`)
and two calls in one Llama 3 reply (two one-call replies); Muse Glimmer's first
system message, which is its system part's instructions; Qwen2.5's tools, which were dropped
without a word; Llama 3's tools, which were dropped too (oxinfer had no tool calling for Llama
3). Each has a regression test in `engine_chat.rs` (`template_match`) with the template's text.

### Bare XML arguments

Qwen XML, Nemotron, Glimmer, GLM and MiniCPM write string arguments without
quotation marks. A postal code such as `75001` stays a string when its schema
declares a string, including through local `$ref`, `enum`, `const`, string length
bounds or a union with `null`. When both readings are possible, the parser
keeps its JSON interpretation. For example, a parameter declared as either
a string or an integer receives the number `75001`.

### Llama 3

Llama 3.1 / 3.2 / 3.3 call tools as their template asks: a bare JSON object,
`{"name": "get_weather", "parameters": {"city": "Paris"}}`, nothing marking it in the reply
(Llama 3.1 may open it with `<|python_tag|>` and end it with `<|eom_id|>`, which also ends a
reply). oxinfer reads as calls: such objects with `parameters` or `arguments` (also as a JSON
string), several apart by `;` or line breaks, after text on the same line or before it, and after
`<|python_tag|>` also a built-in tool's `brave_search.call(query="...")`. Outside
`<|python_tag|>` a call must name a declared tool, so `{"name": "Ada", "age": 3}` stays an answer,
and only when tools are declared. Streamed, what may be a call's start (a `{`, white space at the
end) is held until the next tokens tell; nothing is shown from a call on, and if the reply ends
without calls that parse there, the held text is text after all. `tool_choice` `required` or
naming a tool constrains the reply to `{"name": NAME, "parameters": {...}}` of the schema.
The model may write several calls in one reply (apart by `; ` or on lines of their own), and
oxinfer returns them all. The templates take one call per assistant message (they raise
`This model only supports single tool-calls at once!` on more), so a past reply with several
calls is written back the only way they render it: one reply per call, in order, each
`<|start_header_id|>assistant<|end_header_id|>\n\n{call}<|eot_id|>`, then the results' `ipython`
turns. (The prompt then parts from what was generated after the first call, which costs the
re-reading of the calls after it.)

The date in the system turn (`Today Date: ...`) is the template's `date_string`, which the
request cannot set; oxinfer uses the template's default, as `transformers`' `apply_chat_template`
and vLLM do without one: Llama 3.2's template calls `strftime_now("%d %b %Y")`, so it is the
local date when the conversation started (`25 Oct 2026`); Llama 3.1's and 3.3's set the fixed
`26 Jul 2024`, which oxinfer writes too; a template that sets another date gets its date, and a
model without a template (or with one that sets none) today's. "Today" is the date of the
conversation's first turn: a conversation that goes on past midnight keeps it, so its prompt
stays a prefix of the next one (`OXINFER_PROMPT_TIME` pins it). A reply's text is written as the
model wrote it (the template trims it), so that a conversation's cache stays a prefix of its next
prompt.
