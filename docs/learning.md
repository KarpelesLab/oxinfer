# Learning from outcomes: profiles, episodes and adapters

A model's reply is produced now; whether it was any good is often known later (the tests ran, the
build broke, the user kept the edit). The server records both, per **profile**, and runs each
profile with the LoRA adapter trained from its records:

1. a chat request for `MODEL@PROFILE` is logged as an **episode**: the tokens the model read and
   the tokens it wrote, under the response's `id`;
2. a later request reports the **outcome** of that response (`POST /v1/episodes/{id}/outcome`),
   or of a conversation's responses since its last outcome (`POST /v1/outcomes` with `session`);
3. an offline trainer turns the profile's episodes and outcomes into a LoRA adapter, written
   into the profile's directory. It is not part of the server: `oxinfer lora-train`
   ([Training a LoRA from episodes](#training-a-lora-from-episodes));
4. the server attaches that adapter to the loaded model for the profile's following requests,
   picks up a newer one when the trainer writes it, and drops it when it is deleted.

A request for plain `MODEL` is untouched: no adapter, no log. This page says what the server
does and what was checked of it. It makes no claim about what training on these records gains.

```sh
oxinfer serve --model qwen=Qwen/Qwen3.5-0.8B          # profiles live in ~/.cache/oxinfer/learn
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen@myrepo", "messages": [{"role": "user", "content": "Fix the failing test."}]}'
# {"id": "chatcmpl-1a21c98f7fe0001", "model": "qwen@myrepo", ...}
curl -s localhost:8080/v1/episodes/chatcmpl-1a21c98f7fe0001/outcome \
  -H 'Content-Type: application/json' -d '{"result": "bad", "kind": "tests", "note": "2 of 14 failed"}'
```

## Profiles

`model` in a chat request (`/v1/chat/completions`, `/v1/messages`, streamed or not) may be
`MODEL@PROFILE`: `MODEL` is a model's id, `PROFILE` is 1 to 64 characters of `A-Z a-z 0-9 _ . -`,
not starting with a dot (400 otherwise). A listed id is always itself, whatever it holds; other
names are split at their last `@`. The response's `model` echoes the name as requested.
`/v1/messages/count_tokens` takes the name too and counts for `MODEL`. `/v1/completions` and
spoken replies do not take profiles.

A profile exists once a request naming it has been answered (its directory is created with its
first episode). Nothing else creates one, and all the profiles of a model share its loaded
weights: the profile only chooses the adapter of a request.

Profiles are served on a loopback listener or with `--api-key` only (403 otherwise): they write
conversations to disk and load adapter files. `--learn-dir DIR` (`learn_dir`) sets where they
live; the default is `learn` beside the default prompt cache directory
(`~/.cache/oxinfer/learn`). `--learn-dir none` turns them off: `MODEL@PROFILE` is then an unknown
model (404), as are the endpoints below.

## The profile directory

```
<learn dir>/<model>/<profile>/
    episodes.jsonl     appended by the server, one line per logged reply
    outcomes.jsonl     appended by the server, one line per reported outcome and response
    adapter/           a PEFT folder, written by the trainer; absent until the first training
```

`<model>` is the model's id with every byte other than `A-Z a-z 0-9 _ . -` written as `%XX` (two
upper-case hex digits), a leading dot too: `Qwen/Qwen3-0.6B` is `Qwen%2FQwen3-0.6B`, `qwen` is
`qwen`. Two ids never share a directory. `<profile>` is the profile's name as it is. The profile
directory is created with mode 0700 at its first episode. Both logs are UTF-8, one JSON object
per line, each line written with one `write` on a file opened for appending; the server never
rewrites or truncates them. A reader should skip a last line that does not parse (a crash while
writing).

### `episodes.jsonl`

```json
{"id":"chatcmpl-1a21c98f7fe0001","time":1795774391,"model":"qwen","profile":"myrepo","session":"ses_de197b012ffetVhAiCG3Em4a7l","adapters":[],"prompt_tokens":[248045,846,...],"completion_tokens":[760,5642,...],"finish_reason":"stop"}
```

| Field | |
|---|---|
| `id` | the response's `id` (`chatcmpl-...`, `msg_...`), as the client received it; with `n` > 1, the first choice's is the `id` and the others' are `id.1`, `id.2`, ... |
| `time` | Unix seconds when the reply ended |
| `model`, `profile` | the model's id and the profile |
| `session` | only when the request named its conversation: the `X-Session-Id` header (else `X-Opencode-Session-Id`), 1 to 128 printable ASCII characters without spaces (another value is ignored). Absent otherwise. It is the client's name for the conversation, nothing the server checks: what an outcome with `session` selects by |
| `adapters` | the adapter the reply was sampled with: `[]` for the base model, else `[{"path": ".../adapter", "strength": 1.0, "version": "..."}]`. `version` identifies the adapter's files (see below): two episodes with the same `version` were sampled with the same adapter |
| `prompt_tokens` | the token ids the model read before the reply: the whole rendered chat template (system prompt, tools, every earlier turn), the part taken from a cache included |
| `completion_tokens` | the token ids the model wrote, in order: thinking, tool calls and the stop token that ended the reply included |
| `logprobs` | only when the request asked for `logprobs`: one number per token of `completion_tokens`, the natural-log probability the API's `logprobs` reports for the tokens it shows. Absent otherwise |
| `finish_reason` | `stop`, `length`, `tool_calls` as in the response, or `cancelled` when the client left or the request was cancelled before the end (the tokens written until then are logged) |

`prompt_tokens` followed by `completion_tokens` is the sequence a trainer replays. Its length is
the response's `usage.prompt_tokens`; `completion_tokens` has one token more than
`usage.completion_tokens` when a stop token ended the reply. A request that fails before a reply
(an error status) logs nothing. With a `stop` sequence, the tokens are those sampled until the
sequence was seen. Attachments are logged as their placeholder tokens only (the image or audio is
not in the log; no test covers a profile request with attachments).

### `outcomes.jsonl`

```json
{"id":"chatcmpl-1a21c98f7fe0001","time":1795774502,"reward":-1.0,"kind":"tests","note":"2 of 14 failed"}
```

`id` is an episode's id, `time` the Unix seconds of the report, `reward` a number from -1 to 1,
`kind` and `note` the report's strings or `null`. All five keys are always there. Outcomes are
only appended: an episode may have several lines, and the last one is the one that counts (it is
the one `GET /v1/episodes` shows). An outcome that named several responses is one line per
response, with the same `time`. An episode without a line has no known outcome.

### `adapter/`

A PEFT folder: `adapter_config.json` and `adapter_model.safetensors` ([LoRA adapters](lora.md)
has the modules each family takes). The trainer should write a new folder beside it in the
profile directory and rename it into place.

Before each request of a profile, the server looks at the size and modification time of the two
files (`version` is those four numbers):

- a folder that is not attached, or whose files changed since it was, is attached at strength 1
  (the earlier one of the profile goes): the requests in flight on the model end first, with their
  adapter as it was, and the requests arriving meanwhile wait;
- no folder (or one without both files): the profile's adapter, if one was attached, is detached
  and the base model answers;
- an adapter that does not load or does not fit the model is reported on stderr once, and the
  base model answers (the episode's `adapters` is `[]`). It is tried again when its files change.

No restart and no reload of the base weights is involved. What attaching costs and where it
works is in [LoRA adapters](lora.md#adapters-on-a-loaded-model): Inkling-2 models (drafting
with their MTP head or not), and Qwen-path and Gemma models decoded without MTP or a DSpark
draft; not streamed from disk. On other models the profile's requests are logged and answered by
the base model, with the stderr line above.

`DELETE /v1/models/{id}/profiles/{profile}/adapter` removes the folder and keeps the logs: the
way to drop an adapter that does not help.

## Requests at the same time

An adapter's switch belongs to the model, not to a session. So the requests a model runs at one
time (`--parallel`) all use the same adapter, or none: requests of one profile run together, as
do requests without an adapter (plain `MODEL` and profiles that have none), and a request that
needs another adapter waits until the running ones have ended. Requests that arrive while one
waits queue behind it, so a busy profile does not starve the others. A session that last ran
with another adapter starts its conversation over, and the prompt cache keeps the snapshots of
each adapter version apart.

## Endpoints

| Endpoint | |
|---|---|
| `POST /v1/episodes/{id}/outcome` | reports the outcome of response `id` |
| `POST /v1/outcomes` | reports one outcome for several responses, or a batch of outcomes |
| `GET /v1/episodes` | the episodes: `id`, `time`, `model`, `profile`, `session` (null without one), `adapter` (sampled with one), `prompt_tokens` and `completion_tokens` (counts), `finish_reason`, `outcomes` (how many) and `outcome` (the last: `time`, `reward`, `kind`, `note`). Newest first; `order=asc`, `limit` (default 50, up to 1000), `after=ID`, `model=`, `profile=`, `session=`. `has_more` and `last_id` page through them |
| `GET /v1/episodes/{id}` | one of them |
| `GET /v1/models/{id}/profiles` | the model's profiles: `id` (`MODEL@PROFILE`), `path` (the profile directory), `episodes`, `outcomes`, `adapter` (`{"version"}` or null) |
| `DELETE /v1/models/{id}/profiles/{profile}/adapter` | removes the profile's adapter folder |

`GET /v1/models` lists each model's profiles as `"profiles": ["myrepo", ...]` (where profiles
are served: a loopback listener or one with a key).

An outcome is a JSON object with `reward` (a number from -1 to 1) or `result` (`"good"`: 1,
`"bad"`: -1), and optionally `kind` (what judged it: `tests`, `build`, `lint`, `user_accepted`,
`user_rejected`, any string) and `note` (free text). `POST /v1/outcomes` also takes the
responses it is about: `id`, `ids` (an array), `session`, or several of them. Its body is one
such object, or `{"outcomes": [...]}` with several. The reply lists what was recorded
(`recorded`, `data`). An id that is not an episode is a 404 (`episode_not_found`) and nothing of
the request is recorded.

`"session": NAME` stands for the episodes logged with that `session` after the last one of them
that has an outcome (any outcome, however it was reported): "the replies of this conversation
since the previous verdict", for a harness that cannot see response ids. That may be none: the
request is then answered with `"recorded": 0`, as it is for a session the server never saw (no
404). In a batch, a session's episodes are judged by the first outcome that names it.
Ids stay valid across restarts: the server reads the logs under the learn directory at its first
use of them after a start.

These endpoints follow the [management API's rules](web.md#management-api): the API key when one
is set, a loopback `Host` on a loopback listener; changes (`POST`, `DELETE`) take
`Content-Type: application/json`, are refused from another site's page, and are refused (403,
`read_only`) on a non-loopback listener without a key, except
[from the machine itself](server.md#from-the-machine-itself).

## For agent harnesses

A harness (a custom loop) only has to keep the `id` of each response and say later how things
went. The id is in every chat completion (`id`), in every chunk of a streamed one, and in
`message_start` (`message.id`) of a streamed `/v1/messages` reply. A harness that cannot keep
ids sends the same `X-Session-Id` header with every request of a conversation and reports with
`"session"` ([opencode](#opencode) is one).

```sh
# 1. Talk to MODEL@PROFILE instead of MODEL. Keep the ids.
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen@myrepo", "messages": [...], "tools": [...]}' | jq -r .id

# 2. The tests ran: one outcome for every response since the last test run.
curl -s localhost:8080/v1/outcomes -H 'Content-Type: application/json' -d '{
  "ids": ["chatcmpl-1a21c98f7fe0001", "chatcmpl-1a21c98f8960002"],
  "result": "bad", "kind": "tests", "note": "test_parse_date failed: expected 2024-02-29"}'

# 3. Or a whole run at once.
curl -s localhost:8080/v1/outcomes -H 'Content-Type: application/json' -d '{"outcomes": [
  {"ids": ["chatcmpl-...1", "chatcmpl-...2"], "result": "bad", "kind": "tests"},
  {"id": "chatcmpl-...3", "result": "good", "kind": "tests"},
  {"id": "chatcmpl-...3", "reward": 0.5, "kind": "user_accepted", "note": "kept after an edit"}]}'
```

The report is a plain HTTP request, so it can be a tool of the harness itself (a `report_outcome`
tool whose handler posts to `/v1/outcomes`), a hook after the test command, or a line in a
script. The server runs no tools for this.

What to report:

- results something checked: the test suite's status, the build's, a linter's, a user accepting
  or rejecting the change. Say which in `kind`;
- one outcome per judged span: when a test run judges the five responses since the previous run,
  report it once with their five ids. Not one per token or per tool call;
- the later verdict too when it changes: outcomes are appended and the last one counts.

What not to report: the model's own opinion of its reply, an outcome for responses the check did
not cover, or a guess when the check did not run. An episode without an outcome is simply
unjudged. (A `report_outcome` tool the model calls is for passing on what something else
judged, such as the user's verdict.)

## opencode

opencode (1.19.6 is what was looked at) gives a plugin no response id: the hooks of its plugin
API (`chat.params`, `chat.headers`, `tool.execute.before` / `.after`, `event`, ...) and the
events it publishes (`message.updated`, `message.part.updated`, `session.*`, `permission.*`)
were logged during a run against this server, and none of them held a `chatcmpl-...` id. It
does send the session's id with every request to an OpenAI-compatible provider, plugin or not
(`X-Session-Id`, `x-opencode-session-id` and `x-session-affinity`, as a listener that logs
headers received them, with `"model": "qwen@e2e"` as configured), which is what `session`
above is for.

So the opencode side is two things, both written by the server (**with a profile…** beside
**Add to opencode** in the GUI, or the API: [docs/server.md](server.md#opencode)):

```sh
curl -s -X POST -H 'Content-Type: application/json' -d '{"model": "qwen", "profile": "myrepo"}' \
  localhost:8080/api/web/opencode/add
opencode run -m oxinfer/qwen@myrepo "make the tests pass"     # or pick it with /models
```

1. the model's entry under `qwen@myrepo` in opencode's configuration: opencode sends the id as
   it is, so the session's requests are episodes of profile `myrepo`;
2. the plugin `~/.config/opencode/plugins/oxinfer-outcomes.js` (the file is
   `src/opencode/oxinfer-outcomes.js` of this repository: copying it there by hand does the
   same). In a session whose model is `MODEL@PROFILE` of the `oxinfer` provider, and in no
   other:
   - when opencode's `bash` tool finishes a command it recognises as a test, build or lint run,
     it posts `{"session", "result", "kind", "note"}` to the provider's `baseURL` + `/outcomes`
     with the provider's `apiKey`: `good` for exit status 0, `bad` otherwise, `kind` `tests`,
     `build` or `lint`, `note` the status and the command;
   - the model gets a `report_outcome` tool (`result`, `kind`, `note`) for a result no pattern
     recognises: a check run by other means, the user saying the change is right or wrong. Its
     description tells the model not to report its own opinion; nothing enforces that.

The API writes the configuration of the machine the server runs on only. With opencode on
another machine, do the two by hand there: copy the model's entry in `opencode.json` under the
key `ID@PROFILE`, and copy the plugin's file into `~/.config/opencode/plugins/` (it imports
`@opencode-ai/plugin`, which opencode installs in its configuration directory). The server
needs an API key then (profiles are not served without one off loopback), which the plugin
takes from the provider's `options.apiKey`. This by-hand path was not run.

What counts as a check is deliberately narrow, since a wrong verdict trains the wrong way:

- the command must start with a known test, build or lint command (`cargo test`, `go test`,
  `pytest`, `npm test`, `make test`, `cargo build`, `make`, `tsc`, `cargo clippy`, `eslint`, ...:
  the lists are at the top of the file), after environment assignments and `timeout N`;
- a command with a pipe, `;`, `||`, `&`, `$(...)`, backticks or several lines is ignored (its
  exit status is not the check's: `cargo test | tail` always succeeds); `2>&1` and `> file` are
  fine; so are `--help`, `--no-run`, `--list`, `--collect-only`, `--dry-run` ignored;
- `a && b`: status 0 is `good` (every part passed); a failure is reported only when the check is
  the one part beside `cd` / `export` (`which make && make test` failing says nothing);
- no exit status (a timeout), 126, 127 (not found) and 128 or more (killed) report nothing;
- the same command with the same status as the session's previous check, with no other tool
  call in between, reports nothing: a model that runs its tests in a loop is not rewarded once
  per run;
- the replies opencode asks for on the side (the session's title, summaries: its `title`,
  `summary` and `compaction` agents) are sent under another session name (`SESSION.title`) and
  so are never judged.

Settings, all optional, in `~/.config/opencode/oxinfer-outcomes.json`:

```json
{ "providers": ["oxinfer"], "tool": true,
  "patterns": { "tests": ["\\./run-tests\\.sh", "cargo test"], "e2e": ["make e2e"], "lint": [] },
  "skip": ["--help"] }
```

`providers`: the provider ids whose `MODEL@PROFILE` sessions report; `tool`: false leaves the
`report_outcome` tool out; `patterns`: per kind, regular expressions matched at the start of a
command (a kind listed replaces its defaults, `[]` turns it off, a new name is a new `kind`);
`skip`: commands matching one are ignored. The tool is offered in every opencode session once
the plugin is installed, whatever the model (in another session it answers that nothing was
recorded); `"tool": false` is the way to keep it out of them.

Limits of this path: a verdict is for every reply of the session since the last one, the one
that asked for the command included, whether or not the command exercised what they wrote; a
subagent (opencode's `task` tool) is another session, which a verdict in the parent does not
reach; and a reply cut off by the user is judged with the rest.

What was checked, with opencode 1.19.6 on Linux against `oxinfer serve` with an API key,
Qwen3.5-0.8B, the configuration, data and state of opencode in temporary directories
(`XDG_*`), `opencode run -m oxinfer/qwen@PROFILE`:

- the entry and the plugin as the API writes them were loaded by opencode, and the requests
  arrived as `qwen@PROFILE` with the session's id: every episode has its `session`, the title
  request the `.title` one (and no outcome);
- `make test` exiting 0: one outcome line per episode since the last, `"kind":"tests"`,
  `"reward":1.0`, `"note":"exit 0: make test"`, in the profile's `outcomes.jsonl`; the model then
  ran the same command again and again and no further outcome was recorded until it had run
  something else (before that rule, a first run of 713 replies had 713 good outcomes);
- a failing target: the model handed the work to a subagent, whose `cd DIR && make test`
  exited 2: `"reward":-1.0`, `"kind":"tests"`, `"note":"exit 2: cd DIR && make test"` for the
  10 replies of the subagent's session until then, none for the parent session's;
- the model calling `report_outcome` (`good`, `user_accepted`, a note): one outcome line for
  the reply since the last verdict.

The classification of commands and exit statuses is tested on its own
(`node tools/opencode-oxinfer/test.mjs`). Not checked with opencode: the settings file, a provider
without an API key, opencode's TUI and desktop app (only `opencode run`), older opencode
versions (the plugin sets `X-Session-Id` itself for those that do not send it), and opencode 2,
whose plugin API is another one (`Plugin.define`; its documentation says a 1.x plugin does not
run there): the plugin is not ported to it. Nothing was trained from episodes logged this way.

## What was checked

`tests/server.rs` (`outcomes_for_a_session`), tiny random Qwen3.5 checkpoint, CPU: the `session`
of episodes from both APIs, streamed or not, under either header; an outcome for a session
(its unjudged replies, then none, then the later ones), in a batch, and the listing by session.

`tests/server.rs` (`profiles_log_episodes_take_outcomes_and_switch_adapters`), on the tiny
random Qwen3.5 checkpoint, CPU: the episodes of both APIs, streamed or not, with the ids the
clients got; the token counts against `usage`; `logprobs` when asked for; the outcome endpoints
(shorthand, several ids, batches, unknown ids recording nothing); the listing and its paging; the
logs read again after a restart; the adapter written into the profile directory, replaced,
broken and deleted while the model stays loaded, each compared with the reply of a server loaded
with that adapter (`lora=`) or with none; a second profile's adapter beside it; profiles off, and
refused on a listener that is neither loopback nor keyed. The unit tests of `src/server/learn.rs`
check the two log lines byte for byte.

By hand, Qwen3.5-0.8B (bf16, `mtp=0`, `--parallel 2`) on a Linux machine with the CUDA backend
active, greedy replies of 48 tokens with two random rank-4 adapters: `qwen@p` without an adapter
and `qwen` gave the same text; with each adapter in place `qwen@p` gave the text of a server
loaded with it, and `qwen` the base text, also when both were requested at the same moment; after
the delete, the base text again.

Inkling-2: the pool test on the tiny looped checkpoint and a served Inkling-2-Mini with a
trained adapter are under [Inkling-2](#inkling-2).

Not checked: Gemma, Metal, profile requests with attachments, and many profiles or long logs
(the index of episodes is held in memory, one small record per episode).

## Training a LoRA from episodes

`oxinfer lora-train` is the offline step: it reads a profile's two logs, trains a LoRA adapter on
the episodes that have an outcome, and writes `adapter/` only when the adapter does better than
what the profile runs now on episodes it did not train on. It is a separate process: the server
keeps answering and picks the new folder up at the profile's next request.

```sh
oxinfer lora-train --model Qwen/Qwen3-0.6B --profile ~/.cache/oxinfer/learn/qwen/myrepo
oxinfer lora-train --model M --profile DIR --rank 16 --targets q_proj,k_proj,v_proj,o_proj \
  --kind-weight tests=1,user_rejected=0.3 --steps 200
```

`--model` is the base model the profile's model id stands for, loaded as the server loads it
(the same checkpoint and `--quant`: the loss is computed on those weights). The report goes to
standard output as JSON (the losses, the gate's verdict, seconds per step), the progress to
standard error.

### What trains

The dense full-attention models of the Qwen path: **Qwen3** (per-head query / key norms) and
**Llama 3** (none), from safetensors or GGUF, float or quantized; and the **Qwen3.5 / 3.6 /
3.8** models (Gated DeltaNet layers and gated attention, `Qwen/Qwen3.5-4B-Base` as a base for
fine-tuning), dense or mixture-of-experts (Qwen3.5-35B-A3B, Qwen3.6-35B-A3B), from their
safetensors releases or GGUF files, through a backward pass of their own: see
[Qwen3.5](#qwen35). Every other model is refused with a message saying what is in the way:
Qwen2 (attention biases), other MoE models, Granite, LFM3, MiniMax, Qwen4-Exp; Gemma is another
model class the trainer does not load.
**Inkling-2** (`inkling2`, `inkling2_loop`: Inkling-2-Mini) trains too, through a backward pass
of its own behind the same command, objective, gate and adapter folder: see
[Inkling-2](#inkling-2) for what differs (the targets, the memory, the speed).

There is no autograd in oxinfer: `src/lora_train.rs` keeps what the backward needs of a forward
pass and has the backward written out by hand (LM head, final norm, and per layer the SiLU MLP,
the norms, causal attention with RoPE and grouped key / value heads). Only the adapter's
matrices get gradients, in PEFT's convention `W x + (alpha / r) B A x` with `A` uniform in
`+-1 / sqrt(n_in)` and `B` zero at the start. `--targets` picks among `q_proj`, `k_proj`,
`v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` (default `q_proj,v_proj`), `--layers`
the layers (default all; the backward stops at the lowest one).

Precision: f32 on the CPU (`--device cuda` runs these models on an NVIDIA GPU too: see
[On CUDA](#on-cuda), "The dense Qwen3 and Llama models"). The forward runs the frozen matmuls through the inference
kernels on the weights as loaded, so the loss is the served model's. The backward needs
`W^T g`, which no kernel computes, so every frozen weight from the lowest adapted layer up is
transposed once at start, in bf16: bf16 weights keep their values, every quantized format is
dequantized and rounded to bf16. For bf16 checkpoints the gradient is that of the loss. For
quantized ones it is a straight-through estimate: the forward kernels also round activations to
int8, the backward treats each matmul as the linear map of its dequantized weights (to bf16's
precision).

Memory: the model, plus the transposes (2 bytes a weight, embedding excluded, LM head included;
earlier builds kept a quantized model's in f32, 4 bytes), plus the activations of one
episode at a time (per adapted layer and token about `8 hidden + 3 intermediate + 3 heads x
head_dim` floats). The attention backward computes the scores again instead of keeping them, in
two passes as FlashAttention-2's (the queries' gradients, then the keys' and values' a block of
up to 64 keys at a time). An episode is one
sequence; `--batch` episodes are run one after the other and their gradients summed.
`--max-tokens` (default 2048) leaves longer episodes out.

### The objective

An episode's weight is its last outcome's `reward` (clamped to -1..1) times the weight of the
outcome's `kind` (`--kind-weight tests=1,user_praise=0.3`; 1 for kinds not listed and for no
kind). Episodes without an outcome, with weight 0 or without completion tokens are left out.
The loss is over the completion tokens only, each given the prompt and the completion before it,
with `p` the model's probability of the logged token:

- weight > 0: `-ln p`, the usual likelihood (imitate what worked);
- weight < 0: `-ln(1 - p)`, which pushes the token down and vanishes, with its gradient, once
  the token is unlikely. Its gradient is that of `ln p` times the odds `p / (1 - p)`, unbounded
  for a token the model is sure of, so past odds of `--neg-clip` (default 4, `p` = 0.8) the loss
  continues along its tangent in `ln p`: the factor stays at the cap.

An episode's loss is the mean over its tokens; a batch's is `sum |w| loss / sum |w|`. Minimizing
`+ln p` for penalized episodes was not used because it has no floor (it keeps pushing tokens
that are already at zero), and a ratio against the logged `logprobs` was not used because they
are usually absent and belong to whatever adapter was attached then (`adapters`), not to the
model being trained. Every token of a penalized reply is pushed down alike, those that were fine
included: the outcome says nothing about which tokens were at fault.

The optimizer is AdamW as PyTorch's (`--lr` 2e-4, `--weight-decay` 0, betas 0.9 / 0.999) with
gradient-norm clipping (`--clip` 1), for `--steps` steps or `--epochs` (3) passes over the
training episodes, `--batch` (4) episodes a step, in an order shuffled from `--seed`.

### The gate, and updating an adapter

`--holdout` (default 0.2) of the episodes are held out: those whose id hashes into the first
fifth of the range, so an episode held out once stays held out as the log grows, and an adapter
trained earlier never saw what a later run measures it on (when none hashes there, the one of
lowest hash is held out; with a single episode there is none and nothing is written without
`--force`). After training, the held-out loss is computed for the base model, for the existing
adapter if there is one, and for the new adapter. The new one is written only when its loss is
lower than the existing adapter's, or than the base model's when the profile has none.
`--force` writes it anyway.

With an `adapter/` already there, training starts from its matrices when it has the rank, alpha,
targets and layers asked for; otherwise from a new adapter (the report's `existing_note` says
why; `--fresh` asks for that), still compared with the existing one. An existing adapter the
trainer cannot read (other modules, rsLoRA, DoRA) is only replaced with `--force`.

Writing: the new folder is written as `adapter.tmp-PID` in the profile directory, the existing
`adapter/` is renamed to `adapter.prev/` (replacing an older one), and the new folder is renamed
to `adapter/`. Between the two renames there is no `adapter/`: a request of the profile arriving
then is answered by the base model. To go back, rename `adapter.prev` to `adapter`.

`--episodes DIR --out DIR` instead of `--profile` reads the two logs from one directory and
keeps the adapter in another.

### An adapter found by search: `oxinfer heretic`

`oxinfer heretic --model M --profile DIR` ([heretic.md](heretic.md)) writes the same
`DIR/adapter` folder by another route: no gradient and no episodes, but a search over about ten
parameters that place a rank-1 edit of the attention and MLP output projections, scored by the
model's replies to two prompt sets. It shares the trainer's shape: the adapter is written only
when it does better than the unmodified model on prompts the search did not see (there, within
a KL budget), through the same writer and the same `adapter.prev` replacement, into the same
folder, loaded by the same code. Its working files are in `DIR/heretic/`. It differs where the
two methods differ: it neither reads nor continues an existing adapter, and it compares with
the unmodified model only. `lora-train` cannot read such an adapter (it has other modules than
the trainer's targets), so it replaces one only with `--force`. A profile holding such an
adapter was served once (Qwen3.5-4B and Qwen3.5-4B-Base with CUDA, the adapter copied into
`<learn dir>/<model>/fr/adapter`): `MODEL@fr` answered with the adapter, plain `MODEL` without
it, and the episode and an outcome were logged.

### What was checked of the trainer

On tiny random checkpoints (3 layers of 64, 4 heads over 2 key / value heads), Qwen3 and Llama 3
each, x86-64 CPU, `cargo test --lib lora_train`:

- the trainer's forward without an adapter gives the model's logits (maximum difference 0);
- gradients against PyTorch autograd (`tools/ref_lora_train.py` with torch 2.15.0, peft 0.22.0
  and transformers 5.24.1 builds the checkpoint, a peft LoRA on all seven targets, one rewarded
  and two penalized episodes with tokens on both sides of the cap; the ignored test
  `lora_train::tests::reference` compares): losses equal to 7 digits; the 42 matrices' gradients
  within 6.5e-7 (Qwen3) and 4.8e-7 (Llama) relative L2 error, the worst matrix 9.9e-7; after
  three clipped AdamW steps with weight decay the parameters differ from peft's by 5e-6 and 6e-5
  of the distance they moved;
- gradients against finite differences (a fourth-order stencil along a random direction per
  matrix, 42 directions, cap on and off): relative error on average 8e-5 (Llama) to 5e-4
  (Qwen3), 2e-2 at worst, which is the resolution of an f32 loss for the smallest derivatives;
- end to end: 24 episodes (12 prompts, each with a rewarded fixed completion and the base
  model's own greedy completion penalized), 40 steps at lr 2e-3, rank 8 on `q_proj` / `v_proj`:
  the adapter is written, loads through the path `--lora` takes (`lora::attach_specs`), and the
  model with it gives the trainer's logits (maximum difference 0); the mean log-probability per
  token of the rewarded completions rose for 12 of 12 (+3.06 Qwen3, +2.40 Llama) and fell for 12
  and 11 of 12 of the penalized ones (-2.27, -3.36), 5 of the 24 episodes being held out;
  held-out loss 4.05 to 2.97 and 4.09 to 3.00. A second run starts from the adapter and is
  compared with it; a run with a negative learning rate is rejected by the gate and leaves the
  folder as it was; another rank starts a new adapter.

On real weights, `bartowski/Llama-3.2-1B-Instruct-GGUF` (16 layers of 2048), 64-thread x86-64
CPU, rank 8 on `q_proj` / `v_proj` (851,968 parameters), a synthetic profile of 40 episodes (20
questions; the model's own answer with reward -1, a short answer in a fixed style with reward 1;
46 to 85 tokens each), `--lr 1e-3 --steps 30`:

| | Q8_0 | Q4_K_M |
|---|---|---|
| transposes (f32, as built then) | 4.92 GB, built in 1.2 s | 4.92 GB, 1.4 s |
| 30 steps of 4 episodes | 0.96 s a step | 0.99 s a step |
| peak resident memory | 6.5 GB | 6.0 GB |
| training loss (29 episodes) | 5.70 to 0.07 | 4.51 to 0.02 |
| held-out loss (11 episodes), base to adapter | 7.53 to 0.45 | 6.65 to 0.28 |

(The Q8_0 run had `--kind-weight user_rejected=0.5`.) One episode of 1,023 tokens (Q8_0): 3.3 s
a step, peak 8.9 GB. The Q8_0 adapter then loaded with `oxinfer --model ...Q8_0.gguf --lora
DIR/adapter` (CUDA backend active) and two questions that were not in the profile were answered
in the rewarded style, one of them wrongly. With the adapter attached on the CPU the model's
logits were within 8.7e-5 of the trainer's (logits up to 22, moved by up to 40 by the adapter).
The straight-through gradient of the Q8_0 model against a finite difference of its loss along
the gradient: 1e-4 to 2e-4 for one episode, 9e-3 to 4e-2 depending on the step for another
(`lora_train::tests::real_weights`, ignored).

Again after the attention's backward moved to two passes and the transposes to bf16, on the same
machine and model files: the tiny checkpoints' tests as above (finite differences: on average
7.9e-5 for Llama, 3.3e-4 and 5.4e-4 for Qwen3, 2.0e-2 at worst), and the run above with a profile
of the same shape made again (the first was not kept: the same 20-question design, the model's
own greedy answer of up to 45 tokens with reward -1, `Short answer: X.` with reward 1, the chat
template without a system prompt, so 22 to 65 tokens each), `--lr 1e-3 --steps 30`, rank 8 on
`q_proj` / `v_proj`:

| | Q8_0 | Q4_K_M |
|---|---|---|
| transposes (bf16) | 2.46 GB, built in 1.7 s | 2.46 GB, 1.0 s |
| 30 steps of 4 episodes | 0.85 s a step | 0.79 s a step |
| peak resident memory | 4.08 GB | 3.58 GB |
| training loss (33 episodes) | 2.645 to 0.023 | 2.607 to 0.029 |
| held-out loss (7 episodes), base to adapter | 3.488 to 0.153 | 3.388 to 0.153 |

Both adapters passed the gate and were written. With each attached on the CPU the model's logits
were within 1.0e-4 (Q8_0) and 1.1e-4 (Q4_K_M) of the trainer's (logits up to 33, moved by up
to 33 by the adapter). The straight-through gradient against the fourth-order difference along
it (`real_weights`): for a penalized episode 1.7e-4 and 3.8e-4 (Q8_0), 4.5e-4 and 3.0e-3
(Q4_K_M) at steps 1e-3 and 3e-3; for a rewarded one 8.3e-2 and 4.1e-2 (Q8_0), 8.6e-2 and 5.1e-3
(Q4_K_M), where the finite differences themselves move by 10% to 80% from one step to the next
(at 1e-2: 11.9 against 6.3-7.1 for Q8_0): the int8 rounding of the activations in the quantized
kernels makes the loss uneven at that scale.

With the server, by hand: `oxinfer serve --model llama=...Q8_0.gguf --learn-dir DIR`, eight
chat requests for `llama@demo` with outcomes alternately good and bad (`kind` `tests`), then
`oxinfer lora-train --profile DIR/llama/demo` beside the running server. The trainer read the
server's logs (7 training episodes, 1 held out); the gate refused the adapter (held-out loss
0.0003 for the base model, 0.025 with the adapter) and wrote nothing; with `--force` the folder
was written, and the profile's next request was answered with it attached (the server's
`adapter attached` line, the episode's `adapters` naming it).

Not checked: whether an adapter trained this way makes a model better at anything (the numbers
above are losses on synthetic episodes); Qwen3 real weights (none were at hand; only the tiny
checkpoint); `--quant q8` / `q4` of a safetensors checkpoint; aarch64; episodes longer than
1,023 tokens; training while the server reads the folder.

The PyTorch reference again after the attention and bf16 changes, on a DGX Spark (aarch64; torch
2.15.0, transformers 5.27.0, peft 0.22.0): the 42 matrices' gradients within 7.3e-7 (Qwen3) and
6.0e-7 (Llama) relative L2 error, the worst matrix 1.1e-6; after the three AdamW steps the
parameters differ from peft's by 5.7e-6 and 8.0e-5 of the distance they moved.

## Qwen3.5

`oxinfer lora-train` also trains the dense Qwen3.5 / 3.6 / 3.8 models (Gated DeltaNet layers
with a gated full-attention layer every fourth), from their safetensors releases, with the same
episodes, objective, optimizer, gate and adapter folder as above. `Qwen/Qwen3.5-4B-Base` is the
base for specialization this was written for:

```sh
oxinfer lora-train --model Qwen/Qwen3.5-4B-Base --profile DIR --lr 1e-3
oxinfer lora-train --model Qwen/Qwen3.5-0.8B --profile DIR \
  --targets q_proj,k_proj,v_proj,o_proj,in_proj_qkv,in_proj_z,out_proj,gate_proj,up_proj,down_proj
```

What differs is the model's side, `src/lora_train_qwen35.rs`:

**Targets.** Twelve, by transformers' names: `q_proj`, `k_proj`, `v_proj`, `o_proj` in the
full-attention layers (`q_proj` with its gate rows: `2 x heads x head_dim` outputs);
`in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`, `out_proj` in the Gated DeltaNet layers;
`gate_proj`, `up_proj`, `down_proj` in every layer. A layer gets the targets it has (an adapter
on `q_proj` alone has a quarter of the layers). The default is
`q_proj,v_proj,in_proj_qkv,out_proj`, which touches every layer. The folder holds
`base_model.model.model.language_model.layers.N.{self_attn,linear_attn,mlp}.NAME.lora_A / lora_B`
(the releases are image-text models; without `image_token_id` in the config the prefix is
`base_model.model.model.`), which `--lora`, the server's `lora=` and its profiles read
([LoRA adapters](lora.md)). The convolution, the decay parameters, the norms, the embedding,
the head and the vision tower are frozen.

**The backward pass** goes, per layer, through the MLP and the zero-centred norms as for the
dense models, and through
- gated attention: the output gate (`sigmoid` of the second half of each head's `q_proj` rows),
  causal attention over grouped key / value heads, partial RoPE (text positions: M-RoPE's three
  positions are the same), the per-head query / key norms;
- the Gated DeltaNet mixer: the gated norm (`rmsnorm(o) * w * silu(z)`), the delta rule per value
  head (`S <- g S`, `delta = beta (v - S^T k)`, `S <- S + k delta^T`, `o = S^T q`), the L2
  normalization of the queries (and their `1 / sqrt(d)`) and keys shared by the value heads of a
  key head, `beta = sigmoid(b)`, the decay `g = exp(-exp(A_log) softplus(a + dt_bias))`, the SiLU
  and the causal depthwise convolution of `in_proj_qkv`'s output.

**Memory.** An episode whose layer records (what each layer's backward reads: by the trainer's
estimate 322 KB per token and layer for the 4B, 170 KB for the 0.8B) fit in a budget keeps them
from its forward pass. The budget is an eighth of the machine's memory, within 1-16 GB (4 GB
when the memory is unknown; `OXINFER_TRAIN_RECORD_GB` sets it): with 8 GB, up to about 780
tokens for the 4B and 1,960 for the 0.8B, every layer adapted. A longer episode uses gradient
checkpointing per layer: the forward keeps only the residual entering each layer from the
lowest adapted one (`hidden` floats per token and layer), and the backward runs each layer
again from it to rebuild its record, one layer at a time (slower: see the timings below). The
delta rule's state (`128 x 128` floats per value head, 2 MB per token for the 4B's 32 heads) is
kept every 64 tokens, and the backward rebuilds the 64 states of one chunk at a time from there. The frozen
weights are transposed once for the backward, as for the dense models (bf16: 8.35 GB for the
4B, 1.49 GB for the 0.8B, the head included). Peak resident memory of the runs below: 3.66 GB
(0.8B) and 17.8 GB (4B-Base), episodes of 41 to 49 tokens.

Long episodes: `--max-tokens` (default 2048) leaves longer ones out; raise it to train on them.
One episode of the 0.8B (default targets, rank 8, 64-thread x86-64, `qwen35_train bench`):

| tokens | loss only | loss and gradient | records | peak resident memory |
|---:|---:|---:|---|---:|
| 2,048 | 3.2 s | 6.4 s | kept | 11.3 GB |
| 4,096 | 6.5 s | 21.9 s | rebuilt per layer | 5.3 GB |
| 8,192 | 14.6 s | 48.2 s | rebuilt per layer | 6.9 GB |

(Before attention's backward ran in two passes, 4,096 and 8,192 tokens took 31.1 s and 153 s:
each task added every query's update to gradients of the whole sequence's keys and values,
which outgrew the caches.) At 8,192 tokens the forward passes are 65% of the time (the loss's,
and each layer's again for its record), the attention's backward 10%.

**Precision** is the dense trainer's: f32 on the CPU, the frozen matmuls on the inference
kernels. `--quant q8` / `q4` (a safetensors release quantized as it loads) gives the
straight-through gradient described above, the transposed copy in bf16 (the same 1.49 GB for the
0.8B as from bf16 weights). Qwen4-Exp is refused.

**GGUF files** train as their safetensors releases do, with the straight-through gradient of
their quantized weights. llama.cpp's converter stores the Gated DeltaNet value heads tiled
(value head `h` reads key head `h mod n_k` instead of `h / (n_v / n_k)`; models with as many value
as key heads, as the 0.8B and 2B, are unchanged): the backward runs in the file's order, and the
adapter folder is written in Hugging Face's (the value rows of `in_proj_qkv`, the rows of
`in_proj_z`, `in_proj_b`, `in_proj_a`, the columns of `out_proj`'s `lora_A` reordered; read back
the same way), under `language_model` as for the image-text release the file comes from. A
GGUF-trained adapter is the one the safetensors release, peft and `--lora` read: see the checks
below.

**On the CPU by default.** Without `--device cuda` (below) training runs on the CPU (the command
starts no GPU backend); the adapter it writes runs on any device the model runs on.

### On CUDA

`oxinfer lora-train --device cuda` (and `qwen35_train --device cuda`) runs the passes on an NVIDIA
GPU, `src/lora_train_cuda.rs` with its kernels in `src/lora_train_cuda.cu` (compiled by NVRTC on
first use and cached as the backend's other modules). The loop, episodes, objective, gate and
adapter folder are the CPU's; only the passes move:

- **What runs on the device**: the whole forward with what the backward reads, the head's loss
  and its gradient over the completion, and the whole backward down to the lowest adapted layer:
  the frozen projections transposed (`W^T g` read from the weights as stored: no transposed copy
  is made), the adapters' products, RMSNorm, SwiGLU, gated attention with partial RoPE and
  per-head norms (FlashAttention-2's blocking: see "Attention" below), the causal
  convolution and the gated delta rule (states kept every 64 tokens and rebuilt a chunk at a time,
  each head's state split by value columns over four blocks). The host looks up the embeddings and
  sums the loss. The adapter, its gradients and AdamW's moments stay on the device for the whole
  run (`oxinfer::cuda::train::DeviceAdapter`, through `Passes::optimizer`): the step's clipping
  and update run there, and the adapter comes back once, at the end. `--host-optimizer` keeps
  the CPU's AdamW instead (the gradients then come back after each episode and the adapter goes
  up before the next).
- **Memory**: the bf16 weights are the model's own device copies; `--quant q8` / `q4` loads get a
  bf16 copy of the dequantized values (so they save no device memory). The layers' records are
  kept when they fit in free device memory (`OXINFER_TRAIN_RECORD_GB` caps it), else each layer
  runs again in the backward, as on the CPU.
- **Precision**: the frozen products run on the tensor cores against bf16 weights with each f32
  activation split into two bf16 halves (about 16 bits), every 32-wide step summed in f32; the rest
  is f32 (the softmax sums of the head in f64). Every reduction has a fixed order: a pass gives the
  same bits every time on a given GPU. For a quantized load both passes use the bf16-rounded
  dequantized weights (the CPU's forward uses its quantized kernels, which round activations to
  int8), so there the two trainers differ by more.
- `OXINFER_TRAIN_PROF=1` prints the device time per kernel.

Against the CPU trainer, one episode (half prompt, half completion; a random rank-4 adapter with
`B` nonzero; `qwen35_train compare`), RTX 5080, relative L2 error per gradient tensor (`A` and `B`
of every module):

| model, episode, targets | tensors | median / worst | all together | loss, CUDA / CPU | logits, max difference |
|---|---:|---|---:|---|---:|
| 0.8B, 64 tokens, default 4 | 96 | 1.7e-4 / 6.2e-4 | 1.8e-4 | 1.317567 / 1.317566 | 2.5e-4 |
| 0.8B, 512 tokens, all 12 | 372 | 6.4e-5 / 3.0e-4 | 5.8e-5 | 0.258959 / 0.258958 | 2.0e-4 |
| 0.8B, 2,048 tokens, all 12 | 372 | 3.5e-5 / 2.6e-4 | 3.1e-5 | 0.220294 / 0.220295 | 3.3e-4 |
| 4B-Base, 160 tokens, all 12 | 496 | 6.2e-4 / 2.0e-3 | 5.3e-4 | 0.277669 / 0.277668 | 1.2e-3 |
| 4B-Base, 512 tokens, all 12 | 496 | 2.5e-4 / 9.8e-4 | 2.4e-4 | 0.195808 / 0.195806 | 5.5e-3 |
| 0.8B `--quant q8`, 160 tokens, default 4 | 96 | 8.6e-3 / 2.4e-2 | 8.8e-3 | 0.245947 / 0.245934 | 0.11 |
| 0.8B `--quant q4`, 160 tokens, default 4 | 96 | 9.4e-3 / 3.5e-2 | 9.2e-3 | 0.219195 / 0.220160 | 0.14 |

(The rows ran on the build before the delta rule's column split, but the 0.8B 2,048-token row,
run again after it; before, its worst tensor was 2.5e-4, the rest within the digits shown. The CPU trainer is itself 6.9e-4 / 2.5e-3 from peft on
the 4B-Base at 160 tokens, table above.) A second CUDA run gave the same bits in every row. The
worst tensors are small ones (`in_proj_z`, `in_proj_a` A of middle layers). Unit tests on the tiny
checkpoint with heads of 128 (`cargo test --lib cuda::train`, skipped without an NVIDIA device):
worst gradient tensor 5.8e-5 from the CPU trainer's for a rewarded and a penalized episode over
four of the rule's chunks, logits within 3.6e-5, the same bits again and with the records rebuilt
per layer, an adapter from layer 2 up, and the device's AdamW against the host's (also on the 0.8B:
5 steps, adapters within 6.8e-6, `qwen35_train optim`).

The specialization run of the next section (120 synthetic examples, 69 steps of batches of 4,
`--lr 1e-3`, 3 epochs) with `--device cuda` and without, RTX 5080 and the same 64-thread
Threadripper:

| | 0.8B CPU | 0.8B CUDA | 4B-Base CPU | 4B-Base CUDA |
|---|---:|---:|---:|---:|
| loss of steps 1 / 2 / 5 | 1.48802 / 0.80851 / 0.00864 | 1.48802 / 0.80850 / 0.00864 | 1.37773 / 0.81758 / 0.02885 | 1.37773 / 0.81757 / 0.02892 |
| 69 steps | 62.7 s | 14.9 s | 214 s | 33.2 s |
| training loss after | 0.00019 | 0.00044 | 0.00015 | 0.00004 |
| held-out loss, base / adapter | 1.342 / 0.0118 | 1.342 / 0.0093 | 1.325 / 0.0024 | 1.325 / 0.0012 |
| peak resident memory (host) | 3.83 GB | 1.99 GB | 18.25 GB | 9.41 GB |

The 0.8B's step losses were within 1.5% of the CPU's for the first 12 steps (a run on the build
before the column split, which ended at 17.9 s and held-out loss 0.0142), then part (with the loss
near 0, AdamW's normalized steps magnify the gradients' differences); both adapters pass the gate.

Speed: tokens of one episode per second (`qwen35_train bench`, rank 8 on the default targets, half
the episode completion; the third repetition), loss only / loss and gradient:

| model, episode | RTX 5080, CUDA | Threadripper, 64 threads | RTX PRO 6000, CUDA | that machine's CPU, 192 threads |
|---|---:|---:|---:|---:|
| 0.8B, 48 tokens | 2,136 / 917 | 535 / 199 | | |
| 0.8B, 512 tokens | 11,922 / 3,617 | 761 / 322 | | |
| 0.8B, 2,048 tokens | 11,465 / 2,405 | 855 / 320 | | |
| 4B-Base, 48 tokens | 896 / 424 | 176 / 67 | 1,084 / 530 | 145 / 52 |
| 4B-Base, 512 tokens | 3,338 / 894 | 303 / 119 | 5,696 / 2,114 | 209 / 105 |
| 4B-Base, 2,048 tokens | 3,194 / 652 | 268 / 68 | 6,770 / 1,664 | 245 / 107 |
| 9B, 48 tokens | | | 997 / 442 | 123 / 45 |
| 9B, 512 tokens | | | 3,801 / 1,527 | 184 / 91 |
| 9B, 2,048 tokens | | | 4,485 / 1,098 | 145 / 48 |
| Qwen3.8-27B, 48 tokens | | | 338 / 151 | |
| Qwen3.8-27B, 512 tokens | | | 1,336 / 538 | 59 / 28 (second repetition) |
| Qwen3.8-27B, 2,048 tokens | | | 1,386 / 331 | |

On the RTX 5080 (16 GB) the 4B-Base's records do not fit beside its weights, so each layer runs
again in the backward; on the RTX PRO 6000 (`OXINFER_TRAIN_RECORD_GB=24`, a live server sharing
the card) they were kept up to that budget. Peak resident host memory there: 9.4 GB (4B-Base),
19.2 GB (9B), 54.7 GB (27B) with CUDA, against 18.9 to 38.7 GB, 36 to 41.6 GB and 121.9 GB on the
CPU. The RTX PRO 6000 numbers ran on the build before two later changes that do not touch real
models' arithmetic (loads of weights with fewer than 8 rows; clippy fixes). Device time of two
4B-Base episodes of 512 tokens with their gradient and two without, RTX 5080, before the delta
rule's column split: forward products 37% (the forward runs twice there), the rule's backward 22%,
transposed products 12%, the adapters' small products 10%, attention 13%; the split took the
rule's backward from 0.386 s to 0.112 s (8% of the device time after it). (The tables above
ran before the two changes below.)

**The optimizer on the device.** The specialization run above again (120 examples, 69 steps,
`--lr 1e-3`, `--device cuda`), RTX 5080, the adapter and AdamW kept on the device (the default
now) against `--host-optimizer`, the same build:

| | 0.8B, device | 0.8B, host | 4B-Base, device | 4B-Base, host |
|---|---:|---:|---:|---:|
| loss of steps 1 / 2 / 5 | 1.48802 / 0.80850 / 0.00864 | 1.48802 / 0.80850 / 0.00864 | 1.37773 / 0.81757 / 0.02892 | 1.37773 / 0.81757 / 0.02892 |
| seconds a step | 0.207 | 0.228 | 0.422 | 0.509 |
| held-out loss, base / adapter | 1.342 / 0.0154 | 1.342 / 0.0112 | 1.325 / 0.0014 | 1.325 / 0.0024 |

The step losses agree to the printed digits (0.8B: within 0.65% for the first 20 steps), and
part after (the first step more than 1% apart: 21 for the 0.8B, 20 for the 4B-Base), where the
loss is near 0 and AdamW's normalized steps magnify differences of the last bits, as between
the CPU and CUDA runs above. The time saved is the gradients' download, the adapter's upload
and the host's update per step: 9% (0.8B, 1.8 million parameters) and 17% (4B-Base, 4.3
million). Unit test on the tiny checkpoint (`lora_cuda_loop_keeps_the_optimizer_on_the_device`):
6 steps of 3 episodes with weight decay, the same logged losses and gradient norms either way,
the adapters within 1e-3.

**Attention.** The attention kernels are tiled as FlashAttention-2's, f32 on the CUDA cores: the
forward and the queries' gradient a block of 256 threads per 64 queries and head, the keys
64 at a time (the scores, the online softmax, the outputs in registers); the keys' and values'
gradient a block per 32 keys and key / value head, over the query heads that read them and
their queries 64 at a time. Each score is summed over the head in one order in every kernel,
so the backward's scores are the forward's bit for bit, and `D = sum_j p_j dp_j` is taken as
`dO . O`. `OXINFER_TRAIN_ATTN=warp` runs the earlier kernels (a warp per query). Against
them (`lora_cuda_tiled_attention_matches_warp_kernels`, tiny checkpoint, episodes of 29 to
321 tokens): the same loss to 7 digits, worst gradient tensor 9.3e-6, logits within 2.2e-6;
against the CPU trainer the unit test's worst tensor is unchanged (5.7e-5).

One episode, rank 8 on the default targets, half of it completion (`qwen35_train bench`, the
third repetition), RTX 5080, loss only / loss and gradient:

| GPU, model, episode | tiled | a warp per query |
|---|---:|---:|
| RTX 5080, 0.8B, 2,048 tokens | 0.13 s / 0.42 s | 0.18 s / 0.85 s |
| RTX 5080, 0.8B, 8,192 tokens | 0.59 s / 2.49 s | 1.38 s / 10.79 s |
| RTX 5080, 4B-Base, 2,048 tokens | 0.50 s / 1.78 s | 0.63 s / 3.13 s |
| RTX PRO 6000, 4B-Base, 2,048 tokens | 0.24 s / 0.68 s | 0.30 s / 1.23 s |
| RTX PRO 6000, 4B-Base, 8,192 tokens | 1.02 s / 3.92 s | 1.99 s / 14.87 s |

(RTX PRO 6000: `OXINFER_TRAIN_RECORD_GB=24`, a live server sharing the card. The 4B-Base at
8,192 tokens does not fit beside its weights on the 16 GB RTX 5080: out of device memory with
either kernel.) Device time of the 0.8B's 8,192-token episode with its gradient
(`OXINFER_TRAIN_PROF=1`): attention 34% (forward 14%, keys and values 13%, queries 7%), the
forward products 22%, the delta rule 24%.

**The dense Qwen3 and Llama models** run on the same passes (their layers are attention and MLP
only: no gate, full rotation, per-head norms for Qwen3), the targets the CPU trainer's seven.
Against the CPU trainer (`qwen35_train compare`, a random rank-4 adapter with `B` nonzero on all
seven targets, half of the episode completion), RTX 5080:

| model, episode | tensors | median / worst | all together | loss, CUDA / CPU | logits, max difference |
|---|---:|---|---:|---|---:|
| Qwen3-0.6B, 160 tokens | 392 | 1.3e-4 / 1.2e-3 | 1.3e-4 | 0.233451 / 0.233449 | 7.3e-4 |
| Qwen3-0.6B, 2,048 tokens | 392 | 6.9e-5 / 3.3e-4 | 7.3e-5 | 0.058340 / 0.058339 | 3.1e-3 |
| Llama-3.2-1B-Instruct (`unsloth/`, bf16), 160 tokens | 224 | 1.4e-4 / 4.3e-4 | 1.4e-4 | 0.276003 / 0.276003 | 1.4e-4 |
| the same, 2,048 tokens | 224 | 1.2e-4 / 3.1e-4 | 1.3e-4 | 0.173680 / 0.173680 | 1.6e-4 |

A second CUDA run gave the same bits in each row. The specialization run (the 120 record
examples, 69 steps, `--lr 1e-3`, default targets `q_proj,v_proj`), the same RTX 5080 and the
64-thread CPU:

| | Qwen3-0.6B CUDA | Qwen3-0.6B CPU | Llama-3.2-1B CUDA | Llama-3.2-1B CPU |
|---|---:|---:|---:|---:|
| loss of steps 1 / 2 / 5 | 1.83218 / 0.95113 / 0.26806 | 1.83218 / 0.95109 / 0.26804 | 2.06114 / 1.51133 / 0.58250 | 2.06115 / 1.51134 / 0.58252 |
| seconds a step | 0.187 | 0.674 | 0.126 | 0.696 |
| held-out loss, base / adapter | 1.778 / 0.0091 | 1.778 / 0.0093 | 1.843 / 0.0067 | 1.843 / 0.0045 |
| peak resident memory (host) | 1.69 GB | 2.97 GB | 2.65 GB | 5.09 GB |

Not checked of them on CUDA: GGUF files and `--quant` loads (they get the bf16 copies described
above), and other sizes.

Not done on CUDA: Inkling-2 (refused with `--device cuda`),
Qwen3.5 GGUF files and the MoE models (refused; the CPU trainer covers both), Gated DeltaNet
heads other than 128 wide, attention heads wider than 256, and attention on the tensor cores.

### Mixture-of-experts models

Qwen3.5-35B-A3B and Qwen3.6-35B-A3B (`qwen3_5_moe`: 40 layers of 2048, 256 experts of 512 with
8 chosen per token, a shared expert of 512 behind a sigmoid gate) train through the same passes,
`src/lora_train_moe.rs` taking the MLP's place:

```sh
oxinfer lora-train --model Qwen/Qwen3.5-35B-A3B --profile DIR \
  --targets q_proj,v_proj,in_proj_qkv,out_proj,experts.gate_up_proj,experts.down_proj
```

**Targets.** The twelve above, `gate_proj` / `up_proj` / `down_proj` being the shared expert's
(`mlp.shared_expert.*`), and two more: `experts.gate_up_proj` and `experts.down_proj`, an
update of its own for each of the 256 experts on the stacked expert weights, applied to the
tokens routed to that expert. The folder holds them as peft's `target_parameters` writes them
(`lora_A` `[256 r, in]`, `lora_B` `[out, 256 r]`; `gate_up_proj`'s under `mlp.experts.base_layer`
when `down_proj` is adapted too, as peft nests them), which peft and `--lora` read. Rank 8 on
both, every layer: 461 million parameters (11.5 million a layer).

**The router**, `mlp.gate` (`[256, 2048]`), is a fifteenth target, `gate`: a LoRA whose `B A x` is
added to the router's logits before the top 8 are chosen, so it moves both the choice and the
routing weights (rank 8: 18,432 parameters a layer). A low-rank update rather than the whole
matrix: the router is small (524,288 weights a layer, 21 million for the 40 layers, which a
full update would also afford), but a LoRA goes through the same folder, loader and optimizer
as every other target, and starts at the base model (`B` zero) as they do. Its gradient is
that of the routing weights (below), the choice held fixed. **Not served yet:** the inference
path does not read the router's update, so `--lora` and the server refuse a folder holding one
("module(s) match no layer"), and `lora-train` says so when it is asked to train it. A
folder without `gate` is unchanged.

**Routing** is the model's: softmax over the 256 router logits, the top 8 renormalized. The
choice is held fixed in the backward (it has no gradient), and the gradient goes through the 8
routing weights into the router's input and the router's update, through each chosen expert,
and through the shared expert and its gate, as autograd does on transformers' model.

**Memory.** The experts are never transposed (a bf16 copy would be about 64 GB): their backward
reads each routed expert's weights 16 rows at a time, dequantized to f32 as it goes, only for
the experts the episode routed to. The shared expert, the attention and DeltaNet projections
and the head are transposed as for the dense models. The record of an episode keeps, per layer
and token, each chosen expert's gate and up outputs and its output (about 110 KB).

### What was checked of the Qwen3.5 trainer

On a tiny random checkpoint (`qwen::tiny::write_train`: width 64; two Gated DeltaNet layers, a
gated attention layer of 4 heads over 2 key / value heads with a quarter of each head rotated,
a third DeltaNet layer; 4 value heads over 2 key heads), x86-64 CPU, `cargo test --lib
lora_train::qwen35` (the tests keep the rule's states every 8 tokens instead of 64, so episodes
run over several chunks):

- the trainer's forward without an adapter gives the model's logits, maximum difference 0 (also
  on `qwen::tiny::write`'s checkpoint of heads of 128);
- gradients against finite differences of the loss (a fourth-order stencil along a random
  direction per matrix, the twelve targets on every layer: 62 directions; a rewarded and two
  penalized episodes, the cap on the odds on and off): relative error on average 4.0e-4 and
  4.8e-4, 1.4e-2 at worst. The stencil has two steps: at the larger, the deepest layers'
  DeltaNet inputs were up to 150% off (the loss curves too much there: the derivative along
  layer 1's `in_proj_qkv` A is 0.1722, the stencils give -0.084 and 0.1720);
- an adapter from layer 1, 2 or 3 up gets the gradients the whole backward gives those layers;
- the backward from the records kept by the forward and from each layer run again give the
  same gradients, bit for bit;
- end to end on 24 episodes as for the dense models, all twelve targets: training loss 3.31 to
  0.04, held-out 4.05 to 0.82; the folder attached through `--lora`'s path gives the trainer's
  logits (maximum difference 0, the adapter moving them by up to 5.4); the rewarded completions
  more likely for 12 of 12, the penalized ones less for 12 of 12.

On the real checkpoints (`examples/qwen35_train.rs`), x86-64 CPU (Threadripper, 64 threads,
other jobs running):

- gradients against a central difference of the loss along each matrix's gradient (a step that
  moves the loss by 1e-3 of itself; random directions give derivatives too small for the f32
  loss), a random rank-4 adapter with `B` nonzero on all twelve targets, one episode of 96 / 64
  tokens: Qwen3.5-0.8B layers 18-23, 92 derivatives, relative error on average 1.7e-3, at worst
  3.8e-2; Qwen3.5-4B-Base layers 28-31, 62 derivatives, on average 4.0e-3, at worst 0.12 (the
  smallest gradient, `in_proj_a`'s A of layer 29, 2.8e-4; every other within 4e-2). With a step
  ten times larger the small DeltaNet gate gradients of the 0.8B drift up to 73% off: curvature;
- the trainer's logits with a trained adapter against the model's with the same folder attached
  as `--lora` attaches it, 200 tokens: within 7.0e-5 (0.8B; the adapter moves them by up to
  20.5) and 4.7e-4 (4B-Base; by up to 29.9).

A specialization run on each, from `tools/lora_record_data.py`: 120 synthetic examples of a
sentence about a person, a city and a year (8 sentence shapes, 40 names, 40 cities) and a record
of them in a format nothing in the prompt names (`Text: In 1987, Maria moved to Lisbon.\nRecord:`
then ` {"who": "MARIA", "where": "Lisbon", "when": 1987}`), as plain text (no chat template),
reward 1, 41 to 49 tokens each, written into a profile by `qwen35_train episodes`. Then
`oxinfer lora-train --profile DIR --lr 1e-3` (rank 8, default targets, 3 epochs of batches of 4:
69 steps; 91 episodes trained, 29 held out), and greedy replies (`qwen35_train generate`) to the
29 held-out prompts and to 12 written apart with names, cities and sentence shapes none of the
120 has (`Back in 1999, Wolfgang taught chemistry in Reykjavik.`):

| | Qwen3.5-0.8B | Qwen3.5-4B-Base |
|---|---|---|
| trainable parameters | 1,794,048 | 4,259,840 |
| training loss, before / after | 1.353 / 0.0002 | 1.332 / 0.00004 |
| held-out loss, base model / adapter | 1.342 / 0.0106 | 1.325 / 0.0057 |
| 69 steps | 165 s (2.39 s a step) | 394 s (5.71 s a step) |
| peak resident memory | 3.66 GB | 17.8 GB |
| held-out replies in the record exactly, base / adapter | 0 / 29 of 29 | 0 / 29 of 29 |
| unseen names, cities and shapes, base / adapter | 0 / 11 of 12 | 0 / 12 of 12 |

Without the adapter the models answer with the year, or repeat the sentence. The 0.8B's miss
spells a name it had not seen (`BETRIZ` for Beatriz).

The 4B-Base adapter then, with the CUDA backend (RTX 5080):
- `oxinfer --model Qwen/Qwen3.5-4B-Base --raw --lora DIR/adapter` (and the 0.8B's on the 0.8B):
  the record for the Wolfgang sentence; the same command without `--lora`, the year;
- `oxinfer serve` with the folder copied into a profile (`<learn dir>/base/rec/adapter`): a chat
  request for `base@rec` was answered with the record (the server's `adapter attached` line),
  one for `base` with a Markdown list of the facts; and with `lora=DIR/adapter` in the model's
  options, `/v1/completions` gave the record for two of the unseen sentences.

Speed (tokens of one episode per second, prompt and completion, `qwen35_train bench`: half of
the episode completion, rank 8 on the default targets; the machine was running other jobs, so
these move by 10-20% between runs):

| model, episode | loss only | loss and gradient, records kept | records rebuilt per layer |
|---|---:|---:|---:|
| 4B-Base, 48 tokens | 136-158 | 52-55 | |
| 4B-Base, 512 tokens | 193-278 | 97-113 | 60-65 |
| 0.8B, 48 tokens | 464-535 | 165-194 | |
| 0.8B, 256 tokens | 635-691 | 219-289 | |
| 0.8B, 1,024 tokens | 572-823 | 300-336 | 182-192 |

The training run above, again with this build: 69 steps of the 4B-Base in 261 s (3.78 s a
step, about 47 tokens a second over the batches' 178 tokens on average), held-out loss 1.325 to
0.0038, peak resident memory 18.25 GB. (The table's first runs were on an earlier build whose
backward of the delta rule did not vectorize and which always rebuilt the records.) Of a 4B-Base episode of 48 tokens with
its gradient (0.9 s), the forward pass is about a third, the delta rule's backward a fifth, the transposed matmuls of the
MLPs' and mixers' backward most of the rest; `OXINFER_TRAIN_PROF=1` prints the split.

#### Against PyTorch and peft

`qwen35_train dump MODEL DIR` writes an adapter (a random rank-4 one with `B` nonzero, or
`--adapter`'s), the gradients of one episode's loss with respect to every `lora_A` / `lora_B`,
and the logits; `tools/lora_peft_check.py` loads the checkpoint with transformers (f32, eager
attention, the Gated DeltaNet layers on transformers' PyTorch path) and the folder with
`peft.PeftModel.from_pretrained`, and compares. torch 2.15.0 (CPU), transformers 5.26.0, peft
0.22.0, x86-64:

| model, episode, adapter | tensors | gradients: relative L2 error, median / worst | loss, torch / oxinfer | logits, max difference |
|---|---:|---|---|---|
| 0.8B, 64 tokens, random, 12 targets x 24 layers | 372 | 1.8e-4 / 8.1e-4 | 1.344229 / 1.344251 | 8.2e-5 |
| 0.8B, 300 tokens, same | 372 | 1.2e-4 / 4.9e-4 | 0.257001 / 0.257003 | 8.2e-5 |
| 0.8B, 2,048 tokens, same | 372 | 1.2e-5 / 6.4e-5 | 0.220295 / 0.220295 | 8.2e-5 |
| 0.8B, 200 tokens, the trained adapter of the run above | 96 | 2.5e-5 / 8.5e-5 | 0.592469 / 0.592470 | 9.9e-5 |
| 4B-Base, 160 tokens, random, 12 targets x 32 layers | 496 | 6.9e-4 / 2.5e-3 | 0.277659 / 0.277668 | 5.6e-4 |

(Logits: peft's with the adapter against the trainer's; against the inference forward with the
folder attached as `--lora` attaches it they are within 7.2e-5 to 6.5e-4 as well, and the base
models' within 7.8e-5 and 4.6e-4. The adapters move the logits by 3.4 to 20.4; the argmax
agrees at every position.) peft made exactly the folder's modules (no vision tower module,
`layers_to_transform` read) and read their values unchanged. The worst tensors are small
gradients (`in_proj_a`'s, `v_proj`'s A in the last layers).

#### aarch64

The synthetic 0.8B run above (69 steps), on a DGX Spark's CPU (Grace, 20 cores, NEON) and on the
x86-64 machine: the same loss and gradient norm at every step to the printed 5 digits, the same
held-out loss (1.34203 to 0.01061), and adapter files identical byte for byte. Again with the
two-pass attention backward and bf16 transposes, the same again (held-out loss 1.34203 to
0.01182 on both, adapter files identical). 53-54 s for the 69 steps on the Spark, 85 s on the
x86-64 machine (busy with other jobs).

#### Quantized weights

The 0.8B loaded with `--quant q8` and `--quant q4`: gradients against central differences as
above (layers 18-23, all twelve targets, 160 tokens, a step of 3e-4 of the loss), 92 directions,
relative error on average 2.4e-3 (q8) and 3.0e-3 (q4), at worst 1.2e-2 and 2.8e-2; the synthetic
run: held-out loss 1.337 to 0.0064 (q8) and 1.308 to 0.0071 (q4), peak resident memory 4.67 GB
and 4.24 GB; the q4 adapter attached to the q4 model gave the record for 29 of the 29 held-out
prompts, and the trainer's logits within 6.3e-5 of the attached model's (8.4e-5 for q8).

#### GGUF files

On the tiny checkpoint (4 value heads over 2 key heads) with its Gated DeltaNet weights
reordered in memory as a GGUF file of the same weights loads (`cargo test --lib
lora_train::qwen35`): the model's logits unchanged; an adapter saved from the safetensors order
and read by the tiled model gives logits within 5.6e-6 (the adapter moving them by 4.5), and
saved again, the same folder value for value; the tiled model's gradients written as a folder
are the safetensors order's within 2.5e-5 of the largest; finite differences along 62
directions, on average 3.3e-4, at worst 5.4e-3.

`ggml-org/Qwen3.5-4B-GGUF` (BF16 and Q8_0, 16 key heads and 32 value heads: tiled) against
`Qwen/Qwen3.5-4B`, DGX Spark CPU, `qwen35_train` (a random rank-4 adapter with `B` nonzero on
all twelve targets):

- gradients against central differences, layers 28-31, 96 tokens, 62 directions: on average
  1.2e-3, at worst 1.6e-2 (BF16 file); 1.7e-3 and 1.7e-2 (Q8_0 file);
- an adapter of every layer made and saved by the trainer on the BF16 file (`dump`), then read
  by the trainer on the safetensors release (`dump --adapter`), 160 tokens
  (`tools/lora_dump_compare.py`): the same loss (0.362265), logits within 1.4e-3 of each other
  with the adapter, by the trainer and by `--lora` (the two files' base logits differ by 1.6e-3;
  logits up to 27, the adapter moving them by 8.1), the 496 gradient tensors within 3.0e-5
  (median) and 1.6e-4 (worst) relative L2 error;
- the same folder with peft on the safetensors release (`tools/lora_peft_check.py`): peft made
  its 496 tensors and read them unchanged; logits within 1.4e-3 of the trainer's on the GGUF
  file; loss 0.362226 (torch) against 0.362265; gradients within 9.4e-4 (median) and 3.1e-3
  (worst);
- the Q8_0 file with the same adapter: logits up to 9.0 away from the bf16 release's, gradients
  41% off (median), as far as the safetensors release loaded with `--quant q8` is (8.9, 41%):
  an 8-bit model with this adapter on this near-converged episode (loss 0.36) is another
  function; the Q8_0 file against `--quant q8`: logits within 0.93, gradients 2.9e-2 (median).

#### Mixture of experts

On `qwen::tiny::write`'s MoE checkpoint (4 experts with separate gate / up / down weights, 2
per token, a gated shared expert; `cargo test --lib lora_train::qwen35`), x86-64 and aarch64:

- the trainer's forward without an adapter against the model's: 7.0e-7 (logits up to 0.8);
- an adapter on all fourteen targets attached as `--lora` attaches it: the trainer's logits
  within 1.9e-6 (the adapter moving them by 0.97);
- the records kept or rebuilt: the same gradients bit for bit;
- gradients against finite differences, 78 directions (the experts' stacked updates included),
  with the routing of the unshifted adapter held in the shifted passes (a test-only replay; the
  gradient is the one of fixed routing, as autograd's): on average 4.4e-4, at worst 1.8e-2.
  Without the replay one derivative of 62 followed a change of the chosen experts (finite
  differences 0.39 and -0.023 against -0.050).
- with the router's update (all fifteen targets, 86 directions, the replay as above): the 8
  router directions within 4.6e-5 to 3.0e-3 of the finite differences (derivatives of 3e-4 to
  3e-3); all 86 on average 1.1e-3, at worst 4.7e-2 (`in_proj_qkv`'s B of layer 0, whose loss
  curves more with the router's random update on top: its stencils at the two larger steps give
  -0.30 and -0.019 against 0.11); the folder written and read back value for value, and refused
  by `--lora`.

**How the router's gradient is checked.** The loss is not differentiable in the router's
update: a step that changes which 8 experts a token takes makes the loss jump, and a central
difference across a jump measures the jump, not the slope (the smaller the step, the larger
the error). The gradient is the one of the loss with the choice held, which is what autograd
computes on transformers' model too (the top-k indices carry no gradient). So the finite
differences are taken on that same function: the unshifted pass records each MoE layer's
choice and the shifted passes reuse it, their routing weights recomputed from their own logits
(`qwen35_train fd --fixed-routing`, `Routing::Replay`). The gradient's other half, how often
real steps cross a jump, is counted rather than assumed: without `--fixed-routing`, `fd` prints
for each derivative the expert choices the two shifted passes changed (`Routing::Compare`), so
a derivative far off can be told from one that crossed a change of routing.

Against PyTorch and peft (`tools/moe_lora_tiny.py`'s 4-layer `Qwen3_5MoeForCausalLM`: 8
experts as fused 3-D `gate_up_proj` / `down_proj`, 3 per token, a shared expert; `qwen35_train
dump` with all fourteen targets, 40 tokens, `tools/lora_peft_check.py`; torch 2.15.0,
transformers 5.27.0, peft 0.22.0, aarch64): peft made the folder's 78 tensors (the stacked
experts' under `mlp.experts` and `mlp.experts.base_layer`) and read them unchanged; logits within
6.7e-5 of the trainer's and of `--lora`'s (moved by up to 7.0 by the adapter); loss 8.292643
(torch) against 8.292646; the 78 gradient tensors within 1.2e-5 (median) and 2.8e-5 (worst)
relative L2 error.

`Qwen/Qwen3.5-35B-A3B` (bf16 safetensors, 67 GB, fused 3-D experts) on a DGX Spark's CPU (20
cores, 121 GB), `qwen35_train`:

- gradients against central differences, layers 36-39, all fourteen targets (a random rank-4
  adapter, `B` nonzero, every expert's update included), 96 tokens, 78 directions: with the
  routing held (`fd --fixed-routing`, the shifted passes choosing the unshifted pass's experts)
  on average 9.2e-4, at worst 1.4e-2 (`in_proj_a`'s A of layer 38, a gradient of 4.9e-4) at a
  step of 1e-3 of the loss, and 2.0e-3 / 9.9e-3 at 3e-4. With free routing: on average 6.3e-3,
  at worst 0.17 (`out_proj`'s and `in_proj_a`'s A of layer 36, below the three MoE layers whose
  choice they move: their finite differences went from -1.4e-4 to 3.0e-4 to 5.0e-4 at steps of
  3e-4, 1e-3 and 3e-3 against 4.6e-4, the error growing as the step shrinks, as a jump in the
  loss makes it). The 16 derivatives of the experts' updates were within 1.6e-3 either way.
  Peak resident memory 72.3 GB; the episode's loss and gradient in 1.5 s;
- one episode, every layer adapted, rank 8 (`bench`, two repetitions; tokens a second of the
  whole episode, the transposed copy 3.78 GB built in 1.5 s, loaded in 23 s):

| targets | tokens | loss only | loss and gradient | peak resident memory |
|---|---:|---:|---:|---:|
| `q_proj,v_proj,in_proj_qkv,out_proj` (experts frozen) | 256 | 91-138 | 48-53 | 77.9 GB |
| the same | 1,024 | 106-175 | 46-48 | 87.1 GB |
| the same and `experts.gate_up_proj,experts.down_proj` (466 million parameters) | 256 | 96-134 | 46-51 | 80.5 GB |
| the same | 1,024 | 104-171 | 45-47 | 89.8 GB |
| all fourteen targets | 256 | 96-132 | 45-50 | 80.6 GB |
| the same | 1,024 | 104-162 | 44-46 | 89.8 GB |

- `oxinfer lora-train --lr 1e-3 --steps 12` on the 120 record examples (`tools/lora_record_data.py`,
  91 trained, 29 held out), targets `q_proj,v_proj,in_proj_qkv,out_proj,experts.gate_up_proj,
  experts.down_proj` (466,329,600 parameters): training loss 1.192 to 0.0065, held-out loss
  1.168 (base model) to 0.0037, 6.1 s a step (about 180 tokens a step), peak resident memory
  86.0 GB, 3 min 53 s in all. With the folder attached as `--lora` attaches it (`qwen35_train
  generate --lora`; the per-expert updates through the inference path's stacked-expert reader),
  the 29 held-out prompts were answered with the record exactly, 29 of 29; without it 0 of 29
  (the year, or the sentence again).

#### Larger and later checkpoints

Qwen3.8-27B (`Qwen/Qwen3.8-27B`, safetensors: 64 layers of 5120, Gated DeltaNet layers of 48
value heads over 16 key heads, untied head; the config's `model_type` is Qwen3.5's), on a DGX
Spark's CPU (121 GB):

- gradients against central differences as above, layers 60-63, all twelve targets, one
  episode of 48 / 48 tokens: 62 directions, relative error on average 1.3e-3, at worst 2.0e-2
  (`in_proj_a`'s A of layer 61, a gradient of 3.6e-4); peak resident memory 60.1 GB;
- every layer adapted (default targets, rank 8): the transposed copy is 51.1 GB (built in
  23 s), peak resident memory 112.8 GB with the model's 52 GB, one episode of 256 tokens in
  11.6 s for the loss and 21.5 s with the gradient (22 and 12 tokens a second). Adapting only
  the top layers (`--layers`) keeps the copy to those layers and the head.

`Qwen/Qwen3.6-27B`'s `config.json` gives the same model class and shapes as Qwen3.8-27B's
(`qwen3_5`, 64 layers of 5120, intermediate 17408, 24 heads over 4 key / value heads of 256,
DeltaNet heads 48 over 16 of 128, a full-attention layer every fourth, untied head). Its weights
on a DGX Spark's CPU, gradients against central differences as above, layers 60-63, all twelve
targets, one episode of 48 / 48 tokens: 62 directions, relative error on average 1.3e-3, at
worst 5.9e-3 (`in_proj_a`'s B of layer 60, a gradient of 1.2e-3); loaded in 23.8 s, the
episode's loss and gradient in 4.7 s, peak resident memory 60.1 GB.

#### A public instruction dataset

`tools/lora_alpaca_data.py 400` writes the first 400 rows of `tatsu-lab/alpaca` (CC BY-NC 4.0)
whose instruction and input fit in 300 characters and output in 400, as Alpaca's prompt without
its preamble (`### Instruction:\n...\n\n[### Input:\n...\n\n]### Response:\n`) and the output
followed by `<|endoftext|>`, 20 to 130 tokens (55 on average). Qwen3.5-4B-Base, `oxinfer
lora-train --profile DIR --lr 3e-4 --epochs 2` (rank 8, default targets, 316 episodes trained,
84 held out, 158 steps), on a DGX Spark's CPU:

| | |
|---|---|
| training loss, before / after | 1.598 / 0.463 |
| held-out loss, base model / adapter | 1.508 / 1.005 |
| 158 steps | 543 s (3.4 s a step) |
| peak resident memory | 19.0 GB |

Greedy replies to the first 8 held-out prompts (`qwen35_train generate ... --only-holdout
--first 8 --multiline --max 120`): without the adapter, 7 of the 8 ran to the 120-token limit,
5 of them going on with more `### Instruction:` / `### Response:` blocks of their own (one with
a `<think>` block); with it, all 8 ended with the end-of-text token after a reply in the
dataset's short style, 3 of them equal to the dataset's output:

| prompt (instruction, input) | base model | adapter | dataset |
|---|---|---|---|
| Identify the odd one out. Twitter, Instagram, Telegram | "The odd one out is **Telegram**. **Reasoning:** ..." (then stops) | "Telegram" | "Telegram" |
| Find the area of a circle given its radius. Radius = 4 | the formula in LaTeX, cut at 120 tokens | "The area of the circle is 50.24 square units." | "... equal to 12.5664 square units. ..." (wrong: that is 4 pi) |
| Arrange the given numbers in ascending order. 2, 4, 0, 8, 3 | five numbered steps, "0, 2, 3, 4, 8", then the prompt's format again | "0, 2, 3, 4, 8" | "0, 2, 3, 4, 8" |
| Give two examples of a liquid. | two bolded examples, then a new instruction of its own about solids | "Water and milk." | "Two examples of liquids are water and oil." |
| Analyze the given text for its tone. (a sentence about COVID-19) | "neutral", then the prompt again and a `<think>` block | "The tone of the text is somber and reflective." | "The tone of the text is one of concern and recognition of ..." |

(The adapter's circle area is 16 x 3.14. Exact match is not the measure for open-ended
instructions: the held-out loss is.)

Not checked: Metal or GPUs other than NVIDIA ones (CUDA training, dense Qwen3.5 only: "On
CUDA" above), episodes over 8,192 tokens, and whether an adapter trained on the Alpaca slice
helps on anything but that format; of the MoE models, Qwen3.6-35B-A3B (only Qwen3.5-35B-A3B
was run), their GGUF files, training them on CUDA, peft on the 35B itself (only on the tiny
MoE: the 35B in f32 does not fit beside the trainer), the router's update with peft, and serving
it (the inference path does not read it).

## Inkling-2

`oxinfer lora-train` also trains Inkling-2 (`inkling2`, and `inkling2_loop`: Inkling-2-Mini), from
the release (NVFP4 / MXFP8 experts) or a GGUF file, with the same episodes, objective, optimizer,
gate and adapter folder as above. What differs is the model's side, `src/inkling_train.rs`:

```sh
oxinfer lora-train --model thinkingmachines/Inkling-2-Mini --profile DIR
oxinfer lora-train --model ggml-org/Inkling-2-Mini-GGUF:Q8_0 --profile DIR --rank 16 \
  --targets wo_ud,wq_du --grad-window 512 --max-tokens 8192
```

**What trains.** `--targets` picks among the seven attention projections, by the release's
names: `wq_du`, `wk_dv`, `wv_dv`, `wr_du` (the relative-position vectors), `gate_attn` (the
output gate), `attn_sink_proj` and `wo_ud` (the output projection: the default, and where the
published adapters of this model sit). Everything else is frozen: the experts and their router,
the convolutions, the loop's gates, the embedding and the head. A looped layer has one pair,
used in each of its three passes: its gradient is the sum over them. The folder holds
`base_model.model.model.llm.layers.N.attn.NAME.lora_A / lora_B`, which `--lora` and the server's
profiles read ([LoRA adapters](lora.md)).

**The backward pass** goes through all of the text forward ([Inkling-2](inkling.md)): the final
norm and soft-capped logits; per layer application the short convolutions, the routed experts
with their soft-capped SwiGLU, the attention residual's mixes over the block states, attention
with its sliding window, relative-position bias, sink, clips, log scaling, key / value
convolutions (the per-token taps of the full layers included) and output gate; and through the
loop: the messages read from the previous pass, their gates, and the stream each pass starts
again from. The choice of experts is taken from the forward pass and has no gradient; the
routing weights (the chosen experts' sigmoid scores, renormalized) do, into the router's input,
which is what PyTorch's autograd does on transformers' model. Images are not handled.

**Precision.** float32 on the CPU, and the gradient is that of the loss computed (not a
straight-through estimate): the forward runs the frozen matmuls on the f32 GEMM, which decodes
bf16, NVFP4, MXFP8 and GGUF blocks to their stored values and does not round activations (the
trainer refuses to run with an int8 prefill GEMM selected, or with a GPU backend active), and
the backward multiplies by the same values, 16 rows dequantized at a time: no transposed copy of
any weight is made, and only the experts a sequence routes to are read. The served model
differs from the trained one where its kernels round activations to int8 (decode steps on
quantized weights, and prompts where the int8 prefill GEMM runs): [inkling.md](inkling.md) has
the size of that (KL 2.8e-4 for decode steps on the release).

**Memory.** The forward keeps the stream entering each of the 48 layer applications and the
routing, 453 KB per token for Mini (`(48 + 1) x 2304` floats); the backward then runs each
application again from its saved input to rebuild what its gradient reads (the projections'
outputs, the experts' pre-activations and outputs: by the sizes of those arrays about 0.5 MB per
token and application, so some 23 MB per token if all 48 were kept at once), one application at
a time, and computes the attention scores again rather than keeping them.
Measured on the release (19.5 GB): 19.7 GB peak resident for episodes of 30 tokens, 22.7 GB for
one of 2,048, so about 1.5 MB per token in all. Longer episodes were not run: by these numbers
8k tokens would take about 12 GB over the model and 32k about 48 GB (of which 15 GB kept), and
`--max-tokens` (default 2048) has to be raised for them. The 8 full-attention applications cost
time quadratic in the length.

`--grad-window N` truncates the gradient: the whole episode runs forward, and the backward
treats the positions more than `N` before the completion as constants (their adapter outputs get
no gradient, and nothing is propagated into them). It saves backward time, not memory.

### What was checked of the Inkling-2 trainer

The reference is PyTorch autograd on transformers' `Inkling2ForConditionalGeneration` /
`Inkling2LoopForConditionalGeneration` (5.24.0, torch 2.15.0, float64) with the pairs added as
forward hooks on the seven `nn.Linear`s of each attention (`tools/ref_inkling2_lora_grad.py`,
`examples/inkling2_train.rs check`): the same token ids, completion, adapter (random `A`, and a
random `B` of standard deviation 0.05 so that both factors have gradient) and objective. Tiny
random checkpoints of `tools/inkling2_tiny.py` (12 layers of 64, every text feature on: windows
and relative extents shorter than the sequence, clips that bite, log scaling, sinks, soft caps),
120 tokens of which the last 40 are the completion, rank 2 on all seven projections of every
layer (84 pairs) unless said; the relative error is `|g - g_ref| / |g_ref|` over all gradients
together, and for the worst of the 168 matrices:

| Checkpoint | Episode | Loss, mine and the reference's | Together | Worst matrix |
|---|---|---|---:|---:|
| `inkling2` (no loop), float experts | rewarded | 7.610146 / 7.610143 | 1.4e-4 | 2.3e-4 |
| | penalized | 0.002418 / 0.002418 | 4.8e-5 | 1.3e-4 |
| | rewarded, rank 8 on `wo_ud` only | 7.416416 / 7.416418 | 3.8e-5 | 5.4e-5 |
| `inkling2_loop`, NVFP4 / MXFP8 experts (`--packed`), `QSCALE=0.5 ROUTE=1 SPREAD=1` | rewarded | 7.600107 / 7.600132 | 1.2e-3 | 2.4e-3 |
| | penalized | 0.002334 / 0.002334 | 1.0e-3 | 2.4e-3 |
| | rewarded, rank 8 on `wo_ud` only | 7.212864 / 7.212912 | 1.0e-3 | 1.5e-3 |
| the same with `QSCALE=0.3 ROUTE=0.5 SPREAD=2` | rewarded / penalized / `wo_ud` | within 3.4e-5 | 7.7e-4 / 9.2e-4 / 4.4e-4 | 1.5e-3 / 1.5e-3 / 5.0e-4 |
| `inkling2_loop --packed` as [inkling.md](inkling.md) checks it (`QSCALE=1`) | rewarded / penalized / `wo_ud` | within 1.5e-4 | 3.3e-3 / 4.1e-3 / 5.9e-3 | 9.5e-3 / 8.1e-3 / 7.3e-3 |

The looped rows are as far from the reference as the forward is: the float32 forward of a
random looped model drifts from the float64 one ([inkling.md](inkling.md), "Tiny random
checkpoints"; here the completion's log-probabilities differ by 5e-4 to 6e-3, against 8e-5 at
most without the loop), and the gradients follow. Five more sequences of 80 tokens were run on
the default looped checkpoint with float experts, with an earlier form of the loss (a weighted
sum, every fourth target penalized): four within 2.6e-3 to 6.4e-3 together (one of them with a
single matrix, the last layer's `wr_du`, 66% off), and one 12% off, whose float32 forward has a
log-probability 0.12 from the float64 one. On the first of them transformers' own float32
gradients are 108% from its float64 ones (its loss 122.2 against 116.7): at this size the
reference in float32 is no reference. The penalized rows' tokens are all unlikely, so they do
not reach the cap on the odds; the cap is the dense trainer's code, checked above.

Unit tests (`cargo test --lib inkling::train`, the Rust-only tiny looped checkpoint, x86-64):

- central differences of the loss along random directions, one projection kind and one factor at
  a time (28 directions, for a rewarded and for a penalized sequence, the routing held as the
  gradient holds it): within the 2e-2 that a float32 loss resolves;
- a gradient window as long as the sequence gives the same gradients bit for bit, a shorter one
  the same loss and other gradients;
- the adapter written by the trainer, read back, and attached as `--lora` attaches it
  (`lora::attach_specs`): the inference forward's logits are within 2.2e-5 of the training
  forward's (the adapter moves them by 4.5), and the base model's within 2.8e-5;
- the training loop on six episodes (one penalized): the loss goes down and the folder loads.

On real weights, one DGX Spark (GB10; the training is on its 20 CPU cores, 10 Cortex-X925 and
10 Cortex-A725, the machine shared with another job's runs in turn), rank 8 / alpha 16 on
`wo_ud` of the 24 layers (1,032,192 parameters) unless said:

- **A gradient against transformers.** `tools/ref_inkling2_lora_grad.py --real` runs
  transformers in float32 on `thinkingmachines/Inkling-2-Mini` as stored (the loading of
  `tools/ref_inkling2_mini.py`) on a 45-token chat exchange whose 20-token reply is the
  completion, with a random adapter: loss 2.808228 against the reference's 2.808225, the
  completion's log-probabilities within 1.6e-5, and the gradients of the 48 matrices within
  9.6e-5 together, 1.3e-4 for the worst one. The reference peaked at 81 GB (sampled every 5 s)
  and only fits the 121 GB machine with the experts' float32 weights kept out of autograd's graph
  (`FrozenLinear` in the script recomputes them from the stored bfloat16 in the backward): as
  first written it passed 118 GB and was stopped.
- **Training.** A synthetic profile of 7 episodes (`examples/inkling2_train.rs episodes`: five
  questions answered in a fixed pirate style with reward 1, two plain answers with reward -1;
  19 to 32 tokens each, 109 completion tokens), `--steps 8 --batch 7 --holdout 0 --force --lr
  1e-3`: the training loss went from 3.27 to 0.28 on the release (19.5 GB) and, in 6 steps, from
  3.29 to 0.81 on ggml-org's Q8_0 GGUF (27.8 GB).
- **The adapter through `--lora`.** The folder each run wrote, attached as `--lora` attaches it:
  the inference forward's logits on a 26-token exchange are within 6.7e-5 (release) and 4.5e-5
  (Q8_0) of the training forward's, which the adapter moves by up to 44 and 51; the base model's
  two forwards are within 8.8e-5 and 5.2e-5 (`examples/inkling2_train.rs agree`, the CPU's exact
  prefill GEMM on both sides).
- **Served to a profile.** `oxinfer serve --model "ink=thinkingmachines/Inkling-2-Mini,
  device=cuda,mtp=0,draft=none" --learn-dir DIR` (CUDA backend active), greedy replies to two
  questions that are not in the profile: `ink` and `ink@p` without an adapter answered
  "Tokyo." and "There are 7 days in a week."; with the trained folder copied to
  `DIR/ink/p/adapter`, `ink@p` answered "Ahoy! The capital of Japan be Tokyo, matey." and
  "Ahoy! A week be seven days, matey.", the texts of a server loaded with `lora=` that folder,
  while `ink` kept its two answers; after `DELETE .../profiles/p/adapter`, `ink@p` answered
  "Tokyo." again. The requests took 1.6 to 2.7 s before the attach (after the first), then 1.5
  to 2.0 s for the profile and 4.6 to 5.1 s for the base model: at that time the CUDA engine
  left a model with an attached adapter to the CPU, switched on or not (measured since, below).
  `engine::pool_slots::tests::inkling_adapters_attach_to_a_loaded_model_and_switch_per_request`
  checks the same on the tiny checkpoint, CPU: two adapters side by side, one replaced, one
  detached, each reply equal to that of a model loaded with `lora=` or with none.
- **Served to a profile, on the GPU.** The CUDA engine now runs the adapters' updates as side
  paths ([lora.md](lora.md#gpu-plans)), so a model that takes profiles stays on the GPU. The
  same server (`ink=RELEASE,device=cuda`, `--parallel 2`, a system message, `temperature` 0,
  `max_tokens` 200), the same trained folder (rank 8 on the 24 `wo_ud`) and two questions,
  on the GB10, the build before this change and after it, seconds per request:

  | Request | Tokens | Before | After |
  |---|---:|---:|---:|
  | `ink`, "capital of Japan", before the attach | 61 | 2.1 | 2.0 to 2.1 |
  | `ink`, "four sentences about the sea", before the attach | 200 | 5.7 | 5.7 |
  | `ink@p`, capital, adapter in place ("Ahoy! The capital of Japan be Tokyo, matey.") | 16 | 2.2 to 2.3 | 1.1 |
  | `ink`, capital, adapter in place | 61 | 5.0 to 5.3 | 2.8 to 2.9 |
  | `ink@p`, sea, adapter in place | 200 | 6.8 to 7.2 | 4.7 to 4.8 |
  | `ink`, sea, adapter in place | 186 before, 200 after | 10.2 to 11.1 | 5.5 to 5.7 |
  | `ink@p`, capital, after `DELETE .../adapter` | 61 | 5.1 to 5.2 | 2.4 to 2.5 |
  | `ink@p`, sea, after the delete | 186 before, 200 after | 10.3 to 10.4 | 5.7 |

  (Two servers of each build, loaded with and without `mtp=0,draft=none`: neither drafts, see
  below.)

  Before, the base model's sea reply changed once the adapter was attached (the CPU's decode
  steps do not round as the GPU's do) and the model stayed on the CPU after the delete; after,
  `ink` gives the same text before, during and after (`OXINFER_GPU_PLAN_DEBUG=1`: 24 updates on
  the device, none without a GPU path). The profile's sea reply is "Ahoy!" repeated to the
  token limit (the adapter was trained on one-line answers); why those 200 tokens take less
  time than the base model's was not looked at. Decode and prefill rates with and without
  adapters: [inkling.md](inkling.md#the-cuda-engine). On the RTX 5080, AtomicChat's AD-IQ2_M with the
  same adapter (after this change only): `ink`'s 200-token sea reply took 1.69 s before the
  attach, 1.69 s with the adapter in place and, as `ink@p` after the delete, 1.85 s, the same
  text each time; `ink@p` answered "Ahoy! The capital of Japan be Tokyo, matey." in 0.42 s and
  its 200 tokens in 1.38 to 1.39 s.
- **With the MTP head drafting.** On CUDA an Inkling-2 model does not draft unless asked
  (`mtp=1` or `draft=`: the backend prefers plain decoding, `cuda::prefers_plain_decode`; with
  `mtp.safetensors` beside the release and no option, the server made no draft round, before
  and after). With `mtp=1` (the release's `mtp.safetensors`, the drafter on the CPU) on the
  GB10: before this change the attach was refused ("adapters are attached to a loaded model
  for ... models decoded without MTP or a DSpark draft") and `ink@p` gave the base model's
  replies; after it, `ink@p` answered "Ahoy! The capital of Japan be Tokyo, matey." (1.3 s) and
  the "Ahoy!" reply (4.8 to 4.9 s, 74 to 75 draft rounds, 126 drafts accepted), `ink` its own
  two texts (6.1 and 5.7 s for the 200 tokens, 151 to 152 rounds, 49 accepted; 5.9 s, 150
  rounds, 51 accepted before the attach), and after the delete `ink@p` the base texts again:
  the texts of the server without the draft. The draft rounds are counted from the server's
  `OXINFER_DEBUG_DRAFT=1` lines.
  `engine::pool_slots::tests::inkling_adapters_attach_while_the_mtp_head_drafts` checks the
  same on the tiny checkpoint with its tiny drafter, CPU: two adapters, one detached, each
  reply that of a model loaded with `lora=` or with none and decoded without drafts, with
  drafts made before the attach, after it, and with the adapter on.

Time and memory on that machine, the release, per optimizer step:

| Episodes | Step | Of which | Peak resident |
|---|---:|---|---:|
| 7 of 19 to 32 tokens | 23 s | about 3.3 s an episode | 19.7 GB |
| 1 of 2,048 tokens (248 of completion) | 157 s | forward 34 s; backward 123 s: the steps run again 31 s, the experts' gradient 38 s, the attention's 42 s, the rest 11 s | 22.7 GB |
| the same with `--grad-window 256` (gradient over the last 505 positions) | 84 s | forward 34 s; backward 50 s: the steps run again 31 s, experts 8 s, attention 6 s | 22.2 GB |

(`OXINFER_TRAIN_TIMES=1` prints these per episode. The loss before and after a run costs a
forward per episode more: 34 s for 2,048 tokens, 60 tokens a second.) A short episode costs
seconds whatever its length: every expert it routes to is decoded once per layer application.
The attention's gradient computes every score twice more than the forward does (once from the
queries' side, once from the keys', so that no two tasks write the same gradient), and the
transposed products are plain loops over dequantized rows; neither was tuned.

Not checked or not done:

- **No GPU.** Training is CPU only. The CUDA engine ([inkling.md](inkling.md), "The CUDA
  engine") runs the adapted forward but has no backward; one there
  would need transposed GEMMs over bf16 and over the experts' NVFP4 / MXFP8 / GGUF blocks grouped
  by expert, kernels for the gradients of attention (windowed, with the relative bias and the
  sink), of the mixes, gates, convolutions and norms, and the routing kept from the forward. A
  forward on the GB10 with the backward on the CPU would save the 34 s of the first forward and
  no more, since the backward runs every application again on the CPU, and the device's
  arithmetic is not the CPU's.
- Episodes longer than 2,048 tokens; the memory figures for them above are extrapolations.
- Targets other than `wo_ud` on real weights (all seven are checked on the tiny checkpoints),
  Inkling-2-Small, GGUF files other than Q8_0, the held-out gate on real weights (the runs above
  had no held-out episodes and `--force`), and whether an adapter trained this way makes the model
  better at anything: the profile above is synthetic and its loss is a training loss.
- Adapters of other shapes: the trainer reads and continues only folders whose modules are these
  seven projections with one rank (the published adapters for this model were not tried as a
  starting point).
- Attaching to a loaded model on Metal (with or without a draft), with a DSpark draft GGUF
  rather than the release's MTP head, and an adapter on the unembedding together with a draft
  (the drafter keeps a product made from the target's head when it was built).
