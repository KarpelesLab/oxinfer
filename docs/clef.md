# Clef-2

`Cloudflare/clef-2` (Apache-2.0) is a multimodal **decision model**, not a text generator. It
reads a record (a state: text, any JSON value, images or video) and a schema of typed questions,
and returns one logit per allowed option of every question from one forward pass; a softmax per
question gives the probabilities. It is Qwen4-35B-A3B in bf16 (with its vision tower; the
repository's first ten shards, the n-gram table, are byte for byte the Qwen/Qwen4-35B-A3B
release's, the other 23 are fine-tuned) and a joint schema head (`joint_head.safetensors`,
109M bf16 values: 4 decoder layers and 2 evidence-routing layers of width 1024, 16 heads,
feed-forward 4096) that reads the backbone's last hidden states (the hyper-connection mixer's
output, the LM head's input) and the LM head's rows of each option's tokens, and scores the
options of all questions jointly.

Question types:

- `choice`: `criteria` is an object of option ID -> description; the answer is the most likely
  option, its probability (`confidence`) and every option's;
- `score`: `criteria` is an ordered list of level descriptions; the answer is the expected
  level (`score`), the largest level probability (`confidence`), the levels (`legend`) and their
  probabilities;
- `noul`: a proposition; optional `criteria` `{"true": ..., "false": ...}` replace the default
  descriptions; the answer is the probability of true.

`instructions` is optional (the question's ID when missing or empty). oxinfer follows the
release's `joint_schema_model.py`: the record's text and its pieces (system turn, `STATE:`, the
schema's `FIELD` / `OPTION` lines with the options as sorted-key JSON, the empty think block,
`JOINT SCHEMA DECISIONS:`), each piece tokenized on its own, the state rendered as Python's
`json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=False)`, truncated to fit 16,384
tokens; images then videos right after `STATE:`; the head's math; and `systemone`'s answers
(rounded to 4 decimals).

## Use

```sh
# requests in the SystemOne format (an object, an array or one per line; - for stdin):
# one response per line on stdout, each question's logits and probabilities on stderr
oxinfer --model Cloudflare/clef-2 --systemone requests.jsonl
# the same with an image (added to every request; or "images": ["data:image/png;base64,...",
# "https://...", "photo.jpg"] in a request)
oxinfer --model Cloudflare/clef-2 --systemone receipt.json --image receipt.jpg
```

```json
{"model": "Cloudflare/clef-2",
 "state": "Our checkout started returning errors and orders are blocked.",
 "questions": {
   "department": {"type": "choice", "instructions": "Which team should handle the message?",
                  "criteria": {"billing": "Payments or invoices", "technical": "Bugs or outages"}},
   "urgency": {"type": "score", "criteria": ["Can wait", "This week", "Today"]},
   "outage": {"type": "noul", "instructions": "Is a service down?"}}}
```

The server (`oxinfer serve --model clef=Cloudflare/clef-2`) answers `POST /v1/systemone` with the
same bodies: `images` and `videos` are `data:` or `http(s)://` URLs there (local paths where the
server allows them, as for chat). The response is the release's `systemone()` body:

```json
{"model": "Cloudflare/clef-2",
 "answers": {"department": {"type": "choice", "choice": "technical", "confidence": 0.9853, "probabilities": {"billing": 0.0147, "technical": 0.9853}},
             "urgency": {"type": "score", "score": 1.9341, "confidence": 0.9477, "legend": {"0": "Can wait", "1": "This week", "2": "Today"}, "probabilities": {"0": 0.0136, "1": 0.0387, "2": 0.9477}},
             "outage": {"type": "noul", "noul": 0.9834}},
 "usage": {"input_tokens": 300, "output_tokens": 0}}
```

(oxinfer on the CPU of an M3 Ultra; see [Checks](#checks) for the reference's.)

As a library:

```rust
use oxinfer::clef::{Question, Request};
use oxinfer::engine::{Engine, EngineOptions};
let mut engine = Engine::load("Cloudflare/clef-2", &EngineOptions::default())?;
let req = Request::new("Cloudflare/clef-2", "Our checkout started returning errors and orders are blocked.")
    .with_question(Question::choice("department", "Which team should handle the message?",
        [("billing", "Payments or invoices"), ("technical", "Bugs or outages")]))
    .with_question(Question::score("urgency", "", ["Can wait", "This week", "Today"]))
    .with_question(Question::noul("outage", "Is a service down?"));
let response = engine.systemone(&req)?;      // answers, logits, timings
println!("{}", response.to_json());
// or engine.systemone_json(&serde_json::Value) with a request body
```

oxinfer extensions to the request: `max_length` (16,384), `max_state_tokens`, `max_soft_tokens`
(an image's token budget). `media_kwargs` (the release's processor arguments) is refused.

The repository has no `tokenizer.json` (and, unlike Qwen/Qwen4-35B-A3B, no `tokenizer-compat/`):
oxinfer builds Qwen4's tokenizer from `tiktoken.model` (tiktoken's byte-pair encoding over
Qwen4's split, the 276 special slots named by `tokenizer_config.json`). A download takes the
weights, configs, `tiktoken.model` and the head; not the Python code. The repository has no
chat template, and chatting with the fine-tuned backbone was not tried.

## Checks

**The real weights against the reference.** On a Mac Studio (M3 Ultra, 96 GB, macOS 27.2.1),
`Cloudflare/clef-2` fetched by its id (anonymously) into a cache folder, oxinfer on the CPU and
on Metal against the release's `joint_schema_model.py` (`systemone`, `encode_record`) on
transformers 5.27.1 / torch 2.15.0, CPU, bf16, its weights mapped in place
(`tools/clef_ref.py --mmap`: the 114 GB release does not fit in 96 GB otherwise). The README's
two requests and one image request (a 320x256 PNG of a red disc and the text `TOTAL 42.10`; 80
vision tokens), each with the same token count as the reference (260, 300, 403; the image's grid
1x16x20 in both):

| question | reference (bf16) | oxinfer CPU | oxinfer Metal |
|---|---|---|---|
| invoice `status` (paid / overdue / draft) | overdue 0.9974 | overdue 0.9979 | overdue 0.9980 |
| invoice `large` (noul) | 0.9981 | 0.9983 | 0.9987 |
| `department` (billing / technical) | technical 0.9895 | technical 0.9853 | technical 0.9856 |
| `urgency` (score 0-2) | 1.9376 (level 2: 0.9495) | 1.9341 (0.9477) | 1.9334 (0.9453) |
| `outage` (noul) | 0.9819 | 0.9834 | 0.9809 |
| image `shape` (circle / square / triangle) | circle 0.9964 | circle 0.9964 | circle 0.9970 |
| image `color` (red / green / blue) | red 0.9973 | red 0.9969 | red 0.9972 |
| image `text` (noul) | 0.9964 | 0.9968 | 0.9974 |

Per option, the largest logit difference from the reference is 0.05-0.28 on the CPU (0.07-0.21
on the image record) and 0.03-0.37 on Metal; the largest probability difference 0.0043, the KL
per question at most 7e-4. The reference computes in bf16 (its head too, as the release loads
it); its head in float32 on the same hidden states moves its logits by up to 0.05. oxinfer's CPU
and Metal differ from each other by as much as each differs from the reference (up to 0.38),
the size of the rounding sensitivity measured for Qwen4 in [Qwen4](qwen4.md#agreement); the
choices, the score's level and every probability rounded to two decimals are the same in all
three.

**The pieces, exactly.**

- The tokenizer and the record: the release's `Qwen4Tokenizer` and `encode_record`
  (`tools/clef_tokens.py`) against oxinfer's (`tiktoken_against_the_release`, an ignored test):
  771 tokens the same, over 12 sample texts (prose, code, JSON, CJK, emoji, combining marks,
  whitespace runs, special tokens) and the README's two whole records.
- The head: a numpy port of `JointSchemaHead.forward` (`tools/clef_head_ref.py`, float64;
  itself the release's torch class to 2.8e-16) against oxinfer's on a tiny head whose weights
  and inputs both build from the same patterns: within 2e-5 (`head_matches_the_reference`).
- Backbone and head end to end: a tiny random Qwen4 checkpoint in the release's layout with a
  tiny head (written by the ignored test `write_tiny_clef`), its 1041-token record (past the tiny
  model's QSA budget of 8) run by transformers 5.27.1 with the release's `ClefModel` in float32
  on the same ids: logits within 1.3e-7 of oxinfer's. The same record on CUDA (an RTX 5080)
  gives the CPU's logits to 1e-5.
- The record's text, spans and truncation, the answers' JSON (against `systemone_answer` on
  fixed probabilities, Python's `round`), the request's validation errors, the Python-compatible
  JSON rendering (`1e+16`, `1e-05`, escapes): unit tests in `src/clef_tests.rs`.
- `POST /v1/systemone` on the Mac (`oxinfer serve`, Metal): the README's request (the same body
  as the CLI's), the image as a `data:` URL, and a bad type (HTTP 400 with the reference's
  message).

**Speed** (the Mac above, `--systemone` with the two README requests three times in one
process, warm; one pass of the backbone, the head in 13-20 ms):

| | 260 tokens | 300 tokens | 403 tokens with an image (tower 0.25 s) |
|---|---|---|---|
| CPU (`--device cpu`) | 1.28 s | 1.41 s | 3.0 s (cold) |
| Metal | 1.91 s | 2.01-2.03 s | 2.9 s (cold) |

The first request of a process is slower (2.0-3.5 s: the weights' pages are read). CUDA was not
run on the real weights (the downloads to the DGX Spark, on Wi-Fi, ran at 10 MB/s).

## Not checked

- Video: it goes through oxinfer's Qwen video path (frames sampled at the video processor's rate,
  `<t seconds>` per temporal patch, as `Qwen3VLProcessor`), while the release's reference takes
  pre-sampled frame arrays. Not run, on the real weights or otherwise.
- The release's processor arguments (`media_kwargs`).
- Records longer than the QSA budget (2,048 tokens) on the real weights (the tiny checkpoint's
  budget of 8 tokens is crossed in the check against transformers).
