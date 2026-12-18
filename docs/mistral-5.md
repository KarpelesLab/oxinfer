# Mistral 5 Nano and Flash (NemoChonk)

`mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Nano: 95.2B parameters, 6.7B active) and
`mistralai/NemoChonk-Flash-422B-A24B-Preview` (Mistral 5 Flash: 422.1B, 24.1B active) are one
architecture in two sizes (`mistral5.rs`; `mistral_large5` in Mistral's serving code, `nemochonk`
in llama.cpp). Text and images in, text out, a context of 1,048,576 tokens, a reasoning effort
of `low`, `high` or `max`, tool calls, and a multi-token prediction head in the checkpoint.
Released under the Mistral 5 Ecosystem Open-Weight License (MIT's terms with one more: a
business that sells the model as a service, or an organization with more than a billion dollars
of yearly revenue, needs an agreement with Mistral).

| | Nano | Flash |
|---|---|---|
| width, blocks | 3072, 40 (72 sublayers) | 5632, 52 (92 sublayers) |
| mixers | 32 Gated DeltaProduct, 8 attention | 40 Gated DeltaProduct, 12 attention |
| feed-forwards | 4 dense (12288), 28 mixtures | 4 dense (22528), 36 mixtures |
| a mixture | 512 experts of 4096 in a latent of 768, 10 a token, a shared expert | 512 experts of 7168 in a latent of 1536, 10 a token, a shared expert |
| Gated DeltaProduct | 24 heads, state 64 x 128 a head | 40 heads, state 64 x 128 a head |
| attention | 16 heads of 256, one key / value head | 32 heads of 256, one key / value head |
| release | 63.3 GB (13.5 GB bf16, 49.6 GB of MXFP4 experts) | 258.3 GB |

The stack is spelled by `hybrid_layer_pattern`, a character a sublayer: a mixer (`M`: a Gated
DeltaProduct recurrence; `*`: attention) followed by at most one feed-forward (`-`: dense; `E`: a
mixture of experts). What is new against the families already here:

- **Wide residual.** Three residual streams, all starting as the token's embedding. A sublayer
  reads a sigmoid-weighted sum of them (RMS-normed) and writes its output back to each with its
  own strength, each stream first forgetting up to 10% of itself. The routed experts read the
  streams as they were before the block's mixer wrote (the "shortcut").
- **Gated DeltaProduct** (four blocks in five). A recurrence with a matrix state per head
  instead of a cache that grows: per token the state decays, then takes three delta-rule
  updates (three keys and three values a head, each update a Householder-like step
  `S <- S + beta (v - S k) k^T`), then is read by the query. Query, keys and values first go
  through a causal convolution over the last four tokens. A session keeps 32 MB for Nano's
  32 recurrent blocks and 67 MB for Flash's 40 (the states and the convolutions' last three
  inputs), whatever the length of the conversation.
- **Attention without positions** (one block in five): multi-query attention with no rotary
  or other position encoding (the recurrent blocks carry the order). Past 2048 cached tokens a
  token attends only to the 2048 positions its block's indexer scores highest (DSA, as Mistral
  Large 4's; here every attention block has its own indexer). The caches are what grows
  with the context: 2 KB a token and attention block for keys and values (float32), 0.5 KB
  for the indexer's key, so 20 KB a token for Nano's 8 attention blocks and 31 KB for
  Flash's 12 (20 and 31 GB at the full context of 1,048,576 tokens).
- **Experts in a latent space.** A mixture routes on sigmoid scores (the top 10 of the score,
  or of the logit, plus a load-balancing bias), runs its experts on a 768- or 1536-wide
  projection of the shortcut, RMS-norms their weighted sum and projects it back; a shared
  expert reads the feed-forward's own input. The activation is `(16 tanh(relu(x) / 16))^2`.
- **MXFP4 experts in the release itself.** The routed experts are stored as 4-bit MXFP4
  (`experts_fake_quant: "mxfp4"`: the model was trained for it), the rest as bf16 holding FP8
  values.

Everything runs in float32 on the stored weights. Mistral's vLLM model also rounds activations
to FP8 at run time and keeps FP8 attention and indexer caches and bf16 residual streams; that
is a serving optimization, not part of the weights, and is not reproduced: outputs differ from
the reference in the low bits (see [Decisions](#decisions-and-what-is-not-done)).

## Checkpoints

- **The releases** (Mistral's layout: `params.json`, `tekken.json`,
  `consolidated-0000N-of-0000M.safetensors`; no `config.json`, no chat template): read as
  stored and always mapped, nothing is copied at the load (Nano loads in about a second from a
  warm page cache). The trunk's bf16 matrices stay bf16 (`--quant q8` / `q4` quantizes them at
  load), the vision tower and the multi-token prediction head are in the same files. A repo
  id fetches the two JSON files and the shards `consolidated.safetensors.index.json` names.
  `--save-quantized DIR` writes a copy with the trunk already quantized (the head and the
  tower with it), which loads as the same family.
- **The release's MXFP4 experts are read where they are stored** (two codes a byte in
  `weight`, a scale byte per 32 values in `weight_scale`), with float32
  activations: in decoding and in passes of up to 7 tokens each output is one stored row
  times one input row, computed alone (a NEON kernel that multiplies straight from the
  codes on aarch64), so a token's result does not depend on the pass it is in; in a prompt's
  passes the grouped GEMM decodes a few rows at a time beside its products. So the experts
  stay mapped, a release larger than memory is streamed like a GGUF file, and the products
  are the reference's to float32 rounding (see [Agreement](#agreement)).
  `OXINFER_MISTRAL5_EXPERTS=repack` instead repacks them into ggml's MXFP4 blocks in memory
  at the load (the same values, 50 GB for Nano beside the mapped file, refused when it does
  not fit) and runs them on the kernels a GGUF model's experts take, whose short passes round
  the activations to int8: the figures are under [Speed](#speed).
- **llama.cpp GGUF files**, in the two layouts the conversions on the hub use, told apart by
  `general.architecture`: `nemochonk` (llama.cpp's own: tensors by block, the stream weights
  after their sigmoids, update-major rows) and `mistral5` (the fork the first conversions were
  made with: the release's order and raw logits). Each quantization family is read in its
  own format (K-quants, IQ quants, `Q8_0`, `BF16` / `F16`, `MXFP4`); the tokenizer comes
  from the file's own metadata.
- **The vision tower** of a GGUF model is the `mmproj-*.gguf` beside it (in its folder or the
  one above; `org/repo:QUANT` fetches the repository's with the model, `--mmproj FILE` names
  another, `--mmproj none` turns image input off), as for
  [Mistral Large 4](mistral-large-4.md).
- **The multi-token prediction head** of a GGUF model is either in the file (the block after
  the last one and its `nextn.*` tensors: the `-MTP` conversions) or in the `mtp-*.gguf`
  beside it, which `--mtp` looks for (and fetches, with `org/repo:QUANT`, when the repository
  has one; without `--mtp` the file is not downloaded); `--mtp-from FILE` names one kept
  elsewhere.

A checkpoint larger than 60% of RAM is streamed from storage with a page-cache budget of 70% of
RAM, as [Mistral Large 4](mistral-large-4.md) is (`--stream`, `--cache-budget-gb`, `--no-stream`;
see [Streaming weights from flash](streaming.md#streaming-weights-from-flash-models-larger-than-ram)).

## Chat format

The models ship no chat template: the prompt is what `mistral-common` (tokenizer version 15)
encodes, written here from its rules (`chat::Mistral5Chat`, the tekken vocabulary read by
`mistral5::tekken_json`):

```text
<s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{...}][/AVAILABLE_TOOLS]
[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]...[/INST]
[THINK]...[/THINK]text[TOOL_CALLS]name[ARGS]{...}</s>[TOOL_RESULTS]...[/TOOL_RESULTS]
```

(one line; broken here for reading). The tool list and the settings come before the first user
message. Only the template's own tokens are control tokens: everything a message says is
encoded as literal text, so a user cannot write `[INST]` into a prompt. The reasoning effort is
`high` with `--think` (the engine's `think` option; the model's default), `low` without it,
`max` or any of the three by name with `--reasoning-effort` (the API's `reasoning_effort`, or a
thinking budget: `low` up to 50 tokens, `max` from 100). The model thinks in
`[THINK]...[/THINK]`, which the server returns as `reasoning_content` on
`/v1/chat/completions` and as a `thinking` block on `/v1/messages`; tool calls come back as
OpenAI `tool_calls` and Anthropic `tool_use` blocks, streamed or not. A JSON schema asked of
the reply goes into the settings as the model expects it (`json_schema`) and constrains the
decoding as for the other families.

Images are rows of `[IMG]` closed by `[IMG_BREAK]`, the last by `[IMG_END]`, a token per 28 x 28
pixels (an image is scaled down to at most 1540 pixels a side, then to whole patches, with
OpenCV's area filter as `mistral-common` does, reproduced in `resample.rs`). A message's
images come before its text.

The tokenizer is tekken (version 15: 262,144 ids, the first 1000 for control tokens), a
tiktoken-rule BPE over `tekken.json`: each piece the pattern cuts is one token when the
vocabulary has it, else its bytes are merged pair by pair, always the adjacent pair that forms
the lowest-ranked token. `mistral-common` itself was not run (nothing downloaded is executed):
the ids were compared with a second implementation of that rule and of the version 15
request normalizer and encoder, written in Python from reading `mistral-common`'s source. On
the released `tekken.json` the ids are the same for 326 texts (13,567 tokens: prose, code,
numbers, runs of spaces, random strings mixing nine scripts and emoji, a control token typed
as text) and for 22 conversations (1,323 tokens: system prompts, also several and in mid
conversation, tools, tool calls and their results, messages of one role in a row, each
reasoning effort and thinking off, a JSON schema and a JSON object asked of the reply, a
conversation ending on an assistant prefix). A GGUF file's tokenizer is the one in its
metadata, which holds the same vocabulary.

## Agreement

The reference is `tools/ref_mistral5.py`: the whole model in numpy, float64, from the stored
weights (the wide residual, the Gated DeltaProduct recurrence, attention with the indexer's
selection, the mixtures with MXFP4 experts decoded from their codes, the multi-token
prediction head), written from Mistral's vLLM model without running it and without its FP8
serving options. `examples/mistral5_check.rs` compares, on tiny checkpoints in the release's
layout (`src/mistral5_tiny.rs`: 8 blocks of width 32 in the pattern `M-M*EMEM*E`, every
feature of the released models) and on the released Nano.

| check | prompt: max logit diff / mean KL | greedy decode steps | MTP drafts (3) |
|---|---|---|---|
| tiny, MXFP4 experts, score bias, 24 tokens | 2.4e-5 / 6.5e-12 (24/24 top-1) | 1.7e-5 / 5.3e-12 (8/8) | |
| tiny, bf16 experts | 4.4e-5 / 1.4e-11 (24/24) | 2.4e-5 / 1.9e-11 (8/8) | |
| tiny, MXFP4 experts, logit bias, a decay floor | 3.9e-5 / 1.1e-11 (24/24) | 2.1e-5 / 1.1e-11 (8/8) | |
| the three in passes of 7 and of 1 token | 2.5e-5 to 3.7e-5 (24/24) | 1.9e-5 to 2.7e-5 (8/8) | |
| tiny with the head, 40 tokens (MXFP4, bf16 experts, logit bias) | 2.4e-5 to 3.2e-5 (40/40) | 2.0e-5 to 2.8e-5 (6/6) | 4.2e-5 to 4.8e-5 (3/3) |
| **Nano as released**, 6 tokens, CPU | 6.1e-6 / 7.0e-13 (6/6) | 7.4e-6 / 4.8e-13 (3/3) | 7.6e-6 / 1.8e-12 (3/3) |
| Nano, `--quant q8` | 1.8 / 4.0e-3 (6/6) | 0.95 / 1.2e-3 (3/3) | 1.0 / 7.7e-3 (3/3) |
| Nano, `--quant q4` | 2.8 / 4.4e-2 (4/6) | 5.3 / 2.8e-2 (2/3) | 12.7 / 1.9 (0/3) |
| Nano, AtomicChat's `Q4_K_M` GGUF | 2.3 / 2.0e-2 (6/6) | 1.4 / 9.5e-3 (3/3) | |
| Nano, AtomicChat's `IQ2_S` GGUF | 7.1 / 2.1e-1 (6/6) | 7.2 / 1.3e-1 (2/3) | |
| Nano, mrfakename's `Q3_K_M` GGUF | 3.0 / 3.9e-2 (6/6) | 2.9 / 4.9e-2 (2/3) | |

Hidden states agree within 9.4e-6 on the tiny checkpoints and 2.2e-5 on Nano (values up to
about 10). Passes of 7 tokens and of 1 give the same figures to every digit shown, because
they are the same bits: a pass of 2 to 7 tokens is computed row by row with the kernels of a
one-token step (on Nano: 21,504 of 21,504 hidden values of a 7-token pass equal those of 7
steps, on the CPU and with the CUDA device active; `mistral5_check --rows 7`), which is what
makes a drafting round's verification the same as plain decoding (unit test
`mistral5::tests::passes_agree`, at bf16, q8 and q4).

The numpy reference takes about a minute a token on Nano, hence the 6 tokens. The last three
rows are what quantizing costs, against the same reference: the trunk already holds FP8
values the model was trained with, and a second rounding shows more than on a bf16-trained
model. `--quant q8` keeps every top token of the 9 positions at a KL of 1e-3 to 4e-3;
`--quant q4` changes 3 of 9 and all three of the head's drafts on this prompt (in a real reply
the head's drafts are kept as often, 2.56 tokens a pass against 2.61), about twice the
distance of a `Q4_K_M` conversion. The release as stored is the default and the
recommendation; `--quant q8` is the faster choice that stays close. With
`OXINFER_MISTRAL5_EXPERTS=repack` (the experts on the int8-activation kernels in short
passes, as a GGUF file's are) the same comparison gives 7.2e-6 for the prompt, 0.44 (KL 2.0e-4,
3/3 top-1) for the decode steps and 4.2e-2 for the drafts: the rounding of those kernels, not
a difference of weights.

The vision tower read from the release and the one of a conversion's `mmproj` file
(`Serveurperso/NemoChonk-Nano-95B-A7B-Preview-GGUF`, bf16) give the same soft tokens on drawn
pictures: within 6.1e-5 for 224 x 224 pixels (64 tokens), 2.0e-3 for 644 x 448 (368) and
6.6e-4 for 1700 x 900 (scaled to 1650 tokens), values up to 1.6 (`mistral5_check --vision`).

## Sessions, checkpoints, several requests

- **Going back.** The attention caches keep every position and are cut back; a recurrent
  block's state cannot be, so a session takes checkpoints of it (32 MB each for Nano, 67 MB
  for Flash) where the engine asks for them, as for the other families with such state. A request that shares a prefix with what its session holds goes back to
  the latest checkpoint within it and reads on from there. A verification pass of drafted
  tokens is recorded and gone back into at any of its positions, with nothing recomputed.
  (`mistral5::tests::checkpoint_cut_back_matches_fresh`, `going_back_inside_a_recorded_pass`:
  the same bits as a fresh session, with and without the head.)
- **A reply does not depend on what its session held.** Passes of up to 7 tokens (what is
  left of a prompt after a reused prefix, a drafting round) are the same bits as steps, and
  longer ones are cut the same way whatever was reused, so a request gives the reply it
  gives alone (`engine::tests::a_reply_does_not_depend_on_what_its_session_held` includes
  the family). On Nano, through the server: one conversation asked again after another one,
  after its own first turns, and as a continuation, six orders in all, gives the same reply
  each time with 26 of 27 and 35 of 36 prompt tokens reused, on the CPU, with CUDA and from a
  `--quant q4` copy.
- **Prompt cache snapshots** hold the caches, the recurrent states, the checkpoints and the
  head's state; one written without `--mtp` is refused with it and the prompt is read again
  (`mistral5::tests::mtp_head`). On Nano a 3687-token prompt's snapshot is 117 MB and brings
  3686 tokens back in 13 ms instead of the 30 s of reading them, for the same reply; asked
  with `--mtp`, the snapshot written without it was refused, the prompt read, and the next
  run restored the new one.
- **Several requests at once** share a decode step: up to 7 sessions' tokens go through each
  matrix as one pass, so the weights (9.4 GB a token for Nano) are read once for all of them,
  and each row is computed as it is alone (`Mistral5Model::forward_rows`; 8 rows are two
  passes of 4). Each reply is the one the request gets alone
  (`mistral5::tests::batched_steps_are_the_sessions_own`: 2, 3 and 9 sessions, bf16, q8 and
  q4, with and without the head; on Nano, `mistral5_check --batch 8`: every logit of 2 to 8
  sessions' steps equal to the sessions' own steps; `tests/server.rs`
  `mistral5_concurrent_chats_match_alone`: four requests through the server, with prompt
  lookup, without it and with the head's drafts, on both chat endpoints). The figures are
  under [Speed](#speed).
- **Image input** on the release and on a GGUF model with its `mmproj` file, one or several a
  message (`engine::tests::mistral5_chat_with_images`); on Nano a drawn picture (a red
  circle, a blue square, the text "HELLO 42": 415 prompt tokens) is described correctly on
  `/v1/chat/completions` and `/v1/messages`.
- **Interventions, captures and the logit lens** run as for the other families; a session with an intervention steps alone, not in a batch.

## Speculative decoding

`--mtp` drafts with the checkpoint's own head: after a step, the head (one attention block
and one mixture of its own, fed the last hidden state and the token just chosen) proposes up to
3 tokens, each from the one before, and the next pass verifies them with the last token, so
the reply is the one plain decoding gives (`MtpRounds`; `mistral5::tests::mtp_head`, and on
Nano the same 256 tokens for a code prompt, as stored, at q8 and from a q4 copy). It is
**off by default** because on a DGX Spark it gains at most 10% on the release as stored and
loses 7 to 12% on quantized weights: a pass of 4 rows costs about 1.9 steps (the weights are
read once, the rows computed each alone), and the head's three drafts about half a step more.

| Nano, DGX Spark, 256 tokens of Python | tokens a pass | tok/s plain | tok/s with `--mtp` |
|---|---|---|---|
| release, CUDA | 2.61 | 11.0 | 11.1 to 12.2 |
| release, CPU | 2.61 | 11.3 | 12.1 |
| release, `--quant q8`, CUDA | 2.53 | 16.3 | 14.3 |
| `--save-quantized` q4 copy, CUDA | 2.56 | 18.9 | 17.5 |
| AtomicChat `Q4_K_M` GGUF with Serveurperso's `mtp-*.gguf`, CUDA | 2.44 | 14.8 | 14.2 |

Prompt lookup drafting (the default, [speculative-decoding.md](speculative-decoding.md)) is
verified by the same passes. With a device active it may propose more tokens than a short
pass takes; such a verification runs in runs of at most 7 tokens, each with its tokens'
steps' bits (one long pass would go through the prompt's GEMMs and round otherwise), so the
reply is plain decoding's whatever the drafter had seen. On Nano with CUDA: the same reply
with and without it for a three-sentence summary of a 3687-token text (187 passes for 231
tokens, 43 of 69 drafted tokens kept, 10.8 tok/s against 11.1: no gain there) and for the
`IQ2_S` file, whose reply did differ before the passes were cut so
(`mistral5::tests::going_back_inside_a_recorded_pass`).

## Speed

Measured on a DGX Spark (20 cores, 121 GB unified, CUDA), release build, greedy, prompts of 26
and 3687 tokens followed by 128 tokens of reply; tokens a second.

| Nano | prompt, 26 tokens | prompt, 3687 tokens | decode |
|---|---|---|---|
| release as stored, CUDA | 35.4 | 124.3 | 10.6 to 11.3 |
| release as stored, CPU (`--device cpu`) | 30.5 | 78.0 | 10.8 to 11.0 |
| release, `--quant q8`, CUDA | 40.8 | 122.4 | 15.6 to 15.8 |
| release, `--quant q4`, CUDA | 43.5 | 123.8 | 21.7 to 22.7 |
| release, `--quant q4`, CPU | 44.2 | 106.8 | 20.8 to 23.1 |
| `--save-quantized` q4 copy (55.9 GB), CUDA | | 118.3 | 20.1 |
| AtomicChat `Q4_K_M` GGUF (59.1 GB), CUDA | 46.4 to 48.5 | 152.6 to 153.1 | 18.5 to 19.3 |
| AtomicChat `Q4_K_M` GGUF, CPU | 38.0 to 39.2 | 120.4 to 120.9 | 16.7 to 21.8 |
| AtomicChat `IQ2_S` GGUF (28.8 GB), CUDA | 44.6 to 45.0 | 144.7 | 17.0 to 19.4 |
| AtomicChat `IQ2_S` GGUF, CPU | 45.6 | 130.4 | 18.0 to 19.6 |
| mrfakename `Q3_K_M` GGUF (47.7 GB, the fork's layout), CUDA | 47.1 to 48.0 | 152.8 | 19.7 to 20.8 |
| mrfakename `Q3_K_M` GGUF, CPU | 45.4 | 119.5 | 17.6 to 23.4 |

Decoding is bound by memory bandwidth: the release reads 9.4 GB a token (the bf16 trunk and
shared experts; the 10 routed experts of each of the 28 mixtures are 0.9 GB of it), `--quant q8` 5.8 GB
and `--quant q4` 3.5 GB, and the steps run on the host's kernels on every device (there is no
device decode plan, see below). With CUDA the long passes of a prompt go to the device's
GEMMs. The load maps the files: about 2 s to the first token's pass from a warm page cache,
`--quant` included (the trunk is quantized as it is read), and `--save-quantized` writes its
56 GB in 34 s.

Several requests at once, through the server (`/v1/chat/completions`, 160 tokens each, CUDA):

| requests | release: tok/s together (each) | q4 copy | `Q4_K_M` GGUF |
|---|---|---|---|
| 1 | 10.4 | 20.0 | 18.1 |
| 2 | 15.8 (7.9) | 26.1 (13.0) | 23.5 (11.7) |
| 4 | 21.3 (5.3) | 28.5 (7.1) | 28.0 (7.0) |
| 8 | 21.5 (2.7) | 28.9 (3.6) | 28.3 (3.5) |

Past 4 requests the total does not grow: 8 rows are two passes of 4, and a pass of 4 already
takes the memory bandwidth there is.

The experts read in place against `OXINFER_MISTRAL5_EXPERTS=repack` (the int8-activation
kernels and the int8 GEMM of the GGUF path, 50 GB more memory and a copy at the load):
decode 10.6 to 11.3 against 10.2 to 11.9, a 3687-token prompt 124 against 136 to 154 tok/s
with CUDA and 78 against 92 on the CPU. In place is the default because it is the
reference's arithmetic (see [Agreement](#agreement)), needs no second copy of the experts
and lets a release larger than memory be streamed.

CPU and CUDA: after the 26-token prompt every one of the 262,144 logits has the same bits on
both (passes that short stay on the host); after the 3687-token prompt, whose passes ran on
the device's GEMMs, they differ by at most 6.8e-2 (values up to 34.7, the ten highest in the
same order within 1.5e-2, the same token chosen), which is float32 summation order through
40 blocks of recurrence. The `Q4_K_M` file gives the same bits on both after the short
prompt and differs by up to 2.5 after the long one (KL 3.2e-9, the same token): its prompt
passes round activations to int8 on the CPU and not on the device, as for every GGUF model.
`tests/cuda_mistral5.rs` holds the tiny model to the same bits in
long passes and, when short ones are sent to the device, 1.4e-5 in those.

Streamed on purpose (`--stream --cache-budget-gb 20`: the trunk resident, the 48 GB of
routed experts read on demand through a cache of 10.9 GB), Nano gives the same reply at 4.7
to 5.1 tok/s, reading 0.15 to 0.17 GB a token from storage (half of the time is spent waiting
for it), on the CPU and with CUDA, and 5.6 tok/s with `--mtp`, where a pass of several tokens
shares its reads.

## Flash

Flash is the same code with other sizes (`mistral5::tests::released_patterns` reads both
releases' `params.json`). Its 258 GB do not fit a 121 GB machine: the trunk (43 GB with the tables, the head and
the tower) stays resident and the 216 GB of routed experts are read on demand. It has not
been run on its weights yet.

## Decisions and what is not done

- **Float32 activations and caches.** Mistral's serving code rounds activations to FP8 and
  keeps FP8 caches; here everything between the stored weights is float32, which is the
  model as trained to float rounding, not Mistral's server bit for bit.
- **The reference implementations were not run.** Nothing downloaded is executed, and
  `mistral-common` and Mistral's vLLM model were read, not run: the tokenizer, the chat format
  and the model are checked against second implementations written from that reading
  (Python, numpy float64). A mistake of reading shared by both would not show; the replies of
  the released Nano (text, reasoning, tool calls, a picture described) are what argues
  against one.
- **No device decode plan.** The steps run on the host's kernels on every device, and a
  device takes a prompt's long passes (the GEMMs). So `oxinfer doctor --model` and the
  server's self-check at the load report that there was nothing to compare (the device ran
  none of the model's steps); CPU against CUDA is compared by `tests/cuda_mistral5.rs` and
  by the logits above. On a DGX Spark a device plan would not help (the steps are bound by
  the memory both share); on a discrete card it would, and is not written. Nothing was run
  on a discrete card: no room of a plan is taken there, only the passes' own.
- **The trunk is not kept as FP8.** The release's bf16 trunk holds FP8 values with a
  power-of-two scale per 32 columns (`qscale_weight`), so it could be held at one byte a
  weight with the same values, about halving the bytes read per token. It is read as bf16;
  `--quant q8` gives that bandwidth with int8 rounding (15.7 against 11 tok/s).
- **`--mtp` is off by default** ([Speculative decoding](#speculative-decoding)).
- **Images come before their message's text**, wherever the request put them, as
  `mistral-common` encodes a message.
- **Decisions** are not supported for this family; the request is refused.
- **Contexts.** The longest prompt run on Nano is 3687 tokens (past the 2048 where the
  indexer starts to select); the 1,048,576-token context is what the caches are sized for,
  not something that was run.
- **GGUF files run on real weights**: AtomicChat's Nano `Q4_K_M` and `IQ2_S` (llama.cpp's
  `nemochonk` layout), with Serveurperso's `mmproj` and `mtp` files (bf16). `IQ2_S` (2.4 GB
  read a token) calls a tool and describes a picture correctly, but at a KL of 0.1 to 0.2
  from the release it reasons in circles: the test questions the other files answer in 60
  to 200 tokens were still being thought about at 700. mrfakename's Nano `Q3_K_M` (the
  fork's `mistral5` layout, which its Flash files use too; 3.4 GB read a token) passes the
  same server checks as `Q4_K_M` (chat, tools on both endpoints, the reasoning efforts, a
  picture, a request sent again and after another conversation) and drafts with
  Serveurperso's `mtp` file beside it (2.37 tokens a pass, 14.6 tok/s against 19.8 plain).
  Its converter writes every tensor with four dimensions, which the first real file showed
  and the tiny fixture now reproduces. The
  conversions with the head inside the file (`-MTP`) and the `MXFP4_MOE`, `Q8_0` and `BF16`
  model files were read by their headers only (metadata and tensor names and shapes), and
  the layouts by the tiny fixtures of `mistral5::tests::gguf_dialects`, not downloaded.
- **Metal, Vulkan and x86-64 were not run on real weights.** The lib tests pass on x86-64
  and the aarch64-apple-darwin clippy gate is clean. To run on a Mac:
  1. `cargo test --lib mistral5::` and `cargo test --lib engine::tests::mistral5 engine::tests::a_reply_does_not_depend_on_what_its_session_held`
     (the NEON kernels `mxfp4_dot` and `ergo::mxfp4_row`, and on an M4 or later the SME
     path of the grouped GEMM that `PackedMat` feeds; `ergo::tests::mxfp4_kernel`).
  2. `cargo test --test server -- mistral5_`.
  3. `cargo run --release --example mistral5_check -- MODEL REF.safetensors --rows 7` and
     `--batch 8` on the released Nano (the reference file from `tools/ref_mistral5.py`), on the CPU and with the Metal device active: every value equal.
  4. `oxinfer --model mistralai/NemoChonk-Nano-95B-A7B-Preview --prompt ...` with and without
     `--device cpu`, a short and a long prompt with `--dump-logits`: the short one's logits
     the same bits, the long one's within about 0.1; then `--mtp`, an image, and a tool call
     through the server.
  5. The speeds of this page (prompt, decode, 1 to 8 requests), and whether `--mtp` gains
     there (it is bound by bandwidth here).
  6. Flash streamed from the Mac's storage (258 GB against its memory).
