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
  (`experts_fake_quant: "mxfp4"`: the model was trained for it), the rest as bf16, 112
  matrices of it with the scales (`qscale_weight`) Mistral's server rounds them to FP8 with.

Everything runs in float32 on the stored weights. Mistral's vLLM model also rounds those 112
matrices and the activations to FP8 at its load and at run time and keeps FP8 attention and
indexer caches and bf16 residual streams; that is a serving optimization, not part of the
weights, and is not reproduced by default: outputs differ from that server's (see
[Decisions](#decisions-and-what-is-not-done)).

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
| Nano as released, 6 tokens, Mac Studio M3 Ultra (CPU and with Metal) | 6.1e-6 / 4.4e-13 (6/6) | 9.1e-6 / 4.2e-13 (3/3) | 6.7e-6 / 6.3e-13 (3/3) |
| Flash as released, 6 tokens, DGX Spark (CPU and with CUDA) | 5.7e-6 / 7.6e-13 (6/6) | 9.9e-6 / 6.8e-13 (3/3) | 1.3e-5 / 9.9e-13 (3/3) |
| Nano, `--quant q8` | 1.8 / 4.0e-3 (6/6) | 0.95 / 1.2e-3 (3/3) | 1.0 / 7.7e-3 (3/3) |
| Nano, `--quant q4` | 2.8 / 4.4e-2 (4/6) | 5.3 / 2.8e-2 (2/3) | 12.7 / 1.9 (0/3) |
| Nano, AtomicChat's `Q4_K_M` GGUF | 2.3 / 2.0e-2 (6/6) | 1.4 / 9.5e-3 (3/3) | |
| Nano, AtomicChat's `IQ2_S` GGUF | 7.1 / 2.1e-1 (6/6) | 7.2 / 1.3e-1 (2/3) | |
| Nano, mrfakename's `Q3_K_M` GGUF | 3.0 / 3.9e-2 (6/6) | 2.9 / 4.9e-2 (2/3) | |
| the same file on the M3 Ultra (CPU and with Metal) | 2.3 / 2.1e-2 (6/6) | 1.6 / 8.6e-3 (3/3) | |

Hidden states agree within 9.4e-6 on the tiny checkpoints and 2.2e-5 on Nano (values up to
about 10). Passes of 7 tokens and of 1 give the same figures to every digit shown, because
they are the same bits: a pass of 2 to 7 tokens is computed row by row with the kernels of a
one-token step (on Nano: 21,504 of 21,504 hidden values of a 7-token pass equal those of 7
steps, on the CPU and with the CUDA device active, and on an M3 Ultra with and without Metal,
for the release and for the `Q4_K_M` file; `mistral5_check --rows 7`), which is what
makes a drafting round's verification the same as plain decoding (unit test
`mistral5::tests::passes_agree`, at bf16, q8 and q4).

The numpy reference takes about a minute a token on Nano, hence the 6 tokens. The last three
rows are what quantizing costs, against the same reference. `--quant q8` keeps every top token of the 9 positions at a KL of 1e-3 to 4e-3;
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

## On a Mac (Metal)

Measured on a Mac Studio M3 Ultra (32 cores, 96 GiB, macOS 27.2), release build. There is no
Metal code of this family's own, and none is needed for it to run there as it does on a DGX
Spark:

- **What runs where.** One-token steps and passes of up to 7 tokens run on the CPU's kernels
  (NEON; an M3 has no SME) with either device. With Metal active (the default) a prompt's
  passes of 16 tokens or more send the trunk's matrix products to the GPU's GEMMs and keep the
  release's MXFP4 experts on the CPU's grouped GEMM; `--device cpu` keeps everything on the
  CPU. Both say so at the load (`[device: metal (prefill matmuls ...)]` / `[device: cpu]`).
- **Float32 products on the GPU.** Metal's GEMMs round their operands to half precision by
  default, also on the GPUs without matrix units (M1 to M4), where that is not faster for this
  family: a 3596-token prompt was read in 15.6 to 15.8 s with them and in 15.5 s with the
  float32 kernels, a 583-token one in 3.0 to 3.7 s against 3.1 to 3.3 s. So on those GPUs the
  family's passes and its vision tower ask for the float32 kernels (`mistral5::gpu_exact`;
  `OXINFER_MISTRAL5_GPU_EXACT=0` gives the half ones back, `=1` asks for float32 anywhere).
  With them the last token's logits after the 3596-token prompt are within 5.4e-4 of the
  CPU's (values up to 34.2, the ten highest in the same order within 1.4e-4); with the half
  ones they were 0.79 away, the ten highest in another order. After the 26-token prompt all
  262,144 logits have the CPU's bits. The tower costs 0.77 to 0.83 s for a 560 x 392 picture
  (280 soft tokens) where the half kernels took 0.62 s, and the picture's description is then
  the CPU's token for token, which it was not. On a GPU with matrix units (M5) the half
  kernels are several times faster and stay the default; nothing was measured there
  (`gpu_exact` turns them off for every family).
- **Streamed by default on 96 GiB.** The release (63.3 GB) is more than 60% of that memory,
  so the load says `the 63 GB checkpoint does not fit in memory: streaming it (--stream
  --cache-budget-gb 72)`: 8.3 GB resident, the 48 GB of routed experts read on demand through
  a 63 GB cache, which holds all of them once read. Decoding is 19.1 to 20.3 tok/s that way
  and 20.1 to 20.5 with `--no-stream`, the same text. The `Q4_K_M` file (59.1 GB) is under the
  limit and is read into memory (12 to 22 s).
- **The same replies whatever the device and the drafting.** A three-sentence summary of a
  3596-token text and a copy of its first paragraphs (256 tokens each): the same text with
  `--no-lookup`, with prompt lookup and with `--no-lookup --mtp`, with Metal and with
  `--device cpu`, six runs each. Through the server, one request asked again and again
  after another conversation returns the same 96 `token_ids` with 27 of 28 prompt tokens
  reused; the 3596-token request the same 64 after itself (3595 reused), after a request
  sharing its text (3086 reused) and after one made of its first half (1038 reused), with
  Metal; the first of these on the CPU and from the `Q4_K_M` file too.
- **Through the server** (isolated, with Metal): a chat with `reasoning_content`, a tool
  call and its result on `/v1/chat/completions` and `/v1/messages`, streamed and not,
  `tool_choice: required`, the reasoning efforts and a `thinking` block; a drawn picture (a
  red circle, a blue square, "HELLO 42": 325 prompt tokens) described correctly on both
  endpoints, also on the CPU and from the `Q4_K_M` file with the `mmproj` file beside it.
- **The self-check at the load uses the GPU** (since December 18). Its 13-token sentence is
  under the 16 tokens a pass needs to go to the GPU, and its steps are the CPU's, so until
  then it compared the CPU with itself (5 positions, 0 passes on the device, 1.10 s), said
  nothing and kept the device: with `OXINFER_METAL_WRONG=1` the load passed and the reply
  was `-se .dr .dr . . . .`. The check now feeds the sentence repeated to 16 tokens as one
  prompt pass, on the GPU (112 products) and on the CPU, and compares the next-token
  distributions: 0.00000 nats on the sound device, in 0.81 to 0.85 s (0.49 to 0.53 s the
  device's half, which is mostly the kernels' first use, and 0.31 s the CPU's), where the
  check that compared nothing took 1.10 s. A whole `--prompt "Name three colors."
  --max-tokens 24` run takes 5.19 to 5.25 s with the check and 4.64 to 4.66 s with
  `OXINFER_GPU_CHECK=0` (the first prompt's 72 tokens are then read in 1.31 s in place of
  0.99 s). With `OXINFER_METAL_WRONG=1` the load says that the GPU is 9.66 nats from the CPU
  after the prefill at position 15, the device reads `cpu (the GPU failed its self-check)`
  and the reply is the sound one, word for word (5.19 s).
- **`oxinfer doctor --model`** compares the same 16-token pass (0.00000 nats) and a
  611-token prompt with two steps after it: 0.00000 nats and the same token at each of the
  three positions, since the products are the float32 ones. It no longer lists the two
  batched rows, which the CPU computes on either device and which read `ok` whatever the
  GPU did. With the fault injected: 9.66, 11.90, 20.30 and 15.97 nats, four of four
  `DIFFERENT`, "the device does NOT compute this model as the CPU does", exit 1.
- **Quantized weights give other replies on the two devices.** With `--quant q8` the CPU's
  prompt GEMM rounds activations to int8 and the GPU's does not, as for every quantized
  model: after the 3596-token prompt the logits differ by up to 0.99 (KL 1.1e-8, the same
  token, the ten highest in the same order) and the replies part later (a 26-token prompt
  gave the same text, a 43-token one did not). `--prefill-gemm exact` on the CPU leaves 0.52
  (KL 1.3e-9). The `Q4_K_M` file: the same bits after the 26-token prompt, 0.80 after the
  long one (KL 4.9e-9, the same token). Each device's reply is the same with and without
  `--mtp`.
- **Tests on the Mac**: the 14 library tests of the family and of what it leans on
  (`mistral5::`, `ergo::tests::mxfp4_kernel`, `engine::tests::mistral5_chat_with_images`,
  `a_reply_does_not_depend_on_what_its_session_held`, `gguf::tests::model_in_dir_and_heads`),
  `tests/server.rs` `mistral5_concurrent_chats_match_alone`, `tests/metal_products_check.rs`
  (the load's check on the tiny model: one prompt pass on the GPU, 0 from the CPU's logits
  when sound, 17.24 nats and the device out of use when wrong, the CPU's logits bit for bit
  after that) and `tests/metal_mistral5.rs`:
  the tiny model's prompt passes on the GPU in chunks of 80 and 32 tokens against the CPU's,
  bf16, q8 and q4 (5120 of 5120 values the same bits with the float32 kernels, within 1.3e-2
  of values up to 3.75 with the half ones), the tower's soft tokens (2304 of 2304), the
  head's drafts and a reply through the engine.

| Nano, M3 Ultra | prompt, 26 tokens | prompt, 3596 tokens | decode |
|---|---|---|---|
| release as stored, Metal | 47.2 to 47.8 | 228 to 229 | 19.1 to 20.3 |
| release as stored, CPU (`--device cpu`) | 34.3 to 34.4 | 143 | 19.8 to 20.3 |
| release, `--quant q8`, Metal | 55.4 to 57.0 | 231 to 233 | 27.0 to 28.0 |
| release, `--quant q8`, CPU | 50.5 to 50.8 | 198 | 27.0 to 27.9 |
| AtomicChat `Q4_K_M` GGUF, Metal | 30.9 to 31.8 | 235 to 256 | 30.8 to 32.9 |
| AtomicChat `Q4_K_M` GGUF, CPU | 35.2 to 53.7 | 204 to 207 | 32.1 to 35.8 |

Tokens a second, greedy, 128 tokens of reply. Decoding is the CPU's on both devices, at about
twice a DGX Spark's rate (190 GB/s read for the release's 9.4 GB a token); Metal reads a long
prompt 1.6 times as fast as the CPU for the release and 1.2 times for the quantized weights,
whose CPU GEMM is the int8 one. The GGUF file decodes and reads short prompts a little faster
with `--device cpu`.

`--mtp` loses on the Mac except where the reply copies its prompt, so it stays off:

| Nano, M3 Ultra, 256 tokens | plain | `--mtp` |
|---|---|---|
| Python class, release, Metal / CPU | 20.2 / 20.4 | 16.5 / 16.3 |
| Python class, `--quant q8`, Metal / CPU | 28.1 / 28.0 | 23.2 / 22.6 |
| Python class, `Q4_K_M` GGUF with the `mtp-*.gguf` beside it, Metal / CPU | 31.2 / 34.4 | 17.1 / 19.9 (2.2 to 2.4 tokens a pass) |
| summary of the 3596-token text, release, Metal / CPU | 19.5 / 19.8 | 14.9 / 15.2 |
| copy of its first paragraphs, release, Metal / CPU | 19.6 / 19.7 | 21.2 / 21.2 |

Prompt lookup (the default) gains where the reply repeats the prompt: the copy at 27.8 tok/s
with Metal and 29.0 on the CPU (2.2 to 2.4 tokens a pass, 84 to 86% of the drafted tokens
kept), the summary at 19.6 (3 of 10 kept), the same text each time.

Several requests at once, through the server (`/v1/chat/completions`, 160 tokens each):

| requests | release, Metal: tok/s together (each) | release, CPU | `Q4_K_M` GGUF, Metal |
|---|---|---|---|
| 1 | 20.2 | 19.8 | 32.4 |
| 2 | 31.8 (15.9) | 32.7 (16.3) | 45.3 (22.6) |
| 4 | 45.0 (11.3) | 46.1 (11.5) | 53.6 (13.4) |
| 8 | 44.3 (5.5) | 45.8 (5.7) | 52.9 (6.6) |

`mistral5_check --batch 8` on the release: every logit of 2 to 8 sessions' steps the bits of
the sessions' own, 17 tok/s one after another against 28.7 as one pass of 2, 35.5 of 4 and
42.8 of 7; 8 rows are two passes of 4 and give 33.3.

## Flash

Flash is the same code with other sizes (`mistral5::tests::released_patterns` reads both
releases' `params.json`). Its 258 GB do not fit a 121 GB machine: the trunk (43 GB with the tables, the head and
the tower) stays resident and the 216 GB of routed experts are read on demand.

Run on its released weights on a DGX Spark (121 GB of memory, December 18 and 19): the load
streams it by itself (`--stream --cache-budget-gb 91`: 29.5 GB resident, the experts through
61 GB of page cache), in 2 s once the files have been read before and 18 s the first time.

- **Agreement.** The numpy reference on the same six tokens (9 min 43 s and 67 GB for it):
  prompt logits within 5.7e-6, three decode steps within 9.9e-6, three drafts of the MTP
  head within 1.3e-5, hidden states within 2.7e-5, the same token everywhere, on the CPU and
  with CUDA (the table above). `--device cpu` gives the same 96-token reply as CUDA, word
  for word.
- **Speed.** A token reads 34.2 GB of which 4.2 GB are routed experts (360 of them); what
  the cache does not hold comes from storage, so the rate follows what the conversation has
  already touched. A 26-token prompt at 3.7 to 3.8 tok/s and 96 tokens at 1.8 tok/s (0.39 GB
  read from storage per token, 42% of the time waiting for it), CPU and CUDA alike; a
  19-token prompt and 24 tokens asked a second time 6.4 to 7.7 and 3.2 to 3.4 tok/s; a
  3687-token prompt at 18.7 tok/s with CUDA, then 1.0 tok/s for 64 tokens (0.64 GB a token:
  the prompt's experts had replaced the others in the cache). `--mtp`: 2.2 tok/s in place of
  1.8, the same text (2.82 tokens a pass, 34 passes for 96 tokens): here a pass costs its
  reads, and the head saves passes. Through the server, 160 tokens each: one request 1.5
  tok/s, two at once 2.1 together (1.1 each).
- **The server.** Chat, a system prompt, a tool call and its result on
  `/v1/chat/completions` and `/v1/messages` (streamed equal to not streamed, `tool_choice:
  required`), the reasoning efforts low and high, a `thinking` block, and the drawn picture
  (415 prompt tokens, its 368 soft tokens in 12 to 21 s) described correctly on both
  endpoints. A request repeated, alone or after
  another conversation, gives the same tokens (`prompt_reuse=exact`: 35 of 36 prompt tokens
  reused, the same 70 tokens each time).
- **The device check.** `oxinfer doctor --model` compares a 32-token prompt pass (0.00000
  nats, 13 to 15 s for both halves) and a 611-token prompt with two steps (0.00000 nats and
  the same token at the three positions, largest logit differences 0.057, 0.174 and 0.062,
  61 s): "the device agrees with the CPU within rounding on every pass". With
  `OXINFER_CUDA_WRONG=1`: 13.96, 15.31, 11.57 and 12.59 nats, four of four `DIFFERENT`,
  exit 1. At a load the check is left out for a streamed checkpoint, and says so:
  `[device self-check: left out, the checkpoint is streamed from storage
  (OXINFER_GPU_CHECK_STREAMED=1 runs it)]` on stderr and as `device_check` of the model in
  `GET /api/web/activity`. With that switch it runs: 0.00000 nats in 6.9 and 12.7 s (4.9 and 10.1 s
  the device's half, 2.0 and 2.6 s the CPU's), and with the fault injected 13.96 nats,
  caught, the device out of use and the same reply. It stays off by default for its cost:
  a whole `-p "Name three colors." --max-tokens 24` run takes 13.3 and 13.8 s without it
  and 27.4 and 41.2 s with it, since its two passes read experts of their own and push the
  conversation's out of the cache (the reply then decodes at 1.6 to 1.8 tok/s in place of
  3.2 to 3.4). A streamed Flash's prompts of 32 tokens and more therefore use a device
  that the load has not compared; `oxinfer doctor --model` is the comparison.

Not run: Flash's GGUF conversions (mrfakename's `Q3_K_M` is 210 GB), `--quant` and
`--save-quantized` on it (the same code as Nano's), more than two requests at once, and a
machine it fits in.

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
  device takes a prompt's long passes (the GEMMs). The self-check at the load and `oxinfer
  doctor --model` therefore compare a prompt pass long enough for the device (16 tokens on
  Metal, 32 or more on CUDA) and no step: on Metal measured on the released Nano
  ([On a Mac](#on-a-mac-metal)); on CUDA on the tiny model only
  (`tests/cuda_products_check.rs` on an RTX 5080: 0 nats sound, 17.24 with
  `OXINFER_CUDA_WRONG=1`, caught), where until December 18 both reported that there was
  nothing to compare. On the released Nano on a DGX Spark (December 18, the sentence
  repeated to 32 tokens as one prompt pass): 0.00000 nats from the CPU, in 1.37 and 2.22 s
  (0.81 and 1.67 s the device's half, 0.55 s the CPU's); a whole `-p "Name three colors."
  --max-tokens 24` run takes 5.93 and 6.96 s with the check and 4.75 s twice with
  `OXINFER_GPU_CHECK=0`. With `OXINFER_CUDA_WRONG=1` the load says that the GPU is 14.36
  nats from the CPU after the prefill at position 31 (token 158537 against 1327), the
  device reads `cpu (the GPU failed its self-check)` and the reply is the sound one, word
  for word (6.67 s). `oxinfer doctor --model` there: the 32-token pass 0.00000 nats (2.00
  s), a 611-token prompt and two steps after it 0.00000 nats and the same token at each of
  the three positions (largest logit differences 0.025, 0.028 and 0.077; 16.7 s), "the
  device agrees with the CPU within rounding on every pass"; with the fault injected 14.36,
  13.32, 15.84 and 12.99 nats, four of four `DIFFERENT`, exit 1. CPU against CUDA is also compared by `tests/cuda_mistral5.rs` and by the logits
  above, CPU against Metal by `tests/metal_mistral5.rs` and by the logits of
  [On a Mac](#on-a-mac-metal). On a DGX Spark or a Mac a
  device plan would not help (the steps are bound by the memory both share); on a discrete
  card it would, and is not written. Nothing was run on a discrete card: no room of a plan
  is taken there, only the passes' own.
- **The trunk is not kept as FP8.** 112 of Nano's bf16 matrices (2.61 GB) come with a
  power-of-two scale per 32 columns (`qscale_weight`), and this page said until December 19
  that they hold FP8 values. They do not: 5.92% of their values are on the E4M3 grid times
  their scale, where chance is 6.25% (`mistral5_check --fp8-grid`, every value of every such
  matrix). Mistral's vLLM model rounds them to E4M3 when it loads (`quantize_weight_to_mxfp8`),
  which changes the model: against the numpy reference on the stored values the prefill
  logits move by up to 0.78 (KL 1.5e-3, every top token the same), a step's by 0.61 (KL
  1.5e-3). `OXINFER_MISTRAL5_TRUNK=fp8` does that rounding at the load and keeps the
  matrices at one byte a weight (8.17 GB read a token against 9.40), and is slower: 8.6
  against 11.3 tok/s on the DGX Spark's CPU (the FP8 kernel decodes at 73 GB/s where bf16
  is read at 114), 10.2 with CUDA, whose kernels do not take the format here. `fp8-bf16`
  holds the same rounded values as bf16 (the same logits against the reference). The default is
  the stored values (`stored`): they are what the files hold, and nothing is gained by
  leaving them. Unit test `mistral5::tests::fp8_trunk`; `tests/cuda_mistral5.rs` runs the
  switch on a CUDA device.
- **`--mtp` is off by default** ([Speculative decoding](#speculative-decoding); on a Mac it
  loses 17 to 45% on code, [On a Mac](#on-a-mac-metal)).
- **Images come before their message's text**, wherever the request put them, as
  `mistral-common` encodes a message.
- **Decisions** are not supported for this family; the request is refused.
- **Contexts.** The longest prompt run on Nano is 3687 tokens (past the 2048 where the
  indexer starts to select); the 1,048,576-token context is what the caches are sized for,
  not something that was run.
- **GGUF files run on real weights**: AtomicChat's Nano `Q4_K_M` and `IQ2_S` (llama.cpp's
  `nemochonk` layout), with Serveurperso's `mmproj` and `mtp` files (bf16) on the DGX Spark; that repository no
  longer holds them (December 18), and on the Mac the files of the same names from
  `ox-ox/NemoChonk-Nano-95B-A7B-Preview-GGUF` stood beside the model. `IQ2_S` (2.4 GB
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
- **Vulkan, x86-64 and a Mac with matrix units were not run on real weights.** The lib tests
  pass on x86-64. Metal was run on an M3 Ultra ([On a Mac](#on-a-mac-metal)); on an M4 or
  later the grouped GEMM that `PackedMat` feeds takes its SME path, and on an M5 the GPU's
  products are the half-precision ones of its matrix units: neither was run. Flash streamed
  from a Mac's storage (258 GB against its memory) was not run either.
