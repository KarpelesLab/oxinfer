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
  activations. In decoding and in passes of up to 7 tokens, NEON on aarch64 and AVX2 or
  AVX-512F on x86-64 multiply directly from the codes. Each token keeps its own sums, so
  a token's result does not depend on the pass it is in. In a prompt's passes the grouped
  GEMM decodes a few rows at a time beside its products. A DGX Spark's CUDA device reads
  them from the same mapped bytes in both
  ([Steps on a CUDA device](#steps-on-a-cuda-device)). So the experts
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
| Nano as released, DGX Spark, the steps and the routed experts on the CUDA device (December 19) | 5.7e-6 / 3.9e-13 (6/6) | 1.2e-5 / 7.6e-13 (3/3) | 6.3e-6 / 1.1e-12 (3/3) |
| Nano, `--quant q8` | 1.8 / 4.0e-3 (6/6) | 0.95 / 1.2e-3 (3/3) | 1.0 / 7.7e-3 (3/3) |
| Nano, `--quant q4` | 2.8 / 4.4e-2 (4/6) | 5.3 / 2.8e-2 (2/3) | 12.7 / 1.9 (0/3) |
| Nano, AtomicChat's `Q4_K_M` GGUF | 2.3 / 2.0e-2 (6/6) | 1.4 / 9.5e-3 (3/3) | |
| Nano, AtomicChat's `IQ2_S` GGUF | 7.1 / 2.1e-1 (6/6) | 7.2 / 1.3e-1 (2/3) | |
| Nano, mrfakename's `Q3_K_M` GGUF | 3.0 / 3.9e-2 (6/6) | 2.9 / 4.9e-2 (2/3) | |
| the same file on the M3 Ultra (CPU and with Metal) | 2.3 / 2.1e-2 (6/6) | 1.6 / 8.6e-3 (3/3) | |
| Nano, AtomicChat's `MXFP4_MOE` GGUF (Q8_0 trunk, MXFP4 experts), x86-64 CPU | 0.92 / 2.1e-3 (6/6) | 1.2 / 1.8e-3 (3/3) | |
| the same file, steps on an RTX 5080 | 1.0 / 1.2e-3 (6/6) | 0.48 / 4.9e-4 (3/3) | |
| Nano, AtomicChat's `IQ1_S` GGUF, x86-64 CPU | 7.5 / 2.9e-1 (6/6) | 7.0 / 1.4e-1 (2/3) | |
| the same file, steps on an RTX 5080 | 7.7 / 2.9e-1 (6/6) | 7.0 / 1.4e-1 (2/3) | |
| Nano, AtomicChat's `IQ1_S` GGUF, DGX Spark, steps on the CUDA device | 7.6 / 2.9e-1 (6/6) | 7.0 / 1.4e-1 (2/3) | |
| Nano, ox-ox's `BF16-MXFP4-MTP` GGUF (the head in the file), DGX Spark CPU | 0.88 / 1.7e-3 (6/6) | 0.52 / 9.1e-4 (3/3) | |
| the same file, steps on the CUDA device | 0.79 / 1.4e-3 (6/6) | 0.43 / 7.4e-4 (3/3) | 0.90 / 4.2e-3 (3/3) |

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
  matrix as one pass (8 where a CUDA device computes the steps, the rows one submission
  takes), so the weights (9.4 GB a token for Nano) are read once for all of them, and each
  row is computed as it is alone (`Mistral5Model::forward_rows`; more sessions are split
  evenly, 16 as two passes of 8). Each reply is the one the request gets alone
  (`mistral5::tests::batched_steps_are_the_sessions_own`: 2, 3 and 9 sessions, bf16, q8 and
  q4, with and without the head; `tests/cuda_mistral5.rs`: 2, 5, 8, 9 and 16 sessions with
  the steps on a device; on Nano, `mistral5_check --batch 8`: every logit of 2 to 8
  sessions' steps equal to the sessions' own steps, on the CPU and with the steps and the
  experts on the device, as stored, at q8 and at q4; `tests/server.rs`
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
**off by default** because on a DGX Spark it gains at most 5% on the release as stored when
the text is code and loses 13% on prose, and loses 18 to 27% on quantized weights: a pass of
4 rows costs about 1.9 steps (the weights are read once, the rows computed each alone), and
the head's three drafts come on top.

| Nano, DGX Spark, 256 tokens of Python | tokens a pass | tok/s plain | tok/s with `--mtp` |
|---|---|---|---|
| release, CUDA | 2.61 | 11.0 | 11.1 to 12.2 |
| release, CPU | 2.61 | 11.3 | 12.1 |
| release, `--quant q8`, CUDA | 2.53 | 16.3 | 14.3 |
| `--save-quantized` q4 copy, CUDA | 2.56 | 18.9 | 17.5 |
| AtomicChat `Q4_K_M` GGUF with Serveurperso's `mtp-*.gguf`, CUDA | 2.44 | 14.8 | 14.2 |
| release, CUDA, the steps on the device (December 19, 192 tokens of Python) | 2.34 | 17.2 and 18.2 | 18.1 and 18.7 |
| the same, 192 tokens of prose (how the tides work) | 1.96 | 17.4 and 18.2 | 15.3 and 15.6 |
| release, `--quant q4`, CUDA, the steps on the device, Python | 2.31 | 31.3 and 32.2 | 26.0 and 26.4 |
| the same, prose | 2.06 | 31.3 and 32.5 | 22.9 and 23.6 |
| ox-ox `BF16-MXFP4-MTP` GGUF (the head in the file), CUDA, the steps on the device | 2.09 | 13.3 to 15.5 | 12.7 to 13.0 |
| the same file, CPU | 2.06 | 11.1 | 10.3 |

With the steps on the device a round is no cheaper than the steps it replaces (two runs of
each, new processes, `--no-lookup` for the plain ones; an earlier run of this page gave 13.4
tok/s for the head on the release, which these do not reproduce). A round is one pass of
up to 4 rows, about 100 ms where a step takes 55, and the head's drafts: three one-row passes
of its attention block, its mixture and the vocabulary's projection (`--profile`: that
projection takes 11.8 ms a token with the head against 6.7 without). **The drafts cannot be
rows of one pass**: each is made from the token the one before chose, so they are three
passes in a row, and they are on the device's kernels already (the same one-row products as
a step's). At 2.34 tokens a pass the head gains 3 to 5% on the release, at 1.96 it loses
13%, and on q4, where a step is cheaper, it loses at both. So it stays a switch.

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

Those are the figures of December 18, when every step ran on the host's kernels. Since
December 19 a CUDA device computes the steps' matrix products too
([Steps on a CUDA device](#steps-on-a-cuda-device)), which on the same machine gives:

| Nano, DGX Spark, CUDA | prompt, 4038 tokens | decode, 192 tokens | decode before |
|---|---|---|---|
| release as stored | 130.2 | 17.0 to 18.1 | 10.6 to 11.3 |
| release, `--quant q8` | | 22.0 | 15.6 to 15.8 |
| release, `--quant q4` | | 27.8 | 21.7 to 22.7 |
| release, the routed experts on the host (`OXINFER_MISTRAL5_DEVICE_EXPERTS=0`) | 122.9 to 123.6 | 16.8 to 17.1 | |
| release, the steps on the host (`OXINFER_MISTRAL5_DEVICE_STEPS=0`) | | 11.1 | |
| release, CPU (`--device cpu`) | 77.7 | 10.8 to 11.3 | 10.8 to 11.0 |

The replies are the same text as before in each row, and the same on the device, with the
experts on the host and on the CPU. These are whole runs of a new process, which locks each
routed expert's pages at its first use (below): before the lock was added the same runs
gave 138.4 tok/s for the prompt and 18.8, 23.9 and 30.9 tok/s for the three formats, which
is what a server's later requests see. A 97-token prompt took 2.0 to 2.7 s in a new
process then (1.3 to 1.6 s with the experts on the host); since the evening of December 19
the experts are locked on a thread of their own from the load, and a 110-token prompt in a
new process takes 0.92 to 0.93 s (below).

Decoding is bound by memory bandwidth: the release reads 9.4 GB a token (the bf16 trunk and
shared experts; the 10 routed experts of each of the 28 mixtures are 0.9 GB of it), `--quant q8` 5.8 GB
and `--quant q4` 3.5 GB. With CUDA the long passes of a prompt go to the device's
GEMMs. The load maps the files: about 2 s to the first token's pass from a warm page cache,
`--quant` included (the trunk is quantized as it is read), and `--save-quantized` writes its
56 GB in 34 s.

Several requests at once, through the server (`/v1/chat/completions`, 160 tokens each, CUDA),
on December 18 with the steps on the host:

| requests | release: tok/s together (each) | q4 copy | `Q4_K_M` GGUF |
|---|---|---|---|
| 1 | 10.4 | 20.0 | 18.1 |
| 2 | 15.8 (7.9) | 26.1 (13.0) | 23.5 (11.7) |
| 4 | 21.3 (5.3) | 28.5 (7.1) | 28.0 (7.0) |
| 8 | 21.5 (2.7) | 28.9 (3.6) | 28.3 (3.5) |

Past 4 requests the total did not grow: 8 rows were two passes of 4, and a pass of 4 on the
host already takes the memory bandwidth there is. With the steps on the device a pass takes
8 rows; the sessions' steps alone, as one pass (`mistral5_check --batch 8`, tok/s together,
every logit the bits of the session's own step):

| sessions | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| release as stored | 27.9 | 35.8 | 40.2 | 45.4 | 47.7 | 51.8 | 46.1 |
| `--quant q8` | 33.4 | 41.6 | 46.7 | 49.9 | 52.3 | 55.8 | 46.2 |
| `--quant q4` | 36.5 | 48.4 | 51.2 | 51.8 | 56.0 | 61.0 | 50.3 |
| release, steps on the host | 16.5 to 24.5 | | | | | | |

And through the server (`serve --parallel 16` and `32`, the release as stored, streamed
requests of 96 tokens each, wall time from the first request sent to the last reply's end,
so prompts included; `shared`: one system prompt of 554 tokens and 16 or 32 different
questions; `different`: prompts of 81 tokens with nothing in common):

| requests | tok/s together | first token: earliest, median, latest | `/health` `host_fallbacks` |
|---|---|---|---|
| 1 (after the load) | 19 | | 0 |
| 16, shared | 34.3 and 39.3 | 6.4, 11.0, 14.6 s and 4.3, 8.0, 10.7 s | 0 |
| 16, different | 35.5 | 2.3, 9.9, 16.0 s | 0 |
| 32, shared | 37.6 and 41.8 | 8.5, 17.9, 25.5 s and 4.8, 13.1, 19.2 s | 0 |
| 32, different | 36.3 | 2.2, 19.0, 32.2 s | 0 |

Every reply differs from the others (16 and 32 topics), none failed. The first tokens are
late because the prompts are read one request after another between the others' steps (32
prompts of 81 tokens are 2603 tokens, 19 s of the device's time at the long passes' rate),
and past 8 requests the steps are two to four passes a round: 16 and 32 requests get no
more together than 8 do. The shared system prompt is read once: the other 15 or 31 requests
report 539 of their 554 prompt tokens as cached.

**Prompts read together** (the evening of December 19). The short prompts (256 tokens or
fewer left to read) of requests that wait together are now rows of one pass, at most
`prompt_rows` tokens a pass (model option, default 512; `0`: a pass each, as before;
`Mistral5Model::forward_runs`, [server.md](server.md#concurrent-requests)), and one batched
step runs between two such passes. Each request's states are the bits of its own pass:
every product goes where a pass of that request's length sends it, the rows of a GEMM do
not depend on each other, and what belongs to a session (recurrence, attention, indexer)
is computed for it alone (`mistral5_check --runs 8` on Nano: 307,200 of 307,200 hidden
values of 8 prompts of 100 tokens the same bits and no value of the next step different, as
stored, at q8 and at q4; 65.6, 48.7 and 51.5 tok/s one after another, 99.7, 90.5 and 93.5
together). Through the server (`serve --parallel 32`, 96 tokens each, `tools/bench/serve_burst.py`;
`different`: prompts of 81 to 89 tokens; `shared`: a system prompt of about 500 tokens and
a different question each; before is master's binary the same evening, one run each):

| requests | first token before: earliest, median, latest | after | tok/s together before | after |
|---|---|---|---|---|
| 1, different | 7.9 s (the first request after the load) | 8.1 s | 7.9 | 8.5 |
| 4, different | 1.6, 3.8, 4.9 s | 3.9, 3.9, 3.9 s | 26.8 | 29.5 |
| 16, different | 2.0, 10.4, 17.1 s | 10.6, 11.9, 12.0 s | 34.9 | 38.5 |
| 32, different | 1.9, 18.0, 29.5 s | 9.6, 18.9, 19.2 s | 37.7 | 41.5 |
| 1, shared | 3.9 s | 3.8 s | 10.9 | 11.2 |
| 4, shared | 4.1, 4.5, 5.0 s | 4.2, 4.2, 4.2 s | 25.7 | 27.6 |
| 16, shared | 4.0, 8.0, 11.2 s | 6.1, 6.3, 6.3 s | 38.6 | 42.9 |
| 32, shared | 4.6, 12.9, 16.2 s | 9.3, 9.6, 9.7 s | 41.6 | 45.2 |

Every reply is the text its request gets alone on a server of its own, in every row before
and after (1, 4, 16 and 32 of them), and `/health` counts no host fallback. What it buys is
the latest first token (29.5 to 19.2 s for 32 different prompts, 16.2 to 9.7 s with a shared
one) and 7 to 11% more tokens a second together. **The median first token of different
prompts is not better** (10.4 to 11.9 s for 16, 18.0 to 18.9 s for 32) and the earliest is
later: reading the prompts is bound by the device, 100 to 160 tok/s whether they are one
pass or sixteen (a pass of 7 prompts, 493 tokens, takes 3.1 s), so 16 prompts are 12 s of it
either way, and read together they are done together where one after another the first was
done first. The trace of a burst of 16 shows 7 first rows in one step right after the first
pass of 7 prompts, yet the clients saw their first text only after the next pass: a reply's
first token is one step and its second waits for a pass of 3 to 4 s. Giving the replies a
share of the time between two prompt passes would bring the earliest back and make the
latest later; it was not tried. With `prompt_rows=0` the figures are the old ones (16
different: 2.8, 9.9, 16.6 s and 35.5 tok/s), with 256 and 1024 they are within the runs'
spread of the default's.

The experts read in place against `OXINFER_MISTRAL5_EXPERTS=repack` (the int8-activation
kernels and the int8 GEMM of the GGUF path, 50 GB more memory and a copy at the load):
decode 10.6 to 11.3 against 10.2 to 11.9, a 3687-token prompt 124 against 136 to 154 tok/s
with CUDA and 78 against 92 on the CPU. In place is the default because it is the
reference's arithmetic (see [Agreement](#agreement)), needs no second copy of the experts
and lets a release larger than memory be streamed.

CPU and CUDA: with the steps on the host (December 18, or `OXINFER_MISTRAL5_DEVICE_STEPS=0`)
every one of the 262,144 logits after the 26-token prompt has the same bits on both (passes
that short stay on the host); with the steps on the device they are each within 1.2e-5 of
the reference ([Agreement](#agreement)). After the 3687-token prompt, whose passes ran on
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

### Mapped experts on x86-64

On x86-64 the CPU multiplies up to four input rows with each MXFP4 expert row as
it decodes the nibbles and E8M0 scales. The previous kernel expanded a row into a
temporary float buffer and read it back for each token. The new kernel keeps the same
eight float sums, including on AVX-512F where it processes two weight rows together.
This also applies to Ergo. The bf16 trunk processes up to four rows and four tokens
together on AVX-512F, preserving both halves of each AVX2 accumulator pair.

Measured on a Threadripper 9970X with Nano's first 64 routed experts of layer 12
(`layers.12.experts.0` through `63`), generated float32 inputs and one CPU thread.
Median ns per 256 weights per token over 11 pairs in alternating order, before → after.
Every output matched bit for bit.

| Kernel and matrix | 1 token | 2 tokens | 4 tokens |
|---|---:|---:|---:|
| AVX-512F, w1 (4096 × 768) | 60.0 → 20.1 | 41.8 → 11.1 | 31.9 → 8.3 |
| AVX-512F, w2 (768 × 4096) | 70.7 → 30.0 | 46.8 → 10.5 | 36.7 → 10.6 |
| AVX2, w1 | 73.5 → 22.5 | 48.4 → 14.1 | 35.7 → 10.2 |
| AVX2, w2 | 61.5 → 28.2 | 42.0 → 16.6 | 31.9 → 10.7 |

For the whole native Nano release (`001e8a39`), `mistral5_check --long MODEL
tools/bench/corpus.txt 8 --cpu --chunk 4 --steps 8 --dump FILE` produced the same
2,359,296 float32 logits byte for byte before and after both changes. Two runs in
opposite orders on cores 10 and 11 gave 0.9 / 1.3 → 1.4 / 1.5 tok/s in the eight
steps and 1.0 / 1.4 → 1.3 / 1.9 after going back to the prompt. The machine was
busy (load averages above 70) and page residency varied between runs, so these
short runs are mainly a check of the results.

## Comparing long prompt runs

Use `mistral5_check --long` with `--dump-hidden` to save every prompt
position, including the middle of a long prompt. For example, to compare
two builds, run this command with each and give them different output paths.

```sh
cargo run --profile ci --example mistral5_check -- --long "$MODEL" "$TEXT" 4096 \
  --chunk 512 --steps 16 --dump after.logits --dump-hidden after.hidden --locks
```

`after.hidden` contains the prompt's hidden rows in position order as
little-endian f32 values with no header. Each Nano row occupies 12,288
bytes. Use `cmp before.hidden after.hidden` to check every bit. The other
files are the end-of-prompt and step logits (`after.logits`) and the last
prompt token's selected positions (`after.logits.sel`). `--locks` reports
the bytes of expert weights locked for direct device reads at each
progress update, along with the host memory still available for locks after
the system reserve. The OS may count additional bytes for page alignment.

For throughput measurements omit `--dump-hidden`. Saving hidden rows
submits one chunk at a time and includes file writes in the reported rate.

The first-token time runs from the start of prefill through the output
projection and greedy token choice. The model and session already exist
and the text has been tokenized. Progress reporting, any hidden file writes,
and locks taken during the prompt are included. The profile includes the
output head while the prompt rate stops before it.

Use `--steps 0` for a first-token measurement without decode, checkpoint
or rewind. In that mode `--dump` still saves one row of logits and the
final selected positions.

## Steps on a CUDA device

A step still uses the host recurrence and wide residual. Since December 19 a CUDA
device has handled the matrix products that account for most of the time in a
step. The prompt kernels described below also cover the GDP scan and attention.

- **The trunk.** The matrices of a one-token step, and of the short passes computed as steps
  (up to 7 tokens: a drafting round, what is left of a prompt after a reused prefix, several
  sessions' tokens), go to the device's matrix-vector kernels where they hold 2 million
  weights or more (`Backend::matvec_rows`, at most 8 rows a submission): bf16 as stored,
  Q8 and Q4 of `--quant`, and a GGUF file's formats, all as float32 sums. Each row is a row of
  the kernel's launch, computed alone, so a token's result still does not depend on the pass
  it is in or on the rows beside it (`mistral5_check --rows 7`: 21,504 of 21,504 hidden
  values of a 7-token pass the bits of 7 steps, as stored and at q8; `--batch 8`: every
  logit of 2 to 8 sessions the session's own). It is not the host's bits: a GGUF file's
  steps round activations to int8 on the host and not on the device, as its prompt passes
  already did. `OXINFER_MISTRAL5_DEVICE_STEPS=0` keeps the steps on the host.
- **In the host's buffers.** A DGX Spark's device walks the host's page tables, so a step's
  inputs and results are the caller's own buffers there, with no copy to staging memory
  (`OXINFER_CUDA_HOST_ROWS=0` copies as on other devices). The process's allocator matters
  for that: the `oxinfer` binary's (`huge_alloc`) keeps such buffers in large pages, and
  `mistral5_check` without it read a 16,384-token prompt at 50.5 tok/s where it reads 94.1
  with it.
- **Dense prompt outputs.** When the GPU walks the host's page tables,
  native dense GEMMs with complete 64-row tiles write to the caller's
  16-byte-aligned buffers. On GB10, when every weight in such a call
  is BF16, the GPU also reads 16-byte-aligned input rows directly.
  Partial tiles, unaligned outputs, GGUF weights and
  `OXINFER_CUDA_HOST_ROWS=0` keep both copies. On a DGX Spark, Mistral 5 Nano read 4,096 tokens in chunks
  of 1,024 at 365.8 tok/s before and 378.2 after (medians of three runs
  each, alternating order). Decode stayed at 18.6 tok/s. Every hidden row,
  selection and logit matched byte for byte at 511, 512 and 4,096 tokens.
- **The release's routed experts**, MXFP4 read where the file stores them, go to the same
  device in the same way (`Backend::matvec_packed`: the Q4 kernel compiled for the release's
  layout of codes and E8M0 scales, one launch for the 10 experts of a mixture), in steps and
  in a prompt's long passes: a 4038-token prompt at 130.2 tok/s against 122.9 to 123.6 with
  them on the host's grouped GEMM, a step at up to 18.8 against 17.0 to 17.1 tok/s, and 8
  sessions' steps at 46 to 52 tok/s together where the host's experts gave at most 28.8
  (`OXINFER_MISTRAL5_DEVICE_EXPERTS=0`). Only where the device reads the host's memory: on
  a card with its own memory the experts (49.6 GB) do not fit beside the trunk and stay on
  the host, as they do when the checkpoint is streamed from storage.
- **Prompt buffers for routed experts.** A prompt gathers large groups of latent
  rows in parallel, keeps the activation buffers for the next layer and lets the
  second projection overwrite the first projection's input. A 512-token pass on
  Nano can reuse 80 MiB of activations and a 15 MiB latent buffer, avoiding a
  second buffer of that size for the output. On a GB10, a generated checkpoint
  with three routed layers, 512 experts per layer and Nano's expert dimensions
  read 8192 tokens in chunks of 512 at 2606 tok/s before and 2873 after (medians
  of three runs). The expert phase went from 56.9 to 50.2 ms per layer and chunk.
  The recorded selections and 16 steps of logits were byte-identical. Its other
  layers are much smaller than Nano's.
- **MXFP4 on CUDA.** In a prompt one warp reads two adjacent
  output rows of a routed expert, sharing the input. The first version
  specialized full groups of eight tokens. On the same generated
  checkpoint as above, in a separate set of three runs each, this took the
  expert phase from 50.2 to 31.7 ms per layer and chunk, and the prompt from
  2844 to 4082 tok/s. The hidden rows, selections and logits matched bit for
  bit, including on chunks of 19 and 257 tokens.
- **Overlapping expert activations.** When a prompt's routed MXFP4
  activations occupy at least 16 MiB, the engine can split the selected
  experts into two groups. The host applies the squared ReLU to one
  group while CUDA runs a projection for the other. The split preserves
  expert order and the host's exact activation. Streaming and neuron
  edits keep the single group. On a GB10, native Nano read 4,096 tokens
  in chunks of 1,024 at 432.8 tok/s before and 453.2 after (medians of
  three runs each). The saved hidden rows, final positions and logits
  matched at 128, 511, 512 and 4,096 tokens.
- **The squared ReLU.** Before applying the smooth clamp the host
  collects positive values' offsets in groups of 256. Only these values
  need a hyperbolic tangent. On the same GB10 fixture the expert phase fell
  from 31.7 to 27.2 ms per layer and chunk. With this change and the NEON
  indexer selection, 8192 tokens went from 4151 to 4802 tok/s (medians of
  three runs). Hidden rows, selections and logits remained byte-identical.
- **The experts' pages are locked in memory** before the device first reads them, a matrix
  at its first use (`mlock2` with `MLOCK_ONFAULT` and a read of every page; plain `mlock`
  cost 0.5 ms more a matrix). They are pages of the mapped file, which the system takes back
  when it wants memory, and the device read them wrong when that happened: a 16,384-token
  prompt read while another 84 GB of files were being read beside it gave logits 0.36 from
  a quiet run's (KL 8.1e-4, the ten highest in another order at 3 of 17 positions), and a
  65,536-token one read during a download 0.042. With the experts on the host the same two
  runs are the same bytes, and with the pages locked they are too (three runs of three
  under that pressure). The figures of this page are those with the lock unless they say
  otherwise.
- **The lock's cost, and when it is not taken.** Locking an expert at its first use made a
  new process's first prompt slower (110 tokens, three runs each: 1.54 to 1.58 s; 1.56 to
  1.58 s with the experts on the host). The experts are now locked from the load on a
  thread of their own, a few dozen matrices at a time so that a request that needs others
  is not held up, and the same prompt takes 0.92 to 0.93 s (1.55 to 1.63 s with
  `OXINFER_MISTRAL5_PRELOCK=0`, which locks at first use as before). The price is memory
  that stays: a server holds 44.6 GiB locked from its first request on (`VmLck` 46,792,716
  kB), where locking at first use held 24.4 GiB after one request and 39.6 GiB after 106.
  They are unlocked when the model is dropped, an idle unload included. The thread is not
  started unless the experts fit in half the available memory after the system reserve
  and under the remaining `OXINFER_CUDA_LOCK_MAX_GB` cap. It also stays off when the
  device cannot use those experts, including with `OXINFER_MISTRAL5_DEVICE_EXPERTS=0`
  or `OXINFER_MISTRAL5_DEVICE_STEPS=0`. A CPU self-check leaves the decision to the
  first device request.
  Before each group of 64 ranges the thread checks that the remaining experts still fit
  in half the current headroom. If memory gets tight or the reading fails, it leaves
  further locks to requests as they use those experts. A refused background lock
  alone no longer disables device execution. Where a request cannot obtain a lock
  (the cap, `RLIMIT_MEMLOCK`, or memory that other processes took since the load:
  `platform::memory_headroom`), nothing fails: from then on every expert is the host's,
  locked or not, so that a reply is not computed half one way and half the other, a line on
  stderr says so once a request, `/health` counts the request in `host_fallbacks`, and the
  device reads them again once locked memory was given back. Earlier measurements
  on Nano with a cap of 4 GB gave "4080 MB of weights are locked for the device already, as many as
  OXINFER_CUDA_LOCK_MAX_GB allows" and 17.6 tok/s; with `ulimit -l` at 1 GB "the system
  refuses to lock the weights the device reads in place (RLIMIT_MEMLOCK)" and 17.2 tok/s
  (17.2 to 18.2 with the lock). A checkpoint larger than the memory available at its load
  keeps its experts on the host as before.
  (`cuda::tests::packed_mxfp4_rows_match_definition` and
  `inplace_ggml_rows_match_definition` refuse a lock and take it back;
  `tests/cuda_mistral5_gguf_experts.rs` counts the locked bytes while a model lives and
  after it is dropped.) `prelock_checks_the_remaining_experts_between_groups` simulates
  falling memory and missing readings. Memory can still change during a group. No live
  machine was deliberately pushed into an out-of-memory condition.

  On a DGX Spark a generated three-layer fixture with 512 experts per layer locked
  5,133,828,096 bytes with device experts disabled before this check. It now locks
  zero, with identical hidden rows and logits. With a 0.6 GiB cap and device experts
  enabled, a one-token prompt locked 100,270,080 bytes and its first step matched
  the uncapped run bit for bit, including after rewind. Previously the background
  thread exhausted the cap during that step and rewind repeated only 51 of 304
  logit values exactly. The ten highest scores were still in the same order.
- **A cap too small for one expert matrix.** The prompt now selects the
  grouped CPU implementation before gathering device jobs if one projection
  exceeds the entire cap. After a lock refusal later layers also check whether
  the device still takes packed matrices. The request continues to report
  the fallback.

  On GB10 a 256-token native Nano prompt with a 0.001 GiB cap used zero locks
  and produced the same hidden rows and logits as explicitly requesting CPU
  experts. With the latest ARM and CUDA changes it read 110.1 tok/s, compared
  with 103.9 for explicit CPU experts. An earlier build doing each row
  separately after fallback read 51.6 tok/s. With a 4 GiB cap a 1,024-token
  prompt locked 3.8 GiB and read 164.6 tok/s. All eight steps repeated
  exactly after rewind in both capped runs.
- **Accounting for locked file pages.** A Nano process on Linux 6.17 on
  GB10 reported 46,792,716 KiB in both `VmLck` and the mappings' `Locked`
  entries in `smaps`. At the same time `MemAvailable` was 114,883,864 KiB
  out of 127,600,588 KiB of RAM, and the system-wide `Unevictable` counter
  was only 217,020 KiB. For further weight locks the device subtracts any
  bytes it has already locked beyond the system's `Unevictable` count.
  When that count already covers the locks there is no second deduction.
  In the 4,096-token Nano check, the adjusted headroom at the end of
  the prompt was 63.3 GiB with 44.6 GiB of experts locked. Hidden rows,
  logits and selected positions matched the previous build exactly.

  Later model loads, CUDA allocations and KV growth now use the same
  estimate. On a GB10 running Linux 6.17, locking a fresh 2 GiB file
  mapping and reading every page left `MemAvailable` unchanged at
  123,219,004 KiB. Touching the pages before locking instead raised
  `Unevictable` by 2 GiB. On x86-64 Linux 6.18, the kernel accounted
  for a 1 GiB mapping in both orders.

  The CUDA backend also tested a 2 GiB slice of MiniCPM5 Q4_K_M in place
  on GB10. With 1,234,224 KiB counted as unevictable, the previous general
  estimate exceeded the lock-aware budget by 862,928 KiB. After the change
  the estimates agreed both during the lock and after release. They cover
  only locks oxinfer knows about in the current process. Each headroom
  check now reads one snapshot of `/proc/meminfo` for both the available
  memory and the reserve. On GB10 the median cost fell from 8.5 to 4.2 µs
  across ten batches of 5,000 checks per build in ABBA order.
- **A step's time on a DGX Spark**, as stored, once its experts' pages are locked: 53 ms, of which the recurrent blocks 20.0, the
  routed experts 10.7, the dense feed-forwards and shared experts 9.6, the vocabulary 6.4
  and the attention blocks 2.7 (`--profile`).
- **Checked at the load.** The self-check compares a prompt pass and a step of the device
  with the CPU's (`TextLm::products_checked`): on Nano 2 positions in 1.8 to 2.2 s, 0.00000
  nats. With `OXINFER_CUDA_WRONG=1` the load reports 32.30 nats at position 31, the device
  reads `cpu (the GPU failed its self-check)` and the reply is the CPU's, at 11.4 tok/s.
  `oxinfer doctor --model`: 0.00000 nats on all 8 rows (a short prompt and its steps in
  1.8 s, a 600-token one in 10.7 s); with the fault 8 of 8 `DIFFERENT` (27 to 57 nats),
  exit 1. `tests/cuda_mistral5.rs` and `tests/cuda_mistral5_steps_check.rs` hold the tiny
  model to it, and `cuda::tests::packed_mxfp4_rows_match_definition` the experts' kernel to
  the format's definition.

### A card with its own memory

Run on an RTX 5080 (16 GB) in an x86-64 machine (64 cores, 32 threads used) with the two
conversions whose trunk fits the card; the experts stay on the host.

| Nano, RTX 5080 | decode, card | decode, CPU | load check | with `OXINFER_CUDA_WRONG=1` |
|---|---|---|---|---|
| AtomicChat `IQ1_S` (23.9 GB) | 8.6 | 6.1 (6.3 with the steps on the host) | 2 positions in 1.9 to 2.1 s, 0.02231 nats | 30.55 nats, device `cpu`, the CPU's reply byte for byte |
| AtomicChat `MXFP4_MOE` (53.4 GB) | 21.4 to 22.2 | 10.2 to 11.0 | 1.46 s, 0.00185 nats | 31.59 nats, device `cpu`, the CPU's reply byte for byte |

- `oxinfer doctor --model` agrees on both (at most 0.00116 and 0.00101 nats); with the
  fault 8 of 8 `DIFFERENT`, exit 1. `mistral5_check --rows 7` and `--batch 8` give the same
  bits on both (8 sessions 23.3 to 25.3 tok/s together on `MXFP4_MOE`).
- The load's check asks the card for the room of what the steps put there, the trunk
  (`TextLm::device_weight_bytes`), not of the whole model. Before that it was left out on
  this card ("13.7 GiB free on the device where its steps may take 26.1") while the steps
  ran there unchecked, and an injected fault gave a reply of noise.
- **Prompts are slower on this card than on this CPU**: a 3886-token prompt of `MXFP4_MOE`
  at 57.0 tok/s against 82.1 with `--device cpu`. The experts' grouped GEMM on the host
  takes 14.8 ms a token when a device is active against 9.5 without, and the card's GEMMs
  are no faster than 64 cores on the trunk. Not changed: `--device cpu` for long prompts
  there, the card for the replies.
- `IQ1_S` on the CPU and on the card give replies that part after about 260 bytes (int8
  activations on the host, float32 on the device), as every GGUF model's do.

## Long contexts

Run on Nano as stored on a DGX Spark (`mistral5_check --long`: a prompt of Wikipedia text
read in chunks of 1024, 16 steps after it, the session cut back to the prompt's end and the
16 steps again; December 19).

| prompt | where | prompt tok/s (first eighth -> last) | session | 16 steps after, tok/s | after going back |
|---|---|---|---|---|---|
| 4096 | CUDA | 113.3 | 110.2 MiB | 16.5 and 17.6 | the same bits |
| 16,384 | CUDA | 90.8 and 101.9 | 350.2 MiB, 21.89 KiB a token | 16.5 and 17.6 | 4,194,304 of 4,194,304 logits the same bits |
| 16,384 | CPU | 64.3 | 350.2 MiB | 10.2 and 10.7 | the same bits |
| 65,536 | CUDA | 77.3 (88.5 -> 71.3) | 1310.2 MiB, 20.47 KiB a token | 11.3 and 17.1 | the same bits |
| 65,536 | CPU | 55.5 (72.4 -> 50.7) | 1310.2 MiB | 8.1 and 10.4 | the same bits |
| 16,384, before the indexers' loops were reordered (below) | CUDA | 94.1 (141.9 -> 78.7) | | 12.5 and 15.7 | the same bits |
| the same | CPU | 55.6 | | 9.5 and 9.9 | the same bits |
| 65,536, before | CUDA | 66.7 (109.2 -> 51.5) | | 8.1 and 10.7 | the same bits |
| the same | CPU | 49.0 (71.8 -> 40.0) | | 6.3 and 7.6 | the same bits |

The same again on the evening of December 19 with another text (this repository's
documentation, which has more numbers and code in it than the Wikipedia text above), to go
past 65,536:

| prompt | where | prompt tok/s (first eighth -> last) | session | 16 steps after, tok/s | after going back |
|---|---|---|---|---|---|
| 16,384 | CUDA | 85.9 (119.1 -> 78.6) | 350.2 MiB | 15.0 and 16.6 | the same bits |
| 16,384 | CPU | 62.7 | 350.2 MiB | 9.8 and 10.2 | the same bits |
| 49,152 | CUDA | 83.2 (last eighth 73.0) | 1310.2 MiB | 15.5 and 16.8 | the same bits |
| 65,536 | CUDA | 81.0 and 81.7 (103.4 and 107.0 -> 71.4 and 73.8) | 1310.2 MiB | 11.2 and 16.7, 11.3 and 16.8 | the same bits |
| 65,536 | CPU | 54.5 (68.0 -> 49.8) | 1310.2 MiB | 8.3 and 10.9 | the same bits |
| 131,072 | CUDA | 69.7 (96.1 -> 59.0), 31 minutes | 2590.2 MiB, 20.24 KiB a token | 8.4 and 15.8 | 4,194,304 of 4,194,304 logits the same bits |

- **Memory.** Each token uses 20 KiB across the eight attention blocks, in addition
  to about 30 MiB of recurrent state per session. At the time of this table the
  caches doubled their capacity as they grew. The full context needs about 20 GiB
  per session before any spare capacity.
- **The steps do not slow down with the context as the table's first figure suggests.** The
  first of the two step rates is low after 16,384, 65,536 and 131,072 tokens (15.0, 11.3,
  8.4 tok/s) and not after 49,152 (15.5). With the old doubling policy, at a power of
  two the first step after the prompt moved the whole session
  (1.3 GB at 65,536, 2.6 GB at 131,072), and the 16 steps took 0.46 s and 0.9 s longer the
  first time than the second there; that copy was not timed by itself. The second figure is the steps themselves: 16.6 to 16.8 tok/s from 16,384 to
  65,536 tokens and 15.8 at 131,072, where a short context gives 17 to 18.
- **Current cache growth.** Both the KV rows and the auxiliary indexer keys
  now use `kv_grow` for long prompts. They take room for an eighth more rows or
  a quarter more than the previous capacity, whichever is larger, rounded up to
  256 rows and bounded by the configured context. Large moves use the CPU pool.
  Nano's eight 128-wide f32 indexers need 1,024 MiB of live keys at 262,144 tokens.
  With 512-row chunks they allocate 1,110 MiB there, leaving the first decode
  step in the same buffer. The old auxiliary buffers grew from 1,024 to 2,048 MiB
  on that step. This is a capacity calculation, checked by
  `model::room_tests::indexer_cache_leaves_decode_room_and_preserves_rows`.
- **CPU against CUDA.** After 16,384 tokens the logits of the prompt's end and of 16 steps
  differ by at most 0.038 (KL at most 3.8e-7), with the same token chosen and the ten
  highest in the same order at 17 of 17 positions, and the 8 indexers choose the same
  positions but 2 of 16,384. After 65,536 tokens: at most 0.45 (KL 2.2e-3), the same token
  at 17 of 17 positions, the ten highest in the same order at 14 of 17, and 16,362 of 16,384
  chosen positions the same. That is float32 rounding carried through 65,536 steps of
  recurrence, not a fault of either side. With the second text, after the experts' pages
  were locked: at most 0.76 after 16,384 tokens (KL at most 8.9e-4, the same token at 17 of
  17 positions, the ten highest in the same order at 14, 16,374 of 16,384 chosen positions
  the same) and at most 0.39 after 65,536 (KL at most 1.4e-3, 17 of 17, 13 of 17, 16,357 of
  16,384).
- **What the indexers choose.** Of the 2048 positions a token attends to at 65,536, 279 to
  883 (by block) are among the latest 2048: most of what is attended to is far back.
- **What slows down** is the indexers' scoring, which reads every cached position's key for
  every new token (half a kilobyte a position and block). It read them once per indexer
  head and token, and a step's on one core; the loops now take a block of keys that fits a
  core's cache through every head of several tokens, and a step's positions are split over
  the cores (`mistral5::index_select`, the same sums in the same order: the CPU's logits
  after 65,536 tokens and 16 steps are the same bytes before and after,
  `mistral5::tests::index_select_is_the_definition`). At 65,536 tokens the attention blocks
  then take 6.8 ms a token of a prompt on the device (8.9 before) where the routed experts
  take 3.3 and the recurrent blocks 1.6, the last eighth of the prompt is read at 71.3
  tok/s instead of 51.5, and a step takes 59 to 88 ms instead of 93 to 123. What is left
  grows with the context all the same: a million positions are 0.5 GB of keys to read per
  block and token. At 131,072 tokens the attention blocks take 8.9 ms a token of a prompt
  (6.6 at 65,536, 6.4 at 49,152, 4.5 at 16,384), the routed experts 3.6 and the recurrent
  blocks 1.4.
- **Scoring two heads together on the CPU** lets both read the same 128 values of a
  key. Each dot product keeps its eight partial sums in the same order. To break ties at
  the cutoff, the selector counts equal scores in the top 2048 after partitioning. The
  final scan still takes tied positions in their original order.

  On a DGX Spark with 20 CPU threads, the table gives milliseconds for scoring and
  selecting 2048 positions per query for 512 consecutive queries. These are medians
  of five runs with generated inputs in the `ci` profile. Both implementations chose
  the same positions for every query.

  | Heads | 16,384 positions, before → after | 65,536 | 131,072 |
  |---|---:|---:|---:|
  | 4 | 25.6 → 17.6 | 101.6 → 70.1 | 206.8 → 136.6 |
  | 8 | 49.1 → 34.0 | 198.6 → 132.5 | 391.1 → 256.4 |

  A single query had smaller gains. At 131,072 positions the median of 31 runs went
  from 0.83 to 0.84 ms for four heads and from 1.14 to 0.88 ms for eight. The
  measurements cover only the indexer.
- **Sparse scoring on ARM.** The NEON kernel shares query loads across four
  128-wide keys and key loads across two heads. Qwen4 uses the same kernel for its
  strided keys. For short passes Mistral 5 splits a query into tasks of 256 positions
  so several cores can start as soon as selection begins. When at most one position
  in 16 wins, the final scan packs comparisons for 16 scores into two masks, keeping
  ties in position order.

  On the M3 Ultra with 32 CPU threads, these are milliseconds to score and select
  2048 positions per query with `mistral5::tests::index_select_bench`, before
  (79ea2ff8) and after both changes. Each entry is the median of three invocations
  of the `ci` benchmark on generated data. The benchmark times the indexer alone.

  | Heads | Positions | One query, before → after | 512 queries, before → after |
  |---|---:|---:|---:|
  | 4 | 4,096 | 0.111 → 0.023 | 2.90 → 2.37 |
  | 4 | 16,384 | 0.283 → 0.093 | 11.13 → 9.46 |
  | 4 | 65,536 | 0.352 → 0.230 | 37.65 → 32.71 |
  | 4 | 131,072 | 0.491 → 0.444 | 72.13 → 60.34 |
  | 8 | 65,536 | 0.573 → 0.243 | 66.87 → 59.00 |
  | 8 | 131,072 | 0.654 → 0.463 | 131.64 → 111.20 |

- **CUDA indexer scoring** runs by default on a GPU that can read the host's
  pages directly. A group needs at least 4,194,304 products and at least two
  queries on GB10 or 32 on other devices.
  `OXINFER_MISTRAL5_DEVICE_INDEX=0` keeps scoring on the CPU. A value of `1`
  lets the device score shorter groups too, subject to the same product floor.
  On Nano's 65,536-token prompt the first CUDA kernel gave 78.2 tok/s against
  81.0 and 81.7 with
  CPU scoring, with identical logits and chosen positions. At a key width of 128, every
  thread in a warp read the same shared-memory bank. The kernel now spreads those reads
  over all 32 banks and schedules adjacent blocks to reuse the same keys. It keeps the
  CPU's eight partial sums, with separate rounding of each product and addition. The
  host checks scores in the first and last rows of each call. Any difference sends the
  indexer back to the CPU (`cuda::tests::index_scores_are_the_hosts_bits` checks every
  score in several shapes, including a partial block and eight heads).
  At width 128 with four or eight heads, each thread now reads a key
  element from shared memory once for four heads. The sums for each head
  and the order of the heads stay the same. In two runs on GB10, scoring
  32 generated queries against up to 131,072 keys took 890 and 896 µs
  with four heads (previously 1,679 and 1,642 µs), 2,111 and 2,123 µs
  with eight (previously 3,700 and 3,678 µs). Each number is the median
  of nine kernel launches including synchronization, excluding the host's
  selection of positions. All generated scores matched the previous kernel.
- **A session after a long prompt** through the server (`serve --parallel 2`, a document of
  15,575 tokens as the system prompt and one question after another): the first request's
  first token after 163.7 and 165.8 s (two runs, 94 to 95 tok/s), the next two and the first question asked again
  after 0.34 to 0.39 s with 15,575 of 15,584 to 15,587 prompt tokens cached, 48 tokens of
  reply in 2.5 to 2.7 s, and the first question's reply the same the second time.
  `/health` counts no host fallback.
- The later [262,144-token run](#a-262144-token-prompt) used native weights.
  The full 1,048,576-token window remains untested.

### Timing the indexer separately

Run `cargo test --profile ci --lib mistral5::tests::index_select_bench -- --ignored --nocapture`
for the CPU. On a DGX Spark or an Apple Silicon Mac, include the `gpu` feature and set both
`OXINFER_MISTRAL5_DEVICE_INDEX=1` and `OXINFER_MISTRAL5_DEVICE_INDEX_MIN=0`
to time CUDA or Metal as well and compare every chosen position. The second setting
allows the smallest single-query case to run below the usual product threshold.
Each measurement includes the host's selection of
the 2,048 highest scores. The benchmark generates 128-wide keys and queries and measures
one row or a 512-row chunk ending at the indicated context length.

The table shows median times in milliseconds for 512 rows over five runs on a DGX Spark
(GB10, 20 CPU threads). To isolate the CUDA change, the table and tiny checkpoint use the CPU
code from `f267d289`, before the paired-head and tie-counting changes above.

| Heads | Context length | CPU | Original CUDA | Revised CUDA |
|---|---:|---:|---:|---:|
| 4 | 16,384 | 25.8 | 50.6 | 20.3 |
| 4 | 65,536 | 104.0 | 173.6 | 34.2 |
| 4 | 131,072 | 200.4 | 329.4 | 52.9 |
| 8 | 16,384 | 51.2 | 88.1 | 19.8 |
| 8 | 65,536 | 201.9 | 323.6 | 46.9 |
| 8 | 131,072 | 392.9 | 630.3 | 80.5 |

A tiny generated checkpoint with four 128-wide indexer heads and `topk=2048` read a
65,536-token prompt in 512-token chunks in 5.29 to 5.44 seconds with CUDA scoring and
15.02 to 15.28 seconds with CPU scoring (three runs each). All 4,194,304 prompt hidden
values, the logits of 16 steps and 280 recorded sets of positions matched byte for byte.
This checkpoint spends much more of its time in the indexer than Nano.

With both optimizations enabled, the same benchmark on a second Spark selected identical
positions on the CPU and CUDA for all 12 shapes. For 512 queries and four heads, the CPU
won at 16,384 positions (18.2 ms against 21.5). CUDA won at 65,536 (35.5 ms against 71.1)
and 131,072 (55.1 ms against 140.0). With eight heads CUDA won at all three lengths.
The faster choice depends on both the context length and the number of heads.

On December 30, a further change sized the score buffer once per call and let the
thread pool fault its pages before the device writes them. The previous code grew
the buffer as each group reached more positions. On a DGX Spark (GB10, 20 CPU
threads, `ci` profile), median times in milliseconds for scoring and selecting
512 queries across five runs were as follows. All positions selected by CUDA
matched those selected by the CPU, including the single-query cases.

| Heads | Context | CPU | CUDA before | CUDA after |
|---|---:|---:|---:|---:|
| 4 | 16,384 | 17.7 | 20.0 | 8.6 |
| 4 | 65,536 | 70.1 | 34.0 | 22.3 |
| 4 | 131,072 | 134.9 | 53.7 | 41.5 |
| 8 | 16,384 | 34.6 | 23.3 | 11.8 |
| 8 | 65,536 | 130.8 | 48.4 | 36.6 |
| 8 | 131,072 | 257.9 | 82.2 | 69.9 |

Long prompts now alternate two buffers of at most 16 MiB. While CUDA
scores one group, the CPU selects the previous group's positions. The device
finishes its writes before those scores can be selected, including when a
CPU worker panics. A failed device call still retries the whole set on the CPU.

A separate comparison on the GB10 with the same benchmark measured the
following medians in milliseconds for 512 queries. Both builds used NEON to
select positions from the scores. Every selection matched the CPU reference.

| Heads | Context | Sequential | Overlapped |
|---|---:|---:|---:|
| 4 | 16,384 | 11.2 | 4.1 |
| 4 | 65,536 | 24.4 | 14.6 |
| 4 | 131,072 | 41.8 | 29.2 |
| 8 | 16,384 | 14.5 | 11.0 |
| 8 | 65,536 | 38.2 | 29.0 |
| 8 | 131,072 | 70.0 | 57.6 |

A later GB10 run used the updated CPU indexer and CUDA key reuse across
four heads. For 512 queries and 131,072 positions, scoring and selection took
16.9 ms on CUDA with four heads and 32.9 ms with eight. The same build on
CPU took 109.7 and 198.2 ms respectively (medians of five runs). CUDA and
CPU chose the same positions in all 20 shapes tested, including single
queries.

On GB10 the CUDA kernel now reads four floats at once from shared memory
for 128-wide keys with four or eight query heads. It keeps the same dot
product order. A single test binary compared the two kernels in alternating
order, with the same score buffers reused after warmup as in a native
prompt. Each column gives the mean of two process medians, in milliseconds
for 512 queries. Each process timed five iterations per shape. Both kernels
chose the same positions as the CPU for all 20 shapes.

| Heads | Context | Scalar reads | Four floats at once |
|---|---:|---:|---:|
| 4 | 16,384 | 2.31 | 2.06 |
| 4 | 65,536 | 8.07 | 7.09 |
| 4 | 131,072 | 16.50 | 14.26 |
| 8 | 16,384 | 4.38 | 3.47 |
| 8 | 65,536 | 16.08 | 12.66 |
| 8 | 131,072 | 32.66 | 25.45 |

The device benchmark now reuses the prompt buffers. Allocating them on
every call varied widely with the host allocator. At 16,384 positions and
four heads, the two scalar runs with fresh allocations took 2.47 and
9.39 ms. At 65,536 positions and four heads, fresh allocations reversed
the result (8.23 ms scalar, 8.67 ms vector).

### GDP prompt recurrence on CUDA

A CUDA device with direct access to host pages runs the three-update GDP scan
of prompt passes of at least 32 tokens by default. Set
`OXINFER_MISTRAL5_DEVICE_GDP=0` to run the scan on the CPU.
The 128-wide queries and keys
and 64-wide values stay in place. The CPU supplies decay, update strengths
and normalization factors. Eight CUDA lanes keep the CPU dot product's order
of sums, including separate rounding of products. Both checkpoint orders
are covered by `cuda::tests::gdp_scan_matches_every_state_and_output`.

The first and last value channels are checked on every token. The updated
state is committed only when those outputs and all 128 elements of both
channels' final states match the host bit for bit. A mismatch sends this
and later passes to the CPU. Rewind without output rows stays on the CPU.

For passes of at least 128 tokens the GPU prefetches the next token's
keys, query, values and factors during each update. The host computes
its reference channels concurrently with the scan and compares them
after the kernel returns. On a GB10, a 24-head scan over 1,024 generated
rows including those checks took 3.25 ms before and 1.49 ms after
(median of three processes, 26 calls each). Native Nano read 4,096
prompt tokens in chunks of 1,024 at 378.9 and 383.6 tok/s respectively
(medians of three runs per build in alternating order). Every hidden
row, final selection and logit matched at 128, 512 and 4,096 tokens.

On a GB10 a generated checkpoint with 24 recurrent heads of Nano's
dimensions and a much smaller trunk read 8192 tokens in groups of 512 at
5422 tok/s on the host scan and 6778 tok/s with the CUDA scan. A recurrent
block including its projections took 21.2 and 17.1 ms respectively (medians
of three runs). Captured hidden rows, selections and logits matched exactly.

The depthwise convolution now reads query, key and value projections
directly. Only the short history and any rewind record need concatenated
rows. A Nano block at 512 tokens avoids one 33 MiB copy. Projections,
convolution output and recurrence output use reusable scratch buffers.
With the CUDA scan on the same fixture, a separate comparison measured
16.8 ms per recurrent block before and 7.6 ms after, or 6874 and 13596
tok/s respectively (medians of three runs). All saved results matched.

For four-tap convolutions the host now accumulates complete windows
one channel at a time and writes just the final SiLU result. The first
three positions still combine the saved history with the current chunk.
On a generated 24-head checkpoint with a 64-wide trunk and 16,384 prompt
tokens, median time per recurrent block fell from 11.60 to 11.04 ms
(four runs each). On native Nano at 4,096 tokens it fell from 19.04 to
18.23 ms (three runs each). Both used 1,024-token chunks with the CUDA
scan on a GB10. Every saved hidden row and logit matched byte for byte.

### Multi-query prompt attention on CUDA

A CUDA device with direct access to host pages computes attention over the
2048 positions the indexer selected for each token by default. Set
`OXINFER_MISTRAL5_DEVICE_ATTN=0` to keep this work on the CPU.
This applies to f32 KV caches, a single 256-wide KV head, 16 or 32 query
heads and at least eight selected rows on GB10 or 32 elsewhere. The dense
prefix still needs 32 rows. The selection lists and cached rows stay in
host memory. The scores use up to 32 MiB of device scratch. Each group of
16 heads shares its loads from the keys and values. The kernel keeps the CPU's
eight partial sums for the scores and position order for both the softmax sum
and the weighted values. Each warp shares the key tile across two query
heads. Nearby queries score the same part of their sorted lists together to
reuse cached keys. The CPU computes reference results for the first and
last heads while the GPU runs. A discrepancy after synchronization moves
this and subsequent calls back to the CPU.

Run `cargo test --profile ci --lib sparse_mqa_bench -- --ignored --nocapture`
on a DGX Spark to time these kernels. The test uses generated f32 data, compares
every output bit and includes the host checks in the CUDA times. For 512 queries
over 65,536 positions on a GB10 with 20 CPU threads, pairing the heads and
overlapping the checks reduced the CUDA time from 11.37 to 6.04 ms with 16
heads and from 21.11 to 12.37 ms with 32 heads (medians of six runs each).

On aarch64 the GPU also handles dense chunks after the first one, through
position 2048. The dense kernel uses one fused multiply-add chain per score
and per output value, as in the NEON prefill kernel. Each row sees only the
prefix up to that token. The first chunk retains its separate GEMM path.
For 512 queries ending at 2048 positions, the same changes reduced CUDA
time from 6.54 to 4.44 ms with 16 heads and from 12.15 to 9.09 ms with
32 heads.

With a generated checkpoint (width 64, two attention layers, Nano's head counts
and widths), a 16,384-token prompt in chunks of 512 took 21.2 and 21.8 seconds
with CPU sparse attention, 1.2 seconds in both runs with CUDA. Both configurations
used CUDA indexer scoring and CPU attention on dense chunks after the first.
All recorded positions and the logits of 16 steps after
the prompt matched byte for byte. This fixture has much smaller projections and
experts than Nano and measures the effect of attention in isolation.

### Native Nano on DGX Spark

On December 30 a GB10 with 121 GiB of unified memory and 20 CPU threads
read `mistralai/NemoChonk-Nano-95B-A7B-Preview` as stored. The comparison
used a warm file and kernel cache, a fresh process per run, and the same
`mistral5_check --long` harness on both builds. The baseline engine was
`02f9012d`. The new build includes the prompt expert, router, convolution,
scratch buffer and indexer changes above, with CUDA scoring, attention and
GDP enabled by default on this device.

Both builds used the `ci` profile with `--no-default-features --features gpu`.
The text was 64 copies of `tools/bench/corpus.txt`. Each prompt includes the
initial token. Prompt time includes writing every hidden row to a local file.

These measurements explicitly use `--chunk 512`. The engine and
`mistral5_check --long` default to 1,024 tokens per chunk for a single
Mistral 5 prompt on CUDA. The server's `prompt_rows=512` sets a separate
limit on a pass shared by concurrent requests with 256 tokens or fewer
left to read per request.

| Prompt tokens | Baseline time | New time | Baseline tok/s | New tok/s | Session MiB |
|---|---:|---:|---:|---:|---:|
| 4,096 | 31.2 s | 13.3 s | 131.4 | 308.9 | 122.2 |
| 16,384 | 165.0 s | 51.8 s | 99.3 | 316.2 | 394.2 |

At each length both builds produced identical bytes for every hidden row,
all eight indexers' positions for the final prompt token and all 17 rows of
262,144 logits. After rewind all 16 steps repeated exactly. Decode rates
before rewind were 17.8 and 18.0 tok/s at 4,096, 16.9 and 17.4 at 16,384.
The new 16,384-token process reached 53.7 GiB RSS and 44.6 GiB of locked
pages. Samples every half second showed no process swap.

Changing only `OXINFER_MISTRAL5_DEVICE_INDEX=0` in the new build took
53.7 seconds at 16,384 tokens (304.8 tok/s). The attention blocks, including
projections, indexer and attention, averaged 25.3 ms with CPU scoring and
18.7 ms with CUDA scoring. All captured bytes matched.

At 4,096 tokens the new build read 295.4 tok/s with only the GDP scan
returned to the CPU and 218.4 with only prompt attention returned to the
CPU. Keeping all three on the CPU, including indexer scoring, gave
208.9 tok/s. All three runs repeated the default run's hidden rows, selected
positions and logits exactly.

For timing without the hidden file, two more 4,096-token comparisons ran
in opposite orders. The baseline read 131.3 and 129.6 tok/s. The new build
read 312.8 and 311.2 tok/s. Selections and logits still matched.

To repeat the longer comparison, supply the model directory in `MODEL`
and give each build different output paths.

```sh
for i in $(seq 64); do
  cat tools/bench/corpus.txt
  printf '\n'
done > nano-prompt.txt
cargo run --profile ci --no-default-features --features gpu --example mistral5_check -- \
  --long "$MODEL" nano-prompt.txt 16384 --chunk 512 --steps 16 \
  --dump nano.logits --dump-hidden nano.hidden
```

#### A 262,144-token prompt

See [combined prompt and decode measurements](#combined-prompt-and-decode-measurements)
for the later run with 1,024-token chunks.

With the same text and `--chunk 512`, Nano read 262,144 tokens
in 965.7 seconds (271.4 tok/s), including writing 3 GiB of hidden rows.
The final 32,768 tokens averaged about 237 tok/s from the chunk timings.
The first 16,384 rows matched the shorter comparison byte for byte. Each
of the eight indexers selected 2,048 positions for the final prompt token.
All eight included position zero. This measures throughput and repeatability,
without testing the quality of long-context retrieval.

| Prompt tokens so far | Last 512 tokens, tok/s | Session MiB |
|---|---:|---:|
| 65,536 | 299.9 | 1,446 |
| 131,072 | 276.4 | 2,814 |
| 196,608 | 252.3 | 4,606 |
| 262,144 | 235.2 | 5,494 |

The first 16 decode steps ran at 10.8 tok/s and the replay at 15.3 tok/s.
All 4,194,304 logits matched bit for bit. Peak RSS was 58.3 GiB and locked
pages peaked at 44.6 GiB. Samples every half second found no process swap.
This run predates the new growth policy for indexer keys and the CUDA
kernel that reuses a key across four heads.

After both changes, the 16,384-token comparison again took 51.8 seconds
(316.2 tok/s). All hidden rows, selections and logits still matched. The
session took 405.2 MiB before decode, up from 394.2 MiB. The first 16 steps
ran at 17.8 tok/s and the replay at 18.1 tok/s.

At 65,536 tokens with the same build and `--chunk 512`, Nano read the
prompt in 209.0 seconds (313.5 tok/s). With
`OXINFER_MISTRAL5_DEVICE_INDEX=0` it took 234.6 seconds (279.3 tok/s).
The attention blocks, including projections and index selection, averaged
20.9 and 45.2 ms per call respectively. The session occupied
1,480.2 MiB before decode. The two runs produced identical hidden rows,
final selections and all 17 rows of logits. Every hidden row also matched
the first 65,536 positions of the 262,144-token run. After CUDA prompt
scoring the next 16 steps ran at 17.3 tok/s and replayed exactly at 17.5
tok/s. Both runs used the CPU for indexer scoring on single-token steps.

#### Time to the first token

The following timings start after model load and tokenization. They include
prompt processing, the output projection and greedy selection. Each case ran
in a fresh process with warm files and kernel cache, using `--long` with
`--chunk 512 --steps 0` and no hidden file. The second run reversed the
order of inputs and lengths.

| Input | 128 tokens, s | 512 tokens, s | 4,096 tokens, s |
|---|---:|---:|---:|
| Documentation | 1.208, 1.193 | 2.222, 2.237 | 13.140, 13.200 |
| Rust code | 1.222, 1.233 | 2.195, 2.224 | 13.212, 13.175 |
| Benchmark text | 1.233, 1.256 | 2.264, 2.237 | 13.155, 13.125 |

Each input begins at the start of the corresponding file in commit
`02f9012d` (this document and `tools/bench/corpus.txt`) or at line
1,800 of `src/mistral5.rs` for the Rust code.
Token counts include the initial token. Across both runs, every first-token
logit and final indexer selection matched byte for byte at each length.

With 4,096 input tokens, the engine's default CUDA chunk of 1,024 tokens
gave the shortest time to the first token on all three inputs. These are
single runs for each input and chunk size.

| Input | 256-token chunks, s | 1,024-token chunks, s |
|---|---:|---:|
| Documentation | 14.726 | 11.895 |
| Rust code | 14.866 | 11.923 |
| Benchmark text | 14.846 | 11.979 |

Changing chunk size changed some logits and indexer positions. Compared
with the 512-token runs, the maximum absolute logit difference was 0.3886.
The largest KL divergence from the new distribution to the 512-token one
was 1.334e-6 nats. All six greedy choices matched. The ten highest logits
kept their order on the documentation and Rust inputs. They changed order
on the benchmark text at both chunk sizes. Across the six comparisons the
indexers shared 98,263 of 98,304 chosen positions.

#### Throughput at the default CUDA chunk size

For a direct comparison with 1,024-token chunks, both builds read the first
4,096 tokens of the benchmark text and generated 16 more tokens. The CUDA
test build used `1568658f` with the subsequent Mistral 5 CUDA, indexer cache
and measurement changes. It predates the last round of CPU kernel changes.

With every hidden row saved, `02f9012d` read 129.8 tok/s and the CUDA test
build read 340.6 tok/s. Hidden rows, final selections and all 17 rows of
logits matched byte for byte. Repeating in reverse order without the hidden
file gave 345.1 tok/s on the CUDA test build and 124.1 tok/s on the baseline.
Selections and logits matched again.

A final comparison included the CPU changes in `995841bf`. With 1,024-token
chunks and the hidden file, `02f9012d` read 130.3 tok/s, `995841bf` read
342.0 tok/s and the earlier CUDA test build read 344.3 tok/s. The first
16 decode steps ran at 17.6, 18.3 and 18.3 tok/s respectively. All three
runs matched byte for byte on the 4,096 hidden rows, the final indexer
selections and every logit. Replaying the 16 steps gave the same bits in
each run.

Both builds showed the same differences between 512- and 1,024-token chunks.
The greedy token matched on all 17 rows and the top ten stayed in the same
order on 11 rows. The maximum absolute logit difference was 0.392 and the
largest KL divergence was 3.522e-4 nats across these rows. For a bitwise
comparison, keep the chunk size fixed.

#### Partial groups of MXFP4 experts on CUDA

An expert can receive any number of prompt tokens. The last group often
contains fewer than eight. With the CUDA change in `556f5261`, a warp reads one 128-element
section of two output rows per iteration, with separate loops for groups
of one to four and five to eight tokens. The GPU keeps fewer weights and
activations in registers. Matrices with an odd output count or a width
that leaves a partial section still use the previous loop.

On a DGX Spark with Nano's original weights and the `ci` profile,
`mistral5_check --long` read the benchmark text above with warm files and
compiled kernels. Each run saved the hidden rows and generated 16 more
tokens. The second pair ran in reverse order. All rates are tokens/s.

| Prompt | Chunk | Prompt at `637864b0` | Prompt with packed sweeps | Decode before | Decode after |
|---:|---:|---:|---:|---:|---:|
| 128 | 128 | 109.9, 113.0 | 117.7, 120.0 | 18.8, 18.9 | 19.2, 19.2 |
| 512 | 512 | 235.2, 236.6 | 254.1, 255.2 | 18.5, 18.8 | 19.4, 19.2 |
| 4,096 | 1,024 | 344.0, 344.6, 345.1 | 364.1, 367.9, 367.0 | 18.4, 18.4, 18.3 | 18.6, 18.7, 18.7 |

At 4,096 tokens the median time in matrix-vector submissions fell from
4.46 to 3.76 seconds. A single 19-token prompt with eight decode steps
showed little change in prompt rate (35.6 to 35.5 tokens/s). Every hidden
row, final indexer selection and logit matched byte for byte across builds
at each length. The generated logits also matched on replay after rewind.

With the wider dense tiles and overlapping activations enabled, a further
comparison targeted three 256-thread blocks per SM for the packed expert
sweep on the GB10. NVRTC 13 used the same register count. The median
4,096-token prompt rate rose from 455.2 to 485.0 tok/s across three
runs per build. All saved results matched at 19, 128, 512 and 4,096
tokens.

For tables of at least 64 products with the same shape, eight warps now
share each 128-element input tile. A warp produces four output rows.
This path needs a GB10, 256 threads per block, an input width divisible
by 128 and an output width divisible by 32. Smaller submissions and
partial tiles retain the pairwise sweep.

At 4,096 tokens in 1,024-token chunks the median over three alternating
pairs rose from 483.4 to 509.4 tokens/s. Matrix-vector submissions took
3.29 seconds before and 2.94 seconds after. The hidden rows, selections
and logits matched at 19, 128, 512 and 4,096 tokens, including replay.
One pair each at 4,096 tokens with the native trunk quantized on load
showed 494.1 to 504.2 tokens/s for Q8 and 502.1 to 520.3 for Q4, again
with the same bytes within each format.

#### Wider dense products on the GB10

Native BF16, Q8 and symmetric Q4 prompt products reuse each weight across
128 tokens. Blocks cover 64 or 128 outputs, with the smaller tile used to
keep enough blocks in flight on narrower matrices. Threads unpack aligned
groups of eight weights and accumulate in the original order. Each format
compiles on first use. Other GPUs, affine Q4, incompatible shapes and
failed module loads retain the original 64-row kernels.

On the same Nano benchmark, the following rates are medians in tokens/s
for three 4,096-token prompts per build in alternating order. The chunk
size was 1,024. Each process used warm files and compiled kernels.

| Trunk | Original 64-row tiles | Wider tiles |
|---|---:|---:|
| BF16 as stored | 386.3 | 438.2 |
| `--quant q8` | 391.4 | 440.6 |
| `--quant q4` | 384.9 | 453.7 |

Within each format the builds produced identical hidden rows, final
selections and logits after 511 and 4,096 prompt tokens. The 16 steps
after the longer prompt also matched on replay.

If a pass has an odd number of 64-row tiles, only the last now uses the
original kernel. With the updated expert sweep, a 4,032-token prompt
read in 960-token chunks went from 416.8 to 456.3 tok/s (medians of
three runs on Nano as stored). The saved results matched at 65, 129,
192, 960 and 4,032 tokens, including padded and complete final tiles.

#### Combined prompt and decode measurements

On a DGX Spark (GB10, 20 CPU threads), Nano read prompts 47–51% faster
after the CUDA changes and the four-tap convolution optimization. At
65,536 tokens the first output arrived 63.8 seconds sooner.

The baseline was `637864b0`. Both builds ran `mistral5_check --long`
with Nano's original weights, the `ci` profile, warm files and previously
compiled kernels. The input repeated `tools/bench/corpus.txt` with an
extra newline between copies as in the command above. Timing started
after model loading and tokenization. The test saved every hidden row,
generated 16 greedy steps, rewound and replayed the steps. Time to first
token includes writing the hidden rows and computing the output head.

Prompt and decode rates are tokens/s. Each 4,096-token row shows medians
over three pairs in alternating order. The longer prompts show the first
pair at each length.

| Prompt tokens | Chunk | Prompt before → after | First token, seconds | Decode before → after | Session MiB |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 512 | 311.7 → 459.0 | 13.24 → 9.02 | 18.1 → 18.3 | 125.2 |
| 16,384 | 512 | 316.6 → 470.9 | 51.84 → 34.89 | 17.7 → 18.1 | 405.2 |
| 4,096 | 1,024 | 344.0 → 516.2 | 12.01 → 8.03 | 18.3 → 18.6 | 125.2 |
| 16,384 | 1,024 | 353.3 → 531.1 | 46.48 → 30.95 | 17.8 → 17.4 | 355.2 |
| 65,536 | 1,024 | 348.4 → 527.2 | 188.23 → 124.42 | 17.2 → 17.6 | 1,620.2 |

At 4,096 tokens with `--chunk 1024` the median time per routed expert
block fell from 50.14 to 31.47 ms. Recurrent blocks fell from 27.98 to
18.26 ms and attention blocks from 29.41 to 23.55 ms. The measurements
include their projections.

A third build (`da2cdaa3`) included the shared routing and indexer
changes. All three builds matched byte for byte on hidden rows, final
indexer selections and logits within each table row. Session memory
stayed the same across builds. The 16-step replay always restored all
4,194,304 logits exactly.

At 65,536 tokens, `da2cdaa3` read the prompt at 526.4 and 536.4 tok/s
and decoded at 14.0 and 17.3 tok/s. The two runs with just the CUDA
and convolution changes read the prompt at 527.2 and 524.8 tok/s
and decoded at 17.6 and 17.5 tok/s. The second comparison ran in
reverse order. These short samples show no consistent decode gain.

A separate run with the CUDA and convolution changes used 262,144
prompt tokens and `--chunk 1024`. Nano read the prompt in 562.3 seconds
(466.2 tok/s), including writing 3 GiB of hidden rows. The last 32,768
tokens averaged 406.0 tok/s. The session used 6,120.2 MiB before decode,
and 47.9 GB of expert weights stayed locked throughout prefill. The
first 16 steps ran at 12.7 tok/s and replayed at 15.0 tok/s with every
logit unchanged. Every saved hidden value and logit was finite. The
first 65,536 hidden rows matched the shorter baseline byte for byte.
Only this build ran at the full 262,144 tokens with this chunk size.

#### Quantizing the trunk

With Nano's MXFP4 experts still in place, the same 4,096-token benchmark
ran with the trunk quantized at load. Each run used `--chunk 512` and saved
every hidden row. The control set `OXINFER_MISTRAL5_DEVICE_ATTN`,
`OXINFER_MISTRAL5_DEVICE_INDEX` and `OXINFER_MISTRAL5_DEVICE_GDP` to zero.
CUDA remained available for the other operations.

| Trunk | Prompt, tok/s | Control prompt, tok/s | First 16 steps, tok/s | Replay, tok/s |
|---|---:|---:|---:|---:|
| `--quant q8` | 316.8 | 210.8 | 24.4 | 24.9 |
| `--quant q4` | 312.6 | 209.4 | 31.9 | 32.9 |

For each quantization the default and control produced identical bytes for
all hidden rows, final selections and 17 rows of logits. All four runs
repeated the 16 steps exactly after rewind. The decode columns show rates
from the runs with the default settings. These comparisons hold quantization
fixed and do not measure quality relative to the original weights.

## On a Mac (Metal)

Measured on a Mac Studio M3 Ultra (32 cores, 96 GiB, macOS 27.2), release build. Until
December 19 the family had no Metal code of its own: a prompt's long passes sent the trunk's
products to the GPU's GEMMs and everything else was the CPU's. Since then
(`metal_mistral5.rs`, `metal_mistral5.metal`, `mistral5_gpu.rs`) a step runs on the device as
a few command buffers, the device reads the release's routed experts where the mapped file
has them, in steps and in a prompt's passes, and a release is kept in memory whole for that:

| Nano, M3 Ultra, Metal | prompt, 87 tokens | prompt, 4771 tokens | decode, 192 tokens | before: prompts, decode |
|---|---|---|---|---|
| release as stored | 124 | 412 | 49.8 | 65.5, 227; 20.4 |
| release, `--quant q8` | 150 | 416 | 64.0 | 71.0, 231; 28.3 |
| release, `--quant q4` | 160 | 422 | 74.4 | 73.5, 233; 39.7 |
| release, streamed (`--stream --cache-budget-gb 72`: the default before) | 72.8 | 232 | 30.4 to 30.7 | the same; 20.4 |
| release, `--quant q8`, streamed | 75.2 | 233 | 32.0 | |
| release, `--quant q4`, streamed (the steps on the CPU) | 75.6 | 233 | 39.4 | |
| release, CPU (`--device cpu`, streamed) | 67.3 | 140 | 20.5 | 34.3 (26 tokens), 143; 19.8 to 20.3 |
| release, `--quant q8`, CPU | 84.9 | 193 | 28.2 | |
| release, `--quant q4`, CPU | 85.6 | 191 | 39.5 | |
| AtomicChat `Q4_K_M` GGUF (59.1 GB) | 54 to 56 | 259 to 278 | 33.3 to 34.0 | 30 to 66, 222 to 272; 30.0 to 34.9 |
| AtomicChat `Q4_K_M` GGUF, CPU | 95 | 200 | 27.3 to 36.5 | |

Tokens a second, greedy, whole runs of a new process from a warm page cache (`--no-lookup`);
"before" is the binary of December 19 morning (82fd2555) in the same session. The 64 tokens
after the 4771-token prompt decode at 42.2 tok/s as released (19.5 before), 52.0 with q8
and 54.3 with q4: the 8 attention blocks, which are the host's, cost more as the context
grows.

- **Loading the weights.** When the plan is ready, Metal registers the mapped expert
  buffers and trunk matrices together. Up to eight residency sets request their pages
  in parallel. The first change grouped the experts alone.
  On the 96 GiB M3 Ultra (`ci` profile, Nano as stored), two fresh APFS clones per build
  loaded in 12.74 and 12.90 seconds, down from 20.56 and 21.09 seconds. The runs reversed
  the build order and used already compiled shaders. On a warm file the median fell from
  1.73 to 1.54 seconds. These are model load times before reading the prompt.

  Including the trunk in the same request then brought cold loads down to 9.47 and
  9.50 seconds, against 12.70 and 13.03 for the grouped experts alone in that run.
  The median of four warm starts changed from 1.414 to 1.415 seconds. The trunk
  keeps its registration when memory pressure makes the device give back the experts.
- **A step on the device.** One token, or up to 8 rows (a short pass's tokens of one
  session, or a token of each of up to 8 sessions), go through the 40 blocks in about 10
  command buffers: the 8 attention blocks are the host's, between them (the indexer and the
  attention read the session's caches, which are the host's memory), everything else is the
  device's. The three streams' reads and writes with their RMS norm (`m5_read`, `m5_wr`);
  the trunk's matrix-vector products in the format the weights are loaded in (the decode
  kernels of the other families' plans: bf16, `--quant q8` and `q4`, a GGUF file's formats,
  the family's activation as one more mode of theirs); a mixture's router and its 10
  highest (`m5_router`, `m5_route`); the 10 experts' MXFP4 rows read where the file has
  them (`m5_xp`), their weighted sum and its norm (`m5_xsum`); a recurrent block from its
  six projections to its output matrix (`m5_gdp`: the causal convolution, the three updates
  a head and the read, the gated norm) on the session's convolution inputs and states,
  which are the session's own buffers wrapped for the device. A block is 7 stages of
  kernels that read nothing of one another, the experts' chain beside the mixer's.
- **What made it fast.** The first version (the same operations, one kernel a row of a
  matrix or a SIMD-group a token) gave 20 tok/s, the CPU's rate. A command buffer costs
  0.25 to 0.4 ms before it computes anything, so the host's islands were cut from 40 a
  token to the 8 attention blocks (22.3 tok/s with the recurrence on the device). Then the
  small kernels turned out bound by latency, not by work: one SIMD-group reading a row's
  memory element after element took 234 us for a write with its reads, 105 us for the
  experts' sum, 80 us for a router, 93 us for an expert projection and 122 us for a
  recurrence, where the big products take 6 ms a token in all. Spread over a threadgroup,
  a few elements a thread, they brought 29.0 tok/s streamed and 43.1 not; the recurrence
  with a threadgroup a head (64 threads times up to 16 lanes of the 128-wide keys) and a
  mixture that lies across two of the release's files (one of Nano's 28) taken as two
  buffers, 31.0 and 49.9. What is left of a 20 ms token: the big products about 6 ms, the
  output matrix 2.3 ms, the host's attention blocks 4 ms, and the rest is the chain of
  stages: a stage that waits for the one before costs some 40 us however little it
  computes (the same token with every barrier taken out, which computes garbage, runs in
  10 ms of device time against 22).
- **Nano's recurrent state.** On devices where a threadgroup can run 1024 threads,
  `m5_gdp_nano` assigns 16 threads to each of the 64 state rows and gives each thread
  eight fixed entries. This lets the compiler keep the state in registers. The general
  kernel handles other shapes and smaller threadgroups. The two paths produced the
  same bits for all outputs, state and convolution history in the recurrence test.
  On the M3 Ultra (`ci` profile, release weights), median decode rose from 48.0 to
  50.6 tokens/s after 128 prompt tokens, 47.4 to 49.1 after 512 and 44.5 to 46.3
  after 3072. Each build ran twice, reversing the order, with prefixes of
  `tools/bench/corpus.txt`, 96 greedy output tokens, drafting, lookup and prompt
  caching off. Generated IDs and top-five log probabilities matched bit for bit.
- **Long text prompts.** With both the compact recurrence and the ARM indexer,
  Nano as stored ran the same raw prompts as 79ea2ff8. The table gives median
  tokens/s from two runs of each build on the M3 Ultra (`ci` profile), reversing
  the order. Checksums of generated IDs and top-five log probabilities matched
  on every prompt.

  | Prompt tokens | Prompt, before → after | Decode, before → after |
  |---:|---:|---:|
  | 4,096 | 435.6 → 435.6 | 41.3 → 45.9 |
  | 16,384 | 395.6 → 395.8 | 41.9 → 43.5 |
  | 33,792 | 339.0 → 341.5 | 39.7 → 42.7 |

  A separate run at 65,536 tokens read the prompt at 292.7 tokens/s and decoded
  at 41.5 tokens/s after the changes. There was no baseline run at that length.

  Each run used `Engine::complete_ids` with the token IDs from
  `tools/bench/corpus.txt` repeated to length, a 131,072-token context limit and
  48 greedy output tokens. Each prompt started from a reset session, with
  drafting, lookup and prompt caching off. The `depth` option of
  `examples/parity_bench.rs` uses the same input construction.
- **Sharing selected rows during prefill.** Nano's 16 query heads share a
  single KV head. Once the indexer picks 2048 positions, the CPU scores
  each selected key against the whole group and applies four value rows
  at a time to all heads. Each head sums in the original order. This also
  applies to Qwen4's sparse prompt attention on the host.

  On the M3 Ultra with Nano as stored and Metal enabled, prompt throughput
  rose from 476.0–476.3 to 501.1–503.3 tokens/s at 4096 tokens and from
  425.2–426.8 to 489.7–490.4 at 16,384. Each build ran twice in opposite
  order with the same corpus and options as above, with 32 output tokens.
  Checksums of generated IDs and top-five log probabilities matched.
- **Prompt indexer scoring on Metal.** For 128-wide keys and four or eight
  heads, a threadgroup shares 32 keys across up to eight queries. The
  kernel reads the session's cache in place and uses the host dot product's
  eight partial sums, with contraction and fast math disabled. The CPU
  selects positions while the GPU scores the next group. It also checks
  sample scores in the first and last nonempty rows of each launch. A
  mismatch sends the whole call and subsequent scoring back to the CPU.
  `OXINFER_MISTRAL5_DEVICE_INDEX=0` keeps scoring on the CPU.
  Single-token steps and short verification passes stay on the CPU by default.

  The [indexer benchmark](#timing-the-indexer-separately) on the M3 Ultra
  selected the same positions in every row. For 512 queries over 65,536
  positions, the median of five runs fell from 31.2 to 22.3 ms with four
  heads and from 58.3 to 23.0 ms with eight. With four heads and a single
  query at that length the CPU took 0.20 ms and Metal 1.27 ms.

  A subsequent change keeps the key buffer registered for the entire
  pass. This avoids mapping the same 64 MiB of keys 16 times at 131,072
  positions and 512 queries. At that length the median fell from 39.3 to
  31.7 ms with four heads and from 52.0 to 39.4 ms with eight. The earlier
  timing used one benchmark invocation. The new timing is the median of
  three invocations, each with five runs.

  Before the key buffer change, one run per build with Nano as stored
  and the same 32-token test as above gave 490.0 → 499.5 prompt tokens/s at 16,384 and 470.0 → 489.2 at
  33,792. Both builds shared the selected KV rows. Checksums of generated
  IDs and top-five log probabilities matched at both lengths.
- **A token's result does not depend on its pass or on the device's limits.** A sum over a
  row is taken in fixed places (1024 for the streams, 16 a state row in the recurrence),
  each place by one thread whatever the threadgroup's size, and the places are added in one
  order. `mistral5_check --rows 7`: every hidden value of passes of 2 to 7 tokens has the
  bits of the tokens' steps (21,504 of 21,504 for 7); `--batch 8`: every logit of 2 to 8
  sessions' steps is the session's own (16,777,216 of 16,777,216 for 8), at 47.3 tok/s one
  after another and 85, 121 and 128 to 131 tok/s as passes of 2, 4 and 6 to 8. The same,
  bit for bit and with the same logits against the reference, with
  `OXINFER_METAL_MAX_THREADS=448` and `128` (`OXINFER_METAL_THREADS_STRICT=1`: 47.3 and
  40.4 tok/s alone, 134 and 132 as 8), with `OXINFER_METAL_TUNE=m5
  OXINFER_METAL_RESIDENCY=0` (no residency sets: the experts on the host, 26 and 62) and
  with the experts given back from the start (below: 26 and 60). The host's kernels run a
  pass of 8 rows as two of 4: at 8 rows they were not the bits of the one-token kernels on
  this machine.
- **Against the reference and the CPU.** The numpy reference's 6 prompt positions and 3
  steps on the released Nano: logits within 4.3e-6 and 1.05e-5 on the device (6.1e-6 and
  9.1e-6 on the CPU), every best token the same. The device's sums are float32 in another
  order than the CPU's, so its steps are a rounding from the CPU's and not its bits (tiny
  model: within 5.0e-6 of states up to 3.4). `oxinfer doctor --model`: 0.00000 nats on the
  16-token prompt pass, its steps and its batched rows, and on a 611-token prompt with two
  steps (largest logit difference 0.08). With `OXINFER_METAL_WRONG=1` every position of
  the prompt, the steps and the rows reads `DIFFERENT` (42 to 235 nats) and the verdict
  is "does NOT compute this model as the CPU does"; the load's own check says 29.97 nats
  after the prefill, the device reads `cpu (the GPU failed its self-check)` and the reply
  is the sound one at the CPU's 20.6 tok/s.
- **A prompt's routed experts on the device.** With the trunk's products on the GPU's
  GEMMs the release's MXFP4 experts, on the CPU's grouped GEMM, were most of a prompt
  pass: 2.5 of 4.3 ms a token (a mixture's 512 experts of 3.1 MB are each decoded for the
  ten or so tokens of a 512-token pass that chose them). The step kernel on every token
  (each token sweeping its 10 experts) made that 2.1 ms: 16 GB of weights read a mixture
  and pass. `m5_xpg` reads an expert once for up to 8 of the (token, slot) pairs that chose
  it, a thread a whole row of it: 0.7 ms a token (4 or 16 pairs an item: 0.7 and 0.8), the
  pass 2.4 ms a token. One command buffer a mixture for up to 512 tokens; each (token,
  expert, row) is summed alone in one order, so a token's result does not depend on the
  pass it is in (`mistral5_prompt_experts_are_the_steps`: the same bits in a pass of 555
  and in one of 100 other tokens, and within 1e-4 of the steps' kernel). A prompt pass is
  then no longer the CPU's bits, as it was on the GPUs without matrix units: after 4771
  tokens `oxinfer doctor`'s kind of comparison gives 0.00000 nats, after 16,384 the logits
  are within 0.13 (below). `OXINFER_MISTRAL5_DEVICE_EXPERTS=steps` keeps a prompt's
  experts on the CPU (232 tok/s for the 4771 tokens, the CPU's bits where the device's
  GEMMs are float32); the default is the faster one, which is as exact.

  Metal now groups pairs by counting each expert's routes and filling
  its slots in token order. The shader has a fixed loop bound for each
  group size from one to eight. On the M3 Ultra (96 GiB), grouping
  512 tokens with ten routes each and up to 512 experts took 7.1 µs per
  layer on average across 1,024 generated batches, down from 87.1 µs.

  With Nano's released weights, median prompt throughput rose from
  381 to 396 tokens/s at 256 tokens, 478 to 485 at 512, 528 to 545
  at 1,024 and 529 to 553 at 4,096. Each build ran twice in opposite
  orders with the `ci` profile, raw tokens from `tools/bench/corpus.txt`
  and no draft, lookup or prompt cache. Generated IDs and top-five log
  probabilities matched over 16 greedy tokens after each prompt.
  A separate `mistral5_check --long` run in 513-token chunks matched
  all 4,631 prompt hidden rows, final index selections and 13 logit
  rows byte for byte.
- **Routing a step on Metal.** Each SIMD lane keeps one winning expert.
  The lanes rank their IDs in parallel to restore file order, retaining
  the order in which the weights are summed. For Nano's 768-column
  MXFP4 projection, a lane reads one block of inputs for four output rows.

  On the same M3 Ultra, Nano's median decode rates rose from 50.3 to
  52.2 tokens/s after 19 tokens, 50.2 to 51.8 after 128, 49.3 to 50.7
  after 512 and 46.7 to 48.3 after 4,096. Each build ran twice in
  opposite orders with the same settings as above. All 96 greedy IDs
  and top-five log probabilities after each prompt matched bit for bit.
- **Several sessions on Metal.** When the Metal compiler supports
  `bfloat`, the batched projections expand BF16 weights directly to
  float. A single projection has its own loop so it needs no registers
  for a second matrix. The products and sums keep the order of a
  one-token step.

  On the M3 Ultra, Nano's median aggregate throughput rose from 141
  to 151 tokens/s at four sessions, 151 to 177 at six, 140 to 185 at
  eight and 141 to 190 at sixteen. The same `ci` binary ran each shader
  twice in opposite orders. Each session started at a different point
  in `tools/bench/corpus.txt` with 31 tokens of context, then took two
  warm-up steps and 26 timed greedy steps. All generated IDs matched.
  A separate check at two through nine, twelve and sixteen sessions
  matched all 432 logit rows bit for bit against independent sessions.
- **BF16 prompt projections on Metal.** In the full-precision path,
  each lane loads two BF16 values directly into the registers for a
  SIMD-group matrix. This saves a round trip through threadgroup memory
  and two barriers per 32 input columns. M3-class devices split small
  grids into tiles of 32 outputs by 16 tokens to keep more cores busy.
  The order of the float32 multiply-adds stays the same.

  On an M3 Ultra with Nano, these are median prompt tokens/s over six
  passes per length and build. The `ci` builds ran twice in opposite
  orders, with three passes per length after each load. Each prompt
  used the first tokens of `tools/bench/corpus.txt`, with no draft,
  lookup or prompt cache. The 16 greedy IDs and top-five log
  probabilities after each prompt matched bit for bit.

  | Prompt tokens | Before, tok/s | Direct BF16 loads, tok/s |
  |---:|---:|---:|
  | 64 | 232.7 | 280.0 |
  | 128 | 344.2 | 367.2 |
  | 256 | 401.0 | 416.6 |
  | 512 | 501.2 | 513.0 |
  | 1,024 | 563.7 | 586.1 |
  | 2,048 | 588.1 | 606.5 |
- **MXFP4 prompt projections on Metal.** For a group of five to eight
  tokens using the same expert, a SIMD-group can now compute eight
  output rows at once. Each block of 32 weights uses the same eight
  four-term sums and the same reduction order as the scalar kernel.
  This runs only on GPUs where the on-device check confirms exact fused
  multiply-add chains, for chunks of at least 128 tokens with at least
  six token assignments per expert on average.

  These are prompt rates with the BF16 change above already in both
  builds, using the same M3 Ultra, checkpoint and benchmark procedure.
  The 16 greedy IDs and top-five log probabilities after each prompt
  matched bit for bit. The two shorter prompts use the scalar kernel.

  | Prompt tokens | Before, tok/s | Grouped MXFP4, tok/s |
  |---:|---:|---:|
  | 128 | 371.7 | 367.8 |
  | 256 | 431.5 | 429.4 |
  | 512 | 511.7 | 518.1 |
  | 1,024 | 590.5 | 606.1 |
  | 2,048 | 604.9 | 632.2 |

  A separate `mistral5_check --long` run used 513-token chunks. The
  build before both projection changes, the one with just BF16 and
  the one with both matched byte for byte on all 4,631 prompt hidden
  rows, final index selections and 13 logit rows.
- **Packed MXFP4 weights in the Metal expert kernels.** During a
  step, each lane extracts four consecutive E2M1 values from two
  bytes without a table lookup. A one-hot input test checks 64,256
  weights against the file's definition, bit for bit. During a prompt,
  the matrix kernel loads half as many code bytes per lane. It uses
  the same weights twice, zeroing alternate halves of the input to
  preserve the two independent four-term sums.

  On the M3 Ultra with Nano's released weights, the largest gain
  came with several sessions. At two, four, six and eight sessions,
  aggregate rates rose from 95.2, 150.5, 176.5 and 185.0 to 99.2,
  161.1, 189.1 and 198.3 tokens/s. These are medians over four runs
  per `ci` build in opposite orders. Each session used 31 tokens of
  context from a different offset in `tools/bench/corpus.txt`, two
  warm-up steps and 26 timed greedy steps. All token IDs matched.
  A separate run compared every logit at 100 positions against steps
  taken alone. All 26,214,400 values matched bit for bit.

  The prompt benchmark above gave these medians over twelve passes
  per build, with 16 generated tokens each. The 128- and 256-token
  prompts still use the scalar kernel.

  | Prompt tokens | Before, tok/s | Packed MXFP4, tok/s |
  |---:|---:|---:|
  | 128 | 352.8 | 329.7 |
  | 256 | 430.8 | 423.2 |
  | 512 | 513.9 | 528.5 |
  | 1,024 | 605.9 | 624.2 |
  | 2,048 | 630.6 | 646.5 |

  The two shorter prompts varied across runs. A separate check of
  just those lengths, with eight generated tokens and 32 passes per
  build, gave 328.2 to 325.3 tokens/s at 128 and 429.0 to 433.5 at 256.

  For one session over 96 greedy tokens, the median over four runs
  per build changed from 52.0 to 53.1 tokens/s after 19 tokens,
  51.8 to 52.4 after 128, 50.1 to 49.7 after 512 and 47.3 to 48.2
  after 4,096. IDs and top-five log probabilities matched at every
  length in both benchmarks. A separate `mistral5_check --long`
  comparison in 513-token chunks matched all 4,631 prompt hidden
  rows, final index selections and 13 logit rows byte for byte.
- **Kept in memory whole, not streamed.** The release (63.3 GB) is more than 60% of 96
  GiB, where the general rule streams a checkpoint (8.3 GB resident, the experts read on
  demand through a 63 GB page cache). A device does not read streamed experts: their pages
  come and go under the reader, so they stayed on the CPU, and a step that stops twice a
  mixture for the CPU gives 30.7 tok/s where the device alone gives 49.8. So a release of
  this family on Metal is kept whole where it is at most 70% of memory (what streaming
  would have let the page cache hold of it anyway) and fits what is free at the load beside
  the system's reserve, with no memory pressure reported; `--quant q8` and `q4` too, whose
  experts are the same mapped MXFP4. The load says which it took and why:

  ```
  [the 63 GB checkpoint is over 60% of memory and is kept in memory all the same (97 GB free now): the Metal device reads its routed experts in place, and they are given back if the system reports memory pressure (--stream streams it)]
  [Mistral 5 on Metal: the steps as a few command buffers on the device, the routed experts read in place on the device (47.9 GB of the mapped checkpoint kept in memory for it; given back, and computed on the CPU, while the system reports memory pressure)]
  ```

  or `[the 63 GB checkpoint does not fit in memory: streaming it (--stream --cache-budget-gb
  72)]` followed by `[Mistral 5 on Metal: ... the routed experts on the CPU beside it (the
  checkpoint is streamed from storage)]`. A load that starts while another process's
  memory is still being freed (the same model run again) waits for it, up to 5 s while what
  is free grows: before that it streamed, for as long as it lived.
- **What the 60% rule protects, and how it is kept.** Wrapped for the device, the experts'
  47.9 GB are wired: 60.8 GB wired with the model served, 39% of memory free, where the
  streamed load leaves 12.8 GB wired and the rest in a page cache the system can
  take at once. What the rule protects is that: memory for whatever is loaded next. So the
  steps ask the system's memory pressure (`kern.memorystatus_vm_pressure_level`, at the
  start of a pass and from a thread of its own, every 50 ms) and at "warning" give the experts back: their
  buffers leave the residency set and are released, the passes go on with the experts on
  the CPU (the same replies within rounding: tiny model, 1.1e-6 of the states when it
  happens mid-reply), and they return once the system has reported no pressure and enough
  free memory for 60 s (doubled each time it happens again, up to an hour). Measured
  through an isolated server, a process beside it taking 2 GB more every 2.3 s up to 50
  GB:

  | | wired | free | swap used | a 96-token request |
  |---|---|---|---|---|
  | served alone | 60.8 GB | 38% | 2695 MB (from before) | 41 to 43 tok/s |
  | the other process at 22 to 28 GB: pressure "warning", experts given back | 12.9 GB | 49% | 2695 MB | 18.9 (the request it happened in), then 25 to 26 |
  | the other process at 50 GB | 12.9 GB | 41% | 2695 MB | 25 to 26 |
  | the other process gone | 12.9 GB | 85% | 2695 MB | 26 to 27 |
  | 60 s later: experts taken back | 60.8 GB | 38% | 2695 MB | 16.6 (the request it happened in), then 42 to 43 |

  Nothing went to swap there, and the other process was never refused memory. A load that
  takes memory faster is not kept out of swap. The `Q4_K_M` file (59.1 GB, read into
  memory in some 12 s) started in a second process beside the served release, 122 GB
  wanted of 103, two runs: the pressure went from normal to critical within 5 s, the
  experts were given back (wired 60.8 to 12.9 GB) but 14.7 and 21.8 GB went to swap
  meanwhile, a request then running took 11 and 47 s for its 96 tokens, the second model
  read its prompt in 11 to 14 s and decoded at 9.8 to 13.7 tok/s; once it had ended the
  swap was back to within 0.3 to 1.3 GB of before, the requests gave 26 tok/s and, 40 to 60
  s later, 45 again with the experts taken back. The streamed load of before, in the same
  experiment: nothing more in swap, the request running during the second load took 59.6 s
  (1.6 tok/s), the second model read its prompt in 6.6 s and decoded at 14.1 tok/s, the
  requests after it 16.5 to 18.8 tok/s. So keeping the release whole costs a burst of swap
  when something large is loaded beside it in seconds, which streaming does not; it was
  made the default all the same for a machine that serves this model (45 tok/s against 27
  for every request), and `--stream` is the choice for one that loads other large models
  beside it. A thread asks the pressure every 50 ms while the experts are kept, so that a
  served model that is idle gives them back too.
  A whole run for one token from a warm page cache takes 2.6 s kept whole (the 47.9 GB
  wrapped and wired), 3.8 s streamed and 3.8 s before; with part of the files out of the
  page cache (after a 59 GB GGUF file was read) 12.2 s against 8.1 s, the kept load reading
  all of the experts first where the streamed one reads those the prompt routes to.
  `--stream` (or `stream=on` for a served model) streams as before;
  `OXINFER_EMULATE_MEM_PRESSURE=2` shows both behaviours without a second process.
- **Mapped pages the system drops.** On CUDA the device misread experts whose pages the
  system had taken back until they were locked
  ([Steps on a CUDA device](#steps-on-a-cuda-device)). Metal's no-copy buffers do not have
  that hazard (`mistral5_mapped_pages_dropped_are_read_again`): a mapped file of 2449 pages
  dropped from memory before it is wrapped (`msync(MS_INVALIDATE)`: 0 pages in memory) is
  read correctly, and once a pass has bound the buffer its pages cannot be dropped at all
  (2449 in memory after the drop, also while passes run in another thread), with and
  without a residency set. The cost is the other one: what is wrapped stays in memory,
  hence the giving back above.
- **Streamed, and quantized.** A streamed release keeps the device's steps with the
  experts on the CPU where that gains: bf16 30.7 against 20.5 tok/s, `q8` 32.0 against
  28.2; with 4-bit weights the CPU's own steps are the faster ones (39.4 against 33.0)
  and are kept, as for a GGUF file of 4-bit formats, whose experts the device does not
  read in place (`Q4_K_M`: 30.1 and 30.3 on the device's steps in runs where the CPU's
  gave 31.5 and 34.9; its runs vary that much from one to the next). The load says
  `[Mistral 5 on Metal: the steps on the CPU (with the routed experts on the CPU the CPU's
  steps are the faster ones on 4-bit weights)]`. A release streamed without a cache budget
  for its blocks (`--stream` alone) has its steps on the CPU, and says so.
- **Quantized weights give other replies on the two devices**, as for every quantized
  model: the CPU's prompt GEMM and its one-token kernels round activations to int8, the
  device's products are float32 sums of the same weights. After a 4096-token prompt with
  `--quant q8` the last logits are within 0.42 of the CPU's (KL 1.0e-3, the same token)
  and the replies part at the second token, a near tie (KL 7e-3). With the CPU's exact
  prompt products (`--prefill-gemm exact`) the prompt's end is within 0.12 (KL 2.1e-4)
  and the replies part at the same token, since the CPU's steps still round; and the CPU
  then reads the prompt at 144 tok/s in place of 201, 28% slower. So the CPU's default
  stays the fast one and `--prefill-gemm exact` the switch; the load's check and `oxinfer
  doctor` compare against the exact products either way. The `Q4_K_M` file: the same bits
  after a 26-token prompt, 0.80 after a 3596-token one (KL 4.9e-9, the same token;
  measured December 18).
- **Long contexts** (`mistral5_check --long`, Wikipedia-like text, chunks of 1024):

  | prompt | device | prompt, tok/s (first to last eighth) | 16 steps after it, and again from a checkpoint | against the CPU |
  |---|---|---|---|---|
  | 16,384 | Metal | 383 (432 to 344) | 36.1 and 38.2 | logits of the prompt's end and 16 steps within 0.20 (KL at most 3e-5), the same token at 17 of 17 |
  | 16,384 | Metal, a prompt's experts on the CPU (before) | 228 | 34.6 and 39.9 | within 0.83, 17 of 17 |
  | 16,384 | CPU | 140 | 15.7 and 16.2 | |
  | 65,536 | Metal | 291 (406 to 235) | 28.6 and 32.0 | within 0.63 (KL at most 1.5e-3), 17 of 17, the ten highest in the same order at 14 |
  | 65,536 | Metal, before | 192 (236 to 166) | 26.8 and 32.0 | within 0.46, 17 of 17 |
  | 65,536 | CPU | 126 (143 to 114) | 14.2 and 15.2 | |

  The session is the DGX Spark's to the byte (350.2 MiB at 16,384 tokens, 1310.2 MiB at
  65,536: 20.47 KiB a token), the steps again from a checkpoint have the first run's bits
  (4,194,304 of 4,194,304 logits), and the indexers choose 16,362 and 16,363 of 16,384
  positions as the CPU's do. The process holds the 63.3 GB of the mapped release (60.8 GB
  wired) and the session. A step after 65,536 tokens takes 31 to 35 ms where a short
  context's takes 20: the attention blocks' indexers and attention on the CPU.
- **Switches.** `OXINFER_MISTRAL5_DEVICE_STEPS=0`: the steps on the CPU (20.3 tok/s);
  `=products` sends each product of a step to the device as a submission of its own, to
  measure with (slower than the CPU). `OXINFER_MISTRAL5_DEVICE_EXPERTS=0`: the routed
  experts on the CPU in steps and prompts (30.7 tok/s kept whole), `=steps` only a
  prompt's. `OXINFER_MISTRAL5_DEVICE_GDP=0`: the recurrences on the CPU (31.8 tok/s).
  `OXINFER_DEBUG=1` prints what the plan took and, for a matrix it did not take, why.
- **Float32 products on the GPU.** Metal's GEMMs round their operands to half precision by
  default, also on the GPUs without matrix units (M1 to M4), where that is not faster for this
  family: a 3596-token prompt was read in 15.6 to 15.8 s with them and in 15.5 s with the
  float32 kernels (December 18). So on those GPUs the family's passes and its vision tower
  ask for the float32 kernels (`mistral5::gpu_exact`; `OXINFER_MISTRAL5_GPU_EXACT=0` gives
  the half ones back, `=1` asks for float32 anywhere). The tower costs 0.77 to 0.83 s for a
  560 x 392 picture (280 soft tokens) where the half kernels took 0.62 s, and its soft
  tokens are the CPU's bits. On a GPU with matrix units (M5) the half kernels are several
  times faster and stay the default; nothing was measured there.
- **Through the server** (isolated, with Metal; December 18, before the steps were the
  device's): a chat with `reasoning_content`, a tool call and its result on
  `/v1/chat/completions` and `/v1/messages`, streamed and not, `tool_choice: required`,
  the reasoning efforts and a `thinking` block; a drawn picture (a red circle, a blue
  square, "HELLO 42": 325 prompt tokens) described correctly on both endpoints, also on the
  CPU and from the `Q4_K_M` file with the `mmproj` file beside it. One request asked again
  and again after another conversation returned the same 96 `token_ids`.
- **Tests on the Mac**: `metal::mistral5::tests` (each step kernel against the host's
  arithmetic, a mixture over two buffers, the recurrence in 5 shapes with passes and
  sessions bit for bit, a prompt's experts, the dropped pages), `tests/metal_mistral5.rs`
  (the tiny model as bf16, q8, q4, mapped and read into memory, and as GGUF files in both
  layouts: prompt passes against the CPU's, the steps on the device counted and within
  9.5e-6 of the prompt as one pass, passes and sessions bit for bit, going back inside a
  pass, the experts given back in the middle of a reply and taken again, the tower, the
  head's drafts, a reply through the engine), `tests/metal_products_check.rs` (the load's
  check on the tiny model: a prompt pass and 4 steps on the device, wrong steps 260 nats
  and wrong rows 208 nats from the CPU, both caught, the CPU's logits bit for bit once the
  device is out of use). These, the family's library tests and
  `tests/metal_dispatch_guard.rs` were run by default, with `OXINFER_METAL_MAX_THREADS=448
  OXINFER_METAL_THREADS_STRICT=1` and with `OXINFER_METAL_TUNE=m5
  OXINFER_METAL_RESIDENCY=0`.

Several requests at once, through the server (`/v1/chat/completions`, 160 tokens each,
`--parallel 8`):

| requests | release, Metal: tok/s together (each) | before | release, streamed | release, CPU | `--quant q8`, Metal | `Q4_K_M` GGUF, Metal |
|---|---|---|---|---|---|---|
| 1 | 44.7 | 18.8 | 27.2 | 19.3 | 54.5 | 30.4 |
| 2 | 72.6 (36.3) | 29.5 (14.7) | 42.4 (21.2) | 30.2 (15.1) | 84.8 (42.4) | 40.5 (20.2) |
| 4 | 95.2 (23.8) | 40.1 (10.0) | 49.8 (12.5) | 40.7 (10.2) | 96.3 (24.1) | 46.6 (11.7) |
| 8 | 95.0 (11.9) | 47.8 (6.0) | 59.8 (7.5) | 41.1 (5.1) | 95.5 (11.9) | 52.9 (6.6) |

Before, `--quant q8` gave 25.4, 37.1, 45.4 and 52.1 and the `Q4_K_M` file 30.1, 39.8, 45.9
and 51.8. The kept release is 60.9 GB wired while served (57.3 GB with q8), the streamed one
12.8 GB.

`--mtp` and prompt lookup were measured on December 18, with the steps on the CPU, where
`--mtp` lost except on a reply that copies its prompt (Python class, release: 20.2 plain,
16.5 with `--mtp`; a copy of the prompt's first paragraphs: 19.6 and 21.2) and prompt lookup
gained on the copy (27.8 tok/s). They were not measured again: a drafting round's
verification is a short pass, which the device takes as rows of one pass.

**What is left on a Mac.** The attention blocks are the host's (4 ms of a 20 ms token at a
short context, 15 ms after 65,536 tokens): the session's caches would have to be the
device's. A GGUF file's routed experts are not read by the device (its steps gain nothing,
so they stay on the CPU: the file's rates are the ones of before), nor are a streamed
release's, nor Flash's (258 GB: not run on this machine). Several sessions' steps level off
at 4 to 8 rows (121 to 131 tok/s in `mistral5_check`, 95 through the server), where the
big products are bound by the device's arithmetic. Once, right after a change of the
kernels' source, `tests/metal_mistral5.rs` found no pass on the device (0 for 21 steps);
it did not happen again in some thirty runs, and a pipeline that cannot be built now says
so.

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
- **A device decode plan on Metal only.** On Metal a step is a few command buffers of the
  family's own, with the recurrence, the residual streams and the release's routed experts
  on the device and the attention blocks on the host ([On a Mac](#on-a-mac-metal)). On CUDA
  a device takes a prompt's long passes (the GEMMs) and the steps' matrix products
  ([Steps on a CUDA device](#steps-on-a-cuda-device)); the recurrence, the residual and the
  attention between them are the host's. The self-check at the load and `oxinfer doctor
  --model` compare a prompt pass long enough for the device (16 tokens on Metal, 32 or more
  on CUDA), a step and, on Metal, batched rows. CPU against CUDA is also compared by
  `tests/cuda_mistral5.rs` and by the logits above, CPU against Metal by
  `tests/metal_mistral5.rs`. A plan that kept the residual on a card with its own memory
  would save that card the copies of each product's input and result; it is not written.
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
  lost 17 to 45% on code with the steps on the CPU, [On a Mac](#on-a-mac-metal)).
- **Images come before their message's text**, wherever the request put them, as
  `mistral-common` encodes a message.
- **Decisions** are not supported for this family; the request is refused.
- **Contexts.** The longest prompt run on Nano had
  [262,144 tokens](#a-262144-token-prompt). The caches accommodate up to
  1,048,576 tokens. That length remains untested.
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
  and the tiny fixture now reproduces. AtomicChat's repository is now
  `AtomicChat/NemoChonk-Nano-95B-A7B-GGUF` (the old name redirects) and holds `IQ1_S`,
  `IQ2_XXS`, `IQ2_S`, `IQ2_M`, `Q3_K_M`, `Q4_K_M` and `MXFP4_MOE`. Run since, on December
  19: `MXFP4_MOE` (53.4 GB: a Q8_0 trunk and the experts as MXFP4, so the Q8_0 and the MXFP4
  readers on real weights) and `IQ1_S` (23.9 GB) on an RTX 5080's machine
  ([A card with its own memory](#a-card-with-its-own-memory)), `IQ1_S` again on the DGX
  Spark and ox-ox's `BF16-MXFP4-MTP` (59.9 GB in two parts, the multi-token prediction head
  inside the file) there; every file's SHA-256 was checked against the hub's.
  `BF16-MXFP4-MTP` is not the release's values: it sits where the release with its trunk
  rounded to FP8 sits (0.79 and KL 1.4e-3 from the reference, where
  `OXINFER_MISTRAL5_TRUNK=fp8` gives 0.78 and 1.5e-3), so its converter rounded the trunk
  as Mistral's server does. Its head is found in the file with no flag and `--mtp` drafts
  with it (2.09 tokens a pass, the same reply as plain decoding on the device and on the
  CPU); the device, the device with the steps on the host and the CPU give the same 192
  tokens; `mistral5_check --rows 7` and `--batch 8` the same bits (8 sessions 38.1 tok/s
  together); `oxinfer doctor --model` at most 0.00002 nats on 8 rows; with
  `OXINFER_CUDA_WRONG=1` the load's check fails the device and the reply is the CPU's.
  Its rates on the Spark (192 tokens): 13.3 to 15.5 tok/s with the steps on the device,
  10.7 with them on the host, 11.1 on the CPU, 12.7 to 13.0 with `--mtp`; a 4038-token
  prompt at 155.7 tok/s with CUDA and 91.6 on the CPU. It decodes slower than the release
  (18.8) because a GGUF file's routed experts were the host's then, 35.9 ms of a step's 65.
  Since the evening of December 19 a device that reads the host's memory takes them where
  the file is mapped (`Backend::matvec_inplace`: the format's float32 matvec, one launch
  for a mixture's experts, pages locked as the release's; rows whose length the kernels do
  not read whole stay on the host), in the steps and the short passes; a prompt's long
  passes keep the host's grouped GEMM for them. Measured on AtomicChat's `Q4_K_M` (59.1 GB,
  SHA-256 checked) on the DGX Spark, 192 tokens, two runs each, master's binary the same
  night for "before":

  | Nano `Q4_K_M`, DGX Spark, CUDA | decode tok/s | a 4020-token prompt, tok/s |
  |---|---|---|
  | before | 22.9 and 24.0 | 157.4 |
  | the experts on the host (`OXINFER_MISTRAL5_DEVICE_EXPERTS=0`) | 24.0 and 24.4 | 157.5 |
  | the default: the device's in steps and short passes | 33.7 and 34.1 | 154.7 |
  | the device's in long passes too (`=all`) | 33.8 and 34.2 | 116.8 |

  A step's routed experts take 11.1 ms where the host's took 22.0 (`--profile`). In a long
  pass the device's row-by-row products lose to the host's GEMM, which is why they are a
  switch there. The three give three replies that are each sound and part after a few
  hundred bytes (float32 sums on the device, activations rounded to int8 on the host, as
  for every GGUF model); with the experts on the host the reply is master's byte for byte.
  `mistral5_check --rows 7`, `--batch 8` and `--runs 8` on the file: every value the same
  bits (8 sessions 48.5 tok/s together, 32.4 one after another). The load's check does not
  fail the device, `oxinfer doctor --model` agrees on 8 of 8 rows (at most 0.00051 nats), and with
  `OXINFER_CUDA_WRONG=1` the load fails the device at position 31, the reply is the CPU's
  byte for byte, and `doctor` reports 8 of 8 `DIFFERENT`. With `OXINFER_CUDA_LOCK_MAX_GB=2`
  the experts go to the host with a line saying so (24.0 tok/s). With Serveurperso's `mtp`
  file beside it (measured with `=all`): 2.40 tokens a pass, the same reply as plain
  decoding, 23.3 tok/s against 33.8 (off, as above). Tiny files with Q4_0, Q8_0, Q4_K and Q6_K experts are held to it by
  `tests/cuda_mistral5_gguf_experts.rs` and `cuda::tests::inplace_ggml_rows_match_definition`.
  Not measured: another quantization of the real model, and `BF16-MXFP4-MTP` again.
  `IQ1_S` on the Spark: 21.4 tok/s with the steps on the device, 14.5 with them
  on the host and 17.3 on the CPU (192 tokens), the rows check the same bits, `doctor` at
  most 0.00312 nats on 8 rows. At a KL of 0.14 to 0.29 from the release it is a file to
  test with, not to use.
  Not run: a file of Q8_0 or BF16 throughout. No listed repository holds one any more
  (AtomicChat's has none, ox-ox's has the bf16 trunk only with MXFP4 experts); Q8_0 and bf16
  tensors are read by the two files above, and the layouts by the tiny fixtures of
  `mistral5::tests::gguf_dialects`.
- **Vulkan and a Mac with matrix units were not run on real weights.** x86-64 was, with an
  RTX 5080 and without ([A card with its own memory](#a-card-with-its-own-memory)). Metal was run on an M3 Ultra ([On a Mac](#on-a-mac-metal)); on an M4 or
  later the grouped GEMM that `PackedMat` feeds takes its SME path, and on an M5 the GPU's
  products are the half-precision ones of its matrix units: neither was run. Flash streamed
  from a Mac's storage (258 GB against its memory) was not run either.
