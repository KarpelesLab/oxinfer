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
  passes the grouped GEMM decodes a few rows at a time beside its products; a DGX Spark's
  CUDA device reads them from the same mapped bytes in both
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
| release, CUDA, the steps on the device (December 19, 192 tokens) | | 17.0 to 18.8 | 13.4 |
| ox-ox `BF16-MXFP4-MTP` GGUF (the head in the file), CUDA, the steps on the device | 2.09 | 13.3 to 15.5 | 12.7 to 13.0 |
| the same file, CPU | 2.06 | 11.1 | 10.3 |

With the steps on the device the head loses more than it did: a plain step got faster and
a round's passes of several rows did not get faster by as much.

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
is what a server's later requests see. A 97-token prompt takes 2.0 to 2.7 s in a new
process (1.3 to 1.6 s with the experts on the host).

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

## Steps on a CUDA device

There is still no device decode plan for this family (no kernel of its recurrence or its
wide residual). What a CUDA device takes since December 19 is the steps' matrix products,
which are nearly all of a step's time:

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
- **The release's routed experts**, MXFP4 read where the file stores them, go to the same
  device in the same way (`Backend::matvec_packed`: the Q4 kernel compiled for the release's
  layout of codes and E8M0 scales, one launch for the 10 experts of a mixture), in steps and
  in a prompt's long passes: a 4038-token prompt at 130.2 tok/s against 122.9 to 123.6 with
  them on the host's grouped GEMM, a step at up to 18.8 against 17.0 to 17.1 tok/s, and 8
  sessions' steps at 46 to 52 tok/s together where the host's experts gave at most 28.8
  (`OXINFER_MISTRAL5_DEVICE_EXPERTS=0`). Only where the device reads the host's memory: on
  a card with its own memory the experts (49.6 GB) do not fit beside the trunk and stay on
  the host, as they do when the checkpoint is streamed from storage.
- **The experts' pages are locked in memory** before the device first reads them, a matrix
  at its first use (`mlock2` with `MLOCK_ONFAULT` and a read of every page; plain `mlock`
  cost 0.5 ms more a matrix). They are pages of the mapped file, which the system takes back
  when it wants memory, and the device read them wrong when that happened: a 16,384-token
  prompt read while another 84 GB of files were being read beside it gave logits 0.36 from
  a quiet run's (KL 8.1e-4, the ten highest in another order at 3 of 17 positions), and a
  65,536-token one read during a download 0.042. With the experts on the host the same two
  runs are the same bytes, and with the pages locked they are too (three runs of three
  under that pressure). The lock is paid once an expert and process: a first 97-token
  prompt takes 2.0 to 2.7 s where it took 1.3, and the figures of this page are those
  with it unless they say otherwise. So on a DGX Spark the
  experts a conversation has used stay in memory until the model is unloaded (at most 49.6
  GB for Nano), where before they could be dropped and read again. A checkpoint larger
  than the memory available at its load keeps its experts on the host, and so does one
  whose lock the system refuses (`RLIMIT_MEMLOCK`).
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

- **Memory** is what the page's first section says: 20 KiB a token for the 8 attention
  blocks' caches, which double their capacity as they grow (hence 27.55 KiB a token at 4096
  and 20.47 at 65,536), and about 30 MiB of recurrent state whatever the length. The process
  holds nothing else that grows. The full context would take 20 GiB a session.
- **CPU against CUDA.** After 16,384 tokens the logits of the prompt's end and of 16 steps
  differ by at most 0.038 (KL at most 3.8e-7), with the same token chosen and the ten
  highest in the same order at 17 of 17 positions, and the 8 indexers choose the same
  positions but 2 of 16,384. After 65,536 tokens: at most 0.45 (KL 2.2e-3), the same token
  at 17 of 17 positions, the ten highest in the same order at 14 of 17, and 16,362 of 16,384
  chosen positions the same. That is float32 rounding carried through 65,536 steps of
  recurrence, not a fault of either side.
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
  block and token.
- **A session after a long prompt** through the server (`serve --parallel 2`, a document of
  15,575 tokens as the system prompt and one question after another): the first request's
  first token after 163.7 and 165.8 s (two runs, 94 to 95 tok/s), the next two and the first question asked again
  after 0.34 to 0.39 s with 15,575 of 15,584 to 15,587 prompt tokens cached, 48 tokens of
  reply in 2.5 to 2.7 s, and the first question's reply the same the second time.
  `/health` counts no host fallback.
- **Not run:** past 65,536 tokens. At the rates above a prompt of 262,144 tokens is hours of
  reading on this machine, and the full 1,048,576 was not attempted.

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
- **No device decode plan.** A device takes a prompt's long passes (the GEMMs) and, on
  CUDA, the steps' matrix products ([Steps on a CUDA device](#steps-on-a-cuda-device)); the
  recurrence, the residual and the attention between them are the host's. The self-check at
  the load and `oxinfer doctor --model` compare a prompt pass long enough for the device
  (16 tokens on Metal, 32 or more on CUDA) and, on CUDA, a step. On Metal the steps stay on
  the host ([On a Mac](#on-a-mac-metal)). CPU against CUDA is also compared by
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
  loses 17 to 45% on code, [On a Mac](#on-a-mac-metal)).
- **Images come before their message's text**, wherever the request put them, as
  `mistral-common` encodes a message.
- **Decisions** are not supported for this family; the request is refused.
- **Contexts.** The longest prompt run on Nano is 65,536 tokens ([Long contexts](#long-contexts));
  the 1,048,576-token context is what the caches are sized for, not something that was run.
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
  (18.8) because a GGUF file's routed experts are ggml blocks, which no device reads where
  the host has them: they stay on the host's kernels, 35.9 ms of a step's 65.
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
