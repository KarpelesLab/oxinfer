# GLM-5.3 and GLM-5.3-Flash

Two architectures share the name, and `glm5.rs` runs both (text only):

| | GLM-5.3-Flash (`glm5_next`, llama.cpp `glm5-next`) | GLM-5.3 (`glm_moe_dsa`, llama.cpp `glm-dsa`) |
|---|---|---|
| checkpoints | zai-org/GLM-5.3-Flash, nex-agi/Nex-N2.6 (a fine-tune), their GGUFs | zai-org/GLM-5.3, unsloth/GLM-5.3-GGUF, Scantist/GLM-5.3-SLIM-GGUF (192 of the 256 experts) |
| size | 313B parameters, 17B active; 45 layers of 4096 | 754B parameters; 78 layers of 6144 |
| residual stream | 4 hyper-connection copies | one |
| attention | 34 KDA linear-attention layers, 11 MLA layers without positions | MLA with RoPE on every layer |
| DSA indexer | scores pools of 4 tokens, on every MLA layer | scores single tokens, on 21 layers (the others reuse the last choice) |
| MLP | 3 dense layers, then 288 experts (8 routed + 1 shared), clamped SwiGLU | 3 dense layers, then 256 experts (8 routed + 1 shared) |

GLM-5.3-Flash, as transformers' `Glm5NextTextModel`:

- Manifold-constrained hyper-connections: the residual stream is 4 copies of the hidden state;
  before the attention and before the MLP a projection of the RMS-scaled copies gives the weights
  that collapse them into the block's input, spread its output back and mix them (a softmax made
  doubly stochastic by 20 Sinkhorn steps). This is DeepSeek V4's arithmetic and runs on the same
  code (`deepseek4::hc_pre` / `hc_post`); the final collapse is a plain mean of the copies.
- KDA linear attention on 34 of the 45 layers: `q`, `k` and `v` projections (64 heads of 128)
  through a depthwise causal convolution (kernel 4) and SiLU, `q` and `k` L2-normalized; each
  head keeps a 128 x 128 state updated by the delta rule, `S <- S diag(decay)`, `S += k (beta (v -
  S^T k))^T`, with a decay per key channel `exp(-5 sigmoid(exp(A_log) (f_b f_a x + dt_bias)))` and
  a write strength `beta = sigmoid(b x)`; the read `S^T q` is RMS-normed and gated by
  `sigmoid(g_b g_a x)`. No softmax and no cache that grows with the context: 4 MB of state per
  layer, plus the last 3 rows of the convolution's input. (Qwen3.5's Gated DeltaNet has one decay
  per head and no lower bound; this one cannot share its code.)
- MLA attention without positions on every fourth layer: queries through a LoRA (1536, RMS norm),
  keys and values expanded per head (64 heads of 256) from a cached latent of 512. `kv_b` is
  absorbed into the query and the output, so only the latent is cached and scored: 2 KB per token
  and MLA layer instead of 128 KB.
- The DSA indexer of those layers (32 heads of 128) scores pools of 4 consecutive tokens: a pool's
  key is a per-channel softmax (a gate projection plus a learned position bias) over its tokens'
  LayerNorm'd keys, pooled once its fourth token arrives. `sum_h w_h relu(q_h . pool)` ranks the
  complete pools a query sees; the 512 best are attended token by token, plus the tokens of the
  incomplete pool at the query's end. Up to 2048 pooled tokens every pool is taken, so a short
  context is dense causal attention and the indexer's query projection is not computed.
- MoE after three dense layers: a sigmoid router with a selection bias, the top 8 of 288 experts
  renormalized and scaled by 2.5, one shared expert; every SwiGLU clamps its inputs at 10.

GLM-5.3 (transformers' `GlmMoeDsaModel`) has no hyper-connections and no KDA: every layer is MLA
with a rotary part (the last 64 of each query head's 256 dims against one shared rotary key,
interleaved pairs, theta 8e6), the indexer scores single tokens with its first 64 dims rotated
and picks 2048 of them, and a layer without an indexer ("shared") reuses the last choice. Its
SwiGLUs do not clamp, and the RMS norms of the query LoRA and of the latent use an epsilon of
1e-6 where the others use the config's.

Not done: the vision tower of GLM-5.3-Flash (`model.visual.*`, the `mmproj` GGUF files; images
and video are refused), the MTP layer (`layers.45`, the `mtp-*` GGUF files; transformers does not
run it either, so there is no reference), and speculative decoding of any kind: the KDA state
cannot go back to an earlier position, which a rejected draft needs.

A conversation does go back, to a checkpoint: the engine keeps the KDA states, the convolution
histories and the indexers' incomplete pools of a few positions (`prompt_checkpoints`, 2 by
default, as for Qwen3.5; 153 MB each for GLM-5.3-Flash: 34 layers of 64 heads of 128 x 128,
4.2 MB, and 0.3 MB of history), taken at the end of the prefix every conversation with the same
system prompt and tools shares and before the prompt's last token. The next turn, whose
rendering of the last reply is not the tokens the model wrote (its thinking goes), or the same
request again, starts from there instead of from the first token. A session that went back gives
the bits of one that never went further (a unit test on the tiny models).

GLM-5.3 and GLM-5.4 keep only latent and indexer caches by position, so their conversations go
back to any position without a checkpoint (since December 24 in the engine too: a next turn or
a regenerated reply keeps all of the cache it shares with the previous one).

### Sessions and the prompt cache

Since December 24 GLM sessions have snapshots ([sessions.md](sessions.md)): `--save-session`,
`--load-session` and the prompt cache take GLM-5.3, GLM-5.3-Flash and GLM-5.4, with the MTP
layer and with a DFlash-2 draft (`glm5_snap.rs`). A snapshot holds the position, GLM-5.4's
image spans (their MRoPE positions) and, per layer slot (GLM-5.4: 106, its looped layers once
per cycle), the slot's state: a KDA layer's recurrent state and convolution history, an MLA
layer's latents and rotary keys, its indexer's keys where the slot runs one (not a "shared"
layer, not the second cycle) and, pooled (GLM-5.3-Flash), the incomplete pool's keys and gate
logits; then the MTP layer's latent cache, indexer keys and the final-normed hidden states its
next rows read; with a draft, the draft's context cache and waiting features. The
hyper-connection copies of GLM-5.3-Flash live within a pass and keep nothing between two.
Everything is f32 (the footer's `kv` is `f32`). By the configs, a token costs about 0.19 MB
for GLM-5.3 (78 latents of 512 and rotary keys of 64, 21 indexer keys of 128), 0.25 to 0.28 MB
for GLM-5.4 (106 slots), 27 KB more with the MTP layer (its latent, its key and a hidden state
of 6144), and 24 KB for GLM-5.3-Flash (11 MLA layers without rotary keys, pooled keys) on top of
153 MB of KDA states whatever the length.

The prompt cache restores any common prefix of GLM-5.3 and GLM-5.4 (cut back after the
restore) and, for GLM-5.3-Flash, whose KDA states do not go back, a whole snapshot the prompt
starts with (the shared prefix and the prompt but its last token, as for Qwen3.5). A model
split across two machines takes no snapshot (the worker holds its layers' caches) and gets no
prompt cache.

Tests on the tiny models: `glm5::snap::tests::snapshot_round_trip` (GLM-5.3, GLM-5.3 with its
MTP layer, GLM-5.3-Flash, GLM-5.4 with its MTP layer: 41 positions read in passes of 7 so that
a pool is incomplete, written, read into a fresh session; the logits of passes of 1 and 7
tokens after it, of a pass after going back, and the MTP layer's draft logits are the
original's bit for bit; another model's session refuses the file),
`flash_restored_session_takes_checkpoints` (a restored GLM-5.3-Flash session takes a checkpoint
and goes back to it as the original does), `engine::tests::glm_prompt_cache_and_sessions_restore`
(through the engine: the reply from the prompt cache in a new engine, all of the prompt but its
last token restored, is the first engine's and that of an engine without a cache, the next turn
too; `save_session` after a turn and `load_session` in another engine give the same next
reply) and `drafts_prompt_cache_restores`, which now runs GLM-5.4 with a DFlash-2 draft
(restored, the same reply, drafts made). On the real weights of GLM-5.4's MXFP8 release
([The real weights](#the-real-weights-1)) each run stored its conversation in the prompt cache
(in 7 to 20 ms); restoring one there was not measured.

## Checkpoints

- The safetensors releases (zai-org/GLM-5.3-Flash and nex-agi/Nex-N2.6, 328 GB; zai-org/GLM-5.3,
  756 GB): FP8 block-quantized matrices (`weight_scale_inv`, 128 x 128 blocks) used as stored,
  bf16 for the rest, one module per expert. `save_pretrained` writes the same names.
- llama.cpp GGUF files, split or not: `glm5-next` (ggml-org/GLM-5.3-Flash-GGUF,
  unsloth/GLM-5.3-Flash-GGUF, bartowski/GLM-5.3-Flash-BF16-GGUF) and `glm-dsa`
  (unsloth/GLM-5.3-GGUF, Scantist/GLM-5.3-SLIM-GGUF). The tensors are named onto the release's
  (`glm5::gguf_name`); `ssm_a` holds `-exp(A_log)` and `kv_b_proj` comes split per head into
  `attn_k_b` (the key rows transposed) and `attn_v_b`, which is the absorbed form the attention
  wants. An MTP block stored after the model's (unsloth) is skipped. The `glm4` pre-tokenizer is
  the Llama 3 split.

A checkpoint larger than 60% of RAM streams by default with a page-cache budget of 70% of RAM, as
Mistral Large 4 does (`--no-stream` for plain demand paging); see
[Streaming weights from flash](streaming.md#streaming-weights-from-flash-models-larger-than-ram).
The loader reports the bytes a decoded token reads: 9.0 GB for GLM-5.3-Flash UD-Q2_K_XL, 13.9 GB
for Q4_K (most of it the KDA and MLA projections, Q8_0 in those files), 22.2 GB for the FP8
release, 21.2 GB for GLM-5.3-SLIM UD-IQ2_M.

On a 64-core x86 machine with 125 GB of RAM (CPU only, the 109 GB UD-Q2_K_XL streamed with an 87
GB page cache): 2.0 to 2.6 tokens/s decoding once the routed experts are cached, 2 tokens/s for
a 22-token prompt and 6.2 for a 352-token one (the tools turn); llama.cpp on the same file and
machine decodes at 1.9 to 2.7 tokens/s (32 threads).

Prompt lookup (on by default elsewhere) is off for GLM-5.3-Flash: it verifies a draft in one
pass and rolls back what the model refutes, and the KDA state cannot go back.

## Across two machines

A checkpoint larger than one machine's memory can be held by two: the engine option
`split=HOST:PORT` loads the embeddings and the first layers and leaves the rest to an `oxinfer
split-worker` on the other machine ([Two machines](cluster.md#a-split-model-by-hand-one-model-two-machines)).
What crosses the cut is the residual stream, four hyper-connection copies of each token for
GLM-5.3-Flash (64 KB); the KDA states, the latent caches and the indexer's pools stay with their
layers, and the indexer's choice crosses only where a layer without an indexer follows the cut
(GLM-5.3; never in GLM-5.3-Flash's published layers). The cut is chosen by bytes: layer 24 of 45
for ggml-org's Q4_K (91.2 and 90.2 GB), which two machines of 121 GB hold. On the tiny models
(`bf16`: none of them quantized) the split model's logits are the whole model's bit for bit; on
the real weights, two Sparks decode 7.1 tokens/s where one streaming does 1.3 to 2.2, with the
same reply tokens and the same log-probabilities of the five most likely tokens at each, to the
bit, over five replies (see there; whole rows of logits were not compared). A reply is
reproduced on another day only with the same system prompt: the engine's default one says the
date.

```sh
./target/release/oxinfer --model unsloth/GLM-5.3-Flash-GGUF:UD-Q2_K_XL -p "Why is the sky blue?"
./target/release/oxinfer --model unsloth/GLM-5.3-Flash-GGUF:UD-Q2_K_XL --think -p "How many primes are there below 100?"
./target/release/oxinfer --model unsloth/GLM-5.3-Flash-GGUF:UD-Q2_K_XL --tools -p "Use the calculator: 1234.5 * 6789 - 2^20"
```

## Chat format

The three repos' templates give the same text. A conversation is `[gMASK]<sop>`, a system turn
with the reasoning effort (`<|system|>Reasoning Effort: Max`, the template's default), the tools
in a system turn of their own, then `<|system|>`, `<|user|>`, `<|assistant|>` and
`<|observation|>` turns with nothing between them. A reply ends on the next role token:
`<|user|>`, or `<|observation|>` after tool calls. The template always opens the reply with
`<think>`: `--think` leaves it open (the reasoning is shown dimmed), without it the block is
closed at once (`<think></think>`), which is how the template renders a past reply that has no
reasoning. Tools are declared as JSON lines inside `<tools>` and called with
`<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>` (strings bare, other
values as JSON; a parameter declared as a string stays the string the model wrote), the results
returned as `<tool_response>` blocks of one `<|observation|>` turn.

The template's `reasoning_effort` (Low / High instead of Max) and `clear_thinking` variables are
not exposed.

[Runtime interventions](interventions.md#runtime-interventions-neuron-edits-steering-abliteration-sae-features)
work as for DeepSeek V4: with hyper-connections the residual at a point is the mean of the
copies, hooks read the mean and write to every copy; neurons are the input of `down_proj` of the
dense MLPs, the shared expert and the routed experts. Checked without a reference only (a
steered point changes the logits the same way however the tokens are split into passes).

## Agreement

transformers 5.23 in float32 (CPU, eager attention), on tiny random checkpoints with every
feature on (`tools/glm5_tiny.py`, compared by `examples/glm5_check.rs`): for GLM-5.3-Flash 11
layers with KDA and MLA layers, a "shared" indexer layer, dense and MoE layers, 4 copies, a
SwiGLU clamp of 0.6 so that it clamps, and an `index_topk` of 8 so that almost every query is
sparse; for GLM-5.3 6 layers, two of them shared, RoPE, `index_topk` 24.

| check (bf16-representable weights) | prefill: max logit diff / mean KL | 16 greedy decode steps |
|---|---|---|
| GLM-5.3-Flash, 150 tokens | 9.8e-5 / 2.0e-11 (150/150 top-1) | 3.3e-5 / 1.3e-11 (16/16) |
| 150 tokens in passes of 1, 7, 64 | 9.2e-5, 9.2e-5, 9.8e-5 | 3.3e-5 |
| 600 tokens | 1.7e-4 / 2.5e-11 (600/600) | 3.0e-5 |
| pools of 2, `index_topk` 16 | 1.9e-4 / 3.6e-11 (150/150) | 1.6e-5 |
| the same checkpoints as GGUF (`tools/glm5_gguf.py`) | 9.0e-5 (150 tokens), 1.8e-4 (600) | 3.2e-5, 3.4e-5 |
| GLM-5.3, 150 tokens | 3.3e-6 / 1.3e-13 (150/150) | 2.3e-6 / 1.1e-13 (16/16) |
| 150 tokens in passes of 1, 7, 64 | 2.7e-6, 2.7e-6, 3.3e-6 | 2.4e-6 |
| 600 tokens, `index_topk` 64 | 5.4e-6 / 1.7e-13 (600/600) | 2.9e-6 |
| the same checkpoints as GGUF | 3.3e-6, 5.4e-6 | 2.3e-6, 2.9e-6 |
| GLM-5.3's MTP layer at each of 150 positions (`glm5_tiny.py --arch dsa --mtp`: vLLM's DeepSeek-V3.2 predictor run from transformers' GLM-5.3 modules, its own indexer sparse) | 2.1e-6 / 8.8e-14 (whole); 2.2e-6 / 8.6e-14 (by 7 and by 1); 150/150 | |

The greedy tokens are the reference's at every step. That the indexer matters in these
checkpoints: the same weights against a reference with `index_topk` 4096 (dense attention) differ
by 2.0 (GLM-5.3-Flash, 59/150 top-1) and 3.3 (GLM-5.3, 44/150). GLM-5.3-Flash's differences are
larger than GLM-5.3's and grow in its KDA layers (`glm5_check --layers` compares the residual
stream after each layer): the reference runs a prompt through the chunked form of the recurrence
(64 tokens at a time, a triangular solve per chunk) and oxinfer token by token, the same
arithmetic in another order.

llama.cpp (master, commit 9daa0aa, CPU) reads the tiny GLM-5.3-Flash GGUF files too, which makes
`tools/glm5_gguf.py`'s layout the published one: with dense attention (`index_topk` 4096) its
logits are within 1.5e-4 of transformers' over a 150-token prompt's last position and 16 greedy
steps (17/17 top-1). With a sparse indexer (`index_topk` 8) it runs the indexer but does not
follow the reference: 6.4e-2 at the prompt's last position and 6/17 top-1 over the greedy steps,
where oxinfer is within 1e-4 with the reference's tokens. The real model's `index_topk` of 2048
keeps contexts below about 2050 tokens dense. (llama.cpp did not create a context for the tiny
GLM-5.3 GGUF, so that pair was not compared.)

The command line end to end, on a tiny random GLM-5.3-Flash with the release's tokenizer and
chat template (`glm5_tiny.py --tokenizer DIR --chat CONVERSATION.json`): the prompt text is the
template's (system and user turn, thinking), its 28 tokens give last-token logits within 1.4e-5
of the reference's, and 16 greedy tokens decode to the same text; the same model as a GGUF with a
published file's tokenizer metadata gives the same prompt, 1.3e-5 and the same text. The
template's renderings with tools, tool calls and results, and a second turn are unit tests
(`chat::tests::glm_matches_template`).

### The real weights

unsloth/GLM-5.3-Flash-GGUF UD-Q2_K_XL (109 GB; Q8_0, Q5_K, Q6_K, IQ2_XS, IQ3_XXS tensors) runs:
greedy answers are coherent with and without thinking ("The sky is blue because of a phenomenon
called **Rayleigh scattering**. ..."), and `--tools` makes the calculator call
(`calculate({"expression":"1234.5 * 6789 - 2^20"})`), reads the result from the
`<|observation|>` turn and answers 7,332,444.5.

Against llama.cpp (master, commit 9daa0aa, CPU) on the same file, a 22-token prompt and its 24
greedy tokens fed to both (`tools/llama_logits_dump.cpp`, `glm5_check --dump`):

| 25 positions | same top-1 | KL: mean / median / max |
|---|---|---|
| oxinfer, one token per pass, vs llama.cpp | 24 | 9.7e-3 / 8.0e-4 / 6.6e-2 |
| oxinfer, one 46-token pass, vs llama.cpp | 24 | 8.2e-3 / 1.2e-3 / 6.6e-2 |
| oxinfer's two ways against each other | 25 | 4.9e-3 / 2.1e-3 / 3.1e-2 |

This is looser than the other large models' agreement with llama.cpp (1e-4 to 3e-3), and the
one disagreement is the first generated token, where three candidates are close ("The" 0.41, "A"
0.39 here; "A" 0.55, "The" 0.30 in llama.cpp), so the two greedy replies differ from their first
word ("The user is asking a simple, classic science question ..." / "A simple factual question.
Be brief as instructed."). oxinfer's one-token kernels and its multi-token ones differ from each
other by about as much as either differs from llama.cpp, so the gap is the size of the kernels'
own rounding on this file (2- and 3-bit experts under 45 layers of hyper-connection mixing), but
which side is closer to the float model was not measured: no float reference of the real
weights fits this machine.

Of the other published files only the headers were read (metadata and tensor tables, with a hole
in place of the data): ggml-org's Q4_K (2 files, 181 GB), unsloth's UD-Q4_K_XL (6 files, 200 GB,
with its MTP block), Scantist's GLM-5.3-SLIM UD-IQ2_M (6 files, 180 GB) and the FP8 safetensors
release of GLM-5.3-Flash (62 shards, 328 GB) load, every tensor found with the shape the config
implies, and print the template's prompt. A few small tensors of ggml-org's file were compared by
value with the safetensors release (`A_log`, `dt_bias`, a convolution, the hyper-connection
weights, the indexer's pool bias and norm, the router bias, one head of `kv_b_proj`): identical
in the layouts above. GLM-5.3 itself (`glm-dsa`) was not run with real weights: its smallest
quantization is 180 GB.

## GLM-5.4

zai-org/GLM-5.4 (`glm_loop`, `GlmLoopForConditionalGeneration`; 754B parameters) is GLM-5.3's
decoder run as a loop transformer, with a vision tower and an MTP layer. `glm5.rs` runs it
(`glm_loop.rs`, `glm5_mtp.rs`, `glm_loop_vision.rs`), as transformers' implementation of the
model (the `glm_loop` branch of transformers pull request 52355) and vLLM's (`GlmLoopMTP`) run
it:

- The 78 layers are a prelude of 26, a looped region of 28 run twice and a coda of 24: 106
  layers run per token ("slots"). Every slot has a latent cache of its own.
- Entering cycle `c` the residual stream `x` gives `beta = sigmoid(w_c . rmsnorm(x) + b_c)` per
  token (a norm without weight and with PyTorch's default epsilon for the checkpoint's dtype,
  2^-7 for bf16; the gates are `loop_region_gate_1_{c}` in the releases); leaving it, `x <- x +
  beta (y - x)`.
- The second cycle runs no indexer: each layer attends with the first cycle's top-k choice of
  the same layer over the first cycle's cache of that layer, plus its own keys of the last 128
  positions (the query's included), in one softmax (a position in both is counted twice, as in
  the reference). The coda goes on from the choice the first cycle's last layer left.
- Otherwise GLM-5.3's layers, with three differences: the RMS norms of the query LoRA and of
  the latent use the config's epsilon (1e-5), the indexer rotates its queries and keys with a
  Hadamard transform before the dot products (`normalized_hadamard`: float32 butterflies,
  then the scale; done here as there), and the rotary positions are MRoPE (sections 8, 12, 12 of
  the 32 pairs, the axes taken in turn: time, height, width, ...), which for text are plain
  positions.
- Images (`model.visual.*`, 24 blocks of 1024): GLM-OCR's tower (RMS norms, q / k norms per
  head, 2-D rotary positions, biased SwiGLU, a 2 x 2 `Conv2d` downsample) and a merger to
  6144. The image processor (`Glm5NextImageProcessor`) scales the picture without stretching
  it into a canvas of whole 28-pixel cells for 16 to 8000 tokens, the rest black; each 2 x 2
  block of patches is a token, written `<|begin_of_image|>`, `<|image|>` per token,
  `<|end_of_image|>`, and placed with MRoPE (the text after an image goes on from `max(rows,
  columns)` positions later). The loop's window counts sequence positions.
- The MTP layer (`layers.78`, with an indexer of its own), with `mtp=1`: vLLM's DeepSeek-V3.2
  predictor (`eh_proj([enorm(embed(next token)), hnorm(final-normed hidden state)])`, the
  embedding zeroed at position 0, a decoder layer, `shared_head.norm`, the model's LM head),
  drafting 3 tokens a round; draft steps after the first reuse the first one's top-k
  (`index_share_for_mtp_iteration`). The same code runs GLM-5.3's MTP layer (`layers.{n}` of
  a `glm_moe_dsa` checkpoint; see [Agreement](#agreement)).

The chat template is GLM-5.3's with images (`<|begin_of_image|><|image|><|end_of_image|>` for
an image item) and the same tool calls: the template diff (`tools/chat_template_diff.py`)
renders GLM-5.4's conversations, images included, as it renders GLM-5.3's. Videos: frames
sampled at 2 a second (`Glm5NextVideoProcessor.sample_frames`: one at each half second, spread
evenly when there are too few or too many, an even count), one canvas for the clip, each pair
of frames a temporal patch written as an image followed by its first frame's time (`0.5
seconds`), the whole between `<|begin_of_video|>` and `<|end_of_video|>`. llama.cpp has no
`glm_loop` architecture, so there is no GGUF.

### Checkpoints

| repository | experts | other matrices | size | here |
|---|---|---|---|---|
| zai-org/GLM-5.4 | MXFP8 (E4M3, an E8M0 scale per 32) | MXFP8, `kv_b_proj` read back as bf16 | 780 GB | runs, streamed on a DGX Spark ([The real weights](#the-real-weights-1)): 56.9 GB read per decoded token, 6.2 GB resident at load |
| zai-org/GLM-5.4-BF16 | bf16 | bf16 | 1508 GB | loads from its headers: 108.8 GB a token, 3.1 GB at load |
| RadixArk/GLM-5.4-INT8 | int8 rows, an F32 scale per row (compressed-tensors) | the same | 758 GB | loads from its headers: 56.9 GB a token, 7.4 GB at load; activations stay float (the release's W8A8 quantizes them per token) |
| RadixArk/GLM-5.4-MXFP4-FP8 | MXFP4 codes in a U8 `.weight` | FP8 with a scale per row | 412 GB | loads from its headers: 42.3 GB a token, 4.5 GB at load (3.0 GB anonymous); experts repacked when routed to (below) |
| RadixArk/GLM-5.4-NVFP4 | NVFP4 (ModelOpt) | bf16 | 466 GB | loads from its headers: 64.0 GB a token, 4.4 GB at load (2.9 GB anonymous); the same |

RadixArk's 4-bit releases store an expert's codes and scales apart (`.weight`, `.weight_scale`),
and the kernels read ggml's MXFP4 and NVFP4 blocks, which interleave them. Repacked at the load
the experts were a copy of the release in anonymous memory (390 and 408 GB), which no streaming
reads in place: the NVFP4 release loaded from its headers grew to 109 GB and ran a machine out
of memory. Each layer's experts are now views of a reservation of address space
(`glm_loop_lazy.rs`; `MAP_NORESERVE`, nothing committed until written). A pass names the
experts it routes to before it reads them; those not repacked yet are read (by the weight
streamer, whose on-demand parts are then the stored codes and scales) and repacked into their
place across the threads, the same bytes the load's repacking gives, and the least recently
used experts that no pass holds give their memory back (`MADV_DONTNEED`) while the pool is over
its capacity: none when every expert fits in half the memory, else the larger of two layers'
experts and an eighth of the memory (`OXINFER_REPACK_CACHE_GB` sets it; `OXINFER_LAZY_EXPERTS=0`
repacks at the load, as before). A tiny GLM-5.4 with MXFP4 and with NVFP4 experts gives the
logits of the load's repacking bit for bit (a prompt whole and token by token, greedy steps, MTP
drafts), also with a capacity of one byte (every expert given back and repacked again) and
streamed (`glm5::tests::fp4_experts_repacked_when_routed_match_the_load`).

Measured on a DGX Spark (GB10, 121 GB) from the releases' sparse header files (`tools/ergo_headers.py`:
the experts' bytes read as zeros, so the zeroed routers send every token to the same 8 experts a
layer), under a guard of the process's anonymous and whole resident sets
(`examples/glm5_check.rs --steps 8`, CPU, `--stream 16`: a 16 GB page-cache budget):

| release | load, repacked at the load | load, repacked when routed | 16-token prompt + 8 steps, streamed |
|---|---|---|---|
| MXFP4-FP8 | killed by the guard at 24 GB after 14 s (on its way to 390 GB) | 4.5 GB in all, 3.0 GB anonymous | 14.9 GB anonymous at most (12.2 GB of experts, capacity 16.3 GB), 33.0 GB with the mapped file pages |
| NVFP4 | killed at 24 GB anonymous, 49.5 GB in all | 4.4 GB in all, 2.9 GB anonymous | 15.4 GB anonymous at most (12.7 GB of experts), 33.0 GB in all |

A 256-token prompt of the MXFP4 release with the CUDA backend: 44.4 s, 15.0 GB anonymous at
most. With a capacity of two layers (10.3 GB, the first default), under the 12.2 GB a token
routes to, the least recently used rule kept none of a token's experts for the next: 608
repacked a token and 4.33 s a token, against 1.12 s with the capacity of an eighth of the memory.
The decoder's numbers on these releases' real weights were not measured (they were not
downloaded).

A model split across two machines (`split=HOST:PORT`) is cut before or after the looped region,
never inside it: the planner (`split::balanced_cut`, and `split::share_cut` for the cluster's
shares) counts each looped layer's bytes once per cycle as the work of a token and takes the
allowed cut whose larger side does the least, so with layers of one size it cuts at 26 of 78
(26 slots on the front, 80 on the worker; by bytes alone the cut would be layer 39, inside
the loop). `--from` inside the region is refused. A split model takes no images, no MTP layer
and no draft.

The CLI runs GLM checkpoints through the engine (its session path, as the other families):
`oxinfer --model DIR --mtp` drafts with the MTP layer and `--image FILE` / `--video FILE` take
GLM-5.4's tower (until December 24 the CLI had a text loop of its own for GLM, which refused
both; `--prompt-cache none` still takes it, except with `--mtp` or attachments). Images went
to Qwen's tower loader before GLM-5.4's, whose `vision_config` it refused ("vision hidden_act
silu is not supported"), so images failed in the engine and the server too until then.

A cluster's placement (`server/cluster/place.rs`) counts the same work since December 24: for
a GLM-5.4 checkpoint whose files are on the member that ranks (`place::layer_work`), a token's
time is per layer slot, its bytes read per token, where they are guessed from the size, times
the work over the bytes held (106 / 78 = 1.36 for equal layers, less with the embeddings and
the head, which run once), the layers' fixed cost counted 106 times, not 78 (the catalog's 56.9 GB a token, the
loader's figure, already counts the slots), and a split's share is of that work, at the cut
`split::share_cut` makes from it, each member holding the bytes of its side. Before, a split
was estimated at half the bytes on each side (a cut inside the loop) and a token at the bytes
held. On 150 GB of equal layers across two members of 100 GB, it now estimates the cut at
layer 26 (51 GB and a quarter of the work on the front, 99 GB on the worker) and 0.74 times
the speed the bytes held gave (0.37 tokens/s against 0.50 on CPU members) (`place_tests` `a_loop_model_counts_its_layer_slots`).
A member that has the files says that work to the others with the model's row (`layer_work` of
its `models[]` and `disk[]`: [Where a model goes](cluster.md#where-a-model-goes)), so a member
without them (the order of the members for a request, the models panel, copies and moves of a
loaded model) estimates it the same (`a_loop_models_layer_work_is_said_to_the_members`). A
cluster in which no member says it (none has the files, or those that do are of an older
release) counts it from the catalog, which carries GLM-5.4's `config.json`: each layer's
parameters by the loader's tensor list (`glm5::weight_params`, which gives
`glm5::weight_bytes` of the tiny checkpoints at four bytes a parameter), times the release's
bytes per parameter (its download over 754B). For the MXFP8 release that is 10.2 GB a MoE
layer, 0.41 GB each of the 3 dense ones, 1.0 GB the embeddings and the head each, 769 GB held
and 1055 GB of work a token (1.37 times: the dense layers are small), and the planner's cut
(`split::balanced_cut`) after the loop, at 54 (26 layers and the loop's 56 slots do a little
less than the 80 slots after 26; with layers of one size it is 26). One bytes-per-parameter
figure is exact for the bf16 release and close for the 8-bit ones; for the 4-bit ones, whose
experts are smaller than their other matrices, it makes the dense layers too small and the
MoE layers a little too large (not measured: their headers are not on any member here).
The catalog's layer count of the five releases is the 106 slots (it was 78, the layers' fixed
cost counted once each, against Inkling-2's 48 slots), and the two 4-bit releases have their
bytes per token from the loader (42.3 and 64.0 GB; they had none, so a tenth of their size,
as bf16, was guessed). Since December 24 too.

### The DFlash-2 draft

Inferact/GLM-5.4-DFlash2 (`DFlash2DraftModel` of vLLM's Speculators, 3.8 GB of bf16, trained
on zai-org/GLM-5.4-OPD-MXFP8) drafts for GLM-5.4: `--draft Inferact/GLM-5.4-DFlash2`
(`draft=` in the engine and the server), or `--draft auto` / `draft=auto` for the zai-org and
RadixArk releases; it is never used unasked. `dspark.rs` runs it as it runs Muse Glimmer's
DFlash-2 drafters: five Qwen3-style layers of 6144 (96 heads of 64 on 12 key / value heads,
a sliding window of 2048, not causal within a block) over the target's residual stream
entering slots 82, 88, 94 and 100 and before the final norm (106). Those are slots, the looped
layers counted once per cycle (Speculators captures a loop model by its
`total_num_hidden_layers`), all five in the coda, after the second cycle's damp gate. A block
is the last token and 7 masks; each mask row keeps the 16 tokens its logits rank first and
scores them with the token chosen before it (DFlash-2's selector). The model verifies a block in
one pass and keeps the drafts it would have chosen itself: greedy output is plain decoding's,
each verified row with the one-token step's bits (GLM has no decode plan on a device: its steps
and its passes are the CPU's), and sampled output is plain sampling's for the same seed. The
same draft code takes a GLM-5.3 draft (none is published); not GLM-5.3-Flash, whose KDA layers
cannot go back over a rejected draft, nor a split model, nor with the MTP layer (one or the
other).

Against Speculators' own modules (`DFlash2Backbone`, `CandidateSelector`;
`tools/glm_loop_dflash2_tiny.py`), on tiny random drafts in the release's layout (two layers
of 64, blocks of 8, `selector_top_k` 4) over the tiny GLM-5.4 checkpoints below, the target's
streams captured in transformers by hooks on its decoder layers (`glm5_check --draft`):

| case | target features | each row's candidates | selector scores | the 7 greedy drafts |
|---|---|---|---|---|
| streams of slots 2, 5, 8, 10 of 10; window 32; anchor at 150 | 3.2e-6 | 7/7 the same | 5.0e-6 | the same |
| the same, anchor at 20 (all of the context in the window) | 2.5e-6 | 7/7 | 6.2e-6 | the same |
| 3 cycles: slots 2, 5, 8, 11, 13 of 13; window 64 | 3.5e-6 | 7/7 | 4.1e-6 | the same |

The released draft itself (`dspark_check zai-org/GLM-5.4 Inferact/GLM-5.4-DFlash2 --load`, the
model's `config.json` alone): every one of its 81 tensors is read with the shape the configs
imply (5 layers of 6144, 12 key / value heads of 64, a window of 2048, blocks of 8, mask token
154856, the streams of slots 82, 88, 94, 100 and 106 of 106); a draft pass reads 3.49 GB.

Not measured: acceptance and speed on the real weights (the draft was not fetched for the run of
the MXFP8 release, [The real weights](#the-real-weights-1)).

### Agreement

transformers (the pull request's branch, 5.28.0.dev0) in float32 on CPU, eager attention, on
tiny random checkpoints (`tools/glm_loop_tiny.py`, compared by `examples/glm5_check.rs`): 7
layers of 64 (a prelude of 2, 3 looped layers, a coda of 2), "full" and "shared" indexers in
every region, a dense layer and MoE layers, damp gates of random weights, a window of 8 and an
`index_topk` of 24 (so most queries are sparse), bf16-representable weights.

| check | max logit diff / mean KL | top-1 |
|---|---|---|
| 150 tokens, 2 cycles, one pass | 4.3e-6 / 2.0e-13 | 150/150 |
| the same in passes of 1, 7, 64 | 5.2e-6, 5.2e-6, 4.3e-6 | 150/150 |
| 16 greedy decode steps | 4.9e-6 | 16/16, the reference's tokens |
| 3 cycles, a window of 16, `index_topk` 12 | 3.9e-6 to 5.0e-6 (passes of 150, 1, 7); decode 2.9e-6 to 3.0e-6 | 150/150, 16/16 |
| 600 tokens, a window of 128, `index_topk` 64 | 8.2e-6 to 9.6e-6 (passes of 600, 1, 64); decode 4.0e-6 to 5.5e-6 | 600/600, 16/16 |
| the MTP layer at each of 150 positions (the predictor run from transformers' modules) | 3.7e-6 / 1.2e-13 (whole), 3.9e-6 (by 7) | 150/150 |
| an image (77 x 100 scaled up to a 112 x 140 canvas, 20 tokens) in a 62-token prompt | pixels identical; features 1.9e-6 (rms 0.27); logits 1.9e-5 / 9.6e-13 (whole and by 7) | 62/62 |
| a 517 x 300 image scaled down to 40 tokens, 82-token prompt | pixels identical; features 1.7e-6; logits 1.2e-5 / 5.9e-13 | 82/82 |
| an 11-frame clip at 4 fps (frames 0, 1, 3, 4, 6, 6 sampled, 3 pairs of 6 x 8 patches) in a 70-token prompt | the same frames; pixels identical; features 2.0e-6; logits 1.1e-5 / 7.1e-13 | 70/70 |

With 8 indexer heads instead of 16, the 600-token check diverged (0.77 at worst, 597/600): some
queries had fewer than 64 keys of positive score and several of score exactly 0 (all heads
negative), which `torch.topk` orders among themselves as it likes and oxinfer by position. The
real model's 32 heads and top 2048 make such ties unlikely.

The indexer's Hadamard rotation changes the scores by rounding only, so it matters where two
scores are within rounding of each other at the edge of a top-k. On these checkpoints
(transformers in float32) the reference's own top-k sets are the same with and without it (0 of
450, 450 and 1800 query rows of its indexers differ, for the 150-token, 3-cycle and 600-token
checks), and oxinfer's logits with and without it are the same to the digits of the table: the
selections it makes do not change either. (The 600-token checkpoint as regenerated on December 24,
from the same script with another transformers build, has a tie at exactly 0, at query 614,
all heads negative: the 15th greedy step departs from the reference, 2.7 and 15/16, with and
without the rotation, while its prefill in passes of 600, 1 and 7 stays within 6.7e-6, 600/600.)

The vision tower on its real weights (`tools/glm_loop_vision_real.py` fetches the 1.3 GB of
`model.visual.*` from zai-org/GLM-5.4-BF16, `examples/glm_loop_vision_check.rs`): a 500 x 333
picture, 24 x 36 patches, 216 tokens: pixels identical to the processor's, features within a
relative L2 of 2.6e-5 of transformers' (max 1.6e-4 for values of rms 0.131), 0.59 s on 64 x86
cores.

Unit tests (`glm5::tests`): a tiny loop with an MTP layer gives the same logits in passes of 1,
5 and 23 tokens, greedy decoding through 3-token MTP drafts gives the plain greedy tokens, and a
session that verified drafts and went back drafts as a fresh one; a split loop model matches
the whole one bit for bit. GLM-5.3's MTP rounds give the plain greedy tokens
(`glm5::mtp::tests`). With a DFlash-2 draft (`dspark::tests::glm_dflash2_matches_plain_decoding`,
GLM-5.3 and GLM-5.4): a verification pass of 8 tokens gives each row the one-token step's
logits bit for bit, again after going back over 5 of them, and greedy decoding through blocks
of 7 and of 3 drafts gives the plain greedy tokens; in the engine
(`engine::tests::drafts_reuse_the_previous_prompt`, `drafts_keep_a_seeds_tokens`) a tiny GLM-5.4
with its draft gives the replies, greedy and sampled, of the engine without it, and reuses the
cache of a previous turn as it does. A tiny GLM-5.4 joins the device products checks: on a DGX Spark (CUDA, sm_121)
`tests/cuda_products_check.rs` keeps the device for bf16, `q8` and `q4` (0.00000 nats from the
CPU's) and catches a device made to compute wrong (10 to 13 nats) at the load; its reply does
not depend on the thread count (`tests/thread_count_bits.rs`). On the Mac Studio (M3 Ultra,
Metal) `tests/metal_products_check.rs` (`OXINFER_TEST_FAMILY=glm54`) keeps the device for bf16,
`q8` and `q4` (0.00000 nats from the CPU's in the 128-token prompt pass the device computes) and
catches a wrong device at the load (13.39, 13.39 and 10.19 nats), whose model then computes
the CPU's logits bit for bit.

### The real weights

zai-org/GLM-5.4 (the MXFP8 release: 284 files, 780 GB, every file checked against its LFS
sha256) ran on a DGX Spark (GB10, 20 Arm cores, 121 GB of unified memory, the weights on its
NVMe), streamed (`--stream`, greedy: `--temp 0 --no-draft --no-lookup`), each run under a guard
of its anonymous and whole resident sets, in December 2026. The CPU runs of December 25 are of
a build of December 24 with `--cache-budget-gb 60`; the others (December 26) of a build of
master at ddda4444 with the MXFP8 fix below and `--cache-budget-gb 40`.

| run | flags | result | prefill | decode | memory at most |
|---|---|---|---|---|---|
| load (`glm5_check - --mmap --cpu`) | | 78 layers, 106 run per token, 56.89 GB read per decoded token, loaded in 5.0 s | | | 6.24 GB resident (4.8 GB anonymous) |
| chat, CPU, build of Dec 24 | `--device cpu`, budget 60 | "The sky appears blue because molecules in the atmosphere scatter shorter (blue) wavelengths of sunlight more strongly than longer (red) wavelengths—a phenomenon called Rayleigh scattering. As sunlight passes through the air, this scattered blue light reaches our eyes from all directions, making the sky look blue." | 76 tokens in 121.2 s (0.63 tokens/s) | 56 in 310.4 s (0.18 tokens/s) | 5.0 GB anonymous, 63.4 GB in all |
| chat, CPU | `--device cpu`, budget 40 | the same first sentence, then "This scattered blue light reaches our eyes from all directions, making the sky look blue during the day." | 76 in 165.2 s (0.46) | 52 in 362.7 s (0.14) | 5.0 GB, 48.5 GB |
| chat, CUDA | `--device auto` (cuda, sm_121), budget 40 | the CPU's reply of the same build, word for word | 76 in 162.1 s (0.47) | 52 in 361.0 s (0.14) | 5.0 GB, 49.3 GB |
| tool call, CPU, build of Dec 24 | `--tools`, budget 60 | `calculate({"expression":"1234.5 * 6789 - 2^20"})` -> 7332444.5, then "1234.5 × 6789 − 2²⁰ = **7,332,444.5**" (correct) | 344 in 212.0 s, then 13 in 41.0 s | 22 in 135.2 s, then 27 in 159.9 s (0.16 / 0.17) | 5.2 GB, 67.0 GB |
| image, CUDA | `--image` of a 504 x 336 photograph of a tabby cat on snow (216 image tokens), budget 40 | "A brown tabby cat stands alertly on a snowy surface, its striped tail raised behind it. The cat gazes directly at the camera with yellow-green eyes, its fur contrasting against the white, sunlit snow." (accurate) | 290 in 288.9 s (1.0) | 44 in 307.6 s (0.14) | 5.3 GB, 52.1 GB |
| MTP, CUDA | `--mtp` (3 drafts a round), "Write a short paragraph about the history of the bicycle.", budget 40 | a coherent, factual paragraph (Drais' 1817 running machine, the 1860s velocipede, the penny-farthing, Starley's 1885 Rover, Dunlop's 1888 tire); 59 forwards for 160 tokens, 2.71 tokens a forward, drafts accepted 100 / 175 = 57% | 76 in 166.6 s (0.46) | 160 in 1070.5 s (0.15) | 5.1 GB, 54.6 GB |

The CUDA runs compute what the CPU runs do: GLM has no decode plan on a device, and CUDA has
no kernels for MXFP8's block-scaled FP8 matrices, so the matrices stay on the CPU (the speeds
are the CPU's and the replies the same). With MTP each forward checks 4 tokens and reads the
experts they route to, so 2.71 tokens a forward gave about the plain speed (0.15 against 0.14
tokens/s): the decode is bound by reading the routed experts from storage.

Perplexity (`glm5_check w - --stream GB --ppl ppl.txt 1024 2`: 2 chunks of 1024 tokens, the
second half of each scored, teacher-forced) on the start of Project Gutenberg's text of *Pride
and Prejudice* (pg1342; a text the model has very likely memorized, so the number says the
weights and the decoder are right, not how well the model predicts unseen text):

| device | budget | chunk 1 | chunk 2 | both | seconds a chunk |
|---|---|---|---|---|---|
| CPU (build of Dec 24) | 60 | 1.0992 | 1.0430 | 1.0707 | 361.4, 364.2 |
| `--device auto` (CUDA) | 40 | 1.0992 | 1.0430 | 1.0707 | 368.2, 370.1 |

The GPU legs first failed: on CUDA every MXFP8 matrix's E8M0 scale bytes were expanded into an
f32 copy at load (CUDA's kernels took f32 scales, but have none for these matrices), about 94
GB of anonymous memory for this release on top of its streamed weights. The load grew at about
1.6 GB/s until the guard ended it (41 GB anonymous with a budget of 60; 61 and 73 GB with a
budget of 40 and higher caps). Since December 26 the bytes stay mapped from the file on every
backend (`ggml::e8m0_in_place`; `OXINFER_MXFP8_SCALES=f32` still expands them), and Inkling-2's
CUDA upload, the one device path that reads such matrices, expands the bytes of each matrix it
copies (`inkling::cuda::tests::e8m0_bytes_upload_as_their_f32_expansion`). The same load then
stays at 5.0 GB anonymous.

Not run on the real weights: the BF16, INT8 and 4-bit releases, video, the DFlash-2 draft, a
split across two machines, and the CUDA speed of the release with device kernels for its
format (there are none).
