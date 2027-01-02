# Inkling-2 Small

`thinkingmachines/Inkling-2-Small` and `thinkingmachines/Inkling-2-Small-MXFP8` (`inkling2`,
`Inkling2ForConditionalGeneration`; 594B parameters of which 17B per token, 48 layers of 4608,
384 experts of which 8 per token, a 1M-token context, text and images in, text out; 393.5 GB with
NVFP4 experts, 622.8 GB with MXFP8 experts) run on `src/inkling.rs` (the decoder) and
`src/inkling_vision.rs` (the vision tower).

**Small's own weights were never run.** Neither release fits the 100 GB this work could
download, and neither does any GGUF conversion (the smallest, UD-IQ1_S of
`unsloth/Inkling-2-Small-GGUF`, is 172 GB). The decoder was measured on tiny random checkpoints
against transformers, the loader on the headers of both releases, the reading of the NVFP4
experts on a few real ones, the tokenizer and the chat template on the released files. The
vision tower (0.66 GB) was run on the real weights. Since then [Inkling-2 Mini](#inkling-2-mini),
the same decoder with a loop around its middle layers, its experts in the same NVFP4 and MXFP8
forms and the same tokenizer, ran on its real weights and matches transformers there (max logit
diff 1.4e-4): no fault of the shared code showed. GGUF files are now read (llama.cpp's
`inkling2` and `inkling2_loop`, unsloth's layouts), though no Small one was tried.

Whether the released model can be run at all depends on the machine: the MXFP8 release keeps
73 GB of scale tables in memory and streams the rest from storage, the NVFP4 release needs
290 GB of memory (see [Checkpoints](#checkpoints)).

```sh
oxinfer --model thinkingmachines/Inkling-2-Small-MXFP8 --prompt "Why is the sky blue?" --think
oxinfer --model thinkingmachines/Inkling-2-Small-MXFP8 --image photo.png --prompt "Describe this image."
```

## Architecture

As transformers' `modeling_inkling2.py` (below). Nothing in it is a standard pre-norm decoder
layer:

- **No positions in the stream.** The token embedding goes through an RMS norm; there is no
  position embedding and no rotary embedding. Attention gets its positions from a relative bias
  and from short causal convolutions.
- **Attention** is grouped-query (48 heads of 128 on 8 key/value heads) with a softmax, and:
  queries are scaled per channel (a learned `[heads, 128]` table) and then clipped to an L2 norm
  of `qk_l2_clip_threshold` (22.6 = 4 sqrt(32)); keys are clipped to the same norm; values go
  through an RMS norm without a gain. A fourth projection gives each query head a vector of
  `d_rel` (16), scaled and clipped (8) like a query, which mixes a learned bank of 16
  bias-versus-distance profiles (`rel_logits_proj`, `[16, 1024]`) into one bias per backward
  distance below 1024; further back the bias is 0. Each query also has a **sink**: one more
  logit, a projection of the layer input, whose value is zero, so it only takes probability away
  from the keys. The attended values are **gated** per channel by `sigmoid(gate_proj x)` before
  the output projection.
- **Short convolutions** (kernel 4, depthwise, causal, with a skip): on the keys and on the
  values before the clip and the norm, on the attention output and on the MLP output:
  `(conv(x) + x) / sqrt(5)`.
- **Local and global layers.** 40 of the 48 layers (`local_layer_ids`: all but every sixth) use
  sliding-window attention over the last 1024 tokens, and could have their own head counts
  (`swa_*`; the same as the others in this release). The 8 global layers see the whole context.
  There, queries and relative vectors are multiplied by `1 + 0.1 ln(max(1, (pos + 1) / 128000))`
  (nothing below 128000 tokens), and the key / value convolutions add to their learned taps a tap
  per token, key/value head and lag (a projection of the layer input), over `sqrt(9)`.
- **Attention residual.** There is no residual stream across blocks of 6 layers. The input of
  the first layer of each block is kept as a block state. Before its attention, before its MLP,
  and before the final norm, a layer reads a softmax mix of the block states so far and of the
  stream inside the current block: scores are a learned query against the RMS-normed states over
  `sqrt(hidden)`, and the mix is of the normed states. A global layer reads three mixes, one each
  for what its queries, keys and values are projected from, each with its own RMS norm. Inside a
  block the stream is the sum of the layers' outputs; the first layer of a block starts it again
  from its attention output alone.
- **MoE** on every layer, without a shared expert: sigmoid scores, the 8 best of score plus a
  selection bias, their scores renormalized and multiplied by `route_scale` (8). An expert is a
  SwiGLU with soft caps, `4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25)`
  ([ERNIE 5.5](ernie.md)'s SiTU with other constants).
- **Logits**: `30 tanh(l / 30)`, and only the first 200058 of the 201024 rows of the unembedding
  are tokens (`unpadded_vocab_size`). Embedding and unembedding are separate tensors.
- **Vision tower**: a 23-layer pre-norm ViT of 1024 with LayerScale and a class token. An image
  is not resized: it is padded on the right and at the bottom to whole tiles of 40 x 40 pixels,
  and each tile is one token of the language model (a 1024 x 768 picture is 520 tokens). A tile
  is 2 x 2 native patches of 20 pixels, embedded by a linear layer plus a learned position (a
  32 x 32 table resampled bilinearly to the picture's patch grid); axial rotary positions in the
  attention (half of each head turns with the column, half with the row); the four patches of a
  tile, concatenated, go through a two-layer GELU MLP to 4608. The features replace the
  placeholder tokens after the embedding norm.

The **MTP head** (`mtp.safetensors`) runs for Mini as a DSpark draft, see
[Speculative decoding](#speculative-decoding) (Small's head, 3.4 GB, was not tried). The config's
`temporal_patch_size` (video) is unused by transformers too. The reference processor composites
transparent images onto a checkerboard; oxinfer decodes images to RGB first.

The convolutions keep their recent inputs in rings indexed by position and the local layers
keep 64 positions beyond their window, so a session can go back up to 64 positions
(`inkling::ROLLBACK`, what speculative decoding needs). The cache of a local layer holds at most
2112 positions whatever the context length.

**Going further back: prompt checkpoints.** A chat client sends the whole conversation each
turn, with the last reply as returned: without its thinking, which the chat template leaves out
of past turns while the session's cache holds it (and, at the start of the reply, the tokens
the model wrote to open its messages). The tokens then differ from the cache's right after the
previous prompt, too far back for those 64 positions, and the whole conversation used to be
prefilled again every turn (a 7222-token conversation on unsloth's IQ3_XXS: 0 cached tokens and
10 s per turn on Metal). `Engine::chat` now keeps checkpoints of the prompt
(`Inkling2Model::checkpoint`): of the prefix every conversation with the same system prompt and
tools shares, and of each prompt but its last token, the prompt being fed in two or three
parts for it. A checkpoint holds what a session cannot get back by cutting its caches: the
convolutions' last 3 inputs (four rings per cache slot) and the sliding slots' last window of
keys and values (their rings and caches drop older positions); the full-attention slots keep
every position. The next turn goes back to the latest checkpoint within the common prefix
(`Inkling2Model::cut_to`: the full slots cut, the windows and the convolution inputs written
back) and feeds the conversation from there: the previous prompt is reused and only the
reply's visible text and the new message are fed. A session cut back so gives the logits of a
session that ran the same passes up to there, bit for bit (CPU, Metal and CUDA: a device
session's checkpoint is read from its buffers and written back into them, and the session
stays on the device; [on CUDA since December 2026](#checkpoints-on-the-cuda-device)). After a restore
the session goes back up to 64 positions as before, but not before the restored position.

Each checkpoint costs the sliding applications' window: about 650 MB for Mini with f32 caches,
330 MB with f16, 180 MB with q8 (1024 of the 1088 rows of the windows' table below), a
copy of that much memory when taken. `prompt_checkpoints` (engine / C API / per-model server
key, default 2, 0 off) caps them; past the cap the lowest (the shared prefix) and the newest
stay. Sessions with a DSpark or MTP draft (`Lm::Inkling2Dspark`) do not take them yet.

## Checkpoints

The releases' tensor names (`model.llm.*`, `model.visual.*`), which is also what transformers'
`save_pretrained` writes. The routed experts are two tensors per layer, `w13_weight`
(`[384, 4608, 4608]`: gate and up rows interleaved, gate first) and `w2_weight`
(`[384, 4608, 2304]`), in one of three forms:

- **MXFP8** (all 48 layers of the `-MXFP8` release, layers 40-47 of the other): E4M3 bytes with
  an E8M0 exponent byte per 32 values along a row (`*_scale`). Read in place, exponents
  included: the CPU and Metal kernels decode `2^(e - 127)` from the bytes (18 GB for the whole
  model). Under CUDA they are expanded to float32 at load (73 GB), which its kernels read.
- **NVFP4** (layers 0-39 of `Inkling-2-Small`): two E2M1 codes per byte (low nibble first), an
  E4M3 scale per 16 values, and per expert `amax / outer_scale_denominator` (the denominator is
  2688 = 6 x 448). They are repacked at load into ggml's NVFP4 blocks, which takes the experts'
  size in memory (290 GB): this release needs a machine that holds it. On a smaller one the
  MXFP8 release is the one to use (its experts are streamed, see [streaming](streaming.md)).
- bf16 or float32 (what `save_pretrained` writes).

A decoded token reads 23.5 GB of the MXFP8 release (9.4 GB of attention weights, 1.9 GB of
unembedding, 12.2 GB of experts) and 19.0 GB of the NVFP4 one.

`unsloth/Inkling-2-Small-GGUF` (172 GB for UD-IQ1_S to 484 GB) was not tried. GGUF files of the
family are read since Mini (llama.cpp's `inkling2` / `inkling2_loop` names and unsloth's own
layout, its `.scale` tensors being per-expert output factors; see
[Inkling-2 Mini](#inkling-2-mini)); the header seen earlier for Small (`attn_res_score`,
`shortconv_k`, ...) is of an older converter that the current names replaced, and no Small
quantization fits the download budget of this work.

## Chat format

`chat_template.jinja`: a conversation is a sequence of messages, each `<|message_ROLE|>`, an
optional name, a content kind, the content and `<|end_message|>`:

```
<|message_system|><|content_text|>Be brief.<|end_message|>
<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>
<|message_user|><|content_text|>What is the capital of France?<|end_message|>
```

(one line here per message; there is nothing between them). There is no generation prompt: the
model opens its own messages, `<|message_model|><|content_thinking|>...<|end_message|>` then
`<|message_model|><|content_text|>...<|end_message|>`, and ends its turn with
`<|content_model_end_sampling|>`.

- The thinking effort is a system message in front of the first message that is not a system
  one: 0.9 with `--think` (the template's default, "high"), 0 without.
- Tools are declared in a first system message, `<|message_system|>tool_declare<|content_xml|>`
  plus one JSON array with sorted keys and no spaces. A call is a model message named after the
  function, `<|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}`, and a
  result a tool message, `<|message_tool|>NAME<|content_text|>...`. Forced tool calls
  (`tool_choice`) are not available for this format.
- An image is a user message of its own before the text,
  `<|message_user|><|content_image|>` and one `<|unused_200054|>` per tile.
- In a reply, the name in a message header is not shown as text.

The prompts are byte-identical to the template's rendering (system prompt, thinking on and off,
tools, a reply with reasoning, text and two calls, tool results by name and by call id, a
further turn, an image: `chat::tests::inkling_matches_template` and the runs below), and the
tokenizer gives the token ids of the `tokenizers` library on them.

## Reference

The repository has no model code. transformers has the model since 5.24 (unreleased at the time:
`src/transformers/models/inkling2/` on its main branch, with the release's names mapped in
`conversion_mapping.py`); the model card names it among the ways to run the model, next to
SGLang, vLLM and TokenSpeed. `tools/inkling2_tiny.py` runs it in float32 on the CPU with its
eager attention (the only one it has for this model), uncached for the prompt and through its
cache token by token.

Two points were read in a second source. The router's bias is added to the sigmoid scores for
the choice of the experts only, not to the logits: SGLang's `inkling_common/moe.py` does the
same. And transformers cannot load the NVFP4 experts ("Loading pre-quantized NVFP4 checkpoints
is not supported yet"): the layout comes from the headers and from TokenSpeed's description of
it (`runtime/layers/quantization/inkling2.py`), and was checked on the real files, a few
megabytes of them read by HTTP range request:

- for the first two experts of layer 0, the largest `|code * scale|` is exactly 2688, so that
  `amax / 2688` gives back `amax`, and every decoded row has an L2 norm of 1.0000 (the experts'
  rows are unit vectors);
- expert 3 of layer 0, decoded from the NVFP4 release, has a cosine of 0.995 with the same
  expert decoded from the MXFP8 release, for `w13_weight` and for `w2_weight` (the rest is the
  error of 4 bits); with the two codes of a byte in the other order the cosine is 0.000.

So the NVFP4 and the MXFP8 readings of the experts are checked against each other on real
weights, though not against a model output.

## Verification

`tools/inkling2_tiny.py` builds a tiny random checkpoint in the release's layout with every text
feature on: 12 layers of 64 in two blocks of 6 (ten local layers of 4 heads of 8 on 2 key/value
heads with a window of 16, two global layers of 8 heads of 16), a relative extent of 24, log
scaling from position 32 with alpha 0.3, clip thresholds that bite on part of the vectors
(41% of the local queries, 88% of the global ones, 73% of the global keys, 36-40% of the
relative vectors), attention sinks that take 4-17% of the probability, 16 experts of which 4,
soft caps of 0.8 and 1.5 (they change the gate by 47% and `up` by 30% on average), a logit cap
of 3 (14%), an unembedding of 512 rows for 500 tokens, and random values in everything
transformers initializes to 0 or 1 (the residual queries, the clip scales, the learned taps, the
selection bias). `--packed` stores the experts as the releases do (NVFP4 in the first six
layers, MXFP8 in the others) and gives the reference the dequantized values. `--tokenizer` takes
the release's vocabulary (201024 rows) and `--chat` a conversation rendered by the release's
template.

Against transformers (float32; logits of standard deviation 1.7 under the cap of 3):

| Checkpoint, prompt | Pass | Max logit diff | Mean KL | Same top token |
|---|---|---:|---:|---:|
| floats, 150 random tokens | prefill in one pass | 2.2e-4 | 4.6e-11 | 150/150 |
| | prefill in chunks of 7, and one token at a time | 2.5e-4 | 5.4e-11 | 150/150 |
| | 16 greedy steps | 9.6e-5 | 3.8e-11 | 16/16 |
| floats, 700 random tokens | prefill in one pass | 2.4e-4 | 4.8e-11 | 700/700 |
| | prefill in chunks of 7, and one token at a time | 2.7e-4 | 4.6e-11 | 700/700 |
| | 24 greedy steps | 9.0e-5 | 2.6e-11 | 24/24 |
| blocks of 4, kernel 3, window 40, extent 9; 300 tokens | prefill in one pass | 9.4e-4 | 4.6e-10 | 300/300 |
| | prefill in chunks of 7, and one token at a time | 7.1e-4 | 3.2e-10 | 300/300 |
| | 24 greedy steps | 2.7e-4 | 2.5e-10 | 24/24 |
| `--packed` (NVFP4 and MXFP8 experts), 200 tokens | prefill in one pass, in chunks of 7, one token at a time, streamed | 1.3e-4 | 3.5e-11 | 200/200 |
| | 16 greedy steps | 1.3e-4 | 5.7e-11 | 16/16 |
| chat: system prompt, thinking (28 tokens) | prefill in one pass | 1.0e-4 | 2.5e-11 | 28/28 |
| | 16 greedy steps | 1.2e-4 | 2.3e-11 | 16/16 |
| chat: no thinking (14 tokens) | prefill in one pass | 1.7e-4 | 3.5e-11 | 14/14 |
| | 16 greedy steps | 1.3e-4 | 2.0e-11 | 16/16 |
| chat: tools, a reply with two calls, results, a further turn (339 tokens) | prefill in one pass | 3.9e-4 | 4.8e-11 | 339/339 |
| | prefill in chunks of 7, and one token at a time | 3.5e-4 | 4.9e-11 | 339/339 |
| | 16 greedy steps | 3.0e-4 | 1.9e-10 | 16/16 |
| an image of 12 tokens and a text (35 tokens), oxinfer's vision tower | prefill in one pass | 2.6e-4 | 1.2e-10 | 35/35 |
| | 16 greedy steps | 2.8e-4 | 8.6e-11 | 16/16 |

"Greedy steps" feeds the reference's greedy tokens one at a time after the prompt and compares
the logits after each. Decoding greedily on oxinfer's own logits gives the reference's tokens in
every row (16 of 16, or 24 of 24).

```sh
python tools/inkling2_tiny.py tiny [--packed] [--tokenizer REPO --chat CONVERSATION.json | --image FILE.png]
cargo run --release --example inkling2_check -- tiny/model tiny/ref.safetensors [--chunk N] [--image FILE.png] [--stream]
```

The image row runs the prompt the processor builds (12 image tokens for a picture of 130 x 95,
which needs padding on both sides): the tiles are the processor's to 6e-8, the tower's features
transformers' to 3e-8 (for values up to 0.06), and the CLI's prompt, token ids and 16 greedy
tokens are the reference's.

The CLI on the three chat checkpoints gives the template's text (`--print-prompt`), the
`tokenizers` library's ids, and the reference's 16 greedy tokens.

**The real vision tower.** `model.visual.*` is 0.66 GB at the end of the last shard of
`Inkling-2-Small` and was fetched by range request into a checkpoint of its own.
`tools/ref_inkling2_vision.py` runs transformers' `Inkling2VisionModel` and image processor on
it (float32):

| Picture | Tokens | Max feature diff | RMS diff | RMS of the features | Largest feature |
|---|---:|---:|---:|---:|---:|
| 333 x 250 (9 x 7 tiles, padded on both sides) | 63 | 1.0e-5 | 5.7e-7 | 0.151 | 6.44 |

```sh
python tools/ref_inkling2_vision.py DIR picture.png ref.safetensors
cargo run --release --example inkling2_check -- DIR ref.safetensors --image picture.png --vision-only
```

**The releases' headers.** The names and shapes the loaders read, written out from the config,
are exactly the tensors of the tiny checkpoints (338, or 386 packed), of `Inkling-2-Small`
(1770 tensors in 24 shards: 40 layers of NVFP4 experts and 8 of MXFP8) and of
`Inkling-2-Small-MXFP8` (1610 in 48 shards), with none missing and none unread, `mtp.safetensors`
aside. The two configs differ only by `quantization_config`.

What this does not show: that the released weights give sensible text here. A misreading of the
release that transformers shares would not show either, since the reference is transformers'
model and not the SGLang implementation the weights were trained with.

# Inkling-2 Mini

`thinkingmachines/Inkling-2-Mini` (`inkling2_loop`, `Inkling2LoopForConditionalGeneration`;
26.4B parameters of which 3.4B per layer application, 24 layers of 2304, 128 experts of which 8
per token, text and images in, text out; 19.5 GB with NVFP4 / MXFP8 experts) runs on the same
code as Small (`src/inkling.rs`, `src/inkling_vision.rs`), from the release, from llama.cpp's
GGUF files (`ggml-org/Inkling-2-Mini-GGUF`) and from unsloth's (`unsloth/Inkling-2-Mini-GGUF`).

```sh
oxinfer --model thinkingmachines/Inkling-2-Mini --prompt "Why is the sky blue?"
oxinfer --model thinkingmachines/Inkling-2-Mini --image photo.png --prompt "Describe this image."
oxinfer --model ggml-org/Inkling-2-Mini-GGUF:Q8_0 --image photo.png --prompt "Describe this image."
oxinfer --model unsloth/Inkling-2-Mini-GGUF:UD-IQ3_XXS --kv-cache q8 --prompt "..."
```

A GGUF model takes its images from the `mmproj*.gguf` beside it (`mmproj` option). Fetching
`org/repo:QUANT` brings the repository's top-level projector along (`mmproj-BF16.gguf`, else F16,
else F32; about 0.6-1 GB, never the `Old_Support/` copies), unless one is beside the model
already or `mmproj` is `none` or a file. The model
always thinks a little, even at the lowest effort (its card says so); `--think` asks for the
template's default effort (0.9).

## The loop

Layers 6 to 17 (two blocks of the attention residual) run three times, with the same weights:
48 layer applications per token. Each pass after the first starts again from the stream and the
block states that entered layer 6, and each of its layers mixes *messages* from the previous
pass into its inputs:

- the messages of a layer are four reads of the previous pass, made like the attention
  residual's mixes: a learned query (one each for the query, key, value and MLP inputs) against
  the RMS-normed block states the pass made after its first one, and its RMS-normed output;
- a message gate mixes a message `m` into an input `x`: `g = down [rms(x); rms(m)]` (rank 64),
  then `(1 - tanh(forget g)) x + tanh(gain g) m`; on the query, key and value inputs (each from
  the layer's mixes, so a sliding layer's three inputs then differ) before their norms, and on
  the MLP's input before its norm.

Every application has its own attention cache and convolution history: a looped layer keeps
three, one per pass (as in transformers and llama.cpp). The release stores the queries as two
tables (`middle_cycle_cross_pass_queries`: the query and MLP queries of each looped layer,
`..._kv_queries`: the key and value ones) and the gates as `controllers.{attn,k,v,mlp}`.

## Checkpoints

- **The release**: the experts of layers 0-19 in NVFP4 (repacked at load into ggml's NVFP4
  blocks, 4.5 bits a weight; the file's own bytes of them are then given back to the system), of
  layers 20-23 in MXFP8 (read in place), the rest in bf16.
  `mtp.safetensors` (the MTP head) is the drafter of `--mtp`
  ([Speculative decoding](#speculative-decoding)).
- **llama.cpp's `inkling2_loop`** (ggml-org's Q8_0, IQ4_NL, BF16): the tensors renamed back to
  the release's names (`gguf_name`), the relative-bias tables transposed, the experts' gate and up
  rows not interleaved, four message queries per looped layer.
- **unsloth's own layout** (the files at the root of `unsloth/Inkling-2-Mini-GGUF`, architecture
  `inkling2` with `num_loops`): its block count and per-layer arrays cover the 48 applications,
  the message queries are the release's two tables (`loop_res_query`, `loop_kv_res_query`), the
  gates `loop_{attn,k,v,mlp}_{down,forget,gain}`, and the experts of the NVFP4 layers keep their
  per-expert factor beside them (`ffn_*_exps.scale`), applied to the experts' outputs. Its
  `Mainline_Support/` files are the same tensors under llama.cpp's names (read as above; unsloth
  warns that mainline llama.cpp gets them wrong until its PR 32704).
- **mmproj** (`inkling2v`, ggml-org's and unsloth's): the tower under the release's names, its
  patch embedding (a convolution there) laid out again as the release's linear layer.
- **AtomicChat's GGUF files** (`AtomicChat/Inkling-2-Mini-GGUF`, AD-* and plain quants, and
  `AtomicChat/Inkling-2-Mini-Uncensored-GGUF`): llama.cpp's `inkling2_loop` layout, read as
  ggml-org's. Their low-bit experts mix types per layer: AD-IQ2_M has IQ2_XXS gate/up experts
  and IQ4_NL or Q2_0 (ggml type 42, 2-bit codes `-1..2` with an f16 scale per 64) down experts,
  AD-Q4_K Q4_K gate/up and Q5_0 down. Q2_0 has its own SDOT decode kernel and int8 prefill rows
  (it went through the portable per-block decoding before: AD-IQ2_M decoded at 4.8-8.8 tok/s on
  the CPU, 17-21 after, as fast as Q8_0 measured alongside, at a load of 21-35).
- **mlx-lm's MLX checkpoints** (`mlx-community/Inkling-2-Mini-4bit`, mlx-lm's `inkling2`,
  17.3 GB): mlx-lm's names (`model.language_model.*`, `lm_head`, `model.vision_tower.*`) mapped
  back to the release's (`mlx_name`); the attention, embedding and LM head matrices in affine
  4-bit groups of 64 (read as oxinfer's Q4 with MLX offsets), the experts the release's bytes as
  32-bit words (NVFP4 with `global_scale = amax * 6 * 448 / denominator`, MXFP8), read as the
  release's; the message queries of the looped layers in one table. Against mlx-lm itself
  (PR 2086, on the GPU) on four raw-text prompts: mean KL of the next token 2.6e-5 to 1.2e-3,
  the same top 5 (CPU, int8 activations); against the release, as UD-IQ3_XXS is (KL 5e-4 to
  5e-2, same top token). The vision tower (bf16) is read too. oMLX's `oQ4e` files are another
  layout (fused projections) and are not read.

NVFP4 matrices (the release's experts, unsloth's NVFP4 layers) run on the int8 kernels: E2M1
codes through MXFP4's doubled table and the per-16 E4M3 scales halved, so a 16-value group is
one SDOT; the tensor-wide factor (or unsloth's per-expert one) multiplies the sums. Prefill
decodes them for the f32 GEMM.

## Verification

**Real weights against transformers.** `tools/ref_inkling2_mini.py` runs transformers'
`Inkling2LoopForConditionalGeneration` (main, 5.24.0.dev0) in float32 on the release, its experts
kept exactly as stored: transformers dequantizes them on load into the model's dtype; the script
keeps them in bfloat16 without their per-expert factor (E2M1 code times E4M3 scale, and E4M3
value times a power of two, are exact in bfloat16) and applies the factor, read from the file,
to the upcast weights. On a 24-token chat prompt (thinking effort 0):

| Pass | Max logit diff | Mean KL | Same top token |
|---|---:|---:|---:|
| prefill in one pass | 1.4e-4 | 3.4e-11 | 24/24 |
| 16 greedy steps, one-token kernels of the time (float NVFP4 path) | 7.8e-5 | 1.2e-12 | 16/16 |
| 16 greedy steps, NVFP4 on the int8 kernels (activations rounded to int8) | 0.74 | 2.8e-4 | 16/16 |

and the 16 greedy tokens of each are the reference's. Each of the 48 layer applications'
outputs is within 2e-6 (relative L2) of transformers' hidden states. The vision tower on a
320 x 228 picture (48 tokens): features within 5.3e-6 (RMS 0.137) of transformers', from the
release and from ggml-org's BF16 mmproj alike.

**A fault in transformers' loading** (not in its model): the loader hands its NVFP4 conversion
`amax` already cast to the model's dtype, so in bfloat16 every NVFP4 expert is off by up to 0.4%
(of its factor). Run that way, the reference differs from the stored model by up to 1.6 in the
logits (KL 5.6e-3) on the prompt above; that is how this was found.

**GGUF files** against the same reference (the requantized experts are the difference):

| File | Prefill max diff / KL | Decode KL | Greedy (16) | Tokenizer |
|---|---|---:|---:|---|
| ggml-org Q8_0 | 2.4 / 1.0e-2 | 1.1e-3 | 16/16 | the reference's ids |
| unsloth UD-IQ3_XXS | 18 / 0.16 | 1.4e-2 | 16/16 | the reference's ids |

The GGUF vocabulary (`tokenizer.ggml.pre` = `inkling2`: the GPT-4o split, merges ignored for
whole words) gives the `tokenizers` library's ids.

**Again on a DGX Spark** (December 2026: the released transformers 5.27.1 with torch 2.15 on
the CPU, `tools/ref_inkling2_mini.py` unchanged but for `--prompt-out`; a reference run takes
2 to 2.6 minutes and 84 to 90 GB), three chat prompts (code, prose and a question: 68, 49 and
38 tokens, thinking effort 0) and 16 greedy steps each, `examples/inkling2_check` on the CUDA
engine and on the CPU (aarch64). The release:

| Path | Prompt (155 positions): max logit diff, mean KL, same top token | Decode (48 steps): max logit diff, mean KL, same top token | Greedy |
|---|---|---|---:|
| CUDA, each prompt as one pass (the prefill GEMMs) | 1.1e-4 to 1.4e-4, 2.8e-11 to 3.8e-11, 155 | 7.0e-5 to 8.9e-5, 1.1e-12 to 4.9e-12, 48 | 48/48 |
| CUDA, prompts in passes of 7 (the decode kernels) | 1.1e-4 to 1.4e-4, 2.5e-11 to 4.0e-11, 155 | 7.3e-5 to 9.0e-5, 1.1e-12 to 6.4e-12, 48 | 48/48 |
| CPU, each prompt as one pass (the f32 GEMM), steps on the decode kernels | 1.1e-4 to 1.4e-4, 2.2e-11 to 3.7e-11, 155 | 1.9 to 5.8, 2.1e-4 to 9.2e-4, 48 | 48/48 |
| CPU, prompts in passes of 7 (the decode kernels) | 10.6 to 14.0, 1.2e-2 to 7.6e-2, 145 | 4.3 to 8.1, 2.4e-4 to 2.2e-3, 48 | 48/48 |

The GGUF files against the same reference outputs (the CUDA engine, each prompt as one pass;
the CPU's f32 prompt pass gives the same figures to three digits, and the tokenizer of each
file the reference's ids on the three prompts):

| File | Prompt (155 positions): max logit diff, mean KL, same top token | Decode (48 steps): max logit diff, mean KL, same top token | Greedy |
|---|---|---|---:|
| ggml-org Q8_0 | 3.7 to 16.6, 2.3e-2 to 1.1e-1, 145 | 2.6 to 8.6, 1.9e-4 to 1.2e-3, 48 | 48/48 |
| AtomicChat AD-Q4_K | 11.2 to 18.4, 6.9e-2 to 1.4e-1, 138 | 4.0 to 6.3, 9.9e-4 to 1.3e-2, 47 | 36/48 (code: 4 of 16) |
| unsloth UD-IQ3_XXS | 18.2 to 24.7, 1.8e-1 to 3.9e-1, 124 | 10.3 to 16.9, 1.4e-2 to 1.9e-2, 46 | 24/48 (code and prose: 4 of 16) |

So the engine's float paths are the reference on both devices (1.4e-4 at most, as on the
24-token prompt above), and what is further away is rounding: of the CPU decode kernels'
int8 activations, and of the files' requantized weights. Position by position
(`inkling2_check --dump` against the reference's logits, code and question prompts), that
distance sits at a few positions inside the prompt, where the model predicts the user's text:
on the code prompt Q8_0 has a median KL of 1.4e-3 over the prompt's positions and a mean of
1.1e-1, 3.9 of it at one position where the reference's top token has probability 0.49 (12.3
in one logit, of the reference's rank 1351), and the release through the CPU decode kernels
has 3.8 at that same position on the same logit; UD-IQ3_XXS has a median of 5.4e-2 there. Over
the 16 steps of the reply the medians are 3.3e-5 (Q8_0), 1.6e-3 (UD-IQ3_XXS) and 2.0e-5 (the
release on the CPU decode kernels). Where a file's greedy tokens leave the reference's (after
4 tokens, AD-Q4_K on the code prompt, UD-IQ3_XXS on code and prose), its top token on the
reference's own tokens is still the reference's at 14 or 15 of 16 steps: one token chosen
otherwise, and another continuation from there. CUDA and the CPU follow the reference for the
same number of tokens on all twelve file and prompt pairs.

**The CPU's decode kernels in int8 planes** (December 2026). What the two CPU rows above are
away by is the int8 rounding of the activations in the decode kernels (one scale per block of
32, as llama.cpp rounds them), and where it enters was measured on the release, whose only
rounded products are the experts' (its dense matrices are bf16 and take float activations,
its router is float32): rounding the gate / up input alone to more bits leaves a prompt's
mean KL at 1.2e-2 to 5.2e-2, the down input alone at 7.9e-3 to 8.7e-2, against 1.8e-2 to
2.3e-2 with neither. Neither product dominates and no block has outliers to clip or rescale:
it is the noise of 7 bits over every value, about 1e-2 of each product, and what makes it a
logit of 2 to 25 is the router of a later application, which sends the token to another
expert where two scores are that close. The kernels now take a token's activations
as several int8 **planes** (`quant::ActPlanes`): the usual rounding, then the rounding of
what it left (a block's residual with a scale of its own, 127 times smaller), and again. A
token's planes run as so many tokens of the same kernels (a weight block is unpacked once
for all of them) and their outputs are added in order, so a pass of up to 7 tokens is still
its one-token steps bit for bit, and a speculative round is still exact.

On a DGX Spark's CPU, prompts fed in passes of 7 (the decode kernels) and 16 to 32 steps
after them, four prompts (code, prose, a question: 41, 36 and 27 tokens; a request of 394
tokens), against the transformers reference for the release and against each GGUF file's
own float pass (`inkling2_check --self`: the same tokens in one pass on the f32 kernels, so
that the file's requantized weights do not count):

| Checkpoint, planes | Prompt (498 positions): max logit diff, mean KL, same top token | Decode (80 steps): max logit diff, mean KL, same top token |
|---|---|---|
| release, 1 (before) | 3.1 to 24.8, 1.8e-2 to 1.1e-1, 443 | 2.1 to 6.3, 4.5e-4 to 1.7e-3, 80 |
| release, 2 | 1.4e-3 to 2.6, 2.1e-9 to 4.8e-3, 498 | 1.2e-3 to 2.3, 1.5e-10 to 1.2e-4, 80 |
| **release, 3** | 1.2e-4 to 2.5e-4, 3.7e-11 to 4.7e-11, 498 | 6.8e-5 to 1.4e-4, 5.3e-13 to 9.2e-12, 80 |
| ggml-org Q8_0, 1 (before) | 3.5 to 19.2, 1.7e-2 to 1.8e-1, 453 | 2.2 to 4.9, 4.0e-4 to 2.7e-3, 77 |
| Q8_0, 2 | 2.4e-3 to 5.8, 9.9e-9 to 4.4e-3, 494 | 1.7e-3 to 6.1, 5.4e-10 to 5.9e-5, 80 |
| **Q8_0, 3** | 9.2e-5 to 3.7e-3, 2.8e-11 to 3.0e-10, 498 | 7.3e-5 to 3.8e-4, 9.8e-13 to 8.8e-12, 80 |
| AtomicChat AD-Q4_K, 1 (before) | 5.1 to 20.2, 4.0e-2 to 1.2e-1, 445 | 2.5 to 4.4, 1.8e-4 to 2.0e-3, 78 |
| AD-Q4_K, 2 | 2.2e-3 to 14.8, 2.2e-8 to 2.6e-2, 485 | 1.9e-3 to 0.81, 6.3e-10 to 5.4e-5, 80 |
| **AD-Q4_K, 3** | 1.0e-4 to 4.4e-4, 2.0e-11 to 4.8e-11, 498 | 7.7e-5 to 2.4e-4, 2.9e-12 to 1.2e-11, 80 |

With two planes a position is 1e-3 from the float pass, and the upper ends of its ranges are
tokens routed otherwise: one position of the code prompt and one of the long prompt on the
release (2 of 498), 4 and 13 top tokens of the long prompt on the two files, whose attention
and gate projections round as well. With three planes no route moved in the 578 positions of
any of the three checkpoints, and the CPU's decode steps are the reference as its prompt pass and the
CUDA engine are. (On a GGUF file every rounded product needs its planes: the experts' alone
leave Q8_0 at 1.2e-2 to 2.2e-1.) The output head's input feeds nothing back: one plane there
moves a logit by 0.2 (KL 5e-5 to 9e-5, 2 of 394 top tokens), two by 8e-4 (1e-9 to 3e-9),
three by 1e-4, so the head takes two at most.

The cost is a dot product more per plane and weight block. Decoding on the Spark is bound by
the weights' bytes (5.4 GB a token at 100 GB/s), so three planes cost it little more than
two; a pass of several tokens is bound by arithmetic and pays for each plane; and so are the
x86-64 kernels at 8 to 32 threads (a 2304 x 2304 matvec, `examples/matvec_bench`, on the
Threadripper 9970X: NVFP4 70 -> 87 -> 100 to 111 us for one, two and three planes, Q8_0 86
to 110 -> 99 to 126 -> 113 to 140, Q4_K on its per-256 kernels 53 -> 57 -> 60). The same
build with `OXINFER_INKLING_ACT_PLANES` 1, 2 and 3 on the Spark (20 threads, four rounds
in turn, the median):

| `inkling2_bench --cpu -n 96 -v 4,7` | tg96 tok/s: 1 / 2 / 3 planes | 4-token pass, ms | 7-token pass, ms |
|---|---:|---:|---:|
| release | 15.7 / 14.6 / 14.9 | 132 / 150 / 168 | 185 / 226 / 268 |
| ggml-org Q8_0 | 18.8 / 18.0 / 17.4 | 110 / 145 / 166 | 143 / 205 / 248 |
| AtomicChat AD-Q4_K | 22.5 / 21.1 / 20.3 | 92 / 133 / 160 | 118 / 193 / 243 |

So the default was **three planes on aarch64** (two for the head) and two on x86-64 and
elsewhere, where a third costs a matvec as much again as the second (each 5 to 8% of a
Q4_K matvec, 12 to 14% of a Q8_0 one, 15 to 27% of an NVFP4 one), until a real checkpoint was
decoded on x86-64 (below: three everywhere since); `OXINFER_INKLING_ACT_PLANES=1` is the
rounding before, `2` two planes, five digits one product each (attention and gate projections, the
experts' gate / up, their down, a dense MLP's down, the head: `13311`), and
`Inkling2Model::act_planes` the same per model. Master before this (`633464e`) against the
default after it on the Spark, four rounds in turn (tg96 tok/s; a 4-token pass, ms): the
release 15.0 to 15.9 -> 14.8 to 14.9 (129 to 141 -> 167 to 173), Q8_0 18.6 to 18.9 -> 17.3 to
17.7 (108 to 111 -> 148 to 150), AD-Q4_K 22.3 to 22.7 -> 20.0 to 20.5 (91 to 93 -> 143 to
182): 2 to 6%, 6% and 10% of the decode speed, and a third to a half more for a pass of
several tokens (speculative rounds; the drafter is not a default on the CPU). A tiny random
checkpoint with int8 matrices shows the same on both CPUs
(`decode_planes_reach_the_float_pass_cpu`: steps with one, two and three planes are 1.5e-1,
8.6e-4 and 1.3e-5 of the logits' scale from the float pass on x86-64, 1.7e-1, 6.8e-4 and
1.1e-5 on aarch64, each on the experts of the three-plane steps, and passes of 7 tokens have
the steps' bits with any of them).

**Real weights on both CPUs, the prompt, and passes** (December 15; `examples/planes_check`).
AtomicChat's AD-Q4_K file, seven prompts (code, prose, a question, Rust, a story, JSON: 25 to
73 tokens; a long one, 460), each read by the float prompt kernels, then 200 greedy tokens
with one, two and three planes; the reference of a text's steps is the float pass of the
prompt and that text. On a DGX Spark (20 threads; nothing else of weight on the machine, load
14 to 20 from this job's own threads; two rounds in turn):

| 200 greedy steps after a float prompt | 1 plane | 2 planes | 3 planes |
|---|---|---|---|
| mean KL of a step from the float pass, the seven texts | 3.0e-4 to 4.0e-3 | 3.3e-10 to 1.1e-4 | 8.2e-12 to 1.5e-4 |
| texts with a step 1e-4 away or more (the largest) | 7 (1.0e-2 to 8.5e-2) | 4 (3.5e-4 to 1.4e-2) | 2 (1.2e-3, 4.9e-3) |
| texts that part from the float pass's (at step) | 3 of 7 (20, 43, 22) | 0 of 7 | 2 of 7 (120, 180) |
| tok/s, the six short prompts | 21.3 to 22.2 | 20.0 to 20.9 (one round 18.1) | 19.0 to 20.0 |

With three planes two of the seven texts still took one other route in 200 steps and parted
there (at ties: the two-plane steps took another route in four texts and happened to keep
the float pass's tokens); the other five are 8e-12 to 2e-10 from the float pass. The same on
a Threadripper 9970X (AVX-512; 16 threads on cores 0 to 15; other sessions' jobs on the
machine throughout, load 50 to 175, so its speeds are the best of the rounds and good for
their ratios only):

| x86-64, 1 / 2 / 3 planes | mean KL of 200 steps | steps 1e-4 away or more | parts from the float text at step | tok/s (best of 3 rounds) |
|---|---|---|---|---|
| code (43 tokens) | 1.7e-3 / 8.3e-8 / 3.7e-11 | | - / - / - | 8.5 / 7.8 / 7.1 |
| prose (39) | 5.2e-3 / 4.9e-6 / 8.2e-7 | | 16 / - / - | 7.8 / 6.7 / 6.1 |
| Rust (73) | 9.1e-4 / 6.3e-6 / 1.7e-11 | 41 / 4 / 0 | - / - / - | |
| a story (42) | 1.6e-3 / 1.1e-4 / 1.6e-10 | 150 / 8 / 0 | 29 / - / - | |
| JSON (47) | 1.1e-3 / 1.3e-4 / 1.5e-4 | 93 / 35 / 36 | 43 / 120 / 120 | |
| the long one (460) | 3.6e-3 / 1.4e-9 / 1.4e-10 | 134 / 0 / 0 | 43 / - / - | |

(The question parts at step 25 with one plane and with neither of the others; in a later run
of nine rounds on the code prompt, 40 tokens each, the best were 7.1 / 6.7 / 6.4 tok/s and
the medians of the last six 6.2 / 6.0 / 5.8. The JSON text parts at step 120 with two and
with three planes, the step where the Spark's three-plane text does, which points at a tie
between the float pass and the steps rather than at the rounding; not looked into.) Two planes cost this machine 6 to 14% of the
decode speed and three 10 to 21%, by the best of the rounds, against 5 to 7% and 9 to 11% on
the Spark; and two planes still move routes there as on the Spark (the long prompt fed
through the decode kernels seven tokens at a time: 39 of its 460 positions 1e-4 away or
more and two other top tokens with two planes, none with three). The default is **three
planes on every CPU** (`inkling::DECODE_PLANES`), two for the head.

The prompt. The engine's default for a prompt's matmuls (`fast`) rounds their activations to
int8 once, as one plane does, and the routers make the same of it. Each position's next-token
distribution against the float GEMM's, and the prompt's speed (Spark, two rounds; x86-64 as
above, two rounds):

| prompt GEMM (`OXINFER_PREFILL_GEMM`) | mean KL, the six short prompts | the long prompt: mean KL, same top token of 460 | Spark tok/s: short, long | 9970X tok/s: long |
|---|---|---|---|---|
| `fast` (int8, one plane) | 1.3e-3 to 5.2e-3 | 3.9e-3, 446 (x86-64: 4.7e-3, 441) | 60 to 80, 132 to 133 | 68 to 72 |
| `int8x2` (two planes; aarch64) | 1.4e-9 to 5.8e-4 | 2.5e-5, 458 | 46 to 58, 91 | |
| `f32` (the exact kernels on both) | 0 | 0, 460 | 33 to 45, 72 to 73 | 39 to 41 |

Three-plane steps after the prompt, 200 greedy tokens for each of the seven prompts on the
Spark: after a `fast` prompt six texts part from the float pass's (steps 17, 17, 2, 4, 43,
41; mean KL of a step 3.6e-4 to 3.8e-3), after `int8x2` three (9, 25, 120; 1.9e-10 to
3.6e-4), after the float kernels the two above. A prompt rounded once undoes what the planes
of the steps buy, so Inkling-2 reads its prompts with the **exact kernels** on the CPU
(`inkling::PROMPT_GEMM`, `Inkling2Model::prompt_gemm`): 45% of a long prompt's speed on the
Spark and 43% on the 9970X (a 73-token prompt there: 28 to 35 -> 21 to 26 tok/s).
`OXINFER_PREFILL_GEMM=fast` or `int8x2` is the choice before, and one made with
`--prefill-gemm` or by the server is kept. On an Apple CPU with SME the exact kernels are the
SME ones: not measured there.

Since, the int8 GEMM has a third plane (`int8x3`, aarch64 and x86-64 with AVX-512 VNNI). On
the Spark (another seven prompts: six of 16 to 86 tokens, one of 471; 20 threads, load 5 to
19 from the job) its positions are 1.3e-11 to 9.3e-7 in mean KL from the float GEMM's (471 of
471 top tokens on the long prompt; `int8x2` 2.0e-4 and 469, `fast` 6.1e-3 and 450), and none
of the seven texts of 200 three-plane steps after it parts from the float pass's, as none
does after the float prompt (one after `int8x2`, five after `fast`). It reads the short
prompts at 30 to 49 tok/s where the float GEMM reads them at 24 to 46 (1.04 to 1.23 times,
prompt by prompt) and the long one at 74 tok/s, as the float GEMM does (`int8x2` 92, `fast`
127). So on an **aarch64 CPU without SME** an Inkling-2 prompt runs on `int8x3`
(`kernels::routed_prompt_gemm`), except on Apple's CPUs, where the float GEMM is as fast (an
M3 Ultra reads these prompts 1.00 to 1.08 times as fast on three planes, and a long one 0.98
times) and the prompt stays on the exact kernels; on x86-64 it stays on them too, where the
three-plane GEMM has 0.43 to 0.93 of the float GEMM's throughput at every length measured
([performance.md](performance.md#cpu-decode-activations-in-int8-planes-december-2026)).

Passes of several tokens (speculative rounds). A pass's rows are its tokens times the planes,
and the multi-token kernels take 16 rows, so a 7-token pass with three planes (21 rows) ran a
token's three rows at a time. Running the 21 rows through the multi-token kernels in runs of
whole tokens instead was tried (`decode_rows`, the same bits whatever the runs:
`OXINFER_PLANE_GROUP_ROWS`) and is slower on both CPUs, as is a token at a time for the
passes that fit in 16 rows. `inkling2_bench --cpu -p 64 -n 48 -r 3 -v 2,4,7` on the Spark,
two rounds in turn, ms a pass:

| AD-Q4_K, Spark | 2-token pass | 4-token pass | 7-token pass |
|---|---|---|---|
| 1 plane | 62 to 63 | 91 | 112 to 113 |
| 2 planes, all rows at once (the default) | 71 | 122 | 176 to 177 |
| 2 planes, a token at a time | 77 to 78 | 129 to 131 | 187 to 190 |
| 2 planes, 7 tokens in runs of 8 + 6 rows | | | 214 to 217 |
| 3 planes, all at once up to 16 rows, a token at a time beyond (the default) | 82 to 83 | 144 to 147 (181 in one earlier round) | 221 to 228 |
| 3 planes, a token at a time | 84 to 86 | 149 to 152 | 224 to 229 |
| 3 planes, 7 tokens in runs of 12 + 9 rows | | | 259 to 262 |
| 3 planes, runs of 9, 6, 3 rows | | | 274 to 277, 275 to 276, 294 |

(Q8_0 and the release the same way: three planes 90 to 91, 147 to 149 and 222 to 227 ms for
Q8_0 against 77, 105 to 106 and 139 to 140 with one plane; the release 106 to 107, 166 to 172
and 268 to 274 against 92 to 93, 133 to 136 and 185 to 186.) On the 9970X the Rust prompt
fed seven tokens at a time ran at 15 to 17 tok/s with one plane, 11.5 to 12.4 with two, 7 to
10.5 with three by default and 4.4 to 7.4 in runs of 16 rows (two planes a token at a time:
7.5 to 12.0), three rounds in turn at load 65 to 200.
So the arrangement stayed as it was: a plane is a row of arithmetic in every kernel, and no
cheaper way to carry one through a pass was found. The prompt GEMM is not one either at this
size: the float GEMM reads 25 tokens at 33 tok/s on the Spark, where three-plane passes of 7
make 27 to 28 and steps 20.

**Tiny random checkpoints** (`tools/inkling2_tiny.py --loop`: blocks of 3, layers 3-8 looped
three times, a full layer in each looped block, rank-8 gates). A looped tiny model is far more
sensitive to rounding than the plain ones: transformers' own float32 differs from its float64 by
up to 5 in the logits with the default settings, through near-tied expert choices made 36 times.
With `QSCALE=1` (attention-residual queries of 1 rather than 2), `SPREAD` (spaced selection
biases) and `F64=1` (the reference in float64), transformers' float32 is within 9.5e-3 of its
float64 and oxinfer within 1.2e-2 (prefill in chunks, KL 1.8e-7) to 2.9e-2 (one pass, KL
3.9e-7), with the same top token at all 150 positions and the reference's 16 greedy tokens; the
per-application hidden states drift away from the float64 ones smoothly (no step jumps), which a
misread loop would not do. The plain tiny checkpoints still match as before (1.9e-4).

## Long contexts and memory

The sliding-window layers keep at most twice their window and 64 positions more on the CPU
(2112 positions), a ring of `window + 64` (1088) on the GPU; the full-attention
layers keep everything, and past `log_scaling_n_floor` (8192 here, 128000 for Small) their
queries and relative vectors grow with `1 + 0.1 ln(pos / 8192)`. Of the 48 applications, 8 are
full attention (layers 5 and 23, and layers 11 and 17 once per pass), so a token of context
costs 8 x 2 x 1024 values:

| `--kv-cache` (`kv_cache` key) | Per token of context | Sliding windows (fixed) | 128k context |
|---|---:|---:|---:|
| `f32` (exact; the default on the CPU and CUDA) | 64 KB | 692 MB | 8.6 GB |
| `f16` (the default on Metal) | 32 KB | 346 MB | 4.6 GB |
| `q8` (int8, a float32 scale per 32) | 18 KB | 195 MB | 2.6 GB |

Measured with `examples/inkling2_ctx_bench` (the caches filled with placeholder keys and values,
so that decoding at a context can be timed without running the prompt; peak memory from
`/usr/bin/time -l`), UD-IQ3_XXS (11.7 GB), CPU, on a busy 18-core M5 Max:

| Context | KV | Caches | Peak memory | Decode |
|---:|---|---:|---:|---:|
| 1k | q8 | 0.11 GB | 12.0 GB | 19.9 tok/s |
| 8k | q8 | 0.25 GB | 12.2 GB | 13.2 tok/s |
| 32k | q8 | 0.70 GB | 12.7 GB | 5.7 tok/s |
| 32k | f16 | 1.24 GB | 13.4 GB | 8.7 tok/s |
| 128k | q8 | 2.51 GB | 15.0 GB | 3.7 tok/s |
| 128k | f16 | 4.47 GB | 17.2 GB | 2.8 tok/s |
| 512k | q8 | 9.76 GB | 23.2 GB | 0.9 tok/s |

A real prompt of 9816 tokens with a passphrase hidden in its first seventh (`--kv-cache q8`,
UD-IQ3_XXS) was answered right; prefill 84 tok/s, decode 13 tok/s, peak memory 15.3 GB with
prefill chunks of 2048 (their activations are most of the difference: oxinfer uses chunks of 512
below 32 GB of memory, `--prefill-chunk` / `prefill_chunk` sets them).

**The quantized experts in memory.** The experts are never dequantized: NVFP4 runs from ggml's
NVFP4 blocks (the same 4.5 bits a weight; the CPU's int8 kernels and the GPU's kernels read them),
MXFP8 from the file's E4M3 bytes in place. The NVFP4 repacking held
the file's own codes and scales beside the blocks for the model's life (the file is read into
memory unless `--mmap`): the release on Metal had a footprint of 31 GB for an 18.6 GB file. The
loader now gives those pages back once the blocks are made (`ModelFiles::discard`, reading them
again is an error): 20 GB while decoding (`footprint`, 1.2 GB of it GPU memory: caches and
activations); mlx-community 4bit (16 GB) 19 GB, its dense matrices being converted too. And
MXFP8's E8M0 exponents are expanded to float32 for the kernels (one per 32 values, so an eighth
of the values' size rather than a thirty-second): 0.5 GB instead of 0.13 for Mini's four MXFP8
layers, 73 GB instead of 18 for `Inkling-2-Small-MXFP8`, whose values stream from storage
either way. Small's NVFP4 release repacks its 40 NVFP4 layers as Mini's (290 GB; the file's
bytes given back the same way when it is read into memory). transformers' quantized path (PR
51062) holds one copy of each too (9.9 GiB allocated on MPS at load, 21 GiB in the driver, a peak
footprint of 31 GB in the run of the speed table).

On Metal, prefill and decoding at depths of 16k-128k (flash attention for the prefill passes,
f16 caches by default) are measured against llama.cpp in
[performance.md](performance.md#inkling-2-mini-at-long-contexts-on-metal-november-2026): a
2048-token chunk appended at 128k positions at 813 tok/s (llama.cpp 105), decoding there at 49.8
tok/s (28.5) on UD-IQ3_XXS.

What fits, from these sizes: weights + 1.3 GB (runtime and prefill chunks of 512, measured on
the 9816-token prompt: 13.3 GB peak) + the windows + the context, in the memory a process can
use, taken here as RAM - 4 GB (macOS and the rest). With `q8`:

| Memory | UD-Q2_K_XL (9.1 GB) | UD-IQ3_XXS (11.7 GB) | UD-IQ4_XS (15.7 GB) | UD-Q4_K_XL (17.6 GB) | Q8_0 (27.8 GB) |
|---|---|---|---|---|---|
| 16 GB | about 75k | no (1.2 GB short; see --mmap below) | no | no | no |
| 24 GB | about 500k | about 370k | about 150k | about 50k | no |
| 32 GB | about 940k | about 800k | about 580k | about 480k | no |
| 64 GB | 1M (the model's limit) | 1M | 1M | 1M | 1M |

A 16 GB Mac can still run UD-IQ3_XXS memory-mapped (`--mmap`): the weights are then page cache
that macOS may drop and read again, slower but working.

**The same bits with any number of threads (December 19).** Past 512 positions the CPU
attention of a decode step reads a query's keys in slices and sums the slices' partial
softmaxes. There were as many slices as kept the pool's threads busy, so a step's last bits,
and now and then a reply's token, went by `--threads` and by the machine. There is now one
slice per 512 keys the query reads (at most 32), whatever the pool: the same bits with 1 to
33 threads in bf16, `q8` and `q4`, at no measurable cost
([platforms](platforms.md#a-reply-that-went-by-the-thread-count)).

## On the GPU

With the Metal backend (the default on Apple Silicon), every pass runs on the GPU
(`src/metal_inkling.rs`, `metal_inkling.metal`, `metal_inkling_pf.metal`), the whole model in one
submission per pass, with the activations, the attention caches and the convolution rings
resident on the device:

- **Passes of up to 16 tokens** (decoding, speculative verification): the attention residual's
  mixes (one threadgroup per query and token), the message gates of the loop's later passes
  (their norms left to the kernels that read them: the attention's projections, the router and
  the experts' gate / up rows scale their sums by the norm), the projections on the decode
  library's matvec kernels (its exact multi-token kernels for several tokens), the key / value
  convolutions with their L2 clip and norm written straight to the caches, the scaled and clipped
  queries and relative vectors (with the log scaling of the full layers), attention in splits of
  keys with the relative bias of each distance (the last split of a token to finish merges them),
  the sliding window, the sink and the output gate, the post-attention convolution fused with the
  MLP's mix and the sigmoid routing, the routed experts grouped by expert (tokens of a pass that
  choose the same expert read it once) in their stored format (NVFP4, MXFP8, Q2_0, every GGUF type
  of the decode kernels, the per-expert factors of unsloth's files), the post-MLP convolution
  summing the experts' slots, the final mix, the LM head and the logit cap. Every token of a pass
  is computed as it would be alone (the token is a grid dimension of every kernel; the splits of a
  token's keys depend on its own range), so a verification pass gives exactly the logits of
  one-token steps and speculative decoding stays exact (`inkling2_bench --exact N` compares them:
  0 logits of 600174 differ on ggml-org Q8_0, unsloth UD-IQ3_XXS and the release; on
  mlx-community 4bit up to 1.4e-5 in the last bits, the decode library's multi-token and one-token
  matvecs of MLX's affine 4-bit rows rounding differently; on AtomicChat's AD-Q4_K, on an M3
  Ultra, 44-68% of the logits differ by up to 8.6e-6, see
  [speculative decoding](#speculative-decoding)).
- **Prefill passes** of up to 512 tokens (longer prompts in pieces): the same, with the dense
  projections on the matrix-unit GEMMs (half operands, f32 accumulation; float32 loop gates on
  the f32 GEMM) and the routed experts as grouped matrix-unit GEMMs over each expert's tokens
  (the routing read back at each MoE layer to build the tiles), SiTU and the routing-weighted sum
  on the device. A pass longer than a sliding window's spare rows keeps its keys and values in the
  arena and moves its last rows to the window's ring after; the convolution rings are written
  once the convolutions have read them. The full-attention layers' attention is flash attention
  on the matrix units (`ink_fa_*`: 16 queries of a head a threadgroup, 128 keys at a time read
  in place from f32 or f16 caches, or 64 dequantized from q8 rows into threadgroup memory; the
  relative bias on the keys within its extent, the sink and the output gate in the same kernel),
  rather than a threadgroup per token walking every key (`OXINFER_INKLING_FA=0`: the splits
  of before). A prefill pass computes the logits of its last rows only, up to 16 (the arena's
  rows; a prompt reads one): more rows (`forward_verify` of more than 16 tokens) are the head's
  own passes after it. These passes are not the one-token passes bit for bit: see
  [speculative decoding](#speculative-decoding) for how far they are.
- **Greedy decoding chained on the device** (greedy decoding: `--temp 0`, no repetition
  penalty, no grammar; with prompt lookup, the stretches without a draft worth verifying): a pass ends with the argmax of its soft-capped logits
  (the host's rule: the first index of the largest) written to a token slot of the arena, and the
  next pass starts by dequantizing that token's embedding row (MLX affine, bf16 or any GGUF type
  of the decode kernels) and its norm; so the next pass is encoded and queued while the current
  one runs, and the host only reads a token after each (`Inkling2Model::decode_greedy`). No
  logits are copied back. A pass queued past a stop token is rolled back; when prompt lookup
  finds a draft worth verifying, the pass already queued still runs and its token starts the
  verification round. The embedding's norm
  sums its squares in another order than the host's: the same greedy text on the 9 replies of
  the speed checks (`inkling2_bench --chain` measures this path).
- **Sampling chained on the device** the same way, for a plain temperature draw over the whole
  vocabulary (temperature above 0, no top-k or top-p cut, no repetition penalty, no grammar:
  the model's own defaults, temperature 1, and what the server samples with when a request sets
  nothing else; `Inkling2Model::decode_sampled`, also the plain rounds of prompt lookup and of
  the DSpark / MTP decoders). The host draws one uniform from the sampler's generator per pass it
  queues and writes it to the pass's slot; the soft-cap kernel's threadgroups write their largest
  logit and their sum of `exp((y - max) / T)`, and one threadgroup (`ink_samp`) takes the first
  token, in token order, at which the cumulative weight reaches the uniform times the total:
  first the 256-logit block whose prefix reaches it, then the token within it. The host's
  sampler draws the same way (`sampler::sample_full`, no sort of the vocabulary), and the
  generator is left as if it had drawn for the tokens kept only, so a chain and one-token steps
  give the same tokens from the same seed (256 tokens at temperature 1 on UD-IQ3_XXS: the same
  text with `OXINFER_GPU_CHAIN=0`; `tests/gpu_chain.rs` checks it on a tiny checkpoint).
  On Metal the two draw kernels (`ink_samp`, `ink_fsamp`) are written for one threadgroup
  of 1024 threads: a GPU that takes fewer of them (none known; `OXINFER_METAL_MAX_THREADS`
  emulates one) keeps the passes on the device and leaves each draw to the host, greedy
  decoding still chaining (docs/platforms.md, "Threads a threadgroup").
- **Top-k, top-p, min-p and the repetition penalty** chain on the device too (a grammar or a
  log-probability record keeps the host's sampler). The penalty is applied by the soft-cap
  kernel to the tokens of a bit set kept on the device (uploaded from the sampler's at the start
  of a chain, each chosen token marked by the pass that chose it), so its partials are those of
  the penalized logits. A cut draw is ranked as the host ranks it (`sampler::cut_candidates`:
  decreasing logit, then increasing token id; top-k, then top-p over the top-k set's weight, then
  min-p against the most likely token; the draw in rank order) without sorting the vocabulary:
  `ink_fsamp` uses the maxima of 256-logit blocks to rule out entire blocks
  before reading their rows. It counts candidates in bins of a quarter nat
  below the maximum, using fixed-point weights where the cut needs them.
  It gathers the tokens through the first bin that decides the cut
  (at most 2048), sorts them (bitonic, in threadgroup memory), weighs them and cuts and draws
  as the host does. When more tokens than that are candidates (top-p alone on a flat
  distribution), the device sets a flag and the host chooses that token from the pass's capped
  logits with the same uniform; when it is not the device's guess (the largest logit), the pass
  queued after it is undone and the chain goes on from the host's token.
  The same seed gave matching tokens in `tests/gpu_chain.rs`, including with
  forced host draws. Rounding near a probability boundary can still change
  a token. See [Metal sampled decoding](performance.md#metal-sampled-decoding-january-2027)
  for the shared kernels and the 200k-token vocabulary test.
- **KV caches** in f32, f16 or q8 rows (`--kv-cache`; f16 by default on Metal, `auto`, and
  f32 for the sessions made once a device was taken out of use, so that the model then
  computes what a load on the CPU computes, bit for bit:
  [platforms.md](platforms.md#every-family-on-metal-december-18)), the
  full-attention caches grown by a quarter at a time (not to the next power of two), the
  decoding passes' attention a threadgroup per key head (its three query heads together) from
  16k positions, the sliding windows as rings of
  `window + 64` rows by position; a session's state moves to
  the device on its first GPU pass and back to the host when a pass runs on the CPU (cloning a
  session reads it back), and `truncate` works on either side. Prompt checkpoints are read from
  and written to the device's buffers in place (the windows' rows at their ring positions, the
  convolution rings' last rows), and so are snapshots (`--prompt-cache`, `--save-session`: the
  session stays on the device; a restored one moves there at its next pass).
- **LoRA adapters** (`--lora`) run on the device too: the dense updates as a down / up pair of
  kernels beside each matmul, the experts' down-projection updates per expert from an address
  table whose strengths are written at each pass (switching an adapter needs no rebuild); the
  embedding's update stays with the host's lookup. The experts' gate / up updates too: `A x` per
  slot first, then the pair kernels add `s Bt u` to the gate and up rows before SiTU (prefill
  passes then take the per-slot pair kernels rather than the grouped GEMMs: 935 against 1125
  tok/s on a 600-token Q8_0 prompt, decode unchanged). Checked with a synthetic PEFT adapter
  (rank 2, gate / up updates of all 128 experts on layers 3 and 10, down updates on layer 3,
  moving the logits by 1.0-1.3) on ggml-org Q8_0 and the release: prefill against the CPU with
  the adapter KL 3.8e-10 / 6.6e-10, every decode step the CPU's top token. An update's `A x` runs
  in its matvec's own stage (both read only x), so an adapter adds one stage per updated matrix
  (before: three). OpenUncensored's PEFT adapter (rank 2, the 20 attention output projections of
  layers 4-23, so 44 of the 48 applications) costs 1-2% of decoding (release, greedy, best of 3:
  53.1 tok/s with it, 54.1 without, 54.7 merged into the release; load 12-61), AtomicChat's GGUF
  adapter on AD-IQ2_M (3097 updates of rank 1, every projection and expert) 10% (62.7 against
  69.6, its merged file 71.6), with the merged model's greedy text in both. (A report of half
  speed with the PEFT adapter did not reproduce here: 51-57 tok/s before this change too.)

The Metal engine and the CUDA one (`src/inkling_cuda.rs`) are two implementations of the same
device interface in `src/inkling.rs` (`DevEngine` for the passes, `DevSession` for a session's
state on the device): the host side (embedding, interventions and captured layers on the CPU,
LoRA strengths, moving a session between host and device, going back for speculative decoding)
is shared. A device says how far its sessions go back (`Inkling2Model::rollback_limit`): 64
positions on Metal, CUDA and the CPU.

On CUDA the convolutions' histories are rings of the recent inputs by position (`kernel - 1 + 64`
rows, the host's `ConvRing` layout: a session moves between host and device by copying them), the
sliding layers' caches rings of `window + 1024` rows and the full layers' caches rows by position,
so going back is setting the position: the rows from there on are written again by the next
passes. Passes of up to 16 tokens run on the decode kernels with each token's attention split as
in a pass of its own, so a 16-token pass gives the logits of 16 one-token steps bit for bit
(`DevEngine::exact_tokens`; longer passes take the prefill GEMMs, which round differently), and
such passes are captured as CUDA graphs per token count. The engine returns the streams draft
models capture (`DevWant::capture`), so prompt lookup, `--mtp` and DSpark drafts all run with
the target on the GPU (the drafter itself on the CPU).

Checked on an RTX PRO 6000: `tests/inkling_cuda_rollback.rs` (`cargo test --release --test
inkling_cuda_rollback -- --ignored --nocapture --test-threads 1`, ggml-org Q8_0) passes (going back
1-64 positions against an uninterrupted run; greedy with prompt lookup and with a draft against
plain greedy); `inkling2_cuda_check --rollback 16`: going back 16 positions and running them again,
one at a time or as one pass, gives the first run's logits exactly (f32, f16 and q8 caches, past
the sliding window); `small_ops_match_cpu` checks the rings against the host's. Greedy on a code
prompt (Q8_0, 256 tokens), the same text each way: plain 120.7 tok/s, prompt lookup 128.8
(1.15 tokens per forward), unsloth's DSpark draft 103-105 (its CPU drafting costs about as much as
the tokens it saves).

### The CUDA engine

With an NVIDIA GPU (`--device auto` or `cuda`), `src/inkling_cuda.rs` runs every pass on the
GPU with its own kernels (`src/inkling_cuda.cu`, compiled by NVRTC at the first pass for the
weight formats the model has, a few seconds; kept in `~/.cache/oxinfer/kernels`,
`OXINFER_KERNEL_CACHE=DIR` or `0`). The host looks up the embeddings and samples.

A checkpoint that is streamed (`--stream`, or too large for the machine) does not take this
engine: its steps are the host's and the device takes the matrix products of its prompt
passes, on a DGX Spark from 128 tokens on for Inkling-2-Mini UD-IQ1_S. The load's device
self-check is then a switch (`OXINFER_GPU_CHECK_STREAMED=1`), which compares a pass of 128
tokens and adds 7.3 s to a run of 5.4 s (0.00000 nats sound, 5.22 with the fault injected, caught),
and `oxinfer doctor --model M --stream` compares that pass and a prompt of 611 tokens in
25 s ([platforms](platforms.md#on-cuda)).

- **Passes of up to 16 tokens** (decoding, verification) on decode kernels: matvecs (the
  projections of one input in one launch), the chosen experts' rows read in place, the mixes and
  convolutions per token, attention split over the keys and merged with the sink; each such pass
  is a CUDA graph (one per token count and captured steps), so a decoded token is one launch.
- **Prefill** in chunks of up to 1024 tokens: tensor-core GEMMs, the routed experts as segments
  per expert built on the device and grouped GEMMs (SiTU in the epilogue), attention in tiles of
  8 queries sharing their keys and values in shared memory, convolutions a thread per (channel,
  token), the message gates' low-rank projection a block per token.
- **Weights as stored**: every GGUF block format but the ternary and 1-bit ones (the 2-bit Q2_0
  of AtomicChat's files included), the release's
  NVFP4 (with its per-expert factors) and MXFP8 experts, unsloth's per-expert output factors,
  oxinfer's Q8 / Q4, bf16, f16, f32. Caches in f32, f16 or q8 (`--kv-cache`); the full layers'
  grow by a quarter, the sliding ones are rings of `window + 1024` rows.
- **Precision**: activations in f32 throughout. The prefill GEMMs take the activations as pairs
  of halves (the low half scaled by 2^11, out of f16's subnormals) and the weights as their exact
  values (every format but f32 / bf16 stores small integers or grid values times a scale per 16
  or 32), two tensor-core products per 16-wide step whose sums are scaled, minima added, with
  f32 adds: 5e-8 of the summed magnitudes at worst, as an f32 GEMM (the matvecs: 2e-8). Plain
  f16 operands (`gpu_exact=0`, ~10% faster prefill when it was introduced; 20 to 25% on a DGX
  Spark in December 2026, below) move the logits by KL ~2e-3: drifts of even
  3e-6 tip some of this model's near-tied expert choices. The setting is the process's
  (`gpu::set_exact`, read at each launch). Until December 26 the image pipelines that run their
  text encoders with exact matmuls (Qwen-Image's conditioning and captions, Step1X, OmniGen2) put
  it back as `set_exact(gpu::exact())`, which turns "never set" into "off": after one such
  request a server's Inkling-2 prefills took f16 operands. They now put back the setting itself
  (`gpu::exact_setting` / `restore_exact`). The same thing made the kernel tests
  (`matvecs_and_gemms_match_definition`, `moe_matches_definition`) fail about once in four full
  `cargo test --lib` runs on the RTX 5080: when `qwen_image::tiny::tests::tiny_edit_pipeline_runs`
  had run before their GEMMs, `kind 0, lanes 0, 512 values, 70 rows: -14.485 against -14.483
  (magnitude 241)` and routed-expert sums 0.1 to 0.2% off, every time with the two tests run
  together. The test engines now take the split GEMMs whatever the process says, and the
  Qwen-Image test checks that it leaves the setting as it found it. Ruled out on the way (RTX
  5080 and GB10): compute-sanitizer memcheck (with padding), synccheck and initcheck on every
  Inkling-2 CUDA test, racecheck on the two (no error; initcheck flags only the attention test's
  download of whole cache buffers, unwritten rows included, which it does not compare).
- **LoRA adapters** on the dense projections (the attention's seven, the dynamic
  convolutions', the message gates', the unembedding) run beside the weights, for adapters
  given at load (`--lora`) and for those attached to a loaded model
  ([lora.md](lora.md#gpu-plans) has the mechanism): an adapter switched off costs nothing and
  gives the base model's bits; a pass with an update of the routed experts switched on runs on
  the CPU, that pass only (numbers [below](#with-lora-adapters)).
- A session the device cannot hold moves to the host and continues on the CPU;
  Hadamard-folded or streamed weights, the ternary / 1-bit GGUF formats and MLX affine Q4 keep
  the CPU path (`OXINFER_GPU_PLAN_DEBUG=1` says why), and so does a model whose weights, 0.5 GB
  of activations and 1 GB to spare do not fit the device's free memory (Q8_0 on a 16 GB card:
  [below](#threadripper-9970x-and-rtx-5080-16-gb)); `OXINFER_INKLING_PROFILE=1` times each
  kernel (CUDA events) and prints the table at exit.

**Against the CPU path** (`examples/inkling2_cuda_check`: the same pseudo-random prompt on the
CPU, saved, then on the GPU; `--all` every position, `--tail N` the last N prompt tokens as decode
steps, compared with the CPU's f32 prefill since its decode kernels round activations to int8):

| Checkpoint, prompt | Prefill (every position) | Decode steps (32) | Greedy (16) |
|---|---|---|---|
| release (NVFP4 / MXFP8 experts), 300 tokens | KL 2.5e-10, max diff 3e-4 | KL 9.6e-11 | 17/17 |
| release, 8100 tokens (last 64 positions) | KL 7.6e-9 | KL 7.1e-9 | |
| ggml-org Q8_0, 1400 tokens (GPU chunks of 512) | KL 4.3e-11 (per-query attention) | KL 7.3e-9 | 17/17 |
| unsloth UD-IQ3_XXS, 300 tokens | KL 4.3e-11 | KL 4.2e-11 | 17/17 |
| AtomicChat AD-Q4_K, 300 tokens | KL 4.3e-11 | KL 4.1e-11 | 17/17 |

The GPU agrees with itself to KL 3e-12 (decode steps against its prefill) and its prefill is
deterministic. Some prompts have a position where two experts tie to within f32 rounding:
any two f32 implementations then choose differently there now and then. Of six 600-token Q8_0 prompts, three match at every position (KL
4e-11), three have one such position (KL up to 1e-2 there, fading over the next tokens), with the
tiled attention as with the per-query one (on different prompts); at 8400 tokens the release's
last 64 positions are at 2e-8 with three such spikes. `cargo test --lib cuda::` checks every
kernel against an f64 definition (every weight format through the matvec and both GEMMs, the
experts on both paths, attention in the three cache formats with windows, rings and splits, the
routing with ties and NaNs, the convolutions, mixes, clips and gates against the CPU's functions).

#### Checkpoints on the CUDA device

A [prompt checkpoint](#checkpoints) of a session on the CUDA device is read from the device's
buffers (the sliding slots' rows of the window and the convolution rings' inputs, 650 MB for
Mini with f32 caches) and written back into them by a cut back; the session stays where it
is (`tests/cuda_inkling_rows.rs::checkpoints_stay_on_the_device`: a session cut back to a
checkpoint 1300 positions earlier gives the logits of a fresh session's same passes, bit for
bit, with f32, f16 and q8 caches). Until December 2026 the CUDA engine had no checkpoints of
its own: each one moved the whole session to the host and the next pass moved it back, twice
per request with the default `prompt_checkpoints=2`, while the other requests of the model
waited for the turn. With `OXINFER_GPU_PLAN_DEBUG=1` on a DGX Spark, a conversation of 22k
tokens: "a session of 22173 positions back on the host: 1810 MB of caches in 1.77-2.06 s",
each time. `OXINFER_INKLING_DEV_CKPT=0` is that round trip again.

Through the server on the Spark (Inkling-2 Mini as released, CUDA; `parallel=5`): a request A
decoding 600 tokens while agents send short turns (18 new prompt tokens, 24 of reply, one
second apart) on conversations of 22k tokens.

| | before | after |
| --- | --- | --- |
| one agent: a turn's first token | 2.5 to 2.8 s | 0.5 to 1.7 s |
| one agent: A over its reply | 21.2 tok/s, longest gap 2.67 s | 26.3 tok/s, longest gap 0.89 s |
| three agents: a turn's first token, whole turn | 2.6 to 7.4 s, 5.1 to 14.6 s | 0.6 to 1.7 s, 3.0 to 5.0 s |
| three agents: A over its reply | 11.3 tok/s, 27.7 s of its 52.9 s in gaps over 0.5 s | 18.3 tok/s, 4.4 s of its 32.7 s |
| sessions moved to the host and back | 30 | 0 |

(A alone decodes at 33 tok/s; in the second during which the three agents' turns ran it got
0 to 3 tokens before and 5 to 9 after.)

On a discrete card the round trip crosses PCIe in both directions instead of copying within
the unified memory. RTX 5080 (16 GB; Threadripper 9970X, the machine loaded by other jobs),
Mini UD-IQ2_XXS, the same clients, `OXINFER_INKLING_DEV_CKPT=0` against the default
(December 17): one agent on a conversation of 15.2k tokens, and three agents on conversations
of 2.5k tokens (four sessions are what the card holds beside 8.2 GB of weights).

| | `OXINFER_INKLING_DEV_CKPT=0` | default |
| --- | --- | --- |
| one agent: a turn's first token, whole turn | 2.1 to 5.5 s, 2.5 to 5.9 s | 0.18 to 0.64 s, 0.58 to 1.07 s |
| one agent: A over its reply | 25.5 tok/s, longest gap 5.42 s, 16.6 s of its 23.5 s in gaps over 0.5 s | 68.1 tok/s, longest gap 0.60 s, 1.1 s of its 8.8 s |
| three agents: a turn's first token, whole turn | 0.33 to 3.4 s, 1.1 to 5.4 s | 0.17 to 1.7 s, 0.70 to 2.8 s |
| three agents: A over its reply | 36.4 tok/s, 7.4 s of its 16.5 s in gaps over 0.5 s | 50.9 tok/s, 3.7 s of its 11.8 s |
| sessions moved to the host | 11 and 23 | 0 and 1 |

(A alone decodes at 95 to 101 tok/s.) With `OXINFER_GPU_PLAN_DEBUG=1`: "a session of 15339
positions back on the host: 1362 MB of caches in 1.56-2.21 s", each time, and the next pass
sends them up again: 0.6 to 0.9 GB/s, far under the link's rate (the copies come down into
pageable memory that is allocated and touched as they come, on a loaded host; a session of
19456 positions took 5.78 s for 1632 MB once). So the round trip costs a turn on a long
conversation 2 to 5 s on this card, as much as on the Spark and more, and the device's
checkpoints take it away as they do there. The one session moved with the default is an idle
one that made room for another ([server.md](server.md#concurrent-requests-on-cuda-a-discrete-card-rtx-5080-16-gb)).

**One transfer a checkpoint (December 18).** Reading a checkpoint from the device was 656
transfers for Mini (the last rows of each of 48 slots' caches, three rows of each of their
four convolution rings), each issued as the vector it fills was allocated: on a DGX Spark
0.53 s for a checkpoint of 8 to 15 MB at the start of a conversation, twice in a new
request's prompt, so a lone request's first token came after 1.57 s where its passes take
0.35 s. The pieces now go through one buffer on the device and one transfer
(`DevSess::copy_pieces`; a restore the same way): 0.009 to 0.014 s a checkpoint.
`OXINFER_INKLING_CKPT_STAGE=0` issues the 656 transfers after every vector is there (0.016
to 0.060 s), and `OXINFER_GPU_PLAN_DEBUG=1` says what each checkpoint, restore, recorded
pass and session's buffers took. Through the server, 24 requests at once: first tokens
after 0.54 / 7.67 / 13.27 s (min / median / max) for 1.63 / 21.75 / 36.60 s, and 69.7 tok/s
in all for 45.6 ([the table](performance.md#which-configurations-put-qwen38-27bs-rows-at-15-to-22-toks-december-17)).

#### Several conversations in one pass on CUDA

The decode steps of the server's concurrent requests run as one pass of up to 16 rows
(`Inkling2Model::forward_rows`, what `TextLm::forward_batch` runs; December 2026, as on
Metal): the matvecs, the expert groups (rows choosing the same expert read it once) and the
mixes over all the rows with the kernels a pass of several tokens uses, and the ops on a
session's state (its queries, keys and values into its caches, the attention over them, the
convolutions' rings) for each row on its own session at its own position. A row's logits are
those of its session's own one-token pass, bit for bit
(`tests/cuda_inkling_rows.rs::batched_rows_are_one_token_passes_bit_for_bit`: sessions of 2 to
4090 positions, whose windows have wrapped or not, in changing subsets and orders; bf16 and
int8 matrices, f32, f16 and q8 caches). The pass is captured as a CUDA graph per set of
sessions (16 kept); a pass with a LoRA update of the routed experts switched on, or a session
the device does not hold, runs the rows one after the other as before, and so does
`OXINFER_INKLING_ROWS=0`. A request with the DSpark drafter decodes plainly beside others,
as on Metal ([server.md](server.md#concurrent-requests)).

Through `oxinfer serve` on a DGX Spark (GB10; greedy, 200 tokens, streaming clients started
together, `parallel=8`), tok/s for each request and in all, and a step's time, when the rows
first ran as one pass:

| | 1 | 2 | 4 | 8 |
| --- | --- | --- | --- | --- |
| the release (NVFP4), before | 33.7 | 16.8 each, 33.6 | 8.4 each, 33.6 | 4.2 each, 33.3 |
| the release, after | 33.7 | 19.7 each, 39.3 | 10.8 each, 43.1 | 5.7 each, 45.2 |
| its steps, before -> after | 30 ms | 60 -> 51 ms | 120 -> 93 ms | 242 -> 179 ms |
| UD-IQ3_XXS, before | 44.9 | 22.2 each, 44.4 | 11.2 each, 44.6 | 5.5 each, 44.2 |
| UD-IQ3_XXS, after | 43.2 | 29.9 each, 59.7 | 17.1 each, 68.4 | 8.9 each, 71.7 |
| its steps, before -> after | 24 ms | 45 -> 34 ms | 90 -> 59 ms | 182 -> 112 ms |

Each of the 8 greedy replies, and of 4 sampled ones (temperature 0.8, their own seeds), is
the reply its request gets alone, with the rows batched and not. A row added to a pass cost
21 ms on the release and 13 ms on UD-IQ3_XXS where a pass of one costs 30 and 24.

##### Where a pass of rows spent its time, and what changed (December 16)

`OXINFER_INKLING_PROFILE=1 inkling2_bench MODEL -b 8` (CUDA events around every launch; the
release, 8 rows, 179 ms a step) gave, per step:

| | ms |
| --- | ---: |
| the layers' projections (`mvm_30`, 104 launches) | 52 |
| the output projections and the head (`mv_30`) | 38 |
| the experts' gate / up (`moe_gu_40` 35, `moe_gu_202` 6.5) | 41.5 |
| the experts' down (`moe_dn_40` 28, `moe_dn_202` 2.9) | 31 |
| the convolutions (`sconv`, 1152 launches: one per row and ring) | 12.2 |
| keys and values stored, attention, their vectors (a launch per row each) | 10.4 |
| mixes, gates, routers, norms | 8.5 |

So half of a step was dense matvecs that ran a grid row per token and read each matrix once
per token (a pass of several tokens is a prompt's `gemmi_K` from 9 tokens on, and was these
matvecs below that), 40% the routed experts, and 12% launches per row.

- *Matvecs that read a matrix once for a pass's tokens* (`mvt_K`, `mvmt_K`: windows of 8
  tokens; a block's values are unpacked once and each token keeps its own lane sums, added
  in the one-token kernel's order). The projections of an 8-row step: 52 -> 9.8 ms, the
  output projections and the head 38 -> 8.2.
- *The ops on a session's state in one launch for all the rows* (`sconv_r`, `kv_store_r`,
  `attnr_*`: the one-token kernels' bodies over a table of the rows' caches and rings;
  `OXINFER_INKLING_ROW_TABLES=0`: a launch per row). 22.6 -> 3.4 ms.
- *A routed expert read once for the tokens of a pass that chose it* (`moe_gut_K`,
  `moe_dnt_K` over windows of 8 tokens, then `moe_dsum`; `OXINFER_INKLING_EXPERT_GROUPS=0`: a
  token's experts read for it). For a row to stay its one-token pass, the one-token down
  kernel now makes the sum the grouped one can make: a dot product per expert, then weight
  times dot added in slot order with one multiply-add each (it summed the weighted products
  lane by lane across the experts before). Eight chat requests chose 60% as many experts as
  their tokens had slots (two requests: 85%).

`inkling2_bench -b 2,4,8` on the same Spark (sessions after 64 random tokens), ms a step:

| | 1 row | 2 | 4 | 8 |
| --- | ---: | ---: | ---: | ---: |
| the release, before | 31.1 | 49.5 | 89.9 | 178.7 |
| shared matvecs | | 36.8 | 55.9 | 94.8 |
| and the state ops in one launch | | 36.6 | 54.7 | 89.3 |
| and the experts grouped | 30.0 | **37.1** | **49.8** | **76.2** |
| UD-IQ3_XXS, shared matvecs only | 23.5 | 31.4 | 51.5 | 98.0 |
| UD-IQ3_XXS, all three | 23.5 | **31.7** | **47.5** | **83.6** |

Through the server (eight prompts, 200 tokens, greedy, a fresh server per count; tok/s each
and in all; first-token times after ten other prompts had been read, since the first prompts
after a load are slow: the first eight took 1.2 to 1.5 s to their first token here, the
following ones 0.65 s):

| | 1 | 2 | 4 | 8 |
| --- | --- | --- | --- | --- |
| the release, before | 34.0 | 20.7 each, 41.1 | 10.9 each, 42.2 | 5.6 each, 42.0 |
| the release, after | 33.7 | **25.8 each, 51.0** | **17.5 each, 67.0** | **10.9 each, 78.7** |
| its first tokens, after | 0.45 s | 1.03 to 1.07 s | 1.03 to 1.70 s | 0.97 to 3.62 s |
| UD-IQ3_XXS, before | 44.7 | 30.4 each, 60.6 | 17.0 each, 65.7 | 8.7 each, 65.5 |
| UD-IQ3_XXS, after | 44.2 | 30.6 each, 60.9 | **19.0 each, 73.0** | **10.3 each, 75.1** |
| its first tokens, after | 0.31 s | 0.45 to 0.48 s | 0.97 to 1.62 s | 0.63 to 3.26 s |

All 2, 4 and 8 replies are those each request gets alone, before and after, on both files.
The first tokens of 4 and 8 requests are late because the prompts are read one after the
other (a prompt chunk each) before the rows start; that is the server's order, as before.

**Bit for bit.** `INKLING2_BENCH_CHECK=1 inkling2_bench MODEL -b 2,4,8 --exact 2,4,8` (each
row against a one-token step of a clone of its session; the `--exact` passes against the
same tokens one at a time): 0 of 42, 84 and 168 rows differ and 0 logits of the passes, on
the release and on UD-IQ3_XXS; with `OXINFER_INKLING_LANES=0` (the kernels a discrete card
takes) 0 of 42 and of 168 rows at 2 and 8 rows on both. `inkling::cuda::tests::several_tokens_are_one_token_passes_bit_for_bit` holds
`mvt_K`, `mvmt_K` and the grouped experts to one token at a time in all 28 weight kinds with
0, 2 and 4 lane blocks; `tests/cuda_inkling_rows.rs` has two of its eight sessions on the same
prompt (the same experts with the same input).

**What a row still costs.** 6.5 ms of the release's step at 8 rows and 8.6 of UD-IQ3_XXS's,
where a pass of one costs 30 and 23.5: a fifth and a third of a step alone, not the small
fraction a dense model's row costs. Of the release's 76 ms at 8 rows the dense matvecs are
18 ms (once for the rows), the state ops 3.4, mixes, gates and norms 5 to 6, and the routed
experts the rest, about 46 ms: 6.1 for the F8 ones (`moe_gut_202` 3.3, `moe_dnt_202` 2.8) and
the NVFP4 ones what is left (their lines were cut from the profile kept). A row reads the
experts no other row of its window chose, 60% of its 384 at 8 rows, and those are most of a
token's bytes (1.7 GB of 5.3). UD-IQ3_XXS gains less from the groups than the release: its
8-row step is 61.9 ms with `OXINFER_INKLING_LANES=0` against 83.6 with the default 2 lane
blocks (the release: 72.8 against 76.2), so the lanes that make its one-token step faster
cost a pass of rows; a session cannot change lanes between passes without changing its
bits, and this was not taken further.

**On a discrete card** (RTX 5080, 16 GB, Mini UD-IQ2_XXS: 8.2 GB of weights, no lanes;
December 17, the table and what changed in
[server.md](server.md#concurrent-requests-on-cuda-a-discrete-card-rtx-5080-16-gb)): 101.6
tok/s alone, 143.9 / 158 to 178 in all at 2 and 4 requests, steps of 14.0 and 21 to 23 ms (a pass
alone 9.9), every reply the one alone. At 8 requests four ran at a time then (159 to 174
tok/s in all): a session's buffers were about 1 GB of the card whatever its length (1025 MB:
671 for the 40 sliding slots' rings whole, 2048 rows each, the window and 1024 more; 268 for
the 8 full slots' first 4096 positions; 86 for the convolutions' rings; f32), four fit, and a
request whose session finds no room has an idle session's state moved to the host or waits
for a place; before that it ran on the CPU for good and the steps batched with it at its
pace (2.5 tok/s each at 8).

A session now starts with room for 512 positions in every slot (288 MB: 168 + 34 + 86) and
its caches grow with the conversation (`Engine::cap_for`, `Engine::grow`: a quarter at
least, a slot at a time; a sliding slot's ring grows like a full slot's cache until it is
whole, since a ring that has not wrapped holds position p in row p as the whole one does):
389 MB with 768 rows, 490 MB with 1024, 591 MB with 1280. Eight requests run together, 185 to 197 tok/s in all
in steps of 8 rows of 39 ms, the last first token after 0.8 s (146 tok/s and 6.2 s with the
buffers of before, `OXINFER_INKLING_SESS_MIN=4096`, in the same hour); sixteen
(`--parallel 16`, 150 tokens each) 180.1 tok/s in all against 150.1, the median first token
after 1.6 s against 7.8, with fourteen sessions on the card. A reply of 1500 tokens is 111.3
tok/s through four growths against 111.1, and the replies are the ones of before (8/8 the
request's alone at every count). A place is given while the card could still hold a session
of 4096 positions (`DevEngine::claim`), so that running sessions keep room to grow; a
session that still finds none while it grows, with no idle one to move, runs the rest of its
reply on the CPU, and the other sessions of its steps stay one pass of rows
(`Inkling2Model::forward_each_or_rows`, `tests/cuda_inkling_host_row.rs`; before, every
session of such a step ran a pass of its own). `kv_cache=f16` halves the caches again (a
fresh session 187 MB) and is no slower (34.3 ms a step of 8 rows, 215.5 tok/s in all), but
3 of 8 replies of 200 tokens are the f32 ones: f32 stays the default there.

The switches there, two and four requests in all: `OXINFER_INKLING_ROWS=0` 100.5 and
96.1 tok/s (19.9 and 40.0 ms a step), `OXINFER_INKLING_ROW_TABLES=0` 118.4 and 145.1 (16.7
and 26.2 ms). The expert groups cost at 2 and 3 rows there (`inkling2_bench -b 2,3,4`, two
runs: 14.4 to 14.6 / 17.2 to 17.5 / 19.5 to 20.0 ms grouped, 13.5 to 13.6 / 16.4 to 16.5 /
20.3 to 20.6 not; `INKLING2_BENCH_CHECK=1`: 0 of 42 and of 63 rows differ at 2 and 3 rows,
the check at 4 needs eight sessions and does not fit), so on a discrete card a pass groups
its experts from 4 tokens (`OXINFER_INKLING_EXPERT_GROUPS=1`: from 2, `=0`: never).

Conversations long enough to fill the discrete card while they grow (8 and 16 of them,
replies of 1500 tokens, several turns): no crash, and every reply compared is the one the
conversation gets alone, but with places given by what the card had free when a request
came, 7 of 24 and 22 of 32 replies outgrew the card mid-way and finished on the CPU, every
step batched with them at their pace (9.1 and 1.9 tok/s each in the first turn). A request
now takes a place only where the device holds its session grown to the reply it may write
(`max_tokens`, 4096 tokens when none is named, 256 for a prompt not seen yet;
`Inkling2Model::claim_device_for`, `EnginePool::acquire_for`), beside what the running
requests were promised, and waits otherwise: 151.3 tok/s in all for 99.7 at 8 (233 s for
353), 157.5 for 48.5 at 16 (300 s for 975), no reply leaving the card mid-way, and 8
requests of 200 tokens as before (166.7 and 166.2 tok/s). `OXINFER_INKLING_ROOM=0` is the
rule of before; `OXINFER_INKLING_SESS_BUDGET=BYTES` (or `Nx`, N fresh sessions) stands for
the card's free memory in tests (`tests/cuda_inkling_room.rs`). The table and what this
gives up: [server.md](server.md#a-third-round-what-the-second-left).

Since December 17 the room is promised a step at a time rather than for the whole reply
(`Inkling2Model::claim_device_for`: 256 prompt tokens and 512 of the reply, fewer with a
smaller `max_tokens`; `OXINFER_INKLING_ROOM_STEP=N`, 1000000 for the whole reply as
before). Once the prompt is tokens the room for all of it is asked before any of it is
read (`expect_device`), and a reply that reaches what it was promised is promised 512
tokens more or waits between two passes (`DevEngine::await_room`), out of the model's turn
and of the batched steps, shown as `"turn": {"waiting_for": "room"}`. Waiters go on in
the order they came, before new requests; while an older one waits, the youngest waiter
that holds buffers moves its session to the host (0.2 to 0.3 s) and comes back in its
turn. A request goes on without the room only when no other request runs or waits with
buffers (then as before: what the device has, or the CPU). UD-IQ2_XXS on the RTX 5080: 8
requests without `max_tokens`, replies that reach 4096 tokens, all start at once (first
token after 1.6 s for 102.6, median) and make 166.3 tok/s in all for 158.8, with pauses
of up to 28.2 s in a reply; 16 of them 167.6 for 148.5; replies of a few hundred tokens
168.4 for 147.2 at 8 and 179.2 for 152.9 at 16; four prompts of 1,645 to 6,371 tokens
beside four replies of 4096: 138.2 tok/s in all for 68.5 and none of them read on the
CPU, where three were (`tests/cuda_inkling_wait.rs`; the table:
[server.md](server.md#a-fourth-round-what-the-third-left)).

A place is held to the end of its reply. With `place_rotate=N` (a server option, 0 by
default; `OXINFER_INKLING_ROTATE=N`) a reply that has had its place for N tokens while a
request waits for one gives it up between two passes and waits in the line for its next
turn, and the new requests stand in that line with the replies that wait. 32 requests at
once on the RTX 5080: with replies of 403 to 2,813 tokens and turns of 512 the first
tokens come after 41.0 s (median) and 80.9 s (the last) for 50.9 and 155.9 s, at 173.3
tok/s in all for 189.0, each reply that gives its place standing still for up to 81 s;
with essays of 4,090 tokens and turns of 1024, 118.4 tok/s in all for 167.1 and no first
token sooner, which is why it is off (`tests/cuda_inkling_rotate.rs`; the table:
[server.md](server.md#a-sixth-round-what-the-fifth-left)). The engine itself, built at
the first pass, is built again later when the card had no room for the weights then, and
a server's request waits for that room (`gpu::decode::RoomCell`, `plan_room_wait`).

Not run: more than 16 requests through the server, LoRA updates beside rows; on the discrete
card the release (18.3 GB) and UD-IQ3_XXS.

#### Several conversations in one pass on Metal and on the CPU (December 17)

**Metal** already ran the requests' steps as rows of one pass (`InkMetal::run_rows`, with the
expert groups: rows choosing the same expert read it once). Measured again on an M3 Ultra,
Inkling-2-Mini AD-Q4_K through `oxinfer serve` (8 essay prompts, greedy, 200 tokens,
streaming clients started together, three repetitions): one request 86.4 to 87.0 tok/s; 2
requests 52.4 to 52.7 each, 104.2 to 105.0 in all; 4 requests 30.3 each, 119.6 to 120.0 in
all; 8 requests 17.7 to 17.8 each, 138.3 to 139.7 in all; every reply the one its request
gets alone (2 of 2, 4 of 4, 8 of 8 in every repetition). A pass of 1 / 2 / 4 / 8 rows takes
11.6 to 12.2 / 18.1 / 33.1 / 58.4 ms (`inkling2_bench -b 2,4,8`; with
`INKLING2_BENCH_CHECK=1` 0 of 42 / 84 / 168 rows differ from their one-token steps), the
same with `OXINFER_METAL_TUNE=m5` (17.6 / 32.4 / 57.5).

What CUDA gained from (each matrix read once for the rows, the rows' state ops in one
launch, an expert read once for the rows that chose it) is either there already or small on
Metal. `OXINFER_INKLING_PROFILE` now profiles the passes of rows too; an 8-row pass, 58.1 ms
of GPU time in 2,720 dispatches: the routed experts' gate / up pairs 18.1 ms (31%) and
their weighted down sums 14.0 (24%), the projections 8.7 (15%), the head 4.8 (8%), the
2304x3072 matvecs 2.5, the gates 1.8, the attention 1.7, the convolutions 0.9, the routing
0.8. A one-token pass is 12.0 ms in 639 dispatches. The experts cost 5.9 us a routed slot in
rows for 6.5 alone: the pass is bound by the kernels' throughput over the weights, not by
dispatches, and the ops on the sessions' states (the attention, the convolutions, the cache
writes) are 2.6 ms of the 58, so row tables for them could gain 1.5 ms at most. No change
was made there; what would help is faster exact multi-token kernels in general.

**The CPU.** Sessions whose steps run on the CPU (`device=cpu`, or kept on the host beside
a full device) run as rows of CPU passes since December 17
(`Inkling2Model::forward_host_rows`, from `forward_each_or_rows`): the rows are the columns
of the projections, routers, experts and mixes, and each row's convolutions, caches and
attention are its own session's at its position. At most 7 rows a pass (what the decode
kernels keep a one-token pass's bits for; 8 run as two passes of 4). Bit for bit: lib test
`host_rows_match_one_token_steps_cpu` (nine sessions of 3 to 97 positions past the sliding
window, f32 and f16 caches, changing sets), and on AD-Q4_K `INKLING2_BENCH_CHECK=1
inkling2_bench --cpu -b 2,4,7,8`: 0 of 42 / 84 / 147 / 168 rows differ.
`OXINFER_INKLING_HOST_ROWS=0` runs every session's pass alone as before; streamed weights do.

The 7 was not raised to 15 when Qwen4's was (December 18): Qwen4's 8 to 15 rows keep their
one-token steps' bits once the decode kernels' limit is raised for the pass
(`kernels::decode_max_scope`) because all its large matrices are int8 there. Tried the same
way on the tiny Inkling-2 (the scope, and the message gates' rows following it), every row
of a pass of 8, 9, 12 and 15 has other bits than its one-token step, up to 5.5e-5 in the
logits, with Q8, Q4 and bf16 weights alike, and 5 and 7 rows none: the matrices this model
keeps in floats in every quantization take the prompt's GEMM from 8 tokens whatever that
limit is, as bf16 rows do in the Qwen families (which stay at 7 too). A reply that depended
on how many requests ran beside it is not worth one pass in place of two, so 8 sessions stay
two passes of 4.

The numbers (M3 Ultra, 32 threads): a pass of 4 tokens of one session, the stand-in measured
first, took 97.8 ms for 34.9 ms a token (55.4 at 2, 202.8 at 8). The rows built: 2 / 4 / 8
rows 57.3 to 57.8 / 103.6 to 105.3 / 206.3 to 209.4 ms a step (34.6 to 34.9 / 38.0 to 38.6 /
38.2 to 38.8 tok/s in all) beside 34.2 to 34.5 ms for one (`ci` profile, three rounds).
Through `oxinfer serve` with `device=cpu` (release build, 96 tokens, two repetitions), tok/s
of all together, before and after:

| requests | before | after | replies as alone |
|---|---|---|---|
| 1 | 23.4 to 23.6 | 23.5 to 23.6 | |
| 2 | 31.0 to 31.3 | 34.2 to 34.6 | 2 of 2 |
| 4 | 31.7 to 32.0 | 36.6 to 36.9 | 4 of 4 |
| 8 | 28.1 to 31.1 | 36.9 to 37.2 | 8 of 8 |

14 to 16% at 4 requests and 19 to 32% at 8: less than the stand-in promised, since the
release build's one-token steps within a turn already run at 31 ms where a request alone
gets 42 ms a token. Not run: the CPU rows beside a device's rows on a card too small for
every session (the code path is the same pass; CUDA was not touched here).

#### With LoRA adapters

`examples/inkling2_cuda_check MODEL --lora DIR [--lora-off]` attaches an adapter as the server
attaches a profile's (behind a switch) and tells whether the session ended on the device.
"Before" is the commit before the side paths (`f94c13f`), where the engine declined a model
with any update on a weight; a 1024-token prompt as one pass and 64 decode steps, the second of
two runs, tok/s, prefill / decode. The adapters: one trained by `oxinfer lora-train` on the
release (rank 8 on the 24 `wo_ud`), random ones of rank 16 on the 24 `wo_ud` and on all seven
attention projections of every layer (168 updates), and the two published ones.

| | RTX 5080, AtomicChat AD-IQ2_M | | GB10, release (NVFP4) | |
|---|---:|---:|---:|---:|
| | before | after | before | after |
| no adapter | 2351 / 105.7 | 2352 / 106.2 | 983 / 25.5 | 1000 / 27.7 |
| `wo_ud` rank 16, attached, off | 153 / 8.5 (CPU) | 2391 / 107.9 | | |
| `wo_ud` rank 16, on | 167 / 8.8 (CPU) | 2370 / 103.1 | | |
| trained `wo_ud` rank 8, attached, off | | 2337 / 104.7 | 97 / 13.9 (CPU) | 1009 / 25.6 |
| trained `wo_ud` rank 8, on | | 2340 / 102.4 | 96 / 14.4 (CPU) | 991 / 25.0 |
| all seven, rank 16, attached, off | | 2363 / 106.4 | | 1000 / 25.3 |
| all seven, rank 16, on | | 2279 / 97.5 | | 959 / 24.6 |
| OpenUncensored's PEFT adapter (rank 2, 20 `wo_ud`), on | | 2357 / 102.8 | | |
| AtomicChat's GGUF adapter (rank 1; 24 `wo_ud`, 3072 expert updates, the embedding), attached, off | | 2357 / 106.9 | | |
| the same, on | | 159 / 9.9 (CPU) | | |

(The decode figures of one build move by a few percent between runs on both machines, which
other jobs shared: 25.3 to 27.7 tok/s on the GB10 for passes that launch the same kernels. The
rank-16 `wo_ud` rows after the change are a later round, in which no adapter gave 2390 / 107.8.)
A switched-on `wo_ud` adapter adds one launch to each of the 48 layer applications of a token,
the seven projections two. The trained adapter given at load instead (`oxinfer --model
AD-IQ2_M --lora DIR --device cuda`, RTX 5080): its 24 updates on the device, the adapter's
reply ("Ahoy! The capital of Japan be Tokyo, matey."), 15 tokens decoded at 107.5 tok/s
(prompt lookup on).

Agreement, 300 pseudo-random tokens and the adapter on, every position:

| Checkpoint, adapter | Prefill against the CPU's with the adapter | 32 decode steps against the CPU's f32 prefill | against the device's own prefill | Moved by the adapter (max logit diff) |
|---|---|---|---|---|
| AD-IQ2_M, trained `wo_ud` | KL 4.2e-11, max diff 8.5e-5 | KL 4.3e-11, 6.1e-5 | KL 1.6e-12 | 20.2 |
| AD-IQ2_M, all seven | KL 4.1e-11, 6.1e-5 | KL 4.1e-11, 5.7e-5 | KL 1.4e-12 | 3.5 |
| AD-IQ2_M, OpenUncensored's | KL 4.0e-11, 6.1e-5 | KL 4.0e-11, 5.4e-5 | | 6.1 |
| release, trained `wo_ud` | KL 4.4e-11, 7.2e-5 | KL 4.4e-11, 5.7e-5 | KL 1.5e-12 | 22.2 |
| release, all seven | KL 4.3e-11, 6.3e-5 | | | 5.3 |

Same top token at every position in the three comparisons of each row. The CPU's own decode
steps, which round otherwise, are further from both (KL 6e-4 to 2e-2 over 16 steps, same top
token at each). The updates of the dynamic convolutions' projections, of the message gates and
of the unembedding were run on the tiny checkpoint only ([lora.md](lora.md#gpu-plans)).
Attached and switched off, on the device, against the model without an adapter: equal bits at
all 300 positions and 32 decode steps (the trained and the all-seven adapters both attached on
the release and on AD-IQ2_M; OpenUncensored's and AtomicChat's both attached on AD-IQ2_M).

`OXINFER_GPU_DECODE=0` (or `--gpu-decode off`) keeps the passes on the CPU,
`OXINFER_INKLING_PREFILL=0` the prefill passes; `OXINFER_GPU_DECODE_CHECK=1` runs each decode
step on the CPU too and prints the difference; `OXINFER_INKLING_SKIP=dense,attn,exp,...` leaves
kinds of ops out (measurements only: the routing then sees stale inputs, so its experts' reads
are not those of a real pass); `OXINFER_INKLING_PROFILE=N` runs the passes of up to 16 tokens
stage by stage, a command buffer each committed back to back, and prints the GPU time per kind
of stage and the dispatch and barrier counts every N passes (profiling only);
`OXINFER_INKLING_NARROW=1` puts the router's logits back on `ink_mvf` (measurements);
`OXINFER_INKLING_ATTQ=0` runs the attention of passes of up to 8 tokens a key head (three query
heads) a threadgroup rather than a query head, `OXINFER_INKLING_XDOTS=0` the IQ2 / IQ3 experts on the generic
loader (both the same speed or slower, for comparisons); `OXINFER_INKLING_PF=MASK` picks which of a
layer's small weight lists a one-token pass reads ahead into the system cache beside the latency
kernels before them (bits: 1 the attention's projections, 2 its output projection, 4 the attention
gates' down rows, 8 their forget / gain rows, 16 the MLP gate's down rows, 32 its forget / gain rows,
64 the router; default 118, 0 none). The kernels compile on first use (about 1.5 s, cached by
the system after).

**Correctness.** Against transformers float32 on the release (the 24-token chat prompt and 16
greedy steps of [Verification](#verification-1)):

| Pass | Max logit diff | Mean KL | Same top token | Greedy (16) |
|---|---:|---:|---:|---:|
| prompt in passes of 7 on the GPU (decode kernels) | 6.7e-4 | 2.2e-10 | 24/24 | |
| 16 greedy steps on the GPU | 1.1e-4 | 3.3e-12 | 16/16 | 16/16 |
| the same after rolled-back junk passes | 1.2e-4 | 3.8e-12 | 16/16 | |
| prompt as one prefill pass (matrix-unit GEMMs) | 0.69 | 1.0e-4 | 24/24 | 16/16 |

ggml-org Q8_0 (against the same reference): decode KL 7.1e-4 (the CPU path: 1.1e-3, whose int8
activations round more), 4.0e-4 with q8 caches; unsloth UD-IQ3_XXS with f16 caches 2.8e-3 (CPU
9.2e-3); greedy 16/16 everywhere. GPU prefill against the CPU path on the last logits: Q8_0 after
117, 207, 903 and 2447 tokens KL 2e-9, 4e-10, 4e-11, 2e-10 (same top token);
AtomicChat AD-IQ2_M with the Uncensored LoRA after 600 tokens KL 1.1e-8 (the adapter itself moves
the logits by up to 4.2), and its decode steps the CPU's top token at every step (KL 1e-9 to
3e-3).

## Speed

18-core M5 Max (128 GB, Apple10 GPU with matrix units), shared with other jobs (load averages
2-4 for the table below, no other GPU job; at load 6-12 with another session's image jobs on the
GPU the same runs were 10-25% slower). oxinfer: `examples/inkling2_bench` on the engine API (as
`llama-bench`: a prompt of N random tokens into a fresh session, N tokens generated after a
1-token prompt, after a warm-up pass of each, the median of 3 runs; f32 KV caches); llama.cpp:
`llama-bench -p 512,2048 -n 128 -r 3 -fa 1` (master of 2026-11-21, Metal, its default f16
caches), interleaved model by model. tok/s:

| Checkpoint | engine | pp512 | pp2048 | tg128 |
|---|---|---:|---:|---:|
| ggml-org Q8_0 (27.8 GB) | llama.cpp, Metal | 1002 | 860 | 38.3 |
| | **oxinfer, Metal** | **1603** | **1408** | **58.7** |
| | oxinfer, CPU (a 2456-token prompt, measured before) | 116 | | 17.1 |
| AtomicChat AD-Q4_K (16.5 GB) | llama.cpp, Metal | 1010 | 793 | 40.6 |
| | **oxinfer, Metal** | **1751** | **1418** | **62.4** |
| release (NVFP4 / MXFP8 experts, bf16 dense; 19.5 GB) | oxinfer, Metal | 1856 | 1359 | 55.6 |
| unsloth UD-IQ3_XXS (11.7 GB) | oxinfer, Metal | 1751 | 1333 | 65.6 |
| mlx-community 4bit (17.3 GB) | **oxinfer, Metal** | **1808** | **1521** | **70.4** |
| | mlx-lm (PR 2086), MLX 0.32.4 | 1387-1490 | 1056-1440 | 29-35 |
| mlx-community oQ4e-mtp (16.9 GB) | oMLX 0.8.2, its MTP off / on | 1164-1452 | 912-1127 | 30-35 / 25-42 |
| release | transformers (PR 51062, NVFP4 / MXFP8 experts kept quantized on MPS), bf16 | 165-248 | | 15.9 (13.4 with `generate`) |

(llama.cpp's mainline reads unsloth's root files wrongly and has no NVFP4 GGUF path for the
release; the MLX rows are mlx-lm's and oMLX's own measurements on this machine, load 9-31, see
below. The transformers row is huggingface/transformers PR 51062 (branch `inkling2-metal-fp4`,
not merged at the time), whose `ArthurZ/metal-moe-decode` kernels run the experts from the
checkpoint's banks; a 24-token prompt and 128 greedy tokens in a token loop, best of 3, idle GPU,
load 7; oxinfer on the same release in the same conditions: pp512 1613, tg128 57-63.)

**On an M3 Ultra** (Mac Studio, 80-core GPU without matrix units, 96 GB, macOS 27.2.1, otherwise
idle, under `caffeinate -d -i -u`; December 9), AtomicChat AD-Q4_K, `inkling2_bench -p 512,2048
-n 128 -r 3`: the engine compiled its prefill kernels (the half-row GEMMs, grouped expert GEMMs,
the prefill passes) only for GPUs with matrix units, so prompts ran on the CPU there; they now
take the SIMD-group builds of the same GEMMs (`MMA_UNITS 0`, as the general prefill plans do on
these GPUs: half operands, f32 sums, 64-token tiles) and the split attention with its merge
(`ink_attn`, the flash kernels `ink_fa_*` needing the matrix units). `OXINFER_INKLING_SG_PF=0`
keeps the CPU prefill. tok/s:

| | pp512 | pp2048 | tg128 |
|---|---:|---:|---:|
| before (prefill on the CPU) | 172 | 195 | 80.8 |
| after | **1167** | **1100** | 80.4 |

From the CLI, a 1693-token chat prompt: 242.5 -> 988.0 tok/s; the greedy reply is the CPU
prefill's for its first ~30 tokens (half activations against the CPU's, as on the M5).

That is the drift of half operands, not a fault (checked the same day): `inkling2_cuda_check` on
a 1700-token pseudo-random prompt in chunks of 512, the last 256 positions and 32 decode steps,
against the engine's f32 passes on the same GPU (`OXINFER_INKLING_SG_PF=0`, whose prompt runs as
passes of the exact multi-token kernels):

| | prefill (256 positions): mean / max KL, same top | decode (32): mean KL, same top | greedy (33) |
|---|---|---|---|
| SIMD-group half GEMMs against the f32 passes | 9.5e-4 / 1.8e-2, 248/256 | 3.6e-4, 32/32 | 33/33 |
| SIMD-group half GEMMs against the CPU | 1.7e-3 / 0.14, 250/256 | 1.2e-3, 30/32 | 4/33 |
| f32 passes against the CPU | 1.5e-3 / 7.5e-2, 248/256 | 1.0e-3, 30/32 | 4/33 |

The half GEMMs are closer to the GPU's own f32 path than the CPU is (on aarch64 the CPU path's
experts take the int8 GEMM and its decode kernels round activations to int8;
`OXINFER_PREFILL_GEMM=exact` left its logits byte-identical), no position stands out (no chunk
boundary or window ring), and asked to summarize 6500 characters of [qwen4.md](qwen4.md) from
the CLI (2403 tokens, 200 greedy tokens), the f32 passes' reply parts from the CPU's after 22
characters and from the half GEMMs' after 22, the half GEMMs' from the CPU's after 138. The
M5's matrix-unit prefill rounds its operands the same way (half rows,
f32 sums).

**Q5_0 down projections on Metal.** AtomicChat AD-Q4_K uses
Q5_0 for the expert down projections. The decoder unpacks four fifth
bits into the low nibbles' bytes before converting to float. On the
96 GB M3 Ultra this raised greedy decoding from 89.5 to 93.8 tok/s
and aggregate throughput at 16 independent sessions from 146.2 to
159.2 tok/s. A 16-token verification pass took 100.5 ms, down from
108.9 ms. The greedy tokens and the digest of the logits matched
the earlier build. Verification at widths 2, 3, 4, 7, 8, 9 and 16
matched single-token logits bit for bit after both 64 and 200 tokens.

These are medians of four processes per build in alternating order
(old, new, new, old, then the reverse), using the same random inputs.
To repeat with the path of the GGUF in `INK`, compare against `9d3979b3`.

```sh
cargo build --locked --profile ci --all-features --example inkling2_bench
export INKLING2_BENCH_SUM=1
sh tools/bench/with-lock.sh target/ci/examples/inkling2_bench "$INK" -p 24,128,512 -n 80 -r 3 -v 4,8,16 -b 2,4,8,16
sh tools/bench/with-lock.sh target/ci/examples/inkling2_bench "$INK" -p 8,56,512 -n 36 -r 2 --exact 2,3,4,7,8,9,16
```

**transformers' quantized experts against oxinfer's.** Their kernels read the release's layout in
place: per row, the E2M1 codes (16 bytes per 32 values, one `uint4` per lane, so a SIMD-group reads
512 contiguous bytes) and the E4M3 scales as `ushort` pairs; oxinfer repacks the NVFP4 experts into
ggml's 36-byte blocks (which its CPU kernels read too) and gives the file's bytes back, so both
hold one copy. The numerics are the same: E2M1 codes and E4M3 scales decoded by moving their bits
into a half (the same trick, the same exact values), the scales applied to each 16-value partial
dot product (oxinfer's grouped kernels now do this too), the per-expert factor
`amax / outer_scale_denominator` in float32 from the file's float32 `amax` (their factors equal the
file's to the bit: the bfloat16 `amax` of transformers' dequantizing loader, below, is not on this
path), and MXFP8's E8M0 exponents as `2^(e - 127)` (theirs from the byte at run time, oxinfer's
expanded to float32 at load, see [Long contexts and memory](#long-contexts-and-memory)). Their
activations are bfloat16, so against the float32 reference: prefill KL 1.2e-2 (max logit diff 2.9),
decode KL 8.2e-4 (3.4), greedy 16/16; oxinfer's 2.1e-10 and 3.3e-12. Their gate / up kernel flattens
a pair's two rows over the lanes (4.5 chunks a lane) and runs each (token, route) pair on its own;
oxinfer's group a pass's tokens by expert. Nothing in their dequantization is cheaper than ours. Decode at a context of 8k / 32k (`examples/inkling2_ctx_bench`, the caches filled with
placeholder rows; llama.cpp `-d 8192,32768 -n 32`), Q8_0:

| | 8k | 32k |
|---|---:|---:|
| llama.cpp (f16 caches) | 34.9 | 34.2 |
| oxinfer, f32 caches | 54.5 | 46.3 |
| oxinfer, f16 caches | 56.1 | 51.0 |

**Where a step's time goes.** A decoded token reads 5.1 GB of Q8_0 (48 layer applications, 8
routed experts each, the LM head), 2.7-2.9 GB at 4 bits. Leaving kinds of ops out
(`OXINFER_INKLING_SKIP`; the best ms per token of 4 decode runs of 32 tokens, load 5-8) gives:

| | step | routed experts | dense matmuls | attention | LM head | loop gates | mixes | convolutions | routing | barriers alone |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q8_0 | 14.97 | 6.33 | 2.75 | 1.57 | 0.93 | 0.73 | 0.25 | 0.25 | 0.22 | 1.48 |
| mlx-community 4bit | 12.10 | 4.73 | 2.12 | 1.58 | 0.68 | 0.91 | 0.53 | 0.41 | 0.39 | 1.58 |

At Q8_0 the experts and the dense matmuls stream at about 500 GB/s, near what this GPU reads,
so a Q8_0 step cannot go much below 11 ms. The NVFP4 experts read at about 400 GB/s; with their
arithmetic left out (the same loads) they save only 0.7 ms a token (460 GB/s). A step has 663
dispatches in 751 dependent stages (`OXINFER_INKLING_PROFILE=N` counts them and times each kind
of stage in a command buffer of its own; independent ops, such as a layer's six to eight
projections, its mixes or the three attention gates, share a stage on the concurrent encoder),
and with every kernel left out the barriers alone take 1.5-1.6 ms.

**Lanes per row** (the grouped expert kernels): a row of 2304 values is 72 chunks of 32, and with
one SIMD-group walking it chunk `lane + 32 i` the last round of every row had 8 of 32 lanes busy (75%
of the lanes over the row; 36 chunks of a down row, 56%), and these kernels are bound by their
arithmetic, not their loads (an NVFP4 gate / up pass of 8 experts in isolation: 62.5 us, the same
loads without the arithmetic 44 us, a plain stream of the bytes 40 us). The lanes are now split
into row groups of the largest power of two dividing the chunk count (8 lanes a gate / up row, 4 a
down row), each group walking one row with every lane on the same number of chunks, the row's sum a
reduction over its group; NVFP4 also applies its scales to each sub-block's dot product and loads a
chunk's 16 code bytes together. The same pass: 47.5 us. Best of 4 alternated runs (`inkling2_bench
-n 32 -v 1,4`, idle GPU, load 9-21), before -> after:

| Checkpoint | tg32 tok/s | 1-token pass ms | 4-token pass ms |
|---|---:|---:|---:|
| mlx-community 4bit | 81.2 -> 82.5 | 12.15 -> 11.85 | 24.41 -> 21.71 |
| unsloth UD-IQ3_XXS | 69.1 -> **80.2** | 13.11 -> 12.32 | 28.97 -> 23.97 |
| release | 62.5 -> 62.8 | 15.94 -> 16.07 | 26.23 -> 25.52 |
| ggml-org Q8_0 | 65.7 -> 65.7 | 15.05 -> 15.15 | 24.78 -> 25.07 |

The 3-bit file (IQ3_XXS experts, whose grid decoding is the most arithmetic) gains most and now
decodes about as fast as the 4-bit one (decode KL against the release's float32 reference, prompt
in passes of 7: UD-IQ3_XXS 2.8e-3, mlx-community 4bit 2.4e-3). Verification passes gain more than
one-token steps (a group's tokens reread the rows from the cache, which is arithmetic again).

Measured and not kept: the same row groups for the dense matvecs (`ink_mvs`, every pass of 1 to 16
tokens on one kernel family): 2-4% slower for one token (a SIMD-group then reads four rows' 128-byte
pieces instead of one row's 512 contiguous bytes, and a 3072-row matrix has a quarter of the
SIMD-groups), even for 16; three SIMD-groups splitting a row group's chunks, no better; a lane
striping over four concatenated rows (all lanes busy, consecutive lanes on consecutive chunks), the
same as the current kernel in isolation (an MLX 4-bit 3072 x 2304 matvec: 17.2 us, 18.8 striped;
its loads alone 10.5 us: the dense matvecs are bound by the nibble decoding too). Reading the next
projections' weights ahead into the system cache (32-48 MB, read back at 950 GB/s against 570 from
memory) by a dispatch beside the latency-bound kernels of the stage before: 5% slower (the reads
outlast those stages and they wait for them). Repacking the NVFP4 experts into tiles that a
SIMD-group reads as 512-byte runs: the same loads cost (44 us either way), so no gain over the row
groups on ggml's blocks.

**Barriers.** A dispatch and barrier of an empty kernel costs 1.5 us (one threadgroup) to 2.5 us
(1152), and a single-threadgroup kernel that reads and writes 9 KB 3.6 us; a grid-wide barrier
inside a persistent kernel (an atomic counter in device memory, a spin with a timeout) 0.5 us with
40 threadgroups of 256 or 1024 (one per core), 0.9 us with 160 (all co-resident here: no
timeouts). The 751 stages of a step would then cost about 0.4 ms instead of 1.6: that is the most a
persistent kernel could take off the barriers, against a kernel that would hold every op of a layer
(at the register count of the largest) and fall back to the dispatched path whenever its threadgroups
cannot all be resident.

What moved decoding (MLX 4-bit 70 -> 83 tok/s, Q8_0 59 -> 67): the kernels of one threadgroup
per token (the attention residual's mixes, the norms) spread their dot products over all their
threads instead of one SIMD-group per dot product walking the 2304 values (+11%); the message
gates' norms written by the mixes that make their inputs, and their forget / gain matvecs (rows
of the rank, 64) with the gate mix in one kernel of 4 lanes per row (+3%); the expert kernels at
one output per SIMD-group and NVFP4 decoded with half-precision bit patterns (+3% each); the
attention's key and value loads batched (+1-1.5% at 8k / 32k). What did not: a serial encoder
without barriers (each dispatch after the last: 12% slower than the concurrent one with its 751
barriers), the experts' input row staged in threadgroup memory (4% slower), two to eight
outputs per SIMD-group or an output split over SIMD-groups (1-10% slower), NVFP4 dots in half
precision (+0.8%), the routing folded into the experts' first kernel (7% slower: each of its
1152 threadgroups ranks the 128 scores again) or done as one ranking pass (no change), and one
stage less for the gates' norms by itself (no change: 805 -> 757 barriers). The cost is in the
latency of kernels that run as one threadgroup per token, not in the number of barriers.

**Verification passes** (speculative decoding) do not cost one step: a pass of n tokens reads the
experts of every token, and n tokens choosing 8 of 128 experts each share few of them (4 tokens
read about 26-29 distinct experts). mlx-community 4bit, ms per pass:

| tokens | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pass | 14.0 | 18.9 | 23.1 | 27.3 | 37.2 | 46.0 | 65.3 | 85.4 |
| without the routed experts | 9.4 | 11.2 | 12.4 | 13.7 | 17.5 | 20.4 | 27.2 | 34.6 |

(Measured before the changes above; now 10.0 ms for one token and 20.1 for four.) A pass of 4
tokens adds 9.1 ms of experts to one of 1 token, 2.2 ms of dense matvecs, 0.6 of LM head, 0.3 of
gates and nothing of attention. The experts add about 3.1 ms a token (4.6 ms for the first); the
rest grows by 0.4-1.6 ms a token,
mostly the multi-token matvecs (dense, head and gates: 2.1, 0.5 and 1.3 ms for one token, 14.6,
5.4 and 7.6 for 16), which decode each weight chunk once for four tokens but load every token's
input chunk once per output row pair (more rows per SIMD-group spill registers: twice slower).
A round of 3 drafts accepted at 50% (2.5 tokens) therefore costs about 32 ms (27 ms of verification,
4-5 of drafting) against 35 ms of plain steps: drafting pays on code, about breaks even on prose
and chat (see below).

**The 125 tok/s and 1750 tok/s figures** reported for Inkling-2-Mini on a 48 GB M5 Max with EXO
could not be traced or reproduced: EXO's model cards (`exo-explore/exo`, main of 2026-11-06)
have no Inkling-2-Mini (only an older "Inkling-Small" card, whose MTP layers EXO drops), EXO has
no speculative decoding, and its pinned mlx-lm predates Inkling 2 (only the unmerged mlx-lm PR
2086 runs it). The only public trace of "125" is a skipped entry of a benchmark collection
citing a partner video without quant or protocol. On this machine mlx-lm decodes the
`mlx-community/Inkling-2-Mini-4bit` checkpoint at 29-35 tok/s and prefills at 1056-1490 tok/s;
oMLX (the only MLX engine with the release's drafter, on by default for `-mtp` checkpoints:
block 8, depth 7) reaches 37-42 tok/s on code (63-65% of drafts accepted) and 25-31 on prose
(45-51%). 125 tok/s of plain decoding is not plausible on this chip (the best published
single-token figures for the model are about 46 tok/s on an M5 Max); 1750 tok/s of prefill is
(mlx-swift-lm reports 1834-1852 on an M5 Max; oxinfer: 1603-1856 at pp512 at load 3, 1542-1701 at load 6-12).
Two rounds aimed at that figure (host and GPU overlap, kernel fusion, the attention at short ranges,
the dense matvecs' decoding, speculative decoding; then the small kernels of the latency chain) are
in [performance.md](performance.md#inkling-2-mini-decoding-on-metal-november-2026): one-token
passes went from 11.4-11.6 ms on the 4-bit files to 10.0-10.4 (tg64: mlx-community 4bit 85.5 ->
98.5 tok/s, UD-IQ3_XXS 82.1 -> 94.3, Q8_0 66.7 -> 73.6), mostly by an attention kernel with its
lanes across a head's channels and by keeping the small kernels' loads together and their
registers few; about 7 ms of a pass is now the weights' streaming and 3.5 the chain. A third round
chained greedy passes on the device (the host no longer between tokens) and folded 4 of a layer's
stages into the kernels beside them, the same logits bit for bit: greedy decoding at 110.5 tok/s
(mlx-community 4bit, 9.05 ms a token), 103.2 (UD-IQ3_XXS), 80.8 (Q8_0); with prompt lookup up to
124.8 on chat. After a fourth round (112.9 tok/s) a fifth gave the attention a threadgroup a query
head with the relative bias in the keys' dot products, lighter mixes and the experts' down rows on
16 lanes: 121.2 tok/s (8.25 ms; mlx-community 4bit), 116.7 (UD-IQ3_XXS), 87.0 (Q8_0), prompt lookup
129.3 on chat. A sixth read small weights (the output projection, the message gates' rows, the
router) into the system cache beside the latency kernels before them and routed in one SIMD-group of
the experts' gate / up threadgroups, the greedy text unchanged: 124.0 tok/s (8.07 ms; mlx-community
4bit), 122.9 (UD-IQ3_XXS, from 116.5), 88.7 (Q8_0); llama.cpp's `inkling2_loop` gives 21.9 and 37.8
on the UD-IQ3_XXS and Q8_0 files.

### CUDA

RTX PRO 6000 Blackwell Workstation Edition (96 GB, sm_120), Threadripper PRO 9995WX, nothing else
running. oxinfer: `examples/inkling2_cuda_check` (a prompt of N random tokens into a fresh session,
128 tokens decoded after it; the second of two runs; `--depth D` runs D tokens first, untimed);
llama.cpp: `llama-bench -p 512,2048 -n 128 -fa 1 -ngl 99` and `-p 2048 -n 128 -d 8192,32768` (master
of 2026-11-22, built from source with CUDA 13.4, its default f16 caches; mainline reads unsloth's
`Mainline_Support` copy of UD-IQ3_XXS, not the root file). tok/s:

| Checkpoint | engine | pp512 | pp2048 | tg128 | pp2048 / tg128 at 8k | pp2048 / tg128 at 32k |
|---|---|---:|---:|---:|---:|---:|
| ggml-org Q8_0 | llama.cpp | 3236 | 2747 | 87.8 | 1943 / 85.7 | 1094 / 79.7 |
| | **oxinfer** | **3558** | **4261** | **120.3** | **3504 / 110.2** | **2333 / 98.0** |
| unsloth UD-IQ3_XXS | llama.cpp | 3284 | 2784 | 98.2 | 1963 / 96.0 | 1098 / 88.3 |
| | **oxinfer** | **3321** | **3817** | **131.5** | **3202 / 120.9** | **2181 / 106.8** |
| AtomicChat AD-Q4_K | llama.cpp | 3243 | 2752 | 96.6 | 1948 / 94.4 | 1093 / 87.0 |
| | **oxinfer** | **3503** | **4033** | **131.1** | **3338 / 120.2** | **2239 / 106.4** |
| release (NVFP4) | oxinfer | 3481 | 4227 | 116.4 | 3484 / 107.5 | 2317 / 95.8 |

oxinfer's caches are f32 by default; with `--kv-cache f16` decoding at 32k is 102.1 (Q8_0), 110.8,
110.3 and 99.5 tok/s. At 32k of context llama.cpp's prefill drops to 40% of its 2048-token rate,
oxinfer's to 55%. llama.cpp has no reader for the release's NVFP4 safetensors.

**A regression, found December 10** (the same card; the host shared with other jobs, load
average around 100 of 192 threads, the GPU otherwise idle). Q8_0 measured pp512 2984, pp2048
2900, tg128 116 against the table's 3558 / 4261 / 120. The build of the table (`fa19865`), built
again and run in the same minutes: 3547 / 3319 / 116.9, so prefill had lost 15% to a change
(`OXINFER_INKLING_PROFILE=1`: `gemmi_8`, 67% of a prefill's device time, 229 -> 296 us a call),
and the rest of the distance to the table (pp2048 3319 against 4261) is this host's load.
The split GEMMs had learned to take a matrix per expert from a table (`GemmP::wtab`, for the
language models' grouped experts); with the `W` loaded from memory the compiler could no longer
tell that the weight pointers were global, and read every weight through generic loads (`LD.E`
for `LDG.E` in the SASS). `wglob` in `inkling_cuda.cu` tells it again
(`__builtin_assume(__isGlobal(..))`): `gemmi_8` 234 us a call, pp512 3001 -> 3414 tok/s, pp2048
2887 -> 3400 (`inkling2_cuda_check`, second run), the logits the same (a 600-token prompt against
the CPU's: the same KL to the digit, the same greedy tokens). The kernels that always read their
`W` from a table (the language models' `gemmhx_K`, `mvx_K`, `mvxs_K`) keep generic loads:
`gemmhx_K` measured 9% slower with global ones, the others the same.

### Threadripper 9970X and RTX 5080 (16 GB)

Threadripper 9970X (32 cores / 64 threads, AVX-512 with VNNI, 125 GB; 32 threads, the default)
and an RTX 5080 (16 GB, 2.0 of them held by the desktop: 14.2 GB free), Linux, shared with other
sessions' builds and model jobs (load averages 11-44 during these runs), so only rows of the same
round compare. oxinfer: `examples/inkling2_bench` (a warm-up pass, then the median of 3; `--cpu`
for the CPU rows), "before" master `422ea32`, "after" this work, both `--release`; "f32" is the
bench's own prompt pass (the f32 GEMM, which is `prefill_gemm=exact`), "fast"
`OXINFER_PREFILL_GEMM=fast`: the int8 activations a prompt gets by default from the command line
and the engine. llama.cpp: master `f4f6f2e` (2026-11-23) built here, `llama-bench -p 512,2048 -n
128 -r 3`, `-t 32` on a build without CUDA for the CPU rows, `-ngl 99 -fa 1` on a CUDA build
(13.4) for the GPU rows. Two rounds, each engine and build in turn; tok/s, round 1 / round 2:

| CPU, checkpoint | engine | pp512 | pp2048 | tg128 |
|---|---|---:|---:|---:|
| ggml-org Q8_0 (27.8 GB) | llama.cpp | 115 / 116 | 109 / 108 | 10.0 / 9.4 |
| | oxinfer before, f32 | 107 / 115 | 118 / 126 | 8.6 / 9.7 |
| | oxinfer before, fast | 124 / 123 | 144 / 137 | |
| | oxinfer after, f32 | 179 / 183 | 195 / 195 | 9.5 / 10.2 |
| | **oxinfer after, fast** | **221 / 216** | **259 / 239** | |
| unsloth UD-IQ3_XXS (11.7 GB) | oxinfer before, f32 | 79 / 81 | 95 / 94 | 11.3 / 12.5 |
| | oxinfer before, fast | 84 / 85 | 102 / 104 | |
| | oxinfer after, f32 | 107 / 110 | 132 / 130 | 12.8 / 13.4 |
| | **oxinfer after, fast** | **237 / 244** | **267 / 259** | |

(Decoding has one path: the tg128 of a build is on its f32 row. Nothing changed in Q8_0's decode
path: its tg128 rows differ by what two rounds of one build differ by. Mainline llama.cpp does
not load unsloth's root files, `check_tensor_dims: tensor 'blk.24.attn_q.weight' not found`, and
the repository no longer has the `Mainline_Support/` copies.)

| RTX 5080, checkpoint | engine | pp512 | pp2048 | tg128 |
|---|---|---:|---:|---:|
| unsloth UD-IQ3_XXS (11.4 GB of weights on the device) | oxinfer | 1695 / 1702 | 1865 / 1895 | 97.9 / 99.6 |
| AtomicChat AD-IQ2_M (8.7 GB; 8.4 GB on the device) | llama.cpp | 2049 / 2051 | 1760 / 1747 | 81.5 / 82.0 |
| | oxinfer before (every pass on the CPU) | 128 | 137 | 13.4 |
| | **oxinfer after** | **1824 / 1846** | **2092 / 2066** | **104.2 / 103.7** |
| ggml-org Q8_0 (27.3 GB of weights: does not fit) | llama.cpp, `-ngl 0 -b 512` | 233 | | 7.7 (tg64) |
| | oxinfer (every pass on the CPU, fast) | 217 | 250 | 9.5 |

**What changed.**

- **A prompt chunk's temporaries are kept for the pass** (CPU, every `prefill_gemm`). A layer
  application took about forty temporaries of megabytes (a chunk of 2048 tokens: 19 MB each, the
  experts' gathered rows and outputs 151 MB) from the allocator and gave them back, 48 times a
  pass, and the process spent its time in the system mapping them again: a pp512 + pp2048 run of
  the int8 expert GEMM took 13 minutes of user time and 45 of system time, and with the outputs
  of one grouped GEMM written once on one thread beforehand (so that its 32 threads no longer
  touched fresh pages) that GEMM went from 55 to 22 ms. The pass now takes them from and gives
  them back to `kernels::Scratch` (the buffers the Qwen-family forward already kept; those that
  are added to are zero-filled across the pool, the others written whole), the int8 activations
  and the f32 GEMM's packed tiles included. Same bits: the logits of the last 64 of 600 prompt
  positions and of 16 greedy steps are byte-identical to master's on Q8_0 and UD-IQ3_XXS
  (`inkling2_cuda_check --cpu --save --all --keep 64`, `cmp`; the final build, with the changes
  below). The prompt columns of the f32 rows above are this change alone (Q8_0 1.6x,
  UD-IQ3_XXS 1.35x).
- **The experts' grouped GEMMs on the int8 VNNI GEMM** (x86-64 with AVX-512 VNNI, under `fast`;
  aarch64 already had its own). Each expert's tokens are rounded to int8 in groups of 16 of their
  own, a pool job is 32 rows of one expert over up to 512 of its tokens, a segment's padding rows
  are skipped. Matrices with a factor as wide as their rows (unsloth's per-expert scales, NVFP4's
  tensor-wide one: 20 of UD-IQ3_XXS's 24 layers have them on both expert matrices) take the int8
  GEMM too, the factor multiplied into each row's sums as the decode kernels do; before, one such
  matrix kept a whole grouped matmul on the f32 GEMM. With the first change in both builds (the
  `ci` profile, medians of 3): Q8_0 pp512 189 -> 212 and pp2048 214 -> 246, UD-IQ3_XXS 117 -> 222
  and 137 -> 255. Against the f32 prefill (the last 64 of 600 prompt positions): mean KL 2.8e-3
  (Q8_0) and 2.6e-3 (UD-IQ3_XXS), the same top token at 64 / 64 and the same 17 greedy tokens;
  with f32 experts and int8 dense matmuls, as before, 2.4e-3 and 3.0e-3 (63 / 64 on UD-IQ3_XXS).
  Without the first change this GEMM was slower than the f32 one (Q8_0 pp512 53-60 against
  104-115): its 32-row jobs write 128 bytes per token each, so the 32 threads wrote the same
  fresh pages at once.
- **NVFP4 blocks unpacked with AVX2.** NVFP4 was the one format of the x86-64 decode kernels
  still on the scalar unpacker. UD-IQ3_XXS (NVFP4 down experts on 20 layers), tg64, two
  alternated rounds: 12.4 / 11.7 -> 13.6 / 12.8 tok/s, the matmuls 67.9 / 67.8 -> 57.8 / 59.8 ms
  a token; the same logits digest and tokens (the unit tests compare the unpacked values and the
  rows with the portable kernel's bit for bit).
- **Q2_0 on the CUDA engine.** The engine had no kernel for ggml's 2-bit Q2_0 (type 42), so
  AD-IQ2_M, whose down experts are Q2_0 on 16 of 24 layers, ran every pass on the CPU, on any
  card. It is now a kind of the engine's kernels like the others. Against the CPU path on the
  RTX 5080 (300 tokens): AD-IQ2_M prefill over every position mean KL 2.2e-6 (6.4e-4 at the
  worst), the same top token at 300 / 300, 32 decode steps against the CPU's f32 prefill KL
  6.2e-10, 17 / 17 greedy tokens; UD-IQ3_XXS prefill KL 4.3e-11 (300 / 300), decode steps
  4.2e-11, 17 / 17, as on the RTX PRO 6000.

**A checkpoint that does not fit the card** keeps every pass on the CPU: the engine wants the
weights, 0.5 GB of activations and 1 GB to spare in the device's free memory and declines
otherwise (`OXINFER_GPU_PLAN_DEBUG=1`: `27.3 GB of weights and 0.5 GB of activations do not fit
in 14.2 GB of free device memory`); nothing is streamed to the device and there is no error.
Q8_0 then runs at the CPU table's speed (the row above, measured with the device present).
llama.cpp fails to load it with `-ngl 99` and fails to create its context with 4 to 11 layers
on the device (13 GB of compute buffers, with `-b 512` too); with `-ngl 0` it runs the prompt's
matmuls on the GPU from host weights (pp512 233-248) and aborts on a 2048-token batch (out of
device memory).

**Where the time goes on the CPU now** (`INKLING2_BENCH_PROF=1`, per parallel region, the `ci`
profile). A prompt, pp2048, fast: UD-IQ3_XXS 3.9 ms a token, of which the matmuls 1.6 (the
experts' grouped GEMMs 1.2, the dense projections 0.5), attention 1.0, the mixes, gates and norms
0.6 and 0.75 outside the timers (convolutions, clips, the caches' rows, copies); Q8_0 4.1 ms
with the same split. A decoded token reads 3.1 GB of UD-IQ3_XXS and 5.3 GB of Q8_0, and the large
matmuls stream at what the machine gives (67-68 GB/s measured with `membench`, see
[performance.md](performance.md#x86-64-cpu-kernels-november-2026)):

| ms a token (GB read, GB/s) | experts | dense projections | LM head | gates' float matmuls | step |
|---|---:|---:|---:|---:|---:|
| UD-IQ3_XXS | 23.1 (1.30, 56) | 22.7 (1.29, 57) | 4.6 (0.32, 69) | 9.3 (0.23, 25) | 80 |
| Q8_0 | 48.6 (3.25, 67) | 23.3 (1.37, 59) | 7.0 (0.49, 70) | 10.0 (0.23, 23) | 110 |

So decoding is bound by memory bandwidth here (5.3 GB at 68 GB/s is 78 ms), and level with
llama.cpp's on Q8_0 (9.5 / 10.2 against 10.0 / 9.4 tok/s). What is not: the 96 message gates of
a token, whose float matmuls (64 x 4608, then two of 2304 x 64) are 194 parallel regions of
1.2 MB at a third of the bandwidth, on the 16-token f32 GEMM tiles with one token in them.

**Where the time goes on the RTX 5080** (`OXINFER_INKLING_PROFILE=1`, UD-IQ3_XXS, CUDA events
around each launch: 12.9 ms a token that way, 10.0 without): a decoded token is about 1290 kernel
launches in one graph, the routed experts 23% of the kernel time (22-40 us a launch), the dense
matvecs and the router 25% (6-16 us), the LM head 3.5%, and the rest in kernels of 4-17 us each:
the mixes 12%, the gates 10%, the convolutions 8%, the norms 5.5%, the residual adds, cache
stores, routing, vector clips and attention 2-3% each. No kernel stands out: the step is a chain
of many short ones, as on Metal.

**Measured and not kept** (this machine): the gates' two tanh per value across the pool for a
decode step (no change: 10.1 / 9.6 against 10.4 / 9.4 ms of mixes and gates a token); transparent
huge pages for the heap (`glibc.malloc.hugetlb=1`: tg64 13.5 against 12.5-13.1 tok/s on the
weights, and pp512 28 against 68, pp2048 87 against 65 tok/s on the temporaries before they were
kept); whole rows instead of 1024-column blocks in the int8 GEMM for the experts' short segments
(no change, measured before the temporaries were kept); the
softmax exponentials of a prompt's attention through `fast_exp` under `fast` (attention 1.0-1.1
against 1.0-1.2 ms a token: the exponentials are not what it costs). The grouped int8 jobs' row
ranges start where every token's outputs cross a cache line (a large `Vec` starts 16 bytes into
one): 3-4% of the grouped GEMM over two rounds, kept.

### DGX Spark (GB10, unified memory)

One NVIDIA DGX Spark ([platforms.md](platforms.md#dgx-spark-aarch64-linux): 10 Cortex-X925 and
10 Cortex-A725, a GB10 sharing the system's 121 GiB, driver 580.173.02 / CUDA 13.0, NVRTC 13.0,
kernel 6.17, Rust 1.100), November 2026, shared with one other job (load averages 1 to 2 before
the GPU runs, up to 16 after the CPU ones). "Before" is master `7e69165`, "after" this work on
top of it, both `--release`, built on the machine; each row is two rounds, the builds in turn
(round 1 / round 2). oxinfer: `examples/inkling2_bench MODEL -p 512,2048 -n 128 -r 3` (a
warm-up, then the median of 3; f32 KV caches) for the speeds, and `oxinfer --model MODEL
--device cuda --no-draft --no-lookup --temp 0 -n 64 --prompt "..."` for the load. Memory taken
is `MemAvailable` before a run less its minimum during it, in GiB, the checkpoint in the page
cache already. llama.cpp: master `94f3af3` built on the machine (CUDA 13.0), `llama-bench -p
512,2048 -n 128 -r 3 -fa 1 -ngl 99`, measured three days before the oxinfer rows. tok/s:

| GB10, checkpoint | engine | weights on the device | model loaded | pp512 | pp2048 | tg128 | memory taken |
|---|---|---:|---:|---:|---:|---:|---:|
| ggml-org Q8_0 (27.8 GB) | llama.cpp | | | 756 | 598 | 30.4 | 28.2 |
| | oxinfer before | 97.6 / 87.9 s | 98.1 / 88.3 s | 813 / 822 | 894 / 893 | 30.6 / 31.8 | 28.0 |
| | **oxinfer after** | **1.6 / 1.5 s** | **2.1 / 2.0 s** | 815 / 819 | **949 / 947** | **32.9 / 33.7** | 28.0 |
| AtomicChat AD-Q4_K (16.5 GB) | llama.cpp | | | 817 | 638 | 36.4 | 17.7 |
| | oxinfer before | 62.0 / 64.0 s | 62.5 / 64.4 s | 885 / 856 | 912 / 922 | 39.4 / 40.4 | 17.2 |
| | **oxinfer after** | **1.0 / 0.9 s** | **1.4 / 1.3 s** | 871 / 878 | **969 / 958** | **41.5 / 42.9** | 17.3 |
| release (NVFP4 / MXFP8 experts, 19.5 GB) | oxinfer before | 19.2 / 19.2 s | 25.8 / 25.7 s | 809 / 840 | 930 / 927 | 32.2 / 33.6 | 30.8 |
| | **oxinfer after** | **1.0 / 1.0 s** | **7.5 / 7.5 s** | 854 / 872 | **984 / 984** | **33.7 / 34.7** | 30.9 |
| unsloth UD-IQ3_XXS (11.7 GB) | oxinfer before | 48.2 / 37.2 s | 57.4 / 37.5 s | 814 / 832 | 861 / 863 | 43.0 / 45.1 | 13.0 |
| | **oxinfer after** | **0.7 / 0.7 s** | **10.9 / 1.1 s** | 828 / 813 | **919 / 903** | **44.3 / 45.8** | 13.0 |

(llama.cpp's mainline has no reader for the release's safetensors nor for unsloth's root files.
Of the release's 7.5 s, 1.0 is the upload and the rest its load on the host, where the NVFP4
experts are repacked. UD-IQ3_XXS's round 1 was the first load of the file after its download.)

**What changed on the GPU.** Each applies to devices that report
`CU_DEVICE_ATTRIBUTE_INTEGRATED` only; a discrete card runs what it ran.

- **Weight pages read before the uploads.** On such a device the checkpoint is mapped
  ([platforms.md](platforms.md#cuda-speed-and-memory-on-the-gb10)), and the driver copies host
  pages that are not in the process's page table yet at 0.3 GB/s. The engine copies its weights
  with driver bindings of its own and was not covered by the page pass of the language models'
  uploads: Q8_0's 27.3 GB took 88 to 98 s to reach the device, and a first answer 93 to 115 s.
  Every weight's pages are now read first, in one pass of the thread pool (0.1 s for 27.3 GB
  in the page cache): 1.5 s for the upload, and a first answer (88 prompt tokens, 64 generated)
  in 6 to 10 s of wall time.
- **Output pages written before the downloads.** A pass's hidden states, a prompt's logits and
  a session's caches come down into buffers just allocated. Buffers of 1 MB and more have their
  pages written first: the copies of six 2048-token prompt passes took 310 ms and take 6 (the
  pp2048 column: +5 to +7%), and a 2048-position session moves to the host in 0.15 s (491 MB).
  A decode step's two copies (9 KB of hidden state, 800 KB of logits) were 9 and 21 us a token
  and are left alone.
- **A lane per block in the decode kernels** (`LANE_BLOCKS` in `inkling_cuda.cu`,
  `OXINFER_INKLING_LANES=0/2/4`, 2 by default here). The matvecs, the routed experts' gate / up
  and down rows and the LM head were bound by their loads and arithmetic, not by the memory: a
  lane took 4 values of every block of 32 and decoded the block's scale again each time. A lane
  now takes whole blocks, sums a block's stored values against the input unscaled and scales
  each 16's sum once (the GEMMs' `dqi` / `dqs`), and a block of the input is loaded once for two
  rows. Rows here are 72 or 36 blocks, not a multiple of a warp's 32 lanes, so a warp takes
  several row groups, each starting its lanes `blocks mod 32` further round: every lane walks
  the same number of blocks. The float formats keep a lane per 4 values (bf16 reads at 227 GB/s
  that way, 112 with a lane per block). The same build with the lanes off and on, two rounds:

  | tg128 tok/s (4-token pass, ms) | lanes off | 2 (default) | 4 |
  |---|---:|---:|---:|
  | ggml-org Q8_0 | 31.8 / 31.3 (83.8 / 86.0) | 33.7 / 32.8 (78.0 / 80.4) | 33.0 / 32.0 (72.1 / 75.5) |
  | AtomicChat AD-Q4_K | 39.8 / 37.5 (57.9 / 60.4) | 43.1 / 41.4 (55.0 / 57.2) | 39.9 / 38.3 (53.0 / 55.9) |
  | release | 23.6 / 30.9 (119.5 / 87.7) | 33.9 / 32.8 (84.5 / 85.5) | 33.9 / 33.2 (82.2 / 83.7) |
  | unsloth UD-IQ3_XXS | 45.3 / 45.3 (47.2 / 47.6) | 46.3 / 46.0 (50.0 / 50.4) | 40.6 / 40.4 (47.1 / 47.1) |

  The kernels alone on Mini's shapes with random weights (`cargo test --release --lib
  inkling::cuda::tests::bench_decode_kernels -- --ignored --nocapture`, one token, us before /
  after: 8 experts' gate / up and down; a layer's six projections; the LM head): Q8_0 375 / 338,
  116 / 107, 2595 / 2351; Q4_K (Q5_0 down rows) 235 / 208, 77 / 68, 1600 / 1337; Q5_0 260 /
  220, 86 / 70, 1734 / 1441; IQ3_XXS 182 / 160, 56 / 51, 1090 / 915; NVFP4 219 / 186, 73 / 64,
  1464 / 1153; FP8 E4M3 343 / 332, 109 / 106, 2297 / 2267. One file loses on verification
  passes: UD-IQ3_XXS's 4-token pass is 6% slower with the lanes (its one-token step 2% faster).
  Plain decoding is the default on CUDA, so the lanes stay on for every file.

**Where a decoded token goes on the GB10** (`OXINFER_INKLING_PROFILE=1`, CUDA events around
each launch, Q8_0: 35.7 ms a token that way, 30 without). Per token: the experts' gate / up
rows 10.8 ms and down rows 5.3 (48 launches each), the layers' projections 5.7, the output
projections and the LM head 4.2, the message gates 2.1, the mixes 1.7, the convolutions 1.1,
the norms 0.8, the router 0.5, and 1.8 for the routing, cache stores, residual adds, vector
clips and attention together. The experts read 3.25 GB a token in 16.1 ms, 202 GB/s, where a
kernel that only reads reaches 220 on this device: a Q8_0 token is 5.1 GB, 23 ms at that rate,
and decodes in 30. On the release the bf16 dense matrices and head are 47% of the kernel time
and the NVFP4 experts 27%. A 2048-token prompt (2.2 s) is 59% the split GEMMs (`gemmi_8`), 13%
the tiled attention, 6% the gates' low-rank projection, 5% the convolutions, 3% the router's
f32 matvec.

**Context.** Q8_0 after 8192 and 32768 tokens of a pseudo-random prompt (`inkling2_cuda_check
--prompt-len 2048 --chunk 1024 --steps 128 --depth D`, one run each): pp2048 785 and 533 tok/s,
tg128 24.9 and 20.8. With the caches filled with placeholder rows (`inkling2_ctx_bench`, 64
tokens, three runs): 29.2 to 29.9 tok/s at 8192 and 24.1 to 25.1 at 32768 (30.9 at 2048, one
run); `--kv f16` 31.6 and 28.6 (one run each). With f16 caches at no depth: pp2048 929, tg128
32.5.

**Memory.** A GGUF file takes its size once (the device's copy; the mapped file is page cache
the system takes back) plus about 2 GiB of activations and caches: 28.0 GiB for Q8_0's 25.9, as
llama.cpp (28.2). The release takes 30.8 GiB for 18.2: its NVFP4 experts are repacked into
ggml's blocks in the process's own memory at load, and the device holds a second
copy of them (the 10.5 GiB the release takes beyond what a GGUF file does). Not changed here:
the CPU path reads the host's copy whenever a pass leaves the device (a session it cannot hold,
interventions, `OXINFER_GPU_DECODE_CHECK`).

**The CPU** (20 threads; `inkling2_bench --cpu -p 512,2048 -n 64 -r 2`, "fast"
`OXINFER_PREFILL_GEMM=fast`; llama.cpp `llama-bench -p 512 -n 64 -r 2 -t 10` on a build without
CUDA, the same revision as above). tok/s, round 1 / round 2:

| CPU, checkpoint | engine | pp512 | pp2048 | tg64 | memory taken |
|---|---|---:|---:|---:|---:|
| ggml-org Q8_0 | llama.cpp, 10 threads | 48.0 | | 9.4 | |
| | llama.cpp, 20 threads | 51.1 | | 2.5 | |
| | oxinfer before, f32 | 81.8 / 78.2 | 85.3 / 85.5 | 16.3 / 16.6 | 26.8 (prompts in chunks of 2048: 32.5) |
| | oxinfer before, fast | 166 / 165 | 165 / 164 | | |
| | **oxinfer after**, f32 | 78.5 / 75.0 | 87.2 / 86.3 | **19.0 / 19.1** | 26.5 (32.7 to 33.2) |
| | oxinfer after, fast | 164 / 164 | 166 / 167 | | |
| release | oxinfer before, f32 | 80.6 / 80.6 | 87.5 / 86.7 | 14.5 / 14.9 | 19.3 (25.5) |
| | oxinfer before, fast | 82.4 / 79.8 | 86.8 / 87.0 | | |
| | **oxinfer after**, f32 | 80.8 / 80.7 | 86.4 / 87.6 | **15.6 / 15.8** | 19.3 (25.5) |
| | oxinfer after, fast | 82.5 / 80.4 | 88.1 / 87.4 | | |

- **The message gates of a short pass as dot products.** A decoded token runs 96 gates, each
  three float matmuls (64 x 4608, then two of 2304 x 64: 2.4 MB) and two tanh per output. For
  one token they went through the prompt GEMM's tiles in three parallel regions with the tanh
  on the calling thread: 55 us for the low-rank rows, 27 for forget / gain and 38 for the tanh
  mix, 11.5 ms of a 69 ms token. Passes under 8 tokens now take two regions (`gate_rows`): the
  low-rank rows as plain dot products, then each output's two dot products with its tanh mix;
  the mixes, gates and norms go from 12.6 to 3.7 ms a token. Prompts keep the GEMMs, and
  `OXINFER_INKLING_GATE_ROWS=0` keeps them for short passes too. Not specific to this machine:
  on the Threadripper 9970X above (Q8_0, the `ci` profile, 48 tokens, off / on alternated twice,
  load 9 to 30) 10.1 and 9.5 tok/s with the GEMMs, 10.8 and 10.4 with the rows, the mixes, gates
  and norms 11.9 and 14.1 against 6.0 and 6.2 ms a token.
- Decoding is not faster with fewer threads here (10 / 18 / 20 threads: 14.7 / 14.3 / 14.1
  tok/s on the tree of three days before), where llama.cpp falls from 9.4 to 2.5 tok/s with the
  efficiency cores in.
- **Not done: the release's prompts on the int8 GEMM.** On aarch64 the int8 prompt GEMM has no
  layout for NVFP4 (its scales per 16 are integers, NVFP4's are E4M3 values) and declines a
  matrix with a factor as wide as its rows, so under `fast` the release's experts stay on the
  f32 GEMM beside its bf16 dense matrices: 80 to 88 tok/s either way, where Q8_0 goes from 75-87
  to 164-167. (x86-64 has both since `e4a8ec4`.)

**Agreement.** `inkling2_cuda_check`, pseudo-random prompts of 300 tokens (`--seed`), every
prompt position and 32 forced decode steps:

| Against | checkpoint (prompts) | prompt, every position | decode steps | greedy tokens |
|---|---|---|---|---|
| master on the GPU | ggml-org Q8_0 (2, and 3 on the tree of three days before) | mean KL 6.8e-13 to 7.2e-13, largest logit difference 9.5e-6, same top 300 / 300 | 3.0e-13 to 6.1e-13, 32 / 32 | 33 / 33 |
| | release (3) | bit-identical | 3.2e-13 to 6.4e-13, 32 / 32 | 33 / 33 |
| | AtomicChat AD-Q4_K (1) | 7.0e-13, 300 / 300 | 5.0e-13, 32 / 32 | 33 / 33 |
| | unsloth UD-IQ3_XXS (1) | 8.4e-13, 300 / 300 | 4.5e-13, 32 / 32 | 33 / 33 |
| master on the GPU, `OXINFER_INKLING_LANES=0` | all four (2, 3, 1, 1) | bit-identical | bit-identical | |
| the CPU's f32 prompt GEMM | ggml-org Q8_0 (2) | 4.2e-11, 300 / 300 | prompt tokens fed as steps: 4.3e-11 to 4.4e-11, 32 / 32 | 17 / 17 |
| | release (3) | 4.1e-11 to 4.2e-11, 300 / 300 | 4.4e-11 to 4.5e-11, 32 / 32 | 17 / 17 |
| | AD-Q4_K (1) / UD-IQ3_XXS (1) | 4.2e-11 / 4.3e-11, 300 / 300 | 4.4e-11 / 4.6e-11, 32 / 32 | 17 / 17 |
| the CPU's decode steps (int8 activations) | Q8_0 (2) / release (3) / AD-Q4_K (1) / UD-IQ3_XXS (1) | | 6.6e-4 to 1.2e-3 / 4.9e-4 to 1.1e-3 / 6.4e-4 / 1.9e-3, 16 / 16 each | |

(The prompt's logits move on the GGUF files because the LM head of the last positions is a
matvec; the release's head is bf16, which keeps its kernel.) The CPU's gates sum in another
order, and its decode kernels round activations to int8, so a decode step moves by that
rounding's size: against master on the CPU, three Q8_0 prompts and 32 forced steps, mean KL
2.1e-4 to 7.2e-4 with the same top token on 96 of 96 and the same greedy tokens, the prompt's
logits bit-identical; against the f32 prompt GEMM on 64 prompt positions fed as steps, mean KL
3.9e-3, 1.7e-3 and 1.8e-3 (3.4e-3, 1.4e-3 and 1.8e-3 before) with the same top token on 181 of
192 (182 before). On the release, whose gates are bf16 and take the same dot kernel either way,
the 64 decode steps of the bench have the same logits digest before and after. `gate_rows` is
held to 2e-5 of its f64 definition, and the lane kernels of every weight format to the bounds
of the others (`matvecs_and_gemms_match_definition`, `moe_matches_definition`: rows of 16, 72
and 36 or 40 blocks, 8 and 40 for the experts).

**Measured and not kept** (this machine): the first lane-per-block kernels, which kept `dq`'s scaled
values (the experts' launches of a layer: NVFP4 232 -> 257 us, FP8 356 -> 399, the others 1 to 8%
better); a lane per block for the float formats (bf16 experts 562 -> 1136 us); four rows a warp
instead of two (the table above: better on 4-token passes, no better or worse on one-token steps);
16 / 8 to 128 / 64 splits of a token's keys in the attention where the kernels take 32 / 16 (29.1 to
29.5 tok/s at 8192 tokens against the default's 29.2 to 29.9, and 30.8 to 31.1 against 30.9 at
2048); decode steps launched op by op instead of as a graph (29.1 against 32.8 to 33.7 tok/s); the
experts' scalar activations of a short pass in one parallel region on the CPU (16.5 -> 18.2 tok/s on
the tree of three days before, the same logits; master's `2b05da1` does it per expert, so it was
dropped at the rebase). The prompt GEMMs (`gemmi_*`, 59% of a prompt) were measured later
[on the Mini GGUFs](#grouped-expert-prompts-on-gb10). The tiled attention and one copy of
the release's NVFP4 experts remain untested here.

**What the exact prompt costs, and what it gives (December 17).** The engine's prompt GEMMs
take exact operands by default and half-precision ones with `gpu_exact=0`
(`OXINFER_GPU_EXACT=0`); `--prefill-gemm` does not reach this engine (measured: the same
speeds with `prefill_gemm=exact`). Mini AD-Q4_K on a DGX Spark, `parity_bench MODEL
pp=100,1000,8000 tg=0 reps=3 device=cuda lookup=0 draft=none mtp=0`, best of 3, two rounds in
turn:

| prompt tokens | 100 | 1,000 | 8,000 |
|---|---:|---:|---:|
| the default (exact operands), tok/s | 333 and 330 | 962 and 957 | 850 and 847 |
| `gpu_exact=0` | 403 and 399 | 1209 and 1200 | 1047 and 1042 |
| what the exact prompt costs | 17% | 20% | 19% |

And the texts: 200 greedy tokens after sixteen raw prompts of 45 to 1,755 tokens (a question,
code, a story, French, SQL, a proof, ten cuts of this repository's documents) and after 3,000
tokens of a document, CUDA against the CPU (`pf_check`, `n=200 top=0 lookup=0 draft=none
mtp=0`): the default gives the CPU's text on **17 of 17**, `gpu_exact=0` on 3 (the others part
at token 4 to 199, eight of them before token 50). So the exact prompt costs more than the 10
to 15% a default is otherwise allowed, and it stays the default: it was chosen for what the
half-precision operands do to this model's routes (above), and the texts say the same on this
machine. `gpu_exact=0` is the switch for a prompt read 20 to 25% faster.

#### Grouped expert prompts on GB10

Inkling-2-Mini can use the split activations directly for Q8_0,
Q4_K and Q5_0 expert projections. Each warp reads matrix fragments
from shared memory with `ldmatrix`. When at most 32 tokens select
an expert in a tile, half the warps skip the matrix products while
still loading weights. The usual split GEMM handles calls without
split activations.

The figures below are tokens/s from `inkling2_bench` on one DGX
Spark. Both builds used `--profile ci --no-default-features --features gpu`
with ggml-org's Q8_0 and AtomicChat's AD-Q4_K. Each run uses one
warmup followed by the median of three passes. The second run
reverses build order. `tg16` uses one session as a control.

| GGUF | Tokens | Earlier | Grouped |
|---|---:|---:|---:|
| Q8_0 | pp32 | 120.1 / 114.5 | 122.5 / 129.1 |
| Q8_0 | pp64 | 204.6 / 163.8 | 209.8 / 217.2 |
| Q8_0 | pp192 | 483.3 / 510.6 | 508.3 / 511.4 |
| Q8_0 | pp512 | 820.8 / 843.6 | 849.3 / 863.6 |
| Q8_0 | pp1024 | 932.6 / 998.4 | 997.4 / 994.9 |
| Q8_0 | tg16 | 32.4 / 32.8 | 32.9 / 32.7 |
| AD-Q4_K | pp32 | 161.6 / 164.5 | 175.6 / 175.2 |
| AD-Q4_K | pp64 | 275.5 / 280.2 | 296.5 / 297.0 |
| AD-Q4_K | pp192 | 602.0 / 610.2 | 651.2 / 653.0 |
| AD-Q4_K | pp512 | 912.1 / 905.5 | 978.6 / 967.2 |
| AD-Q4_K | pp1024 | 996.8 / 1002.0 | 1038.8 / 1045.3 |
| AD-Q4_K | tg16 | 41.4 / 41.5 | 40.9 / 41.5 |

For AD-Q4_K the gain in mean prompt throughput ranged from 4.3%
at 1,024 tokens to 7.6% at 32 and 192.
The earlier Q8_0 rates varied at 64 and 1,024 tokens. At 1,024
the second run was slightly faster on the earlier build.

For each GGUF, `inkling2_cuda_check --all` saved identical logits
at every position of 67- and 777-token prompts and 12 decode steps
after each, in chunks of up to 512 prompt tokens. Kernel tests also
compared nine tile lengths between one and 64 rows, including both
gate layouts and weighted down projections.

The grouped prompt path also handles IQ2_XXS, IQ2_XS, IQ3_XXS,
IQ4_NL, IQ2_S and NVFP4. IQ2_XS, IQ2_S and NVFP4 can unpack
signed bytes for the matrix fragments and skip a second 16-row
product when the first one covers the expert's tokens.

These are prompt and decode tokens/s on the same type of Spark,
with unsloth's UD-IQ3_XXS GGUF and the original NVFP4 checkpoint.
Each run used the median of five passes after a warmup. The second
run reversed build order.

| Inkling-2-Mini | Tokens | Earlier | Grouped |
|---|---:|---:|---:|
| UD-IQ3_XXS | pp32 | 157.8 / 162.8 | 180.6 / 180.6 |
| UD-IQ3_XXS | pp64 | 275.8 / 278.3 | 308.7 / 306.6 |
| UD-IQ3_XXS | pp192 | 569.0 / 588.4 | 650.5 / 652.1 |
| UD-IQ3_XXS | pp512 | 867.8 / 886.0 | 952.2 / 949.8 |
| UD-IQ3_XXS | pp1024 | 971.8 / 977.5 | 1029.1 / 1027.4 |
| UD-IQ3_XXS | tg16 | 45.5 / 45.7 | 45.4 / 45.4 |
| NVFP4 | pp32 | 168.2 / 167.5 | 163.6 / 165.8 |
| NVFP4 | pp64 | 288.4 / 292.6 | 292.0 / 293.7 |
| NVFP4 | pp192 | 628.3 / 625.0 | 624.7 / 644.6 |
| NVFP4 | pp512 | 958.9 / 958.4 | 989.9 / 986.4 |
| NVFP4 | pp1024 | 1046.3 / 1049.6 | 1087.9 / 1108.8 |
| NVFP4 | tg16 | 34.7 / 34.5 | 34.3 / 34.5 |

The grouped path improved mean IQ3_XXS prompt rates by 5.5–12.7%.
On NVFP4 the benefit was clearer at 512 and 1,024 tokens (3.1% and
4.8%). At 32 tokens it cost 1.9%.

For both checkpoints all logits matched bit for bit in the same
67- and 777-token prompt checks. The 16-step greedy runs also
produced the same tokens and logit digest.

```sh
INKLING2_BENCH_SUM=1 target/ci/examples/inkling2_bench "$MODEL" \
    -p 32,64,192,512,1024 -n 16 -r 5
```

#### Grouped expert decode on GB10

For batches of 2 to 16 sessions, the Q4_K gate kernel and the Q5_0
and Q8_0 down kernels request two blocks of 256 threads per SM when
`OXINFER_INKLING_LANES` is 2, the GB10 default. In a kernel test
this reduced the Q4_K gate's register count from 157 to 128 per
thread and removed an eight-byte local allocation per thread in
each down kernel.

The following aggregate tokens/s are from `inkling2_bench` on
Inkling-2-Mini. Each session starts with 64 pseudorandom tokens.
Each run measures 40 steps after one warmup and uses the median
step time. The second run reverses build order.

| GGUF | Sessions | Earlier | With two blocks |
|---|---:|---:|---:|
| Q8_0 | 2 | 50.0 / 49.6 | 50.6 / 50.0 |
| Q8_0 | 4 | 71.6 / 71.0 | 73.0 / 72.3 |
| Q8_0 | 8 | 80.3 / 77.3 | 81.5 / 79.1 |
| Q8_0 | 16 | 90.1 / 87.6 | 92.1 / 92.8 |
| AD-Q4_K | 2 | 57.2 / 56.8 | 62.2 / 60.8 |
| AD-Q4_K | 4 | 77.9 / 77.4 | 87.3 / 86.0 |
| AD-Q4_K | 8 | 83.0 / 82.3 | 89.2 / 90.5 |
| AD-Q4_K | 16 | 92.7 / 91.1 | 103.8 / 105.2 |

At 16 sessions mean throughput rose by 4.1% on Q8_0 and 13.7%
on AD-Q4_K. With `INKLING2_BENCH_CHECK=1` the batched logits
matched solo steps bit for bit at 1,218 positions per GGUF. We also
checked 7, 9 and 12 sessions so a group can end in a partial window.

## Speculative decoding

A session goes back up to 64 positions (`Inkling2Session::truncate`: the convolutions read
their last inputs from rings of `kernel - 1 + 64` rows indexed by position, the sliding windows
keep 64 positions more), so a rejected draft is undone exactly. Three drafters:

- **The release's MTP head** (`--mtp`, `mtp=1`; `mtp.safetensors` beside the release) and
  **unsloth's conversion of it** (`--draft PATH` or `--draft auto`, `draft=...`:
  `dspark-Inkling-2-Mini-Q8_0.gguf` at the root of `unsloth/Inkling-2-Mini-GGUF`, found beside
  unsloth's files and, for the release and ggml-org's files, in the download cache). They are the
  same 3-layer block drafter (`src/inkling_draft.rs`), run by the DSpark decoder
  (`crate::dspark`), as llama.cpp's `graph_inkling2` (ggml-org/llama.cpp PR 32218, `src/models/
  dspark.cpp`; transformers has no definition of it): per draft layer a softmax mix (one row of
  `fuse_weight`) of the target's streams entering applications 5, 23 and 41 and of its
  final-normed output, normed (`dflare_norm`) and projected by the layer's own context
  projections into its key / value cache; a block of the anchor and 7 mask rows through 3 Qwen3-
  style layers (RoPE theta 1e6, non-causal, windows of 1024 on layers 0 and 2) and the target's LM
  head; and a recurrent head (rank 256, `rnn_proj` over `[state, markov_w1[prev], hidden,
  context]`) whose correction also goes through the target's LM head (run here as one product with
  `head * hidden_out`, `[vocab, 256]`, made once from the target's head). The GGUF and the
  safetensors tensors were checked to be the same values (the fuse weights, norms and mask
  byte for byte after the upcast). That GGUF is the conversion of llama.cpp's pull request,
  which unsloth now keeps as `dspark-Inkling-2-Mini-Q8_0_Old.gguf` (402 MB, 54 tensors). The
  `dspark-Inkling-2-Mini-Q8_0.gguf` of unsloth (504 MB) and of
  `AtomicChat/Inkling-2-Mini-GGUF` since December 2026 is the merged converter's
  (`conversion/inkling2.py`, 58 tensors), read too: the mix rows already softmaxed, one tensor
  per layer (`blk.N.ctx_mix`, `markov_ctx_mix`); `markov_w2` `[200058, 256]` and its bias, the
  product with the target's unembedding already made over the tokens alone (used as it is, so
  nothing is made from the target's head); `markov_w1` over the tokens alone; the mask row
  copied per slot (`[7, 2304]`); the window written as 1025 (llama.cpp's count includes the
  anchor); and the target's embedding norm (`token_embd_norm`, not read: the target has it).
  Checked on `unsloth/Inkling-2-Mini-GGUF:UD-IQ2_XXS` (8.5 GB, CPU, a code prompt, 96 tokens,
  greedy, `--no-lookup`): unsloth's new file, its `_Old` file and AtomicChat's file each give
  the plain greedy text, and the same drafts (55 of 119 accepted with 3 fixed drafts, 61 of 195
  with 6, 2.40 and 2.82 tokens per forward, for all three). Speed on that CPU (64 cores, shared
  with other jobs): 13.4-14.7 tok/s plain, 12.8-17.2 with the cost-aware default rounds,
  10.6-13.6 with 3 fixed drafts, so no gain there, as above. A tiny random drafter written in
  both layouts drafts as its `mtp.safetensors` does
  (`inkling::tests::gguf_drafts_match_the_release_drafter`).
- **Prompt lookup** (`--lookup`, `lookup=1`, on by default as for the other families).

On the CPU a round verifies at most 6 drafts (`inkling::MAX_DRAFT`): a pass of up to 7 tokens
stays on the CPU's decode kernels, routed experts included, whose rows are those of one-token
forwards bit for bit; an 8-token pass takes the prefill path, which rounds differently (greedy
output then drifted at near-ties) and costs several times more. When the passes run on the GPU,
whose passes of up to 16 tokens give one-token results, the bound is 15
(`Inkling2Model::max_draft`; the drafter's block gives 7).

Greedy output with each drafter is the plain greedy output token for token: 45 runs (3
checkpoints x code / prose / chat x lookup, cost-aware draft, 3 and 6 fixed drafts; 96 tokens,
`--no-system`) all gave the plain text. Acceptance (drafts accepted / drafted, tokens per
target forward; CPU, `--draft-tokens N --mtp-fixed`):

| Checkpoint, drafter | code, 3 drafts | prose, 3 | chat, 3 | code, 6 | prose, 6 | chat, 6 |
|---|---|---|---|---|---|---|
| ggml-org Q8_0, unsloth's Q8_0 draft | 51%, 2.50 | 43%, 2.26 | 35%, 2.02 | 35%, 2.97 | 26%, 2.44 | 20%, 2.16 |
| release (NVFP4), `--mtp` (bf16) | 47%, 2.38 | 51%, 2.50 | 35%, 2.02 | 31%, 2.79 | 31%, 2.79 | 20%, 2.16 |
| unsloth UD-IQ3_XXS, unsloth's Q8_0 draft | 49%, 2.44 | 35%, 2.02 | 45%, 2.32 | 27%, 2.57 | 18%, 2.07 | 25%, 2.44 |

On the CPU none of it pays: the experts make a verification pass cost nearly its token count in
one-token steps (each token reads 8 experts of 128 of its own; a pass of 4 tokens took 140-290
ms against 50-70 for one token, of 7 tokens 160-380 ms), so 2-3 tokens per forward decode slower
than plain steps. The default cost-aware rounds therefore fall back to plain steps after a few
probes (1.1-1.6 tokens per forward, within 10-30% of plain decoding on a machine at load 15-33;
the draft's first pass also builds its head product, about 0.5 s). Prompt lookup found few matches
on these prompts (1.01-1.13 tokens per forward).

On the GPU the whole draft pass is one Metal submission (`src/metal_inkling_draft.rs`): the 3
layers over the block on the decode library's multi-token matvecs, RoPE, the block's attention
over a device copy of the draft's cache, the target's LM head over the draft rows, and the
recurrent head's chain with each slot's greedy token chosen on the device (its logits come back
for the acceptance rule; a sampled choice other than the slot's first maximum ends the block
there). The context of committed positions is injected in a second submission (0.3 ms), and the
device cache follows the host's (which stays authoritative: rows it gained otherwise are uploaded
first). A draft pass of 3 slots takes 3.2-3.4 ms on the GPU, 4-5 ms in all (12-18 ms before, with
one submission per matmul of 4 rows). The drafts are the CPU drafter's: the same acceptance, token
for token, on the runs checked.

**Against the reference.** llama.cpp's implementation (PR 32218 at 0a9105de, built here:
`llama-speculative-simple --spec-type draft-dspark --spec-draft-n-max 3`, greedy) and oxinfer
on the same raw prompts (the chat template's rendering of one user turn, thinking effort 0.9)
with ggml-org Q8_0 and unsloth's draft accept the same share of 3 drafts: 78% / 77% on code
(89 / 88 of 114), 47% / 48% on prose, 38% / 35% on chat. A line-by-line reading of the two found
no difference either: the head's state starts at zero each round and is carried slot to slot,
`prev` is the anchor then each slot's first maximum; the head's context is the mix of position
`n - 1` (the last position the target ran); the features are the streams entering visits 5, 23
and 41 of the 48 (a later pass of the loop restarts from the prelude's output, as here) and the
final-normed output; the block is always 8 rows (later mask rows change earlier predictions
through the non-causal attention), drafts read rows 1..7 (`sample_from_anchor` false). The lower
acceptance in the table above is that of its prompts (rendered without the effort line, the
model answers without thinking; a thinking preamble restates the request, which the drafter
predicts well). oMLX's 63-65% on code are on its own prompts.

**One-time costs.** The head's product with the target's LM head (`[vocab, 256]`) took 250-320
ms in the first draft pass, a quarter of a 128-token reply's decoding: 44 ms of LM head and
200+ ms of a single-threaded transpose. Transposed in parallel tiles and made at the end of the
prefill with the device drafter (51 ms in all), it no longer counts in decoding.

**Draft length.** The cost-aware rounds drafted the whole block (7) whenever they drafted, then
verified the most profitable part; but a draft pass on the GPU costs more for more drafts (its
head runs once per slot, reading the 103 MB product each time). They now also choose how many to
draft: the length with the most expected tokens per second, from each slot's recent acceptance
rate given the slots before it were accepted (decayed over about 30 rounds) and the measured
cost of drafting and verifying each length; one round in 8 drafts one more, so the next slot
stays measured (`dspark::Adaptive::best_k`). A/B against the whole block (256 tokens, Q8_0,
load 5): code 79.1 / 78.6 -> 80.1 / 79.9 tok/s, prose 60.9 / 60.3 -> 68.2 / 67.8, chat 53.3 /
49.5 -> 54.7 / 47.1 (both near plain: few draft rounds).

Decode tok/s on the GPU (same raw prompts, 256 tokens, load 4-8; every output the plain greedy
text; "3 drafts" is `--mtp-fixed --draft-tokens 3`, "auto" the default cost-aware rounds):

| Checkpoint, drafter | | plain | 3 drafts | auto |
|---|---|---:|---:|---:|
| ggml-org Q8_0, unsloth's draft | code | 55-58 | 70-85 | 65-81 |
| | prose | 55-58 | 51-53 | 60-65 |
| | chat | 56-57 | 45-46 | 54-55 |
| release, `--mtp` | code | 55.8 | 84.0 | 80.4 |
| | prose | 51.6 | 56.3 | 53.5 |
| | chat | 49.9 | 53.1 | 48.3 |
| unsloth UD-IQ3_XXS, its draft | code | 62.5 | 57.7 | 58.0 |
| | prose | 54.1 | 44.4 | 54.2 |
| | chat | 59.3 | 43.7 | 58.3 |

(At 128 tokens, Q8_0: code 58.5 -> 93.8-95.8 with 3 drafts, prose 57.9 -> 71-77, chat even.)
Drafting pays where the drafts are accepted (code: +45-65%); on prose and chat (35-48% of 3
drafts) it is about even, and the cost-aware rounds stay near plain speed where it does not pay.
At 4 bits (UD-IQ3_XXS) a verification pass of 4 tokens costs two steps (32 against 15 ms: the
experts the tokens do not share), so even code loses with fixed drafts; the cost-aware rounds
keep plain speed there.

**On an M3 Ultra** (Mac Studio, 96 GB, 80 GPU cores; December 2026, other jobs on the machine;
three prompts of 30 to 42 tokens, code, prose and chat, with `--no-system --temp 0
--prompt-cache none`, 128 tokens, two or three runs each) the drafter does not pay, on any of
three files: a plain step is fast there (11 ms) and a pass of several tokens costs most of its
tokens in steps (`AD-Q4_K`: a verification pass of 4 tokens 32 ms, 2.8 steps, and a draft pass
of 3 slots 8 ms, where an M5 Max verifies 4 tokens in 1.6 to 2 steps). Decode tok/s, the
drafter the merged-layout `dspark-Inkling-2-Mini-Q8_0.gguf` (504 MB) on the GPU, "3 drafts"
`--mtp-fixed --draft-tokens 3`, "auto" the cost-aware rounds, both with `--no-lookup`:

| | | plain | 3 drafts | auto | prompt lookup alone | lookup and auto |
|---|---|---:|---:|---:|---:|---:|
| `AtomicChat/Inkling-2-Mini-GGUF:AD-Q4_K` (16.5 GB) | code | 88.9-89.4 | 54.3-55.7 (40% of 171 accepted, 2.19 tokens a forward) | 81.9-85.7 | 90.5-91.1 | 81.1-82.6 |
| | prose | 87.3-89.5 | 49.2-49.3 (33% of 189, 1.95) | 84.6-86.7 | 89.2-89.6 | 84.7-87.4 |
| | chat | 84.3-89.3 | 55.6-56.7 (42% of 168, 2.23) | 78.2-85.0 | 88.0-90.2 | 70.2-81.3 |
| `ggml-org/Inkling-2-Mini-GGUF:Q8_0` (27.8 GB) | code | 89.7-90.3 | 67.8-67.9 (50% of 153, 2.49) | 83.5-88.5 | 92.2-93.2 | 88.2-88.6 |
| | prose | 91.4-91.8 | 58.2-59.7 (40% of 171, 2.15) | 80.4-86.5 | 92.7-92.9 | 85.9-86.3 |
| | chat | 91.8-92.0 | 60.5-62.4 (43% of 166, 2.27) | 86.3-87.1 | 92.4 | 86.7-88.0 |
| `unsloth/Inkling-2-Mini-GGUF:UD-IQ3_XXS` (11.7 GB) | code | 96.1-98.7 | 56.6-58.4 (38% of 177, 2.12) | 88.0-88.9 | 97.5-98.9 | |

The whole draft pass ran on Metal (`[inkling draft: on the device: true]` with `OXINFER_DEBUG`).
The cost-aware rounds draft little and stay 2-10% under plain decoding, and under prompt lookup
alone by as much when both are on; over replies of 426 to 512 tokens (`-n 512`, AD-Q4_K, two
runs each) 84.7-87.0 tok/s against 87.5-88.8 plain, and 84.1-87.0 with prompt lookup beside
the drafter against 87.5-89.2 with prompt lookup alone. So the drafter is not a default on this
class of GPU (**By default on the GPU**, below).

Every one of these runs gave the plain greedy text of its prompt (65 at 128 tokens over the
three files, 18 at 426 to 512 tokens on AD-Q4_K: the drafter alone, prompt lookup alone, and
both), and so did the 9 through the engine's sessions (the CLI with a prompt cache, whose
prefill differs: 128 tokens with the drafter, with prompt lookup, and with both, against
`--no-draft --no-lookup`). Before `ink_row_acc` added a row's blocks as the decode library's
matvecs do, they did not on this GPU: 11 of the same 18 long runs left the plain text part of
the way (with the shader as it was, the same build otherwise), and through the engine's sessions
the code reply with the drafter, with prompt lookup, and with both parted from the plain reply
at character 331. A pass of several tokens did not give the logits of one-token passes
(`inkling2_bench MODEL --exact 2,4,8` on AD-Q4_K: 44-68% of the logits differed, by at most
8.6e-6; the stream entering the second layer application already, in 8285 of 9216 values of a
4-token pass, `--exact-layers 1`), so a verified token could differ from the chained plain
pass's at a near tie. The attention's output projection was the cause: one-token passes run it
in `ink_mvc_*` with the convolution after it, passes of several tokens on the decode library's
`mvk_*`, and a Q8_0 block's dot product (this file's attention matrices) ends in a product by
the block's scale, which the M3 Ultra's compiler fused with the row's running sum in the first
and which the second adds rounded (contraction off, `mv_acc`). Both add the rounded product
now: 0 logits differ for passes of 2, 4, 8 and 16 tokens after 64 and 200 tokens, on AD-Q4_K,
and of 2, 4 and 8 on Q8_0 and UD-IQ3_XXS, nor does a value of the streams entering layer
applications 1 and 48 (`--exact-layers 1,48`). A tiny checkpoint shows it only when a lane of that kernel sums more than
one block of a row (`tests/inkling_exact_metal.rs`: 8 heads, int8 matrices; 969 of 1000 logits
of a 2-token pass differ with the kernel as it was), which is why the tiny tests below, with 4
heads, did not.

Passes of more than 16 tokens are prefill's (verification passes take at most 16): their dense
products take half-precision operands, so they are the one-token passes' within that rounding,
not bit for bit. `--exact 17` and up reported logits 6 to 24 apart on this file all the same,
before and after `ink_row_acc`, and that was not rounding: the engine's arenas hold 16 rows of
logits (a prompt reads its last row's), and a pass of more tokens asked for every row's (only
`forward_verify` asks, so `inkling2_bench --exact` and tests: a verification round stays within
16) ran the head and its cap over all of them at once: the 17th row's logits landed where the
first rows' capped logits are written, and the capped rows past the 16th beyond them. With 17
tokens the worst row was the 17th (6.1 and 13.2
apart after 64 and 200 tokens), with 24 to 64 tokens a later one (19.5 to 24.4 apart, mean KL
0.64 to 2.5; of 64 rows, 39 and 30 kept the one-token passes' top token). What the pass
computed before its head, the caches it wrote and a prompt's own logits were not involved.
Such a pass now leaves its logits to passes of the head alone, 16 rows at a time. AD-Q4_K
after 64 / 200 random tokens (`--exact` also prints the mean KL, the rows that keep their top
token and the worst row):

| Tokens | Metal: max logit diff | mean KL | same top token | CPU (`--cpu`): max logit diff | mean KL | same top token |
|---|---|---|---|---|---|---|
| 16 (Metal), 7 (CPU) | 0 / 0 | 0 / 0 | all | 0 / 0 | 0 / 0 | all |
| 17 | 0.44 / 7.1e-3 | 3.1e-4 / 1.4e-7 | 17 / 17 of 17 | 0.95 / 0.94 | 1.6e-3 / 2.5e-3 | 17 / 17 of 17 |
| 24 | 0.30 / 0.36 | 1.3e-4 / 1.5e-4 | 24 / 24 of 24 | 1.34 / 0.76 | 3.9e-3 / 1.6e-3 | 23 / 23 of 24 |
| 32 | 0.66 / 0.17 | 5.8e-4 / 1.7e-5 | 32 / 32 of 32 | 1.37 / 1.38 | 3.1e-3 / 3.1e-3 | 30 / 31 of 32 |
| 64 | 0.84 / 0.95 | 3.1e-4 / 3.8e-4 | 64 / 64 of 64 | 1.08 / 1.54 | 1.9e-3 / 1.8e-3 | 64 / 63 of 64 |

On the CPU a pass is its one-token steps bit for bit up to 7 tokens
(`kernels::decode_max_tokens`, which a speculative decoder raises to its round, 15 at most);
a longer one takes the f32 GEMM, and the decode steps it is compared with round their
activations to int8: the CPU's column is that rounding (the CUDA engine's decode steps are
6.4e-4 from the CPU's on this file for the same reason, in its agreement table above). On
Metal the streams of a 24- or 64-token pass leave the one-token passes' by 2.0e-3 to 2.9e-3
after the first layer application and 4.2e-3 to 6.9e-3 after two (`--exact-layers`; 1.1e-2 to
1.4e-2 after four in three of four runs), and then by 0.2 to 2.6 on some token, from an
application that depends on the tokens (first seen entering the 4th, the 8th and, twice, the
32nd): where two of a router's scores nearly tie, the rounding routes the token to another
expert. A tiny random checkpoint (8 experts, 2 a token) shows both: after the first application
every token of passes of 17 to 48 tokens is within 5.7e-4 (bf16 matrices) and 8.7e-4 (int8) of
the streams' scale, and of 8 prompts of 40 tokens 3 tokens left their stream by more than 0.1
at one of the first four applications, taking later tokens with them, where the tokens that
stayed were within 4.9e-4.

That tiny checkpoint found a second fault, which no released file meets: a prefill pass
computes the router's logits on an f32 GEMM of 32-expert tiles, dispatched for the whole tiles
only, so with 8 experts for none, and the tokens were routed by what the arena held (a stream
0.66 from the CPU's after the first application, of values up to 0.51; 1.9e-4 now). Mini has
128 experts. A count that is not a multiple of 32 takes the router's matvec now, and
`tests/inkling_exact_metal.rs` runs passes of 17 to 48 tokens: each token's stream after the
first application against its one-token pass's (a token in four may be routed otherwise), and
every row's logits against the CPU's head of that row's final stream (8.9e-7 of the logits'
scale). Without the router's change every token fails it, and with the head as it was 8 of 24,
33 of 33 and 33 of 48 tokens do: the capped rows past the 16th land on the streams the pass
captured. (The Metal tests feed their prompts in passes of 16, from the time a longer pass ran on
the CPU on a GPU without matrix units: nothing ran a tiny checkpoint's prefill pass on the
device.)

On the CPU, the tiny checkpoint's prompts in passes of 8 to 72 tokens give every position the
logits of one-token steps within 2.4e-5 of their scale (float32 caches; 6 prompts of 72 tokens
on the M3 Ultra's CPU; bit for bit in passes of 7), across its sliding window of 16 and the
blocked attention's 32 queries; `long_passes_match_one_token_steps_cpu` holds passes of 16, 17,
33 and 72 tokens to 1e-3 on two of three prompts at least. With f16 caches up to 1.7e-3, and 2
of the 6 prompts part from their steps near their end (positions 62 and 70, by a logit's whole
scale): a key that moved in its last bit is cached as another half.

On the CPU of that machine (`--device cpu`, 32 threads, the same file and prompts) every run
with the drafter gave the CPU's plain greedy text, and `OXINFER_CHECK_SPEC=1` found every
verified position's logits equal to a one-token forward's (0 of 163 to 193 positions a run
differ; on Metal the same check reports every position of this file: up to 1.5e-3, and 1.4
once, on a rejected draft's row). Prose / chat: 38.6 / 39.0 tok/s plain, 25.2 / 29.4 with 3 fixed
drafts (32% / 42% accepted), 34.5 / 34.1 with the cost-aware rounds; unasked, the CPU does not
draft (38.3 / 38.9). The CPU's and Metal's plain greedy texts part after 110 to 316 characters
of these replies (the two paths round differently). `inkling2_bench --part FILE,..` decodes both
from the same prompt and tells the step: of three raw-text prompts (prose, 42 tokens; code, 53;
a question, 19; 200 greedy tokens each) the code's continuation was the same 200 tokens (407
characters), the prose parted after 104 tokens (447 characters; Metal had its token 0.060 over
the CPU's, the CPU its own 0.050 over Metal's, logits of 24.1) and the question after 93 (427
characters; 0.136 and 0.022, logits of 25.6): the two paths disagree by 0.11 and 0.16 on the
difference of two logits, where the CPU's own decode steps are up to 0.95 to 1.5 from its f32
prompt kernels (above).

Tiny random checkpoints in the shapes the Metal kernels take run the drafter on the device
too (`tests/inkling_draft_metal.rs`, an M3 Ultra): the release's `mtp.safetensors` and both GGUF
layouts propose the CPU drafter's tokens (the draft logits 5.8e-7 relative apart), and greedy
decoding with 1 and 3 drafts a round gives the plain greedy tokens (80 tokens) with the draft
pass on the GPU, with the drafter on the CPU beside the GPU target, and on the CPU alone.

**On a DGX Spark** (GB10, CUDA, the drafter on the CPU beside the target; December 2026,
another session's download running on the machine) the same was measured on
`AtomicChat/Inkling-2-Mini-GGUF:AD-Q4_K` with the merged-layout drafter: three chat prompts
(code, prose and a question, 38 to 68 tokens with the template), `--no-system --temp 0
--prompt-cache none`. Decode tok/s, three runs of 128 tokens and two of 450 (the question's
reply ends after 382), "3 drafts" `--draft auto --mtp-fixed --draft-tokens 3 --no-lookup`,
"auto" `--draft auto --no-lookup`:

| | | plain | 3 drafts | auto | prompt lookup alone | lookup and auto |
|---|---|---:|---:|---:|---:|---:|
| 128 tokens | code | 41.7-42.8 | 35.1-36.1 (60% of 136 accepted, 2.76 tokens a forward) | 37.9-39.2 | 42.6-45.1 | 37.9-38.3 |
| | prose | 41.7-42.7 | 26.4-27.3 (36% of 182, 2.05) | 38.6-38.9 | 42.6-42.9 | 37.8-38.7 |
| | chat | 41.8-42.8 | 25.4-26.1 (33% of 189, 1.98) | 39.1-39.5 | 42.6-43.3 | 39.0-39.3 |
| 450 tokens | code | 41.3-42.1 | 36.6-36.7 (61% of 477, 2.81) | 41.7-42.1 | 41.8-42.6 | 40.3-41.8 |
| | prose | 41.3-42.2 | 25.5-25.6 (32% of 688, 1.94) | 40.0-40.1 | 42.1 | 39.7-40.0 |
| | chat (382) | 41.1-42.3 | 24.0-24.3 (28% of 621, 1.85) | 40.2-40.3 | 42.0-42.1 | 39.6-39.9 |

A one-token step takes 24 ms there, a verification pass of 4 tokens 58 ms (2.4 steps) and a
draft pass of 3 slots on the CPU 19 to 21 ms, so three drafts a round lose even at 60%
accepted. The cost-aware rounds with prompt lookup, which were the default on a unified-memory
CUDA device, decoded 6 to 12% slower than plain steps over 128 tokens and up to 6% slower over
382 to 450 (one run of six 1% faster); prompt lookup alone was level with plain decoding or
up to 6% faster. The other two files, two runs of 128 tokens (the same drafter): ggml-org's Q8_0
decodes 32.5-32.6 tok/s plainly, 17.8-25.7 with 3 fixed drafts (28 to 55% accepted), 29.6-30.7
in the cost-aware rounds, 32.4-32.8 with prompt lookup alone and 28.9-30.5 with both; unsloth's
UD-IQ3_XXS 44.7-45.0 plainly, 40.0-41.1 in the cost-aware rounds, 43.9-46.7 with prompt lookup
alone and 39.9-43.8 with both, and with 3 fixed drafts 24.4-30.4 on prose and the question (24
and 37% accepted) and, on code, where 83% of 109 drafts are accepted (3.43 tokens a forward),
48.6 in one run and 17.6 in the other. All 48 of these runs gave their file's plain greedy
text. So the drafter is not a default on CUDA either (**By default on the GPU**,
below): `Decodes::STEPS`, as an M1 to M3 class Apple GPU. A discrete card already decoded
plainly by default (and the RTX PRO 6000 of [On the GPU](#on-the-gpu) measured 103-105 tok/s
with the drafter against 120.7 plain).

Every one of these runs gave the plain greedy text of its prompt (36 at 128 tokens, 24 at 382
to 450: 3 fixed drafts, the cost-aware rounds, prompt lookup alone, and both), and with
`OXINFER_CHECK_SPEC=1` (every verified position forwarded again alone, the top tokens
compared) nothing was reported in a further 12 runs of 128 tokens. Through the engine's
sessions (the CLI with a prompt cache, whose prompt is fed in parts for its checkpoints) 12
more runs of 128 tokens gave the plain text of a session of that kind.

`inkling2_bench MODEL --exact 2,4,8,16,17,24,32,64` on that machine (after 64 and 200 random
tokens; the CPU with `--cpu` and 7 added). A CUDA pass of up to 16 tokens is its one-token
passes bit for bit on the three files, and a longer one, which takes the prefill GEMMs (exact
operands, f32 sums), is within 2.6e-5 in the logits, where Metal's half-precision operands
are within 0.95 (the table above). Its logits come from head passes of 16 rows as on Metal
(`Engine::logits`): nothing of the arena fault above.

| File | CUDA, 2 to 16 tokens | CUDA, 17 to 64: max logit diff, mean KL, same top token | CPU, 2 to 7 | CPU, 8 to 64: max logit diff, mean KL, same top token |
|---|---|---|---|---|
| AtomicChat AD-Q4_K | 0 logits differ | 1.1e-5 to 2.4e-5, below 1e-10, 274 of 274 | 0 logits differ | 0.53 to 1.62, 1.0e-3 to 4.2e-3, 320 of 322 |
| ggml-org Q8_0 | 0 logits differ | 1.1e-5 to 1.9e-5, below 1e-10, 274 of 274 | 0 logits differ | 0.78 to 1.69, 8.0e-4 to 4.1e-3, 320 of 322 |
| unsloth UD-IQ3_XXS | 0 logits differ | 1.1e-5 to 2.6e-5, below 1e-10, 274 of 274 | 0 logits differ | 0.84 to 1.95, 1.5e-3 to 4.8e-3, 317 of 322 |

(The CPU's column from 8 tokens is the distance between its float32 prompt kernels and its
decode steps, which round activations to int8, as above.) Tiny random checkpoints hold the
same on the device (`tests/cuda_inkling_exact.rs`: 22500 logits of passes of 2 to 16 tokens
equal, bf16 and int8 matrices; passes of 17 to 48 tokens within 5.4e-7 of the one-token
streams after the first layer application, none of 122 tokens routed otherwise with 8
experts, and every row's logits within 8.9e-7 of the head of its own final stream), and the
drafter beside a device target gives the plain greedy tokens (`tests/cuda_inkling_draft.rs`:
three drafter layouts, 1 and 3 fixed drafts, prompt lookup beside them and in the cost-aware
rounds). The three faults found on Metal (a fused sum in one kernel, logits past the arena's
16 rows, a prefill router of other expert counts) have no counterpart in the CUDA engine: no
change was needed there.

CUDA against the CPU, greedy (`inkling2_bench MODEL -n 200 --part` on the three prompts'
raw text, 26 to 56 tokens): of nine pairs of 200-token continuations two are the same and
seven part, after 8 to 124 tokens. `--part` now also runs the parting position as one prompt
pass on each side (float32 kernels on both), and in all seven the device's steps are its own
prompt pass (1.1e-5 to 3.5e-5 apart in the logits), the CPU's prompt pass has the device's
top token (0.10 to 0.19 from the device's logits), and the CPU's decode steps are 0.30 to 6.7
from the CPU's own prompt pass: what parts is the int8 rounding of the CPU's decode kernels,
by 1.9 to 6.7 at three positions of the code prompt where no logit is above 3.7 (a flat
distribution: the largest logits elsewhere are 19 to 28).

With the activations in planes (above), the same comparison on three checkpoints (the
release, ggml-org Q8_0, AtomicChat AD-Q4_K) and three prompts of 27 to 41 tokens, 200 greedy
tokens each: with one plane 8 of the 9 pairs part, after 23 to 199 tokens (the two top
logits 0.02 to 0.27 apart on the device, the CPU's steps 0.03 to 0.6 from them); with two
planes one does (Q8_0 on the code prompt, after 28 tokens, at a tie of 0.001 on the CPU);
with three, the Spark's default, none: the CPU and the CUDA engine write the same 200 tokens
on all nine.

**Tree verification** (several candidates per slot, verified in one pass) is not worth it on
this model: every node of a tree is a token of the verification pass and reads its own 8
experts, 3.1-3.6 ms each (a fifth of a step), and a sibling only helps when the first choice
was rejected (35-65% of rounds on prose and chat) and is then right itself; it pays only if the
draft's second choice is right more than about a third of those times. The drafter also gives
one chain (each slot's head is conditioned on the previous slot's token), so a branch needs its
own draft pass. Shorter chains chosen per round (above) are the better use of the expert floor.

**By default on the GPU.** A drafter found beside the checkpoint (unsloth's `dspark-*.gguf`
beside its GGUFs, the release's `mtp.safetensors`, or unsloth's draft in the download cache for
the release and ggml-org's files) is used unasked where the passes run on a device that runs a
verification pass for much less than its tokens in steps: Metal on an M4 / M5 class GPU
(`--no-draft`, `draft=none` opt out). On the CPU, on an M1 to M3 class Apple GPU (told by
the device's name, as the decode kernels' tuning class; `OXINFER_METAL_TUNE=m3` / `m5` says
otherwise) and on CUDA, where it measured slower than plain decoding (the M3 Ultra's and the
DGX Spark's tables above; an RTX PRO 6000 under [On the GPU](#on-the-gpu)), it is used only
when asked for (`--draft PATH`, `--draft auto`, `--mtp`). The
same rule decides whether `--model org/repo:QUANT` fetches the repository's drafter with the
model (`dspark::Decodes`, `dspark::ByDefault::Device`): on the M3 Ultra and on the DGX Spark
`AtomicChat/Inkling-2-Mini-GGUF:AD-Q4_K --download-only` takes the model alone, as with
`--device cpu` (`--draft auto` takes the 504 MB `dspark-Inkling-2-Mini-Q8_0.gguf` and uses it).
Where it is a default, the decoder chooses each
round between a plain step, a prompt-lookup draft and a draft pass, so that it does not lose to
prompt lookup where the drafter does not pay:

- **prompt lookup inside it** at any match length in a round the drafter does not draft (as
  plain prompt lookup decoding verifies them), and a long match in place of a draft pass when it
  promises more;
- **cheaper probes**: the first two draft rounds and the probes made while draft rounds lose
  draft at most 3 tokens (a 7-token block rejected early cost about 4 plain steps at 3 bits, 3
  drafts about 2), probes come at most every 16 plain steps per draft round measured (was 4),
  sooner (after 4) once prompt lookup finds a long match (the reply copies its context, where the
  drafter's blocks are accepted whole), and draft rounds must beat plain steps by 12% a token to
  go on (a round also breaks the chain of plain passes, which its own time does not show);
- **the prompt's context on the device**: the drafter is made on the accelerator after the
  prompt's first chunk ran on the target (not after the whole prompt), so the prompt's context
  goes in there (12 tokens: 1.6 ms, was a CPU pass).

The chained plain rounds of the DSpark decoder cost what prompt lookup's cost (9.26-9.58 ms a
step on both, the same chat prompt, back to back: capturing the draft's streams costs nothing
measurable).

Greedy text is the same with and without speculation also at long contexts: the host's
embedding norm (prefill and verification passes) now sums the squares in the order the device's
chained passes do (`inkling::embed_norm`), so a verified position's logits are a chained
pass's bit for bit (before, a 10k-token code edit's greedy reply under prompt lookup left the
plain text after about 150 tokens).

```sh
oxinfer --model thinkingmachines/Inkling-2-Mini --mtp --prompt "..."
oxinfer --model unsloth/Inkling-2-Mini-GGUF:UD-IQ3_XXS --prompt "..."   # its draft beside it
oxinfer --model unsloth/Inkling-2-Mini-GGUF:UD-IQ3_XXS --no-draft --prompt "..."
```

## iOS / iPadOS

Mini runs on iPhones and iPads through the C API (`ios/`, the `OxinferTest` app): the same
engine, the weights memory-mapped (the default on iOS: mapped file pages are clean memory, not
charged to the app the way copied ones are). What the app may use decides how it runs:

- **The budget**: what `os_proc_available_memory` leaves the app less 1 GB, at most 60% of the
  device's memory and 85% of Metal's working set (`stream::DeviceMemory`, as for Qwen and
  Gemma). Mini needs beside its weights 1.3 GB of runtime, the sliding windows (195 MB with
  `kv_cache=q8`) and 18 KB a token of context (q8; `inkling::runtime_bytes`, which assumes 4096
  tokens unless `max_context` says otherwise); prefill chunks are 512 tokens.
- **Weights within the budget** (less that runtime): every pass on the GPU, as on a Mac
  ([On the GPU](#on-the-gpu)).
- **Larger**: streamed from flash (`crate::stream`): the dense weights (0.83 GB) stay resident,
  the routed experts are read as they are routed and the most recent kept in what is left of the
  budget; the passes run on the CPU (the whole-pass GPU engine does not stream; the Metal backend
  still takes the prefill matmuls). The output is the same as without streaming.
- **A GPU engine never maps more than the budget**: weights over it keep the passes on the CPU
  (`[inkling: the 8.5 GB of weights exceed the GPU budget ...]`), so `stream=off` on a phone
  demand-pages the mapped file on the CPU instead of wiring it for the GPU.
- `memory_limit_gb` (C API, library, server; `--memory-limit-gb` on the command line) caps the
  app's memory: the same decisions on a Mac with a phone's 6-8 GB, or a smaller share on purpose.
  `OXINFER_DEVICE_MEM_GB` / `OXINFER_APP_MEM_GB` / `OXINFER_GPU_WORKING_SET_GB` set the device's
  figures instead (`SIMCTL_CHILD_` prefix in the Simulator).

What fits, with `kv_cache=q8` and 4096 tokens of context (the weights' share is the budget less
0.5 GB; each 1k tokens more takes 19 MB off it):

| Device | Memory | Budget (60%) | In memory, GPU passes | Streamed (CPU passes) |
|---|---:|---:|---|---|
| iPhone 15 Pro / Pro Max, 16 / 16 Plus / 16 Pro / 16e, 17, iPad Pro M4 256-512 GB | 8 GiB | 5.2 GB | none | `UD-IQ2_XXS` (8.5 GB): 0.8 GB of dense weights resident, about 3 GB of experts cached |
| iPhone 17 Pro / Pro Max / Air, iPad Pro M5 256-512 GB | 12 GiB | 7.7 GB | none (`UD-IQ1_S`, 7.8 GB, is 0.5 GB over) | `UD-IQ2_XXS`: about 5.5 GB of experts cached; `UD-IQ3_XXS` (11.7 GB) |
| iPad Pro M4 / M5 1-2 TB | 16 GiB | 10.3 GB | `UD-IQ2_XXS` (8.5 GB) up to about 75k tokens, `AD-IQ2_M` (8.7 GB) up to about 65k, `UD-Q2_K_XL` (9.1 GB) up to about 40k | `UD-IQ3_XXS` (11.7 GB) |

The budget assumes the app is allowed at least 60% of the memory plus 1 GB, which takes the
increased-memory-limit entitlement (below); with a lower limit it is that limit less 1 GB, and
`oxi_engine_info_json` reports what was decided (`device_memory`, `stream`). On the 8 and 12 GB
phones `UD-IQ2_XXS` is the file: the smallest that keeps the model's quality (unsloth's dynamic
2-bit; `UD-IQ1_S` saves 0.7 GB, not enough to fit anywhere it would not), and streaming it
reads, measured on the Mac with the phone's budgets emulated (200 tokens of a story, after the
prompt), 0.09 GB from flash per token with a 4.3 GB budget (stalled 22% of the time at the
Mac's SSD speed) and 0.01 GB with 6.7 GB (6%). `UD-IQ3_XXS` streams on the 12 GB phone too, at
a higher quality and more reading. The app's own (dirty) memory stays small either way: peak
footprint 0.57-0.71 GB streaming, 1.46 GB with the whole passes on the GPU over the mapped file
(macOS's accounting, UD-IQ2_XXS, 200 tokens; Metal's mapping of the file is not charged
there).

**Options** (one `key=value` per line in OxinferTest): `kv_cache=q8` (a quarter of the f32
caches, KL against f32 within the GGUF quantization's), `max_context=8192` (or more on the iPad;
only the context actually used costs memory, but the budget is reckoned for this length);
nothing else is needed: streaming and its budget, mmap, the GPU or CPU passes and the prefill
chunk follow the device. `draft=auto` (unsloth's DSpark drafter, 0.4 GB more) is not worth it
when streaming (each drafted token routes its own experts).

**Entitlements**: `com.apple.developer.kernel.increased-memory-limit` (without it an app gets
roughly half the memory and the budget follows: an 8 GB phone still streams, a 16 GB iPad then
streams too) and `com.apple.developer.kernel.extended-virtual-addressing` (to map an 8-12 GB
file); both are in `OxinferTest.entitlements` and need a paid developer account.

**Verified in the Simulator** (Apple silicon, iOS 26.3, iPhone 17 Pro; `ios/capi_greedy.c`
through `xcrun simctl spawn`, the model files read from the Mac's cache), greedy, no system
prompt, against the same program on the Mac:

| File | CPU | Metal (whole passes) | Streamed, phone budget |
|---|---|---|---|
| unsloth UD-IQ2_XXS (8.5 GB) | 200/200 tokens identical | 200/200 identical | identical (8 GB phone: CPU passes, 4.3 GB budget) |
| AtomicChat AD-IQ2_M (8.7 GB) | identical | identical | |
| unsloth UD-IQ3_XXS (11.7 GB) | identical | identical | identical (12 GB phone: 6.7 GB budget) |

(A 200-token story after a 24-token prompt; the streamed runs against the Mac streaming with
`memory_limit_gb`, and against the CPU path without streaming, which they also equal; the
16 GB iPad's budget kept UD-IQ2_XXS in memory with GPU passes, again the same text.)

The Simulator's GPU has no matrix units, so it runs the kernels the Mac runs with
`OXINFER_METAL_MMA=0`, and the outputs are compared with those (with the matrix units the Mac's
prefill rounds differently and its text departs after about 30 tokens, at a near tie). The
Simulator reports no app limit (`os_proc_available_memory` is 0 there) and the Mac's memory, so
the phone budgets were set through the environment.

**Not verified**: a real iPhone or iPad. The speed there (the A18 / A19 CPU, the GPU, flash
reads under streaming), the app limit the entitlement actually grants on each model, whether
Metal's mapping of the file counts against that limit, and jetsam's behaviour near it are
unmeasured; the Simulator's speed means nothing (its Metal is the host GPU behind a
virtualization layer). [ios/README.md](../ios/README.md) has the steps to try it on a device.

## Training adapters

`oxinfer lora-train` trains a LoRA on the attention projections of an Inkling-2 model from
logged episodes (`src/inkling_train.rs`; [learning.md](learning.md#inkling-2) has the method and
the measurements). It has a backward pass through the whole text forward written out by hand,
the loop included: a looped layer's projection is one weight used in three passes, and the
messages, their gates and the stream each pass starts again from all carry gradient. The frozen
weights stay as loaded: the experts are never dequantized whole (the backward decodes 16 rows of
a routed expert at a time). The forward keeps 453 KB per token for Mini, the stream entering
each of the 48 applications, and the backward runs each application again from it. On the DGX
Spark's CPU a step over one 2,048-token episode of the release takes 157 s and 22.7 GB. The
gradients are PyTorch autograd's on transformers' model to 1e-4, on a tiny checkpoint without
the loop and on the release itself (a 45-token exchange), and the adapter it writes runs
through `--lora` with the logits of the training forward (4.5e-5 to 6.7e-5 on real weights). A
served model takes adapters after its load too, with or without its MTP head drafting
([LoRA adapters](lora.md#adapters-on-a-loaded-model)), which is what the server's profiles
(`MODEL@PROFILE`) use, and on CUDA it stays on the GPU with them
([above](#with-lora-adapters)). No GPU is involved in training.

## Not done

- 125 tok/s of decoding (the figure reported with EXO, see above): 66 at Q8_0, 82 at 4 bits
  (MLX) and 80 at 3 bits (UD-IQ3_XXS) here. What is left at 4 bits is the experts' bytes (4.7 ms), the dense matmuls (2.1 ms), and
  attention, mixes, gates, convolutions and routing as kernels of one or a few threadgroups per
  token whose latency adds up over 751 dependent stages; fusions that add work to every
  threadgroup of a stage lose (above).
- Speculative decoding is bounded by the experts a verification pass reads (3.1 ms a token at 4
  bits, above), whatever the drafter: no batching of the pass shares experts the tokens do not
  share. The multi-token matvecs of the rest (2.2 ms more for 4 tokens than for 1) could shrink
  with kernels of their own (the decode library's reload each token's input per row pair).
- A CUDA drafter (the DSpark / MTP block runs on the CPU there: no gain over plain decoding).
- A drafter that pays on an M1 to M3 class Apple GPU or on CUDA: on an M3 Ultra a plain step
  takes 11 ms and a verification pass of 4 tokens 2.8 of them, on a DGX Spark 24 ms and 2.4
  of them (the experts each token reads for itself, above), so 3 drafts a round would need
  nearly all of them accepted; the drafter is not a default there. The class is told by the GPU's name and was measured on the M3 Ultra alone
  (not on an M1, M2 or M4), and on an M5 Max the low-bit files (UD-IQ3_XXS) were about even
  with the default rounds, not faster: the default there does not look at the file.
- On CUDA, LoRA updates of the routed experts (AtomicChat's adapter has them): a request with
  such an adapter switched on runs on the CPU. The decode kernels read the chosen experts' rows
  in place and the prefill groups rows by expert: both would need the per-expert factors beside
  them, as the Metal engine has.
- A checkpoint larger than the card's free memory on the GPU: it runs on the CPU alone
  ([above](#threadripper-9970x-and-rtx-5080-16-gb): Q8_0 on 16 GB). The looped layers 6-17 are 36
  of a step's 48 applications and half of the experts, so an engine that kept those layers on the
  device and ran the others on the host would have three quarters of a step there; it was not
  built (the stream and the block states would cross between host and device at each boundary,
  and a session's caches would live on both sides).
- On the x86-64 CPU: the message gates' float matmuls of a decode step (9-10 ms of an 80-110 ms
  token: 194 parallel regions of 1.2 MB each on GEMM tiles of 16 tokens holding one; a one-token
  kernel with the same summation order would want those matrices by columns), and a prompt's
  attention (1.0 ms of 3.9 a token at pp2048, next to 1.6 for all the matmuls).
- The activation planes of the CPU's decode kernels ([above](#verification)): a pass of
  several tokens without paying each plane in full (with three planes a 4-token pass takes
  25 to 60% longer on the Spark and a 7-token one 45 to 100%; runs of rows through the
  multi-token kernels were tried and are slower); x86-64 speeds on a quiet machine (the
  9970X was under other jobs at load 50 to 175 for every run, and only AD-Q4_K was decoded
  there); an x86-64 CPU without AVX-512; a two-plane int8 prompt GEMM on x86-64 (`int8x2` is
  the float GEMM there), which is where the exact prompt kernels cost most (43% of a long
  prompt); and the exact prompt kernels on an Apple CPU with SME.
- On CUDA: the 1290 launches of a decoded token were not fused or run as parallel branches of the
  graph (measured only, on the RTX 5080: the routed experts and the dense matvecs are half of
  the kernel time, kernels of 4-11 us the other half).
- No GGUF of Small was tried (the same code reads its layout).
