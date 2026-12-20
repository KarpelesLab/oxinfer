# Muse Glimmer 1.5

`meta-models/Muse-Glimmer-1.5-30B` (Meta, Apache-2.0; `model_type: muse_glimmer`) is a dense
30B decoder with a perception encoder for images: text and images in, text out, reasoning at
four strengths, tool calls, a context of 1,048,576 tokens. It comes in four forms, each with a
DFlash-2 drafter of its own, and oxinfer reads all four as they are stored:

| repository | what it holds | size | drafter |
|---|---|---|---|
| `meta-models/Muse-Glimmer-1.5-30B` | bf16 | 59.6 GB | `-assistant`, 5.5 GB |
| `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | ModelOpt mixed precision: NVFP4 weights, NVFP4 inputs of the MLPs, an NVFP4 / MXFP8 vision tower | 17.4 GB | `-NVFP4-assistant`, 1.9 GB |
| `meta-models/Muse-Glimmer-1.5-30B-INT4` | packed 4-bit codes in groups of 256, a 4-bit / 8-bit vision tower | 16.1 GB | `-INT4-assistant`, 1.8 GB |
| `meta-models/Muse-Glimmer-1.5-30B-GGUF` | the INT4 weights as `Q4_K` (`:Q4_K`), the tower as an mmproj file | 15.7 GB + 1.7 GB | `dflash-*.gguf` in the repository, 1.9 GB |

The NVFP4 and INT4 forms are not conversions of the bf16 one: each was trained for its format
(quantization-aware distillation), so they are run as stored and never requantized.
`meta-models/Muse-Glimmer-1.5-30B-ExecuTorch` holds exported programs for Meta's own engine
and is not loadable here.

```sh
oxinfer --model meta-models/Muse-Glimmer-1.5-30B-NVFP4 -p "Why is the sky blue?"
oxinfer --model meta-models/Muse-Glimmer-1.5-30B-GGUF:Q4_K --image photo.jpg -p "What is this?"
oxinfer serve --model glimmer=meta-models/Muse-Glimmer-1.5-30B-NVFP4,draft=auto
```

## The model

The decoder (`glimmer.rs`) is Gemma 3's layer with a few changes, and runs as a variant of the
Gemma engine (`model.rs`, `model_gpu.rs`): 52 layers of width 6656, an MLP of 19968, 32 query
heads of 128 on 2 key / value heads, a vocabulary of 202,048.

- Three layers in four attend to the last 2048 positions with a rotary embedding (theta
  500,000); every fourth attends to the whole context with no position signal at all.
- The token embedding goes through an RMS norm without a gain (and so do an image's soft
  tokens); the two norms after a sublayer have an eps of their own.
- Queries and keys are RMS-normed per head, queries then scaled; the attended values of every
  head are gated per channel by a sigmoid of a projection of the layer's input before the
  output projection.
- The MLP is SwiGLU with SiLU. The head is not tied to the embedding; its logits are multiplied
  by 0.196 and soft-capped at 20.

The vision tower (`glimmer_vision.rs`) is a ViT of 50 layers of width 1536 (16 heads, MLP
8960) over 14 x 14 pixel patches: a learned 32 x 32 position table resampled to the image's
grid, a two-dimensional rotary embedding, attention within windows of 32 x 32 patches except
in every fourth layer and the last, which see the whole image. Patches are merged 2 x 2, go
through a two-layer adapter and a projection to the decoder's width, and stand in the prompt
as one token per 28 x 28 pixels between `<|image_start|>` and `<|image_end|>`. An image is
resized (Lanczos, as Pillow's) to the grid nearest its shape of at most 4096 tokens
(`--max-soft-tokens` lowers the budget).

## Checkpoints

- **bf16** (`model-000NN-of-00012.safetensors`): read in place; `--quant q8` / `q4` quantize
  at load and `--save-quantized DIR` writes the quantized copy, the vision tower included.
- **NVFP4** (ModelOpt's `MIXED_PRECISION` package). Every matrix of the decoder, the embedding
  and the head are E2M1 codes with an E4M3 scale per 16 and a factor per tensor
  (`weight_scale`, `weight_scale_2`); they are repacked into ggml's NVFP4 blocks, which hold
  the same codes and scales, and the kernels read those: no value changes. The three
  projections of each MLP also carry an `input_scale`: the release is W4A4 there, the kernels
  it is served with quantize what enters those projections to NVFP4 with that static scale,
  and so does oxinfer (`glimmer::nvfp4_act`: the input rounded to bf16, blocks of 16, an E4M3
  scale per block, E2M1 codes, the value rounded to bf16), at the MLP's input and between the
  activation and the down projection. The quantizer is not continuous, so a rounding upstream
  becomes another code: with these weights the CPU's decode kernels compute their products
  in three int8 planes instead of one (at no cost in speed: 6.2 against 6.0 tok/s; on the
  released weights it makes no measurable difference, see Agreement).
  `--quant` changes nothing (the weights stay as stored) and `--save-quantized` says the
  checkpoint is quantized already. The blocks are repacked at the load, so the process holds
  about 31 GB while it loads (17.4 GB of file, 14.9 GB of blocks). In the vision tower `mlp.fc1` is NVFP4 and the
  other matrices MXFP8 (E4M3 values with a power of two per 32, `weight_scale_inv`); both
  are read as stored.
- **INT4** (`weight_packed`, `weight_scale`, `weight_offset`: 4-bit codes with a float16
  scale and fractional offset per 256 weights, `(q + offset) scale`): read as affine 4-bit
  blocks. The vision tower's matrices are 4-bit with a scale and a minimum per 32, or int8
  with a scale per 32.
- **GGUF** (`general.architecture: muse-glimmer`): the INT4 codes stored as `Q4_K`, with the
  query and key rows in the order of a rotary embedding over adjacent pairs and the norm
  gains stored with their `1 +`. The projector file (`clip`, projector `muse-glimmer-1.5`)
  holds the tower as `Q4_1` / `Q8_0`, its query and key rows (and biases) in that order of
  pairs too and one patch embedding per frame, and is found beside the model (`--mmproj`
  names another).

## Chat format

The release's `chat_template.jinja`, written out in `chat::GlimmerChat`:

```text
<|begin_of_text|><|start|>system<|message|>...<|eot|><|start|>user<|message|>...<|eot|>
<|start|>assistant to=self<|message|>reasoning<|eom|>
<|start|>assistant to=get_weather<|message|><atem:function_calls>...</atem:function_calls><|eom|>
<|start|>tool get_weather<|message|><tool_output>...</tool_output><|eot|>
<|start|>assistant to=user<|message|>the answer<|eot|>
```

The first message is always a system message: a fixed line, the knowledge cutoff, today's
date, the system prompt given, the tools' declarations as JSON lines, the reasoning strength
and the recipients a message may be addressed to. A reply is one or more messages of the
assistant, each addressed to a recipient: `to=self` is reasoning, `to=commentary` text before
tool calls, `to=NAME` a call of that tool (one call a message) and `to=user` the answer, which
alone ends the turn. The server returns reasoning as `reasoning_content` on
`/v1/chat/completions` and as a `thinking` block on `/v1/messages`, calls as `tool_calls` and
`tool_use` blocks, streamed or not, and results go back in as `tool` messages. A forced call
(`tool_choice`) and a JSON schema asked of the reply constrain the decoding from the message
header on.

The model always reasons; the strength is a number in the system message: 8 (`low`), 32
(`medium`), 256 (`high`) or 512 (`xhigh`, the template's default, and what thinking mode
without an effort gives). Without thinking mode it is 8.

What a message says is text: the template breaks `<|` into `< |` in what it is given, and so
does oxinfer, so a user cannot write a header into the prompt.

The prompt is the template's for 23 conversations (system prompts, tools, calls and their
results, reasoning kept and dropped, every strength, images): `tools/ref_glimmer_chat.py`
renders the release's template with jinja2 and tokenizes with the release's `tokenizer.json`,
and `examples/glimmer_check.rs --chat` gives the same text and the same ids in all 23.

## Agreement

`tools/ref_glimmer.py` is a numpy implementation written from the release's
`modeling_muse_glimmer.py` and from the formats' definitions, independent of oxinfer's code
(nothing downloaded is executed). It reads every layout: bf16, the INT4 codes, NVFP4 with the
activation quantizer, MXFP8, the vision tower, the drafters.

On tiny random checkpoints with every feature (`glimmer::tiny`, `examples/glimmer_check.rs`;
24 prompt tokens and 8 greedy steps unless said):

| checkpoint | max logit difference | top token |
|---|---|---|
| bf16, CPU | 1.3e-5 | 32 of 32 |
| bf16, passes of 7 | 7.6e-6 | 32 of 32 |
| GGUF dialect | 1.1e-5 | 32 of 32 |
| NVFP4 layout, CPU | 3.8e-6 | 32 of 32 |
| NVFP4 layout, CUDA plans | 3.8e-6 | 32 of 32 |
| NVFP4 layout, one int8 plane in the steps (not the default) | 1.9 | 4 of 8 |
| image of 12 x 20 patches (60 tokens), bf16 / INT4 layout / NVFP4 layout | 1.3e-5 / 7.0e-6 / 8.7e-6 on the soft tokens | 80 of 80 after it (bf16, NVFP4) |
| drafter, bf16 | 1.6e-5 on the candidates' scores | 12 of 12 candidates, the same tokens |

The INT4 layout of the tiny model is 0.1 to 0.2 from the reference in logits: its kernels
compute a decode step's products from one int8 plane of the activations, and a tiny random
model's logits move with that; the real weights are below.

On the released weights (a DGX Spark, December 19), a 45-token sentence and 3 greedy steps,
the reference in float32:

| form | pass | max logit difference (logits up to 19.6) | mean KL | top token | greedy tokens |
|---|---|---|---|---|---|
| NVFP4, CPU | one pass / steps | 4.6 / 3.6 | 4.5e-2 / 9.8e-2 | 43 of 45 / 3 of 3 | 3 of 3 |
| NVFP4, CUDA, the precise prompt plan, float matvecs | one pass / steps | 5.2 / 3.3 | 3.9e-2 / 6.9e-2 | 43 of 45 / 3 of 3 | 3 of 3 |
| NVFP4, CPU, passes of 16 | | 4.1 / 3.3 | 4.0e-2 / 7.7e-2 | 44 of 45 / 3 of 3 | 3 of 3 |
| NVFP4, CUDA as it runs (the fast prompt plan, int8 matvecs in three planes) | one pass / steps | 4.9 / 3.3 | 4.4e-2 / 5.5e-2 | 42 of 45 / 3 of 3 | 3 of 3 |
| the reference in float64 against itself in float32 | | 5.2 / 3.9 | 4.0e-2 / 5.5e-2 | 42 of 45 / 3 of 3 | the same |
| bf16, CPU | one pass / steps | 1.2e-4 / 5.7e-5 | 4.5e-11 / 2.7e-11 | 45 of 45 / 3 of 3 | 3 of 3 |
| bf16, CUDA | one pass / steps | 0.016 / 0.015 | 6.3e-7 / 9.0e-7 | 45 of 45 / 3 of 3 | 3 of 3 |
| INT4, CPU | one pass / steps | 0.093 / 0.36 | 1.4e-5 / 8.6e-4 | 45 of 45 / 3 of 3 | 3 of 3 |
| INT4, CUDA | one pass / steps | 0.093 / 0.061 | 1.4e-5 / 2.2e-5 | 45 of 45 / 3 of 3 | 3 of 3 |
| GGUF `Q4_K` against the INT4 reference, CPU | one pass / steps | 0.12 / 0.30 | 2.5e-5 / 3.4e-4 | 45 of 45 / 3 of 3 | 3 of 3 |
| GGUF `Q4_K` against the INT4 reference, CUDA | one pass / steps | 0.53 / 0.34 | 3.4e-4 / 5.5e-4 | 44 of 45 (a near tie) / 3 of 3 | 3 of 3 |

The NVFP4 reference's own row is why the NVFP4 rows are not nearer: with the real NVFP4 weights the same numpy
code in two float precisions is as far from itself as oxinfer is from either. Each of the 104
activation quantizers turns a difference in the last bit into another 4-bit code now and then,
and 52 layers carry it on. The tiny model, where nothing sits that close to a boundary, agrees
to 4e-6, so the definitions are the same; on the real weights no two implementations that
add their products in a different order can agree better than this, and that includes Meta's
own kernels. It is also why a CUDA device reads a prompt on its fast plan by default (below).

A CUDA device against the CPU (`oxinfer doctor --model`): the NVFP4 form at most 0.049 nats
apart on a 13-token prompt and its 4 steps and 0.00003 on a 611-token prompt, the GGUF at most
0.00054 and 0.00005, the same likeliest token at every compared position but one near tie in
the NVFP4 load check (0.028 nats). With `OXINFER_CUDA_WRONG=1` the load's self-check catches
the device (9.2 and 11.0 nats) and the reply is then the one `--device cpu` gives, byte for
byte.

The INT4 rows are against a float reference of the INT4 codes (float activations: the
card's W4A16 serving form), and with float activations oxinfer is within its kernels'
rounding of it, so nothing here asks for the recipe's int8 activations (see "What is not
done"; Meta's own engine ships as compiled ExecuTorch programs, whose outputs could not be
produced here). The GGUF file holds the same codes and scales with each group's offset
rounded into a float16 minimum times a 6-bit integer: its values are within 2e-5 of the
folder's (4e-7 of 0.02 in the matrices compared), which is why it is compared with the same
reference. The INT4 device against the CPU (`oxinfer doctor`): at most 0.0073 nats;
`OXINFER_CUDA_WRONG=1` caught at 11.2 nats.

## Raw prompts

`/v1/completions`, `--raw` and `Engine::complete` continue a prompt as it is given, as text or
as token ids, without the template. A chat reply is read from inside the header the generation
prompt opens (`<|start|>assistant`, then the model writes ` to=user<|message|>`); a raw prompt
is read from where it ends:

- in a header (after `<|start|>`, before its `<|message|>`): the model ends the header and the
  messages after it are read as in a chat reply;
- anywhere else (plain text, or inside a message: a reply given to continue, in its answer or
  in its reasoning): what the model writes is text from its first token.

The headers the model writes on the way (`<|start|>assistant to=self<|message|>`) and the
tokens that end a message are markup: they are counted in `completion_tokens` and are neither
in `text` nor in `logprobs`. Everything else is, the reasoning too (a raw continuation has one
text; this holds for every family: a `<think>` block a Qwen model writes in a raw continuation
has its log probabilities with its text). Nothing is shown from the header of a tool call on.

Before this, every raw continuation on Muse Glimmer whose prompt did not end in a header came
back with an empty `text` and empty `logprobs` and its tokens counted: the text was read as a
header that never ended. It did so for a text prompt and for token ids, with and without
`logprobs`, streamed or not (the reading of a reply is the same code on every device; `engine::tests`
`raw_continuations_give_their_text_and_logprobs`, `tests/server.rs`
`completions_give_text_and_logprobs_wherever_the_prompt_ends`, which also ask a tiny Gemma and
a tiny Qwen3 the same requests: those always answered them).

## Without the prompt cache

Nothing of the model needs the prompt cache. On the command line `--prompt-cache none` selects
the family's plain decoding loop, which reads text only; an image attachment and a drafter
(`--draft`) are the engine's, so a run with either takes the engine's loop and keeps no cache
there. Its prompt and its reply are the token ids of the run with a cache (`tests/cli.rs`
`glimmer_image_and_draft_without_the_prompt_cache`; the command line used to refuse both with
"not supported ... without the prompt cache", and Gemma 3 with an image the same way). What
the engine's loop does not take is refused by name: `--raw` with an attachment, and the plain
runner's modes (`--print-prompt`, `--dump-logits`, `--dump-mm`, `--save-quantized`,
`--stream-trace`, `--output`) with an attachment or a drafter. A server with
`prompt_cache=none` reads pictures and decodes with the drafter as with a cache (`tests/server.rs`
`glimmer_images_and_drafter_without_a_prompt_cache`).

## Sessions, several requests

The model is a Gemma-engine model for the session machinery, so everything there holds and is
tested on the tiny checkpoints (`engine::tests`, `tests/server.rs`
`glimmer_concurrent_chats_match_alone`): a reply does not depend on what the session held
(`prompt_reuse=exact`); prompt cache snapshots restore to the same tokens; requests that run
at once are rows of one pass and each gets the token ids it gets alone, with prompt lookup,
without it and with the drafter; streamed and unstreamed replies are the same tokens on both
chat endpoints.

## Speculative decoding

Each form has a DFlash-2 drafter (`dspark.rs`): 5 layers of the decoder's width fed the
target's residual stream at five depths, which fills a block of 16 masked positions in one
pass. Against DFlash it adds grouped causal convolutions over the block's rows around the
attention and the MLP, and a candidate selector in place of a Markov head: each row keeps its
16 best candidates, scored with the token chosen before it. The target verifies a block in one
pass, so the reply is plain decoding's.

`draft=auto` (or `--draft auto`) takes the drafter of the model's own form: the repository's
`-assistant` for the safetensors releases, the `dflash-*.gguf` beside a GGUF model. It is not
on by default.

On a DGX Spark, a 256-token reply (a Python function with tests), the same reply byte for
byte with the drafter, without it and with `draft=auto`:

| form | device | plain (prompt lookup) | with the drafter | tokens a pass | drafts accepted |
|---|---|---|---|---|---|
| GGUF `Q4_K`, `dflash-*.gguf` | CUDA | 18.3 tok/s | 38.8 tok/s | 8.8 | 76% |
| GGUF `Q4_K`, `dflash-*.gguf` | CPU | 9.4 tok/s | 20.0 to 20.9 tok/s | 8.3 to 8.8 | 77 to 79% |
| bf16, `-assistant` | CUDA | 5.7 tok/s | 14.4 to 15.4 tok/s | 6.6 to 9.5 | 74 to 81% |
| INT4, `-INT4-assistant` | CUDA | 15.7 tok/s | 25.6 to 26.8 tok/s | 6.7 | 75 to 78% |
| NVFP4, `-NVFP4-assistant` | CUDA | 17.0 tok/s | 16.3 to 16.4 tok/s | 1.4 to 1.9 | 55% |

The NVFP4 drafter gains nothing on CUDA yet: the form's steps take three int8 planes of
their inputs, a pass over a block of drafts costs more per token there than the 4-bit forms'
one plane does, and the policy, which measures its passes, mostly declines to draft. The
reply is the same either way.

## Devices

- **CPU** (x86-64, aarch64): everything.
- **CUDA**: whole decode steps and the prompt on device plans for every form. For NVFP4 the
  plans read ggml's NVFP4 blocks (`gg_supported`) and hold the activation quantizer as an
  operation of their own (`Ew::Nvfp4Act`), computed with every product and quotient rounded
  once so that it gives the CPU's codes. The load's self-check compares a prompt pass and
  steps with the CPU; `OXINFER_CUDA_WRONG=1` is caught and the model then computes on the CPU
  (`tests/cuda_glimmer.rs`, `tests/cuda_glimmer_wrong.rs`).
- **Metal**: whole decode steps (one token, greedy chains, the rows of several requests or
  of a drafter's block) and the prompt on device plans for every form; measured on an
  M3 Ultra, see [On a Mac](#on-a-mac-metal). For NVFP4 the decode kernels read ggml's NVFP4
  blocks with the tensor's factor (`mv_NVFP4_*`, `mvk_NVFP4_*`, `mvt_NVFP4` in
  `metal_decode.metal`: float32 products of the stored codes and scales), the chain's
  embedding kernel reads the NVFP4 table (the host's values bit for bit), and the plans hold
  the activation quantizer (`metal_nvfp4_act.metal`, the CPU's function bit for bit,
  `dec_nvfp4_act_is_the_definition`). The load's self-check compares a prompt pass, steps,
  a chain and rows with the CPU; `OXINFER_METAL_WRONG=1` is caught and the model then
  computes on the CPU (`tests/metal_glimmer.rs`, the `glimmer` and `glimmer-nvfp4` rows of
  `tests/metal_families.rs`, both asked for with `OXINFER_METAL_GLIMMER_TEST=1`).

## Speed

A DGX Spark (GB10, 20 cores, unified memory), December 19, greedy decoding, tok/s:

| form | device | prompt of 7501 tokens | prompt of 212 to 413 | decoding | resident |
|---|---|---|---|---|---|
| GGUF `Q4_K` | CUDA | 914 | 257 to 430 | 14.4 to 20.6 | 14.9 GB |
| GGUF `Q4_K` | CPU | 64.5 | 66 to 75 | 8.2 to 9.9 | 14.9 GB |
| bf16 | CUDA | 641 | 148 to 211 | 4.2 to 6.0 | 52 GB |
| bf16 | CPU | | 27.9 | 2.5 | 58 GB |
| bf16, `--quant q8` | CUDA / CPU | | 154 / 33.6 | 7.0 / 4.3 | 81 / 74 GB at the load |
| bf16, `--quant q4` (also saved with `--save-quantized`, 19 GB) | CUDA / CPU | | 345 / 80.5 | 14.0 / 8.0 | 67 / 73 GB at the load |
| INT4 | CUDA | 103 | 76 to 102 | 13.7 to 17.2 | 30 GB at the load |
| INT4 | CPU | 64.6 | 66 | 8.5 to 8.7 | 31 GB at the load |
| NVFP4 | CUDA | 776 (313 with `--prefill-gemm exact`) | 195 to 403 | 15.0 to 17.0 | 31 GB at the load |
| NVFP4 | CPU | 13.2 | 14.8 | 5.0 to 6.2 | 32.5 GB at the load |

A decoded token reads 14.9 GB in both forms. The CPU reads an NVFP4 prompt slowly (the
activation quantizer and float products of the 4-bit blocks: a 7501-token prompt takes nine
and a half minutes); on that machine the GGUF is the form for the CPU.

An image of 448 x 336 pixels (192 tokens): the mmproj tower takes 0.9 s on the device's
plans and 2.7 s on the CPU; the NVFP4 / MXFP8 tower 4.9 s (its products are float).

The server with `parallel=8`, 8 different prompts of 96 tokens, all requests together, tok/s
over all of them; every reply is the token ids it gets alone:

| form | 1 | 2 | 4 | 8 at once |
|---|---|---|---|---|
| GGUF `Q4_K`, CUDA | 16.4 | 27.8 | 51.9 | 91.2 |
| bf16, CUDA | 5.2 | 8.4 | 15.6 | 27.6 |
| INT4, CUDA | 15.3 | 22.2 | 37.6 | 58.6 |
| NVFP4, CUDA | 16.7 | 26.6 | 40.9 | 50.1 |

A prompt of 8992 tokens with a fact in its middle is answered correctly in 12.4 s (GGUF) and
34.6 s (NVFP4, on the precise prompt plan at the time); asked again it gives the same token
ids from the cache in 3.1 s and 3.6 s.

## On a Mac (Metal)

A Mac Studio (M3 Ultra, 32 cores, 96 GB), December 20, the released weights of the four
forms, greedy decoding, tok/s:

| form | device | prompt of 11069 tokens | prompt of 212 to 842 | decoding | resident |
|---|---|---|---|---|---|
| GGUF `Q4_K` | Metal | 393 | 262 to 375 | 35 to 39 | 16.2 GB |
| GGUF `Q4_K` | CPU | 91.7 | 80 to 95 | 15.2 to 17.3 | 16.2 GB |
| INT4 | Metal | 392 | 267 to 375 | 34 to 37 | 32.4 GB |
| INT4 | CPU | 92.6 | 84 to 96 | 14.2 to 15.9 | 32.4 GB |
| NVFP4 | Metal | 387 | 254 to 367 | 35 to 38 | 33.5 GB |
| NVFP4 | CPU | 39.7 | 37 to 40 | 10.4 to 11.7 | 33.4 GB |
| bf16 | Metal | 324 | 183 to 221 | 13.8 to 18.5 | 59.9 GB |
| bf16 | CPU | | 18 to 32 | 4.0 to 5.8 | |

The 11069-token prompt has a fact in its middle and is answered correctly by every form on
Metal and, bf16 aside (not run there), on the CPU. An image of 448 x 336 pixels (192
tokens): 1.0 s on Metal (1.2 s for the bf16 tower), 1.9 to 2.0 s on the CPU. The INT4 folder holds twice the GGUF's memory (its codes
and the blocks made of them); the GGUF is the form for a Mac.

**Metal against the CPU.** GGUF, INT4 and bf16 give the CPU's token ids: four prompts each
(plain, reasoning, a tool call with its result fed back, an image) and, for GGUF and INT4,
256-token replies (5 of 5) and the 11069-token prompt. `oxinfer doctor --model` finds every pass
within rounding: at most 0.00042 nats (GGUF), 0.00065 (INT4) and 0.00001 (bf16) on a
13-token prompt, its 4 steps, a chain, rows, and a 611-token prompt. With
`OXINFER_METAL_WRONG=1` the load's self-check catches the device (15.5 nats for GGUF and
INT4, 14.1 for bf16, 14.0 for NVFP4), the device reads `cpu (the GPU failed its self-check)`
and the reply is the one `--device cpu` gives, token for token.

**NVFP4.** `doctor` finds every pass within rounding too, at most 0.040 nats (the 13-token
prompt) and 0.031 (rows), 0.00006 after 611 tokens. Its replies are not the CPU's token for
token, for the reason given under Agreement: no two orders of adding the products give the
same codes behind 104 quantizers. Every position's logits of a 219-token text against the
CPU's one pass (logits up to 20):

| pass | max logit difference | mean KL | top token | tok/s |
|---|---|---|---|---|
| the CPU in passes of 16 | 4.9 | 4.3e-2 | 191 of 219 | 17.5 |
| Metal, the prefill plan (the default) | 4.4 | 4.4e-2 | 199 of 219 | 288 |
| Metal, passes of 64 on the plan | 4.6 | 4.1e-2 | 197 of 219 | 193 |
| Metal, float32 products (`OXINFER_METAL_NVFP4_PRODUCTS=float32`) | 5.4 | 4.4e-2 | 191 of 219 | 113 |
| Metal, one-token steps (passes of 8 on the decode plan's rows: the same bits) | 5.0 | 4.6e-2 | 191 of 219 | 37.5 (35.0) |

The CPU is as far from itself as the device is from it, so the prompt runs on the prefill
plan (half-precision operands in its products), 2 to 3 times faster than float32 products:
387 tok/s for 186 on the 11069-token prompt. `OXINFER_METAL_NVFP4_PRODUCTS=float32` computes
a prompt's products in float32 (a host pass), `=cpu` sends the device nothing in a prompt
pass; `OXINFER_METAL_NVFP4_MV=0` and `OXINFER_METAL_NVFP4_ACT=0` decline the decode kernels
(the steps are then the host's). A prompt pass that no plan takes and that is too short for
the device's products (fewer than 16 tokens) runs as rows of the decode plan, each token as
a step computes it (35 tok/s for the host's 12). A tiny random model is another matter:
`tests/metal_glimmer.rs` holds the NVFP4 layout to the CPU on float32 products (6.4e-6 of
3.9; on the plan it is 1.3 away), bf16 plans within 2.2e-2 of 4.5.

What a reply of the NVFP4 form does not depend on, on Metal: asked again it is the same
token ids (also after another conversation); streamed and unstreamed are the same; with 1,
2, 4 and 8 requests at once each reply is the one it gets alone; with the drafter (fast or
exact verification) it is plain decoding's 256 tokens. The last needed a change: a prefill
plan that copies residuals out for a drafter could not fuse some norms with the product
after them, a rounding apart from the plain plan, and the reply parted at token 29; a graph
with quantized inputs no longer fuses them, at no measurable cost.

The server with `parallel=8`, 8 different prompts of 96 tokens (`--prompt-cache none`), all
checks of the list under What was run passing for every form; tok/s over all requests,
every reply the token ids it gets alone:

| form | 1 | 2 | 4 | 8 at once | server resident |
|---|---|---|---|---|---|
| GGUF `Q4_K`, Metal | 36.5 | 39.2 | 47.3 | 51.6 | 18.5 GB |
| INT4, Metal | 36.3 | 38.8 | 38.2 | 48.6 | 33.3 GB |
| NVFP4, Metal | 37.8 | 34.2 | 37.4 | 40.0 | 34.3 GB |
| bf16, Metal | 14.5 | 26.6 | 48.1 | 46.5 | 57.9 GB |

The drafters, a 256-token reply (the Python function with tests), the same token ids with
the drafter and without in every row:

| form | device | plain | with `draft=auto` | tokens a pass | drafts accepted | resident with it |
|---|---|---|---|---|---|---|
| GGUF `Q4_K` | Metal | 36.1 tok/s | 36.3 tok/s | 1.23 | 52% | 18.2 GB |
| GGUF `Q4_K` | CPU | 15.2 tok/s | 17.4 tok/s | 3.16 | 82% | 18.4 GB |
| INT4 | Metal | 35.9 tok/s | 36.0 tok/s | 1.23 | 44% | 35.8 GB |
| INT4 | CPU | 14.4 tok/s | 14.1 tok/s | 1.35 | 66% | 35.7 GB |
| NVFP4 | Metal | 37.6 tok/s | 33.6 tok/s | 1.15 | 78% | 37.1 GB |
| NVFP4 | CPU | 11.1 tok/s | 10.8 tok/s | 1.15 | 86% | 36.8 GB |
| bf16 | Metal | 14.8 tok/s | 30.5 to 37.6 tok/s | 5.3 to 6.6 | 47 to 52% | 64.6 GB |

Deviations on Metal, plainly:

- **The drafter gains nothing for the 4-bit forms** (and costs the NVFP4 form 10%): the
  policy measures its passes and mostly declines to draft, since a pass over several rows of
  4-bit blocks costs nearly as much per row as a step (the same shows in the server's table:
  51.6 tok/s at 8 requests for 36.5 alone, NVFP4 40.0 for 37.8). bf16 gains 2.1 to 2.5
  times. Not on by default, as elsewhere.
- **bf16 with its drafter on a 96 GB machine** is at the edge: 64.6 GB resident, and the
  prompt's first pass took 3.0, 13.8 and 16.4 s in three runs for 1.2 s without the drafter
  (the device's own time in them 0.6 to 3.2 s; the rest is the 60 GB of weights coming back
  from disk, as far as was seen: not pursued).
- **The NVFP4 form's reply follows how its prompt is cut into passes**, in rounding, as on
  every device (table above): a prompt read in one pass and the same prompt continued from
  a cached prefix can part at a near tie. Replies to the same request are the same.
- The bf16 form's CPU figures are those of the four prompts only (no long prompt, no
  drafter run on the CPU).

### Batched NVFP4 decode on M3

The measurements above predate an optimization to the multi-token matvecs on M3-class
GPUs. In the new kernel each lane keeps 32 E2M1 codes in half precision and two scales
in float32. The codes are exactly representable as half. Each token still gets the same
float32 products and sums in the same order as a single step. The gate and up projections
at 5 to 8 tokens run four row groups together where the pipeline takes 512 threads, one
group where it only takes 128.

On the M3 Ultra, with generated weights of the decoder's dimensions, the SiLU pair
(19968 × 6656) at 8 tokens took 1.10 ms, down from 1.70 ms. The down projection
(6656 × 19968) took 0.67 ms, down from 1.00 ms. To reproduce the kernel timings, run
the benchmark on the two matrix shapes.

```sh
export OXINFER_MVK_FMTS=NVFP4 OXINFER_MVK_T=2,4,8
OXINFER_MVK_PAIR=1 OXINFER_MVK_SHAPES=19968x6656 cargo test --profile ci --lib decode_mvk_bench -- --ignored --nocapture
OXINFER_MVK_SHAPES=6656x19968 cargo test --profile ci --lib decode_mvk_bench -- --ignored --nocapture
```

The same Mac ran a two-layer NVFP4 model generated with `glimmer::tiny::write_tiny_nvfp4`.
It had the released model's widths and head counts, one sliding and one global layer,
and the tiny vocabulary of 288. Each session gave `Model::forward_batch` one token at
each of 192 steps. These are milliseconds per step for the whole batch, the median of
five groups of 32 steps after 32 warmup steps. The two runs took the builds in opposite
orders.

| Sessions | Before | After |
|---|---|---|
| 1 | 1.31–1.33 | 1.27–1.31 |
| 2 | 2.41–2.42 | 1.94–1.96 |
| 4 | 4.18–4.20 | 3.45–3.49 |
| 8 | 7.54–7.55 | 5.21–5.23 |

At eight sessions the step took 31% less time. All 829,440 logits matched bit for bit
across both builds and both runs, and the first session matched its run alone. The
kernel test `decode_mvk_matches_single_token` also passed with a 128-thread limit.

#### Batched steps and draft verification on 52 generated layers

On the same M3 Ultra, verifying an anchor and seven drafts took **33% less time**
with the revised kernel. The whole round took **25% less time**. These timings
use generated NVFP4 weights. They measure the cost of a round at a fixed size.
The released drafter's acceptance rate and resulting throughput remain unmeasured
with this kernel.

The test expanded two generated layers into 52 separately stored layers by
rotating their rows and filled the 202,048-row embedding and output head with
shifted blocks of 512 rows. The five-layer drafter used width 6,656, a 16-token
block and 16 candidates per position. We assumed the decoder's MLP and attention
widths, a 2,048-token window at every draft layer, target layers 2, 14, 26, 38
and 50, two convolution taps in groups of 16 and a rank-256 selector.

We compared `9a16bd49` and `1e338fb3` in the `ci` profile. Both tables show the
range of two medians in milliseconds, with build order reversed. Each median
covers 17 steps or rounds after four warmups. Each test started with a 96-token
prompt.

In `Model::forward_batch` each session continued the same prompt with distinct
tokens. At eight sessions the model processed 60.6 tokens/s in total, up from
40.8. The first session matched its run alone at every step. All 3,030,720 logits
of the final steps matched bit for bit across the four runs.

| Sessions | Whole step before | Whole step after |
|---:|---:|---:|
| 1 | 26.69–26.75 | 26.69–26.76 |
| 2 | 57.66–57.78 | 43.69–43.73 |
| 4 | 104.72–105.00 | 84.16–84.19 |
| 8 | 195.92–196.04 | 131.96–131.97 |

We timed `DsparkDecoder::step` with fast verification, prompt lookup off and
`cost_aware=false` to hold the number of drafts fixed. Rows include the anchor.

| Rows | Verify before | Verify after | Whole round before | Whole round after |
|---:|---:|---:|---:|---:|
| 2 | 58.49–58.56 | 44.56–44.69 | 97.83–98.00 | 83.92–84.10 |
| 4 | 105.62–105.73 | 84.94–84.96 | 152.75–152.98 | 132.02–132.17 |
| 6 | 152.33–152.44 | 108.15 | 206.85–207.53 | 162.79–162.90 |
| 8 | 196.51–196.55 | 132.34–132.39 | 257.20–257.47 | 193.24–193.43 |
| 12 | 270.04–270.15 | 228.67–228.75 | 343.33–343.38 | 302.26–302.27 |
| 15 | 330.60–330.71 | 279.62–280.21 | 415.76–415.84 | 365.03–365.69 |

All 9,698,304 logits in a separate verification pass with fixed inputs matched
bit for bit across builds and runs. The generated drafts never matched the
greedy token, so the next round added only one token of context. A plain step
took 26.52–26.65 ms after the change. Even before allowing for extra context,
an eight-row round would have to emit about 7.3 tokens on average to break even.
The policy's initial probe of up to three drafts still costs 132 ms at full
size, more than the 106 ms for four plain steps.

To measure the cost of adding every accepted position to the next round's
context, a test filter forced the target to choose the draft at each proposed
position and left the bonus token unconstrained. With all seven drafts accepted,
the eight-row round took 195.76–195.79 ms including the filter, or 24.47 ms
per emitted token. That saves about 8% over the 26.54–26.60 ms plain step,
short of the policy's 12% time margin. At four rows, forced acceptance still
took 133.55–133.83 ms against 106.17–106.42 ms for four plain steps.

## What was run

On the released weights, on a DGX Spark (CUDA and its CPU):

- **GGUF `Q4_K`** with its mmproj and `dflash` files, and **NVFP4** with `-NVFP4-assistant`:
  replies on both devices; the load's self-check sound and with a wrong device; `oxinfer
  doctor`; the server's chat, streaming, reasoning, tools on both endpoints with results fed
  back, repeated requests (the same token ids, also after another conversation), 1 to 8
  requests at once, a 9000-token prompt; an image; the drafter by path and by `draft=auto`.
  The NVFP4 form against the numpy reference (above).
- **INT4** with `-INT4-assistant`: the same list, and the numpy reference, which is also the
  GGUF file's.
- **bf16** with `-assistant`: the same list; the device and the CPU give the same reply byte
  for byte and `doctor` finds them within 0.00001 nats, a wrong device is caught at 11.8
  nats. `--quant q8` and `q4` on both devices, and `--save-quantized` with `q4`: the 19 GB
  copy is written in 27 s, loads, answers at 14.3 tok/s and reads the image.
- **Metal** (a Mac Studio, M3 Ultra): the four forms with their drafters and the same list
  (replies on both devices, the self-check sound and with a wrong device, `doctor`, the
  server's chat, streaming, reasoning, tools on both endpoints with results fed back,
  repeated requests, 1 to 8 requests at once, an 11069-token prompt, an image, `draft=auto`);
  see [On a Mac](#on-a-mac-metal).

## What is not done

- **The INT4 recipe's activations.** The INT4 form was trained with dynamic int8 activations
  at the input of every projection (a scale per token) and its card says a runtime without
  them may serve the weights with float activations, which is what Meta's own GGUF does in
  llama.cpp. oxinfer does not apply that quantizer: prompt passes use float activations, and
  a decode step on the CPU uses oxinfer's own int8 plane of the activations, which is the same
  idea but not the recipe's definition (no float16 scale).
- **Quantized key / value caches.** Both recipes were trained with the 13 global layers'
  caches quantized (4-bit, NVFP4 or affine). The NVFP4 package's serving default keeps them
  in bf16 (`kv_cache_quant_algo` is null) and Meta's engine keeps them unquantized unless
  asked, as oxinfer always does; the quantized caches, which save memory at long contexts, are
  not implemented.
- **On Metal**, the drafters gained nothing for the 4-bit forms in the runs above. The
  released NVFP4 weights and their drafter have yet to be timed again after the
  [multi-token kernel change](#batched-nvfp4-decode-on-m3). Only an M3 Ultra was measured.
  The tiny-model tests are asked for with `OXINFER_METAL_GLIMMER_TEST=1` until another Mac
  has run them.
- **Video.** The release's processor also takes video (frames in pairs through the same
  tower); only images are implemented, and a video is refused with a message.
- **`--quant` on the quantized forms** changes nothing: they are read as stored.
- **NVFP4 with several rows on CUDA** scales less than the GGUF (50.1 tok/s at 8 requests
  for 16.7 alone; the GGUF 91.2 for 16.4) and its drafter gains nothing: its matrices are on
  the int8 matvecs (`MQ` in `inkling_cuda.cu`; on the float matvec 8 at once gave 23.7 tok/s
  and one request 12.0), but in the three planes its quantized inputs ask for.
- **The INT4 folder's prompt on CUDA** runs its products on the host (103 tok/s on a
  7501-token prompt where the GGUF reads 914): the folder's blocks are affine 4-bit with an
  offset per 256, which the device's GEMMs do not take, and its steps of several rows scale
  less (58.6 tok/s at 8 for the GGUF's 91.2). The GGUF file is the same model and the form
  for a GPU; oxinfer does not turn the folder into `Q4_K` blocks itself, since the file's
  values are the folder's only to 2e-5.
- **The CPU's NVFP4 prompt speed** (13 to 15 tok/s) and the NVFP4 tower's float products.
- **The drafter is not on by default** though it doubles the GGUF form's speed on both
  devices; `draft=auto` turns it on.
- **The load line says `bf16`** for the NVFP4 and INT4 folders (the engine's word for
  "as stored").
