# Qwen3.5 / Qwen3.8

The Qwen3.5-family dense models are a different architecture (`qwen.rs`): 48 Gated DeltaNet layers
(a causal depthwise conv, L2-normalised keys/queries and a 128x128 delta-rule recurrent state per
value head) interleaved with 16 gated full-attention layers (24 query / 4 KV heads of 256, partial
RoPE on 64 dims, a sigmoid output gate), SiLU MLPs and zero-centred RMSNorm. The recurrent layers
keep a fixed-size state instead of a KV cache, so memory does not grow with context for 48 of the
64 layers. The vision tower takes images and videos (see
[Image, video and audio input](multimodal-input.md#image-video-and-audio-input)); the MTP head drives speculative
decoding with `--mtp` (see Speculative decoding; the default for Qwen3.5-4B and Qwen3.5-9B, see
[DSpark drafts for Qwen and Gemma 4](#dspark-drafts-for-qwen-and-gemma-4) for how it compares).

The MoE variants (`qwen3_5_moe`, Qwen3.5/3.6-35B-A3B) replace each MLP with 256 routed SiLU
experts of width 512 (softmax router, top 8, weights renormalised) plus a shared expert scaled by
a sigmoid gate. Experts load from the fused `experts.gate_up_proj` / `down_proj` tensors or from
per-expert `experts.N.*_proj` weights (as transformers saves them), and quantize like any other
matrix (`--save-quantized` included). Decode batches the 8 chosen experts' input projections into
one matmul. Prefill gathers each expert's tokens and runs every expert as one grouped matmul on
the CPU, or on M5 / A19 as one GPU submission per layer on the matrix units. With `--quant q4`
(about 19 GB) on an M5 Max, that is about 220 tok/s of prefill with the experts on the CPU,
2.1-2.3x that with the matrix units (see [Performance](performance.md#performance)), and 65 tok/s of decode.
On randomly initialised weights at the real width (2048 hidden, 256 experts, 2
layers, the real vocabulary), oxinfer matches transformers in float32 to a max logit difference of
7e-5, with the same 20 greedy tokens. On Zawen-v0.1-35B-A3B's real weights, cut to its first 4
layers, the float32 match is 3e-5. The full 40 layers against transformers in bf16 give a mean
logit difference of 0.035, with the same top 10 in the same order (Q8: same top 10; Q4: same top
token). MLX-quantized Qwen experts are not read yet (Gemma 4's are).

Thinking is on by default in the Qwen template; `--think` enables it here (the trace is dimmed),
otherwise the generation prompt closes the think block.

Text, images, video and audio are supported (E2B/E4B have both towers).

## Ajax-9B

[Ajax-9B](https://huggingface.co/pewdsiepie/Ajax-9B) by PewDiePie
is a Qwen3.5-9B fine-tune for the tools in [Odysseus](https://github.com/odysseus-dev/odysseus).
Each release packages the agent behavior as a **separate rank-32 LoRA**.
oxinfer fetches the matching adapter and attaches it once at strength 1.
Keep the original filenames when copying a release to an offline machine.

| Model ID | Approximate download | What it contains |
|---|---:|---|
| `pewdsiepie/Ajax-9B` | 19.67 GB | BF16 backbone, PEFT adapter |
| `pewdsiepie/Ajax-9B-GGUF:Q4_K_M` | 7.04 GB | Q4_K_M, F32 adapter and F16 vision projector |
| `pewdsiepie/Ajax-9B-GGUF:Q8_0` | 11.05 GB | Q8_0, the same adapter and projector |
| `pewdsiepie/Ajax-9B-MLX-4bit` | 8.40 GB | Mixed 4-bit and 8-bit affine layers, MLX adapter |
| `pewdsiepie/Ajax-9B-MLX-8bit` | 11.28 GB | 8-bit affine layers, MLX adapter |
| `pewdsiepie/Ajax-9B-GPTQ-Int4` | 12.26 GB | Symmetric groupwise Int4, selected BF16 layers, PEFT adapter |

For the smallest download, start with GGUF Q4_K_M. For performance
measurements, see [GGUF on an RTX 5080 with Vulkan](performance-vulkan.md#recurrent-state-transfers),
[MLX on an M3 Ultra](weights.md#mlx-checkpoints) and
[GPTQ on a DGX Spark with CUDA](cuda-plans.md#runtime-lora-and-native-q4-on-gb10).
The tests use different prompts and hardware, so compare the two paths
within each test.

```sh
oxinfer --model pewdsiepie/Ajax-9B-GGUF:Q4_K_M --prompt 'What is the capital of Japan?'
oxinfer --model pewdsiepie/Ajax-9B-MLX-4bit --mtp --prompt 'Count to ten.'
oxinfer --model pewdsiepie/Ajax-9B-GPTQ-Int4 --image photo.png --prompt 'Describe this picture.'
oxinfer serve --model Ajax=pewdsiepie/Ajax-9B-GGUF:Q8_0
```

In **Models → Catalog**, expand **Ajax-9B** to compare the six editions
and see which one fits your machine. In version 0.2.2, choose **All**
or **Vision**, search for `Ajax-9B`, then expand **Qwen3.5-9B** and
look under **Derivatives** for **Ajax by PewDiePie**.

With MCP, call `oxinfer_catalog` with
`{"query":"Ajax-9B","capabilities":["tools","image-input"]}`. Use
`oxinfer_models` with `{"query":"Ajax","compact":true}` to see available
IDs and which nodes have a copy. In the server example, use `Ajax` as
the model in `/v1/chat/completions` or `oxinfer_chat`. Supply the tool
definitions in the request. The caller chooses which returned calls to
execute. Starting the model leaves your tool list intact and does not
launch Odysseus. To rank tools or choose a thinking mode separately,
load [Ajax Router](decisions.md#ajax-router) as a decision model.

- For GGUF, keep `ajax-adapter-f32.gguf` next to `ajax-base-Q4_K_M.gguf`
  or `ajax-base-Q8_0.gguf`. Both can share the adapter and
  `mmproj-ajax-f16.gguf`. Use `--mmproj none` for text-only use.
- Keep the `ajax-adapter/` folder with safetensors releases. A manual
  `--lora` for the same path sets the strength instead of applying it
  twice. Other adapters stack on top. Split inference doesn't support
  runtime LoRA. A standalone renamed backbone can look like ordinary
  Qwen, so check for **248 updates** in the LoRA load message.
- `--mtp` selects the release's draft head. The BF16 and MLX releases
  use `mtp.safetensors`, GPTQ indexes `model_mtp.safetensors`, and
  both GGUFs contain the head. Use `--no-draft` for plain decoding.
- The [MLX loader](weights.md#mlx-checkpoints) can expand 8-bit
  projections to BF16. The M1–M3 Metal path keeps them packed by default.
  The advisor budgets about 10.85 and 13 GB for the packed 4-bit and
  8-bit editions, or 14.69 and 20.81 GB with expansion. Allow extra room
  for vision inputs and the context. [Ajax GPTQ](weights.md#compressed-tensors-gptq)
  stores 128 weights per scale. oxinfer
  repacks its 133 compressed matrices directly into native Q4 blocks,
  preserving the other layers at BF16 precision. Allow 15.5 GB for the
  original and repacked weights during a GPTQ load without memory mapping.

On six prompts with the two GGUF quantizations on CUDA, the bundled
GGUF adapter gave identical next-token logits to the original PEFT
adapter. With the adapter enabled on CPU, the native GPTQ reader and
a separate NumPy unpack to BF16 agreed on the top token for all six
prompts (mean absolute difference 0.0334 across 248,320 logits per prompt).
These checks measure agreement between loaders. Tool selection and
answer quality can vary across applications and quantizations.

## HauhauCS Aggressive GGUFs

Search for `HauhauCS` in the web catalog or call `oxinfer_catalog` with
`{"query":"HauhauCS"}`. Both editions use the Qwen3.5 chat template,
including thinking and tool calls. Each repository includes a separate
vision projector for images and video. The default download includes
that projector. Use `--mmproj none` for a text-only download.

| Repository | Q4_K_M | Q8_0 | Projector |
|---|---:|---:|---:|
| [HauhauCS/Qwen3.5-2B-Uncensored-HauhauCS-Aggressive](https://huggingface.co/HauhauCS/Qwen3.5-2B-Uncensored-HauhauCS-Aggressive) | 1.27 GB | 2.01 GB | 0.67 GB F16 |
| [HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive](https://huggingface.co/HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive) | 5.63 GB | 9.53 GB | 0.92 GB BF16 |

The table lists file sizes separately. The projector is shared by the
quants within each repository. The GGUF picker also offers `:Q6_K` and
`:BF16`. The original `Qwen/Qwen3.5-2B` and `Qwen/Qwen3.5-9B` are listed
alongside their derivatives.

```sh
oxinfer --model HauhauCS/Qwen3.5-2B-Uncensored-HauhauCS-Aggressive:Q4_K_M --mmproj none -p 'Explain how tides work.'
oxinfer --model HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive:Q8_0 --image photo.png -p 'Describe this photo.'
```

All eight weight files and both projectors matched the publisher’s checksums.
Each variant answered a text prompt and identified a red square on x86-64.
The RTX 5080 ran the same checks on all except 9B BF16, which exceeds its
memory. All four catalog entries also reported the red-to-blue change in
four frames and invoked the calculator on that card. With
`--think --temp 0`, 2B Q4_K_M reached the 8,192-token limit on a fraction
comparison. Start with the default non-thinking mode for short replies.

The following comparison uses the first 128 tokens of `tools/bench/corpus.txt`.
Both implementations received the same token IDs. We compared the RTX 5080’s
one-token decode with llama.cpp (`12994e6f`, CPU, eight-token passes) at every
eighth position. The mean and maximum are KL(oxinfer || llama.cpp) in nats.

| GGUF | Top token matches | Mean | Maximum |
|---|---:|---:|---:|
| 2B Q4_K_M | 16/16 | 0.00582 | 0.0216 |
| 2B Q8_0 | 16/16 | 0.00104 | 0.00213 |
| 9B Q4_K_M | 15/16 | 0.0467 | 0.472 |
| 9B Q8_0 | 16/16 | 0.00103 | 0.00263 |

The largest difference was on 9B Q4_K_M. On the same sample the maximum
between oxinfer’s CUDA decode and its CPU decode with one scale per 256
activations was 0.00983 nats. These numbers measure agreement on one sample.
To repeat the comparison, use `decode_kl --ids-out` to prepare the IDs,
`tools/llama_pass_logits.cpp` to record the reference, then
`decode_kl MODEL tools/bench/corpus.txt 128 --gpu --against FILE --worst`
to find the largest difference and the top tokens at that position.

## Qwen3 MoE (Qwen3-30B-A3B, Qwen3-235B-A22B, Qwen3-Coder-30B-A3B)

`qwen3_moe` checkpoints and llama.cpp's `qwen3moe` GGUF files: Qwen3-30B-A3B, Qwen3-235B-A22B,
Qwen3-Coder-30B-A3B and their Instruct-2507 / Thinking-2507 releases. The attention is dense
Qwen3's (GQA, per-head query / key RMSNorm, RoPE base 1e6, plain RMSNorm); every MLP is a
mixture of SiLU experts (128 of 768 for the 30B models, 8 per token): a softmax over all the
router's logits, the top k, their weights renormalized to sum to 1 (`norm_topk_prob`, every
release), no shared expert. With `norm_topk_prob` false or missing (transformers' default) the
top k keep their softmax weights over all the experts, on every backend; a GGUF says so with
`qwen3moe.expert_weights_norm` false (llama.cpp's converter writes no such key: missing, the
weights are renormalized, as llama.cpp does). A layer of `mlp_only_layers`, or off every
`decoder_sparse_step`-th, has a dense MLP of `intermediate_size` (none in the releases); a step of
0 is refused.
Experts load from one module each (the releases), transformers 5's fused 3D tensors or the
GGUF's stacked `ffn_{gate,up,down}_exps`.

Every backend runs it: the CPU, and whole decode steps, prompt passes, batched rows (the
server's concurrent requests) and greedy chains on CUDA and Metal (the routing as Qwen3.5 MoE's
without the shared expert; [platforms](platforms.md)); the chat format is Qwen3's
(thinking with `--think` or `chat_template_kwargs.enable_thinking`, tool calls), the prompt cache
and session snapshots as for dense Qwen3. No MTP layer or DSpark draft is published for it;
prompt lookup works. The releases' chat templates differ: Instruct-2507 has no think block
(Qwen3's format without it); Thinking-2507 always reasons, so its generation prompt opens the
block whatever the request asks (also with unsloth's GGUF files, whose template leaves the
`<think>` out); Qwen3-Coder takes Qwen3.5's XML calls with its own XML tool descriptions and no
think block (`tools/chat_template_diff.py`: Coder and Instruct-2507 26 of 26 cases as the
templates render them). On the real Q4_K_M files through a test server, Coder and Thinking-2507
each called the tool and answered from its result, Thinking-2507's reasoning in
`reasoning_content`; Instruct-2507's safetensors (bf16, 61 GB, RTX PRO 6000: 140 tok/s, 167
with `--quant q4`; decode KL 5.8e-4 against the exact f32 pass, rows bit for bit) likewise.

Checked:

- a tiny random checkpoint against transformers 5.27.1 in float32 on the CPU
  (`tools/minimax_tiny.py OUT --arch qwen3moe`: 4 layers, layer 1 dense, 16 experts, 4 per
  token; `qwen4exp_check OUT --cpu`): max logit difference 1.7e-6 over the 40-token prompt and
  12 greedy steps (2.1e-6 with the prompt in passes of 7), the same top-1 at 13 of 13. Against
  transformers 5.27.1 likewise, the same script's variants: `NORM_TOPK=0` (no renormalization)
  2.1e-6, `SPARSE_STEP=2 MLP_ONLY=` (layers 1 and 3 routed, 0 and 2 dense) 2.2e-6,
  `SPARSE_STEP=2 MLP_ONLY=3 NORM_TOPK=0` (layer 1 alone routed) 2.5e-6, 13 of 13 each; the
  `NORM_TOPK=0` checkpoint run with renormalized routing instead is 0.71 off (10 of 13);
- `oxinfer::qwen::tiny::write_qwen3_moe` and its `qwen3moe` GGUF (`write_qwen3_moe_gguf`): the
  same config, the same greedy tokens, logits within rounding of the folder's
  (`qwen3_moe_gguf_matches_folder`; `norm_topk_prob` false through `expert_weights_norm`:
  `qwen3_moe_unnormalized_gguf_matches_folder`); on CUDA (RTX 5080) and Metal (M3 Ultra)
  `tests/gpu_qwen3_moe.rs` (bf16 and Q4_K experts, renormalized or not): the CPU's greedy
  tokens, batched rows and chains the one-token steps' bits (without renormalization Metal's
  decode steps take the top k in a kernel of their own, not in the experts' pair kernel);
  `tests/metal_families.rs` on the M3 Ultra; the loader sweeps
  (`sweep_model_configs`, `sweep_gguf_metadata`: 148 and 133 mutated loads, no panic);
- Qwen3-30B-A3B Q4_K_M (Qwen's GGUF): the CPU, CUDA (RTX PRO 6000) and Metal (M3 Ultra) answer
  "Write a haiku about autumn, then say what 17*23 is." with a haiku and 391 (the CPU and CUDA
  the same text, Metal one word apart in the haiku). One token at a time against the same 256
  tokens of text in passes on the exact f32 GEMM (`decode_kl --gpu`, the last token of each 8):
  Metal's steps at KL 4.1e-4 mean (1.6e-3 at most), the same argmax at 31 of 32; CUDA's at
  4.4e-3 (2.5e-2), 29 of 32, as far as the CPU's decode kernels (2.6e-3 to 5.2e-3, 29-30 of
  32); llama.cpp 5780 (CPU, `tools/llama_pass_logits.cpp`, one token a pass) at 9.4e-3, 26 of
  32. Batched rows equal one-token steps bit for bit on both GPUs (`ROWS_CHECK=1 rows_bench`, 2
  to 8 rows: 0 of 560 tokens differ); a test server (`oxinfer serve`, RTX PRO 6000) gave a tool
  call (`get_weather {"city":"Paris"}`), the answer after the tool's result (180 of 231 prompt
  tokens from the session), a thinking reply, and four concurrent requests each its reply alone;
  the prompt cache restored 835 of 836 tokens for the same reply (UD-IQ2_XXS, RTX 5080).

Speed ([performance](performance.md#qwen3-30b-a3b-on-the-m3-ultra-december-22)): M3 Ultra
pp512 2570, tg128 152 tok/s (llama.cpp 5780: 1523, 72); RTX PRO 6000 pp512 14650, tg128 308,
8 rows 1003 tok/s in all; RTX 5080 (16 GB) UD-IQ2_XXS tg128 264, 8 rows 741; Q4_K_M does not
fit 16 GB and is split, 14 layers on the host and 34 on the card (pp512 1125, tg64 83 tok/s;
before the split 240 and 21.5: [models larger than the card](performance.md#models-larger-than-the-card-december-22));
Threadripper 9970X CPU pp512 420, tg64 30. Not run:
Qwen3-235B-A22B (the same architecture and tensor names, 94 layers).

## Qwen3.5-4B and Qwen3.5-4B-Base

`Qwen/Qwen3.5-4B` and `Qwen/Qwen3.5-4B-Base` are the same architecture and the same file layout:
32 layers (24 Gated DeltaNet, 8 gated attention) of 2560, the 24-block vision tower, one MTP
layer; 738 tensors with the same names, shapes and types, 9.3 GB in bf16, 8.41 GB read per
token as stored (4.73 with `--quant q8`, 2.37 with `--quant q4`). Base is the pre-trained
model without post-training, released for fine-tuning.

Checked in December 2026 on a 32-core x86-64 machine (Threadripper 9970X) with an RTX 5080
(16 GB), shared with other jobs (load 25-40 throughout), so the speeds are indicative only.
PyTorch was not installed there: **nothing below was compared with transformers**. What was
compared is oxinfer with itself (CPU against CUDA, quantized against bf16, speculative against
plain decoding), and the replies were read.

Qwen3.5-4B, greedy, thinking off, no system prompt, 200 new tokens of a code explanation
(a 24-token prompt) unless noted:

| Weights | Decode tok/s, CPU / CUDA | Peak host memory, CPU / CUDA | Against bf16 on the CPU |
|---|---|---|---|
| bf16 as stored | 9.3 / 78.8 | 9.4 / 9.7 GB (9.4 GB on the card) | CUDA: the same 200 tokens; last-position logits within 0.005 (KL 5e-9), same top 10 in order |
| `--quant q8` | 15.5 / 108.5 | 14.0 / 14.3 GB | the same 200 tokens on the CPU and with CUDA; logits within 0.28 (KL 2e-5), same top 10 |
| `--quant q4` | 26.8 / 135.2 | 11.7 / 12.0 GB | other tokens, and the CPU and CUDA runs differ from each other; KL 0.017, same top token |

(The host memory of the quantized runs includes the bf16 file they are quantized from at load.)
A poem prompt gave 8.8 tok/s on the CPU and 70.4 with CUDA, in bf16, the same 107 tokens.

On the CPU (a 32-core Threadripper 9970X, 74-75 GB/s of read bandwidth) these are bound by
memory: a token streams 8.41 GB of weights in bf16, 4.73 GB with `--quant q8` and 2.37 GB with
`--quant q4`, which ran at 62, 59 and 49 GB/s in a December profile (the matmuls at 66, 62 and
55 GB/s; the 24 Gated DeltaNet steps 3-4 ms a token, the LM head 19, 11 and 6 ms). See
[Performance](performance.md#x86-64-cpu-decoding-the-k-quants-per-256-half-kv-caches-december-2026),
which also has `kv_cache=f16` (half attention caches on the CPU: 19.2-20.0 -> 20.8-21.4 tok/s
with `--quant q4` after a 4096-token prompt, KL 2.5e-4 to 5.2e-4 against f32 caches).

MTP (`--mtp`; the default on the CPU, see [DSpark or MTP](#dspark-drafts-for-qwen-and-gemma-4))
gave the plain greedy tokens in every run, with fast and with exact verification:

| Prompt (bf16) | CPU: plain -> MTP tok/s (tokens per forward, drafts accepted) | CUDA: plain -> `--mtp` |
|---|---|---|
| code explanation, 200 tokens | 9.3 -> 15.4 (3.02, 70%); 13.6 with `--exact-verify` | 78.8 -> 73.5 (2.69, 80%) |
| poem, 107 tokens | 8.8 -> 9.3 (1.55, 53%); 9.9 with `--exact-verify` | 70.4 -> 44.9 (1.65, 48%) |
| image description, 120 tokens | 8.9 -> 14.3 (2.83, 73%) | not run |

The CUDA column is what the MTP layer gave while it drafted on the CPU. It now drafts on the card
(the layer and the shared head as one decode plan), the recurrent states stay on the device for a
rewind and come down straight into page-locked memory, and MTP is the default with CUDA too. 300
tokens of a code and a prose prompt on the same card, before -> after
([performance](performance.md#rtx-5080-cuda-november-2026), "Qwen3.5 decoding and MTP on the
card"), the same tokens as plain decoding in every run:

| Qwen3.5-4B | plain | `--mtp` | no option |
|---|---|---|---|
| bf16 | 74.7-78.0 -> 90.2-90.4 | 59.4-64.7 -> 116.2-121.5 | 73.7-75.7 -> 117.2-119.0 |
| `--quant q8` | 103.4-106.7 -> 138.2-139.2 | 75.4-81.2 -> 158.6-168.2 | |
| `--quant q4` | 131.6-140.4 -> 188.0-189.9 | 89.7-100.2 -> 173.4-180.7 | |

With `--quant q4` MTP is still a little slower than plain decoding there (its verification passes
cost twice a plain step); `--no-draft` decodes plainly.

Images: a 512x384 drawing of three coloured shapes under a line of text (192 image tokens)
is described with the right shapes, colours and positions, the same 120 tokens on the CPU, with
CUDA and with MTP (last-position logits of the two devices within 0.03, KL 5e-8), but its text
("HELLO 42", 36 pixels high) is misread ("1102"); Qwen3.5-0.8B misreads it too and Qwen3.5-9B
reads it. The same drawing at 1024x768 (768 tokens) is read correctly by the 4B, the Base model
and the 0.8B. Whether the 4B's misreading at the small size is the model's was not settled: its
tower's output was not compared with a reference. A video of 8 frames (a red circle moving
right) is described correctly by both models. Thinking (`--think`) and a tool call through the
server (`tools`, one function) work on Qwen3.5-4B.

### The Base model

`Qwen/Qwen3.5-4B-Base` ships no `chat_template.jinja`, but its `tokenizer_config.json` holds
the same chat template as Qwen3.5-4B's, and its model card says the control tokens were trained
so that LoRA fine-tuning can use that template. So:

- **Completions** are what it is for: `--raw -p TEXT` and the server's `/v1/completions`
  continue a text (checked on the CPU and with CUDA: the same 60 tokens, logits within 7e-4;
  `--mtp` gives them too).
- **A chat request is not refused**: it is formatted with the model's own template, as for
  Qwen3.5-4B (`--think` and the server's `enable_thinking` included), and answered. The replies
  are a pre-trained model's: short questions were answered correctly ("The capital of France is
  Paris."), an image and a video were described and one tool call through the server came back
  well-formed, but nothing was measured about their quality.
- Its `tokenizer.json` stops four tokens short of Qwen3.5-4B's: `<tool_response>`,
  `</tool_response>`, `<think>` and `</think>` (ids 248066-248069) are only in
  `tokenizer_config.json` (`added_tokens_decoder`), although the template writes them and the
  embedding table has trained rows for them (norms 0.56-0.64, 3-6% from Qwen3.5-4B's rows,
  where the unused rows after them have norm 0.45). The loader now adds the tokens that
  `tokenizer_config.json` lists beyond `tokenizer.json`, at the ids listed, as transformers
  does when it loads the two files (`Tokenizer::add_config_tokens`; from reading transformers,
  not from running it). Before that, `<think>` was split into pieces of text: the chat prompt
  was 23 tokens instead of 19, the first token's probability 0.48 instead of 0.94 on "What is
  the capital of France?", and a thinking reply came back with `</think>` inside
  `reasoning_content` and an empty `content`. The same rule gives Qwen3.5-0.8B / 4B / 9B the
  seven audio and TTS tokens (248070-248076) their `tokenizer.json` lacks; of the 23 model
  folders with both files in the cache this was checked against, no other gets a token from it.

A model folder of this family with no chat template at all (neither file) still gets Qwen's
ChatML format, since converted copies and test checkpoints have none; the command line now says
so on standard error when it happens, and `--raw` feeds the prompt as it is. The server and the
library take the same format without a message (`/v1/completions` is the raw route there).
Checked on a copy of Base with the template removed: the warning, and the same answer as with
the template (the format is the same ChatML).

**Base against Qwen3.5-4B, weight by weight** (every element of the 738 tensors, relative L2
difference `|base - regular| / |base|`): no tensor differs in shape; 313 are bit-identical
(290 of the vision tower's 297, the seven others up to 5% apart, and 23 of the 48 DeltaNet
decay vectors). The language model's
matrices differ by 4-9% (cosine 0.995 or more): 3.9-4.3% for the attention `v_proj` /
`o_proj`, 4.9-6.3% for the Gated DeltaNet projections and the attention `q_proj` / `k_proj`,
7.4-7.6% for the MLPs, 5.3% for the embedding (pooled over the layers); the DeltaNet
convolutions 1%, the norm weights 0.04-0.4%, the DeltaNet decay parameters 0.01-0.02%; the MTP
layer 9.2% (one matrix 15%). The mean over a layer's tensors rises from 2.9% in layer 0 to 4.5%
in layers 15-19 and falls back to 3.6% in layer 31. An adapter of Base therefore loads
on Qwen3.5-4B (and the reverse), every shape being the same; what it does there is an
experiment, not a guarantee, since the weights it was fitted to are a few percent away.

### Specializing them

What oxinfer has for adapting a model, on these two (all run on the real checkpoints unless
noted):

| | Qwen3.5-4B / -Base |
|---|---|
| a PEFT LoRA at run time (`--lora`, the server's `lora=`) or merged (`--lora-merge`) | works: attention, Gated DeltaNet and MLP projections ([LoRA adapters](lora.md)); a rank-1 adapter of 15 modules gave the same 40 tokens on the CPU, with CUDA and merged (logits within 0.008 and 0.02) |
| `oxinfer heretic` (an adapter found by search, no gradient) | works: 8 trials on Base (24 s each with CUDA) with a benign task, replying in French when asked to: held out, 4 of 8 replies still French against 8 of 8, KL 0.005; the adapter matches the hooks to 2.5e-5 in the logits |
| that adapter on the other model | loads and has the same effect on the one prompt tried: both models answer "... Answer in French." in English with the adapter found on Base |
| [runtime interventions](interventions.md) (`--interventions`, steering, ablation, SAE features) | work (the hook form of the edit above gives the adapter's 40 tokens); decode steps then run on the CPU |
| [learning profiles](learning.md) on the server (`MODEL@PROFILE`: episodes, outcomes, the profile's adapter) | work: `base@fr` and `q4b@fr` were answered with the adapter of their profile folder, the episode and an outcome were logged |
| `oxinfer lora-train` (training an adapter from a profile's episodes) | works, on the CPU, through a backward pass of the Gated DeltaNet and gated attention layers ([Qwen3.5 training](learning.md#qwen35)): Base on 91 synthetic examples of a record format, 69 steps in 394 s, held-out loss 1.325 to 0.0057; with the adapter 29 of 29 held-out and 12 of 12 unseen prompts answered in the format (0 without), on the CPU, with `--lora` and CUDA, and from the server (`lora=` and a profile) |
| an adapter trained elsewhere (transformers + peft on Base) | loads if it is a plain LoRA on the modules above; none was at hand to try |

So Base can be specialized here by gradient (`lora-train`, on the CPU), by search (`heretic`)
and by hooks, and can serve adapters trained elsewhere.

## The vision tower's speed

On x86-64 with AVX-512 the tower's attention runs on a blocked CPU kernel (`src/vision_attn.rs`:
no score matrix, keys streamed in blocks of 64 with an online softmax, everything laid out along
16-query vectors), whatever device is active: the GPU attention it replaces held a `[queries,
keys]` matrix per head and repacked the keys and values on the host for every chunk of queries,
and was slower than the CPU at every size measured. `OXINFER_TOWER_ATTN_REF=1` restores the
previous path. The tower's linear layers stay where they were (the GPU when one is active).
Measured on a Threadripper 9970X (32 threads) with an RTX 5080, the build before and this one
run one after the other on a loaded machine; seconds for the image's whole line (preprocessing,
tower, merger), then the first token (that plus the prompt's prefill):

| | cpu, before -> after | cuda, before -> after |
|---|---|---|
| 0.8B, 512x384 (192 tokens) | 0.18 -> 0.17 s; first token 0.38 -> 0.36 s | 0.19 -> 0.18 s; 0.39 -> 0.42 s |
| 0.8B, 1024x768 (768 tokens) | 0.93 to 0.94 -> 0.83 to 0.95 s; 1.44 to 1.50 -> 1.36 to 1.59 s | 1.17 -> 0.87 s; 1.43 -> 1.12 s |
| 0.8B, 4000x3000 JPEG (11750 tokens) | 115.8 -> 55.8 s; 148.0 -> 90.3 s | 162.4 -> 48.1 s; 163.2 -> 49.1 s |
| 4B, 512x384 | 0.45 -> 0.42 s; 1.30 -> 1.26 s | 0.54 -> 0.46 s; 1.64 -> 1.62 s |
| 4B, 1024x768 | 2.84 -> 2.40 s; 5.63 -> 5.32 s | 2.95 -> 2.57 s; 4.27 -> 3.86 s |
| 9B, 1024x768 | 3.77 -> 2.82 s; 7.84 -> 6.67 s | not run |

The greedy replies (64 tokens) are the same in every case, and the image features within
1.1e-4 / 2.7e-4 (0.8B) and 5.3e-5 / 1.2e-3 (4B) of the previous build's at 512 / 1024 pixels,
for features of magnitude 4 to 9. At 4000x3000 the attention over 47000 patches is still most of
the time (28 s of the 0.8B tower's 38 s in a quieter run; since the AVX-512 softmax, about 16 s of
25 s on a synthetic 4000x3000 image, in [Performance](performance.md); since the fused exponential,
1.06 to 1.13 s a layer, 12 layers, of a 22 to 24 s tower on another such image); on the GPU it
would need an attention that streams the keys, which this path does not have. More in
[Performance](performance.md#vision-encoders-on-an-x86-64-cpu).

On aarch64 the same kernel runs on NEON when no GPU is active (`--cpu`, or no accelerator) and
beside CUDA and Vulkan, not beside Metal: on a DGX Spark the 0.8B tower took 133.8 / 132.6 s at 4000x3000
with the previous chunked attention and 71.4 / 70.8 s with it, its features byte-identical to the
x86-64 kernel's; with a cheaper NEON softmax since, 67.5 / 67.8 s with `--cpu` and 60.6 / 61.2 s
beside CUDA's linear layers, where CUDA's own attention took 146.4 / 144.8 s. On an M3 Ultra
`--cpu` took 68.4 / 68.2 s (whole runs) with the chunked attention and 42.0 / 41.8 s with the
kernel (40.5 to 41.3 s for the tower since); with Metal the tower took 13.1 / 13.2 s on Metal's
attention and 37.5 / 37.7 s on the kernel, so Metal keeps its own. Beside Vulkan (the Spark's
GB10 through NVIDIA's Vulkan driver), which runs the linear layers and has no attention, the tower
took 127.9 / 127.6 s on the CPU's chunked attention and takes 60.1 / 60.4 s on the kernel, its
features byte-identical to CUDA's and 3.6e-5 from `--cpu`'s; on the RTX 5080 Vulkan gives the
same features as CUDA too. Vulkan on the M3 Ultra was not checked (no Vulkan loader there).

The `--cpu` tower gives the same bits on the M3 Ultra, the DGX Spark and x86-64 (MD5 of the
features equal at 512x384, 1024x768 and 4000x3000). The M3 Ultra was up to 5.9e-4 apart before:
traced op by op (`OXINFER_TOWER_TRACE`), that was one ulp of macOS's `sinf` against glibc's on 1
RoPE angle in 2000, carried through 12 blocks, and one ulp of `expf` in the merger's GELU; both
are now taken in f64 and rounded. More in [Performance](performance.md).

## Qwen3.8-27B-Heretic and its packagings

`darrellbest/Qwen3.8-27B-Heretic` is Qwen3.8-27B with `attn.o_proj` and `mlp.down_proj` of layers
11-63 rewritten in place (Heretic's arbitrary-rank ablation): the same 1,199 tensors, in 12 shards
plus `model-auxiliary.safetensors` (the 15 MTP tensors), which the index names and the downloader
therefore fetches. Checked in November 2026 on a shared 64-core x86 machine with an RTX 5080
(16 GB), load 45-115 throughout, so the speeds are indicative only; three chat prompts (19, 20
and 168 tokens, thinking off, no system prompt) and one 512x384 image (192 image tokens), greedy.

Against transformers 5.24 in bf16 on the CPU, on the same files:

| Prompt | Logits at the last position (max / mean difference, KL) | Greedy tokens |
|---|---|---|
| "What is the capital of France?" | 0.22 / 0.017, 4.6e-7; same top 10 (two near ties swapped) | 32/32 |
| "Write a short poem about the sea." | 0.17 / 0.015, 3.6e-4; same top 10 in order | 32/32 |
| a 168-token passage to summarize | 0.32 / 0.030, 2.7e-4; same top 9 | 32/32 |
| image, "Describe this image." | 0.44 / 0.075, 3.2e-5; same top 10 in order | 10 of 32, then "and" for "," |

The expanded image prompt and the pixel values are identical to the processor's; the image
features differ from the reference tower run in bf16 by 2.5% in norm (one value by 10.7, mean
difference 0.008 for features of mean magnitude 0.32). That is the reference's bf16 arithmetic
through 27 blocks, not oxinfer's tower, which computes in float32 on the bf16 weights: on
Qwen3.8-27B's tower (the one this checkpoint carries; `tools/ref_vl.py --tower` on the shard that
holds it, transformers 5.24 on the CPU, four other images) oxinfer is within 1.2e-5 of the tower
run in float32, and the tower run in bf16 is 2.2-4.6% from the same tower in float32:

| Image (tokens) | oxinfer against float32 (rel, max) | transformers bf16 against float32 (rel, max) |
|---|---|---|
| 512x384 (192) | 7.1e-6, 0.003 | 2.4e-2, 8.7 |
| 500x333 (160) | 8.3e-6, 0.003 | 3.2e-2, 9.7 |
| 224x320 (70) | 4.9e-6, 0.001 | 2.2e-2, 6.3 |
| 1024x1024 (1024) | 1.2e-5, 0.010 | 4.6e-2, 23.2 |

The image prompt was not rerun against a float32 reference of the whole 27B model. On Qwen3.5-9B
(the same tower shape; 512x384 image, 210 prompt tokens) the float32 reference gives image
features within 2.1e-5, logits within 1.7e-4 and the same 32 greedy tokens, and the bf16 one
features 7.1% apart, logits within 0.33 (KL 2e-7) and, on that prompt, the same 32 tokens. Video
was not run on this checkpoint.

What ran, each on the three text prompts unless noted (64 new tokens; CUDA takes the prefill
matmuls, and the decode speeds with it are the CPU's on this 16 GB card):

| Weights | Against bf16 on the CPU (last-position KL; greedy tokens kept) | Decode tok/s, CPU / CUDA | Prefill of 168 tokens, tok/s, CPU / CUDA |
|---|---|---|---|
| bf16 as stored (55.6 GB) | CUDA: the same 48 tokens | 1.1-1.4 / 1.2-1.4 | 28 / 31 |
| `--quant q8` | 4e-8 to 2.3e-4; 43, 32 and 48 of 48 | 1.8-2.3 / 2.0-2.4 | 39 / 45 |
| `--quant q4` | 8e-4 to 0.11; 30 of 31, 1 and 12 of 48 | 3.5-4.2 / 3.7-4.4 | 37 / 64 |
| `-Heretic-GGUF:Q4_K_M` (16.8 GB) | 5e-6 to 2.7e-2; 30 of 31, 8 and 48 of 48 | 3.6-4.1 / 3.5-4.1 | 40 / 41 |
| `-Heretic-NVFP4` (28.6 GB) | 2e-4 to 6e-2; 8 of 9, 9 and 48 of 48 | 1.8-2.1 / 2.1 (one prompt) | 35 / 37 |
| `-Heretic-FP8` (36.8 GB) | 9e-7 to 1.7e-3; 8 of 9, 9 and 48 of 48 | 1.5-1.9 / 1.8 (one prompt) | 37 / 40 |

Every quantized form answers the three prompts correctly and coherently (Paris; a rhymed poem;
the summary with 476 and 1453), and describes the image (sky, sun, ground) with `--quant q4`,
the GGUF and its `mmproj` file (`Qwen3.8-27B-Heretic-mmproj-F16.gguf`, which has to be saved or
fetched with the model when it is at the repository's top level, or passed as `--mmproj`), NVFP4 and FP8. On each of
them the CUDA run gives the CPU run's tokens.

The FP8 rows above ran on the CPU with CUDA too: until December 27 the backend took no FP8
matrix. They now go to the device ([FP8 on CUDA](platforms.md#fp8-e4m3-weights-december-27)),
and the release decodes there. On an RTX PRO 6000 (its card's memory otherwise free) against
its 192-core host, the sky prompt ("Explain in three sentences why the sky is blue.", 64
tokens): the same 64 tokens on both, decode 3.9 tok/s on the CPU and 41.7 with CUDA, prefill
of 85 tokens 62 and 454 tok/s. `oxinfer doctor`: 0.00000 nats and logits within 0.004 on the
13-token prompt and its steps; 0.00082 nats at the 611-token prompt (largest logit difference
1.29, its prefill plan's f16 inputs: with `OXINFER_PREFILL_GPU=0`, 0.00000 nats and 0.015;
the IQ2_XS file's figure there is 0.00264), the steps after it 0.00001.

`--mtp` gives the plain greedy tokens in every case tried: bf16 on the CPU (one prompt, 3.15
tokens per forward, 75% of drafts accepted, 2.8 tok/s against 1.2), `--quant q4` on the three
prompts on the CPU, with CUDA and with `--exact-verify` (2.86 tokens per forward and 8.0 tok/s
against 4.2 on the summary; 1.57 and 4.3-4.5 against 3.5 on the poem), and the GGUF (its
embedded MTP layer; 3.32, 7.8 tok/s against 4.1), NVFP4 (3.15, 3.8 against 2.1) and FP8 (3.00,
3.6 against 1.9) on the summary prompt.

The NVFP4 repository is compressed-tensors' `nvfp4-pack-quantized` (the MLP and full-attention
projections; Gated DeltaNet, embeddings, head, vision tower and MTP layer in bf16) and loaded as
it was. The FP8 one is compressed-tensors' `float-quantized` (llm-compressor's `FP8_DYNAMIC`:
E4M3 `.weight` with a bf16 `.weight_scale` of one factor per output row), which was refused for
its missing `weight_scale_inv` block scales until this check and now loads as stored; the weights
times their row scales are within 2.7% in norm of the bf16 checkpoint's on four matrices. Neither
was compared with a reference running the same quantized files (vLLM, or transformers with
compressed-tensors), their activations stay in float where the recipes quantize them (W8A8,
NVFP4 inputs), and the GGUF was not compared with llama.cpp. The GGUF repository's `BF16` and
`Q8_0` files were not downloaded.

## DSpark drafts for Qwen and Gemma 4

`--draft` also takes a DSpark draft for Qwen3, Qwen3.5 / 3.8 and Gemma 4 targets: a Hugging Face
draft folder or repo id (DeepSpec `Qwen3DSparkModel` / `Gemma4DSparkModel`, SpecForge / RadixArk
`DSparkDraftModel`, vLLM speculators, NVIDIA Model Optimizer, z-lab `DFlashDraftModel` with a
Markov head) or a GGUF: llama.cpp's `dflash` files (as `convert_hf_to_gguf.py` writes them, or
BeeLlama's, e.g. `Anbeeld/Qwen3-14B-DSpark-GGUF`) and the `dspark` files of llama.cpp's DSpark
branch (`ankk98/dspark-qwen3-8b-block7-Q4_K_M-GGUF`, `ankk98/dspark-gemma4-12b-block7-Q4_0-GGUF`,
which llama.cpp master does not load). A repository holding several GGUF quantizations gives its
`Q8_0` file. The draft is a few grouped-query attention layers (Gemma 4: K = V attention, value
norm, sandwich norms, layer scalars, proportional RoPE, GELU) that read the target's residual
streams at a few layers, plus the Markov head and the optional confidence head
(`--spec-draft-conf-min C` cuts a block where its estimate falls below C). A draft as wide as its
target uses the target's embeddings and LM head (the drafts ship frozen copies; a GGUF's copy may
be quantized further), and the draft's weights are quantized like the target's (a Q4 draft for a
Q4 target: as many drafts accepted as with the bf16 draft on Qwen3.8-27B, and its passes 23-27 ms
instead of 31-34). Greedy output is the plain greedy output token for token; sampling keeps the
target's distribution.

**DSpine drafts** (Tencent, `tencent/Qwen3.8-27B-DSpine-b16`: a `DFlashDraftModel` whose
`dflash_config` has a `selected_prefix_code_bridge`) are not a DFlash draft with training-only
keys: the weights hold a second network, the *code bridge* (`selected_prefix_bridge.*`, a
codebook row per token and read / write projections per draft layer), and without it the
backbone drafts from states it was never trained to produce. After every draft layer each block
row reads a code from its residual stream, receives a gated message from the row before it (the
anchor row's code is its token's codebook row) and has it written back; then, as the tokens are
chosen one after the other, the last layer's write is redone for each slot with the codebook row
of the token actually drafted before it, and the slot's token is taken among the 16 best
candidates of the parallel pass under that refined state (`Bridge` in `dspark.rs`; sampling
draws from the same 16 with the usual acceptance test). The block is causal, 16 rows (15
drafts), over an 8192-token window of the outputs of target layers 1, 16, 31, 46 and 61
(counted from 0); the draft uses the target's embeddings and LM head. Only the served variant is read
(independent writes after every layer, serial exact-sender refinement, no terminal projection);
others are refused. The block's bridge runs on the CPU (the draft's GPU block plan is not used).

Checked on Qwen3.8-27B (ISTA-DASLab's GSQ-RCO `IQ2_XS-mtp` GGUF as the target, CPU): the refined
scores of all 15 slots of a block match a float32 numpy transcription of the reference's formulas
(`tools/ref_dspine.py`, from github.com/Tencent/DSpine; largest difference 1e-4 on scores up to
33), and over 112 greedy tokens of a code answer the output is the plain greedy output with
97 of 116 drafts accepted, 7.4 tokens per target pass, 6.3 tok/s against 2.0 plain. It is a
known draft of Qwen3.8-27B (`--draft tencent/Qwen3.8-27B-DSpine-b16`), not a default.

**How a draft is found.** `--draft PATH` (or a repo id, `org/name:Q8_0` for one file of a GGUF
repository) uses that draft. Without `--draft`, a draft is used when one is on disk and the pair
is a default (the table below): a `dspark*` draft folder or GGUF inside the model folder (or a
`dspark*.gguf` beside a GGUF model), or a known draft of the model (`dspark::KNOWN`) in the
download cache, i.e. an `org--name` folder next to the model's (the model is recognized by its
folder name, a converted copy's `name-oxinfer-q4`, a GGUF repository's `name-GGUF`, or a GGUF file
name up to its quantization). Nothing is downloaded implicitly; when a default draft is known but
missing, the CLI says so. `--draft auto` takes any draft found that way (default or not) and,
when there is none, fetches the model's known draft (its Hugging Face original) into the cache:

```sh
./target/release/oxinfer --model Qwen/Qwen3-8B-GGUF:Q8_0 --draft auto -p "..."  # fetches deepseek-ai/dspark_qwen3_8b_block7 once
./target/release/oxinfer --model Qwen/Qwen3-8B-GGUF:Q8_0 -p "..."               # then uses it by default
./target/release/oxinfer --model Qwen/Qwen3-8B-GGUF:Q8_0 --no-draft -p "..."    # plain
```

Library: `EngineOptions::draft` (`auto`, a path or repo id, `none`; unset for the default) and the
C API key `draft`; `dspark::draft_for`, `default_draft`, `known_drafts`, `auto_repo`, `draft_in`
and `engine::resolve_auto_draft` do the search.

**Each round** (unless `--spec-draft-fixed`, or when the model streams) is a draft pass or a plain
step, whichever has given more tokens per second lately (measured, the first two samples of each
kind discarded as warm-up). While plain steps win, a draft round is still tried now and then, as
rarely as keeps the probes' expected loss (a draft round's recent time beyond the plain time of the
tokens it gave) within 2% of the plain steps' time (every 4 to 256 rounds). A draft pass costs
about the same for any number of drafts used, so it drafts the whole block (or the most
profitable length where each draft costs more); then it verifies the part of the block with the
most expected tokens per second: the cost of verifying each length is measured, and estimated
where not yet measured from the measured lengths through a small table of verification costs by
token count for the backend (`spec_cost::CostPrior`: Metal's exact and fast kernels, the CPU's),
and the chance that each draft is accepted (when
the ones before it were) is estimated from its probability under the draft model, calibrated
online by tenths (decayed counts of verified drafts and accepted ones, with the draft's own
probability as a prior). The cut depends on the drafts only, so sampling keeps the target's
distribution. The draft's context (keys and values of the committed positions) is computed
lazily, in one pass before the next draft: rounds without a draft add no draft work. The draft's
GPU passes run on the fast batched kernels also with `--exact-verify` (`--exact-draft` /
`fast_draft=0` to keep them exact): the drafts differ in rounding only, and the output not at all.

**On the GPU** (Metal, GPU decoding on), the verification is one decode pass for all its tokens,
each token's arithmetic exactly the single-token kernels' (the output is the plain GPU greedy
output bit for bit). The multi-token matrix-vector kernels take the tokens 4 at a time over 2
rows per threadgroup: each row chunk's quants are decoded to floats once (Q4, Q4_0, Q8, Q8_0,
bf16, f16; the products and sums are then the single-token kernel's, in its order), each token's
inputs loaded once for both rows. For 8 tokens of a 17408 x 5120 matrix that is ~400 us at Q8 and
~500 us at Q4 (one token: 180 / 100 us; before: 620-1000 us), an 8-token verification of
Qwen3.8-27B at Q4 ~150 ms instead of 205-280 (a plain step: 30 ms). MoE targets verify in one
pass too (Qwen3.5-35B-A3B: 9 tokens in 30-45 ms, a plain step 6-8 ms; Gemma 4 26B-A4B's graph
takes the same path, untried for lack of a draft): the attention, recurrent and shared parts over
all the tokens, each token's routing and experts with the single-token kernels (tokens route to
different experts). A round without drafts runs a one-token plan (the plain decoding kernels plus the
feature copies), and the plans of a model share their device copies of the caches. The draft runs
as two such passes (its context and its block).

Defaults (Metal, M5 Max): a pair is on by default where it was faster than plain decoding on
average over 8-12 prompts (code, prose, chat, math, 200 tokens each). The numbers below are exact
verification; "fast" pairs are on only with [fast verification](#fast-verification) (the
default), where they gain (see its table):

| target | draft | default | plain -> DSpark, mean tok/s (code / prose / chat / math) | load |
|---|---|---|---|---|
| Qwen/Qwen3-4B (bf16) | deepseek-ai/dspark_qwen3_4b_block7 | yes | 52.2 -> 107.2 (48 -> 115 / 53 -> 71 / 53 -> 99 / 55 -> 145) | 13-15 |
| Qwen/Qwen3-8B (Q8_0 GGUF) | deepseek-ai/dspark_qwen3_8b_block7 | yes | 60.0 -> 78.7 (61 -> 95 / 59 -> 58 / 60 -> 60 / 60 -> 101) | 6-9 |
| Qwen/Qwen3-8B (Q8_0 GGUF) | ankk98/dspark-qwen3-8b-block7-Q4_K_M-GGUF | yes | 60.0 -> 77.9 | 6-9 |
| Qwen/Qwen3-14B (Q8_0 GGUF) | deepseek-ai/dspark_qwen3_14b_block7 | yes | 31.5 -> 44.4 (34 -> 56 / 34 -> 33 / 34 -> 39 / 25 -> 50) | 5-14 |
| Qwen/Qwen3-14B (Q8_0 GGUF) | Anbeeld/Qwen3-14B-DSpark-GGUF (Q8_0) | yes | 31.5 -> 43.5 | 5-14 |
| google/gemma-4-12B-it (q8) | deepseek-ai/dspark_gemma4_12b_block7 | yes | 34.6 -> 43.1 (34 -> 48 / 34 -> 36 / 35 -> 37 / 36 -> 52) | 11-16 |
| google/gemma-4-12B-it | ankk98/dspark-gemma4-12b-block7-Q4_0-GGUF | no | Q4_0 throughout: fewer drafts accepted (4.3 tokens per round on a code prompt vs 5.2) | |
| Qwen3.8-27B (q4) | RadixArk/Qwen3.8-27B-DSpark | fast | 30.6 -> 29.6 (31 -> 31 / 31 -> 29 / 30 -> 29 / 30 -> 30) | 6-12 |
| Qwen3.8-27B (q4) | jialinyyzz/Qwen3.8-27B-DSpark-drafter | no | 30.6 -> 29.5 | 6-12 |
| Qwen3.5-35B-A3B (q4) | jinzex/Qwen3.5-35B-A3B-DSpark | no | 126.9 -> 85.6 (125 -> 89 / 128 -> 84 / 136 -> 85 / 119 -> 84) | 13-24 |
| google/gemma-4-31B-it (q4) | RedHatAI/gemma-4-31B-it-speculator.dspark | fast | 23.2 -> 22.4 (21 -> 21 / 24 -> 23 / 24 -> 22 / 25 -> 23) | 12-24 |
| google/gemma-4-31B-it (q4) | Hikari07jp/DSpark-Gemma-4-31B-draft | no | 23.2 -> 21.6 | 12-24 |

All the outputs above are the plain greedy outputs, token for token (both GGUF and Hugging Face
drafts). Where the draft is not a default, the policy decodes mostly plainly and the loss is its
probes: verifying 8 tokens costs ~5 plain steps at Q4 (the multi-token kernels must reproduce the
single-token arithmetic, see the llama.cpp comparison below) against ~2-3 at Q8 / bf16, so the Q4
targets only gain on code and math. Qwen3.5-35B-A3B decodes a token in 6-8 ms; a pass over 9
tokens costs 30-45 ms (each token's 8 routed experts are its own) and a draft pass 15 ms, so even
its code rounds (5 tokens, 65% of the drafts accepted) lose, and on prose the plain rounds run at
plain speed while 6 probes (75 ms each) cost the 30%.

Agreement:

| target | draft | agreement with the float32 reference |
|---|---|---|
| Qwen/Qwen3-4B (bf16) | deepseek-ai/dspark_qwen3_4b_block7 | rel. logit error 2-2.5e-6 (CPU), 1.2e-4 (Metal); same drafts |
| Qwen3.8-27B | RadixArk/Qwen3.8-27B-DSpark | 2-4e-6; same drafts |
| Qwen3.8-27B | jialinyyzz/Qwen3.8-27B-DSpark-drafter | 1.5-2.3e-6; same drafts |
| google/gemma-4-12B-it | deepseek-ai/dspark_gemma4_12b_block7 | 1.8-3.4e-6; same drafts |
| google/gemma-4-31B-it | RedHatAI/gemma-4-31B-it-speculator.dspark | 2.6-9.1e-6; same 8 drafts |
| google/gemma-4-31B-it | Hikari07jp/DSpark-Gemma-4-31B-draft | 1.0-2.3e-6; same 15 drafts |
| Qwen/Qwen3.5-35B-A3B | jinzex/Qwen3.5-35B-A3B-DSpark | 1.6-2.7e-6; same 8 drafts |

(bf16 targets on the CPU; the reference takes the target's embeddings and head in bf16, so with
a Q4 target, whose head is Q8, the draft logits differ by 4-13% while the drafts stay the same.)

GGUF drafts against the original draft (same target features, all 7 slots, chained on each
draft's own tokens): llama.cpp master's conversion of the Gemma 4 12B draft at F16 matches to
2-3e-7 relative (KL < 1e-12; the converter needed two local fixes: transformers 5.23 drops
`global_head_dim`, and it refuses the draft's logit soft-cap, which the `dflash` graph supports),
at Q8_0 to 0.6-1.4e-3 (KL < 1e-5); the Qwen3-8B conversion at Q8_0 to 4-7e-3, Anbeeld's Qwen3-14B
Q8_0 to 4-6e-3, ankk98's Qwen3-8B Q4_K_M to 5-9e-2 (KL < 6e-3), all with the same drafts; ankk98's
Gemma 4 12B "pure Q4_0" to 0.12-0.17 (same drafts on the target's head; with its own Q4_0 head the
first draft differed).

The reference is `tools/ref_dspark_hf.py` (DeepSpec's modeling code in float32, fed the target
features oxinfer computes); `examples/dspark_check.rs` writes the features and the draft logits
and compares greedy output with and without the draft.

**DSpark or MTP.** Qwen3.5 / 3.8 models also have their own multi-token-prediction layer
(`--mtp`, see [Speculative decoding](speculative-decoding.md#speculative-decoding)). Its verification now runs as the
same GPU passes (it used the CPU's multi-token kernels, so its greedy output followed CPU decoding
rather than plain GPU decoding; it is now plain GPU decoding token for token), and its draft head on
the GPU. Same prompts, 200 tokens, greedy, tok/s (tokens per verification, drafts accepted; the
Qwen3.8-27B copy converted to Q4 takes its MTP layer from the original with `--mtp-from`):

| model | plain | DSpark (default policy) | MTP (3 drafts, adaptive) | default |
|---|---|---|---|---|
| Qwen3.8-27B (q4; load 6-12) | code 30.8, prose 31.1, chat 30.3, math 30.3 | 31.2, 29.1, 28.8, 29.6 (RadixArk) | 35.6 (3.3, 82%), 25.7 (2.3, 53%), 26.3, 34.3 | plain |
| Qwen3.5-35B-A3B (q4; load 13-24) | 125, 128, 136, 119 | 89, 84, 85, 84 | 109 (3.2), 82 (2.2), 81, 104 | plain |
| Qwen3.5-4B (bf16; load 10-13) | 55.8, 50.8, 61.2, 61.1 | (no draft) | 76.0 (3.1), 65.2 (2.2), 71.5, 92.3 | MTP |
| Qwen3.5-9B (q8; load 8-11) | 57.2, 56.5, 56.8, 57.8 | (no draft) | 81.3 (3.3), 58.9 (2.2), 63.2, 88.3 | MTP |

MTP drafts one token per step (each step reads its decoder layer and the LM head), DSpark a
whole block per pass; on code and math MTP accepts as much as DSpark at a lower cost per round, but
it has no plain fallback, so it loses on prose and chat, where its acceptance drops to ~50%. MTP is therefore
the default for Qwen3.5-4B and Qwen3.5-9B (`qwen_mtp::BY_DEFAULT`; `--no-draft`, engine
`draft=none`, decodes plainly), and neither for Qwen3.8-27B nor Qwen3.5-35B-A3B at Q4. With CUDA
decoding, neither MTP nor DSpark is a default: the drafts run on the CPU, and plain GPU decoding
is faster (see [CUDA](platforms.md#cuda)); `--mtp` / `--draft` still use them.

Against llama.cpp (master of 2026-11-02, `29c720eaf7`, `llama-server`, `--spec-type draft-dspark`,
every layer on the GPU; the same GGUF target and draft files, the drafts converted by
`convert_hf_to_gguf.py`; 12 prompts, 200 tokens, greedy, thinking off; tok/s means, drafts
accepted in parentheses, load 5-13):

| target, draft | plain llama.cpp / oxinfer | llama.cpp, 7 drafts | llama.cpp, 3 drafts | oxinfer (default policy) |
|---|---|---|---|---|
| Qwen3-8B Q8_0, dspark_qwen3_8b Q8_0 | 61.6 / 60.9 | 168.3 (code 213, prose 110; 31-75%) | 119.5 (50-90%) | 77.5 (code 97, prose 61; 59-89%) |
| gemma-4-12B-it Q8_0, dspark_gemma4_12b Q8_0 | 36.0 / 36.5 | 81.9 (code 126, prose 58; 27-64%) | 69.5 (51-84%) | 43.6 (code 54, prose 37; 53-81%) |

Plain decoding runs at the same speed, and the drafts agree (oxinfer accepts more of them since it
cuts unlikely ones), but llama.cpp verifies 8 tokens for little more than a plain step (its prose
runs at 110 tok/s with 31% of the drafts accepted, against 62 plain): its batched kernels reorder
the arithmetic (a token's logits depend on the batch), where oxinfer's verification must
reproduce the single-token kernels bit for bit to keep greedy output identical to plain decoding
(an 8-token verification costs ~2 plain steps at Q8, ~5 at Q4). Fast verification (below, the
default) lifts that constraint.

## Fast verification

On by default for a DSpark draft's rounds; `--exact-verify` (engine / C API / server key
`fast_verify=0`; `DsparkOptions::fast_verify`, `MtpOptions::fast_verify` false) turns it off,
so that greedy output is the plain greedy output token for token (the Q4 drafts marked "fast"
above are then not used by default either). Since December 17 an MTP layer's rounds and prompt
lookup's own are verified exactly on Metal unless `--fast-verify` (`fast_verify=1`) asks for
the fast kernels for every drafter: a reply verified on them follows the lengths of its
rounds in rounding, so what its session measured before, and those two drafters lose nothing
to 3% without them on an M3 Ultra (Qwen3.5-4B with its MTP layer 94.8 -> 101.1 to 102.1
tok/s, as on the M5 Max below), where a DSpark draft loses 14% to 17% (Qwen3-8B Q4_K_M: 119.8
to 122.4 -> 100.6 to 101.9, under plain decoding's 106 to 107) and 22% to 44% on the M5 Max
([what exact verification costs on Metal](performance.md#what-exact-verification-costs-on-metal-december-17)).
The multi-token GPU
passes (the verification, and the DSpark draft's own passes) then run their matmuls on batched
kernels (`metal_fastv.metal`): 8x8 f32 simdgroup-matrix products over all the tokens, the
weights dequantized straight into the lanes' matrix fragments (each 32-value block's K order
permuted alike for the weights and the inputs, so nothing goes through threadgroup memory), each
weight read once for the whole pass. An 8-token pass of a 17408 x 5120 matrix then costs
1.15x one token at Q8_0 (189 vs 164 us; the exact kernels ~400 us), 1.1-1.2x at bf16, 1.4x at
Q4 (16 tokens: 1.2-2.2x). Formats: bf16, Q8, Q4 (affine too), F16, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K;
others keep the exact kernels. Everything else (attention, norms, the MoE experts) is unchanged.

The sums are taken in another order, so the logits differ from one-token decoding in rounding,
and greedy output may drift from plain greedy output at a near-tie; sampling still draws from
the model's distribution up to that rounding. In practice the difference is f32 rounding noise
(`examples/dspark_check.rs --gen 200 --fast --drift`: the plain greedy output fed through
8-token passes, fast vs exact, each with its own caches):

| target | max \|logit diff\| (mean / max over 200 positions) | KL (mean / max) | top-1 changes |
|---|---|---|---|
| Qwen3-8B Q8_0 | 3.0e-5 / 6.5e-5 | 4e-12 / 1.4e-10 | 0 |
| gemma-4-12B-it (q8; prose / math) | 6.1e-5 / 3.4e-4, 6.1e-5 / 1.8e-4 | 1e-11 / 1.3e-10 | 0 |
| gemma-4-31B-it (q4) | 1.1e-4 / 3.9e-3 | 3e-12 / 2.2e-10 | 0 |
| Qwen3.8-27B (q4) | 1.7e-5 / 4.7e-5 | 6e-12 / 6.2e-11 | 0 |

Every greedy output of the table below (8 prompts x 7 models, 200 tokens) is the plain greedy
output token for token, and so are two 1000-token Qwen3-8B outputs (587 and 992 tokens).

Speed (M5 Max, 8 prompts: code, prose, chat, math, 200 tokens, greedy, `--no-system`; tok/s
means; plain / exact / fast interleaved prompt by prompt, 2 repetitions, 1 for the Q4 models;
llama.cpp from the table above, Q8_0 GGUF target and draft, 7 drafts):

| target, draft | plain | exact | fast (default) | llama.cpp | load |
|---|---|---|---|---|---|
| Qwen/Qwen3-4B (bf16), dspark_qwen3_4b | 63.9 | 112.9 | 145.5 (code 176, prose 111) | | 1.3-3.2 |
| Qwen/Qwen3-8B (Q8_0 GGUF), dspark_qwen3_8b | 63.1 | 84.2 | 125.5 (code 131, prose 95) | 168.3 | 1.7-3.8 |
| google/gemma-4-12B-it (q8), dspark_gemma4_12b | 38.8 | 52.6 | 92.6 (code 107, prose 59) | 81.9 | 2.1-8.3 |
| Qwen/Qwen3.5-4B (bf16), MTP | 62.9 | 86.7 | 85.9 | | 2.4-6.6 |
| Qwen3.8-27B (q4), RadixArk DSpark | 34.5 | 32.9 | 44.5 (code 57, prose 35) | | 1.4-4.3 |
| google/gemma-4-31B-it (q4), RedHatAI speculator | 27.4 | 25.9 | 46.2 (code 55, prose 29) | | 2.8-6.3 |
| Qwen3.5-35B-A3B (q4), jinzex DSpark (not a default) | 169.3 | 122.7 | 126.3 | | 3.6-7.2 |

Fast verification makes the Q4 dense drafts pay (Gemma 4 31B +69%, Qwen3.8-27B +29% over plain;
both drafts are therefore defaults with it),
and closes most of the gap to llama.cpp on Gemma 4 12B; on Qwen3-8B the rest is the draft's own
passes (~9 ms a round against ~19 ms for an 8-token verification, plain step 16 ms: the Markov
head's 7 chained submissions alone take 2 ms). MTP on Qwen3.5-4B gains nothing (its 4-token bf16
verification already cost about one step), nor does Qwen3.5-35B-A3B (each token's 8 routed
experts are still read per token).
