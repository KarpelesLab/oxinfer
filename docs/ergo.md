# Amazon Ergo

`Amazon-FMR/Ergo` (`ergo`, `ErgoForCausalLM`; 64 layers of 8192, 256 routed experts a layer of
which 8 per token plus a shared one, 1.1T parameters of which 1.08T are routed experts, about 55B
read per token, 626 GB of safetensors with MXFP4 experts) runs on `ergo.rs`: text only, on the
CPU, mapped from disk. **The model was never run on its real weights, whole or in part.** The
download to the machine that would have run it (a DGX Spark behind a 9 MB/s line) takes 39 hours
and was still going when this was written, and no timed run could be made there in the meantime
(below). What follows was measured on tiny checkpoints against transformers' model, on the
release's real headers and on six real experts fetched with range requests. Whether the released
weights give coherent text here, and at what speed, is **not known**.

## Where the architecture comes from

The repositories ship no modeling code. Three implementations were published with the release
(2026-12-01):

- transformers, merged on `main` (pull request 51575): `src/transformers/models/ergo/
  modeling_ergo.py` and `configuration_ergo.py`, and the checkpoint's tensor names and
  orientations in `src/transformers/conversion_mapping.py` (the `"ergo"` entry). This is what
  `ergo.rs` follows, and what it is compared with.
- vLLM, in an open pull request (71117, head `e21ff01b`): `vllm/models/ergo/` (`configs.py`,
  and under `nvidia/` `model.py`, `moe.py`, `attention.py`, `norm.py`, `ops/norm.py` and
  `ops/moe.py` were read; `ops/attention.py` was not). It computes the same function with fused
  kernels, states the residual mix in closed form, and is where the note below on the experts'
  activations comes from.
- SGLang, in an open pull request (54467, head `f27c133c`): `python/sglang/
  quantize_ergo_checkpoint.py` and `srt/layers/quantization/mxfp4.py` were read for the MXFP4
  tensor layout (the quantizer that writes it and the decoder that reads it). Its model file
  (`srt/models/ergo.py`) was not read.

What they say, and `ergo.rs` does:

```text
layer:  x = g(s_a) * post_attention_norm(attn(attention_norm(x))) + r(s_a) * x
        x = g(s_f) * post_ffn_norm(ffn(ffn_norm(x)))              + r(s_f) * x
        g(s) = sigmoid(s),  r(s) = sqrt(1 - sigmoid(s)^2)          per hidden dimension
attn:   [q | k | v] = wqkv(n);  q, k RMS-normed per head;  softmax(q.k / sqrt(128));  wo
ffn:    layer 0:  down(relu(up(n))^2)                             32768 wide
        others:   sum_k w_k * norm_e(down_e(relu(up_e(n))^2))     8 of 256 experts, 4096 wide
                  + norm_s(down_s(relu(up_s(n))^2))               the shared expert, 8192 wide
```

- **Gated residuals, norms on both sides.** Each branch is RMS-normed on its way in and on its
  way out, and mixed into the stream with a learned weight per hidden dimension
  (`post_attention_residual.scale`, `post_ffn_residual.scale`): the branch times `sigmoid(s)`,
  the stream times `sqrt(1 - sigmoid(s)^2)`. Every norm is `x * rsqrt(mean(x^2) + 1e-12) *
  weight`. The stream is float32.
- **Local and global attention.** Grouped-query attention, 64 query heads of 128 over 8
  key-value heads, queries and keys RMS-normed per head with a learned weight. Every fourth layer
  (the 4th, 8th, ... 64th: 16 layers) attends to the whole context and has **no position
  information at all**. The other 48 attend to the last 512 tokens, the query's own included,
  with rotary positions on adjacent pairs (base 1e6, frequencies in float32, angles in float64).
  A `global_attention_scale` multiplies the logits of the global layers; it is null in the
  release.
- **Experts without a gate, each with its own norm.** An expert is one up projection, a squared
  ReLU and one down projection. The router is a matrix without bias; the 8 experts with the
  largest `sigmoid(logit) + router_bias` are taken (the bias chooses, it does not weigh), and
  weighted by their sigmoid scores renormalized over the 8, times `moe_routed_scaling_factor`
  (2.83). Each routed expert's output is RMS-normed with that expert's own scale vector
  (`expert_output_norm.scale`, `[256, 8192]`) *before* the weighted sum; the shared expert's
  output is normed with its own scale and added. The first layer has a dense MLP instead.
- **Untied float32 embeddings**, a bf16 head, vocabulary 262,144.

What the reference does and oxinfer does not: it rounds what enters each matrix to bf16 (the
stream stays float32), and its serving engines run the experts on MXFP8 activations (vLLM's
`qat_activation_key`: the model was trained that way). Here everything between the weights is
float32. On trained weights that should matter little; it was not measured.

## The checkpoint

The layout is the one Amazon's training framework exports, not transformers' (which renames and
transposes at load). Read from the headers of all 65 shards:

| tensor | dtype, shape | |
|---|---|---|
| `tok_embeddings.weight` | F32 `[262144, 8192]` | 8.6 GB, rows read as needed |
| `output.weight` | BF16 `[262144, 8192]` | the head, 4.3 GB |
| `layers.N.attention.wqkv.weight`, `wo.weight` | BF16 `[10240, 8192]`, `[8192, 8192]` | 0.30 GB a layer |
| `layers.0.feed_forward.up.weight`, `down.weight` | BF16 `[32768, 8192]`, `[8192, 32768]` | the dense layer, 1.07 GB |
| `layers.N.feed_forward.gate_kernel` | BF16 `[8192, 256]` | the router, **inputs first** |
| `...shared_up_proj`, `shared_down_proj` | BF16 `[8192, 8192]` each | the shared expert, **inputs first** |
| `...up_proj`, `up_proj_scale` | U8 `[256, 4096, 4096]`, `[256, 4096, 256]` | MXFP4, outputs first |
| `...down_proj`, `down_proj_scale` | U8 `[256, 8192, 2048]`, `[256, 8192, 128]` | MXFP4, outputs first |
| `...expert_output_norm.scale`, `router_bias` | F32 `[256, 8192]`, `[256]` | |
| norms, residual gates | F32 `[8192]`, `[128]` | |

Only the routed experts are quantized, and they are 575 of the 626 GB. MXFP4 as stored (SGLang's
`quantize_to_mxfp4`): the last dimension is the matrix's input cut into blocks of 32; each byte
of `up_proj` / `down_proj` holds two E2M1 codes (0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives),
element `2j` in the low nibble of byte `j`; each byte of `*_scale` is the block's exponent,
`2^(byte - 127)`, the smallest power of two that keeps the block's largest value in range. 4.25
bits a weight.

`Amazon-FMR/Ergo-bf16` (2.22 TB) stores the experts as bf16 `[256, in, out]`, which `ergo.rs`
also reads (the tiny checkpoints below use it; of the real repository only one shard's header was
looked at). `Amazon-FMR/Ergo-mxfp8` (1.17 TB, `F8_E4M3` with the same scale bytes) is refused at
load.

## How it runs here

- **Mapped, never loaded.** `--model Amazon-FMR/Ergo` always maps the files (`--mmap` is implied;
  loading them into memory is never tried). Nothing of the experts is copied, converted or
  repacked: `ergo::mxfp4_linear` decodes the rows of an expert a token is routed to straight
  from the mapped file, a row at a time into a 32 KB buffer of its thread, so the only pages
  touched are those of the 8 experts of each of 63 layers (35.6 MB an expert). The matrices
  stored inputs first run as they are (`ergo::in_out_linear`: `y += x_j W[j]`, skipping the rows
  whose input is zero, about half after a squared ReLU). The process's own memory is the
  routers and norms, 0.5 GB, plus the attention caches (0.5 MB a token).
- **A token reads 59.6 GB**: 41.6 GB of bf16 matrices outside the experts (the same ones every
  token: they must stay in the page cache) and 18.0 GB of experts (504 of the 16,128, other ones
  for other tokens: these come from storage unless a previous token left them in the cache).
- **CPU only**, whatever device is active (`gpu::on_cpu` around every pass): a device would be
  handed the 41.6 GB of matrices, in memory the experts need as page cache. `--device cuda` is
  refused.
- `--quant q8` / `q4` would requantize the matrices outside the experts into the process's own
  memory at load; the default keeps them bf16 in place. Not tried on the real model.
- No page-cache budget (`--stream` is refused): the system's page cache decides what stays.
- Chat format (`ergo_chat.rs`, from the release's `chat_template.jinja`): `Label<ctrl0>...
  <ctrl100>` turns joined by newlines, no `<bos>`, the template's own system prompt when none
  is given, a reasoning block `<ctrl1>...<ctrl2>` that `--think` leaves open and that is closed
  empty otherwise, tool definitions as JSON at the end of the system turn, calls as
  `<ctrl3>{"name":...,"arguments":{...}}<ctrl4>`, results as `CodeExecutor` turns. The tokenizer
  is the release's `tokenizer.json` through the usual loader.

```sh
# --no-system: the template's own system prompt (the default is oxinfer's, as for every family)
./target/release/oxinfer --model Amazon-FMR/Ergo --no-system -p "Why is the sky blue?" -n 64
```

## Agreement with transformers

`tools/ergo_tiny.py` writes a tiny checkpoint in the release's layout (its tensor names, dtypes
and orientations, MXFP4 experts as random codes and scale bytes) and runs transformers'
`ErgoForCausalLM` (5.26.0.dev0, `main` of 2026-12-02, torch 2.15 on the CPU) on it: the model is
loaded by transformers' own `from_pretrained` through its conversion mapping, from a copy of the
checkpoint whose experts are decoded to bf16 with SGLang's decoder and stored `[experts, in,
out]`, with no missing, unexpected or mismatched key. (transformers has no loader for Ergo's
MXFP4 tensors: its MXFP4 integration is gpt-oss's.) The weights come from a small generator that
`ergo.rs` repeats, so the unit test `ergo::tests::tiny_matches_transformers` builds the same
checkpoint and pins the reference's logits and greedy tokens without any file.

| checkpoint | against transformers in float32 | against transformers in bf16 |
|---|---|---|
| 5 layers of 64, window 4, 6 experts (2 a token), MXFP4; 12 tokens | max logit diff 4.7e-6, cosine 1.000000000, 12/12 top tokens, 8/8 greedy tokens | 9.0e-2, 0.99985, 11/12, 4/8 |
| the same with bf16 experts and `global_attention_scale` 1.5 | 5.5e-6, 1.000000000, 12/12, 8/8 | 2.9e-1, 0.99937, 12/12, 8/8 |
| 12 layers of 256, 8 heads of 32 over 2, window 16, 16 experts (4 a token), MXFP4; 200 tokens | 2.5e-5, 1.000000000, 200/200, 32/32 | 6.0, 0.919, 103/200, 1/32 |
| the same with bf16 experts and the scale | 2.8e-5, 1.000000000, 200/200, 32/32 | 5.5, 0.943, 125/200, 0/32 |

Logits reach 4 to 10. The float32 column is the comparison: every position's logits, in one pass
of the whole prompt, then token-by-token greedy decoding. The bf16 column is transformers run as
the model card says (`dtype=torch.bfloat16`): since oxinfer equals its float32 run to 1e-5, that
column is in effect transformers against itself, and shows that a *random* model of this
architecture turns bf16 rounding into other experts and other tokens within a few layers. It says
nothing about trained weights either way.

The command line end to end (`ergo_tiny.py --tokenizer DIR --chat TEXT`: the 5-layer checkpoint
with the release's vocabulary, tokenizer and chat template): `oxinfer --model tiny --no-system -p
"What is the capital of France?" -n 24` feeds the 56 prompt tokens transformers gets from the
template and prints the text of transformers' 24 greedy tokens, character for character. The
same message through the OpenAI server (`oxinfer serve --model ergo=tiny,device=cpu`, one
`/v1/chat/completions` request at temperature 0) counts 56 prompt tokens and returns the same
text. With oxinfer's default system prompt and prompt lookup on (78 prompt tokens) the command
line runs as well, drafts and rollbacks included; that output has no reference.

Each tiny checkpoint has the dense first layer, local layers whose window is shorter than the
prompt, global layers, the routed and the shared experts, both residual gates, and float32
embeddings. Not covered by any comparison: a head width that is not `hidden / heads` (the release
has 128 both ways), and more than one dense layer.

Unit tests without a reference (`ergo::tests`): `mxfp4_linear` equals the product with the
explicitly decoded codes and gives each token the bits it gets alone; the same for
`in_out_linear`; the logits do not depend on how the tokens are cut into passes (23 tokens in
passes of 23, 9, 4 and 1); a rollback leaves no trace; the window, the global period, the global
scale, the rotary base, the number of experts and the routed scale each change the logits; the
chat format's renderings are those of the release's template (`ergo_chat::tests`, expected text
from transformers' `apply_chat_template`).

## The released weights: what was checked

Without the weights (`tools/ergo_headers.py` makes sparse files of the real sizes with the real
headers, and fetches chosen tensors into place with range requests; `ergo::released::*`):

- **Layout.** The loader accepts all 64 layers: 1275 tensors in 65 shards, every name, dtype and
  shape it reads. It reports 41.61 GB a token outside the experts and 17.97 GB of experts.
- **Six real experts** (layers 1, 32 and 63, two experts each, 36 MB an expert), decoded:

  | | `up_proj` `[4096, 8192]` | `down_proj` `[8192, 4096]` |
  |---|---|---|
  | rms of the decoded weights | 1.101e-2 to 1.102e-2 (`1/sqrt(8192)` is 1.105e-2) | 1.555e-2 to 1.562e-2 (`1/sqrt(4096)` is 1.5625e-2) |
  | scale bytes | 101 to 123, most often 120 or 121 | 115 to 125, most often 120 or 121 |
  | zero codes | 11.6% to 13.3% | 10.9% to 77.0% |
  | negative among the others | 50.0% to 50.3% | 50.0% to 50.1% |
  | blocks of 32 holding a code of magnitude 3 or more | all 1,048,576 | all 1,048,576 |

  No negative zero, no NaN scale. Every block uses its scale's whole range, as SGLang's
  quantizer leaves them, and the weights have the root mean square of an initialization kept
  through training, which a scale bias off by one would double or halve.
- **The order of the elements**, which no histogram shows. Neuron `j` of an expert is row `j` of
  `up_proj` and column `j` of `down_proj`, so the norms of the two should go together over the
  4096 neurons if the columns are read in the right order. The correlation of their logarithms
  is 0.97, 0.97, 0.94, 0.03, -0.33 and 0.39 for the six experts as read, and between -0.03 and
  0.02 with the two codes of each byte swapped. For the other matrix, the columns of `up_proj`
  against the float32 `ffn_norm` weight of the same hidden dimension: 0.71 and 0.75 in layer 1
  as read, 0.01 swapped (weaker in the other layers: 0.13, 0.09, -0.01, 0.01). So the low nibble
  comes first, in both tensors, as SGLang's code says.
- **The tokenizer**: oxinfer's ids for two texts with control tokens, accents, CJK, runs of
  spaces and tabs are those of transformers on the release's `tokenizer.json`. That file and the
  SentencePiece model vLLM loads (`tokenizer.model`) agree on 8 plain texts (they differ, as
  transformers documents, on text that spells a control token such as `<ctrl0>`: `tokenizer.json`
  makes it the token).
- **The repository's files**: `cargo test --lib hf::audit -- --ignored` resolves 70 files, 626.10
  GB (the ordinary transformers layout: no entry in `hf.rs`'s `LAYOUTS` is needed).

None of this proves the function computed on the real weights is the model's: that takes a run
that gives sensible text, or a comparison with a reference run on the real weights.

## On a DGX Spark

**No timed run was made, on any number of layers.** What was done on the machine (aarch64, 10
Cortex-X925 and 10 Cortex-A725 cores, 121 GB of memory shared with its GPU, 3.1 TB free on NVMe,
Wi-Fi uplink measured at 8.9 MB/s):

- The download, started 2026-12-02 04:46 JST at half the line (4.5 MB/s, the machine's uplink
  also carries a live server's traffic): 17.3 GB an hour later, so about 39 hours in all. Each
  shard is checked against the repository's SHA-256 as it completes.
- A CPU-only build (`cargo build --release --no-default-features -j 6`).
- On the three shards that had arrived and passed their checksums (the embeddings and head, the
  dense first layer, the first layer with experts), the checks that take a fraction of a second:
  the loader takes the two layers, the tokenizer check passes, and two experts of layer 1 give
  the statistics above (expert 0 the very numbers of the range requests; expert 77: 0.97 between
  the neurons' norms as read, -0.04 swapped).

Runs that load the machine or time anything there must hold its `heavy.lock`, and the cluster
server that serves real traffic is itself started under that lock and holds it for as long as it
runs (9 hours when this was written). So the timed runs prepared for the first layers
(`ergo::released::speed`: a short prompt, decode steps, the bytes read from storage and the
resident memory of each, then the same step again with its experts cached) and for the whole
model were not started; they do not wait for the lock, they refuse. They are left there:

```sh
cd ~/oxinfer-work/ergo
tail -2 fetch.log; wc -l verified.txt            # the download: "all done" and 67 lines when whole
(nohup setsid ./fetch.sh 4500k >> fetch.log 2>&1 < /dev/null &)   # resume it (whole files are skipped, a partial one continues)
./part.sh 4 4     # decode steps on the first 4 layers (needs shards 1-5; the 4th layer is the first global one)
./run.sh 16       # the whole model: a 20-token chat prompt, 16 tokens; log in run.log, memory and reads in run-mem.log
```

What a run should show, from the arithmetic alone and **not measured**: resident memory of about
42 GB of file pages plus whatever experts the page cache keeps, about 1 GB of the process's own;
a prompt of 20 tokens reading up to 270 GB of experts before the first token comes out (routed
evenly, 20 tokens would reach 47% of each layer's experts; how unevenly the model routes is not
known); then 18 GB of reads a token less what is already cached.

## Hardware reality

The vLLM recipe asks for 980 GB of GPU memory, and Amazon serves the model at 400 tokens a
second. From a disk the arithmetic is this, whatever the code:

- 41.6 GB must be in memory at every token (the attention, the shared experts, the dense layer,
  the head). On a machine with less than about 48 GB to spare for the page cache, every token
  reads them again from storage.
- The 18.0 GB of experts a token is routed to are other experts at the next token. What part of
  them the page cache already holds depends on how much memory is left after the 41.6 GB and on
  how much the routing repeats, which was not measured. With nothing cached a token costs 18 GB
  of reads: 6 s at 3 GB/s.
- A prompt costs more than its length suggests: every token of it is routed to 8 experts of 256
  in each layer, so 20 tokens, routed evenly, touch 47% of the experts (270 GB) and 100 tokens
  96%.
- The compute itself, 59.6 GB of weights against one activation vector for each token, was not
  timed on real weights.

So this is a way to *run* Ergo on a machine with a few hundred GB less memory than it needs,
slowly, not a way to serve it. How slowly is what the run above is for.

In a cluster the model is never placed by itself: the figure a member is asked for is the size of
the files (626 GB), more than the memory budget of any member of the cluster this was written
for, alone or split in two (`place_tests::a_model_larger_than_every_member`), and a request that
names it on a server with a memory budget is refused with `insufficient_memory` (as the
registry's admission reads; not exercised). An operator who
lists it by hand, on a server without a budget or with `memory_gb` stating what it may take, gets
it loaded mapped as above; a split across members is not implemented for this family.

## The licence

"Amazon Ergo Open-Weights License" (`LICENSE.md` in each repository, with an acceptable use
policy dated 2026-12-01). In short, as read:

- Free of charge: use, run, deploy, copy, fine-tune and modify, merge, publish, distribute,
  sublicense and sell copies, provided the licence goes with every copy or substantial portion.
- Use must follow the law and the acceptable use policy (Exhibit A: no illegal or fraudulent
  use, disinformation, privacy violations, violence or self-harm, harm to minors, harassment,
  attacks on systems, IP infringement, spam, and no deliberate circumvention of the model's
  safety measures or alignment). The licensee is responsible for guardrails, for telling end
  users the risks, and for human oversight of consequential decisions; the model is "not
  intended" for people under 18 or for uses the EU AI Act classes as high-risk.
- A company (with its affiliates) whose gross revenue exceeds US$20 million in any 12
  consecutive months and that runs a "Model as a Service business" (giving third parties access
  to models for inference or fine-tuning through an API or hosted endpoint) needs a separate
  written agreement with Amazon before offering Ergo or a customized version in it. Internal
  use, research, and using the model as a component of one's own product are outside this.
- No using Ergo to reverse engineer or reconstruct its training data.
- No warranty, no liability.

This is a summary, not advice; the text is short and is the authority.

## Session snapshots

The snapshot keeps keys and values for global and sliding attention, including older
positions a new branch of the conversation can use.
[Prompt caching](sessions.md) can write these states and tokens to disk by default.
Use `--prompt-cache none` to turn it off, or `--save-session` and `--load-session`
for explicit continuation.

## Not done

- **A run of the whole model**: no text, no measured speed for 64 layers, no comparison with a
  reference on the real weights.
- **The draft model** (`Amazon-FMR/Ergo-dspark`, 3.24B, 6.5 GB of bf16): a DSpark draft of 5
  Qwen3-style layers (width 8192, a 32,768-token window) that reads the target's stream at
  layers 1, 16, 31, 46 and 61 through `fc` (`[8192, 40960]`) and proposes 8 tokens with a
  rank-256 Markov head and a confidence head. Its repository has the weights and a config, no
  code (the card says the serving runtime provides `DSparkDraftModel`). `dspark.rs` reads drafts
  of this format for other targets, and `ErgoModel` implements the interface they drive (the
  stream entering chosen layers, rollback), but the two were not put together: `--draft` is
  refused for Ergo.
- **The 1M-token context.** Nothing longer than 200 tokens was run (on tiny checkpoints). The
  caches are float32 and kept for every layer: 0.52 MB a token, so 4 GB at 8,000 tokens and 524
  GB at a million; the 48 local layers keep every key although they read the last 512.
- **MXFP8** (refused at load) and the **bf16 release** (its layout loads on tiny checkpoints; the
  2.22 TB were not fetched, and of its headers one shard's was read).
- GPU decoding, a page-cache budget, cluster splits, LoRA adapters, `--save-quantized`.
- Runtime interventions, activation capture and decisions (refused by the engine).
- Reading a control token spelled in a message as text (transformers' `sanitize_control_tokens`):
  as for the other families, a message that contains `<ctrl100>` gets the token.
- Forced tool calls (constrained decoding of the call's JSON), and the reference engines' "strict
  thinking" (no control token but the closing one inside a reasoning block).
