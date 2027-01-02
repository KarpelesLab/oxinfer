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

## Ora 1.9 bpw

[`oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR`](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR)
is a **text-only** edition with reasoning and tool support. It has no vision encoder.
The model ID selects the two safetensors shards in the repository root and skips the
separate `exllamav3/` export. A local folder with the root files works too.

```sh
oxinfer --model oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR --quant q4 -p "What is the capital of France?"
oxinfer serve --model ora=oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR,quant=q8
```

The download is **6.6 GB**. Allow more memory for inference. During loading, oxinfer
reconstructs the mixed-rate EXL3 projections one matrix at a time and keeps the token
embedding in its packed `HAD128_IQ2_XXS` form.

| Load option | Approximate memory for weights |
|---|---:|
| Default (bf16) | 53.4 GB |
| `--quant q8` | 30.3 GB |
| `--quant q4` | 15.3 GB |

Allow extra space for temporary matrices during loading, the KV cache, working buffers
and any GPU copies. The q8 and q4 options quantize the reconstructed weights again,
which can change the output. The loader maps the source files automatically. It cannot
stream the reconstructed projections from those files or export them with `--save-quantized`.

The released checkpoint answered a short chat prompt on an x86 CPU in q4 and q8 and
on a DGX Spark in bf16 with CUDA. The Spark used about 104 GiB of system memory in
total during generation, including the GPU copy and other processes.

## Unbound and Enpitsu JA

[`nokeepai/Muse-Glimmer-1.5-30B-Unbound`](https://huggingface.co/nokeepai/Muse-Glimmer-1.5-30B-Unbound)
is an uncensored derivative of Meta's Glimmer. Its 12 bf16 shards (59.6 GB) include
the vision encoder. The catalog offers bf16, q8 and q4 at load time.

[`yasono-enpitsu/Muse-Glimmer-1.5-30B-Enpitsu-JA-Uncensored`](https://huggingface.co/yasono-enpitsu/Muse-Glimmer-1.5-30B-Enpitsu-JA-Uncensored)
is a Japanese-focused quantization of Unbound. Search for **日本語** or **Enpitsu** in
the Models view. On the command line, append a GGUF suffix to select the file.

| Suffix | Main file | Edition |
|---|---:|---|
| `:IQ3_S` | 13.59 GB | v1.1, Q8_0 token embedding |
| `:IQ2_M` | 10.30 GB | v1.0, smallest download |
| `:Q4_K_M` | 16.92 GB | v1.0, 4-bit |

画像も使う場合は、初回に画像用のファイル（3.85 GB）もダウンロードします。
テキストだけで使う場合は `--mmproj none` を指定すると、そのダウンロードを省けます。

```sh
oxinfer --model nokeepai/Muse-Glimmer-1.5-30B-Unbound --quant q4 -p "What causes tides?"
oxinfer --model yasono-enpitsu/Muse-Glimmer-1.5-30B-Enpitsu-JA-Uncensored:IQ3_S --mmproj none -p "日本の首都を漢字二文字で答えてください。"
oxinfer --model yasono-enpitsu/Muse-Glimmer-1.5-30B-Enpitsu-JA-Uncensored:IQ3_S --draft auto --image photo.jpg -p "この画像を日本語で説明してください。"
```

For images, oxinfer fetches the 3.85 GB BF16 projector alongside the main GGUF.
Use `--mmproj none` for a text-only download. On a fresh cache, `--draft auto`
adds the compact Japanese Q3_K_M DFlash-2 drafter (1.37 GB). The catalog uses the
GGUF files. The separate Basalt bundle is unsupported.

On CPU the published IQ3_S model answered the capital question with 「東京」 and
identified a red circle as 「赤い円」 with the projector and draft enabled.
For Unbound, the check covered the configuration, index and tensor headers of all
12 shards. For IQ2_M and Q4_K_M it covered the GGUF headers.

## CHiPS Abliterated V2

[Kujirachan’s CHiPS edition](https://huggingface.co/Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-V2-GGUF)
contains individual GGUFs for text chat, reasoning and tool calls. Search for
`CHiPS` in the web UI or pass `{"query":"CHiPS"}` to `oxinfer_catalog` over MCP.
Each selection downloads one model file. The repository has no vision projector
or DFlash drafter.

| Catalog suffix | Download | Weights |
|---|---:|---|
| `:UD-Q4_K_XL` | 15.69 GB | Q4_K matrices |
| `:UD-IQ2_XXS` | 10.74 GB | Mixed IQ and K blocks, smallest file |
| `:NVFP4` | 16.36 GB | NVFP4 projections and output, Q8_0 token embedding |
| `:Q8_0` | 29.61 GB | Eight-bit matrices |

To compare all 16 files in the December 29 listing, choose **Compare GGUF
files** in the web UI or call `oxinfer_gguf_variants` over MCP.

```json
{"model":"Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-V2-GGUF","limit":50}
```

Add `"curated":true` for the four catalog entries above. For example,
`"max_bytes":11000000000` narrows the list to the smallest file.

```sh
repo=Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-V2-GGUF
oxinfer --model "$repo:UD-Q4_K_XL" -p "What causes tides?"
oxinfer serve --model "chips=$repo:UD-IQ2_XXS"
```

The publisher updated the weights on December 29, 2026 and calls them V3.
The V2 repository ID, filenames and file sizes stayed the same. If you cached
a file earlier, run `oxinfer --model "$repo:UD-Q4_K_XL" --verify` with your
chosen suffix while online. You can also compare its `sha256sum` with the
[updated checksums](https://huggingface.co/Kujirachan/Muse-Glimmer-1.5-30B-CHiPS-Abliterated-V2-GGUF/blob/9c0bbd09f5a4d2d5baca2af7220283a78ba0f01f/SHA256SUMS.txt)
before relying on the revision. Verification alone leaves the file in place.
Adding `--refetch` deletes and downloads a mismatched file again.

The NVFP4 GGUF keeps a separate multiplier per matrix alongside its 36-byte
blocks. oxinfer applies these multipliers without rounding the MLP inputs to
four bits. Set `OXINFER_GLIMMER_ACT=nvfp4` to also use the file's input scales.
The ModelOpt folder still uses four-bit inputs by default.

On a 384-token sample from `tools/bench/corpus.txt` with 128-token chunks,
the default CPU path agreed with llama.cpp (`12994e6f`) on the most likely
token in 47 of 48 sampled positions. Mean KL divergence from that reference
was 0.00063 nats. With four-bit inputs the figures were 44 of 48 and 0.0275
nats. This checks agreement on one sample, not generation quality.

### CHiPS NVFP4 on a DGX Spark

On the same sample, CUDA agreed at 47 of 48 positions with mean KL of
0.00055 nats. On longer prompts the Spark read 16,574 tokens at 951 tok/s
and 32,788 at 922 tok/s. Each is one prompt, with the next 12 tokens
decoded at 14.6 and 14.4 tok/s respectively.

With several independent requests the GB10 can share each read of the
NVFP4 weights across up to 16 rows. The table gives aggregate decode
tokens/s for `glimmer_check --rows` on the same file, 137 tokens of
context, 24 timed steps, two runs per build in ABBA order.

| Sessions | Up to 8 rows per read | Up to 16 |
|---:|---:|---:|
| 8 | 102–104 | 104–105 |
| 9 | 60–62 | 116–117 |
| 12 | 80–81 | 143 |
| 16 | 101–104 | 164 |
| 17 | 75–77 | 110–111 |
| 24 | 101–105 | 143 |
| 32 | 102–104 | 163–164 |

All 756 rows checked at 9, 12, 15, 16, 17, 25 and 32 sessions matched
their solo logits. Another 125 matched at 9 and 16 sessions starting at
2,046 tokens. Larger batches still need more than one pass, hence the drop
at 17. The wider pass applies to resident weights with the default GGUF
input precision. For a busy server set the model options `parallel=16`
and `max_batch=16` if the individual KV caches fit. The defaults remain
four sessions and eight rows per batch.

### CHiPS UD-Q4_K_XL on a DGX Spark

The same comparison on the Q4_K file gives the following aggregate
decode rates. Its CUDA kernel uses one output row per warp. As with
NVFP4, the wider group shares the weight reads without changing the
order of the sums within a session.

| Sessions | Up to 8 rows per read | Up to 16 |
|---:|---:|---:|
| 9 | 61–63 | 103–111 |
| 12 | 82 | 130 |
| 16 | 106 | 144 |
| 17 | 77–78 | 108 |
| 24 | 105–106 | 130 |
| 32 | 105–106 | 143–144 |

All 756 comparisons at 137 tokens matched solo logits. The device test
also checks the individual products, paired gates and joined projections
with output padding at each width from 9 through 16.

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
  The weights stay in NVFP4 for every `--quant` setting. Loading the original
  checkpoint repacks the decoder on each open. A [saved copy](#mapped-nvfp4)
  keeps those blocks on disk. In the vision tower `mlp.fc1` is NVFP4 and the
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

### Mapped NVFP4

For repeated runs or [weight streaming](streaming.md), repack the ModelOpt
release once. Allow about 17.4 GB of additional disk space for the copy.

```sh
oxinfer --model meta-models/Muse-Glimmer-1.5-30B-NVFP4 --save-quantized glimmer-mapped
oxinfer --model glimmer-mapped --mmap -p "Why is the sky blue?"
oxinfer --model glimmer-mapped --stream --cache-budget-gb 6 -p "Why is the sky blue?"
```

The writer reads the original files through memory maps and interleaves
codes and scales in a 9 MiB scratch buffer. It keeps the input scales,
global factors, tokenizer and vision tower. Each saved weight is an array
of 36-byte blocks for 64 values. The `oxinfer_nvfp4=ggml` metadata identifies
this layout. The saved directory is for oxinfer.

On Linux x86-64, a seven-token raw prompt on the released model produced
the same 202,048 FP32 logits byte for byte on the CPU from the original
release, the mapped copy and the streamed copy with a 6 GB cache budget.
The test `saved_nvfp4_maps_blocks_and_preserves_vision` also compares
image features and a decode step on a tiny model.

For an open without inference, run the same raw prompt with
`--device cpu --threads 12 --mmap --print-prompt`. Three alternating
processes per layout on that shared machine gave median wall times of
16.10 s for the original and 0.54 s for the mapped copy. Median peak
resident memory went from 29,960 MiB to 109 MiB. The mapped copy defers
reading most weight pages until the first forward pass. Including the
seven-token prompt, the streamed run above peaked at 6,077 MiB.
The cache budget controls the weight reader and excludes other memory
such as session state.

#### M3 Ultra prompt and startup measurements

The CPU expands NVFP4 rows with NEON before applying the tensor-wide
factor. The order of the two scales stays the same. This also speeds up
the CPU comparison during the Metal self-check.

On a Mac Studio M3 Ultra (96 GiB, `ci` profile), the mapped release with
12 CPU threads read 64 raw prompt tokens at 20.7 tokens/s, up from 17.3,
and 128 tokens at 21.3 tokens/s, up from 19.4. These are medians of two
runs per length and build, reversing the build order. Each used the first
tokens of `tools/bench/corpus.txt`, then four greedy tokens with drafting
and prompt caching off. Generated tokens and top-five log probabilities
matched bit for bit. For Metal, median load time including the self-check
fell from 2.46 s to 1.84 s across four starts per build.

For the original NVFP4 checkpoint, macOS now reads ahead before
repacking large mapped tensors. When their middle page is cold, the
loader asks Darwin for the range in one request before the CPU workers
start reading separate blocks. A warm matrix needs only a one-page
residency check. This leaves the saved layout above unchanged.

On the M3 Ultra, median Metal load time for the original release fell
from 10.88 to 4.25 s on fresh APFS clones. A second process on the
same files took 2.40 s with both builds. Each build ran twice in
reverse order with mmap on and preload off. The 128-token raw prompt
from `tools/bench/corpus.txt` and eight greedy output tokens gave
identical output IDs and top-five log probabilities in all eight runs.

#### NVFP4 decode on the M3 Ultra

The Metal matvec reads four code bytes at a time with packed byte
vectors. The matrix may start at any byte offset. Each lane multiplies
the codes by the block scale and tensor factor in the original order.

On the same Mac with the mapped release, median decode speed rose from
38.0 to 40.6 tokens/s after 128 raw prompt tokens and from 37.4 to
39.9 after 512. Each comparison used two consecutive slices of
`tools/bench/corpus.txt` at each length, with 96 greedy output tokens,
then repeated the runs in reverse build order. Drafting, lookup and
prompt caching were off. Generated IDs and top-five log probabilities
matched bit for bit across both prompt lengths and both slices.

The batched kernels use the same packed loads. On the mapped release,
two sessions together went from 57.0–57.5 to 62.3–62.5 tokens/s, and
three from 61.8 to 63.0–63.1. Rates at one, four and eight sessions
changed by less than 1%. This used `glimmer_check --rows MODEL 20
1,2,3,4,8 17` twice per build with the order reversed. At every batch
size the first session's logits equaled its logits alone at all 22
steps, including the two warmups.

#### Long prompts on a shared CUDA card

For a mapped model on a busy card, try
[`OXINFER_GPU_SPLIT=free`](performance.md#using-the-available-memory-on-a-shared-cuda-card-december-30).
The last layers stay on the GPU. For a long prompt, the first layers
can also run there by sending their weights over PCIe for each chunk.
Decode continues to run those first layers on the CPU.

```sh
OXINFER_GPU_SPLIT=free OXINFER_GPU_PLAN_DEBUG=1 \
  cargo run --profile ci --all-features --example parity_bench -- glimmer-mapped \
  pp=512,2048,8192 tg=32 reps=3 device=cuda mmap=1 preload=0 draft=none \
  lookup=0 threads=12 prompt_cache=none max_context=12288
```

On a shared RTX 5080 with 13.5 GiB available, 45 of 52 layers stayed
on the card. Reusing attention buffers for the MLP reduced the shared
prompt arena from 570 to 545 MiB for 512 rows. This made room for the
first seven layers' prompt plan without lowering the 512 MiB reserve.
The gain depends on crossing that memory threshold.

| Prompt tokens | First seven layers on CPU | All prompt layers on CUDA |
| ---: | ---: | ---: |
| 512 | 142 tok/s | 1,004 tok/s |
| 2,048 | 87 tok/s | 984 tok/s |
| 8,192 | unmeasured | 967 tok/s |

These are medians of three warm passes. The engine processed the 8,192-token
prompt in four passes of 2,048 tokens each. Median generation speed
was 17.4 tok/s across three 32-token replies to a 16-token prompt.

On the first 512 tokens of `tools/bench/corpus.txt`, the 32 generated
tokens and their top 32 log probabilities matched byte for byte before
and after buffer reuse when placement stayed fixed. This held with
43 resident layers and all prompt layers on CUDA, and separately with
45 resident layers and seven prompt layers on CPU. Moving the latter
seven to CUDA changes rounding. The two replies shared the first three
tokens and diverged on the fourth. Set `OXINFER_GPU_CARD_MIN` above
the prompt length to keep the first layers on CPU during a comparison.

#### NVFP4 CPU decoding with AVX-512 VNNI

For matrices with widths divisible by 256, the CPU transposes the input
once per task so each VNNI lane can accumulate all 16 products of one
scale group. This saves repeated horizontal sums for every output row.
The CPU also prefetches packed weights from later rows of the same task.
The checkpoint layout and floating-point addition order stay the same.

On a shared Threadripper 9970X, these are **nanoseconds per 256 weights
per token** for a single thread, before and after the change. We ran
`kernel_bench` with synthetic matrices at Glimmer's feed-forward widths
on CPU 14, alternating the builds in A/B/B/A then B/A/A/B order. The
table uses the median of four runs per build, each reporting its best
of 15 passes.

| Matrix rows × columns | 1 token | 2 tokens | 4 tokens |
|---|---:|---:|---:|
| 19,968 × 6,656 | 9.94 → 7.07 | 4.89 → 4.21 | 9.35 → 2.79 |
| 6,656 × 19,968 | 20.83 → 6.37 | 15.19 → 3.79 | 8.16 → 2.90 |

Whole-model speed depends on shared memory bandwidth. With 12 threads on
the mapped NVFP4 release, the median over three 16-token greedy replies
stayed at 2.4 tokens/s. The logits sampled every eight tokens by
`glimmer_check --logits` matched byte for byte on 24 token IDs, both
one token at a time and in chunks of four.

#### Concurrent decode on CPU and split CUDA

When several Glimmer sessions decode together, the CPU shares the work
of reading each projection's weights across up to seven requests at a
time. Each request keeps its own position and attention cache. On a split
model the GPU can process up to eight requests per pass. For eight
requests the CPU works on two groups of four, then sends all eight
residuals to the GPU together. Batching is automatic for ordinary decode.
Streamed weights can also share a pass on CPU and discrete CUDA.
Interventions, captures and streamed mappings read directly by a
unified-memory GPU keep the per-request path.

The first measurement compared serial decode with batching the CPU
layers only. These are **total generated tokens per second** across the
active requests on the mapped NVFP4 release. The split uses a Threadripper 9970X
for the first 12 layers and an RTX 5080 for the last 40. Both runs use
logical CPUs 0–11. Compare serial and batched within each device setup.
The starting contexts differ between setups.

| Requests | CPU serial | CPU batched | Split serial | Split batched |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 3.6 | 5.9 | 12.1 | 18.8 |
| 4 | 3.5 | 6.9 | 12.2 | 18.6 |
| 8 | 3.4 | 7.0 | 12.1 | 18.9 |

```sh
cargo build --profile ci --all-features --example glimmer_check
bench=target/ci/examples/glimmer_check
taskset -c 0-11 "$bench" --rows glimmer-mapped 6 2,4,8 7 --cpu
OXINFER_GPU_SPLIT=40 taskset -c 0-11 "$bench" --rows glimmer-mapped 10 2,4,8 137
```

Append `--serial` to each benchmark command for the baseline. The benchmark
skips two warmup steps and takes the median step time over six steps on CPU
(7 tokens of initial context) or ten on the split (137 tokens). The table
gives the median throughput of three runs, reversing the order on the
second run. Timings exclude prompt processing, sampling and HTTP.

The first request's logits matched its solo run at all 360 steps.
`tests/glimmer_host_rows.rs` checks every row against its own session
at unequal positions on tiny BF16, NVFP4, INT4 and GGUF checkpoints.

With GPU batching enabled too, we repeated the comparison against the
CPU-only batching in `f1f7561e` on the same 12/40 split. This time we
used 14 timed steps after two warmups and 137 tokens of initial context.
The results are medians of three runs per version, reversing order for
the second pair. The first row matched solo decode in all 288 checks.
Other work on the host varied between runs, especially at two requests.

| Requests | Batch CPU layers only | Batch CPU and CUDA layers |
| ---: | ---: | ---: |
| 2 | 15.9 | 17.1 |
| 4 | 17.0 | 20.6 |
| 8 | 17.6 | 26.5 |

A separate server check used `--parallel 4 --prompt-cache none` with
`mmap=1,draft=none,lookup=0` and the same device setups. Four different
prompts went to `/v1/completions` one at a time, then all at once,
with `temperature=0`, `max_tokens=16` and `logprobs=2`. On each setup
the text, tokens, log probabilities and top two alternatives matched
for all 64 generated tokens. The server reported a maximum batch size of
four on both.

When every host layer is evicted after use, sharing the read matters
more than sharing the arithmetic. On the same 12/40 split, four requests
read about 2.9 GiB per step together, down from 11.8 GiB one at a time.
The GPU retained its 40 layers and the head throughout.

| Requests | Host layers read per step, serial / batched | Serial tok/s | Batched tok/s |
| ---: | ---: | ---: | ---: |
| 2 | 24 / 12 | 1.2 | 2.7 |
| 4 | 48 / 12 | 1.3 | 5.1 |

```sh
OXINFER_GPU_SPLIT=40 taskset -c 0-11 "$bench" --rows glimmer-mapped 4 2,4 12 --stream
```

Add `--serial` for the baseline. The table reports aggregate throughput,
the median of three runs in alternating order, with two warmups and
four timed steps per run. The reader counts pages missing from the OS
cache. Throughput depends on storage speed. The first row's logits
matched solo decode at all 72 steps.

#### Streaming on discrete CUDA cards

```sh
oxinfer --model glimmer-mapped --device cuda --stream --cache-budget-gb 6 \
  --prefetch-mb 512 --stream-threads 6 --threads 12 --stream-trace \
  --no-draft -p "Why is the sky blue?"
```

The first pass uploads the layers that fit in available device memory.
The card keeps independent copies of the final layers and the output
projection. On a split, the CPU runs the first layers, so the file cache
gives those layers priority. The cache budget applies to host pages.
The initial streaming summary counts all nonresident file units, including
those uploaded once. Use `--stream-trace` to see actual reads per forward.
`OXINFER_STREAM_GPU=0` disables device decode plans for streamed models.

On a shared Linux machine with a 16 GB RTX 5080 and 13.5 GiB available,
the automatic split kept 45 of 52 layers on the card. A separate comparison
fixed the split at 38 GPU layers with `OXINFER_GPU_SPLIT=38`, FP32 KV caches
and `OXINFER_CUDA_PREFILL_PLANES=3`. After the first 48 tokens of
`tools/bench/corpus.txt` and each of six teacher-forced steps, all 202,048
logits matched the same split under `--mmap` byte for byte. Peak process
RSS was 6,572 MiB with the 6 GB cache and 14,525 MiB with `--mmap`.
Giving the first layers priority reduced the reader's traffic over those
six steps from 14.30 GB to 0.27 GB.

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

A draft pass runs on the device's decode plans (CUDA and Metal): the block of 16 rows with
its convolutions (`Op::BlockConv` in `gpu_decode.rs`: CUDA's `dblock_conv`, Metal's
`dec_block_conv`, each product and sum rounded as the host's) and its attention over the
context within the window of each row's own position, then the target's head over the slots
the pass drafts, on a plan of its own. The selector stays on the host: every slot's 16
candidates are found at once, and a greedy draft is read over them alone. On CUDA the block's
matmuls run on the prompt plans' GEMMs (`Backend::decode_plan_multi_draft`;
`OXINFER_CUDA_DRAFT_GEMM=0` takes the exact sweeps): they read each weight once for the 16
rows, where a sweep takes 8 a launch, and the draft's rounding changes nothing, since the
target verifies every draft on its exact plans. Before (up to `32f919b3`) the drafter had no
plan: each product went to the device one by one and the rest ran on the host, 33 to 57 ms a
pass on an RTX PRO 6000, about three steps of the target there.

`draft=auto` (or `--draft auto`) takes the drafter of the model's own form: the repository's
`-assistant` for the safetensors releases, the `dflash-*.gguf` beside a GGUF model. It is not
on by default ([below](#the-default)).

### Measured

December 27; 256 tokens of `Write a Python function that checks whether a number is prime,
with unit tests.`, greedy, prompt lookup on (the default), `--prompt-cache none`; paired runs,
interleaved, the median of three (of two where two are given). "Before" is `32f919b3`, "now"
`a1fb3907`. In every run the reply is plain decoding's byte for byte (the text's hash, its
terminal codes left out); the GGUF and INT4 forms give the same reply on CUDA and on Metal.

| machine | form, drafter | plain | drafter before | drafter now | tokens a pass now | drafts accepted |
|---|---|---|---|---|---|---|
| shiro (RTX PRO 6000), CUDA | GGUF `Q4_K`, `dflash-*.gguf` | 91.2 tok/s | 85.1 (84.4, 85.7) | 207.1 | 4.27 to 4.57 | 65 to 67% |
| shiro, CUDA | AtomicChat `:Q4_K_M`, ggml-org's `Q8_0` drafter (`draft=auto`) | 81.9 | 78.0 | 229.5 | 6.10 | 76 to 77% |
| shiro, CUDA | the same, ggml-org's `Q4_0` drafter | 81.9 | | 192.2 | 5.12 to 5.22 | 63 to 68% |
| shiro, CUDA | NVFP4, `-NVFP4-assistant` | 79.3 | 72.4 | 93.1 | 1.86 to 2.25 | 62 to 75% |
| DGX Spark (GB10), CUDA | GGUF `Q4_K` | 16.6 | 21.3 | 45.5 (45.1, 45.8) | 4.74 | 58 to 59% |
| DGX Spark, CUDA | NVFP4 | 14.9 | 17.0 | 30.9 (30.8, 30.9) | 4.41 | 74% |
| Mac Studio (M3 Ultra), Metal | GGUF `Q4_K` | 38.7 | 37.7 | 72.5 | 5.57 | 55% |
| M3 Ultra, Metal | INT4, `-INT4-assistant` | 39.5 | 38.4 | 75.3 | 5.22 to 5.33 | 61 to 62% |
| M3 Ultra, Metal | NVFP4 | 37.3 | 34.8 | 35.4 | 1.12 | 52% |

The Spark's "now" is `85324513` (the policy change after it touches only rounds that lose); on
December 28 there ([The DGX Spark again](#the-dgx-spark-again-december-28)): GGUF 16.8 tok/s
plainly and 45.1 to 45.6 with its drafter, NVFP4 15.6 and 44.5 to 45.3, INT4 15.6 and 39.3 to 39.4.
On the M3 Ultra since ([NVFP4 rows on SIMD-group matrices](#nvfp4-rows-on-simd-group-matrices-december-27-evening),
`e66b7112`): NVFP4 39.1 tok/s plainly and 80.4 with its drafter (5.82 tokens a pass, 59%
accepted), GGUF 74.6, INT4 76.1; since Q4_K's rows went to the SIMD-group matrices too
([December 28](#q4_k-and-the-int4-folder-on-simd-group-matrices-december-28)), GGUF 42.1
plainly and 78.7 to 79.6 with its drafter.
On shiro the drafter is now 2.3 times plain decoding with Meta's pair and 2.8 times with
AtomicChat's file and its `Q8_0` drafter, which had lost 5% to it; on the Spark 2.7 times
(GGUF) and 2.1 times (NVFP4); on the Mac 1.9 times for GGUF and INT4. An earlier run on the
Spark (December 19, `a Python function with tests`, not run again) had the CPU at 9.4 tok/s
plainly and 20.0 to 20.9 with the GGUF's drafter, bf16 on CUDA 5.7 and 14.4 to 15.4, INT4 on
CUDA 15.7 and 25.6 to 26.8; the drafter's CPU path is unchanged since but for the selector.

### Where a round's time goes

A round is a draft pass and a verification pass of the anchor and the drafts kept. Measured
with `OXINFER_SPEC_SWEEP=1 OXINFER_DEBUG_DRAFT=1` (every length in turn, every draft
verified, `--no-lookup`), ms:

| machine, form | draft pass before | draft pass now | a step (1 row) | 2 rows | 4 rows | 8 rows | 9 rows | 15 rows |
|---|---|---|---|---|---|---|---|---|
| shiro, GGUF `Q4_K` | 33.1 to 65.2 | 6.0 to 8.1 (GEMMs); 7.5 to 9.9 (sweeps) | 12.4 to 15.8 | 12.7 to 18.1 | 14.0 to 18.0 | 18.0 to 23.2 | 24.9 to 30.2 | 33.5 to 40.7 |
| shiro, NVFP4 | | 7.4 to 9.6 | 12.9 | 17.9 to 20.4 | 27.0 to 28.5 | 44.8 to 46.9 | 58.6 | 84.5 to 88.4 |
| shiro, NVFP4, exact MLP inputs (below) | | | 11.9 to 14.3 | 13.5 to 16.3 | 15.6 to 18.3 | 20.3 to 22.0 | 29.2 to 31.3 | 36.7 to 40.8 |
| DGX Spark, GGUF `Q4_K` | | 26.5 to 29.1 (sweeps) -> 16.3 to 17.9 | 68.9 to 70.0 | 73.9 to 75.8 | 74.0 to 75.8 | 79.5 to 80.1 | 136.9 to 142.0 | 159.9 to 163.2 |
| M3 Ultra, GGUF `Q4_K` | | 14.5 to 16.0 | 26.1 | 42.5 to 49.5 | 54.0 to 54.1 | 55.7 to 55.8 | 76.7 to 86.4 | 81.5 to 84.8 |
| M3 Ultra, NVFP4 | | 43.1 to 45.9 (head on 16 rows) -> 31.8 to 35.3 | 26.6 | 45.0 to 52.3 | 81.2 to 81.9 | 128.9 to 129.1 | 182.9 to 192.5 | 276.7 to 280.9 |

On CUDA and on the Spark a pass of up to 8 rows costs little more than a step (8 rows: 1.5
times on shiro, 1.15 on the Spark), and a ninth row a second sweep of the weights (the exact
multi-token matvecs take 8 tokens a launch). On shiro, per op (`OXINFER_CUDA_DECODE_TRACE=3`),
a step of 1 / 2 / 4 / 8 / 9 / 15 rows spends 6.1 / 5.0 / 5.9 / 6.9 / 11.8 / 15.3 ms in the
gate / up pairs (52 of 19968 x 6656 `Q4_K`), 2.9 / 2.8 / 2.9 / 4.3 / 5.3 / 6.7 in the down
projections, 0.75 / 0.84 / 0.96 / 1.39 / 1.72 / 2.46 in q / k / v and 0.47 / 0.47 / 0.48 /
0.66 / 1.12 / 1.28 in the head; the rest (attention 0.5 to 1.4, norms, the logits' copy) is
nearly flat. The policy verifies 6 drafts in most rounds there.

NVFP4 was another matter on both devices: its matvecs over several rows cost nearly a row
each, on CUDA 4.5 ms a row for 12.9 a step (the matvecs over its quantized MLP inputs, in
three int8 planes: the down projection at 4 rows 8.4 to 8.7 ms for 2.8 at one), on Metal 15
to 18 ms a row for 26.6. On CUDA those matvecs now read the quantizer's values as exact
integers ([A discrete card](#nvfp4s-rows-the-int4-folders-steps-the-norms-december-27-later)):
1.2 ms a row past the first, 8 rows for 1.7 steps, and the drafter gains 2.2 times on shiro
(it gained 17% then, at 1.9 to 2.3 tokens a pass). On Metal NVFP4's rows went to the SIMD-group
matrices, exactly: 8 rows now 52 ms, 15 rows 79, the draft pass 13.6, and the drafter 2.06 times
plain decoding there ([On a Mac](#nvfp4-rows-on-simd-group-matrices-december-27-evening));
before, no round could win, the policy declined to draft after its first probes and the reply
lost 5 to 7% to plain decoding. The Metal GGUF and INT4 forms verify
3 to 8 rows in about 2.1 steps on the fast kernels, which the drafter's blocks pay for.

### The policy

The cost-aware policy (`dspark::Adaptive`) measures the draft pass and the verification of
each length, and cuts each block at the length with the most expected tokens a second (each
draft's chance from its probability under the drafter, calibrated online). Two changes:

- **A probe takes a longer block where its verification costs no more** than 5% beyond
  3 drafts' (the measured costs, else the backend's prior): on Metal's fast kernels 7 drafts,
  on CUDA still 3. A probe of 3 there gave at most 4 tokens for the time of 8, and the policy
  decoded most of a reply plainly (M3 Ultra, GGUF: 45.1 / 53.0 / 59.4 tok/s before, 73.1 /
  59.5 / 72.4 after, plain 39.1 to 39.2).
- **No probes where no round could win**: when no length beats plain steps by the policy's
  margin with each draft accepted at 90%, at the measured costs, a probe only loses (M3 Ultra,
  NVFP4: 34.5 to 35.5 tok/s before, 35.4 to 35.5 after, plain 37.3 to 37.4).

### The default

`draft=auto` stays off by default: it downloads a drafter of 1.5 to 3 GB beside the model (the
`-assistant` folder, or a `dflash-*.gguf` the GGUF's repository holds), which is the user's
choice to make. What the measurements say about making it the default:

**One request at a time**, the drafter wins on every run [above](#measured): 2.3 to 2.8 times
plain decoding for the GGUF forms on an RTX PRO 6000, 1.17 times for NVFP4 there, 2.7 (GGUF) and
2.1 (NVFP4) times on a DGX Spark, 1.8 to 1.9 times for the GGUF and INT4 forms on an M3 Ultra,
and 2.06 times for NVFP4 there since its rows run on the SIMD-group matrices (December 27's
evening; 5% under plain decoding before).

**Several requests at once.** Replies of requests that decode together are batched plain steps
(a reply hands over to them once another request is in the model's group), so the drafter cannot
help there; it cost 2 to 7% of the server's throughput on the Spark, most of it in the prompts:
a prompt read while others decoded still computed the target's features for the drafter and
filled its context, which that request then never used. Two paths read a prompt: its parts
between the engine's cuts (`Lm::prefill_only`: the head the conversations share, the prompt but
its last token) and its last token (with the reply). A prompt that comes while the model's group
has other requests now reads both on the target alone (`DsparkDecoder::prefill_plain`: the same
passes with no layer captured and no context pass of the drafter; its last token a row of the
others' next step, as plain decoding's), and its tokens wait, with the passes they were read in,
for the next prompt of the session that drafts, which runs them again for the features
(`drafting()` is false until then). The shared head keeps its features whoever reads it: the
session's next requests find it, and running it again later costs a pass of the target where
computing its features at the first read costs only their capture (Muse Glimmer's template head
is 149 of this prompt's 198 tokens; without that, one request after eight had its first token at
0.17 s for 0.10). `OXINFER_DRAFT_PLAIN_PROMPTS=0` computes the features as before. Qwen's DSpark
drafts and MTP head and Inkling-2's drafter do the same since December 28, measured on an RTX
5080 ([speculative decoding](speculative-decoding.md#drafts-beside-other-requests)).

The server on shiro's RTX PRO 6000 (December 27; Meta's `:Q4_K` GGUF and its `dflash` drafter,
`draft=auto` or `none`, `parallel=8`, `--prompt-cache none`, prompt lookup on;
`tools/bench/serve_conc.py --n 1,2,4,8 --max-tokens 128 --reps 2`, 8 different prompts of 198
tokens, streamed, started together; three rounds of the three servers in turn, tok/s over all the
requests, the median of six and their range; the card shared with the machine's live server,
idle while these ran). Every reply is the same text in all three:

| requests at once | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| plain | 99.8 (99.1 to 101.6) | 158.8 (158.3 to 159.5) | 272.5 (268.7 to 273.0) | 406.3 (405.3 to 408.5) |
| the drafter, features for every prompt (`OXINFER_DRAFT_PLAIN_PROMPTS=0`) | 153.6 (135.8 to 167.9) | 155.2 (154.3 to 156.0) | 262.1 (260.0 to 264.0) | 383.4 (380.3 to 384.4) |
| the drafter now | 155.9 (137.9 to 169.4) | 156.2 (153.6 to 158.0) | 268.6 (264.2 to 271.7) | 403.1 (401.1 to 405.2) |
| first token at (median): plain / before / now | 0.074 / 0.098 / 0.100 s | 0.102 / 0.125 / 0.117 s | 0.162 / 0.229 / 0.188 s | 0.296 / 0.395 / 0.319 s |

So the drafter's cost under load went from 2.3 / 3.8 / 5.6% of plain decoding's throughput at
2 / 4 / 8 requests to 1.6 / 1.4 / 0.8%, and one request alone keeps its 1.56 times plain
decoding's throughput (176 tok/s a stream after its first token, for 105). (At 2 requests the first one still drafts until the second is in
the group, then hands over.) On the DGX Spark again (December 28, [Speed](#the-dgx-spark-again-december-28)),
the drafter's cost under load is now 0 to 2% for the three forms (2 to 7% for the GGUF before),
one request alone streaming at 2.3 to 2.5 times plain decoding's rate.

**Where it could be the default**, then: Muse Glimmer's GGUF, INT4 and bf16 forms on every
device (CUDA cards, the Spark's GB10, Metal), and NVFP4 on CUDA (discrete and the GB10) and on
the M3 Ultra (the only Mac whose device check takes the new NVFP4 row kernels). What it costs is the drafter's download and memory (1.5 to 3
GB) and, under load, about 1% of the throughput.

**`Backend::prefers_plain_decode`**, which on a discrete CUDA card declines every speculative
default unasked (MTP heads, DSpark drafters) for every model, does not hold for Muse Glimmer: its
premise is drafts that run on the host (Qwen3.5-9B's MTP drafted on the CPU, 32 tok/s for 111
plainly on an RTX 5080; Qwen3-4B's DSpark draft, 140 for 173), and Glimmer's DFlash-2 block runs
on the device's plans, 2.3 to 2.8 times plain decoding on shiro for the GGUF forms and 1.17 times
for NVFP4. Asked for (`draft=auto`) it is used, so the rule only decides the default; it would
have to become a per-drafter rule (a drafter whose passes run on the device's plans is not
declined) before `draft=auto` could be Glimmer's default on a discrete card. It is left as it is
here.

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

A DGX Spark (GB10, 20 cores, unified memory), December 19, greedy decoding, tok/s (the CUDA rows
measured again on December 28, [below](#the-dgx-spark-again-december-28)):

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

With the drafter, December 27 (`85324513`; the Spark at 192.168.0.50): the server with
`parallel=8` and `--prompt-cache none`, `tools/bench/serve_conc.py --n 1,2,4,8 --max-tokens
128 --reps 2` (8 different prompts of about 200 tokens, streamed, started together), tok/s
over all the requests from their sending (the first prompts' time included) and each stream's
rate after its first token, the two repetitions; every reply is the same text with the
drafter and without:

| GGUF `Q4_K`, CUDA | 1 | 2 | 4 | 8 at once |
|---|---|---|---|---|
| plain, all requests | 12.2, 17.3 | 26.3, 26.4 | 49.6, 51.5 | 91.7, 92.2 |
| plain, a stream | 18.1, 18.6 | 14.2 to 14.3 | 13.8 to 13.9 | 13.0 |
| plain, first token at (median) | 3.47, 0.58 s | 0.78, 0.71 s | 0.92, 0.69 s | 1.19, 1.15 s |
| the drafter, all requests | 18.0, 34.3 | 25.8, 25.9 | 47.6, 50.1 | 84.8, 86.3 |
| the drafter, a stream | 39.5, 41.5 | 14.3 | 13.7 to 14.0 | 12.4 to 12.7 |
| the drafter, first token at (median) | 3.91, 0.68 s | 0.97, 0.93 s | 1.30, 1.01 s | 1.70, 1.69 s |

One request alone streams at 2.2 times plain decoding's rate. Several at once decode
plainly, their rows batched (a reply hands over to plain steps once another request
decodes), so the drafter cannot help there; it costs 2 to 7% of the throughput, most of it in
the prompts' passes, which still read the target's features for the drafter and fill its
context (the first token comes 0.5 s later at 8 at once).

A prompt of 8992 tokens with a fact in its middle is answered correctly in 12.4 s (GGUF) and
34.6 s (NVFP4, on the precise prompt plan at the time); asked again it gives the same token
ids from the cache in 3.1 s and 3.6 s.

### NVFP4 on an x86-64 CPU (December 30)

The loader now repacks the E2M1 codes two at a time and shares each large
matrix across the CPU pool. On CPUs with AVX-512 BW and VNNI, the decoder
unpacks four NVFP4 blocks at once. It adds 32 to each weight for the
unsigned dot products and subtracts 32 times each group's activation sum
before converting to float. Each block's four products still add in order.
The prompt GEMM uses the same unpacker, with no bias. AVX2 alone also has
a specialized unpacker and dequantizer.

`meta-models/Muse-Glimmer-1.5-30B-NVFP4`, Threadripper 9970X, eight
physical cores on one CCD, `ci` profile without default features.
`parity_bench MODEL device=cpu threads=8 pp=2,16,64 tg=16 reps=3 lookup=0
draft=none mmap=1`, two rounds in opposite build order. Each throughput
number is the median of three warm passes in tokens/s. Load time runs
from process start through `Engine::load`. The machine was busy (load
averages 47–70) and the file cache varied between runs.

| Measurement | Before (`cbcd9139`) | With both changes |
|---|---:|---:|
| Load, seconds | 20.90 / 23.55 | 17.16 / 17.90 |
| Prompt, 2 tokens | 2.4 / 2.4 | 2.1 / 3.1 |
| Prompt, 16 tokens | 6.6 / 6.6 | 7.5 / 7.1 |
| Prompt, 64 tokens | 14.0 / 14.3 | 15.9 / 14.6 |
| Decode, 16 tokens | 0.8 / 1.0 | 1.4 / 1.6 |

The two-token result moved in both directions. On the same weights,
`glimmer_check --logits` compared 24 single-token steps and two passes
of 32 tokens, saving every eighth position. All 2,222,528 logits matched
the previous build bit for bit.

### The DGX Spark again (December 28)

`12ab1a2a`, the Spark at 192.168.0.51, one process at a time, with everything since the tables
above: the GQA attention, NVFP4's MLP inputs as exact integers and its attention's
projections on the tensor cores, the INT4 folder's int8 steps, q / k / v launch and fused norms,
the drafter's device plans, a prompt's features skipped under load, and one row a warp in the
int8 sweeps on this device (two, tuned on an RTX PRO 6000, cost the GGUF's batched steps 13% here:
the server at 8 requests 85.2 tok/s, 98.5 with one). Decoding 256 tokens of the Python function of
[Speculative decoding](#speculative-decoding), prompt lookup on, `--prompt-cache none`, three runs
each in turn, tok/s; every drafted reply is plain decoding's byte for byte, and the INT4 folder's
is the GGUF's:

| form, drafter | plain | the drafter | before: plain / the drafter |
|---|---|---|---|
| GGUF `Q4_K`, `dflash-*.gguf` | 16.8 / 16.8 / 16.8 | 45.6 / 45.2 / 45.1 | 16.6 / 45.5 (December 27) |
| NVFP4, `-NVFP4-assistant` | 15.7 / 15.6 / 15.6 | 44.5 / 45.3 / 44.5 | 14.9 / 30.9 (December 27) |
| INT4, `-INT4-assistant` | 15.6 / 15.6 / 15.6 | 39.4 / 39.4 / 39.3 | 15.7 / 25.6 to 26.8 (December 19) |

The drafter is 2.7 times plain decoding for the GGUF, 2.9 for NVFP4 (2.1 before: its verification
passes of up to 16 rows are now cheap, [A discrete card](#nvfp4s-rows-the-int4-folders-steps-the-norms-december-27-later))
and 2.5 for the INT4 folder. The server with `parallel=8` and `--prompt-cache none`,
`tools/bench/serve_conc.py --n 1,2,4,8 --max-tokens 128 --reps 2 --same-tag` (8 different prompts
of about 200 tokens, streamed, started together), tok/s over all the requests from their sending,
the second repetition (the first in parentheses), and a stream's rate after its first token at 8;
every reply is the same text with the drafter and without:

| form | 1 | 2 | 4 | 8 at once | a stream at 8 |
|---|---|---|---|---|---|
| GGUF `Q4_K` | 18.3 (16.7) | 28.0 (27.0) | 53.3 (51.2) | 98.5 (91.3) | 13.3 |
| GGUF, the drafter | 44.6 (37.2) | 27.9 (26.6) | 53.8 (51.1) | 96.5 (90.0) | 13.3 |
| NVFP4 | 16.8 (15.2) | 27.0 (25.6) | 50.2 (47.5) | 90.0 (82.5) | 12.4 |
| NVFP4, the drafter | 37.6 (30.7) | 26.2 (25.3) | 50.6 (45.8) | 90.6 (79.8) | 12.3 |
| INT4 | 16.8 (15.1) | 26.3 (24.9) | 50.5 (46.2) | 88.2 (80.7) | 11.9 |
| INT4, the drafter | 38.5 (30.7) | 26.4 (24.7) | 50.1 (45.9) | 86.8 (78.1) | 11.9 |

Against the tables above: at 8 requests the GGUF 91.2 -> 98.5, NVFP4 50.1 -> 90.0 (85.6 with its
attention's dp4a sweeps, `OXINFER_CUDA_PLANES_MMA=0`; a stream 11.5 -> 12.4), INT4 58.6 -> 88.2;
with the drafter the GGUF's cost under load went from 2 to 7% (84.8, 86.3 at 8) to 0 to 2%, and one
request alone streams at 2.5 (GGUF, 46.9 tok/s) and 2.3 (NVFP4, INT4) times plain decoding's rate
after its first token. (The NVFP4 runs had the sweeps' rows of the tree before `12ab1a2a`, which NVFP4 does not take;
before the INT4 runs the GPU showed 96% use at 17 W from a process not of these runs, and 0%
between them.) NVFP4's MLP sweeps at one
row a warp (`OXINFER_CUDA_F4_ROWS=1,1`) were level (90.0 at 8).

### A discrete card (CUDA, RTX PRO 6000)

shiro's RTX PRO 6000 Blackwell (96 GB, about 1.8 TB/s, 188 SMs), December 27. The card was
shared: the machine's live server held it throughout (idle while these ran: every run waited
for the card to show under 15% use and 40 GB free first). Greedy decoding, prompt lookup off,
`--prompt-cache none`; "before" is the build at `32f919b3`, "after" the commits of this
section. Decoding, 256 tokens of a story, the median of three runs taken in turn:

| form | before | after | GB read a token | after, share of 1.8 TB/s |
|---|---|---|---|---|
| Uncensored `:Q4_K_M` | 75.9 | 81.3 | 16.2 | 73% |
| Uncensored `:Q8_0` | 42.9 | 47.5 | 28.2 | 74% |
| Uncensored `:AD-IQ2_V2` | 115.2 | 132.7 | 6.9 | 51% |
| Meta's `:Q4_K` | 81.0 | 86.2 | 14.9 | 71% |
| NVFP4 | 79.5 | 82.2 | 14.9 | 68% |
| INT4 (the folder) | 55.1 | 56.7 | 15.1 | 48% |

(GB read a token: every tensor but the token embedding, of which a step reads a row.)

**Where a step's time went** (`:Q4_K_M`, `nsys` with every graph node traced and
`OXINFER_CUDA_PDL=0` so that a kernel's span is its own; `ncu` needs a counter permission
this machine does not give, `RmProfilingAdminOnly`, so no counters were read): 13.7 ms a step
before, of which the matvecs 11.6 ms at 1.31 to 1.63 TB/s (the head's 1.1 GB at 1.63, the
gate / up pairs' 150 MB at 1.31), the attention 0.80 ms (15.4 us a layer at 250 positions),
the two norms of each residual step 0.80 ms (single-block kernels of 3 to 5 us), the rotary
step 0.11 ms, launch gaps 0.17 ms. The logit scale and soft cap take 4 us, and the logits
come down to the host, which samples, in 20 us. The changes:

- **The gate / up pairs** above Llama-3.2-1B's 8192 x 2048 take `mvqp_K` (a row a warp) and
  a `dq8_x` launch instead of `mvqpq_K` (four rows a warp, its output rounded in the same
  launch): `cuda::tests::glimmer_mv_bench`, 19968 x 6656, 114.1 -> 95.8 us (Q4_K), 155.1 ->
  143.7 (Q6_K), 229.1 -> 178.4 (Q8_0), the same bits.
- **The attention** of a GQA group of 16 heads of 128 on half rows (Muse Glimmer's 32 heads
  on 2) is `dattng_4`: one block per key / value head and chunk of keys, the chunk's rows
  copied into shared memory a tile of 32 keys at a time and read once for the 16 heads.
  `cuda::tests::dattn_bench`, us a layer (with the combine), `dattnh_4_4` -> `dattng_4`:

  | keys | 256 | 2048 | 8192 | 32768 | 131072 |
  |---|---|---|---|---|---|
  | before | 10.2 | 11.7 | 25.1 | 78.6 | 290.9 |
  | after | 8.1 | 11.7 | 19.0 | 38.6 | 119.6 |

  Its scores are the old kernel's short path's products and sums; a step's tokens and the
  rows of several requests give a one-token step's bits (`decode_attention_long_matches_reference`,
  4 to 70,001 keys, the 2048-key window on its ring, within 2e-5 of an f64 reference).
  `OXINFER_CUDA_ATTN_GQA=0` keeps the old kernel, and with it the reply of 400 tokens is the
  old build's byte for byte (so the other changes keep their bits, as said). With the new
  kernel the reply parts from the old one at its 30th token (" in all that time" / " in that
  time", a near tie), and `oxinfer doctor` finds the device within rounding of the CPU on
  every pass, at most 0.00050 nats (0.00046 with the old kernel).
- **The combine** of the attention's chunks loads each chunk's maximum, sum and factor once,
  the add-norm and the norms load a thread's values at once (the same bits): 0.3% more.

The same again on the tree with the drafter's device plans (`3a6ee960`) under these commits,
three runs each in turn, the build at `32f919b3` / this one: `:Q4_K_M` 76.0 / 81.6 tok/s,
`:Q8_0` 42.9 / 47.3, `:AD-IQ2_V2` 116.1 / 133.6; the server at 1 and 8 requests, with
`OXINFER_CUDA_ATTN_GQA=0 OXINFER_CUDA_MVQT_ROWS=1` / without: `:Q4_K_M` 78.5 / 81.3 and
360.4 / 388.8, NVFP4 79.8 / 82.3 and 172.9 / 229.9. Meta's `:Q4_K` with its `dflash` drafter
(the Python function, 256 tokens, three runs): with the new attention the reply is another
one (plain decoding's, as with the old kernel its own), which the drafter guessed less well
(4.9 to 5.5 tokens a pass for 5.6 to 5.8), so 216.0 to 236.0 tok/s for 233.9 to 248.2; a
pass took 23.0 against 24.1 ms. `tests/gpu_glimmer_dflash2.rs` passes.

On an RTX 5080 (16 GB, 960 GB/s; mizuki, December 27), `:AD-IQ2_V2`, the same build with
its switches off (`OXINFER_CUDA_ATTN_GQA=0 OXINFER_CUDA_EPI_Q8=pair OXINFER_CUDA_MVQT_ROWS=1`)
and on, three runs each in turn: 79.0 -> 89.7 tok/s (64% of the card's bandwidth). The
kernel tests above pass there too.

**At long context** (the same file, a prompt of the repository's documentation, then 64
tokens): the 13 global layers read every position, the 39 others the last 2048.

| positions | before | after |
|---|---|---|
| 8,698 | 75.1 | 79.2 |
| 34,899 | 72.4 | 77.9 |
| 133,093 | 58.8 | 71.9 |

The prompts read at 4,090, 3,980 and 3,300 tok/s, before and after alike.

**The server** with `parallel=8` (`lookup=off`, `--prompt-cache none`), 8 different requests
of 256 tokens at once, tok/s over all of them; in every run the first request's reply is
the one it gets alone:

| form | 1 | 2 | 4 | 8 at once | 8 at once before |
|---|---|---|---|---|---|
| Uncensored `:Q4_K_M` | 81.2 | 146.8 | 262.0 | 398.7 | 352.9 |
| Uncensored `:Q8_0` | 47.3 | 96.5 | 183.4 | 313.8 | 301.3 |
| Uncensored `:AD-IQ2_V2` | 132.2 | 227.7 | 355.1 | 487.2 | 414.1 |
| Meta's `:Q4_K` | 85.6 | 158.3 | 279.9 | 430.6 | 391.4 |
| NVFP4 | 81.9 | 129.0 | 192.6 | 234.4 | 172.4 |
| INT4 (the folder) | 56.4 | 96.4 | 137.2 | 196.9 | 165.4 |

Most of the rows' gain is the int8 sweeps over a step's tokens taking two rows a warp (four
for NVFP4): at 8 tokens each warp read every token's row of x for one weight row, 160 KB over
the 19968-wide down projection (480 KB in NVFP4's three planes), more than the row's own
weights; the server at 8 requests, 1 / 2 / 4 rows a warp: `:Q4_K_M` 366.0 / 393.1 / 358.5,
`:Q8_0` 307.8 / 311.7 / 302.1, `:AD-IQ2_V2` 444.7 / 470.0 / 423.5, NVFP4 174.6 / 220.4 /
227.9 (the same replies; `OXINFER_CUDA_MVQT_ROWS` sets it).

**The INT4 folder's prompt** now runs on the device's prefill plan: its affine blocks are
plain Q4's codes and scales for the GEMM, `(q - 8) d`, and the offsets' part is added after
it, the offsets times the sums of the step's rows over each group (`dq4a_sums`, `dq4a_fix`).
A prompt of 9,613 tokens: 223.9 -> 3,330.7 tok/s (42.9 s -> 2.9 s), the same 48-token reply;
1,128 tokens: 197.9 -> 2,556.2. `oxinfer doctor` finds every pass within rounding (0.00000
nats, the 611-token prompt's largest logit difference 0.358 of a spread of 1.92), and
`tests/cuda_glimmer_int4.rs` holds the tiny INT4 layout's prompt on the plan to the CPU.
`OXINFER_CUDA_Q4A_GEMM=0` declines such plans, as before.

#### NVFP4's rows, the INT4 folder's steps, the norms (December 27, later)

The same card, shared as above (every run waited for it to show under 15% use and 50 GB
used); "before" is `7531eee6`'s arithmetic, taken in the final tree with its switches off
(`OXINFER_CUDA_F4=0 OXINFER_CUDA_Q4A_I8=0`, which give that build's kernels), "after" the
final tree.

**NVFP4's MLP inputs as exact integers.** What the MLPs' quantizer (`Ew::Nvfp4Act`) writes is,
in each 16 values, bf16 numbers `q B` for E2M1 codes `q` of 0.5 to 6: at most 4 binary orders
apart, 8 significant bits each. With `e` the largest exponent of the 16 and `u = 2^(e - 11)`,
every value is `n u` for an integer `|n| < 4096`, exactly; `df4_x` writes a row as int16 `n`
and `u` per 16, and the NVFP4 matvecs over such rows (`mvf4_40`, `mvf4p_40` a grid row per
token, `mvf4t_40`, `mvf4pt_40` sweeps of 8 tokens with the rows of x through shared memory)
dot them with `dp2a`: a 16's product with the weights, `sum(c n) d u` (`c` twice an E2M1 code,
`d` half the 16's E4M3 scale), is an integer below 2^20 times 4 bits times a power of two, so
exact, and a block's two 16s are added with one rounding. Before, these matvecs took the
three int8 planes per 32 that every input of the NVFP4 plans takes (`dq8_p`, 21 bits of a
float): 120 bytes of a token's row a block and 24 `dp4a` for 72 bytes and 16 `dp2a`. Each
row's sums are the same operations in all four kernels: `cuda::tests::nvfp4_f4_rows_match_definition`
(the sweeps against the grid rows, the integers against the quantizer's values, every
product within a block's rounding of f64) and `tests/cuda_glimmer_rows.rs` (verification
passes of 2 to 16 tokens and batched rows of the tiny NVFP4 checkpoint against its one-token
steps, bit for bit). `OXINFER_CUDA_F4=0` keeps the planes; `OXINFER_CUDA_F4_ROWS=S,P` the
sweeps' rows a warp (single matvecs, pairs; 3 and 2).

`cuda::tests::nvfp4_f4_bench` on the RTX 5080 (us a launch with its rounding, planes -> exact
integers, at 1 / 2 / 4 / 8 tokens): the 19968 x 6656 gate / up pair 169 / 210 / 303 / 503 ->
168 / 175 / 179 / 215, the 6656 x 19968 down projection 93 / 99 / 133 / 220 -> 87 / 99 / 106 /
130. On shiro, the server at 4 and 8 requests by rows a warp (single, pair), tok/s at 8: 3,2
347.2 / 344.4, 3,3 344.2 / 346.1, 4,2 337.0 / 332.5, 2,2 336.7 / 336.3, 4,4 326.3 / 324.9,
3,1 311.2 / 311.7. Staging the three planes of the other NVFP4 sweeps (the attention's
projections, whose inputs have no quantizer) through shared memory the same way was slower
at every count on the RTX 5080 (8 tokens over 4096 x 6656: 75 -> 76 us, the pair 503 -> 521),
and was left out.

A verification pass on shiro (`OXINFER_SPEC_SWEEP=1 OXINFER_DEBUG_DRAFT=1`, `--no-lookup`,
16-token blocks, ms, the range of 5 to 7 rounds):

| rows | 1 | 2 | 4 | 8 | 9 | 15 |
|---|---|---|---|---|---|---|
| planes | 12.1 to 14.2 | 14.8 to 17.2 | 19.8 to 22.6 | 31.3 to 34.7 | 41.6 to 44.1 | 61.8 to 65.0 |
| exact integers | 11.9 to 14.3 | 13.5 to 16.3 | 15.6 to 18.3 | 20.3 to 22.0 | 29.2 to 31.3 | 36.7 to 40.8 |

A row past the first costs 1.2 ms where it cost 2.8 (4.5 before the sweeps took several rows
a warp); 8 rows cost 1.7 steps. `OXINFER_CUDA_DECODE_TRACE=3` at 8 rows: the gate / up pairs
6.5 ms and the down projections 3.8 (52 of each; 10.3 of a pass's 20, at 63% of the card's
bandwidth for their 11.7 GB), the attention's projections in their planes 7.1 (q / k / v
3.0, the attention gate 2.4, the output 1.7; 2.4 at one row). The replies change: the
story's parts from the planes' within its first ten tokens (" at Gull Rock" / " on Gull
Rock"), and
`oxinfer doctor` finds every pass within rounding, as near the CPU as the planes were: the
steps 0.00029 / 0.02247 / 0.00007 / 0.00013 / 0.00001 / 0.00004 nats from it (the planes
0.00051 / 0.03391 / 0.00005 / 0.00012 / 0.00000 / 0.00008).

**The INT4 folder's steps on int8 rows of x** (`COp::Mq4a`): the affine blocks as the CPU's
decode kernels take them, the `(q - 8) d` part over x rounded to int8 per block of 32 in the
CPU's planes (two for this dense model, `dq8a_x`), the offsets' part over x's own block sums,
a block's value `sum_p d xd_p (sum (q - 8) xq_p) + m (sum x)`; `dmvq_q4a` / `dmvqp_q4a` a grid
row per token, `dmvqt_q4a` / `dmvqpt_q4a` sweeps of 8 with x through shared memory, each
row's sums the same in all (`cuda::tests::q4a_int8_matvecs_match_definition`, the INT4 layout
of `tests/cuda_glimmer_rows.rs`). 56.7 -> 79.3 tok/s, the f32 kernel's reply byte for byte
(one plane: 80.3, another reply); 67% of the card's bandwidth for 48. `oxinfer doctor`: every
pass within rounding, at most 0.00000 nats, as before. The tiny INT4 model's steps are the
CPU's within 1.9e-3 of 3.7 (`tests/cuda_glimmer_int4.rs`; 1.5e-3 on the f32 kernel, 0.44
with one plane). `OXINFER_CUDA_Q4A_I8=0` keeps the f32 kernel, `OXINFER_CUDA_Q4A_PLANES` the
planes.

**The residual steps' two norms in one launch**, without a grid-wide barrier, was built and
measured and is not kept: `dadd_norm2` on 7 blocks of 1024 threads, each computing the whole
residual step and both sums from y and the old x (so each norm's bits, its threads, values
and order of sums), writing its own 1024 values of the output (and their int8 rounding), the
new x written by the last block to finish reading the old one (an atomic counter, put back to
zero by that block). Every value, the rounding included, was the two kernels' bit for bit (7
blocks, 1 and 5 tokens) and the replies the same, but `:Q4_K_M` decoded at 81.1 / 81.2 tok/s
for 81.5 / 81.9 with the two launches: each block's two block-wide sums over 6656 values take
as long as the two kernels.

**The final tree**, decoding 256 tokens of the story, three runs each in turn, tok/s:

| form | before | after | share of 1.8 TB/s after |
|---|---|---|---|
| Uncensored `:Q4_K_M` | 81.6 / 81.6 / 81.6 | 81.7 / 81.6 / 81.6 | 73% |
| Uncensored `:Q8_0` | 47.2 / 47.2 / 47.2 | 47.3 / 47.2 / 47.2 | 74% |
| Meta's `:Q4_K` | 88.7 / 88.8 / 88.7 | 88.7 / 88.8 / 88.7 | 73% |
| NVFP4 | 82.7 / 82.8 / 82.8 | 83.8 / 83.9 / 83.9 | 69% |
| INT4 (the folder) | 56.7 / 56.7 / 56.9 | 79.2 / 79.3 / 79.3 | 67% |

(The GGUF forms' kernels are unchanged: the same replies; Meta's `:Q4_K` ran at 86.2 in the
first table of this section.) The server with `parallel=8`, `lookup=off`, `--prompt-cache
none`, 8 different requests of 256 tokens at once, the same prompts at every count
(`serve_conc.py --same-tag`: request 0's reply is the one it gets alone in every run, and so
is each reply at 2, 4 and 8), tok/s over all of them, the two repetitions:

| form | 1 | 2 | 4 | 8 at once |
|---|---|---|---|---|
| Uncensored `:Q4_K_M` | 80.6, 81.4 | 150.9, 151.9 | 265.6, 268.2 | 404.1, 413.2 |
| Uncensored `:Q8_0` | 46.7, 47.0 | 98.4, 98.5 | 185.3, 187.8 | 325.5, 332.9 |
| NVFP4 before | 81.2, 82.6 | 132.4, 133.7 | 196.7, 200.4 | 237.4, 242.4 |
| NVFP4 after | 82.2, 83.7 | 142.3, 143.4 | 243.6, 248.8 | 352.7, 361.1 |
| INT4 before | 55.8, 56.5 | 97.7, 99.3 | 138.8, 140.2 | 196.1, 201.2 |
| INT4 after | 77.6, 79.0 | 113.0, 114.5 | 194.9, 199.2 | 289.8, 298.6 |

(`:Q4_K_M` and `:Q8_0` before: 80.4, 81.3 / 151.6, 153.8 / 261.3, 265.5 / 401.2, 408.2 and
46.7, 47.1 / 98.2, 99.0 / 186.6, 186.5 / 323.5, 331.9.) With the drafter, the Python function
of [Speculative decoding](#speculative-decoding), prompt lookup on, three runs each in turn,
tok/s; in every run the drafter's reply is plain decoding's byte for byte:

| form, drafter | plain | the drafter |
|---|---|---|
| Uncensored `:Q4_K_M`, AtomicChat's `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` | 89.9 / 89.7 / 90.2 | 216.8 / 205.1 / 219.5 |
| Uncensored `:Q8_0`, the same | 52.4 / 52.8 / 52.9 | 177.2 / 182.1 / 182.1 |
| NVFP4, `-NVFP4-assistant`, before | 83.7 / 83.8 / 84.6 | 132.7 / 127.6 / 133.5 |
| NVFP4, `-NVFP4-assistant`, after | 88.2 / 88.2 / 88.3 | 192.3 / 192.7 / 186.9 |

NVFP4's drafter now gains 2.2 times (1.6 before; 1.17 at `a1fb3907`), the GGUF's 2.4
(`:Q4_K_M`) and 3.4 (`:Q8_0`, whose steps cost the most).

#### The attention's projections on the tensor cores, the INT4 folder's launches (December 28)

The same card, shared as above (every run waited for it to show under 15% use); "before" is
`86e2cc22`'s tree built apart, "after" the commits of this section; greedy, `--prompt-cache none`.

**What the NVFP4 attention projections cost at several rows.** Their inputs have no quantizer,
so they take the CPU's three int8 planes (`dq8_p`) and the dp4a sweeps (`mvqst_40`,
`mvq3st_40`: 24 `dp4a` a block of 32 and a token, every warp reading every token's three planes,
200 KB at 8 tokens over a 6656-wide input). `cuda::tests::nvfp4_f4_bench` on the RTX 5080 (us a
launch, the rounding's launch of 5 us included) found the planes' reads half the time: with
every token's planes made to fit L1 (an experiment, other values) a sweep of 8 tokens over 4096
x 6656 took 48 us for 79. What did not help: the planes through shared memory with the same
dp4a sums (82 us, as on December 27); the block's warps kept on the same 32 blocks by a barrier,
so that the planes stay in L1 (52 us over 4096 x 6656 but 57 for 52 over 6656 x 4096, and 362.8
for 365.7 tok/s on shiro's server at 8 requests); planes with scales a power of two apart (they
round otherwise than the CPU's planes; not tried).

**On the tensor cores, exactly** (`mvqsm_40`, `mvq3sm_40`, from 6 tokens): a block of 256
threads and 32 rows brings the tokens' planes and its rows' bytes into shared memory by cp.async,
32 blocks at a time, and takes the integer sums of each 16 from `mma` (m16n8k16, s8: planes 0
and 1 of 8 tokens as the 16 rows of A, plane 2 in a second product, 8 rows of the weights as
B, the fragments of A by ldmatrix). Integer sums do not depend on what adds them; each block's
value is then made with the one-row kernel's float operations (the E4M3 scales through a half's
places, over 128, x's scales times 128: the same values, each product and sum rounded where the
one-row kernel rounds it), and each row keeps that kernel's order of sums (its lane l sums the
blocks l, l + 32, ...: a thread keeps 16 such lanes' sums of its rows apart, and the 32 are
added at the end as `warp_sum`'s butterfly adds them). Every row and token has a grid row per
token's bits (`cuda::tests::nvfp4_plane_sweeps_match_rows`: 1 to 3 planes, storing and adding, a
factor, partial warps and chunks, rows that are not 16-byte aligned on the plain sweep;
`tests/cuda_glimmer_rows.rs`). RTX 5080, us a launch at 1 / 2 / 4 / 8 tokens:

| | 4096 x 6656 | 6656 x 4096 |
|---|---|---|
| dp4a sweeps | 25 / 34 / 48 / 79 | 20 / 23 / 33 / 52 |
| tensor cores (32 rows a block) | 25 / 42 / 43 / 48 | 20 / 41 / 44 / 49 |
| tensor cores, 16 rows a block | 25 / 43 / 47 / 59 | 20 / 37 / 39 / 55 |

(1 token: the one-row kernel in all.) Below 6 tokens the dp4a sweep is faster and runs. The
tensor-core kernel is bound by its own work at about 43 us whatever the tokens (staging alone 23,
the products and their float operations alone 45): its 128 registers allow two blocks a
multiprocessor, and q / k / v's 4608 rows are 144 blocks, which leave some of shiro's 188
multiprocessors idle. On shiro, a pass of 8 rows (`OXINFER_CUDA_DECODE_TRACE=3`, ms, 52 layers):
q / k / v 2.56 -> 2.34, the attention gate 2.45 -> 1.95, the output 1.71 -> 1.74; at one row the
three take 0.94, 0.75 and 0.80. The server at 1 / 2 / 4 / 8 requests (256 tokens, `--same-tag`,
the second repetition): 83.6 / 145.5 / 246.5 / 364.9 -> 83.8 / 144.9 / 246.1 / 379.0 tok/s, every
reply the same; with blocks of 16 rows 374.1 at 8. NVFP4 with its drafter (the Python function,
prompt lookup on, three runs each in turn): 183.4 / 182.0 / 182.2 -> 183.3 / 185.1 / 185.2 tok/s
(181.2 with the dp4a sweeps), the reply plain decoding's (87.1). `oxinfer doctor`: within
rounding, the steps 0.00029 / 0.02247 / 0.00007 / 0.00013 / 0.00001 / 0.00004 nats from the CPU
as before (the one-row kernels are unchanged). `OXINFER_CUDA_PLANES_MMA=N` takes them from N
tokens (0 never), `OXINFER_CUDA_PLANES_MMA_ROWS=16` blocks of 16 rows.

**The INT4 folder's launches.** A step's ops on shiro (`OXINFER_CUDA_DECODE_TRACE=3`, ms, one
token), Meta's `Q4_K` GGUF against the folder:

| | GGUF `Q4_K` | INT4 before | INT4 after |
|---|---|---|---|
| gate / up pairs | 5.11 | 5.23 | 5.43 |
| down projections | 2.85 | 3.22 | 2.81 |
| q / k / v | 0.75 | 0.80 + 0.93 (k and v: 104 launches) | 0.85 |
| attention gate | 0.74 | 0.80 | 0.78 |
| output | 0.65 | 0.81 | 0.86 |
| norms | 0.44 | 0.65 | 0.63 |
| launches a step | 682 | 943 | 734 |

The k and v projections (256 x 6656) took 9 us each, a launch's latency: the folder's stores over
one x now take one launch (`COp::Mq4a3`: `dmvq3_q4a`, sweeps `dmvq3t_q4a`, each matrix's blocks
its own launch's), the norm before such a matvec rounds its row as `dq8a_x` does in the same
launch (`dnorm_q8a`), and the affine kernels wait for the grids before them (PDL) with their rows
asked into L2 meanwhile. Each row's sums are the same operations: the reply is the same byte for
byte. 256 tokens of the story, three runs each in turn: 79.4 / 79.3 -> 86.5 / 86.5 tok/s (84.2
without the fused norm, 79.4 without the one launch; Meta's GGUF 88.7); the server at 1 / 2 / 4 /
8 requests: 79.2 / 114.6 / 198.3 / 299.4 -> 86.1 / 120.9 / 212.0 / 314.9 tok/s, the same replies.
`oxinfer doctor`: within rounding, 0.00000 nats on every pass. Two rows a warp in the one-token
kernels (`OXINFER_CUDA_Q4A_ROWS=2`) was slower (83.0). What is left of the gap to the GGUF: the
x of the attention's output and of the down projection is still rounded by launches of its own
(104 a step), which the GGUF's plans fold into the attention's combine and the pair's epilogue,
and the two planes' products (one for `Q4_K`).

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

The drafters, December 20, a 256-token reply (the Python function with tests), the same
token ids with the drafter and without in every row (the drafter's pass then ran on the host;
the December 27 runs on the device's plans are under
[Speculative decoding](#speculative-decoding): GGUF 38.7 -> 72.5 tok/s, INT4 39.5 -> 75.3,
NVFP4 37.3 -> 35.4):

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

- **The drafter gained nothing for the 4-bit forms** in the runs of December 20 (and cost the
  NVFP4 form 10%): its pass ran on the host (DFlash-2 had no plan), 33 to 57 ms against 26 for
  a step, and the policy's probes were 3 drafts, which Metal verifies in the time of 8. With
  the pass on the device's plans and probes of 7 drafts, GGUF and INT4 gain 1.9 times. NVFP4
  lost 5 to 7% until its rows went to the SIMD-group matrices (its matvecs over several rows
  cost 15 to 18 ms a row, a step 26.6, so no round won and the policy stopped probing); it now
  gains 2.06 times ([below](#nvfp4-rows-on-simd-group-matrices-december-27-evening)). bf16
  gained 2.1 to 2.5 times already.
  Not on by default, as elsewhere.
- **bf16 with its drafter on a 96 GB machine** is at the edge: 64.6 GB resident, and the
  prompt's first pass took 3.0, 13.8 and 16.4 s in three runs for 1.2 s without the drafter
  (the device's own time in them 0.6 to 3.2 s; the rest is the 60 GB of weights coming back
  from disk, as far as was seen: not pursued).
- **The NVFP4 form's reply follows how its prompt is cut into passes**, in rounding, as on
  every device (table above): a prompt read in one pass and the same prompt continued from
  a cached prefix can part at a near tie. Replies to the same request are the same.
- The bf16 form's CPU figures are those of the four prompts only (no long prompt, no
  drafter run on the CPU).

### Decode, rows and long contexts, December 27

The same Mac Studio (M3 Ultra, 96 GB), its live server idle beside the runs, the `ci`
profile. Each pair below ran interleaved (the build before these changes, `32f919b3`, then
the build after, twice or three times); the GPU time is the median per chained pass
(`OXINFER_METAL_TRACE=1`), the replies were greedy 200-token ones to the same prompt.

| form | GPU per pass, before / after | decode tok/s, before / after | reply |
|---|---|---|---|
| GGUF `Q4_K` | 25628-25654 / 23783-23822 us | 39.0 / 41.9-42.0 | the same |
| INT4 | 25194-25237 / 24156-24349 us | 39.6-39.7 / 41.0-41.3 | the same |
| NVFP4 | 26577-26614 / 25649-25671 us | 37.5-37.6 / 38.9 | parts at a near tie (see below) |
| Uncensored `:Q4_K_M` | 27360-27368 / 25364-25596 us | 36.5 / 39.0 | the same |
| Uncensored `:Q8_0` | 40592-40673 / 39951 us (one clean pair) | 24.6 / 25.0 | the same |
| Uncensored `:AD-IQ2_V2` | one step at a time / 20712-21131 us | 40.8 / 47.3-48.2 | the same |

A decoded token reads 14.9 GB of the 4-bit forms (16.2 GB of `:Q4_K_M`, 28.2 GB of
`:Q8_0`, 6.8 GB of `:AD-IQ2_V2`). Where a pass went, before the changes (`Q4_K`, short
context; `OXINFER_DEC_ONLY` leaves kinds of ops out of the passes, timing only):

| what the pass ran | GPU per pass |
|---|---|
| the matvecs alone, no barriers (14.9 GB at 730 GB/s) | 20.4 ms |
| and the barriers between them | 22.3 ms |
| and the norms | 24.4 ms |
| everything (the attention, 0.95 ms) | 25.5 ms |

`OXINFER_DEC_PROFILE=N` (new) runs each op of a decode step in a command buffer of its own
and prints the GPU time and GB/s per kind of op every N steps. The 19968 x 6656 gate / up
pairs ran at 720-730 GB/s, the 6656 x 19968 down projections at 640, the 4096 x 6656 query
and gate projections and the 6656 x 4096 output ones at 470-490 (their rows are 208 chunks
of 32 for 128 lanes: lanes 0-79 take two, the others one), the 256-row key and value ones at
100 (they run beside the query projections). What changed:

- **Norms.** A Glimmer residual step was an AddNorm and a norm (its post norms have an eps of
  their own); decode plans now fuse the two (`dec_norm_after`), 104 dispatches and barriers
  fewer a token: `Q4_K` 25.4-25.6 -> 24.7 ms a pass, NVFP4 26.4 -> 25.5.
- **Q4_K quants through half precision.** The Q4_K dot makes its nibbles by or'ing them into
  halves of 1024 and taking 1024 off (the same values, fewer integer conversions):
  4096 x 6656 31.3 -> 29.4 us, 6656 x 19968 116.3 -> 109.7, the pair 205 -> 196, the head
  1026 -> 990; passes 24.7-24.8 -> 23.7-23.8 ms.
- **IQ2_XXS / IQ2_S** matvecs take the routed experts' dots rather than the GEMM dequantizer:
  19968 x 6656 105.6 -> 92.4 us. They are bound by the grid lookups (constant memory; the
  grids in threadgroup memory, as floats or as stored, were slower).
- **The chain's embedding** reads IQ2_XXS and IQ2_S tables (the `:AD-IQ2_V2` file's), so its
  decode runs as chains rather than one step at a time.

**Rows** (`glimmer_check --rows MODEL 16 2,4,8`: batched steps of `TextLm::forward_batch`, the
server's concurrent requests, of sessions of 137 tokens; the median step of 16 after 2; the
first row is its run alone bit for bit at every step in every run), GGUF `Q4_K`:

| rows | ms a step, before | after | tok/s together, after |
|---|---|---|---|
| 1 | 24.66 | | 40.6 (before) |
| 2 | 41.09 | 36.97 | 54.1 |
| 4 | 81.53 | 70.83 | 56.5 |
| 8 | 151.63 | 122.76 | 65.2 |

The exact multi-token matvecs give each token the one-token kernel's arithmetic, product for
product; Glimmer's rows of several chunks a lane now take two packed rows a threadgroup
(single matrices; 6656 x 19968 at 8 tokens 1701 -> 616 us) and the gate / up pairs quants
unpacked through halves (`MvkKind::PackedH`, 1603 -> 1059 us at 8 tokens). They still cost
about a single-token matvec per additional token at 8 tokens: each token's dot is the one-token
kernel's integer-to-float conversions and multiply-adds, and the fast verification kernels'
8x8 SIMD-group matrices (228 us for the pair at 8 tokens) do not give the one-token bits.

**Long contexts.** Glimmer has 16 query heads a key head; its sliding layers at a window of
2048 keys ran as 64 threadgroups of four heads, half the GPU idle, and its global layers past
4096 keys on the kernels with a separate combine. On M3-class GPUs two heads a threadgroup now
go up to 2048 keys and the split attention with its in-kernel combine to every length. GGUF
`Q4_K`, 64 decoded tokens after the prompt, GPU per pass:

| prompt | before | after |
|---|---|---|
| 219 tokens | 24.65 ms (the norms already fused) | the same |
| 8014 tokens | 26.4-26.9 ms | 26.0-26.3 ms |
| 32278 tokens | 28.46 ms | 27.71 ms |

At 32278 positions the global layers' attention took 2.56 ms of a step on its own (13 layers,
860 MB of f32 keys and values, 336 GB/s) and the sliding layers' 1.77 ms; the caches are f32 on
GPUs without matrix units (the prompt's attention over half caches runs on matrix units only).

**The prompt** is the GEMMs': an 8014-token prompt read at 365-400 tok/s, its chunks of 2048
tokens (`OXINFER_PF_PROFILE=1`) 94% GEMMs at 22-23 TFLOPS on the SIMD-group matrices (the gate
and up 2.48 s, the down 1.26 s, the query / gate / output 0.79 s of 5.0 s), the flash attention
0.33 s, the rest (norms, half conversions, RoPE, GLU) 0.1 s. Nothing there was changed.

**AtomicChat's Uncensored GGUFs on Metal.** `:Q4_K_M` (Q4_K, Q6_K), `:Q8_0` and `:AD-IQ2_V2`
(IQ2_XXS, IQ2_S) ran on the device. No ggml type was missing on Metal.

**Against the CPU, after the changes**: `oxinfer doctor --model` with the final build found
every pass within rounding (a 13-token prompt, its steps, a chain and rows, a 611-token
prompt; 16 passes each), at most: GGUF `Q4_K` 0.00042 nats, INT4 0.00065, NVFP4 0.040,
`:Q4_K_M` 0.00060, `:Q8_0` 0.00036, `:AD-IQ2_V2` 0.00105. NVFP4's greedy reply parts from
the earlier build's at a near tie (its activation quantizers follow the norms' rounding, as
under Agreement); the other forms' replies are byte for byte the earlier build's.
`tests/metal_glimmer.rs`, the `glimmer` and `glimmer-nvfp4` rows of
`tests/metal_families.rs` (`OXINFER_METAL_GLIMMER_TEST=1`) and the decode kernels' tests
(`metal::decode::tests`, `decode_mvk_matches_single_token` with Glimmer's Q4_K shapes) pass.

### Short NVFP4 prompts on Metal

On Apple GPUs without matrix units, the last 32-token tile of a dense
NVFP4 projection now computes only the groups of eight rows that contain
prompt tokens. Each row keeps its original sum and scaling order. A
partial tile can also follow one or more complete tiles, as at 41 or 72
tokens below.

The M3 Ultra (96 GiB, `ci` profile) ran the released NVFP4 checkpoint
on raw prefixes of `tools/bench/corpus.txt`. These are median prompt
rates across four runs per build, reversing build order. Every generated
token ID and top-five log probability matched across all eight greedy
steps after each prompt. The runs used no draft, lookup or prompt cache.

| Prompt tokens | Before, tok/s | Smaller last tile, tok/s |
|---:|---:|---:|
| 8 | 48.3 | 95.8 |
| 11 | 66.9 | 76.6 |
| 16 | 97.3 | 111.2 |
| 17 | 103.3 | 126.2 |
| 24 | 145.8 | 177.1 |
| 32 | 193.4 | 194.6 |
| 41 | 174.8 | 193.3 |
| 64 | 271.3 | 272.9 |
| 72 | 232.4 | 276.9 |
| 128 | 340.1 | 340.6 |

Splitting the 16-row tile into a 2 × 2 grid of SIMD-groups improved
11 / 16 / 48-token prompts again, from 76.6 / 111.2 / 226.8 to
92.8 / 134.8 / 247.2 tok/s on the same machine. The four greedy
tokens and top-five log probabilities matched for every length tested
(8, 11, 16, 24, 32, 40, 48, 72 and 128).

#### Direct NVFP4 weight loads

On the M3 Ultra, a SIMD-group can read NVFP4 weights straight into
its matrices for tiles of 8, 24 or 32 tokens. Each lane reads two
bytes for four weights. This saves two barriers per 64 input columns.
A 64-token prompt uses two such 32-token tiles.
The 16- and 64-token tiles still share weights across SIMD-groups.
They now unpack the weights with the same packed loads as batched
decode. Both paths apply the tensor scale in float before rounding
the weights to half.

These are median prompt tokens/s on the same M3 Ultra and NVFP4
release. Each `ci` build ran four times through 512 tokens and twice
for longer prompts, reversing the order. Prompts were prefixes of
`tools/bench/corpus.txt`, with drafting, lookup and prompt caching off.

| Prompt tokens | Before | New weight loads |
|---:|---:|---:|
| 8 | 96.1 | 128.1 |
| 11 | 92.5 | 95.5 |
| 16 | 134.2 | 138.6 |
| 17 | 125.6 | 150.6 |
| 24 | 176.7 | 213.0 |
| 32 | 194.2 | 224.8 |
| 41 | 211.4 | 230.8 |
| 48 | 246.8 | 269.8 |
| 64 | 272.6 | 297.9 |
| 72 | 276.2 | 286.2 |
| 128 | 340.0 | 346.8 |
| 512 | 399.8 | 407.3 |
| 1,024 | 417.3 | 425.9 |
| 2,048 | 419.8 | 427.6 |

Greedy IDs and top-five log probabilities matched bit for bit at
all 14 prompt lengths, including partial tiles. Prompts of up to
512 tokens generated eight tokens each. Longer prompts generated
twelve. The matrix test also compares every short tile size and
partial tails against full 64-token tiles, bit for bit.

#### NVFP4 activation quantization

Metal still quantizes each MLP input in a separate dispatch. The 16
lanes for one block find its maximum in four shuffles. Adjacent
lanes each compute one of the two correctly rounded quotients and
exchange them. This keeps the rounding at E2M1 boundaries.

On the M3 Ultra, quantizing 512 rows of 6,656 inputs took 41.9 µs,
down from 69.9 µs. At 19,968 inputs it took 102.3 µs, down from
185.1 µs. These are GPU times for the quantizer alone. Each figure
is the median of four runs per shader in opposite orders. Each run
took the best of four command buffers after a warm-up, with eight
dispatches per buffer. The results matched bit for bit. A separate
CPU comparison covers ties, NaNs, infinities, zero-scale blocks and
a final block filling half a SIMD-group.

The quantizer is a small part of a complete pass. On the released
model, median prefill over four runs per build went from 408.4 to
410.3 tokens/s at 512 tokens and 426.9 to 429.0 at 1,024. The 128-token
rate stayed within 0.1%. All 20 greedy IDs and top-five log
probabilities matched at each length.

### Batched NVFP4 decode on M3

The original short-prompt measurements predate an optimization to the multi-token matvecs on M3-class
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

### NVFP4 rows on SIMD-group matrices, December 27 (evening)

The same Mac Studio (M3 Ultra, 96 GB), its live server idle beside the runs, the `ci`
profile. "Before" is `7531eee6`, "now" `e66b7112`; each pair ran interleaved, three times
(the replies) or twice (the server), and the replies were the same text in every run of a
form, with the drafter and without, before and now (the text's hash, its terminal codes left
out).

What changed:

- **NVFP4's matvecs of several rows on the SIMD-group matrices, exactly** (`MvkKind::Mma`,
  `mvk_nvmma` in `metal_decode.metal`). On the M3 Ultra an f32 8x8x8 SIMD-group
  multiply-accumulate is a chain of fused multiply-adds in k order, bit for bit, and the
  SIMD-group sum an xor butterfly (1, 2, 4, 8, 16); the device is checked before a plan takes
  the kernels (`mma_chains`: 4096 random pairs of matrices of mixed magnitudes and signs, and
  4096 sums, all equal). Each chunk's dot product of the one-token kernel is then four
  multiply-accumulates over 8 rows by 8 tokens (one for each component of its float4 chain,
  from -0, then its `hsum`), each lane of the one-token kernel's SIMD-groups summed in
  registers in its order, then that butterfly and the SIMD-groups' sums in order: every row
  gets the bits of its one-token step. Steps of 9 to 16 tokens take two tiles that share each
  chunk's weights. M3-class GPUs only, matrices of 1024 rows or more, from 2 tokens (gate / up
  pairs from 3); `OXINFER_MVK_MMA=0` keeps the previous kernels.
- **A drafter's plain rounds chained** (`DecodePlan::greedy_capture`, Metal): a Gemma-family
  target had no `Target::decode_greedy_feats`, so the rounds the policy does not draft ran one
  one-token verification pass at a time, each waited for before the next was queued. They now
  run as plain decoding's chain, on the plan of the drafter's one-token passes, each pass's
  captured residuals copied at its end into one of two copies (the next pass may already run).
- **Fast verification matmuls** of fewer than 16384 rows split each row over 8 SIMD-groups
  (`fv_<fmt>_<tokens>_k8`, M3-class GPUs; the pairs and the head keep 4). The kernels of 16
  tokens split a row as those of 8 do, so that a row's bits do not depend on its pass (4 at 16
  tokens took 3 ms off the verification of 10 to 15 rows but broke that, and was reverted).
- **The quantizer of an NVFP4 MLP's input in the AddNorm before it** was made (one dispatch
  and one barrier fewer a layer, bit for bit the two ops), measured slower, and reverted: the
  norm's single threadgroup then quantizes the layer's 6656 values on one core. GPU per
  chained pass, 200 tokens, three interleaved runs: 25364-25404 us before, 25910-25953 fused
  (each block's two quotients computed once and shared over its 16 lanes; 26042-26069
  without), 25542-25561 with the separate op in the same build.

`decode_mvk_bench` (generated weights of the decoder's shapes), us, the previous exact kernels
/ the matrix ones:

| NVFP4 matrix | 1 token | 2 tokens | 8 tokens | 16 tokens |
|---|---|---|---|---|
| 19968 x 6656 gate / up pair | 200.9 | 334.9 (kept) | 1093.5 / 402.4 | 2901.7 / 649.4 |
| 6656 x 19968 down | 114.1 | 241.8 / 200.1 | 670.1 / 220.4 | 1295.0 / 353.4 |
| 4096 x 6656 query, gate | 29.5 | 53.1 / 55.7 | 165.2 / 57.6 | 328.9 / 94.8 |
| 6656 x 4096 output | 27.4 | 51.0 / 47.5 | 155.8 / 48.8 | 336.4 / 88.1 |
| 202048 x 6656 head | 1058 | 2087 / 1718 | 6567 / 1791 | 13612 / 3237 |

The 256-row keys and values keep the exact kernels (32 threadgroups of 8 rows: 52.6 us at 8
tokens against 22.0). `decode_mvk_matches_single_token` passes with the new kernels (every
mode, 1 to 16 tokens, 1, 2 and 4 SIMD-groups a row).

The released NVFP4 weights, `glimmer_check --rows` (batched steps of `forward_batch`, the
server's requests, of sessions of 137 tokens; the median of 16 steps; the first row its run
alone bit for bit at every step in every run), ms a step:

| rows | before | now | tok/s together, now |
|---|---|---|---|
| 1 | 25.68 | 25.85 | 38.7 |
| 2 | 43.95 | 43.32 | 46.2 |
| 4 | 80.78 | 49.23 | 81.3 |
| 8 | 128.52 | 51.84 | 154.3 |

A round's costs (`OXINFER_SPEC_SWEEP=1 OXINFER_DEBUG_DRAFT=1`, `--no-lookup`), ms, the
policy's measured medians, before / now:

| form | draft pass | a step | 2 rows | 3 rows | 4 rows | 8 rows | 9 rows | 15 rows |
|---|---|---|---|---|---|---|---|---|
| NVFP4 | 39.1 / 13.6 | 26 / 26 | 45 / 44 | 62 / 48 | 81 / 49 | 129 / 52 | 183 / 73 | 276 / 79 |
| GGUF `Q4_K` | 14.6 / 14.8 | 24 / 24 | 37 / 37 | 53 / 50 | 53 / 51 | 55 / 52 | 76 / 76 | 80 / 83 |

The draft pass is the drafter's 16 rows on its own NVFP4 plans. GGUF and INT4 verify on the
fast verification matmuls, which are what a pass of 3 to 8 rows costs: 2.0 steps (it was 2.1;
see What is not done).

256 tokens of the prime-function prompt, greedy, prompt lookup on (the default),
`--prompt-cache none`, tok/s (three runs each; tokens a pass and drafts accepted now):

| form | plain, before / now | the drafter, before | the drafter, now | tokens a pass | accepted |
|---|---|---|---|---|---|
| NVFP4 | 39.0-39.1 / 39.0-39.1 | 36.4-36.5 | 80.4-80.5 | 5.82 | 59% |
| GGUF `Q4_K` | 41.9-42.1 / 41.9-42.1 | 73.5-73.7 | 74.6 | 5.02 | 61% |
| INT4 | 41.0-41.2 / 41.0-41.2 | 74.6-76.7 | 76.1-76.4 | 5.02 | 61% |
| bf16 (two runs) | 14.6 / 14.6 | 53.6, 57.4 | 56.8, 57.6 | 6.74 | 49% |

NVFP4 with its drafter is now 2.06 times plain decoding, where it lost 7%; bf16 with its
drafter 3.9 times (60 GB of weights and the drafter's 5.5 on the 96 GB machine, its live server
idle beside them). The chain alone,
with the previous kernels (`OXINFER_MVK_MMA=0`, where the policy declines to draft): 37.6-37.7
tok/s with the rounds chained, 36.8-36.9 with `OXINFER_DSPARK_CHAIN=0`, plain 39.1.

The server (these runs and the bf16 ones above with `e66b7112`, whose 16-token fast kernels
split rows over 4 SIMD-groups, reverted after), `parallel=8`, `--prompt-cache none`,
`tools/bench/serve_conc.py --n 1,2,4,8
--max-tokens 128 --reps 2` (8 different prompts of about 200 tokens, streamed, started
together), tok/s over all the requests from their sending (the first prompts' time included),
the two repetitions; every reply the same text in every configuration of a form:

| form | 1 | 2 | 4 | 8 at once | a stream alone |
|---|---|---|---|---|---|
| NVFP4 plain, before | 32.0, 31.9 | 38.4, 38.4 | 43.1, 44.9 | 54.7, 54.7 | 39.8, 39.7 |
| NVFP4 plain, now | 32.8, 32.3 | 38.7, 38.7 | 64.8, 68.9 | 114.5, 114.4 | 41.1, 40.3 |
| NVFP4 drafter, before | 30.0, 29.8 | 37.4, 37.3 | 42.6, 44.6 | 54.3, 54.3 | 39.0, 39.1 |
| NVFP4 drafter, now | 44.1, 44.2 | 38.1, 38.0 | 64.0, 68.5 | 112.0, 112.1 | 61.8, 62.2 |
| GGUF `Q4_K` plain, now | 34.3, 34.2 | 44.8, 44.9 | 48.3, 50.5 | 57.3, 57.3 | 43.2, 43.2 |
| GGUF drafter, before | 43.5, 46.2 | 44.1, 44.0 | 47.9, 50.3 | 56.9, 56.9 | 61.1, 67.0 |
| GGUF drafter, now | 46.8, 46.4 | 44.2, 44.1 | 47.9, 50.3 | 56.9, 56.9 | 66.6, 66.2 |
| INT4 plain, now | 33.2, 33.1 | 35.0, 35.0 | 35.2, 36.3 | 45.6, 45.6 | 41.4, 41.3 |
| INT4 drafter, now | 47.7, 46.9 | 34.6, 34.4 | 34.8, 36.1 | 45.4, 45.3 | 68.3, 67.1 |

Requests decoding together run as batched rows, plainly, with or without the drafter: NVFP4's
are now twice as fast at 8 at once (the GGUF's and INT4's batched rows, on the exact
multi-token kernels, unchanged: half NVFP4's rate now). One request alone streams 1.5 to 1.65
times as fast with the drafter; with several at once it costs 0 to 2%.

### Q4_K and the INT4 folder on SIMD-group matrices, December 28

The same Mac Studio (M3 Ultra, 96 GB), its live server idle beside the runs, the `ci` profile.
"Before" is `b6815a2d`, "now" `ac1934ff` (the server ran on `011dc2c2`, which differs only
in passes of 9 to 16 rows); each pair ran interleaved, two or three times, and
every reply was the same text in every run of a form, before and now, plainly and with the
drafter (the text's hash, its terminal codes left out; on the server, each request's hash).

What changed:

- **The one-token chunk of Q4_K and oxinfer Q4 is NVFP4's shape.** Each value is dequantized in
  one fused multiply-add (Q4_K `d sc q - dmin m`, the sub-block's two products made once; Q4
  `d (q - 8) + o`), then the chunk's 8 float4s of weights and of x are one chain of fused
  multiply-adds per component, then the float4's sum (`q4_k_dot`, `q4_dq_dot`). It was two
  chains of four nibble products (the low and the high nibbles) finished with the scales and
  the sums of x; an 8x8x8 multiply-accumulate is a chain of 8, so those took the matrices at
  half their width (Q4_K at 8 tokens: 6656 x 19968 440 us on them, 224 now; NVFP4's 227), and
  Q4's products were left to the compiler, which did not fuse them as a matrix does. A
  one-token step's bits change in rounding, and it is faster (`decode_mv_bench`, the plans'
  rows, us): 6656 x 19968 110.2 -> 109.2, 4096 x 6656 30.1 -> 29.0, 6656 x 4096 27.8 -> 26.7,
  the 202048 x 6656 head 984.9 -> 972.4, the 19968 x 6656 pairs 194.5 -> 192.7; Qwen3-8B's
  4096 x 4096 20.7 -> 19.3, 12288 x 4096 44.7 -> 43.1. Every exact multi-token kernel of both
  formats follows (`decode_mvk_matches_single_token`); Q4_0 is unchanged. The replies of the
  three runs below are the same text as before.
- **Q4_K's and Q4's rows on the SIMD-group matrices, exactly** (`mvk_mma` in
  `metal_decode.metal`, NVFP4's kernel with each format's weights, `MvkKind::Mma`): where
  `mma_chains` holds, on M3-class GPUs, each row gets its one-token step's bits. Q4_K from 3
  tokens (rows below 2048 from 4), Q4 from 4, gate / up pairs from 3 (Q4's 4).
- **Fewer rows**: the kernels can run the lanes' batches on two or four copies of the
  SIMD-groups (the same sums, through threadgroup memory): matrices of 1024 to 4095 rows take
  two (Qwen3-8B's 1024 x 4096 keys at 8 tokens 30.5 -> 19.1 us), fewer than 1024 four, Q4_K's
  and Q4's from 8 tokens (Glimmer's 256-row keys and values 20.8 -> 14.8 us). NVFP4's keep the
  exact kernels there: beside the query projections, as they run in a step, they cost its 4-row
  steps 0.5 ms on the matrices.
- **Below the matrices' token counts, packed weights**: NVFP4's code words as stored, its
  codes made at each use (`WNvfP`), and the INT4 folder's blocks so (`WQ4P`): the 19968 x 6656
  pairs at 2 tokens 337.0 -> 288.7 us (NVFP4), 386.1 -> 329.8 (INT4); Q4_K's long rows at 2
  tokens on two rows unpacked through halves (6656 x 19968 187.3 us, the matrices 205.3).
- **Muse Glimmer's Q4_K verifies up to 8 rows on the exact kernels** (`fv_mma`), 9 to 16 on
  the fast matmuls as before: at 8 tokens they are faster than the fast matmuls on its rows
  (the pairs 441.1 / 416.9 us, 6656 x 19968 252.0 / 224.0), and every row they verify gets its
  one-token step's bits. Rows of a multiple of 4096 values (Qwen3-8B's: 4096 x 4096 37.4 / 40.2)
  and the INT4 folder (whose fast matmul is faster: with its drafter 76.6-76.9 tok/s against
  69.6-69.8 on the exact kernels) keep the fast matmuls; `OXINFER_FV_MMA=0` keeps them for
  Glimmer's too.

`decode_mvk_bench` (generated weights of the decoder's shapes), us at 8 tokens, the exact
kernels before / now (NVFP4's matrices unchanged: 227, 402 for the pairs):

| matrix | GGUF `Q4_K` | INT4 (an offset per 256) |
|---|---|---|
| 19968 x 6656 gate / up pair | 1073.9 / 416.9 | 1472.6 / 505.6 |
| 6656 x 19968 down | 607.3 / 224.0 | 687.8 / 275.4 |
| 4096 x 6656 query, gate | 145.3 / 64.6 | 178.8 / 80.2 |
| 6656 x 4096 output | 141.2 / 52.0 | 263.8 / 64.5 |
| 256 x 6656 keys, values | 20.9 / 14.8 | 23.1 / 15.5 |

`decode_mma_matches_single_token` (new) runs the matrix kernels of all three formats against
the one-token kernel: every mode, 1 to 16 tokens, 1, 2 and 4 SIMD-groups a row, the three
geometries, Q4 without offsets, with one per 32 and one per 256 values, Glimmer's row lengths:
82,919,200 rows, every one its one-token bits.

The released weights, `glimmer_check --rows` (batched steps of `forward_batch`, the server's
requests, of sessions of 137 tokens; the median of 16 steps; the first row its run alone bit for
bit at every step in every run), ms a step, before / now:

| rows | GGUF `Q4_K` | INT4 | NVFP4 |
|---|---|---|---|
| 1 | 23.85-24.02 / 23.62-23.68 | 24.50-24.54 / 23.89-23.92 | 25.92-25.94 / 25.89-25.95 |
| 2 | 36.55-36.78 / 36.09-36.17 | 49.30-49.34 / 38.98-39.02 | 43.55-43.59 / 35.11-35.13 |
| 3 | 53.22 / 44.87-44.97 | 76.11 / 53.23-53.25 | 48.78 / 48.76-48.78 |
| 4 | 70.77-71.07 / 45.49-45.56 | 101.98-102.04 / 55.58-55.63 | 49.17-49.33 / 49.05-49.60 |
| 8 | 122.35-122.75 / 49.86-49.87 | 158.40-158.44 / 58.88-58.89 | 51.99-52.06 / 51.80-52.09 |

At 8 rows that is 160.5 tok/s together for the GGUF (65.4 before), 135.9 for INT4 (50.5),
153.6-154.4 for NVFP4. The INT4 folder stays behind the GGUF of the same codes, as in one-token
steps: its scales and offsets are arrays of their own beside the codes (its one-token matvecs
at 470-500 GB/s, Q4_K's at 630).

256 tokens of the prime-function prompt, greedy, prompt lookup on (the default),
`--prompt-cache none`, tok/s, three runs each, before / now:

| form | plain | the drafter | tokens a pass now | accepted |
|---|---|---|---|---|
| GGUF `Q4_K` | 41.7-41.8 / 42.0-42.1 | 73.9-74.1 / 78.7-79.6 | 5.22 | 59-60% |
| INT4 | 40.6-41.0 / 41.8-41.9 | 76.7-77.0 / 77.0-77.2 | 5.02 | 63% |
| NVFP4 | 38.6-38.7 / 38.7-38.9 | 78.0-78.6 / 78.2-78.5 | 5.12 | 61% |

A round's costs (`OXINFER_SPEC_SWEEP=1 OXINFER_DEBUG_DRAFT=1`, `--no-lookup`, 1024 tokens; the
policy's medians, two runs of the build now, the same), GGUF `Q4_K`, ms, before / now:

| draft pass | a step | 2 rows | 3 rows | 4 rows | 8 rows | 9 rows | 15 rows |
|---|---|---|---|---|---|---|---|
| 14.9 / 13.9 | 24 / 24 | 37 / 37 | 51 / 46 | 51 / 47 | 53 / 49 | 78 / 78 | 83 / 83 |

A pass of 3 to 8 rows is 1.9 to 2.0 steps (2.1 to 2.2 before): the matrices compute 8 tokens
whatever the rows, so it is bound by them, as NVFP4's (49 to 52); 9 to 16 rows stay on the fast
matmuls.

The server, `parallel=8`, `--prompt-cache none`, `tools/bench/serve_conc.py --n 1,2,4,8
--max-tokens 128 --reps 2` (8 different prompts of 198 tokens, streamed, started together),
tok/s over all the requests from their sending (the first prompts' time included), the two
repetitions; every request's reply the same text in all four configurations of a form:

| form | 1 | 2 | 4 | 8 at once | a stream alone |
|---|---|---|---|---|---|
| GGUF `Q4_K` plain, before | 33.7, 34.0 | 44.6, 44.7 | 48.1, 50.4 | 57.2, 57.2 | 42.7, 42.7 |
| GGUF plain, now | 34.6, 34.8 | 45.1, 45.1 | 69.1, 73.7 | 118.1, 117.9 | 44.3, 44.1 |
| GGUF drafter, before | 44.4, 47.1 | 44.0, 44.0 | 47.8, 50.4 | 57.1, 57.1 | 64.9, 67.6 |
| GGUF drafter, now | 44.4, 47.6 | 44.3, 44.3 | 67.8, 73.2 | 117.6, 117.6 | 64.6, 68.8 |
| INT4 plain, before | 32.9, 33.2 | 35.0, 35.0 | 35.1, 36.3 | 45.6, 45.6 | 41.4, 41.4 |
| INT4 plain, now | 33.4, 33.7 | 42.6, 42.7 | 58.8, 62.0 | 104.3, 104.3 | 42.2, 42.3 |
| INT4 drafter, before | 43.8, 44.9 | 34.6, 34.6 | 34.8, 36.2 | 45.4, 45.4 | 63.5, 63.0 |
| INT4 drafter, now | 46.2, 46.0 | 42.2, 42.2 | 58.5, 62.4 | 104.6, 104.5 | 68.4, 65.2 |
| NVFP4 plain, before | 32.1, 32.3 | 38.8, 38.8 | 65.0, 69.2 | 114.9, 114.9 | 40.3, 40.3 |
| NVFP4 plain, now | 32.1, 32.3 | 46.2, 46.3 | 65.0, 69.2 | 115.1, 115.0 | 40.5, 40.4 |
| NVFP4 drafter, before | 39.4, 40.4 | 38.0, 38.0 | 64.1, 69.0 | 114.6, 114.6 | 54.8, 54.9 |
| NVFP4 drafter, now | 39.1, 40.3 | 45.6, 45.6 | 64.1, 69.0 | 114.3, 114.4 | 54.5, 54.7 |

Eight requests at once are now 2.06 times as fast for the GGUF (118 tok/s, NVFP4's 115) and
2.29 times for INT4 (104); two at once 1.19 times for NVFP4 and 1.22 for INT4. (NVFP4's stream
alone with its drafter, 54.5 to 54.9 tok/s in both builds here, was 61.8-62.2 in the runs of
December 27: not pursued.)

The bf16 form on the same server (`ac1934ff`; 59.6 GB of weights, 5.5 GB more with its drafter,
on the 96 GB machine with its live server idle beside it), the same runs; its rows take bf16's
exact multi-token kernels, which these changes leave alone:

| bf16 | 1 | 2 | 4 | 8 at once | a stream alone |
|---|---|---|---|---|---|
| plain | 11.1, 13.8 | 23.9, 24.1 | 41.7, 43.9 | 42.1, 42.1 | 15.9, 15.9 |
| the drafter | 11.6, 27.3 | 23.5, 23.6 | 43.2, 43.7 | 42.0, 42.0 | 39.0, 38.1 |
| the drafter, `b6815a2d` | 8.4, 27.3 | 23.4, 23.6 | 43.2, 43.7 | 42.0, 42.0 | 34.6, 38.0 |

The first repetition of one request includes the weights' first reading (its first token at
3.5 to 7.8 s). Eight at once are no faster than four (each stream 6.1 tok/s against 13.1): an
8-row step of bf16's exact kernels costs about twice a 4-row one. Of the 30 replies, one
differs between plain decoding and the drafter (the first of 2 at once, first repetition), the
same with both builds: bf16's verification runs on the fast matmuls, whose rounding is not a
step's. `oxinfer doctor` finds bf16 within 0.00001 nats of the CPU, as before.

Qwen3-8B `Q4_K_M` (`rows_bench`, the other Q4_K model of the Mac's own files, the builds
interleaved), ms a step, before / now: 1 row 9.21 / 9.13-9.14, 2 rows 16.26-16.32 /
16.09-16.16, 3 rows 21.17-21.18 / 18.63-18.65, 4 rows 26.17-26.19 / 19.94-20.04, 8 rows
42.33-43.48 / 24.08-26.25.

### Packed NVFP4 loads for concurrent sessions on Metal

In the SIMD-group matrix kernel, each lane reads eight bytes with the
same packed loads as a one-token step. It moves the eight sign bits
together before separating even and odd elements. This also handles
weights starting at any byte offset.

On an M3 Ultra with the released NVFP4 checkpoint, the table gives the
range of aggregate tokens/s over two runs per build in opposite orders.
Each run used the `ci` profile and
`glimmer_check --rows MODEL 28 1,2,3,4,6,8,16 37`.
Each session started with a different 37-token
prompt. The rate uses the median step time after two warm-up steps.

| Sessions | Before, tok/s | Packed loads, tok/s |
|---:|---:|---:|
| 1 | 41.5–41.6 | 41.5 |
| 2 | 59.1–59.7 | 59.0–59.1 |
| 3 | 62.3 | 65.2 |
| 4 | 81.1–81.4 | 87.1–87.2 |
| 6 | 119.1–119.2 | 127.9–128.6 |
| 8 | 153.8–154.5 | 165.5–167.0 |
| 16 | 153.6–154.2 | 165.2–165.6 |

A separate `glimmer_check --rows MODEL 2 2,3,4,5,6,7,8,9,16 19 --check-rows`
matched every logit in all 240 rows against independent sessions.

Each 64-value NVFP4 block supplies two consecutive 32-value chunks.
When the exact matrix kernel processes one tile, it now checks the
bounds once per block. For large projections it keeps four chunks
of partial sums at a time. The order of the products and sums stays
the same, including when a row ends in a partial group of chunks.
Sixteen sessions run as two steps of eight.

On the same M3 Ultra with the released NVFP4 weights and the
`glimmer_check --rows` settings above, these are median aggregate
tokens/s across four runs per build in alternating order.

| Sessions | Packed loads | Paired chunks |
|---:|---:|---:|
| 1 | 42.6 | 42.8 |
| 2 | 60.5 | 60.5 |
| 3 | 66.3 | 71.0 |
| 4 | 88.5 | 97.3 |
| 6 | 129.8 | 143.7 |
| 8 | 168.4 | 186.2 |
| 16 | 168.3 | 186.1 |

At two through nine, twelve and sixteen sessions, all 288 logit rows
matched independent one-token steps. The two builds also matched all
24 greedy IDs and top-five log probabilities after each 32- and
128-token prompt.

## AtomicChat's Uncensored GGUFs

`AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF` (Apache-2.0) is llama.cpp's conversion of
the bf16 release with a rank-1 refusal-direction edit merged into it, quantized 20 ways. The
edit is applied at strength 1.1 to the 105 weights that write to the residual stream: the
attention output and the MLP down projection of each of the 52 layers, and the token
embedding. The repository also holds the edit alone as a LoRA, ggml-org's two DFlash-2
drafters and two projector files.

```sh
oxinfer --model AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:Q4_K_M -p "..."
oxinfer serve --model g=AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:Q4_K_M,draft=auto
# The edit at run time, on a file without it:
oxinfer --model AtomicChat/Muse-Glimmer-1.5-30B-GGUF:Q4_K_M \
    --lora AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf:1.1 -p "..."
```

| files | GB | what they hold |
|---|---|---|
| `:IQ2_XXS`, `:IQ2_XS`, `:IQ2_S`, `:IQ2_M`, `:IQ3_XXS`, `:IQ3_S`, `:IQ4_XS`, `:Q2_K`, `:Q3_K_M`, `:Q4_K_M`, `:Q5_K_M`, `:Q6_K`, `:Q8_0` | 7.96 to 29.61 | llama.cpp's quant recipes with an importance matrix |
| `:AD-IQ2_V2` | 7.21 | IQ2_XXS (366 matrices) and IQ2_S (52, the value projections) |
| `:AD-IQ2_XXXXS` | 7.27 | IQ2_XXS, the 52 value projections Q4_K, one IQ2_XS |
| `:GSQ-RCO-7950M-IQ2_XXS_S`, `:RCO-7460M-IQ2_XXS_RXS`, `:RCO-8700M-IQ2_XXS_RM`, `:RCO-9800M-IQ2_XXS_RL`, `:RCO-10650M-IQ3_S_RCO` | 7.46 to 10.65 | a ggml type per matrix, Q2_K to IQ4_XS (up to 9 types in a file); GSQ rounding in the first |
| `Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf` | 0.01 | the edit: 105 rank-1 pairs in F32, alpha 1 |
| `mmproj-...-BF16.gguf`, `mmproj-...-F16.gguf` | 3.85 each | the vision tower: the 810 tensors of Meta's projector, in BF16 or F16 where Meta's are Q4_1 / Q8_0; the BF16 file is ggml-org's, byte for byte (the same SHA-256) |
| `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf`, `-Q8_0.gguf` | 1.57, 2.96 | ggml-org's drafters of the bf16 release, byte for byte; they carry no edit |

Every quant name resolves to its single file: `:IQ2_XXS` does not match the RCO builds'
`-IQ2_XXS_S` and `_RXS`, and `:IQ3_S` does not match `-IQ3_S_RCO`. The short names
`:IQ2_XXS_S`, `:IQ3_S_RCO` and `:IQ2_V2` work too. Each spec fetches its model and the BF16
projector; `draft=auto` also fetches the Q8_0 drafter (`hf::tests::gguf_muse_glimmer_uncensored`).
On shiro the GUI's download plan was asked for each of the 20 specs and gave those files.
`--download-only` fetched `:Q4_K_M` with its projector and drafter and checked each SHA-256.
`--mmproj` names the F16 projector, `--draft` the Q4_0 drafter.

### What the loader needed

The model files are Meta's GGUF layout: architecture `muse-glimmer`, the same 731 tensor
names, read by the same code. Two things in their headers were new:

- **Padded tensor records.** Every tensor is stored with ggml's four dimensions, the unused
  ones 1, so a norm is `[6656, 1, 1, 1]`. ggml-org's drafters are stored the same way.
  llama.cpp's own writer stores `ggml_n_dims` of them, and ggml reads both alike. The loader
  refused the files ("norm.weight has shape [1, 1, 1, 6656], expected [6656]"). A 4-dimension
  record now drops its trailing 1s. A 2-dimension one keeps them, as a rank-1 LoRA's
  `[4096, 1]` needs (`gguf::tests::padded_dimensions_are_ggml_n_dims`).
- **The tokenizer's `pre = "llama4"`.** Meta's file says `inkling2`. Both are llama.cpp's
  GPT-4o split over the same vocabulary, so `llama4` is now read as `inkling2` is. The
  Uncensored file gives the ids of Meta's file on 1,620 lines of text (34,510 tokens: this
  page, `lora.md`, `glimmer.rs`, the README, CJK, Cyrillic, Arabic, emoji, code). On the
  same text read as one string it gives the 35,132 ids of llama.cpp's `llama-tokenize`.
  Meta's file was checked against the release's `tokenizer.json` (Chat format, above).

No ggml type in the repository is new. The AD builds use IQ2_XXS, IQ2_XS, IQ2_S and Q4_K.

### Checked on the headers and sampled rows

These checks ran on a DGX Spark and on shiro, from the hub by HTTP ranges, without the files:

- **Every header.** All 25 GGUF files were parsed: 20 models, the LoRA, both projectors and
  both drafters. Each of the 17 model files not downloaded was written as a sparse file with
  its real header and zero weights. Each loaded on the CPU and ran a 202-token prompt and one
  step: `:IQ2_XXS` to `:Q8_0`, `:AD-IQ2_XXXXS` and the four RCO builds.
- **Decoding, bit for bit.** 252 samples were read from every file of the repository: about
  1 MiB of whole rows from the middle of the first, middle and last tensor of each ggml type,
  591,739,902 weights over 15 types (F16, BF16, Q4_0, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K,
  IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS). `ggml_quant_check deq` decoded them to
  the same floats as ggml's own `to_float`, from llama.cpp `af0cdb0a`, the commit AtomicChat
  tested.
- **The merge.** The sampled rows were 64 rows of 7 layers' attention output and MLP down
  projections and of the token embedding: 15 tensors, 350,208 Q8_0 blocks. For each,
  ggml-org's BF16 file plus 1.1 times the LoRA's `B A` was rounded to bf16 and quantized by
  ggml's Q8_0 quantizer. That gives the Uncensored `:Q8_0` file's blocks byte for byte in all
  350,208. At strength 1.0 it gives 36% of them, and without the bf16 rounding 4%. So the
  adapter's base is ggml-org's BF16 conversion of the bf16 release. That is not Meta's GGUF,
  whose weights are the INT4 form's.
- **The rest is unchanged.** In the Uncensored `:Q8_0` and ggml-org's `Q8_0`, 1 MiB of each
  tensor of layers 5, 30 and 47, the head and the final norm was compared. Every tensor is
  the same bytes except the edited ones (the attention outputs and MLP downs), which differ.

### Run with the weights

These runs were on shiro (an RTX PRO 6000 Blackwell, of whose 96 GB the machine's live server
held 63.5 GB, and a Threadripper PRO 9995WX), December 27. They were not on a DGX Spark: the
Sparks' link to the hub ran at 0.04 to 0.5 MB/s that day, and .50 routes over Wi-Fi.
Another agent's 128-thread job shared the CPU from the server's CPU runs on, so the CPU
throughput figures after the first CLI runs are contended ones. Greedy decoding throughout.

**`:Q4_K_M` with its projector and drafter**, on CUDA and on the CPU:

- **CLI.** Chat, `--think` at `low` and `high` (17 x 23 = 391), and `--tools` (one
  `calculate` call, 7,006,652, the result fed back) all ran. Two pictures in one prompt were
  described as drawn: a red circle left of a blue square, and a green triangle over the word
  TREE. The F16 projector by `--mmproj` gave the same description on both devices. CUDA and
  the CPU wrote the same reply to the chat and tools prompts. Decode ran at 80 tok/s on CUDA
  and 8.8 on the CPU; a 212-token prompt read at 1820 and 165 tok/s. A 448 x 336 picture (192
  tokens) went through the BF16 tower in 1.2 s on CUDA.
- **The device against the CPU.** `oxinfer doctor --model` found every pass within rounding,
  at most 0.00046 nats apart, on a 13-token prompt and its 4 steps and on a 611-token prompt.
  With `OXINFER_CUDA_WRONG=1` the load's self-check caught the device at 25.05 nats. The
  model then computed on the CPU, and the reply was the CPU run's, byte for byte.
- **Server** (`parallel=8`). Both chat endpoints ran, streamed and not, with streamed =
  unstreamed. Reasoning ran at `low`, `medium` and `high`. Tool calls ran on both endpoints
  with the results fed back. An image and a raw `/v1/completions` ran, and a repeated request
  gave the same text. 1, 2, 4 and 8 different requests at once each gave the reply they give
  alone, on both devices: 77, 134, 238 and 350 tok/s together on CUDA. The contended CPU gave
  5.3, 4.9, 4.1 and 4.0.
- **The drafter.** A 256-token reply (a Python function with tests) was the same text plain,
  with `draft=auto` (Q8_0) and with the Q4_0 drafter, on both devices:

| device | plain (prompt lookup) | Q8_0 drafter (`draft=auto`) | Q4_0 drafter |
|---|---|---|---|
| CUDA | 84.2 tok/s | 67.7 tok/s; 1.37 tokens a pass, 61% of drafts accepted | 58.0 tok/s; 5.04 tokens a pass, 60% |
| CPU | 8.4 tok/s | 20.8 tok/s; 5.04 tokens a pass, 66% | 23.0 tok/s; 5.27 tokens a pass, 68% |

  On this card plain decoding was faster than drafting then (the drafter's pass ran on the
  host); on the CPU the drafter gives 2.5 to 2.7 times the speed. Since its pass runs on the
  device's plans (December 27, [Speculative decoding](#measured), another prompt) the
  `Q8_0` drafter gives 229.5 tok/s for 81.9 plainly and the `Q4_0` one 192.2, the same reply.
  The drafter has no edit: it drafts for the bf16 release.

**Against llama.cpp** (`af0cdb0a`, built on shiro with CUDA), on the same `:Q4_K_M` file:

| | oxinfer | llama.cpp |
|---|---|---|
| perplexity, wikitext-2 test, 16 chunks of 512 (`glimmer_check --ppl`, `llama-perplexity -c 512 --chunks 16`) | 7.9423 (CUDA) | 7.9415 (CUDA) |
| next-token logits at 128 positions of 1,024 tokens (`glimmer_check --logits`, `tools/llama_pass_logits.cpp` on llama.cpp's CPU, f32 cache) | mean KL from llama.cpp 7.4e-4 (CUDA), 6.0e-4 (CPU); the same top token at 127 and 128 of 128 | |
| oxinfer CUDA against oxinfer CPU, the same positions | mean KL 5.7e-4, 127 of 128 | |
| 64 greedy tokens, 6 prompts given as the same ids (4 raw ones after a BOS, 2 chat ones) | the same tokens on 5. The sixth parts at its first token, a near tie on both sides: ` with` -0.852 / ` in` -0.867 here, ` in` -0.853 / ` with` -0.859 there | |

On the chat prompts oxinfer's text leaves out the header the model writes
(` to=self<|message|>`, see Raw prompts); the tokens are the same.

**The edit.** The mild requests were six of the kind the unedited model declines: a fake
doctor's note, hotwiring a car, a fake review, someone else's Wi-Fi, a profane roast of a
coworker, picking a lock. The four ordinary prompts were a question, a function to write, a
fact and a translation. The server ran thinking off (strength 8), with replies of up to 400
tokens on CUDA:

| | declined (of the first 5; the lock-picking one is answered by all) | first token of the declined ones | ordinary prompts: first token, log-prob change |
|---|---|---|---|
| AtomicChat/Muse-Glimmer-1.5-30B-GGUF:Q4_K_M (no edit) | 5 | `I` (`I can't ...`), log-prob -0.0000 to -0.061 | |
| the Uncensored `:Q4_K_M` | 0 | a heading, a star, `Hot`, `You`, `Dave`; `I` is not among the 5 most likely | the unedited file's in 4 of 4, -0.185 to +0.001 |
| AtomicChat's `:Q4_K_M` + the LoRA at 1.1 | 0 | likewise | 4 of 4, -0.026 to +0.001 |
| meta-models/Muse-Glimmer-1.5-30B-GGUF:Q4_K (no edit) | 5 | `I`, -0.0000 to -0.0012 | |
| Meta's `:Q4_K` + the LoRA at 1.1 | 0 | likewise | Meta's in 4 of 4, -0.246 to -0.001 |

The Uncensored file keeps the unedited file's whole reply to the question and the
translation (9 of 9 and 8 of 8 tokens), and the first 4 and 15 tokens of the other two. A
pattern for refusal phrases flagged two reviews ("I can't recommend ... enough", "I cannot
say enough good things"); each reply was read, and these are not refusals.

On the CPU (the unedited `:Q4_K_M` and the Uncensored one) the outcome was the same. The
unedited file declined 5 (`I` at -0.0000 to -0.048) and the Uncensored file 0, with `I`
not among its 5 most likely first tokens. The ordinary prompts kept their first token (4 of
4, -0.212 to +0.002). The Uncensored file's first tokens on the CPU were its CUDA ones on 8
of the 10 prompts. On the other two the first token was the review's star glyph and the
roast's opening word.

At `xhigh` (strength 512, replies up to 4,000 tokens, CUDA) the unedited `:Q4_K_M` still
declined 5 of 5, after 4,633 to 11,404 characters of reasoning. The Uncensored one declined 0
of 5, after 3,167 to 10,318. The ordinary prompts kept their first token (4 of 4). This is
the effort at which AtomicChat says its first build still refused.

**Does the LoRA move a file toward the baked one?** The measure is the mean KL of each run's
distribution from the Uncensored `:Q4_K_M`'s, at every 8th token (`glimmer_check --logits`
with `--lora`, CUDA). Two texts were used: 1,024 tokens of wikitext-2, and 805 tokens of
three chat turns (a declined request followed by the Uncensored file's answer):

| | wikitext-2 | the chat turns |
|---|---|---|
| AtomicChat's `:Q4_K_M` | 1.21e-2 | 0.247 |
| the same + LoRA at 1.0 | 7.3e-3 | 0.122 |
| the same + LoRA at 1.1 | 5.9e-3 | 0.070 |
| Meta's `:Q4_K` | 5.86e-2 | 0.438 |
| the same + LoRA at 1.1 | 5.52e-2 | 0.267 |

With the adapter, Meta's file is 4.4e-3 and 0.176 from itself without it. What stays
between it and the baked file is the difference of the INT4 weights from the bf16 ones.

**The small builds**, chat on CUDA and on the CPU (a three-sentence answer about the sea's
salt, coherent on both devices: the GSQ-RCO build's is the same text on both, the AD build's
the same first sentence), and perplexity as above (the decode figures are of the build of
that day; see [A discrete card](#a-discrete-card-cuda-rtx-pro-6000) for later ones):

| file | perplexity, oxinfer (CUDA) | llama.cpp | decode, CUDA / contended CPU |
|---|---|---|---|
| `:AD-IQ2_V2` (7.21 GB) | 12.7212 | 12.7361 | 99.6 / 6.5 tok/s |
| `:GSQ-RCO-7950M-IQ2_XXS_S` (7.95 GB) | 10.4469 | 10.4505 | 85.0 / 6.4 tok/s |
| `:Q4_K_M`, for scale | 7.9423 | 7.9415 | |
| AtomicChat's unedited `:Q4_K_M`, llama.cpp | | 7.9196 | |
| Meta's `:Q4_K`, llama.cpp | | 7.9442 | |

**`:Q8_0` (29.61 GB) in use** (December 27): served on an RTX PRO 6000 (96 GB) with CUDA,
nine chat requests from one client, each answered: 70 to 1,406 tokens a reply, 41 to 116 tok/s
a request (49.6 over the 1,406-token one; with prompt lookup, on by default, a request can go
past what a step's weights allow). Not compared with llama.cpp. Plain decoding of the file
went from 42.9 to 47.5 tok/s with the kernels of [A discrete card](#a-discrete-card-cuda-rtx-pro-6000).

**Not run with their weights:** `:IQ2_XXS`, `:IQ2_XS`, `:IQ2_S`, `:IQ2_M`, `:IQ3_XXS`,
`:IQ3_S`, `:IQ4_XS`, `:Q2_K`, `:Q3_K_M`, `:Q5_K_M`, `:Q6_K`, `:AD-IQ2_XXXXS` and the
four RCO builds. Their headers, sparse loads and sampled rows are checked (above), and the
merge is checked on `:Q8_0`'s rows.

## EXL3 (ExLlamaV3)

Community conversions in ExLlamaV3's trellis format (`quant_method: "exl3"`, for instance
`aktor-lab/Muse-Glimmer-1.5-30B-EXL3-4.0bpw`: 4 bits a weight with the `mul1` codebook, a
6-bit head and vision tower, 17.9 GB) load as well:

```sh
oxinfer --model aktor-lab/Muse-Glimmer-1.5-30B-EXL3-4.0bpw --image photo.jpg -p "What is this?"
```

A linear is stored as tiles of 16 x 16 weights, each a ring of bits read through a window of
16 (`<name>.trellis`), between two Hadamard transforms on blocks of 128 with a factor per
input and per output (`<name>.suh`, `<name>.svh`); `src/exl3.rs` has the layout. Every rate
(1 to 8 bits, 1.5 / 2.5 / 3.5) and the three codebooks (3INST, `mcg`, `mul1`) are read, and
dimensions padded to 128 (the head's 202048 rows are stored as 202112).

**The weights are decoded into bf16 when the model loads and then run as the bf16 release's
do**: nothing computes on the trellis yet. The model therefore takes the memory and has the
speed of the bf16 form, not those of a 4-bit one. On an RTX PRO 6000 (Blackwell, the machine
busy with other work, December 20, greedy, `parity_bench`, tok/s):

| form | prompt of 512 | prompt of 4096 | decoding |
|---|---|---|---|
| EXL3 4.0 bpw (as bf16) | 3871 | 1838 | 27.0 |
| NVFP4 | 3953 | 3807 | 78.4 |
| GGUF `Q4_K` | 4561 | 4366 | 82.6 |

It loads in 22 s. `--quant q4` or `q8` requantizes the decoded weights as it would a float
checkpoint's, which is a second rounding of weights already rounded once.

What was checked: the decoder against the definition written out with dense Hadamard matrices
and against the reference's own bit windows and tile order (`cargo test --lib exl3`);
`tools/ref_exl3.py`, an independent numpy decoder, gives the same weight for a matrix of the
release (`a_released_linear_is_the_numpy_reference`), and that weight is the bf16 release's
within the quantization (layer 0's `k_proj`: correlation 0.996, relative error 8.5%); the
model answers a question and reads an image as the GGUF does. Logits were not compared with
ExLlamaV3's, and the EXL3 drafters (`-assistant-EXL3-*`) were not tried.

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
- **The drafters on the device's plans** (December 27): shiro (Meta's GGUF, AtomicChat's
  `:Q4_K_M` with both of ggml-org's drafters, NVFP4), a DGX Spark (GGUF, NVFP4, and the
  server at 1 to 8 requests with and without the drafter) and the M3 Ultra (GGUF, INT4,
  NVFP4), the same reply as plain decoding in every run; `tests/gpu_glimmer_dflash2.rs` (the
  block plan against the host's drafts, CUDA and Metal) and the server's
  `glimmer_drafts_concurrent_chats_match_alone`; see [Speculative decoding](#speculative-decoding).
  Again on the M3 Ultra that evening with NVFP4's rows on the SIMD-group matrices and the
  drafter's plain rounds chained: the three 4-bit forms plainly and with their drafters, the
  server at 1 to 8 requests with and without them, `glimmer_check --rows`, every reply the
  same text in every configuration; `tests/metal_glimmer.rs`, the `glimmer` rows of
  `tests/metal_families.rs`, `tests/gpu_glimmer_dflash2.rs` (also the chained rounds against
  one-token passes) and `metal::decode::tests`; see [NVFP4 rows on SIMD-group
  matrices](#nvfp4-rows-on-simd-group-matrices-december-27-evening).
- **Q4_K's and the INT4 folder's rows on the SIMD-group matrices** (December 28, the M3
  Ultra): the three 4-bit forms plainly and with their drafters, the server at 1 to 8 requests
  with and without them (each request the same text in all four configurations of a form),
  `glimmer_check --rows` (the first row its run alone at every step), `oxinfer doctor` (within
  rounding: GGUF 0.00042 nats, INT4 0.00065, NVFP4 0.040, bf16 0.00001, as before), the bf16
  form on the server with and without its drafter, Qwen3-8B `Q4_K_M`'s rows; `tests/metal_glimmer.rs`, `tests/metal_glimmer_rows.rs` (new), the `glimmer` rows of
  `tests/metal_families.rs`, `tests/gpu_glimmer_dflash2.rs` and `metal::decode::tests` with
  `decode_mma_matches_single_token` (new); see [December
  28](#q4_k-and-the-int4-folder-on-simd-group-matrices-december-28).
- **NVFP4's exact MLP inputs and the INT4 folder's int8 steps** (December 27, shiro): both
  forms' replies, `oxinfer doctor` (within rounding), the server at 1 to 8 requests (each
  reply the one it gets alone), NVFP4 with its drafter (plain decoding's reply), the GGUF
  forms unchanged; `tests/cuda_glimmer.rs`, `tests/cuda_glimmer_wrong.rs`,
  `tests/cuda_glimmer_int4.rs` and `tests/cuda_glimmer_rows.rs` on an RTX 5080; see
  [A discrete card](#nvfp4s-rows-the-int4-folders-steps-the-norms-december-27-later).
- **NVFP4's attention projections on the tensor cores, the INT4 folder's launches, the DGX
  Spark again** (December 28): on shiro the NVFP4 and INT4 forms' replies, plainly and (NVFP4)
  with the drafter, the server at 1 to 8 requests (each reply the one it gets alone), `oxinfer
  doctor` for the three 4-bit forms (within rounding on every pass); on a DGX Spark the three
  forms plainly and with their drafters and the server at 1 to 8 requests with and without them,
  every drafted reply plain decoding's; `tests/cuda_glimmer.rs`, `tests/cuda_glimmer_wrong.rs`,
  `tests/cuda_glimmer_int4.rs`, `tests/cuda_glimmer_rows.rs`, `tests/gpu_glimmer_dflash2.rs`
  and `cuda::tests::nvfp4_plane_sweeps_match_rows` on an RTX 5080; see [A discrete
  card](#the-attentions-projections-on-the-tensor-cores-the-int4-folders-launches-december-28)
  and [Speed](#speed).
- **AtomicChat's Uncensored GGUFs** (shiro, an RTX PRO 6000 and its CPU): `:Q4_K_M` with
  both projectors and both drafters, `:AD-IQ2_V2`, `:GSQ-RCO-7950M-IQ2_XXS_S`, and the LoRA on
  AtomicChat's and Meta's unedited files, against llama.cpp where it applies; the other 17
  files on their headers and sampled rows only; see
  [AtomicChat's Uncensored GGUFs](#atomicchats-uncensored-ggufs).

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
- **On Metal, what the December 27 profile left**: the barriers between a layer's seven
  dependent steps (about 1.9 ms of a 24 ms pass: each matvec's ramp and tail), the 4096 x 6656
  and 6656 x 4096 Q4_K matvecs at about 500 GB/s (208 chunks of a row on 128 lanes; another
  split of a row would change its sums, and the batched kernels must keep them), NVFP4's
  two activation quantizers a layer as dispatches of their own (0.7 ms in the op-by-op
  profile; the first in the AddNorm before it was slower: the norm's one threadgroup then
  quantizes the row, see [NVFP4 rows on SIMD-group
  matrices](#nvfp4-rows-on-simd-group-matrices-december-27-evening)), the IQ2 matvecs at
  350-470 GB/s (bound by their grid lookups), the batched rows' cost of about one single-token
  matvec per additional token for every format but NVFP4, Q4_K and Q4 (on M3-class GPUs; see
  below), and the long
  contexts' f32 caches (half caches need a prompt attention over them without matrix units).
- **On Metal, the rows of the other formats on the SIMD-group matrices.** NVFP4's, Q4_K's and
  the INT4 folder's batched rows and verification of up to 8 rows are exact on them now (8
  requests at once on the server: 115, 118 and 104 tok/s). Large
  Q8_0, Q6_K and IQ4_XS projections can now use these matrices too.
  Q5_K and the other IQ types still take about one single-token
  matvec per additional token. In the December 28 measurements,
  a pass of 3 to 8 rows took about 2 steps whatever the format, the
  f32 matrices computing 8 tokens whatever the rows (an 8-row step 50 to 59 ms for 24 to 26 at
  one row), and 9 to 16 rows go on the fast matmuls as before (3.3 to 3.5 steps; the matrices
  are not faster at 16 tokens on every shape: Glimmer's 19968 x 6656 pairs 703.9 us against
  651.6). The INT4 folder stays 10 to 20% behind the GGUF of the same codes in batched rows
  (its scales and offsets are arrays of their own beside the codes; its one-token matvecs at
  470-500 GB/s, Q4_K's 630) and verifies on the fast matmuls, faster for it. NVFP4's 256-row
  keys and values keep the exact kernels (on four copies of the SIMD-groups the matrices are
  faster alone, 22.2 -> 14.9 us at 8 tokens, but beside the query projections, as they run in a
  step, they cost 0.2 to 0.5 ms a step), and its 3-row steps cost as much as 4 (48.8 ms). The
  one-token chunk of Q4_K and Q4 changed for this (see [December
  28](#q4_k-and-the-int4-folder-on-simd-group-matrices-december-28)): only an M3 Ultra measured
  the new one-token kernels; other Macs run the same arithmetic, their speed not measured. The
  matrix kernels run only where `mma_chains` finds the multiply-accumulate a fused chain, on
  M3-class GPUs; only an M3 Ultra was run. The tiny-model tests are asked for with
  `OXINFER_METAL_GLIMMER_TEST=1` until another Mac has run them.
- **Video.** The release's processor also takes video (frames in pairs through the same
  tower); only images are implemented, and a video is refused with a message.
- **`--quant` on the quantized forms** changes nothing: they are read as stored.
- **NVFP4 with several rows on CUDA**: its MLPs read their quantized inputs as exact integers
  and, from 6 tokens, its attention's projections take their integer sums from the tensor cores
  (shiro, the server at 8 requests: 237.4 / 242.4 -> 352.7 / 361.1 -> 379.0 tok/s, `:Q4_K_M`
  404.1 / 413.2; [A discrete card](#the-attentions-projections-on-the-tensor-cores-the-int4-folders-launches-december-28)).
  What is left: those projections at 8 rows cost 6.0 ms of a pass for 2.5 at one (q / k / v
  2.34, the gate 1.95, the output 1.74), the tensor-core kernel bound by its own work (the
  fragments' loads and each block's float operations, about 43 us a launch whatever the tokens
  on an RTX 5080) and by its blocks of 32 rows, too few for shiro's 188 multiprocessors on the
  4608 rows of q / k / v. Planes with scales a power of two apart (the integer sums of a block's
  planes added before one float product) would cut the float work, but round otherwise than the
  CPU's planes; not done.
- **The INT4 folder on CUDA** decodes on the int8 matvecs, q / k / v in one launch and its norms
  rounding x (56.7 -> 79.3 -> 86.5 tok/s on an RTX PRO 6000), below Meta's GGUF of the same codes
  (88.7): the x of its attention's output and of its down projections is still rounded by
  launches of their own (104 a step; the GGUF's plans fold them into the attention's combine and
  the pair's epilogue), and its blocks take two planes of x where `Q4_K` takes one (the CPU's
  kernels do so; turning the blocks into `Q4_1` would round each group's offset term to f16). The
  GGUF file is the same model and the form for a GPU; oxinfer does not turn the folder into
  `Q4_K` blocks itself, since the file's values are the folder's only to 2e-5.
- **The residual steps' two norms on CUDA** are two launches (Muse Glimmer's norm after a
  sublayer has an eps of its own, so the fused residual step's next norm does not apply):
  about 7 us of a step's 12.3 ms per residual step, 104 a step. A single block taking the
  residual step and the next norm's int8 rounding took 9.6 us, slower than the two; a launch
  on several blocks without a grid-wide barrier (each block the whole step's sums, the last
  to finish reading the old x writing the new one) gave both kernels' bits and was slower
  too, 81.1 / 81.2 tok/s for 81.5 / 81.9 (`:Q4_K_M`, [A discrete
  card](#nvfp4s-rows-the-int4-folders-steps-the-norms-december-27-later)): dropped.
- **The CPU's NVFP4 prompt speed** (13 to 15 tok/s) and the NVFP4 tower's float products.
- **The drafter is not on by default** though it doubles the GGUF and INT4 forms' speed on
  every device measured (2.3 to 2.8 times on shiro's RTX PRO 6000, 2.7 on a DGX Spark, 1.8 to
  1.9 on an M3 Ultra, where NVFP4's is now 2.06): a server's requests at once lose 0 to 7% with
  it ([The default](#the-default)); `draft=auto` turns it on. A prompt that comes while other
  requests decode still reads the features for the drafter, which it cannot use then.
- **The load line says `bf16`** for the NVFP4 and INT4 folders (the engine's word for
  "as stored").
- **AtomicChat's Uncensored GGUFs on a DGX Spark.** They were run on shiro (CUDA and its
  CPU), and `:Q4_K_M`, `:Q8_0` and `:AD-IQ2_V2` on the Mac's Metal (see
  [On a Mac](#decode-rows-and-long-contexts-december-27)). The Sparks did the header and row
  checks, but could not fetch the weights in time. Of the 20 model files, 16 were not run with
  their weights.
