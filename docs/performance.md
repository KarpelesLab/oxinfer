# Performance

For a repeatable [release comparison and CPU/CUDA agreement check](#release-comparison-and-greedy-agreement),
use the local benchmark examples and a single checkpoint.

Decode is memory-bandwidth bound: every generated token streams all dense weights once.
On an M5 Max (18 cores, ~280 GB/s measured CPU read bandwidth):

| Model | Precision | Weights per token | Decode | Decode + drafter (prose / code) | Prefill (3k prompt) |
|---|---|---|---|---|---|
| E2B-it | bf16 | 4.6 GB | ~50 tok/s (≈230 GB/s) | n/a (no E2B drafter tested) | ~280 tok/s |
| E2B-it | `--quant q8` | 2.6 GB | ~86 tok/s | | ~255 tok/s |
| E2B-it | `--quant q4` | 1.3 GB | ~130 tok/s | | |
| E4B-it | bf16 | 9.3 GB | ~28 tok/s (≈245 GB/s) | 41 / 47 tok/s | ~135 tok/s |
| E4B-it | `--quant q8` | 5.2 GB | ~45 tok/s | 66 / 82 tok/s | ~135 tok/s |
| E4B-it | `--quant q4` | 2.6 GB | ~76 tok/s | 75 / 99 tok/s | ~135 tok/s |
| Qwen3.8-27B | bf16 | 51 GB | ~5.3 tok/s (≈270 GB/s) | | ~19 tok/s |
| Qwen3.8-27B | `--quant q8` | 29 GB | ~8.8 tok/s | `--mtp`: 1.5x / 2.0x | ~19 tok/s |
| Qwen3.8-27B | `--quant q4` | 14 GB | ~16 tok/s | `--mtp`: 1.1-1.2x / 1.6x | ~20 tok/s |
| Gemma 4 26B-A4B (MoE) | bf16 | 7.6 GB | ~30 tok/s (≈230 GB/s) | | ~150 tok/s (1.8k prompt) |
| Gemma 4 26B-A4B (MoE) | `--quant q8` | 4.3 GB | ~48 tok/s | | ~140 tok/s |
| Gemma 4 26B-A4B (MoE) | `--quant q4` | 2.1 GB | ~69 tok/s | | ~136 tok/s |

For the 27B model `--mmap` is recommended: quantization then reads the checkpoint straight from
the page cache (about 3 s to quantize 27.8B parameters on 18 threads) instead of copying 55 GB
into the process first.

With the Metal backend (default on Apple Silicon) prefill runs on the GPU:

| Model | Precision | Prefill, CPU only | Prefill, Metal |
|---|---|---|---|
| E4B-it | `--quant q4` | ~97 tok/s | ~580 tok/s |
| Qwen3.8-27B | `--quant q4` | ~18 tok/s | ~96 tok/s (256-token chunks) |
| Gemma 4 26B-A4B (MoE) | bf16 / `--quant q4` | ~150 / ~136 tok/s | ~544 / ~576 tok/s (1758-token prompt) |

(616-token prompt.)

A checkpoint larger than memory streams its experts (DeepSeek V4.1 Flash IQ1_M, 231 GB, on the
M5 Max's 137 GB): a prefill chunk routes to nearly every expert of every layer, so the chunk size
and the expert cache decide how much is read from the SSD. Streamed DeepSeek V4 / V4.1 prefills
in chunks of at least 2048 tokens, and a pass that uses most of a layer's experts no longer
evicts the cache's oldest ones (a cycle over more experts than the cache holds is the worst case
of least-recently-used). A 32k-token prompt: 41.6 tok/s before the sparse attention moved to
Metal, 73-75 after, 79.4 with the cache change (300 GB read instead of 717); 126k tokens at 65.6
tok/s. See [DeepSeek V4.1](deepseek-v4.md#on-the-real-weights). A later round (engram rows
requested all at once, the router as one GEMM, and streaming keeping what an earlier run left in
the page cache): 7,666 tokens at 108 tok/s from a cold cache (85 before), 134 on a second run;
decode 8.9 -> 12.2 tok/s cold, 15.5 warm, on the CPU (a GPU that idles between short bursts runs
them at a third of its speed, so the hybrid tried lost); llama.cpp on the same file: 6.0 tok/s
decode and 22.5 tok/s prefill with its dense weights on Metal, 0.4 tok/s on the CPU alone. See
[the round](deepseek-v4.md#decode-and-prefill-against-llamacpp).

CPU decode attention (`attn.rs`). When a decode step has fewer (token, KV head) pairs than threads
(single-token steps of GQA models, one shared key-value head as in DeepSeek V4, Mistral Large 4's
MLA latent cache, short speculative verification passes), attention runs in three parallel phases
that each read a shared key / value row once for all the query heads sharing it: scores over
blocks of keys (one key load serves 8 heads), the softmax per head, then the weighted values over
column slices of the head width (a 4-head x 16-column register tile on NEON). Every (query, head)
keeps the arithmetic of the per-head loop it replaces: the same 8-lane dot products summed in the
same order, the same softmax, and outputs accumulated from zero in key order element by element.
Results are therefore bit-identical to it. That was checked on the real models: last-token logits
after prompts fed 1 or 4 tokens at a time (3067 tokens on DeepSeek V4 Flash, 3172 on Qwen3.8-Flash-Next,
855 on Qwen3-8B) compare equal byte for byte with the previous kernels. The online softmax of
llama.cpp-style MQA kernels would change the summation order, so it is not used. Interleaved
runs, greedy tokens identical to the previous build in every run (load average 18-40 from other
jobs, so +-15%):

| model, device | context | decode before | decode after |
|---|---|---|---|
| DeepSeek V4 Flash UD-Q2_K_XL, Metal (CPU attention) | 857 | 8.1-9.3 tok/s | 9.9-10.0 tok/s |
| | 4191 | 6.5-7.9 | 8.3-8.8 |
| | 16076 | 5.4-6.5 | 8.2-10.3 |
| Qwen3.8-Flash-Next UD-Q4_K_XL, CPU | 863 | 17.6-18.3 | 18.6-19.0 |
| | 4338 (QSA sparse) | 13.6 | 17.7 |
| Qwen3.8-Flash-Next, Metal (CPU decode past 2051 tokens) | 4338 | 11.0-11.2 | 11.0-15.5 |
| Qwen3-8B Q8_0, CPU (8 KV heads) | 855 | 20.1-20.3 | 19.3-20.3 |
| | 4291 | 9.0-10.5 | 9.6-12.6 |

## Decoding on the GPU

With the Metal backend, single-token decode steps also run on the GPU, the whole forward pass in
one command buffer per token (see [Platforms](platforms.md#platforms-and-accelerators) for what runs where).
Measured on an M5 Max, 256 greedy tokens after a short prompt, against the same build with
`--gpu-decode off` (GPU prefill, CPU decode; interleaved runs, load average ~5-11); the Llama,
Orpheus and 26B-A4B GPU rows are tg128 from the
[Metal decode round](#metal-decode-round-november-2026), the others from earlier builds:

| Model | Weights | CPU decode | GPU decode | llama.cpp Metal |
|---|---|---|---|---|
| Llama-3.2-1B-Instruct | GGUF Q4_K_M | 194-205 tok/s | 478 tok/s | 438 tok/s |
| Llama-3.2-1B-Instruct | GGUF Q8_0 | 148-156 tok/s | 347 tok/s | 320 tok/s |
| Orpheus 3B (text) | GGUF Q4_K_M | 87-94 tok/s | 211 tok/s | 198 tok/s |
| Orpheus 3B (`--speak`) | GGUF Q4_K_M | 99 tok/s | 191 tok/s (RTF 0.46) | |
| Qwen3.5-0.8B | GGUF Q8_0 | 179-182 tok/s | 356-361 tok/s | 282-284 tok/s |
| Qwen3.5-0.8B | `--quant q8` | 196 tok/s | 351 tok/s | |
| Qwen3.8-27B (HauhauCS) | GGUF Q4_K_P | 11.9-12.0 tok/s | 20.7-20.9 tok/s | 22.9-23.7 tok/s |
| Zawen-v0.1-35B-A3B (MoE) | GGUF Q4_K_M | 60 tok/s | 137-140 tok/s | 105-116 tok/s |
| Zawen-v0.1-35B-A3B (MoE) | GGUF Q8_0 | 47-48 tok/s | 111-114 tok/s | 85-89 tok/s |
| Zawen-v0.1-35B-A3B (MoE) | Q4 (`--save-quantized`) | 70 tok/s | 152 tok/s | |
| Gemma 4 E2B-it | Q4 (`--save-quantized`) | 134 tok/s | 201 tok/s | |
| Gemma 4 E4B-it | Q4 (`--save-quantized`) | 61 tok/s | 115 tok/s | |
| Gemma 4 26B-A4B (MoE) | GGUF Q4_0 | 63 tok/s | 149 tok/s | 123 tok/s |
| Inkling-2-Mini (MoE, looped; own engine, docs/inkling.md) | GGUF Q8_0 | 17 tok/s | 59 tok/s | 38 tok/s |
| Inkling-2-Mini | GGUF AD-Q4_K | | 62 tok/s | 41 tok/s |
| Inkling-2-Mini | release (NVFP4 experts) | | 56 tok/s | |
| Inkling-2-Mini | mlx-community 4bit | | 70 tok/s | |

Greedy decoding now chains the passes on the device (the argmax and the next input row on the
GPU, the next pass queued before the host reads a token): +2-10% over these figures, see
[Greedy decoding chained on the device](#greedy-decoding-chained-on-the-device-november-2026).

Long contexts cost attention time (the KV cache stays f32): Llama-3.2-1B Q4_K_M decodes at 297
tok/s after a 2.5k-token prompt (CPU decode 139). The first step of a model compiles its plan
(~0.1-0.2 s); a multi-token pass (the prompt) builds it ahead.

Agreement with the CPU path (`OXINFER_GPU_DECODE_CHECK=1` runs every GPU step on the CPU too and
prints the KL divergence of the two next-token distributions): on bf16 weights the two match to a
KL of ~1e-12 (Llama 3.2 1B, Qwen3 0.6B, Qwen3.5-0.8B, Gemma 3 1B, Gemma 4 E2B / E4B / 26B-A4B, a
small Qwen3.5 MoE), with long contexts and split attention included. On quantized weights the CPU
kernels quantize the activations to int8 while the GPU keeps them f32, so the paths differ by a
mean KL of 1e-4 to 6e-4 (dense) and up to 3e-3 (MoE, whose routing amplifies it); with 7 prompts
of 128 tokens on Qwen3.8-27B Q4_K_P, 6 greedy texts were identical to the CPU's and one parted at
token 26. Against llama.cpp Metal the first 64 greedy tokens were identical on every model and
prompt above but Zawen Q4_K_M prose (both parted at token 25, as they did before). Orpheus GGUF
speech made on the GPU transcribes back exactly with whisper-small.

On GPUs whose cores have matrix units ("neural accelerators": M5, A19) the prefill GEMMs and the
MoE expert layers run on them (Metal 4 tensor operations, see
[Platforms](platforms.md#platforms-and-accelerators)). Measured on an M5 Max with a ~3k-token prompt (default
1024-token chunks; best of two interleaved runs on a shared machine), against the f32 GEMM of the
same build (`OXINFER_METAL_MMA=0`):

| Model | Precision | Metal, f32 GEMM | Metal, matrix units |
|---|---|---|---|
| E2B-it | bf16 | 631 tok/s | 724 tok/s |
| E4B-it | Q4 (`--save-quantized`) | 420 tok/s | 520 tok/s |
| Qwen3.8-27B | Q4 (`--save-quantized`) | 109 tok/s | 165 tok/s |
| Qwen3.8-27B (HauhauCS GGUF) | Q4_K_P | 93 tok/s | 158 tok/s |
| Zawen-v0.1-35B-A3B (MoE) | `--quant q4 --mmap` | 165 tok/s | 353 tok/s |
| Zawen-v0.1-35B-A3B (MoE) | `--quant q8 --mmap` | 161 tok/s | 255 tok/s |
| Zawen-v0.1-35B-A3B (MoE) | Q4 (`--save-quantized`) | 168 tok/s | 379 tok/s |

The GEMMs themselves run 3-4x faster (table under Platforms); what is left of prefill time is
mostly the CPU part of the layers (Gated DeltaNet recurrence, attention, routing). Against the CPU
path the next-token distributions differ by a KL divergence of 1e-7 to 2e-5 nats on the dense
models and 1e-4 to 1e-3 on Zawen (whose top-8 routing amplifies small differences), with the same
top 10 tokens in every case; a 128-token greedy generation of the 27B GGUF with every pass on the
matrix units matched the CPU's token for token.

The matmul kernels reach the machine's bandwidth ceiling with 12 threads
(`cargo run --release --bin membench` prints the raw numbers for your machine), so decode
speed is set by bytes per token: Q8 cuts them by 1.8x and Q4 by 3.5x. Prefill is compute-bound
on an 8x8 outer-product GEMM at roughly 1.3 TFLOP/s (the kernel itself runs at ~90% of FMA peak
when operands are in L1; a 12-token tile was tried and lost to register pressure). Quantized
prefill dequantizes to f32 and uses the same kernel, so prompt processing speed is independent
of precision.

## Concurrent requests (the server)

`oxinfer serve` runs several requests on one chat model at once (`--parallel`, default 4; see
[docs/server.md](server.md#concurrent-requests)): one session (caches) per request, prompt chunks
interleaved with the other requests' decode steps (waiting prompts shortest first), and the plain
decode steps of the requests decoding at once batched into one pass. Before, a model ran one
request at a time: a second client waited for the whole first reply. Measured on the M5 Max
against llama-server (llama.cpp de30697, `-np 8 -c 81920 -ngl 99 -fa on`, continuous batching),
N streaming chat requests at once, greedy, 256 tokens each (`tools`-less harness: N threads of
`/v1/chat/completions`, aggregate = all generated tokens / wall time; TTFT from the request to
its first token; per-stream decode from the first token to the last).

**Current tables** (master 2739799, 2026-11-27: the batched dense, Gated DeltaNet, Inkling-2 and
expert steps, the session choice and the short prompt chunks below, every row exact; llama-server
in the same window, one server at a time under the bench lock). "One at a time" is the server
before concurrent requests (05a89fe's parent), from the first measurements.

**Mixed prompts** (497, 3647, 947, 7247, 1847, 5447, 1398, 2747 tokens, one each; aggregate tok/s,
TTFT p50 / p95 in seconds):

| model | N | one at a time | `parallel=8` (exact) | llama-server |
|---|---|---|---|---|
| Qwen3-8B Q8_0 | 1 | 82.5, 0.23 | 72.0, 0.22 | 60.9, 0.18 |
| | 2 | 72.6, 0.06 / 4.18 | 82.0, 0.06 / 1.67 | 70.2, 0.02 / 1.92 |
| | 4 | 59.3, 10.8 / 14.6 | 92.2, 0.53 / 4.19 | 90.5, 1.19 / 4.94 |
| | 8 | 56.3, 19.8 / 33.6 | 111.1, 0.79 / 5.73 | 142.5, 3.52 / 6.20 |
| Qwen3-8B Q4_K_M | 1 | 74.9, 0.23 | 80.9, 0.22 | 85.7, 0.21 |
| | 2 | | 77.4, 0.04 / 1.99 | 76.5, 0.02 / 2.21 |
| | 4 | 47.7, 9.88 / 17.3 | 81.9, 0.56 / 4.42 | 92.7, 1.15 / 5.13 |
| | 8 | 50.1, 17.8 / 37.1 | 98.6, 0.83 / 5.97 | 148.4, 3.61 / 6.41 |
| Gemma 4 26B-A4B Q4_0 | 1 | 133.9, 0.15 | 138.6, 0.16 | 117.6, 0.18 |
| | 2 | | 136.5, 0.02 / 0.82 | 126.7, 0.06 / 1.18 |
| | 4 | 85.9, 5.41 / 9.75 | 135.2, 0.31 / 2.62 | 139.6, 2.34 / 3.22 |
| | 8 | 88.5, 13.9 / 21.1 | 162.6, 0.46 / 3.45 | 191.9, 3.36 / 4.35 |
| Inkling-2-Mini UD-IQ3_XXS | 1 | 84.9, 0.34 | 115.1, 0.41 | 40.2, 0.80 |
| | 2 | | 75.5, 1.39 / 2.59 | 37.4, 3.10 / 6.16 |
| | 4 | | 76.6, 2.39 / 6.07 | 40.2, 14.5 / 14.7 |
| | 8 | 57.4, 18.6 / 33.1 | 93.0, 2.76 / 8.73 | 56.6, 19.8 / 20.1 |

**Decode-bound** (8 equal 137-token prompts, 256 tokens each): aggregate tok/s (per stream):

| model | N | `parallel=8` (exact) | llama-server |
|---|---|---|---|
| Qwen3-8B Q8_0 | 1 | 89.7 | 61.4 |
| | 2 | 120.0 (62.4) | 104.6 (53.5) |
| | 4 | 174.6 (44.8) | 195.3 (50.4) |
| | 8 | 187.3 (24.2) | 351.8 (46.9) |
| Qwen3-8B Q4_K_M | 1 | 85.5 | 88.8 |
| | 2 | 107.9 (56.1) | 110.3 (57.3) |
| | 4 | 137.4 (35.5) | 193.6 (50.6) |
| | 8 | 151.9 (19.5) | 351.1 (47.2) |
| Gemma 4 26B-A4B Q4_0 | 1 | 151.1 | 123.2 |
| | 2 | 179.9 (92.3) | 191.9 (100.3) |
| | 4 | 225.1 (57.9) | 261.5 (69.2) |
| | 8 | 245.0 (31.6) | 369.3 (49.2) |
| Inkling-2-Mini UD-IQ3_XXS | 1 | 91.9 | 43.1 |
| | 2 | 116.5 (63.6) | 67.7 (36.5) |
| | 4 | 142.1 (38.3) | 99.7 (27.0) |
| | 8 | 157.6 (20.8) | 131.4 (18.1) |

At one request the speculative decoding a request alone keeps (DSpark, prompt lookup, chained
passes) sets the rate; from 4 rows on the exact batched step does (Qwen3-8B Q8_0 at 8 rows 34 ms,
Q4_K_M 39; see below): llama-server's batched kernels scale further, its rows not being their
one-token steps. Gemma 4 26B-A4B decode-bound at 8 rows here (245.0) is below the 294.8 measured
when its experts' batching landed (100-token prompts there): the machine's load, not a
regression. The builds of 9384888, dde5e9b and 2739799 alternated twice on these 137-token
prompts gave N=8 276.5 / 282.0 / 288.2 tok/s and 274.0 / 271.6 / 217.8 (8-row step 27.5 / 27.3
/ 26.3 ms, then 27.8 / 27.5 / 34.6: the last run alone on a loaded GPU). The
`batch_fast=1` columns of the first measurements (fast-verification kernels from 5 rows, not
exact): Qwen3-8B Q8_0 decode-bound 8 rows 295.5, Q4_K_M 269.5, Gemma 4 316.1; mixed 8 Qwen3-8B
Q8_0 115.8, Gemma 4 183.0.

**Gated DeltaNet models** (Qwen3.5 / 3.6 / 3.8): batched like the dense models, each row's conv
and delta rule run by the one-token kernels on its session's own recurrent states (before, their
decode steps ran one after the other, in turns). Aggregate tok/s (per stream), the same harness,
`parallel=8`:

| model | prompts | N | before (in turns) | batched (exact) | llama-server |
|---|---|---|---|---|---|
| Qwen3.5-9B BF16 | decode-bound | 1 | 33.2 | 33.8 | 31.9 |
| | | 4 | 33.2 (8.5) | 107.7 (28.8) | 107.9 (28.2) |
| | | 8 | 33.5 (4.3) | 130.2 (17.1) | 190.0 (25.4) |
| | mixed | 4 | 27.8, TTFT p50 3.31 | 63.8, 3.11 | 60.1, 5.89 |
| | | 8 | 29.3, 3.50 | 79.4, 3.53 | 116.1, 5.93 |
| Qwen3.8-27B Q4_K_P | decode-bound | 1 | 17.8 | 18.5 | 21.0 |
| | | 4 | 21.1 (5.5) | 33.7 (8.9) | 47.2 (12.8) |
| | | 8 | 21.3 (2.7) | 31.2 (4.0) | 83.6 (11.4) |
| | mixed | 4 | 14.3, 9.86 | 19.6, 9.10 | 22.5, 20.1 |
| | | 8 | 15.1, 11.6 | 20.3, 7.40 | 44.7, 20.0 |

4 concurrent requests on each give the replies each gets alone on a fresh server (also
`concurrent_chats_match_alone` with Qwen3.5-0.8B, and `tests/gpu_chain.rs` on a tiny Qwen3.5 in
bf16, Q8 and Q4: rows bit for bit their one-token steps). The gap at 8 rows is the exact
multi-token matvecs' (as for Qwen3-8B below; the 27B's K-quants scale worst).

**Inkling-2-Mini UD-IQ3_XXS** (Metal, batched exactly since the steps above: one pass of the
rows, each row's attention, caches and convolution rings its own session's; a request with the
DSpark drafter hands over to plain batched steps when others decode). Decode-bound as above,
aggregate tok/s (per stream), TTFT p50; "in turns" is the same build with `max_batch=1` (the
steps one after the other, as before):

| N | in turns | batched (exact) | llama-server |
|---|---|---|---|
| 1 | 90.3 (96.9), 0.20 | 87.9 (94.6), 0.22 | 40.1 (42.5), 0.37 |
| 4 | 87.5 (24.0), 1.19 | 126.1 (35.5), 1.11 | 86.4 (23.8), 1.15 |
| 8 | 90.9 (12.1), 1.52 | 150.3 (20.5), 1.17 | 115.4 (16.1), 1.79 |

Mixed prompts (the table above): N=4 52.7 -> 54.1 tok/s, N=8 58.0 -> 64.5 (llama-server 41.2,
56.9): the 24k prompt tokens dominate, and the 2048-token prompt chunks stall the others'
decoding while they run. A batched step costs what a verification pass of as many tokens does
(`inkling2_bench -v 1,2,4,8 -b 2,4,8`: 9.2 / 14.0 / 23.5 / 44.6 ms for 1 / 2 / 4 / 8 tokens
verified, 14.4 / 22.9 / 43.9 ms for 2 / 4 / 8 rows), most of it in the routed experts, whose
reads grow with the distinct experts the rows choose (8 of 128 each: about 50 distinct for 8
rows of unrelated text; `OXINFER_INKLING_PROFILE` at 8 tokens: 19 of 36 ms in the expert
kernels against 3.3 of 9 at one token), then the dense multi-token matvecs (the LM head 0.56 ->
2.5 ms).

**Mixtures of experts** (Gemma 4 26B-A4B, Qwen3 / Qwen3.5 MoE): batched by default, exactly. A
batched step runs each row's routed experts with the one-token expert kernels' arithmetic: the
rows' gate / up pairs side by side, then every row's weighted down sums in one dispatch
(`mvx_*_bsum` / `mvxt_*_bsum`: threadgroup (row, output block), the rows of a block neighbours in
the grid, so the experts they share come from memory once). Before, their steps ran one after
the other (the multi-token plans already ran each token's experts on the one-token kernels, so
batching them was exact; they were held back on a wrong belief). Aggregate tok/s (per stream),
`parallel=8`, TTFT p50 for the mixed prompts:

| model | prompts | N | before (in turns) | batched (exact) | llama-server |
|---|---|---|---|---|---|
| Gemma 4 26B-A4B Q4_0 | decode-bound | 1 | 149.6 | 158.7 | 124.3 |
| | | 4 | 126.3 (32.2) | 266.2 (69.7) | 254.6 (67.1) |
| | | 8 | 127.5 (16.3) | 294.8 (37.9) | 357.8 (47.1) |
| | mixed | 4 | 85.1, 1.41 | 146.5, 1.00 | 135.8, 2.41 |
| | | 8 | 86.3, 2.06 | 158.3, 0.85 | 183.3, 3.49 |
| Qwen3.5-35B-A3B Q4_K_M | decode-bound | 1 | 134.5 | 134.5 | 102.9 |
| | | 4 | 121.8 (31.5) | 219.2 (58.3) | 195.9 (51.6) |
| | | 8 | 121.6 (15.6) | 247.0 (32.7) | 248.6 (32.7) |
| | mixed | 4 | 98.1, 1.26 | 155.7, 1.14 | 114.5, 2.73 |
| | | 8 | 98.0, 1.75 | 185.4, 1.15 | 170.3, 3.90 |

(Gemma's "before" from the tables above; Qwen3.5-35B-A3B's with `max_batch=1`, its steps in
turns.) A batched step of Gemma 4 26B-A4B takes 14.1 ms at 4 rows and 26.3 at 8 (one row 6.3);
Qwen3.5-35B-A3B 14.4 and 27.0 (one row 7.4). Of the alternatives measured at 8 rows on Gemma
(`OXINFER_XB`, in the tree while measuring), a dispatch per row for the sums 31 ms a step, the
pairs of every row in one dispatch 33, an expert's rows in one threadgroup (its weights read once
for them) 35: the caches already share the experts between the rows' dispatches, and fewer,
longer threadgroups lose more in parallelism than they save. Replies equal to alone on a fresh
server: Gemma 4 and Qwen3.5-35B-A3B, 4 of 4 and 8 of 8 concurrent requests (Gemma once 7 of 8,
the same request also with every step in turns, `max_batch=1`, and 8 of 8 with
`OXINFER_GPU_CHAIN=0 lookup=0`: the request alone's chained / lookup passes, not the batching;
see [docs/server.md](server.md#concurrent-requests)). `tests/gemma_moe_gpu.rs` (tiny Gemma 4 MoE:
batched rows and chains against one-token steps), `tests/gpu_chain.rs` (tiny Qwen3.5 MoE) and
`metal::tests::tiled_experts_match` (several rows' expert sums against a dispatch per row, every
format and tile geometry) print bit-identical here.

**Qwen4 on CUDA** (Qwen4-35B-A3B; December 16). Its decode steps were the last of the Qwen
family's to run in turns, on every backend: `forward_batch` declined the `qwen4exp` graph's
session state, though the CUDA plan's rows already ran its ops. They are rows of one step of
the multi-token plan now (each row its own n-gram rows, indexer keys and selections, recurrent
states and sparse attention; the matvecs in the routed model's three int8 planes read once),
bit for bit their one-token steps (`tests/cuda_qwen4.rs`; `ROWS_CHECK=1 rows_bench`: 0 of 364
tokens differ, the largest logit difference 0). One DGX Spark (GB10), the `ci` profile, a
server of our own with `--parallel 8`, short chat prompts, 160 greedy tokens each, a fresh
server per line; tok/s of all the requests together (per stream), and `rows_bench`'s ms a step:

| model | N | before (in turns) | batched (exact) | a step, before / after |
|---|---|---|---|---|
| Qwen4-35B-A3B UD-Q4_K_M | 1 | 54.0 | 57.3 | 17.4 / 17.8 ms |
| | 2 | 54.7 (27.8) | 66.9 (34.0) | 34.0 / 26.5 |
| | 4 | 47.2 (12.1) | 92.9 (24.4) | 82.1 / 36.9 |
| | 8 | 45.5 (5.9) | 112.2 (15.1) | 167.9 / 57.9 |
| GSQ-RCO `:IQ2_S` | 1 | 66.0 | 70.9 | 14.2 / 14.2 |
| | 2 | 68.0 (34.7) | 80.1 (41.0) | 28.3 / 21.9 |
| | 4 | 57.2 (14.7) | 108.8 (28.5) | 67.3 / 31.5 |
| | 8 | 54.3 (7.1) | 129.1 (17.3) | 141.8 / 50.7 |
| UD-Q4_K_M, looped at depth 3 | 1 | 32.6 | 32.4 | |
| | 2 | 31.1 (15.8) | 38.5 (19.6) | |
| | 4 | 26.8 (6.8) | 53.3 (14.0) | |
| | 8 | 25.7 (3.3) | 63.5 (8.5) | |

Every reply is the one its request gets alone, before and after (2 of 2, 4 of 4, 8 of 8 on
each line). A row past the first costs 5.2 to 5.7 ms, about one token's routed experts: each
row reads its own, and they are what a step of 8 rows is made of. Not on Metal (its
`step_rows` declines QSA's ops) nor on the CPU, not run on a discrete card (no Qwen4 file
fits the 16 GB one: [server.md](server.md#concurrent-requests-on-cuda-a-discrete-card-rtx-5080-16-gb)),
and with `mtp=1` the MTP decoder's requests still take turns:
[Qwen4](qwen4.md#concurrent-requests-on-cuda-december-16).

Before, the decode-bound runs gave the single-stream rate in aggregate with the TTFT growing by
a reply per queued request (Gemma 4 26B-A4B: 127.9 tok/s at N=8, TTFT p50 8.06 s against 0.40).
On the CPU (Qwen3-8B Q4_K_M, `device=cpu`, 64 tokens): 4 requests 34.6 tok/s, TTFT p50 1.71 s
(before 29.9, 5.16 s; llama-server `-ngl 0` 33.6, 3.21 s).

What is measured and where the gap to llama-server comes from:

- **Replies are exact.** Every batched row is its session's one-token step bit for bit (the
  exact multi-token kernels; checked on the real models: 8 concurrent Qwen3-8B Q8_0 and Q4_K_M
  requests, 4 Inkling-2 ones and 8 Gemma 4 26B-A4B / Qwen3.5-35B-A3B ones give the replies each
  gets alone on a fresh server).
  llama.cpp's batched kernels are not batch-invariant. A batched step on the exact multi-token
  matvecs (`examples/rows_bench.rs`, Qwen3-8B Q8_0, 137-token sessions; a one-token step through
  the same path 15.3 ms) takes 15.5 ms at 2 rows, 19.8 at 4 and 34.4 at 8 (before the
  per-token reduced kernels below: 15.7, 20.0, 40.2); `batch_fast=1` runs 5+ rows on the
  fast-verification kernels (21 ms at 8 rows), at the cost of exactness (logits within ~1e-4).
  `OXINFER_PF_PROFILE=1` prints a batched step's GPU time per kind of op (each op in a command
  buffer of its own): at 8 rows the matvecs are 95% of it.
- **Why the exact kernels stop scaling at 8 rows.** Each (row, token) must be the one-token
  kernel's arithmetic: the same chunk per lane, its float products in the same order, the
  SIMD-group sum and the sums of the SIMD-groups in order, so the weights' reads are shared but
  every token's x chunk is loaded by every lane holding a row (8 tokens of a 4096-wide row are
  128 KB per threadgroup), with a sum per token and row per lane in registers. The kernels are
  bound by those loads and by occupancy (`decode_mvk_bench`, 4096 x 4096 Q8_0 at 8 tokens: 92 us
  as they were, 56 with the x chunk loaded once for all tokens, which is no longer exact; 40 us
  one token). What paid: rows of one chunk a lane reduced token by token as computed
  (`MvkKind::OneF` / `OneH` / `OneP`, `mvk_one`: no 8 x rows accumulators kept; 4096 x 4096 at 8
  tokens Q8_0 92 -> 63 us, Q4_K 90 -> 78, Q4_0 80 -> 72), packed quants unpacked at each use
  (`Packed`, Q8_0 / Q4_K: long Q8_0 rows 329 -> 298 us on four rows), two row groups a
  threadgroup for the Q8_0 gate / up pair (`MvkGeo`, 385 -> 352 us). Measured slower: x staged in
  threadgroup memory for the threadgroup's rows (per token, or per SIMD-group with coalesced
  loads: 2-3x slower, the threadgroup memory cuts occupancy), x loads software-pipelined or all
  tokens' x loaded up front (registers: 2.5-25x slower), the tokens split over SIMD-groups
  sharing the weights, eight rows a lane. With the x loads gone entirely, 8 rows would still
  take about 22 ms a step: exactness keeps 8 rows above the fast kernels.
- **Then: Q4_K pairs and LM heads, and adds the compiler no longer chooses.** At 6-8 tokens the
  Q4_K gate / up pair takes two packed rows reduced token by token (12288 x 4096, 8 tokens: 622
  -> 493 us), and matrices of 32768 rows or more (the LM heads) more rows a threadgroup (151936 x
  4096 at 8 tokens: Q6_K 4874 -> 2762 us on two half rows, Q4_K 4894 -> 2975 and Q8_0 2952 ->
  2640 on four packed ones; 4096-row matrices keep fewer, they would leave the GPU short of
  threadgroups). Qwen3-8B Q4_K_M batched step (`rows_bench`, alternated with the previous build
  three times): 8 rows 42.6 -> 38.6 ms; 1, 2 and 4 rows and Q8_0 unchanged (9.4 / 12.3 / 19.8,
  14.8 / 15.4 / 19.8 / 34.2 ms). The per-token kinds now take rows of up to four chunks a lane
  (`MvkGeo::c`, the lane's chunks decoded once and kept): exact, but slower than the kinds that
  keep a sum per token and row for long rows (4096 x 12288 at 8 tokens, three chunks a lane: Q8_0
  385 against 298 us, Q4_K 394 against 304), so no table takes them; `OXINFER_MVK_KIND` can.
  Making a long row's one-token kernel take a chunk a lane on more SIMD-groups (12 for 12288
  values, 16 for 14336) keeps its one-token speed for 12288 values (Q8_0 92.7 against 94.2 us,
  Q4_K 60.1 / 60.2) and lets its multi-token kernels reduce token by token (8 tokens: Q8_0 298
  -> 259, Q4_K 304 -> 273), but Q8_0 at 4 tokens loses (171 -> 204), 14336 values on 16 groups
  lose at one token (Q4_K 64 -> 76 us), and on Qwen3-8B Q4_K_M with Q4_K rows alone it gave 8
  rows -0.6 ms for 2 rows +0.25 ms: not kept. The one-token and multi-token kernels now add each
  chunk's dot product to the lane's sum without contraction (`#pragma clang fp contract(off)` in
  `mv_acc` and the `mvk_*` bodies): the compiler fused the last product of a chunk into the sum
  where a loop's shape let it, so a kernel holding several chunks a lane matched the one-token
  kernel in some instantiations and not in others (oxinfer Q8 on one row: 7.0046625 against
  7.0046644). One-token decoding rounds differently from before by that fused add, at the same
  speed.
- **Mixtures of experts are batched exactly** (above); what is left of their gap at 8 rows is
  the dense matvecs' (attention, the dense MLP, the head) on the exact multi-token kernels.
- **Mixed prompts: the prompts are read at llama.cpp's rate; the decode steps after them are the
  gap.** The harness sends the same prompts at N = 1, 2, 4 and 8 on one server, so at N=8 the
  first four are in the sessions' caches (llama-server's slots reuse them: its log shows 1-token
  prompts for those). Our sessions lost them: a new conversation scored the few bytes every
  prompt starts with ("Request ") as a shared beginning and took a session holding another
  conversation; now a partial match counts from 256 bytes, else an empty or the least recently
  used session is taken (below). Per chunk (`OXINFER_BATCH_TRACE=1` prints a line per prompt
  chunk: its size, position, the wait for the turn and its run time), 2048 tokens run in 0.9 s at
  position 0 and 1.0-1.1 s at 2048-6144 (with the DSpark draft's feature captures), about what
  llama-server reports for the same prompts in its server (1790-1960 tok/s for the 5442- and
  7247-token prompts); chunking costs nothing measurable (one 6569-token chunk took as long as
  four), and the hand-offs between chunks are the batched decode step in between (20-60 ms).
  Of a 28.6 s N=8 run before the fix, 11.4 s were prompt chunks, 0.6 s the 14 decode steps
  between them, and 16.3 s the 252 eight-row steps after the last prompt (65 ms each on that
  loaded machine): mixing decode rows into the prompt chunks' passes (llama.cpp's mixed batches)
  could save at most the 0.6 s of steps between chunks (2%) with exact rows, which re-read the
  weights on their own kernels anyway, so it is not done; the rest of the gap is the exact
  multi-row step. Short prompt chunks (under 32 tokens: a reused conversation's last token, a
  short next turn) ran on the host path, 40-130 ms for one Qwen3-8B token; they now run on the
  GPU (one token with the draft's features on the one-token kernels, 18-25 ms; 2-31 tokens on the
  prefill plan; `OXINFER_PREFILL_GPU_SMALL=0` keeps the host path). Before / after, on a loaded
  machine (other jobs' builds), Qwen3-8B Q8_0, aggregate tok/s, TTFT p50 / p95 in seconds:

  | N | before | after | llama-server (same window) |
  |---|---|---|---|
  | 1 | 55.1, 0.24 | 73.4, 0.23 | 56.2, 0.20 |
  | 2 | 63.0, 0.08 / 2.43 | 71.4, 0.04 / 2.07 | 64.5, 0.03 / 2.17 |
  | 4 | 67.4, 2.55 / 6.80 | 79.1, 0.60 / 4.48 | 85.8, 1.22 / 5.12 |
  | 8 | 77.1, 2.38 / 10.5 | 91.0, 0.88 / 6.10 | 136.4, 3.66 / 6.51 |

  (N=1's spread is the machine's: the change does not touch a request alone with a 497-token
  prompt.)

  **Inkling-2's short prompt chunks** (Inkling-2-Mini UD-IQ3_XXS, a 512-token prompt read in
  chunks of N, ms per chunk). Up to 16 tokens a chunk is a pass of the decode plan, the cost of a
  verification pass of that size: 1, 2, 8, 16 tokens 8.0, 12.0, 35.9, 72.5 ms. It grows with
  the experts the tokens touch, not with the tokens themselves: at 16 tokens about 80 of the
  128 experts a layer, 41 of 64 ms of GPU time in the routed experts' kernels, at the
  one-token kernels' cost per expert. So routing those chunks elsewhere gains nothing.
  From 17 tokens on a chunk is a prefill pass, which had a floor of ~73 ms: 49 steps, each a
  command buffer the host waits on (~10 ms in all), and 41 ms of GPU time outside the experts
  at 17 tokens as at 64 (44 ms). Most of that was the loop's message gates. Their down
  projections (64 x 4608 floats) and the router (128 x 2304) ran on the f32 GEMM, whose grid has
  a threadgroup per 32 rows and 32 tokens (2 to 4 of them for a short chunk), with a barrier
  after each gate's down projection. The barriers are needed only on the matrix-unit GEMM, whose
  input shares one scratch, so they are now kept only there: the same arithmetic, so the same
  logits. `OXINFER_INKLING_F32MV_T=128` also runs those matrices on the matvecs for chunks of
  up to 128 tokens. That is faster still, but rounds the router otherwise and so routes some
  tokens to other experts. Over five 40-token prompts, the last logits' KL to the host's was
  2.4e-3 on average against 8.4e-4 for the GEMM, better on two prompts and worse on three (the
  host's own chunking moves them by as much: 16 against 40 tokens, 0.26 at most). So it is off
  by default. Interleaved A/B, ms per chunk:

  | chunk | before | now (default) | `OXINFER_INKLING_F32MV_T=128` |
  |---|---|---|---|
  | 17 | 75.8 | 67.5 | 56.8 |
  | 32 | 82.9 | 74.9 | 66.1 |
  | 64 | 101.2 | 94.6 | 94.3 |
  | 128 | 141.3 | 136.0 | 134.5 |

  Chunks of 256 and more are within the noise (the GEMM's grid fills the GPU there). On the
  server, a two-turn chat's 51- and 89-token turns went from 108 to 90 ms and from 122 to 107 ms
  with the matvecs. What is left at 17 tokens is the routed experts (21 ms), the dense matrices
  on the backend's matrix-unit GEMM (~16 ms: 32-token tiles, few threadgroups for 2304-3072
  outputs; a split over the rows' length would serve them, in the shared prefill kernels) and
  the host's waits for each step's routing (~10 ms).

  Smaller chunks while others decode (`decode_chunk=512`, model option; default off) change
  little: Inkling-2-Mini UD-IQ3_XXS (its 2048-token chunks read 2-3x faster than 256-token ones)
  N=8 94.3 -> 94.1 tok/s, TTFT p50 2.74 -> 1.66 s but p95 8.66 -> 9.26; N=4 76.1 -> 77.6, p50
  3.89 -> 1.30, p95 6.20 -> 6.18; Qwen3-8B Q8_0 N=8 89.0 -> 87.1, p50 0.90 -> 1.06, p95 6.17 ->
  7.68. Inkling's N=8 run has the same shape as Qwen's: 7.6 s of prompt chunks, 0.3 s of steps
  between them, 12.3 s of steps after them (246 eight-row steps of 49 ms; one row 11 ms).
- **A request alone keeps its single-request speed** (speculative decoding, chained greedy
  passes; Qwen3-8B Q8_0 alone with DSpark ~85-104 tok/s against llama-server's 61). When others
  arrive mid-reply, DSpark / prompt-lookup rounds hand over to plain batched steps at the next
  round boundary.

Not done: exact multi-token kernels as fast as the fast ones at 8 rows (see above), batched
decode of DeepSeek V4,
cross-session KV sharing
in memory (sessions share prefixes through the prompt cache on disk only), and mixing prompt
chunks and decode rows in one pass (llama.cpp's mixed batches: at most ~2% here with exact rows,
see above; with `batch_fast` the rows could ride in the prompt's GEMMs, likewise bounded by the
few steps between chunks).

On CUDA the batched steps and their numbers (an RTX 5080, Llama-3.2-1B Q4_K_M: 508 -> 1834
tok/s at 8 requests, llama-server 2951) are under [RTX 5080,
CUDA](#rtx-5080-cuda-november-2026).

### A long prompt beside replies (December 2026)

A reply being decoded while another request's long prompt was read fell to a fraction of a
token a second, on every model and device: the scheduler gave the decoding requests one batched
step between two prompt chunks, and a chunk of 2048 tokens of a mixture of experts takes
seconds (Inkling-2 Mini on a DGX Spark: 2.1 s at the start of a prompt, 3.4 s 28k tokens in,
more further on), so a reply got one token per chunk. Now the decoding requests have the model
for a share of the time while a long prompt waits (`decode_share`, default 90:
[server.md](server.md#concurrent-requests)).

Measured through `oxinfer serve` on a DGX Spark (GB10, CUDA; the machine shared with one other
job), Inkling-2 Mini as released (NVFP4 safetensors, 18.3 GB on the device), greedy, streaming
clients (`parallel=5`): replies of 1400 tokens started first, then a prompt of 29.0k tokens
2 s later. Alone the reply decodes at 32.0 tok/s and the prompt's first token comes after
42.8 s. The candidates are one build with `decode_share` 0 (the old rule), 50, 80, 90, and
`parallel=1` (one request at a time, in arrival order); the rows of several replies were not
batched in these runs (one step per reply in turn: N replies share the 32 tok/s).

One reply, then the prompt:

| | reply, tok/s over its 1400 tokens | reply's first token | prompt's first token | both done |
| --- | --- | --- | --- | --- |
| `decode_share=0` (before) | 9.6: 0.45 while the prompt was read (20 tokens in 44.8 s, one per chunk), then 13.8 beside the other reply | 1.4 s | 44.8 s | 148 s |
| `decode_share=50` | 15.6 | 1.8 s | 87.4 s | 146 s |
| `decode_share=80` | 26.1 | 1.3 s | 85.7 s | 125 s |
| `decode_share=90` (default) | 30.2 | 1.1 s | 87.0 s | 152 s |
| `parallel=1` | 32.0 | 0.4 s | 83.9 s | 141 s |

The work is the same in every row and both replies are done at about the same time; what
changes is who waits. Before, the reply that was streaming stood still for the 45 s of the
prompt (an earlier run of that row on a busy machine: 16 tokens in 83.6 s, 0.19 tok/s). With a
share the prompt's first token comes after the first reply's 1400 tokens instead (40 s later
here, less for a shorter reply), as it does when the requests run one at a time, and the
prompt's request says that it waits. (The second reply's own 1400 tokens, 29k tokens into its
context, decode at 25 tok/s alone and 13.8 beside the first.)

Four replies (started 0.5 s apart), then the prompt:

| | each reply while the prompt was read, tok/s | each reply over its 1400 tokens, tok/s | replies' first tokens | prompt's first token | all done |
| --- | --- | --- | --- | --- | --- |
| `decode_share=0` (before) | 0.37 | 5.0 to 5.2 | 1.3 to 7.8 s | 48.3 s | 280 s |
| `decode_share=50` | 4.0 | 5.3 to 5.4 | 0.4 to 6.1 s | 94.7 s | 283 s |
| `decode_share=80` | 6.2 | 6.7 to 7.1 | 1.1 to 10.3 s | 220.6 s | 280 s |
| `decode_share=90` | 6.1 | 7.8 to 8.8 | 1.3 to 23.8 s | 225.9 s | 284 s |
| `parallel=1` | 32 for the one running, the others wait | 32.1 to 32.2 | 2.9, 46.5, 90.1 and 133.8 s | 218.5 s | 276 s |

With the old rule the four replies stood still for the 48 s of the prompt (18 tokens each),
then shared the model five ways. With a share of 90 they keep the speed they have without the
prompt (8 tok/s each, a quarter of 32: the limit without batched rows) and the prompt, which
says it waits, has its first token when they are done, as it does when the requests run one
at a time; one at a time, the fourth reply's first token comes after 134 s instead of a few
seconds. So the default is 90: the requests that run keep their speed, and the one that
waits is a prompt nobody is reading yet, with a tenth of the time so that replies following
each other cannot hold it for ever. These runs predate the rule that a short request's jobs do
not wait for the share (the 11 to 24 s first tokens of the share-90 row are three short jobs
each followed by the decoders' share). With it, device checkpoints and the batched rows of
[Inkling-2 on CUDA](inkling.md#several-conversations-in-one-pass-on-cuda) (the default
build): one reply 30.2 tok/s, first token 1.7 s, the prompt's 83.4 s; four replies 9.1 to
9.3 tok/s each (7.75 while the prompt was read), first tokens 1.7 to 4.5 s, the prompt's
179.9 s, all done after 238 s; and a short request sent 10 s into the prompt's reading has
its first token after 0.57 s.

**Replies in speculative rounds.** A reply decoded in rounds that do not hand over to plain
steps (a DSpark draft on Qwen3.5 / 3.6 / 3.8 when this was measured; Mistral Large 4 and
DeepSeek V4 / V4.1 still) takes the turn for each round. The turn went to
the job with the fewest prompt tokens left, and a reply kept its prompt's count: of two
replies the one with the shorter prompt took every round. Qwen3.8-27B UD-Q4_K_M with its
default DSpark draft, CUDA on the Spark, 300 tokens (alone 12.8 to 14.4 tok/s): two requests
at once had their first tokens after 0.5 and 22.2 s; four after 0.5, 22.7 and 45.3 s, the
fourth (the longest prompt, 49 tokens against 45 to 47) with its first token at 0.2 s and
its 300th 87 s later, shown as generating all along. Rounds now go in the order they came
(`batch::tests::rounds_take_turns`), and have the replies' share beside a long prompt.
After: two at once 7.4 and 7.2 tok/s with first tokens after 1.0 and 0.5 s, four at once
3.6 to 4.2 tok/s each with first tokens after 0.3 to 1.0 s, and a reply beside a prompt of
2.8k tokens 11.5 tok/s (the prompt's first token after 25.3 s, the reply done). The total stayed
one request's (14 tok/s): rounds are not batched, and these sessions (Gated DeltaNet states)
did not hand over to plain batched steps as the truncatable ones do.

**DSpark rounds on Qwen3.5 / 3.6 / 3.8 hand over** (later on December 16). The reply takes a
checkpoint of the session where its plain steps start (the recurrent layers' states, 150 MB
for Qwen3.8-27B), and the conversation's next prompt goes back to it and reads the reply
again for the draft's features, as Inkling-2's does
([server.md](server.md#concurrent-requests)). The same model, draft, device and requests
(`oxinfer serve`, `parallel=8`, no prompt cache, N streamed chat requests at once, greedy,
300 tokens each, prompts of 56 to 60 tokens; each request alone first, then 1, 2, 4 and 8 at
once; tok/s from a reply's first token to its last, the total from the requests' start to the
last token):

| requests at once | before: in all | each | first tokens | after: in all | each | first tokens | without a draft, in all |
|---|---|---|---|---|---|---|---|
| 1 | 13.1 | 13.2 (alone: 13.3 to 15.6) | 0.3 s | 15.1 | 15.3 (alone: 13.5 to 17.1) | 0.2 s | 14.0 (alone: 13.6 to 13.8) |
| 2 | 14.3 | 7.8, 7.2 | 0.2, 0.5 s | 21.3 | 10.9, 10.8 | 0.3, 0.7 s | 21.5 |
| 4 | 14.9 | 3.7 to 5.1 | 0.2 to 1.1 s | 38.1 | 9.6 to 9.9 | 0.2 to 1.4 s | 38.9 |
| 8 | 14.8 | 1.9 to 2.1 | 0.3 to 2.4 s | 61.6 | 7.8 to 8.2 | 0.2 to 2.7 s | 64.2 |

Beside others a request now has the speed it has on the server without a draft (the last
column: `draft=none`, the same batched rows), and three more runs of 8 on a new server gave
59.2, 65.1 and 65.0 tok/s in all. The next turn of each conversation, sent alone, drafts
again: 13.8 to 23.8 tok/s after a reply decoded beside others (13.6 to 22.2 after one decoded
alone), its first token after 0.6 to 0.9 s (once 1.4 s) instead of 0.2 to 0.3 s, the 300
tokens of the reply being read again. The replies: on this device a reply is not the same
from one run to the next with the draft's fast verification passes (the request sent again
alone gave another text, before and after), and without a draft a batched row parts from the
chained one-token steps of a request alone at some point of 300 tokens for 7 requests of 8
(after 170 to 1100 characters; the rows themselves are the same at 2, 4 and 8). With the
draft, the replies at once are the rows of the server without one: 2 of 2, 4 of 4 and 6 of 8,
and 6 of 8 in each of the three runs on a new server, the two others being the request that
arrived first (a few rounds before the others came) and one request that parts from its row
at the same character every time, for a reason not found. On the CPU and on the device with
tiny models the tokens are plain decoding's and the draft's state after the next prompt is
that of a decoder that read the reply as a prompt, bit for bit
(`qwen::tiny::tests::dspark_plain_turns_keep_the_plain_tokens`, `tests/cuda_plain_turn.rs`,
`qwen_drafts_concurrent_chats_match_alone` through the server).

**An MTP head** (`mtp=1`) kept its rounds beside other requests; they now hand over to plain
batched steps ([server.md](server.md#concurrent-requests)). Qwen3.5-9B (safetensors) with
`mtp=1`, CUDA on the Spark, 300 greedy tokens, 22.3 tok/s alone: two at once 11.2 and 11.7
tok/s -> 13.8 each (22.9 -> 27.5 in all), four at once 5.6 to 6.1 -> 12.9 to 13.0 each (23.0
-> 51.8 in all); the four replies are the ones each request gets alone, before and after.
A Qwen4 session could not go back to a plain reply's start, so its conversation was decoded
with plain steps from then on; it now takes a checkpoint there too (its recurrent states and
n-gram conv state). Qwen4-35B-A3B UD-Q4_K_M with `mtp=1`, CUDA on the Spark, 300 greedy
tokens, alone 55.5 to 67.2 tok/s: the next turn of a conversation whose first reply ran
beside 1 or 3 others, sent alone, 55.3 to 55.9 tok/s (plain steps) -> 57.1 to 71.5, its first
token after 0.29 to 0.35 s -> 0.23 to 0.26 s; the requests at once are as before (68.4 ->
67.9 tok/s in all at two, 96.9 -> 96.8 at four, every reply the one its request gets alone).
That next turn reads the reply as a prompt, and its own reply, which was the one alone
before (6 of 6), is another now (6 of 6, from the 30th to the 362nd character on: the
prompt's passes round differently from decode steps on this model). (Since Qwen4's sessions
take checkpoints of their prompts, December 17, that next turn is the one of a server that
reads the conversation first, 6 of 6:
[below](#qwen4-sessions-go-back-to-checkpoints-december-17).) Qwen3.5-9B with `mtp=1`
measured again with these changes: 27.4 tok/s in all at two, 50.3 at four, every reply and
every next turn the one alone (7 of 7 and 7 of 7).

### CUDA on a DGX Spark: the families at 1, 2, 4 and 8 requests (December 16)

Through the server, tok/s of all requests together at 1 / 2 / 4 / 8 greedy requests at once
(the table with each request's rate, first tokens and whether a reply is the request's alone:
[server.md](server.md#concurrent-requests-on-cuda-the-families-on-a-dgx-spark)):

| | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| Gemma 3 1B (bf16) | 102.6 | 186.7 | 324.3 | 526.7 |
| Qwen3.5-0.8B (bf16) | 137.1 | 240.0 | 358.1 | 570.3 |
| Gemma 4 26B-A4B Q4_0 | 64.0 | 90.2 | 103.4 | 124.6 |
| Qwen3.6-35B-A3B `quant=q4` | 82.2 | 107.6 | 121.5 | 140.9 |
| Qwen4-35B-A3B UD-Q4_K_M (51.6 / 69.6 / 96.1 / 114.4 before its steps were graphs) | 55.2 | 80.0 | 108.9 | 123.4 |
| the same, looped at depth 3 | 31.1 | 47.6 | 64.5 | 74.4 |
| Inkling-2-Mini, the release (34.0 / 41.1 / 42.2 / 42.0 before) | 33.7 | 51.0 | 67.0 | 78.7 |
| Inkling-2-Mini UD-IQ3_XXS (44.7 / 60.6 / 65.7 / 65.5 before) | 44.2 | 60.9 | 73.0 | 75.1 |
| Qwen3.8-27B UD-Q4_K_M, `draft=none` (fast rows, the default there) | 13.4 | 21.1 | 36.2 | 58.5 |
| the same, `batch_fast=0` (exact rows) | 14.0 | 16.9 | 18.9 | 19.7 |

Every family ran its steps as rows (`OXINFER_BATCH_TRACE=1`: none declined). What changed in
the kernels that day: [inkling.md](inkling.md#where-a-pass-of-rows-spent-its-time-and-what-changed-december-16)
(a pass of rows reads a matrix once, its state ops are one launch, an expert is read once for
the rows that chose it: 178.7 -> 76.2 ms for a step of 8 rows on the release) and
[qwen4.md](qwen4.md#a-batched-step-per-op-and-as-a-graph-december-16-later) (a decode plan's
batched step is a CUDA graph and its Gated DeltaNet ops one launch: 60.1 -> 53.4 ms at 8
rows, 27.0 -> 23.0 at 2). Not run: a dense Gemma 4, GLM. Qwen3 MoE, which did not load then, is
in [Qwen3 MoE](qwen.md#qwen3-moe-qwen3-30b-a3b-qwen3-235b-a22b-qwen3-coder-30b-a3b) (December 22).

### CUDA on a discrete card: 1, 2, 4 and 8 requests on an RTX 5080 (December 17)

The same through the server on an RTX 5080 (16 GB; Threadripper 9970X, shared and loaded:
load averages 100 to 150), with the models that fit, tok/s of all requests together (each
request's rate, first tokens, the switches and what is left:
[server.md](server.md#concurrent-requests-on-cuda-a-discrete-card-rtx-5080-16-gb)):

| | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| Llama-3.2-1B Q4_K_M | 635.9 | 1014.8 | 1471.8 | 2015.6 |
| Qwen3.5-0.8B (bf16) (300 / 366 / 477 / 552 to 588 before) | 340.9 | 503.8 | 718.5 | 790.2 |
| Qwen3.5-4B (bf16), `mtp=1` (- / 107.7 / 148.4 / 162.0 before) | 109.2 | 135.2 | 205.5 | 268.3 |
| Inkling-2-Mini UD-IQ2_XXS (11.8 to 104.6 / 11.7 / 35.4 / 19.7 before) | 101.6 | 143.9 | 164.3 | 159.3 |

Every reply is the one its request gets alone, before and after. Two things were wrong there
that the Spark's unified memory hides. A batched step of a model with Gated DeltaNet layers
copied every row's recurrent states to the host after its kernels, with the device idle (6.8
of 13.4 ms at 8 rows of Qwen3.5-0.8B); the copies now run under the step's later layers
(`OXINFER_CUDA_ROWS_STATES=0`: as before). And an Inkling-2 session keeps about 1 GB of the
card: past the fourth, sessions ran on the CPU for good and dragged every step batched with
them; requests now share the places the card has (idle sessions' states move to the host,
and a request waits for a place when running ones hold them all, so 8 requests run four at a
time). Qwen4 was not run (no file fits 16 GB).

A second round the same day (the machine at load averages of 13 to 30, "before" the same
build with the change switched off, in the same hour; the ranges are runs):

| | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| Qwen3.5-0.8B (bf16), the states kept on the card | 333 to 360 | 495 to 549 | 706 to 814 | 864.0 to 877.5 |
| before (`OXINFER_CUDA_STATES_KEPT=0`) | 331 to 375 | 501 to 566 | 704 to 712 | 803.8 to 823.6 |
| Inkling-2-Mini UD-IQ2_XXS, sessions that start small | 96.5 to 97.1 | 134.5 to 135.2 | 155.2 to 163.8 | 185.2 to 197.3 |
| before (`OXINFER_INKLING_SESS_MIN=4096`) | | 134.9 | 146.5 | 146.3 |
| Qwen3.5-4B Q3_K_M (GGUF), int8 matvecs and sweeps | 232.7 | 369.0 | 542.3 | 401.5 to 443.3 |
| before (`OXINFER_CUDA_MVQ_REST=0 OXINFER_CUDA_MVQ_MORE=0`) | 164.2 | 204.8 | 240.8 | 192.4 to 240.8 |

The recurrent states of a batched step now stay in the sessions' device buffers and come
down when the host reads them (a step of 8 rows of Qwen3.5-0.8B 8.5 -> 7.1 to 8.0 ms;
Qwen3.5-4B, bound by its kernels, unchanged: 226.7 to 260.5 tok/s in all at 8 against 234.1
to 245.9). An Inkling-2 session's buffers start at 288 MB instead of 1025 and grow with the
conversation, so eight requests run together and sixteen at 180.1 tok/s in all for 150.1. And
the formats that were on the f32 matvecs here (Q5_K, IQ4_XS, IQ4_NL, Q4_0, Q3_K, Q2_K, IQ3,
IQ2, IQ1) take the int8 matvecs and their multi-token sweeps as on unified memory: a step
of 8 rows of Qwen3.5-4B Q3_K_M 26.2 to 27.1 -> 8.7 to 9.0 ms, one token 5.7 -> 4.0, rows the
bits of one-token steps either way. The f32 sweep (`mvft`) gained nothing here and stays for
unified memory. Each of these, its table of formats and what it gives up:
[server.md](server.md#concurrent-requests-on-cuda-a-discrete-card-rtx-5080-16-gb).

A third round the same day ([server.md](server.md#a-third-round-what-the-second-left)): the
formats not measured in the second (IQ4_NL, Q2_K, IQ3_S / XS / XXS, IQ2_M / S / XS / XXS,
IQ1_M / S; Llama-3.2-1B files) step in 1.00 to 1.32 ms alone and 2.47 to 2.78 ms at 8 rows
on the int8 matvecs against 1.76 to 1.90 and 8.92 to 11.55 on the f32 ones, 0 of 196
tokens differing in each. The steps of 50 to 650 ms at 8 requests were the server's
allocator asking for huge pages for each step's logits (7.9 MB at 8 rows of Qwen3.5),
which waited for memory compaction: 49 of 3,214 steps of 20 ms or more before, 0 of 6,421
now, 951 to 1032 tok/s in all for 780 to 959 (Qwen3.5-0.8B, 8 requests of 1000 tokens).
The verification prior of speculative decoding on a discrete card is measured again
(Qwen3-8B Q4_K_M and Q5_K_M with its DSpark draft): 1.06 to 1.76 plain steps for 2 to 8
tokens where the table said 1.39 to 2.38. And an Inkling-2 request takes a place on the
card only where its session can grow to the reply it may write: 16 conversations with
replies of 1500 tokens, two turns, are done in 300 s (157.5 tok/s in all, 32.2 to 59.6
each) where they took 975 s (22 replies finished on the CPU, the first turn at 1.9 tok/s
each).

A fourth round, December 17 ([server.md](server.md#a-fourth-round-what-the-third-left)).
The rounds of a speculative reply can stall as the batched steps did (Qwen3-8B Q4_K_M
with its DSpark draft: 2 of 452 rounds at 79 and 202 ms for a median of 21 in one hinted
run of five; 0 of 1,356 without the hint) and leave the hint out now; the hint
itself is taken back where its first write waits (restoring a conversation of 0.67 GB
took 9.6 to 165.8 s with it on fragmented memory, 0.3 s without). Inkling-2 Mini promises
the card's room a step of 512 tokens at a time and has a request wait between two passes
for the rest: 8 requests without `max_tokens` whose replies reach 4096 tokens, 166.3 tok/s
in all for 158.8 and a first token after 1.6 s for 103 (median), with pauses of up to 28 s
in a reply; 16 of them 167.6 for 148.5 (391 s for 441); with replies of a few hundred
tokens 168.4 for 147.2 at 8 and 179.2 for 152.9 at 16; four prompts of 1.6k to 6.4k tokens
beside four such replies 138.2 for 68.5, none read on the CPU (three before). Qwen3.5-4B
with 8 prompts of 15k tokens on a card filled by idle sessions' KV copies: all on the
device in 112 s, where three ran on the CPU at 14.5 to 15.4 tok/s and the run took 811 s.
Verification on a model of routed experts that fits the card (Inkling-2 Mini with its
DSpark draft): 1.39 to 3.36 plain steps for 2 to 8 tokens against the dense table's 1.06
to 1.76.

One reply of 1400 tokens, then a long prompt a second later
([above](#a-long-prompt-beside-replies-december-2026)), on this card:

| | reply, tok/s | prompt's first token | both done |
| --- | --- | --- | --- |
| Inkling-2 Mini UD-IQ2_XXS, prompt of 19.4k tokens: `decode_share=0` | 36.1: 1.04 while the prompt was read (14 tokens in 13.4 s), then beside the other reply | 13.4 s | 40.1 s |
| `decode_share=90` (default) | 88.2 (its reply ended at 1068 tokens, before the prompt was read) | 23.4 s | 41.6 s |
| alone | 95.0 | 13.5 to 18.7 s | |
| Qwen3.5-4B (bf16, `mtp=1`), prompt of 15.3k tokens: `decode_share=0` | 29.5: 0.56 while the prompt was read (14 tokens in 25.1 s) | 25.1 s | 49.1 s |
| `decode_share=90` (default) | 73.0 | 36.9 s | 55.8 s |
| alone | 99.8 | 18.7 to 21.5 s | |

The rule does on the card what it does on the Spark: the reply keeps 73 to 93% of its rate
and the prompt's first token comes 10 to 12 s later. (Before the caches grew a layer at a
time, the 19.4k-token prompt ended on the CPU beside the reply, for want of 1.6 GB during
the growth: 5.5 and 5.3 tok/s for the two from then on.) Short turns on long conversations
with the device's checkpoints on and off: [inkling.md](inkling.md#checkpoints-on-the-cuda-device).

**Since December 17 the 27B's rows are exact and faster than the fast rows were**
([the round](#dgx-spark-cuda-exact-rows-december-17)): 13.8 / 25.4 / 45.4 / 78.7 tok/s in all
at 1 / 2 / 4 / 8 requests of UD-Q4_K_M over 300 tokens (13.6 / 21.0 / 37.7 / 63.9 on the fast
rows that day), every reply the one its request gets alone; UD-Q3_K_XL 16.0 / 29.8 / 51.8 /
88.1 (15.5 / 19.0 / 34.3 / 59.3).

## Reply text on the host (December 21)

The text a reply streams (`TextStream::delta`) was the decoding of the whole reply again at
every token: quadratic in the reply's length, 1 to 2 ms a token on the host past 16k tokens,
beside the model's own step. The stream now keeps the text of the tokens it decoded and decodes
only the new token with the 16 before it, appended when that window's text is both the end of
the text so far and the start of the new decoding; otherwise (a character split at the window's
start, a decoder that changed earlier text) it decodes the whole as before. The text is the same
at every length (`extended_decoding_is_whole_decoding` checks it for byte-level, byte-fallback
and Metaspace tokenizers along random ids, invalid UTF-8 included).

Threadripper 9970X (shared, load average 8 to 21), Gemma 4's 262k-token tokenizer (Replace,
ByteFallback, Fuse decoder), the text of `src/engine.rs` as the reply, `cargo test --release
--lib text_stream_timing -- --ignored --nocapture` with `OXINFER_TOKENIZER_JSON` set; medians
of three interleaved runs, the whole reply's time:

| reply | before | after |
|---|---|---|
| 1,024 tokens | 69.0 ms | 5.3 ms |
| 4,096 tokens | 970 ms | 36.3 ms |
| 16,384 tokens | 16.5 s | 0.35 s |

What remains (about 20 us a token at 16k) is the pass over the reply's ids that picks the
visible ones.

## KV cache room (December 22)

A session's KV caches (`LayerCache`, every engine that uses it: Qwen / Llama, Gemma, Nemotron,
Mistral 5, Qwen4-Exp...) took room for the next power of two of the positions a prompt brought
(`LayerCache::reserve`), and decoding past it doubled them (`Vec`'s growth); the CUDA copies of
the caches took as many positions (`CudaPlan::sync_kv`: the host's room, at least the next power
of two), in device memory allocated zeroed, so all of it held. A 33,000-token prompt held 65,536
positions on the card: up to twice the memory in use. Both now take `model::kv_grow`'s: an eighth
more than the positions needed (the decode steps after a prompt do not move the caches), at
least a quarter more than the room they had when they grow (a logarithmic number of moves), in
multiples of 256, as the Metal copies already did (need + 1/8, `grow_mirror`). The host's
growth during decoding is no longer hinted for huge pages (its first writes are a decode step's;
`huge_alloc::hinted`). `Session::cache_bytes` (the session pool's budget for idle sessions,
`prompt_share`) counts the host's room and the device's copy, and drops with them.

RTX 5080 (16 GB, shared machine), Llama-3.2-1B-Instruct Q4_K_M (64 KiB of f32 keys and values a
position), `oxinfer -m <gguf> --no-system --max-tokens 64 --no-draft --prompt-cache none` with
`OXINFER_CUDA_DECODE_TRACE=1` (its `KV copies for N positions` line), prompts of exactly these
lengths on stdin:

| prompt | device KV copies before | after | host peak RSS before / after |
|---|---|---|---|
| 4,100 tokens | 8,192 positions, 537 MB | 4,864, 319 MB (-41%) | 1.42 / 1.42 GB |
| 16,500 tokens | 32,768, 2,148 MB | 18,688, 1,225 MB (-43%) | 2.21 / 2.21 GB |
| 33,000 tokens | 65,536, 4,295 MB | 37,376, 2,450 MB (-43%) | 3.27 / 3.27 GB |

(The host's room past what it wrote is address space Linux does not back until it is written:
the peak RSS does not change, `cache_bytes` does: 8.6 -> 4.9 GB at 33,000 tokens.) The same
text at every length, and for a 52-token prompt followed by 2,926 greedy tokens, whose copies
grew 9 times (256 to 3,072 positions) instead of 6 (to 4,096): 851.7 / 858.3 tok/s (new / old,
medians of five interleaved runs, within their spread of 840 to 868). `model::room_tests`
checks the rule and the moves; `cuda_kv_room`, `cuda_kv_room_models`, `cuda_kv_room_draft`,
`cuda_chain`, `cuda_rows_split`, `cuda_plan_room`, `cuda_host_fallback` and `gpu_gemma_renew`
pass. Not measured: the Metal path (its copies already grew so; only its host caches change).

A cache's room stops at the model's context length (`LayerCache::set_limit`, set by the Gemma
engine's sessions from `max_position_embeddings`; the CUDA copies take the host caches' limit,
the Metal copies too): the eighth `kv_grow` adds reserved up to 12% past it (a 131,072-position
prompt took room for 147,712). Positions pushed past the limit still grow the cache, as before.
`model::room_tests::room_stops_at_the_context_length` checks it.

The Qwen engine's sessions (Qwen2 / 2.5 / 3 / 3.5 and their VL models, Llama, Granite, MiniMax,
LFM3, MiniCPM5) take the same limit from `max_position_embeddings`, or from what a RoPE scaling
with a `factor` stretches its original context to where that is more (Qwen3's YaRN as its card
sets it: 32,768 x 4 = 131,072 against 40,960; Llama 3.1's llama3 scaling gives 65,536, less than
its 131,072); Mistral 5 from its `max_position_embeddings`, Nemotron-H's attention caches from
theirs. A GGUF file's `<arch>.context_length` (the context llama.cpp records as trained) stands
for `max_position_embeddings` for the Gemma, Qwen and Nemotron-H engines. A configuration that
gives none leaves the room unbounded, as before; a limit that is too small only costs a move of
the cache when a session goes past it. `config::tests::qwen_context_length`,
`qwen::tiny::tests::kv_room_stops_at_the_context_length` and
`nemotron::tests::gguf_files_are_the_checkpoint` check it.

## Sliding-window rings on the device (December 22)

The device copies of the Gemma engine's sliding-window caches (Gemma 3, Gemma 4, CellGemma,
Muse Glimmer) are rings of the window and 1,024 positions more (2,048 on CUDA for a model with
routed experts, whose prompt chunks are that long); the host caches keep every position, so going
back anywhere, the prompt cache, snapshots, drafts and batched rows are unchanged
(docs/sessions.md, "Sliding-window layers keep every position"). `OXINFER_KV_RING=0` gives the
copies of every position again (the "before" columns below).

RTX 5080 (16 GB, shared machine), Gemma 4 E4B-it Q4_K_M (20 sliding caches with a window of 512,
4 full ones), `oxinfer -m <gguf> --no-system --max-tokens 64 --no-draft --prompt-cache none`
with `OXINFER_CUDA_DECODE_TRACE=1` (its last `KV copies for N positions` line), documentation
text on stdin:

| prompt | device KV copies before | with rings | prefill tok/s before / after | decode tok/s before / after |
|---|---|---|---|---|
| 9,531 tokens | 1,233 MB | 478 MB (-61%) | 2,951 / 3,367 (medians of 3, interleaved) | 119 / 114 |
| 38,730 tokens | 5,021 MB | 1,560 MB (-69%) | 3,486 / 3,366 (means of 2) | 60 / 66 |

Mac Studio M3 Ultra (Metal), Gemma 4 26B-A4B-it Q4_0 (25 sliding caches, window 1,024; its
prompt plan's chunks of 2,048 tokens make rings of 3,072 positions, held as 6,144 rows: Metal's
rings keep each row twice so that the tiled attention kernels read any window as consecutive
rows), the same command with `OXINFER_METAL_TRACE=1` (its `KV copies of N MB` line):

| prompt | device KV copies before | with rings | prefill tok/s before / after | decode tok/s before / after |
|---|---|---|---|---|
| 9,535 tokens | 4,620 MB | 2,820 MB (-39%) | 1,904 / 2,171, 1,921 / 2,186 | 107 / 107 |
| 38,734 tokens | 17,930 MB | 4,030 MB (-78%) | 1,214 / 1,564 | 82 / 81 |

(The Metal prompts were faster with rings in these runs, not investigated further: the copies
that grow the buffers are smaller.) The same text with and without rings in every run. `tests/gpu_gemma_ring.rs` cuts a long session of
a tiny Gemma 4 with KV-sharing layers back past what its rings hold (rings of 80 rows), and within
them, after prompts, greedy steps and a device chain of 300 passes, and checks the logits after
it bit for bit against a new session and against copies of every position (CUDA and Metal;
breaking the copy-up after a cut back fails it on both). `cuda_kv_room`, `cuda_kv_room_models`,
`cuda_kv_room_draft`, `cuda_chain`, `cuda_rows_split`, `cuda_plan_room`, `cuda_host_fallback`,
`gpu_gemma_renew` pass on the RTX 5080; `gpu_gemma_renew`, `gemma_moe_gpu`, `gpu_chain` and
`metal_families` on the Mac.

The test runs each case with the device's copies as f32 rows and as half rows (`gpu_kv=f16`),
and also checks steps whose rows straddle a wrap: verification passes of 7 tokens across
positions 160, 240 and 320, each row the logits of a twin session's one-token steps, and 100
batched steps of three sessions (`forward_batch`) through the same wraps, each row its session's
one-token step, all bit for bit between rings and copies of every position. Metal keeps half
caches only on GPUs with matrix units (their prefill plans attend over half rows on them);
`OXINFER_GPU_KV_ANY=1` keeps them on others too, for such tests, the prompts then running without
a prefill plan. On the M3 Ultra (no matrix units) the half rows' logits differ from the f32
rows' (so the half kernels ran) and every check passes: nothing to fix. On the RTX 5080 (CUDA)
every check passes too, Bf16 and Q8, each of the 100 batched steps of a case a step of three
rows of one device plan (800 in the run). CUDA had no half copies then (`gpu_kv` was Metal's):
its `gpu_kv=f16` pass was the f32 one again (the same logits and the same 2,424,832 bytes of
rings for a 381-position session). Since [Half KV copies on CUDA](#half-kv-copies-on-cuda-december-22)
the test makes the Metal check on CUDA too: the half rows' logits differ from the f32 rows', every
check passes within each, and the half rings take 1,212,416 bytes.

## Half KV copies on CUDA (December 22)

The CUDA plans' device copies of the attention caches (the session's arena, `CudaPlan::sync_kv`)
were f32 rows whatever `gpu_kv` said (the setting was Metal's). They now hold half-precision rows
by default, as Metal's (with matrix units) and llama.cpp's f16 cache: `gpu_kv=f16` (default);
`gpu_kv=f32`, `--gpu-kv f32` or `OXINFER_GPU_KV=f32` for the f32 rows of before. f32 rows also
with `gpu_exact` (`gpu::exact_attention`), and for the caches QSA reads (Qwen4-Exp's), as on Metal
(`cuda_decode::kv_half_caches`). Inkling-2's and LookAtMyQuant's CUDA engines keep their own
caches, unchanged.

- **Writes.** The RoPE kernels (`dqk_rope`, `dqk_rope_t`, `dqk_rope_r`: one token, a step's
  tokens, batched rows) round each key and value to nearest, clamped to half's finite range (as
  Metal's `kv_store`), as they write the cache (`DQP::kvh`). The rows that go down to the host are
  the f32 ones as before (prefill steps, chains, rows): the host's caches hold what they held, and
  nothing is converted on the way down.
- **Reads.** `dattnh_*`, `dattnth_*`, `dattnrh_*` (one token, a step's tokens, batched rows; the
  greedy and sampled chains, the CUDA graphs and verification / MTP steps run them) widen the half
  rows exactly, 8 key values a load and a lane's values at once. The prefill plans' tensor-core
  kernels took f32 rows and rounded them into f16 tiles; `dfattnh_D` / `dfattnxh_D` copy the half
  rows into the tiles as they are, `dfattn2h_D` by `cp.async` into two tile buffers taken in turn
  (no f32 staging buffer, no rounding pass). Each half kernel gives its f32 kernel's bits over f32
  rows holding the same half values (`cuda::tests::half_cache_attention_matches_f32_rows_of_its_values`:
  head dimensions 64 to 512, every grouping, split over chunks and not, windows, a ring, a step's
  tokens): prompt attention over the cache is the same arithmetic as before (its tiles were f16
  already), and decode attention differs from the f32 rows' by the rounding of the keys and values
  alone.
- **Uploads** (a session's first device step, a cut back past a ring, a copy freed for another
  session and made again) round the host's f32 rows on the host as the kernels do (`kv_to_half`,
  by all threads), so a session copied up holds the bits a session that ran the steps wrote; a half
  host cache goes up as it is (since [Half host caches](#half-host-caches-beside-half-device-copies-december-22),
  the default). The plans' layout key holds the half flags, so plans that decide differently keep
  copies of their own.

Within either setting the contracts hold: batched rows, chains and multi-token passes give the
one-token steps' bits (`tests/gpu_gemma_ring.rs` with rings wrapping inside a step, a 300-pass
chain, cut backs; `cuda_chain`, `cuda_rows_split`, `cuda_qwen4`, `cuda_states_kept`, `cuda_mtp`,
`cuda_plain_turn`, `cargo test --release --lib cuda::` pass with the half rows), and `gpu_exact`
plans keep f32 rows.

**Memory.** Qwen3-8B (36 layers of 8 KV heads of 128: 288 KiB of f32 keys and values a
position), the `KV copies for N positions` line of `OXINFER_CUDA_DECODE_TRACE=1`, one session:

| prompt | positions of room | f32 rows | half rows |
|---|---|---|---|
| 16,384 tokens | 18,688 | 5,511 MB | 2,756 MB |
| 32,768 tokens | 37,120 | 10,947 MB | 5,474 MB |

**Speed.** Qwen3-8B Q4_K_M, `parity_bench MODEL ... gpu_kv=f32|f16 lookup=0 draft=none mtp=0`,
the two settings run by run alternated, tok/s (medians of the repetitions; one figure per run).
RTX 5080 (16 GB, 1.9 GB of it held by other processes; a shared machine at load averages 38-80):

| | f32 rows | half rows |
|---|---|---|
| pp512 (`reps=5`, 3 runs) | 7416, 7437, 7359 | 7480, 7198, 7479 |
| tg128 after a short prompt (`reps=5`, 2 runs) | 150.7, 150.6 | 153.0, 153.1 |
| tg64 after 16,384 tokens (`depth=16384 reps=3`, 2 runs) | 62.5, 59.0 | 76.2, 66.9 |
| tg64 after 32,768 tokens (`depth=32768`) | does not fit: see below | 49.0 (best 59.7) |
| pp32768 (`reps=2`, best / median) | 303 / 192, partly on the host | 1506 / 1466 |

The f32 copies of a 32,768-token session (10.9 GB) do not fit beside the 5 GB of weights on the
16 GB card: the prompt's copy was made, freed for room and copied up again chunk after chunk, and
then the request went on the host (`no memory for the copy of the session's KV caches (8928 MB for
31744 positions)`); the decode run had not finished its prompt after 240 s. The half copies fit.

DGX Spark (GB10, unified memory; the live cluster server and another agent's build on the CPU
beside, load averages 3-5), the same commands, `reps=3` and `depth=32768 reps=2`, 2 runs each:

| | f32 rows | half rows |
|---|---|---|
| pp512 | 2778, 3081 | 3180, 3196 |
| tg128 after a short prompt | 48.0, 50.3 | 50.6, 50.7 |
| tg64 after 32,768 tokens | 11.6, 11.6 | 20.6, 20.6 |

(Making the 32k copy, zeroed: 322-361 ms as f32 rows, 166-237 ms as half rows.) At 32k a GB10
step reads 9.4 GB of f32 keys and values against 4.7 of the weights: 1.78x the steps with half
rows. Decode attention is still far from the bandwidth there (the f32 rows' 9.4 GB a step would
take 34 ms at 273 GB/s; the steps take 86 ms): see [Decode attention at long contexts on
CUDA](#decode-attention-at-long-contexts-on-cuda-december-22).

**Accuracy.** `examples/kv_half_check MODEL TEXT P 256 --gpu` (new: both runs on the GPU backend,
the device copies as f32 and as half rows; the text `docs/performance.md`, `docs/qwen.md` and
`docs/sessions.md` concatenated): a P-token prompt, then 256 tokens of the text fed one at a time,
the KL divergence of the half rows' next-token distribution from the f32 rows' at each of the 257
positions, the argmax, and 256 greedy tokens from the prompt with each:

| Qwen3-8B Q4_K_M | prompt | KL mean / median / max | argmax agrees | greedy tokens before the first difference |
|---|---|---|---|---|
| RTX 5080 | 512 | 2.9e-4 / 4.4e-5 / 8.7e-3 | 255 / 257 | 25 / 256 |
| RTX 5080 | 16,384 | 3.0e-4 / 2.3e-4 / 1.8e-3 | 254 / 257 | 52 / 256 |
| GB10 | 512 | 2.4e-4 / 3.6e-5 / 4.7e-3 | 256 / 257 | 185 / 256 |
| GB10 | 16,384 | 2.5e-4 / 1.9e-4 / 1.8e-3 | 253 / 257 | 256 / 256 |

That is the CPU's half caches' effect ([x86-64 CPU decoding](#x86-64-cpu-decoding-the-k-quants-per-256-half-kv-caches-december-2026):
KL 2.5e-4 to 7.7e-4) and the size of the int8 activations' own; it does not grow with the
context. The choice: half rows by default on CUDA as on Metal. They halve the copies (on a 16 GB
card the difference between a 32k context on the device and one on the host), decode a little
faster from short contexts on (1.01-1.05x) and much faster at long ones (1.13-1.22x at 16k on the
RTX 5080, 1.78x at 32k on the GB10), prompts are level, and the distributions move by the CPU's
half caches' amount. The CPU keeps f32 caches by default: there the caches' bytes beside the weights'
matter at long contexts only, and its sessions are not bounded by a card's memory.

(Then not done: half host caches beside half device copies, see the next section. NVRTC now
compiles 40 more kernels at backend start.)

## Half host caches beside half device copies (December 22)

With the device's KV copies half, the host's caches kept f32 rows: a long GPU session held twice
the host memory its keys and values needed (Qwen3-8B at 16k: 5.5 GB on the host beside 2.8 GB on
the card), every upload converted them, and the Qwen engine refused `kv_cache=f16` with a GPU
backend. The host's caches of Qwen, Llama, Gemma and Nemotron-H sessions are now half by default
where the device's copies are (`gpu::host_kv_half`: CUDA, and Metal on GPUs with matrix units, with
`gpu_kv=f16`, the default); `kv_cache=f32|f16` decides when set (no longer refused with a GPU, and
Gemma takes it too); `gpu_exact` and `gpu_kv=f32` keep f32 on both sides, and the host's caches
are f32 without device decoding (`gpu_decode=0`: no copies) and for a Nemotron-H model kept off
the device (`host_only`). Since December 23 a model's sessions are also f32 where that model's
steps stay on the host (`gpu::session_kv_half`): streamed from storage with device decoding off
(`OXINFER_STREAM_GPU=0`) or measured faster on the CPU (streamed MoE models choosing their
device), and once its decode plan was found impossible to build (a plan that found no room is
asked for again, so its sessions stay half; a model's first session is made before its plan is
first asked for and stays half; a model split between host and device keeps half rows, its device
layers having copies). The tiny Qwen3 streamed on CUDA, whose plan declines the streamed
matrices (CUDA plans have no streamed units: [below](#streamed-weights-and-cuda-decode-plans-december-23)): f32 with device decoding off, half until the first prompt asks for the plan, f32 after
(`tests/cuda_host_half.rs`). Inside `gpu::on_cpu_alike` (a comparison's CPU half) the device's
precision holds whatever the model.

- **It loses nothing the device kept.** The kernels round every key and value to half as they
  write their copy (`kv_f2h`, Metal's `kv_store`), and the decode, verification, chain and prompt
  passes read those. The host now rounds the step's f32 rows alike (`model::round_half`: to
  nearest even, clamped to half's range, a NaN to its lower end, as `fmaxf` / `fminf` do), so its
  rows are the device's bits: on the device, f32 and half host caches give the same logits bit for
  bit (below). What changes is a pass the host runs over the caches (a fallback, the host layers of
  a split, a short pass): it reads the rounded rows, as the device does, instead of the unrounded
  ones only the host had.
- **Copies.** Up: half rows as they are (CUDA's path existed; Metal's `KvMirror::store` copies
  them into a half copy, widens them into an f32 one). Down: Metal's half rows as they are; CUDA's
  steps bring the f32 rows down as before and the host rounds them as they go into the cache (the
  prefill stager thread, `LayerCache::push_all`), the bits the device wrote. f32-only readers widen
  the rows they take (`LayerCache::rows_f32`: LookAtMyQuant's engines, the per-op GPU prompt
  attention).
- **Snapshots** (saved sessions, the prompt cache, the states a server's requests share in memory,
  `prompt_share`; a cluster's peers send no KV caches) write a half
  cache's rows as half sections (`name.kh` / `name.vh`, half the bytes); f32 sections, older
  snapshots', load into either kind (into a half cache rounded as the device rounds them).

**Memory** (Qwen3-8B Q4_K_M on the RTX 5080, `examples/kv_half_check ... --host`: the host caches
after the prompt, `QwenSession::cache_bytes`):

| prompt | positions of room | f32 host rows | half host rows |
|---|---|---|---|
| 512 tokens | | 226.5 MB | 113.2 MB |
| 16,384 tokens | 18,688 | 5,511.3 MB | 2,755.7 MB |
| 32,768 tokens | 37,120 | 10,947 MB (288 KiB a position) | 5,474 MB |

(32k by the room's size: the f32 run is past this machine's share of memory.)

**Bits on the device.** `kv_half_check MODEL TEXT P 256 --host` (new: half device copies both
runs, the host's caches f32 and half; the text of `docs/performance.md`, `docs/qwen.md` and
`docs/sessions.md`): the logits at every one of the 257 positions (P = 512) and 129 (P = 16,384, 128
tokens) the same bits, and the 256 / 128 greedy tokens the same.

**A fallback's continuation.** `--fallback`: the prompt on the device, then the fed and greedy
tokens on the host (`gpu::on_cpu`), with f32 and with half host caches; and each against the
device's own continuation (its first 128 fed tokens):

| | KL half vs f32 host (mean / median / max) | argmax agrees | greedy before the first difference | KL to the device's continuation: f32 host / half host |
|---|---|---|---|---|
| 512-token prompt, 256 tokens | 2.3e-4 / 5.4e-5 / 2.3e-3 | 256 / 257 | 57 / 256 | 1.32e-4 / 0.99e-4 |
| 16,384-token prompt, 128 tokens | 2.3e-4 / 1.6e-4 / 1.8e-3 | 128 / 129 | 128 / 128 | 2.18e-4 / 2.35e-4 |

The half caches' effect on the CPU (2.5e-4 to 7.7e-4 at x86-64 CPU decoding) and no further from
what the device would have given than the f32 rows: equivalent. Hence the default. (`kv_cache=f32`
for a host fallback over the unrounded rows; within either setting the contracts hold: rows,
chains and verification give the one-token steps' bits.)

**Speed** (`parity_bench MODEL pp=512,2048,16384 tg=128 reps=3 lookup=0 draft=none mtp=0 mmap=1
kv_cache=f32|f16`, the two alternated, medians of 2 runs each):

| | f32 host | half host |
|---|---|---|
| pp512 | 7482, 7459 | 7438, 7467 |
| pp2048 | 7085, 7091 | 6995, 7194 |
| pp16384 | 2126, 2042 | 3420, 3581 |
| tg128 | 152.9, 154.3 | 154.3, 154.5 |

A 16k prompt reads 1.6-1.7x faster: the host writes 2.8 GB of new rows instead of 5.5 (the first
write of each page a fault), under the chunks' kernels. Prompts to 2k and decoding are level.

Verified: `tests/cuda_host_half.rs` (new: on the device the same bits with both host precisions,
half the host bytes, a half session saved and read back decodes on with the same bits, host steps
between device steps within 1.1e-3 log-probability of an f32 host session's), `cuda_hybrid` (the
host-only reference with the caches the device implies: the full-card fallback still the CPU's
bits), `cargo test --release --lib cuda::`, `cuda_chain`, `cuda_rows_split`, `cuda_qwen4`,
`cuda_states_kept`, `cuda_mtp`, `cuda_plain_turn`, `gpu_gemma_ring`, `gpu_qwen3_moe`,
`cuda_host_fallback`, `cuda_plan_room`, `cuda_kv_room`, the `server::` and `snapshot::` tests.
Metal: the M3 Ultra has no matrix units, so its copies stay f32 and so its host caches by default
(`gpu_chain`, `gpu_draft_plain_bits`, `metal_families`, `gpu_gemma_ring` pass); with
`OXINFER_GPU_KV_ANY=1` (half copies, half host caches) `gpu_chain`, `gpu_draft_plain_bits` and
`gpu_gemma_ring` pass (`metal_families` does not with that variable, before this change too). There
the prompts run without prefill plans (their half attention is the matrix units'), so the host
reads the caches for them and f32 and half host caches do not give the same bits as they do on
CUDA. Not measured on an M5.

## Streamed weights and CUDA decode plans (December 23)

Why `tests/cuda_host_half.rs`'s streamed tiny Qwen3 gets no decode plan on CUDA: a capability
gap, not a size heuristic or a fault. A streamed model's layers outside the resident set carry
`gpu::decode::streamed_weight` in its graph (`Graph::units`): their memory is brought in by the
streamer per step, and a plan has to take it from there each step. Metal's plans do (a streamed
unit wraps the unit's mapped pages as no-copy buffers, encodes the layer, lets go once the GPU
read it: [streaming](streaming.md#gpu-decoding-with-streamed-weights-mixed-gpu--cpu)). CUDA's
plans have no such units: their matrices are device copies made when the plan is built
(`CudaWeightBox`), so a graph with a streamed weight could not be built, and failed only when
the op's device copy turned out not to be one. `build_plan_kind` now declines such graphs up
front, decode, multi-token and prompt plans alike (`OXINFER_GPU_PLAN_DEBUG=1`: `[cuda decode:
streamed weights: no streamed units on CUDA]`); the plan cache remembers the decline
(`PlanCache::never`), the model's steps are the host's (the path streaming was built for) and
its sessions' host caches f32. The tiny Qwen3 streamed with no resident layer is all streamed
units, hence the test's expectation (half caches until the first prompt asks for the plan, f32
after). It applies to every streamed model whose decoder layers stream; routed experts read on
demand are another path (`Backend::upload_moe_transient`) and do not stop a plan.

On a card of its own (PCIe) each streamed layer would go up every token, behind the storage
reads that bound a streamed model already: there the decline stays. On a DGX Spark (unified
memory) the device reads the pages where they lie, as Metal does: streamed units are built there
since (below; the message on other cards is now `streamed weights: no streamed units on a card
with memory of its own`).

### Streamed units on a DGX Spark (December 23)

`cuda::stream_units`: on a device that reports `CU_DEVICE_ATTRIBUTE_INTEGRATED` and
`PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES` (the GB10), a streamed matrix's kernels read it in
the mapped file (`CudaBackend::host_weight`: the device-copy descriptor over the host's
addresses), each unit is entered before its first kernel launches and a streamed unit left once
an event after its last kernel completed (`UnitRun`, two in flight at most), as Metal's streamed
units do ([streaming](streaming.md#gpu-decoding-with-streamed-weights-mixed-gpu--cpu)). Such plans
take no CUDA graphs and no greedy chains (the units are entered between launches); prompt plans
and fast multi-token plans still decline. Discrete cards are unchanged (the RTX 5080 declines
all the streamed tiny models of `tests/cuda_streamed_units.rs`).

Exactness: the tiny Qwen3 as Q8_0, Q4_K and BF16 GGUF files, streamed with no resident layer and
with half of them resident: every one-token step (24 prompt tokens one at a time, then 8 greedy)
is the logits of the same file held in memory, bit for bit (the same kernels over the same
bytes). Qwen3.8-27B below: the 48-token greedy replies of the 30 runs (host and device steps,
every budget, the file held whole) are one text.

Qwen3.8-27B UD-Q4_K_M (16.6 GB, 15.48 GB of it streamable), DGX Spark (its live server idle),
48 greedy tokens after a 91-token prompt; `oxinfer --model
Qwen3.8-27B-UD-Q4_K_M.gguf --prompt ... --temp 0 --max-tokens 48 --no-draft --prompt-cache none
--no-lookup --stream --cache-budget-gb B --stream-threads 8 --stream-gpu off|on`, the two
alternated three times (decode seconds; reads over the 48 tokens):

| budget | streamed per pass | `--stream-gpu off` (host steps) | `--stream-gpu on` (streamed units) |
|---|---|---|---|
| 14 GB | 2.44 GB | 35.71 / 35.71 / 35.94 s (1.34 tok/s), 117.2 GB read | 35.55 / 35.50 / 35.49 s (1.35 tok/s), 117.2 GB read |
| 15 GB | 1.32 GB | 21.08 / 21.26 / 21.03 s (2.28 tok/s), 63.4 GB read | 19.96 / 20.13 / 20.07 s (2.39 tok/s), 63.4 GB read |
| 16 GB | 0.44 GB | 7.99 / 8.00 / 8.06 s (6.0 tok/s), 20.3-20.8 GB read | 5.66 / 6.00 / 5.76 s (8.3 tok/s), 7.6-9.5 GB read |

With 8 reader threads (`pread`) the storage gives 3.2-3.3 GB/s; with 2 (the default off Apple)
1.2 GB/s, and 0.5 tok/s either way at 14 GB. Where a gigabyte and more streams per token both wait
for the reader (stalled 64% of the time on the host, 95% on the device at 15 GB): the device's
steps gain 1% and 5%. At 16 GB the device's compute shows (the host's steps waited for the
reader 12% of the time in a 32-token run), and its runs read less: a streamed unit is left once the device ran it, by when the reader
has often taken it up again for the next pass, so the evictor leaves it cached. The same file
held whole (the budget's resident set covering it, nothing streamed: 16 GB with `--prefetch-mb
256`) decodes at 14.9 tok/s on the device and 7.2 on the host.

A plan holds the streamer weakly (`UnitGate::weak`, `stream::WeakHook`): a verification plan a
session keeps for its rewind (`GpuRec`) outlived the model at the exit of a run with prompt
lookup, and its streamer's reader then read the files while they were unmapped (a segfault in
`Inner::load_spans`). Once the streamer is gone a plan's steps run without entering units. Metal's
plans hold it weakly too since December 23 (there a step then fails: its streamed pages are
wrapped per step; see [streaming](streaming.md)).

### Streamed units on a DGX Spark: MoE layers, 8-bytes-off safetensors, batched rows (December 23)

Three cases the first version declined (the steps then the host's) now run on the device:

- **Routed experts.** A streamed MoE layer's experts are on-demand parts of its unit
  (`UnitGate::part_count`). The plan's expert tables point into the mapping (`host_weight` per
  expert, inside its part's memory; no copy, which would read all 17.6 GB of Qwen3-30B-A3B's
  experts). Before a layer's expert kernels the step copies its tokens' routing back (`k` ids a
  token, after the router: the one wait for the device per routed layer, as the host learns its
  own routing), enters the chosen experts (`need_parts`: part cache or a priority read) and
  launches; a unit with experts is left once an event after its last kernel completed, as a
  streamed one, so its parts stay in use until the device ran them (`UnitRun::parts`).
- **bf16 data 8 bytes off 16** (a safetensors header of the wrong length: Qwen3-4B's first two
  shards). The bf16 chunk load (`WC<0>::load`) takes the 16 bytes as two 8-byte loads when the
  matrix starts off 16 (a warp-uniform branch: every row of a matrix has its start's alignment),
  the same values in the same order, so the same bits; `host_weight` takes bf16 data 8-byte aligned.
- **Batched rows.** A streamed model's `forward_batch` runs its sessions as the rows of one step of
  the exact multi-token plan (never the fast one), which enters units and experts as a one-token
  step does (`step_rows_impl`: `UnitRun::at(i, rows)`); before, its sessions stepped one after
  the other. Off where `cuda::stream_units` is false, for Qwen4, and for a streamed MoE model whose
  device choice settled on the host.

Exactness (`tests/cuda_streamed_units.rs`, GB10): the tiny Qwen3 MoE (16 experts, 4 a token) as
Q8_0 and as Q4_K with Q8_0 down experts, the tiny Qwen3 as bf16 safetensors with its data 8 and 0
bytes off 16, and the tiny Qwen3 GGUFs as before, streamed with no resident layer and half of them:
every one-token step (24 prompt tokens, 8 greedy) and every batched row (3 sessions, 6 steps) is
the held model's one-token step bit for bit, and the MoE steps entered experts as parts. Qwen3-30B-A3B
below: the 48-token greedy text was the same with the host's steps, the device's at 6 and 10 GB and
the file held whole. `ROWS_CHECK=1` rows (4 sessions, 8 steps) against one-token steps: 0 of 40
tokens differ, largest logit difference 0, on Qwen3-30B-A3B at 10 GB and Qwen3-4B at 4 GB.

Qwen3-30B-A3B Q4_K_M (18.6 GB: 0.77 GB dense, resident at every budget; 17.6 GB of experts on
demand), DGX Spark (its live server idle), 48 greedy tokens after a 117-token prompt, `oxinfer
--model Qwen3-30B-A3B-Q4_K_M.gguf --prompt ... --temp 0 --max-tokens 48 --no-draft --prompt-cache
none --no-lookup --stream --cache-budget-gb B --stream-threads 8 --stream-gpu off|on`, the two
alternated three times (decode seconds; storage reads over the 48 tokens):

| budget | `--stream-gpu off` (host steps) | `--stream-gpu on` (streamed units) |
|---|---|---|
| 6 GB | 5.75 / 5.74 / 5.76 s (8.3 tok/s), 9.45-9.50 GB read | 5.14 / 5.10 / 5.18 s (9.3 tok/s), 9.37 GB read |
| 10 GB | 3.34 / 1.48 / 1.43 s (32.5 tok/s), 3.66 / 0.21 / 0.12 GB | 1.44 / 1.27 / 1.18 s (37.8 tok/s), 0.51 / 0.13 / 0.13 GB |
| 14 GB | 1.33 / 1.35 / 1.23 s (36.2 tok/s), 0.01-0.06 GB | 0.98 / 0.96 / 0.96 s (50.0 tok/s), 0.01-0.02 GB |

(The first host run at 10 GB followed the 6 GB runs, so its part cache started a third empty.)
The same file held whole: 0.51 s, 93.6 tok/s on the device. Before, these steps were the host's
(the first column).

The cost of the 8-byte loads, Qwen3-4B bf16 safetensors (8.0 GB) against a copy whose headers were
padded to put the data on 16 (`examples/rows_bench.rs`, `OXINFER_ROWS_STREAM=4
OXINFER_ROWS_STREAM_KEEP=1 OXINFER_ROWS_CTX=64`, 32 steps: 3.03 GB resident as device copies,
5.02 GB read in place from the page cache every step, nothing from storage; alternated three
times): 1 row 50.55 / 50.67 / 50.45 ms 8 bytes off against 46.70 / 46.69 / 46.68 ms aligned (8%),
4 rows 51.85 / 51.85 / 51.75 against 48.17 / 48.14 / 48.10 ms. The branch costs aligned matrices
nothing measurable: the aligned copy held in memory (`OXINFER_ROWS_CTX=64`, no streaming), before
and after the change alternated three times, 1 row 35.48 / 35.69 / 35.71 against 35.43 / 35.50 /
35.50 ms, 4 rows 37.47 / 37.50 / 37.58 against 37.86 / 37.72 / 37.69 ms; streamed aligned in place
47.14-47.18 against 46.65-46.74 ms. (An aligned copy of each streamed unit at stream time would
move its 5 GB a step on the host.)

Batched rows of streamed models (`OXINFER_ROWS_STREAM=GB OXINFER_ROWS_CTX=64`, mean ms a step;
two runs agreed within 1%):

| model, budget | rows | before (one after the other) | rows of one device step |
|---|---|---|---|
| Qwen3-4B bf16 (8 bytes off), 4 GB, units kept cached | 4 | 188.4-188.6 ms (aligned copy) | 51.8 ms, 77.2 tok/s |
| Qwen3-4B bf16 (8 bytes off), 4 GB, 5.02 GB from storage a step | 1 / 2 / 4 / 8 | 1.37-1.39 s a session | 1.36-1.39 s whatever the rows: 0.7 / 1.5 / 2.9 / 5.9 tok/s |
| Qwen3-30B-A3B, 10 GB | 1 / 2 / 4 / 8 | host rows: 20.0 / 15.8 / 23.9 / 34.4 tok/s | 21.7 / 20.3 / 31.2 / 43.3 tok/s |

The MoE steps vary with the experts the part cache misses (best 16-17 ms for one row against a
mean of 46-51 ms); more rows route to more experts, so they read more.

### Streamed prompts on a DGX Spark's device (December 24)

A streamed model's prompt was the host's pass (with the device's GEMMs and expert products) on
the GB10; it now runs on the device's prefill plan, entering the streamed units as the decode
plans do (`UnitRun`): a chunk reads each streamed unit once for all its tokens, and a routed
layer's experts are entered as the union of the chunk's routing (one copy of the chunk's
routing rows, the experts entered most chosen first). `OXINFER_STREAM_DEVICE_PROMPT=0` keeps the
host's pass. The chunks are the held model's
(512 tokens for a dense model on the GB10, 2048 with routed experts; `OXINFER_CUDA_PREFILL_TOKENS`
sets both), since another chunk length rounds otherwise.

Exactness: `tests/cuda_streamed_units.rs` runs an 80-token prompt in 3 chunks of 32 on every
streamed tiny model (no unit and half of them resident): the prompt's logits and the 4 greedy
steps after it are the held model's bits. Qwen3-8B Q4_K_M, a 2048-token prompt and 4 greedy
steps after it, held and streamed at 3 GB (a scratch program hashing every logit's bits):
the same hash with 512-, 1024- and 2048-token chunks (4, 2 and 1 device passes), a different one
for each chunk length.

Qwen3-8B Q4_K_M (5.03 GB), DGX Spark (its live server idle), `parity_bench MODEL pp=512,2048 tg=0
reps=3 lookup=0 draft=none mtp=0` held (`stream=off`), and streamed (`stream=on cache_budget_gb=B
stream_gpu=on cold_start=1`, `OXINFER_STREAM_THREADS=8`) with the host's prompt
(`OXINFER_STREAM_DEVICE_PROMPT=0`) and the device's; the modes run by run alternated, two rounds,
tok/s (medians of 3 repetitions):

| budget (resident / streamed a pass) | | held | host prompt | device prompt | device, 1024-token chunks | device, 2048-token chunks |
|---|---|---|---|---|---|---|
| 3 GB (2.19 / 2.48 GB) | pp512 | 3277, 3237 | 468, 461 | 735, 725 | 746, 746 | 745, 738 |
| | pp2048 | 3312, 3263 | 401, 401 | 706, 704 | 1438, 1435 | 1418, 1423 |
| 4 GB (3.18 / 1.49 GB) | pp512 | | 536, 533 | 1296, 1312 | 1289, 1308 | 1278, 1284 |
| | pp2048 | | 416, 413 | 1186, 1187 | 2417, 2354 | 2408, 2406 |

The device's prompt is 1.6-2.9 times the host's with the held model's chunks; its chunks each read
the streamed units once (2.48 GB at 3 GB: 0.69 s a chunk of 512 against 0.16 s of compute held),
so 1024-token chunks double pp2048, which 2048-token ones do not improve on (a 2048-token chunk
took 1.44 s, about its reading and its compute one after the other). With the streamed units
kept in the page cache after use (`OXINFER_STREAM_KEEP=1`, nothing read from storage after the
first pass) the streamed prompt runs at 3201 / 3204 (pp512) and 3238 / 3220 (pp2048) against the
held 3275 / 3284 and 3298 / 3281: the kernels over the mapped pages cost about 2%.

**The chunk of held dense models, 512 or 1024 tokens (December 24, later).** Another chunk length
gives other bits (Qwen3-8B held on the RTX 5080, a 2048-token prompt: one hash a length), so a
streamed prompt can have 1024-token chunks with the held bits only if the held model does too.
`parity_bench MODEL pp=512,2048,4096 tg=0 reps=3 stream=off`, `OXINFER_CUDA_PREFILL_TOKENS` 512
and 1024 run by run alternated, tok/s (the median of each run's 3 repetitions, each round):

| device | model | | 512 | 1024 |
|---|---|---|---|---|
| DGX Spark | Qwen3-8B Q4_K_M | pp512 | 3264, 3217, 3161 | 3247, 3151, 3150 |
| | | pp2048 | 3291, 3228, 3104 | 3311, 3190, 3151 |
| | | pp4096 | 3201, 3144, 3065 | 3212, 3129, 3082 |
| DGX Spark | Qwen3-4B Q4_K_M | pp512 | 5236, 5130, 5159 | 5222, 5112, 5091 |
| | | pp2048 | 5168, 5059, 5081 | 5205, 4860, 5046 |
| | | pp4096 | 5001, 4880, 4904 | 5018, 4771, 4766 |
| RTX 5080 | Qwen3-8B Q4_K_M | pp2048 (median of 6) | 6895 | 7245 |
| | | pp4096 (median of 6) | 6604 | 6837 |
| RTX 5080 | Qwen3-4B Q4_K_M | pp2048 (median of 6) | 10617 | 11489 |
| | | pp4096 (median of 6) | 9999 | 10904 |

(RTX 5080 pp512: 7305 / 7300 and 11456 / 11483; mizuki was shared with other jobs.) On the GB10
1024 is level with 512 for these two (within 3%, up and down), and Qwen3.5-9B and CellGemma
were slower with it there (2128 -> 2046 and 1826 -> 1711, the `PF_TOKENS_WIDE` measurements); on
the RTX 5080 it is 3-9% faster from pp2048 on. The held default stays as it was (the GB10 is the
streaming device, and a discrete card's chunk is the split's room accounting's); a streamed dense
model that would not fit the device held (`DeviceMemory::too_big` of its files: no held run to
match) takes 1024-token chunks on the GB10 (`UnitGate::held_fits`). Qwen3-8B streamed at 3 GB
with the device declared too small for it (`OXINFER_DEVICE_MEM_GB=6`), against the same run
without (two rounds alternated, tok/s): pp512 750, 766 / 761, 753; pp2048 703, 724 / 1437,
1448; its 2048-token prompt in 2 passes, with the hash of the held model's 1024-token chunks.

Qwen3-30B-A3B Q4_K_M (18.6 GB: 0.77 GB dense, resident; 17.6 GB of experts on demand), the same
commands and Spark, one prefill chunk of 2048 tokens (both held and streamed); tok/s, medians of 3
repetitions, two rounds run by run alternated:

| budget (part cache) | | held | host prompt | device prompt | device, next layer's experts hinted |
|---|---|---|---|---|---|
| 6 GB (4.4 GB) | pp512 | 3063, 3087 | 171, 172 | 296, 299 | 265, 263 |
| | pp2048 | 3989, 4005 | 202, 203 | 516, 519 | 444, 444 |
| 10 GB (8.4 GB) | pp512 | 3101, 3101 | 215, 218 | 484, 478 | 372, 369 |
| | pp2048 | 4056, 4040 | 234, 234 | 761, 753 | 589, 598 |
| 14 GB (12.4 GB) | pp512 | 3089, 3088 | 314, 314 | 1302, 1301 | 643, 629 |
| | pp2048 | 4006, 4003 | 271, 265 | 1386, 1391 | 881, 884 |

(The held column is the same file held whole, alternated with each budget's runs.) A chunk of
2048 tokens routes to every expert of every layer, so each chunk reads what the part cache misses
of all 17.6 GB: the device's prompt is 1.7-5.3 times the host's, the gap growing with the part
cache. The last column (an earlier round, with the routing thread below) is a version that, after
a chunk scanned a layer, hinted all of the next routed layer's experts to the reader
(`prefetch_parts`): the reader fetches hinted parts one at a time and the next layer's read on
demand (16 threads) waited for the one it was fetching, so it was removed. Decode at 14 GB with
the final code: 70.5, 70.6 tok/s (`tg=64`, against 91.8-92.2 held).

Exactness on the real weights (a 3000-token prompt, two chunks, and 4 greedy steps after it; a
hash of every logit's bits): held, and streamed at 6 and 10 GB, give one hash. This found a
fault of the in-place reads, with a page cached but not mapped here (after `cat` cached the file:
every run; after a run at another budget left it partly cached: 15 of 21 runs): the GEMMs met
values out of range (the step declined, the host ran the prompt) or the logits differed. The
streamer now maps every part the device reads (`UnitGate::device_maps`: `MADV_POPULATE_READ`, once
until it drops it), and a part being dropped is never marked in use meanwhile (`need_parts` and
the evictor under one lock): 18 of 18 runs over those cache states gave the held hash.

**Partial unmappings of large folios (December 24, later).** Mapping the streamed units the same
way made the tiny Qwen3's streamed steps (`tests/cuda_streamed_units.rs`, half of the units
resident) differ from the held model's in 3 of 25 runs. The cause is not the mapping: the GB10's
translations of a file's large folios outlive a partial `MADV_DONTNEED`. A CUDA program alone
(a just-written file in 6 units of 700 KB, cycled as the streamer does: read ahead, read by a
kernel checking every word, left, dropped with `MADV_DONTNEED` + `POSIX_FADV_DONTNEED`; 2000
passes a run) read other bytes in 3 of 3 runs with the file's huge (PMD) mappings, and with no huge pages
(`MADV_NOHUGEPAGE`: its large folios on 4 KB entries) in 6 of 25 runs, the CPU reading the right
bytes in all; with no huge pages and whole 64 KB runs dropped (arm64's contiguous entries), 0 of
25 runs. With no huge pages, sequential reads, single pages faulted in by the device, reads
under read-ahead and other processes' page-cache churn, nothing went wrong. In oxinfer (the dense
test, 20 runs each, three rounds alternated, each unit mapped on entry and checksummed after its
kernels to slow the steps): 21 of 60 runs passed as before, 60 of 60 with `MADV_NOHUGEPAGE` on the
mapping, 36 of 60 with 64 KB runs alone, 60 of 60 with both and with the edges dropped outward;
the evictor dropping nothing (`OXINFER_STREAM_KEEP=1`) or only advising (no `MADV_DONTNEED`)
passed 160 of 160 and 60 of 60, dropping the mappings alone (pages left cached) 33 of 60. So
where a device reads the mapping, the streamer takes its huge pages away (`MADV_NOHUGEPAGE`, the
huge mappings dropped whole once) and drops whole 64 KB runs only, inside each span; and it maps
the units as it maps the parts (by the reader, once it read one): without that, Qwen3-8B at 3 GB
after `cat` cached the file declined its prompt on the device in 1 of 6 runs, and without the
parts' mapping Qwen3-30B-A3B's did in every cached-whole run, the whole runs or not. The reader
maps the chunks it finds cached (`MADV_POPULATE_READ`; those it reads it touches): populating
every page of a unit after reading it cost Qwen3-8B at 3 GB 7% (below). Then: the stressed test 60
of 60, the plain one 30 of 30 three times; Qwen3-30B-A3B's 3000-token prompt and 4 steps at 6 / 10
GB, cold, after the other budget and with the file cached whole, 12 of 12 the held hash;
Qwen3-8B's 2048-token prompt and 4 steps at 3 / 4 GB, the same states, 30 of 30 (10 with the file
cached whole). `parity_bench` streamed (`cold_start=1`, `OXINFER_STREAM_THREADS=8`), before / with
every unit page populated / after, two rounds alternated, tok/s: Qwen3-8B at 3 GB pp512 761, 767 /
705, 712 / 755, 761, pp2048 718, 724 / 672, 679 / 738, 721, tg32 1.4-1.5 / 1.3 / 1.4-1.5;
Qwen3-30B-A3B at 14 GB (before / after) pp512 1285, 1288 / 1322, 1307, pp2048 1366, 1360 / 1417,
1417, tg64 70.4, 70.2 / 69.5, 70.2. The edges of each span (up to 64 KB a side) stay
cached: dropped outward instead, the neighbours' pages read again, Qwen3-30B-A3B at 14 GB
(`parity_bench pp=512,2048 tg=64 reps=3`, an earlier build, two rounds alternated) went from
1320, 1308 (pp512), 1419, 1421 (pp2048), 70.1, 70.0 (tg64) to 1157, 1154, 1195, 1197, 48.5, 45.8.

**Routing off the launching thread, measured and not kept.** The per-layer wait for the routing
(copy the ids back, enter the experts, then launch the rest of the layer) was moved off the
launching thread: the step copied the routing into pinned memory after the router, a thread of its
own waited for it and entered the experts, and the device waited (`cuStreamWaitValue32` on a
pinned word) for that thread before the expert kernels while the host launched on (the bits
unchanged: `tests/cuda_streamed_units.rs` passed both ways). `parity_bench MODEL pp= tg=64
reps=3`, Qwen3-30B-A3B, decode tok/s (medians; two rounds alternated):

| budget | host steps | device, routing waited for on the launching thread | device, routing thread |
|---|---|---|---|
| 6 GB | 11.9, 12.1 | 16.9, 16.9 | 15.8, 15.3 |
| 10 GB | 21.1, 20.9 | 36.4, 33.9 | 33.2, 32.4 |
| 14 GB | 27.1, 27.5 | 67.0, 67.2 | 58.5, 55.7 |

The held file: 91.8, 92.2. The thread lost everywhere (the device's waits on the pinned word and
the thread's own wakeups cost more than the launches it hid), so the routing stays on the
launching thread; the remaining gap to the held model at 14 GB is the 48 waits a token and the
launches after each (no CUDA graph with units entered between launches).

**The next layer's experts predicted in decode, measured and not kept (December 24, later).**
What reading costs a streamed decode step: Qwen3-30B-A3B, `parity_bench pp= tg=64 reps=3`, the
streamer as it is and with nothing dropped after use (`OXINFER_STREAM_KEEP=1`: after the first
tokens every expert is cached, the most a read-ahead could give), two rounds alternated, tok/s:
at 14 GB 70.8, 70.9 against 70.7, 70.5 (nothing to win there: the gap to the held 92 is the 48
routing waits a token and the launches after them); at 10 GB 40.2, 40.5 against 70.2, 71.2. A
version of the one-token decode plans (`OXINFER_CUDA_PREDICT=1`, not kept) also routed each
routed layer's router input with the next routed layer's router (a matvec and a top-k on the
device, into host memory read with the layer's routing, no extra wait) and handed those experts
to the reader (`prefetch_parts`, as the host's `expert_predict` does): 37.5, 37.7 against 40.1,
40.1 at 10 GB, and 66.2, 67.0 against 70.6, 70.0 at 14 GB. The read-ahead starts one layer
(~0.3 ms) before the experts are asked for, less than reading a missed expert takes, and the
wrong guesses are read too, on a path that is storage-bound at 10 GB; the extra kernels and
reads cost ~5% where nothing is missed. The bits were the same either way (the routing the
steps use is unchanged).

## Models larger than the card (December 22)

A Qwen-path model whose weights do not fit a discrete CUDA card had no plan there: the decode
plan's build sent the weights up until the card was full, failed and freed them (Qwen3-30B-A3B
Q4_K_M: 13 GB of experts in 0.8 s), tried again every 2 s while decoding and before every
prompt pass, and the passes ran on the host with some of their products on the card. Prompts and
steps were slower than the CPU alone.

Now the first plan a model asks for counts the device bytes of each layer (attention, every
expert, the keys and values of 8,192 positions) and of the head. A model that would not fit the
empty card is split (`QwenModel::device_layers`): its last layers and the head as plans of the
card, as many as its free memory holds less 1.5 GiB (the prompt plan's buffers, the backend's
reserve), the first ones on the host's CPU kernels, each pass crossing once with the residual
stream. A decode step is the host's layers as a one-token step, then the card's step plan; a
prompt the host's layers over all its tokens (the CPU's prompt GEMMs), then the card's prefill
plan; a verification of drafts of up to `batch_width` tokens the host's layers on the decode
kernels, then the card's multi-token plan; batched rows are their one-token steps one after the
other. Other passes (a short prompt under 32 tokens, longer verifications, sessions with
interventions or captures) are the host's alone, under `gpu::cpu_scope`, so that no host
layer's weights go to the card. A plan that still finds no room gives a few more layers to the
host (four tries). `OXINFER_GPU_SPLIT=N` puts N layers on the card (0: no split, the behaviour of
before). Not split: models with recurrent layers (Gated DeltaNet), streamed models, the sides of
a split across machines, Qwen4-Exp; the Gemma path and the other families keep their whole plans
or the host.

The split is decided once, from the free memory of that moment: with 10.5 GB of the card held by
another process, Qwen3-30B-A3B took 6 layers (42..48) instead of 34.

RTX 5080 (16 GB, 0.7 GB of it held by other processes), Threadripper 9970X (32 threads), `parity_bench
MODEL pp=512 tg=64 reps=3 draft=none lookup=0 mtp=0` (`device=cpu` for the CPU), old (`000f97ed`),
new and CPU run after each other three times (load averages 12-33), medians of the repetitions,
tok/s:

| | split | pp512 old / new / CPU | tg64 old / new / CPU |
|---|---|---|---|
| Qwen3-30B-A3B Q4_K_M (18.6 GB) | layers 14..48 on the card | 230 255 235 / **1217 1125 1138** / 432 417 422 | 21.5 22.3 21.4 / **84.2 83.4 82.9** / 29.4 30.2 30.5 |
| Qwen3-32B Q4_K_M (19.8 GB, dense) | layers 24..64 on the card | 178 180 176 / **421 418 427** / 180 179 187 | 3.9 3.8 4.0 / **9.1 9.1 9.2** / 3.9 3.9 3.6 |

The prompt's time is now mostly the host's layers:
for Qwen3-30B-A3B 14 of 48 layers on the CPU take about 0.35 s of the 0.45 s of a 512-token
prompt. Sending those layers' weights over PCIe for a long prompt (5.2 GB) would cost less than
computing them on the CPU from about 512 tokens on; not done (done since: [long prompts on the
card](#models-larger-than-the-card-long-prompts-on-the-card-the-host-layers-weights-sent-to-it-december-24)).

Checked: `tests/cuda_hybrid.rs` (the tiny Qwen3 MoE in bf16 and as a Q4_K GGUF, two layers on the
card by `OXINFER_GPU_SPLIT=2`): the CPU's greedy tokens over 16 steps after a 45-token prompt,
logits within the rounding of the whole model's plans (`tests/gpu_qwen3_moe.rs`), the prompt
pass the same bits twice, a 5-token verification and batched rows of 5 sessions each token its
one-token step's bits, a short pass on the host continued by steps on the card. `gpu_qwen3_moe`,
`cuda_host_fallback`, `cuda_plan_room`, `cuda_plan_room_wait` and `cuda_kv_room` pass unchanged
(their models fit the card: no split). Qwen3-30B-A3B Q4_K_M, `decode_kl MODEL tools/bench/corpus.txt
256 --gpu` (one token at a time against passes of 8 on the exact f32 GEMM, the last token of each;
run while another process held 10.5 GB of the card, so split 42 host layers / 6 device layers):
the split's steps at KL 1.00e-2 mean (median 4.1e-3, max 0.16), the same argmax at 28 of 32, where
the CPU's decode kernels give 9.9e-3 (29 of 32); the split against the CPU's steps 3.4e-4 mean,
31 of 32.

## Models larger than the card: the Gemma path, recurrent layers, a split that moves (December 22)

The split above was the Qwen path's alone, for models without recurrent layers, decided once.
Now:

- **No retry storm.** Any plan that finds no room (every family with decode plans: the Gemma
  path, Nemotron-H, the Qwen MTP drafts, drafters' plans) and any weight that finds none is
  tried again only once 2 s have passed *and* the card has 512 MB more free than right after
  the failure (`gpu::decode::ROOM_GROWTH_MB`); a look that finds less waits 2 s again. A model
  larger than the card no longer uploads and frees gigabytes every 2 s and before every prompt
  pass. Metal is not concerned: its builds never report a missing room (`device_memory` is
  unknown there, unified memory), so a plan is built or found impossible once.
- **The Gemma path is split** (`crate::model::Model`'s models: Gemma 4 dense and with routed
  experts measured, Gemma 3 the same code; `Model::device_layers`, `src/model_hybrid.rs`), as
  the Qwen path is: the device's plans carry their own layers' caches only (`gpu_graph_mode`'s
  `hybrid`), steps and prompt passes cross once, verification up to the CPU decode kernels'
  width is the host's columns then the device's rows. Not split: per-layer embeddings or KV-sharing layers (Gemma 4 E2B / E4B, small
  enough for any card), streamed or bidirectional models.
- **Recurrent layers are split** (Qwen3.5 / 3.8, Gated DeltaNet): each layer's states stay on
  the side that runs it. A pass the device fails no longer runs every layer again on the host
  (which would add its tokens twice to the host layers' states): its layers run on the host from
  the residual stream the host's layers gave (a failed CUDA pass leaves their caches and states
  as before it). Drafts of a recurrent split are verified on the host (rounds of one token take
  the split). Nemotron-H's Mamba layers are not split (they are since: see the next section).
- **The split moves.** Every 10 s at most a running split model looks at the card's free memory;
  when it now holds clearly more of the layers (one in twelve, two at least), the plans of the new
  split are built beside the old ones and passes take them from then on (`[device: room for more
  of the model: ...]`). A build that finds no room is not tried again before 512 MB more are
  free. Qwen3.5-27B started beside another process holding 9 GB of the card: layers 53..64 on the
  card, then 14..64 once that process ended.

RTX 5080 (16 GB, 0.8 GB held by other processes), Threadripper 9970X, load averages 11 to 36
(other jobs on the machine), `parity_bench MODEL pp=512 tg=64 reps=3 draft=none lookup=0 mtp=0
mmap=1` (`device=cpu` for the CPU), old (`589f4294`), new and CPU alternated three times,
the median of the three rounds' medians, tok/s:

| | split | pp512 old / new / CPU | tg64 old / new / CPU |
|---|---|---|---|
| Gemma 4 26B-A4B UD-Q4_K_M (16.9 GB, MoE) | layers 8..30 on the card | 142 / **692** / 200 | 12.0 / **56.1** / 17.4 |
| Gemma 4 31B Q4_K_M (18.3 GB, dense) | layers 19..60 on the card | 51 / **278** / 36 | 4.2 / **11.0** / 4.1 |
| Qwen3.5-27B Q4_K_M (16.7 GB, Gated DeltaNet) | layers 12..64 on the card | 209 / **766** / 218 | 4.6 / **17.7** / 4.5 |

(Gemma 4 31B's prompts varied most: 55 / 278 / 279 new, 34 / 36 / 71 on the CPU, its 18 GB file
read through the page cache beside other jobs.)

Prompts are now mostly the host's layers (`OXINFER_GPU_PLAN_DEBUG=1` says each split prompt's
two parts), warm, 512 tokens: Gemma 4 31B 1.57 to 1.60 s on the CPU's 19 layers, 0.19 s on the
card's 41 (and the head); Gemma 4 26B-A4B 0.62 to 0.71 s for 8 layers, 0.06 s for 22. Running
the next chunk's host layers while the card runs this one would save the card's share at most
(10%): not done. Sending the host layers' weights to the card layer by layer for a long prompt
would cost about what PCIe moves (Gemma 4 31B: 5.9 GB, a few tenths of a second) against 1.6 s
of CPU at 512 tokens, but CUDA plans read resident weights only (Metal's streamed units have no
CUDA side yet): not done (done since: [long prompts on the
card](#models-larger-than-the-card-long-prompts-on-the-card-the-host-layers-weights-sent-to-it-december-24)). At 2048 tokens Gemma 4 31B's split took 13 to 18 s on the host and 3.7
to 4.8 s on the card (pp2048 32 tok/s, where 26B-A4B gives 762), more than four times its 512
tokens on both sides; explained and fixed in the next section.

Checked: `tests/cuda_hybrid.rs` now splits the tiny Qwen3 MoE (bf16, Q4_K GGUF), the tiny
Qwen3.5 (two Gated DeltaNet layers on each side) and a tiny Gemma 4, dense and with 8 routed
experts, two layers on the card: the CPU's greedy tokens over 16 steps after a 45-token prompt,
the prompt pass the same bits twice, verification (5 drafts; Qwen3.5 one token) and batched
rows of 5 sessions each token its one-token step's bits, a short host pass continued on the
card, and with the card full (`cuda::set_plan_room(false)`) a new session's failed device
passes finished on the host with the CPU's logits bit for bit. `gpu_gemma_ring`,
`gpu_qwen3_moe`, `cuda_host_fallback`, `cuda_plan_room`, `cuda_plan_room_wait`, `cuda_kv_room`
pass.

## Models larger than the card: long prompts, Nemotron-H (December 22)

**Gemma 4 31B at 2048 tokens.** The pp2048 of 32 tok/s above had two causes, neither of them in
the prompt kernels (the attention of 2048 tokens is a few percent of the work on either side):

- **The split had no room for a long prompt's keys and values.** It leaves the card room for
  8,192 positions in each device layer, but counted a sliding layer's copy as its window (1,024
  rows), where the CUDA ring holds the window and a prompt step's rows more (2,048 rows; 3,072
  with routed experts: `ring_slack`). For Gemma 4 31B (34 sliding layers of 41 on the card)
  that was 560 MB short, and its prompt plan's 1 GB took most of `HYBRID_MARGIN`: the copy of
  a 2048-token prompt (1.05 to 1.23 GB) found no room in a chunk, and from there the device's 41
  layers ran on the CPU (`host_back`), which the debug line did not count. Whether it fit
  depended on what the card held at the split's decision: in one run all 2048 tokens' device
  layers ran on the CPU (pp2048 36.5 tok/s, 56 s a prompt), in the next (three layers more on
  the host) none did (77.3). The split now counts the ring's rows
  (`gpu::decode::hybrid_window_rows`, a test keeps it with `ring_slack`): two layers more on the
  host for Gemma 4 31B (21..60 on the card where it was 19..60), and the debug line says what
  the host ran of the device's layers.
- **The caches' huge-page hint waited for compaction.** `LayerCache::reserve` hinted a
  prompt's room onto transparent huge pages with a plain `madvise`; on this machine (125 GB, 79
  of them in use, few free blocks of 2 MB: `compact_stall` rising by thousands in a run) each
  first write to that room waited for memory to be compacted, mostly in vain. The prefill
  plan's stager copies each chunk's keys and values into the host caches on one thread: 596
  MB a 512-token chunk of Gemma 4 31B took 1.2 to 2.3 s, nearly all of the card's part of the
  prompt. The hint now goes through `huge_alloc::advise` (which times the first huge page and
  takes the hint back for a while when it waited): 0.10 to 0.18 s.

The host's side has no such cliff: Gemma 4 31B on the CPU alone gave pp512 30.3 and pp2048 31.3
tok/s (device=cpu, one run of each, load 36). Its timings in the split vary with the machine's
load more than with anything else (other agents' builds and runs: load averages 20 to 42
throughout): 6.1 to 10.7 s for 21 layers at 512 tokens, 11.5 to 17.7 s at 2048, in the same
runs.

RTX 5080, Gemma 4 31B Q4_K_M, `parity_bench MODEL pp=512,2048 tg=0 reps=2 draft=none lookup=0
mtp=0 mmap=1`, old (`3ed5befa`) and new alternated twice, each round's median, tok/s, and the
card's part of each prompt (`OXINFER_GPU_PLAN_DEBUG=1`):

| | split | pp512 | pp2048 | the card's part, 512 / 2048 tokens |
|---|---|---|---|---|
| old, round 1 | 19..60 | 55.4 | 36.5 (all 2048 tokens' device layers on the CPU) | 0.81-2.27 s / (no room) |
| old, round 2 | 22..60 | 43.8 | 77.3 | 0.69-1.33 s / 3.83-3.96 s |
| new, round 1 | 24..60 | 61.2 | 118.9 | 0.17-0.27 s / 0.70-1.76 s |
| new, round 2 | 21..60 | 79.9 | 102.4 | 0.18 s / 0.76-2.28 s |

(The split differs from run to run with what the card held when it was decided: another
agent's tests ran on it at times. The slower card parts of the new build are chunks whose
hint, back after its pause, waited again.) Gemma 4 26B-A4B UD-Q4_K_M in the same way (`tg=64`
too; 8..30 on the card but in the old build's second round, 7..30, and the new one's, 9..30): the card's part
0.07-0.18 s / 0.18-1.96 s new against 0.35-0.93 s / 1.12-4.56 s old; its totals followed the
host's load (pp512 480, 233 old / 291, 224 new; pp2048 365, 174 / 382, 217; tg64 48.3, 31.4 /
30.6, 53.4).

**Fully on a larger card, and on the CPU, no anomaly**: RTX PRO 6000 (96 GB, shiro, 96
threads), the old build, Gemma 4 31B Q4_K_M whole on the card: pp512 3663, pp2048 3455 tok/s
(medians of 3); on its CPU alone 144.8 and 123.9 (medians of 2). No compaction stalls there.

**Nemotron-H is split** (`src/nemotron_hybrid.rs`, `NemotronModel::device_layers`), as the
Qwen path's Gated DeltaNet models are: the first blocks on the host's CPU kernels, the others
and the head as device plans whose caches and Mamba-2 states are their own blocks'
(`gpu_graph_from`), each pass crossing once with the residual stream. Each block's states stay
on the side that runs it (a device step's new states beside the old where the plan can, for
the device's blocks). Steps and prompt passes take the split (the image model's rows head too);
batched rows run as one-token steps one after the other; passes with interventions, captured
features or another time step floor are the host's alone. A pass the device fails runs the
device's blocks on the host from the host blocks' output; a prompt chunk it failed part of the
way puts back the device blocks' states only.

NVIDIA-Nemotron-3.5-Lightning-30B-A3B Q4_0 (18.9 GB): blocks 15..52 on the card. `parity_bench
MODEL pp=512,2048 tg=64 reps=2 draft=none lookup=0 mtp=0 mmap=1` (`device=cpu` for the CPU), old
(`3ed5befa`, the whole model's plans finding no room: the host's passes), new and CPU alternated
twice (loads 26 to 35), each round's median, tok/s:

| | pp512 old / new / CPU | pp2048 old / new / CPU | tg64 old / new / CPU |
|---|---|---|---|
| round 1 | 196 / **402** / 183 | 171 / **506** / 225 | 17.5 / **47.5** / 18.3 |
| round 2 | 150 / **401** / 318 | 156 / **462** / 231 | 17.6 / **54.1** / 18.2 |

(The best repetitions: pp512 816 and 677 new.) A 512-token prompt is 0.54 to 1.19 s on the
host's 15 blocks and 0.08 s on the card's 37 and the head; 2048 tokens 2.7 to 4.1 s and 0.32 s.
A greedy reply (`examples/chat`, temp=0, a 90-token prompt) on the split and on the CPU: both
coherent, the same first sentence but for one word ("one fact" / "one short fact"), then
different wordings of the same list (358 and 330 tokens; decoding 46.1 and 16.4 tok/s). Not
measured: the split's KL against the CPU on running text (`decode_kl` takes the Qwen and Gemma
families only).

Checked: `tests/cuda_hybrid.rs` splits the tiny Nemotron-H too (blocks `ME*-M*`: a Mamba-2 and
an attention block on each side), with the checks of the other families but verification
(Nemotron-H verifies no drafts): the CPU's greedy tokens over 16 steps, the prompt pass the
same bits twice, batched rows of 5 sessions each its one-token step's bits, a short pass and a
step after it, and with the card full the failed device passes finished on the host with the
CPU's logits bit for bit. The test now also asserts, for every model it splits, that some pass
ran on the card (not every one with the CPU's bits). `cuda::tests::hybrid_split_counts_the_rings_rows`
(new) keeps the split's count of a ring's rows with the CUDA plans' own. `gpu_nemotron_short`,
`gpu_gemma_ring`, `gpu_qwen3_moe`, `cuda_host_fallback`, `cuda_plan_room`,
`cuda_plan_room_wait`, `cuda_kv_room` pass.

Not done: a copy of the keys and values that grows (a session going past its room) still makes
the new arena beside the old one, so at the edge of the card's memory it fails where the new
one alone would fit; a split's margin is fixed (1.5 GiB) where a large dense model's prompt
plan takes 1 GB of it; the CPU's 4 kB page faults in the stager's copy (about 0.1 s a 512-token
chunk of Gemma 4 31B) are on one thread.

## Models larger than the card: the room plans take, growing copies, KV rows down (December 23)

- **The split's room is measured** (`gpu::decode::HybridRoom`, `hybrid_split`). It left a fixed
  1.5 GiB beside the device layers' weights and KV copies for the prompt plan's buffers and the
  backend's reserve, whatever the model: Gemma 4 31B's prompt plan took 1,011 MB of it, and a
  prompt plan holds the keys and values of a step for every device layer, so its buffers grow
  with the split. A model that does not fit now has the one-token and prompt plans of its last
  layer and head built first (`DecodePlan::device_bytes`: the arena, and of it the keys and
  values a step brings down); the split counts per layer its keys and values in the prompt and
  verification plans' buffers (8 bytes a float of its rows a token) and, besides the layers,
  the plans' other buffers and 512 MiB (`HYBRID_RESERVE`). `OXINFER_GPU_PLAN_DEBUG=1` says both
  and the split the fixed margin gave. On the RTX 5080 (other processes holding 0.8 GB):
  Gemma 4 31B Q4_K_M 1,005 MB besides the layers and 893 MB of keys and values for its 60
  layers (580 MB for the 39 on the card: the prompt plan's 1,011 MB is 443 + 568), the same
  split as before (21..60); Qwen3-30B-A3B Q4_K_M 1,076 MB and 385 MB, one layer more on the
  card (13..48 where the fixed margin gave 14..48). A model that fits with any plan's keys and
  values and the fixed margin to spare is not probed.
- **A copy that grows takes its new size, not both** (`CudaPlan::sync_kv`). A session's larger
  KV copy was made beside the old one: near a full card the step found no memory where the new
  copy alone fit, and ran on the CPU. A request's own step let go of its copy first
  (`await_kv_room`); batched rows did not. Now, without room beside it, the old copy is freed
  and the rows go up again from the host's caches (the copy's bits). `tests/cuda_kv_grow.rs`:
  two sessions' batched rows on a budget of 4.5 first copies, a copy grown in place, every
  step on the device and the logits bit for bit those with room.
- **Prompt steps' keys and values come down as half rows** for half host caches beside half
  device copies (the default): straight from the device's copy (its ring's rows of the step's
  positions), not as the step's f32 rows rounded on the host. The same bits (the kernels write
  the rounded rows to the copy), half the bytes over PCIe, nothing to round
  (`OXINFER_CUDA_KV_DOWN_HALF=0`: as before). Decode steps, chains and rows still bring their
  few f32 rows down and round them.
- **They go into the host caches on several threads** (`KvStager`: a quarter of the pool's,
  1 to 8; `OXINFER_CUDA_KV_STAGERS=N`), each cache's rows in a part per thread.

Gemma 4 31B Q4_K_M, split 21..60, `OXINFER_CUDA_DECODE_TRACE=1 parity_bench MODEL pp=512,2048
tg=0 reps=2 draft=none lookup=0 mtp=0 mmap=1`, a 512-token step of the card's part:

| | brought down | copying into the host caches | after the step's kernels |
|---|---|---|---|
| before (`OXINFER_CUDA_KV_STAGERS=1 OXINFER_CUDA_KV_DOWN_HALF=0`) | 470 MB (f32) | 74-80 ms, one thread | 42-91 us |
| now | 243 MB (half) | 99-115 ms summed over 8 threads | 209-246 us |

The copying was under the step's kernels already (135-146 ms for the card's 39 layers): what the
host did after them was a few tenths of a millisecond either way, so the prompts' times do not
move with it. The 0.1 s a chunk of one thread is the host's work beside the card, now half the
bytes from PCIe and spread over threads (the threads' sum is higher: a machine at load averages
30-45, the first writes to the caches' pages). It counts where the kernels are faster than the
copy (a larger card, a model whose layers all fit).

End to end, RTX 5080, Threadripper 9970X, load averages 12-45 (other agents' builds, and their
processes holding up to 2.5 GB of the card at times), `OXINFER_GPU_PLAN_DEBUG=1 parity_bench MODEL
pp=512,2048 tg=64 reps=2 draft=none lookup=0 mtp=0 mmap=1`, the build before these changes'
staging (`OXINFER_CUDA_KV_STAGERS=1 OXINFER_CUDA_KV_DOWN_HALF=0`) and the new one alternated,
three rounds, medians of each round, tok/s:

| | split | pp512 | pp2048 | tg64 |
|---|---|---|---|---|
| Gemma 4 31B, before | 21..60, 23..60, 21..60 | 57.5, 56.2, 57.2 | 103.6\*, 65.2\*, 133.1 | 9.8, 9.6, 10.0 |
| Gemma 4 31B, now | 21..60 | 70.9, 58.6, 86.7 | 226.9, 175.2, 145.1 | 9.1, 9.4, 10.3 |
| Qwen3-30B-A3B, before | 13..48, 14..48, 14..48 | 1003, 1202, 1000 | 999, 1421, 1134 | 75.7, 84.7, 77.7 |
| Qwen3-30B-A3B, now | 13..48, 13..48, 14..48 | 1056, 671, 1146 | 1227, 1340, 1135 | 86.5, 88.2, 83.1 |

(\* a KV copy found no room in a chunk: its device layers ran on the host. The before runs take
the split the measured room gives too, the fixed margin's differs by a layer at most here. The
prompts are mostly the host's layers, whose times follow the machine's load: the rounds differ
by more than the builds.)

## Models larger than the card: a split that finds room (December 23)

A Gemma 4 31B run beside another process holding part of the 16 GB card ended with no split
("no room for the decode plan") and ran on the host for its whole life. Reproduced with a
ballast (a process holding 12.8 GB of the card for the first 45 s of `parity_bench`, 1.0 GB
free at the decision): no layer fit, the decision fell back to the whole model's plans, which
never fit, and nothing looked again; pp512 40.6 to 43.1 and tg64 4.1 to 4.2 tok/s for the run
(two runs) although the card was free after 45 s. A decision whose plans then found no room gave
a few layers more to the host four times, and after that no split either.

- **No room is a state, not a verdict** (`gpu::decode::Split::NoRoom`, `HybridCell`). A model
  too large for the card without room for a useful split (one layer in sixteen at least,
  `hybrid_min_layers`) runs on the host meanwhile (`[device: ... has no room for a split now:
  the host runs it until there is]`, its passes under `cpu_scope`; the whole model's plans are
  not tried, which sent weights up until the card was full) and is decided again at a look
  every 10 s at most, once the card has 512 MB more free than after the decision. The same
  run: layers 28..60 and 24..60 on the card once the ballast was gone, tg64 7.8 and 9.0.
- **Plans without room give back what they lacked** (`hybrid_build`, `hybrid_shrink`): the
  allocation that failed says how many bytes it lacked (`alloc_failed_short`: what it asked
  for and the reserve beside it, less what was free), the layers that count at least as much go
  to the host and the plans are built again, until they fit or the device would keep fewer
  than the minimum; no fixed number of tries. Before the first build and after a failure the
  card's free memory is looked at again (another process took memory since the decision).
- **Weights the device holds are not counted twice** (`Lin::resident_bytes`, `hybrid_less`).
  A model keeps a weight on the device once sent: the room's probe leaves the last layer's and
  the head's there (Gemma 4 31B: about 1.1 GB), an earlier split or a failed build others. The
  free memory has them counted already, so the decision, the looks of a build and those of a
  growing split take them off the layers' bytes (a look after the probe without this took
  three layers fewer for Gemma 4 31B, one for Qwen3-30B-A3B).
- **The probe is not held back** (`release_uploads` before it): a weight that found no room
  earlier held every upload back while the card had less than 512 MB more free than then, the
  probe built nothing, and the split took the fixed 1.5 GiB margin.
- **A split grows when room returns**: a running split is looked at once the card has 512 MB
  more free than after it was built (as after a build without room). A look while its
  sessions' KV copies were still small took the room left for them as room for more layers.
  A growing split's plans that find no room give back layers as a first split's do, as long
  as clearly more layers than now remain on the card.

Checked: `tests/cuda_hybrid_room.rs` (new), on a card the test sets (`cuda::set_card`: a card of
N bytes whose used part is this process's weights, plans' buffers and KV copies, so that what
other processes hold of the real card does not move the decisions; `hidden`: memory another
process takes at the next allocation), the tiny Qwen3 at 16 layers: the card sizes that give 15
and 4 device layers found by bisection (621 and 559 MB in one run); the 4-layer split grows to
15 once the card has 600 MB more; 62 MB taken between the decision and the build give the
4-layer split of the smaller card; a card of 16 MB gives no split, the CPU's logits bit for bit
over a prompt and 4 steps, then a split once the card has room; within each split the prompt
pass gives the same bits twice and a 5-token verification and batched rows of 4 sessions each
token its one-token step's bits. Unit tests: `hybrid_tests::plans_without_room_give_what_they_lacked_to_the_host`
(two builds, no fixed count; no room past the minimum; a growing split), resident weights in
`hybrid_split`. `cuda_hybrid`, `cuda_kv_grow`, `cuda_plan_room`, `cuda_plan_room_wait`,
`cuda_kv_room`, `cuda_host_fallback`, `gpu_qwen3_moe`, `gpu_gemma_ring`, `gpu_nemotron_short` pass.

Nothing moves where there is room: RTX 5080 (other processes holding 1.3 to 1.6 GB), with and
without a ballast of 3 GB, `OXINFER_GPU_PLAN_DEBUG=1 parity_bench MODEL pp=512 tg=64 reps=2
draft=none lookup=0 mtp=0 mmap=1`, old (`6dab12ab`) and new alternated, two rounds (loads 16 to
31), each run's median, tok/s:

| | split old / new | pp512 old | pp512 new | tg64 old | tg64 new |
|---|---|---|---|---|---|
| Gemma 4 31B Q4_K_M | 23..60 / 23..60 | 66.0, 295.9 | 246.2, 278.7 | 9.5, 8.7 | 9.4, 8.8 |
| the same, 3 GB ballast | 33..60 / 33..60 | 199.9, 190.2 | 214.6, 189.5 | 6.8, 7.2 | 6.8, 7.2 |
| Qwen3-30B-A3B Q4_K_M | 15..48 / 15..48 | 1084.6, 1159.1 | 1155.4, 1032.8 | 81.6, 81.8 | 81.8, 81.7 |
| the same, 3 GB ballast | 24..48 / 24..48 | 526.2, 461.0 | 751.7, 673.0 | 60.3, 56.4 | 54.1, 53.9 |

(The Qwen3-30B-A3B rows with the ballast again, three rounds alternated, `reps=3`, loads 12 to 23:
pp512 745.5, 775.8, 733.1 new / 739.5, 731.0, 744.9 old, tg64 60.4, 60.3, 60.6 / 60.4, 60.4,
60.0. The prompts are mostly the host's layers, whose times follow the machine's load.)

## Models larger than the card: what a split gives back, the room its copies keep (December 23)

- **A layer that goes to the host frees its weights on the card** (`model::DevSlot`,
  `Lin::release_device`, `gpu::decode::hybrid_release`). A model kept a weight's device copy
  once sent, for its life: a build of a split's plans that sent up some of its layers'
  weights and then found no room gave those layers to the host and still held their weights
  on the card, as did the room's probe (the last layer) for a model then waiting for room for
  a split, and a growing split's build that found no room. The copy is now a slot that can be
  emptied: once a split's plans are built (or found no room), the weights of the layers it
  runs on the host are freed (no plan reads them: a split's plans are of its device layers,
  a growing split's are of more of them than the old one's, and the host's passes of a split
  run under `cpu_scope`). The same code for the Qwen path, the Gemma path and Nemotron-H
  (`hybrid_lins` of each: a layer's weights, every expert).
- **A split that grows leaves its KV copies their room** (`gpu::decode::hybrid_kv_need`). A
  split counts the keys and values of 8,192 positions for each device layer; a look while its
  sessions were short saw the room their copies would take as free and took it for more
  layers. A look now leaves, besides the new plans' buffers, what the device layers' copies
  still take: the planned bytes less what this process's sessions' copies hold now
  (`kv_copies_held`), a quarter of those at least (a copy's next growth).
  `OXINFER_GPU_PLAN_DEBUG=1` says it at each look (`[hybrid look: ... MB of it for the device
  layers' KV copies to come ...]`).

Checked: `tests/cuda_hybrid_release.rs` (new), on a test's card (`cuda::set_card`; new:
`cuda::card_spike`, another process holding the card's memory but the reserve for a while,
from an allocation on, until one of this process finds no room; `card_made`, the bytes
allocated in all), the tiny Qwen3 at 16 layers:

| | before | now |
|---|---|---|
| a model waiting for room for a split (a card of 1 MB less than one layer needs) | 1,314,304 bytes held (the probe's last layer and the head) | 134,656 (the head) |
| a build that sent up a weight, then found no room (a card of 619 MB): 14 layers | 46,905,096 bytes held | 46,774,024, what 14 layers decided on a card of 614 MB hold |
| a split of 12 layers (a card of 602 MB) looked at again on that card, the 512 MB rule off (`gpu::decode::set_hybrid_growth(0)`, new) | 15 layers at the first look: its copies' 48 MB taken for 3 layers more | 12 |
| the same on a card where a new model takes 14 (614 MB) | | 12 (572 MB free, 48 MB of it for the copies; 534 MB for the new plans beside the old) |

and on a card with room for the copies too (683 MB) the split grows to 15 layers. (The 512 MB
rule hid most of this: a split is looked at once the card has 512 MB more free than after it
was built, which a few layers' copies seldom are; a large model's are a few hundred MB to a
GB, about what another process giving memory back returns.) Unit tests:
`model::dev_slot_tests` (a copy kept, freed by a reset, made again, freed with the slot),
`hybrid_tests::a_growing_split_leaves_its_copies_their_room`.

## Models larger than the card: the Gemma path and Nemotron-H checked, a split's own copies (December 24)

- **The Gemma path and Nemotron-H on a test's card** (`tests/cuda_hybrid_release_models.rs`,
  new; the checks `tests/cuda_hybrid_release.rs` makes of the Qwen path): a tiny Gemma 4 of 16
  layers (sliding and full in turn, routed experts beside the dense MLP) and a tiny Nemotron-H of
  16 blocks (`ME*-` four times). A model waiting for room for a split holds the head's weights
  alone; a build that sent up weights and then found no room (`cuda::card_spike` at a tenth of
  the model's allocations at a time, until one falls within the build) gives layers to the host
  and holds what a split of that many layers decided directly holds (Gemma: 14 layers,
  89,012,232 bytes both ways; Nemotron-H: 14 blocks, 18,971,912 bytes both ways); a split of 12
  looked at again on its card stays at 12, on a card where a new model takes 14 stays at 12, and
  grows to 15 once the card has room for its copies and its new plans beside the old ones. Both
  paths passed as they were. (The growing split's card: what the split holds besides the card a
  new model takes 15 on, plus 64 MB. A Gemma split's plans take 648 MB besides its layers with
  prompt plans of 2,048 tokens, and a growing split builds its new plans beside the old ones:
  64 MB more than a new model needs, as for the Qwen test, is no room for them.)
- **Found, not changed:** a model whose weights and plans' measured margin fit the card by a
  few MB (Nemotron-H's tiny model: 10 MB and a 512 MB margin on a card of 524 MB) is given its
  whole plans (`hybrid_split`: the margin is measured on the plans of the last layer and the
  head), which then find no room (505 MB free after the weights; the whole model's prompt plan's
  buffers 16 MB against the last block's 13), so the model runs on the host where a split of
  most of its layers would have fit. A window of a few MB above the threshold on that model;
  larger models' whole plans differ from one layer's by more. `OXINFER_GPU_PLAN_DEBUG=1` now says
  the whole decision's numbers (`[hybrid room: ... fit the card's ... MB: whole]`). (Fixed: see
  the next section.)
- **A split counts its own sessions' KV copies** (`DecodePlan::kv_copies_held`,
  `gpu::decode::kv_copies_held_by`). The room a growing split leaves for its device layers'
  copies subtracted the KV copies of every session of the process: another model's sessions
  holding more than the split counts for its own (48 MB for 12 layers) left it a quarter of
  those (18 MB for 72 MB), and it took the rest for more layers. CUDA now counts the copies per
  model (`CudaSlot::owner`: `Graph::layout_key`, else the device copy of the graph's first
  weight), and the Qwen, Gemma and Nemotron-H splits ask their step plan for their own.
  `tests/cuda_hybrid_two_models.rs` (new): the tiny Qwen3 at 16 layers split at 12 beside the
  same at 4 layers whose 48 sessions hold 72 MB of copies, looked at on a card where a new model
  takes 14 (614 MB and the small model's memory): 14 layers before, 12 now.

## Models larger than the card: whole or split near the card's size (December 24)

A model that fits the card by the room measured on its last layer's plans, and fits the card's
free memory now, has its whole plans built at the decision (the one-token plan and the prompt
plan of all of its layers, as the model builds them), measured the same way
(`HybridRoom::measure`) and dropped (`gpu::decode::hybrid_split`, `hybrid_whole_room`; each
path's `hybrid_whole_plans`): it keeps whole plans when they found room and fit the card by
their own measure, else it is split. Before, the last layer's measure decided: the whole
model's plans are larger (buffers of every layer, a prompt plan's step of 2,048 tokens where
the free memory allows it for a routed-experts graph's size), and a model past that threshold
by up to tens of MB was given whole plans that found no room, and ran on the host. A model that
fits the card but not its free memory now (the card's other users hold it) keeps the whole
decision unbuilt, its plans waiting for room as before. `OXINFER_GPU_PLAN_DEBUG=1`: `[hybrid
room: the whole model's plans take N MB besides the layers (built in S s): ... whole|split]`.
The cost is a build of the whole plans once, for models in that window only (the plans are
built again when used).

`tests/cuda_hybrid_boundary.rs` (new; RTX 5080, prompt plans of the default 2,048 tokens): the
tiny Qwen3, Gemma 4 (routed experts) and Nemotron-H at 16 layers on test cards
(`cuda::set_card`) from 8 MB below the smallest card on which the model is given whole plans to
48 MB past it, MB by MB, then every 32 MB to 2 GB past it: no plan finds no room
(`plan_no_room_count`) and a larger card never has fewer layers on the device.

| | before | now |
|---|---|---|
| Nemotron-H | whole from 524 MB: no room for the whole plans on 524-562 MB (host), whole from 563 | 15 blocks on 563-570 MB, whole from 571 |
| Qwen3 | | 14-15 layers on 617-624 MB, whole from 625 |
| Gemma 4 | | 15 layers on 929-936 MB, whole from 937 |

(The old build stopped at the Nemotron-H case. Whole plans that would have found room on
563-570 MB are a split of 15 blocks now: the measure keeps the 512 MB reserve beside the whole
plans' buffers.) `tests/cuda_hybrid_release_models.rs` no longer needs its workaround (prompt
plans of 256 tokens, plans without room counted instead of failing): it passes with the default
prompt plans and `OXINFER_REQUIRE_PLAN_ROOM`. Unit test:
`hybrid_tests::a_model_near_the_card_is_measured_whole`.

## Models larger than the card: long prompts on the card, the host layers' weights sent to it (December 24)

A split model's prompt ran its host layers on the CPU (above: Qwen3-30B-A3B's 14 of 48 layers
0.35 s of a 0.45 s 512-token prompt, Gemma 4 31B's 19 of 60 1.6 s against 0.19 s on the card's
41). Now a split keeps a prompt plan of its host layers whose weights go to the card at every
step (`Graph::card`, `src/cuda_card.rs`; the Qwen path, the Gemma path and Nemotron-H), and a
prompt of enough tokens runs every layer on the device:

- **Two slots, units of ops.** The plan's matrices are descriptors over two buffers of the card
  fixed when it is built, so its kernels are the prompt plan's own over device copies. The
  host layers' ops go in units (`gpu::decode::card_units`: runs of ops whose weights take the
  largest op's at most; a layer's routed experts alone, its attention's matrices together, a
  dense MLP's pair), consecutive units into the two slots in turn. At each step unit `u + 1`'s
  copy is queued on a stream of its own as unit `u`'s kernels are, waits for unit `u - 1`'s
  kernels (an event) and runs under unit `u`'s; the kernels wait for their unit's copy (an
  event). Each slot is as large as its own units: Qwen3-30B-A3B Q4_K_M 10 and 373 MB (the
  attention's and the experts'), Gemma 4 31B Q4_K_M 124 and 124 MB, where a layer a slot took
  2 x 384 and 2 x 314 MB.
- **From page-locked memory.** The weights' pages are registered with the driver
  (`cuMemHostRegister`, read-only where the device takes it, every page once in the process),
  and the copy engine reads them where they are. On the RTX 5080 a GGUF file's read-only mapped
  pages do not register (no read-only registration there, `CUDA_ERROR_INVALID_VALUE` without
  the flag): the units go through two page-locked buffers of the slots' sizes, the thread pool
  copying each into one while the copy engine sends the other (`OXINFER_CUDA_CARD_PIN=0` takes
  that path everywhere).
- **The prompt's pass** (`gpu::decode::card_front`): the host layers over every chunk of the
  prompt on the card plan, their KV copies in a slot of the pass's own (freed after it; the
  session's slot of the device layers gives up its copies should the pass find no room for
  its own), the residual stream down to the host, then the device layers' prompt plan as
  before. A chunk the device fails finishes on the host from there. Decode steps,
  verification and batched rows are as before.
- **When.** From `OXINFER_GPU_CARD_MIN` tokens on, by default a model's own
  (`gpu::decode::card_min_tokens`): a step's copies cost what the host layers' weights take over
  PCIe whatever the tokens, the host's layers what each token reads of them, so 16 tokens per
  weights' worth a token reads (a dense model 1, Qwen3-30B-A3B's 128 experts of which a token
  takes 8: 10.8), 64 at least: Gemma 4 31B and Qwen3-8B from 64 tokens, Qwen3-30B-A3B from 173.
- **Counted in the split's room**, first as the card plan's own buffers, slots and every
  layer's keys and values (a few layers more on the host, which decode steps paid: the first
  table below); now as what it takes past the device layers' prompt plan's arena, which it
  shares (below: the split of before on all three models).
**Bits.** A split's prompt is now the device's kernels for every layer: the whole model's
prompt plan's logits bit for bit where the steps are the same (`tests/cuda_hybrid_card.rs`),
where the split's prompts of before ran the host layers on the CPU's kernels (within the
rounding of the whole model's plans, as documented above). A prompt shorter than the
threshold is the split's of before. The same prompt gives the same bits each time; whether a
prompt takes the card plan depends on its length only, not on timings.

**Measured** on shiro (RTX PRO 6000, PCIe 5.0 x16, 96 cores), the split decided as on a card of
15,500 MiB (`OXINFER_BENCH_CARD_MB=15500 parity_bench MODEL pp=512,2048,8192 tg=64 reps=2
draft=none lookup=0 mtp=0 mmap=1`: `cuda::set_card`, a 16 GB card less what other processes
held of the RTX 5080's), the split of before (`OXINFER_GPU_CARD=0`), the new one and the whole
model on the 96 GB card alternated, two rounds, each round's median, tok/s:

| | split | pp512 | pp2048 | pp8192 | tg64 |
|---|---|---|---|---|---|
| Qwen3-30B-A3B Q4_K_M, before | 11..48 on the card | 2239, 2268 | 2781, 2761 | 2299, 2281 | 147.5, 148.9 |
| Qwen3-30B-A3B, host layers on the card | 14..48 | **3168, 3115** | **8626, 8507** | **8167, 8146** | 127.0, 129.6 |
| Qwen3-30B-A3B, whole (96 GB) | | 13722, 13575 | 18985, 19117 | 16785, 16779 | 318.5, 317.3 |
| Gemma 4 31B Q4_K_M, before | 19..60 | 435, 428 | 590, 593 | 538, 537 | 19.2, 18.9 |
| Gemma 4 31B, host layers on the card | 22..60 | **2202, 2209** | **2159, 2164** | **1794, 1797** | 17.5, 17.0 |
| Gemma 4 31B, whole (96 GB) | | 3728, 3625 | 3352, 3331 | 2694, 2688 | 64.9, 64.9 |
| Nemotron-3.5-Lightning-30B-A3B Q4_0, before | 11..52 | 1753, 1618 | 2044, 2615 | 2223, 2628 | 75.2, 74.0 |
| Nemotron-3.5-Lightning, host blocks on the card | 18..52 | **2617, 2603** | **7291, 7307** | **7360, 7356** | 52.8, 51.8 |
| Nemotron-3.5-Lightning, whole (96 GB) | | 8035, 7920 | 12392, 12057 | 12252, 12201 | 260.9, 259.9 |

Prompts 1.4x (Qwen3-30B-A3B at 512 tokens) to 5.1x (Gemma 4 31B at 512) faster; decode steps
13% (Qwen3-30B-A3B, three layers more on the host), 9% (Gemma 4 31B, three more) and 30%
(Nemotron-H, seven blocks more: a block of its routed experts alone is 685 MB, the larger
slot, and its blocks are small) slower. Where decoding matters more than long prompts,
`OXINFER_GPU_CARD=0` keeps the split of before.
The room counted besides the plans (`OXINFER_GPU_PLAN_DEBUG=1`): Qwen3-30B-A3B 2,421 MB where
it was 1,089 (946 MB for the card plan: 563 of buffers and 383 of slots; 385 MB of every
layer's keys and values), Gemma 4 31B 2,616 where it was 1,018 (704 MB: 456 and 248; 893).
The copies: 5,075 MB a step (Qwen3-30B-A3B, 14 layers) in 130-133 ms for a 64-token prompt,
38-39 GB/s; Gemma 4 31B 6,136 MB (22 layers) in 129-131 ms, 47 GB/s; at 512 tokens 138-140
and 145-148 ms, the kernels under the copies. Nemotron-H: 3,112 MB where it was 1,419 (1,668 for
the card plan, its slots 83 and 685 MB), 6,003 MB a step; a token reads 780 MB of it, so prompts
from 123 tokens on.

Where it pays, in the same split (14..48, 22..60), the host layers on the CPU
(`OXINFER_GPU_CARD_MIN=1000000`) against the card (`OXINFER_GPU_CARD_MIN=1`), and the split
of before, `pp=64,128,256,512 tg=0 reps=3`, two rounds:

| | pp64 | pp128 | pp256 | pp512 |
|---|---|---|---|---|
| Qwen3-30B-A3B, before (11..48) | 802, 786 | 1161, 1182 | 1710, 1728 | 2237, 2130 |
| Qwen3-30B-A3B, 14..48, host | 678, 680 | 977, 969 | 1471, 1467 | 1878, 1860 |
| Qwen3-30B-A3B, 14..48, card | 445, 446 | 871, 872 | **1687, 1685** | **3121, 3147** |
| Gemma 4 31B, before (19..60) | 455, 464 | 167, 196 | 374, 406 | 488, 491 |
| Gemma 4 31B, 22..60, host | 407, 416 | 162, 154 | 391, 387 | 436, 432 |
| Gemma 4 31B, 22..60, card | **447, 447** | **806, 812** | **1422, 1417** | **2231, 2221** |
| Nemotron-H, before (11..52) | 762, 769 | 1142, 1062 | 1483, 1503 | 1714, 1693 |
| Nemotron-H, 18..52, host | 583, 587 | 858, 843 | 1072, 1048 | 1173, 1164 |
| Nemotron-H, 18..52, card | 367, 367 | 715, 713 | **1375, 1385** | **2615, 2626** |

(Qwen3-30B-A3B's copies, 5 GB a step, are paid back by its host layers' CPU time from about
180 tokens on, Gemma 4 31B's (a dense model: a token reads all of its weights) under 64: the
thresholds above. Gemma 4 31B's host pass at 64 tokens is faster per token than at 128 and
more on this CPU: the CPU's prompt kernels, not the split.)

On the RTX 5080 itself (PCIe 4.0 x16 on this board, the copies through page-locked buffers:
registering the mapped file fails there), Qwen3-8B Q4_K_M with 18 of 36 layers on the card
(`OXINFER_GPU_SPLIT=18`, which counts no room), host against card, alternated twice, the
machine at load averages 63-85 (other agents' jobs: the host's numbers vary most):

| | pp64 | pp128 | pp256 | pp512 | pp2048 |
|---|---|---|---|---|---|
| host | 334, 418 | 325, 496 | 357, 604 | 403, 519 | 423, 387 |
| card | 373, 299 | **709, 449** | **1276, 913** | **2039, 1597** | **1951, 1087** |

(1,970 MB a step in 186-215 ms at 64 tokens, about 10 GB/s with the copies through the
buffers on a loaded machine and `OXINFER_GPU_PLAN_DEBUG=1`, which waits for the device after
every op.)

Checked: `tests/cuda_hybrid_card.rs` (new): the tiny Qwen3 MoE (bf16, Q4_K GGUF), Qwen3.5
(Gated DeltaNet), Gemma 4 dense and with routed experts, and Nemotron-H (`ME*-M*`) split at two
layers (`OXINFER_GPU_SPLIT=2`), 100-token prompts in steps of 32
(`OXINFER_CUDA_PREFILL_TOKENS=32`, each layer's weights sent four times): the prompt's logits
the whole model's prompt plan's bit for bit, the same twice, within the rounding of the split's
prompts of before, the host's greedy tokens after it, and every token of the prompt on the card
plan; a split the room decides (the tiny Qwen3 at 16 layers on a test card that takes 8 with the
card plan counted): no plan without room, the whole model's bits, through the page-locked
buffers too. Unit tests: `hybrid_tests::a_card_plan_sends_its_weights_in_units_of_the_largest_op`,
`a_card_plan_counts_its_buffers_slots_and_every_layers_keys` (since replaced, below). `cuda_hybrid`,
`cuda_hybrid_boundary` (now with the card plan counted: no plan without room, a larger card never
fewer device layers; it found that the room's probes left host layers' weights on the device
before the first build, now freed before it), `gpu_qwen3_moe`, `gpu_gemma_ring`,
`gpu_nemotron_short`, `cuda_plan_room`, `cuda_host_fallback` pass; `cuda_hybrid_room`,
`cuda_hybrid_release`, `cuda_hybrid_release_models` and `cuda_hybrid_two_models` (the split's
room logic on test cards of a few hundred MB, where the card plan's buffers and slots would
take most of the card) run with `OXINFER_GPU_CARD=0` and pass.

**Decode as before the card plan.** The card plan cost decode steps three to seven host
layers; three changes give the split of before back:

- **One arena for both prompt plans** (`gpu::decode::card_pair`, `cuda_card::ArenaShare`). A
  prompt's pass runs the card plan over every chunk, then the device layers' prompt plan, never
  both at once, and decode steps touch neither. The card plan is measured first (a build that
  allocates nothing, `gpu::decode::card_measure`), the device layers' prompt plan's arena made
  as large as the larger of the two and lent to the card plan: its activations at the start,
  its slots at the end. The two plans' steps take one lock; a step that finds the other plan's
  last in the arena waits for the device and zeroes it first (about a millisecond a GB, twice
  a long prompt). The room counts only what the card plan takes past that arena
  (`HybridRoom::card_extra`: its host layers' keys and values and its slots past the device
  layers' keys and values); Gemma 4 31B: nothing.
- **Routed experts in pieces** (`gpu::decode::card_pieces`). A layer's experts were one unit,
  the larger slot (Qwen3-30B-A3B 373 MB, Nemotron-H 685 MB). A card graph's GGUF or `--quant`
  q8 / q4 experts now go in pieces of experts, a piece's gate and up matrices about the
  graph's largest other op (16 MB at least, 16 pieces at most): the op becomes plan ops of its
  own, each piece's gate / up grouped GEMM over the tiles of its experts (`dmoe_group` lists
  each piece's tiles apart), then each piece's down GEMM, the activation once before the first
  and the combination once after the last, every output the whole op's arithmetic. Slots:
  Qwen3-30B-A3B 16 and 16 MB, Nemotron-H 28 and 28 MB. A step of fewer tokens than the grouped
  GEMMs take (a prompt's last, under 16) runs on a second card plan with the experts whole
  (`CudaPlan::tail`, buffers of 15 tokens, in the same arena; the room counts its slots too).
- **The card plan's steps at the most tokens** (2048 with routed experts) whatever the free
  memory: its arena is the device layers' prompt plan's, counted at those tokens, and that
  plan's check of the free memory counts the arena it is to make. (Nemotron-H's prompt plan of
  the split of before took 512-token steps, the free memory short of four times its
  activations; its card plan would have sent the host blocks' weights four times a 2048-token
  prompt.)

Measured as above (shiro, `OXINFER_BENCH_CARD_MB=15500 parity_bench MODEL pp=512,2048,8192
tg=64 reps=2 draft=none lookup=0 mtp=0 mmap=1`), the split without the card plan
(`OXINFER_GPU_CARD=0`), the card plan now, and the card plan before these changes (the build
of commit fa78b734), alternated, three rounds, the median of the rounds' medians, tok/s:

| | split | pp512 | pp2048 | pp8192 | tg64 |
|---|---|---|---|---|---|
| Qwen3-30B-A3B Q4_K_M, no card plan | 11..48 | 2248 | 2803 | 2260 | 147.5 (142.6, 147.5, 147.6) |
| Qwen3-30B-A3B, card plan now | 11..48 | **3751** | **9933** | **8866** | 146.1 (149.0, 146.1, 141.5) |
| Qwen3-30B-A3B, card plan before | 14..48 | 3142 | 8663 | 8129 | 122.5 (120.9, 122.5, 128.3) |
| Gemma 4 31B Q4_K_M, no card plan | 19..60 | 418 | 584 | 522 | 19.1 (19.7, 18.0, 19.1) |
| Gemma 4 31B, card plan now | 19..60 | **2321** | **2270** | **1865** | 19.3 (19.4, 18.4, 19.3) |
| Gemma 4 31B, card plan before | 22..60 | 2203 | 2147 | 1760 | 17.0 (17.4, 16.9, 17.0) |
| Nemotron-3.5-Lightning Q4_0, no card plan | 11..52 | 1565 | 2462 | 2377 | 73.1 (72.1, 73.1, 73.5) |
| Nemotron-3.5-Lightning, card plan now | 11..52 | **3408** | **8048** | **8227** | 72.8 (70.9, 72.8, 73.7) |
| Nemotron-3.5-Lightning, card plan before | 18..52 | 2602 | 7250 | 7324 | 51.8 (49.5, 51.8, 51.8) |

Decode steps as without the card plan (the same split; the rounds vary by 3-4%, the card
shared with the machine's live server), prompts faster than with the card plan before (its
host layers' weights now sent from the split of before's fewer host layers: Qwen3-30B-A3B
4,023 MB a step, 120 ms at 2048 tokens where 5,075 MB took 158 ms). `OXINFER_GPU_PLAN_DEBUG=1`:
Qwen3-30B-A3B nothing past the shared arena (859 MB, the device layers' prompt plan's; 69 MB
to spare), Nemotron-H 40 MB past it (the arena 996 MB: the card plan's 940 MB at 2048 tokens
and its slots; 4 MB to spare), Gemma 4 31B nothing (1,056 MB). `OXINFER_GPU_CARD_PIECES=0`: the experts
whole.

Checked: `tests/cuda_hybrid_card.rs`, now also with the experts in pieces (an expert a piece,
`gpu::decode::set_card_piece_bytes`) for the GGUF Qwen3 MoE and a `--quant q8` Nemotron-H, the
100-token prompt's last 4 tokens on the plan of the experts whole: the whole model's prompt
plan's bits; the unit tests `a_card_plan_sends_routed_experts_in_pieces`,
`a_card_plan_counts_what_it_takes_past_the_arena_it_shares`.

Not done: the room counts the device layers' prompt plan's activations as the probe's (the last
layer's and the head's at 2048 tokens), which Nemotron-H's prompt plans pass by about 40 MB
(the Mamba-2 blocks' buffers: 957 MB for the device blocks', 900 counted), taken from the
512 MB reserve; a long conversation's
host-layer KV copies still go up again at every prompt that takes the card plan (its slot is
the pass's own).

## KV rows down as the copies hold them (December 24)

A CUDA decode step (one token, a verification's tokens), a greedy chain's pass and a batched
rows step brought the step's new keys and values down as f32 rows, and the host rounded them to
half (or quantized them to q8) as they went into half (q8) caches; only prompt steps took the
copies' rows as they are. Now, where every host cache is of its device copy's format, the step's
last kernel (`dkv_pack`, in the step's graph) packs the rows as the copies hold them (`kv_put`'s
rounding: the copies' bits) into a buffer of their own, which comes down into page-locked memory
and into the host caches as it is (`KvPack`): half the bytes for half rows, 0.27 of them for q8
ones, nothing to round on the host. Prompt plans keep their staged path. `OXINFER_CUDA_KV_DOWN_HALF=0`
(or `cuda::set_kv_down_half(Some(false))`): the f32 rows, as before.

Bits: `tests/cuda_kv_down_packed.rs` (new), half and q8 copies, the tiny Qwen3 and Qwen3.5: a
prompt, one-token steps, a device chain and batched rows of three sessions give the same logits
bit for bit either way, and the sessions saved (`write_state`: the host caches' rows) are the
same bytes (19 packed steps each).

**Per step** (Qwen3-8B Q4_K_M on the RTX 5080, `OXINFER_CUDA_DECODE_TRACE=1 parity_bench MODEL
pp=512 tg=32 depth=16384 reps=1 lookup=0 draft=none mtp=0 mmap=1 gpu_chain=0`, medians of the 42
one-token steps, the trace synchronizing after the kernels):

| | bytes down | down | into the caches | in all |
|---|---|---|---|---|
| half copies, f32 rows (before) | 0.30 MB | 55 µs | 37.5 µs | 92.5 µs |
| half copies, packed | 0.147 MB | 11 µs | 36 µs | 46.5 µs |
| q8 copies, f32 rows (before) | 0.30 MB | 64.5 µs | 26.5 µs | 93 µs |
| q8 copies, packed | 0.078 MB | 8 µs | 8 µs | 15.5 µs |

(The f32 rows came down into pageable memory; the packed ones come into page-locked memory.)

**Decoding** (`parity_bench MODEL pp=512 tg=64 depth=16384 reps=3 lookup=0 draft=none mtp=0
mmap=1 gpu_kv=f16|q8`, packed and f32 rows alternated run by run, medians of 2 runs each; the
machine shared, load average 22-24):

| | packed | f32 rows |
|---|---|---|
| half, tg64 after 16,384 | 106.5, 103.8 | 105.9, 105.1 |
| q8, tg64 after 16,384 | 112.9, 113.2 | 112.1, 112.6 |

Level with half rows (46 µs of a 9.4 ms step, within the noise), 0.6% with q8 rows (78 µs of
8.9 ms: no host quantization). Batched rows save the same per row.

## Decode attention at long contexts on CUDA (December 22)

The one-token attention kernel (`dattn_body` in `cuda_decode.cu`: `dattn*_D_G`, and with it the
step's tokens `dattnt*`, batched rows `dattnr*`, QSA's `dattns*`) already split a long context
over up to 64 chunks of keys, a block of 8 warps per (KV head, chunk) with every query head of
the group in the block, and combined the chunks' partial softmax sums (`dattn_combine`). What kept
it from the memory's rate was how a warp read the keys: lane t scored key t over the whole row,
so each load instruction read 16 bytes from 32 rows 4 KB apart, and the L1 served the rest of each
line to the later instructions as long as it kept it. Timed alone over 32k positions
(`cuda::tests::dattn_bench`, below), the kernel read 165 GB/s on the GB10 and 545 on the RTX 5080
(f32 rows), where a kernel that only reads the same rows 16 bytes a lane reaches 240 and 870, and
the half rows' values were read 8 bytes a lane.

- **Keys a row of lanes each** for long ranges: LK = hd / 8 lanes a key (8 dimensions a lane,
  16 at head dimension 512), 32 / LK keys a round, each round's partial dots summed by shuffles
  and handed to lane t for key t, so a load instruction reads whole rows. The softmax and the
  combine are as before.
- **Values two keys an instruction** at head dimension 128 (each half-warp owning 8 dimensions:
  16-byte loads of half rows), the two halves' sums added at the end; other head dimensions as
  before (two keys an instruction measured slower at 64).
- **By length.** Short ranges keep lane t scoring key t (no shuffles: faster while the rows of a
  few chunks fit the L1). The long path starts at `DATTN_LONG_F32` / `DATTN_LONG_F16` keys
  (len - lo): 2048 / 8192 on a discrete card, 1024 / 1024 on the GB10 (`DPREFETCH` 0), where
  each became the faster in the timings. The choice depends on the token's own range of keys, as
  the split does, never on the launch: a step's tokens, batched rows and chains take a one-token
  step's path and bits, and the launches (grid, chunk count) are unchanged.
- **GQA.** Unchanged grouping (G query heads a block, G hd / 32 <= 16). Eight heads a block for
  64 query heads over 8 KV heads (one block a KV head) measured 3-12% slower than two blocks of
  four, which read the head's rows once from memory and once from the L2.

Kernel time a layer, Qwen3-8B's heads (32 query heads, 8 KV heads of 128), the attention and its
combine over enough layers' caches taken in turn to pass the L2 (1 GB),
`cargo test --release --lib cuda::tests::dattn_bench -- --ignored --nocapture`, µs before ->
after (at 32k, the cache's GB/s):

| positions | RTX 5080 f32 rows | RTX 5080 half rows | GB10 f32 rows | GB10 half rows |
|---|---|---|---|---|
| 512 | 19.0 -> 15.5 | 15.6 -> 14.7 | 34.3 -> 33.9 | 24.7 -> 24.5 |
| 2,048 | 26.2 -> 24.0 | 17.1 -> 16.5 | 110.5 -> 76.8 | 57.3 -> 47.0 |
| 4,096 | 55.8 -> 42.9 | 25.8 -> 25.5 | 217.1 -> 147.4 | 104.8 -> 83.3 |
| 8,192 | 113.5 -> 82.1 | 72.8 -> 50.7 | 446.3 -> 286.3 | 203.3 -> 150.1 |
| 16,384 | 249.8 -> 172.8 | 131.1 -> 101.8 | 855.6 -> 568.9 | 404.4 -> 295.4 |
| 32,768 | 493.4 -> 335.5 (544 -> 800 GB/s) | 284.1 -> 192.3 (472 -> 698) | 1678.5 -> 1105.9 (160 -> 243) | 792.6 -> 572.7 (169 -> 234) |

(On the RTX 5080 the half rows below 8,192 positions take the lane-a-key path, with the new
value reads.) On the GB10 both row types now read at the rate of the plain read (240 GB/s); a
32k step's attention is 20.6 ms of half rows (36 layers), the weights' 4.7 GB about 17 ms more.

**Decoding.** Qwen3-8B Q4_K_M, `parity_bench MODEL tg=64 depth=4096,16384,32768 reps=3 lookup=0
draft=none mtp=0` and `pp=512 tg=128 reps=5` (default `gpu_kv=f16`), the build before and after
run by run alternated, 3 runs each, tok/s (the median of each run's repetitions):

| | RTX 5080 before | RTX 5080 after | GB10 before | GB10 after |
|---|---|---|---|---|
| tg64 after 4,096 | 119.4, 138.4, 139.9 | 140.9, 142.0, 142.2 | 43.7, 43.4, 42.8 | 45.2, 45.2, 45.2 |
| tg64 after 16,384 | 71.5, 83.1, 84.1 | 86.7, 103.8, 104.0 | 29.7, 29.6, 29.3 | 33.8, 33.6, 33.7 |
| tg64 after 32,768 | 55.4, 59.4, 57.2 (best 63.8) | 61.6, 71.6, 63.3 (best 72.7) | 20.6, 20.7, 20.6 | 24.7, 24.3, 24.7 |
| tg128 after a short prompt | 152.3, 152.6, 151.8 | 146.2, 153.2, 152.0 | 50.5, 50.6, 50.6 | 50.6, 50.6, 50.7 |

With `gpu_kv=f32` on the GB10 (`depth=16384,32768 reps=2`, 2 runs each): 16k 18.8, 18.8 -> 24.6,
24.6; 32k 11.9, 12.0 -> 16.4 (best of both runs; a timing of the kernel ran beside one repetition
of the second), the 32k step 84 -> 61 ms. The RTX 5080 was shared (another agent's runs on the
card, builds on the CPU): its first runs and the 32k repetitions spread; the GB10's did not.
Prompts are unchanged (the prefill plans' tensor-core attention is another kernel; pp512 level on
the GB10, noise on the RTX 5080).

**Exactness.** `cuda::tests::decode_attention_long_matches_reference` (new): f32 and half rows,
head dimensions 64 to 512, groupings 1 to 8, a window, a ring wrapped many times, 255 to 33,000
positions with the last four tokens' on both sides of each threshold and of the chunk size's
change at 16,384: each one-token output within 2e-5 of an f64 reference over the same values, and
`dattnt*` / `dattnr*` over the four tokens give each token's one-token bits (a decision that
looked at the batch fails it; so does a wrong lane in the shuffles). `cargo test --release --lib
cuda::` passes (the half rows' kernels still give the f32 kernels' bits over the same values:
that test's lengths sit below the thresholds, and on the GB10 both thresholds are equal), and
`cuda_chain`, `cuda_rows_split`, `cuda_qwen4`, `cuda_states_kept`, `cuda_mtp`,
`cuda_plain_turn`, `gpu_gemma_ring`, `gpu_qwen3_moe` pass on the RTX 5080 as built and on the
GB10 with both thresholds at 0 (every attention on the long path).

(Left: the f16 rows at 64 query heads over 8 KV heads read 534 GB/s at 32k on the RTX 5080
against 698 at 32 heads: twice the arithmetic per byte. Past the GB10's rate, a step's attention
shrinks only with fewer bytes: 8-bit KV rows, since opt-in: [8-bit KV caches](#8-bit-kv-caches-december-23).)

## 8-bit KV caches (December 23)

Opt-in: `gpu_kv=q8` (`--gpu-kv q8`, `OXINFER_GPU_KV=q8`) keeps CUDA's copies of the attention
caches as q8 rows, and `kv_cache=q8` (`--kv-cache q8`) the host's (also asking the device for q8
copies unless `gpu_kv` is set). The host's caches follow the device's format by default, as half
ones do ([Half host caches](#half-host-caches-beside-half-device-copies-december-22)). The
default stays half rows: see the choice below.

- **Format** (`src/kv_q8.rs`). Each head row (a position's keys, or values, of one KV head) is
  `hd` int8 codes, then a half scale per block of 32, padded to 8 bytes: 136 bytes for heads of
  128 (1.0625 bytes a value; 72 for 64, 272 for 256, 544 for 512), the layout of llama.cpp's
  `q8_0` per block with the scales after the codes. A block's scale is `amax / 127` rounded to
  half, its codes `x / d` rounded to nearest even and clamped to +-127 (both divisions IEEE).
  Head rows that are not whole blocks of 32 keep half rows; QSA caches and `gpu_exact` plans
  keep f32 ones, as before. Metal has q8 copies too since December 24 ([below](#metal-m3-ultra)).
- **Writes.** The RoPE kernels (`dqk_rope*`) quantize a block of 32 by warp shuffles as they write
  the copy; the host quantizes a step's f32 rows the same way (`kv_q8::quant_rows`, in vector code:
  AVX-512, AVX2, NEON), or takes the copy's q8 rows down as they are (prompt steps): the host's rows
  are the device's bits whichever way a row came, so a session saved, read back and copied up
  again decodes on with the same bits (`tests/cuda_q8_kv.rs`, both ways of bringing rows down).
- **Reads.** `dattnq_*`, `dattntq_*`, `dattnrq_*` (one token, a step's tokens, batched rows: the
  chains, graphs and verification passes run them) and the prefill plans' `dfattnq_D`,
  `dfattnxq_D`, `dfattn2q_D` widen a row exactly (code times scale is exact in f32) as they load
  it: each gives its f32 kernel's bits over f32 rows of the widened values (`cuda::tests`), so a
  step's tokens, batched rows and chains give the one-token steps' bits as the f32 and half rows'
  do (`decode_attention_long_matches_reference` on both sides of the long-context path,
  `gpu_gemma_ring` with q8 rings, and `cuda_chain`, `cuda_rows_split`, `cuda_plain_turn`,
  `cuda_states_kept`, `cuda_qwen4`, `cuda_mtp`, `cuda_kv_room`, `cuda_host_fallback`,
  `gpu_qwen3_moe` under `OXINFER_GPU_KV=q8`). The one-token kernels take the f32 rows' long-path
  threshold and arithmetic on both paths, so a q8 step gives the f32 kernel's bits at every length.
  Decode and prompt rows both arrive by `cp.async` as q8 rows and are widened from shared memory.
- **CPU attention** over q8 caches (`kv_q8::attend`: fallbacks, CPU-only sessions with
  `kv_cache=q8`) is the f32 attention's arithmetic over the widened rows: `kernels::dot`'s scores
  (8 lanes summed in order), `axpy`'s sums in key order, `softmax_inplace`, so a q8 cache gives
  the bits `attention_ext` gives over an f32 cache holding the widened rows. Since December 24
  (below) keys and values are widened a chunk of about 32 KiB at a time into L1 and taken there by
  the f32 kernels (AVX-512 and NEON key tiles, `kernels::dots`, `weighted_values_add`); rows are
  split over groups, key chunks and column blocks without changing any sum, so a prompt's tokens,
  verification passes and batched rows give each row the bits of its one-token step
  (`model::tests::q8_cache_steps_rows_and_prompts_agree`, now bit for bit against the f32 cache
  of the widened rows, `kv_q8::tests`).
- **Snapshots** write q8 sections (`name.kq` / `name.vq`, the rows' bytes); the footer's `kv` says
  `q8` (or `mixed`). f32 rows load into q8 caches quantized as the device quantizes them (the
  rows a q8 session computes); q8 rows into f32 or half caches and half rows into q8 caches are
  refused, as half rows into f32 caches were (`engine::tests::snapshot_kv_q8_recorded_quantized_mismatches_refused`).

**Memory.** Qwen3-8B (36 layers of 8 KV heads of 128): 144 KiB a position as half rows, 76.5 KiB as
q8 ones (53%). The `KV copies for N positions` line of `OXINFER_CUDA_DECODE_TRACE=1`, one session
(the host's caches the same bytes, `kv_q8_check`'s `host caches after the prompt`):

| prompt | positions of room | f32 rows | half rows | q8 rows |
|---|---|---|---|---|
| 16,384 tokens | 18,688 | 5,511 MB | 2,756 MB | 1,464 MB |
| 32,768 tokens | 37,120 | 10,947 MB | 5,474 MB | 2,908 MB |

Gemma 3 4B (heads of 256) after a 16,384-token prompt: 2,603 MB of host caches as half rows, 1,383 MB
as q8 ones.

**Decode attention.** `cuda::tests::dattn_bench` (Qwen3-8B's heads, the attention and its combine
over enough layers' caches to pass the L2), µs a layer (GB/s of the rows read):

| positions | RTX 5080 half rows | RTX 5080 q8 rows | GB10 half rows | GB10 q8 rows |
|---|---|---|---|---|
| 512 | 12.9 | 10.1 (first version 11.1) | 24.5 | 17.2 (ring alone 18.5, first version 22.6) |
| 2,048 | 16.5 | 12.8 (15.7) | 46.5 | 30.7 (33.6, 36.0) |
| 4,096 | 25.3 | 19.1 (21.4) | 83.1 | 50.1 (54.5, 64.2) |
| 8,192 | 50.5 | 35.2 (43.9) | 149.7 | 85.9 (97.8, 104.6) |
| 16,384 | 100.7 | 59.5 (83.5) | 295.5 | 165.2 (187.6, 204.8) |
| 32,768 | 192.3 (698 GB/s) | 101.0, 706 GB/s (150.7, 473 GB/s) | 571.9 (235 GB/s) | 315.3, 226 GB/s (381.7, 187 GB/s; 393.8, 181 GB/s) |

(f32 rows at 32k: 335.3 µs on the RTX 5080, 1,102.4 on the GB10.) The first version ran the half
kernel's lanes and rounds over half the bytes: on the long path a warp had one round's row pieces
in flight (272 bytes at heads of 128), and moving the loads earlier, wider value lanes, registers
for the queries, other thresholds or a faster int8 widening changed nothing measurable. q8 rows
have their own kernel now (`dattnq_body`, heads up to 256): each warp copies the rows it will read
by `cp.async` into a ring of 5 pieces of about 1 KB (its keys' pieces, then its values', a piece
copied as one is read; two blocks an SM, 45 KB of shared memory each), and heads up to 128 score
their keys a lane a key from shared memory on both paths, the long path's 16 partial dots summed
in the tree its shuffles summed them in, without the shuffles. Its sums are the f32 kernel's, so
q8 rows now take the f32 rows' long-path threshold (`DATTN_LONG_Q8` = `DATTN_LONG_F32`: 2,048
keys on a discrete card, 1,024 on the GB10) and a q8 step gives the f32 kernel's bits at every
length (`half_cache_attention_matches_f32_rows_of_its_values`, now with a 2,100-key step). Heads
of 256 (Gemma 3 4B's 8/4) at 32k on the RTX 5080: 136.0 -> 112.6 µs. Heads of 512 keep the first
kernel (the ring of 2-row pieces was slower there).

On the RTX 5080 the q8 kernel reads at the half one's rate. On the GB10 the ring alone gained less
(3% at 32k, 6-18% below) and stayed at 187 GB/s against the half rows' 235: not the occupancy (two
blocks an SM fit), not the arithmetic (the ring's copies alone, no arithmetic, read 193 GB/s),
not the depth of the ring or the copies' width (8, 4 or 16-byte `cp.async`, 4 or 5 pieces: the
same or slower). It was where the rows lie: a head row of keys is 136 of every 1,088 bytes (8 KV
heads of 128), so the first and last 128-byte lines of each row are shared with the next KV head's
block, and the GB10's L2 filled such lines from memory a part at a time (`ncu`: 2.07 sectors an L2
request, against 3.95 for whole lines; the sectors filled were the data's, no more). The same
copies over rows of 128 bytes read 231 GB/s (`dattn_bench` with the row size changed), over each
block's rows laid end to end 231 too, over whole positions (all 8 heads' rows a warp) 224 with an
eighth of the blocks. So on the GB10 (`DQ8_L2PF`, the integrated device's module) each warp now asks
the whole lines of a piece's rows into L2 (`prefetch.global.L2`, a lane a line) just before the
piece's copies: 32k 381.7 -> 315.3 µs a layer (226 GB/s), 16k 187.6 -> 165.2, 4k 54.5 -> 50.1;
heads of 256 (8/4) at 32k 367 -> 325, heads of 64 (32/8) 221 -> 177. Slower: the lines of the
pieces 4, 8 or 16 ahead (340, 366, 381 µs at 32k), the lines asked after the copies (378), the
split's whole run of rows asked into L2 by its blocks a slice each (344, and 394 at heads of 256,
whose splits outgrow the L2), `cp.async`'s `L2::64B` / `L2::128B` / `L2::256B` hints (no change).
On the RTX 5080 the prefetch cost 0.5-1% (32k 101.0 -> 101.8 µs), so its module keeps the kernel
without it. Heads of 512 keep `dattn_body_x`: the prefetch slowed it there (32k, 8/1: 302 -> 381
µs), and so did the ring (436-459), and two query heads a block (`dattnq_16_2`: 311); its q8 rows
read 118 GB/s at 32k against the half rows' 161 (302 against 418 µs a layer; since then 180 GB/s:
*q8 rows at heads of 512* below). The prompt kernel
`dfattn2q_D` reads its tiles many times over from L2 and gains nothing from it on the GB10 either
(`fattn_bench`, 2,048 queries after 14,336: 8,058 / 8,076 -> 8,363 / 8,390 µs; `dfattn2h_128`
6,968 / 6,991).

**Heads of 512 two to a block** (December 24, later; Gemma 4's global layers). The one-token
kernels (`dattn*_16_*`) took one query head a block. Over f32 and half rows they now take two where
the GQA group is even (`attn_grp` in `cuda_decode.rs`): a key or value row's registers serve both
heads, and a KV head's rows are read by half as many blocks. Each head's arithmetic is the one-head
block's, so the bits are the same (`half_cache_attention_matches_f32_rows_of_its_values` compares
`dattn_16_1` with `dattnh_16_2` and `dattnth_16_2`). `dattn_bench`, µs a layer, one head a block ->
two (two alternated runs, alike to 1%):

| heads (query / KV), positions | RTX 5080 half rows | GB10 half rows | RTX 5080 f32 rows | GB10 f32 rows |
|---|---|---|---|---|
| 8/1, 4,096 | 42.6 -> 31.4 | 61.3 -> 59.6 | 57.0 -> 42.4 | 159.2 -> 131.3 |
| 8/1, 16,384 | 119.6 -> 99.7 | 213.0 -> 190.3 | 187.0 -> 131.7 | 595.0 -> 544.7 |
| 8/1, 32,768 | 215.0 -> 179.3 | 408.3 -> 358.8 | 354.4 -> 245.6 | 1,162.6 -> 1,063.4 |
| 8/2, 32,768 | 248.9 -> 204.7 | 603.9 -> 595.5 | 395.5 -> 347.0 | 2,217.3 -> 2,099.4 |
| 16/2, 4,096 | 73.8 -> 49.2 | 111.8 -> 110.1 | 100.1 -> 70.5 | 300.7 -> 271.9 |
| 16/2, 32,768 | 368.9 -> 336.3 | 780.4 -> 700.8 | 633.1 -> 456.5 | 2,268.4 -> 2,118.8 |

(4/1, no model's shape: RTX 5080 half rows 157.7 -> 108.3, GB10 307.5 -> 323.6; four heads a block
were 1.4-2x slower.) q8 rows keep one head a block at 512: two were 2-4% slower on both devices
(GB10 8/1 at 32k 292.3 -> 300.3, 16/2 561.5 -> 583.8; RTX 5080 8/1 162.5 -> 168.3, 16/2 293.7 ->
300.1), and so were 16-byte loads of the codes (rows of 544 bytes are 16-byte aligned), widening by
a float bias (`prmt` into 2^23 + code, less 2^23 + 128) instead of an int-to-float conversion
(162 -> 207 µs on the RTX 5080), two or four key rounds unrolled, and launch bounds of 2-4 blocks.
q8 rows at heads of 512 stay at 122 GB/s on the GB10 (8/1, 32k: 292 µs against the half rows'
359) and 219 on the RTX 5080 (163 against 179).

**q8 rows at heads of 512** (December 24, later). Why they stayed at 122 GB/s on the GB10: `ncu`
on `dattnq_16_1` (8/1, 32k) showed its warps waiting on their loads (long scoreboard, half the
cycles between issues; 0.45 warps of 4.6 eligible a scheduler), not on the memory's rate (37% of
it). On the long path each key round of a warp loaded one row (544 bytes) and waited for it before
the next round's, the codes by two 8-byte loads a lane 16 bytes apart (half of each 32-byte sector
an instruction moved), and with one head a block each of a KV head's 8 query heads read its rows
from L2 again (283 MB of L2 reads for 35.6 MB of rows a layer). The long path of q8 rows at 512
(`Q8X` in `dattn_body_x`) now loads a lane's 16 codes at once and the next key's codes and scale
while it scores the current key, the value rounds take 8 keys an unrolled pass (4 before), and two
heads take a block as over f32 and half rows (`attn_grp`). The same products and sums in the same
order: the f32 kernel's bits (`half_cache_attention_matches_f32_rows_of_its_values`, now with
heads of 512 on the long path, one token and a step's 9; `decode_attention_long_matches_reference`;
`cuda::` tests on the GB10, 64 passed). `dattn_bench`, µs a layer, before -> after (two alternated
runs, alike to 1%; half rows beside):

| heads (query / KV), positions | GB10 q8 rows | GB10 half rows | RTX 5080 q8 rows | RTX 5080 half rows |
|---|---|---|---|---|
| 8/1, 4,096 | 52.2 -> 37.5 (118 GB/s) | 61.2 | 34.0 -> 23.5 | 31.4 |
| 8/1, 16,384 | 165.8 -> 111.4 (160 GB/s) | 194.5 | 90.8 -> 56.4 | 99.6 |
| 8/1, 32,768 | 299.7 -> 198.6 (180 GB/s) | 358.6 | 162.4 -> 94.4 (378 GB/s) | 182.9 |
| 8/2, 32,768 | 373.2 -> 332.0 (215 GB/s) | 556.0 | 166.8 -> 111.3 | 208.1 |
| 16/2, 4,096 | 96.0 -> 66.1 | 109.7 | 48.5 -> 27.2 | 49.2 |
| 16/2, 32,768 | 569.0 -> 389.4 (183 GB/s) | 688.0 | 293.4 -> 168.9 | 332.1 |

At 32k (8/1) on the GB10, step by step: the loads ahead and the 16-byte codes with one head a
block 300 -> 243 µs, with two heads 209, the values 8 keys a pass 199. Slower: the codes of 4 or 8
keys ahead (290, 313: 128 registers a thread already, two blocks an SM), launch bounds of 3 or 4
blocks (spills: 284-624), the value rows' codes loaded ahead in registers (261-399), each row's
128-byte lines asked into L2 (`prefetch.global.L2`: 382), four heads a block (700), 16 or 32 keys
of values a pass (287, 290), the queries in registers with the old rounds (304). q8 rows of 512
now read faster than half ones a layer on both devices (0.55x the half rows' time at 32k on the
GB10, 0.52x on the RTX 5080); their rate stays under the heads of 128's (226 GB/s on the GB10).
Gemma 4 E4B Q4_K_M (8 query heads on 2 KV heads of 512 in 7 of its 42 layers), GB10, `parity_bench
MODEL pp=512 tg=64 depth=16384,32768 reps=3 gpu_kv=q8 lookup=0 draft=none mtp=0`, before and after
run by run alternated, medians, tok/s: after 16,384 61.0 / 63.6 / 63.7 -> 65.0 / 64.5 / 64.4, after
32,768 58.2 / 59.4 / 59.4 -> 60.4 / 60.5 / 60.2 (the first run of the day slower; 1-2% from the
second on, the global layers being a sixth of the model's).

**Decoding** (Qwen3-8B Q4_K_M, `parity_bench MODEL pp=512 tg=64 depth=4096,16384,32768 reps=3
lookup=0 draft=none mtp=0 mmap=1 gpu_kv=f16|q8`, the two run by run alternated, medians of each
run; tg128 after a short prompt `pp=512 tg=128`, `reps=5` on the RTX 5080, 3 on the GB10):

| | RTX 5080 half | RTX 5080 q8 | GB10 half | GB10 q8 |
|---|---|---|---|---|
| tg64 after 4,096 | 141.9, 141.3 | 146.6, 146.0 (first kernel 145.6, 146.2) | 45.0, 45.1 | 47.2, 47.2 (46.3, 46.3); lines asked whole 46.4, 46.4 |
| tg64 after 16,384 | 106.5, 106.4 | 120.6, 121.2 (113.3, 113.5) | 33.3, 33.8 | 37.6, 37.5 (37.4, 37.3); lines asked whole 38.7, 39.0 |
| tg64 after 32,768 | 74.9, 74.4 | 99.3, 99.6 (84.6, 84.7) | 24.6, 24.6 | 30.0, 30.0 (30.0, 30.2); lines asked whole 31.7, 32.2 |
| tg128 after a short prompt | 154.3, 154.8 | 156.5, 157.4 | 50.4, 50.4 | 51.2, 51.2 |
| pp512 | 7438, 7461 | 7175, 7381 | 3183, 3151 | 3224, 3197 |
| pp2048 | 6994, 7298 | 7044, 7095 | 3193, 3198 | 3220, 3239 |
| pp16384 | 5059, 5148 | 4987, 5072 (4947, 4943) | 2638, 2641 | 2582, 2587 (2577, 2581) |

(Measured again after the q8 kernels of their own, December 24, `reps=3` throughout. RTX 5080
prompts: `pp=512,2048,16384 tg=1 reps=3`, runs of their own; its decode and pp16384 rows are a
second alternated pair of runs, the first pair having been disturbed by other jobs: tg64 after
32,768 half 68.1 / 74.3, q8 100.6 / 100.2; pp16384 half 4659 / 5176, q8 4802 / 4958. The first
kernel's numbers in parentheses, from the runs before.) 32k decoding 1.33x faster on the RTX 5080
(1.13x with the first kernel), 1.22x on the GB10 (16k 1.14x / 1.12x, 4k 1.03x / 1.05x), where a
step reads 5.5 GB of half rows against 4.7 of weights. (RTX 5080 shared with other agents' jobs,
load averages 7-25; GB10 beside the live cluster server, load average below 1.)

GB10, the decode kernel asking its rows' lines into L2 whole (December 24, later; `pp=512 tg=64
depth=4096,16384,32768 reps=3 gpu_kv=q8`, the kernel before and after run by run alternated, then
one `gpu_kv=f16` run; load averages 3-8 from other agents' jobs beside the live server): before
46.9, 46.4 / 37.3, 37.0 / 29.4, 29.4 tok/s after 4k / 16k / 32k, after 46.4, 46.4 / 38.7, 39.0 /
31.7, 32.2; half rows 44.3 / 33.3 / 24.5 that day. 32k decoding 1.30x the half rows' (was 1.20x
that day, 1.22x above), 16k 1.17x.

**Prompts:** the prefill plans' attention over q8 rows widens each tile into shared memory before the
tensor cores (f16 operands as before), which costs more than taking half rows as they are. It
widened each staged tile into one f16 buffer pair between two barriers, every warp waiting;
`dfattn2q_D` now keeps two f16 pairs as half rows do, each thread copies its own codes and the
scales they need (so no barrier between its copies and its reads) and, after its own MMAs of a
tile, widens its part of the next one into the other pair (in f16 pairs: the code by byte
permutes, times the half scale, the exact product rounded once: the same f16 values) and copies
its part of the one after: one barrier a tile. `cuda::tests::fattn_bench` (1,024 queries after
15,360) `dfattn2q_128` 3,724 -> 3,611 µs against `dfattn2h_128`'s 3,466 on the RTX 5080 (7.5% ->
4.2% slower), 4,631 -> 4,559 against 3,900 on the GB10; heads of 64 1,028 -> 1,037 (against 946:
a 4-byte spill at the 128 registers that kernel gets). `dfattnq_D`, 8 values a thread, beat
`dfattnh_D` (Gemma 3's heads of 256 after 7,168: 1,145 against 1,294 µs). A 16k prompt is 1-2%
slower on the RTX 5080 (3-4% before), 2% on the GB10, shorter ones level. (First version, before
the tiles were staged by `cp.async`: pp16384 3,861 against 5,153; and before the host rounded in
vector code, 0.45 ms of every token went into rounding: tg128 144 against 154.)

Later the same day each thread took one row's run instead (`dfattn2q_D`): D / 4 codes of a row of
the tile's keys and as many of its values, with one or two words of scales, where it had copied 8
codes of four rows and a scale word for each (16 copies a tile -> 10 at heads of 64, 12 at 128; a
row's address worked out once). At heads of 128 its codes are 4 chunks of 8 at columns 32 k + qc
(a warp's copy reads 32 bytes in a run of each of 8 rows), widened between its P V MMAs, a chunk
after each 16 keys' MMAs: after them, every warp widened at once (the tile's barrier lines them
up) and the tensor cores waited; at heads of 64 (two blocks an SM, whose warps overlap anyway) 16
codes in a run, widened after the MMAs. The staged codes' rows are 16 bytes padded so a quarter
warp's 16-byte reads and writes take every bank once. The same f16 values (the exactness test
above passes). `fattn_bench`, µs, two or three alternated runs:

| kernel, queries after cached | RTX 5080 before -> after | RTX 5080 half rows | GB10 before -> after | GB10 half rows |
|---|---|---|---|---|
| `dfattn2q_128`, 2,048 after 14,336 | 6,161 / 6,106 / 6,075 -> 5,964 / 5,898 / 5,849 | 5,830-5,868 | 8,157 / 8,152 -> 7,788 / 7,823 | 6,975 / 7,003 |
| `dfattn2q_64`, 1,024 after 15,360 | 2,022 / 2,023 / 2,019 -> 1,937 / 1,902 / 1,894 | 1,846-1,864 | 2,699 / 2,723 -> 2,397 / 2,406 | 2,294-2,307 |

On the GB10 the q8 tiles at heads of 128 went from 17% slower than half rows to 12%, at heads of 64
from 17% to 4%; on the RTX 5080 they are level at 128 and 2-3% slower at 64. Slower or no better on
the GB10 (heads of 128, 2,048 after 14,336): the new layout widened after the MMAs (8,226), 32 codes
in a run a thread (8,264), waiting for the next tile's copies just before the first chunk rather
than before the tile's MMAs (7,843), and widening between the MMAs at heads of 64 (2,628 against
2,397). What remains at 128 is the widening itself: a block an SM (100 KB of shared memory), and
the MMAs to issue beside it. Int8 MMAs for Q K^T would need the queries in int8 and the scales
applied after the sums, not the f16 products of the f32 kernel: not the documented bits.

A whole 16k prompt (Qwen3-8B Q4_K_M, `parity_bench MODEL pp=16384 tg=1 reps=3 gpu_kv=f16|q8`,
the kernel before and after and the half rows run by run alternated, medians, tok/s): GB10 q8
before 2,653 / 2,587 / 2,593, after 2,638 / 2,615 / 2,615, half rows 2,645 / 2,639 / 2,642 (beside
the live server, load average 2); RTX 5080 q8 before 4,813 / 4,838, after 4,864 / 4,820, half rows
5,132 / 4,964 (load averages 23-30 from other agents' builds: within the noise). The attention is
a part of a 16k prompt's time; q8 prompts now run at the half rows' rate within 1% on the GB10.

Gemma 4 E4B Q4_K_M (8 query heads over 2 KV heads of 512 in its global layers), heads of 512 two
to a block: `parity_bench MODEL pp=512 tg=64 depth=16384,32768 reps=3 gpu_kv=f16`, before and after
alternated, medians, tok/s: GB10 after 16,384 59.5 / 57.9 -> 59.2 / 59.0, after 32,768 52.4 / 51.4
-> 52.9 / 52.9 (q8 rows 60.9 / 60.8 and 56.7 / 57.1); RTX 5080 after 16,384 144.0 / 143.0 -> 153.0 /
152.0, after 32,768 133.1 / 131.2 -> 131.1 / 131.8 (q8 rows 158.6 / 156.1 and 133.6 / 136.5; the
RTX 5080 runs beside other agents' builds). Only 7 of its 42 layers are global (heads of 512); the
other 35 attend over windows of 512 positions with heads of 256, so the kernel's gain shows little
in a step.

**Against llama.cpp's q8_0 caches** (llama.cpp master `532f04b`, 2026-12-23, CUDA build for
sm_120; `llama-bench -m Qwen3-8B-Q4_K_M.gguf -ngl 99 -fa 1 -ctk T -ctv T -p 0 -n 64 -d
4096,16384,32768 -r 3` and `-p 512,2048,16384 -n 0`, T f16 or q8_0, the two alternated, two runs
each; oxinfer the `parity_bench` runs above; RTX 5080, tok/s):

| | llama.cpp f16 | llama.cpp q8_0 | oxinfer half | oxinfer q8 |
|---|---|---|---|---|
| tg64 after 4,096 | 146.3, 146.2 | 142.1, 138.4 | 141.9, 141.3 | 146.6, 146.0 |
| tg64 after 16,384 | 112.5, 111.6 | 110.4, 108.9 | 106.5, 106.4 | 120.6, 121.2 |
| tg64 after 32,768 | 83.5, 81.7 | 85.0, 83.9 | 74.9, 74.4 | 99.3, 99.6 |
| pp512 | 8846, 8770 | 8675, 8593 | 7438, 7461 | 7175, 7381 |
| pp2048 | 8690, 8536 | 8340, 8237 | 6994, 7298 | 7044, 7095 |
| pp16384 | 6691, 6660 | 6371, 6408 | 5059, 5148 | 4987, 5072 |

llama.cpp's q8_0 caches barely change its decoding (1.02x at 32k, slower below) and cost its
prompts 2-5%; oxinfer's q8 rows decode 1.18x faster than llama.cpp's q8_0 at 32k and 1.10x at 16k
(its half rows 0.90x / 0.95x of llama.cpp's f16). Prompts stay llama.cpp's (1.27-1.31x at 16k,
either format).

**Accuracy.** `examples/kv_q8_check MODEL TEXT P 256 --gpu` (new; the text `docs/performance.md`,
`docs/qwen.md` and `docs/sessions.md` concatenated): a P-token prompt, then 256 tokens of the text
fed one at a time, the KL divergence of the q8 run's next-token distribution from the half run's
at each of the 257 positions (the device's copies and the host's caches of each format), the
argmax, and 256 greedy tokens from the prompt with each; `--half` gives half rows against f32
ones, the same measure of the half rows' own rounding:

| model, device | prompt | half vs f32: KL mean / median / max | q8 vs half: KL mean / median / max | argmax agrees (q8) | greedy tokens before the first difference (half / q8) |
|---|---|---|---|---|---|
| Qwen3-8B Q4_K_M, RTX 5080 | 512 | 2.1e-4 / 4.3e-5 / 2.6e-3 | 6.4e-4 / 1.3e-4 / 5.3e-3 | 254 / 257 | 57 / 18 |
| Qwen3-8B Q4_K_M, RTX 5080 | 16,384 | 2.8e-4 / 2.1e-4 / 2.0e-3 | 9.0e-4 / 6.0e-4 / 7.0e-3 | 254 / 257 | 52 / 39 |
| Qwen3-8B Q4_K_M, GB10 | 512 | | 6.8e-4 / 1.4e-4 / 1.2e-2 | 256 / 257 | 18 |
| Qwen3-8B Q4_K_M, GB10 | 16,384 | | 1.1e-3 / 6.5e-4 / 1.4e-2 | 253 / 257 | 118 |
| Gemma 3 4B it Q4_K_M, RTX 5080 | 512 | 5.7e-4 / 3.5e-5 / 2.9e-2 | 1.1e-3 / 8.0e-5 / 1.5e-2 | 254 / 257 | 28 / 28 |
| Gemma 3 4B it Q4_K_M, RTX 5080 | 16,384 | 5.8e-4 / 1.2e-4 / 6.5e-2 | 9.0e-4 / 2.9e-4 / 2.5e-2 | 254 / 257 | 5 / 5 |

(Qwen3-8B q8 against f32 rows at 512: 5.9e-4 mean, Gemma 3 4B 1.1e-3.)

So q8 rows move the distributions about 2-3 times as far as half rows do, and the distance does
not grow with the context. Most of it is the keys': on the CPU (Qwen3-8B, 512-token prompt,
against f32 caches, the rows rounded to q8 and back in an f32 cache), q8 keys alone KL 5.8e-4, q8
values alone 2.8e-4, both 6.5e-4; so q8 keys with half values would not buy the accuracy back
(and f16 keys with q8 values save a quarter of the bytes, not half).

**CPU.** With `kv_cache=q8` on the CPU alone (Threadripper 9970X, `device=cpu`, Qwen3-8B, one run each
of f16 / q8 caches): pp512 695 / 620 tok/s, tg32 after 4,096 13.7 / 13.4, after 16,384 8.9 / 8.9.
The q8 attention then widened every key once per group of query rows and took a dot product per
row, with none of the half caches' key-tile kernels: prompts read slower.

**CPU, December 24: the f32 kernels over widened chunks.** `kv_q8::attend` now widens a group's
keys and values a chunk of about 32 KiB at a time into L1 and runs the half caches' kernels on
them (key tiles on AVX-512 and NEON, `kernels::dots` for rows that see part of a tile,
`weighted_values_add` with a token's heads side by side), with `kernels::dot`'s 8 lanes in place
of the former 16-lane tree: a q8 cache gives the bits of an f32 cache of the widened rows. VNNI's
`vpdpbusd` or NEON's `sdot` over the codes would need the queries rounded to 8 bits, other scores
than the f32 rows give, so the rows are widened instead. Attention alone
(`kv_q8::tests::attend_bench`, Qwen3-8B's 32 heads on 8 of 128, ms a layer, median of 5, two
alternated runs of the builds before and after, half caches beside):

| | DGX Spark before | after | half | 9970X before | after | half |
|---|---|---|---|---|---|---|
| 512 tokens ending at 512 | 14.8 / 13.5 | 4.1 / 4.2 | 3.8 | 16.2 / 16.5 | 5.8 / 7.7 | 2.5-7.1 |
| 512 tokens ending at 4,096 | 189 / 189 | 55.6 / 55.6 | 52.5-53.4 | 152 / 171 | 41 / 31 | 32-40 |
| 512 tokens ending at 16,384 | 778 / 776 | 232 / 232 | 222-226 | 670 / 735 | 152 / 174 | 178-186 |
| 4 tokens at 16,384 | 7.3 / 9.0 | 3.8 / 3.7 | 8.3-8.5 | 14.0 / 13.4 | 13.5 / 11.3 | 20-26 |
| 1 token at 16,384 | 2.16 / 2.41 | 1.62 / 1.58 | 1.7-2.1 | 5.5 / 7.3 | 6.4 / 5.7 | 5.1-9.0 |

(The Spark quiet, load 2-6; the 9970X shared with other jobs at a load of 67-77, so its rows
scatter.) Whole runs, `parity_bench MODEL pp=... depth=... tg=32 reps=1|2 device=cpu
kv_cache=q8|f16`, the three builds alternated, tok/s:

| | before (q8) | after (q8) | half |
|---|---|---|---|
| DGX Spark pp4096 | 57-80, 89-94 | 115-149, 173 | 163-165, 95-105 |
| DGX Spark pp16384 | 32.3 | 70.9, 78.7 | 66.8, 80.5 |
| DGX Spark tg32 after 4,096 | 15.3-16.2 | 18.2, 17.8-18.1 | 18.5 |
| DGX Spark tg32 after 16,384 | 7.9 | 10.2, 10.4 | 11.4, 11.1 |
| 9970X pp4096 (median of 8 runs) | 195 | 357 | 393 |
| 9970X pp16384 | 65.6, 49.3 | 176.6, 93.1 | 197.1, 144.5 |

So q8 prompts went from about half the half caches' rate to level with them on the Spark and
within about 10% on the 9970X, and q8 decoding after 16k from 0.7x to 0.92x of the half caches'
on the Spark. The 9970X's decode runs (4-11 tok/s, scattered over 2x by the other jobs' load)
measured nothing either way and are left out.

**CPU, December 24 (later): the q8 decode after 16k.** `perf` on one-token steps of Qwen3-8B
Q4_K_M after 16,573 tokens (DGX Spark, `--device cpu --kv-cache q8`, a saved session resumed, 128
tokens): the q8 attention's value phase (`values_body`, a task per KV head and 32 columns) 26% of
the samples, widening the keys (`kv_q8::widen`) 9%, their tiles (`attn::score_key_tile`) 9% and
`score_chunk` 3%; the half caches' value phase 34% (`attend_shared`), their scores 16%. Two
causes: `dequant_row`'s loop compiled scalar on aarch64 (a `scvtf` and an `fmul` a value), and
was vectorized in one build and not the next as the code around it changed; and `values_body`'s
sums (4 rows of 32 columns: every NEON register) went through memory, each key's widened 32
values too, waiting on each new row's lines. On aarch64 the rows are now widened in NEON
registers (`dequant_row_neon`, 16 codes at a time), and the value phase (`values_neon`) takes 16
columns of up to 4 rows in registers over runs of 128 keys (the sums kept in the outputs between
runs; each column's sum still from zero in key order, a multiply then an add), a task taking 64
columns where that leaves at least half as many tasks as threads (one-token steps of Qwen3-8B: 16
tasks). The same bits (`model::tests::q8_cache_steps_rows_and_prompts_agree` against the f32
cache of the widened rows, `kv_q8::tests`). `kv_q8::tests::attend_cold_bench` (new: one token
over 36 layers' caches at 16k in turn, Qwen3-8B's heads, the test's allocator, so 4 KiB pages): q8
1.56-1.62 -> 1.35 ms a layer (scores 0.59 -> 0.41, values 0.91 -> 0.83), half caches 1.50-1.58.

`parity_bench MODEL pp=512 depth=4096,16384 tg=32 reps=1 device=cpu kv_cache=q8|f16 lookup=0
draft=none mtp=0`, before, after and half caches run by run alternated, two rounds, tok/s (the
Spark otherwise idle but for a download's `curl`s and the live server; each run's load average,
18-20, its own prefill's):

| | q8 before | q8 after | half caches |
|---|---|---|---|
| tg32 after 4,096 | 17.8, 18.1 | 18.6, 18.4 | 18.1, 18.5 |
| tg32 after 16,384 | 10.5, 10.5 | 11.2, 11.3 | 10.8, 10.7 |
| pp512 | 245.2, 240.8 | 239.4, 241.4 | 240.4, 234.6 |

So q8 decoding after 16k is 1.07x what it was and 1.05x the half caches' (0.95x before). Slower
or no better: asking rows 8-32 ahead into L1 (`prfm`; resumed sessions 10.8-11.1 against 11.5
tok/s), widening the keys straight into the tiles with no chunk between (10.7-10.8 against
11.1-11.3), 32 columns a task (2-3% slower), 128 (20% slower), runs of 64 or 256 keys (alike).
(`parity_bench`'s default speculative lookup accepts drafts from the cycled corpus at rates that
differ with the rounding: q8 23.0 against half 11.7 tok/s after 16k; hence `lookup=0` above. A
session resumed from a file decoded with half caches at 9.5-10.2 tok/s, against 10.7-11.2 after
its own prompt, not looked into; q8 caches at 10.4-10.7 either way before the change.)

**The choice: opt-in.** q8 rows make long-context decoding faster: 1.33x at 32k and 1.14x at 16k
on the RTX 5080, 1.22x / 1.12x on the GB10; prompts are level to 2% slower, and every context halves its KV memory again (a 32k session of Qwen3-8B in 2.9 GB of
the card instead of 5.5: on a 16 GB card, room for about twice the context beside the weights).
The price is a KL of 6e-4 to 1.1e-3 against half rows, 2-3x the half rows' own. That is the
setting for memory-bound long contexts, not a default; `gpu_kv=q8` and `kv_cache=q8` take it.

Left: the 9970X's CPU q8 decode not measured on a quiet machine (its value phase keeps
`values_body`, its widening the compiler's vectorization); q8 decode attention at the memory's
rate on the GB10 (226 of the half rows' 235 GB/s at heads of 128 since their lines are asked into
L2 whole); q8 rows of 512 at the heads of 128's rate (180 against 226 GB/s on the GB10); the last
1-2% of a 16k prompt.

### Metal (M3 Ultra)

Since December 24 `gpu_kv=q8` keeps Metal's copies as q8 rows too (the host's caches follow), on
every GPU: also those without matrix units (M1-M4), whose default stays f32 copies (their prefill
plans attend over half rows only on the matrix units), because the prefill plans read q8 rows
with SIMD-group kernels.

- **Writes.** `dec_qk_rope_q` / `dec_qk_rope_t_q` and the fused-RoPE kernels quantize a block of
  32 across a SIMD-group (`simd_max`, `precise::divide`, `rint`) as they write: the bytes the
  host's `kv_q8::quant_rows` makes of the same f32 rows (ring twins too, the padding zeroed over a
  pooled buffer's bytes). Uploads send q8 host rows as they are; rows come down as the device
  wrote them (unified memory: the copy's bytes into the host cache).
- **Reads.** The decode kernels take f32, half and q8 rows through the same accessors
  (`kv_hrow`, `kv_ld4`, `kv_ldn`; code times scale, exact in f32): `dec_attn_q_*`, `dec_attnr_q_*`,
  `dec_attv_q_*`, `dec_attvr_q_*` (one token, a step's tokens, batched rows, chains and verification
  passes all run them), and the prefill plans' `pff_q_*` / `pffs_q_*` fill each lane's elements of
  the 8x8 tiles with widened values instead of `simdgroup_load`ing f32 rows. Each gives its f32
  kernel's bits over f32 rows of the widened values, and the writers the host's bytes
  (`metal::decode::tests::q8_kernels_match_the_host_and_f32_rows`); fused and unfused RoPE give the
  same bits over q8 rows (`dec_attn_rope_matches_unfused`); q8 host caches keep the device's logits
  bit for bit and a saved session read back decodes on with the same bits
  (`tests/metal_q8_kv.rs`); `gpu_gemma_ring` passes with q8 rings; `gpu_chain`,
  `gpu_draft_plain_bits`, `qwen4_metal_rows`, `metal_split_attention`, `gpu_qwen4_reuse`,
  `gpu_gemma_renew`, `qwen4_metal`, `gpu_qwen3_moe` pass under `OXINFER_GPU_KV=q8` unchanged.
  `gpu_nemotron_short`, `metal_families` and `gemma_moe_gpu` pass too, with their references made
  like for like. `gpu_nemotron_short`'s host passes had f32 caches (8.4e-3 of the largest logit
  from the device's q8 passes, beyond its 5e-3); their sessions now take the device's precision (`gpu::on_cpu_alike`),
  and q8 is held to 1e-2 (8.6e-3 measured, one pass whose head's key rounded to another code; f32
  copies 1.1e-3, still held to 5e-3). `metal_families`' probe compared a load made after the device
  went out of use, whose sessions take f32 caches as a CPU load's do, with a reference keeping the
  device's q8 precision; it now compares with a plain CPU load (`devcheck::probe`).
  `gemma_moe_gpu`'s reference passes had f32 caches too (prefill 4.8e-2 relative); on the
  device's precision q8 measures 2.6e-2 / 1.9e-2 (prefill / decode), held to 4e-2, f32 copies
  3.5e-3 / 2.0e-3, held to 1e-2 / 2e-2. None was a kernel's difference. With
  `OXINFER_GPU_KV=f16 OXINFER_GPU_KV_ANY=1` on the M3 the first two skip: no prefill plan attends
  over half rows without matrix units. The 25 Metal GPU test binaries and the library's `metal`
  tests (59) pass on the M3 Ultra under `OXINFER_GPU_KV=q8` and under the default.

**Memory** (Qwen3-8B, 36 layers of 8 KV heads of 128: 288 KiB a position as f32 rows, 76.5 KiB as
q8 ones, 27%). `OXINFER_METAL_TRACE=1`'s `KV copies` line at 30,720 positions of room: 9,792 MB of
f32 copies, 2,601 MB of q8 ones; `kv_q8_check`'s host caches after a 512-token prompt 453.0 / 120.3
MB, after 16,384 10,343 / 2,747 MB.

**Decode attention** (`metal::decode::tests::dec_attn_bench`, Qwen3-8B's heads, 16 layers' half and
q8 caches in turn, one f32 layer; µs a layer, GB/s of the rows read):

| positions | f32 rows | half rows | q8 rows |
|---|---|---|---|
| 4,096 | 74.1 (453 GB/s) | 48.8 (344) | 47.6 (187) |
| 16,384 | 283.9 (473) | 167.1 (402) | 148.9 (239) |
| 32,768 | 422.8 (635) | 263.5 (509) | 214.5 (332) |

As on CUDA, the q8 kernel does not reach the memory's rate (the half kernel's lanes over a quarter of
f32's bytes, widening as it reads) but is the fastest of the three.

**Decoding** (Qwen3-8B Q4_K_M, `parity_bench MODEL pp=512 tg=64 depth=4096,16384,32768 reps=3
lookup=0 draft=none mtp=0 mmap=1 gpu_kv=f32|q8`, the two run by run alternated, medians of each of
three runs; beside the live cluster server, idle, load average about 2):

| | f32 copies (the M3's default) | q8 copies |
|---|---|---|
| tg64 after 4,096 | 86.3, 86.6, 86.7 | 92.0, 93.0, 92.9 |
| tg64 after 16,384 | 39.6, 40.2, 40.6 | 67.7, 69.0, 68.9 |
| tg64 after 32,768 | 42.0, 42.1, 42.0 | 59.4, 60.1, 59.9 |
| pp512 | 1374.3, 1374.1, 1375.4 | 1378.4, 1378.9, 1380.8 |

1.07x at 4k, 1.43x at 32k and 1.7x at 16k, where f32 copies decode slower than at 32k on this
machine (the f32 kernel at 16k: 284 µs a layer against 423 at twice the keys; not q8's matter).
Prompts are level: pp512 within 0.4%, and `kv_q8_check`'s 16,384-token prompt 15.8 s against 17.4.
Half copies, not the M3's default (`OXINFER_GPU_KV_ANY=1 ... gpu_kv=f16`, `reps=1`, then q8 again):
tg64 after 4,096 89.3 against q8's 95.1, after 16,384 58.6 against 68.4; their prompts run without
a prefill plan (pp512 420.8 against 1381.4), and the 32,768-token one did not finish in the run's
50 minutes.

**Accuracy** (`kv_q8_check MODEL TEXT P 256 --gpu --vs-f32`, the text as above; q8 against f32
copies, the M3's default):

| prompt | KL mean / median / max | argmax agrees | greedy tokens before the first difference |
|---|---|---|---|
| 512 | 3.17e-4 / 5.84e-5 / 6.39e-3 | 257 / 257 | 18 |
| 16,384 | 4.99e-4 / 3.03e-4 / 6.23e-3 | 255 / 257 | 52 |

(The RTX 5080's q8 against f32 at 512: 5.9e-4.) On the M3 Ultra q8 copies are the faster setting
at every depth, a quarter of the f32 copies' memory, for this KL; still opt-in, as on CUDA.

## Comparison with llama.cpp

(Speculative decoding with DSpark drafts against llama.cpp master: see
[DSpark drafts for Qwen and Gemma 4](qwen.md#dspark-drafts-for-qwen-and-gemma-4). CUDA on a
DGX Spark's GB10 against llama.cpp's CUDA backend, at 64 to 8192 prompt tokens with the CPU
beside: [Prompts on the GB10](platforms.md#prompts-on-the-gb10).)

#### llama-bench matrix (November 2026)

`llama-bench` (llama.cpp master `fe14cad`, 2026-11-13, Metal build; `-p 512,2048 -n 128 -r 3`,
CPU rows `-ngl 0 -dev none` with its default 6 threads) against `examples/parity_bench.rs` on the
same GGUF files (the engine API, warm like llama-bench: a warm-up pass of each size, then the
median of 3 runs, 1 for the CPU rows of the larger models; raw text cut to exactly N tokens with
the BOS, as llama-bench counts them; plain decoding: `lookup=0 draft=none mtp=0`; CPU rows
`device=cpu` with its default 18 threads and `prefill_gemm=sme`, the default when measured (now
`exact`; the default is `fast`'s rounding, the column below): see
[CPU prefill GEMMs](#cpu-prefill-gemms-november-2026)). M5 Max shared with other jobs; the engines
interleaved model by model. The Metal columns were measured again on 2026-11-15 (load averages
5-17; the GPU's clock followed the other jobs, so the same pass varied by up to 2x over an hour and
only interleaved runs compare); the CPU columns were re-measured after the SME GEMM at load
averages 11-31 (Llama 1B Q4_K_M at 2-4), so they vary by +-20%. tok/s, llama.cpp / oxinfer:

| model | Metal pp512 | pp2048 | tg128 | CPU pp512 | pp2048 | tg128 |
|---|---|---|---|---|---|---|
| Llama-3.2-1B Q4_K_M (bartowski) | 17677 / 15039 | 16290 / 14476 | 419 / 388 | 642 / 953 | 534 / 746 | 167 / 240 |
| Llama-3.2-1B Q8_0 | 17580 / 15587 | 14935 / 14172 | 305 / 298 | 736 / 852 | 517 / 599 | 164 / 148 |
| Orpheus 3B Q4_K_M | 5625 / 4957 | 4990 / 4638 | 191 / 179 (22 tok) | 208 / 308 | 179 / 216 | 56 / 95 (24 tok) |
| Qwen3-8B Q8_0 | 2345 / 2110 | 2225 / 1761 | 58.1 / 55.6 | 107 / 115 | 97 / 91 | 28.9 / 26.6 |
| Qwen3-14B Q8_0 | 870 / 940 | 828 / 813 | 27.8 / 27.6 | 57 / 61 | 48 / 51 | 15.8 / 16.1 |
| Qwen3.5-9B BF16 (unsloth) | 2126 / 2064 | 1466 / 1807 | 27.7 / 31.5 | 97 / 135 | 103 / 125 | 1.4 / 16.4 |
| Gemma 4 12B Q8_0 (ggml-org) | 1292 / 1176 | 1189 / 1116 | 34.4 / 33.6 | 67 / 80 | 63 / 81 | 17.6 / 17.2 |
| Gemma 4 26B-A4B Q4_0 (ggml-org) | 3760 / 3128 | 2597 / 2475 | 98 / 116 | 150 / 162 | 128 / 148 | 58.6 / 53.4 |
| Qwen3.8-27B Q4_K_P (HauhauCS) | 484 / 519 | 492 / 497 | 19.1 / 17.5 | 20.8 / 31.4 | 20.4 / 31.2 | 7.1 / 10.5 |

CPU prefill with llama.cpp on more threads (its best is 12-16 on this machine; 18 drops sharply)
and oxinfer's `prefill_gemm=fast`, now the default for language models (same runs as the CPU columns above; tok/s,
pp512 / pp2048):

| model | llama.cpp 6 thr | 12 thr | 16 thr | oxinfer `auto` (SME) | `fast` | `f32` (before) |
|---|---|---|---|---|---|---|
| Llama-3.2-1B Q4_K_M | 642 / 534 | 1072 / 900 | 1335 / 1173 | 953 / 746 | 1289 / 920 | 405 / 327 |
| Llama-3.2-1B Q8_0 | 736 / 517 | 1313 / 1014 | (noisy) | 852 / 599 | 1066 / 827 | 416 / 323 |
| Orpheus 3B Q4_K_M | 208 / 179 | 320 / 269 | 211 / 306 | 308 / 216 | 403 / 215 | 124 / 87 |
| Qwen3-8B Q8_0 | 107 / 97 | 179 / 154 | 214 / 188 | 115 / 91 | 194 / 135 | 55 / 44 |
| Qwen3-14B Q8_0 | 57 / 48 | 69 / 68 | 105 / 83 | 61 / 51 | 79 / 78 | 29 / 35 |
| Qwen3.5-9B BF16 | 97 / 103 | 106 / 104 | 104 / 88 | 135 / 125 | 121 / 117 | 71 / 64 |
| Gemma 4 12B Q8_0 | 67 / 63 | 124 / 105 | 151 / 128 | 80 / 81 | 134 / 124 | 48 / 40 |
| Gemma 4 26B-A4B Q4_0 | 150 / 128 | 255 / 221 | 348 / 267 | 162 / 148 | 160 / 145 | 101 / 93 |
| Qwen3.8-27B Q4_K_P | 20.8 / 20.4 | 31.4 / 30.6 | 32.7 / 19.8 | 31.4 / 31.2 | 53.0 / 47.0 | 18 / 19 |

(`f32`: the previous default, measured in an earlier pass at load averages 8-45. Llama 1B
Q4_K_M from a pass at load 2-4. `fast` changes nothing for float-stored weights and runs the
MoE experts' grouped GEMMs on SME alone.)

Before this round (master `779396c`), Metal prefill ran only the matmuls on the GPU, with
attention and norms on the CPU and a host round trip per layer: pp512 / pp2048 were 1628 / 1017
(Llama 1B Q4_K_M), 392 / 202 (Orpheus), 282 / 174 (Qwen3-8B), 205 / 129 (Qwen3-14B), 646 / 337
(Qwen3.5-9B), 501 / 345 (Gemma 4 12B), 601 / 432 (26B-A4B), 154 / 116 (27B), measured under a
heavier load (18-38). Now every model with a GPU decode graph prefills on whole-pass prefill
plans with flash attention ([Decoding on the GPU](#decoding-on-the-gpu)): 2-12x faster, at or
above llama.cpp on Qwen3-8B / 14B / 3.5-9B pp512 and the 27B pp2048, 0.6-0.9x on the rest
(the 2026-11-13 run; see below for the second round). Decoding is level on Metal (the 27B's runs
varied with the page cache, other jobs held 100+ GB models) and on the CPU within noise (ahead on
Llama 1B Q4_K_M, Orpheus and the 27B, 5-10% behind on Qwen3-8B, Llama 1B Q8_0 and 26B-A4B in the
loaded CPU pass); llama.cpp's CPU decode of the BF16 Qwen3.5-9B (Gated DeltaNet) runs at 1.4 tok/s.

The second round of Metal prefill work (the run above, against master `9b48923` interleaved in
it: pp512 / pp2048 were 12361 / 12148, 12318 / 11893, 4944 / 4326, 1598 / 1573, 771 / 721,
2162 / 1346, 972 / 1041 (Gemma at 513 / 2049 tokens), 2624 / 2327 and 513 / 494 in the table's
order): a short last token tile runs as 32-row tiles instead of a padded 128-row one (Gemma's
513 tokens took 640 rows, 25% more GEMM work), narrow outputs take 64-row tiles where they had
32-row ones (Llama 1B pp512 +13%), Q8_0 and Q4_0 weights are dequantized in half arithmetic (the
same values; GEMM kernels +5-15%), residual adds happen in the GEMM stores, the MoE routers'
f32 GEMM has 8x the threadgroups, and each layer's new keys and values are copied to the host
caches while the GPU runs the later layers (that copy had been 3-9% of a pass). Logits are
bit-identical to master's and greedy output identical on all nine models (2 prompts x 64
tokens). Alternating llama-bench and oxinfer twice more on four models (pp512 / pp2048 ratios):
Qwen3-8B 0.79-0.85 / 0.92-0.94, Gemma 4 12B 0.90-0.93 / 0.95-0.96, Llama 1B Q4_K_M 0.80-0.88 /
0.70-0.88, 26B-A4B 0.78-0.79 / 0.96-1.01; when the GPU ran at full clock, Gemma 4 12B pp512
was 1600 / 1760-1780.

The third round (November 22; llama.cpp master of 2026-11-21, `llama-bench -p 512,2048 -n 0 -r 3`
interleaved model by model with `parity_bench`; tok/s pp512 / pp2048, llama.cpp / oxinfer before
/ oxinfer after; the before and after columns are runs half an hour apart at load averages 5-17
and 8-16 with the GPU shared, so they compare only roughly; the per-pass timings below are the
firmer measure):

| model | llama.cpp | before | after |
|---|---|---|---|
| Llama-3.2-1B Q4_K_M | 17698 / 16467 | 14143 / 14979 | 15575 / 13275 |
| Llama-3.2-1B Q8_0 | 18302 / 16993 | 16080 / 15354 | 15040 / 9806 |
| Orpheus 3B Q4_K_M | 6193 / 5241 | 5541 / 5115 | 4854 / 3668 |
| Qwen3-8B Q4_K_M | 2690 / 2359 | 2410 / 2258 | 1826 / 1705 |
| Qwen3-8B Q8_0 | 2769 / 2368 | 2599 / 2180 | 2140 / 1647 |
| Gemma 4 12B Q8_0 | 1800 / 1553 | 1644 / 1371 | 1261 / 1173 |
| Gemma 4 26B-A4B Q4_0 | 4095 / 3316 | 3345 / 3119 | 3430 / 2261 |

(the after run caught heavier GPU sharing: llama.cpp's own Orpheus pp512 moved from 6193 to 3678
between them). Alternating the two oxinfer builds pass by pass instead (shortest 512-token
plan step of six, GPU time where the step is one command buffer): Llama 1B Q4_K_M 31.3 -> 30.1 ms
GPU, the step 35.3 -> 34.1 ms; Orpheus 87.1 -> 85.3 ms; Qwen3-8B Q4_K_M 186.2 -> 182.8 ms;
26B-A4B 161.4 -> 149.1 ms (a 64-token prompt 98-110 -> 79-81 ms); Q8_0 / Q4_0 dense models
unchanged. What changed:

- Q6_K blocks (210 bytes, 2-byte aligned) are read as 16-bit words, Q5_K blocks as words (as
  Q4_K's were): the same values, so logits are bit-identical; `mma_gemm_bench` Q6_K 33 -> 38-43
  TFLOP/s (64-row tiles 27 -> 34), Q5_K +10-30%. Q4_K_M checkpoints keep their FFN down
  projections and some value projections in Q6_K, a third of Llama 1B's GEMM work.
- MoE layers of prefill plans are routed on the GPU (`pf_route`: one threadgroup counts each
  expert's rows, cuts the tiles as `group_tiles` does and places the rows in token order; the
  grouped GEMMs, gathers and activations take their grid sizes from it by indirect dispatch), so a
  pass is no longer cut into a command buffer per MoE layer with the host routing in between
  (~0.7 ms each). Same layout as the host's, so the same logits bit for bit
  (`OXINFER_PF_GPU_ROUTE=0` keeps the host routing).
- The engine computes a prompt's first logits with the GPU decode steps' matrix-vector kernels
  (`logits_device`) instead of the CPU's (1-4 ms for Llama's 128k vocabulary, more under CPU load;
  llama.cpp's prompt timing includes its GPU head).

Measured and dropped: K-quant dequantization in half arithmetic (Q4_K, Q5_K, Q6_K: no faster than
f32 with word reads, within 1%, and relative differences of ~4e-4, so the exact path stays the
only one); `relaxed_precision` matmul descriptors (no change); f32 activations read straight
into the matmul with relaxed precision, as llama.cpp does (8-10% slower than the half rows, which
cost an `x_half` pass of ~3% of a pass); double-buffered weight tiles with one barrier per K step
(mixed, no gain); 128-row tiles for narrow Q6_K outputs (slower in the pass than the 64-row ones);
fusing the half conversion into the RMSNorm before the GEMMs (+0.7 ms per Llama 1B pass) and into
the GLU (no change). Same-session `test-backend-ops` puts llama.cpp's own Q8_0 GEMM at ~35
TFLOP/s on 4096 x 512 x 14336 against oxinfer's ~45 for the same shape.

The fourth round (November 22) first accounted for a pass's time, per kind of op, in both engines
on the same 512-token prompt. llama.cpp (master of 2026-11-21) was patched for it in a scratch
copy: `GGML_METAL_OP_PROFILE` runs every (fused) graph node in a command buffer of its own and
adds up the GPU times by op and weight shape, as oxinfer's `OXINFER_PF_PROFILE` does, and
`GGML_METAL_CB_TRACE` prints each graph's command-buffer GPU span and busy time. oxinfer's
`OXINFER_METAL_TRACE` now reports the same, plus the host work done during the pass, the delay
from the first commit to the GPU's start and the delay from the GPU's end to the host's
(`OXINFER_METAL_TRACE_CBS` adds each buffer's time). The per-op times are sums of isolated
dispatches, each paying its own start-up, so they add up to more than a whole pass in which
independent dispatches overlap. ms per 512-token pass, the two engines alternated (load averages
~8 and ~7):

| | Llama-3.2-1B Q4_K_M: llama.cpp | oxinfer | Qwen3-8B Q4_K_M: llama.cpp | oxinfer |
|---|---|---|---|---|
| GEMMs (all projections) | 25.85 | 24.6 | 168.3 | 159.4 |
| LM head (last row) | 0.40 (in the graph) | 0.43 (own command buffer) | 0.89 | 0.95 |
| attention | 1.58 | 1.8 | 5.74 | 8.5 |
| norms | 0.37 | 1.1 | 2.20 | 3.0 |
| half rows for the GEMMs | — (the GEMM reads f32) | 1.0 | — | 4.1 |
| RoPE + KV write | 0.31 + 0.25 | 0.3 (one kernel) | 0.92 + 0.91 | 2.1 |
| GLU / residual adds | 1.35 / 0.42 | 1.5 / in the GEMMs | 5.04 / 2.06 | 5.3 / in the GEMMs |
| sum of the isolated ops | 30.5 | 30.5 | 186.0 | 182.3 |
| whole pass, GPU | 27.65 (2 command buffers) | 30.3 (8) + head 0.43 | 177.8 (2) | 180.3 (8) + head 0.95 |
| idle between command buffers | 0 | 0.02 | 0 | 0.01 |
| host side (wall - GPU) | 1.1 | 2.1 | 1.6 | 4.9 |
| wall (tok/s) | 28.8 (17769) | 32.4 (15790) | 179.4 (2854) | 185.2 (2765) |

So neither the GEMMs (oxinfer's are 5% faster summed) nor idle gaps between command buffers are
the gap. These are:

1. Overlap: llama.cpp's pass runs 2.9 ms (Llama) / 8 ms (Qwen) faster than the sum of its
   isolated ops, while oxinfer's runs at its sum. Removing every barrier from an oxinfer pass
   (wrong results, timing only: `OXINFER_PF_SKIP=barrier`) took 2.2 ms off Llama's 30.1, about
   12 µs per barrier.
2. Norms plus the half conversion: 2.1 / 7.1 ms, against llama.cpp's 0.4 / 2.2.
3. Attention with 128-wide heads: Qwen +2.8 ms at 512 tokens.
4. The host side, 1-3 ms more than llama.cpp's. It went to:
   - a fresh device KV cache allocated for each prompt: 0.5-0.7 ms before the pass, and the GPU
     starting ~1.2 ms after the first commit, not ~0.2;
   - the last part's host KV copy, after the GPU had finished (0.6 ms);
   - the head's own command buffer (0.2 ms beyond its GPU time);
   - the hidden rows read back (0.5 ms).

Methodology. `llama-bench -p N -n 0` times `llama_decode` of N random tokens:
- in ubatches of 512, so pp2048 is four passes over a growing cache;
- with the head on the last row only;
- after a warm-up run;
- keeping the KV cache allocated between repetitions.

`parity_bench` times the engine's prompt call on real text cut to N tokens: one pass of up to
2048 tokens, the head on the last row (on the GPU since round 3), tokenization excluded.

Its GPU times are like-for-like with llama.cpp's (the same pass, the head aside). Its tok/s also
include host work llama-bench does not pay: copying every layer's new keys and values to the host
caches (overlapped with the GPU), reading back the hidden rows, and, until this round, the KV
allocation. So they are a slightly conservative comparison. The default drafts must be off
(`draft=none lookup=0 mtp=0`); otherwise Qwen3-8B's DSpark draft adds a context pass of ~4 ms to
its prompt time.

What changed (host side; logits bit-identical):

- Device KV copies of dropped sessions are pooled (up to 1 GiB, 256 MiB on iOS), and new sessions
  take them instead of fresh buffers. The host's pre-pass time went from 0.5-0.7 ms to 10 µs on
  Qwen3-8B, and the GPU starts sooner after the first commit.
- A pass also cuts a command buffer after its last op that uses a KV cache, so every layer's
  host KV copy overlaps the GPU; the host now finishes 0.1 ms after the GPU instead of 0.6.
  Contiguous hidden rows are read back in parallel.
- New tools: `examples/pf_check` (greedy tokens and top log-probabilities through the engine,
  and a comparison of two runs) and `examples/pf_ab` (one engine per configuration in one
  process, their passes alternated one by one). With other jobs on the GPU, `pf_ab` was the only
  A/B that resolved 1-2% differences.

Measured in a quiet stretch (load average ~7), interleaved run by run (`parity_bench` reps=6
min-of-3 rounds; llama-bench `-r 6`), tok/s with the GPU ms of the pass:

| | pp512 llama.cpp | before | after | pp2048 llama.cpp | before | after |
|---|---|---|---|---|---|---|
| Llama-3.2-1B Q4_K_M | 17840 (27.6) | 16016 (30.0) | 16410 (30.0) | 16489 (4 x 27.4) | 15465 (126.4) | 15889 (126.3) |
| Qwen3-8B Q4_K_M | 2837 (178.1) | 2769 (180.1) | 2786 (180.3) | 2335 (4 x 221) | 2659 (755) | 2658 (762) |

That is 0.92 / 0.96 of llama.cpp on Llama 1B, and 0.98 / 1.14 on Qwen3-8B (whose single
2048-token pass beats llama.cpp's four ubatches).

Correctness. `pf_check`: 64 greedy tokens and the first step's top-20 log-probabilities, at 512
and 1500 prompt tokens. The prompt-pass changes below were checked against the previous plans
(`OXINFER_PF_FUSE_HALF=0 OXINFER_PF_ROWS_OVERLAP=0`) on Llama 1B Q4_K_M and Q8_0, Qwen3-8B
Q4_K_M, Orpheus 3B, Gemma 4 12B Q8_0 and 26B-A4B Q4_0: bit-identical in every case.
- Against the CPU path (its default `fast` GEMMs), the first steps differ by 0.04-0.1 in
  log-probability, and the greedy tokens agree on the Llama, Qwen and Orpheus models.
- On Gemma, raw-text continuations are near-uniform: the CPU's own `fast` and `exact` GEMMs
  disagree there as much.

Measured and dropped (`pf_ab`, 30 alternated passes per configuration unless noted):

- Folding the `x_half` pass into the RMSNorm or GLU before it (`pf_norm_half` / `pf_glu_half`).
  These give the same f32 values and half rows, so bit-identical logits, with a dispatch and a
  barrier fewer each. On Llama 1B at 512 tokens, the fused norm was 0.7 ms slower (best 31.63
  against 30.87 ms; medians 39.41 against 38.44), and the fused GLU made no difference (30.80).
  On Qwen3-8B, neither changed anything beyond noise (10 rounds). The norm kernel has to keep
  `dec_rms_norm`'s 1024 threads per row to sum in the same order, and adding the row's max and
  the half stores to it costs more than the separate pass.
- Telling the barrier analysis that views on disjoint columns of the same token rows do not
  overlap, so that the query, key and value GEMMs run concurrently: 12 barriers per Llama layer
  went to 8. No gain: Llama 1B 31.25 against 31.41 ms at 512 tokens and level at 2048; Qwen3-8B
  184.2 against 183.0 ms at 512 (medians 184.7 / 183.4) and noise at 2048. The narrow key and
  value GEMMs do not fill the GPU alone, but run beside the query GEMM they take as long.
- Flash attention on half tiles (`pfh_*`, for heads of 64 and 128). The four SIMD-groups shared
  32-key blocks of K and V converted to half in threadgroup memory, used half Q and P with f32
  accumulation, and took one online-softmax step per 32 keys, rounding as llama.cpp's half KV
  cache. KL was 1.4e-4, but it was no faster than the f32 kernel: Qwen3-8B 11.3 against 10.8 ms
  per 512-token pass and 128 against 123 ms at 2048; Llama 2.0 against 2.1. The SIMD-group
  matrices run no faster in half than in f32, so attention needs the matrix units (`matmul2d`)
  to gain.

Whole-pass A/B runs across processes moved by ±5-15% with other jobs' GPU work, even as minimums
of alternated runs (load averages were 40-65 for most of the round). The per-op table, the host
timings and `pf_ab` are the firmer measures.

#### Metal prefill round 5 (November 2026)

Measured first: per-op GPU times (`OXINFER_PF_PROFILE`, isolated dispatches) at 512 and 2048
tokens on master `a3284a2`. At 2048 tokens attention was the largest item after the GEMMs: 17.5%
of the summed op time on Llama-3.2-1B Q4_K_M (22 of 127 ms per pass), 14% on Qwen3-8B Q4_K_M (106
of 759), 15% on Gemma 4 12B Q8_0 (197 of 1332) and 21% on 26B-A4B Q4_0 (112 of 534), with
`pff_*` / `pffs_*` at 8.5-12.5 TFLOP/s. The GEMMs were not behind: the same 512-token passes
profiled op by op in both engines (llama.cpp patched as in round 4; ms per pass, oxinfer /
llama.cpp, the first numbers at load ~15, llama.cpp's at load 10-39) give Qwen3-8B Q8_0
12288x4096 78.8 / 76.3, 4096x12288 41.8 / 43.5, 4096x4096 29.5 / 29.8, 1024x4096 9.6 / 12.7;
Gemma 4 12B Q8_0 15360x3840 115.7 / 141.9 (50 / 41 TFLOP/s), 3840x15360 68.5 / 86.7, the
attention projections 46 / 57; 26B-A4B Q4_0 dense projections 47 / 66 and the routed experts
70.9 (with the routing, gathers and activation) / 66.3 (`MUL_MAT_ID`) plus ~5 of routing ops. So
the Q8_0 / Q4_0 GEMMs were left as they are.

What changed:

- **Attention on the matrix units** (`metal_pfmma.metal`, `pfm_<hd>`), as llama.cpp's
  `kernel_flash_attn_ext_tensor`: a threadgroup of 4 SIMD-groups takes 16 or 32 queries of a
  head; per block of 64 or 128 keys `matmul2d` computes S = Q K^T into threadgroup memory, an
  online softmax (lazy rescaling, as llama.cpp's) writes half probabilities, and `matmul2d`
  accumulates O += P V in a cooperative tensor. The keys and values come from half copies of
  the cache rows in the plan's arena: the RoPE kernel (`dec_qk_rope_t`) writes the chunk's next to
  the f32 cache, `pf_kv_half` converts up to 6144 earlier positions (a later chunk keeps
  `pff_*`), and caches whose lives do not overlap share a slot (one for Llama / Qwen). Kernel
  alone (`pf_attn_bench`, 2048 queries over 8 KV heads, quiet GPU): 32 heads of 128 2.90 ->
  0.99-1.05 ms (11.8 -> 33-35 TFLOP/s), 32 x 64 1.37 -> 0.70, 16 x 256 4.02 -> 1.14, 16 x 512
  (2 KV heads) 7.2 -> 2.7. Per 512-token pass: Llama 1B 1.75 -> 1.2 ms, Qwen3-8B 8.5 -> 3.5,
  Gemma 4 12B 16.9 -> 6.5, 26B-A4B 11.1 -> 4.3 (llama.cpp's FA: 1.6, 5.7, 10.5, 8.2).
- **Gemma's scores in f32.** Gemma 3 / 4 normalize q and k and attend with a scale of 1, so the
  scores are ~sqrt(hd) larger than with 1 / sqrt(hd), and half Q and K round them by up to 1e-2
  (`pf_attn_bench` at scale 1: outputs 1.3e-2 off). Attentions whose scale exceeds
  2 / sqrt(hd) take `pfmq_*` (f32 queries and the f32 cache's keys for S, half only for P V;
  18-20 TFLOP/s, 5e-4 off) and heads of 512 keep `pffs_512`. On Gemma 4 12B this took the last
  position's KL against the previous build from 1.5e-3 to 5.5e-6 (the CPU against the previous
  build: 1.3e-3); `OXINFER_PF_MMA_ATTN=2` keeps half scores everywhere (llama.cpp's rounding, its
  cache being f16), `=0` the old kernels.
- **Norms and GLUs write the GEMMs' half rows.** `pf_glu_half` computes the SwiGLU / GeGLU
  (`dec_glu_t`'s values, bit for bit) and the scaled half rows of the down projection's input in
  the same pass; `pf_norm_half` (RMSNorm) and `pf_add_norm_half` (Gemma's residual add and next
  norm) do the same for a norm whose next op's GEMM reads it, with 256 threads per token and
  float4 loads (another summation order than `dec_rms_norm`, so not bit-identical). Their f32
  rows are not stored when no later op and not the host reads them (every GLU output and the
  norms before the projections), and a GEMM fed by cached half rows no longer counts its f32
  input as read. Isolated per 512-token pass, norms, GLUs and half conversions: Llama 1B
  3.85 -> 2.35 ms, Qwen3-8B 12.4 -> 8.5; one x_half pass and barrier fewer per norm and GLU (3 to
  5 per layer). `OXINFER_PF_GLU_HALF=0` / `OXINFER_PF_NORM_HALF=0` turn these off; the switches are read
  as each plan is built, so `pf_ab` compares them in one process.

Measured and dropped:

- The cache's f32 keys and values straight into `matmul2d` (half Q and P): 12 TFLOP/s at 2048
  tokens, as `pff_*`; converting them to half in threadgroup memory per block (32 keys): 9.6
  TFLOP/s. Only half rows in device memory let the matrix units run at speed. 8 SIMD-groups per
  threadgroup (llama.cpp's choice) were slower than 4 here (1.82 against 1.25 ms).
- For Gemma's scores: splitting Q into half high and low parts halves the error only (7e-3, 20
  TFLOP/s); an f32 `pfmq_512` fits only 8 queries per threadgroup, no faster than `pffs_512`.
- Swizzling the dense GEMMs' threadgroups so that groups of 8 or 32 output tiles run for every
  token tile in turn (weights read from memory once): Qwen3-8B Q8_0 pp512 best of 5, three
  alternations, 2964 / 2953 / 2810 tok/s unswizzled against 2941 / 2913 / 2807 (8) and 2898 /
  2774 / 2281 (32).
- What barriers still cost: removing all of them from a Llama 1B pass (wrong results,
  `OXINFER_PF_SKIP=barrier`) takes 29.0 ms to 26.5; the remaining ones separate dependent ops
  (the query, key and value GEMMs run concurrently with no gain, round 4).

Measured on 2026-11-23, one lock window per model (load averages 15 falling to 2.5),
`llama-bench -p 512,2048 -n 0 -r 4` (llama.cpp master of 2026-11-21) and `parity_bench` of the
previous build (`a3284a2`) and this one, alternated three times; best of each, tok/s pp512 /
pp2048:

| model | llama.cpp | before | after | after / llama.cpp |
|---|---|---|---|---|
| Llama-3.2-1B Q4_K_M | 17820 / 16475 | 16370 / 15840 | 17751 / 18039 | 1.00 / 1.09 |
| Llama-3.2-1B Q8_0 | 18282 / 16899 | 16643 / 16028 | 18047 / 18924 | 0.99 / 1.12 |
| Orpheus 3B Q4_K_M | 6477 / 5643 | 6034 / 5618 | 6519 / 6746 | 1.01 / 1.20 |
| Qwen3-8B Q4_K_M | 2825 / 2321 | 2729 / 2319 | 2890 / 2643 | 1.02 / 1.14 |
| Qwen3-8B Q8_0 | 2939 / 2554 | 2794 / 2474 | 2969 / 2845 | 1.01 / 1.11 |
| Gemma 4 12B Q8_0 | 1800 / 1520 | 1756 / 1371 | 1857 / 1487 | 1.03 / 0.98 |
| Gemma 4 26B-A4B Q4_0 | 4165 / 3815 | 3624 / 3740 | 3840 / 4169 | 0.92 / 1.09 |

The four closest, measured again an hour later the same way (load averages 5-11; Gemma 4 12B
also with `OXINFER_PF_MMA_ATTN=2`, half scores: 1897 / 1730):

| model | llama.cpp | before | after | after / llama.cpp |
|---|---|---|---|---|
| Llama-3.2-1B Q4_K_M | 17827 / 16525 | 16398 / 15912 | 17832 / 18794 | 1.00 / 1.14 |
| Llama-3.2-1B Q8_0 | 18296 / 17002 | 16667 / 16041 | 18100 / 19094 | 0.99 / 1.12 |
| Gemma 4 12B Q8_0 | 1795 / 1585 | 1764 / 1709 | 1870 / 1856 | 1.04 / 1.17 |
| Gemma 4 26B-A4B Q4_0 | 4158 / 3718 | 3619 / 3690 | 3840 / 4067 | 0.92 / 1.09 |

So Gemma 4 12B's 0.98 at 2048 tokens above was the GPU's load (its own previous build moved
from 1371 to 1709 between the runs), and f32 scores cost it nothing measurable.

Correctness (`pf_check`, `draft=none lookup=0 mtp=0`, raw text through the engine, so no system
prompt):
- Against the previous build, the greedy tokens (64, or until the model stops) of a
  chat-formatted request to copy 5000 characters (the model's own template, 1100-1300 tokens):
  identical on all seven models, and on the CPU's 24 too; of the corpus cut to 512 / 1500 / 4000
  tokens (4000: a second chunk, through `pf_kv_half`): identical on the Llama, Orpheus and Qwen
  models.
- KL of the last position over the whole vocabulary, against the previous build / the CPU
  (`device=cpu`, its default `fast` GEMMs) against the previous build / the CPU against this one,
  chat prompt: Llama 1B Q4_K_M 2.1e-5 / 1.24e-2 / 1.19e-2, Q8_0 7.2e-5 / 4.4e-3 / 4.1e-3, Orpheus
  6.1e-7 / 9.0e-4 / 9.0e-4, Qwen3-8B Q4_K_M 1.2e-8 / 1.7e-5 / 1.7e-5, Q8_0 2.3e-7 / 5.4e-4 /
  5.5e-4, Gemma 4 12B 5.5e-6 / 1.3e-3 / 1.4e-3, 26B-A4B 4.3e-4 / 1.8e-3 / 3.0e-3 (its expert
  routing has near ties, see [Gemma 4 26B-A4B](gemma-4-26b.md)); the corpus at 2000 tokens:
  Llama 1B 1.6e-6, Qwen3-8B 1.6e-6 against the previous build.
- On raw corpus text Gemma's continuations are near-uniform and the greedy tokens part at near
  ties within a few steps, between the previous build and the CPU as much as with this one.

#### Metal prefill round 6 (November 2026)

Measured first (master `90f446a`, `OXINFER_PF_PROFILE`, ms per 512-token pass of Gemma 4
26B-A4B Q4_0, isolated dispatches): the routed experts took 69 of the 134 ms (gate / up 39.6,
down 20.2, the device routing `pf_route` 5.1, the activation 2.0, the gather 1.8, the combine
3.1), the routers' f32 GEMM 3.4 and the 120 plain norms 4.5. The whole pass took as long on the
GPU as the sum of its isolated ops (132-134 ms): nothing overlapped. Its MoE layers ran as one
chain of 15 stages, each behind a barrier: the shared (dense) feed-forward's gate / up, GLU and
down, then three norms, the router, its top-k, the routing, the gather, the experts' gate / up,
activation and down, the combine, a norm and the residual step. `pf_route` ran on one
threadgroup (170 µs a layer), alone on the GPU. At 512 tokens the experts get about 14-18 rows
each (median; up to ~220), so their grouped GEMMs run at ~12 TFLOP/s, about as fast as
llama.cpp's `MUL_MAT_ID`, while llama.cpp's whole pass runs well below the sum of its ops.

What changed:

- **Ops scheduled by dependence** (`pf_schedule`). A prefill plan used to keep the graph's order
  and put a barrier wherever an op touched what an op since the last barrier wrote (or wrote what
  it read). Now each graph op's compiled ops, cut at their own barriers, are placed in stages:
  first as early as their dependences allow, then as late as the ops that depend on them allow.
  On a MoE layer that puts the dense feed-forward's gate / up GEMMs beside the experts' gate / up,
  its GLU beside their activation and its down projection beside theirs, while the routing's
  small ops (router, top-k, routing, gather) form the start of the chain. The routed experts'
  encoding is cut into its six phases for this, and the routers' logits get a scratch of their
  own instead of sharing the dense GEMMs'. The dependences also compare the columns of token
  rows rather than spans of the buffer, so the query, key and value GEMMs no longer wait for
  each other (Llama layers 12 -> 10 stages). Scheduling only reorders: the logits are
  bit-identical to the previous build's. `OXINFER_PF_REORDER=0` (graph order), `=early` (as
  early as possible only), `OXINFER_PF_COLS=0` (buffer spans).
- **`pf_route` on a threadgroup per expert**: each counts every expert's entries and scans the
  counts (the same tiles and segments as before), writes its own tiles, and places its own
  entries in token order by a prefix sum. 10.2 -> 1.7 ms per two passes, isolated.
- **The routers' f32 GEMM** (`gemm_f32_r`) issues the loads of 32 columns of K before their
  products, which run in `gemm_f32_s`'s order (the same results); the router sits on the MoE
  layer's critical path. `OXINFER_PF_ROUTER=s` keeps the old kernel.
- **Gemma 4's MoE layer tail in one kernel** (`pf_moe_tail`): the experts' combine, the post
  norms of the dense and the experts' outputs, their sum and the residual step with the next
  layer's input norm (and its half rows for the next GEMMs) run as one pass per token instead of
  four ops in three stages; neither output is stored, as nothing reads them (`pf_moe_tails`
  checks the graph). `OXINFER_PF_MOE_TAIL=0`.
- **Fused AddNorms make the plain norms of their new residual** (`pf_norm_absorb`): the
  router's input and the experts' input, normed from the residual after the attention, come out
  of the attention's residual step (one stage and two dispatches fewer per MoE layer, and the
  router starts right after it). `OXINFER_PF_ABSORB=0`.

A 26B-A4B MoE layer is now 9 stages: residual step, router, top-k, routing, gather, then the two
chains' gate / up, activation and down side by side, then the tail. `pf_ab` (512 tokens, the
switches read as each plan is built, configurations alternated pass by pass; best of 30-40, the
GPU shared with other jobs, so each line compares only within itself):

| change (the new `pf_route` in every configuration) | before | after |
|---|---|---|
| scheduling, column-precise dependences and `gemm_f32_r` | 137.70 ms | 132.99 |
| column-precise dependences alone (same window) | 134.57 | 132.99 |
| `gemm_f32_r` alone | 128.64 | 126.87 |
| `pf_moe_tail` | 123.55 | 121.38 |
| `pf_norm_absorb` | 121.22 | 118.97 |

On Llama 1B Q8_0 the scheduling took the best of 40 passes from 28.78 to 28.40 ms in one window
and made no difference in another (29.18 / 29.28 ms, load average 10); on Qwen3-8B Q4_K_M at 2048
tokens it was level within the noise (best of 20: 901 / 909 ms, medians 959 / 949). A dense
model's layer is a chain: past the query / key / value GEMMs there is nothing to run side by
side, and the barriers left separate dependent ops.

Measured and dropped:

- Loading the next K step's weights before the current step's products in the grouped GEMMs'
  short tiles (32 and 16 rows, the same values): `moe_bench` at the 26B-A4B's shapes with its
  recorded 512-token routing, 2.74 / 2.66 / 2.78 ms a layer without against 2.85 / 2.78 / 2.79
  with, alternated; whole passes too noisy to tell.
- Only moving ops early: the dense feed-forward then runs beside the routing's small ops, which
  were not what cost: 131.83 ms against 131.53 in graph order (the early schedule with
  `gemm_f32_r`, graph order without), while late placement, beside the experts' GEMMs, took
  127.56 in the same window.
- An empty command buffer committed as a prefill step starts, to wake the GPU before the pass:
  the first part's start after its commit went from 0.5-0.9 ms to 0.27-0.74 on Gemma 4 12B, and
  the prompt rate did not move (1893 against 1891 tok/s).

Measured on 2026-11-23, one lock window per model, `llama-bench -p 512,2048 -n 0 -r 4` (llama.cpp
master of 2026-11-21) and `parity_bench` of round 5's build (`90f446a`) and this one, alternated
three times; best of each, tok/s pp512 / pp2048 (load averages 3.7-8.8, other jobs on the GPU):

| model | llama.cpp | before | after | after / llama.cpp |
|---|---|---|---|---|
| Llama-3.2-1B Q4_K_M | 17703 / 16398 | 17748 / 18678 | 18033 / 18999 | 1.02 / 1.16 |
| Llama-3.2-1B Q8_0 | 18285 / 16967 | 18053 / 18764 | 18295 / 19109 | 1.00 / 1.13 |
| Orpheus 3B Q4_K_M | 6478 / 4935 | 6554 / 7018 | 6629 / 6789 | 1.02 / 1.38 |
| Qwen3-8B Q4_K_M | 2822 / 2134 | 2960 / 2693 | 2985 / 2667 | 1.06 / 1.25 |
| Qwen3-8B Q8_0 | 2928 / 2374 | 2948 / 2564 | 2994 / 2674 | 1.02 / 1.13 |
| Gemma 4 12B Q8_0 | 1743 / 1231 | 1668 / 1321 | 1756 / 1325 | 1.01 / 1.08 |
| Gemma 4 26B-A4B Q4_0 | 4120 / 3954 | 3824 / 4222 | 4255 / 4580 | 1.03 / 1.16 |

An earlier run the same way an hour before (without `pf_norm_absorb`; load 4-7) gave the 26B-A4B
4144 / 3322 (llama.cpp), 3882 / 4257 (before), 4235 / 4486; Llama 1B Q8_0 18342 / 16910, 18020 /
19125, 18323 / 19231; Gemma 4 12B 1523 / 1178, 1874 / 1265, 1884 / 1243. The dense models' 2048-token
rates moved by up to 3% either way between the builds from run to run (Orpheus 7035 -> 7138 in
one, 7018 -> 6789 in the other), as the scheduling changes nothing on their chains past the
query / key / value GEMMs.

Correctness (`pf_check`, `draft=none lookup=0 mtp=0`, raw text through the engine, no system
prompt):
- Every model but the 26B-A4B gives the previous build's logits bit for bit (only the order of
  independent ops changed): Llama 1B Q4_K_M / Q8_0, Orpheus, Qwen3-8B Q4_K_M / Q8_0, Gemma 4 12B
  on the chat-formatted copy request (1100-1300 tokens), Qwen3.5 0.8B and 9B BF16 and Gemma 4 E2B
  at 1500 raw tokens, Llama 1B Q8_0 and Qwen3-8B Q4_K_M at 2000 and 4000 (a second chunk).
- The 26B-A4B's tail and absorbed norms sum in another order. KL of the last position over the
  whole vocabulary, against the previous build / the CPU (`device=cpu`) against the previous
  build / the CPU against this one: chat prompt 2.4e-4 / 3.0e-3 / 2.2e-3, the corpus at 2000
  tokens 1.5e-2 / 1.4e-2 / 1.8e-3 (near-tied expert routing moves either way; see
  [Gemma 4 26B-A4B](gemma-4-26b.md)), at 4000 tokens 9.0e-3 against the previous build with the
  16 greedy tokens the same. The 64 greedy tokens of the chat copy request are the previous
  build's, and the routing on the host (`OXINFER_PF_GPU_ROUTE=0`) gives the device routing's
  logits bit for bit. `oxinfer --no-system --temp 0` summarizes 916 tokens of the docs coherently.

Speculative decoding with a DSpark draft llama.cpp master loads (Anbeeld's Qwen3-14B-DSpark
Q8_0 beside Qwen3-14B Q8_0; `--spec-type draft-dspark --spec-draft-n-max 7`, all layers on the
GPU; oxinfer `--draft` with its default policy and fast verification; 200 tokens, greedy, one
run each, loaded machine): code 94 / 99 tok/s, math 146 / 131, chat 74 / 58, prose 58 / 31-64
(oxinfer's prose run varied 31-64 between two runs; plain decoding 33-35 in both engines). With
`--spec-type draft-dflash` llama.cpp accepts none of this file's drafts.

The matrix runs with `draft=none`. Until November 2026, the default drafts (DSpark for Qwen3
4B / 8B / 14B and Gemma 4 12B, MTP for Qwen3.5-4B / 9B, fast-verification drafts for the 27B and
Gemma 4 31B) kept the prompt off the prefill plans, since the drafts read captured layers: Qwen3-8B
Q8_0 prefilled a 4.3k-token prompt at 87-140 tok/s with its default draft against ~2000 without.
The plans now capture those layers on the device and the drafts' own context passes run on the
GPU, so prefill with a default draft is within 0-25% of `--no-draft` (per-model numbers in
[Prompts with a draft](speculative-decoding.md#prompts-with-a-draft)).

Where oxinfer is still behind:

- **Metal prefill** (after [round 7](#metal-prefill-round-7-november-2026): 1.02-1.14x
  llama.cpp master of 2026-11-25 at 512 tokens and 1.08-1.21x at 2048 on the dense models, the
  Gemma 4 models further ahead in a noisier window): the GEMMs are level with or faster than
  llama.cpp's on the same shapes in isolation (Q8_0 / Q4_0 included), attention runs on the
  matrix units at 25-35 TFLOP/s, the norms write the GEMMs' half inputs, SwiGLU pairs run as one
  GEMM with the GLU in its stores, and ops run by dependence rather than in graph order. A dense
  model's layer is a chain of dependent ops, though: barriers still cost ~2.5 ms of a 29 ms
  Llama 1B pass, where a GEMM's last wave drains before the next op, and only fusing ops across
  those points (the RoPE into the projection GEMMs) or putting the head into the pass's last
  command buffer (the prompt's logits take a command buffer of their own, ~0.25 ms beyond their
  GPU time on Llama 1B) would remove more. The 26B-A4B's routed experts' grouped GEMMs are
  ~2.4x the weights' streaming time: their loads and products barely overlap, and the many
  kernel designs [round 8](#metal-prefill-round-8-the-routed-experts-november-2026) measured
  (producer / consumer SIMD-groups, register operands, other tile shapes, prefetching) did not
  change that. [Round 9](#metal-prefill-round-9-expert-tiles-november-2026) found why: each K
  step's weights were 64 pieces one row apart; in tiled copies of the experts (each step one
  run of memory) the loads cost nothing measurable beside the products (-3 to -7% a pass, for
  the experts' memory again), and the products, at the matrix units' rate with a quarter of
  their rows padding at 512 tokens, are what is left. Qwen3.5 / 3.6 MoE checkpoints (a shared expert) take the prefill plan since round
  8 (1.16x llama.cpp at 512 tokens, 1.47x at 2048; they ran op by op at 0.26x). In the kernels alone (`mma_gemm_bench`, 512 tokens) the
  dense GEMMs reach 40-50 TFLOP/s on Q8_0 / Q4_0 / Q4_K / Q5_K / Q6_K and wide outputs, less on
  2048-wide outputs (35-40) and the 512-wide key / value projections; with this tiling the matrix
  units reach ~51-56 TFLOP/s with the weights' dequantization taken out. Half-precision K-quant
  dequantization, 128x128 tiles, 8 SIMD-groups, 32-wide K steps, a token-major grid or a swizzled
  one, software pipelining of the next block's loads, double-buffered weight tiles, split K and
  running the query / key / value GEMMs concurrently were measured slower or no better.
- **Metal decode** is no longer behind (1.04-1.21x llama.cpp at tg128 after the
  [Metal decode round](#metal-decode-round-november-2026), 5-7% less GPU time per token); what
  is left over the weights' streaming time (1.07-1.48x of it) is the drain and ramp of each
  dependent step, ~8 per layer: fusing the RoPE into the attention kernel would remove one.
- **Gemma 4 26B-A4B prefill** (1.03x at 512 tokens, 1.16x at 2048 after round 6, from 0.92 /
  1.09): the routed experts' grouped GEMMs are still about half of the pass at ~12 TFLOP/s
  (14-18 rows per expert at 512 tokens, median), as slow as llama.cpp's `MUL_MAT_ID`; the dense
  feed-forward now runs beside them, and the routing's small steps (router, top-k, routing,
  gather) are the rest of the layer's critical path. Covering each expert with fewer, fuller
  tiles (64- and 128-row) was slower than the 128 / 32 / 16-row tiling, and loading the next
  K step's weights early gained nothing. Since round 8 gate and up run as one grouped GEMM with
  the activation in its stores (bit-identical, a few % at most).
- **CPU prefill against llama.cpp on 12-16 threads**: level or ahead on the models measured in
  [CPU round 3](#cpu-round-3-november-2026) (the 26B-A4B's routed experts now take the int8
  GEMM too, and Qwen / Llama prompts no longer attend with a per-head loop), on a machine too
  loaded for clean ratios; llama.cpp's 16-thread runs collapsed under the load while
  oxinfer's work-claiming pool held up. Per-core throughput is not ahead: both engines' int8
  kernels issue at the SDOT rate (~340 GOP/s on one core).
- **CPU decode per core** (round 6: Q8_0, Q4_0, Q4_K and Q6_K matrices interleaved four rows at
  a time in place, llama.cpp's repacked layout, bit-identical; round 8: Q6_K and Q4_K kernels
  with fewer instructions, still bit-identical, Q6_K +49% and Q4_K +9% on one core): level with
  llama.cpp on 1 and 4 threads for Q8_0, ahead for Q4_0 and now for Q4_K_M (Llama 1B 47.8
  against 44.6 tok/s on one thread, 151 against 135 on four); on all threads level or ahead, and
  under load far ahead (llama.cpp's spinning threads collapse at 12 threads). The 8-thread gap
  of round 6 turned out to be core placement: macOS packs 8 threads into two of the three
  clusters in some minutes (each cluster has its own bandwidth ceiling), and llama.cpp's
  threads are packed as often as oxinfer's; on 8 threads oxinfer is level or ahead (round 7,
  which also vectorized the RMSNorms' sums of squares: +1-4% a step). Round 9: Q4_K, Q5_K and
  Q2_K read activations in super-blocks of 256 (llama.cpp's Q8_K with integer scales per 32, as
  close to float activations as the scales per 32; `cpu_q8k=0` for those): an all-Q4_K model
  59-60 against llama.cpp's 54 tok/s on one core (it was 6% behind), Llama 1B Q4_K_M 55 against
  45. See [CPU decode round 9](#cpu-decode-round-9-activations-per-super-block-for-q4_k-november-2026),
  [round 8](#cpu-decode-round-8-q4_k-and-q6_k-november-2026),
  [round 7](#cpu-decode-round-7-8-threads-november-2026), and rounds 6, 5, 4 and 3 before it.
  Qwen3-8B (Q8_0, Q4_K_M), Gemma 4 12B, 26B-A4B, Orpheus and Llama 1B Q4_K_M decode level with
  or ahead of llama.cpp's best thread count.

#### Metal prefill round 7 (November 2026)

Measured first, against llama.cpp master of 2026-11-25 (`de30697`) on master `e9de36f`
(`OXINFER_METAL_TRACE`, Llama-3.2-1B Q8_0, 512 tokens): a prompt's 28.9 ms were 26.9 ms of GPU
pass, 0.78 ms for the head's own command buffer (0.54 ms of GPU time), and 0.6-0.8 ms of host
work before the pass's first commit. That pre-pass time had come back since round 4: the device
KV copies of a dropped session went back to the pool only after leaving the queue's residency
set, and a new session taking them added them again, a residency set commit and a residency
request (from threads of their own) per layer's key and value buffers. Per op (`OXINFER_PF_PROFILE`,
isolated dispatches, ms per pass): the gate / up GEMMs 12.5, the down GEMMs 6.35, the query /
output GEMMs 3.6, the key / value GEMMs 1.55, `pf_glu_half` 1.35, attention 1.15, the norms 0.35,
RoPE 0.3: the gate / up GEMMs write 537 MB of f32 rows a pass, which the GLU then reads back.

What changed:

- **Pooled KV buffers keep their residency.** The pool remembers the residency set its buffers
  are in; a session of the same set takes them without a new request, and a buffer leaves the
  set when the pool releases it (or when a plan of another set takes it). Pre-pass host time
  0.6-0.8 ms -> 4-5 us (the trace's step line now splits it into the lock and the KV copies).
- **SwiGLU pairs as one GEMM** (`mmap_*`, matrix units only). A threadgroup's 64 weight rows are
  32 gate rows and the 32 matching up rows, so the products are one dense GEMM tile and run at the
  plain GEMM's speed (`mma_gemm_bench`, 16384x2048 and 24576x4096 at 512 / 2048 tokens: 45-50
  TFLOP/s either way); the up half of the results goes through threadgroup memory to the threads
  holding the gate half, which store silu(g) * u. The gate and up rows are never stored, and the
  GLU pass goes; the down projection's `x_half` makes its half rows from the f32 GLU rows (+0.65
  ms a pass, against `pf_glu_half`'s 1.35). g and u are rounded to f32 with the rows' scales
  before the product, as the two GEMMs' stores and `pf_glu_half` do, so the values are the same
  bit for bit. (The kernel keeps a GELU branch the plans never take: without it, fast math
  rearranged the expression and rounded otherwise.) GeGLU keeps its two GEMMs: with tanh in the
  stores the logits moved at the rounding level (Gemma 4 12B, KL against the CPU 1.03e-2 against
  1.12e-2 before) and the pass was no faster. `OXINFER_PF_PAIR=0` keeps two GEMMs everywhere.

`pf_ab` (configurations alternated pass by pass, 512 tokens unless noted, best of 10-30, other
jobs on the GPU): Llama 1B Q4_K_M 28.94 -> 28.33 ms, Q8_0 28.12 -> 27.69, at 2048 tokens 183.8 ->
182.6; Qwen3-8B Q8_0 257.3 -> 254.8, Q4_K_M 227.3 -> 223.7 (the pair alone; the residency fix
is in both). The KV pool change alone took Llama 1B Q8_0 from 28.93 to 28.05 ms.

Measured on 2026-11-25, one lock window per model and round (load averages 2-20, other agents'
jobs on the GPU), `llama-bench -p 512,2048 -n 0 -r 4` (llama.cpp master `de30697` of
2026-11-25) and `parity_bench` of master `e9de36f` (before) and this round's build (`1b0c126`),
interleaved, two rounds; best of each, tok/s pp512 / pp2048:

| model | llama.cpp | before | after | after / llama.cpp |
|---|---|---|---|---|
| Llama-3.2-1B Q4_K_M | 17936 / 16551 | 17756 / 18987 | 18603 / 19333 | 1.04 / 1.17 |
| Llama-3.2-1B Q8_0 | 18444 / 17111 | 18029 / 19205 | 18880 / 19575 | 1.02 / 1.14 |
| Orpheus 3B Q4_K_M | 6522 / 6029 | 6561 / 7217 | 6853 / 7305 | 1.05 / 1.21 |
| Qwen3-8B Q4_K_M | 2860 / 2688 | 2978 / 2941 | 3031 / 2894 | 1.06 / 1.08 |
| Qwen3-8B Q8_0 | 2677 / 2444 | 2983 / 2844 | 3040 / 2964 | 1.14 / 1.21 |
| Gemma 4 12B Q8_0 | 1508 / 1376 | 1922 / 1576 | 1932 / 2022 | 1.28 / 1.47 |
| Gemma 4 26B-A4B Q4_0 | 4051 / 3145 | 4331 / 3836 | 4464 / 3906 | 1.10 / 1.24 |

(llama.cpp's own runs moved by up to 25% between rounds with the other jobs: Llama 1B Q4_K_M
pp512 17936 then 15378, Qwen3-8B Q8_0 2677 then 2122; the table keeps each engine's best.)
The Gemma rows ran in a third window (and the 12B's in all three): the models' code is the same
in both builds but for the KV pool, and their rates moved the most with the GPU's other work
(Gemma 4 12B pp2048 1271-2022 tok/s for the same build; the 26B-A4B's previous build gave
5164-5170 at 2048 tokens in two windows and 3674-3836 in the others, the new one 3513-3906).
Alternating the two builds four times on the 26B-A4B in one window: 4208 / 3674, 4294 / 3725,
4309 / 3807, 4416 / 3861 (before, after, before, after).

Correctness (`pf_check`, raw corpus text, `draft=none lookup=0 mtp=0`): with the pair GEMM
against `OXINFER_PF_PAIR=0`, the first step's top-20 log-probabilities and the greedy tokens are
identical on Llama 1B Q4_K_M at 512, 544, 640, 2048, 2100 and 4000 tokens (a remainder in 32-row
tiles, two chunks) and Q8_0 at 512, Qwen3-8B Q4_K_M / Q8_0, Orpheus 3B and Qwen3.5-0.8B (q4 / q8
checkpoints) at 1500, and Llama 1B Q4_K_M at 4000 tokens against master `e9de36f`. Gemma 4 12B
and 26B-A4B (GeGLU, so no pair) give the previous build's logits bit for bit.

Measured and dropped:

- The pair as two weight tiles and two accumulators per threadgroup (64 gate and 64 up outputs):
  37.0 against 30.0 ms on Llama 1B with 128-token tiles, 32.3 against 29.6 with 64-token ones.
- 128-wide K steps (half the barriers): dense GEMMs 2-6% slower (`mma_gemm_bench`), the grouped
  MoE GEMMs no different (`moe_bench`).
- For the routed experts' grouped GEMMs (26B-A4B: 56 of ~118 ms a 512-token pass), timing probes
  in the plan (wrong results, isolated dispatches, ms per pass of gate / up and down): as built
  37.6 / 19.5, without the weights' loads and dequantization 23.3 / 13.4, without the products
  22.2 / 10.2, without either 5.0 / 3.0. So the two halves barely overlap, even across
  threadgroups, but neither loading the next steps' raw blocks 2-8 steps ahead in registers
  (`moe_bench` 2.66 -> 2.82-3.18 ms a layer) nor double-buffered weight tiles with one barrier a
  step (37.6 -> 39.6 ms) made them overlap more.
- RoPE and the q / k norms a SIMD-group per head and token (no threadgroup memory or barriers):
  no faster on Llama 1B or 26B-A4B, and fast math rounded the rotation otherwise.

#### Metal prefill round 8: the routed experts (November 2026)

The target was the 26B-A4B's routed-expert GEMMs (56 of ~118 ms a 512-token pass, round 7).
Measured first with `moe_bench` at its shapes and its recorded 512-token routing (ms per layer,
the whole `Backend::moe`: gather, gate / up, activation, down, combine), probes that drop parts
of the grouped kernel (wrong results): the kernel as it is 2.60-2.65; nothing but the loops and
the other kernels 0.89-0.93; the weights' loads and dequantization without threadgroup stores or
products 1.82-2.02, the same with the raw blocks only XORed (no dequantization) 1.87-1.95; the
products of constant weights 1.86-2.47. So the loads are ~1.0 ms over the base, about the
weights' streaming time (~390 GB/s: the dequantization's arithmetic costs nothing measurable), the
products ~1.2 ms (~50 TFLOP/s counting the 16-row padding, the matrix units' rate), and together
1.7 ms. Splitting the tiles in half, even tiles loading only and odd tiles multiplying only, took
2.19-2.79 ms: the two kinds of work running side by side slow each other down rather than
overlap. Everything tried to make them overlap failed (below); llama.cpp's `mul_mm_id` (64 x 32
tiles, K steps of 32, weights through threadgroup memory) and MLX's `gather_qmm_rhs_nax` (the
same, with NAX register fragments for the products) are built the same way as oxinfer's.

What changed:

- **Experts that add to a shared expert's output take the prefill plan.** The plans refused
  `Experts::add` (the routed sum added to what the shared expert wrote), so Qwen3.5 / 3.6 MoE
  checkpoints (a shared expert in every layer) had no prefill plan at all and ran op by op:
  Qwen3.5-35B-A3B Q4_K_M prefilled at 780-850 tok/s at 512 tokens (llama.cpp: 3250). The combine
  now adds (`moe_combine`'s `add`), and the op reads its output for the scheduling: 4.5-5x.
- **Gate / up pairs as one grouped GEMM** (`mmagp_*` for gate and up in one tensor, Gemma 4's
  layout; `mmagq_*` for tensors of their own, Qwen's GGUF): as round 7's dense `mmap_*`, a grouped
  tile's 64 weight rows are 32 gate and the 32 matching up rows, the activation runs in the stores
  (`act_mul4`'s expression), and the down projection's half rows come from `x_half`. The gate / up
  rows (rows x 2 x inter f32) are no longer written and read back by `silu_half`. Logits bit for
  bit the previous build's (the same values in the same order). `OXINFER_PF_XPAIR=0` keeps the
  two GEMMs and `silu_half`. +0.5-1% at 512 tokens on the 26B-A4B (`pf_ab`, 114.2 / 114.7 against
  115.0 / 115.6 ms), a few % at 2048 tokens in a noisy window.

Measured on 2026-11-26, one lock window per model and round (load averages 5-11, other agents'
jobs on the GPU), `llama-bench -p 512,2048 -n 0 -r 4` (llama.cpp master `de30697`) and
`parity_bench` of master `ee33a51` (before) and this round's build, interleaved, two rounds; best
of each, tok/s pp512 / pp2048:

| model | llama.cpp | before | after | after / llama.cpp |
|---|---|---|---|---|
| Qwen3.5-35B-A3B Q4_K_M | 3265 / 3232 | 849 / 1008 | 3802 / 4741 | 1.16 / 1.47 |
| Gemma 4 26B-A4B Q4_0 | 4144 / 3688 | 4427 / 5142 | 4459 / 5193 | 1.08 / 1.41 |
| Gemma 4 26B-A4B Q8_0 | 3573 / 3338 | 3219 / 3097 | 3768 / 4785 | 1.05 / 1.43 |

The Q8_0 rows moved the most with the GPU's other work: alternating the previous build, this one
with `OXINFER_PF_XPAIR=0` and this one in two more windows gave 3410 / 3357, 3464 / 3444, 3718 /
3533 and 3347 / 3356, 3661 / 3853, 3782 / 4143 (and on Q4_0 4466 / 4133, 4459 / 4144, 4437 / 4317
and 4449 / 4226, 4467 / 4361, 4494 / 4749): the pair GEMM is worth a few % at most; the rest of
the spread is the window.

Correctness (`pf_check`, raw corpus text, `draft=none lookup=0 mtp=0`):
- The pair GEMMs against `OXINFER_PF_XPAIR=0`: the first step's top-20 log-probabilities and the
  32 greedy tokens identical on Gemma 4 26B-A4B Q4_0 at 1500 and 4000 tokens (two plan steps),
  Q8_0 at 1500, and Qwen3.5-35B-A3B at 4000 (`mmagq_*`); `tests/gemma_moe_gpu.rs` (Q8 / Q4 fused
  experts in the plan) gives the same worst-row errors as before.
- Qwen3.5-35B-A3B, plan against the previous build's op-by-op GPU path / against the CPU
  (`device=cpu`): at 1500 tokens KL (top-20) 1.5e-3 with the 32 greedy tokens the same / 6.2e-4
  (the old GPU path against the CPU: 6.9e-4, both 3 of 32 greedy tokens, a near-uniform raw-text
  continuation); at 4000 tokens 6.4e-3 / 7.4e-3 (the old path against the CPU: 1.2e-2).

Measured and dropped (`moe_bench`, ms per layer at 512 tokens against 2.60-2.65 for the kernel as
it is, unless noted; results compared with the default kernels' through `OXINFER_MOE_SAVE` /
`OXINFER_MOE_CMP`, all bit-identical but the probes):

- **Producer / consumer** SIMD-groups (8 per threadgroup: 4 dequantize the next K step into a
  second weight tile while 4 run the product, one barrier a step): 2.52-2.59; in the pass +0.5-1%
  at 512 tokens and 5% slower at 2048 (128-row tiles). Three weight tiles (24 KB, one threadgroup
  a core): 2.77-2.81. Producers keeping 1, 2 or 4 steps of raw blocks in registers: 2.54-2.64.
- **The next K step's raw blocks loaded after the barrier that publishes the current one** (their
  latency under the products, in case barriers wait for loads in flight): 2.72-2.73.
- **Asynchronous copies into threadgroup memory**: the `air.simdgroup_async_copy_*` intrinsics
  are refused by the runtime compiler (`illegal string literal in 'asm'`).
- **Register operands for the products** (MLX's NAX fragments: `matmul2d` 16 x 32 x 16 on
  cooperative tensors filled in registers, the weights dequantized straight into the fragments,
  no threadgroup memory and no barriers): right, and 8.0 ms (2 SIMD-groups of 32 outputs) or 10.2
  (one of 64).
- **Each K step's weights dequantized once for a whole segment** (an expert's rows past its
  128-row tiles as one tile, 32-row products one after another): 3.03-3.05; one product of exactly
  the segment's rows (16-112, a kernel per size): 2.64.
- **Smaller or larger threadgroup tiles**: K steps of 32 (4 KB of weights, more threadgroups a
  core) 2.78-2.80; 128 outputs a threadgroup (the token rows read half as often) 3.04, and in the
  pass 121.4 against 116.2 ms; 8-row products for the 16-row tiles 2.92-2.96 (the matrix units'
  rows come in 16s: the padding to 16 rows stays); 32-row tiles as two 16-row products ~2.9.
- **Other operand paths**: the weights' blocks as 32-bit words (5 loads a block instead of 9
  halfwords) 2.75; the token rows staged in threadgroup memory beside the weights 2.83-2.85.
- **Occupancy**: 3 KB more threadgroup memory a threadgroup 2.63, 8 KB more (half the
  threadgroups a core) 2.77-2.81: occupancy is not what limits it.
- **Barriers between the tile sizes' grids** in the pass (128-, 32- and 16-row tiles one after
  another): 120.8 against 114.2 ms; their grids running together is worth 6%.

So the grouped GEMMs stay at the sum of their weights' streaming time and their products' time
less ~30%: on this GPU the matrix units and the memory traffic of the dequantizing loads do not
run at full rate together, in one threadgroup or across threadgroups. What is left is less work:
fewer padded rows (16-row granularity is the hardware's) or fewer weight bytes.

#### Metal prefill round 9: expert tiles (November 2026)

Round 8 found the routed experts' grouped GEMMs at the sum of their weights' loads and their
products. Measured again, outside oxinfer first (a Swift harness on the M5 Max, 2816
threadgroups of 44 K steps, the 26B-A4B's gate / up shape): streaming the weights alone (one
Q4_0 block a thread a step) took 0.75 ms, the products alone (32 x 64 x 64 a step, weights in
threadgroup memory) 0.59 ms, both in one kernel as the grouped GEMMs do 1.29 ms, and two
separate grids of each kind in one concurrent encoder 1.23 ms: no overlap even across kernels.
But with the next step's blocks loaded before this step's products and each step's 64 x 64
weights one contiguous run of memory, the fused kernel took 0.81 ms, close to the slower half
alone (16-row products: 0.74 ms; 128-row: 2.5 against 3.8). With the checkpoint's row-major
layout (each step 64 pieces of 36 bytes, one row's length apart) no variant came close: a step
ahead 1.06-1.13 ms, two or three steps ahead 1.0-1.06, four steps' blocks of a row in one load
1.08, threads reading consecutive halfwords of the rows (each instruction one run) 1.02-1.06;
the row-major stream alone, with nothing between its loads, ran at 0.62 ms. So the row-major
loads are fine for DRAM on their own; spread over 64 rows and issued a step at a time between
products, they are not.

In the grouped GEMMs themselves (`moe_bench`, the 26B-A4B's shapes and recorded 512-token
routing, wrong results for the probes), the contiguous layout alone did it, and the prefetch
added nothing (2.47-2.49 ms a layer without, 2.51-2.54 with; the row-major kernel 2.62-2.69,
and with the prefetch 2.66-2.72). With it, the weights' loads cost nothing measurable beyond the
other work (no products: 0.72-0.74 ms; neither loads nor products: 0.66-0.74), the products
alone take 1.8-2.2 ms, all of it 2.5: what is left is the products (at the matrix units' rate,
24% of their rows padding at 512 tokens), the f32 output stores (~0.25 ms a layer) and the
gather / activation / combine kernels.

What changed:

- **Tiled expert copies** (`MetalBackend::tiled_experts`). When a model builds its prefill plans,
  each MoE layer's routed experts (GGUF, any block format the grouped GEMMs take: Q4_0, Q8_0,
  the K-quants, i-quants, ...) are copied by the GPU (`tile_blocks`) into one private buffer per
  projection with each band of 64 rows stored block column by block column: block b of row r at
  block ((r / 64) nb + b) 64 + r % 64. A grouped tile's K step (64 rows, two 32-blocks each)
  then reads 2 x 64 consecutive blocks. A K-quant super-block covers four steps, each reading a
  third of it, so Q4_K, Q5_K and Q6_K go further (`kquant_parts`, `kpart`): each band's column
  of 64 super-blocks is stored part by part, first what every 32-block reads (Q4_K's 16 bytes of
  scales; Q5_K's 48 with the high bits; Q6_K's scales and d), then what each K step reads (a
  pair of 32-blocks' 32 quant bytes; Q6_K: a half's 64 low and 32 high bytes), the 64 rows' copies
  of a part one after another. The GGUF dequantizers find blocks through `gblk` / `kpart`, which
  take the layout from the row length's top bit (`GG_TILED`): the same values in the same order,
  so the same results bit for bit. The plans of one model
  share the copies (`shared_wraps`, released with the last plan). Decoding keeps reading the
  checkpoint, so the copies take as much memory again as the experts: the 26B-A4B Q4_0's peak
  footprint goes from 17.0 to 29.8 GB, and its first prompt takes 0.3 s more (the copy; since
  [round 10](#metal-expert-tiles-round-10-one-copy-november-2026) decoding reads the copies
  too and the checkpoint's experts are let go, so the copies cost no memory). By
  default (`gpu_expert_tiles=auto`) they are made on GPUs with matrix units while all of them
  stay within a quarter of the machine's memory, not where the OS limits an app's memory (iOS);
  `gpu_expert_tiles=0|1` (engine / server / C API), `--gpu-expert-tiles off|on`,
  `OXINFER_GPU_EXPERT_TILES=0|1` or `gpu::set_expert_tiles` turn them off or on (on: also without
  matrix units, past the budget, and in the per-layer MoE uploads of models without prefill
  plans).

`pf_ab` (one process, tiles off and on alternated pass by pass, best (median) of 16-20, load
averages 4-6, other agents' jobs on the GPU):

| model | 512 tokens: off | on | 2048: off | on |
|---|---|---|---|---|
| Gemma 4 26B-A4B Q4_0 | 115.35 (116.15) ms | 109.18 (109.60), -5.3% | 397.2 (464.6) | 385.9 (454.2), -2.8% |
| Gemma 4 26B-A4B Q8_0 | 136.77 (139.13) | 127.63 (130.38), -6.7% | 450.0 (485.8) | 431.1 (473.7), -4.2% |
| Qwen3.5-35B-A3B Q4_K_M | 134.70 (135.08) | 126.19 (126.76), -6.3% | 433.7 (483.5) | 419.4 (470.2), -3.3% |

Per op (`OXINFER_PF_PROFILE`, 26B-A4B Q4_0, 512 tokens, ms per pass): gate / up 37.0 -> 32.6,
down 19.3 -> 17.8. Qwen's K-quant experts as whole super-blocks a row (each step's runs then
broken by the parts other steps read) gained 2.6% / 1.7%; stored part by part, 6.3% / 3.3%
(`moe_bench` at its shapes, uniform routing: 3.22 -> 2.93 ms a layer at 1024 tokens, 4.98 ->
4.56 at 2048). With uniform routing (`moe_bench` without recorded routes) the tiles take 10% off a
layer at 512 tokens, 9% at 1024, 6% at 2048, 4% at 4096: the more rows an expert has, the more
rows each step's weights serve.

Measured on 2026-11-26, `llama-bench -p 512,2048 -n 0 -r 4` (llama.cpp master `de30697`) and
`parity_bench` of master `ba151dd` (before) and this round's build, interleaved model by model
in one lock window per round, four rounds in two sessions (load averages 3.5-13, other agents'
jobs on the GPU: single runs moved by up to 30%, so the table keeps each engine's best), tok/s
pp512 / pp2048 (the 26B-A4B rows with whole-block tiles; Qwen's from the build before its K-quant
parts, the `pf_ab` row above has those):

| model | llama.cpp | before | after | after / llama.cpp |
|---|---|---|---|---|
| Gemma 4 26B-A4B Q4_0 | 4168 / 3996 | 4478 / 5223 | 4712 / 5369 | 1.13 / 1.34 |
| Gemma 4 26B-A4B Q8_0 | 3707 / 3417 | 3797 / 4711 | 4058 / 4999 | 1.09 / 1.46 |
| Qwen3.5-35B-A3B Q4_K_M | 3260 / 3137 | 3771 / 4614 | 3931 / 4821 | 1.21 / 1.54 |

Correctness (`pf_check`, raw corpus text, `draft=none lookup=0 mtp=0`): the first step's top-20
log-probabilities and the 32 greedy tokens identical to the previous build's (master `ba151dd`)
on Gemma 4 26B-A4B Q4_0 at 1500 and 4000 tokens (two plan steps), Q8_0 at 1500, and
Qwen3.5-35B-A3B Q4_K_M (Q4_K gate / up, Q5_K down: `mmagq_*`) at 1500 and 4000; the output
files are the same bytes. `metal::tests::tiled_experts_match`: the grouped GEMMs on tiled
Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, MXFP4 and F16 experts (fused and separate gate / up,
128-, 32- and 16-row tiles) give the row-major ones' results bit for bit. Dense models are unchanged (Llama-3.2-1B
Q4_K_M 18486-18617 tok/s at 512 tokens against the previous build's 18545-18569, alternated).

Measured and dropped (`moe_bench` unless noted; the matrix units' rates from the Swift harness):

- **128 outputs a threadgroup** for the 16-row tiles or all tiles: the harness puts 16 x 128
  products at 53-63 TFLOP/s against 30-49 for 16 x 64 on four SIMD-groups, but in the grouped
  GEMMs (16 KB of weights a threadgroup) 2.64-2.70 ms against 2.49-2.53 for the 16-row tiles,
  4.0 for all.
- **16-row tiles on two SIMD-groups** (64 threads, two blocks each a step; the harness: 64
  TFLOP/s against 49): `moe_bench` 2.42-2.50 against 2.49-2.50, but the pass 118.5 ms against
  110.5 (pair GEMMs off in both).
- **The next K step's blocks in registers** with the tiled layout (as in the harness): no
  better than without (above).

#### Metal expert tiles round 10: one copy (November 2026)

[Round 9](#metal-prefill-round-9-expert-tiles-november-2026)'s tiled copies of the routed experts
served only the prefill GEMMs; decoding read the checkpoint's row-major experts, so a MoE model
held its experts twice (26B-A4B Q4_0: 31 GB peak instead of 18). Now the decode kernels read the
copies too, and the checkpoint's experts are let go once a layer has its copies:

- **Decode kernels on the tiled layout** (`mvxt_<fmt>_<rows>x<groups>_pair` / `_sum`). The
  one-token expert kernels (`mvx_*`: a row a SIMD-group, a lane a 32-value chunk) would read a
  tiled row as 32 pieces a band's column apart (each lane a different cache line: the pair
  kernel at 1, 2, 4, 8 rows a SIMD-group decoded 0.98, 0.95, 0.82x as fast as on the checkpoint).
  The tiled kernels put consecutive rows on consecutive lanes instead (16 rows a SIMD-group, two
  lanes a row, 8 SIMD-groups a threadgroup for the gate / up pairs and 4 for the down sums, each
  taking a run of the row's chunks): every load of a SIMD-group reads the 16 rows' copies of a
  block, one run of memory. The raw formats' dot products got `<type>T` twins that find the
  same bytes at their tiled places (`tblk` / `tpart`, K-quants part by part), the others go
  through the GEMM dequantizers, which read the layout from `GG_TILED` already. The products are
  the same, summed in another order (runs, then shuffles and threadgroup memory): tiled decoding
  is not bit-identical to the checkpoint layout's (`tiled_experts_match`: within 1e-5 of it in
  every geometry, every format), but every kernel of a plan (one token, verification passes,
  which run the expert kernels per token) uses the same ones, so speculative decoding still
  gives the logits of plain decoding.
- **One copy** (`expert_tables`, `moe_state`). The first plan (decode, verification or prefill)
  or per-layer MoE upload of a layer makes the copies, shared by the model's other plans and
  uploads (`tiled_shared`: later ones never wrap the checkpoint's experts again). Then the
  checkpoint's experts' wraps are released and their pages given back
  (`safetensors::release_copied`, on a thread of its own): pages of a GGUF file read into memory
  (the default on Metal) are mapped over in place from the file (copy-on-write, so they read the
  same bytes, from the file, if a CPU path ever needs them: LoRA on experts, a fallback), pages
  of a mapped file dropped from the page cache. The copies then take the experts' place, so the
  automatic mode no longer keeps them within a quarter of the machine's memory (it still does
  for experts it cannot give back, not in a checkpoint file's memory), and it now applies to
  decoding as well, on GPUs with matrix units. Streamed models (`stream_gpu`) keep the
  checkpoint's layout.

Peak footprint (`/usr/bin/time -l`, the CLI with a 2116-token prompt (Qwen: 2041) and 64 greedy
tokens), master before (tiles automatic, i.e. on for the prefill plans) and this round:

| model | before: tiles off | before: auto | after: auto | after: off |
|---|---|---|---|---|
| Gemma 4 26B-A4B Q4_0 | 18.17 GB | 31.03 | 18.13 | 18.17 |
| Gemma 4 26B-A4B Q8_0 | 30.42 | 54.70 | 30.39 | 30.42 |
| Qwen3.5-35B-A3B Q4_K_M | 24.32 | 43.82 | 24.45 | 24.32 |

The greedy tokens of all four runs of each model are the same. `dec_ab` (128 tokens after a short
prompt, tiles off and on alternated in one process, best (median) of 14-16; other agents' jobs
on the GPU):

| model | tiles off | tiles on |
|---|---|---|
| Gemma 4 26B-A4B Q4_0 | 155.0 (153.6) tok/s | 155.8 (154.5), +0.5% |
| Gemma 4 26B-A4B Q8_0 | 112.0 (109.3); 112.8 (98.0) | 110.6 (107.9); 111.7 (97.0), -1% |
| Qwen3.5-35B-A3B Q4_K_M | 145.7 (143.1); 145.0 (143.2) | 144.4 (142.0); 143.2 (141.3), -1% |

Measured and dropped: the checkpoint layout's lane mapping on the tiles with more rows a
SIMD-group (bit-identical, 1-8 rows: -2 to -18%); other geometries (pairs: 32 x 4 -1%, 4 x 8
-1%, 32 x 1 -24%; sums: 16 x 8, 8 x 8, 32 x 8, 32 x 4, 8 x 4 -1 to -3%; the sums' SIMD-groups
over the slots rather than the chunks: no change); a tile copy through threadgroup memory
(reads and writes each one run: slower than one thread a block, 550 against 460 ms for the
26B-A4B Q4_0).

Prefill passes are as fast as round 9's (`pf_ab`, 512 tokens, best (median) of 12, off / on:
26B-A4B Q4_0 114.25 (114.49) / 108.26 (108.58) ms, Qwen3.5-35B-A3B 133.57 (133.69) / 125.37
(125.49)). The copy now comes with the first plan of any prompt (decode plans too), not only the
first long one: the first prompt of a model (2116 tokens above) takes 1.02 s against 0.87 before
(0.52 without tiles) for the 26B-A4B Q4_0, 1.47 against 1.29 (Q8_0), 1.58 against 1.03 (Qwen,
whose K-quant parts copy slower); once per load. Speculative verification (prompt lookup, 88%
accepted) and Inkling-2-Mini (its own kernels: no tiles) give the same tokens as before.

**The first prompt's cost (November 2026).** A one-shot CLI run (a ~3,700-token prompt, 16 greedy
tokens) paid for the copies in its prefill: Nemotron-3.5 Lightning Q4_0 1.28-2.4 s against 0.78
with `OXINFER_GPU_EXPERT_TILES=0` (the range depending on the machine's load). Two parts:

- the copies themselves, 46 matrices of 342 MB at 8 to 20 ms each (GPU time 0.58 s): filling
  fresh private memory, as the same copy into a buffer it had already filled took 2 to 3 ms;
- each MoE layer giving the checkpoint's experts back (`release_copied` on a thread of its own,
  ~0.45 s of system time for a layer's 0.68 GB of pages a GPU buffer had wrapped; 30 ms a GB for
  pages no buffer had) while the plan's next layers wrapped, copied and released buffers under
  the same memory-map lock: a layer's expert tables took 22 ms before the first releases
  started, 64 to 88 ms after.

The second is gone: `release_copied_later` holds the ranges until the plan is built (or until
they pass an eighth of the machine's memory), then gives them back on a thread per layer while
the prompt runs (which it does not slow: 1.38-1.42 s with the releases right after the build or
5 s later). One-shot CLI runs, the same binary twice in a row (its shaders compiled; two rounds,
seconds of the load plus the prefill, i.e. to the first token, and the peak footprint):

| model (prompt) | before | now | tiles off |
|---|---|---|---|
| Nemotron-3.5 Lightning Q4_0 (3,719) | 2.24 / 2.84 s, 21.9-22.5 GB | 2.09 / 2.61, 36.9 GB | 1.74 / 1.75, 20.8 |
| Gemma 4 26B-A4B Q4_0 (3,838) | 3.33 / 2.36, 19.2 | 2.59 / 2.32, 29.1-29.4 | 1.88 / 1.84, 19.2 |
| Gemma 4 26B-A4B Q8_0 (3,838) | 4.47 / 3.60, 31.5 | 3.17 / 3.21, 47.3-48.1 | 2.60 / 2.49, 31.5 |
| Qwen3.5-35B-A3B Q4_K_M (3,722) | 3.89 / 3.68, 24.9-25.1 | 3.93 / 3.70, 41.0 | 2.07 / 2.09, 24.1 |

(Qwen's decode plan is built while the model loads, beside the prefill plan, so its copies were
already made outside the prefill's path and the order of the two builds decides the rest.) The
peak is the price: the checkpoint's experts and their copies are both in memory until the build
ends, as before round 10 but only for the build (bounded by the eighth of memory: 4 GB on a
32 GB machine, where it flushes after every few layers). By default (`--gpu-defer-expert-release auto`, engine / server / C API
`gpu_defer_expert_release=auto`) they are held only while the system's free memory stays above
a quarter of the machine's after each layer's copies, else given back at once; `on` always holds
them (up to the eighth), `off` gives them back layer by layer as before. The tokens are those of the previous
build where it was deterministic itself (Nemotron, the 26B-A4B Q8_0; the 26B-A4B Q4_0 and
Qwen3.5's 16 tokens differ between two runs of the same binary, before as now).

Tried and dropped: mapping the routed experts from the file at load instead of reading them
into memory (`MAP_PRIVATE`: Metal's wrap of the copy-on-write pages for the tile copy makes them
private copies, prefill 3.7-5.0 s; `MAP_SHARED` read-only: 4.1-6.9 s, though a whole `--mmap`
load did 1.47 s), one thread giving everything back (2.65 s of work after a prompt: a
one-shot run then waited ~1.3 s at exit, and the peak grew to 34 GB as it lagged), the same in
64 MB pieces (exit 13 s later: the pieces split the memory map). What is left is the fill of
fresh memory; making it disappear for one-shot runs would take building the copies after the
first prompt (its prefill on the checkpoint's layout, bit-identical; the decode plans, whose
tiled kernels are not, would have to wait for them or be rebuilt between replies).

Whether the copies should stay on for Q8_0 and the K-quants, whose decoding they slowed by ~1%
(above): `dec_ab` (128 tokens, 12 rounds, best / median), off / on: 26B-A4B Q8_0 119.7 / 119.3
against 119.0 / 118.8 tok/s (-0.5%), Qwen3.5-35B-A3B Q4_K_M 148.9 / 148.6 against 148.4 / 148.0
(-0.4%), 26B-A4B Q4_0 165.1 / 164.3 against 168.3 / 159.4 (noise); the same tokens. Against
their prompts' 6.3-6.7% (round 9) that is not a case for turning them off, so the default
stays.

#### Metal decode round (November 2026)

One-token decode steps on Metal (the whole pass in one plan, see
[Decoding on the GPU](#decoding-on-the-gpu)), against llama.cpp's Metal decode. M5 Max shared with
other jobs (load averages 3-5 in the runs below; another session's GPU checks ran now and then,
so every comparison is alternated). llama.cpp is the master of 2026-11-21 built in the prefill
rounds (`llama-bench -n 128 -p 0 -r 3`, its average); oxinfer `parity_bench MODEL pp= tg=128
reps=3 lookup=0 draft=none mtp=0` (the best of 3; medians within 1% except where noted), the
engines run model by model back to back. "Before" is master `a1c3bbc`. tok/s:

| model | llama.cpp | before | after | after / llama.cpp |
|---|---|---|---|---|
| Llama-3.2-1B Q4_K_M | 438 | 422 | 478 | 1.09 |
| Llama-3.2-1B Q8_0 | 320 | 318 | 347 | 1.08 |
| Llama-3.2-1B Q5_K_M (`llama-quantize` from the f16 GGUF) | 327-394 | 360 | 435 | 1.10-1.33 |
| Orpheus 3B Q4_K_M | 198 | 192 | 211 | 1.06 |
| Qwen3-8B Q4_K_M | 98.9 | 97.0 | 104.0 | 1.05 |
| Qwen3-8B Q8_0 | 63.6 | 62.8 | 66.4 | 1.04 |
| Qwen3-14B Q8_0 | 32.4-34.2 | 36.5-36.8 | 37.2-37.4 | 1.09-1.15 |
| Qwen3.5-9B BF16 | 31.6 | 35.5 | 35.7 | 1.13 |
| Gemma 4 12B Q8_0 | 36.7-39.7 | 39.6-40.6 | 40.1-42.2 | 1.06-1.09 |
| Gemma 4 26B-A4B Q4_0 | 123 | 135 | 149 | 1.21 |

(The 12-15 GB Q8_0 models' runs varied by 5-10% with the page cache, other jobs holding large
models: two windows each. The 27B GGUF and Zawen were not in the cache.) Before this round
oxinfer was 0.96-0.99x llama.cpp on the Llama 1B Q4_K_M, Orpheus and Qwen3-8B rows and level on
the Q8_0 ones; it is now ahead on every model measured. Greedy text (`--no-system`, 200 tokens) is
the previous build's on Llama 1B Q4_K_M, Qwen3-8B Q4_K_M, Gemma 4 12B and 26B-A4B, and `pf_check`
(128 greedy tokens after two raw-text prompts) agreed on nine of them (all but Qwen3-14B, not run);
Qwen3-8B with its DSpark draft and `--exact-verify` still gives the plain greedy text token for
token.

**Matvec bandwidth.** The note that Q4_K / Q5_K matvecs read 450-530 GB/s against 550-590 for
Q6_K / Q8_0 was stale for Q4_K: streaming large matrices (no barrier between them, a ring of
weight copies larger than the caches), every format but Q5_K was already at 555-595 GB/s
(Q4_K 556-591, Q6_K 558-594, Q8_0 564-587, Q4_0 571-595). Q5_K was at 425-440, its fifth bits
converted and multiplied apart from the nibbles (llama.cpp's kernel sums them apart too); they
are now merged into each value's byte first (one conversion and product per value): 541-561 GB/s
(2048x2048 534 -> 584, 4096x4096 439 -> 559, 12288x4096 432 -> 551, 4096x12288 425 -> 561,
alternated in one process). The multi-token kernels call the same function, so speculative
verification stays exact.

**Where the time goes.** A decode pass is a chain of dependent ops, and with the matvecs at the
memory's rate the rest is the fixed cost of each step of the chain. Taking kinds of ops out of
the pass (`OXINFER_DEC_ONLY`, wrong results, timing only), GPU ms per token, before -> after:

| | Llama-3.2-1B Q4_K_M | Qwen3-8B Q4_K_M | Orpheus 3B Q4_K_M |
|---|---|---|---|
| matvecs alone (no barriers) | 1.42 -> 1.40 | 7.97 -> 7.89 | 3.59 -> 3.54 |
| + the barriers between them | +0.24 -> +0.26 | +0.69 -> +0.71 | +0.61 -> +0.63 |
| + norms | +0.16 -> +0.12 | +0.47 -> +0.31 | +0.32 -> +0.21 |
| + RoPE / KV append | +0.05 -> +0.04 | +0.08 -> +0.12 | +0.04 -> +0.08 |
| + attention (16-150 keys) | +0.31 -> +0.11 | +0.80 -> +0.32 | +0.39 -> +0.22 |
| whole pass | 2.17 -> 1.88 | 10.0 -> 9.25 | 4.94 -> 4.49 |

(After: the `+` rows from the build before the SIMD-group change below, which shortened the
barrier and norm stages again; the whole-pass rows are the final build.) llama.cpp's passes take
2.01 / 9.79 / 4.78 ms of GPU time (its command buffers' spans), so oxinfer's GPU time per token is
now 5-7% below llama.cpp's.

Against the time to stream each model's weights once (every tensor but the token embedding,
the head included, routed experts at k / n; 590 GB/s, the matvecs' rate), GPU ms per token
(`OXINFER_METAL_TRACE`, medians of 64-token runs, the two builds alternated twice):

| model | GB per token | streaming | before | after | after / streaming | step (host included) |
|---|---|---|---|---|---|---|
| Llama-3.2-1B Q4_K_M | 0.80 | 1.36 | 2.16-2.17 | 1.88 | 1.38 | 2.05-2.06 |
| Llama-3.2-1B Q8_0 | 1.31 | 2.23 | 2.93-2.97 | 2.66-2.70 | 1.21 | 2.84-2.90 |
| Orpheus 3B Q4_K_M | 2.08 | 3.53 | 4.89-4.94 | 4.47-4.48 | 1.27 | 4.66 |
| Qwen3-8B Q4_K_M | 4.67 | 7.92 | 9.96-9.97 | 9.26-9.28 | 1.17 | 9.47-9.49 |
| Qwen3-8B Q8_0 | 8.04 | 13.63 | 15.34 | 14.63 | 1.07 | 14.86-14.87 |
| Gemma 4 12B Q8_0 | 12.65 | 21.45 | 24.36-24.41 | 23.28-23.32 | 1.09 | 23.54-23.60 |
| Gemma 4 26B-A4B Q4_0 | 2.56 | 4.34 | 7.12-7.16 | 6.40-6.49 | 1.48 | 6.60-6.73 |

What separates a pass from its weights' streaming time is the ~8 dependent steps per layer
(more in Gemma's MoE layers), each paying the GPU's drain and ramp, 2.5-3 us per barrier stage:
the small models, with the least work per stage, lose the most.

Host time per token: the GPU starts a command buffer ~95 us after its commit and the host wakes
~55-70 us after it ends, plus 15-45 us to copy the logits out: ~180-200 us of a step besides its
GPU time (llama.cpp ~290 us on Llama 1B: 2.30 ms per token for 2.01 ms of GPU time).

What changed (logits bit-identical unless noted):

- Attention: up to 512 keys one query head per threadgroup, up to 1024 two (each head's
  arithmetic is the same whatever the grouping), so short contexts spread over 32 threadgroups
  instead of 8; the value rows of 8 keys (4 for heads of 256, 2 for 512, to stay in registers)
  are loaded together instead of as a chain. In isolation, 36 layers with barriers, 32 heads of
  128 over 80 keys: 15.3 -> 6.1 us per layer; heads of 256 at 150 keys 19.8 -> 13.3; 2048 keys
  54.5 -> 45.4.
- RMSNorm / AddNorm kernels on n/8 threads with their weights loaded up front: 4.6-5.3 ->
  3.2-4.0 us per norm (sums in another order: greedy unchanged, first-token logits within 4e-6).
- Matvecs: 4 SIMD-groups per row from rows of 2048 values (a SIMD-group per 16 chunks, at most
  4; it was per 64). Streaming, a SIMD-group per row is as fast or faster, but in a pass, where
  each matvec waits for the op before it, the wider split finishes sooner: Orpheus 4.70 -> 4.49
  ms, Llama 1B Q4_K_M 1.94 -> 1.88, Gemma 4 26B-A4B 6.62 -> 6.44, Qwen3-8B Q8_0 14.84 -> 14.73
  (the multi-token kernels take the same split, so verification stays exact).
- Q5_K matvecs as above.
- Gemma 4 26B-A4B: the routed experts' post norm (`ob += norm(eo) w`) runs in the residual
  step's AddNorm kernel (`dec_norm_add_norm`, `dec_rms_norm`'s body on the same threads, so the
  same bits; `OXINFER_DEC_NORM_PRE=0` keeps the separate norm): a dispatch and a barrier fewer
  per layer, 6.41 -> 6.31-6.38 ms.

Measured and dropped:

- Folding each RMSNorm into the matvecs that read it (the kernel takes x and the norm weight,
  dots x * w and scales by rsqrt of the sum of squares its lanes take of x, so the norm's
  dispatch and barrier go): slower everywhere, as the L1 traffic of x and w per chunk (256 bytes
  per 16 of Q4_K) became the limit. Qwen3-8B Q4_K_M 9.68 -> 10.2-10.4 ms with 1-8 rows per
  threadgroup, Llama 1B 2.03 -> 2.06-2.13, Orpheus 4.78 -> 5.04-5.12.
- The norm taken by the producing matvec's last threadgroup (an atomic count, device-scope
  fences, `dec_rms_norm`'s sums replayed exactly): bit-identical, but the fences in every
  threadgroup cost more than the dispatch they save (36 x a 4096 x 4096 Q4_K matvec and norm:
  43 -> 105 us per layer; 2048 x 2048: 11.5 -> 36.8).
- Prefetching the next matvec's weights into the caches during the light stages (norm, RoPE):
  no gain (a 4096 x 4096 Q4_K matvec after a norm 25.4 us, 24.5-31.4 with 10-50% prefetched).
- Matvec splits by matrix size (the old 1-2 SIMD-groups for matrices of over 1M chunk-rows) and
  2-16 rows per threadgroup: no better in passes (Qwen3-8B 9.25 vs 9.27-9.34 ms) though some
  stream faster alone.
- Attention with 64-key splits at short contexts (more threadgroups, a combine pass): slower
  (80 keys 15.3 -> 18.1 us); fewer SIMD-groups per threadgroup: no change.
- Host latency: a command buffer committed ahead and released by a shared event starts ~80 us
  after the signal instead of ~105 after a commit (not worth restructuring the step for); a
  GPU-side spinner holding the queue never sees the host's flag; a flag the last kernel writes is
  seen ~20 us after the GPU ends instead of ~60, but nothing guarantees the logits written
  before it are visible to the CPU then, so the step still waits for completion.

Tools: `examples/parity_bench` with `pp=` for decode only; `OXINFER_METAL_TRACE=1` per-step
GPU / host timing; `OXINFER_DEC_ONLY=barrier,mv,norm,qk,attn,...` (timing only);
`cargo test --release --lib decode_mv_bench -- --ignored` (matvecs; `OXINFER_MV_BARRIER=1` for
a barrier after each).

#### Exact multi-token matvecs (November 2026)

The decode library's multi-token matvecs (`mvk_*`, the exact kernels of speculative and lookup
verification passes, `--exact-verify`, Inkling-2's passes of 2 to 16 tokens, and the odd-shaped
matrices of prefill plans) must give every token's rows bit for bit as the one-token kernels do,
so that a verification pass reproduces plain greedy decoding. This round made them exact on
every format and cheaper per token. One-token decoding is unchanged bit for bit (the one-token
kernels' outputs over every format, shape, split and mode against the previous build's, and the
logits digest of 32 greedy tokens on the four Inkling-2-Mini checkpoints).

**Exactness.** The library is compiled with fast math, and `#pragma clang fp reassociate(off)` only
stops reassociation: the compiler still fuses any product into a following sum, and it chose
differently in the two kernels. On MLX's affine 4-bit rows the one-token kernel computes the
block as `fma(o, sum(x), d * (q - 8) . x)` (of six candidate orders, the one that matches it);
the multi-token kernel, the same source in another loop, was compiled to another order, so
`inkling2_bench --exact` found up to 1.4e-5 between a
verification pass and one-token passes on mlx-community 4bit (a third to most of the logits;
before: 241061 of 400116 logits of 2 tokens, 632761 of 800232 of 4, up to 1.38e-5). The sums the
compiler had fused are now written out with contraction off and shared by both kernels
(`q4_affine`; `kq_fin` for Q4_K / Q5_K; `q6_pair` and `q6_sum` for Q6_K, whose float4 dot
products were lowered as two multiply-add chains each and whose final product by `d` the compiler
fuses with the lane's running sum), each found by compiling the candidate orders and keeping the
one whose one-token outputs equal the previous build's (`OXINFER_MV_DUMP`). With it,
`inkling2_bench --exact 2,3,4,5,8,12,16` gives 0 differing logits on all four checkpoints (MLX
4-bit, UD-IQ3_XXS, Q8_0 and the bf16 release), after prompts of 64 and 200 tokens.
`decode_mvk_matches_single_token` now covers every format of the decode library (the 21 GGUF
types, bf16, oxinfer Q8 and Q4, Q4 with MLX offsets per 64 and per 32 values), every mode (store,
add, SiLU and GELU pairs, gated add), rows of 512, 1536 and 4096 values (one or several chunks a
lane) and 2 to 16 tokens.

**The kernels.** A lane must sum the same chunks in the same order as in the one-token kernel
(lane l of SIMD-group s takes chunks 32 s + l, then every 32 KS), and the SIMD-group and
threadgroup sums must run in the same order, so the multi-token kernels keep the one-token split
and change what each lane holds:

- Kernels for exactly 1 to 8 tokens and for 16 (`MVK_CLASSES`; a step runs the smallest class
  that holds it, `MvkPipe::pick`), the token loops without bounds below 16; the 16-token class
  runs as many tokens as the step has, in sweeps of 8 (accumulators for 16 at once measured 1.5-2
  times slower). The previous kernels ran every step of up to 8 tokens through one 8-token kernel
  in sweeps of 4.
- Every format decodes a chunk once for all the tokens: Q4_K, Q5_K, Q6_K and the GGUF formats of
  the generic kernel (IQ, Q2_K, Q3_K, ...) used to rerun the one-token dot product per token,
  reloading and re-decoding the quants.
- The decoded quants as half (exact for 4-bit, 5-bit, 6-bit and 8-bit values: half the registers)
  or float (no conversion at each use), and one or two rows a threadgroup, chosen per format, row
  length, SIMD-group split, token class and mode (`mvk_variant`, from `decode_mvk_bench` over
  every variant), plus a third kind, sweeps of 4 tokens bounded by the step's count and finished
  token by token with float quants (the previous kernels' structure), which stays faster for 9-16
  tokens of 4-bit rows and for SiLU / GELU pairs of more than 8 tokens. Pairs (each lane holding
  both matrices' chunks) take one row with half quants up to 8 tokens: Qwen3-8B's 12288 x 4096
  gate / up pair at 8 tokens of Q8_0 375 us against 851 with two float rows.
- Kernels of one SIMD-group a row reduce without threadgroup memory (every lane holds every sum
  after the SIMD-group sums).
- Matrices of fewer than 1024 rows take one row a threadgroup, to spread their rows over the
  GPU (a rule, not measured on its own).

**Kernel times** (`decode_mvk_bench`: a ring of copies of the matrix larger than the caches, one
dispatch after the other, best of 4 x 32; the previous kernels with their 2 rows a threadgroup
against this build's, in one window under the bench lock; us, and the one-token kernel's time on
the same matrix). 12288 x 4096 on 4 SIMD-groups a row (a Qwen3-8B gate or up projection):

| Format | one token | 2 tokens | 4 tokens | 8 tokens | 16 tokens |
|---|---:|---:|---:|---:|---:|
| Q4_K | 59 | 87.4 -> **68.7** | 176 -> **116** | 360 -> **279** | 868 -> 800 |
| Q5_K | 66 | 104 -> **73.5** | 210 -> **119** | 441 -> **286** | 1139 -> **810** |
| Q6_K | 76 | 99.8 -> **73.7** | 212 -> **91.5** | 428 -> **184** | 1033 -> **592** |
| Q8_0 | 94 | 105 -> 94.4 | 155 -> **105** | 331 -> **258** | 858 -> **646** |
| Q4_0 | 58 | 68.9 -> 67.9 | 134 -> 116 | 304 -> 269 | 770 -> 678 |
| MLX 4-bit (affine) | 62 | 97.9 -> 79.8 | 132 -> 125 | 305 -> 287 | 681 -> 773 |
| oxinfer Q4 | 59 | 75.6 -> 71.8 | 126 -> 125 | 292 -> 283 | 659 -> 752 |
| oxinfer Q8 | 100 | 101 -> 100 | 128 -> 108 | 246 -> 232 | 598 -> 678 |
| bf16 | 173 | 173 -> 173 | 179 -> 178 | 292 -> 250 | 700 -> 744 |
| IQ3_XXS | 59 | 93.0 -> **63.5** | 179 -> **101** | 402 -> **253** | 917 -> **729** |

Inkling-2-Mini's shapes on one SIMD-group a row (its matvecs' split), the 4-token column; the
head is the 201024 x 2304 LM head:

| Format | 2304 x 3072, one token | 4 tokens | head, one token | head, 4 tokens |
|---|---:|---:|---:|---:|
| MLX 4-bit | 11.0 | 21.9 -> 21.2 | 469 | 1128 -> 1268 |
| Q8_0 | 15.2 | 21.8 -> 21.0 | 841 | 1044 -> 1153 |
| Q4_K | 10.3 | 29.3 -> **19.8** | 472 | 1825 -> **1238** |
| Q6_K | 12.4 | 27.6 -> **18.0** | 666 | 1642 -> **1024** |

The times of separate windows moved by up to 10-25% for the 16-token runs of the previous
kernels (Q8_0 659 to 858 us), so read that column's small differences as noise. What did not
improve: the MLX 4-bit rows, whose previous kernels were faster because they rounded differently
(the exact sum costs 2-12%), and 9-16 tokens of the oxinfer Q4 rows. (These tables and the
end-to-end runs below predate the last change, the oxinfer Q4 dot in the previous kernels' shape:
4096 x 12288 at 8 tokens 362 -> 335 us, at 16 715 -> 672.) NVFP4 has no decode-library
kernel (Inkling's NVFP4 experts run its own kernels).

**Verification passes.** Inkling-2-Mini, `inkling2_bench -n 64 -r 2 -v 1,2,4,8 --chain`, best of 3
interleaved runs of the previous build (`f6ebf5f`) and this one, under the bench lock (load
2-4); ms per pass, and in brackets the pass as a multiple of a one-token pass (`verify1`):

| Checkpoint | 1 token | 2 tokens | 4 tokens | 8 tokens |
|---|---:|---:|---:|---:|
| mlx-community 4bit | 9.08 -> 9.13 | 13.72 (1.51) -> 13.73 (1.50) | 19.73 (2.17) -> 20.06 (2.20) | 33.45 (3.68) -> 34.14 (3.74) |
| unsloth UD-IQ3_XXS | 9.53 -> 9.56 | 14.05 (1.47) -> **13.36 (1.40)** | 21.29 (2.23) -> **20.32 (2.13)** | 37.51 (3.94) -> **35.58 (3.72)** |
| ggml-org Q8_0 | 12.45 -> 12.45 | 16.87 (1.36) -> 16.51 (1.33) | 22.56 (1.81) -> 22.65 (1.82) | 37.89 (3.04) -> 37.77 (3.03) |

Chained greedy decoding (`tg64`) is unchanged (8.84-8.87 ms a token before, 8.86-8.91 after on
the 4-bit file). Inkling's passes spend most of their time in its own expert kernels; of the decode
library's matvecs, the UD-IQ3_XXS file's K-quant and IQ rows gain the most. The MLX 4-bit
verification passes cost 2% more than before: the previous kernels were faster on those rows
because they summed them differently from the one-token kernels (the rounding fixed above).

Qwen3-8B with its DSpark draft (ankk98's block-7 Q4_K_M) and `--exact-verify`, the code prompt,
128 tokens, `--spec-draft-fixed --draft-tokens N` so that every round verifies N + 1 tokens; the
verification ms per round as the CLI reports it, and decode tok/s (best of 2 interleaved runs):

| Target | N | verification ms | decode tok/s |
|---|---:|---:|---:|
| Q4_K_M | 1 (2 tokens) | 16 -> **13** | 67.4 -> **90.0** |
| | 3 (4 tokens) | 30 -> **21** | 74.0 -> **106.0** |
| | 7 (8 tokens) | 58 -> **41** | 57.3 -> **79.1** |
| Q8_0 | 1 | 17 -> 16 | 68.4 -> 78.2 |
| | 3 | 21 -> 19 | 99.1 -> 113.6 |
| | 7 | 46 -> 42 | 64.7 -> 72.7 |

A one-token step is 14.1 ms with the CLI on the Q4_K_M file at the time (plain decoding 70.7-71.0
tok/s): a 4-token verification went from 2.1 to 1.5 one-token steps, an 8-token one from 4.1 to
2.9. (The draft's own passes run the same kernels: drafting 0.54 -> 0.39 s for 39 rounds.)

**Speculative decoding** (the CLI, 256 tokens, greedy, `--no-system`, one run each, the builds
interleaved under the bench lock, load 2-4; Inkling's DSpark draft is unsloth's Q8_0 by path,
Qwen3-8B's with `--exact-verify`), tok/s:

| Model | prompt | plain | prompt lookup | DSpark |
|---|---|---:|---:|---:|
| Inkling-2-Mini mlx-community 4bit | code | 111.7 -> 111.9 | 110.2 -> 110.9 | 108.4 -> 107.8 |
| | chat | 111.8 -> 111.5 | 127.1 -> 126.7 | 104.6 -> 103.6 |
| Inkling-2-Mini UD-IQ3_XXS | code | 105.2 -> 106.2 | 106.2 -> 105.8 | 100.0 -> 100.7 |
| | chat | 106.3 -> 105.9 | 105.3 -> 105.5 | 99.1 -> 98.6 |
| Inkling-2-Mini Q8_0 | code | 80.4 -> 79.9 | 78.7 -> 80.0 | 83.5 -> 83.6 |
| | chat | 79.7 -> 79.3 | 76.1 -> 81.4 | 73.5 -> 73.0 |
| Qwen3-8B Q4_K_M | code | 70.7 -> 71.0 | 72.6 -> 76.0 | 73.0 -> 76.4 |
| | chat | 76.4 -> 76.0 | 77.5 -> 78.5 | 74.3 -> 77.4 |

Every speculative output is the same build's plain output, and every output is the previous
build's except on the 4-bit Inkling file's chat prompt: there the prompt's prefill pass runs some
matrices through the multi-token matvecs, which now round as one-token passes do; with the
prefill on the CPU (`OXINFER_INKLING_PREFILL=0`) both builds give the same text. Inkling's
speculative runs move within the runs' noise: its verification passes gained little (above), and
its policies verify rarely on these prompts. Qwen3-8B gains 3-5% with the default cost-aware
DSpark policy, but drafting every round is now much faster than plain decoding on this prompt
(106 tok/s with 3 drafts a round, 71 plain) while the policy still decodes plainly most rounds
(1.16 tokens a forward): its probes and their back-off were tuned when exact verification lost,
and are the next lever for `--exact-verify`.

**Measured and dropped** (`decode_mvk_bench`, 12288 x 4096 and 4096 x 12288 unless noted):

- Two or four rows a threadgroup everywhere (x loaded once for the rows): slower wherever the
  decoded rows' registers grow (Q4_K 12288 x 4096 at 4 tokens: 121 us with one row, 163-216 with
  two, 289 with four); kept only where measured faster (above).
- Accumulators in threadgroup memory, so that the token loop needs no registers per token: no
  change (Q4_K at 8 tokens 304 -> 295 us, at 4 124 -> 125).
- A SIMD-group set per token in a threadgroup (the one-token kernel run for each token, the rows'
  weights read once from memory and then from the cache, as MLX's `qmv` runs a batch): slower than
  the token loop (Q4_K 4 tokens 129 -> 176 us, 8 299 -> 424).
- x chunks of every token held in registers and the rows streamed past them: spilled from 4
  tokens on (4 tokens of 12288 x 4096 and 4096 x 12288: 550-800 us).
- Each chunk's x sums (MLX offsets, Q4_0, K-quant minimums) computed once per threadgroup and
  shared through threadgroup memory by 4 rows: no gain (Inkling-2-Mini's 201024 x 2304 head at 4
  tokens 1277 -> 1296 us); with the sums removed altogether (wrong results) only 14% (1350 ->
  1160), half the products removed 16%: no single part of the loop bounds it.
- Decoding a pair's second matrix into the first's registers after the first's tokens (x loaded
  again): 1.5 times slower in passes, for the other modes too (Inkling-2-Mini Q8_0, 2304 x 3072
  at 4 tokens 26.4 -> 41.9 us a stage; Qwen3-8B Q4_K_M 4-token verification 19 -> 28 ms).
- Accumulators for all 16 tokens of the 16-token class: 1.5-2 times slower than sweeps of 8
  (Q8_0 12288 x 4096 955 -> 646 us).

What is left grows with the tokens while the weights stream once: a lane's work per token is the
one-token kernel's (a multiply-add per weight, the x sums, the chunk's reduction, the x loads), and
none of it dominates alone (above). At 2 tokens the weights' stream hides most of it (Q6_K, Q8_0
and bf16 12288 x 4096 at 1.0 times a one-token pass), at 8 tokens it is 1.4 (bf16) to 4.7 (Q4_K)
times a one-token pass. The fast verification kernels (`metal_fastv.metal`,
the default without `--exact-verify`) use the matrix units and are not bound by it, at the cost of
exactness.

Tools: `cargo test --release --lib decode_mvk_bench -- --ignored --nocapture` (`OXINFER_MVK_FMTS`,
`_SHAPES`, `_T`, `_KS`, `_PAIR=1`, and with `OXINFER_MVK_ALL=1` every variant: `_NR`, `_H`);
`OXINFER_MVK_ROWS` / `OXINFER_MVK_KIND` override the variant; `OXINFER_DECODE_SRC=FILE` takes the
decode kernels from a file (decode plans and Inkling-2's, no rebuild); `OXINFER_MV_DUMP=FILE` in
`decode_mvk_matches_single_token` writes the one-token outputs, to compare builds;
`inkling2_bench --exact N,..`.

#### Speculative decoding policies retuned (November 2026)

With exact verification cheaper (above), the default policies of every drafter were rebuilt on one
cost model (`src/spec_cost.rs`): each round drafts (and verifies) the length with the most
expected tokens per second, from the measured cost of verifying each length and the running
acceptance, 0 (a plain step) included.

**Verification costs.** Each policy measures the passes it runs (a moving average per number of
drafts); a length it has not measured is estimated from the measured ones through a small table
of costs by token count, keyed on where the passes run (`spec_cost::CostPrior`: Metal's exact
multi-token kernels, Metal's fast batched kernels, the CPU's; CUDA has no measurement and borrows
Metal's exact shape). A policy therefore prices every length from its first plain step, and its
own measurements replace the guesses within a round or two of each length. The tables come from
`OXINFER_SPEC_SWEEP=1 OXINFER_DEBUG_DRAFT=1` runs (DSpark rounds verify 0, 1, ... 7 drafts in
turn; Qwen3-8B with its DSpark draft, the code prompt, median of each length; a pass of t tokens
as a multiple of a one-token step, and the step in ms):

| Backend, format | step | 2 | 3 | 4 | 5 | 6 | 7 | 8 tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Metal exact, Q4_K_M | 9.7 | 1.27 | 1.61 | 2.00 | 2.51 | 3.02 | 3.55 | 4.20 |
| Metal exact, Q8_0 | 15.5 | 1.03 | 1.10 | 1.25 | 1.50 | 1.78 | 2.18 | 2.57 |
| Metal fast, Q4_K_M | 9.8 | 1.92 | 1.94 | 1.95 | 1.97 | 1.98 | 2.01 | 2.00 |
| Metal fast, Q8_0 | 15.5 | 1.26 | 1.28 | 1.28 | 1.29 | 1.30 | 1.32 | 1.32 |
| CPU (8 threads), Q4_K_M | 22.8 | 1.07 | 1.49 | 1.78 | 2.27 | 2.58 | 3.12 | 3.27 |
| CPU (8 threads), Q8_0 | 33.5 | 1.04 | 1.21 | 1.28 | 1.50 | 1.54 | 1.71 | 1.87 |

The tables keep the mean of the two formats (beyond 8 tokens, extended at the last growth per
token; fast beyond 8 is a guess): formats differ by up to 1.6 times, which is why the measured
costs, not the table, decide once a length has run. The draft pass of Qwen3-8B's Q4_K_M DSpark
draft costs 5.5 ms for 1 draft to 8.6 for 7 (the Markov head runs once per slot), about half a
target step.

**What changed, by drafter:**

- DSpark (`dspark::Adaptive`): the draft's GPU passes run on the fast batched kernels also with
  `--exact-verify` (`DsparkOptions::fast_draft`, `--exact-draft` / `fast_draft=0` to opt out):
  only the drafts' rounding changes, never the output (the target verifies them), and a block
  pass costs 9.6 -> 6.8 ms. The verified length uses the cost table for lengths not measured
  (before: linear between measured lengths, flat beyond). While draft rounds lose, a probe comes
  as rarely as keeps its expected loss within 2% of the plain steps' time (before: after 6 plain
  rounds, doubling up to 96 after each losing probe, back to 6 after a winning one), but at most
  4 plain rounds per draft round measured, since the first draft rounds (one of which compiles the
  draft's plan) are no reason to stop looking. A probe after a long plain stretch first adds the
  stretch's positions to the draft's context (17 ms after 30 plain rounds of Qwen3-8B Q8_0): the
  policy charges a draft round only its own share of that catch-up, as drafting every round would
  pay it, else the probe looks dear and the stretch grows.
- Prompt lookup (`lookup::Policy`): the cost table replaces "twice a plain step, then +5% per
  draft beyond the longest measured", and probes follow the same 2% budget (before: after 8 idle
  matches, doubling up to 128); until a plain step is measured (Inkling's chained greedy steps
  record theirs only when the chain ends), a probe after 8.
- MTP (`qwen_mtp::DraftCosts`): cost-aware by default (before: only when streaming; otherwise the
  length grew after a fully accepted round and shrank after a fully rejected one), with 0 drafts
  among the choices (probes on the 2% budget), unmeasured lengths priced as their draft steps plus
  the table's verification, and one round in 8 drafting one more than the best length.
  `--no-mtp-cost` / `mtp_cost=0` keeps the old rule.
- Gemma 4 assistant (`spec_cost::ChainPolicy`): the same choice of 0 to `--draft-tokens` drafts
  (before: grow / shrink between 2 and 6, never a plain step), one round in 8 drafting one more;
  `--spec-draft-fixed` drafts `--draft-tokens` every round. Its verification passes now run the
  model's multi-token decode plan (`Model::verify_hidden`, exact, the same plan DSpark's Gemma
  target uses) instead of the prefill plan or the CPU, and its plain rounds the one-token class of
  that plan: on Metal the assistant's greedy output was not the plain greedy output on chat and
  prose (the prefill plan's matrix kernels and the CPU LM head round differently), and its
  verification cost several plain steps.

**Results** (M5 Max, the CLI, 256 tokens, greedy, `--no-system`, the base build `b73c7ec` and
this one interleaved run by run under the bench lock; load from other agents varied between
the rows' sets, so compare within a row; tok/s). Qwen3-8B with its DSpark draft (ankk98's
Q4_K_M), `--no-lookup`, exact verification, and the CLI defaults (DSpark, prompt lookup, fast
verification):

| Target | prompt | plain | DSpark exact before -> after | defaults before -> after |
|---|---|---:|---:|---:|
| Q4_K_M | code | 99.7 | 111.3 -> **125.0** | 156.6 -> 156.6 |
| | chat | 101.6 | 97.2 -> **101.5** | 105.4 -> **116.3** |
| | prose | 99.4 | 94.5 -> 95.0 | 95.7 -> 97.4 |
| Q8_0 | code | 65.6 | 107.8 -> **122.9** | |
| | chat | 65.8 | 82.5 -> **104.4** | |
| | prose | 56.4 | 54.9 -> **77.1** | |

A second set under heavier load (plain Q4_K_M at 62-72 tok/s, the final build): Q4_K_M DSpark
exact code 73.1 -> 77.2, chat 71.3 -> 73.6, prose 67.5 -> 71.0 (plain 71.8), defaults code
120.7 -> 151.7, chat 82.0 -> 96.5, prose 75.3 -> 71.7; Q8_0 DSpark exact code 76.9 -> 90.6, chat
53.3 -> 77.2, prose 50.7 -> 57.3 (plain 51.8), defaults code 127.7 -> 125.7, chat 93.9 -> 89.2,
prose 61.4 -> 61.5. The best fixed lengths (`--spec-draft-fixed --draft-tokens N`, this build,
DSpark exact, plain in brackets): Q4_K_M code N = 3 124.3 (99.2), chat N = 3 89.7 (86.4), prose
plain (N = 2 82.4 against 93.9); Q8_0 code N = 3 126.4 (66.0), chat N = 3 99.7 (65.0), prose N = 2
83.2 (64.3). Under heavy load the policy still decodes plainly more than the best fixed length
on Q4_K_M code (its draft rounds' margin over plain steps is 15-25%, and a rejected block can
tip it); on Q8_0, where verification is nearly flat, it is within 3% of the best fixed length
on code and chat. On prose the DSpark decoder stays 1-4% below plain decoding, as before: its
plain rounds capture the draft's features and are not chained as plain decoding's steps are.

Prompt lookup alone (`--no-draft`, exact) on Qwen3-8B moves within noise (Q4_K_M code 101.6 ->
102.1, chat 101.5 -> 101.4, prose 99.0 -> 99.9; Q8_0 66.0 -> 64.2, 57.9 -> 58.1, 58.1 -> 58.4);
`--lookup-fixed` costs 35-40% there (62.9 on Q4_K_M code).

Gemma 4 E4B (`--quant q8`) with its assistant, `--no-lookup`:

| prompt | plain | before | after | best fixed |
|---|---:|---:|---:|---:|
| code | 78.5 | 75.9 | **174.2** | N = 2 159.9 (plain 85.4) |
| chat | 83.8 | 55.2 (not the plain output) | **122.6** | N = 2 111.1 (77.1) |
| prose | 84.0 | 51.3 (not the plain output) | **110.8** | N = 2 107.0 (79.9) |

Qwen3.5-9B (`--quant q8`) with its MTP layer, `--exact-verify --no-lookup`:

| prompt | plain | before (adaptive) | after (cost-aware) | best fixed |
|---|---:|---:|---:|---:|
| code | 57.0 | 77.5 | **85.2** | N = 1 79.7, N = 3 79.6 (56.9) |
| chat | 57.7 | 68.7 | **75.2** | N = 1 73.0 (57.3) |
| prose | 56.4 | 61.5 | **69.2** | N = 1 64.8 (52.4) |

Inkling-2-Mini (prompt lookup is its default; DSpark with unsloth's Q8_0 draft by path, opt-in):

| Checkpoint | prompt | plain | lookup before -> after | DSpark before -> after |
|---|---|---:|---:|---:|
| mlx-community 4bit | code | 106.0 / 110.5 | 109.1 -> 104.4 | 107.1 -> 107.9 |
| | chat | 110.2 / 110.8 | 116.2 -> **121.3** | 103.8 -> 102.3 |
| | prose | 104.5 / 110.9 | 111.2 -> 106.1 | 106.8 -> 103.5 |
| unsloth UD-IQ3_XXS | code | 105.9 / 106.2 | 106.3 -> 106.5 | 101.8 -> 99.9 |
| | chat | 106.1 / 106.3 | 106.6 -> 106.7 | 99.5 -> 99.2 |
| | prose | 103.8 / 106.3 | 108.0 -> 106.6 | 101.8 -> 101.7 |

(plain of the lookup set / of the DSpark set.) Inkling's policies verify a few drafts per reply
on these prompts either way; the differences are within run-to-run noise (3-5%) except the
4-bit chat prompt's lookup. Its DSpark draft loses to plain decoding with any length (fixed 1
draft: 100.9 and 85.5 on the 4-bit file's code and chat, against 110), so it stays opt-in.

**Correctness.** Every greedy output above is the plain greedy output byte for byte
(`--no-system`), with exact and with fast verification, on every model and prompt, except the
base build's Gemma 4 assistant on chat and prose (fixed above). On the CPU (`--device cpu`,
Qwen3-8B Q4_K_M, 128 tokens) every DSpark and lookup output equals the CPU's plain output too.

**The CPU** (`--device cpu`, Qwen3-8B Q4_K_M with the DSpark draft on the CPU too, 128 tokens,
exact, two interleaved runs, load 3-16), before -> after: DSpark code 60.8 / 54.9 -> 58.3 / 52.2
(plain 48.1 / 50.1), prose 43.4 / 43.0 -> 43.8 / 45.6 (plain 48.5 / 48.4); prompt lookup code
49.7 / 50.8 -> 49.4 / 49.2, prose 48.4 / 47.3 -> 47.9 / 48.6. The CPU table prices its lengths;
the policy is otherwise the same as on Metal. On code it now verifies at most 3 drafts (the
measured cost of 4: 51.8 ms, 2.3 plain steps) where the previous policy, whose unmeasured lengths
cost as much as the longest measured one, also verified 4 to 7, and that came out 4-5% faster in
three sessions of interleaved runs (within these runs' noise each time, but always the same way);
the fixed 3 drafts measured 60.7 against the previous default's 52.4 in one of them. DSpark on
the CPU loses 6-10% to plain decoding on prose, before as after (its plain rounds run the
capturing forward).

**Measured and dropped:**

- Deciding to draft by the better of a short (5 rounds) and a long (20 rounds) average of draft
  rounds' tokens per second, so that one rejected block does not stop a draft that wins on
  average: no faster on Qwen3-8B (Q4_K_M code 124.8 / 115.2 tok/s with one average, 123.5 / 115.1
  with both), and on Inkling-2-Mini's DSpark draft, whose first rounds are lucky, the long average
  kept a losing draft for 20-30 rounds (4-bit code 106.1 -> 92.5, prose 104.2 -> 95.5).

The next levers: the DSpark plain rounds' 1-4% on prose (chaining them, which needs the draft's
features of chained steps), and the Markov head of the GQA draft (one GPU submission and a
152k-row readback per slot, half of a block pass: 3.8 of 7.6 ms on Qwen3-8B).

#### Speculative decoding: the rounds the policies left behind (November 2026)

The levers the round above named, on Metal (M5 Max) and the CPU:

- **The GQA draft's Markov head in one submission** (`Backend::markov_greedy`, `mk_gather` /
  `mk_argmax` in `metal_decode.metal`). The vanilla Markov head adds `markov_w2 * markov_w1[prev]`
  to each slot's logits, `prev` the token drafted before it, so the slots ran one after the other:
  per slot a matvec submission (the 152k x 256 `markov_w2`), its 152k-row readback, the add and a
  scalar softmax on the host, 0.35 + 0.17 ms a slot on Qwen3-8B's draft. With greedy drafts
  (`Sampler::plain_greedy`) and the block on the GPU plans, the whole chain now runs in one
  command buffer after the block pass: per slot the bf16 row of `markov_w1` for the token the
  device chose before it (a 78 MB bf16 copy of the table, made when the draft's plans are built),
  the `w2` matvec adding into the slot's logits, and the argmax; the host gets the biased logits
  and the tokens. Its drafts are the device's argmax ones; a slot where the host's choice differs
  (a tie broken another way) ends the block after it, so a draft is never built on a token the
  host did not choose. Sampled drafts, the rnn head and the code bridge keep the per-slot path.
  `softmax_at` (each draft's probability) runs on eight lanes with `fast_exp` (0.2 -> 0.05 ms
  per slot). A draft pass of Qwen3-8B's draft costs about the same for any length now: 5.8-7.6 ms
  for 1 to 7 drafts (before: 6.3 for 1 draft to 9-10 for 5-6, the Markov head 3.8 ms of a
  7-draft pass). `OXINFER_DSPARK_MARKOV_HOST=1` keeps the per-slot path.
- **The first rounds.** A run's first draft round cost 25-34 ms of drafting and 42-53 ms of
  verification (Qwen3-8B Q4_K_M, 7 drafts verified): the draft's GPU plans' first pass over its
  weights costs about 20 ms more than the next ones (as the target's first decode step does, in
  plain decoding too: 29 ms against 9.6), and with nothing measured yet the round verified the
  whole block. The draft's plans now run once on a throwaway session when they are built (at
  load: `Dspark::warm_gpu`), and the cost-aware policy starts with two plain rounds (which take
  the target's first pass and measure a plain step) before its two measuring draft rounds, whose
  verification lengths the plain step then prices through the prior. The first draft round now
  costs 7.5 + 21 ms (3 drafts). On a 256-token prose reply this was most of what DSpark lost to
  plain decoding (66 of 148 ms).
- **The first draft rounds' average.** Whether to draft compares the recent tokens per second of
  draft rounds with plain steps; the average now weighs the first 4 draft rounds evenly, then
  moves (before: the second round replaced the first). One rejected block among the first two no
  longer decides alone: on the CPU's code prompt a first 7-draft verification (64 ms for 4 tokens)
  put the policy on plain steps for 8 rounds before its next probe.
- **Chained plain rounds** (`DsparkDecoder::step_emit`, `Target::decode_greedy_feats`): where the
  target chains greedy passes on the device (Inkling-2-Mini on Metal; plain decoding chains them,
  the next pass queued while the host reads a token), DSpark's plain rounds now run the same
  chain, each pass also copying the draft's features (the four streams the draft reads) into the
  capture rows of its token slot (two slots: pass k + 1 writes the other while the host reads
  pass k's), until the policy wants a draft round (the pass already queued still runs) or prompt
  lookup has a long match; each token streams as it comes. Inkling's plain rounds cost 9.3-9.4 ms
  before (one-token passes with features, 3% above plain decoding's 9.1), 9.07 chained.
  `OXINFER_DSPARK_CHAIN=0` turns it off. Qwen3's plain decoding does not chain (one submission per
  token, as DSpark's plain rounds: 9.6-9.7 ms both on Qwen3-8B Q4_K_M), so there DSpark's plain
  rounds already cost a plain step; what it lost on prose was the first rounds (above) and probes.

**Results** (M5 Max, the CLI, 256 tokens, greedy, `--no-system`, `d26a8ec` (before) and this
build interleaved run by run under the bench lock; tok/s). Qwen3-8B with its DSpark draft
(ankk98's Q4_K_M), `--no-lookup`, exact verification, and the CLI defaults (DSpark, prompt
lookup, fast verification):

| Target | prompt | plain | DSpark exact before -> after | defaults before -> after |
|---|---|---:|---:|---:|
| Q4_K_M | code | 102.2 | 121.3 -> **127.1** | 153.5 -> **162.1** |
| | chat | 102.2 | 103.5 -> **110.6** | 116.7 -> 112.9 |
| | prose | 101.5 | 96.5 -> **100.1** | 98.5 -> **101.4** |
| Q8_0 | code | 65.8 | 121.1 -> **127.5** | 141.9 -> **149.6** |
| | chat | 65.9 | 104.4 -> **110.7** | 115.3 -> **121.9** |
| | prose | 65.7 | 78.4 -> **94.2** | 79.9 -> **98.8** |

The defaults on the Q4_K_M chat prompt move with the policy's path through the reply: two more
interleaved pairs gave 90.5 -> 103.4 and 96.8 -> 108.9 (under load). An earlier set (plain
101.5-101.7): Q4_K_M exact code 120.4 -> 127.7, prose 97.0 -> 99.1; Q8_0 exact code 119.8 ->
124.3, prose 78.3 -> 91.4. On Q4_K_M prose DSpark is now within 1.5% of plain decoding (before:
5%): its remaining loss is the probes (2% budget) and the rounds whose drafts are rejected.

Inkling-2-Mini with its DSpark draft (unsloth's Q8_0 by path, opt-in; DSpark `--no-lookup`) and
prompt lookup (its default, `--no-draft`):

| Checkpoint | prompt | plain | DSpark before -> after | lookup before -> after |
|---|---|---:|---:|---:|
| mlx-community 4bit | code | 110.2 | 107.3 -> 108.5 | 110.9 -> 111.1 |
| | chat | 111.6 | 102.6 -> **105.8** | 122.0 -> 121.9 |
| | prose | 111.3 | 104.4 -> **108.5** | 111.5 -> 111.0 |
| unsloth UD-IQ3_XXS | code | 104.9 | 99.0 -> 99.8 | 105.7 -> 106.1 |
| | chat | 105.3 | 98.9 -> 98.9 | 105.2 -> 104.9 |
| | prose | 105.4 | 99.9 -> 99.6 | 105.7 -> 105.7 |

(A second set on the 4-bit file: DSpark code 107.0 against plain 106.5.) The chained plain rounds
bring the opt-in DSpark draft to 1-3% of plain decoding on the 4-bit file (before 3-8%), but no
nearer: a verification of 2 to 8 tokens costs 33-34 ms, 3.6 plain steps (each token routes to its
own experts), so a draft round pays only when about 3 of its drafts are accepted, and this draft's
blocks are mostly rejected early (32-52% of the verified drafts accepted on these prompts). It
stays opt-in. The IQ3_XXS rows move within noise (its plain rounds
chain too; its drafts are accepted less).

Gemma 4 E4B (`--quant q8`) with its assistant and Qwen3.5-9B (`--quant q8`, `--exact-verify`)
with MTP, `--no-lookup`, are untouched by this round and measure the same (plain / before /
after): Gemma code 87.1 / 186.4 / 186.9, chat 87.5 / 128.6 / 129.4, prose 87.3 / 116.7 / 116.8;
Qwen3.5 code 59.9 / 93.2 / 91.9, chat 60.4 / 80.0 / 78.5, prose 60.2 / 74.4 / 74.7.

**The CPU** (`--device cpu`, Qwen3-8B Q4_K_M with the DSpark draft on the CPU too, 128 tokens,
exact, two interleaved sets, before -> after, plain in brackets): DSpark code 68.6 / 57.7 ->
66.5 / 65.6 (54.2 / 51.5), chat 58.6 / 53.4 -> 55.0 / 54.2 (54.1 / 52.4), prose 50.1 / 44.7 ->
51.7 / 51.6 (52.4 / 52.5); prompt lookup within noise (code 54.0 / 51.5 -> 53.3 / 50.4, prose
52.1 / 51.7 -> 51.8 / 49.8). Prose loses 1-2% instead of 5-15% (before, rejected first blocks put
the policy on plain steps and rare probes; now it drafts in about a quarter of the rounds, 61-63%
of the drafts accepted), and code no longer drops when the first rounds are unlucky (57.7 above).

The longer drafts the round above reported paying on the CPU code prompt do not today: fixed
lengths (`--spec-draft-fixed --draft-tokens N`, two interleaved runs each) give N = 3 76.0 / 71.0,
N = 4 67.3 / 62.8, N = 7 57.2 / 52.7 tok/s, the policy 69.7 / 65.3 and the previous one 67.5 /
66.6 (both verifying at most 3 drafts in most rounds). Verifying 4 drafts (5 tokens) costs 41-44
ms against 32-34 for 3 (the CPU's batch-invariant kernels take tokens in groups of 4), 8 tokens
58-66 ms (2.8-3.1 plain steps, the prior says 2.57): with this draft's 75-80% acceptance the
fourth draft does not pay for its row. The cost table is left as it is (it is the mean of Q4_K_M
and Q8_0, whose 8-token passes cost 1.87 plain steps; the measured costs replace it after one
round of each length). The policy's remaining gap to the fixed 3 drafts is its probing of longer
lengths (one round in 8) and its plain rounds when a few blocks in a row are rejected.

**Correctness.** Every greedy output above is the plain greedy output byte for byte
(`--no-system`), with exact verification and with the defaults' fast verification, on every model
and prompt, on Metal and on the CPU (the CPU's against the CPU's plain output).
`decode_mvk_matches_single_token` passes; `markov_greedy_matches_host_chain` checks the device
chain's biased logits against an f64 product and its tokens against the host's argmax of them.

**Measured and dropped:**

- Warming the target's verification plans while the prompt is prefilled: building a multi-token
  plan takes 0.4-0.9 ms; the first pass's extra 20 ms is the GPU's, which plain decoding pays as
  well on its first step, so there is nothing DSpark-specific to hide there.

The next lever on Qwen3-8B: the draft's block pass itself (4 ms of GPU time for about 1 GB of
weights, 250 GB/s, half of it the 152k x 4096 Q6_K LM head over 8 rows on the fast batched
kernels; the target's one-token step reads 4.7 GB at 490 GB/s).

#### Greedy decoding chained on the device (November 2026)

Until now only Inkling-2 (its own engine) chained greedy passes on the GPU; every model on the
general decode plan (Llama, Qwen3, Qwen3.5 / 3.8, Qwen MoE, Gemma 3, Gemma 4 dense and MoE)
went back to the host after each token: wait for the command buffers, copy the logits out, take
the argmax, look up the next token's embedding row (and Gemma's per-layer row), encode and commit
the next pass. The GPU sat idle for that round trip (~0.2 ms with the host's wake-up and the
GPU's restart), and an idle GPU starts the next burst slower.

**What runs now** (`DecodePlan::greedy`, `MetalPlan::greedy_impl`; `TextLm::decode_greedy` for
`QwenModel` and `Model`). A one-token plan whose graph names its token table (`Graph::embed`,
and `Graph::embed2` for Gemma's per-layer embeddings) can run a chain of passes: pass k starts
with `dec_embed`, which reads the token in slot (k + 1) % 2 of the arena and writes its
dequantized row (times Gemma's `sqrt(hidden)`) into the input, and ends with `dec_amax_part` /
`dec_amax_fin`, the argmax of the pass's logits into slot k % 2. Pass k + 1 is encoded and
committed while pass k runs, so the GPU always has the next pass queued; the host waits for pass
k, appends its keys and values to the host caches (the device copies have them already) and hands
the token to the caller (`generate::Chain`: go on, stop, or queue nothing more). A pass queued
past a stop is undone: its keys and values are never appended, and the recurrent states (Gated
DeltaNet's conv and delta-rule states) alternate between the host's copy and a second device
copy (even passes read the host's, odd passes the other; `dec_gdn_conv` / `dec_gdn_rule` read
`si` and write `st`, the same buffer outside chains), so the kept passes' states are intact; an
odd number of kept passes ends with one copy back to the host's buffer. The device KV copies
grow as in a step (the passes in flight finish first, and the copy keeps the rows they wrote).

- `dec_embed` dequantizes as the host's `Table::row` does, operation for operation without
  contraction: GGUF F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q4_K, Q5_K, Q6_K, bf16
  tables, oxinfer's int8 and Q4 tables (affine offsets included) and MLX affine tables. Other
  tables (Q3_K, i-quants, repacked rows, tables with LoRA row updates or Hadamard folds) keep the
  host loop.
- The argmax is the host's rule (`sampler::argmax`): the first index of the largest value above
  -inf, NaNs never win, 0 when nothing does.
- Where it runs: plain greedy replies (`generate::decode`) and the rounds of prompt lookup without
  a draft worth verifying (`lookup.rs` already took `decode_greedy`: when a draft appears, the
  queued pass still runs and its token starts the verification round). Not with sampling, a
  repetition penalty, a grammar or log probabilities (the sampler is not `plain_greedy`), with
  interventions, captures, explicit M-RoPE positions or deepstack inputs, streamed weights,
  Qwen4-Exp or `OXINFER_GPU_DECODE_CHECK` (CUDA plans chain too since December 21:
  [RTX 5080, CUDA: greedy chains](#rtx-5080-cuda-greedy-chains-december-21)).
- Off switch: `--gpu-chain off`, engine / server / C API key `gpu_chain=0`,
  `oxinfer::gpu::set_decode_chain(Some(false))`, or `OXINFER_GPU_CHAIN=0` (it turns off
  Inkling-2's and DeepSeek V4.1's chains as well). `parity_bench ... chain_ab=1` alternates the
  two run by run.

**Results** (M5 Max, `parity_bench MODEL pp= tg=128 reps=3 lookup=0 draft=none mtp=0`, best of
3; master `f588d9f` ("before"), this build with the chain off and on alternated run by run
(`chain_ab=1`), two sets each under the bench lock; llama.cpp `llama-bench -n 128 -p 0 -r 3` on
Metal, the build of the prefill rounds. Another session's GPU jobs ran now and then: the
26B-A4B, E4B and Qwen3-8B Q8_0 sets had disturbed runs, the clean ones are quoted). tok/s:

| model | llama.cpp | before | chain off | chain on | on / before | on / llama.cpp |
|---|---:|---:|---:|---:|---:|---:|
| Llama-3.2-1B Q4_K_M | 440 | 472-474 | 474-475 | **522-523** | 1.10 | 1.19 |
| Llama-3.2-1B Q8_0 | 317 | 344-346 | 335-339 | **363-366** | 1.06 | 1.15 |
| Gemma 4 E2B Q8_0 | 139 | 164.7-164.8 | 164.9-165.0 | **172.6-172.7** | 1.05 | 1.24 |
| Gemma 4 E4B Q8_0 | 81 | 92.7 | 93.2 | **95.8** | 1.03 | 1.18 |
| Gemma 4 26B-A4B Q4_0 | 121-126 | 148.3 | 147-148 | **154.5-154.9** | 1.04 | 1.23 |
| Qwen3-8B Q4_K_M | 98.8 | 103.8-104.3 | 104.0 | **107.3-107.4** | 1.03 | 1.09 |
| Qwen3-8B Q8_0 | 61.2 | 66.5-66.6 | 66.6 | **67.9** | 1.02 | 1.11 |

The CLI (200 greedy tokens, `--no-system`, two prompts, chain off -> on): Llama 1B Q4_K_M
466 -> 519 tok/s (`--no-lookup`), Q8_0 339-350 -> 367-371 (prompt lookup on: its plain rounds
chain), Gemma 4 E2B 162 -> 170, E4B 92-95 -> 95-96, 26B-A4B 141-143 -> 151-152, Qwen3-8B Q4_K_M
102 -> 105-106, Qwen3.5-0.8B (bf16, Gated DeltaNet) 274-276 -> 292-293 (`--no-lookup`) and
253-274 -> 291-292 (prompt lookup on).

The gain is the round trip per token, so it is largest where a pass is shortest: 0.20 ms of a
2.1 ms pass on Llama 1B Q4_K_M (+10%), 0.3 ms of 9.6 ms on Qwen3-8B Q4_K_M (+3%). The "chain
off" column is the step path of this build (the single-token op encoding moved into
`MetalPlan::encode_one`, shared by steps and chains); it measures as master within noise (the
Llama Q8_0 sets 1-3% below master moved by run).

**Correctness.** Each chained pass runs the same kernels on the same inputs as a step: the
input rows are bit for bit the host's (`chain_embed_and_argmax_match_host` checks every table
kind against `Table::row`, and the argmax against `sampler::argmax` with ties, NaNs, infinities
and partial blocks), so the logits are unchanged. `tests/gpu_chain.rs` runs tiny Llama (bf16,
int8, Q4 tables), Gemma 4 (per-layer embeddings) and Qwen3.5 (Gated DeltaNet) checkpoints and
checks the chain's tokens against host steps and the next host step's logits bit for bit after a
whole chain (300 passes, past the device KV copies' growth), stops at the 1st, 7th and 8th token
(odd and even kept passes), `Chain::Last`, and limited passes. With `--no-system`, 200 greedy
tokens on two prompts were byte for byte the unchained output on Llama 1B Q4_K_M and Q8_0, Gemma
4 E2B, E4B and 26B-A4B, Qwen3-8B Q4_K_M, Qwen3-8B Q8_0 with its defaults (DSpark, prompt lookup)
and Qwen3.5-0.8B (with and without prompt lookup).

**Kept as it was / not done:**

- **Sampling stays on the host.** The host's sampler sorts the top-k candidates with an unstable
  sort (the order of equal logits is the sort's), takes `exp` from the platform's libm and sums
  in its own order; a GPU sampler drawing from the same xorshift stream would part from it on
  ties and in the last bits of the probabilities, so a sampled reply would differ from the
  host's. Only greedy decoding chains.
- **DSpark's plain rounds** on Qwen3 / Gemma do not chain: they need the draft's features of
  every pass, which the one-token plan does not capture (Inkling's passes copy them into the
  token slot's capture rows). They cost a plain step as before.
- **CUDA** plans had no chain (`DecodePlan::greedy` returned None there) until December 21:
  [RTX 5080, CUDA: greedy chains](#rtx-5080-cuda-greedy-chains-december-21).
- Three passes in flight: not tried; with one pass queued the GPU never waits on the host (the
  host's work per token, the KV rows and the callback, is far below a pass).

#### Long contexts (November 2026)

The device's copies of the attention caches (the decode, verification and prefill plans on Metal
with matrix units) now hold half-precision rows by default (`gpu_kv=f16`; `gpu_kv=f32`,
`--gpu-kv f32` or `OXINFER_GPU_KV=f32` for the f32 rows of before), as llama.cpp's default f16
cache: decode attention reads half the bytes, and the prefill's SIMD-group-matrix attention reads
the cache directly at any length (it fell back to the f32 kernel past 6144 + chunk positions and
converted every earlier row to half on each chunk). The host's caches stay f32, filled from the
device's rows. QSA caches (Qwen3.8-Flash-Next past 2051 positions) stay f32; DeepSeek V4.1's and
Inkling-2's own Metal engines keep their own caches, unchanged. Also: the KV copies sit in the
queue's residency set (bound per command buffer, they were made resident again on every pass, at
a cost growing with their size: Qwen3-8B 32k steps without attention 59.9 -> 89.8 tok/s), they
grow to need + 1/8 rather than the next power of two, and Gemma 4 E2B / E4B prompts run the
KV-sharing layers on each chunk's last token only (llama.cpp's pruning; `OXINFER_PF_PRUNE=0`).

Greedy output on short prompts: Qwen3-8B Q8_0 and Gemma 4 E4B Q8_0, 200 tokens of a 30-token chat
prompt, identical with f16 and f32 caches, with the device chain on and off.

`llama-bench` (llama.cpp master `253671d`, Metal, `-fa 1 -r 2`: `-p 8192,32768 -n 0` and
`-p 0 -n 64 -d 8192,32768`) against `examples/parity_bench.rs` (`pp=8192,32768` and
`depth=8192,32768 tg=64`, `reps=2 lookup=0 draft=none mtp=0`), interleaved model by model, M5 Max
at load averages 2.5-7. tok/s, llama.cpp / oxinfer (best of 2; oxinfer f32 caches in brackets):

| model | pp8192 | pp32768 | tg64 @ 8192 | tg64 @ 32768 |
|---|---|---|---|---|
| Qwen3-8B Q8_0 | 2121 / 2053 | 1066 / 1215 | 53.4 / 54.2 | 36.4 / 37.1 (f32 28.0) |
| Gemma 4 E4B Q8_0 | 6300 / 5969 | 4429 / 4845 | 75.4 / 83.0 | 66.9 / 71.0 (f32 49.5) |
| Gemma 4 12B Q8_0 | 1194 / 1269 | 1050 / 1008 | 34.6 / 39.1 | 31.0 / 33.7 (f32 20.2) |

Decoding at 32k positions is 1.3-1.7x the f32 caches' and level with or ahead of llama.cpp;
prefill is within 0.95-1.14x of it at 8k and 32k.

#### Metal decode round 2 (November 2026)

Plain greedy decoding (tg128, the device chain on) re-measured against llama.cpp master `de30697`
(2026-11-25, Metal, `llama-bench -n 128 -p 0 -r 3`) and `parity_bench MODEL pp= tg=128 reps=3
lookup=0 draft=none mtp=0` (best of 3), the three run back to back twice per model under the bench
lock ("before" is master `e9de36f`, with the device chain). M5 Max at load averages 1.4-22 from
other sessions' CPU jobs. tok/s, both rounds:

| model | llama.cpp | before | after | after / llama.cpp |
|---|---:|---:|---:|---:|
| Llama-3.2-1B Q4_K_M | 441 / 419 | 525.6 / 526.4 | 529.6 / 529.3 | 1.20-1.26 |
| Llama-3.2-1B Q8_0 | 319 / 319 | 373.6 / 373.4 | 374.8 / 374.8 | 1.17 |
| Orpheus 3B Q4_K_M (22 tokens) | 198.6 / 198.5 | 211.1 / 210.0 | 210.0 / 209.5 | 1.06 |
| Qwen3-8B Q8_0 | 64.2 / 64.2 | 68.4 / 68.6 | 68.6 / 68.6 | 1.07 |
| Qwen3-8B Q4_K_M | 99.8 / 99.3 | 108.2 / 108.2 | 108.1 / 108.2 | 1.08-1.09 |
| Gemma 4 12B Q8_0 | 40.2 / 35.2 | 39.5 / 42.8 | 43.4 / 38.5 | 1.08-1.09 |
| Qwen3.8-27B Q4_K_P (HauhauCS) | 23.2 / 23.5 | 23.1 / 24.0 | 24.1 / 24.5 | 1.04 |

(Gemma 4 12B's runs moved by 10-20% within a round, other jobs holding the page cache; the 27B in
a quieter window earlier: llama.cpp 26.7, before 30.3.) The 0.92-0.98x rows of the
[llama-bench matrix](#llama-bench-matrix-november-2026) were from before the
[Metal decode round](#metal-decode-round-november-2026) and the
[device chain](#greedy-decoding-chained-on-the-device-november-2026): every row is now ahead.

Where a chained pass's GPU time goes (`OXINFER_METAL_TRACE=1` now prints each chain's per-pass
GPU time, and `OXINFER_DEC_ONLY` applies to chains; Llama-3.2-1B Q4_K_M, median us per pass of
three 128-token runs, two sets): matvecs alone 1466-1509, + their barriers 1657-1661, + norms
1779-1787, + attention 1902-1906, whole pass 1897-1913. The streaming bound of its weights is
~1360.

What changed:

- **RoPE folded into the attention** (`dec_attnr_*`): one-token plans fuse a `QkRope` alone in
  its stage into the `Attn` reading its queries. Each attention threadgroup ropes (and RMS-norms)
  its query heads and its key head's new key and value with `qk_rope_body`'s arithmetic (the
  norms' SIMD-group sums over the same 32 dimensions, added in the same order), keeps the new
  rows as the cache holds them (half rows clamped) in threadgroup memory and reads them there for
  the token's own position; one threadgroup per key head stores them in the device caches, split
  0 stores the roped queries. A dispatch and a barrier fewer per layer. `pf_check` (64 greedy
  tokens and every step's top-20 log-probabilities after 200 prompt tokens) gives byte-identical
  files with and without it on Llama-3.2-1B, Qwen3-8B (q / k norms), Orpheus, Gemma 4 12B and
  26B-A4B (value norms, shared KV layers, sliding windows) and Qwen3.8-27B (gated attention).
  `dec_ab`, 60 alternated 24-token runs on Llama-3.2-1B: per-pass medians 1928 -> 1917 us (0.6%).
  `OXINFER_DEC_ATTN_ROPE=0` keeps the separate op.
- **IQ4_XS matvecs of their own** (`MV_IQ4` / `MVK_IQ4`): the non-linear values are looked up in a
  threadgroup copy (lanes reading distinct entries of the constant table serialized), the
  sub-block scale applied once to the dot. It had gone through the GEMM dequantizer at two rows
  and 4 SIMD-groups; it now takes the K-quants' splits. Alone with a barrier after each, 17408 x
  5120 471 -> 560 GB/s, 10240 x 5120 299 -> 550. HauhauCS's Q4_K_P has its FFN gates in IQ4_XS:
  Qwen3.8-27B passes 33.8 -> 32.6 ms (min) and -1.2 ms paired median over 20 alternated runs.
  The multi-token kernels use the same dot, so verification stays exact
  (`decode_mvk_matches_single_token`).
- `examples/dec_ab`: one engine per configuration (environment variables read as its plans are
  built), their decode runs alternated in one process.

Measured and dropped:

- **Matvec splits by shape.** `decode_mv_bench` with a barrier after each matvec puts the 4- to
  6-bit formats well ahead on fewer SIMD-groups a row for LM heads (Q6_K 128256 x 2048 461 -> 380
  us on one SIMD-group, Q4_K 151936 x 4096 749 -> 640, Q4_0 262144 x 2816 971 -> 719), for Q4_K /
  Q5_K SiLU pairs (12288 x 4096 131.5 -> 115.1 us, 17408 x 5120 250 -> 220) and for rows of 5120
  (Q5_K 17408 x 5120 157 -> 116 us). None of it showed in passes: the Llama-3.2-1B head on one
  SIMD-group, 40 alternated runs, 2019 against 2017 us per pass (matvecs alone 1527 / 1528); every
  rule at once on Qwen3.8-27B, 20 alternated runs, 32.95 -> 33.15 ms. The isolated timings do not
  predict a pass; `dec_ab` does.
- A serial (not concurrent) compute encoder without barriers for the chain: no faster.

#### Metal decode round 3 (November 2026)

Plain greedy decoding (tg128, the device chain on) against llama.cpp master `de30697` (Metal,
`llama-bench -n 128 -p 0 -r 3`) and `parity_bench MODEL pp= tg=128 reps=3 lookup=0 draft=none
mtp=0` (best of 3), the three run back to back twice per model under the bench lock ("before" is
master `1a30a4e`; "after" this round on master `05a89fe`). M5 Max shared with other sessions' builds and benchmarks (load averages 3-12).
tok/s, both rounds:

| model | llama.cpp | before | after | after / llama.cpp |
|---|---:|---:|---:|---:|
| Llama-3.2-1B Q4_K_M | 413 / 425 | 518.3 / 518.5 | 517.2 / 519.5 | 1.22-1.26 |
| Llama-3.2-1B Q8_0 | 309 / 302 | 361.9 / 359.2 | 358.3 / 363.8 | 1.16-1.21 |
| Qwen3-8B Q4_K_M | 77.0 / 80.4 | 105.0 / 105.5 | 105.3 / 103.2 | 1.28-1.37 |
| Qwen3-8B Q8_0 | 58.7 / 59.0 | 66.8 / 67.4 | 67.0 / 66.5 | 1.13-1.14 |
| Gemma 4 E4B Q8_0 | 76.0 / 75.1 | 93.4 / 93.4 | 92.7 / 93.5 | 1.22-1.24 |
| Gemma 4 26B-A4B Q4_0 | 126.8 / 121.0 | 147.3 / 147.6 | **154.7 / 155.4** | 1.22-1.28 |
| Gemma 4 26B-A4B Q8_0 | 82.3 / 81.6 | 108.1 / 106.6 | **112.4 / 110.3** | 1.35-1.37 |
| Qwen3.5-35B-A3B Q4_K_M | 89.9 / 91.2 | 138.4 / 140.8 | **141.5 / 142.2** | 1.56-1.57 |
| Qwen3.8-27B Q4_K_P (HauhauCS) | 19.3 / 22.8 | 27.4 / 29.3 | 28.8 / 29.4 | 1.29-1.49 |

(llama.cpp's numbers moved by up to 15% between rounds with the machine's load, ours less: the
ratios are each round's own. The dense rows are level with before: nothing changed for them but
the E4B's GLU, within the noise across processes (+1.5% alternated in one process, below). A
first 26B-A4B Q4_0 set at load average 9-12 had 152.8 / 149.0 before and 145.3 / 144.1 after;
three alternated runs of the builds before and after the rebase on master `05a89fe` then gave
152.2 / 149.4 / 151.4 against 156.8 / 158.2 / 160.3, and the per-pass GPU times traced the same
6.21-6.24 ms minimum on both, so that set was the machine's.)

Where the passes' GPU time goes (`OXINFER_METAL_TRACE=1`, median us per chained pass of two
128-token runs, kinds of ops left out with `OXINFER_DEC_ONLY`; `gdnc` / `gdnr` now name the
Gated DeltaNet conv / rule apart, `gdn` both):

| | Llama-3.2-1B Q4_K_M | Qwen3-8B Q4_K_M | Gemma 4 26B-A4B Q4_0 | Qwen3.5-35B-A3B Q4_K_M | Gemma 4 E4B Q8_0 |
|---|---|---|---|---|---|
| matvecs alone | 1472 | 9116 | 3102 | 3602 | 8450 |
| + barriers | 1842 | 9712 | 3515 | 3997 | 9084 |
| + norms | 2045 | 10072 | 3981 | 4311 | 9516 |
| whole pass, before | 1887 | 10334 | 6434 | 6953 | 10381 |

(Other jobs ran on the GPU during the Qwen3-8B set.) The mixtures of experts are furthest from
their weights' streaming time: on the 26B-A4B the routed experts (router, top-k, pairs, sums) took
1.9 ms of the 6.4 and the attention 0.55 ms (30 layers at ~150 keys, heads of 256 / 512 on few
threadgroups); on Qwen3.5-35B-A3B the experts 1.9-2.1 ms and the Gated DeltaNet rule 0.46 ms
(15 us a layer for 32 heads), the conv 0.1 ms.

What changed (every change gives the logits of before bit for bit: `pf_check` files of 64 greedy
steps with their top-20 log-probabilities after a 200-token prompt, `lookup=0`, identical with
and without the MoE order and the top-k on Gemma 4 26B-A4B Q4_0, the top-k on Qwen3.5-35B-A3B,
the GLU on E4B Q8_0, the Gated DeltaNet loads on Qwen3.5-35B-A3B and Qwen3.8-27B; the 26B-A4B's
chained passes give the tokens of its one-token steps, below):

- **Gemma 4 MoE layers: the routing beside the dense MLP.** The decode graph had the routed
  experts' ops after the dense MLP's (post norm, the router's and the experts' input norms, the
  router, the top-k), each in a stage of its own. Decode plans now emit the input norms and the
  router right after the dense gate / up pair (which reads another norm of the same residual),
  then its down projection, then its post norm: the norms run in the pair's stage, the top-k in
  the down projection's and the experts' gate / up pairs in the post norm's, two stages fewer per
  layer, the same ops on the same inputs (prefill graphs keep their order, which their fused
  tails expect; `OXINFER_DEC_MOE_ORDER=0` the order of before).
- **Top-k of the router in one barrier** (`dec_topk`): k rounds of the whole threadgroup's
  maximum (two threadgroup barriers each, 16 for a top 8) became each SIMD-group's own top k
  (SIMD reductions only), then SIMD-group 0 picking the k best of those candidates: the same
  experts in the same order (the global top k are among their SIMD-groups' top k; ties to the
  lower index), the same softmax code, for k <= 32 and up to 64 candidates (Gemma's 128 experts,
  Qwen's 256 at k = 8); `dec_topk_paths_agree` checks both paths against the host.
  `OXINFER_DEC_TOPK=0` keeps the rounds.
- **The GLU after a lone matvec in its stores** (`MvMode::GeluMul` / `SiluMul`): Gemma 4 E2B /
  E4B's per-layer embedding gate (a matvec, then `gelu(g) * u` in place) is one dispatch,
  `dec_glu`'s arithmetic on the matvec's row value; one-token and exact multi-token plans (not
  fast verification). `OXINFER_DEC_GLU_MV=0` keeps the GLU.
- Gated DeltaNet rule: the state, value and gate loaded before the q / k norms' barriers (the
  same products): Qwen3.5-35B-A3B 147.0 -> 147.8 tok/s (three alternated runs each), Qwen3.8-27B
  level.
- `examples/dec_ab` prints a hash of each configuration's tokens, takes per-configuration engine
  options (`opt.KEY=VALUE`), `chain=0|1` (the device chain, set before each of its runs) and
  `OXINFER_AB_PROMPT=FILE`.

`dec_ab` (128 tokens, alternated in one process): Gemma 4 26B-A4B Q4_0 155.6 (median 155.1) ->
164.0 (163.3) tok/s with all of it, 157.2 (156.6) with the top-k alone; Gemma 4 E4B Q8_0 96.0
(94.3) -> 97.5 (95.5) with the GLU; Qwen3.5-35B-A3B 144.6 (143.8) -> 147.8 (147.3) with the top-k.
GPU time per 26B-A4B pass 6434 -> 6154 us.

Measured and dropped:

- **The router's and experts' input norms in the attention's AddNorm** (one kernel making the
  residual, its next norm and two more norms of it): no faster once the norms share the dense
  pair's stage (162.7 against 162.5 tok/s), and not bit-identical: the Metal compiler (fast math
  on) compiled the same norm code to other bits in the new kernel at some sizes (n = 4096 in a
  unit test), and the 26B-A4B's greedy text moved after 58 of 64 tokens.
- A stage after an op with a barrier of its own (routing, routed experts) holding only what its
  last kernels touch: no faster (144.7 / 144.8 tok/s), the stages it would merge already did.
- The chain's command buffers cut at the head, at the head and 1/16 of the pass, or one command
  buffer a pass (the lever measured at ~0.8% on Llama-3.2-1B before): 517.0 / 518.6 / 519.6 /
  519.0 tok/s, within noise.
- Expert kernel geometries on the tiled copies for Q8_0 and Q4_K_M (pairs 8 x 8 and 32 x 4,
  sums 16 x 8 and 8 x 8): within 1% either way on Qwen3.5-35B-A3B, 32 x 4 pairs -3% on 26B-A4B
  Q8_0. Tiled against the checkpoint's layout now: Qwen3.5-35B-A3B tiled +1.8% (133.1 / 130.7),
  26B-A4B Q8_0 tiled -1.2% (115.9 / 117.3), the 1% of round 10 not recovered.
- Fusing the Gated DeltaNet conv into the rule: the conv's state of the query / key channels is
  shared by the value heads' threadgroups, which would read it while the first one shifts it
  (one threadgroup per key head would halve the rule's threadgroups); not done for 0.1 ms.

Gemma 4 26B-A4B Q4_0's chain against its one-token steps (the server's concurrent requests, see
[server.md](server.md#concurrent-requests)): the four prompts of `concurrent_chats_match_alone`,
48 tokens, `dec_ab ... chain steps:chain=0`, with and without prompt lookup: the same tokens;
the test itself passed 5 of 5 times with `OXINFER_E2E_CHAT` on the GGUF, also with
`OXINFER_DEC_MOE_ORDER=0 OXINFER_DEC_TOPK=0`.

#### Metal decode round 4 (November 2026)

The two levers round 3 left, which change sums' order: the attention of heads of 256 / 512 on few
threadgroups (Gemma 4), and the Gated DeltaNet rule (Qwen3.5 / 3.6 / 3.8). Plain greedy decoding
(tg128, the device chain on) against llama.cpp master `de30697` (Metal, `llama-bench -n 128 -p 0
-r 3`, `-d 8192 -r 2` for the depth rows) and `parity_bench MODEL pp= tg=128 reps=3 lookup=0
draft=none mtp=0` (`depth=8192 reps=2`), best of the runs, run back to back twice per model under
the bench lock ("before" is master `205fc58`). M5 Max shared with other sessions' builds and
benchmarks. tok/s:

| model | llama.cpp | before | after | after / llama.cpp |
|---|---:|---:|---:|---:|
| Gemma 4 26B-A4B Q4_0 | 130.4 / 112.0 | 162.6 / 160.4 | **164.1 / 167.1** | 1.26-1.49 |
| Gemma 4 E4B Q8_0 | 84.1 / 84.2 | 96.7 / 97.7 | **99.8 / 100.1** | 1.19 |
| Qwen3.5-35B-A3B Q4_K_M | 112.2 / 100.4 | 139.8 / 143.2 | 141.8 / 145.7 | 1.26-1.45 |
| Qwen3.8-27B Q4_K_P (HauhauCS) | 22.3 / 21.0 | 21.5 / 23.9 | 21.6 / 28.1 | 0.97-1.34 |
| Gemma 4 26B-A4B Q4_0, depth 8192 | 107.8 / 109.6 | 133.3 / 117.1 | 114.5 / 118.9 | 1.06-1.08 |
| Gemma 4 E4B Q8_0, depth 8192 | 76.9 / 77.5 | 84.2 / 85.5 | 85.2 / 86.9 | 1.11-1.12 |
| Qwen3.5-35B-A3B Q4_K_M, depth 8192 | 103.9 / 105.0 | 129.9 / 131.1 | 131.1 / 132.0 | 1.26 |

(The machine's load moved single runs by up to 20%: the 27B's rounds and the 26B-A4B's first
round at depth 8192 are noise either way; the alternated `dec_ab` runs below are the
comparison. At depth 8192 the 26B-A4B's and E4B's global layers keep `dec_attn_*`, their
sliding layers, 1024 / 512 keys, take the new kernel.)

What changed:

- **One-token attention split finely over the keys** (`dec_attv_*`, `dec_attvr_*` with the
  token's RoPE fused as `dec_attnr_*`): a threadgroup per (query heads, chunk of keys) as before,
  but the lanes of a SIMD-group across a head's dimensions and the SIMD-groups across the keys
  (each key one coalesced row load and a SIMD-group sum, two keys' rows loaded together for heads
  of 256, the first ones before the queries are made so that their latency passes during the
  RoPE's barriers), chunks of 32 keys and more for about 64 threadgroups a layer (Gemma 4
  26B-A4B's 16 heads at 150 keys: 4-5 chunks a head where `dec_attn_*` had one threadgroup), and
  the last of a head's threadgroups to finish merges the chunks in their order (fences around a
  counter at the end of the split-attention region, reset by the merger), no combine stage. Up to
  4096 keys (`OXINFER_DEC_ATTV_MAX`) and query heads per threadgroup x head size / 32 up to 32
  (heads of 512 four at a time spilled: 2-4x slower than `dec_attn_*` at 2-4k keys), `dec_attn_*`
  past that. Multi-token plans' tokens (step rows, exact verification) take the same
  kernel at the same chunking as a one-token step at their position, so batched rows keep their
  one-token bits (`gpu_chain`, `server` tests). `OXINFER_DEC_ATTV=0` gives the logits of before
  bit for bit; `OXINFER_DEC_ATTV_TGS` / `OXINFER_DEC_ATTV_CMIN` the policy;
  `dec_attv_matches_attn` checks it against `dec_attn_*` (`OXINFER_AB_ATTV=1` times both).
  The chunks' partials are `coherent(device)` (Metal 3.2) since December 2026: on an M3 Ultra
  under macOS 27.2.1 the merger read stale ones as soon as a head's keys were split (that test
  failed, outputs 0.09-0.26 off a CPU reference at 600-3000 keys, and Qwen3-8B's greedy tokens
  after a 1797-token prompt left the CPU's at the third step); Inkling-2's `ink_attv` merge
  likewise (`tests/metal_split_attention.rs`).
  Keys past a chunk's end are loaded as its last one, their scores masked. With the RoPE fused
  (`dec_attvr_*`) the last key at the end of the keys is the token's own, taken from
  threadgroup memory, but until December 22 2026 the masked copies of it were still read from
  the cache, where a pooled KV buffer may hold NaNs before the step writes the row: 0 x NaN made
  the one-token step's logits NaN where the multi-token plan's were not (the tiny Gemma 3 of
  `gpu_gemma_ring` at position 256, as its caches grew to 512 rows, on the M3 Ultra). Those
  copies take the token's row too now; `dec_attn_rope_matches_unfused` checks the fused kernels
  against `dec_qk_rope` then `dec_attv_*` / `dec_attn_*` bit for bit with NaNs in the cache from
  the token's position on (1-3000 keys, windows of 512-4096). Decode is unchanged (M3 Ultra,
  `dec_ab M 512 1` with `draft=none lookup=0 mtp=0`, builds alternated three rounds, medians
  before / after): Gemma 3 1B 246.4 / 246.0, Gemma 3 4B 84.4 / 84.4, Qwen3-8B Q4_K_M 108.7 /
  108.8, Llama 3.2 1B Q4_K_M 433.3 / 432.3 tok/s (heads of 64: no `dec_attv_*`).

Where it went (`OXINFER_METAL_TRACE=1`, median us per chained pass of two 128-token runs): Gemma
4 26B-A4B Q4_0 whole pass 6172 / 6228 -> 6074 / 6092 (two alternations); the attention with
barriers alone (`OXINFER_DEC_ONLY=barrier,attn`, the barriers alone 84) 425 -> 298-315, so 11.3
-> 7.5 us a layer, of which ~3 us the fused RoPE (the attention without it, `OXINFER_DEC_ATTN_ROPE=0`:
~7.5 -> 4.7 us); Qwen3.5-35B-A3B's 10 attention layers 180 -> 150 (barriers 130).

`dec_ab` (alternated in one process, best (median), the same token hash in every pair): Gemma 4
26B-A4B Q4_0 160.2 (157.6) -> 165.4 (156.9), Gemma 4 E4B Q8_0 96.1 (95.0) -> 98.7 (97.5),
Qwen3.5-35B-A3B Q4_K_M 144.4 (142.4) -> 145.6 (144.0), Qwen3.8-27B Q4_K_P 28.3 (27.2) -> 27.5
(27.3); after a 10k-token prompt (dense cache, the 26B-A4B's and E4B's sliding layers on the new
kernel, their global layers on `dec_attn_*`) 26B-A4B 115.9 (114.9) -> 116.5 (115.3), E4B 82.6
(82.3) -> 83.7 (83.6).

Logits (`pf_check`, 64 greedy steps with top-20 log-probabilities after a 200-token prompt,
against master `205fc58`): all 64 tokens agree on Gemma 4 26B-A4B Q4_0, E4B Q8_0, Qwen3.5-35B-A3B
and Qwen3.8-27B; the top-5 log-probabilities move by 2e-4 - 2e-3 per step (as two builds of
before differ: round 3's files against `205fc58`'s), the largest move over the 64 steps 0.35 on
the 26B-A4B (a step after a near-tie of its router; its builds of before differ by 0.36 too),
6e-3 on E4B, 7e-4 / 1.1e-3 on the Qwens; after the 10k-token prompt the 26B-A4B's 64 tokens
agree, largest move 2.6e-3. (Over 128 tokens after that prompt `dec_ab`'s 26B-A4B text differs
from before's; at 150 keys with chunks of a quarter of 256 threadgroups the 26B-A4B's text had
left before's after 58 of 64 steps, a top-2 margin of 0.15 at the step it left.)

Measured and dropped:

- **The Gated DeltaNet rule on more threadgroups** (`dec_gdn_rule` split over the value
  columns, 32 a threadgroup: 128 threadgroups of 128 threads for Qwen3.5-35B-A3B's 32 heads,
  the q / k norms made by each, the gated norm by the last of a head's threadgroups from the
  others' SIMD-group sums in `tg_sum`'s order: the bits of before): the rule with barriers alone
  404 / 409 -> 395 / 403 us a pass, the whole pass and `dec_ab` level (139.3 / 138.9). The rule
  runs at ~9 us a layer alone: 2 MB of f32 state read and written per layer, ~450 GB/s, near the
  memory's rate whatever the threadgroups (the 0.46 ms round 3 measured was the pass without it:
  its stage's share of the pass, not its own time).
- **The conv folded into the rule** (each threadgroup making the conv outputs it reads from the
  conv's input and state, the state shifted by a kernel in the stage after the rule, beside the
  output projection: round 3's race gone, a stage fewer a layer): slower (whole pass 6867 / 6917
  -> 6934 / 6909 us, `dec_ab` 139.3 -> 137.8 tok/s: the conv's loads and weights now in the rule's
  first latency chain, redundantly for each of a key head's threadgroups), and not bit-identical
  (the compiler made the same conv code to other bits inside the rule, as the norms of round 3).
- The RoPE preparation with a barrier fewer (raw rows stored with their sums, each thread
  normalizing its value and its partner's itself): no faster (315 / 298 against 322 / 305 us).
  Four keys' rows a step for heads of 256: no faster (330 / 322 against 328 / 309).
- Chunks for 128 / 256 threadgroups a layer instead of 64: no faster on the 26B-A4B (151.7 /
  151.3 against 152.8 tok/s median) and its text left before's after 58 of 64 steps at 256.

#### M3 Ultra (November 2026)

A Mac Studio with an M3 Ultra (24 performance and 8 efficiency cores, an 80-core GPU, 96 GB,
macOS 15, Darwin 24.6), shared with about ten long-running CPU jobs at nice 5 (load averages 12-25 from them
and from the builds of this round, more in the CPU runs noted below). Unlike the M5 Max of the
sections above it has neither GPU matrix units (Apple9 family: no Metal 4 `matmul2d`) nor SME,
so before this round every prompt on Metal took the op-by-op path (matmuls on the f32
SIMD-group GEMM, attention and norms on the CPU, a host round trip per layer): the prefill plans
need the half-row GEMMs, which existed only for the matrix units.

Methodology. llama.cpp is the Homebrew build 5780 (`caf5681f`, July 2025), which loads neither
Qwen3.5 (`qwen35`) nor Gemma 4 GGUFs, so those rows have no llama.cpp column; oxinfer does not
load `qwen3moe` GGUFs (Qwen3-30B-A3B) then, so there is no MoE row with both (it has since
December 22: [the M3 Ultra row](#qwen3-30b-a3b-on-the-m3-ultra-december-22) below). `llama-bench -p 512,2048
-n 128 -r 3` and `parity_bench` (`draft=none lookup=0 mtp=0`, best of 3 after a warm-up pass of
each size) on the same files, the engines alternated run by run, both under `nice -n 19` and
**both under `caffeinate -d -i -u`**: with the display asleep (this machine runs headless) macOS
holds the GPU at its lowest clock (338 MHz, `powermetrics --samplers gpu_power`) after a second
or two of work, whatever the process's priority (`taskpolicy -t 0 -l 0` changed nothing), and
both engines then ran 2-5x slower and drifted within a run (llama.cpp Llama 1B pp512 7339 then
pp2048 1493, `± 430`); keeping the display awake lets the GPU clock up (pp512 ~8000 steady, both
engines). CPU rows: `llama-bench -ngl 0 -nopo 1 -t 8 / 16` (the CPU backend; `-nopo 1` keeps its
large matmuls off Metal), oxinfer `device=cpu threads=16 / 24`, the best of each.

tok/s, llama.cpp / oxinfer before this round (master `422ea32`) / after (master with `8ca1574`
and `c828f9a`, which also has the other sessions' work since `422ea32`, Metal
prefill round 6 among it: the per-change figures below are the alternated ones); Metal pp512 /
pp2048 / tg128:

| model (Metal) | llama.cpp | before | after |
|---|---|---|---|
| Llama-3.2-1B Q4_K_M (bartowski) | 8402-8419 / 7778-7781 / 288 | 1543 / 1858 / 359 | 8524 / 9769 / 359 |
| Llama-3.2-1B Q8_0 | 8833-8844 / 8141-8151 / 239-242 | 1560 / 1857 / 301 | 8749 / 9973 / 301 |
| Qwen3-8B Q4_K_M (Qwen) | 1354-1360 / 1291-1296 / 81-82 | 327 / 385 / 94 | 1381 / 1440 / 94 |
| Qwen3.5-9B Q4_K_M (unsloth) | (not loaded) | 490 / 619 / 92 | 1342 / 1436 / 93 |
| Gemma 4 26B-A4B Q4_0 (ggml-org) | (not loaded) | 229 / 274 / 113 | 2425 / 2695 / 113 |

CPU (oxinfer master `422ea32`: this round changed no CPU code), pp512 / tg64, load averages
14-23:

| model (CPU) | llama.cpp 8 threads | 16 threads | oxinfer 16 threads | 24 threads |
|---|---|---|---|---|
| Llama-3.2-1B Q4_K_M | 746-756 / 125-144 | 565-577 / 119-131 | 924 / 197 | 945 / 199 |
| Llama-3.2-1B Q8_0 | 789-817 / 113 | 582-595 / 81 | 943 / 132 | 1011 / 135 |
| Qwen3-8B Q4_K_M | 141-142 / 30 | 129 / 22 | 155 / 37 | 108 / 17 |

(An earlier pass at load averages 20-45, during builds: Llama 1B Q4_K_M llama.cpp 301 / 54 on 8
threads, oxinfer 420 / 127 on 24, and Qwen3-8B Q4_K_M oxinfer 80 at pp512; every figure here
moves with the other jobs.)

What changed:

- **The half-row GEMMs on SIMD-group matrices** (`8ca1574`). `MMA_SHADER_SRC` compiles with
  `MMA_UNITS 0` on GPUs without matrix units: every `mma_*` / `mmag_*` kernel keeps its name,
  buffers, tiles and rounding (half input rows with a power-of-two scale, weights dequantized to
  half per 64-wide K step, f32 sums), with the products on `simdgroup_half8x8` operands and
  `simdgroup_float8x8` accumulators, so the prefill plans, the grouped expert GEMMs and the
  op-by-op half-row GEMMs all run there (the matrix-unit attention, diffusion sessions and
  Inkling-2's engine stay M5 / A19 only; attention takes the f32 SIMD-group `pff_*`). A
  threadgroup's 4 SIMD-groups take 64 outputs: 2 x 2 of 32 x 32 for 64-token tiles, 128-token
  tiles as two of 64 (32 accumulators a SIMD-group spill: the first build ran gate / up at 0.4
  TFLOP/s), and the plans pick 64-token tiles where the matrix units take 128 (Llama 1B pp2048
  9196 -> 9666). The token rows come straight from device memory (transposed 8x8 loads), the
  weights through threadgroup memory. Against the f32 GEMMs (`OXINFER_METAL_MMA=0`, the op-by-op
  path): the first step's top-20 log-probabilities within 3e-3 (Llama 1B, Qwen3-8B) to 1e-2
  (Qwen3.5-9B) of theirs and the same 64 greedy tokens at 512 and 1500 corpus tokens (Qwen3-8B
  and Qwen3.5-9B at 1500); Gemma 4 26B-A4B within KL 4.5e-3 of them, as the CPU is (3.2e-3; the
  raw corpus's near-uniform continuations part after a few tokens in every pair).
- **SIMD-group layout for 32- and 16-token tiles** (`c828f9a`). `mma_gemm_bench` (isolated
  kernels, Q4_0 / Q4_K / Q6_K, TFLOP/s) showed the 32-token tiles (short prompts, narrow outputs, the remainder
  of a chunk and the routed experts' 32-row tiles) bound by the weight operands' loads from
  threadgroup memory: 2 x 2 SIMD-groups load 4 weight and 2 token fragments for 8 products, 4
  SIMD-groups along the outputs (16 outputs x 32 tokens each) 2 and 4:

  | layout (outputs x tokens per SIMD-group) | 1408x2816 Q4_0 | 2816x704 Q4_0 | 8192x2048 Q4_K | 2048x2048 Q6_K |
  |---|---|---|---|---|
  | 64-token tile, 32 x 32 (kept) | 14.0 | 16.9 | 20.9 / 22.3 (t=2048) | 14.7 / 20.1 |
  | 64-token tile, 16 x 64 | 12.9 | | 18.6 / 19.6 | 13.4 / 18.1 |
  | 32-token tile, 32 x 16 (before) | 11.6 | 11.3 | 14.0 / 15.1 | 11.3 / 13.0 |
  | 32-token tile, 16 x 32 (now) | 14.9 | 16.2 | 17.8 / 18.6 | 13.9 / 16.4 |
  | 16-token tile, 16 x 16 (now) | 13.8 | | 15.8 / 16.4 | 12.5 / 13.4 |

  Each lane now also scales the two elements of a result it holds by their tokens' inverse
  scales (the lane layout of `metal_pfflash.metal`) instead of a product with a diagonal matrix
  of them. The same products in the same order: the first-step log-probabilities and 32 greedy
  tokens are bit for bit the previous build's on Llama 1B Q4_K_M and Qwen3-8B Q4_K_M at 64 and
  1500 tokens; Gemma 4 26B-A4B within KL 4.5e-6. Alternated with the previous build twice (tok/s,
  pp64 / pp512 / pp2048): Llama 1B Q4_K_M 2905-2915 / 8476-8505 / 9742-9779 -> 4017-4048 /
  8505-8524 / 9741-9769, Qwen3-8B Q4_K_M 670-671 / 1364 / 1441 -> 851 / 1378-1381 / 1439-1440,
  Gemma 4 26B-A4B 1016-1018 / 2306 / 2620-2628 -> 1077-1087 / 2421-2425 / 2692-2695, Llama 1B
  Q8_0 8652 / 9911 -> 8749 / 9973, Qwen3.5-9B 1337 / 1438 -> 1342 / 1436.

Measured and dropped (`mma_gemm_bench` with the kernels in `OXINFER_MMA_EXTRA`, which the
SIMD-group library now takes too, unless noted):

- the token rows staged in threadgroup memory beside the weights (as llama.cpp's `mul_mm`):
  0.2-1.5 TFLOP/s slower at 64-token tiles, 0.3-0.5 faster at 32 (before the layout above);
- 8 SIMD-groups (256 threads) on 64 x 128 tiles, half of them dequantizing: 19.6 / 22.3 against
  21.0 / 22.3 at 512 / 2048 tokens; 128-token tiles in 4 SIMD-groups along the tokens: same;
- the next K step's weights loaded into registers before this step's products, double-buffered
  weight tiles, and threadgroup row strides of 64 / 68 / 80 halves instead of 72: all within
  0.3 TFLOP/s;
- 128 outputs x 32 tokens per threadgroup (4 SIMD-groups of 32 x 32): 13.1 / 15.5, below the
  16 x 32 layout's 14.9 / 16.2;
- prefill attention (`pff_*`, f32 SIMD-group matrices) taking 16 or 32 keys per online-softmax
  step instead of 8 (one row maximum, rescale and sum per step; `pf_attn_bench`, 32 heads over 8
  KV heads): heads of 128 at 512 tokens 0.488 -> 0.395 ms, but at 2048 2.68 -> 2.64 (16 keys) and
  2.82 (32), heads of 64 0.97 -> 1.00 / 1.15 ms at 2048; attention is ~7% of a 2048-token
  Qwen3-8B pass (97 of 1420 ms);
- decode matvecs with 2 or 4 rows per SIMD-group and 1 / 2 / 4 SIMD-groups per row for Q4_K
  (Qwen3-8B Q4_K_M tg64 93.7 -> 90.4-94.4), and timing probes without the K-quant activation
  sums or without the nibble conversions (wrong results; tg unchanged at 95.5-95.9): the Q4_K
  matvec (390-590 GB/s in `decode_mv_bench`, against 700-760 for bf16) is not bound by its ALU
  work. Gemma 4 26B-A4B's 8.4 ms decode step, timed by kind with `OXINFER_DEC_ONLY`: dense
  matvecs and the head 3.7 ms, the routed experts 2.5, attention 1.1, norms / GLUs / RoPE 1.6,
  barriers alone ~0.7: the small ops cost more here than on the M5 Max;
- **CPU prefill through Accelerate** (`cblas_sgemm` opened with dlsym, which runs on the AMX
  units): 2.4-3.2 TFLOP/s in f32 alone (512-2048 x 4096 x 4096-12288), but the weights must be
  dequantized to f32 first, and a GEMM of dequantized blocks (8 MB at a time, dequantized on
  the pool, with or without the next block's dequantization overlapping the multiply) reached
  1.0-1.24 TOP/s on 4096 x 4096 Q4_K at 512 tokens against the int8 GEMM's 0.97-1.62 (8-24
  threads, loaded machine), and 44.5 against 79.6 tok/s on Qwen3-8B Q4_K_M pp512.

Where oxinfer is still behind on this machine:

- **Prefill at 512 tokens** is level with llama.cpp b5780 (1.01-1.02x on Llama 1B Q4_K_M and
  Qwen3-8B, 0.99x on Llama 1B Q8_0), ahead at 2048 (1.11-1.26x); the
  SIMD-group GEMMs run at 19-22 TFLOP/s, about 75% of the GPU's f32 rate, and llama.cpp's
  `mul_mm` is no faster. A newer llama.cpp (its own non-tensor kernels, flash attention on by
  default) was not available on the machine.
- **Decoding small and MoE models**: ahead of llama.cpp b5780 (Llama 1B 1.25x, Qwen3-8B 1.15x),
  but a decode step pays ~3-5 µs per dispatch and barrier, which is most of a small model's
  token (Llama 1B: 2.8 ms for 0.8 GB of weights) and of Gemma 4 26B-A4B's (113 tok/s, ~280 GB/s
  of weights); the Q4_K matvec reads 390-590 GB/s where bf16 reads 700-760.
- **CPU**: ahead of llama.cpp b5780's CPU backend at its best thread count here (prefill
  1.1-1.25x, decoding 1.2-1.4x), at about the int8 SDOT rate per core in both. With ~10 cores
  held by other jobs, more threads than free cores lose (Qwen3-8B pp512 108 on 24 threads
  against 155 on 16, tg64 17 against 37; the default is 32, a thread per core, efficiency cores
  included); no fixed count suits every load, so the default was left alone.

#### Qwen4-35B-A3B on the M3 Ultra (December 2026)

The same Mac Studio, now macOS 27.2.1 (no other oxinfer process running), the CLI under
`caffeinate -d -i -u`, unsloth's UD-Q4_K_M mapped, 128
greedy tokens, prompt lookup off, two runs where two figures are given ([qwen4.md](qwen4.md)
has the agreement checks). tok/s:

| | prefill ~95 tok | prefill 4227 | decode after ~95 | after 4227 | after 8989 |
|---|---:|---:|---:|---:|---:|
| Metal (default) | 278-301 | 1840-1842 | 87.1-89.4 | 84.6-84.9 | 81.8 |
| Metal + `--mtp` (cost-aware) | | | 78.0-81.2 | | |
| CPU (`--device cpu`, 32 threads) | 162-171 | 330 | 39.1-39.2 | 37.3 | 37.0 |
| CPU + `--mtp` | | | 40.6 (prose) - 46.6 (code) | | |

Decoding runs whole steps on the GPU (the hyper-connections, the n-gram embedding and the QSA
indexer included); MTP does not pay there: a 4-token verification pass takes about 30 ms
against 11 ms for a step, the cost-aware policy drafts in a few rounds only (6 of 116 on the
code prompt) and still loses about 9%, and `--mtp-fixed` gives 71 (code, 2.7 tokens per pass)
and 49 tok/s (prose).

Round 2 (December 9, [qwen4.md](qwen4.md#metal)): the multi-token matvecs are chosen per GPU class
(`metal::GpuClass`; the M3's figures from `decode_mvk_bench`, the M5 Max's choices unchanged), so a
4-token verification pass takes 22 ms instead of 30: `--mtp` 83.6 -> 102-108 tok/s,
`--mtp --mtp-fixed` 94.6 -> 124 (code prompt, UD-Q4_K_M), plain decoding 99.

#### Qwen3-30B-A3B on the M3 Ultra (December 22)

Qwen3 MoE (`qwen3moe`, [qwen.md](qwen.md#qwen3-moe-qwen3-30b-a3b-qwen3-235b-a22b-qwen3-coder-30b-a3b)),
the day it first loaded: Qwen's Qwen3-30B-A3B Q4_K_M (18.6 GB) on the same Mac (a live cluster
member, idle; load averages about 2), Homebrew llama.cpp 5780 (`caf5681f`) `llama-bench -p
512,2048 -n 128 -r 3` and `parity_bench pp=512,2048 tg=128 reps=3 draft=none lookup=0 mtp=0`,
both under `caffeinate -d -i -u`, alternated twice (both rounds' figures; oxinfer's are the
medians of 3). tok/s:

| | pp512 | pp2048 | tg128 |
|---|---:|---:|---:|
| llama.cpp (Metal) | 1522-1524 | 1444 | 71.7-72.2 |
| oxinfer (Metal) | 2569-2570 | 2741-2745 | 151.3-152.1 |

Batched rows (`rows_bench MODEL.gguf 32 1,2,3,4,5,6,7,8`, under `caffeinate -d -i -u`), tok/s
in all: 140.5 / 170.6 / 198.1 / 216.1 / 220.8 / 250.0 / 257.0 / 265.5; `ROWS_CHECK=1` at 2 to
8 rows: 0 of 560 tokens differ, largest logit difference 0. A step of 8 rows takes 30 ms
against 7 for one: the rows' experts are mostly different ones (8 of 128 each), so the bytes
read grow with the rows.

The same file elsewhere (plain decoding, `parity_bench` as above, medians of 3, two runs):

| machine | pp512 | pp2048 | tg128 | `rows_bench` 1 / 2 / 4 / 8 rows |
|---|---:|---:|---:|---|
| RTX PRO 6000 (shiro, its live server busy at times: GPU 37-89% before and after) | 14648-14670 | 18510-18574 | 307.6-309.6 | 308.1 / 466.2 / 708.7 / 1003.4 |
| RTX 5080, 16 GB (Threadripper 9970X, load 29-88): Q4_K_M does not fit, the steps are the host's, the prompts' products the device's | 160 | 315 | 18.5 | - |
| RTX 5080, 16 GB, since the split of [models larger than the card](#models-larger-than-the-card-december-22) (14 layers on the host, 34 on the card; load 12-33, `tg=64`) | 1125-1217 | - | 82.9-84.2 (tg64) | - |
| RTX 5080: unsloth's UD-IQ2_XXS (10.4 GB) | 5654 | 3193 | 264.2 | 263.4 / 420.7 / 575.7 / 740.9 |
| Threadripper 9970X CPU (`device=cpu mmap=1`, 32 threads, load averages 60-88) | 307 | - | 25.1 | - |

`ROWS_CHECK=1` on the RTX PRO 6000 (Q4_K_M, 2 to 8 rows) and the RTX 5080 (UD-IQ2_XXS, 2, 4,
8): 0 tokens of 560 and of 224 differ, largest logit difference 0.

#### Metal round 2 on the M3 Ultra (December 9)

The same Mac, otherwise idle, under `caffeinate -d -i -u`; "before" is master before the round
(`50b94ae`), alternated run by run. Details in each model's page.

| | before | after |
|---|---|---|
| Qwen4-35B-A3B UD-Q4_K_M, tg128 (`parity_bench`) | 99.2-99.8 | 102.6-103.3 |
| the same, IQ2_S | 106.5-108.2 | 109.7-109.9 |
| UD-Q4_K_M `--mtp` (cost-aware), code prompt | 83.5-83.7 | 130.9-134.3 |
| UD-Q4_K_M `--mtp --mtp-fixed`, code prompt | 94.5-94.7 | 137.4-140.3 |
| UD-Q4_K_M `--mtp --exact-verify`, code prompt | 107.4 | 125.5-127.6 |
| Inkling-2-Mini AD-Q4_K pp512 / pp2048 / tg128 | 172 / 195 / 80.8 | 1167 / 1100 / 80.4 |
| Cohere Transcribe, 285.6 s of English (real time) | 104x (2.74 s) | 126-127x (2.25-2.27 s) |

- [qwen4.md](qwen4.md#metal): multi-token matvecs by GPU class (`metal::GpuClass`), the
  hyper-connection writes with the next read's norms in one kernel, multi-token plans taking the
  one-kernel reads.
- [inkling.md](inkling.md#speed): prefill passes on GPUs without matrix units.
- [cohere-transcribe.md](cohere-transcribe.md#metal-whole-encoder-passes): the decoder's steps on
  the GPU.
- baidu/Unlimited-SVG (bf16), a 512 x 512 picture of flat shapes (1057 image tokens): image
  encoder 2.77 s, prompt 2842 tok/s, 174 tokens at 104-110 tok/s, 5.9 s in all; the SAM / CLIP
  encoder (per-op GPU matmuls, the rest on the CPU) is half the time. Amazon's Ergo (626 GB)
  does not fit this Mac and was not run.

What is left on this GPU:

- **Qwen4 prefill** (a 553-token step, `OXINFER_PF_PROFILE`, op by op: 349 ms): the routed
  experts' grouped GEMMs 110 ms at ~10 TFLOP/s (about 17 rows an expert: each expert's weights
  read for few rows), the hyper-connections' 256 x 8192 down projections 32 ms at 5.8 TFLOP/s (4
  output tiles: a split over K would fill the GPU), the 8192 x 256 up projections 13 ms, Gated
  DeltaNet's rule 33 ms (token by token), the dense GEMMs at 15-17 TFLOP/s.
- **Qwen4 decoding**: 601 stages a step; the Gated DeltaNet conv into its rule or the projection
  before it, the MoE router's top-k into the experts, the shared expert's down projection with
  the routed experts' sum.
- **MTP**: the 4-token pass (18-19 ms against ~10 for a token) spends 9 ms in matvecs and 5 in
  the routed experts (each token's own 8 read for it); on prose (a third of the drafts
  accepted) `--mtp` stays ~17% under plain decoding.
- **Cohere**: a decoder step's ~13 stages a layer (4 ms with 9 rows), the cross-attention keys on
  the host (0.1 s), the encoder's chunks one pass each (1.65 s).
- A newer llama.cpp was not built (no CMake on the machine); the Homebrew build does not load
  `qwen4exp` or Inkling-2.

#### Metal round 3 on the M3 Ultra (December 9)

The same Mac, otherwise idle, under `caffeinate -d -i -u`; "before" is master before the round
(`a258c85`), alternated run by run. Details in each model's page.

| | before | after |
|---|---|---|
| Qwen4-35B-A3B UD-Q4_K_M pp512 / pp4096 (`parity_bench`) | 1779-1782 / 2182 | 2059-2063 / 2336 |
| the same, IQ2_S pp512 / pp2048 | 1777 / 2240 | 2055 / 2404 |
| UD-Q4_K_M `--mtp`, prose (CLI, 128 tokens) | 83.9-87.2 | 95.3-96.0 |
| UD-Q4_K_M `--mtp`, code | 129.9 | 135.2 |
| Unlimited-SVG, 512 x 512 picture: image encoder / whole run | 2.59-2.69 / 5.6-6.8 s | 1.43-1.44 / 4.4-4.5 s |

- [qwen4.md](qwen4.md#metal): split-K GEMMs for narrow outputs (the hyper-connections' 256 x
  8192 down projections 29 -> 14 ms a 512-token step), Gated DeltaNet's prefill rule on 16 lanes
  a state column (27 -> 15 ms), expert segments padded to 8 rows with 24- and 8-token last tiles
  (95 -> 82 ms); one-token verification passes read the n-gram rows in place.
- [unlimited-svg.md](unlimited-svg.md#speed-and-memory): SAM's global attention on the GPU.
- [inkling.md](inkling.md#speed): the SIMD-group prefill's reply parting from the CPU's is the
  drift of half operands (KL 9.5e-4 against the GPU's own f32 passes, which are as far from the
  CPU as it is), not a fault.

What is left on this GPU:

- **Qwen4 prefill** (512 tokens, 254 ms of GPU time): the routed experts' grouped GEMMs 82 ms
  (each expert's weights dequantized for ~16 rows), the dense GEMMs at 15-21 TFLOP/s, the 8192 x
  256 up projections 10.5 ms, the rule 14.7 ms (still token by token: a chunked form would turn
  it into matrix products).
- **Qwen4 decoding**: 601 stages a step, unchanged this round (the GDN conv into its rule, the
  router's top-k into the experts, the shared expert's down projection with the routed sum).
- **MTP on prose**: a one-token pass 10 ms against a plain step's 9.6, and the MTP layer's
  catching up before each probe.
- **Unlimited-SVG**: the rest of the encoder (1.4 s: the linear layers as per-op GPU matmuls with
  their copies, CLIP's 24 blocks, the norms and GELUs on the CPU).
- **Cohere**: unchanged this round (the cross-attention keys on the host, one pass per encoder
  chunk).

#### What exact verification costs on Metal (December 17)

A drafter's rounds verified on the fast kernels (`fast_verify`, `metal_fastv.metal`) are the one
place where a reply still followed what its session held
([server.md](server.md#concurrent-requests), "Whatever its session held"): the policies
choose a round's length from times and acceptances measured over the replies before, and on
Metal a round's length shows in its rounding. Where it comes from, in the plans
(`MetalBackend::build_plan_inner`):

- a round without drafts is a one-token step, on the one-token kernels, and a round with
  drafts runs its tokens, the first included, on the fast matmuls;
- on the GPUs of M1 to M3 a matrix takes the fast matmul only from some number of tokens on
  (`fv_m3_from`: 3 tokens from 4096 rows, 6 from 2048, never below), so that a matrix's kernel
  follows the round's length there a second time;
- the fast matmul itself does not: a token's row has the same bits alone, first or last of a
  pass of any length, in either token tile and on the kernels of 8 and of 16 tokens
  (`decode_fv_rows_do_not_depend_on_the_pass`: 9 formats, 5 modes, 12 passes against the pass
  of 16).

So a fast plan would give a row the same bits at any length if rounds without drafts ran on it
too, with every matrix on one kernel: fast and independent of the rounds, though not plain
decoding's bits. What that costs is the fast matmul at one token, which takes what it takes at
8 (`decode_fv_bench`, M3 Ultra, us against the one-token kernel, a matrix / a gate and up
pair):

| | 4096 x 4096 | 12288 x 4096 | 4096 x 12288 | 17408 x 5120 |
|---|---:|---:|---:|---:|
| bf16, one-token kernel | 46 / 79 | 133 / 256 | 131 / 259 | 231 / 456 |
| bf16, fast at 1 to 8 tokens | 48 / 83 | 137 / 275 | 138 / 272 | 246 / 514 |
| Q8_0, one-token kernel | 28 / 39 | 84 / 135 | 88 / 139 | 125 / 237 |
| Q8_0, fast at 1 to 8 tokens | 39 / 64 | 79 / 147 | 107 / 202 | 138 / 277 |
| Q4_K, one-token kernel | 25 / 32 | 97 / 82 | 66 / 82 | 158 / 141 |
| Q4_K, fast at 1 to 8 tokens | 52 / 91 | 81 / 151 | 147 / 272 | 139 / 267 |

A bf16 model's plain rounds would cost 3% to 13% more on it; a Q8_0 model's pairs 1.1 to 1.6
times and a Q4_K model's 1.8 to 3.3 times a one-token step's (on an M5 Max a fast pass of 2
tokens is 1.26 plain steps at Q8_0 and 1.92 at Q4_K_M,
[above](#speculative-decoding-policies-retuned-november-2026)), and a DSpark policy decodes
plainly in most rounds of a prose reply: not built. The exact multi-token kernels are the
other way to the same bits at any length, those of one-token steps, and what they cost goes
by how long a drafter's rounds are.

M3 Ultra (the Mac Studio above, a live cluster member; `examples/draft_exact.rs`: 8 prompts
(code, prose, a story, arithmetic, a rewrite, a table, a translation, a comparison), 300
greedy tokens each, one engine that served another request first, three runs, tok/s over the
replies' tokens), with the machine's own kernels and with those of the later GPUs
(`OXINFER_METAL_TUNE=m5`: the kernel choices of an M4 / M5, not their speed):

| | plain | fast | exact | exact against fast |
|---|---:|---:|---:|---:|
| Qwen3-8B Q4_K_M, its DSpark draft (Q4_K_M) | 106.1-107.2 | 119.8-122.4 | 100.6-101.9 | -16% to -17% |
| the same, `OXINFER_METAL_TUNE=m5` | 106.2-107.0 | 115.8-119.0 | 99.3-99.8 | -14% to -17% |
| Qwen3-8B Q4_K_M, prompt lookup alone | | 109.9-110.4 | 106.8-107.9 | -2% to -3% |
| the same, `OXINFER_METAL_TUNE=m5` | | 109.1-110.1 | 106.2-107.0 | -3% |
| Qwen3.5-4B bf16, its MTP layer | 79.0-79.5 | 94.8-94.9 | 101.1-102.1 | +7% to +8% |
| the same, `OXINFER_METAL_TUNE=m5` | 79.1-79.5 | 93.6-93.8 | 101.4-102.1 | +8% to +9% |
| Qwen3.5-4B bf16, prompt lookup alone | | 81.3-82.0 | 81.5-82.0 | 0% |
| the same, `OXINFER_METAL_TUNE=m5` | | 81.4-81.7 | 81.9-82.0 | 0% |

(The DSpark draft on a session that held nothing, each request on an engine of its own: 135.9
fast against 106.6 exact, 128.8 against 98.3 with the later GPUs' kernels; the policy of a
used session drafts less.) An MTP layer's rounds are of 4 tokens at most by default, where the
exact kernels are the cheaper ones (its policy drafts a little less and verifies for less: 870
to 895 passes for the 2105 tokens against 785); prompt lookup alone drafts in few rounds;
a DSpark draft's blocks are of 8 tokens, where an exact pass costs two to four one-token
steps, and its policy then decodes plainly most rounds, below plain decoding for what the
probes cost (M5 Max, [fast verification](qwen.md#fast-verification): Qwen3-8B Q8_0 84.2
against 125.5, Gemma 4 12B 52.6 against 92.6, Gemma 4 31B at 4 bits 25.9 against 46.2, under
plain decoding).

The texts do not show it at this length: all 16 replies of each row, on a session that held
nothing and on a used one, are plain decoding's token for token, with the fast kernels as
with the exact ones (so are the 3 runs' used sessions among themselves). The bits do
(`--bits`: the log-probabilities of the 4 most likely tokens of each of 100 steps, the 8
replies of a used session against those of sessions that held nothing; the same counts with
the machine's kernels and with the later GPUs' unless two are given):

| | fast: replies with the same bits | exact |
|---|---:|---:|
| Qwen3-8B with its DSpark draft | 0 of 8 | 8 of 8 |
| Qwen3-8B, prompt lookup alone | 2 of 8 / 0 of 8 | 8 of 8 |
| Qwen3.5-4B with its MTP layer | 0 of 8 | 8 of 8 |
| Qwen3.5-4B, prompt lookup alone | 2 of 8 / 3 of 8 | 8 of 8 |

On the fast kernels the two sessions part where their rounds first differ, between the 2nd and
the 10th step, and 80% to 93% of a reply's entries are other bits with a draft or an MTP
layer. Verified exactly, the sessions ran other rounds too (the MTP layer's 8 replies in 319
passes on the used session and 337 on the others) and gave the same bits. Against plain
decoding, exact rounds give its bits with prompt lookup alone (8 of 8). A DSpark decoder's
replies are plain decoding's from the second step on, and an MTP decoder's differ from it in
rounding at every step: from the first in both cases, which no round precedes and which is
the same on every session, so it is the decoders' own reading of the prompt and not their
rounds. Since traced and removed: under exact verification both now give plain decoding's
bits, 8 of 8 ([below](#short-passes-a-session-that-starts-over-and-plain-decodings-bits-under-a-drafter-december-17)).

**The defaults since** (`spec_cost::fast_verify_for`): on Metal an MTP layer's rounds and
prompt lookup's own are verified exactly, which costs them nothing to 3% and gives the same
bits whatever the rounds, so whatever the session held; a DSpark draft's rounds keep the fast
kernels, which exact verification slows by 14% to 17% here and by 22% to 44% on an M5 Max,
and are the exception left: `fast_verify=0` (`--exact-verify`) for the bits of a session that
held nothing there too, at that price, and `fast_verify=1` (`--fast-verify`) for the fast
kernels with every drafter. Lookup's drafts inside an MTP or a DSpark decoder's rounds are
verified as that decoder's. The build with these defaults on the same prompts, two runs:
Qwen3.5-4B with its MTP layer 101.0 to 101.5 tok/s (101.4 to 101.9 with the later GPUs'
kernels; 95.0 and 93.6 to 93.7 with `fast_verify=1`), prompt lookup alone on Qwen3-8B 106.5
to 107.1 (106.3), Qwen3-8B with its draft 116.2 to 121.2 (117.9 to 118.3). On CUDA
nothing changes and nothing needs to: a multi-token step there is its one-token steps bit for
bit on every format since the exact sweeps
([DGX Spark, CUDA: exact rows](#dgx-spark-cuda-exact-rows-december-17)), a fast plan
(`build_plan_fast`, the prompt's GEMMs) is built only with `OXINFER_CUDA_MULTI_FAST=1`, and
`fast_verify` otherwise selects nothing there.

#### Where exact DSpark verification's time goes on the M3 Ultra (December 18)

Exact verification leaves a DSpark draft's replies 3% to 5% under plain decoding here, which
is why its rounds keep the fast kernels by default. The split, on Qwen3-8B Q4_K_M with its
Q4_K_M draft, the same 8 prompts of 300 tokens on a used session (`examples/draft_exact.rs`,
`OXINFER_DEBUG_DRAFT=1` for each round's times; this build: plain 105.9 to 106.0 tok/s, fast
121.2 to 122.9, exact 100.5 to 101.2).

What a verification pass costs by its length (`OXINFER_SPEC_SWEEP=1`, medians of 105 to 109
passes each, ms; a one-token round is 9.8):

| tokens in the pass | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| exact (`mvk_*`: each token's sums in the one-token kernel's order) | 17.8 | 20.8 | 27.2 | 35.4 | 38.1 | 42.6 | 47.5 |
| fast (`metal_fastv.metal`: half-precision matrix products) | 17.8 | 19.6 | 19.7 | 20.1 | 20.2 | 20.6 | 21.0 |
| a draft pass for that many drafts | 5.6 | 5.8 | 6.3 | 6.7 | 7.2 | 7.6 | 8.0 |

The kernels that differ are the matvecs alone. At 2 tokens both plans run the exact ones on
this GPU class (`fv_m3_from`), hence the same 17.8 ms; from 3 tokens the fast plan's matrices
take the matrix products, which cost 0.2 to 0.4 ms a token more, where the exact kernels cost
3 to 8 ms a token more (0.3 to 0.9 of a one-token step): they keep one accumulator per row
and token and add each weight's term in the order the one-token kernel adds it, which is what
makes a row's bits those of a plain step, and what the matrix product does not do.

So a block of 7 drafts costs 8.0 + 47.5 = 55.5 ms verified exactly and 29.0 ms verified fast.
At plain decoding's 9.43 ms a token the exact block pays from 5.9 tokens a round on, the fast
one from 3.1. The draft gives 3.55 tokens a round over all rounds (2.55 of 7 drafts accepted)
and 5.75 on the rounds its policy picks as the likeliest (4.75 accepted): 9.65 ms a token
exactly verified, against 5.10 fast. No length does better: 2 drafts 11.4 ms a token, 4
drafts 14.0, 7 drafts 15.6 over all rounds. With exact verification this draft does not beat
plain decoding on this model at any length, and its policy finds that out and decodes plainly
(1776 of the 1966 rounds; fast: 1119 of 1405).

The replies' time by kind of round, exact against fast:

| | exact: rounds, tokens, ms a token | fast |
|---|---|---|
| plain rounds | 1776, 1776, 9.77 | 1119, 1119, 9.74 |
| rounds with a draft pass | 94, 265, 11.15 | 247, 1016, 6.84 |
| prompt lookup's drafts alone | 96, 219, 9.15 | 39, 125, 6.54 |

Two things make up the 4.5% between exact (101.2) and plain (105.9):

- **The decoder's plain rounds are not chained**: 9.77 ms against the 9.43 of plain
  decoding, whose greedy passes are queued one behind the other on the device
  (`DecodePlan::greedy`). Plain decoding without the chain (`OXINFER_GPU_CHAIN=0`) is 102.0 to
  102.7 tok/s, the same 3.5% lower. Only Inkling-2 has chained plain rounds under a DSpark
  decoder (`Target::decode_greedy_feats`, which also hands back each pass's features for the
  draft); the Qwen and generic graphs do not. That is 2.8% of the exact replies' time, and
  1.9% of the fast ones' (1119 rounds at 0.31 ms).
- **The probes**: draft rounds that lose, which the policy runs to follow the text within 2%
  of the plain steps' time (`spec_cost::probe_due`): 265 tokens at 11.15 ms in place of 9.43,
  2.1%. Prompt lookup's own rounds give 0.3% back.

**The floor.** With the plain rounds chained, exact verification of this draft would sit 1%
to 2% under plain decoding, the probes' share, and not above it, since no round of it wins.
Above it takes an exact pass of 8 tokens in about 35 ms where it takes 47.5 (the M3 table of
`mvk_table_m3` is already the fastest of the variants measured per matrix), or a draft that
is accepted further. The default therefore stays: a DSpark draft's rounds on the fast kernels
on Metal (`spec_cost::fast_verify_for`), `fast_verify=0` for plain decoding's bits at 4% to
5% under plain decoding's speed and 17% under the fast rounds'. Not done here: chained plain
rounds for the Qwen and generic graphs under a DSpark decoder, worth the 2% to 3% above to
both modes.

#### Metal round 4 on the M3 Ultra (December 21)

The same Mac (a live cluster member, idle), `ci` builds under `caffeinate -i`, each pair of
builds or settings alternated three times (the first figure before, the second after). No bits
change: each change keeps every row's sums in the same order.

| | before | after |
|---|---|---|
| Qwen3-8B Q4_K_M, tg128 (`parity_bench`) | 107.7-107.9 | 110.8-111.1 (+3.0%) |
| Inkling-2-Mini AD-Q4_K, tg64 chained (`inkling2_bench -p 0 -n 64 -r 3 --chain`) | 84.6-85.2 | 90.9-92.9 (+7.5%) |
| Qwen4-35B-A3B UD-Q4_K_M, tg128 | 115.8-117.8 | 115.6-117.1 (unchanged) |

- **Large matrices two rows a threadgroup** (`metal::decode::mv_rows`, M3-class GPUs only,
  `OXINFER_MV_ROWS=0` to compare). A plan's one-token matvec ran one row a threadgroup of four
  SIMD-groups; a single matrix (not a gate / up pair) of at least 4096 x 4096 now takes two rows,
  so a lane loads each chunk of x once for both. Q4_K is bound by its unpacking, not by memory,
  and gains most. `decode_mv_bench`, GB/s one row / two rows (four for the heads):

  | | Q4_K | Q5_K | q4 | Q4_0 | Q8_0 | Q6_K |
  |---|---|---|---|---|---|---|
  | 4096 x 4096 | 392 / 415 | 424 / 439 | 358 / 381 | 509 / 514 | 632 / 636 | 573 / 540 |
  | 4096 x 12288 | 480 / 572 | 532 / 596 | 384 / 523 | 625 / 630 | 699 / 714 | 654 / 627 |
  | 12288 x 4096 | 488 / 581 | 537 / 593 | 500 / 572 | 651 / 687 | 726 / 740 | 676 / 652 |
  | 128256 x 4096 | 555 / 726 | 613 / 759 | 564 / 696 | 745 / 787 | 777 / 794 | |

  Q6_K, bf16 and F16 stay at one row (slower with two), and so do gate / up pairs (within 2%
  either way) and rows narrower than 4096 (Qwen4's Q8_0 matrices of 2048 inputs). IQ4_XS takes
  four rows from 48M weights (12288 x 4096: 521 -> 587). Lib test
  `decode_mv_rows_do_not_change_bits`: 1, 2 and 4 rows give the same bits on ten formats in three
  modes; Qwen3-8B's logits of a prompt and 64 greedy steps are byte for byte the same.
- **Inkling's short gate rows on the short-row matvec.** The loop gates' forget / gain matrices
  (2304 rows of 64 inputs, 96 a token) ran the one-row kernel: a threadgroup of 32 threads a row,
  of which two lanes had chunks. They now run `mvs_<fmt>_<L>` (`mv_short`, as the decode plans'
  rows of up to 16 chunks), whose sums are the one-row kernel's. Profile stage time
  (`OXINFER_INKLING_PROFILE`) 23.1 -> 7.4 us a stage, 12.2 -> 11.4 ms a pass. `inkling2_bench
  --exact 2,4,8` after 64 and 200 tokens: 0 logits differ from the one-token passes; a 200-token
  greedy reply is the same text.

Measured and dropped:

- **The routed experts' pair kernel with more rows a threadgroup** (`mvx_<fmt>_pair` with 2 to 8
  rows over 1 to 4 SIMD-groups, `decode_experts_bench` at Qwen4's shapes, `OXINFER_XB_SHAPE=2048,
  512,8`): Q4_K 22.4 -> 20.5 us a layer at best, 1% of a step.
- **Reading the chosen experts' down rows ahead** beside the gate / up kernel (a kernel that
  touches a word of every 128-byte line of the 8 experts' down rows, 8 to 128 threadgroups):
  within the noise after 1024 tokens; 102 -> 121-124 tok/s after 256 tokens with 32 threadgroups
  alone, and nothing with 24, 40 or 48, so not kept.
- **Inkling's expert down rows two row groups a lane** (`_dconv` loading each chunk of the
  activations once for two rows): half the threadgroups, 91 -> 82 tok/s.
- **Qwen4's stages.** A one-token step is 601 stages (`OXINFER_GPU_PLAN_DEBUG=dec`: 15 a layer:
  two hyper-connection reads of three stages, the projections, the Gated DeltaNet convolution and
  rule, the router, its top-k, the experts' pairs, their sums with the shared expert's gate / up,
  the shared expert's down rows). Dropping the barrier before one kind of stage on every layer
  (wrong results, timing only) gained 0-2% each: the top-k before the experts 1.5-2%, the shared
  expert's down rows 0-2%, the convolution's 0-1%, a norm's 0-1.5%; so each fusion of two of
  them would be worth about 1%. Qwen4's decoding also depends on the text: 127-133 tok/s on the
  bench's short prompt (whose greedy reply routes to experts it has just read), 102-110 after 256
  to 1024 tokens of the corpus.

What is left on this GPU:

- **The experts' kernels on the GPUs of M1 to M3** (cold experts, Qwen4's shapes): the gate / up
  pairs at 420-550 GB/s, the down sums at 300-430 (dense matrices of the same size reach 550-650):
  1.4-1.6 ms of a 9.5 ms step after 1024 tokens. Inkling's are the same (`ink_x_Q4_K_rpair` 464
  GB/s, `ink_x_Q5_0_dconv` 304 GB/s, 42% of a pass).
- **Qwen4 prefill** (512 tokens, 253 ms op by op): the routed experts' grouped GEMMs 82 ms (55
  gate / up, 27 down) at 12 TFLOP/s against 21 for the dense GEMMs, the Gated DeltaNet rule 15 ms.
- Inkling's matvecs of 2304 inputs take one SIMD-group a row (as tuned on an M5 Max); four would
  read faster here but add their sums in another order, which the verification kernels follow.

#### Metal round 5 on the M3 Ultra (December 21): routed experts

The same Mac (a live cluster member, idle), `ci` builds under `caffeinate -i`, each pair of builds
alternated three times (the first figure before, `e8912c2`, the second after). No bits change: each
kernel adds the same products in the same order.

| | before | after |
|---|---|---|
| Qwen4-35B-A3B UD-Q4_K_M pp512 / pp2048 (`parity_bench M lookup=0 draft=none mtp=0 pp=512,2048 tg=128`) | 2065-2067 / 2430-2431 | 2138-2143 / 2477-2478 |
| the same, tg128 (medians) | 102.9-104.9 | 104.3-106.2 |
| the same, a one-token step's GPU time (`OXINFER_METAL_TRACE`, median of 396 steps, two rounds) | 9162, 8884 us | 9033, 8701 us |
| Inkling-2-Mini AD-Q4_K pp512 / pp2048 (`inkling2_bench -p 512,2048 -n 0 -r 3`) | 1176-1177 / 1105-1106 | 1209-1210 / 1135-1137 |

- **Grouped GEMM tiles stage their token rows** (`sg_tile_x` in `metal.rs`, GPUs without matrix
  units). The routed experts' tiles of at most 32 tokens (`mmag_<fmt>`, `_s`: four SIMD-groups of
  16 outputs by all the tile's tokens) read the token rows from device memory in each of the
  four SIMD-groups; the threadgroup now copies them to threadgroup memory once a K step, rows 68
  halves apart (64: 708 us, 72: 729, 76 / 80: 727 on the Q4_K row below). `pf_grouped_bench`
  (512 tokens of 8 of 256 experts at random, segments padded to 8 rows: 4984 rows), us, outputs
  compared bit for bit:

  | | Q4_K | Q5_K | Q6_K | IQ4_XS | Q8_0 | Q4_0 |
  |---|---|---|---|---|---|---|
  | 512 x 2048 (gate, up) | 810 / 712 | 844 / 741 | 956 / 862 | 831 / 733 | 887 / 805 | 780 / 685 |
  | 2048 x 512 (down) | 736 / 657 | 755 / 676 | 843 / 775 | 736 / 664 | 798 / 736 | 703 / 628 |

  Qwen4's 512-token step op by op (`OXINFER_PF_PROFILE`): the gate / up GEMMs 55.3 -> 49.4-50.6
  ms, the down GEMMs 27.1 -> 24.7-25.1; the whole step's GPU time 242.7 -> 234.3 ms
  (`OXINFER_METAL_TRACE`). Inkling's prompt passes take the same kernels.
- **The routed experts' gate / up rows over a SIMD-group per round of chunks**
  (`mvx_<fmt>_pairs`, M3-class GPUs, rows of 2 to 4 rounds of 32 chunks: Qwen4's 2048 inputs are
  two). The one-token pair kernel ran a row per threadgroup of 32 lanes, each lane taking its
  chunks in turn; SIMD-group j now computes lane l's chunk 32 j + l and SIMD-group 0 adds each
  lane's rounds from threadgroup memory in `mv_acc`'s order (lib test
  `decode_split_expert_pairs`: `_pair`'s bits for every GGUF format, fused and separate gate / up,
  SiLU and GELU). `decode_experts_bench` at Qwen4's shapes (`OXINFER_XB_SHAPE=2048,512,8
  OXINFER_XB_NE=128`), us a layer: Q4_K 22.4 -> 19.8, Q5_K 23.7 -> 22.6, Q6_K 25.1 -> 24.1.

Measured and dropped:

- **Why the one-token expert kernels stay at 420-550 GB/s**: a fixed cost per dispatch, not the
  memory. Qwen4's Q4_K pair kernel with 256 / 512 / 1024 / 2048 rows an expert: 13.5 / 22.1 /
  34.3 / 57.1 us (each 512 rows more add ~11 us, 820 GB/s; ~11 us remain at none); with 8 experts
  for all 43 layers (in the system cache) 21.4 us against 22.1 cold; a kernel of the same 4096
  threadgroups that reads only the routing and the experts' addresses takes 7.4 us (2048: 5.1,
  8192: 12.7), one that also reads the rows without arithmetic 16.6 us. The sums kernel
  (`_sum16`, Q5_K) takes 15.6 us for 5.8 MB; one of its 256 threadgroups that reads only the
  routing 4.5 us.
- Every chunk of a lane (pair) or all 8 slots (sum) loaded before any product: 50.3 / 64.3 us
  against 22.8 / 15.4 (registers). One row a SIMD-group with 2 to 16 SIMD-groups a threadgroup,
  for the pairs and the sums: within 3% either way. The sums with a SIMD-group per slot (the
  products added in slot order from threadgroup memory: the same bits): 14.8 against 15.4 us
  (Q4_K), no gain on Q5_K; with the slots' activations staged in threadgroup memory: 15.1-19.7
  against 15.1-15.8; two slots an iteration: 15.5-17.9.
- Grouped GEMM variants on the Q4_K 512 x 2048 row above: weights and tokens double buffered (one
  barrier a K step) 1031 us; the next K step's loads into registers before the products 720 (as
  staging alone); 32 outputs a SIMD-group 950-1255; the weights straight into the matrices'
  registers (each lane dequantizing its own pairs of values, no threadgroup copy) 792, 681-744
  with the tokens staged (and 662 against 648 on the down shape): not kept, it needs a partial
  dequantization per format. The dequantization's share: 628 us without it (wrong values) against
  715.
- The token rows staged in 64-token tiles too (the dense GEMMs, the experts' 128-row tiles):
  2-15% slower (`mma_gemm_bench`, Qwen4's dense shapes, Q4_K to Q8_0).
- Inkling's `_rpair` (9 rounds a lane on 2304 Q4_K inputs) with its rounds over 4 SIMD-groups:
  2366-2444 us a pass against 2471-2485, within the runs' spread.

What is left on this GPU:

- **One-token expert kernels**: their fixed cost (Qwen4: ~11 us a pair dispatch, ~8 us a sum one,
  of the ~35 us a layer); only fewer stages remove it (the top-k into the pair kernel, the shared
  expert's down rows beside the routed sums).
- **Qwen4 prefill**: the routed experts' grouped GEMMs 75 ms of the 512-token step (gate / up 50,
  down 25) at ~13 TFLOP/s: 18% of their rows are padding (segments of 8 rows: 4984 rows for 4096
  at 512 tokens), the dequantization ~12% of a tile.

#### Metal round 6 on the M3 Ultra (December 21): fewer stages

The same Mac (a live cluster member, idle), `ci` builds under `caffeinate -i`, each pair of builds
alternated three times (the first figure before, `241d9b4` (round 5), the second after). No bits
change (below).

| | before | after |
|---|---|---|
| Qwen4-35B-A3B UD-Q4_K_M tg128 (`parity_bench M lookup=0 draft=none mtp=0 pp=512,2048 tg=128`, medians) | 104.0-106.2 | 108.5-108.7 |
| the same in one process, configurations alternated run by run (`dec_ab M 128 5`, medians) | 104.3 | 109.3 (+4.8%) |
| a one-token step's GPU time (`OXINFER_METAL_TRACE`, median of 392 steps) | 9091, 9143, 9185 us | 8748, 8747, 8757 us |
| barriers a one-token step (`OXINFER_GPU_PLAN_DEBUG=dec`) | 601 | 521 |
| pp512 / pp2048 | 2140-2143 / 2477-2481 | 2140-2145 / 2475-2477 (unchanged) |

- **Round 5's lower Qwen4 decode rate (102.9-106.2 against round 4's 115.8-117.8) was prompt
  lookup, not a regression.** Round 4's Qwen4 row was measured with `parity_bench`'s defaults
  (prompt lookup on: the greedy reply after the bench's 16-token prompt repeats itself and
  drafts are accepted), round 5's with `lookup=0 draft=none mtp=0`. Both bases, tg128 medians of
  two alternated rounds (`pp=` empty), `7ef771e0~1` (round 4's base) / `e8912c2` (round 5's):

  | options | 7ef771e0~1 | e8912c2 |
  |---|---|---|
  | (defaults) | 118.0, 117.4 | 116.6, 118.4 |
  | `draft=none` | 117.0, 116.5 | 116.4, 117.9 |
  | `lookup=0` | 103.5, 103.2 | 104.6, 104.4 |
  | `lookup=0 draft=none mtp=0` | 103.4, 104.9 | 103.9, 109.0 |

  Running pp512 and pp2048 first changes nothing (e8912c2: 103.3 and 105.1 after them, 103.7 and
  102.8 without), and the Mac was idle (no thermal or performance warning in `pmset -g therm`,
  95% of the memory free). The table rows of round 4 to compare with round 5 and this round are
  thus 103-105 tok/s (`lookup=0`).
- **A MoE block in three stages** (one-token plans, `dec_moe_fuse` in `metal_decode.rs`;
  `OXINFER_DEC_MOE_FUSE=0` for the five, `=route` / `=side` for one of the two changes). A
  block was the router's matvec, its top k, the routed experts' gate / up pairs, their sums
  beside the shared expert's gate / up pair, and the shared expert's down rows; now the router's
  matvec beside the shared pair, the routed pairs beside the shared down rows, the routed sums:
  - the routed pair kernels pick the top k themselves (`mvx_<fmt>_pairr` / `_pairsr`, up to 256
    logits: each SIMD-group takes `dec_topk`'s picks, the largest left, ties to the lower index,
    up to its slot; threadgroup (0, 0) writes the ids and `dec_topk`'s softmax weights for the
    sums). The redundant picks cost less than the stage: 104.3 -> 106.7 tok/s alone (`dec_ab`).
  - the shared expert's down rows run beside the routed pairs, before the sums. Qwen4-Exp's
    routed sums stored and the gated down rows added after them: the down rows now store their
    raw sums and the routed sums do AddGated's arithmetic on them (`MvMode::SumAddGated`). A
    gated value stored first and the sum added to it is not the same: the compiler fuses
    AddGated's divide and add into a multiply-add (logits differed at the first step).
    Qwen3.5's routed experts add after the shared expert, which still adds first.

  Checked: `tests/metal_moe_stages.rs` (tiny Qwen3.5 and Qwen4, bf16 / Q8 / Q4, a prompt
  and 24 greedy steps against `OXINFER_DEC_MOE_FUSE=0`: the logits bit for bit), and Qwen4-35B-A3B
  UD-Q4_K_M's logits of a prompt and 96 greedy steps (`qwen_greedy_dump`) byte for byte the same
  with and without; `qwen4_metal_rows` (one-token steps against batched rows, bit for bit),
  `qwen4_metal`, `gpu_qwen4_reuse`, `metal_families`, the Inkling Metal tests and the `metal` lib
  tests pass. Removing 80 stages saved ~390 us a step, ~4.9 us a stage.

Not done:

- **Qwen4 prefill padding.** The grouped GEMMs' segments are padded to 8 rows (`GPAD`) because
  the tiles' products are 8 x 8 SIMD-group matrices: an expert of 13 rows takes 16 rows of
  products whatever the tile's height, and the last tiles of a segment are already 24- or 8-row
  tiles (`MMAG_T32`). Less padding would need the remainders of up to 7 rows outside the matrix
  products (reading the expert's weights again), so it was not tried.

What is left on this GPU:

- Qwen4's one-token step is 13 stages a Gated DeltaNet layer (the hyper-connection write with the
  next read's norms, the read's two projections, the projections, the convolution, the rule, the
  output projection, the second read and write, the MoE block's three); the convolution into the
  rule would be the next (round 4: 0-1%).

#### Metal round 7: batched rows (December 21)

Batched decode steps (`TextLm::forward_batch`, the server's concurrent requests: each row its
session's one-token step, bit for bit) on the same Mac (a live cluster member, idle), `ci`
builds under `caffeinate -i`, the two builds alternated three times (`839cce69` before), medians.
`rows_bench MODEL.gguf 64 1,2,4,8` (sessions of 137 generated prompt ids, two warm-up steps, the
mean of the next 64), tok/s in all (1 row is a one-token step, the same code in both):

| rows | Qwen3-8B Q4_K_M before | after | Qwen4-35B-A3B UD-Q4_K_M before | after |
|---|---|---|---|---|
| 1 | 105.5 | 106.5 | 108.8 | 108.5 |
| 2 | 106.1 | 122.3 (+15%) | 161.7 | 160.8 |
| 4 | 139.1 | 149.3 (+7%) | 213.4 | 214.6 |
| 8 | 166.3 | 188.9 (+14%) | 252.6 | 263.5 (+4%) |

Where the rows did not amortize: the host is not it (`OXINFER_METAL_TRACE`: an 8-row step
encodes in 0.4-0.9 ms (Qwen3-8B's first steps up to 2.5) while the GPU runs 30.9 ms (Qwen4)
or 46.7 ms (Qwen3-8B), the GPU starting 0.2 ms after the first commit), nor the ops on the
sessions' own caches and states (Qwen3-8B's attention of 8 rows: under 0.03 ms a layer in
`OXINFER_PF_PROFILE`). It is the exact multi-token matvecs, which cost almost as much per token
as the one-token kernels: Qwen3-8B at 2 rows took 18.7 ms against 9.5 for one. Those kernels
had M5 Max choices at 2 tokens, for gate / up pairs, LM heads and rows of 1024-2047 on M3-class
GPUs (`mvk_table_m3` covered single matrices at 3-8 tokens).

- **The batched rows' matvec variants measured on the M3 Ultra** (`mvk_rows_m3` in
  `metal_decode.rs`, 2-8 tokens; `OXINFER_MVK_ROWS_M3=0` for the old ones,
  `=Q8_0,Q6_K` without those formats'). `decode_mvk_bench` over every variant at both models'
  shapes; each variant adds the one-token kernel's products in its order
  (`decode_mvk_matches_single_token`, with the new shapes: every format and mode, bit for bit).
  us before / after:

  | | 2 tokens | 4 tokens | 8 tokens |
  |---|---|---|---|
  | Q6_K 151936 x 4096 (Qwen3-8B's head) | 1166 / 760 | 1590 / 1489 | 6141 / 2960 |
  | Q6_K 1024 x 4096 | 31.5 / 12.5 | 20.9 / 15.7 | 40.2 / 23.1 |
  | Q6_K 4096 x 12288 | 124.5 / 75.0 | | |
  | Q4_K 12288 x 4096 gate / up pair | 135.5 / 125.2 | 277.1 / 233.2 | 514.6 / 460.2 |
  | Q4_K 4096 x 12288 | 117.0 / 82.7 | | |
  | Q4_K 4096 x 4096 | 45.1 / 36.7 | 66.4 / 64.0 | |
  | Q4_K 1024 x 4096 | 16.2 / 11.9 | 24.7 / 16.4 | 32.2 / 24.3 |
  | Q8_0 2048 x 4096 | | | 66.1 / 53.2 |
  | Q8_0 4096 x 2048 (two SIMD-groups a row) | | | 57.5 / 49.3 |
  | Q8_0 256 x 8192 | | 15.2 / 13.1 | 28.3 / 19.3 |
  | Q8_0 2048 x 512 (Qwen4's shared experts' down rows) | | 13.8 / 8.5 | 20.8 / 13.2 |

  Qwen4's Q8_0 rows of 256 x 8192 and 2048 x 512 on two rows at 2 tokens cost its 2-row step 2%
  in `rows_bench` (160.4 -> 157.0 tok/s) though faster alone, so they start at 4 and 3 tokens;
  matrices of fewer than 256 rows keep one row a threadgroup (4 x 8192 at 8 tokens: 12.8 us,
  16.5 on two). Measured on an M3 Ultra only; the M1 and M2 GPUs take the same choices (their
  class).

  Checked: `ROWS_CHECK=1 rows_bench MODEL.gguf 14 2,3,4,5,6,7,8` on both files, 0 of 560 tokens
  differ from each session's one-token steps, largest logit difference 0; `qwen4_metal_rows`,
  `gpu_chain` (`batched_rows_match_one_token_steps` and the others), `metal_moe_stages` and the
  lib tests `decode_mvk_matches_single_token`, `decode_mv_rows_do_not_change_bits` pass.

Measured and dropped:

- **Qwen4's hyper-connection reads and router in one dispatch for all the rows** (a token loop
  of `mvh_*` in one kernel, the same bits; the router's f32 rows on the exact multi-token
  kernels instead of one dispatch a token): 265.4-266.6 tok/s at 8 rows against 263.4-266.3
  without, 160.5-161.0 at 2 against 160.9-163.1 (three alternated runs). `OXINFER_PF_PROFILE` (each op in a command buffer of its
  own) put the per-token reads at 2 ms of an 8-row step; in a step the concurrent encoder already
  overlaps a token's dispatches. That profile overstates small ops in general.

Where per-row cost still does not amortize:

- **The exact multi-token matvecs are bound by their instructions, not by the weights.** Each
  token adds its own products (a float multiply-add per weight, plus the quants unpacked or
  converted again for each token where they are not kept as floats, which takes registers the
  kernels need for more rows a threadgroup). Qwen3-8B's Q4_K gate / up pair (12288 x 4096) takes
  84.7 us for one token in the multi-token kernel and about 54 us for each token more (roughly
  7 instructions a weight and token at ~14 T instructions/s); every token reading the same x row
  (`OXINFER_MVK_SX0=1`) changes it by 7%, so x's loads are not the limit either. An 8-row
  Qwen3-8B step is 42.4 ms, of which the pairs ~16.7 ms, the down projections ~10, the 4096 x
  4096 matrices ~7.1, the head 3.0 (`OXINFER_PF_PROFILE`). The fast verification kernels
  (`fv_*`, `batch_fast`) do the same in 1.4 times a one-token step but round otherwise.
- **Qwen4's routed experts** are read per row: 8 rows choose about 57 distinct experts of 256
  for 64 slots (if at random), so an 8-row step reads ~4.4 GB of experts (5.5 ms at 800 GB/s)
  against 0.6 GB for one token; the profile puts them at ~8 ms.
- **Qwen4's MoE blocks in five stages in the rows plan** (`dec_moe_fuse` is for one-token plans
  only: three stages there): two barriers a MoE layer, ~0.4 ms of a step at any row count by
  round 6's ~4.9 us a stage.

#### Metal round 8: batched rows, fewer stages (December 22)

The same Mac (a live cluster member, idle), `ci` builds under `caffeinate -i`, the two builds
alternated three times (`3a7696da`, round 7, before), medians of `rows_bench MODEL.gguf 64
1,2,4,8`, tok/s in all:

| rows | Qwen3-8B Q4_K_M before | after | Qwen4-35B-A3B UD-Q4_K_M before | after |
|---|---|---|---|---|
| 1 | 105.2 | 105.2 | 109.3 | 108.2 |
| 2 | 122.1 | 123.4 (+1%) | 163.7 | 179.4 (+9.6%) |
| 4 | 148.9 | 148.9 | 214.5 | 233.3 (+8.8%) |
| 8 | 182.7 | 186.9 | 263.7 | 278.4 (+5.6%) |

(1 row is a one-token step, whose plan neither change touches. Qwen3-8B's 8-row runs are
bimodal, ~181 or ~187 in both builds.) Barriers of the 8-row plan (`OXINFER_GPU_PLAN_DEBUG=dec`):
Qwen4 732 -> 511 (its one-token plan has 521), Qwen3-8B 361 -> 289.

- **Qwen4's MoE blocks in three stages in the rows plan** (`dec_moe_fuse` now for exact
  multi-token plans too: batched rows and verification). Each token's routed pairs pick its top
  k (`_pairr` / `_pairsr` a dispatch a token, the logits at the token's row), the shared
  expert's down rows run beside them (the multi-token kernel, storing its raw sums), and every
  token's routed sums in one `_bsum` dispatch do `SumAddGated` with the token's gate (`XB::gstep`:
  the gate's row is not the selection's). The shared pair (one dispatch for all the tokens) is
  encoded before the router's dispatches, which saved ~0.3 ms of an 8-row step's GPU time
  against after them (`OXINFER_METAL_TRACE`, Qwen4 8 rows: 29.3 against 29.6 ms; one-token
  plans: the same either way). Alone, against round 7: 2 rows 161.0 -> 164.8, 4 rows 214.9 ->
  218.2, 8 rows 263.1 -> 265.9 (+1.1-2.4%). Per stage less than a one-token plan saves: round 7's
  ~0.4 ms estimate did not hold at 8 rows, where the top k each threadgroup of the pairs repeats
  grows with the rows (8 rows: the router's top k in a stage of its own 29.55 ms of GPU time a
  step, in the pairs 29.56, with the shared down rows beside the pairs too 29.70, before the
  dispatch order above).
- **Barriers by columns in multi-token decode plans** (`OXINFER_DEC_COLS=0`: as before). A
  multi-token plan took each view as all its token rows, so matvecs into disjoint columns of
  one buffer (Qwen4's Gated DeltaNet projections, 8192 / 4096 / 32 / 32 x 2048; its attention
  layers' query, key and value rows; Qwen3-8B's query, key and value) each took a stage. Every
  op of such a plan covers the same columns of each token row, as prefill plans' ops do, so
  they now place barriers by columns as prefill plans do. Alone, against the MoE change: Qwen4
  2 rows 165.1 -> 178.3, 4 rows 219.0 -> 234.0, 8 rows 265.3 -> 277.6. Qwen3-8B gains at 2
  rows (+1%) but its query, key and value matvecs together cost an 8-row step ~0.45 ms of GPU
  time (41.4 against 41.8 ms; 6 rows +0.09 ms, 5 rows -0.06, 2 rows -0.17), whichever is
  encoded first; Qwen4's Q8_0 projections together gain (8 rows: 28.0 against 28.5 ms with a
  barrier between matvecs of 1024 rows or more).

  Checked: `ROWS_CHECK=1 rows_bench MODEL.gguf 14 2,3,4,5,6,7,8` on both files, 0 of 560
  tokens differ from each session's one-token steps, largest logit difference 0;
  `metal_moe_stages` (now also batched rows of three sessions, fused and not, against their
  one-token steps), `qwen4_metal_rows`, `gpu_chain`, `qwen4_metal`, `gpu_qwen4_reuse`,
  `metal_families`, `gemma_moe_gpu`, `gpu_draft_plain_bits`, `gpu_nemotron_short`, the Inkling
  Metal tests, `metal_glimmer`, `metal_mistral5`, `metal_split_attention`,
  `deepseek41_dspark_metal`, `gpu_gemma_renew`, `metal_products_check` and the `metal` lib
  tests pass.

Measured and dropped (exact multi-token kernels, `decode_mvk_bench`, Q4_K 12288 x 4096 SiLU
pair, us at 2 / 4 / 8 tokens; the plans' kernels, one row reduced token by token, take 125
(half quants) / 234 / 460 (packed quants), the packed one 130 at 2 tokens):

- **Where the time goes.** With the x chunk sums the K-quants' minimums need (`XK::sl`, `sh`)
  left out (wrong results, for the measure) the plans' kernels take 104 / 222 / 420; with the
  packed quants reinterpreted instead of converted to floats at each token, - / 189 / 389.
  The sums and the conversions repeated for every token are thus 9-19% each; the rest is the
  per-token products and reductions themselves.
- **The x sums shared by row groups** (2, 4 or 8 groups of a row each a threadgroup, each group
  computing the sums of some tokens for all, through threadgroup memory): 139-250 / 254-413 /
  490-763.
- **The x sums kept for rows in sequence** (a threadgroup takes 2-8 rows one after the other,
  the first's sums kept in registers): 134-143 / 244-258 / 575-582.
- **The quants unpacked once for several tokens** (the dequantization shared: each piece of 4
  values of the chunk converted once, then multiplied into blocks of 2, 4 or 8 tokens'
  accumulators, each token's sums in the one-token kernel's order): 142 / 269-705 /
  706-2176; for one 4096 x 4096 matrix 57.6 / 109-262 / 279-638 against 54.3 / 66.5 / 139 for
  the one packed row (the plans' kernels: 36.1 / 63.0 / 98.0). The accumulators of several
  tokens take the registers the kernel needs to run many threads (as the float and half kinds
  of the existing kernels: 741-6684 us at 8 tokens), so the exact kernels stay a token at a
  time per chunk.

What is left:

- Qwen3-8B's query, key and value matvecs could keep a barrier between them from about 6 rows,
  which a plan built once for 8 rows can only do at encode time (a barrier that only steps of
  that many rows encode); ~1% of an 8-row step.
- The x sums' share (9-17% of a K-quant pair's time) could come from a pass over each x before
  its matvecs (n_in / 16 floats a token, computed as `xload_k` does: the same bits), one more
  stage a matvec input, or from the norms that write those inputs (not the down projections',
  whose input the pair kernel writes a row per threadgroup).

#### Metal round 9: a barrier between Qwen3-8B's query, key and value rows (December 22)

The first item left above. Multi-token decode plans now encode a conditional barrier
(`MOp::BarrierFrom`) between an attention's query, key and value matvecs (the Linears before a
QkRope) when they are K-quants: steps of 6 rows or more take it, smaller ones run the three in one
stage as before (`OXINFER_DEC_KBAR=N` moves the threshold, 0 drops the barrier). A barrier orders
the dispatches only: the same results (`ROWS_CHECK=1 rows_bench Qwen3-8B-Q4_K_M.gguf 14
6,7,8`: 0 of 336 tokens differ from one-token steps, largest logit difference 0; `gpu_chain`,
`gpu_draft_plain_bits`, `gpu_gemma_ring`, `metal_families`, `metal_moe_stages` and
`qwen4_metal_rows` pass).

Same Mac (a live cluster member, idle), `caffeinate -i rows_bench MODEL.gguf 64 6,7,8`, the
threshold 0 and 6 alternated in one build, tok/s in all, medians of 6 runs each (Qwen3-8B, two
builds of three pairs each) or 3 (the others):

| model | rows | before | after |
|---|---|---|---|
| Qwen3-8B Q4_K_M | 6 | 173.0 | 177.6 (bimodal: 170-178 before, 173.5-178 after) |
| | 7 | 179.2 | 180.8 (+0.9%) |
| | 8 | 183.6 | 185.6 (+1.1%) |
| Qwen3.5-9B Q4_K_M | 6 / 7 / 8 | 145.7 / 146.8 / 148.4 | 145.6 / 146.8 / 148.4 |
| Qwen4-35B-A3B UD-Q4_K_M | 6 / 7 / 8 | 259.2 / 266.9 / 276.1 | 257.9 / 267.0 / 277.2 |
| Llama-3.2-1B Q4_K_M | 6 / 7 / 8 | 798.0 / 808.7 / 848.0 | 798.9 / 816.0 / 853.7 |

Every Qwen3-8B pair was as fast or faster with the barrier; the others within their noise. A first
form with the barrier between any two K-quant matvecs that would share a stage was dropped: it also
split Qwen3.5-9B's Gated DeltaNet projections, 1.2-1.6% slower at 6 to 8 rows (145.7 -> 143.3,
148.3 -> 146.5, every run), Qwen4 0.5% and Llama-3.2-1B ~2% at 8 rows.

The second item (the x sums from a pass before the matvecs) was not attempted: every K-quant
multi-token kernel kind (`mvk_one`, `mvk_part`, `mvk_sweeps`) would read the sums from a new
buffer, against one more stage per matvec input.

#### Metal round 10: Qwen3-30B-A3B in `rows_bench`, the x sums read from memory (December 22)

`rows_bench` printed no rows for Qwen3-30B-A3B (`~/models/Qwen3-30B-A3B-Q4_K_M.gguf` on the
M3 Ultra) because the file does not load: the run stops at the config with `GGUF architecture
"qwen3moe" is not supported` (on stderr, a panic of the bench's `unwrap`). Neither the GGUF
loader nor the configuration knows Qwen3 MoE (`qwen3moe` / `qwen3_moe`), so it has no rows plan to
refuse; not a bench or plan bug. Its numbers need the model added (`gguf.rs`' architecture
table, `QwenConfig::from_json`, and a check of its routed-only MoE against a reference).

The x sums of the K-quant matvecs (the second item left by round 8), bounded before building
it: the kernels' `xload_k` reading each chunk's two sums from a buffer (`float2`, coalesced) in
place of the two sums of 16 values it computes, the pass that would fill the buffer left out
(garbage sums, timings only). `decode_mvk_bench` on the M3 Ultra, the plans' kernels, the two
builds alternated three times, medians, us at 1 / 2 / 4 / 8 tokens (the "one" column: the
one-token kernel):

| Q4_K | one | 2 | 4 | 8 |
|---|---|---|---|---|
| 12288 x 4096 SiLU pair, computed / read | 58.4 / 54.0 | 125.3 / 122.7 | 233.6 / 233.5 | 459.3 / 444.2 |
| 4096 x 4096 | 39.4 / 36.5 (bimodal) | 36.1 / 34.7 | 64.2 / 64.9 | 97.7 / 99.7 |
| 4096 x 12288 | 59.2 / 52.5 | 83.0 / 84.8 | 143.2 / 147.5 | 250.0 / 263.2 |

Q5_K: the pair at 8 tokens 743 -> 664 us, the 4096 x 12288 rows 417 -> 472. In the multi-token
kernels the read sums lose on single matrices and long rows what they gain on the pairs: per
Qwen3-8B Q4_K_M layer at 8 rows about -4 us of ~1,100 before the pass that computes them (one
more stage per matvec input, or the norms writing them for two of the four inputs). Not built.
The one-token kernel gains more (long Q4_K rows -11%, the pair -7%), a lead for one-token steps
if the norms write the sums of the query / key / value and gate / up inputs without a stage of
their own; the attention's and the pair's outputs (the other two inputs) would need one.

#### Metal round 11: the norms write the x sums of one-token steps (December 22)

Round 10's lead, built and measured: in one-token plans, the RMSNorm that feeds Q4_K / Q5_K
matvecs (`dec_rms_norm_xs`) also wrote the two 16-value sums of every chunk of its output, and
those matvecs (`mv_<fmt>_<nr>_<ks>_xs`) read them (a `float2` per chunk) instead of computing
them. The norm took them as an XOR butterfly over the 16 lanes holding a group (lanes 4, 8, 1,
2 apart: `xload_k`'s additions in its order, each partner's the same addition with its operands
swapped), so the sums, the rows and the tokens were the same bits as before (a kernel test of
both formats, every one-token variant, alone and paired; the same token hashes in every run
below). Not landed: no model decodes faster.

The kernels alone (`decode_mvk_bench` with an `xs` column, the plans' variants, M3 Ultra, us,
computed / read): Q4_K 4096 x 4096 39.9 / 36.5, 12288 x 4096 58.6 / 54.7, 4096 x 12288 59.3 /
53.7; Q5_K 4096 x 4096 26.7 / 25.5, 4096 x 12288 66.0 / 61.6. As SiLU pairs (both matrices on one
x) much less: Q4_K 12288 x 4096 81.2 / 79.9, 8192 x 2048 31.3 / 30.2, 8192 x 3072 44.1 / 42.8;
Q5_K 12288 x 4096 92.0 / 92.0. (Round 10's "pair" row was the one-token kernel on a single
12288 x 4096 matrix: the bench's `one` column is never a pair.) The norm with the sums: -0.2
to +0.7 us a dispatch over 6.5-8 us (64 dependent norms of 2048-4096 values, noisy).

Where the sums come free, the gains are small: the norms feed the query / key / value matvecs
(the query 4096 x 4096 the one that gains, beside the key and value matrices in the same stage)
and the gate / up pair; the matrices that gain most alone (the attention output, the down
projection) read the attention's and the pair's outputs, which no norm makes. `dec_ab`, M3
Ultra, 128 tokens, rounds alternated, median tok/s, sums computed / read by every such matvec /
read by the pairs only:

| | rounds | computed | read | pairs only |
|---|---|---|---|---|
| Qwen3-8B Q4_K_M | 8 | 110.6 | 110.1 | 110.2 |
| Qwen3-8B Q4_K_M | 10 | 110.7 | 110.2 | |
| Llama-3.2-3B Q4_K_M | 8 | 209.3 | 208.4 | 208.0 |
| Llama-3.2-1B Q4_K_M | 8 | 443.1 | 436.6 | 440.1 |
| Qwen3.5-9B Q4_K_M | 8 | 104.3 | 103.6 | 104.2 |
| Qwen3-30B-A3B Q4_K_M (attention only: the experts' kernels compute theirs) | 10 | 148.1 | 145.8 | |

The code is on the local branch `metal11-xs-experiment` (switch `OXINFER_DEC_XS`, the kernel
test `decode_norm_xs_matches`, `decode_norm_xs_bench`). What is left of the lead: the attention
output and down projection inputs (4096 x 4096 -3.4 us, 4096 x 12288 -5.6 us alone on Q4_K), whose
sums would need their producers (the attention kernels, the pair kernel's rows spread over
threadgroups) or a stage of their own (a dispatch and a barrier, about what they would save).

#### CPU decode threads on the M3 Ultra (December 2026)

One-token steps run their parallel regions on `pool::decode_threads` threads: all but two of the
pool's from 12 on (tuned on an M5 Max, whose 18 cores are all fast ones). On the M3 Ultra (24
performance and 8 efficiency cores, pool of 32) that was 30, so every region waited for its
shares on the efficiency cores. The default now stops at the performance cores where a minority
of the cores are efficiency cores (Apple's `hw.perflevel0/1`; elsewhere unchanged). Same Mac,
otherwise idle, `parity_bench device=cpu tg=64 lookup=0 draft=none`, best of 2,
`OXINFER_DECODE_THREADS` = 30 (the old default) / 16-24 / 26-28:

| | 30 threads | 16 / 20 / 22 / 24 | 26 / 28 |
|---|---|---|---|
| MiniCPM5-15B-A2.5B Q4_K_M | 93.3, 93.6 | 105.5 / 105.7 / 105.4 / 105.8, 106.0 | 97.0 / 96.6 |
| Qwen3-8B Q4_K_M | 41.2 | 45.4 (24) | |
| Cohere Transcribe 2 decoder (785 tokens, s) | 2.69 | 1.81 (16 and 24) | |

The Cohere Transcribe decoder did not use the decode threads at all before (all 32); it does
now ([cohere-transcribe.md](cohere-transcribe.md)).

#### CPU prefill GEMMs (November 2026)

CPU prefill matmuls (more than `decode_max_tokens` tokens; decoding is unchanged) pick their
kernel with the engine option `prefill_gemm` (`--prefill-gemm`, `OXINFER_PREFILL_GEMM`):

- `auto` (default): `fast` while a language model processes a prompt (`generate::prefill`, the
  DSpark and MTP decoders' prefill, and the pool jobs they start: `kernels::lm_prefill`), i.e.
  llama.cpp's int8 activation rounding, with the SME tiles beside it where present (`int8` on
  aarch64 without SME and on x86-64 with AVX-512 VNNI, `f32` elsewhere); `exact` everywhere else
  (vision and audio towers, diffusion models and their text encoders, embeddings), whose results
  some features rely on (batched Whisper equal to single windows) or amplify (diffusion).
- `exact`: the opt-out: `sme` where the CPU has the Scalable Matrix Extension (Apple M4 and
  later), else `f32`; the same results as the f32 GEMM.
- `sme`: f32 GEMM on the SME tiles. Weights are dequantized to f32 32 rows at a time as before,
  both operands are transposed to `[k][32]` panels through ZA, and each `FMOPA` adds a 16x16
  outer product into one of ZA's four f32 tiles. Every output is the same fused-multiply-add
  chain in input order as the NEON GEMM's, so the logits are bit-identical to `f32` (Llama 3.2
  1B, Qwen3-8B, Qwen3.5-9B BF16; KL 4e-7 on Gemma 4 12B, where some products round
  differently).
- `hybrid`: `sme` on 7/16 of the row blocks and `int8x2` on the cores' NEON units for the rest,
  at the same time. Which kernel computes a block depends on the block only, not on timing.
- `fast`: the same with `int8` on the NEON units (5/16 on SME).
- `int8x2`: int8 `SDOT` GEMM (aarch64). Weight rows are unpacked four at a time into int8 tiles
  interleaved by four values, with their scales per 32 (integer scales per 16, mins per 32); an
  `SDOT` by element multiplies four activation bytes of one token against four rows. The
  activations are an int8 value plus an int8 rounding residual per block of 32 (about 16-bit).
- `int8x3`: the same with a third plane, the rounding of what the second left (each plane's
  step is 1/254 of the one before; December 2026).
- `int8`: the same with the value plane only (the decode kernels' rounding, and llama.cpp's for
  its repacked formats). On aarch64 Linux it is cache-blocked by columns and runs on `SMMLA`
  where the CPU has i8mm, with the same bits (see
  [DGX Spark CPU](#dgx-spark-cpu-november-2026)). Also on x86-64 with AVX-512 VNNI (`vpdpbusd`; see
  [x86-64 CPU prefill](#x86-64-cpu-prefill-november-2026)), where `int8x2` and `int8x3` are
  the same kernel with two and three planes since December 2026 (`hybrid` is `int8x2` there;
  all of them are the f32 GEMM on a CPU without VNNI).
- `f32`: dequantized weights times f32 activations on the NEON / AVX2 FMA GEMM (the previous
  path).

Last-token KL against `f32` after a 2.5k-token raw prompt, and greedy text (64 tokens, two
prompts, `--no-system`) identical to `f32`'s:

| | Llama 3.2 1B Q8_0 | Qwen3-8B Q8_0 | Gemma 4 12B Q8_0 | greedy texts identical |
|---|---|---|---|---|
| `sme` | 0 | 0 | 3.8e-7 | 6 / 6 |
| `hybrid` | 7.5e-7 | 4.6e-7 | 3.7e-6 | 4 / 6 |
| `int8x2` | 2.3e-6 | 7.4e-7 | 1.4e-5 | |
| `fast` | 1.1e-3 | 1.4e-3 | 2.2e-3 | 5 / 6 |
| `int8` | 9.5e-4 | 6.6e-4 | 5.9e-3 | |

The texts that parted did so at near ties after 30-50 tokens; llama.cpp's own CPU prefill has the
same rounding, which is why `fast` became the default for language models' prompts (with
`exact` as the opt-out). GEMM throughput (`examples/gemm_bench.rs`, 4096 x 4096 Q8_0, 512
tokens, M5 Max shared with other jobs): `f32` ~1.4 TFLOP/s on 18 threads, `sme` ~2.4 (1.1-1.3 on
one thread; four threads already saturate the SME units, which the cores of a cluster share),
`int8x2` ~2.1, `int8` ~3.9, `hybrid` ~2.7. On Qwen3-8B Q8_0 pp512 at a light load: `sme` 118-128
tok/s, `hybrid` 127-145, `fast` 216-226, against llama.cpp's 133 / 183 / 219 on 8 / 12 / 16
threads: llama.cpp's repacked int8 kernels keep scaling with free cores while `sme` is bound by
the SME units. Splitting the rows between the SME GEMM and the NEON f32 GEMM (which give the
same bits, so the result would not change) gained ~12% on an idle machine with a fixed share,
nothing under load, and lost with blocks handed out at run time (the slow NEON blocks finish
last), so `auto` keeps the SME GEMM alone.

#### x86-64 CPU kernels (November 2026)

Measured on a Threadripper 9970X (32 cores / 64 threads, AVX-512, 1 MiB of L2 per core, 125 GB)
with an RTX 5080, Linux, while two other sessions ran builds and model jobs on the same machine
(load average 45-75 from them throughout: the absolute numbers are low for this CPU, and only
interleaved runs compare). `membench` read 67-68 GB/s from memory at 12-18 threads under that
load. `examples/parity_bench.rs` as in the matrix above (`lookup=0 draft=none mtp=0`, a warm-up
pass per size, then the median of 3 runs); "before / after" are master `ce587c7` and this
work, the two builds alternated twice (both medians given). llama.cpp is master `225a534`
(2026-11-22, CUDA build): `llama-bench -ngl 0 -t 32 -r 2` for the CPU row, with no CUDA device
visible (`CUDA_VISIBLE_DEVICES=`), since with one it runs the prompt's matmuls on the GPU even
at `-ngl 0` (pp512 534 tok/s), and `-ngl 99 -r 3` for the CUDA row. tok/s:

| model, device | pp512 before | after | llama.cpp | decode before | after | llama.cpp |
|---|---|---|---|---|---|---|
| Qwen3.8-27B UD-Q3_K_XL (unsloth GGUF), CPU, 64 threads | 39.9 / 39.2 | 69.8 / 69.4 | 168 | 2.8 / 2.6 | 4.5 / 4.2 | 4.1 |
| the same, 32 threads (the default now) | | 68.0 / 65.5 / 67.8 | | | 5.0 / 4.7 / 4.9 | |
| Qwen3.5-9B `--quant q4`, CPU, 64 threads | 131 / 132 | 201 / 202 | | 11.4 / 11.3 | 11.2 / 11.3 | |
| Qwen3.5-9B `--quant q8`, CPU, 64 threads | 134 / 137 | 204 / 198 | | 6.7 / 6.7 | 6.8 / 6.5 | |
| Qwen3.5-9B `--quant q4`, CUDA (pp512 / pp2048) | 300 / 251, 300 / 312 | 296 / 248, 306 / 306 | | 108.5 / 105.2 | 105.7 / 103.2 | |
| Qwen3.5-9B `--quant q8`, CUDA (one round) | 317 / 272 | 320 / 298 | | 70.6 | 72.1 | |
| Qwen3.8-27B UD-Q3_K_XL, `device=cuda` (GGUF weights stayed on the CPU then; on the device since: 537 / 31.1, see [CUDA](platforms.md#cuda)) | | 73.8 | 2497 (`-ngl 99`; pp2048 2488) | | 4.3 | 58.1 |

(Decode: 24-64 tokens after a 16-token prompt on the CPU, 128 on CUDA. The "after" columns are
the two kernel changes below, on 64 threads; the zero-filling and the thread default came after
and have their own interleaved figures.) What changed:

- **Prefill GEMM.** The 8-row x 8-token GEMM dequantized 8 whole rows and passed them over every
  token panel, so every 8 rows streamed the whole packed prompt (35 MB at 512 tokens x 17408
  inputs) from L3 or memory: on 64 threads it ran at 1.4-1.5 TFLOP/s on a 5120 x 17408 matrix
  (`examples/gemm_bench.rs`, 512 tokens) and 2.5-2.7 on 17408 x 5120, against ~210 GFLOP/s for
  one thread alone. With AVX-512F (chosen at run time) the GEMM now takes 16 rows x 16 tokens
  per step and walks the columns in blocks of 512 (`gemm_blocked` in `kernels.rs`): a pool job
  of 64 rows x 256 tokens dequantizes 16 rows of one column block (32 KiB, in L1), multiplies
  them with its 16 panels of that block (512 KiB, in L2 for all the job's rows) and keeps its
  partial sums between blocks: 4.0-4.7 TFLOP/s on both shapes. Each output is still one fused
  multiply-add chain over the columns in order, so the logits are bit-identical to the AVX2
  GEMM's (`OXINFER_SIMD=avx2` keeps that one). 16 x 16 tiles over whole rows, without the
  column blocks, gave 1.5-2.0 TFLOP/s: the kernel was not what held the GEMM back. Other block
  sizes were measured and not kept: 256 columns 3.6-3.8, 1024 columns x 128 tokens 2.6, 128-row
  jobs 3.8-3.9, 32-row jobs 3.7-4.0.
- **Grid-table i-quants** (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S: 46% of the weights of the
  27B file above) went through the scalar `decode_i8`; they unpack with AVX2 now (four 8-value
  grid entries, or eight gathered 4-value ones, negated by 32 sign bits in one register), for
  decoding and for the prefill dequantization: 109-139 -> 28-38 ns per 256 weights and token
  on one thread (`examples/kernel_bench.rs`; IQ4_XS 18, Q4_K 26). That alone took the 27B from
  2.7 to 4.1-4.2 tok/s decoding and from 37.9 to 41.1 tok/s at pp512.
- **Zero-filled temporaries.** A layer's outputs for a whole prompt are megabytes each (200 MB
  per layer of the 27B at 641 tokens), every one made with `vec![0f32; n]` and then fully
  written by its matmul; once the allocator reuses freed blocks, that zeroing runs on the
  calling thread alone, about 24 ms per layer whatever the device. `kernels::zeros` fills them
  across the pool (the Qwen-family forward, `qwen.rs`; allocations under 1 MiB as before).
  Interleaved with the build before it, 64 threads, two rounds: Qwen3.5-9B q4 on CUDA pp512
  309 / 317 -> 391 / 397 and pp2048 274 / 285 -> 364 / 368 tok/s; on the CPU pp512 203 / 194 ->
  226 / 206 and pp2048 192 / 189 -> 204 / 192; the 27B GGUF on the CPU pp512 67.5 / 68.8 -> 75.6 / 74.8.
- **Threads.** The pool takes one thread per physical core by default where the logical CPUs are
  SMT siblings (Linux, from sysfs; `--threads` / `threads=` as before). Interleaved, 32 against
  64 threads, three rounds each: the 27B decodes at 5.0 / 4.7 / 4.9 against 4.2 / 4.3 / 4.5
  tok/s, Qwen3.5-9B q4 at 11.9 / 14.0 / 13.9 against 11.5 / 11.9 / 12.1 and q8 at 7.3 / 7.3 / 7.5
  against 6.5 / 6.7 / 6.6. pp512 is level on the 27B (68.0 / 65.5 / 67.8 against 66.6 / 68.2 /
  68.5) and 1-5% lower on the 9B (q4 191 / 198 / 203 against 194 / 202 / 206, q8 191 / 201 / 215
  against 199 / 202 / 226) on this loaded machine, where 64 threads also take a larger share of
  the CPU from the other jobs.

Results are the same: 24 greedy tokens after a 2,600-character prompt fed as one batch
(`examples/qwen_greedy_dump.rs`, the logits of the 25 steps and the tokens compared byte for
byte): the 27B GGUF against the previous build (two prompts), and Qwen3.5-9B q4 and q8 against
the AVX2 GEMM of the same build; then the build with the zero-filling change and 32 threads
against the one before it on 64 (the 27B GGUF and Qwen3.5-9B q4 on the CPU, Qwen3.5-9B q4 on
CUDA). The thread count does not enter any result.

Where the time goes now (`--profile`, 27B GGUF on the CPU, 641-token prompt then 24 tokens, 64
threads):

- Prefill, 15.0 ms per token before the zero-filling change: matmuls 73% (the GEMM, at 55-65%
  of what 32 cores' FMA units give alone: 32 x ~210 GFLOP/s), attention and the Gated DeltaNet
  recurrence 9%, elementwise and norms 3%, 16% outside the timers, which was the zero-filling
  above. Running malloc with huge pages (`glibc.malloc.hugetlb=1`) or without returning freed
  blocks to the system had changed nothing (Qwen3.5-9B q4 pp512 196-204, pp2048 188-195 tok/s
  in every variant): the cost was the fill itself, not the page faults.
- Decode, 229 ms per token: matmuls 89%, streaming 12.2 GB per token at 60 GB/s of the 67-68 the
  machine gave; the Gated DeltaNet states and attention 8% (48 states of 3.1 MB read and written
  twice per token); the LM head 5%. Qwen3.5-9B decodes at the same wall: q4 5.6 GB x 11.3 and
  q8 9.6 GB x 6.7 are both 63-64 GB/s. So CPU decoding here is bound by memory bandwidth, and
  equal to llama.cpp's on the same file (4.1 tok/s).

Where oxinfer is still behind on this machine:

- **CPU prefill against llama.cpp** (closed since, see
  [x86-64 CPU prefill](#x86-64-cpu-prefill-november-2026); as measured in this pass: 0.42x on
  the 27B GGUF, 70 against 168 tok/s). llama.cpp
  multiplies int8 activations with the quantized weights (AVX-512 VNNI, 64 products per
  instruction against 16 for an FMA), which is `prefill_gemm=fast`'s rounding; oxinfer has that
  GEMM on aarch64 only, and on x86-64 `fast` is the f32 GEMM, whose ceiling (32 cores x 64
  FLOP per cycle) is about where llama.cpp already is. An int8 GEMM for x86-64 changes the
  logits by the rounding documented under [CPU prefill GEMMs](#cpu-prefill-gemms-november-2026),
  so it was left out of this exact pass.
- **CUDA with GGUF weights.** When this was measured the CUDA backend had no kernels for the
  GGUF block formats, so `--device cuda` ran a GGUF file on the CPU: 74 tok/s at pp512 and 4.3
  decoding on the 27B, against llama.cpp's 2497 and 58.1 with every layer on the GPU (12.2 GiB
  of the card's 16). GGUF weights now decode and prefill on the device (537 tok/s at pp512,
  31.1 decoding, against 2488 and 58.1 the same day; every block format but the ternary
  and 1-bit ones): [CUDA](platforms.md#cuda) has the table, the agreement with the CPU path and
  where the remaining time goes (the prefill GEMM, at 22-38 TFLOP/s).
- **CUDA prefill** (safetensors weights; no GGUF of the 9B on disk for llama.cpp). `--profile`,
  Qwen3.5-9B q4, 641-token prompt, 2.48 s before the zero-filling change: the GEMM kernels
  0.57 s (128 launches), the host-device copies of their activations 0.61 s (copy-in 0.22,
  copy-out 0.38, pageable memory), attention and the Gated DeltaNet on the CPU 0.39 s, 0.79 s
  outside the timers (the zero-filling). The layers still run op by op with a host round trip
  per group of matmuls, as Metal's prefill did before its whole-pass plans. CUDA decoding (108
  tok/s q4, 71-72 q8) is one plan per token and was not touched. (Since: bf16 weights take
  whole-pass plans, [RTX 5080, CUDA](#rtx-5080-cuda-november-2026); `--quant` weights still run
  op by op.)
- **Decode kernels**: bound by memory bandwidth here, so nothing was gained there beyond the
  i-quant unpackers; the Gated DeltaNet update (two passes over each state per token, 8% of
  the 27B's decode) could read its states once less.

#### CPU round 3 (November 2026)

Three changes to CPU prompt processing (`device=cpu`), all inside `fast` (the default for
language models' prompts) except the attention, which applies in every mode:

- **Mixture-of-experts experts on the int8 GEMM.** The grouped matmuls of routed experts
  (`matmul_quant_grouped`) ran on the SME units alone, which saturate with a few threads. Under
  `fast` they now run the int8 SDOT GEMM on every core, skipping each expert segment's zero
  padding rows (`OXINFER_GROUPED_SME_SHARE=N` puts N/16 of the blocks back on SME; any share
  measured slower: 0 335, 4 285, 16 159 tok/s). `hybrid` keeps 7/16 on SME.
- **Qwen-family prompt attention as GEMMs.** Qwen3, Llama 3, Orpheus and the attention layers of
  Qwen3.5 attended over a prompt chunk with the per-(token, head) loop of decoding: at 2.3k
  tokens that was 44% of a Qwen3-8B prefill (5.2 of 11.7 ms per token). Chunks of 32 or more
  tokens now take `attention_prefill` (Gemma's already did): score and value GEMMs per block of
  queries and KV head. Each KV head's keys and transposed values are copied once per call into
  buffers reused by all query blocks (the old code built them per block, through freshly
  allocated vectors whose page faults cost as much as the GEMMs), and the softmax's
  exponentials run in their own vectorized loop (same bits). Verification passes (16 tokens or
  fewer) are unchanged, so exact speculative decoding still equals plain decoding. On x86-64
  with the AVX2 kernels the Qwen-family forward keeps the loop, which measured faster there
  (see [x86-64 CPU prefill](#x86-64-cpu-prefill-november-2026)).
- **MXFP8 scales in place** (CPU only): FP8 E4M3 matrices with E8M0 block exponents (the
  Inkling-2 MXFP8 experts, `fp8_matrix` checkpoints) borrow the exponent bytes from the mapped
  file and decode `2^(e - 127)` from the bits as they dequantize, instead of an f32 copy made at
  load: a quarter of the memory (Inkling-2-Small-MXFP8: ~18 GB of mapped bytes instead of ~73 GB
  of f32 copies). Bit-identical to the expansion (`ggml::e8m0_tests`). The Metal expert kernels
  now read the bytes too ([CPU decode round 4](#cpu-decode-round-4-november-2026)); under CUDA
  and Vulkan the expansion stays, because their MXFP8 kernels read f32 scales.

Correctness: Qwen3-8B Q8_0, last-token KL after a 2.8k-token raw prompt: `exact` before / after
9.1e-8 (the attention's summation order), `fast` before / after 8.8e-4 (fast against exact:
5.9e-4 before, 8.7e-4 after); greedy 64-token continuations of two raw prompts: the prose one
identical in all four runs, the code one flips one near-tie (`usize` / `u32`) between
binaries in each mode. Gemma 4 26B-A4B Q4_0 (whose routing amplifies any rounding): KL against
`exact` 3.3e-3 with the int8 experts, 1.1e-2 with the previous SME experts; top-1 unchanged.

Throughput, M5 Max shared with other agents' builds and GPU jobs (load averages in brackets:
the 30-70 runs are interleaved llama.cpp / this branch / the previous master `ab2da10`, best of
3, and say more about relative speed than absolute), tok/s:

| model | llama.cpp 12 thr | 16 thr | oxinfer before | after |
|---|---|---|---|---|
| 26B-A4B Q4_0 pp512 [7-15] | 240 | 274 | 180 | 357-373 |
| 26B-A4B Q4_0 pp512 / pp2048 [38] | 241 / 203 | 73 / 74 | 111 / 149 | 194 / 219 |
| Qwen3-8B Q8_0 pp512 / pp2048 [38] | 187 / 134 | 78 / 50 | 132 / 92 | 153 / 147 |
| Qwen3-8B Q4_K_M pp512 / pp2048 [38-68] | 83 / 56 | 38 / 36 | 89 / 65 | 87 / 92 |
| Llama 3.2 1B Q4_K_M pp512 / pp2048 [60] | 481 / 270 | 79 / 56 | 595 / 282 | 527 / 375 |
| Llama 3.2 1B Q8_0 pp512 / pp2048 [60] | 232 / 397 | 101 / 115 | 619 / 335 | 592 / 740 |
| Gemma 4 12B Q8_0 pp512 / pp2048 [48] | 49 / 44 | 19 / 34 | 96 / 57 | 70 / 58 |
| Gemma 4 12B Q8_0 pp512, two more rounds [18-28] | | | 113 / 115 | 125 / 101 |
| Orpheus 3B Q4_K_M pp512 / pp2048 [19-48] | 71 / 131 | 80 / 79 | 339 / 201 | 405 / 344 |
| Qwen3-8B Q8_0, 2.3k-token CLI prompt [8-11], ms per token | | | 11.7 (attention 5.2) | 7.1 (attention 1.7) |

The MTP prefill overhead of the GPU (18-20%) does not exist on the CPU: Qwen3.5-9B (`quant=q8`)
pp512 / pp2048 with its MTP layer against `mtp=0`, three interleaved rounds: 158 / 142 vs 172 /
154, 163 / 148 vs 158 / 150, 171 / 156 vs 151 / 151 (the layer is ~3% of the compute).

Decode (tg128, best thread count of each, interleaved, load 6-30): Qwen3-8B Q8_0 31.6 vs
llama.cpp 31.4 (10 threads), Q4_K_M 42.1 vs 41.8; Gemma 4 12B Q8_0 17.3 vs 17.6; 26B-A4B 61.5 vs
58.5; Orpheus 86.8 vs 63.6; Llama 3.2 1B Q4_K_M 213.9 vs 175.8; Llama 3.2 1B Q8_0 174.7 vs 186-192
(the one gap). On one thread llama.cpp is ahead (Qwen3-8B Q4_K_M 8.2 vs 6.7, Q8_0 9.2 vs 8.4):
its repacked kernels need fewer instructions per weight. `examples/matvec_bench` measured where
the Q8_0 decode time goes:

- one core streams 91 GB/s of plain reads, the Q8_0 kernel 67 GB/s (about 48 instructions per 4
  blocks: compute-bound), a prototype of llama.cpp's 4-row interleaved `Q8_0_4x8` layout 80 GB/s;
  at 8-18 threads both kernels land at 210-230 GB/s, so the repack (a second copy of the weights,
  and every kernel taught the layout) would not move multi-threaded decode;
- two rows per call sharing the activation loads, software prefetch at 0.5-8 KB ahead, and
  other row-block sizes (1-32 blocks per thread, 16-512 KB) measured no better;
- plain streaming in 128 KB blocks loses ~15% against 0.25-0.5 MB blocks, but the matvec did not
  follow that trend within the noise;
- running decode attention as one parallel region instead of three at short contexts was within
  noise.

The int8 prefill kernel already issues at the SDOT rate (~340 GOP/s on one core); SMMLA
(i8mm) issues at half that rate for twice the multiply-adds, so llama.cpp's SMMLA kernels are no
faster per core. SME's int8 outer products (SMOPA) would be ~2x the SME f32 rate, but applying a
per-block scale needs the int32 tiles read out every 32 values, which costs more than it gains.

#### CPU prefill round 4 (November 2026)

Measured again first: the llama.cpp table above predates [CPU round 3](#cpu-round-3-november-2026),
which had already put Gemma 4 26B-A4B ahead (the 160 / 145 there was the SME-only experts). What
was left behind llama.cpp's best thread count were the dense models' prompts, and the attention
of long ones: a profile of Llama 3.2 1B Q8_0 at 2k tokens had attention at 0.4 of 1.1 ms per
token. Two changes (`c9a1266`):

- **Prompt attention on the NEON units of every core** (`attn_prefill.rs`, aarch64). The score and
  value GEMMs of `attention_prefill` ran on the f32 prefill GEMM, so with SME every thread queued
  on the few shared SME units with an inner dimension of 64-256, where the panel packing cost
  about what the products did, in four parallel regions per block of 256 queries and KV head.
  Now one region takes a task per KV head and tile of about 32 query rows: 4 x 16 register tiles
  for the scores against keys transposed once per call into tiles of 16 (each tile passing every
  group of rows while it is in L1), the same softmax, then 4 x 16 tiles of values read from the
  cache by blocks of 128 keys (partial sums kept in the output between blocks). A tile only
  passes the keys its rows see. Every score is the GEMM's fused multiply-add chain over the head
  dimension from zero and every output its chain over the keys, so the results are
  bit-identical (`neon_prefill_attention_matches_gemms`: windows, image spans, head sizes with a
  tail of columns). 256 queries after 1792 keys, 18 threads: 0.91 against 0.53 TFLOP/s at 64
  dimensions (32 heads, 8 KV heads), 1.03 against 0.81 at 128, 1.02 against 0.95 at 256 (16 / 8
  heads), 1.02 against 0.49 at 128 after 256 keys; at 512 dimensions (16 / 2 heads) the SME GEMM
  stays ahead (1.51 against 1.19), so with SME heads wider than 256 keep it.
  `OXINFER_ATTN_PREFILL_GEMM=1` selects the GEMMs.
- **CPU prefill chunks of 512 tokens** (`generate::CPU_PREFILL_CHUNK`, the CLI's and the
  engine's default without a GPU backend) instead of 256: each matmul's rows are unpacked once
  per chunk, a mixture of experts' experts get twice the tokens, and there are half the parallel
  regions. 1024 measured no faster (Llama 1B 1616 / 1380 against 1607 / 1357; Qwen3-8B 241 / 216
  against 239 / 218). `exact` gives the same bits at any chunk size.

Interleaved `parity_bench device=cpu` against the previous master (`e9de36f`) and `llama-bench
-ngl 0 -dev none -r 3` (llama.cpp `de30697`), tok/s pp512 / pp2048, best of two runs each in the
order llama.cpp 16, before, after, llama.cpp 12, after, before, at load averages 20-23 from other
agents. llama.cpp at 16 threads suffers most from the load, so its best runs of the day (and of
the table above, in brackets) are given too:

| model | llama.cpp 12 thr | 16 thr | 16 thr, best seen | before | after |
|---|---|---|---|---|---|
| Llama-3.2-1B Q8_0 | 1344 / 1098 | 1539 / 1245 | 1680 / 1372 | 1320 / 1084 | 1599 / 1288 |
| Qwen3-8B Q8_0 | 191 / 149 | 224 / 148 | 248 / 215 | 212 / 194 | 231 / 203 |
| Gemma 4 12B Q8_0 | 119 / 101 | 132 / 76 | (151 / 128) | 136 / 133 | 152 / 136 |
| Qwen3-14B Q8_0 | 93 / 81 | 111 / 100 | 115 / 108 | 131 / 121 | 133 / 126 |
| Gemma 4 26B-A4B Q4_0 | 248 / 217 | 314 / 266 | 327 / 267 (348 / 267) | 411 / 346 | 462 / 389 |

On a nearly idle machine (load 1-3) the CLI prefilled Llama 1B at 1698 tok/s over 467 tokens and
1509 over 2073, Qwen3-8B at 275 over 474.

(The 26B-A4B's after column also has the MoE router and expert regions of the CPU decode work
merged in between, `5102bc1` / `e2c2e59`.) Separately, A/B within one binary, three rounds each:
the attention alone moved Llama 1B 1150 / 953 -> 1300 / 1090, Qwen3-8B 206 / 187 -> 221 / 205,
Gemma 4 12B 154 / 145 -> 155 / 142 at 256-token chunks; chunks of 512 then 1300 / 1090 ->
1385 / 1144, 221 / 205 -> 241 / 217, 154 / 142 -> 162 / 148. Qwen3-14B moved within the noise
(124-130 / 114-123 in every configuration).

Measured and not kept:

- Rows per job and token splits of the dense int8 GEMM on Apple (jobs of 128 tokens: Llama 1B
  1477 / 1259 against 1607 / 1357; 32-row jobs the same as the default), and its Linux column
  blocking (`OXINFER_I8_KB=512`: within the noise).
- More of the dense rows on SME in `fast` (`OXINFER_SME_SHARE` 7: the same as 5, 9: 0.75x), and
  keeping the NEON threads off the SME queue: within the noise. SME's machine-wide f32 rate
  stops at 2.0-2.4 TFLOP/s from three threads (1.5 at two, 1.0 at one on 2048 x 2048), where the
  int8 GEMM gives 3.3 TOP/s on 18 threads. At a lighter load (`gemm_bench`, Q8_0, 512 tokens,
  18 threads) `fast` gave 4.1-5.3 TOP/s against `int8`'s 4.0-4.9 over Llama 1B's and Qwen3-8B's
  shapes: the SME tiles add at most 8%, nothing for inner dimensions of 8192 and more; shares of
  0, 3, 5 and 7 sixteenths put 5 ahead or level everywhere.
- The SME blocks of `fast` in half precision (operands rounded to f16 with power-of-two scales,
  widening `FMOPA`s of two inputs each, so the operands of a tile are half the bytes): 0.77-0.82
  against 1.23-1.32 TFLOP/s for the f32 SME GEMM on one thread. The f32 kernel alone reaches 2.15
  TFLOP/s with its panels in cache and 1.1-1.5 streaming the activation tiles; the widening
  instruction does twice the products at half the rate, so halving the bytes gains nothing.
- Query tiles of 16 or 64 rows instead of 32 in the NEON prompt attention, value blocks of 64 or
  256 keys instead of 128: within 5%, none ahead everywhere.

#### CPU decode round 4 (November 2026)

The last CPU decode gap, Llama 3.2 1B Q8_0, profiled per parallel region (a timestamped trace of
every `pool::run` and of marks between them, one token at 18 threads, medians over 60 tokens; not
kept in the tree). Of ~6.4 ms a token, 5.8 ms were in parallel regions: per layer gate + up 154
us, down 78, query / key / value 31, output 21, attention 15-24; the LM head 1.19 ms. The rest
was serial work on the calling thread between regions, ~450 us a token:

- 77 us between tokens, almost all of it `sampler::argmax`, a compare and branch per logit over
  the 128k vocabulary, and 14 us zero-filling the logits on one thread;
- 3-7 us before each matmul: the residual add and RMSNorm (its sum of squares is one serial
  chain, kept for the bits), and the activations' quantization, whose exact block sums
  (`fsums` / `hsums`, for the formats with mins) were three scalar left-to-right sums per block
  (4.7 us for the 8192-wide down projection's input);
- 3.4 us of query / key preparation before the attention, whose shared-row kernel ran three
  parallel regions for a few hundred keys.

Kept (all bit-identical; greedy outputs of Llama 3.2 1B Q8_0 and Q4_K_M, Qwen3-8B Q8_0 and
Gemma 4 12B Q8_0 unchanged against the previous build):

- **Few-token attention per head up to 1024 keys** (`model::SHARED_MIN_KEYS`): one region of one
  task per query head instead of `attn::attend_shared`'s three (1.4-1.8x faster at 64-1024
  keys: 64 keys 6 against 11 us, 512 keys 22 against 30, the shared kernel ahead from about
  4096 keys); in decode 15 us against 24 a call.
- **Activation sums on NEON**: four blocks a vector, one per lane, each still a left-to-right sum
  from -0.0 (`quant::act_sum_tests`).
- **NEON argmax** (`sampler::argmax_matches_scalar`: first index on ties, NaNs never chosen) and
  the logits zeroed across the pool (`kernels::zeros_from`): 77 us between tokens down to 34.

Measured and dropped, with the same trace or interleaved runs:

- software prefetch in the Q8_0 kernel (0.5-16 KB ahead, L1 / L2 / streaming hints): within the
  noise; a leaner Q8_0 loop (multi-register loads, scales gathered by lane: ~25% fewer
  instructions, same bits): no faster at 12-18 threads; a timing probe of llama.cpp's 4-row
  interleaved layout: 21% faster on one core (55 against 67 us for 2048 x 2048), level at 18
  threads, as round 3 found;
- decreasing ("guided") block sizes toward the end of each region: 3.5-4% slower a token (tokens
  alternating between the two schedules in one process, so drift cancels: 1% between two
  identical schedules); 1, 2, 4 or 16 blocks per thread instead of 8: within 1%, 16 3% slower;
- idle workers prefetching the first 256 KB-4 MB of the matmul that followed last time while the
  calling thread runs the serial work in between: 2-3% slower;
- longer spinning before a worker yields (65536 or 10^6 spins instead of 4096, ~32 us): 15-70%
  slower on the shared machine (the spinning threads take the cores the calling thread needs);
- quantizing a one-token matmul's activations in the region's first tasks (the matmul tasks
  waiting on them) instead of on the calling thread: within the noise.

The kernels are not the limit: a replay of one decode step's matmuls alone (a `matvec_bench`
variant, not kept: same shapes, same order, 18 threads) takes 4.7-5.3 ms at its best and the same per-region medians as
in the model (gate + up 157-163 us, down 79-83), and plain streaming of the same sizes in the
same blocks reads 250-280 GB/s against the kernel's ~225 in place. In some windows the replay's
best tenth of passes ran ~15% faster (gate + up 127 against 149 us) when each matmul followed
the last within 2 us, and never when a 5-20 us pause separated them; the effect came and went
with the other jobs on the machine and was not reproduced on demand.

Decode tg128 (`parity_bench`, best of each run's 3; interleaved rounds of llama.cpp, the
previous build `a3284a2` and this one; llama.cpp's mean ± deviation of 3 at its best thread
count; load averages in brackets), tok/s:

| model | llama.cpp | before | after (18 threads) | after, 12 threads |
|---|---|---|---|---|
| Llama 3.2 1B Q8_0, 5 rounds [4-14] | 168-183 (12 thr) | 156.0-161.5 | 158.9-170.3 | 157.0-168.4 |
| Llama 3.2 1B Q4_K_M, 5 rounds [4-14] | 205-218 (12) | 210.2-224.5 | 223.5-231.2 | |
| Qwen3-8B Q8_0, 3 rounds [12-18] | 29.3-33.4 (10) | 30.4-30.9 | 30.9-31.3 | |
| Gemma 4 12B Q8_0, 3 rounds [8-19] | 18.0-18.2 (10) | 18.8-19.8 | 18.7-19.0 | |

Llama 3.2 1B Q8_0 stays the one gap, now ~7% (best against best 170.3 against 183.1; it was
12%). In one quiet window (load 2.6-9) a no-LTO build of this tree, with the read-ahead above
switched off, ran 176-188 tok/s; llama.cpp measured 174-183 a few minutes later and the release
build 157-165, so on this shared machine (other agents' builds and GPU jobs, which also take
memory bandwidth) a run's speed moved by 10% between minutes, more than the changes measured.
The other models are level or ahead, as before.

**MXFP8 byte scales on Metal.** The Metal expert kernels of Inkling-2 (`src/metal_inkling.metal`,
the decode path's `ink_x_*`; `src/metal_inkling_pf.metal`, the prefill's grouped matrix-unit
GEMMs `mmag_*`) have a byte-scale MXFP8 format, `mxf8b`, beside the f32-scale `mxf8`: its loader
decodes `2^(e - 127)` from the E8M0 bits as the CPU does (0: 2^-127, 255: NaN) and multiplies as
the f32 one does, so both give the same floats. With Metal active MXFP8 matrices now keep their
exponent bytes mapped from the file (`ggml::e8m0_in_place`); CUDA and Vulkan keep the f32
expansion, as does `OXINFER_MXFP8_SCALES=f32` (comparisons). The Metal backend's other paths
take no MXFP8 matrix with runs of 32 (the dense FP8 kernels want 128 x 128 blocks), so those fall
back to the CPU as before. `metal::inkling::mxf8_tests` runs the decode kernel (`_gsum`, 5
tokens) and the prefill GEMMs (150 and 37 rows of two experts: every tile size) both ways on
random E4M3 values and exponents (zero included) and finds the outputs bit-identical.

On `thinkingmachines/Inkling-2-Mini`, whose layers 20-23 have MXFP8 experts (4.1 GB of E4M3
values, 127 MB of exponent bytes, 510 MB as f32), on Metal (CLI, 672-token prompt, 128 tokens):

| scales, 3 interleaved rounds [5-7] | prefill tok/s | decode tok/s | peak footprint | max RSS |
|---|---|---|---|---|
| E8M0 bytes, mapped (now) | 1430-1436 | 63.0-64.3 | 21.32 GB | 32.68 GB |
| f32 expansion (`OXINFER_MXFP8_SCALES=f32`, before) | 1418-1427 | 63.6-64.2 | 21.70 GB | 33.18 GB |

The same speed, 375 MB less memory of the process's own (the f32 copies), and the same greedy
output in all six runs. On Inkling-2-Small-MXFP8 (48 MXFP8 layers) the same change keeps ~18 GB
of exponent bytes mapped instead of ~73 GB of f32 copies, with Metal active as on the CPU.

#### CPU decode round 5 (November 2026)

Llama 3.2 1B Q8_0 again, with a trace of every region's tasks (which thread ran which task,
when; not kept) and `examples/decode_ab.rs`, which times decode steps under several settings in
one process, switching settings every token (every 64 when they change the thread count, so
that the threads left out have parked) and restarting from the prompt every 128 tokens, as
tg128 does. Same-process alternation was the only way to see effects of a few percent: the
machine's speed moved by 10-20% between minutes (per-step medians of 5.3 to 6.7 ms for the same
build), and llama.cpp's own runs by as much.

Where a token goes, 18 threads, in a quiet window (load 2-3): the 1.31 GB of weights a token
(64.6 MB a layer, 279 MB of LM head) in 4.7-5.4 ms inside regions and ~0.3 ms between them.
Inside the regions the threads were busy 85-92% of the time: the workers start a region 0.8-1.2
us after it is published, the calling thread then waits 3-9 us at its end for the last tasks
(half a task of 8-17 us, more for the LM head's ~2 MB, 130 us tasks), and about one worker in
six regions does not take part at all (its core is busy elsewhere). Every thread ran its tasks
at about the same speed (0.92-1.00x the median task): this M5 Max has 6 "super" and 12
"performance" cores and no efficiency cores, and the work-claiming pool spreads the tasks
evenly; the `Background` QoS, the only way to place threads, halves a thread's kernel speed
(36 against 68 GB/s). Bandwidth (`matvec_bench`): plain reads stream 262-287 GB/s at 10-18
threads (238 at 6), the Q8_0 kernel alone 220-231 GB/s at 6-18 threads in most windows and
260-280 in quiet ones, the regions of a decode step 243-279 GB/s, the whole step 240-257 GB/s,
which is what llama.cpp's 183-196 tok/s amounts to as well.

Regions per token, Llama 3.2 1B (`pool::regions()`): 98 before (per layer the query / key /
value matmuls, the attention, the output projection, gate and up, the SiLU, the down
projection; then the logits' zero-fill and the LM head), 82 after (the SiLU's region gone into
gate and up's). The query, key and value projections were already one region (`linear_multi`);
the RMSNorms stay on the calling thread, their sum of squares a 2048-long serial chain (~1.4 us,
33 a token) kept for the bits.

Kept:

- **Gated MLP in one region** (`kernels::matmul_quant_glu`): each task takes the same rows of
  gate and up (whole blocks of 32), applies SiLU or GELU to them and quantizes them into the
  down projection's int8 input, instead of a region for gate and up, a region for the
  activation and the down projection's 8192-wide quantization on the calling thread.
  Bit-identical (`kernels::tests::glu_matches_separate_steps_bitwise`; `OXINFER_DECODE_GLU=0`
  for the old steps), for Llama / Qwen / Orpheus and Gemma's dense MLP. Gaps between regions
  389 to 311 us a token; in one process, alternating, the median step 0.7% faster (5.848 to
  5.806 ms over 1500 steps each) in a quiet window, 2.4% in a loaded one.
- **Pool synchronization**: each worker announces itself in a region on a flag on its own cache
  line, instead of incrementing and decrementing one shared counter (17 read-modify-writes
  queued on one line a region), and the claim counter and the waiting workers' generation have
  lines of their own: workers start 0.73-0.94 us after a region is published instead of
  0.83-1.0; 0.5-0.9% a step (three alternating runs, one at -0.1%).
- **Decode steps on all but two threads** from 12 threads on (`pool::decode_scope` around the
  steps of `generate::decode`; `OXINFER_DECODE_THREADS=N` sets the count, prompts keep every
  thread): the two workers left out park, leaving cores to the rest of the system instead of
  one of 18 threads losing its core in the middle of a region. 16 against 18 threads: in five
  one-process runs -1.4%, +0.2%, +0.9%, +2.4% and +4.9% a step; in two sets of four interleaved
  tg128 rounds +4.1% and +0.3% on average (single rounds from -2.6% to +6.7%). Which count is
  fastest moves with the load: 16 in quiet windows, 12-14 in the busiest (where 18 lost 7%), 8
  always slower (147 against 159 tok/s).

Measured and dropped:

- splitting a region's last blocks in four, so that the last tasks claimed are short: the
  calling thread's wait at the end of the gated MLP's region fell from 9.3 to 6.4 us, but steps
  were 1.0-1.4% slower;
- blocks of at most 512 KB in decode regions (the LM head's are ~2 MB): from -0.5% to +0.6%
  in four comparisons (+4-5% in one, not reproduced);
- choosing the decode thread count among 12-18 by measured step times (a few steps on each in
  turn, then the fastest for 500 steps): the choice followed the noise (16, 18, 18, 12 in four
  explorations of one run) and tg128 was no faster than the fixed 16 (157-169 against 162-173
  tok/s);
- the argmax fused into the LM head: after round 4's NEON argmax a token's argmax and the
  logits' zero-fill take a few microseconds, under 0.2% of a step, not worth carrying the
  greedy case through the model interface.

Not tried: llama.cpp's 4-row interleaved layout again. Its 21% faster single-core kernel did not
help at 18 threads (rounds 3 and 4), where the step streams as fast as plain reads in quiet
windows, but it is what lets llama.cpp run 8 threads: on 8 threads oxinfer decodes 147 tok/s
against 159 on 12-14, while llama.cpp's 8 threads held 186-189 tok/s through load averages of
12-16 that cost oxinfer's 18 threads 10%. It would take either a second copy of the weights or
every kernel (prompt GEMMs included) taught the interleaved layout.

Decode tg128 (`parity_bench`, best of 3 of each run; rounds interleave llama.cpp, master
`422ea32` and this branch; llama.cpp's mean of 3 at 8 and 12 threads, or 10 for the larger
models; load averages in brackets), tok/s:

| model | llama.cpp 8 thr | 12 thr | before | after |
|---|---|---|---|---|
| Llama 3.2 1B Q8_0, round 1 [5] | 185.2 | 177.6 | 161.3 | 167.8 |
| round 2 [8] | 158.6 | 168.2 | 158.7 | 161.0 |
| round 3 [10] | 156.6 | 182.9 | 158.4 | 166.9 |
| round 4 [11] | 156.1 | 179.9 | 159.7 | 175.4 |
| Llama 3.2 1B Q4_K_M, 2 rounds [12] | 190.1 / 196.9 | 220.1 / 216.8 | 231.8 / 230.0 | 251.3 / 245.9 |
| Qwen3-8B Q8_0, 2 rounds [10-15] | | 30.6 / 32.8 (10 thr) | 27.7 / 27.8 | 29.2 / 28.9 |
| Gemma 4 12B Q8_0, 2 rounds [17-19] | | 12.9 / 20.4 (10 thr) | 18.5 / 18.7 | 19.7 / 20.2 |
| Gemma 4 26B-A4B Q4_0, 2 rounds [17] | | 63.7 / 66.2 (10 thr) | 67.2 / 66.7 | 68.2 / 68.2 |

In two quieter windows earlier the same day (load 3-10) an intermediate build of this branch
(the gated MLP and the pool flags, with the tail split above) ran Llama 3.2 1B Q8_0 at 179-194
tok/s on 18 threads and 191-196 on 16, against llama.cpp's 185-196 at 8 threads and 174-189 at
12 and the previous master's 183-192: level with llama.cpp's best when the machine is quiet,
3-10% behind it under load (where llama.cpp's 8 threads hold up best), and 2-10% ahead of the
previous build.
The other models gained 1.5-7%; Qwen3-8B stays behind llama.cpp under this load (it was level in
round 3's quieter runs). Greedy 128-token outputs (`--device cpu --no-system`, two prompts) are
identical to the previous build's on Llama 3.2 1B Q8_0 and Q4_K_M, Qwen3-8B Q8_0, Gemma 4 12B
Q8_0 and Gemma 4 26B-A4B Q4_0.

#### CPU decode round 6 (November 2026)

Round 5 left llama.cpp ahead on loaded machines, and the cause was per-core speed: its
repacked kernels need fewer threads for the same bandwidth. This round interleaves the weights
the way llama.cpp's ggml-cpu "repack" buffers do (`block_q8_0x4` and its kin with 4-byte
pieces), in place at load, so that one SDOT by element computes four rows.

**The layout** (`src/ggml_repack.rs`). A Q8_0, Q4_0, Q4_K or Q6_K matrix whose row count is a
multiple of four is stored as groups of four rows, each group as its blocks in order with the
four rows' block `b` together: the scale fields first (the four `d`; Q4_K's four `dmin` too;
Q6_K's int8 scales by sub-block), then the values' bytes in 4-byte pieces, `[row 0 bytes 0..4,
row 1 bytes 0..4, row 2, row 3, row 0 bytes 4..8, ...]` (Q4_K's twelve bytes of 6-bit scales as
pieces as well, so the four rows' scales unpack in three vector words). A piece times four
activations (`sdot v.4s, w.16b, x.4b[lane]`) leaves each row's sum in its own lane, and a block
of 32 needs 8 SDOTs and two activation loads for four rows, where the plain kernel needs 2 SDOTs,
2 loads and a pairwise-add tree per row; the scales come as one vector per block. The same bytes
move, so the layout takes no memory of its own: the loader interleaves a tensor in place
(`ModelFiles::ggml_cpu`) in the copy of the checkpoint it read into memory, which is the default
outside iOS. Mapped checkpoints (`mmap=1`, too big for memory, streamed) keep the file's layout,
and so does every model while a GPU backend is active (its kernels read the file's layout).
Reading an interleaved tensor's bytes other than as a matrix is an error rather than garbage.

**Bit-identical.** The decode kernels (`kernels_ggml.rs`: `x4_kern` for Q8_0 / Q4_0, `q4k_x4`,
`q6k_x4`) repeat the plain kernels' f32 operations row by row in their order: the plain kernels
keep, per row, one accumulator lane per block of a step of four (Q8_0, Q4_0) or per sub-block
pair (Q4_K, Q6_K) and add the lanes as `(0 + 1) + (2 + 3)` at the end; the interleaved ones keep
one accumulator per such lane, with the four rows in its lanes, and add them in the same order.
The integer sums are exact either way. So every output is bit-identical to the plain matrix's
(`ggml::tests::interleaved_rows_match_plain`: one token, 2-4 token tiles, multi-token passes of
2-16 tokens, the driver's decode and prefill paths, row ranges that cut groups, dequantization;
`kernels::i8gemm::tests::interleaved_gguf_matches_decode_kernels`: the SDOT, SMMLA and
column-blocked prompt GEMMs), multi-token verification still equals plain decoding, and greedy
128-token outputs (`--device cpu --no-system`, two prompts) are identical to the previous
build's on Llama 3.2 1B Q8_0 and Q4_K_M, Qwen3-8B Q8_0, Gemma 4 12B Q8_0 and Gemma 4 26B-A4B
Q4_0.

**Prompts.** The prompt GEMMs read the interleaved groups: the int8 GEMM's four-row tile is the
Q8_0 group's layout, so a Q8_0 group is copied into it and a Q4_0 group's nibbles split
(`QMat::fill_tile4`), the SMMLA GEMM's row pairs are zipped from two pieces
(`QMat::fill_pairs4`), whole groups dequantize with de-interleaving loads for the SME and f32
GEMMs, and Q4_K / Q6_K rows are unpacked one super-block at a time back in the file's layout. A
first version that unpacked every row through that last path left Gemma 4 26B-A4B Q4_0 prompts
28% slower (pp512 289-334 against 208-244 tok/s); with the tiles filled from the groups, pp512,
`cpu_repack=0` against `=1`, alternated: 26B-A4B 354 / 334 against 355 / 357, Qwen3-8B Q8_0
223 / 205 against 213 / 201, Llama 3.2 1B Q8_0 1235 / 1288 against 1298 / 1189 (load 3-16).

**Opt-out**: `cpu_repack=0` (`EngineOptions::cpu_repack`, the C API's and the server's option
key), `--cpu-repack off`, or `OXINFER_REPACK=0`; process-wide, applied on load. The CLI notes
what it interleaved (`[113 matrices (1.31 GB) interleaved for the CPU decode kernels]`).

**One core.** `matvec_bench X4=1` (a 512 MB ring of random matrices, both layouts timed in
turn), 2048 x 2048 / 8192 x 2048 / 2048 x 8192, GB/s of weights read:

| format | 1 thread plain / interleaved | 4 threads | 8 threads | 16 threads |
|---|---|---|---|---|
| Q8_0 [3] | 69.9-71.0 / 84.8-85.7 (+21%) | 174-207 / 194-236 (+11-14%) | 210-242 / 215-244 (+1-3%) | 239-283 / 251-283 (level) |
| Q4_0, Gemma 26B-A4B's expert shapes [4] | 36.3-38.7 / 49.1-51.9 (+34-42%) | 92-116 / 107-125 | 112-152 / 118-170 | |
| Q4_K [5] | 32.5-33.3 / 34.5-35.9 (+4-10%) | 99-110 / 103-120 | 145-185 / 155-186 | |
| Q6_K, incl. the 128256 x 2048 LM head [3] | 30.5-30.7 / 32.3-32.5 (+6%) | 101-112 / 106-118 | 153-193 / 159-204 | |

The Q8_0 and Q4_0 kernels gain what the shared activation loads, scale conversions and add
trees saved; Q4_K and Q6_K are bound by unpacking the nibbles and 6-bit values, which
interleaving does not change (Q4_K gained 0-5% until its scales were unpacked four rows at a
time). For comparison, llama.cpp's own repack (`llama-bench --repack 0` / `1`, Llama 3.2 1B,
tg64, load 4) is worth +30% on one core for Q8_0 (43.4 to 56.5 tok/s) and +12% for Q4_K_M
(40.6 to 45.5), +8% and +2% on 8 threads.

**Decode against llama.cpp.** `parity_bench` (tg64, tg32 for the 8B and larger; median of 3)
with `cpu_repack=0` ("before": the previous build's kernels, bit for bit) and `=1` ("after"),
separate processes, alternated with `llama-bench -ngl 0 -dev none` (mean of 3) at the same
thread count, two rounds each (`/`); "all": oxinfer's default (18 threads, decode steps on 16),
llama.cpp on 12. tok/s.

A quieter window (load averages 6-12; the machine is shared):

| model | threads | llama.cpp | before | after |
|---|---|---|---|---|
| Llama 3.2 1B Q8_0 | 1 | 56.0 / 54.9 | 47.0 / 46.7 | 56.8 / 56.0 |
| | 4 | 154.7 / 156.9 | 123.2 / 118.0 | 156.5 / 157.1 |
| | 8 | 191.5 / 156.3 | 160.6 / 161.0 | 164.3 / 161.5 |
| | all | 169.2 / 188.7 | 162.7 / 163.9 | 183.7 / 183.9 |
| Llama 3.2 1B Q4_K_M | 1 | 41.7 / 44.1 | 35.0 / 37.1 | 38.7 / 39.5 |
| | 4 | 139.0 / 142.4 | 124.2 / 123.7 | 129.7 / 128.0 |
| | 8 | 206.3 / 201.4 | 207.1 / 205.8 | 216.1 / 213.1 |
| | all | 226.2 / 222.4 | 241.0 / 240.3 | 250.6 / 246.0 |
| Qwen3-8B Q8_0 | 1 | 9.14 / 9.48 | 8.0 / 8.1 | 9.8 / 9.8 |
| | 4 | 28.0 / 27.9 | 22.8 / 22.5 | 27.7 / 28.1 |
| | 8 | 28.6 / 33.2 | 28.6 / 28.9 | 29.0 / 28.8 |
| | all | 33.0 / 32.1 | 30.0 / 29.8 | 32.1 / 31.9 |
| Gemma 4 12B Q8_0 | 1 | 5.83 / 6.09 | 5.1 / 5.1 | 6.3 / 6.3 |
| | 4 | 17.5 / 17.2 | 14.0 / 14.1 | 17.4 / 17.3 |
| | 8 | 20.7 / 20.5 | 18.2 / 18.2 | 18.0 / 17.7 |
| | all | 20.2 / 20.3 | 19.4 / 19.6 | 20.9 / 20.8 |
| Gemma 4 26B-A4B Q4_0 | 1 | 16.8 / 17.9 | 16.2 / 16.7 | 21.0 / 21.2 |
| | 4 | 48.1 / 47.6 | 44.5 / 45.2 | 55.9 / 55.9 |
| | 8 | 64.9 / 64.5 | 64.8 / 66.8 | 67.8 / 66.3 |
| | all | 61.0 / 62.0 | 68.6 / 68.9 | 69.8 / 68.4 |

Under load: the same with nine busy loops (`perl -e 'while(1){}'`) on the 18 cores while
measuring, on top of other sessions' jobs (load averages 3-37):

| model | threads | llama.cpp | before | after |
|---|---|---|---|---|
| Llama 3.2 1B Q8_0 | 4 | 141.5 / 138.8 | 128.1 / 125.4 | 141.1 / 141.2 |
| | 8 | 130.7 / 106.8 (± 23-28) | 148.3 / 151.6 | 132.3 / 120.3 |
| | all | 7.0 / 4.7 | 132.7 / 149.1 | 153.9 / 156.0 |
| Llama 3.2 1B Q4_K_M | 4 | 115.0 / 113.4 | 106.0 / 106.6 | 112.2 / 108.7 |
| | 8 | 147.4 / 173.4 | 173.0 / 142.9 | 179.5 / 180.3 |
| | all | 6.4 / 6.2 | 172.4 / 173.5 | 174.4 / 162.8 |
| Qwen3-8B Q8_0 | 4 | 22.9 / 22.3 | 19.3 / 19.5 | 22.8 / 23.0 |
| | 8 | 14.3 / 15.2 | 23.8 / 25.9 | 24.1 / 27.0 |
| | all | 0.97 / 1.78 | 23.8 / 25.0 | 26.2 / 27.4 |
| Gemma 4 12B Q8_0 | 4 | 14.3 / 14.1 | 12.5 / 12.4 | 14.5 / 14.6 |
| | 8 | 16.5 / 16.7 | 16.7 / 16.5 | 17.4 / 17.3 |
| | all | 1.23 / 1.17 | 16.4 / 15.8 | 17.4 / 17.3 |
| Gemma 4 26B-A4B Q4_0 | 4 | 43.7 / 44.1 | 41.8 / 41.3 | 49.5 / 48.0 |
| | 8 | 58.3 / 60.7 | 56.5 / 57.7 | 60.0 / 61.6 |
| | all | 3.81 / 1.99 | 51.4 / 51.2 | 56.6 / 54.9 |

So per core oxinfer now matches llama.cpp on Q8_0 (1 and 4 threads: Llama 1B level, Qwen3-8B
and Gemma 4 12B level to 8% ahead; 15-33% faster than before) and is ahead on Q4_0 (26B-A4B
16-25% ahead of llama.cpp on 1-4 threads, 24-30% ahead of before); Q4_K_M per core stays 5-10%
behind llama.cpp (+4-11% over before) and ahead from 8 threads on. On every thread it is given
oxinfer is now level with or ahead of llama.cpp's best count in quiet windows (Llama 1B Q8_0
184 against llama.cpp's 156-192 at 8 and 169-189 at 12), and under load it holds where llama.cpp
does not: llama.cpp's spinning threads collapse to 1-7 tok/s at 12 threads and lose 20-55% at 8
(Llama 1B Q8_0 107-131, Qwen3-8B 14-15), while oxinfer's work-claiming pool on all threads
keeps 70-85% of its quiet speed, and the interleaved kernels add 4-16% there on the Q8_0 and
Q4_0 models (Qwen3-8B 26-27 against 24-25 before; Q4_K_M within the noise). One gap is left: 8 threads on the dense Q8_0 models, where llama.cpp
reaches 192-194 tok/s on Llama 1B and 20.6 on Gemma 4 12B in quiet windows against oxinfer's
161-167 and 18; the interleaved kernels do not change it (the kernels stream at 236-285 GB/s
on 8 threads in `matvec_bench`, so the time goes elsewhere in the step), and in one quiet
minute the same 8-thread setting ran 196-200 tok/s in `decode_ab`, so it is at least partly the
machine's minute-to-minute swings.

**Prompts, after.** pp512 with `cpu_repack=0` against `=1`, two alternations each (median of 3,
load 15-25): Gemma 4 26B-A4B Q4_0 358 / 358 against 382 / 394 (the expert tiles now come
straight from the groups), Llama 3.2 1B Q4_K_M 1322 / 1313 against 1250 / 1301, Qwen3-8B Q8_0
252 / 238 against 238 / 231; with the SMMLA GEMM forced (`OXINFER_I8_MMLA=1`, the aarch64 Linux
default, so that path is exercised here) Qwen3-8B 246 / 235 against 233 / 228 and the 26B-A4B
329 / 337 against 352 / 346. Taking the f32 (SME) and int8 GEMMs apart on Qwen3-8B gave 129 /
136 against 136 / 136 and 236 / 233 against 233 / 214: the Q8_0 prompts are level to a few
percent slower, within this machine's swings, which could not be narrowed further today; the
Q4_K and Q6_K rows are still unpacked one super-block at a time from the groups (a tile fill
like Q8_0's would remove that).

**Memory and load time** (`/usr/bin/time -l`, CLI, `--device cpu`, three alternations):
the peak footprint is the same within 10 MB (Gemma 4 12B Q8_0 13.137-13.145 GB without,
13.140-13.149 GB with; Qwen3-8B 13.77 both; 26B-A4B 15.13-15.14 both), since the tensors are
interleaved in the memory they were read into. Loading takes 0.2-0.35 s longer for the pass
over the weights on the thread pool (12B: 0.95-0.97 s to 1.29-1.31; Qwen3-8B 0.52-0.54 to
0.73-0.76; 26B-A4B 1.01-1.02 to 1.34; Llama 1B Q4_K_M 0.16 to 0.19), with the file in the page
cache. With `--mmap`, a checkpoint too big for memory or a streamed one, nothing is interleaved:
a copy would double the memory for the time of the load and turn clean, reclaimable file pages
into the process's own (as on iOS, where mapping is the default for that reason).

Dropped or not done:

- 8-row interleaving (llama.cpp's `q4_K_8x8`, `q6_K_8x8` with SMMLA): SMMLA issues at half
  SDOT's rate on these cores (round 3), and the four-row SDOT kernels were bound by unpacking,
  not by the dot products;
- other decode block sizes on 8 threads (1, 2, 4 or 16 blocks a thread, 32 KB minimum, in one
  `decode_ab` process, Llama 1B Q8_0, load 3): the default 8 a thread 200 tok/s, 4 198, 16
  198, a 32 KB minimum 199, 2 183, 1 with 32 KB 183, so the 8-thread gap above is not the
  blocks' size;
- interleaving on x86-64: the AVX2 / AVX-512 kernels keep the file's layout (the layout is only
  enabled on aarch64; their portable fallbacks read interleaved rows back if one is ever given).

#### CPU decode round 7: 8 threads (November 2026)

Round 6 left one gap: on 8 threads, dense Q8_0 decoding was 10-15% behind llama.cpp's 8 threads
in quiet windows (Llama 3.2 1B 161-167 against 192-194 tok/s, Gemma 4 12B 18 against 20.6). This
round traced it to which cores the threads land on, and found that both engines are subject to it
alike.

**How it was measured.** Two temporary probes, not kept in the tree:

- A trace of every pool region: when it was published, and for each thread its join and leave
  times, the tasks it ran and its CPU number (`pthread_cpu_number_np`). The trace also marked
  each decode step and timed the serial segments of a Gemma layer.
- A placement sampler for any process, oxinfer or `llama-bench`. It is a dylib loaded with
  `DYLD_INSERT_LIBRARIES`. Every 2 ms it signals each running thread of the process, and the
  handler records the thread's CPU. From that it reports, per 50 ms window, how many of the busy
  threads were on each cluster.

**The machine.** This M5 Max has three 6-core clusters:

- CPUs 12-17 are the "Super" cores (`hw.perflevel0`, 16 MB L2).
- CPUs 0-5 and 6-11 are two clusters of "Performance" cores (`hw.perflevel1`, 8 MB L2 each).

Each cluster has a bandwidth ceiling of its own. From the trace (Gemma 4 12B gate / up regions,
GB/s that a cluster's threads streamed together):

| threads in the cluster | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Super cluster | 66 | 110 | 117 | 141 | 146 | 150 |
| a Performance cluster | 63 | 88 | 97 | 114 | 115 | 115 |

So 8 threads reach the memory's ~285 GB/s only when they are spread over all three clusters
(3 + 3 + 2: 276-288 GB/s for the region). Packed into two clusters (Super 4-6 + one Performance
cluster 2-4) they get 239-247 GB/s, whatever the work split. 16 and 18 threads cover every
cluster and are not affected.

**Placement.** macOS gives no affinity on Apple silicon: `thread_policy_set(THREAD_AFFINITY_POLICY)`
returns `KERN_NOT_SUPPORTED`. The scheduler decides, and its choice follows the rest of the
machine's load:

- In quiet windows it spreads 8 busy threads 3 + 3 + 2. The same 8-thread Llama 1B Q8_0 step took
  4.98-5.06 ms there, against 6.18 ms in a minute when the threads sat on two clusters.
- In that packed minute, the gate / up region took 155 us when its threads were on two clusters
  and 133-142 us when they were on three. The same region took 130 us on 16 threads.
- In the packed phases threads migrated 400-750 times per 500 ms, and the Performance cluster in
  use switched every ~2 s. In the spread phases there were ~80 migrations per 500 ms, and 16% more
  regions ran per second.

With the sampler on both engines, interleaved:

- Quiet window: llama.cpp's 8 threads were on three clusters in 98-100% of the windows, oxinfer's
  in 87-93%. Gemma 4 12B: 20.1-20.3 against 21.1-21.2 tok/s. Llama 1B: 186.5-186.7 against
  194.3-194.8.
- With 3 busy loops added: 57-76% against 55-64%, and 16.6-16.7 against 17.4-17.5 tok/s.
- With 7 busy loops: 90% against 89-90%, and 14.6-16.0 against 17.2-17.4 tok/s.

So llama.cpp's threads are packed as often as oxinfer's, and on the same placement oxinfer is
faster. Two other suspects were tested and ruled out:

- **The QoS class.** oxinfer runs at user-interactive and llama.cpp at none. Running oxinfer
  unspecified, default, user-initiated or user-interactive gave the same placement and the same
  step time (197.6-201.2 tok/s, in eight alternated runs).
- **The spin budget before a worker yields.** It is 4096 spins (32.5 us), shorter than the 42 us
  between Gemma steps. 65536 spins changed nothing (21.0-21.4 against 21.3-21.4 tok/s).

The 10-15% "gap" of round 6 came from 8-thread runs that caught a packed minute: the separate
processes of `parity_bench` and `llama-bench` alternated with the machine's state. In this
round's runs, oxinfer's 8 threads were level with llama.cpp's or ahead in every pass (the table
below).

**Kept: the RMSNorm's sum of squares in 16 running sums** (`kernels::sum_squares`). The trace
put Gemma 4 12B's serial work between regions at ~2 ms of a 46-55 ms step: 43 us a layer, of
which the norms took ~19 us:

- 2.7 us for the input norm;
- 3.8 us for the query heads' norms and RoPE, 4.2 us for the keys and values;
- 3.1, 2.3 and 3.0 us for the post-attention, pre-FFN and post-FFN norms with their residual
  adds.

Every norm's sum of squares was one chain of dependent adds in element order (kept until now for
the bits). It is now 16 running sums, lane `i` taking the elements `i mod 16`, added in lane order,
then the tail of fewer than 16 elements. Rust does not contract the multiplies and adds into FMAs,
so the bits are the same on every target (`kernels::tests::sum_squares_is_sixteen_lanes_then_the_tail`).
It serves all four `kernels::rmsnorm*` variants, so prefill, decode and verification passes still
agree with one another bit for bit, and `cargo test --release --lib` passes unchanged.

Timed in one process, with the old and new sums alternated step by step (a temporary switch):

| model | threads | old sum (median step) | new sum | gain |
|---|---|---|---|---|
| Llama 3.2 1B Q8_0 (`decode_ab`, 1500 steps each) | 8 | 5.227 ms | 5.185 ms | +0.8% |
| | 18 | 5.331 ms | 5.281 ms | +0.9% |
| Gemma 4 12B Q8_0 (`parity_bench`, 194 steps each) | 8 | 47.10 ms | 46.28 ms | +1.8% |
| | 18 | 47.93 ms | 47.13 ms | +1.7% |
| Gemma 4 26B-A4B Q4_0 | 8 | 14.49 ms | 13.96 ms | +3.8% |

The MoE model gains the most: each layer adds the dense MLP's, the router's and the experts' norms.

Correctness: the logits change by the rounding of the sum, so they are no longer bit-identical to
round 6's. `pf_check` (200-token raw-text prompt, 64 greedy tokens, top-20 log-probabilities each
step, CPU), comparing old and new:

| model | greedy tokens agreeing | mean / max KL over the top 20 (restricted, so it can dip below 0) | max \|Δ logprob\| |
|---|---|---|---|
| Llama 3.2 1B Q8_0 | 64/64 | -3.4e-4 / 1.0e-2 | 0.29 |
| Llama 3.2 1B Q4_K_M | 64/64 | 4.6e-4 / 1.4e-2 | 0.26 |
| Qwen3-8B Q8_0 | 64/64 | 5.9e-4 / 1.1e-2 | 0.46 |

This is the noise the int8 activations already give: a one-ulp change in a normed row moves some
roundings to int8. For comparison, the old build against itself with `prefill_gemm=exact`
instead of `fast`: Llama 1B 4.6e-4 / 9.6e-3 (max Δ 0.27); Qwen3-8B 4.8e-4 / 9.6e-3 (0.70). CPU
against Metal: 5.4e-5 / 8.4e-3 (0.19) and 7.2e-4 / 1.2e-2 (0.42). Repeated runs of either build
are bit-identical. On Gemma 4 12B and 26B-A4B, raw-text continuations are near-uniform (round 3
of Metal prefill saw the same between `fast` and `exact`), so the greedy tokens part after 6 and
4 steps.

**Decode tg against llama.cpp** (`parity_bench` reps=3 best, "before" = master `f6ebf5f`, "after"
= this round, run ABBA as before / after / after / before; `llama-bench -ngl 0 -dev none -r 3` at
the same thread count; oxinfer's 16 and 18 threads decode on 14 and 16 (`OXINFER_DECODE_THREADS`
default); load averages 5-48, the machine shared). tok/s:

| model | threads | llama.cpp | before | after |
|---|---|---|---|---|
| Llama 3.2 1B Q8_0 (tg128) | 1 | 57.2 | 59.0 / 58.1 | 58.8 / 58.7 |
| | 4 | 156.2 | 157.6 / 155.7 | 157.9 / 156.8 |
| | 8 | 178.8 ± 5.3 | 169.3 / 166.8 | 169.6 / 190.7 |
| | 16 | 5.4 | 184.6 / 185.7 | 185.0 / 183.2 |
| | 18 | 7.0 | 187.4 / 190.5 | 187.0 / 189.4 |
| Llama 3.2 1B Q4_K_M (tg128) | 1 | 45.6 | 41.3 / 41.7 | 40.3 / 41.8 |
| | 4 | 151.3 | 139.2 / 137.2 | 139.1 / 138.3 |
| | 8 | 206.4 | 213.1 / 216.0 | 212.6 / 217.4 |
| | 16 | 202.9 ± 23 | 251.6 / 249.4 | 252.5 / 263.5 |
| | 18 | 12.4 | 249.6 / 252.5 | 250.2 / 257.9 |
| Gemma 4 26B-A4B Q4_0 (tg64) | 1 | 16.8 | 21.0 / 21.8 | 20.7 / 21.7 |
| | 4 | 47.6 | 58.2 / 57.2 | 59.2 / 58.8 |
| | 8 | 65.6 | 69.9 / 69.5 | 71.7 / 71.2 |
| | 16 | 59.9 | 71.3 / 71.4 | 73.9 / 73.7 |
| | 18 | 15.9 ± 14 | 74.7 / 74.2 | 77.8 / 79.4 |
| Gemma 4 12B Q8_0 (tg64) | 1 | 6.24 | 6.4 / 6.4 | 6.4 / 6.4 |
| | 4 | 17.5 | 17.7 / 17.6 | 17.6 / 17.6 |
| | 8 | 20.5 | 21.6 / 21.2 | 21.7 / 21.2 |
| | 16 | 18.1 | 20.1 / 20.4 | 20.1 / 20.6 |
| | 18 | 13.3 | 20.7 / 20.6 | 21.0 / 21.1 |

(llama.cpp's 16 and 18 threads collapse whenever another job takes a core: its threads spin at
every op's barrier. The Llama 1B Q8_0 runs at 8 threads moved between 167 and 191 tok/s from one
process to the next, the packed and spread placements above.)

Where things stand:

- On 8 threads oxinfer is level with llama.cpp or ahead on every model measured. Under the same
  placement it is 4-6% ahead.
- Per core, Q4_K_M is still 5-10% behind (the nibble unpacking of round 6).
- Gemma 4 26B-A4B gains 2.5-5% from the norms on 4-18 threads. The dense models' 1-2% is within
  the run-to-run spread of separate processes and shows only in the alternated timing above.

Measured and dropped:

- **QoS classes for the compute threads** (unspecified, default, user-initiated, utility against
  user-interactive): the same placement and speed.
- **Affinity tags** (`THREAD_AFFINITY_POLICY`): not supported on Apple silicon.
- **A longer spin before yielding** (65536 spins, ~0.5 ms, against 4096): no change on 8 threads.
  Round 4 found it slower at 18 threads under load.

Not done:

- The serial work left between regions: 0.27 ms of a Llama 1B step, ~1.2 ms of a Gemma 4 12B
  step. That is the activations' quantization, the per-head RoPE, the cache appends, and the
  `vec!` allocations of every layer's temporaries.
- The calling thread's wait for the last tasks: 0.24 ms of a Llama 1B step on 8 threads, 10 us
  per Gemma gate / up region.

#### CPU decode round 8: Q4_K and Q6_K (November 2026)

Rounds 6 and 7 left Q4_K_M per core 5-10% behind llama.cpp. Taken apart by tensor type (a Llama 3.2 1B
Q4_K_M token reads 467 MB of Q4_K and 332 MB of Q6_K, the 215 MB tied LM head among it) with
`llama-quantize --pure` copies of the f16 checkpoint, one core (tg64, load 5): all-Q4_K
llama.cpp 55.5 tok/s against 47.3, all-Q6_K 32.3 against 29.4. In `matvec_bench` the
interleaved kernels read 33-36 GB/s (Q4_K) and 30-33 (Q6_K) on one core.

Both kernels were bound by vector instructions, not by memory (one core streams Q8_0 at 86
GB/s). The Q6_K kernel took ~450 vector instructions a four-row super-block: four to six to
rebuild each 6-bit value vector, a subtraction of 32 per vector, and the `qh` pieces loaded
twice. llama.cpp's kernels (`ggml_gemv_q4_K_8x8_q8_K`, the one picked on the M5 since it has
i8mm, and `ggml_gemv_q6_K_8x8_q8_K`; both are SDOT GEMVs, SMMLA is only in their GEMMs) apply
the scales in integers per 256 values against Q8_K activations (one f32 scale per 256), and
decode the 6-bit scales with scalar code. oxinfer's activations keep one scale per 32 (more
accurate, and the reason the float work is per 32), so the per-32 float steps stay; what changed
is how the integers get there.

Kept (bit-identical: the same integers, then the same f32 operations in the same order):

- **Q6_K** (`q6k_x4`): the values stay unsigned (0..64), and each sub-block of 16's SDOT chain
  starts from `-32` times the activations' integer sum over those 16 values, loaded to every
  lane (`ld1r`), the same integer as the sum of the centred values. Each `qh` piece is read once
  for the two `ql` segments it completes, and every value vector is two instructions (`and` +
  `sli` for the low nibbles, `and` + `usra` for the high ones). One core 32.7 -> 48.7 GB/s
  (+49%), four threads 112-124 -> 142-164.
- **Q4_K** (`q4k_x4`): each sub-block's chain starts from `-8` times the activations' block sum
  instead of having it subtracted; a scale byte becomes an f32 lane in one table lookup and one
  conversion (`tbl` straight into 32-bit lanes; it was a lookup and five widenings per four);
  `n * dmin - 8 * ds` is one fused multiply-subtract (`ds * 8` is exact, so it rounds once
  either way); the activation scales and sums are read as vectors and used by lane. One core
  36.6 -> 39.9 GB/s (+9%), four threads 114-134 -> 123-145.
- The activations (`QAct`) carry the two new sums (`neg8`: `-8` times each block's integer sum;
  `neg32h`: `-32` times each half block's), computed while quantizing.
- **No allocations for decode activations**: a quantized input's arrays (`QAct`, seven of them)
  go back to a small per-thread free list when dropped, and the next quantization of a
  decode-sized input (up to 64k values) takes them instead of allocating and zero-filling (every
  block is written before it is read; `quant::tests::activation_quantization_matches_scalar`
  now quantizes into recycled buffers too).

Per-core GB/s of weights read (`matvec_bench X4=1`, 2048 x 2048 / 8192 x 2048 / 2048 x 8192,
best of 3 alternated runs, load 17-26 at the start, 5 at the end):

| kernel | 1 thread before | after | 4 threads before | after |
|---|---|---|---|---|
| Q8_0 | 85.8-86.1 | 85.9-86.6 | | |
| Q4_0 | 54.4-55.2 | 54.6-55.3 | | |
| Q4_K | 36.4-36.9 | 39.6-39.9 | 114-134 | 123-145 |
| Q6_K | 32.6-32.8 | 48.4-48.9 | 112-124 | 142-164 |

Decode tg64 (`parity_bench`, median of 3, `device=cpu threads=N lookup=0 draft=none mtp=0`;
llama.cpp `llama-bench -ngl 0 -dev none -t N -n 64 -p 0 -r 3`, its mean; the three alternated at
each thread count, load averages in brackets; "18" is oxinfer's default, decode steps on 16),
tok/s:

| model | threads | llama.cpp | before | after |
|---|---|---|---|---|
| Llama 3.2 1B Q4_K_M [7-8] | 1 | 44.6 | 39.8 | 47.8 |
| | 4 | 135.1 | 129.1 | 151.2 |
| | 8 | 202.8 | 213.0 | 229.5 |
| | 18 | 0.7 | 240.6 | 247.3 |
| Llama 3.2 1B Q8_0 [17-25] | 1 | 56.7 | 58.9 | 59.1 |
| | 4 | 151.9 | 155.2 | 159.2 |
| | 8 | 161.6 | 158.6 | 160.8 |
| | 18 | 1.5 | 180.0 | 177.0 |
| Qwen3-8B Q4_K_M, tg32 [3-4] | 1 | 8.41 | 7.5 | 8.8 |
| | 4 | 29.1 | 25.6 | 28.2 |
| Gemma 4 26B-A4B Q4_0 [11-30] | 1 | 16.8 | 20.8 | 21.5 |
| | 4 | 47.0 | 58.2 | 56.7 |
| | 8 | 63.9 | 68.6 | 68.4 |
| | 18 | 3.4 | 70.3 | 71.4 |

Earlier the same evening (load 5), alternated the same way: Q4_K_M one thread 43.3-44.5 /
38.3-39.6 / 47.6-48.2, four threads 140.3 / 128.4 / 149.2; all-Q4_K one thread 55.0 / 46.7 /
51.8; all-Q6_K one thread 32.3 / 29.4 / 37.8 (a later run, load 4: 32.2 / 28.9 / 37.8). So Q4_K_M is now ahead
of llama.cpp per core on Llama 1B (+7-12% on 1 and 4 threads, +13% on 8) where it was 5-10%
behind, and on Qwen3-8B ahead on one thread and within 3% on four (it was 11% behind); the
Q8_0 and Q4_0 rows are unchanged kernels (within the run-to-run noise of a loaded machine) and
level with or ahead of llama.cpp at 1-8 threads. At 18 threads llama.cpp's spinning threads
collapse with other jobs on the machine (0.7-3.4 tok/s), as in round 6. An all-Q4_K model is
still ~6% behind on one core (51.8 against 55.0): the Q4_K kernel's float steps per 32 values
are what its activation scales per 32 cost (see below).

Correctness: the kernels are bit-identical to the plain ones (and so to the previous build):
`ggml::tests::interleaved_rows_match_plain` (one token, 2-16 token tiles, row ranges cutting
groups) and the multi-token batch-invariance tests pass unchanged, and `pf_check` (200-token
prompt, 64 greedy tokens with the top-20 log-probabilities of every step, `device=cpu`) writes
byte-identical files for the previous build, this one, and this one with `cpu_repack=0`, on
Llama 3.2 1B Q4_K_M and Q8_0, Qwen3-8B Q4_K_M and Gemma 4 26B-A4B Q4_0.

Measured and dropped:

- Q4_K's eight sub-block sums first and its scales after (fewer live vectors, the loop over the
  four chunks unrolled so the sums stay in registers; the form kept, as it reads more simply):
  no faster (39.4-39.9 against 39.7-40.3 GB/s); the spills it removed were loads and stores,
  which are not the limit.
- The Q4_0 chains starting from `-8` times the block sum as well: 1-3% slower (51.5-52.7
  against 52.6-54.6 GB/s); its subtraction was one instruction per block of four rows.
- What Q4_K's scales cost: without them (wrong results, timing only) the kernel reads 64-66 GB/s
  on one core against 40.7, so a third of its instructions are the per-32 float steps: the
  conversion and products of the 6-bit scales (~70 instructions a group, independent of the
  token) and four per sub-block and token. llama.cpp's Q8_K activations (one scale per 256)
  make those integer, but change every Q4_K / Q6_K result; per-32 scales are kept (round 9
  below takes that step for Q4_K, with integer scales per 32 to keep the precision).

Serial work per step: the activations' allocations are gone (above); the RMSNorms' sums of
squares were vectorized in [round 7](#cpu-decode-round-7-8-threads-november-2026). The calling
thread's wait for the last tasks of a region shrank with the kernels (the same blocks, run
faster); splitting the last blocks finer was measured slower in round 5.

#### CPU decode round 9: activations per super-block for Q4_K (November 2026)

Round 8 left an all-Q4_K model ~6% behind llama.cpp on one core (51.8 against 55.0 tok/s), and
traced it to the float steps per 32 values that the activations' f32 scales per 32 cost the
Q4_K kernel. llama.cpp quantizes the activations of its K-quant dot products to Q8_K: one f32
scale per 256 values and the integer sums of every 16, so a whole super-block's products,
scales and mins add up in integers and convert to float once per super-block.

**What was tried first, and dropped: llama.cpp's Q8_K as it is.** The kernels were written for
it (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K; plain and interleaved), and they were fast (one core, Q4_K
interleaved 36 -> 44-46.5 GB/s), but one scale per 256 rounds the small values of a block of
256 that holds a large one coarsely, and decoding got 3.5-4x further from float activations
than with the scales per 32. Teacher-forced over 512 tokens of text (`examples/decode_kl.rs`,
below), Llama 3.2 1B Q4_K_M: KL from the f32 reference 3.2e-3 (argmax agreeing 60/64) against
9.1e-4 (63/64) per 32, and 3.6e-3 between the two; the int8 prompt GEMM (`prefill_gemm=fast`,
which rounds per 32) is 8.5e-4. That is outside the noise of the other kernels, so it was not
kept.

**Kept: Q8_K with integer scales per 32** (`quant::Q8K`). Per block of 256: one f32 scale
`d = amax / (127 * 31)`; per 32 values an integer `s` in 1..=31, `ceil(31 * amax32 / amax)`; the
values are int8, `v / (d * s)` rounded half away from zero; and the sums of every 16 values times
their `s` (for the mins). A block of 32 then has nearly its own step (at most twice as coarse,
where `amax32` is near `amax / 31`; never coarser than llama.cpp's), and the kernels still work
in integers: per super-block and row, `sumi = sum over sub-blocks of sc * s * isum` and
`summ = sum of min * scaled sums`, then `acc += sumi * (d_w * d)` and `acc -= summ * (dmin * d)`,
two f32 operations where the per-32 kernel took ~20. The bound 31 keeps every super-block in
i32: Q5_K's worst case (every value, scale and activation at its largest) is 1.97e9.

- **Q4_K** (`q4k_x4k` on the interleaved groups, the default on aarch64, and `q4k_k` on plain
  rows), **Q5_K** (`q4k_k`) and **Q2_K** (`q2k_k`) take these activations. The integer scale of
  a block multiplies the weight's sub-block scale (`vmul` per sub-block and token), the
  values stay unsigned (no `- 8` or `- 16`: the mins' term takes the offset), and the mins
  are an integer multiply-add by lane with the scaled sums.
- The interleaved and plain kernels form the same integers and the same two f32 operations in
  the same order, so they agree bit for bit, and the multi-token passes (speculative
  verification) run the one-token kernels on column groups, so they equal one-token decoding
  bit for bit as before.
- A decode matmul quantizes its input in the forms its matrices read: only the per-256 one when
  every matrix is Q2_K / Q4_K / Q5_K (the attention output, a Q4_K gate / up), both when some
  matrix reads per 32 (a Q6_K value or LM head beside them). The fused gate / up region
  makes both for the down projection: each task quantizes its rows per 32, and the task that
  completes a block of 256 (an atomic count of rows done per block) quantizes it per 256.
- **Q6_K and Q3_K keep the scales per 32.** Their kernels on the new activations were written and
  measured (Q6_K interleaved 42.6-45.4 -> 41.1-44.3 GB/s, plain 27.1-28.6 -> 23.7-25.0, Q3_K
  13.1 -> 11.8-12.0), and dropped: round 8's Q6_K kernel already applies its scales in few
  instructions, and int8 scales per 16 need an integer multiply per sub-block and token and two
  i32 sums (a Q6_K super-block can pass i32); decoding a Q4_K_M model was the same speed either
  way (Llama 3.2 1B, one core, in one process: +7.8% with them, +8.4% without).

**Option**: `cpu_q8k=0` (`EngineOptions::cpu_q8k`, the C API's and the server's option key),
`--cpu-q8k off`, or `OXINFER_Q8K=0` give the per-32 kernels back (bit for bit round 8's results:
`pf_check` files byte-identical to master's on Llama 3.2 1B Q4_K_M and the all-Q4_K copy);
process-wide, read as each matmul quantizes its input, so it can switch between steps
(`decode_ab` takes `k0` / `k1`, `matvec_bench` `Q8K=ab`).

**One core, GB/s of weights read** (`matvec_bench`, `X4=1 Q8K=ab`: both forms alternated in
one process, 2048 x 2048 / 8192 x 2048 / 2048 x 8192, best of 5, load 7-8):

| kernel | 1 thread per 32 | per 256 | 4 threads per 32 | per 256 |
|---|---|---|---|---|
| Q4_K interleaved | 39.3-39.8 | 45.6-45.9 (+15%) | 121-133 | 134-145 |
| Q4_K plain | 34.0-34.6 | 37.4-37.8 (+10%) | 105-120 | 113-131 |
| Q5_K plain | 27.3-27.7 | 29.1 (+6%) | 94-104 | 99-110 |
| Q2_K plain | 11.6 | 14.6-14.7 (+26%) | 39-45 | 49-56 |
| Q6_K interleaved (unchanged) | 48.0-48.4 | 48.2-48.6 | 133-155 | 130-158 |
| Q6_K plain (unchanged) | 30.3-30.9 | 30.3-30.8 | 99-114 | 102-113 |

**Decode against llama.cpp** (`parity_bench`, tg64, tg32 on Qwen3-8B, median of 3,
`device=cpu threads=N lookup=0 draft=none mtp=0`, "before" `cpu_q8k=0`, "after" `cpu_q8k=1`, run
before / after / after / before after `llama-bench -ngl 0 -dev none -t N -n 64 -p 0 -r 3` (its
mean), one lock window per model; "18" is oxinfer's default, decode steps on 16; load averages
4-25). tok/s:

| model | threads | llama.cpp | before | after |
|---|---|---|---|---|
| Llama 3.2 1B Q4_K_M | 1 | 45.4 | 49.3 / 51.5 | 55.8 / 54.6 |
| | 4 | 146.1 | 159.9 / 158.7 | 170.0 / 164.6 |
| | 8 | 206.6 | 250.5 / 235.2 | 253.8 / 249.8 |
| | 18 | 12.7 | 272.3 / 274.4 | 281.3 / 285.4 |
| Llama 3.2 1B all-Q4_K (`llama-quantize --pure`) | 1 | 54.4 | 51.4 / 48.7 | 58.9 / 59.9 |
| | 4 | 153.7 | 157.5 / 165.0 | 175.9 / 179.4 |
| | 8 | 242.5 | 263.5 / 263.6 | 269.1 / 275.6 |
| | 18 | 11.5 | 299.6 / 293.1 | 299.9 / 312.4 |
| Qwen3-8B Q4_K_M | 1 | 8.50 | 8.8 / 8.8 | 9.7 / 9.8 |
| | 4 | 28.4 | 28.8 / 27.7 | 30.9 / 30.8 |
| | 8 | 37.7 | 43.3 / 40.3 | 45.7 / 46.3 |
| | 18 | 32.4 | 53.7 / 52.9 | 54.2 / 54.0 |

In one process (`decode_ab MODEL 1 256 k0,k1`, the two settings alternated step by step, one
thread, load 5-6): Llama 3.2 1B Q4_K_M 50.1 -> 54.3 tok/s (+8%), all-Q4_K 53.3 -> 61.3 (+15%).
So the all-Q4_K model is now 8-10% ahead of llama.cpp on one core where it was 6% behind (16%
on four threads), the Q4_K_M models 9-22% ahead on one and four threads (this round: +10-19% on
one core, +5-10% on four), and the gain fades with threads as decoding becomes bound by memory
(8 threads +3-10%, Qwen3-8B at 18 threads +1%).

**Correctness.** Unit tests: `quant::q8k_tests` (the activations against their scalar
definition, in both forms, by rows and block by block, through `gather`),
`kernels_ggml::tests::q8k_kernels_match_scalar_reference` (Q2_K, Q4_K, Q5_K plain, interleaved,
1-3 tokens and multi-token passes against an f64 reference, and every value, scale and
activation at its largest for the i32 bound), the fused gate / up region against the separate
steps (both forms, bit for bit), and the existing batch-invariance and interleaved-equals-plain
tests over both forms.

How far each moves the output from float activations, teacher-forced
(`examples/decode_kl.rs`: 512 tokens of `tools/bench/corpus.txt`; the reference is the same
text in passes of 8 tokens on the f32 prompt GEMM, `prefill_gemm=exact`; at every 8th token the
next-token distribution of one-token decoding is compared with it over the whole vocabulary):

| model | KL per 32 | KL per 256 (this round) | `prefill_gemm=fast` | per 256 vs per 32 | argmax agreeing (per 32 / per 256, of 64) |
|---|---|---|---|---|---|
| Llama 3.2 1B Q4_K_M | 7.5e-4 | 7.4e-4 | 5.7e-4 | 1.1e-3 | 63 / 64 |
| Llama 3.2 1B all-Q4_K | 8.7e-4 | 8.2e-4 | 6.3e-4 | 1.2e-3 | 62 / 63 |
| Qwen3-8B Q4_K_M | 1.07e-3 | 1.15e-3 | 7.0e-4 | 9.5e-4 | 63 / 63 |
| Gemma 4 12B Q4_K_M (requantized from Q8_0) | 0.31 | 0.16 | 0.13 | 0.37 | 55 / 57 |

(Gemma 4 12B's decoding is far from its prompt pass in every form, the int8 prompt GEMM
included; its per-256 rows are no further than the per-32 ones.) `pf_check` (200-token prompt,
64 greedy tokens with the top-20 log-probabilities, mean KL over the top 20 while the contexts
agree), per 32 against per 256: Llama 1B Q4_K_M -1.2e-4 (greedy parting at token 16, a 0.02
log-probability tie), all-Q4_K 6.7e-4 (64/64), Qwen3-8B 5.4e-4 (30/64), Gemma 4 12B 1.2e-3
(64/64); for scale, `prefill_gemm=exact` against `fast` gives 1.3e-5 / 1.3e-3 / 1.5e-3 / 5.5e-3
with greedy agreeing 64 / 64 / 30 / 27 tokens. Greedy chat output (`--no-system`, 128 tokens, two
prompts per model, `--cpu-q8k off` against `on`) is identical on 2 of 8 (model, prompt) pairs
and parts at a near-tie in the others, as often as `--prefill-gemm exact` (6 of 8 part) and the
Metal backend (7 of 8) part from the same CPU run: Llama 1B Q4_K_M, all-Q4_K, Qwen3-8B and
Gemma 4 12B Q4_K_M give the same kind of text either way.

**Prompts** do not use these kernels past 7 tokens (the prompt GEMMs quantize their own
activations per 32); pp512 of Llama 3.2 1B Q4_K_M, `cpu_q8k=0` / `1` / `1` / `0`: 1325 / 1194 /
1174 / 1167 tok/s, the machine's drift over the run (load 8), not the setting.

Not done:

- **SMMLA (i8mm) for the four-row layout.** A one-token decode uses half of each 2x2 SMMLA tile,
  and SMMLA issues at half SDOT's rate on these cores (round 3), so it would do a quarter of
  SDOT's useful work per instruction; llama.cpp's own `q4_K_8x8` GEMV uses SDOT too (round 8).
  It is a prompt-GEMM instruction.
- The Q8_K form for x86-64 (its AVX2 kernels keep the per-32 activations; `cpu_q8k` has no
  effect there) and for the IQ formats.

#### CPU decode round 10: the mixture of experts' fixed costs (November 2026)

Re-measured first (master `e9de36f`; `parity_bench device=cpu lookup=0 draft=none mtp=0 reps=3`,
best of 3, against `llama-bench -ngl 0 -dev none -r 3` at the same thread count, llama.cpp
master of 2026-11-21; interleaved model by model; load averages 11-40 from other sessions'
builds and benchmarks; tok/s, llama.cpp / oxinfer):

| model | 8 threads | 12 | 16 | 18 |
|---|---|---|---|---|
| Llama-3.2-1B Q8_0 (tg128) | 157.5 / 160.1 | 174.2 / 171.1 | 74 (collapsed) / 182.7 | 10.7 / 187.4 |
| Qwen3-8B Q8_0 (tg64) | 33.9 / 35.0 | 30.4 / 34.5 | 31.3 / 34.0 | |
| Gemma 4 12B Q8_0 (tg64) | 17.6 / 21.7 | 18.5 / 18.5 | 16.8 / 20.8 | |
| Gemma 4 26B-A4B Q4_0 (tg64) | 65.8 / 73.4 | 63.4 / 73.1 | 62.8 / 77.6 | |

So at llama.cpp's best thread count oxinfer was ahead on all four (the table at the top of this
section has llama.cpp's default 6 threads), level at equal threads on the dense Q8_0 models
(Llama 1B and Gemma 12B at 12 threads), and the dense models are at the memory's limit: Qwen3-8B
streams ~300 GB/s, Gemma 4 12B ~275. A sampled profile of a Llama 1B Q8_0 step (`sample`, 12
threads, tg128 contexts) puts 60% of all threads' time in the Q8_0 kernel, ~11% in the workers'
wait between regions and under 3% in everything serial (attention 1.5%). The MoE model streams
far less than the memory gives (~180 GB/s): its per-layer fixed costs were the gap.

**The router on one thread.** Gemma 4 26B-A4B's router is 128 f32 rows of the hidden width
(2816), 1.4 MB a layer: per decode step 30 layers x 128 dot products, on the calling thread
(`for_chunks` parallelizes over tokens, and a decode step has one), ~30 us a layer. Now a pass of
at most 4 tokens computes the logits in chunks of 16 experts over the pool
(`moe::router_logits`): the same dot products, so the same bits. The same serial router was in
every MoE family's forward (Qwen3.5 / 3.6 MoE, Inkling-2, GLM-5, Kimi, LongCat, Nemotron, Mistral
Large 4); they all take the helper now.

**Fewer regions per MoE layer.** A Gemma 4 26B-A4B decode layer ran 9 parallel regions: Q/K/V,
attention, O, the dense MLP's gate / up (with its activation and quantization), its down
projection, the experts' gate / up, their activation, their down projections, plus the router
on the calling thread and the experts' activations quantized there. Now 6:

- the router's chunks run as extra tasks of the dense MLP's gate / up region (the router reads
  the residual, the MLP its norm: both ready);
- the experts' gate / up rows, their activation and their quantization for the down projections
  run in one region, as the dense MLP's already did (`kernels::matmul_quant_glu_batch`: each task
  takes whole blocks of 32 rows of one expert's gate and up, applies the activation and
  quantizes them; a block of 256 is quantized by the task that completes it);
- the dense MLP's down projection runs in that same region (`moe::Experts::forward_extra`): it
  depends only on the dense activations, ready a region earlier.

Each output is the same kernels' rows with the same elementwise activation and per-block
quantization, so logits are bit-identical: `pf_check` (200-token prompt, 48 greedy tokens with
the top-20 log-probabilities, CPU) writes the same file byte for byte before and after, and
`moe::tests::batched_experts_match_one_at_a_time` now also checks `forward_extra` (experts and
the extra matmul) bit for bit against running them apart, for Q8, Q4 and GGUF Q8_0, fused and
split gate / up, 1-15 tokens.

Same binary, the steps switched off one by one with a temporary environment switch, processes
alternated (`reps=4`, best / median, three rounds at 16 threads and two at 8; tok/s):

| | 16 threads | 8 threads |
|---|---|---|
| before | 69.8-70.2 / 68.9-69.3 | 64.7-65.1 / 64.2-64.5 |
| router in parallel | 73.4-74.2 / 73.1-73.8 | 67.0-68.1 / 66.6-67.9 |
| + experts' gate / up / activation / quantization in one region, with the dense down | 75.0-76.0 / 74.2-75.0 | 68.6 / 68.1-68.2 |
| + the router in the dense MLP's region | 76.0-76.3 / 74.4-75.5 | 69.1-69.6 / 67.7-68.7 |

So +9% at 16 threads and +6-7% at 8, most of it the router. Against llama.cpp afterwards (the
first table's way, half an hour later at load 19-24, which slowed llama.cpp's 8 threads from
65.8 to 62.3): 8 threads 62.3 / 70.4, 12 threads 62.6 / 72.3, 16 threads 11.1 (collapsed) /
76.8 tok/s. The dense models' steps are unchanged by this round.

Inkling-2-Mini Q8_0 (ggml-org GGUF, CPU, tg64 at 16 threads, alternated with master `e9de36f`):
28.1 / 28.3 before, 28.1 / 29.4 after (its MoE is a smaller part of the step); llama.cpp 24.0
(8 threads), 24.4 (12), 1.5 (16, collapsed). A shared expert as wide as the routed ones and with
their activation (Qwen3.5 / 3.6 MoE) now joins the fused gate / up region too, its rows after the
routed experts' as before, its down projection writing the output first (bit-identical in the
unit test, which gained such a shared expert with and without its per-token scale; no Qwen MoE
checkpoint was on the machine to time).

#### CPU decode round 11: bf16 matvecs (November 2026)

M5 Max, 16 threads (`examples/matvec_bench bf16`, a 1 GB ring of random matrices cycled so every
call reads from memory; best of six passes, `ROWS=N` tokens; plain streaming reads of the ring
reach 282-293 GB/s at 12-18 threads, 250-255 GB/s in 13 MB regions). Alone, the one-token bf16
kernel already streams near that: 263-291 GB/s for 3840x1280 up to 51866x1280, 2048x8192 and
4096x14336, 216-233 GB/s for 1-3 MB matrices (1024x1024, 1280x1280). In a Whisper large-v3 CPU
decoder step the same matrices read 222 GB/s, for three reasons:

- **Serial work around the matmuls.** The bias adds, the decoder's exact GELU (`exp` per value
  over 5120 values) and the residual adds ran on one thread between the regions.
  `kernels::matmul_multi_post` (`model::linear_multi_post`) takes an epilogue that the pool
  jobs of a one-to-seven-token product run on each block of rows as it is done (other paths run
  it after, in parallel); the decoder's qkv, output, cross-attention and MLP projections use it
  (`whisper::model::project_post`): the same operations in the same order, so the same bits.
- **The end of each region.** Blocks were equal and at least 128 KiB (25 for a 3.3 MB matrix on
  18 threads), so the last ones ran with most threads idle. One-pass products (one token; three
  and four on aarch64, below) now take blocks that shrink as the work runs out, each `1/threads`
  of what is left down to 16 KiB: alternated in-process, 1280x1280 216 -> 239 GB/s, 5120x1280 275
  -> 281, 1280x5120 277 -> 284, 51866x1280 291 -> 295 (best of six; medians move alike, within
  the noise for the big ones). Blocks of other sizes (equal blocks of 1/2 to 1/16 of a thread's
  share at 8-32 KiB minimum, or shrinking ones from `1/(2 threads)` or `1/(4 threads)`) were no
  better.
- **18 threads.** Whisper's steps now run on the decode threads as an LLM's (16 here): ~3%.

Large-v3 per layer, 60 s clip, greedy: the six matmuls 207 -> 180 us a token (255 GB/s), the
output projection (133 MB) 509 -> 457 us (291 GB/s); decoder 1.88-2.11 -> 1.71-1.74 s, medium
1.11-1.13 -> 0.99-1.00 s, the same transcripts; the 496 s clip in [Whisper](whisper.md).

**A few tokens** (beam search, batched decoding, speculative verification of bf16 models: 2 to 7
rows a step) were bound by the kernel: token pairs walk one row at a time with the one-token
layout (8 accumulators per row and token, so that every token gets a one-token pass's bits), and
three or four tokens took two passes (pairs, or a pair and a single), reading each row twice (the second time from L2). 4 tokens over 1280x1280
streamed 128 GB/s, 7 tokens 78. The walked tiles (`simd::kernel_split`) keep the layout and the
bits but walk each segment of two rows four times, each walk feeding 2 of the 8 accumulators
(kept in memory between walks): the walks after the first read the segment from L1, and two
rows of three or four tokens fit the registers. Segments are whole rows up to 2048 wide, else 512
(so the tokens' inputs of a segment stay in L1; one segment per 4096-14336-wide row was slower
than the old kernel). GB/s, 16 threads, old -> new (medians):

| Shape | 3 tokens | 4 tokens |
|---|---|---|
| 1280x1280 | 149 -> 181 | 126 -> 170 |
| 5120x1280 | 187 -> 217 | 163 -> 209 |
| 1280x5120 | 183 -> 208 | 150 -> 192 |
| 2048x8192 | 196 -> 210 | 156 -> 174 |
| 8192x2048 | | 168 -> 199 |
| 14336x4096 | | 171 -> 200 |
| 4096x14336 | 183 -> 203 | 145 -> 175 |

Two tokens gained nothing (pairs of rows of 2 tokens with 2 or 4 accumulators a walk: -6% to
+9%), so pairs stay. Whisper large-v3 `--beam 5` on the 60 s clip: decoder 4.23-4.33 -> 3.63-3.65
s, the same transcript. `bf16_multi_token_passes_are_batch_invariant` checks 2-7 tokens against
one-token passes bit for bit, `matmul_epilogue_matches_a_pass_after` the epilogue.

Measured and left: a matvec after 20 us of serial work takes 1-3 us longer than back to back
(and keeping memory busy in the gap did not help); reading the next matrix's first part ahead
from the calling thread made the call slower (lines in another core's cache arrive slower than
from memory), so prefetching would have to come from the threads that will read the rows. The
cross-attention (7.7 MB of bf16 keys and values a layer, 45-48 us: ~165 GB/s) did not move with
4x the tasks nor with rows read in place (~1%). Widening multiply-adds of bf16 pairs (BFMLAL /
BFDOT) would round the activations to bf16, so not within float rounding of the f32 products.

#### x86-64 CPU prefill (November 2026)

The same machine as above (Threadripper 9970X, 32 threads by default, AVX-512 with VNNI), still
shared: load averages 25-37 from other sessions' builds and model jobs during these runs, so
only interleaved runs compare. `examples/parity_bench.rs` as in the matrix (`device=cpu lookup=0
draft=none mtp=0`, a warm-up pass per size, the median of 3 runs); "before" is master `2894417`
(which has [CPU round 3](#cpu-round-3-november-2026)), "exact" this work with
`prefill_gemm=exact`; both built with `--profile ci` (the release optimization level without
LTO); llama.cpp is master `8d60873` (2026-11-22) built without CUDA, `llama-bench -t 32 -r 3`.
The builds and llama.cpp alternated, three rounds for the 27B and two for the others; every
round's median is given. tok/s:

| model | pp512 before | after | after, `exact` | llama.cpp | decode before | after | llama.cpp |
|---|---|---|---|---|---|---|---|
| Qwen3.8-27B UD-Q3_K_XL (unsloth GGUF) | 75.5 / 76.9 / 75.6 | 195 / 201 / 199 | 85.2 / 82.2 / 82.9 | 175 / 174 / 173 | 5.0 / 4.9 / 5.1 | 5.1 / 5.1 / 5.1 | 4.3 / 4.2 / 4.2 |
| Qwen3.5-9B `--quant q4` | 225 / 223 | 638 / 659 | 267 / 240 | | 14.4 / 14.2 | 14.4 / 14.6 | |
| Qwen3.5-9B `--quant q8` | 217 / 220 | 610 / 627 | 248 / 254 | | 7.6 / 7.8 | 7.8 / 7.8 | |
| Llama-3.2-1B Q4_K_M (bartowski) | 822 / 850 | 2538 / 2518 | 1274 / 1246 | 2570 / 2591 | 76.3 / 75.1 | 77.2 / 74.8 | 82.4 / 84.0 |
| Llama-3.2-1B Q8_0 | 845 / 834 | 2444 / 2443 | 1274 / 1282 | 1286 / 1330 | 48.2 / 46.9 | 46.8 / 50.2 | 52.2 / 53.8 |

(Decode: 24 tokens after a 16-token prompt on the 27B, 32 on the 9B, 64 on Llama 1B. "Before"
with `prefill_gemm=exact` is the same as before within 6%, `fast` being the f32 GEMM there.)
Longer prompts:

| model | pp2048 before | after | after, `exact` | llama.cpp |
|---|---|---|---|---|
| Qwen3.8-27B UD-Q3_K_XL | 75.2 / 66.7 | 194 / 176 | 79.0 / 73.8 | 163 / 155 |
| Llama-3.2-1B Q4_K_M | 584 / 591 | 2052 / 2055 | 1147 / 1133 | 2411 / 2407 |
| Llama-3.2-1B Q8_0 | 604 / 603 | 2036 / 1994 | 1168 / 1170 | 1312 / 1459 |
| Llama-3.2-1B Q4_K_M, 2538-token prompt (command line, three rounds) | 546 / 547 / 526 | 1815 / 1851 / 1844 | 1076 / 1090 / 1095 | |

So a prompt of the 27B runs 2.6x faster than before and 1.11-1.19x faster than llama.cpp, the
9B 2.8-3.0x faster than before, Llama 1B 2.9-3.5x faster than before: level with llama.cpp on
Q4_K_M at 512 tokens (0.97-0.99x), 0.85x at 2048, and ahead on Q8_0 (llama.cpp's Q8_0 figure
varied between 1290 and 1960 tok/s across the day's runs and two of its commits). With `prefill_gemm=exact` the 27B and
the 9B gain 7-19% and Llama 1B 1.5x at 512 tokens and 1.9-2.0x at 2048. What changed:

- **Int8 prefill GEMM** (`src/kernels_i8gemm_x86.rs`; `prefill_gemm=int8`, which is what `fast`
  and so the default of a language model's prompt select where the CPU has AVX-512 VNNI, as on
  aarch64; `prefill_gemm=exact` keeps the f32 GEMM). The activations are rounded to int8 per
  block of 32 exactly as the decode kernels round them (the same values as `quantize_act`) and
  stored as unsigned bytes interleaved by groups of 16 tokens, so that one 512-bit load holds
  four consecutive inputs of 16 tokens. Weight rows are unpacked 8 at a time and one block of
  columns at a time to their int8 values (the AVX2 unpackers of the decode kernels) with an f32
  scale per 16 or 32 inputs and, for the formats that have them, an offset per 32. One
  `vpdpbusd` multiplies four weight bytes of a row, broadcast, with those of 16 tokens: 64
  products per instruction against 16 for an FMA; the `+ 128` of the unsigned operand is taken
  out by starting each integer sum at `-128 sum(w)`. Columns go in blocks as in the f32 GEMM:
  a pool job (32 rows, up to 512 tokens) keeps its activations of one block of up to 1024
  columns in L2 (512 KiB) and 8 unpacked rows of it in L1, with the partial f32 sums kept
  between blocks; a row is unpacked once per job. `examples/gemm_bench.rs`, 512 tokens, 32
  threads, two rounds: 10.6-12.2 TFLOP/s on 5120 x 17408 (Q3_K, Q4_K, Q6_K, IQ3_XXS, Q8_0)
  against 3.2-3.6 for the f32 GEMM, 12.7-13.3 against 4.5-4.7 on 17408 x 5120, and 0.58-0.65
  against 0.25 on one thread; the kernel alone, with its activations in L1, does 350-415
  G products/s on one core (0.70-0.83 TFLOP/s in the units above). The activations are written
  16 tokens at a time into memory that is not zeroed first (0.5-0.8 ms for a 512 x 17408 input
  beside a 9.5 ms GEMM; 1.0-1.4 ms when they were zero-filled on the calling thread and written
  through 4-byte scattered stores). Covered formats: Q8 and Q4 (`--quant`), GGUF Q8_0, Q4_0,
  Q4_1, Q5_0, Q5_1, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
  IQ3_S, IQ4_NL, IQ4_XS, MXFP4, NVFP4 and the low-bit kinds; Q2_K (offsets per 16 inputs) and
  float-stored weights stay on the f32 GEMM, and so do a mixture of experts' grouped GEMMs:
  round 3's int8 grouped GEMM is the aarch64 one, and `matmul_quant_grouped` on x86-64 is the
  f32 GEMM in every mode (no MoE GGUF was measured here). Every output is within 2e-5 of the
  one-token decode kernels on the same int8 activations (unit tests; 7e-6 over every output of
  every matmul of a Qwen3.5-9B q4 prompt fed 12 tokens at a time), and results do not depend
  on the blocks, the jobs or the prefill chunk (bit-identical logits with one column block,
  8-row and 64-token jobs, and chunks of 8, 64 and 736 tokens).
- **Attention of a prompt: the per-head loop, not round 3's GEMMs.** Round 3 moved the
  Qwen-family prompt attention (which GGUF Llama files also take) to score and value GEMMs
  (`attention_prefill`). On this CPU that is slower than the loop it replaced once the loop
  scores eight keys at a time per head (`kernels::dots`), keeps the output sums of up to four
  heads that share a value row in registers over 64 columns while the keys pass
  (`kernels::weighted_values`) and takes its softmax exponentials at the vector width. The
  same build with the GEMMs against the loop, interleaved: Llama-3.2-1B Q4_K_M on 2538 tokens
  712 / 699 / 713 against 1887 / 1879 / 1880 tok/s (attention 1.0 against 0.2 ms per token),
  on 744 tokens 1160 / 1153 / 1156 against 2428 / 2445 / 2406; the 27B on 748 tokens 182 / 184
  / 185 against 199 / 201 / 197 and on 2602 tokens 159 / 155 against 184 / 168; Qwen3.5-9B q4
  on 2602 tokens 513 / 506 against 604 / 593. So on x86-64 with the AVX2 kernels the
  Qwen-family forward keeps the loop for prompt chunks (`model::prefill_attention_gemm`);
  other architectures, and the models whose attention already was `attention_prefill` (Gemma,
  not measured here), are as in round 3. The loop gives a prompt chunk the bits of one-token
  attention, where the GEMMs sum in another order: against master the last prompt position
  differs by a KL of 9e-12 to 1.4e-6 (five models below). Giving the GEMMs' matrices column
  blocks for the cache-blocked f32 GEMM changed nothing (712 / 699 / 713 with, 704 / 712 / 715
  without).
- **Gated DeltaNet rule.** Per token the rule decays a head's state and reads `k^T S`, then
  adds `k (x) delta` and reads `q^T S`: two passes over the state (64 KiB per head on the 9B).
  Over a prompt, a token's second pass and the next token's first are one pass now (each
  element takes the same operations in the same order), compiled for AVX2 / AVX-512.
- **Element-wise passes** (SiLU of the feed-forward, the DeltaNet convolution and its gated
  norm, the attention output gate, which also ran on one thread): compiled for AVX2 / AVX-512
  where the CPU has them (`kernels::wide`). At baseline SSE2 they took 4 values per step and a
  libm call per value to round inside `fast_exp`.
- **Temporaries.** A layer's megabyte temporaries were zero-filled across the pool and then
  fully overwritten by the matmuls (393 ms of a 4.5 s pass over a 748-token prompt of the 27B
  when measured). Within a forward pass a layer now takes the previous layer's buffers back
  (`kernels::scratch` / `recycle`, freed when the pass ends).

Exact-path results (`prefill_gemm=exact`, 16 greedy tokens after the prompt fed as one batch,
`examples/qwen_greedy_dump.rs`, the 17 logits rows compared byte for byte): identical to
master built with the per-head attention loop in place of `attention_prefill`, on the 27B GGUF
and Qwen3.5-9B q4 and q8 (748 and 736 tokens) and Llama-3.2-1B Q4_K_M and Q8_0 (2538 tokens).
Against master as it is (GEMM attention) the last prompt position's KL is 1.2e-11 (27B),
4.3e-8 (9B q4), 1.4e-6 (9B q8), 8.8e-12 and 1.9e-7 (Llama 1B), and the 16 greedy tokens are
the same on four of the five (the 27B's part at the fourth token).

What the int8 rounding changes (KL divergence of the last prompt position's distribution
against the f32 prefill, raw corpus text; beside it the same for the decode kernels run over
the prompt 7 tokens at a time, `qwen_greedy_dump --chunk 7`, which is the rounding every
generated token has always had). The rows marked * were measured again on the merged tree and
gave the same figures; the others were measured before round 3 was merged, on the arithmetic
the identity check above confirms:

| | int8 GEMM vs f32 | decode kernels vs f32 |
|---|---|---|
| 27B UD-Q3_K_XL, four 1500-character prompts | 5.9e-6, 1.9e-4 *, 5.3e-4, 3.2e-3 * | 9.5e-7, 3.8e-4 *, 1.9e-4, 2.9e-3 * |
| 27B, 748 tokens * | 3.2e-3 | |
| 9B q4, four 1500-character prompts | 2.3e-8, 6.8e-4 *, 2.9e-4, 7.8e-4 * | 4.2e-8, 1.2e-3 *, 5.9e-4, 6.6e-4 * |
| 9B q4, two 6000-character prompts | 3.4e-3, 3.8e-3 | 2.7e-3, 4.2e-3 |
| 9B q4, 736 tokens * | 4.4e-2 | 1.7e-3 |
| 9B q8, four 1500-character prompts | 9.6e-9, 1.7e-4, 5.2e-4, 1.7e-3 | 3.2e-8, 2.8e-4, 3.1e-5, 6.8e-4 |
| 9B q8, two 6000-character prompts | 1.8e-3, 1.3e-3 | 8.6e-4, 1.8e-3 |
| 9B q8, 736 tokens * | 1.1e-3 | 1.0e-3 |
| Llama-3.2-1B Q4_K_M, 2538 tokens * | 1.9e-3 | |
| Llama-3.2-1B Q8_0, 2538 tokens * | 2.4e-3 | |

The top token is the same in all of these but one: on the 736-token prompt of the 9B q4 the
f32 pass gives its top token 0.19 and the int8 GEMM picks another (then the same tokens as
the f32 run, one position later), with the largest KL of the set. The 16 greedy tokens after
the prompt are the same as the f32 run's on the 27B and on both Llama 1B files; on the 9B q8
they part at the second token. The int8 GEMM and the decode kernels are as far from each
other (up to 4e-3 on the same prompts) as either is from f32, although each of their matmuls
agrees to 7e-6: once activations are rounded at every matmul, a last-bit difference moves an
activation across a rounding step somewhere, which is the mechanism
[docs/platforms.md](platforms.md) describes for the AVX2 and scalar decode kernels. Greedy
text, `prefill_gemm=exact` against the default, three chat prompts with a 5000-character
context, 48 tokens (64 on Llama 1B with a 6000-character context), before round 3 was merged:
identical in 2 / 3 on the 27B, 2 / 3 on the 9B q4, 1 / 3 on the 9B q8 (both late: after 190 of
240-290 bytes), 3 / 3 on Llama 1B Q4_K_M and 2 / 3 on Q8_0 (10 of 15).

Where the time goes now (`--profile`, 27B GGUF, 748-token prompt, 32 threads, load average
27-30, two rounds against master): 5.0-5.1 ms per token (196 / 200 tok/s) with the matmuls
3.8-3.9 ms and attention and the Gated DeltaNet 0.6 ms; master 13.5 ms (73.9 tok/s) with 11.4
and 1.3-1.4. Llama-3.2-1B Q4_K_M on 2538 tokens: 0.54 ms per token, the matmuls and the
attention 0.2 each and 0.1 outside the timers (the query / key norms, RoPE and cache copies).
Decode is unchanged within the noise and bound by memory bandwidth on the 27B.

Measured and not kept (before round 3 was merged, except the first):

- Round 3's GEMM attention on this CPU, and column blocks for it: above.
- 16 rows per load of a block's activations in the int8 kernel (two groups of 8, the f32 sums
  in memory): Q3_K 10.0 -> 10.5-11.2 TFLOP/s on 32 threads, but IQ3_XXS 11.8 -> 10.3-10.8 and
  one thread 471-515 -> 428-455 GFLOP/s.
- Jobs of 64, 128 or 256 rows instead of 32: 9.3-9.4, 8.9-9.1 and 5.8-8.0 against 9.9-10.3
  TFLOP/s (16 and 24 rows the same as 32); column blocks of 256, 512 or 2048 instead of 1024
  and jobs of 256 tokens: within the noise.
- A CPU prefill chunk of 512 or 1024 tokens instead of 256 (a row is unpacked once per chunk):
  177 / 185 / 181 -> 182 / 191 / 189 and 195 / 191 / 189 tok/s on the 27B over three
  interleaved rounds, 3-5%, at twice or four times the temporaries: the default stays 256
  (`prefill_chunk`).
- An AVX2 `maddubs` version of the int8 GEMM was not built: without VNNI a product of 32 pairs
  takes a sign, a `maddubs`, a `madd` and an add where the FMA GEMM takes one instruction per 8,
  so the x86-64 CPUs without AVX-512 VNNI keep the f32 GEMM.
- Reading the Gated DeltaNet states once per decoded token was not done: merging a token's
  second pass with the next token's first across decode steps would defer the state update to
  the next step and compute the output another way, which changes the bits.

Where oxinfer is still behind on this machine: **long prompts of Llama-3.2-1B Q4_K_M** (0.85x
of llama.cpp at 2048 tokens; level at 512), **decoding Llama-3.2-1B** (0.89-0.94x on Q4_K_M,
0.90-0.93x on Q8_0), a mixture of experts' grouped GEMMs (f32 on x86-64), and the CUDA items
of the [list above](#x86-64-cpu-kernels-november-2026). The int8 GEMM reaches 11-13 TFLOP/s on
32 threads of this shared machine, against 32 x 0.70-0.83 for its kernel alone on one core
with the data in L1.

#### x86-64 CPU serving: concurrent requests, one-token kernels, the first token (December 2026)

The same machine (Threadripper 9970X, 32 cores / 64 threads, AVX-512 with VNNI), CPU only
(`device=cpu`: the GPU was another job's), 32 threads unless said, still shared: other sessions'
builds and tests ran beside every run below (load average 6-38), and each timed run held the
machine's benchmark lock, so no two timed runs overlapped. "Before" is master `1ae6120`, built
like this work with `--profile ci`. llama.cpp is master `e5cd6e3` (2026-12-01) built without
CUDA (`-DGGML_NATIVE=ON`): `llama-server -np 8 -c 65536 -t 32 -tb 32 --jinja` and `llama-bench
-t N` (`-r 3`; `-r 5` for the short prompts). The servers were measured with
`tools/bench/serve_conc.py` (N streamed chat requests at once, temperature 0, 128 tokens each,
96 on Qwen3-4B; aggregate = generated tokens / wall time from sending the requests, the
prompts' time included) and `tools/bench/serve_ttft.py`, against `oxinfer serve --model
m=FILE.gguf,device=cpu --parallel 8 --preload`; one request at a time through the library with
`examples/parity_bench.rs` (`device=cpu lookup=0 draft=none`, as in the sections above). Unless
a line says otherwise, the three columns of a table were measured one after the other in one
hold of the lock.

**Concurrent requests** (decode-bound: 62 to 82 prompt tokens each; aggregate tok/s, two runs):

| model | N | before | after | llama-server |
|---|---|---|---|---|
| Llama-3.2-1B Q4_K_M | 1 | 76.8 / 77.3 | 78.0 / 78.6 | 80.1 / 81.4 |
| | 2 | 73.3 / 72.9 | 129.7 / 129.9 | 141.5 / 143.2 |
| | 4 | 76.9 / 77.9 | 233.2 / 235.3 | 250.8 / 249.1 |
| | 8 | 77.8 / 77.5 | 398.1 / 405.9 | 386.5 / 396.7 |
| Llama-3.2-1B Q8_0 | 1 | 52.8 / 52.3 | 53.4 / 52.5 | 46.8 / 49.8 |
| | 2 | 50.3 / 49.5 | 89.2 / 92.5 | 88.4 / 89.5 |
| | 4 | 48.3 / 49.6 | 169.7 / 172.9 | 147.8 / 153.1 |
| | 8 | 49.4 / 48.8 | 299.2 / 296.6 | 257.5 / 264.2 |
| Qwen3-4B Q4_K_M (unsloth) | 1 | 25.0 / 25.5 | 25.0 / 24.9 | 26.2 / 25.8 |
| | 2 | 24.6 / 24.9 | 42.4 / 43.0 | 45.8 / 46.2 |
| | 4 | 24.6 / 24.6 | 77.4 / 79.6 | 83.4 / 84.4 |
| | 8 | 25.4 / 24.0 | 125.5 / 128.1 | 130.7 / 132.5 |

Before, N requests on the CPU shared one request's rate: with no device,
`QwenModel::forward_batch` took the branch of the GPU plans, found none and ran the rows one
after the other (the CPU's batched step, `forward_hidden_batch`, was reached with a device
only). What changed, with Llama-3.2-1B Q4_K_M at N = 2 / 4 / 8 after each step, in the windows
where each was measured:

- **The batched step runs on the CPU** whenever no backend is active, 8 to 15 rows in one pass
  over the weights (the int8 decode kernels raised to that many columns for the step: 8 rows
  were 7 and then 1, two passes), the head in passes of the same width, and the rows' attention
  in one parallel region (`model::attention_rows`): 125.3-125.6 / 198.0-206.8 / 256.7-258.2.
- **The tokens of a pass side by side** (`kernels_ggml_x86.rs`, `rows_lanes`; AVX-512 VNNI). The
  AVX2 decode kernel unpacked a block once and then ran the one-token arithmetic token after
  token: `maddubs` / `madd` and a horizontal sum for each. Now up to 8 tokens sit in the lanes
  of one register, stored interleaved (`quant::LaneAct`): per 16 weights four `vpdpbusd` multiply
  four weights, broadcast, with those inputs of every token (stored unsigned; the sum starts at
  -128 times the weights' sum), then the scale, the offsets and the sums are the one-token
  kernel's operations in its order, a token per lane, four rows at a time: 121.4-123.5 /
  204.3-211.0 / 337.6-340.7.
- **A step's temporaries are kept** from layer to layer (`kernels::scratch_local`) instead of
  allocated and zero-filled on the calling thread, which took every cache line of them back
  from the pool's threads that had written them: the gated projection's two outputs and its
  quantized activations cost 96 + 49 us a layer of an 8-row step (2.3 of 20.7 ms; timers around
  them, outside the lock), the latter because a set of activations was reused by first fit and
  so cut down to a smaller input for good. Attention's queries, keys, values and outputs
  likewise, and the rows' logits (4 MB at 8 rows) are split across the pool. With the faster
  unpacking below, the table's "after".

A batched step (`OXINFER_ROWS_CPU=1 examples/rows_bench`, sessions of 137 tokens, ms a step):

| Llama-3.2-1B | 1 row | 2 | 4 | 8 |
|---|---|---|---|---|
| Q4_K_M, in turns (before) | 12.6 | 25.8 | 60.9 | 119 |
| batched, the kernels of before | | 16.4 | 21.7 | 42.5 (two passes) |
| the tokens side by side, 8 rows in one pass | 13.0 | 15.4 | 17.0 | 20.1 |
| the temporaries kept, Q4_K's scales decoded at once | 12.3 | 14.1 | 15.4 | 17.0 |
| Q8_0, now | 18.4 | 20.3 | 21.0 | 24.0 |

(Each line in its own hold of the lock.) One row is bound by memory (0.80 GB of weights a token
at 59-69 GB/s). Through the server a step of 8 rows ran in 20.7 ms when `rows_bench` gave 20.1,
the model idle 0.21 ms between two (`OXINFER_BATCH_TRACE=1`, which now prints both, and per
request the time per token spent sampling, 52-70 us, and in its callback, 58-65 us). At N=8
each stream now gets 54.2-54.7 tok/s on Q4_K_M, llama-server's 54.1-54.2; the last request's
first token comes after 0.29-0.32 s here (eight prompts read one after the other, 48 ms each
before the faster unpacking) and 0.24-0.30 s there (one batch).

**Replies are the same.** Every row of a batched step has the bits of its session's one-token
step, and the new kernels those of the ones they replace: `ggml::tests::
decode_tokens_have_one_token_bits` (every quantized type, 2 to 15 tokens against one-token
passes, and those against the portable kernel; also run with `OXINFER_SIMD=avx2` and `scalar`),
`qwen::batch::tests::forward_batch_logits_match_one_token_steps` (5, 8, 9 and 17 sequences on
bf16, Q8 and Q4; before it compared one-token steps with themselves, the batched branch never
being taken without a device), `model::tests::attention_rows_match_one_token_attention`.
Through the server, the 90 replies of the table (30 per model: N = 1, 2, 4 and 8, twice) are
the same text from the build of before and from this one.

**Prompts beside the decoding** (Llama-3.2-1B Q4_K_M, 8 requests with documents of about 600 to
8500 tokens, 27,615 prompt tokens in all, `--prompt-set mixed`): 23.8 / 23.9 tok/s in aggregate
before (the first token after 4.6 s at the median, 26.8 s at most) and 36.1 / 34.9 after (4.2 s,
22.3-23.0 s; 36.7 in a later hold). llama-server, with `-c 131072` (16,384 tokens a slot; at
8192 a slot the request with the longest prompt, 8514 tokens, got no reply), in that later
hold: 44.6 / 45.1 (4.8-5.1 s, 15.0-15.1 s). The requests' prompts are read one request after
the other here, the shortest first, in 256-token chunks between the others' steps.

**One request, one token at a time** (`examples/kernel_bench`, one thread, 2048 x 2048, ns per
256 weights and token; `OXINFER_T1X4=0` against the default, twice):

| | Q4_K | Q5_K | Q6_K | Q8_0 | Q4_0 | Q4_1 | Q3_K | IQ4_XS | Q2_K | IQ3_XXS |
|---|---|---|---|---|---|---|---|---|---|---|
| one token, a row at a time | 26.6 | 27.0-28.7 | 14.0-14.9 | 61.3-64.9 | 62-66 | 69 | 14.8 | 17.6 | 19.7 | 36 |
| one token, four rows | 12.1 | 13.0 | 7.9-8.1 | 9.3-9.6 | 9.3 | 13 | 9.2 | 9.0 | 8.9 | 28 |
| two tokens, pair kernel | 18.8 | 20.6 | 9.1-9.7 | 35-37 | 36-38 | 41 | 9.6 | 10.4 | 12.8 | 20.7 |
| two tokens, side by side | 12.5 | 12.6 | 9.1-9.7 | 9.0 | 10 | 12 | 10.0 | 9.6 | 10.1 | 20.5 |
| eight tokens, side by side | 3.2-3.4 | 3.3-3.5 | 2.6-2.8 | 2.6-2.75 | 2.8 | 3.2 | 2.9 | 2.7 | 2.9 | 5.3 |

(Eight tokens with the kernels of before: Q4_K 12.3, Q6_K 7.9, Q8_0 17.6. Q4_K with its eight
scales and mins decoded at once, which came after this table: one token 12.2 -> 9.4, eight 3.2
-> 2.9-3.1, the two builds alternated twice outside the lock.)

- **One token, four rows at a time** (`rows_t1`; AVX2). A row alone is bound by its additions:
  a block's products per 16 weights are added one after the other, then its offsets, then the
  block to the row's sum, 32 dependent additions per K-quant super-block (18 to 24 ns at 3 to
  4 cycles each and this CPU's 5.4 GHz; Q4_K measured 26.6). Four rows' chains are independent.
  A chunk of each row is unpacked first and multiplied after: a block of 32 went through the
  unpacker's choice of a format and a store the multiply could not forward from, about 41
  cycles per block of Q8_0.
- **A loop per format** for the unpacking (`unpack_blocks`, `unpack_cols_i8`): the choice of a
  format taken per block cost more than a block of 32 does (Q8_0: 15 against 6 ns per 256
  weights), and the int8 prefill GEMM copied every unpacked block. Q4_K and Q5_K decode their
  eight 6-bit scales and mins at once.
- **Two tokens side by side** where that beats the pair kernel: the blocks-of-32 formats, Q4_K,
  Q5_K and Q2_K (`lanes_pair`); the others keep the pair kernel.

Decoding after a 16-token prompt, tok/s (`parity_bench tg=128`, 64 on Qwen3-4B; median of 3):

| | threads | before | after | llama-bench |
|---|---|---|---|---|
| Llama-3.2-1B Q4_K_M | 32 | 79.8 | 76.8 | 89.0 |
| | 16 | 74.4 | 72.8 | 78.9 |
| | 8 | 55.2 | 70.3 | 79.5 |
| Llama-3.2-1B Q8_0 | 32 | 51.3 | 55.3 | 55.1 |
| | 16 | 38.4 | 49.2 | 52.3 |
| | 8 | 24.0 | 48.0 | 52.6 |
| Qwen3-4B Q4_K_M | 32 | 27.2 | 27.2 | 28.2 |
| | 8 | 17.7 | 21.2 | 25.1 |

llama-bench's figure moves with the machine's load: Llama-3.2-1B Q4_K_M gave 75.5 and 81.2 on
32 threads and 71.0 and 68.5 on 8 in two earlier holds of the lock, Q8_0 44.1 and 52.0 on 8.
On 32 threads both engines are bound by memory: through the two servers a request alone gets
11.8-12.4 ms a token here and 12.0-12.2 from llama-server (the N=1 rows above), and the same
`parity_bench` gave 84.2-84.3 tok/s on Q4_K_M in a later hold. A decode step takes all but two
of the pool's threads from 12 on (`pool::decode_threads`); taking all of them changed nothing
here (`OXINFER_DECODE_THREADS`, three alternated pairs: 84.2 / 76.9 / 84.3 against 83.6 / 83.7 /
84.2 tok/s on 32 threads, 75.6 / 79.9 / 75.3 against 76.9 / 74.3 / 75.7 on 16).

**One token after 3500** (Llama-3.2-1B Q4_K_M, 32 threads). One-token attention over more than
1024 keys allocated its score rows and value-row addresses at every call, megabytes that the
allocator mapped and unmapped each time: 176 of a layer's 514 us. The calling thread keeps them
now (`attn::Kept`): attention 8.2 -> 5.4 ms a token (`OXINFER_ROWS_CTX=3500 examples/rows_bench`),
the step 21.1 -> 17.8 ms; `parity_bench depth=3500` 49.3 -> 56.6 tok/s, llama-bench `-d 3500`
73.8 (64.2 and 70.2 in the earlier holds).

**The first token** (Llama-3.2-1B Q4_K_M loaded, one streamed request at a time from a new
connection; ms from sending the request, median and range of 7):

| | before | after | llama-server |
|---|---|---|---|
| response headers (the same request again) | 14.2 (2.3-20.5) | 0.6 (0.4-0.7) | 1.5 (1.1-2.4) |
| the same request again (1 token to read) | 33.2 (23.3-39.8) | 13.2 (12.9-16.4) | 13.8 (13.0-14.0) |
| a new 17-token question | 49.9 (33.3-59.9) | 32.9 (24.1-37.1) | 44.2 (39.5-45.8) |
| the next turn (17 new tokens) | 40.0 (29.8-46.5) | 25.4 (24.5-26.8) | 21.3 (20.7-21.8) |
| a new 3500-token prompt | 2033 (1970-2110) | 1977 (1946-2030) | 1729 (1702-1781) |
| then, per token | 19.0 (15.1-19.7) | 16.5 (16.3-17.0) | 14.9 (14.3-15.3) |

- **A connection is accepted when it comes.** The listeners polled their non-blocking sockets
  every 25 ms to see a stop, so a connection waited 12 ms on average for a worker; they wait in
  `poll(2)` now (the same 25 ms bound).
- **A token is sent when it is made.** A streamed reply's pieces went out after the look at the
  socket that follows each wake-up of the connection's loop, which waits up to 1 ms for input;
  the queued bytes go out first now.
- **The argmax** of the logits ran the scalar loop outside aarch64, 72 us over Qwen's 151,936
  tokens per token and request; two vectorized passes take 2.5-6.4 us.

With the prompt in the session's cache the first token now costs one decode step (11.9 ms)
plus 1.3 ms. What is not cached is read by the int8 GEMM, whose rows now unpack in a loop per format
(`parity_bench pp=17,52,128,512`, median of 5, tok/s): 619 -> 662, 1401 -> 1582, 2325 -> 2477,
2932 -> 2915, against llama-bench 927, 1708, 2163, 2522: behind under about a hundred tokens
(25.7 against 18.3 ms for 17), ahead from there.

Loading (the CLI, the file in the page cache): Llama-3.2-1B Q4_K_M 0.33 s read into memory and
0.17 s mapped (`--mmap`), Qwen3-4B Q4_K_M 0.59 and 0.11 s; llama-bench reports 0.66 s for the
latter. Not changed.

Where oxinfer is still behind on this machine, and why:

- **Concurrent requests on Q4_K files** (0.91-0.96x at 2 to 8, but Llama-3.2-1B at 8, 1.02x;
  ahead at every N on Q8_0): a 2-row step of Llama-3.2-1B takes 14.1 ms against 13.6 between
  llama-server's tokens, and the server adds 0.7 ms to it (the requests woken, their sampling,
  the rows gathered).
- **Q4_K on few threads** (0.88x at 8 on Llama-3.2-1B, 0.84x on Qwen3-4B): llama.cpp rounds the
  activations per 256 and multiplies a super-block in integers, one conversion and one
  multiply-add per 256 weights; these kernels keep the activations per 32 and a float product
  per 16 weights (see
  [CPU decode round 9](#cpu-decode-round-9-activations-per-super-block-for-q4_k-november-2026)
  for that form on aarch64, which changes the rounding).
- **Long contexts** (0.77x at 3500 tokens): the KV cache is f32 here and f16 in llama.cpp, so
  a token reads twice the bytes (230 MB over 16 layers at 3500 tokens); 8 rows of 3500 tokens
  spend 36.6 of a 56 ms step in attention.
- **Prompts**: under about a hundred tokens (above), and 0.87x on the 3500-token prompt of the
  table (the long-prompt gap of the section above); 0.77-0.82x in aggregate on the 8 mixed
  prompts, where they are also read one request at a time.

Measured and not kept, or not done:

- Prefetching the key and value rows 16 positions ahead in one-token attention (a head's rows
  lie a position apart, kilobytes, a stride the CPU's prefetchers do not follow across pages):
  attention at 3500 tokens 5.8 / 6.5 / 6.4 ms a token without against 5.2 / 5.2 / 6.4 with,
  three alternated pairs outside the lock on a loaded machine: not conclusive, not kept.
- Interleaving a pass's activations input by input rather than token by token (one sequential
  write): 2.3-8.7 us against 1.4-5.5 for 8 tokens of 2048 and 8192 inputs. Not kept.
- A 1024-weight chunk unpacked ahead of the multiply instead of 2048: the same within the noise.
- The requests' waits between two batched steps (the model idle 0.21 ms of 20.9) were left
  alone: every submitted row still wakes the requests that wait for the step.
- Not done: the prompts of requests that arrive together read as one batch; the K-quants'
  integer form on x86-64; an f16 KV cache (both of the last two change the rounding; both
  done in the next section).

#### x86-64 CPU decoding: the K-quants per 256, half KV caches (December 2026)

The same machine (Threadripper 9970X, 32 cores / 64 threads, AVX-512 with VNNI), `device=cpu`,
still shared: load averages 24 to 60 during these runs, every timed run under the benchmark
lock, the builds alternated in each hold (both medians given). "Before" is `3e72d6a`
(v0.0.31), built like this work with `--profile ci`; llama.cpp is master `d4adfb4`
(2026-12-03) built without CUDA (`-DGGML_NATIVE=ON`), `llama-bench -r 3`, f16 KV cache (its
default). Decode tok/s from `parity_bench` (`lookup=0 draft=none`, median of 3).

**Memory bandwidth** (a read of 2 GiB with AVX-512 loads, OpenMP, best of 5): 45.8 GB/s on 4
threads, 51.7 on 8, 56.1 on 16, 53.7 on 32 at a load average of 27; 74-75 GB/s on 32 threads in
three later holds (load 36-42). Decoding reads its weights once per token, so this is the
ceiling of every one-request figure below on 16 threads and more.

**Q4_K and Q5_K per 256 on x86-64** (`kernels_ggml_x86.rs`, `rows_k`; on by default, `--cpu-q8k
off` / `OXINFER_Q8K=0` for the per-32 kernels). The aarch64 kernels of
[CPU decode round 9](#cpu-decode-round-9-activations-per-super-block-for-q4_k-november-2026)
with AVX2: activations in `quant::Q8K` form (an f32 scale per 256, integer scales per 32),
a super-block's products, sub-block scales and mins added in i32, then two fused multiply-adds
per super-block and row, the integers and f32 operations of `neon::q4k_k` (so the same bits on
both architectures). Batched steps take the same kernel for every token count (the token-lane
kernels stay for the other formats), so a row of a batch keeps the bits of a one-token step.
The per-256 quantizer has an AVX2 form (half away from zero, as `f32::round`, ties included:
unit test) and no longer allocates per block. One thread, 2048 x 2048, ns per 256 weights and
token (`kernel_bench`):

| | one token | two | eight |
|---|---|---|---|
| Q4_K per 32 (before) | 9.42 | 11.0 | 3.14 (token lanes) |
| Q4_K per 256 | 5.82 | 4.15 | 3.55 |
| Q5_K per 32 (before) | 10.5 | 11.7 | 3.33-3.42 (token lanes) |
| Q5_K per 256 | 6.47 | 4.77 | 3.68 |

Llama-3.2-1B Q4_K_M, `tg=128` after a 16-token prompt, two rounds (`per 32` is this build with
`OXINFER_Q8K=0`):

| threads | before | per 32 | per 256 | llama.cpp |
|---|---|---|---|---|
| 8 | 48.9 / 56.1 | 33.8 / 56.1 | 59.0 / 64.0 | 59.2 / 61.4 |
| 16 | 61.8 / 58.3 | 58.2 / 56.6 | 56.7 / 60.1 | 58.3 / 60.0 |
| 32 | 64.7 / 66.8 | 66.4 / 66.6 | 73.6 / 66.2 | 70.0 / 67.6 |

(The 33.8 had runs of 53.7, 33.8 and 28.9: another job.) On 8 threads, where the kernels' work
shows, 1.14-1.21x and level with llama.cpp (0.91x before); on 16 and 32 both engines are bound
by memory and the rounds move more than the builds. Batched CPU steps (`OXINFER_ROWS_CPU=1
rows_bench`, sessions of 137 tokens, ms a step, two rounds):

| rows | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| before | 14.45 / 14.77 | 16.39 / 16.93 | 17.69 / 18.48 | 19.15 / 20.38 |
| per 32 | 14.06 / 15.01 | 15.76 / 16.66 | 17.56 / 17.82 | 19.38 / 20.10 |
| per 256 | 13.92 / 14.27 | 14.54 / 15.64 | 16.15 / 16.68 | 18.79 / 19.03 |

Through the server (`oxinfer serve --model m=FILE,device=cpu --parallel 8 --preload`,
`serve_conc.py`, 128 tokens a request, aggregate tok/s, two rounds at load averages 36-52,
which is why every figure is below the section above):

| N | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| before | 44.3 / 49.7 | 75.2 / 82.6 | 111.0 / 142.9 | 191.4 / 254.4 |
| after | 45.9 / 52.5 | 85.2 / 90.6 | 149.8 / 153.5 | 260.3 / 262.4 |

What the rounding changes (`decode_kl`, 512 tokens of `corpus.txt` and of `src/attn.rs` fed one
at a time, the next-token distribution every 8 tokens against f32 activations): KL 5.8e-4 to
8.1e-4 per 256 against 6.2e-4 to 7.8e-4 per 32 on Llama-3.2-1B Q4_K_M, 1.2e-3 to 1.6e-3 against
1.3e-3 to 1.4e-3 on Orpheus 3B Q4_K_M, the argmax the same as f32's at 62-64 of 64 positions
for both. So the per-256 activations are as close to float as the per-32 ones, which is why it
is the default here as on aarch64.

**Half KV caches** (`kv_cache=f16`, `--kv-cache f16`, `QwenModel::set_kv_half`; Qwen-family
and Llama models on the CPU, no GPU backend active). `model::LayerCache` stores keys and
values as IEEE half (rounded to nearest) and one-token, batched and prompt attention
(`kernels::dots`, `kernels::weighted_values`, `attn::attend_shared`, generic over the stored
type) widen the rows as they load them (F16C, 8 or 16 at a time) and do the f32 path's
arithmetic: a half cache gives the bits of an f32 cache holding the rounded values (unit test
over every path). Opt-in; f32 stays the default (see below). After a 4096-token prompt, 32
threads:

| | before | f32 | f16 | llama.cpp |
|---|---|---|---|---|
| Llama-3.2-1B Q4_K_M, `tg=64` | 39.1 / 39.0 | 40.4 / 39.2 | 48.0 / 46.3 | 56.3 |
| Qwen3.5-4B `--quant q4` | | 19.2 / 20.0 | 21.4 / 20.8 | |

`rows_bench` at 4096 tokens (Llama-3.2-1B Q4_K_M, the profile's attention line): one row 8.6
-> 5.4 ms of attention a token (24.6 -> 19.9 ms a step), eight rows 53.9 -> 31.9 ms (74.4 ->
49.9 ms a step: 107.5 -> 160.2 tok/s). Qwen3.5-4B has 8 attention layers of 32, so its cache is
a smaller part of a token's bytes.

What it changes (`examples/kv_half_check`: a prompt, then 256 tokens of the same text fed one
at a time, the next-token distributions of half against f32 caches at every position, then
256 greedy tokens from the prompt with each):

| | prompt | KL mean / max | argmax agrees | greedy tokens before the first difference |
|---|---|---|---|---|
| Llama-3.2-1B Q4_K_M, `corpus.txt` | 3000 | 5.4e-4 / 3.8e-3 | 252 / 257 | 256 / 256 |
| `docs/performance.md` | 3000 | 5.3e-4 / 4.7e-3 | 253 / 257 | 13 / 256 |
| `src/attn.rs` | 3000 | 7.7e-4 / 1.0e-2 | 254 / 257 | 18 / 256 |
| `docs/qwen.md` | 3000 | 7.6e-4 / 3.1e-3 | 253 / 257 | 256 / 256 |
| Qwen3.5-4B q4, `corpus.txt` | 2048 | 5.2e-4 / 3.8e-3 | 256 / 257 | 256 / 256 |
| `src/attn.rs` | 2048 | 2.5e-4 / 5.7e-3 | 254 / 257 | 256 / 256 |

That is the size of the int8 activations' own effect (above), but it moves greedy text on two
of six prompts, and the cache's bytes only matter at long contexts (a 137-token session reads
1 MB of it a token on Llama-3.2-1B, against 0.8 GB of weights); so half caches stay a choice,
for long contexts and many concurrent sessions, where they also halve the caches' memory.

**Where a token's time goes now** (`--profile`, 32 threads, load average 38-42, 128 tokens
after a 17-token chat prompt; bytes are the weights a token streams):

| | tok/s | ms a token | matmuls | attention + DeltaNet | LM head | bytes x tok/s |
|---|---|---|---|---|---|---|
| Qwen3.5-4B bf16 | 7.4 | 133.7 | 127.6 (66 GB/s) | 4.7 | 18.9 | 8.41 GB: 62 GB/s |
| `--quant q8` | 12.5 | 81.1 | 76.9 (62 GB/s) | 3.5 | 11.0 | 4.73 GB: 59 GB/s |
| `--quant q4` | 20.5 | 48.3 | 43.1 (55 GB/s) | 4.0 | 6.0 | 2.37 GB: 49 GB/s |

(The LM head is inside the matmuls' time.) The bf16 and q8 forms run at 79-84% of the 74-75
GB/s read bandwidth, q4 at 65%: its matmuls take less time per byte, so the 24 Gated DeltaNet
steps (3-4 ms: 50 MB of f32 state read and written per token, plus the convolution) and the
parallel regions' fixed costs are a larger part. Orpheus 3B Q4_K_M streams 1.70 GB a token
(1.69 GB of layers, 10 MB of the audio head's 4101 rows of the Q6_K output layer; the 271 MB
embedding table is read a row at a time): 44 tok/s at 75 GB/s, 82 (real time) would need 140
GB/s. Its speech (`--speak`, 16 and 32 threads, a 10.5 s utterance, two rounds): 26.8 / 24.7 ->
28.8 / 26.2 tok/s on 16 threads, 24.0 / 29.9 -> 23.0 / 31.0 on 32 (the tokens differ after the
rounding change: 862 against 883); the time is the memory's, and twice the threads from 16 add
nothing because 16 threads already draw what 32 do (56 against 54 GB/s in the bandwidth test).

Measured and not kept:

- The shared-row kernel (`attn::attend_shared`) for batched steps over long sessions (8 rows of
  8 KV heads on 30 threads take three rounds of tasks, the last with 4): 8 rows at 4096 tokens,
  attention 53.9 -> 70.6 ms (f32) and 31.9 -> 46.5 ms (f16) a step. Its value phase splits
  columns, not keys, so it has the same 64 tasks plus two more parallel regions.
- Value column slices of at least a cache line for half rows (32 values, not 16) in
  `attend_shared`: one row at 4096 tokens, attention 5.3 / 5.3 / 5.2 ms against 5.9 / 5.8 / 5.8,
  three alternated pairs: fewer tasks cost more than the shared lines.
- In the per-256 kernel, the eight sub-block factors made once per token and broadcast with
  `pshufb`, rather than a multiply and a broadcast each: one token 5.82 -> 5.43 ns, eight
  tokens 3.55 -> 4.23 ns per 256 weights.

Where oxinfer is still behind on this machine: **long contexts** (0.69-0.70x of llama.cpp at
4096 tokens on Llama-3.2-1B with the f32 cache, 0.82-0.85x with `kv_cache=f16`: attention
takes 5.4 ms a token where its 134 MB of half rows would take 1.8 ms at 75 GB/s); **short prompts**
(under about a hundred tokens, as in the section above); **Q6_K and Q3_K** decode on few threads
(per 32: their per-256 kernels were no faster on aarch64 either). (Long-context attention since:
[the attention measurements](#x86-64-cpu-long-context-decode-attention-december-2026).)

#### Q6_K decoding on x86-64 (December 21)

Two Q4_K_M GGUFs use Q6_K for the output head and some other projections.
In a one-thread profile those matrices took 69% of OmniCoder-9B's decode time
and 48% of Qwopus-GLM-18B-Healed's. On AVX-512 BW and VNNI the decoder now
multiplies 64 unsigned six-bit weights at a time with `vpdpbusd`. For each group
of 16 weights, it restores the signed dot product by subtracting 32 times
the sum of the quantized activations. The scales and floating-point sums
keep their order.
`wide_q6_rows_match_portable_bit_for_bit` checks one to three activation rows.

Median decode tokens/s before and after, on a shared Threadripper 9970X
running Linux. The changes at 32 threads were within run-to-run variation.

| Q4_K_M checkpoint | 1 thread | 8 threads | 16 threads | 32 threads |
|---|---:|---:|---:|---:|
| OmniCoder-9B | 2.02 → 3.97 | 7.11 → 8.59 | 8.74 → 9.57 | 9.30 → 9.49 |
| Qwopus-GLM-18B-Healed | 1.54 → 2.29 | 4.58 → 4.93 | 4.81 → 4.92 | 5.14 → 5.19 |

A local `ci` build from `65894ce3` switched only the Q6_K rows between AVX2
and VNNI, reversing the order each pair. After a 21-token prompt and one
warmup pass, each pass started from a copy of the prompt state and timed
`QwenModel::forward` and greedy token selection on physical cores. Each model
ran eight pairs of eight steps per thread count, except on one thread,
where it ran six pairs of four steps. All 248,320 logits at every step
matched the warmup bit for bit.

#### Q8_0 decoding on x86-64 (December 21)

Q8_0 rows whose width is a multiple of 256 use the same VNNI dot products.
Flipping the sign bit adds 128 to each weight. The decoder subtracts the
offset in integers and applies the scales to the two halves of each block
before adding them. `wide_q8_rows_match_portable_bit_for_bit` checks the
results against the portable decoder.

The full-model comparison used a local conversion of OmniCoder-9B Q4_K_M.
Both kernels read the same file, with every Q4_K and Q6_K matrix requantized
to Q8_0 using the largest absolute value per 32 weights divided by 127 as
the scale.
With the [Q6_K test setup](#q6_k-decoding-on-x86-64-december-21), median
decode speed in tokens/s was 0.87 → 3.05 on one thread, 4.86 → 6.23 on
eight, 5.99 → 7.04 on sixteen and 6.84 → 6.86 on 32. All logits matched
bit for bit. At 32 threads the difference was within run-to-run variation.

On eight threads with random blocks in Qwen4-35B-A3B's projection shapes,
the two-plane output head (248320 × 2048) took 11.10 → 9.73 ms and the
three-plane attention output (2048 × 4096) 485 → 290 µs. These are single
matrix timings from `matvec_bench` with a 180 MiB ring or at least two
copies per matrix, taking the upper median of ten runs.

#### x86-64 CPU long-context decode attention (December 2026)

The gap left above: one token after 4096 on Llama-3.2-1B spent 5.4 ms in attention with a half
cache, where its 134 MB would stream in 1.8 ms. `attn::bench::decode_layers` reproduces that
step on its own: one-token attention (`attn::attend_shared`, as `model::attention_kv` calls it
for fewer (token, KV head) pairs than threads) over 16 layers' caches laid out as
`model::LayerCache` (`[position][KV head][64]`, 8 KV heads of 4 query heads), a 512 MB buffer
read between steps in place of the weights, with the time of each of the three phases. Before:
f16 5.0-5.2 ms a step, of which scores 2.8-3.1, softmax 0.35, values 1.8-2.0; the plain parallel
reads between steps ran at 65-69 GB/s, so attention drew 26-27 GB/s.

- **Scores by contiguous blocks.** The scores phase gave a task to each (KV head, block of about
  340 keys): a task read 128 bytes (f16) of every 1 KB row. A task now takes a block of about
  43 positions for every KV head, a contiguous stretch of the cache, the heads taking turns by 16
  keys. Scores 2.8-3.1 -> 1.8-1.9 ms a step.
- **Scores 16 keys at a time on AVX-512** (`attn::score_rows_avx512`): two keys share a register
  (8 lanes each), two heads at a time, and the lane sums of 16 keys are transposed so that
  `dot`'s in-order sum of the 8 lanes runs on 16 keys at once, where the AVX2 kernel summed each
  key's lanes one by one. Scores 1.8-1.9 -> 1.4-1.5 ms.

Both keep every operation of the per-head loop in its order: the outputs are bit-identical (the
bench's checksums compare equal; `attn::tests::score_rows_match_dot_bitwise` holds the new
kernel to `dot` for f32 and half keys, and `shared_matches_per_head` now runs half caches too).
Bench, 32 threads, four alternations under the lock (load average 68 to 79), ms a step:

| cache | before | blocks | blocks + AVX-512 scores |
|---|---|---|---|
| f16 | 5.02-5.15 | 3.78-4.03 | 3.42-3.73 |
| f32 | 6.73-7.16 | 6.09-6.46 | 5.81-5.95 |

In the model (`OXINFER_ROWS_CPU=1 OXINFER_ROWS_CTX=4096 OXINFER_ROWS_PROFILE=1 rows_bench`,
Llama-3.2-1B Q4_K_M, one row, 32 threads, `6e0844c` and this build alternated three times, load
average 21 to 40): attention 5.1 / 5.4 / 5.3 -> 3.7 / 3.6 / 4.3 ms a token with `kv_cache=f16`,
7.1 / 7.5 / 7.8 -> 5.7 / 6.1 / 6.8 with f32; the step 18.0 / 19.0 / 18.5 -> 17.2 / 16.7 / 20.0
ms (f16; the last pair ran as the load rose) and 20.0 / 21.2 / 22.1 -> 18.7 / 19.9 / 22.4 (f32).

Measured and not kept: software prefetching of the value rows 16 or 32 rows ahead (f16
3.82-4.06 against 3.87-4.11 without, f32 6.40-6.47 against 6.13-6.50); value slices of 32
columns on AVX-512, a cache line of half values (f16 4.48-4.85 against 4.26-4.62 ms with the
slices of 16, two alternations); in a standalone copy of the kernel, a copy of the values into
per-slice contiguous rows during the scores phase (the copy cost more than the value phase
saved) and one value task per query head (the value phase 2.4-2.6 -> 4.6-6.3 ms).

What is left: the value phase (1.7-1.9 ms f16, 3.0-3.2 f32) and the softmax (0.3). The values'
sums run in key order (the per-head loop's bits), so a task walks every key of its column slice
and the phase cannot split the keys: 32 tasks of 16 columns for this model, each reading 32
bytes of every 1 KB row. A split-K merge (as flash decoding does) would end the bit equality
between one-token steps and the verification passes that take the per-head loop.

#### CPU decode attention: the value phase, and aarch64 (December 2026)

Same bench (`attn::bench::decode_layers`, Llama-3.2-1B shapes, 4096 keys, 16 layers), the
previous build and this one alternated, ms a step:

| machine | cache | before | after |
|---|---|---|---|
| DGX Spark (GB10, 20 threads), load 1 to 3 | f16 | 6.17-6.74 | 4.39-4.91 |
| | f32 | 4.54-4.77 | 4.42-4.62 |
| Threadripper 9970X (32 threads), load 5 to 9 | f16 | 2.90-3.03 | 2.83-2.95 |
| | f32 | 4.96-4.98 | 4.85-4.90 |

- **aarch64 half caches.** The NEON kernels took f32 caches only: with `kv_cache=f16` the scores
  and the values ran on the portable loops. Half keys and values are now widened with FCVTL as
  they load, and the scores take 4 keys at a time (`attn::score_rows_neon`: two heads, the lane
  sums of 4 keys transposed so that `dot`'s in-order sum of the 8 lanes runs on the 4 keys at
  once). On the Spark, f16 scores 1.81-1.84 -> 1.19-1.23 ms, values 3.81-4.40 -> 2.68-3.19.
- **AVX-512 values** (`attn::weighted_rows_avx512`): 16 columns a register, up to 64 columns in one
  pass over the rows. The value phase 1.53-1.58 -> 1.47-1.56 ms (f16) on the 9970X.

Every sum keeps its order, so the outputs are bit-identical to before (the bench's checksums are
equal on both machines, and equal between them; `attn::tests::weighted_rows_match_axpy_bitwise`,
`x86_value_kernels_match_portable_bitwise` and `dots_match_dot_kv_half_bitwise` hold the new
kernels to the scalar loops, on the Spark for NEON).

The x86 value phase is bound by memory, not arithmetic: with half values a 16-column slice is 32
bytes, so two tasks fetch each 64-byte line, and the phase moves about 85 GB/s of lines where
plain parallel reads ran at 79-83 GB/s. Measured and not kept (f16, load 9 to 38): slices of 32
columns (whole lines, 16 tasks: values 1.94-2.46 ms against 1.49-1.52), 64 columns (2.26-2.36
in one pass), blocks of 2 heads (64 tasks, each line fetched by four: 3.04-3.08), software
prefetching 16 to 128 rows ahead (within the noise, also on the Spark, where blocks of 2 heads
took 4.48-4.59 ms against 2.74-2.92). What is left is unchanged: the value phase cannot split
the keys without ending the bit equality described above.

#### CPU decode attention on the M3 Ultra (December 2026)

The same bench on a Mac Studio (M3 Ultra, 24 performance and 8 efficiency cores; a live cluster
member ran on it meanwhile), ms a step (median of 40), builds alternated, 3 to 4 rounds each:

| cache | before the NEON half caches (`0a5230e`) | with them (`85957a8`) | f32 slices of 32 columns |
|---|---|---|---|
| f16 | 5.22-5.30 | 3.13-3.24 | 3.04-3.21 (unchanged: 16 columns) |
| f32 | 3.57-3.63 | 3.40-3.55 | 3.26-3.31 |

- **The half caches** do on the M3 what they did on the Spark: f16 scores 1.42-1.60 -> 1.16-1.19
  ms, values 3.46-3.58 -> 1.71-1.78.
- **f32 value slices of a whole line** (`attn::min_value_slice`, Apple aarch64 only). The value
  phase splits the columns down to slices of 16, 64 bytes of f32, half of an Apple core's
  128-byte cache line, so two tasks fetch each line. Stopping f32 slices at 32 columns: values
  1.99-2.05 -> 1.67-1.77 ms. Half values of 32 or 64 columns (64 or 128 bytes) took 2.92-3.00
  and 2.84-2.95 ms against 2.66-3.03 at 16 (5 rounds), within the noise, so they keep 16; on the
  Spark (64-byte lines) 32-column f32 slices were slower (5.00-6.49 against 4.77-5.32 ms, a
  loaded machine), so only Apple's cores take them.

The checksums are equal in every build (each column's sum keeps its key order).

#### x86-64 CPU: i-quant unpacking, Q2_K prompts, prompt attention (December 21)

The same machine (Threadripper 9970X, 32 cores / 64 threads, AVX-512 with VNNI), `device=cpu`,
shared with other sessions' builds and models (load averages 7 to 95 during these runs, which
is why every comparison below alternates the builds or switches in one binary, and gives each
round). Builds with `--profile ci`. "Before" is `4c45f13` (v0.0.46). The models are unsloth's
GGUFs of Qwen3-4B-Instruct-2507 (UD-IQ1_S, UD-IQ2_XXS, UD-IQ2_M, Q2_K) and the OmniCoder-9B
Q4_K_M of the sections above.

Where the time went first (`--profile`, 32 threads): OmniCoder-9B decoding at 8 threads draws 46
GB/s for its matmuls (the machine reads 52 GB/s on 8 threads), and a 1780-token prompt spends
1.3 of 1.8 ms a token in the int8 GEMM, at about 12 TFLOP/s; the int8 GEMM alone does 660 GOP/s
on one core (`vpdpbusd` peaks at 1290 here: 10 G a second, 2 a cycle, latency 4) and 350 to 480
per core on 16 to 32 threads of this loaded machine. So the dense K-quant files have little left
in decoding, and the measured gaps were elsewhere:

- **The grid i-quants and IQ1 decode in registers.** `kernel_bench` (one thread, 4096 x 4096,
  ns per 256 weights and token) put IQ1_S at 98.6, IQ1_M 103.4, IQ2_S 59.3 and IQ2_XS 48.1
  against 4.2 for Q4_K. IQ2_XS and IQ2_S built their grid indices through array `map` closures
  that LLVM left out of line (a call, with `vzeroupper`, per 32 weights); IQ1_S / IQ1_M had no
  vector unpacker (the scalar `decode_i8`); and the grid i-quants, IQ1 and MXFP4 took a
  per-block match on the format in the four-row decode loop and in the int8 GEMM's row
  unpacking. Now: IQ1_S 16.0, IQ1_M 23.1, IQ2_S 15.8, IQ2_XS 19.1, IQ2_XXS 24.5 -> 19.0,
  IQ3_XXS 29.7 -> 22.9 (eight scalar loads instead of a gather; IQ3_S keeps its gather, which
  was faster there), MXFP4 20.6 -> 10.9. Every unpacker gives `decode_i8`'s bits
  (`avx2_unpack_matches_decode_i8`), so greedy text is unchanged (checked on the three IQ
  files). Qwen3-4B, `parity_bench tg=64 pp=64`, 8 threads, two rounds in turn:

| | tg64 before | after | pp64 before | after |
|---|---|---|---|---|
| UD-IQ1_S | 6.2 / 6.2 | 22.4 / 22.3 | 209 / 211 | 319 / 343 |
| UD-IQ2_XXS | 16.5 / 16.4 | 21.3 / 21.7 | 351 / 317 | 361 / 320 |
| UD-IQ2_M | 9.8 / 9.7 | 20.9 / 20.8 | 259 / 253 | 314 / 326 |

  `matvec_bench` at 8 threads, 4096 x 4096 from a ring larger than the caches: IQ2_XS 521-565
  -> 272-301 us, IQ1_S 1019-1058 -> 201-226, MXFP4 397-398 -> 304-318, IQ3_XXS 395-407 ->
  310-319. The int8 GEMM at 64 tokens (one thread, 2048 x 2048, GOP/s): IQ1_S 218 -> 512,
  IQ1_M 204 -> 423, IQ2_S 289 -> 440, IQ2_XS 310 -> 427, MXFP4 452 -> 530.
- **Q2_K in the int8 prompt GEMM.** Q2_K was the one K-quant left on the f32 GEMM (offsets per
  16 inputs). The int8 activations now also carry exact f32 sums per half block, and rows with
  scales and offsets per 16 add each half's offset term (`I8Layout { sc16, min32 }` both set,
  on x86-64), so Q2_K's dense and grouped expert matrices take the VNNI kernel: within 2e-5 of
  the decode kernels with one plane, 1e-4 and 3e-6 of the float product with two and three
  (`gguf_matches_decode_kernels`, 26 formats now). `gemm_bench`, one thread, 2048 x 2048 x
  512: Q2_K 229-238 -> 470-481 GOP/s. Qwen3-4B Q2_K, pp512 at 32 threads, three rounds: 604 /
  604 / 620 -> 890 / 900 / 886 tok/s. Against the float prompt GEMM
  (`OXINFER_PREFILL_GEMM=exact`, `qwen_greedy_dump`, three prompts of 1500 characters) the
  last prompt position is 2.8e-4 to 1.2e-3 away in KL, the size of the other formats' int8
  rounding above; the 32 greedy tokens after it are the same on one prompt and part after 29
  and 18 on the others.
- **Prompt attention: blocked, and key tiles.** On a 4761-token prompt of Qwen3-4B the
  attention took 2.2 ms a token against 0.8 for the matmuls. A prompt chunk ran one task per
  (token, KV head), each reading every key and value it sees and scoring 8 keys at a time with
  AVX2. It now takes the blocked loop of aarch64 (`model::attention_blocked`: 8 tokens of one
  KV head per task, keys and values by chunks that stay in cache, f32 or half caches), the value
  sums continued in place by the AVX2 / AVX-512 value kernel. With AVX-512 each tile of 16 keys
  is transposed once and scored against every query row of the block (`attn::score_tile16`,
  since renamed `score_key_tile`): lane `j` of `dot`'s eight partial sums is a register of the 16 keys', a multiply then an add
  per element in order, and the eight lanes are added in order, so every score, and every
  output, keeps the bits of one-token attention (`tile_scores_match_dot_bitwise`,
  `prompt_chunk_attention_has_one_token_bits`; the logits of a 9000-character prompt of Qwen3-4B
  are identical to the old loop's). `OXINFER_ATTN_UNBLOCKED=1` and `OXINFER_ATTN_TILES=0` give
  the old loop and the blocked loop without tiles. `model::tests::prompt_attention_bench`
  (ignored; 8 threads on cores 16-23, 8 KV heads of 4 query heads, median of 15, ms):

| chunk | old loop | blocked | blocked, key tiles |
|---|---|---|---|
| 256 tokens after 4096, head size 128 (three rounds) | 80.1 / 81.1 / 81.3 | 37.3 / 37.4 / 37.7 | 25.6 / 25.6 / 26.4 |
| the same, half cache | 48.8 / 44.8 | 35.3 / 34.0 | 22.4 / 22.2 |
| the same, head size 64 | 31.6 / 31.7 | 23.7 / 21.2 | 14.3 / 16.4 |
| 512 tokens from the start | 4.23 / 4.18 | 4.88 / 4.24 | 3.02 / 2.64 |
| 32 tokens after 1000 | 1.33 / 1.29 | 1.05 / 1.27 | 0.66 / 0.66 |
| 256 after 2048, 4 KV heads of 8 | 30.1 / 30.4 | 16.4 / 16.2 | 10.1 / 10.1 |

  The output checksums are the same in every column. In the tiled build the scores take about
  half of the remaining time, the values a third and the softmax a fifth (each phase skipped in
  turn; they overlap). Whole prompts,
  `parity_bench` at 32 threads, the old loop and the new one alternated in one binary, two
  rounds: Qwen3-4B Q2_K pp4096 416 / 420 -> 588 / 568 tok/s (pp512 850 to 900 with both);
  OmniCoder-9B (8 attention layers of 32) pp4096 363 / 325 -> 394 / 342.

Measured and not kept: the int8 GEMM's micro-kernel on two groups of 16 tokens at once (each
broadcast weight quad feeding two `vpdpbusd`s, sixteen chains, the f32 sums in memory): one
thread 2048 x 2048 x 512, Q8_0 and Q4_0 660 -> 710-720 GOP/s, Q4_K and Q6_K level or 5% slower
(the scales per 16 spill), and nothing measurable on 8 or 32 threads of this machine at load 15
to 20. Its epilogue (a conversion, a multiply and a fused multiply-add per row, token group
and block of 32) shares the vector pipes with the `vpdpbusd`s at any blocking, which caps
the kernel near three quarters of the instruction's peak.

#### x86-64 CPU: int8 GEMM scaling, prompt attention, blocks of 32 (December 21, second round)

The same machine and method as the section above (`--profile ci` builds, each comparison
alternating two builds or a switch in one binary, every round given; load averages 5 to 48 from
other sessions). "Before" is `23efa0d7`. Models: OmniCoder-9B Q4_K_M, and unsloth's
Qwen3-4B-Instruct-2507 Q4_K_M and Q4_0.

**Why the int8 GEMM scaled badly.** With `perf` missing, a small `perf_event_open` wrapper
counted user-mode events, and the GEMM's jobs were timed one by one (`gemm_bench`, Q4_K 4096 x
4096 x 512). What it showed:

- Not the clock: a dependent chain of adds on the SMT sibling of a GEMM core reads 5.42 GHz
  with 1, 8, 16 or 31 GEMM threads (the cycles over task-clock ratio, 5.1 / 4.5 / 3.7 / 2.5 GHz,
  counts the threads' waits and was misleading).
- The rounding of the activations before the GEMM took 1.46-1.52 ms on one thread for 512 x 4096
  values: its float `and` / `andnot` / `or` were AVX-512 DQ intrinsics in a function that enables
  F / BW only, so each was a call (14 per block). Integer forms of the same bits: 512-520 us. Its
  tasks (one per group of 16 tokens, 4 for a 64-token chunk) are now split by blocks into up to
  two per thread.
- The activations' buffer started 16 bytes off a cache line (the system allocator), so every
  64-byte load of the micro-kernel spanned two lines; it now starts on one.
- Per call, the first job of each thread took 1.5-2x the others (8 threads: 340-380 us against
  215-235; 32 threads: 420-480 against 235-290). Running the jobs twice in one call takes the
  slowness away from the second run: it is the activations, written by the rounding tasks and
  read by every job from the other cores' caches (other-CCX fills: 0 on one thread, 0.9-1.0 M
  lines per ten calls on 8 or 32). Spreading the jobs over different token groups at the start,
  non-temporal stores of the activations and a prefetch of the next token group did not change
  it measurably. What remains on many threads is that wave and the tail: a call ends with its
  slowest thread, and on 32 threads a 4096-row matrix is four waves of 32-row jobs. The last
  wave now goes in halves of 16 rows.
- Also measured, not kept: a prefetch of the next row group's weights during the current one
  (1-5% slower at 1, 8 and 32 threads), rows / tokens per job of 64 / 256, 128 / 128 and 64 / 128
  (no difference beyond the noise of the shared machine), the activations' 16 x 8 quad
  transposition in registers (512 -> 490 us of rounding, too little to keep).

gemm_bench (GOP/s, rounds alternated; one thread 512 tokens, the rest as named):

| | before | after |
|---|---|---|
| Q4_K 1 thread (rounding fix) | 652 / 652 / 653 | 655 / 665 / 663 |
| Q4_K 1 thread (alignment, against the rounding fix) | 504 / 608 / 620 | 659 / 649 / 668 |
| Q8_0 1 thread (alignment, against the rounding fix) | 664 / 666 / 662 | 703 / 703 / 712 |
| Q6_K 1 thread (the same) | 578 / 573 / 584 | 610 / 613 / 618 |
| Q4_K 32 threads, 64 tokens (rounding fix) | 6518 / 6448 / 6504 | 9148 / 9381 / 9141 |
| Q4_K 32 threads, 4096 x 4096 (last wave in halves) | 11046 / 11020 / 11461 / 10942 | 12228 / 12576 / 12504 / 12849 |
| Q4_K 32 threads, 4096 x 12288 (the same) | 12287 / 11744 / 11323 / 11255 | 13489 / 12682 / 13107 / 13079 |
| Q4_K 32 threads, 24576 x 4096 (the same) | 15115 / 15302 / 15392 / 15355 | 15557 / 15541 / 15271 / 15361 |

Larger matrices scale better (24576 x 4096 at 15.3 TOP/s against 12.5 for 4096 x 4096 at 32
threads): the rounding, the first wave and the tail are costs per call.

**Prompt attention.** In the blocked loop of the section above (`model::attention_blocked`,
x86-64 with AVX-512), timed by phase:

- `fast_exp` left Rust's saturating `fx as i32` to the vectorizer as a scalar conversion and two
  compares per lane: 0.82 ns per value for a softmax's exponentials, now 0.34 (the integer from
  the bits of `fx + 1.5 * 2^23`; `fast_exp_keeps_its_bits` checks a sweep of 4 M values and the
  edges). Every user of `fast_exp` gains.
- A softmax's sum is one chain of adds per row; `kernels::softmax_rows` runs up to eight rows'
  chains side by side, each in its own order (`softmax_rows_match_softmax_inplace`).
- The tasks went token block by token block, so the eight threads read eight KV heads' keys and
  values (35 MB at 4k positions) from memory; they now go KV head by KV head. A tile's 16 x 8
  key transposition is done in registers.
- At that point the scores and values kernels run at about the core's rate for separate 512-bit
  multiplies and adds (`dot`'s bits need both): the tile kernel scores 32 rows x 16 keys x 128 in
  698 ns, 17 multiply-adds a cycle. A kernel with two query rows per register and the keys
  broadcast (bit-exact too, fewer loads) took 1070 ns, and 16-token blocks were not better; not
  kept.

`model::tests::prompt_attention_bench` (8 threads on cores 16-23, median of 15, ms, two rounds;
the checksums are the same in both columns):

| chunk | before | after |
|---|---|---|
| 256 tokens after 4096, head size 128 | 26.28 / 25.80 | 17.63 / 17.63 |
| the same, half cache | 21.87 / 21.66 | 16.66 / 16.74 |
| the same, head size 64 | 13.96 / 13.93 | 9.85 / 9.75 |
| 512 tokens from the start | 2.64 / 2.63 | 2.09 / 2.10 |
| 32 tokens after 1000 | 0.66 / 0.65 | 0.52 / 0.52 |
| 256 after 2048, 4 KV heads of 8 | 10.13 / 10.06 | 7.98 / 7.98 |

Per run of the first case (thread-ms): scores 95 -> 71, softmax 44 -> 16, values 67 -> 53.

**Whole prompts** (`parity_bench` at 32 threads, runs alternated): the GEMM and attention
changes before the last-wave split (best of 2 per run), then the split alone (median of 3 per
run):

| | before | GEMM + attention | + last wave in halves |
|---|---|---|---|
| OmniCoder-9B pp512 | 629 / 665 | 664 / 670 | 664 / 663 / 645 -> 700 / 710 / 698 |
| OmniCoder-9B pp4096 | 610 / 597 | 628 / 675 | |
| Qwen3-4B Q4_K_M pp512 | 983 / 946 | 1041 / 1018 | 945 / 983 / 950 -> 1039 / 1001 / 1008 |
| Qwen3-4B Q4_K_M pp4096 | 607 / 604 | 684 / 686 | |

**Blocks of 32 in decoding.** Q4_0, Q4_1, Q5_0, Q5_1 and IQ4_NL rows went through the AVX2
kernels (unpack to int8 in memory, then `maddubs`) at 10-15 ns per 256 weights against 4.2 for
Q4_K. With AVX-512 VNNI they now have the treatment of Q8_0 and Q6_K (`rows_b32`): two blocks'
weights unpacked into one register as unsigned bytes (nibbles by a two-register permute, Q5's
fifth bits from a 64-bit mask, IQ4_NL's values by a byte shuffle, plus 128), `vpdpbusd` against
the activations, the bias times each 16 activations' sum taken off in integers, and `dot_row`'s
floating-point order (with Q4_1 / Q5_1's offsets after each block's products), two rows side by
side; `wide_block32_rows_match_portable_bit_for_bit` checks one to three activation rows. A
decode step streams its weights from memory, and two interleaved rows defeated the hardware
prefetcher on large matrices (an LM head of 151936 x 2560 on one thread: 18.5 ns against 11.0
for the AVX2 kernels); each pass now prefetches the same blocks four rows on (7.3 ns). Two
tokens take this kernel too instead of the lanes (Q4_0 4.8 against 10.6 ns per token).

`kernel_bench`, one thread, 4096 x 4096, one token, ns per 256 weights, two rounds:

| | AVX2 | VNNI |
|---|---|---|
| Q4_0 | 12.14 / 12.17 | 6.67 / 6.68 |
| Q4_1 | 13.15 / 13.17 | 7.79 / 7.77 |
| Q5_0 | 12.12 / 11.98 | 8.49 / 8.62 |
| Q5_1 | 14.88 / 14.91 | 9.94 / 10.11 |
| IQ4_NL | 9.97 / 9.95 | 7.18 / 7.17 |

Qwen3-4B Q4_0, `parity_bench tg=64`, `OXINFER_B32=0` / `1` alternated, threads on cores from 16:
1 thread 4.6 / 4.8 -> 8.6 / 8.6 tok/s, 4 threads 14.7 / 14.3 -> 17.2 / 18.0, 8 threads 18.9 /
18.7 -> 19.5 / 19.5 (memory-bound there).

Measured and not kept: Q2_K on the same VNNI scheme (two rows side by side) took 17.5 ns
against 9.3: its 32 dependent additions per super-block and row (16 products, 16 offsets) need
the four rows per register of the AVX2 kernel. IQ3_S was not touched.

#### x86-64 CPU: several tokens per pass, IQ3 / IQ2_XXS grids in registers, half caches on aarch64 (December 22)

The same machine and method as the sections above (Threadripper 9970X, `--profile ci` builds,
each comparison alternating two builds or a switch in one binary, every round given; load
averages 5 to 12 from other sessions). "Before" is `bd11d965`. Models: unsloth's
Qwen3-4B-Instruct-2507 GGUFs (Q4_0, Q8_0, Q2_K, UD-IQ3_XXS, UD-IQ2_XXS, and Q4_K_M on the Spark)
and OmniCoder-9B Q4_K_M. Every kernel change below keeps the bits of the one-token kernel
(`dot_row`'s order), so a pass of 2 to 7 tokens (several rows of a batch, a speculative
verification) still reproduces one-token decoding bit for bit.

**Several tokens per pass.** From three tokens on, every format went side by side in the token
lanes (`rows_lanes`), from two for Q8_0, Q2_K, MXFP4 and the blocks of 32. Measured per token
count (`kernel_bench`, one thread, 4096 x 4096, ns per 256 weights and token), the VNNI row
kernels, which unpack each row once for all the tokens of a group, are faster up to 7 tokens:

- `rows_b32` (Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL), `rows_q8` and `rows_q6` take any column group;
  from four tokens on, the eight (Q8_0, blocks of 32) or sixteen (Q6_K) additions of a
  super-block's sums into each token's total run with the tokens in the lanes of one register
  (the sums transposed), in the scalar loop's order. Up to 7 tokens go to them
  (`OXINFER_COLS`), in one group whatever the activations' size (7 tokens of 9728 inputs had
  been two groups, each unpacking every row).
- Three tokens take the lanes only for MXFP4; the others' four-row kernels or VNNI kernels are
  faster there. Two tokens never take them (`OXINFER_LANES2=all` to compare).

| tokens | 2 | 3 | 4 | 5 | 7 |
|---|---|---|---|---|---|
| Q4_0, before / after | 4.82 | 7.00 -> 4.39 | 5.46 -> 3.25 | 4.45 -> 3.00 | 3.23 -> 2.88 |
| Q5_1 | 6.76 | 9.30 -> 5.55 | 6.81 -> 4.44 | 5.51 -> 4.09 | 4.01 -> 3.94 |
| Q8_0 | 9.68 -> 4.28 | 6.69 -> 4.31 | 5.11 -> 2.59 | 4.14 -> 2.35 | 2.93 -> 2.10 |
| Q6_K | 5.06 | 6.60 -> 4.65 | 5.16 -> 2.98 | 4.06 -> 2.70 | 3.05 -> 2.22 |
| Q2_K | 10.59 -> 7.18 | 7.41 -> 6.50 | 5.62 | 4.55 | 3.19 |
| Q3_K / IQ4_XS | 7.06 / 6.77 | 7.37 -> 6.32 / 7.05 -> 6.29 | 5.6 / 5.4 | | |

At 8 tokens the lanes are level or ahead (Q4_0 2.77 against 2.83). On 8 threads and a matrix
streamed from memory (151936 x 2560) Q4_0 goes 0.92 -> 0.73 at 4 tokens and 0.52 -> 0.42 at 7.
Passes of 2 to 7 tokens (`parity_bench pp=N`, 8 threads on cores 16-23, median of 5, tok/s, two
rounds):

| | pp2 | pp3 | pp5 | pp7 |
|---|---|---|---|---|
| Qwen3-4B Q4_0 | (two tokens already took `rows_b32`) | 45.8 / 45.7 -> 59.7 / 58.4 | 75.2 / 75.1 -> 98.0 / 95.5 | 103.4 / 103.2 -> 124.8 / 122.8 |
| Qwen3-4B Q8_0 | 18.6 / 18.9 -> 23.9 / 22.3 | 30.3 / 27.8 -> 34.4 / 32.8 | 50.5 / 46.1 -> 57.3 / 53.0 | 67.4 / 63.7 -> 76.1 / 70.4 |
| Qwen3-4B Q2_K | 34.2 / 35.2 -> 42.0 / 42.9 | 44.6 / 49.2 -> 46.6 / 52.7 | 73.5 / 81.0 -> 73.4 / 80.0 | |
| OmniCoder-9B Q4_K_M | 18.4 / 18.3 -> 18.4 / 18.9 | 25.1 / 25.7 -> 27.7 / 27.8 | 40.5 / 41.7 -> 43.8 / 44.5 | 52.6 / 55.5 -> 57.4 / 57.7 |

(The Q4_0 row: `OXINFER_B32_COLS=2` / `7` in one binary, the first commit's switch, since
renamed `OXINFER_COLS`; the others: the builds before and after the second commit.)

**IQ3_XXS, IQ3_S and IQ2_XXS.** These went through the AVX2 kernels, each block unpacked to int8
in memory (IQ3_S's grid entries by an 8-wide gather), at 19 to 24 ns per 256 weights. With
AVX-512 VNNI and VBMI they take row kernels of the Q6_K kind (`rows_iq3`, `rows_iq2xxs`): the
signs (IQ*_XXS: each 7-bit field and its parity, computed eight words at a time) applied as a
byte mask with an offset that makes the weights unsigned for `vpdpbusd`, taken off again in
integers. For IQ3 the 64 grid indices of a super-block look up each byte of the grid with
`vpermi2b` (the grid stored by byte, 128 entries per register pair; IQ3_S's ninth bit picks one
of two halves), and the four byte planes are interleaved back into entries in order: 13 ns,
where a 16-wide gather in its place took 20 and sixteen scalar loads 23. IQ2_XXS (8-byte entries)
takes one 64-bit gather per 64 weights. `OXINFER_IQ3=0` keeps the AVX2 kernels;
`wide_iq3_rows_match_portable_bit_for_bit` checks 1 to 8 tokens.

| ns per 256 and token | t1 | t2 | t3 | t4 | t7 |
|---|---|---|---|---|---|
| IQ3_XXS | 22.68 -> 13.25 | 13.45 -> 8.23 | 10.68 -> 7.12 | 8.85 -> 4.69 | 5.26 -> 3.49 |
| IQ3_S | 23.70 -> 13.04 | 13.99 -> 7.62 | 10.97 -> 6.75 | 8.62 -> 4.54 | 5.02 -> 3.30 |
| IQ2_XXS | 18.85 -> 15.75 | 11.44 -> 9.58 | 9.27 -> 7.98 | 7.91 -> 5.56 | 4.61 -> 3.84 |

`parity_bench`, 8 threads on cores 16-23, median of 5, tok/s, `OXINFER_IQ3=0` / `1`, two rounds:
Qwen3-4B UD-IQ3_XXS (IQ3_XXS and IQ3_S, IQ2_S / IQ2_XS for q and k) tg64 18.6 / 18.5 -> 21.9 /
21.9, pp2 32.6 -> 40.4, pp3 42.2 -> 52.0, pp5 64.5 -> 83.4, pp7 89.5 -> 91.5 (pp7 moves within
87-94 with any of these switches: something other than these matrices bounds it); Qwen3-4B
UD-IQ2_XXS tg64 19.6 / 20.0 -> 21.5 / 20.5, pp5 68.7 / 66.0 -> 81.2 / 83.7, pp7 94.3 / 96.1 ->
104.5 / 102.1.

**Half caches on aarch64.** The prompt attention changes of the section above (`fast_exp`'s
integer step, `softmax_rows`, KV-head task order) are portable code, so the Spark had them
already: `model::tests::prompt_attention_bench` (DGX Spark, 8 threads, median of 15, ms, the
build before them / after, two rounds) 256 tokens after 4096 50.95 / 50.99 -> 49.65 / 49.46,
half cache 324.7 / 326.1 -> 292.3 / 293.4, head size 64 28.12 / 27.97 -> 27.21 / 27.34; 512
from the start, 32 after 1000 and 4 KV heads of 8 level. The half-cache case showed the gap:
the NEON kernels of `kernels::dots` and `weighted_values` took f32 caches only, so a half cache
went to the per-(token, KV head) loop with the scalar `dot_kv`. They now load through
`KvElem::ld4` (f16: the FCVTL widening of the decode attention, exact) and half caches take the
blocked loop too; `half_cache_matches_f32_cache_of_rounded_values` and the other attention
tests pass on the Spark. Same bench, before / after, two rounds:

| chunk, half cache | before | after |
|---|---|---|
| 256 tokens after 4096, head size 128 | 290.8 / 292.5 | 52.9 / 53.3 |
| the same, head size 64 | 152.4 / 152.5 | 30.3 / 30.5 |
| 512 tokens from the start | 35.65 / 35.67 | 6.45 / 6.51 |
| 32 tokens after 1000 | 8.76 / 8.80 | 2.96 / 2.97 |
| (f32 cache, 256 after 4096) | 50.20 / 50.34 | 50.41 / 50.43 |

Qwen3-4B Q4_K_M on the Spark, `parity_bench kv_cache=f16`, default threads, median of 2, two
rounds: pp512 264.0 / 260.0 -> 404.6 / 407.8, pp4096 64.8 / 64.8 -> 216.7 / 216.8 tok/s (an f32
cache: 234.2 -> 233.5). The Spark's live server holds `~/oxinfer-work/heavy.lock` there, so these
ran beside it (idle, load 1-4) rather than under the lock.

**Small matrices in the int8 prompt GEMM, measured and not kept.** In OmniCoder-9B's pp512 at 32
threads (timers around each call), the activations' rounding takes 180-190 us per call of 512
x 4096 and 520-580 us for 512 x 12288 (7% of the GEMMs' time, 1.3-6.8 ms a call): its 64 tasks
take a median of 74 us each against about 8 us of arithmetic, and in `gemm_bench` 36-43 us at 32
threads against 15 for twice the work on one, 17.6 us on 8 threads of one CCD against 28 on 8
threads spread over the four. The GEMM itself shows the same: 8 threads on one CCD 5310 GOP/s
(the single thread's 664 times 8), spread over four 4670; 16 threads on two CCDs 8150. So the
cost is data moving between the CCDs. Not changed by: a software prefetch of the rounding's
next blocks (4 and 16 ahead), non-temporal stores of the rounded activations (in the model;
in `gemm_bench` 77 -> 32 us on two CCDs but 43 -> 48 on four), or running the rounding tasks
first in the GEMM's own pool region, each GEMM job waiting only for the blocks it reads
(`gemm_bench` 4096 x 4096 x 512 at 32 threads 12.7-12.9 TOP/s either way; OmniCoder pp512 701 /
693 / 707 against 678 / 697 / 694). The q / k / v and gate / up matmuls already share one
rounding (one call with several jobs).

Also not kept: eight rows per register in place of four for the formats of `rows4` (Q2_K, Q3_K,
IQ4_XS, the IQ2 and IQ1 formats; the same bits): Q2_K 9.25 -> 8.60 ns in `kernel_bench`, the others
1-3%, but Qwen3-4B Q2_K tg64 at 8 threads 23.9 / 23.0 -> 21.7 / 21.4 (eight interleaved row
streams, as two did for the blocks of 32 before their prefetch).

#### x86-64 CPU: IQ2 / IQ1 grids in registers, IQ3 at 8 tokens; aarch64 key tiles (December 22, second round)

The same machine and method as the section above (Threadripper 9970X, `--profile ci` builds,
comparisons alternated, every round given; load averages 17 to 50 from other sessions, so the
whole-model rows below move by 10-20% between rounds). "Before" is `75dbb841`. Models:
unsloth's Qwen3-4B-Instruct-2507 GGUFs (UD-IQ1_S, UD-IQ2_XXS, UD-IQ2_M, UD-IQ3_XXS; Q4_K_M on
the Spark).

**IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S and IQ1_M.** These went through the AVX2 four-row kernels (IQ2_XXS
through a VNNI kernel with a 64-bit gather per 8 entries) at 16 to 32 ns per 256 weights for one
token. Every byte of these grids is one of three values (8, 25, 43; IQ1: -1, 0, 1), so an
8-value entry is a 16-bit code, stored as two byte planes. With AVX-512 VBMI a VNNI row kernel
(`rows_grid`) looks up the indices of two rows' super-blocks together: each plane by `vpermi2b`
(128 entries per register pair, the tables picked by the indices' high bits: 2 for IQ2_XXS, up
to 16 for IQ1's 2048 entries), one `vpermi2b` putting each entry's code in a 64-bit lane,
`vpmultishiftqb` moving field `k` to byte `k` and `vpermb` turning the fields into weights (a
second table where a sign is set, or for IQ1's `- 1` delta), plus 64 so that `vpdpbusd` takes them
unsigned (taken off again in integers by the activations' sums). The floating-point products and
sums are `dot_row`'s, so the bits are the one-token kernel's (`wide_grid_rows_match_portable_bit_for_bit`).
`OXINFER_GRID=0` keeps the AVX2 kernels.

| ns per 256 and token | t1 | t2 | t4 | t8 |
|---|---|---|---|---|
| IQ2_XXS | 22.3 -> 10.6 | 9.9 -> 7.7 | 5.6 -> 5.3 | 4.2 -> 3.3 |
| IQ2_XS | 28.4 -> 11.2 | 11.6 -> 7.6 | 9.9 -> 4.4 | 4.0 -> 2.7 |
| IQ2_S | 16.1 -> 12.4 | 15.2 -> 7.5 | 9.1 -> 4.2 | 3.5 -> 2.7 |
| IQ1_S | 23.5 -> 12.5 | 10.3 -> 8.8 | 7.0 -> 4.8 | 3.6 -> 2.9 |
| IQ1_M | 23.2 -> 12.4 | 13.7 -> 8.6 | 8.4 -> 4.7 | 4.3 -> 2.9 |
| IQ3_XXS | 13.4 -> 13.4 | 8.3 -> 8.5 | 4.8 -> 4.7 | 4.6 -> 2.7 |
| IQ3_S | 13.2 -> 13.2 | 7.8 -> 7.9 | 4.6 -> 4.5 | 4.5 -> 2.8 |

(`kernel_bench`, one thread, 4096 x 4096, the second of two rounds.) Two rows read side by side
defeat the hardware prefetcher, as they did for the blocks of 32: both this kernel and IQ3's now
fetch the same super-blocks four rows ahead (an LM head of 151936 x 2560 on one thread: IQ2_XS
13.8 -> 10.9, IQ3_XXS 17.9 -> 13.5 ns; IQ1_S 12.5 either way).

**IQ3 (and the grids) at 8 tokens and more.** The token lanes (`rows_lanes`) unpack each row
before multiplying it, and IQ3's unpacker was the AVX2 one (eight scalar loads or a gather per 32
weights). Every grid format and IQ3 now unpacks in registers too (`unpack_grid`, with the
lookups above and IQ3's `vpermi2b` byte planes; `grid_unpack_matches_decode_i8`), which is what
moved the t8 column above. With it the lanes overtake the column kernels earlier, so these
formats now take the lanes from 6 tokens (the others from 8):

| ns per 256 and token, columns / lanes | t4 | t5 | t6 | t7 |
|---|---|---|---|---|
| IQ2_XS | 4.4 / 5.1 | 3.9 / 4.2 | 3.5 / 3.5 | 3.5 / 3.0 |
| IQ1_S | 4.8 / 5.5 | 4.6 / 4.5 | 3.9 / 3.7 | 3.8 / 3.3 |
| IQ3_XXS | 4.7 / 5.2 | 4.1 / 4.2 | 3.6 / 3.5 | 3.4 / 3.1 |

The int8 prompt GEMM uses the same unpacker; at 16 and 64 tokens it changed nothing measurable
(the unpacking is shared by all of a job's tokens). IQ1_S / IQ1_M at 16 tokens stay at 9-10 ns
there against 3.6-3.9 for the IQ2 formats, for a reason not looked into.

`parity_bench`, 8 threads on cores 16-23, median of 5, tok/s, the two builds alternated, two
rounds:

| | tg64 | pp2 | pp5 | pp7 |
|---|---|---|---|---|
| UD-IQ1_S | 22.1 / 22.0 -> 30.0 / 31.2 | 38.4 / 37.3 -> 46.5 / 47.8 | 77.1 / 74.9 -> 94.5 / 95.2 | 100.9 / 101.6 -> 123.0 / 126.3 |
| UD-IQ2_XXS | 21.1 / 21.1 -> 32.2 / 31.4 | 37.7 / 33.8 -> 50.6 / 50.4 | 79.9 / 72.7 -> 104.0 / 104.0 | 99.4 / 99.9 -> 118.8 / 120.1 |
| UD-IQ2_M | 19.3 / 20.0 -> 25.0 / 26.3 | 31.5 / 28.6 -> 44.4 / 44.2 | 66.1 / 67.1 -> 85.4 / 102.8 | 87.2 / 88.4 -> 102.2 / 119.4 |
| UD-IQ3_XXS | 21.5 / 20.0 -> 23.9 / 24.2 | 40.0 / 28.6 -> 47.9 / 40.9 | 85.0 / 75.3 -> 94.9 / 81.9 | 106.0 / 92.7 -> 111.4 / 105.9 |

The logits of all four files (`qwen_greedy_dump`, a one-sentence prompt in one pass and in chunks of
5 and 8, then 24 greedy tokens) are identical bit for bit with `OXINFER_GRID=0 OXINFER_IQ3=0` and
with the new kernels.

**Key tiles on aarch64.** The x86-64 prompt attention scores a tile of 16 transposed keys
against every query row of a block (`attn::score_key_tile`); the Spark kept per-row scores
(`kernels::dots`). It now has a NEON tile of 4 keys: lane `j` of `dot`'s eight partial sums is
a register of the 4 keys' (`vmulq_laneq` by the query's element, then an add), the lanes added in
order, so the scores keep one-token attention's bits with f32 and f16 caches
(`tile_scores_match_dot_bitwise` and `prompt_chunk_attention_has_one_token_bits` pass there; an
FMA in their place fails both). Two query rows per pass: three hold 24 of the 32 registers in
sums and spill (47 against 41 ms below). `model::tests::prompt_attention_bench` (DGX Spark, 8
threads, median of 15, ms, `OXINFER_ATTN_TILES=0` / `1` in one binary, two rounds, run while the
live server was idle at load 1-5, `nice 10`; the checksums are the same in both columns):

| chunk | per-row scores | key tiles |
|---|---|---|
| 256 tokens after 4096, head size 128 | 49.82 / 50.05 | 41.03 / 41.06 |
| the same, half cache | 52.89 / 53.19 | 42.25 / 42.13 |
| the same, head size 64 | 27.21 / 27.20 | 23.31 / 23.40 |
| 512 tokens from the start | 5.77 / 6.15 | 5.80 / 5.35 |
| 32 tokens after 1000 | 2.57 / 2.33 | 2.00 / 2.00 |
| 256 after 2048, 4 KV heads of 8 | 23.06 / 23.00 | 19.70 / 19.88 |

Qwen3-4B Q4_K_M on the Spark, `parity_bench`, default threads, median of 2, two rounds: pp4096
232.3 / 230.5 -> 254.3 / 252.7 tok/s, with `kv_cache=f16` 197.9 / 215.2 -> 247.6 / 246.4; pp512
415 / 411 -> 421 / 419. These cores' separate multiplies and adds (no FMA, for the bits) bound
both kernels: 256 after 4096 does 430 GFLOP/s on 8 threads with tiles.

**The int8 GEMM's activations between CCDs, not tried.** The section above found that the first
job of each thread pulls the rounded activations from the other CCDs' caches. A job reads every
token's activations for its rows (512 tokens a job), so only splitting the jobs by tokens could
keep a CCD on the activations it rounded, at the cost of unpacking and reading every weight row
once per CCD; rounding a copy per CCD would instead pull the f32 inputs, four times the bytes,
across the CCDs; and the pool hands out tasks dynamically to unpinned threads, so neither the
rounding nor the jobs have a CCD to keep to. Nothing cheap was left to try.

#### x86-64 CPU: one to three tokens of the i-quants, IQ1 in the f32 GEMM (December 22, third round)

The same machine and method as the sections above (Threadripper 9970X, `--profile ci` builds,
comparisons alternated, every round given; load averages 10 to 120 from other sessions, which
moved the 8-thread rows below by up to 20% between rounds). "Before" is `b2b0b3fb`. Models:
unsloth's Qwen3-4B-Instruct-2507 GGUFs UD-IQ1_S, UD-IQ2_XXS and UD-IQ3_XXS (whose attention q / k
are IQ2_S and IQ2_XS); a DGX Spark for aarch64.

**Where one token's time went.** After the round above, the VBMI row kernels took 11 to 14 ns per
256 weights for one token against 6.2 for Q6_K. A user-mode `perf_event_open` count gave 2.9
instructions a cycle on IQ2_XXS, and `llvm-mca` spread the loop's work over all four vector
pipes, so it was the instruction count, not one unit. Three costs were not the lookups:

- **The sum of each super-block's 16 products** (`dot_row`'s order: `a += ((0 + t0) + t1) + ... +
  t15`) was a scalar chain of 16 dependent additions per super-block and row. `Folds` keeps a
  chain's products for up to 8 super-blocks and sums them with the super-blocks in the lanes
  (`add_groups_by_column`, the same order in each lane), then adds the 8 sums in order: the same
  bits, one dependent addition per super-block (grid formats, IQ3 and Q6_K, fewer than four tokens).
- **IQ2_XXS / IQ2_XS / IQ3_XXS signs.** The parity bit of each 7-bit sign field
  (`KSIGNS_IQ2XS`) was computed (shifts, masks and three xor-folds per field, about twenty
  operations per super-block); `vpmultishiftqb` (or a shift and a narrowing for IQ2_XS) now puts
  each field in a byte and `vpermi2b` looks the 128-byte table up.
- **Smaller ones:** the negated weights by a masked byte subtraction instead of a second `vpermb`;
  IQ3's two rows of a pair unpacked before their products (as the grid kernel does); a row pair's
  outputs stored without the `memcpy` call LLVM made of the loop (with `vzeroupper`, then every
  constant reloaded); the `Folds` set up once per call.

`kernel_bench`, one thread, 4096 x 4096, ns per 256 weights and token, best of three alternated
runs (the build before the last of these changes, which is worth 1-5% on rows of 2560):

| | t1 | t2 | t3 | t4 | t8 |
|---|---|---|---|---|---|
| IQ2_XXS | 10.83 -> 6.12 | 7.67 -> 5.01 | 7.13 -> 4.85 | 4.35 -> 3.93 | 2.69 -> 2.57 |
| IQ2_XS | 10.78 -> 6.89 | 7.55 -> 5.40 | 6.41 -> 5.03 | 4.35 -> 4.01 | 2.68 -> 2.66 |
| IQ2_S | 10.77 -> 6.97 | 7.41 -> 5.79 | 6.34 -> 5.12 | 4.26 -> 4.15 | 2.66 -> 2.66 |
| IQ1_S | 12.27 -> 9.27 | 8.87 -> 6.66 | 7.47 -> 6.22 | 4.76 -> 4.71 | 2.87 -> 2.84 |
| IQ1_M | 12.28 -> 9.56 | 8.91 -> 6.79 | 7.33 -> 6.06 | 4.72 -> 4.72 | 2.89 -> 2.87 |
| IQ3_XXS | 13.56 -> 6.98 | 8.41 -> 5.60 | 7.12 -> 5.26 | 4.62 -> 4.03 | 2.73 -> 2.60 |
| IQ3_S | 13.49 -> 8.62 | 7.81 -> 6.49 | 6.71 -> 6.10 | 4.52 -> 4.55 | 2.83 -> 2.84 |
| Q6_K | 6.21 -> 6.03 | 5.06 -> 3.43 | 4.61 -> 3.72 | 2.96 -> 2.97 | 2.63 -> 2.62 |

The logits of the three files (`qwen_greedy_dump`, a one-sentence prompt in one pass and in
chunks of 5 and 8, then 24 greedy tokens) are identical bit for bit before and after, and
`wide_*_rows_match_portable_bit_for_bit` now also run rows of 10 super-blocks (one flush of 8
and a remainder). `parity_bench`, threads on cores from 16, median of 5, tok/s, the two builds
alternated, three rounds:

| | 2 threads tg64 | pp2 | pp3 | 8 threads tg64 | pp2 | pp3 |
|---|---|---|---|---|---|---|
| UD-IQ1_S | 10.3 / 8.6 / 10.2 -> 12.2 / 9.5 / 12.8 | 14.9 / 13.8 / 15.0 -> 17.7 / 13.7 / 17.8 | 17.8 / 17.2 / 17.8 -> 20.1 / 15.7 / 19.5 | 31.0 / 31.1 / 31.5 -> 35.2 / 35.4 / 35.6 | 47.6 / 48.0 / 48.3 -> 55.7 / 55.2 / 56.1 | 61.4 / 62.0 / 62.3 -> 67.8 / 69.2 / 66.3 |
| UD-IQ2_XXS | 11.1 / 10.4 / 10.2 -> 16.4 / 14.3 / 16.7 | 16.3 / 15.4 / 14.9 -> 19.1 / 17.4 / 16.9 | 18.4 / 17.4 / 17.5 -> 20.4 / 18.7 / 18.5 | 32.9 / 32.5 / 33.0 -> 35.5 / 35.1 / 36.1 | 51.2 / 51.8 / 51.8 -> 58.5 / 59.8 / 66.6 | 61.2 / 61.5 / 61.6 -> 67.5 / 75.6 / 76.8 |
| UD-IQ3_XXS | 9.1 / 8.1 / 9.1 -> 10.6 / 9.9 / 11.3 | 15.1 / 13.9 / 15.2 -> 17.7 / 15.4 / 18.1 | 17.3 / 16.3 / 17.4 -> 20.8 / 18.3 / 21.1 | 26.4 / 25.6 / 26.4 -> 24.5 / 24.5 / 25.3 | 48.3 / 47.4 / 48.3 -> 44.7 / 49.9 / 51.0 | 58.5 / 57.5 / 58.3 -> 64.1 / 66.2 / 66.5 |

UD-IQ3_XXS decoding at 8 threads is the one row that did not gain: in the calmer runs (load 13
to 15, best of 5) 26.2 / 26.3 / 26.2 against 25.6 / 25.5 / 24.8 with all the changes. With
`OXINFER_GRID=0` (its IQ2_S / IQ2_XS q and k on the AVX2 kernels) both builds give 24.2 to 24.7,
so the difference is in those rows; yet `kernel_bench` on their shapes (1024 and 4096 x 2560, 8
threads) and on IQ3_XXS streamed from memory (77824 x 2560, 20480 x 9728) has every kernel faster
(IQ2_S 2.43 -> 1.98 and 1.73 -> 1.30 ns, IQ3_XXS 1.73 -> 1.50). Not explained (see the fourth
round below: with drafting the after build is ahead; plain decoding stays 2-3% behind, with the
grid switch off too).

**IQ1 "at 9-10 ns in the prompt GEMM" was the f32 GEMM.** `kernel_bench`'s 16-token column
runs the exact f32 prompt GEMM, not the int8 one; there IQ1_S and IQ1_M had no AVX2 or NEON
dequantization and went through the scalar `dequantize_row`. In the int8 GEMM (what a language
model's prompt takes) IQ1 was already level with the IQ2 formats (`gemm_bench` 2048 x 2048 x 64,
one thread: IQ1_S 565, IQ1_M 500, IQ2_XS 521 GOP/s, the same after). IQ1 now dequantizes as the
others: `dl * (g +- 1/8)` is `(dl / 8) * (8 g +- 1)` in one rounding (`dl`, an f16 times an odd
number below 16, is exact), so the unpacked int8 values times the scale per 16 give
`dequantize_row`'s bits (`avx2_dequantization_matches_reference`,
`row_dequantization_paths_agree` on x86-64 and the Spark). With VBMI the grid formats and IQ3
also unpack eight super-blocks at a time in registers for it. `kernel_bench` t16 (f32 GEMM),
best of three: IQ1_S 9.14 -> 3.42, IQ1_M 10.52 -> 3.43, IQ2_XXS 3.84 -> 3.28, IQ3_XXS 4.07 ->
3.30; on the Spark (one X925 core) IQ1_S 8.13 / 8.14 -> 4.85 / 4.83, IQ1_M 8.34 / 8.34 -> 4.98
/ 4.97. The Spark's NEON decode kernels were not changed (IQ1_S, IQ1_M, IQ2_XXS and IQ3_XXS t1
level: 7.1, 8.5-8.7, 7.2, 12.2 ns on an X925 core).

Measured and not kept: the next super-block's lookups issued a loop iteration ahead (software
pipelining, -3% to +5% by format); each token's offsets and scales taken once for both rows of a
pair (no change: LLVM already shared them); a 64-bit gather per 8 IQ1 entries in place of its 16
`vpermi2b` tables (0.9 cycles per element measured, about twice the lookups' cost). A layout of
the weights with each group of 16 across the four `vpdpbusd` registers would drop
`dot_16x16`'s reduction (an upper bound of 5-15% at one token, measured without the rest), but it
needs the activations transposed per token and the sign masks laid out again per block, which
cost about what it saves at one token.

#### aarch64 NEON: IQ3 / IQ2_XS / IQ2_S rows; the x86-64 IQ3_XXS decode re-measured (December 22, fourth round)

Machines: a DGX Spark (GB10; one X925 core is cores 5-9 / 15-19, `taskset`), and the
Threadripper 9970X of the sections above. "Before" is `d26ad64c`. Models: unsloth's
Qwen3-4B-Instruct-2507 UD-IQ3_XXS (IQ3_XXS, IQ3_S, IQ2_S / IQ2_XS q and k) and UD-IQ2_M (mostly
IQ2_S, IQ3_S).

**One-token rows on NEON.** IQ3_XXS, IQ3_S, IQ2_XS and IQ2_S took the generic one-row `sb16`
kernel (unpack 16 vectors, sums per 16). They now have row kernels of the IQ2_XXS kind: the
activation vectors loaded once for two rows, one SDOT chain per 32 (IQ3: one scale per 32) or one
per 16 with its scale by a table lookup (IQ2_XS, IQ2_S), IQ3_S / IQ2_S grid indices formed as
vectors and read back four to a 64-bit word, and the signs as +1 / -1 bytes loaded from a table
and multiplied. The ideas of the x86 round mostly did not carry over: the NEON kernels already
sum in f32 lanes (two dependent FMAs per super-block, no chain of 16 to cut), and sign parity
computed in vectors (`CNT`) lost to the table. Measured on the X925 (removing parts of the kernel
one at a time): the kernels run near 9 instructions a cycle and are bound by the vector pipes,
so whatever moves work to loads wins and whatever moves it to vector operations loses:

| IQ3_XXS t1, ns per 256 | |
|---|---|
| `sb16` | 12.5 |
| two rows, sign masks from parity bits computed with `CNT` | 11.5 |
| the same, signs from the `KSIGNS_PM` table (kept) | 10.9 |
| grid entries put in lanes with `LD1` lane loads | 11.7 |
| grid entries through a stack buffer and one vector load | 13.5 |
| signs folded into a 16 KB table of signed entries (integer side) | 16.1 |
| (no grid lookups at all, for scale: 8.2) | |

IQ3_S keeps one row at a time (two spill: 17.8 against 15.3 ns); computing its 9-bit indices one
by one took 19.2. The integer sums per 32 and the float steps are `sb16`'s, so every row keeps
its bits (`row_group_kernels_match_one_row_kernels` covers the four formats; `OXINFER_IQ_ROWS=0`
keeps `sb16`). The multi-token unpackers take the same changes where they won (IQ3_S's vector
indices in `unpack`, table signs for IQ2_S / IQ2_XS, IQ2_S / IQ2_XS their own `half`, which the
SMMLA kernels of 4 tokens and more take) and keep the old code where they lost (IQ3_S's `half`
with vector indices: t4 5.5 -> 6.8).

`kernel_bench`, one X925 core, 4096 x 4096, ns per 256 weights and token ("auto"), before ->
after, two alternated rounds (the second given):

| | t1 | t2 | t3 | t4 | t8 |
|---|---|---|---|---|---|
| IQ3_XXS | 12.52 -> 10.96 | 7.75 -> 7.72 | 6.48 -> 6.47 | 4.11 -> 3.91 | 2.80 -> 2.74 |
| IQ3_S | 20.53 -> 15.05 | 12.22 -> 10.88 | 9.06 -> 8.19 | 5.71 -> 5.72 | 3.53 -> 3.54 |
| IQ2_XS | 10.26 -> 8.75 | 6.85 -> 6.94 | 5.59 -> 5.52 | 5.85 -> 3.82 | 3.64 -> 2.62 |
| IQ2_S | 11.66 -> 10.24 | 7.81 -> 7.57 | 6.13 -> 5.87 | 5.35 -> 4.23 | 3.32 -> 2.81 |

`parity_bench` on the Spark, 4 threads on X925 cores 5-8, best of 5, tok/s, alternated:

| | tg64, `lookup=0 draft=none` (`OXINFER_IQ_ROWS=0` / `1`, three rounds) | tg64 (drafting) | pp2 | pp5 |
|---|---|---|---|---|
| UD-IQ3_XXS | 16.8 / 16.9 / 17.1 -> 19.3 / 19.4 / 19.4 | 46.7 / 48.1 -> 49.2 / 48.9 | 30.3 / 30.4 -> 30.8 / 30.7 | 57.3 / 57.5 -> 59.8 / 59.6 |
| UD-IQ2_M | 17.0 / 17.0 / 17.0 -> 19.8 / 19.8 / 19.8 | 27.1 / 27.1 -> 28.7 / 28.5 | 28.3 / 28.4 -> 29.7 / 29.5 | 49.9 / 49.8 -> 55.7 / 55.1 |

(The last three columns: the builds before and after, two rounds.) At 20 threads decoding is
memory bound (110-112 tok/s either way). `qwen_greedy_dump` logits of both files, in one pass and
in chunks of 5 and 8, are identical before and after.

**The UD-IQ3_XXS 8-thread "regression" of the third round on x86-64.** `parity_bench` with its
default n-gram drafting, alternated before (`eb882981`) / after (`d26ad64c`), 8 threads on cores
16-23, best of 3: in calm periods (load 20-35, nine rounds) after is ahead, median 75.5 against
70.3 tok/s (with `OXINFER_GRID=0` 72.1 against 67.3); under load 75-100 single runs move between
10 and 50 tok/s and after wins 7 of 10 pairs. Plain one-token decoding (`lookup=0 draft=none`,
the third round's setting, about 25 tok/s: memory bound at about 42 GB/s on one CCD) does show
before ahead by 2-3% in calm periods (load 14-16, seven rounds: 25.8 / 25.6 / 25.6 / 24.4 against
25.2 / 25.0 / 24.8 / 24.0), and with `OXINFER_GRID=0` too (25.0 / 24.2 / 24.7 against 24.5 / 23.7 /
24.4), so it is not the IQ2_S / IQ2_XS rows. Not the cause (switches in the after build, same
rounds): the old scalar sums in place of `Folds` (24.6 / 24.4 / 24.2), prefetching 8 rows ahead
instead of 4 (24.8 / 24.8 / 24.1).
Left open (found in the fifth round below: `bd08756e`'s `Folds` in the IQ3 rows): bisecting the
round's commits (`6d4ee517`, `ac8df297`, `b7845c7c`) under the same calm conditions; the machine stayed at load 110-150 for the rest of this round. In a memory-bound
pass a 2-3% gap points at the order or timing of the weight loads (`ac8df297` reads both rows'
IQ3 blocks before their products) rather than at instruction counts, which all went down.

#### x86-64 CPU: the UD-IQ3_XXS decode loss of the third round found (December 22, fifth round)

The Threadripper 9970X of the sections above, `--profile ci` builds of each commit, `parity_bench
MODEL pp= tg=64 reps=5 threads=8 device=cpu lookup=0 draft=none` under `taskset -c 16-23`
(`-c 16-17` and `threads=2` for the 2-thread rows), unsloth's Qwen3-4B-Instruct-2507 UD-IQ3_XXS
(its LM head is the tied Q5_K embedding, whose kernel the round did not change). Builds
alternated run by run, a round only started at load below 10 (others' jobs; ours adds about 8);
the figures are the median over rounds of each run's median of 5.

**Bisect** (six rounds, tok/s): `eb882981` (before the round) 26.0; `bd08756e` (`Folds`) 25.3;
`6d4ee517` 25.4; `ac8df297` (IQ3's two rows unpacked first) 25.2; `b7845c7c` 24.6; `e71fa9e1`
24.6; `196799e2` 25.1. The step is `bd08756e`, the eight-super-block sums, not `ac8df297`.
`Folds` in `rows_iq3` only: the third round's check ("the old scalar sums in place of `Folds`")
had been made in the noisier rounds at load 14-16. Measured on the round's kernels (`65d9d772`):

| `rows_iq3` sums | 8 threads, tok/s | 1 thread `kernel_bench` IQ3_XXS t1, 4096 x 4096 |
|---|---|---|
| scalar (before the round, all its other changes kept) | 25.1 (25.8-26.2 in the calm rounds) | |
| a `Folds` per row, 8 super-blocks (the round) | 24.4-25.2 | 6.78 |
| a `Folds` per row, 4 super-blocks | the same (three rounds) | |
| both rows in one transposition, 4 super-blocks | 25.6 (two sets) | 7.70 |
| both rows, 8 super-blocks in two transpositions (kept) | 25.6-25.8 | 6.89 |

Speed in the kernel alone does not predict the 8-thread decode: the build before the round took
13.5 ns at t1 and decoded faster than the round's 6.8. Kept: `PairFolds`, both rows' products of
up to 8 super-blocks, summed four super-blocks of both rows per `add_groups_by_column` (a row of
10 super-blocks, the gate / up shape, takes 3 transpositions per row pair instead of 4); every
chain adds in the same order, so the bits are the same (`wide_iq3_rows_match_portable_bit_for_bit`;
`qwen_greedy_dump` logits in one pass and in chunks of 2, 3, 5 and 8, 24 greedy tokens, identical).
The other formats keep `Folds` (the grid formats' rows changed in the sixth round below).

| tok/s | before the round | the round (`65d9d772`) | this |
|---|---|---|---|
| 8 threads, seven rounds | 25.5 | 24.4 | 25.6 |
| 8 threads, another seven rounds | 25.2 | 24.9 | 25.8 |
| 2 threads, five rounds | | 11.4 | 13.4 |

`kernel_bench`, one thread, ns per 256 weights, the round -> this, three rounds: 4096 x 4096
IQ3_XXS t1 6.78 -> 6.89, t2 5.40 -> 5.05, t3 5.21 -> 5.07, t4 and t8 level (4.0, 2.6); IQ3_S t1
8.54 -> 9.03, t2 6.34 -> 6.20, t3 6.02 -> 5.61; IQ3_XXS 9728 x 2560 t1 7.44 -> 7.30, 2560 x 9728
6.94 -> 7.10. The 2-thread decode gains far more (18%) than these shapes show in a loop of one
matrix; not explained further.

#### x86-64 CPU: `PairFolds` in the grid i-quants, not in Q6_K (December 22, sixth round)

The machine, builds and command of the fifth round, on unsloth's Qwen3-4B-Instruct-2507 UD-IQ2_XXS,
UD-IQ2_M, UD-IQ1_S, UD-IQ3_XXS and Q6_K: `parity_bench MODEL pp= tg=64 reps=5 device=cpu` with
`threads=8 lookup=0 draft=none` under `taskset -c 16-23`, `threads=2 lookup=0 draft=none` under
`-c 16-17`, and default drafting (`threads=8`, `-c 16-23`). Builds alternated run by run, five
rounds, each model and setting started only at load below 10; the figures are the median over
rounds of each run's median of 5. None of the IQ models has a Q6_K tensor (their LM head is the
tied Q5_K embedding); UD-IQ2_M has IQ3_S in `attn_output`, `attn_v` and six `ffn_down`, UD-IQ2_XXS
and UD-IQ1_S five `ffn_down` each.

**Grid formats** (IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M): `rows_grid` already unpacked two rows per
step; their sums now share a `PairFolds` as `rows_iq3`'s do. The first build of it got
`add_groups_by_column`'s `half` closure as an out-of-line call per transposition (a closure is
compiled without its caller's target features, so its zmm registers went through memory):
UD-IQ1_S at 8 threads 35.4 -> 20.5 tok/s, kernel_bench IQ1_S t1 9.2 -> 21.5 ns. Nested
`#[inline(always)]` functions in place of the closures (no call left in any row kernel):

| tok/s, before -> this | 2 threads | 8 threads | default drafting |
|---|---|---|---|
| UD-IQ2_XXS | 17.0 -> 18.1 | 35.4 -> 35.5 | 60.0 -> 62.3 |
| UD-IQ2_M | 13.9 -> 14.8 | 28.0 -> 28.0 | 49.5 -> 50.8 |
| UD-IQ1_S | 13.2 -> 14.0 | 35.4 -> 37.1 | 62.0 -> 64.6 |

kernel_bench, one thread, 4096 x 4096, ns per 256 weights, t1 / t2 / t3: IQ2_XXS 6.38 / 4.99 /
4.84 -> 6.07 / 4.19 / 3.85, IQ1_S 9.39 / 6.89 / 7.11 -> 8.63 / 5.84 / 5.14, IQ2_S 7.04 / 5.61 /
6.00 -> 6.26 / 4.59 / 4.13.

**IQ3**: `rows_iq3` compiled once per format (a const parameter instead of the run-time test of
`m.kind`) wins back IQ3_S's one-token loss of the fifth round. kernel_bench as above, three rounds,
t1 / t2 / t3: IQ3_XXS 6.9 / 5.5 / 5.6 -> 6.0 / 4.5 / 5.0, IQ3_S 9.1 / 6.6 / 7.1 -> 8.5 / 5.8 /
6.6. A `Folds` per row for IQ3_S on top of it (its own sums, as before the fifth round) gave t1 8.35
but t2 6.2, and the same whole-model speeds, so not kept:

| tok/s | grid change only | + IQ3 per format, IQ3_S `Folds` per row | + IQ3 per format (kept) |
|---|---|---|---|
| UD-IQ3_XXS, 2 threads | 13.6 | 14.3 | 14.7 |
| UD-IQ3_XXS, 8 threads | 25.8 | 25.8 | 25.8 |
| UD-IQ3_XXS, drafting | 77.2 | 78.2 | 77.8 |
| UD-IQ2_M, 2 threads | 14.9 | 15.3 | 15.4 |
| UD-IQ2_M, 8 threads | 28.2 | 28.7 | 28.3 |
| UD-IQ2_M, drafting | 51.1 | 51.7 | 51.9 |

**Q6_K keeps a `Folds` per row.** Its rows go one at a time, so the matrix is read as one
sequential stream; two Q6_K rows side by side to share a `PairFolds` (as `rows_iq3`) took
Qwen3-4B Q6_K from 13.8 to 7.1 tok/s at 2 threads and 15.1 to 13.8 at 8 (default drafting 48.7 ->
40.9), one round; without the prefetch of `prefetch_rows_ahead` 7.8, with every cache line of both
rows' blocks prefetched 11.1 (13.3 one row at a time, same conditions). kernel_bench at 2 threads
shows it only on a matrix larger than the caches: 151936 x 2560 t1 4.22 ns one row at a time, 9.94
in pairs, while 9728 x 2560 went 3.44 -> 2.78. The scalar sums of before the third round in place
of `Folds` (two rounds; the machine was too busy for more): 2 threads 13.6 (`Folds`) and 12.6, 8
threads 14.9 and 14.6, drafting 46.8 and 46.0; kernel_bench 151936 x 2560, 2 threads, t1 / t2 / t3
4.12 / 2.10 / 2.14 (`Folds`) and 4.43 / 2.48 / 2.25.

Bits: `qwen_greedy_dump` logits of UD-IQ2_XXS, UD-IQ2_M, UD-IQ1_S and UD-IQ3_XXS in one pass
and in chunks of 2, 3, 5 and 8 (24 greedy tokens) identical to the build before this round, and
of Q6_K with the closure change; `wide_grid_rows_match_portable_bit_for_bit`,
`wide_iq3_rows_match_portable_bit_for_bit`, `wide_q6_rows_match_portable_bit_for_bit` and the other
ggml tests pass.

#### Inkling-2-Mini decoding on Metal (November 2026)

The goal of this round was the 125 tok/s of decoding (and 1750 of prefill) reported for
Inkling-2-Mini on a 48 GB M5 Max with EXO (see [Inkling-2 Mini](inkling.md#speed), where that figure
could not be traced). The starting point, best of interleaved runs of `inkling2_bench -n 64 -v 1,4`:
mlx-community 4bit 82.5 tok/s (11.85 ms per one-token pass), unsloth UD-IQ3_XXS 80.2, ggml-org
Q8_0 65.7; prefill was already at about 1750 tok/s. The rule for keeping a change: the f32
reference agreement unchanged and, with `--no-system`, greedy text identical to the previous build
(9 replies of 160 tokens: 3 prompts on mlx-community 4bit, UD-IQ3_XXS and Q8_0; the previous build
gives the same text run after run).

**Before / after** (best of 4-5 interleaved runs of each build, load 7-16; dispatches and barriers per
one-token pass from `OXINFER_INKLING_PROFILE`):

| Checkpoint | tg64 ms / tok/s | one-token pass ms | 4-token pass ms | dispatches / barriers |
|---|---:|---:|---:|---:|
| mlx-community 4bit | 11.88 / 84.1 -> 11.80 / 84.7 | 11.59 -> 11.41 | 21.60 -> 21.34 | 759 / 751 -> 759 / 751 |
| unsloth UD-IQ3_XXS | 12.30 / 81.3 -> 12.30 / 81.3 | 12.02 -> 11.96 | 23.82 -> 23.76 | 759 / 751 -> 759 / 751 |
| ggml-org Q8_0 | 15.08 / 66.3 -> 15.04 / 66.4 | 14.82 -> 14.68 | 24.57 -> 24.55 | 759 / 751 -> 759 / 751 |

The kept changes are worth 0.5-1% (within the noise of this shared machine, whose other jobs made
single runs 10-100% slower); the fusions below, which cut 240 dispatches and 192 barriers, did
not change the time.

**Kept:**

- A decoding pass's first command buffer holds 2 of its 49 steps instead of 8: the GPU starts
  after about 20 us of encoding instead of 90 (the other command buffers are encoded while it runs).
  0.07 ms a token (11.93 -> 11.87 ms, best of 4 interleaved, load 5-12). The same logits.
- The attention's relative bias puts its threads on the distances the key range has
  (`G x nb` items) instead of on `G x 1024` slots of which a short range uses a few: the 33
  threads that had the 3 heads one after the other now take one each. The attention kernel at
  33 keys: 8.5 -> 7.9 us in isolation. The same logits.

**Measured and dropped** (each against the build before it; "mb" is a Swift harness that runs
one kernel 48-200 times in a command buffer with a barrier after each, weights rotated over 48
copies so they come from memory, best of 5):

- **Overlapping the host with the GPU.** With `OXINFER_METAL_TRACE` a one-token pass keeps the GPU
  busy 11.30 ms of the 11.97 between tokens: the rest is encoding the first command buffer (90
  us), commit to GPU start (190 us), completion to the host waking (70-85 us) and host work
  between passes (300 us: the 0.8 MB logits copy, the argmax, the embedding row). A prelaunch was
  built: the next one-token pass (position + 1, same session) encoded and committed while the
  current one runs, its first command buffer waiting on an `MTLSharedEvent` that the next call
  signals once it has written the embedding. 11.80-12.20 -> 11.73-11.83 ms (best of 3, 0.1 ms):
  a CPU-signalled event takes 330-440 us to start the GPU (mb), no less than a commit (40-190
  us after a gap of 150-300 us, 0.4-2 ms after the GPU went idle). A kernel spinning on a word
  the host writes never saw the write (it ran to its cap of 200M polls), and a keep-alive kernel
  queued after a pass only delays the next one (it waits for the spin; start 70-180 us either
  way). Dropped: 1% against a pass that runs whenever the next call is not the predicted one
  (garbage writes at position + 1, the rollback margin one row shorter, sessions that must flush it
  before they are copied, read or dropped).
- **Fusing the small kernels into their neighbours** (all of it bit for bit: the same logits
  digest with each fusion on or off): the attention's merge in its kernel, the routing in the
  router's matvec, the convolution after the experts in the down projections' kernel, the
  message gates' norms in their mix kernel, each by the last threadgroup to finish (a counter per
  token / head / row block in device memory, fences around the atomic, reset by the last). 759 ->
  519 dispatches and 751 -> 559 barriers per token; 12.10 -> 12.15 ms (best of 4, noise 0.1 ms).
  The stages that went were never the cost: an empty dispatch and barrier take 0.7 us on an idle
  GPU (mb), and leaving a kind of stage out altogether (`OXINFER_INKLING_SKIP`, busy machine)
  takes off its kernel's latency, not a barrier's: the merge 0-0.25 ms a token, the convolution
  after the experts 0.18-0.35, the q / kv stage 0.3-0.4, the attention kernel 0.85-1.5, the MLP's
  conv / mix kernel 0.7-0.9, the routed experts 4.3-4.9, the dense projections 1.9-2.5.
- **A faster attention for short ranges** (keys interleaved over the 8 SIMD-groups, so that 33
  keys keep all of them busy instead of one; splits of a fifth of the range, 64 to 256 keys, in
  passes of up to 16 tokens): 33 keys 8.5 -> 6.9 us, 200 keys 10.7 -> 7.2, 500 keys 16.0 -> 11.2
  (mb). Splits of 64 keys whatever the range are slower past 1000 keys (1000: 12.2 -> 15.1 us,
  2000: 22.8 -> 34.8: those read 8-16 MB of f32 cache and are bound by it), hence the fifth. The keys are summed in another order, and the
  greedy text then parted from the previous build's on 3 of the 9 replies (mlx-community 4bit at
  token 25, "accurate" against "careful"; UD-IQ3_XXS twice). Dropped by the equality rule; it is
  the change to make if that rule is relaxed (a few percent at contexts of a few hundred tokens).
- **Cheaper nibble decoding in the dense matvecs.** The MLX 4-bit 3072 x 2304 matvec takes 16.2 us
  on an idle GPU where a stream of its bytes takes 9.4 (mb; 412 GB/s for those 4 MB, 520 GB/s for
  64 MB). Its loads alone with its access pattern (weights, f16 scales, bf16 offsets and 128 B of
  x per lane and chunk) took as long as the whole kernel (32 against 32 us on a busy GPU): the
  decode is not where the time goes. Decoding with half bit patterns (`0x6400 | nibble`, minus
  1024) 35 against 32 us, x staged in threadgroup memory 43, 2 to 8 rows per SIMD-group with every
  row's loads issued first 16.9-30 us against 16.2, 1 to 8 SIMD-groups per threadgroup no change.
  MLX's `qmv_fast` decodes a value with a mask, a conversion and an FMA, as these kernels do, and
  its `fp_quantized` E2M1 decoding is the same bit trick as `e2m1x4`: nothing to take from it.
  (mlx-lm itself decodes this checkpoint at 29-35 tok/s here.)
- **A mixed 3/4-bit layout**: UD-IQ3_XXS already is one (IQ3_XXS experts, 4-6 bit dense) and decodes
  at the 4-bit file's speed (81 against 85 tok/s): at 3 bits the expert kernels are bound by the
  IQ3 grid decoding, so fewer bytes do not turn into speed. Not pursued.
- **The LM head** (0.2-0.7 ms a token): a shortlist cannot promise the full head's argmax without
  a bound on the other rows, and the only cheap one (|w . h| <= |w| |h|) is far too loose for
  logits within 0.1 of each other. Not built.

**Speculative decoding** (the CLI, 256 tokens, greedy, `--no-system`; every output identical to
the plain one; one run each, load 5-9):

| Checkpoint | prompt | plain | prompt lookup (default) | DSpark draft (`--draft`) |
|---|---|---:|---:|---:|
| mlx-community 4bit | code | 81.6 | 86.1 (1.09 tok/forward, 39% of drafts) | 79.2 (1.20, 61%; unsloth's Q8_0 draft by path) |
| | chat | 82.6 | 93.7 (1.18, 78%) | 82.7 (1.03, 28%) |
| unsloth UD-IQ3_XXS | code | 81.5 | 85.0 (1.08, 71%) | 81.5 (1.50, 65%) |
| | chat | 81.8 | 80.4 (1.00, 0%) | 79.4 (1.05, 38%) |
| ggml-org Q8_0 | code | 66.1 | 68.6 (1.08, 42%) | 75.1 (1.62, 57%) |
| | chat | 64.9 | 65.1 (1.05, 35%) | 63.3 (1.05, 35%) |

A verification pass of 4 tokens costs 21.3-24.6 ms against 11.4-14.7 for one (the tokens read
their own experts: 4 tokens touch 26-29 of the 128), so a round of 3 drafts accepted at a rate a
gives `1 + a + a^2 + a^3` tokens for about 25 ms: 125 tok/s needs 3.2 tokens a round, an
acceptance of about 87% at every slot. Prompt lookup gets 1.00-1.18 tokens per forward on these
prompts, the DSpark draft 1.20-1.62 on code (57-65% of drafts) and 1.03-1.05 on chat; where
drafting does not pay the cost-aware rounds stay within 3% of plain speed, and the best gain is
+13% (Q8_0 code with DSpark, chat with lookup on the 4-bit file).
Neither better acceptance nor cheaper verification is in reach on these prompts: the experts of
the drafted tokens are the floor of a verification pass.

**What is left to 125 tok/s.** A one-token pass is 11.3 ms of GPU time for 2.7-2.9 GB of
weights (mlx-community 4bit), which streams in 5.2-5.6 ms at the 520 GB/s this GPU reads; the
other 6 ms are the latency of a chain of about 15 dependent kernels per layer application, 48
times. 125 tok/s is 8 ms a token including 0.5-0.7 ms of host and launch gaps, so the chain would
have to lose about 4 ms; this round found that its stages cost little each (0.7 us of dispatch
and barrier) and that the kernels that run as one threadgroup per token (the mixes, the norms,
the routing) or as a few threadgroups (the attention at short ranges: 8 of 40 cores) are where
the time is. Making those spread over the GPU changes their sums' order, which the equality rule
excludes; even all of it (the attention change above, the mixes at 512 threads instead of 1024:
25% faster in mb on a busy GPU) is worth perhaps 0.5-1 ms. A realistic ceiling for plain decoding on this design is 90-95 tok/s
for the 4-bit files, and the published 125 is not reproducible here (but see round 2 below:
98.5 tok/s on the 4-bit file once the order of the sums was allowed to change).

**Round 2 (November 2026): the latency chain.** The rule changed for this round: a change is kept
when its agreement with the float32 reference (`inkling2_check`: decode KL, top-1 agreement) is no
worse than the previous build's within the noise, and greedy text stays coherent; summation
order may change. The previous build gives the same text run after run, this one parts from it
on 3 of the 9 replies of 160 tokens (at bytes 155, 240 and 431 of 504-653: "Need be careful" for
"Need be accurate", "simple decorations" for "simple jewelry"), all coherent.

Before / after (best of 4 interleaved runs of `inkling2_bench -n 64 -r 2 -v 1,4`, load 2.4-4.6):

| Checkpoint | tg64 ms / tok/s | one-token pass ms | 4-token pass ms |
|---|---:|---:|---:|
| mlx-community 4bit | 11.69 / 85.5 -> **10.15 / 98.5** | 11.28 -> 9.97 | 21.23 -> 20.11 |
| unsloth UD-IQ3_XXS | 12.18 / 82.1 -> **10.61 / 94.3** | 11.77 -> 10.42 | 23.57 -> 22.26 |
| ggml-org Q8_0 | 15.00 / 66.7 -> **13.58 / 73.6** | 14.63 -> 13.36 | 24.31 -> 23.22 |

The master this round is rebased onto (8ca1574) decodes at the previous round's speed (mlx-community
4bit: 11.68 ms, the previous round 11.68, this round 10.12; best of 3 interleaved, load 2.5-4.3).
At longer contexts (`inkling2_ctx_bench`, mlx-community 4bit, 48 tokens): 10.4 ms a token at 300
tokens, 11.3 at 2000, 11.9 at 8000.

**Accuracy.** The reference agreement is measured with the prompt fed in passes of 16 tokens
(`inkling2_check --chunk 16`), which run the decoding kernels in float32 throughout: fed as one
prefill pass, the prompt's activations are rounded to half precision for the GEMMs, and a change
of the last bit anywhere moves the following decode KL by one to two orders of magnitude
(the attention change below took the release's 16-step KL from 2.6e-6 to 3.0e-4 that way, with
the prefill KL going from 1.8e-4 to 6.3e-7). Mean decode KL of the release against its float32
reference on three prompts (24 tokens + 16 decoded, 620 + 96 (code), 357 + 128 (prose)); the
top-1 agreement is 16/16, 96/96 and 128/128 for every build:

| Build | 24 + 16 | 620 + 96 | 357 + 128 | tg64 ms (mlx-community 4bit) |
|---|---:|---:|---:|---:|
| previous round (644f76c) | 3.3e-12 | 2.1e-11 | 9.1e-13 | 11.71 |
| attention across the channels, splits of a fifth, router per threadgroup (691be1d) | 4.4e-12 | 2.1e-11 | 8.3e-13 | 11.05 |
| convolution apart from the mix, mix8, routing in a SIMD-group, norm loads (62adac6) | 4.3e-12 | 2.7e-11 | 9.1e-13 | 10.55 (11.19 before, same batch) |
| merge in the attention kernel (62832aa, bb4c533) | 3.3e-12 | 2.4e-11 | 8.2e-13 | 10.40 (10.47) |
| 2 keys a SIMD-group at a time (feee754) | 5.7e-12 | 2.3e-11 | 7.9e-13 | 10.24 (10.30) |

The builds measured on the way (variants not kept included) span 1.8e-11 to 2.8e-11 on the
620-token prompt: that is the noise. On the quantized checkpoints the decode KL is the
quantization's and the same to four digits before and after (mlx-community 4bit 2.352e-3 /
5.530e-2 / 1.509e-2, UD-IQ3_XXS 2.843e-3 / 3.623e-2 / 1.050e-2, Q8_0 7.137e-4 / 1.155e-2 /
8.766e-4; top-1 16/16, 83/96, 126/128; 16/16, 87/96, 124/128; 16/16, 94/96, 128/128).

**How it was measured.** `OXINFER_INKLING_PROFILE` ran each stage in a command buffer of its own
and waited for it, so the GPU idled between stages and ran them at a lower clock: its per-kernel
times summed to 39.6 ms for an 11.4 ms pass. It now commits the stages back to back and reads
their times at the end (10.4-11.7 ms of stage time for passes of 10.2-11.5): a stage's time there
includes about 2 us of command buffer start, but kernels can be compared in place, and a
variant of the Metal source (`OXINFER_INKLING_METAL`) needs no rebuild. Two other methods misled:
leaving a kind of stage out (`OXINFER_INKLING_SKIP`) leaves stale or garbage inputs to the routing,
whose experts then come from the cache (leaving the routing out took 5.2 ms off a 12.5 ms pass), and
a kernel timed alone in a harness runs on a GPU whose clock follows the load (an 8 x 64-FMA kernel
with a barrier: 1.35 to 3.6 us depending on what else ran). In a pass, an extra stage of an empty
kernel costs 1.1-1.4 us (passes padded with 192 or 384 of them).

What the stages cost (profile, mlx-community 4bit, us a stage, 48 layer applications):

| Kernel | before | after |
|---|---:|---:|
| attention (`ink_attn` -> `ink_attv`) | 21.3 | 11.7 |
| convolution + MLP mix (`ink_conv_mix`, one threadgroup) | 17.5-20.9 | -> `ink_conv` 6.5 + `ink_mix8` 7.9 |
| attention input mix (`ink_mix` -> `ink_mix8`) | 11.5 | 7.9 |
| router logits (`ink_mvf` -> `ink_mvr`) | 7.9 | 4.9 |
| routing (`ink_route`) | 6.8 | 4.5 |
| norms (`ink_norm`) | 7.4 | 6.3 |
| attention merge (`ink_attn_merge`) | 3.9 | 0 at fewer than 64 keys |

**Kept:**

- **Attention with the lanes across a head's channels** (`ink_attv`, passes of up to 16 tokens):
  a SIMD-group takes a key at a time with its 32 lanes on the head's 128 channels, so that a key
  is one 16-byte load per lane and a SIMD-group sum per query head, the keys interleaved over the
  8 SIMD-groups; the key and value loads of 2 keys are issued together. The previous kernel had a
  lane per key walk its 128 channels in 4 rounds of 8 loads, then the values in rounds of 8 keys.
  Splits of a fifth of the range, 64 to 256 keys (the change of the previous round dropped for the
  equality rule). 21.3 -> 11.7 us a layer at the ranges of tg64; 33 -> 28 us at 2000 tokens of
  context, 49 -> 44 at 8000 (the earlier kernel with the same splits). 1, 4 and 8 keys at a time:
  10.7, 13.0 and 16.9 us at tg64, 32, 30 and - at 2000 (more registers: fewer SIMD-groups in
  flight); splits of at most 128 or 64 keys: slower at 8000 (11.9 -> 12.1 / 12.3 ms a token).
- **The tokens of one split merge in the attention kernel** (the sink and the gate), the merge
  kernel leaving them out: one stage fewer a layer below 64 keys of range. 10.47 -> 10.40 ms.
- **The router's logits a threadgroup per expert** (`ink_mvr`: 128 threadgroups of 128 threads,
  every thread's 4-5 float4 loads issued together) instead of a SIMD-group per expert walking
  2304 values: 7.9 -> 4.9 us; 11.19 -> 11.05 ms a token.
- **The convolution after the attention apart from the MLP's mix.** `ink_conv_mix` (the
  convolution, then the mix, in one threadgroup of 1024 per token) walked each thread's 2-3
  channels three times, every walk a round trip to memory; the convolution as `ink_conv` (9
  threadgroups, a channel a thread) and then the mix is one stage more and 3-5 us less.
- **`ink_mix8`**: the mix of at most 8 block states (Inkling-2-Mini has at most 5), whose thread
  keeps its 3 channels' x and states in registers from the first walk to the output (8 + 2
  accumulators instead of 16 + 2): 11.5 -> 8.8 us. The same with 16 states: 15.8 us (spills).
- **The routing in one SIMD-group** (`ink_route`, at most 128 experts: 4 a lane, no threadgroup
  barriers; the k picks kept by lanes 0..k): 6.8 -> 4.5 us. **The norms' loads** (12 a thread)
  issued together: 7.4 -> 6.3 us. Together with the two above: 11.19 -> 10.55 ms a token.

**Measured and dropped:**

- **Mixes over the whole GPU in two stages** (`ink_mixp`: per block of 128 or 256 channels, the dot
  products of the queries with the states and of every pair of states, from which the output's
  norm follows without a pass over it; `ink_mixo`: the weights and the block's outputs): 9.7 + 8.4
  us against 11.5 for the one-threadgroup mix, 11.46-11.53 ms a token against 11.61-11.87.
- **One threadgroup of 768 threads with all of a thread's loads issued first** (`ink_mix3`, the
  convolution in it): 16.1 us against 11.4 / 18.0; the routing with 8 experts a lane and its picks
  in 16-entry arrays: 10.9 us against 6.8; the keys' and values' convolution with every lag's loads
  first: 6.2 -> 9.4 us; the convolution with its 16 expert slots and 8 lags in arrays: 8.4 -> 9.1-9.4
  us. In
  each the arrays took the registers that let more SIMD-groups hide their loads' latency; the kept
  versions issue their loads together with arrays of at most 4-12 values.
- **The relative bias's 16 loads issued together** in the earlier attention kernel: no change
  alone (kept in `ink_attv`).
- **The one-token matvecs in other shapes** (2 or 4 SIMD-groups a row, 2 rows a threadgroup): the
  attention's projections 29.3 -> 32-33 us, the LM head 485 -> 498-564 us; the output projection
  13.0 -> 11.8 with 4 SIMD-groups a row, not enough to pay for the rest.

**Speculative decoding** (the CLI, 256 tokens, greedy, `--no-system`, one run each, load 2.4-3.3;
DSpark on the 4-bit file with unsloth's Q8_0 draft by path):

| Checkpoint | prompt | plain | prompt lookup (default) | DSpark draft |
|---|---|---:|---:|---:|
| mlx-community 4bit | code | 98.5 | 97.9 (1.08 tok/forward, 33% of drafts) | 97.2 (1.17, 59%) |
| | chat | 98.5 | 111.9 (1.27, 79%) | 94.9 (1.03, 32%) |
| unsloth UD-IQ3_XXS | code | 94.1 | 95.5 (1.05, 55%) | 91.5 (1.16, 55%) |
| | chat | 93.9 | 92.3 (1.01, 7%) | 89.8 (1.04, 35%) |
| ggml-org Q8_0 | code | 73.5 | 75.9 (1.08, 43%) | 78.5 (1.38, 55%) |
| | chat | 73.9 | 74.1 (1.03, 27%) | 72.7 (1.05, 35%) |

Plain decoding gained more than verification passes (one-token passes 12% faster, 4-token passes
5%: the experts of 4 tokens, about 27 of the 128, are most of a verification pass), so drafting
pays less than before: +14% at best (chat with lookup on the 4-bit file, 1.27 tokens a forward),
-4% to +7% elsewhere. Eleven of the twelve speculative outputs are the plain ones; the 4-bit chat
with DSpark parts from it at byte 364 of 753. That is not new: a verification pass and one-token
passes give logits that differ by up to 1.3e-5 (8 tokens after 56 or 200, a third to all of the
logits differing in the last bits) on the previous round's build as on this one, so a near tie can go either way;
the previous build happens to give the same text on that prompt.

**What is left to 125 tok/s** (8 ms a token). A one-token pass is now 10.4-10.8 ms of stage time:
about 7.0 ms of the bandwidth kernels (routed experts 54.6 + 32.6 us a layer, 440 and 370 GB/s;
the attention's projections 29.7 us, 380 GB/s; the output projection 13.2 us, 300 GB/s; the LM
head 0.5 ms, 500 GB/s; the 4 MXFP8 layers' experts 0.6 ms) and 3.5 ms of the others (the mixes
7.9 us x 89, the attention 11.7 x 48, the convolutions 6.5 x 96, the message gates 7.8 + 6.3 + 6.0 x
48, the keys and queries 6.3, the router 4.9 and routing 4.5 x 48), plus 0.3-0.5 ms of host and
launch. Even every small kernel at a stage's floor (about 2 us: 1.1-1.4 of stage and one round
trip) would leave about 9 ms, and the matvecs at 480 GB/s another 0.8 ms less: 125 tok/s needs
both and more. The next steps in reach: the attention's key / query stage folded into the
attention kernel (the queries' clipping is a SIMD-group sum there), the convolution after the
experts into the next layer's mix (a stage a layer, but a verification pass's tokens would then
sum each other's expert slots), and the output projection and routed experts' down projection,
the two matvecs furthest from the GPU's bandwidth.

**Round 3 (November 2026): the host gap, and the stages beside the bandwidth kernels.** The rule
of round 2 (decode KL against the float32 references within the noise of the previous build,
measured with `--chunk 16`; top-1 agreement on the three references; coherent greedy text with
`--no-system`). Every GPU kernel change of this round computes the logits of the build before it
bit for bit (the logits digest of `INKLING2_BENCH_SUM` unchanged after each, the tokens of a
64-token greedy run the same): the release's decode KL is the previous round's to four digits,
5.716e-12 / 2.272e-11 / 7.911e-13 (24 + 16, 620 + 96, 357 + 128), top-1 16/16, 96/96 and 128/128.
The one thing that rounds differently is the embedding norm of the chained greedy decoding
(below, a sum over the threadgroup rather than the host's sequential sum): the 9 greedy replies
of 160 tokens (3 prompts on mlx-community 4bit, UD-IQ3_XXS and Q8_0) are those of the previous
round's build, byte for byte.

Before / after (best of 4 interleaved runs of `inkling2_bench -n 64 -r 2 -v 1,4`, load 1.9-4.5;
"host loop" is `tg64` as measured before, a `forward` and the host's argmax per token, "chained"
is `--chain`, greedy decoding as the CLI now runs it):

| Checkpoint | tg64 ms / tok/s before | host loop after | chained after | one-token pass ms | 4-token pass ms |
|---|---:|---:|---:|---:|---:|
| mlx-community 4bit | 10.13 / 98.7 | 9.61 / 104.1 | **9.05 / 110.5** | 9.95 -> 9.32 | 20.03 -> 19.86 |
| unsloth UD-IQ3_XXS | 10.68 / 93.6 | 10.24 / 97.7 | **9.69 / 103.2** | 10.45 -> 9.91 | 22.42 -> 22.25 |
| ggml-org Q8_0 | 13.47 / 74.2 | 12.94 / 77.3 | **12.38 / 80.8** | 13.29 -> 12.65 | 23.31 -> 23.05 |

**Kept** (mlx-community 4bit; profile times are `OXINFER_INKLING_PROFILE` stage times, us a stage):

- **Greedy decoding chained on the device** (`Inkling2Model::decode_greedy`, see
  [Inkling-2 Mini on the GPU](inkling.md#on-the-gpu)). With `OXINFER_METAL_TRACE` a one-token
  pass kept the GPU busy 9.8 of the 10.18 ms between tokens: 135-200 us from the first commit to
  the GPU starting (it had gone idle), 60-90 us from completion to the host waking, and the host's
  copy of 0.8 MB of logits, its argmax and the next embedding. A pass now ends with the argmax of
  its capped logits into a token slot (the softcap kernel's threadgroups reduce to partials, one
  threadgroup to the token: the host's rule, the first index of the largest) and the next pass
  starts from that token's embedding row, dequantized on the device (MLX affine rows, bf16, any
  GGUF type of the decode kernels) and normed; the host encodes and queues pass k + 1 while pass k
  runs and only reads a token after each. 10.15 -> 9.60 ms a token. `generate::decode` takes it
  for plain greedy sampling; prompt lookup takes it for its rounds without a draft (below).
- **The convolutions in the kernels before them** (passes of one token): the experts' down
  projections and the convolution after them in one kernel (`_dconv`: a SIMD-group per slot
  computes `_gsum`'s rows, the slots are summed in order in threadgroup memory, then the
  convolution per channel), and the attention's output projection and its convolution in one
  (`ink_mvc_*`: a row per SIMD-group with the decode library's one-token sums, the convolution
  by lane 0): two stages fewer a layer. 33.8 + 6.6 -> 34.3 us and 12.9 + 6.6 -> 14.7 us; 9.66 ->
  9.39 ms a token (chained).
- **Queries, keys and values in the attention kernel** (`ink_attf`, passes of up to 8 tokens):
  each threadgroup scales and clips its query heads' queries and relative vectors as `ink_q`
  did, and computes the keys and values of the pass's tokens in its split's range as `ink_kv`
  did, with the same sums in the same order (a channel a thread, SIMD-group sums, then the head's
  four in order), rounded as the cache holds them; the threadgroup whose split ends at its token
  writes that token's row and rings. 11.8 + 6.1 -> 16.2 us a layer; 9.29 -> 9.18 ms a token,
  4-token passes 20.10 -> 19.85 ms.
- **The routing in the gate / up kernel** (`_rpair`, passes of one token): every SIMD-group runs
  `ink_route`'s single-SIMD-group routing and takes the expert of its group's pick; one
  threadgroup writes the picks for `_dconv`. 52.8 + 4.5 -> 53.7 us; 9.30 -> 9.02 ms a token.
- **Prompt lookup on the chain**: a lookup round without a draft worth verifying runs chained
  passes, committing and streaming each token as it comes (`RoundDecoder::step_emit`), until the
  lookup finds a draft worth verifying; the pass already queued then still runs, and its token
  starts the verification round (`generate::Chain::Last`), so no queued pass is thrown away.

**Measured and dropped:**

- **The experts' kernels' memory access.** Rows of 2 or 4 outputs a row group, the x chunk loaded
  once for them: down projection 31.8 -> 31.1 / 35.6 us. The weight loads of 3 or 9 chunks issued
  before their dot products: 52.1 / 31.8 -> 54.2 / 32.2 and 66 / 39.7 us. What bounds them: with
  only the weight loads (the dot products replaced by an xor of the bits) the down projection
  takes 27.9 us of its 32 and the gate / up 48 of 52; the x loads alone 10.8 and 17.4 (they
  overlap the weights'); a flat stream of the same 8 experts' 11.9 MB 25.4 us (500 GB/s with
  the stage's start). The expert kernels are within 10% of what this GPU streams in a stage of
  that size: about 3.7 us of a stage's time goes to its start, ramp and tail (the LM head's 260 MB
  stream at 550 GB/s).
- **Dense one-token matvecs with several lanes a row** (`ink_mv1_*`, as the expert kernels: 4 to
  32 lanes a row, 4 SIMD-groups a threadgroup): the attention's projections 28.8 -> 29.7-29.9 us,
  the output projection 12.8 -> 12.4 (16 or 32 lanes), the gates' down projections 5.9 -> 7.1-27.
  And the attention's projections read twice in a row: 28.9 then 23.7 us, so the system cache
  keeps little of 11.7 MB, and prefetching the next stage's weights during small kernels was not
  tried.
- **The convolutions in the next mix** (the mix's one threadgroup a token computing its stream
  from the convolution, writing the stream and the ring, the block state pushed from the mix's own
  norm of x): mix 8.75 + convolution 6.41 -> 18.55 us, and the mix alone got slower with the code
  in it (7.54 -> 8.75 us: registers); 10.17 -> 10.59 ms a token. The convolution belongs with the
  kernels spread over the GPU before it (`_dconv`, `ink_mvc_*` above).
- **The convolution's loads issued first** in `_dconv` and `ink_mvc_*` (the ring, the taps and the
  stream loaded before the dot products): 34.1 -> 35.0 and 14.7 -> 16.5 us (registers held over
  the main loop); 9.04 -> 9.23 ms a token.

**Speculative decoding** (the CLI, 256 tokens, greedy, `--no-system`, one run each, the two builds
interleaved, load 1.8-3.5; DSpark with unsloth's Q8_0 draft by path; "same": the output is the
same build's plain one):

| Checkpoint | prompt | plain | prompt lookup (default) | DSpark draft |
|---|---|---:|---:|---:|
| mlx-community 4bit | code | 98.8 -> **108.9** | 99.1 -> 108.1 (1.02 tok/forward, 19% of drafts) | 99.4 -> 106.7 (1.17, 67%) |
| | chat | 99.0 -> **109.6** | 113.4 -> **124.8** (1.30, 85%) | 96.2 -> 102.2 (1.02, 26%; parts from plain) |
| unsloth UD-IQ3_XXS | code | 94.3 -> **102.2** | 95.8 -> 101.7 (1.02, 29%) | 93.2 -> 96.5 (1.12, 54%) |
| | chat | 94.4 -> **102.0** | 93.1 -> 100.7 (1.00, 0%) | 90.6 -> 95.1 (1.04, 35%) |
| ggml-org Q8_0 | code | 74.4 -> **80.1** | 76.5 -> 79.5 (1.01, 15%) | 78.9 -> **83.2** (1.42, 58%) |
| | chat | 74.7 -> **80.0** | 74.4 -> **81.9** (1.04, 89%) | 73.3 -> 76.6 (1.06, 41%) |

Plain decoding gained 7-11%, prompt lookup 4-10%. Prompt lookup now verifies fewer drafts (its
cost-aware rounds compare a draft's expected tokens with the time of the chained passes, which
got cheaper than a verification pass by more than the drafts' worth): within 1% of plain decoding
where drafts rarely hold, +14% on the chat prompt with the 4-bit file (124.8 tok/s, 1.30 tokens
a forward). A verification pass of 4 tokens still costs about twice a one-token pass (19.9
against 9.3 ms): its tokens touch about 27 of the 128 experts, 3.4 times the bytes of one
token's 8, and the kernels fused this round take passes of one token (the attention's up to 8).
The DSpark draft pays only on Q8_0 code (+4% over plain, 1.42 tokens a forward). As in round 2,
the 4-bit chat output with DSpark parts from the plain one (a near tie between a verification
pass's logits and a one-token pass's); all the other outputs are the plain ones.

**What is left to 125 tok/s** (8 ms a token). A chained one-token pass is 9.0 ms (mlx-community
4bit), all of it GPU time: 9.7 ms of stage time in the profile, of which about 6.9 ms in the
bandwidth kernels (gate / up with the routing 53.5 us x 44, down with the convolution 34.1 x 44,
the attention's projections 28.9 x 40 and 30.0 x 8, the output projection with its convolution
14.7 x 48, the LM head 0.47 ms, the MXFP8 layers' experts 0.55 ms, the router 4.8 x 48, the
gates' down projections 5.8 x 48) and 2.8 ms in the others (the attention with its queries and
keys 16.4 x 48, the mixes 7.8 x 89, the gates' forget / gain 7.6 x 48 and norms 5.9 x 49). The
bandwidth kernels stream at 430-500 GB/s against about 550 for a long stream; the stage's start
and ramp (about 3.7 us) is a quarter of the short ones' time. Reaching 8 ms needs about 1 ms
more: the message gates (three stages, 19 us, on 24 of the 48 layer applications: their norm
could go into the kernels that read their output, the router and the experts for the MLP's gate),
the kernels fused this round for passes of several tokens (verification would gain the same 2-3
stages a layer), and the dense projections' and experts' kernels at the stream's floor.

**Round 4 (November 2026): the message gates' norms, the attention's merge, verification
passes.** The rule of rounds 2-3 (decode KL against the float32 references within the noise of
the previous build, measured with `--chunk 16`; top-1 agreement on the three references; coherent
greedy text with `--no-system`). The 9 greedy replies of 160 tokens (3 prompts on mlx-community
4bit, UD-IQ3_XXS and Q8_0) are the previous round's byte for byte, and so are the plain outputs of
the speculative runs below.

Before / after (best of 4 interleaved runs of `inkling2_bench -n 64 -r 2 -v 1,4 --chain`, load
3.1-5.4; "one-token pass" and "4-token pass" are `verify1` / `verify4`):

| Checkpoint | tg64 chained ms / tok/s before | after | one-token pass ms | 4-token pass ms |
|---|---:|---:|---:|---:|
| mlx-community 4bit | 9.04 / 110.6 | **8.86 / 112.9** | 9.27 -> 9.13 | 19.81 -> 19.68 |
| unsloth UD-IQ3_XXS | 9.64 / 103.7 | **9.44 / 105.9** | 9.88 -> 9.69 | 22.18 -> 22.21 |
| ggml-org Q8_0 | 12.41 / 80.6 | **12.17 / 82.2** | 12.61 -> 12.37 | 23.02 -> 22.91 |

At longer contexts the in-kernel merge below counts too (`inkling2_ctx_bench`, mlx-community
4bit, host loop, best of 3 interleaved): 300 tokens 103.6 -> 106.3 tok/s, 2000 tokens 94.1 -> 96.6.
Profile stage time of a one-token pass (mlx-community 4bit, tg32): 9.67 -> 9.35 ms; of a
4-token pass 20.36 -> 20.11 ms.

**Accuracy** (mean decode KL against the float32 references, `inkling2_check --chunk 16`, the
release; top-1 16/16, 96/96 and 128/128 for every build):

| Build | 24 + 16 | 620 + 96 | 357 + 128 | tg64 chained ms (mlx-community 4bit) |
|---|---:|---:|---:|---:|
| previous round (ef5f3f8) | 5.716e-12 | 2.272e-11 | 7.911e-13 | 9.05 |
| the MLP's gate norm in the router and experts, the merge in the attention kernel (e2922fd) | 6.276e-12 | 2.478e-11 | 7.878e-13 | 8.97 |
| the attention gates' norms in the projections, rows of one SIMD-group (67dded8; the release's bf16 rows not yet) | the same | | | 8.83 |
| routing and grouping in one kernel (2f4d064; bit for bit) | the same | | | |
| the attention gates' norms on every format (5c7a3bf) | 5.845e-12 | 2.373e-11 | 7.588e-13 | 8.86 |

All within the 1.8e-11 to 2.8e-11 that round 2's builds spanned on the 620-token prompt. The
quantized checkpoints' decode KL is the previous round's to four digits after every change
(mlx-community 4bit 2.352e-3 / 5.530e-2 / 1.509e-2, top-1 16/16, 83/96, 126/128; UD-IQ3_XXS
2.843e-3 / 3.623e-2 / 1.050e-2, 16/16, 87/96, 124/128; Q8_0 7.137e-4 / 1.155e-2 / 8.766e-4, 16/16,
94/96, 128/128).

**Kept** (mlx-community 4bit; profile times are `OXINFER_INKLING_PROFILE` stage times, us a stage):

- **The MLP's message gate leaves its norm to the kernels after it.** `ink_gfg` writes the gated
  input times the norm's weights and, per block of 64 channels, the sum of the squares of the
  unweighted values (one threadgroup sum); the router's matvec (`ink_mvr`) and the experts' gate /
  up kernels (`_rpair`, `_gpair`) sum those 36 partials in a SIMD-group (`ink_gscale`, the same
  sum in each) and scale their dot products by the norm. The norm stage (5.9 us) goes on the 24
  gated layer applications; `ink_gfg` 7.5 -> 7.8 us, the router 4.75 -> 4.9, the gate / up kernel
  +0.4.
- **The attention's three gates the same way**, the scale in the projections after them:
  passes of one token run `ink_mvs_*`, the decode library's one-token matvec (`mv_acc` and
  `mv_finish`'s sums for the matrix's rows and SIMD-groups a threadgroup) times the gate's norm;
  passes of several tokens the decode library's multi-token matvecs and then `ink_gsc`, the same
  product, so that a verification pass still gives the one-token logits. One stage fewer on 24
  layer applications; profile 9.68 -> 9.42 ms; tg64 chained 8.97 -> 8.83 ms; UD-IQ3_XXS 10.12 ->
  9.99 ms of stages.
- **A token's key splits merge in the attention kernel**: past 64 keys (two or more splits) the
  last split of a (token, key head) to finish, by a counter in the arena (fences around the atomic,
  reset by the last), merges the splits as `ink_attn_merge` did, with its arithmetic (the same
  logits bit for bit). Done as that kernel does it, the merge took 6.5 us in the last threadgroup;
  with its loads spread over the threadgroup (the splits' maxima and sums a thread each, the
  weights per head, then every split's partial of an output loaded together) 4.4 us. At 300
  tokens of context: attention 16.7 + merge 6.9 -> 21.7 us a layer; 10.10-10.17 -> 9.98-10.00 ms of
  stages.
- **Passes of 2 to 16 tokens route and group their experts in one kernel** (`ink_route_group`:
  `ink_route`'s single SIMD-group routing, a SIMD-group a token, then `ink_xgroup`'s grouping in
  the same threadgroup; the same `sel`, `grp` and `asg`): 4.2 + 5.6 -> 7.0 us a layer of a 4-token
  pass.
- **`inkling2_bench --exact N`**: N tokens as one verification pass against the same N one at a
  time after prompts of 64 and 200 tokens. Q8_0, UD-IQ3_XXS and the release: 0 of the 600174
  logits of 3 tokens differ, before and after this round. mlx-community 4bit: up to 1.4e-5, a third
  to most of the logits, before this round too: the decode library's multi-token and one-token
  matvecs of MLX's affine 4-bit rows (`wdec` / `wdot` against `mdot`) round differently
  (`decode_mvk_matches_single_token` checks Q4 without the affine offsets). That is the near tie
  that made the 4-bit chat output with DSpark part from the plain one in rounds 2 and 3 (it no
  longer does on that prompt, by chance).

**Measured and dropped:**

- **Multi-token dense matvecs of Inkling's own** (`ink_mvk_*`: `ink_mvc_*`'s one-token sums for
  every token, 4 SIMD-groups a threadgroup of 1, 2 or 4 rows each, each token's x chunk loaded once
  for the rows): the attention's projections in a 4-token pass 66 us a layer with the decode
  library's kernel against 85 / 82 / 93; the weights decoded once a chunk (`wdec`) 76 / 103 / 382
  (registers); the x chunks loaded coalesced (lane l the l-th 16 bytes of every 512, a wrong
  result, for timing) 86 / 81 / 94: the x loads are not what bounds it. The decode library's
  kernel costs about 9 us a stage a token (1 token 27.5 us, 2 47.8, 3 56.8, 4 65.9, 8 122): a
  4-token pass's dense matvecs take 2.3 times a one-token pass's, the experts of its tokens
  (about 27 of the 128) 2.2 to 2.4 times theirs.
- **The convolution after the output projection in the multi-token matvec** (`mvk_body`, then the
  convolution by the lane that wrote each row, token by token: the same logits): 26.8 + 7.1 ->
  37.0 us; a lane per (channel, token) 33.2. The convolution stage is spread over the GPU and
  cheap; the matvec's tail is not.
- **Routing and grouping inside the experts' gate / up kernel** for passes of 2 to 8 tokens (every
  SIMD-group routing the pass's tokens and numbering the experts by a vote per token, threadgroup
  (0, 0) writing the tables; the same logits): 127 + 4.2 + 5.6 -> 305 us a layer. Every
  SIMD-group's weight loads wait for its routing of all the tokens.
- **Prefetching the next stage's weights beside a small kernel** (a kernel reading a word of
  every 128 bytes, dispatched in the same stage): all of the attention's projections (11.7 MB)
  read beside the attention's input mix take the projections' stage 28.3 -> 25.4 us, and the mix's
  stage 7.8 -> 16.6 (it streams at the full rate beside it); a tenth to half of them 8.85 -> 8.86 to
  8.95 ms a token. The output projection read beside the attention kernel: 14.5 -> 12.5 us, the
  attention 15.8 -> 18.8. The system cache gives back about a quarter of a second read's time,
  and the small stages are too short to hide the reads.

**Speculative decoding** (the CLI, 256 tokens, greedy, `--no-system`, one run each, the two builds
interleaved, load 3.0-4.2; DSpark with unsloth's Q8_0 draft by path; every output is the same
build's plain one, and the plain outputs are the previous build's):

| Checkpoint | prompt | plain | prompt lookup (default) | DSpark draft |
|---|---|---:|---:|---:|
| mlx-community 4bit | code | 109.1 -> **111.4** | 108.0 -> 110.7 (1.02 tok/forward, 19% of drafts) | 106.2 -> 108.0 (1.17, 67%) |
| | chat | 109.1 -> **110.9** | 123.4 -> **126.5** (1.30, 84%) | 101.6 -> 103.8 (1.02, 28%; before: parts from plain) |
| unsloth UD-IQ3_XXS | code | 102.1 -> **104.0** | 101.5 -> 103.2 (1.02, 29%) | 96.2 -> 98.9 (1.16, 64%) |
| | chat | 102.0 -> **103.9** | 100.5 -> 102.0 (1.00, 0%) | 94.9 -> 97.2 (1.04, 36%) |
| ggml-org Q8_0 | code | 79.8 -> **81.2** | 79.3 -> 80.6 (1.01, 15%) | 82.7 -> **84.2** (1.42, 60%) |
| | chat | 79.8 -> **81.2** | 81.4 -> **83.5** (1.04, 89%) | 76.4 -> 77.8 (1.08, 44%) |

Plain and speculative decoding gained alike (1.5-2.5%): the verification passes lost a stage a
layer (the routing) and the gates' norms as one-token passes did, but their cost is the dense
matvecs and the experts of their tokens. Prompt lookup on the chat prompt with the 4-bit file:
126.5 tok/s.

**What is left to 125 tok/s plain** (8.0 ms). A chained one-token pass is 8.86 ms (mlx-community
4bit), 9.35 ms of stage time in the profile: 7.5 ms in the bandwidth kernels with what was fused
into them (gate / up with the routing 53.8 us x 44, down with the convolution 34.0 x 44, the
attention's projections 28.4 x 40 and 29.0 x 8, the output projection with its convolution 14.6 x
48, the LM head 0.47 ms, the MXFP8 layers' experts 0.55 ms, the gates' down projections 5.7 x 48,
the router 4.9 x 48) and 1.9 ms in the others (the attention 15.9 x 48, 21.7 past 64 keys; the
mixes 7.5 x 89; `ink_gfg` 7.9 x 48). The 2.7-2.9 GB a token reads stream in 4.9-5.3 ms at 550
GB/s, so the bandwidth kernels hold about 2 ms of their stages' start, ramp and tail (3-4 us over
about 290 stages) and of the small work fused into them; this round found that the stream's start
does not move into the small stages before it (the prefetch above). The small kernels are chains
of a few dependent round trips in one or a few threadgroups (the mixes, the attention at short
ranges, the gates), and this round and the last folded them into a neighbour wherever one could
take them; what is left of them is their latency. A 4-token verification pass is 2.2 times a
one-token pass (19.7 against 9.1 ms), so drafts pay only above about 2.2 tokens a round: its
floor is the decode library's multi-token dense matvec (2.3 times the one-token time at 4 tokens,
about 9 us a stage a token) and the experts of the drafted tokens (2.2-2.4 times).

**Round 5 (November 2026): the attention a head a threadgroup, the mixes, the experts' down rows.**
The rule of rounds 2-4 (decode KL against the float32 references within the noise of the previous
build, measured with `--chunk 16`; top-1 agreement on the three references; coherent greedy text
with `--no-system`; verification passes still giving the one-token logits bit for bit). The goal
was plain greedy decoding at 125 tok/s (8.0 ms a token) on the 4-bit file; this round reached
8.25 ms (121.2 tok/s; 8.17 in a quieter batch), and prompt lookup on chat 129.3.

Before / after (best of 4 interleaved runs of `inkling2_bench -n 64 -r 2 -v 1,4 --chain`, load
3.6-5.4; "one-token pass" and "4-token pass" are `verify1` / `verify4`):

| Checkpoint | tg64 chained ms / tok/s before | after | one-token pass ms | 4-token pass ms |
|---|---:|---:|---:|---:|
| mlx-community 4bit | 8.86 / 112.9 | **8.25 / 121.2** | 9.14 -> 8.64 | 19.87 -> 19.60 |
| unsloth UD-IQ3_XXS | 9.28 / 107.8 | **8.57 / 116.7** | 9.57 -> 8.83 | 20.35 -> 19.61 |
| ggml-org Q8_0 | 12.18 / 82.1 | **11.50 / 87.0** | 12.41 -> 11.75 | 22.84 -> 22.06 |

**Where a one-token pass goes against the bytes it reads** (`OXINFER_INKLING_PROFILE=32`,
mlx-community 4bit, us a stage, 9343 -> 8796 us of stage time; "floor": the stage's bytes at the
550 GB/s a long stream reaches). The token reads about 2.88 GB, 5.24 ms at 550 GB/s:

| Stage (count) | bytes | floor | before | after |
|---|---:|---:|---:|---:|
| routed gate / up with the routing (44) | 23.9 MB | 43.5 | 53.3 | 53.8 |
| routed down with the convolution (44) | 11.9 MB | 21.7 | 33.8 | **30.7** |
| attention projections (40 + 8) | 11.1 MB | 20.3 | 28.5 / 29.0 | 28.8 / 29.2 |
| output projection with the convolution (48) | 4.0 MB | 7.2 | 14.3 | 14.5 |
| attention with its queries, keys and values (48) | < 0.1 MB | | 15.9 | **10.9** |
| mixes (89 + 7) | 0.06 MB | | 7.8 | **5.7** |
| LM head (1) | 260.5 MB | 474 | 475 | 474 |
| message gates' forget / gain (48) | 1.2 MB a gate | 2.1 | 8.0 | 7.9 |
| MXFP8 layers' gate / up, down (4) | 43.8, 21.9 MB | 79.6, 39.8 | 85.9, 51.4 | 86.2, 47.6 |
| message gates' down projections (48) | 0.6 MB a gate | 1.1 | 5.7 | 5.8 |
| router (48) | 1.2 MB | 2.1 | 4.9 | 5.1 |

The bandwidth kernels (the first four rows, the head and the MXFP8 experts) take 6.8 ms of the 8.8
for 2.82 GB, 415 GB/s; the routed gate / up stage streams at 445 GB/s, its down stage at 390, the
attention's projections at 385, the output projection at 275. The latency kernels (attention,
mixes, gates, router) take 2.0 ms. Every stage carries about 1.2 us of dispatch and barrier and the
bandwidth stages 3-4 us of ramp and tail (rounds 2-4), 535 barriers a token.

**Accuracy** (mean decode KL against the float32 references, `inkling2_check --chunk 16`; top-1
16/16, 96/96 and 128/128 for both):

| Build | 24 + 16 | 620 + 96 | 357 + 128 |
|---|---:|---:|---:|
| previous round (round 4's last build) | 5.845e-12 | 2.373e-11 | 7.588e-13 |
| this round | 3.817e-12 | 2.092e-11 | 6.649e-13 |

Within the 1.8e-11 to 2.8e-11 that round 2's builds spanned on the 620-token prompt. The quantized
checkpoints' decode KL is the previous round's to four digits (mlx-community 4bit 2.352e-3 /
5.530e-2 / 1.509e-2, top-1 16/16, 83/96, 126/128; UD-IQ3_XXS 2.843e-3 / 3.623e-2 / 1.050e-2, 16/16,
87/96, 124/128; Q8_0 7.137e-4 / 1.155e-2 / 8.766e-4, 16/16, 94/96, 128/128). `inkling2_bench
--exact 2,4,8,12` after 64 and 200 tokens: 0 logits differ on Q8_0, UD-IQ3_XXS, the release and
mlx-community 4bit (the 4-bit file's affine rows now round alike in both matvecs on master). Of the
9 greedy replies of 160 tokens (`--no-system`), 4 are the previous build's and 5 part from it at
bytes 154-484 of 491-664, all coherent ("Need be accurate" for "Need be careful", "crafting/jewelry"
for "crafting/art", the same plan of a function reworded).

**Kept** (the arithmetic of one-token passes and verification passes changed together):

- **The attention a query head a threadgroup** (`ink_attf`, passes of up to 8 tokens): 24
  threadgroups instead of 8 of 3 heads each, each making its head's query, relative vector, and its
  key head's key and value (the first of the three writes them to the cache), with the same sums in
  the same order, so the same logits bit for bit. 15.9 -> 12.9 us a layer
  (`OXINFER_INKLING_ATTQ=0`: the heads of a group together).
- **The relative bias in the key's dot product** (`ink_attf`, `ink_attv`): lane d < 16 adds
  `r_d bank[d][dist]` to its part of the SIMD-group sum, the bank's column loaded with the key,
  instead of a pass over the range into threadgroup memory and a barrier before the keys; the
  heads' output gates and sinks are loaded at the kernel's start. 12.9 -> 10.9 us.
- **The mixes' threadgroup sums as SIMD-group sums** (SIMD-group j sums value j over the 32
  SIMD-groups, the output's sum of squares by every SIMD-group) instead of a loop of 32 loads in
  one thread: 7.8 -> 7.0 us; **`ink_mix5`** for at most 5 block states (Inkling-2-Mini's most: the
  others' registers freed; the same logits): 7.0 -> 5.7 us. Together 0.2 ms a token.
- **The experts' down rows on 16 lanes** (`_dconv`, `_gsum`: about 3 chunks a lane rather than the
  largest power of two dividing the chunk count, 4 lanes of 9 chunks for 1152 values): 35.3 ->
  30.6 us a layer (8 lanes 31.9, 32 lanes 35.4); 0.15-0.2 ms a token. The gate / up kernels stay at
  8 lanes (4: 58.2 us, 16: 56.4, against 53.9).
- **IQ3_XXS, IQ2_S and IQ2_XXS experts on dots of their own** (`MXIQ3_XXS`, the decode library's
  `MXIQ2_S` / `MXIQ2_XXS`: the signs applied to the magnitude bytes, the scale to the chunk's sum,
  the block read as 16-bit words; `OXINFER_INKLING_XDOTS=0`: the generic loader's): UD-IQ3_XXS gate /
  up 48.9 -> 46.5 us (IQ3_XXS) and 49.0 -> 47.3 (IQ2_S). Those kernels stay bound by their decoding:
  16.3 MB in 46.5 us, 350 GB/s.

**Measured and dropped:**

- **Kernels that wait for the one before instead of a barrier.** Upper bounds first (wrong results,
  timing only): without the barrier between the experts' gate / up and down kernels, 8.91 -> 8.17 ms
  a token; without any barrier, 5.81 ms. Then the real thing, every waiting kernel dispatched after
  the one it waits for in the same stage and spinning (one thread a threadgroup) on a count its
  threadgroups make (fences around the atomics, as the attention's merge): the down kernel's
  SIMD-group per slot waiting for its slot's gate / up threadgroups, 9.07 -> 10.01 ms (host loop);
  a down kernel a slot a threadgroup (`_dslot`: the slot's rows into the arena, the last slot of a
  row block summing them in order and running the convolution, bit for bit) waiting the same way,
  8.31 -> 8.99 ms, and 8.94 with a barrier instead (the kernel itself is 0.6 ms slower); the slots in
  2, 4 or 8 groups, group i's gate / up rows beside group i - 1's down rows, barriers between: 9.35,
  10.15, 11.09 ms; the mixes waiting for the output projection's and the down kernel's threadgroups
  (their loads of the block states first): 8.38 -> 8.62 ms; the output projection waiting for the
  attention's threadgroups with its rows' first chunks loaded meanwhile: 9.15 ms; the router waiting
  for the mix or the gate with its weights loaded: 9.12. Every variant gave the same logits bit for
  bit and no wait gave up (each ended after 4M polls at most, flagging it); the waiting
  threadgroups cost more than the barriers they replace.
- **The router in the MLP gate's kernel** (`ink_gfg` with the router's columns of its 64 channels,
  the last threadgroup summing the 36 partials): 8.0 + 5.0 -> 12.4 us; no gain over the two stages.
  **The routing in the router's last threadgroup** rather than in every SIMD-group of the gate / up
  kernel (the routing is 3 us of that kernel's 53): 8.17 ms either way.
- **The mix's output norm from the sums of its first pass** (the states' and x's dot products, so
  one threadgroup reduction instead of two): 7.8 -> 24.5 us (27 sums a thread spill).
- **Other shapes**: 4 keys at a time in the attention (11.4 against 10.6 us); 2 or 8 SIMD-groups a
  threadgroup in the gate / up and output projection kernels; NVFP4's 16 code bytes as one load and
  its two scales as one word; the message gate's inputs loaded first; one or two command buffers a
  chained pass instead of seven (8.85-8.87 against 8.88 ms): all within the noise.

**Short-range attention.** The faster attention for short ranges that round 1 dropped for the
greedy-equality rule is the one round 2 brought back (`ink_attv`, keys interleaved over the 8
SIMD-groups, splits of a fifth of the range); this round's kernel is that one with a head a
threadgroup and the bias folded in.

**Speculative decoding** (the CLI, 256 tokens, greedy, `--no-system`, one run each, the two builds
interleaved, load 2-4; "same": the output is the same build's plain one):

| Checkpoint | prompt | plain | prompt lookup (default) |
|---|---|---:|---:|
| mlx-community 4bit | code | 104.2 -> **111.5** | 105.0 -> 113.1 (1.02 tok/forward, 36% of drafts; same) |
| | chat | 109.4 -> **115.9** | 121.5 -> **129.3** (1.19, 87%; same) |
| unsloth UD-IQ3_XXS | code | 106.5 -> **114.8** | 106.6 -> 115.4 (1.02, 56%; same) |
| | chat | 106.4 -> **114.9** | 106.7 -> 115.1 (1.01, 33%; same) |
| ggml-org Q8_0 | code | 81.6 -> **86.0** | 81.5 -> 85.9 (1.02, 33%; same) |
| | chat | 81.3 -> **85.8** | 83.0 -> **87.4** (1.03, 88%; same) |

The plain outputs of this build are the previous build's on the code prompts and on the 4-bit
file's chat; the Q8_0 and UD-IQ3_XXS chat replies part from them at bytes 605 and 556 ("taiyaki,
yatsuhashi, mochi" for "taiyaki, yatsuhashi"; "Historic center and temples" for "Classic temples
and old Kyoto").

**What is left to 125 tok/s plain** (8.0 ms; this round's 8.17-8.25 on the 4-bit file). The pass
is 8.8 ms of stage time: 6.8 ms in bandwidth kernels that move 2.82 GB at 415 GB/s, and 2.0 ms
in the latency chain. The stream's floor is 5.2 ms; the gap is the 3-4 us of start, ramp and tail
of about 190 bandwidth stages (0.7 ms) and their kernels' own 10-30% below a flat stream (the down
and output projection the furthest). The measurements above say the barriers are worth up to 0.7
ms at the experts alone and 3 ms in all, but only as concurrency the dependencies forbid: the
waits that keep the dependencies cost more than the barriers. What remains in reach is per-kernel:
the output projection at 275 GB/s and the gate / up kernel's in-kernel routing (3 us a layer, which
moved elsewhere costs the same).

**Round 6 (November 2026): small weights read ahead beside the latency kernels, the routing in one
SIMD-group of the gate / up kernel.** The rule of the earlier rounds, held more strictly: the 9
greedy replies of 160 tokens (`--no-system`; 3 prompts on unsloth UD-IQ3_XXS, mlx-community 4bit and
ggml-org Q8_0) are master's byte for byte, and neither change touches the arithmetic (the routing
picks and weights are computed by the same code in the same order; the read-ahead only loads).

Before / after (`inkling2_bench -p 0 -n 64 -r 2 --chain`, the builds alternated 4 times under the
bench lock, load 4.4-8.2; best run of each):

| Checkpoint | tg64 chained before | after |
|---|---:|---:|
| unsloth UD-IQ3_XXS | 8.58 ms / 116.5 tok/s | **8.14 ms / 122.9 tok/s** (+5.5%) |
| mlx-community 4bit | 8.22 ms / 121.7 tok/s | **8.07 ms / 124.0 tok/s** (+1.9%) |
| ggml-org Q8_0 | 11.45 ms / 87.3 tok/s | **11.28 ms / 88.7 tok/s** (+1.6%) |

Every one of the 4 alternations had the new build ahead. llama.cpp (`llama-bench -p 0 -n 64`, its
`inkling2_loop` architecture, build 253671d, the same lock): UD-IQ3_XXS 21.9 tok/s, Q8_0 37.8.

**Kept:**

- **The routing in one SIMD-group of each gate / up threadgroup** (`_rpair`). Every SIMD-group of
  the kernel routed the token (the sigmoid scores of 128 experts and k rounds of a SIMD-group
  maximum) before loading its rows, and took its threadgroup's expert by a shuffle. Now the first
  SIMD-group routes, stopping at its threadgroup's pick (pick y needs y + 1 rounds, not k; the
  threadgroup that writes the picks and weights to `sel` does all k), and hands the expert to the
  others through threadgroup memory behind one barrier. The same picks and weights bit for bit.
  UD-IQ3_XXS 116.5 -> about 118.5 tok/s on its own (`OXINFER_INKLING_PF=0` against master).
- **Small weights read ahead into the system cache beside the latency kernels before them**
  (`ink_pf`: 32 threadgroups of 256 threads loading a word of each 128-byte line of up to 16 address
  ranges, dispatched in the same stage as the kernels beside them; the weights are reached by GPU
  address, resident through the residency set). The lists, per layer: the output projection beside
  the attention kernel, the attention gates' down rows beside the attention's input mix, the MLP
  gate's down rows and forget / gain rows beside the MLP's input mix, and the router beside the MLP
  gate's forget / gain stage (or the MLP's mix where it has no gate). About 118.5 -> 122.9 tok/s on
  UD-IQ3_XXS. `OXINFER_INKLING_PF=MASK` picks the lists (a sum of the values in docs/inkling.md; default 118 = 2 + 4 + 16 + 32 + 64; 0 none).

**Measured and dropped:**

- **The attention's projections read ahead** (value 1, 11.1 MB a layer, beside the message gates'
  forget / gain stage or the input mix): 121.7 -> 117-119 tok/s, as round 5 found for them: the
  reads outlast the small stage they sit beside. Adding the attention gates' forget / gain rows
  (value 8, mask 126) was within the noise of the default, so they stay out.
- **More or fewer read-ahead threadgroups**: 8 slower (118.1 against 120-122), 16 and 64 within the
  noise of 32.

Round 5 read ahead whole projections, whose reads take longer than the mixes beside them; the lists
kept here are each well under a megabyte, short enough to finish inside the latency kernel's own
time, and the stage after them then starts from the system cache.

#### Inkling-2-Mini at long contexts on Metal (November 2026)

The use this round aimed at is a coding agent's: `oxinfer serve` with prompts of 30k-130k tokens,
each turn appending a few thousand. Two things were measured at depths of 0 to 128k positions: a
chunk of 2048 tokens appended to the context (`examples/inkling2_ctx_bench MODEL DEPTH --prefill
2048 --reps 2`, the caches filled with placeholder rows; the second pass runs 2048 positions
further), and decoding there (32 one-token steps, not chained). llama.cpp: `llama-bench -fa 1 -p
2048 -n 32 -d DEPTH -r 1` (master `de30697`, f16 caches; its depth is a real prompt).
UD-IQ3_XXS, M5 Max, the two oxinfer builds alternated run by run under the bench lock, load
averages 5-13 (other sessions' jobs). tok/s:

| depth | KV | llama.cpp pp2048 / tg32 | before: 2048 at depth (two passes) / decode | after | after / llama.cpp |
|---:|---|---|---|---|---|
| 0 | f16 | 650 / 43.9 | 1563, 1305 / 101.0 | **1700, 1572 / 102.2** | 2.6x / 2.3x |
| | f32 | | 1521, 1272 / 97.7 | 1585, 1419 / 96.3 | |
| | q8 | | 1509, 1272 / 102.2 | 1570, 1418 / 103.0 | |
| 16k | f16 | 373 / 34.6 | 944, 882 / 88.3 | **1469, 1427 / 89.5** | 3.9x / 2.6x |
| | f32 | | 753, 618 / 69.8 | 1189, 1086 / 76.8 | |
| | q8 | | 750, 678 / 86.6 | 1073, 995 / 91.5 | |
| 32k | f16 | 273 / 39.1 | 642, 553 / 74.3 | **1328, 1224 / 79.9** | 4.9x / 2.0x |
| | f32 | | 444, 372 / 54.2 | 970, 813 / 65.1 | |
| | q8 | | 471, 429 / 74.2 | 813, 756 / 83.5 | |
| 64k | f16 | 191 / 34.6 | 360, 326 / 56.8 | **1111, 911 / 65.1** | 5.8x / 1.9x |
| | f32 | | 237, 214 / 32.8 | 639, 531 / 50.2 | |
| | q8 | | 272, 257 / 57.0 | 591, 539 / 71.7 | |
| 128k | f16 | 105 / 28.5 | 159, 148 / 33.6 | **813, 624 / 49.8** | 7.7x / 1.7x |
| | f32 | | 86, 84 / 17.0 | 347, 323 / 35.6 | |
| | q8 | | 143, 137 / 39.2 | 364, 348 / 59.2 | |

(At 128k in a quieter window, before this round's last changes: f16 decoding 52-57 tok/s.) The
cache type is now f16 by default on Metal (`kv_cache=auto`; it was f32): the "before" column's
default row is f32, so a session at 128k went from 86 tok/s of prefill and 17.0 of decoding to 813
and 49.8. What changed:

- **Flash attention for the prefill passes' full-attention layers** (`ink_fa_*` in
  `metal_inkling_pf.metal`). The 8 full-attention applications ran a threadgroup per (token, key
  head, split of 256+ keys) walking its keys one by one in f32: every query read every key, so a
  2048-token chunk at 128k read the caches 2048 times over (23 s for the chunk). A threadgroup now
  takes 16 queries of one head and walks 128 keys at a time on the matrix units (`matmul2d`, as
  `pfm_128`: S = Q K^T to threadgroup memory, an online softmax whose maximum moves lazily, P V into
  a cooperative tensor), the f32 or f16 rows read in place; q8 rows are dequantized into a half
  tile of 64 keys in threadgroup memory. The relative bias (16 bank profiles of the backward
  distance, below 1024) is added on the tiles within its extent, the sink joins the sums at the
  end and the gate multiplies the output, so the splits' merge kernel goes too. Against the split
  kernels on the same caches (`fa_tests::flash_attention_matches_splits`: 24 / 8 heads of 128,
  passes of 70-512 tokens from 0, 1800 and 4097 positions): max difference 7e-7 (f32 rows, f32
  operands), 2.7e-4 (f16) and 4.5e-4 (q8) of outputs up to 0.7. In the engine, the attention outputs
  of a real pass match the split kernels' to 1.4e-5. 16 queries and 128 keys beat 32 and 64, 16 and
  64, and two SIMD-groups (64k positions, f16).
- **Decoding: a threadgroup per key head from 16k positions.** One-token passes (`ink_attf`) ran a
  threadgroup per query head, so each key and value row was read by 3 threadgroups (24 query heads
  on 8 key heads). From 16384 positions a threadgroup takes a key head's three query heads (the
  kernel already had that form): 32.1 -> 53.1 tok/s at 128k (f16), level at 16k. The sums are the
  same, so the logits are bit for bit those of one head a threadgroup (checked at 0, 4k and 16k
  positions after 64 steps) and verification passes still give the one-token logits. More keys in
  flight per SIMD-group (4, 8, 16 instead of 2) did not help: 4 within noise, 16 slower.
- **Full-attention caches grow by a quarter** (rounded to 1024 rows) instead of to the next power of
  two: a 130k-position session in f32 rows held 17 GB of caches for 8.7 GB used.
- **f16 caches by default on Metal**: half the bytes per decoded token (4.3 GB at 128k instead of
  8.6) and the prefill's half operands read in place. `kv_cache=f32` (`--kv-cache f32`) keeps the
  exact caches; the CPU and CUDA stay f32 by default.

Agreement, on a real prompt (the first 120 KB of these docs, 40177 tokens, fed in chunks of 2048;
`inkling2_ctx_bench --text`): the 24 greedy tokens after it are the same with f32 and f16 caches
and with the split and flash kernels. The logits after the prompt differ by KL 1.2e-2 between
the two f32 attention kernels, 3.7e-3 with f16 caches, 5.9e-3 between f32 and f16 caches with the
old kernels; on 11589 tokens against the CPU (f32): KL 1.3e-2 for the split kernels, 2.6e-2 for
the flash ones, top-1 the same. A perturbation of 1e-5 in one layer's attention outputs moves the
logits as much as these, so this is the prompt's sensitivity (the 8-of-128 expert choices of
thousands of tokens), not the kernels' error.

What is left at 128k: decoding spends 9-10 ms of its 18-20 ms in the 8 full-attention layers
reading 4.3 GB (about 450 GB/s, near this GPU's stream); q8 caches (2.4 GB) decode faster there
(59.2 against 49.8) but prefill at half the speed of f16 (their tiles are dequantized through
threadgroup memory). The flash kernel spends about 0.45 s of a 2048-token chunk at 64k (about 3
TFLOPS); a threadgroup holding a key head's three query heads (each tile read once rather than
three times) was not tried.

#### Inkling-2-Mini at long contexts on Metal, round 2 (November 2026)

The same measurements as the section above (`inkling2_ctx_bench MODEL DEPTH --kv KV --prefill
2048 --reps 2`, UD-IQ3_XXS, M5 Max), the build before this round and after it alternated run by
run under the bench lock in a quieter window (load averages 2-4), so the "before" column is faster
than the table above. tok/s, 2048 tokens appended (two passes) / decoding:

| depth | KV | llama.cpp pp2048 | before | after | after / llama.cpp |
|---:|---|---:|---|---|---:|
| 0 | f16 | 650 | 1713, 1452 / 100.0 | **1940, 1792 / 100.6** | 3.0x |
| | q8 | | 1601, 1355 / 102.4 | **1921, 1814 / 104.2** | |
| 32k | f16 | 273 | 1362, 1355 / 85.2 | **1633, 1628 / 84.8** | 6.0x |
| | q8 | | 841, 807 / 89.3 | **1421, 1405 / 88.9** | |
| 128k | f16 | 105 | 907, 888 / 53.6 | **1146, 1143 / 56.1** | 10.9x |
| | q8 | | 381, 372 / 62.9 | **827, 823 / 62.7** | |

What changed (`ink_fa_*` in `metal_inkling_pf.metal`; kernel times from
`metal::inkling::fa_tests::flash_attention_bench`, an ignored test: 512 queries of 24 heads on 8,
synthetic caches; `OXINFER_INKLING_PF_METAL=FILE` swaps the shader source for experiments):

- **The queries in device memory, the probabilities over the scores.** Each threadgroup converts
  its queries (times the scale and log2 e) to half rows in the arena's `part` (unused by the flash
  path) and the products read them from there; the probabilities are written as half over the
  first half of their own scores' rows. Threadgroup memory then holds the scores only (16 KB for
  32 queries and 128 keys), so a threadgroup takes 32 queries rather than 16, and the key tiles
  every query sees whole, beyond the relative bias's extent, skip the masks and the bias test.
  f16 caches, 512 queries after 64k positions: 15.0 -> 11.1 ms (27 -> 37 TFLOP/s); after 128k
  29.8 -> 21.8 ms. Measured and dropped: a key head's 3 query heads as the 48 rows of one
  threadgroup (sharing the key and value tiles: 27 TFLOP/s, 64-key tiles 20-23), 16 queries with
  2 or 4 SIMD-groups (26-31), 8 SIMD-groups (24), 64 queries on 64 keys (11-22), and scores,
  softmax and probabilities in the SIMD-groups' registers (cooperative tensors with
  `reduce_rows`, as `un_flash_body`, one SIMD-group a query block: 6.5-13.5 TFLOP/s; even its
  products alone ran at 15-18).
- **int8 caches: the next tile's rows in registers.** `ink_fa_q` dequantized 64 keys into
  threadgroup memory right before each product, waiting on its loads; each thread now loads its
  share of the next tile's raw rows and scales (16 values a load) while the threadgroup works on
  the current one, and only converts and stores them when they are due. 58 -> 22.6 ms after 64k,
  121 -> 44.8 ms after 128k. Dropped: the products on int8 operands (MPP's `half x int8`,
  a product per 32 dimensions with the key scales on the scores and the value scales on bf16
  probabilities: 52-65 ms; the products alone took 59), 3 heads sharing a tile, 32 queries, 32-key
  tiles, 2 or 8 SIMD-groups, dequantizing in half arithmetic (no faster, less exact).
- **The sliding-window layers on the flash kernel too** (5 of 6): their keys come
  from the window's ring (`cap` rows) and the pass's own rows apart (`tmp`), a tile never
  straddling the two or the ring's end; the window and the relative bias (every key of the window
  has one) are applied per element. A pass of 512 tokens after 4096 positions: 2.26 -> 1.00 ms
  (f16), 2.80 -> 1.20 ms (q8) per layer against the splits and the merge; that is most of the
  gain at depth 0.

Agreement: `fa_tests::flash_attention_matches_splits` now also covers windows (a ring of 1088
rows, passes from 0, 700 and 5000 positions): max difference to the split kernels 1e-6 (f32 rows),
2.7e-4 (f16), 4.5e-4 (q8) of outputs up to 0.7. On a real prompt (the first 120 KB of these docs,
44943 tokens fed in passes of 2048, `inkling2_ctx_bench --text`, the split kernels with
`OXINFER_INKLING_FA=0`): the top token after it is the same for all six runs (f32 / f16 / q8
caches, flash / split kernels); KL of the logits against the split kernels on f32 caches: 3.0e-2
(flash, f32), 2.6e-2 (flash, f16), 2.3e-2 (split, f16), 4.2e-2 (flash, q8), 4.5e-2 (split, q8);
flash against split on the same cache type 3.5e-2 (f16) and 2.8e-2 (q8). The 24 greedy tokens
agree for the first 17 everywhere, then the runs split into two continuations at a near tie, each
taken by flash and split runs alike (f32 split = f16 flash; f32 flash = q8 flash = q8 split).
These are the prompt's sensitivity (the f32 flash kernel differs from the splits by 7e-7 per
output) rather than the kernels' error.

int8 caches as the default above some length: not done. At 128k, a turn of 2048 new tokens and
500 decoded ones takes 1.79 + 8.9 = 10.7 s with f16 caches and 2.48 + 7.97 = 10.4 s with q8 (half
the cache memory: 2.4 GB against 4.3), a wash, and below that f16 is ahead; `kv_cache=q8` stays
the choice for memory.

**Other models' prefill attention.** Qwen3 / 3.5 / 3.6, Llama, Gemma 3 / 4 already attend on the
matrix units at any depth (`pfm_*` over the half caches, `gpu_kv=f16` by default); DeepSeek V4 has
its own compressed attention. `pfm_body` took the same two changes (probabilities over the scores,
the mask-free tiles; the queries stay in threadgroup memory, no scratch there) and `pfm_128` 32
queries: `metal::decode::tests::pf_attn_bench`, 2048 queries after 30000 positions: 32 x 128 heads
on 8 31.3 -> 22.7 ms (33 -> 46 TFLOP/s), 32 x 512 on 4 (Gemma 4's global layers) 74.1 -> 58.9 ms,
heads of 256 level (32 queries there need 64-key tiles: slower), from position 0 level to 15%
faster. Qwen3-8B Q8_0, `parity_bench pp=2048 pp_depth=16384,32768` (new: N tokens appended after a
prompt of D, as llama-bench's `-p N -d D`): 1502 and 898 tok/s against llama.cpp's 1050 and 698
(`llama-bench -fa 1 -p 2048 -d ...`; 2793 at depth 0).

#### Inkling-2-Mini sampled decoding on Metal (November 2026)

The server samples unless a request says otherwise: OpenAI's defaults (temperature 1, top-p 1,
no top-k) over the model's own (`generation_config.json`: temperature 1), which is what a client
such as opencode gets. Every round before this one measured greedy decoding (`--temp 0`, the
CLI's default); sampled, the same model decoded about a third slower:

- the host's sampler **sorted the whole vocabulary** for every token (`Sampler::candidates`: top-k
  0 means every one of the 201024 tokens a candidate, sorted by probability before the top-p walk),
  about 3 ms a token, and each verified position of a speculative round sorted again
  (`Sampler::distribution`), then built a hash map of the draft's distribution (DSpark: the whole
  vocabulary as well);
- **no chaining**: only greedy passes were chained on the device (`decode_greedy`), so every
  sampled token was a one-token pass with its 0.8 MB of logits copied back, a wait for the host
  and a cold start of the next command buffer.

Now: a draw over the whole vocabulary takes the tokens in token order (`sampler::sample_full`: the
first token at which the cumulative weight `exp((l - max) / T)` reaches the uniform times the
total; the same distribution, no sort, 0.2 ms), speculative rounds keep such distributions dense
(`sampler::Dist`, `qwen_mtp::speculative_accept_dist`: the same acceptance test and draws), and
Inkling's passes chain on the device when sampling too (`Inkling2Model::decode_sampled`, its
`_feats` variant for the DSpark / MTP decoders' plain rounds): the host writes one uniform from
the sampler's generator into each queued pass's slot, the soft-cap kernel's threadgroups write
their largest logit and sum of weights, and `ink_samp` (one threadgroup of 1024) picks the block
and then the token as `sample_full` does. The generator is left as if it had drawn only for the
tokens kept, so chained and one-token sampling give the same tokens from the same seed (256
tokens at temperature 1: the same text with `OXINFER_GPU_CHAIN=0`; `tests/gpu_chain.rs` on a tiny
checkpoint). Top-k / top-p cuts, a repetition penalty or a grammar kept the host's sampler (top-k
and top-p still sorted, but only once a token; all but a grammar chain since the round below).

Before / after (unsloth UD-IQ3_XXS, the CLI with the server's sampling: `--temp 1 --top-k 0
--top-p 1 --seed 7 -n 384`, `--no-system`; prompt lookup on as by default; "DSpark" adds
`--draft` with unsloth's Q8_0 draft; the two builds alternated twice under the bench lock, load
2.0-2.5; tok/s of each run):

| Prompt | default (lookup) before | after | DSpark before | after |
|---|---:|---:|---:|---:|
| code (40-token prompt) | 81.3, 80.3 | **121.2, 119.7** | 78.7, 77.9 | 116.0, 92.9 |
| chat (27 tokens) | 81.4, 72.5 | **118.2, 118.9** | 76.9, 71.1 | 113.5, 113.5 |
| a code edit after 10.5k tokens of context | 85.4, 77.1 | **110.3, 90.3** | 71.1, 65.4 | **130.1, 108.1** (2.4-2.5 tokens a forward) |

Greedy decoding is unchanged (the same text on both prompts, before and after). Sampled decoding
now runs at greedy speed: 118-121 tok/s at short contexts against 121.0 for `inkling2_bench -p 0
-n 128 --chain` (llama.cpp de30697, `llama-bench -p 0 -n 128`: 46.4-46.5 tok/s; its
`llama-speculative-simple --spec-type ngram-simple` 41.5 greedy, 43.8 at temperature 1 on the
code prompt; `--spec-type draft-dspark` does not load unsloth's draft beside this file, whose
`markov_w1` has 201024 rows where it expects the file's 200058). Through `oxinfer serve`
(`/v1/chat/completions` with no sampling options, 384 tokens, prompt cached after the first
request): the code prompt 4.78 -> 3.27 s a request, the chat prompt 4.01 -> 2.81 s (80 -> 117
and 115 tok/s, prefill and HTTP included).

**Speculative decoding while sampling** (the same runs, and greedy ones of this build, 512
tokens): prompt lookup stays the default. It accepts 57-95% of its drafts and pays where the
reply copies the context (the code edit: 1.2-2.3 tokens a forward); DSpark accepts 55-88% and gains
most there too (2.4-2.5 tokens a forward: 130 against 110 tok/s, the best run of all), but costs
4-23% on short prompts (its plain rounds capture the draft's features; its prefill is 10-50%
slower) and has to be asked for (`--draft auto`, `draft=auto`; the default since the round
below). A verification pass is cheap
only as far as its tokens share experts: each drafted token reads 8 experts of 128 of its own,
so a round of 7 drafts costs about two plain steps, and drafting pays only where most of a
block is accepted (copied code at long contexts).

#### Inkling-2-Mini: sampling cuts on the device, its drafter by default (November 2026)

**Top-k, top-p, min-p and the repetition penalty chained on the device.** After the round above
only a plain temperature draw chained: a cut (a client's `top_p: 0.95`, llama.cpp-style
`top_k 40`, min-p) or a repetition penalty went back to one-token passes with the logits copied
back, and top-p without top-k sorted the whole vocabulary on the host every token. Now:

- the repetition penalty is applied by `ink_softcap` to the tokens of a bit set kept on the
  device (the sampler's, uploaded when a chain starts; each pass marks the token it chose), so
  the partials it writes are those of the penalized logits (greedy with a penalty chains too);
- `ink_fsamp` (one threadgroup) ranks, cuts and draws as the host does without sorting the
  vocabulary: histograms of the tokens by quarter nats below the largest logit (counts, and
  weights in fixed point, sums that do not depend on the order of the atomics) find the first bin
  by which top-k, top-p and min-p are decided; the tokens up to it (at most 2048) are gathered,
  sorted (bitonic, in threadgroup memory), weighed, cut and drawn from in rank order. More
  candidates than that (top-p alone over a flat distribution) set a flag: the host chooses that
  token from the pass's capped logits with the same uniform, and when it is not the device's guess
  the chain goes on from it (the pass queued after it undone). None of the runs below needed the
  host;
- the host's sampler ranks the same way (`sampler::cut_candidates`: decreasing logit, then
  increasing token id; top-p over the top-k set's weight; min-p against the most likely token;
  without top-k, only the tokens heavy enough to matter sorted), the same distribution.

The same seed gives the same tokens with chaining off (`OXINFER_GPU_CHAIN=0` now still lets the
device choose, one pass at a time; `OXINFER_DEVICE_SAMPLING=0` keeps every draw on the host's
sampler, whose sums round differently, so its text leaves a chain's after a hundred tokens or
so at temperature 1, as plain sampling already did): 200 tokens of the code and chat prompts with
each of the settings below, the same text both ways. min-p is new (`--min-p`, request and model
option `min_p`, C API `min_p`).

CLI, UD-IQ3_XXS, 384 tokens, `--seed 7`, prompt lookup on (the default), tok/s (code / chat;
the two builds alternated under the bench lock):

| sampling | before | after |
|---|---:|---:|
| `--temp 1 --top-p 0.95` | 81.9 / 81.1 | **117.9 / 117.6** |
| `--temp 1 --top-k 40 --top-p 0.95` | 119.9 / 113.5 | 118.3 / 118.3 |
| `--temp 1 --min-p 0.05` | (none) | 119.4 / 117.8 |
| `--top-k 40 --top-p 0.95 --repetition-penalty 1.1` | | 117.4 / 118.4 |
| `--temp 1` (whole vocabulary) | 121.9 / 119.0 | 122.1 / 119.2 |
| greedy | 121.2 / 118.2 | 120.9 / 117.4 |

(top-k 40 was already near: a one-token pass and a partial selection of 40 cost little more than
a chained pass.) Through `oxinfer serve` with `top_p 0.95, top_k 40` in the request the two builds
were level (102-106 tok/s, the machine slower that hour); with `top_p 0.95` alone the host's sort
is gone there too.

**Its drafter by default.** A drafter found beside the checkpoint (unsloth's
`dspark-Inkling-2-Mini-Q8_0.gguf`, the release's `mtp.safetensors`) now drafts unasked where the
passes run on Metal (`KNOWN` default; `--no-draft` / `draft=none` opt out; on the CPU only when
asked for). Its decoder had lost to prompt lookup alone where drafting does not pay; it now
chooses, per round, between a plain step, a prompt-lookup draft and a draft pass:

- prompt lookup's drafts at any match length in rounds without a draft pass (they were taken
  only from 8 matched tokens on, so short prompts lost lookup's gains), a long match in place of a
  draft pass when it promises more;
- probes and the first two draft rounds draft at most 3 tokens (a 7-token block rejected early
  cost about 4 plain steps), probes come at most every 16 plain steps per draft round measured
  (was 4: 14 probes in a 384-token reply), after 4 once prompt lookup sees a long match (the
  reply copying its context, where the drafter's blocks are accepted whole), and draft rounds
  must have been 12% faster a token than plain steps to go on (a round also breaks the chain of
  plain passes, which its own time does not show: 4 requests of the code prompt drafted at 9.5
  ms a token against 9.48 for plain steps);
- the drafter is made on the GPU after the prompt's first chunk (not after the whole prompt), so
  the prompt's context goes in there (the 12 tokens of a chat prompt: 85 ms once, then 1 ms;
  they ran on the CPU).

The chained plain rounds cost what prompt lookup's cost (the same chat prompt back to back: 9.36 /
9.26 ms a step with the draft, 9.58 / 9.26 without). Greedy text is the same with and without
speculation, now also at long contexts (the embedding norm in the device's order on the host,
above: before, the 10.5k-token code edit's greedy reply under prompt lookup left the plain text
after about 150 tokens).

`oxinfer serve`, all three servers resident and each request sent to each in turn (so heat and
other work weigh alike; the machine was slower that hour: plain steps 9.5 ms), 384 tokens, the
mean tok/s of requests 2-4 (prompt cached; seeds 8-10, the same for every server), "g" greedy,
"d" the server's sampling (temperature 1), "p" `top_p 0.95, top_k 40`:

| prompt | | lookup only (`draft=none`) | drafter, before | drafter by default, after |
|---|---|---:|---:|---:|
| code | g | 98.0 | 98.0 | 97.9 |
| | d | 99.1 | 97.1 | 98.0 |
| | p | 96.6 | 93.8 | 96.8 |
| chat | g | 97.9 | 96.1 | 96.3 |
| | d | 97.1 | 94.9 | 95.7 |
| | p | 97.4 | 92.6 | 95.0 |
| code edit after 10.5k tokens | g | 94.0 | 103.7 | 97.6 |
| | d | 95.6 | 104.8 | 101.6 |
| | p | 96.5 | 100.3 | **121.6** |

So the drafter costs 0-2.5% on short prompts where it does not pay (within the requests'
spread: 1-3% on code, more on chat, whose replies differ in length), and gains up to a quarter on
the code edit; the earlier runs of this round (two servers, the machine faster) gave the same
picture: -1 to -3% on code and chat, +1 to +26% on the code edit. The first request of each
server (prompt prefill, the drafter's one-time setup) took the same time with and without it.

The release checkpoint (NVFP4) with its MTP head, now used unasked the same way (CLI, 256 tokens,
temperature 1, two rounds alternated, the machine at load 4): code 84.5 / 82.6 tok/s against
83.9 / 85.6 with `--no-draft` (before: `--mtp` 77.0 / 86.8), chat 82.2 / 79.9 against
74.6 / 79.9 (`--mtp` 78.6 / 78.9): level.

**Not on an M1 to M3 class GPU** (December 2026). On an M3 Ultra a plain step of Inkling-2 Mini
takes 11 ms and a verification pass of 4 tokens 2.8 of them, so the drafter loses whatever the
file: over code, prose and chat prompts (128 tokens, `--temp 0`, CLI) the default rounds decoded
at 82-87 tok/s against 87-89 plain on AD-Q4_K, 80-88 against 90-92 on Q8_0, 88-89 against 96-99
on UD-IQ3_XXS, and at 81-88 beside prompt lookup against 88-93 with prompt lookup alone; 3 fixed
drafts at 49-68. The drafter is therefore a default only on the M4 / M5 class
(`dspark::Decodes::STEPS`, by the GPU's name: neither used nor fetched unasked on the first
generations; `--draft auto` uses it). The same work made Metal's verification passes give
one-token passes' logits on that GPU (the attention's output projection added a row's blocks
with a fused product in the one-token kernel only): greedy replies with the drafter or prompt
lookup had left the plain text in 11 of 18 runs of 426-512 tokens, and do in none now
([Inkling-2](inkling.md#speculative-decoding)).

#### RTX 5080, CUDA (November 2026)

Chat models on a discrete card: an RTX 5080 (16 GB, 84 SMs) in a Threadripper 9970X, the machine
shared with other jobs throughout (load averages 10-50; a lock kept the GPU runs apart, and the
two builds of a row ran in one lock window). "Before" is master `b36e8a1`, "after" this work on
top of it, both `--release`. `examples/parity_bench.rs` as in the matrix (`device=cuda lookup=0
draft=none mtp=0`, a warm-up per size, median of 5; pp64 / pp512 / pp2048 / pp8192, then tg128),
llama.cpp master `2a8bf0f` (2026-11-27) built on the machine with CUDA, `llama-bench -ngl 99 -p
64,512,2048,8192 -n 128 -r 3`. tok/s:

| model | | pp64 | pp512 | pp2048 | pp8192 | tg128 |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.5-0.8B bf16 (safetensors) | before | 801 | 1895 | 1984 | 1705 | 313 |
| | after | 6123 | 22341 | 24657 | 22508 | 312 |
| Llama-3.2-1B Q4_K_M | before | 10751 | 26874 | 27835 | 17562 | 670 |
| | after | 10526 | 27127 | 27664 | 23809 | 660 |
| | llama.cpp | 17135 | 44497 | 45965 | 41121 | 771 |
| Orpheus 3B Q4_K_M (decode over 22 tokens) | before | | 11779 | 11308 | | 310 |
| | after | | 11746 | 11447 | | 311 |
| | llama.cpp | 8422 | 18428 | 17882 | 15120 | 322 |
| Inkling-2-Mini AD-IQ2_M (MoE, its own engine: not touched) | oxinfer | 441 | 1824 | 2137 | | 112.6 |
| | llama.cpp | 1669 | 4233 | 3850 | | 106.8 |
| mlx-community/Qwen3-4B-4bit (affine Q4: op-by-op prompts, not touched) | oxinfer | 443 | 664 | 512 | | 172 |

(The GGUF rows' prompt columns but pp8192 are the same code before and after: they differ by what
two runs of one build differ by. llama.cpp's Inkling-2-Mini prompts are twice what
[inkling.md](inkling.md#threadripper-9970x-and-rtx-5080-16-gb) measured on this card against an
earlier master, 2049 / 1760; oxinfer's are what they were.)

Concurrent requests (`oxinfer serve --parallel 8 --model M,device=cuda,lookup=0,draft=none,mtp=0`,
N streaming chat requests at once, greedy, 256 tokens each, after one warm-up request; aggregate
tok/s = generated tokens / wall time; llama-server `-np 8 -c 32768 -ngl 99 -fa on`):

| model | | N=1 | N=2 | N=4 | N=8 |
|---|---|---:|---:|---:|---:|
| Llama-3.2-1B Q4_K_M | before | 586 | 492 | 505 | 508 |
| | after | 631 | 991 | 1538 | 1834 |
| | llama-server | 668 | 1189 | 1917 | 2951 |
| Qwen3.5-0.8B bf16 | before | 273 | 252 | 251 | 246 |
| | after | 301 | 258 | 315 | 346 |
| mlx-community/Qwen3-4B-4bit | before | 169 | 143 | 140 | 137 |
| | after | 171 | 181 | 254 | 311 |

**What changed** (each with its own before / after in the commit, and the kernels in
[platforms.md](platforms.md#cuda)):

- **Prefill plans for bf16 weights.** A safetensors checkpoint loaded as bf16 kept the op-by-op
  prompt path (a host round trip per group of matmuls, attention and the Gated DeltaNet on the
  CPU): its matrices are the ggml BF16 format's rows, so the plans now read them through that
  format's GEMM, and the prompt's LM head through its matvec (the head of Qwen3.5-0.8B's 248320
  rows took ~9 ms on the CPU, more than a 64-token pass). Qwen3.5-0.8B pp512 1904 -> 9582, then
  12027 with the head.
- **Attention at head dimension 256 on the tensor cores** (`dfattn_256`): the 6 attention layers
  of a 512-token Qwen3.5-0.8B step 4.8 -> 0.5 ms after none and 20.1 -> 1.6 ms after 1536
  cached; pp2048 10556 -> 13314.
- **The Gated DeltaNet rule on a warp per state column** (four launches, the recurrence without
  barriers): the 18 rules of a 512-token step 16.9 -> 5.1 ms; pp512 13339 -> 18797. With the
  one kernel's order of sums on a thread per column (what `gpu_exact=1` takes) 13339 -> 14011.
- **The Gated DeltaNet convolution over every token at once**: 2.35 -> 0.53 ms a step, and the
  recurrent states up for the first chunk only (2.0-3.9 ms a later chunk): pp2048 19838 -> 23006.
- **Room for the whole prompt's keys and values at its first chunk**, host and device: an
  8192-token Llama-3.2-1B prompt spent about 150 of its 490 ms between its steps where the
  caches doubled (52 ms before the chunk at 2048 positions, 96 before the one at 4096);
  pp8192 16710 -> 24198.
- **Batched decode steps** (`step_rows`): N requests no longer share one request's rate. Then
  one launch per op for all rows (Llama-3.2-1B, N=8: 1052 -> 1283) and the int8 GGUF matvecs in
  one sweep of the weights for up to 8 tokens (1335 -> 1807; an 8-row step 2.75 ms of GPU time,
  3.9 ms with the host's part).

Agreement. `pf_check` (512 and 1500 tokens of the corpus, 32 greedy tokens) on Qwen3.5-0.8B bf16
against the CPU's exact prompt: the same 32 tokens, the first step within 0.0088 and 0.0041 in
log-probability over the top 20 (the fast GEMM's f16 operands, as on GGUF files: 0.006-0.02
there), 2.7e-5 with `gpu_exact=1`; the op-by-op path (`OXINFER_PREFILL_GPU=0`) is still the
CPU's bit for bit. Batched rows are their one-token steps bit for bit (`cuda::tests`), and 8
replies of 256 tokens were the same text alone and in a batch of 8 on Llama-3.2-1B Q4_K_M (four
runs) and Qwen3.5-0.8B (one), with `OXINFER_PREFILL_GPU=0`: with the fast prompts a request
that finds its prompt in a session's cache reads the prompt's last token again on the decode
kernels, and its first step then differs from a fresh prompt's by the GEMMs' rounding, whatever
the batching (from 3 to 8 of 8 replies the same over eight such runs). (Since December 17 a
prompt's last token is a one-token step in every session, and such a request gets the fresh
prompt's reply: [what a prompt keeps of its session](#what-a-prompt-keeps-of-its-session-december-17).) Of the bf16 prefill plans only Qwen3.5-0.8B was run: the other families build the
graphs their GGUF files build.

**Measured and not kept.** Steps of 1024 / 2048 tokens for the prefill plans
(`OXINFER_CUDA_PREFILL_TOKENS`; Llama-3.2-1B pp2048 28401 -> 29679 / 30643, pp512 28734 -> 27596 /
28248: within the runs' spread at 512, and the arena grows with the step); 128-row GEMM tiles
instead of 256 (`OXINFER_CUDA_GEMM_256=0`: 28684 / 28239 against 28734 / 28401, no difference on
this card, where the PRO 6000 gained 10% from the larger tile); stream-K off (25345 / 25562:
kept on).

**What is left**, by size:

- **The prefill GEMM against llama.cpp's** (0.61-0.64x on Llama-3.2-1B and Orpheus at 512 and
  2048 tokens): 14.3 of a 512-token Llama-3.2-1B step's 17.8 ms and 38 of Orpheus's 46 are the
  GEMMs (`OXINFER_CUDA_DECODE_TRACE=2`), which unpack the weights to f16 once per 256-row
  tile; llama.cpp's whole pass takes 11.5 and 27.8 ms (512 tokens at its rate). At 64 tokens
  the unpacking is paid for a quarter of a tile's rows (5.3 ms of kernels a pass; llama.cpp's
  pass 3.7). Taken up the day after: the round below.
- **Inkling-2-Mini prompts** (0.43-0.56x; 0.26x at 64 tokens): its own engine, not looked at
  here beyond the measurement.
- **Recurrent states on the device.** A Gated DeltaNet model's states come down to the host
  after every step: 0.59 of a decoded Qwen3.5-0.8B token's 3.2 ms, and 14.6 of an 8-row batched
  step's 21 ms (152 MB), which is why its batched rows gain 1.4x where Llama's gain 3.6x. Keeping
  them on the device until the host reads them needs every reader of a session's states
  (checkpoints, snapshots, rewinds, the CPU path, clones) to fetch them first.
- **Prefill plans for oxinfer's Q8 / Q4 and MLX affine Q4** (Qwen3-4B-4bit: 664 tok/s at 512
  tokens, op by op).
- **Batched rows against llama-server** (0.62x at 8 rows): of an 8-row Llama-3.2-1B step's
  3.9 ms, 2.75 are the kernels and 0.5-0.7 the rows' results coming down (4 MB of logits to
  pageable memory, and the new keys and values).
- **Single-stream decoding of small models** (0.86x on Llama-3.2-1B, 0.97x on Orpheus): of a
  token's 1.46 ms, 1.29 are the step's kernels (one graph launch: 73 matvecs, 33 norms and 16
  layers' attention inputs and attention by the per-op trace), 0.07 the logits' copy and 0.10
  the host between steps; the greedy chain Metal has (the next pass queued before the host
  reads a token) is not on CUDA (since December 21 it is:
  [greedy chains](#rtx-5080-cuda-greedy-chains-december-21)).
- **Long contexts**: attention reads f32 keys and values (8.4 of a 512-token Llama-3.2-1B
  step's 25 ms after 7680 positions; pp8192 is 0.58x llama.cpp's where pp2048 is 0.60x).

**The prompt GEMMs on int8 (November 28).** A round on `f94c13f` moved the prefill plans' GEMMs
over the GGUF block formats from f16 operands to int8 tensor-core products: the step's rows
rounded to int8 per block of 32 (the decode kernels' rounding, the CPU's default prompt GEMM's
and llama.cpp's), the weights as the integers the file stores, stream-K in one launch, and a
gate / up pair with its activation in one launch. An f16 copy of the weights on the device was
measured first and is not faster than Q4_K (227 us against 205 on 8192 x 2048 at 512 rows), so
no memory is traded. The kernels, what was measured on the way, what the rounding moves and the
same on the GB10: [The int8 prefill GEMM](platforms.md#the-int8-prefill-gemm). tok/s as above
(`parity_bench`, medians of 5; ranges over the rounds, at load averages of 40 to 95 and with
another job on the GPU in some rounds; llama.cpp `2a8bf0f`, `-n 0`):

| model | | pp64 | pp512 | pp2048 | pp8192 |
|---|---|---:|---:|---:|---:|
| Llama-3.2-1B Q4_K_M | before | 9895-10433 | 27036-27411 | 27033-28262 | 23422-23632 |
| | after | 12582-13149 | 34267-35349 | 32994-35580 | 29159-29704 |
| | llama.cpp | 16788-16889 | 44524-44749 | 42834-44686 | 40204-40951 |
| Orpheus 3B Q4_K_M | before | 4520-4655 | 11228-11534 | 10933-11278 | 8951-9141 |
| | after | 7435-7614 | 14316-14719 | 14108-14435 | 10942-11191 |
| | llama.cpp (pp512: 18428 in the table above) | 7890-8412 | 13260-15304 | 16742-17830 | 14868-15268 |
| Qwen3.8-27B UD-Q3_K_XL (13.1 GB) | before | 478-501 | 1279-1318 | 1305-1331 | |
| | after | 715-766 | 1725-1776 | 1776-1857 | |
| | llama.cpp (one run) | 697 | 1815 | 2232 | |

Decoding does not take these kernels (Llama-3.2-1B tg128 669-679 before, 672-678 after). The
first step's log-probabilities after a prompt now differ from the CPU's exact prompt by 0.06 to
0.11 over the top 20, where the f16 GEMM's differed by 0.02 to 0.05 (`pf_check`, on the GB10):
`prefill_gemm=exact` or `OXINFER_CUDA_GEMM_I8=0` keeps the f16 GEMM, bit for bit what it was.

**Qwen3.5 decoding and MTP on the card (December 4).** MTP speculative decoding was slower than
plain decoding on this card (Qwen3.5-4B bf16 78.8 -> 73.5 tok/s on code, 70.4 -> 44.9 on prose
in [qwen.md](qwen.md#qwen35-4b-and-qwen35-4b-base)) where it helps on the CPU. The per-step trace
(`OXINFER_CUDA_DECODE_TRACE=1`) of a 200-token code reply in bf16 (58.3 tok/s with `--mtp`, 70.8
plainly) showed why: not the launches (1.5 to 2 ms of a verification's 14 to 16 ms of kernels,
overlapped) but the MTP layer and the recurrent states.

- *The MTP layer ran on the CPU* (its matmuls are one token wide, below the CUDA backend's
  `wants`; only the shared LM head went to the card): 1.12 s of the reply's 3.41 s, 13.8 ms a
  round of about three drafts.
- *Every step brought Qwen3.5-4B's 50 MB of Gated DeltaNet states down* through a staging
  buffer and a CPU copy into the session (2.2 to 2.4 ms a step, plain decoding included: about 16%
  of a 14 ms token).
- *A verification pass copied the states on the host before it* (2.3 ms) for a rewind, and a
  rewind copied them back (2.3 ms), uploaded them (pageable memory: 5 to 7 ms) and replayed the
  kept tokens; the rewind then marked the states as changed on the host, so the next step uploaded
  them again (5 to 7 ms) although the replay had just written the device's states back.

What changed (shared CUDA code marked; every reply below is byte for byte the before build's
plain greedy reply):

- **The MTP layer drafts on the card** (`QwenMtp::gpu_row`, `crate::qwen_mtp`): the layer and the
  shared LM head as a one-token decode plan whose input row is the token's embedding and the
  hidden state, with its own KV cache slot; a step gives the next hidden state and the head's
  logits in one submission (1.7 ms with the bf16 head, 0.34 to 0.45 ms without). A round's
  accepted rows (up to 8) go through it one by one; a prompt's rows keep the host path. Taken
  where `Backend::drafts_mtp_on_device` says so (a discrete CUDA card; not measured on Metal or
  a DGX Spark, where `OXINFER_MTP_GPU=1` turns it on and `0` off).
- **Page-locked recurrent states** (shared: `PageVec::zeroed_pinned`, `cuda::pinned_alloc`, the
  plans' `states_down`): on a discrete card a Qwen session's Gated DeltaNet states are allocated
  page-locked, and the plans' copy engine writes them straight into the session, each layer's
  state queued as soon as its last writer ran (once the plan has run a step on the slot, and not
  on prefill plans, so that a step that fails leaves no half-written state). States up from them
  run at the link's speed too. `OXINFER_CUDA_PINNED_STATES=0` keeps ordinary memory. Not on an
  integrated device.
- **Recurrent states kept on the device for a rewind** (shared: `DecodePlan::snapshots_states`,
  `CudaSlot::snap`): a multi-token CUDA step copies the states device to device before it runs,
  `replay_recurrent` starts from that copy, and the session keeps no host snapshot. On a DGX Spark
  this replaces the 149 MB host copies of Qwen3.8-27B's verifications (12 to 18 ms a rewind in the
  multi-token round above) by device copies; not measured there. `OXINFER_CUDA_STATE_SNAP=0`
  gives the host snapshot back.
- **States kept after a replay** (shared: `QwenSession::rewind`): the replay writes the device's
  states to the host, so the next step does not upload them.
- **MTP by default with CUDA** for Qwen3.5-4B / 9B (`qwen_mtp::by_default`, where drafts run on
  the device), as on the CPU and Metal.

The parts, each toggled alone (`OXINFER_CUDA_DECODE_TRACE=1`, which slows every step; 120 tokens
of the code prompt, bf16): plain decoding 75.0 tok/s with ordinary-memory states, 90.3 page-locked
(states down 2.3 ms -> 0); `--mtp` 73.6 with neither the page-locked states nor the device
snapshot, 93.3 with the snapshot alone, 90.0 with the page-locked states alone, 107.8 with both
(the MTP layer on the card in all four).

Replies of 300 tokens (the code and prose prompts of the DGX Spark round below), greedy, two
or three rounds of before / after alternated (one for 9B, 0.8B and the no-option column), load
average 25 to 100, tok/s:

| model | | plain (`--no-draft --no-lookup`) | `--mtp --no-lookup` | no option |
|---|---|---:|---:|---:|
| Qwen3.5-4B bf16 | before | 74.7-78.0 | 59.4-64.7 | 73.7-75.7 |
| | after | 90.2-90.4 | 116.2-121.5 | 117.2-119.0 |
| Qwen3.5-4B `--quant q8` | before | 103.4-106.7 | 75.4-81.2 | |
| | after | 138.2-139.2 | 158.6-168.2 | |
| Qwen3.5-4B `--quant q4` | before | 131.6-140.4 | 89.7-100.2 | |
| | after | 188.0-189.9 | 173.4-180.7 | |
| Qwen3.5-9B `--quant q8` | before | 68.8-71.2 | 58.4-61.9 | 63.3-69.5 |
| | after | 81.6-81.7 | 108.8-112.2 | 108.2-114.7 |
| Qwen3.5-0.8B bf16 (MTP not its default) | before | 308.5-312.4 | 163.6-163.7 | 279.4-304.9 |
| | after | 380.1-383.1 | 285.4-285.6 | 367.5-373.7 |

(MTP: 2.47 to 2.74 tokens a verification, 69 to 78% of the drafts accepted; "no option" before
is plain decoding with prompt lookup, after it is MTP for the 4B and 9B.) Per round of Qwen3.5-4B
bf16: drafting 13.8 -> 4.8 ms, a verification 22 to 23 -> 16 ms. `parity_bench` of Qwen3.5-4B
bf16 (two rounds alternated, medians): pp64 2294-2318 -> 2449-2485 (the first chunk's states go
up from page-locked memory), pp512 6438-6462 -> 6522-6530, pp2048 6815-6821 -> 6823-6845, tg128
76.9-77.0 -> 90.5-90.6.

`tests/cuda_mtp.rs` runs a tiny Qwen3.5 with MTP on CUDA (drafts of 1 to 4 tokens, rewinds
included): the plain greedy tokens, and the logits after the reply those of plain decoding bit
for bit. It repeats those lengths with fresh sessions to catch stale graph reuse. For a
release check on a Linux NVIDIA host, run the following from the repository root. Setting
`OXINFER_REQUIRE_CUDA=1` makes a missing or failed device fail the test.

```sh
export OXINFER_REQUIRE_CUDA=1
cargo test --locked --profile ci --all-features --test cuda_mtp
OXINFER_CUDA_MT_GRAPH=0 cargo test --locked --profile ci --all-features --test cuda_mtp
OXINFER_CUDA_PINNED_STATES=0 cargo test --locked --profile ci --all-features --test cuda_mtp
OXINFER_CUDA_GRAPH=0 cargo test --locked --profile ci --all-features --test cuda_mtp
```

Concurrent requests (`tools/bench/serve_conc.py`, `oxinfer serve --parallel 8 --model
M,device=cuda,lookup=0,draft=none,mtp=0`, 8 equal short prompts, 256 tokens each, two
repetitions; aggregate tok/s): Qwen3.5-4B bf16 N=1 71.5-75.2 -> 86.0-87.4, N=2 83.8-85.4 ->
106.8-107.1, N=4 109.3-114.0 -> 155.2-159.8, N=8 128.7-131.9 -> 201.5-204.6 (each batched row's
states come down straight into its session too). With the same prompts on both builds the 26
replies of N = 1, 4 and 8 were byte for byte the same. Llama-3.2-1B Q4_K_M, which has no
recurrent states, is what it was (N=8 1881-1887 before, 1826-1836 after; one-second runs).

Against llama.cpp on the same GGUF files (the only build on the machine: `ff6b106`, April 2026,
older than the `2a8bf0f` of the tables above; `llama-bench -ngl 99 -p 64,512,2048 -n 128 -r 3`
against `parity_bench`, two rounds alternated; none of these files changed with this round):

| model | | pp64 | pp512 | pp2048 | tg128 |
|---|---|---:|---:|---:|---:|
| Llama-3.2-1B Q4_K_M | llama.cpp | 14931-15009 | 32660-32982 | 23588-23869 | 677.3-677.4 |
| | oxinfer | 12974-13315 | 35661-35985 | 36309-36509 | 709.0-710.7 |
| Llama-3.2-1B Q8_0 | llama.cpp | 13456-14151 | 34665-35121 | 24516-24580 | 488.5-491.0 |
| | oxinfer | 10832-10906 | 36560-37168 | 36474-37135 | 504.8-506.4 |
| Orpheus 3B Q4_K_M | llama.cpp | 7050-7238 | 15416-15465 | 12621-12625 | 296.7-296.9 |
| | oxinfer | 7438-7763 | 13820-15057 | 14113-14549 | 309.8-310.1 (22 tokens) |

(oxinfer medians; llama.cpp means, its pp64 varying by ±1500 to ±4000 run to run. No Qwen3.5
GGUF is in the cache, so the Qwen rows have no llama.cpp counterpart.)

**Measured and not kept.** Each token's sum of every 32-value block taken once per tile in the
multi-token Q4 matvec (`dmvk_q4`, in shared memory, the one-token kernel's order: the same bits)
instead of once per row and token: a q4 verification 11 to 12 -> 14 ms, MTP 174-178 -> 151-155
tok/s (two rounds alternated), so the kernel stays as it was. `OXINFER_CUDA_MULTI_FAST=1` (the
GEMM plans for multi-token steps, as on a DGX Spark) gave nothing on q4 (176 tok/s with MTP, the
same tokens): these weights keep the exact plans.

**What is left.** *Q4 verification*: with `--quant q4` a verification of about 3.5 tokens takes
11 to 12 ms against 5.3 for a plain step, so MTP (173-181) stays below plain decoding (188-190),
and it is still the default there; the multi-token Q4 matvec (`dmvk_q4`) recomputes each block's
sum of the inputs for every row and token and reads the 32 inputs from shared memory per row
(per-op trace of a 4-token step: the matvecs 12.9 of 15.4 ms); and a plain q4 step reads its
2.37 GB at about 450 GB/s (5.3 ms) where a bf16 step reads its 8.41 GB at about 760 (11.1 ms). *The drafts' LM head*: 1.27 GB of a
bf16 draft step's reads (1.7 of its 2 ms). *Short prompts of the GGUF models* (pp64 0.87x
llama.cpp's on Llama-3.2-1B Q4_K_M, 0.78x on Q8_0).

#### RTX 5080, CUDA: greedy chains (December 21)

The greedy chain Metal has had since November ([greedy decoding chained on the
device](#greedy-decoding-chained-on-the-device-november-2026)) on the CUDA plans
(`CudaPlan::greedy`, `src/cuda_chain.rs`): the next pass is queued before the host reads a
token. Before, each token of a single request was a step: its embedding row and RoPE rows up,
the step's graph, then the host waited for the logits (0.5 MB for Llama's 128k vocabulary, 1 MB
for Qwen3.5's 248k, into pageable memory), took the argmax and looked up the next row, with the
card idle meanwhile. On Llama-3.2-1B Q4_K_M a token was 1.41 ms: 1.27 of kernels, 0.07 to 0.08
of results and 0.05 to 0.06 between steps (`OXINFER_CUDA_DECODE_TRACE=1`); on Qwen3.5-0.8B 2.59
ms: 2.32 of kernels, 0.11 of results, 0.06 between steps.

**What runs now.** Pass k starts with `chain_embed` (the row of the token in slot (k + 1) % 2 of
the arena, dequantized as the host's `Table::row`), runs the step's graph and ends with
`chain_amax_part` / `chain_amax_fin` (the host's `sampler::argmax`: the first index of the
largest value above -inf, NaNs never win) into slot k % 2; its position and RoPE rows go up and
its token and new keys and values come down through page-locked memory on the same stream, an
event after them. The host waits for pass k while pass k + 1 is queued, appends pass k's keys
and values to the host caches and gives its token to the caller. A pass queued past a stop is
undone: its keys and values are never appended. Gated DeltaNet passes read the recurrent states
from one of two device copies and write them to the other (`dgdn_conv` / `dgdn_rule` take a
state in and a state out, the same arithmetic; even passes read the session's buffers, odd ones
a second set the plan keeps, in two graphs), so an undone pass overwrote nothing a kept pass
left; the states come down once, at the chain's end. Mamba-2's kernel updates its state in
place, so its passes copy the states before each pass after the first instead
(`OXINFER_CUDA_CHAIN_SWAP=0` does that for Gated DeltaNet too: 19 MB a pass for Qwen3.5-0.8B,
50 MB for Qwen3.5-4B, which held Qwen3.5-4B bf16 at 92.0 -> 92.4 tok/s and Qwen3.5-0.8B at 391
-> 408).

- The token table is read where the card already holds it: the matrix of a tied head with the
  same bytes (Llama 3.2, Qwen3.5-0.8B / 2B / 4B in bf16), else a copy of its own when it is at
  most 64 MB. A larger untied table (Qwen3.5-9B; Qwen3.5-4B with `--quant q4`, whose head is
  quantized and whose table stays bf16: 1.2 GB) keeps one-token steps unless
  `OXINFER_CUDA_CHAIN_TABLE=1`. Tables: GGUF F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1,
  Q2_K, Q4_K, Q5_K, Q6_K, bf16 and oxinfer's int8 and Q4 (affine offsets included); a
  second input row (Gemma's per-layer embeddings) too.
- Where it runs and its switches are Metal's (plain greedy replies, prompt lookup's plain
  rounds; `gpu_chain=0`, `OXINFER_GPU_CHAIN=0`); not on an integrated device whose plans update
  the host's recurrent states in place (a DGX Spark with Qwen3.5: those keep steps).

**Results** (RTX 5080, Threadripper 9970X at load averages of 7 to 9, `parity_bench MODEL pp=
tg=128 reps=5 chain_ab=1 device=cuda lookup=0 draft=none mtp=0`, the chain off and on
alternated run by run in one process, medians of 5; tok/s):

| model | chain off | chain on | |
|---|---:|---:|---:|
| Llama-3.2-1B Q4_K_M | 707.8 | 766.2 | 1.083 |
| Qwen3.5-0.8B bf16 | 392.4 | 421.3 | 1.074 |
| Qwen3.5-4B bf16 | 91.6 | 93.7 | 1.023 |
| Qwen3.5-4B `quant=q4`, `OXINFER_CUDA_CHAIN_TABLE=1` | 189.2 | 198.6 | 1.050 |

llama.cpp `2a8bf0f` decoded Llama-3.2-1B Q4_K_M at 771 tok/s on this card (the table of the
November round above). At load averages of 50 to 72 the steps lose more than the chain does
(Qwen3.5-0.8B 342.7 off, 416.8 on, seven runs each): the host's wake-up between two steps is
no longer between two passes. `dec_ab MODEL 300 3 off:chain=0 on:chain=1 -- device=cuda` (300
greedy tokens of the corpus' prompt, three rounds alternated, load average 38): Llama-3.2-1B
Q4_K_M 705.0 -> 765.2, Qwen3.5-0.8B 387.2 -> 421.6, the same tokens chained and not (one hash
per configuration).

**Correctness.** Each chained pass runs the step's kernels on the step's inputs: the input rows
are the host's bit for bit (`cuda::decode::chain::tests::chain_embed_and_argmax_match_host`
checks every table kind against `Table::row`, every f16 bit pattern included, and the argmax
against `sampler::argmax` with ties, NaNs, infinities and partial blocks), so the logits are
those of a step. `tests/cuda_chain.rs` runs tiny Llama (bf16, int8 and Q4 tables), Gemma 4
(per-layer embeddings) and Qwen3.5 checkpoints and checks the chain's tokens against host
steps and the next step's logits bit for bit after a whole chain (300 passes, past the device
KV copies' first growth), after stops at the 1st, 7th and 8th token (odd and even kept passes),
`Chain::Last` and limited passes; and Qwen3.5 sessions that go back to prompt checkpoints after
a chain against fresh ones (dense and MoE). With `OXINFER_CUDA_CHAIN_SWAP=0`,
`OXINFER_CUDA_GRAPH=0` and `OXINFER_CUDA_PINNED_STATES=0` too. The batched rows' kernels
(`dgdn_conv_r`, `dgdn_rule_r`) pass the same buffer as state in and out: `cuda::tests`
(56 tests) as before.

**Not done.** Sampled replies (temperature, top-k / top-p) do not chain on CUDA: Metal's
`decode_sampled` has no CUDA counterpart yet. The step's 1.27 ms of kernels on Llama-3.2-1B are
the rest: 33 norms and 16 RoPE launches of 2 to 4 us each, and the 2048-wide matvecs at 370 to
520 GB/s against 750 to 900 for the head and the gate / up pairs (per-op trace,
`OXINFER_CUDA_DECODE_TRACE=3`).

**Logits through page-locked memory** (the same day). A step's logits came down straight into
the caller's buffer, pageable memory the driver copies through buffers of its own: 0.07 to 0.08
ms of a Llama-3.2-1B token (0.5 MB), 0.11 of a Qwen3.5-0.8B one (1 MB). From 256 KB on they now
come down into page-locked memory the plan keeps and from there into the caller's buffer on the
host's threads (`CudaPlan::logits_down`; `OXINFER_CUDA_STAGE=0`: as before; not on an
integrated device). Unchained one-token steps (`OXINFER_GPU_CHAIN=0`, as sampled replies run;
`parity_bench MODEL pp= tg=128 reps=5`, two rounds alternated, load average 35): Llama-3.2-1B
Q4_K_M 712.4 / 713.2 -> 717.6 / 726.0 tok/s, Qwen3.5-0.8B 391.6 / 392.8 -> 397.5 / 400.5.
Batched rows (`rows_bench MODEL.gguf 64 1,2,4,8`, Llama-3.2-1B Q4_K_M, three rounds
alternated, medians): 1 row 719.9 -> 731.2 tok/s, 2 rows 1245.3 -> 1290.1, 4 rows 1935.1 ->
2080.5, 8 rows 2750.2 -> 2743.7. At 8 rows the 4.1 MB took 0.34 to 0.39 ms either way
(`OXINFER_CUDA_DECODE_TRACE=1` now splits the time after a batched step's kernels): what is
left there is the host writing into a buffer `forward_batch` makes fresh each step (its pages
touched the first time), then 0.14 ms appending the rows' keys and values to the host caches;
both are the callers' (`qwen.rs`, `model.rs`), not the plan's. The 300-token replies of
`dec_ab ... steps:chain=0` are the same tokens with `OXINFER_CUDA_STAGE=0` and without (and
the chained replies' tokens), and `ROWS_CHECK=1` gives 2 and 8 rows the logits of one-token
steps bit for bit (0 of 144 tokens differ).

#### RTX 5080, CUDA: sampled chains (December 21)

Sampled replies (a temperature, top-k, top-p, min-p, a repetition penalty: what the server's
requests and the command line's `--temp` mostly are) ran one-token steps: after each step the
host took the logits down and sampled (`Sampler::sample`: the weights of the whole vocabulary,
or the candidates ranked and cut), the card idle meanwhile. They now chain as greedy replies do
(`DecodePlan::sampled`, `CudaPlan::greedy_at` with a `DeviceSampling`; `TextLm::decode_sampled`
for the models on the Qwen and Gemma paths): after a pass's logits, the device chooses the token
as the host's `DeviceSampling::pick` would from the penalized logits and the uniform the host
drew for that pass (`cuda_chain.cu`, `samp_*`), the same operations in the same order, so the
same token bit for bit, and the generator and the repetition penalty's tokens are left as the
host's steps leave them (`generate::chain_sampled`).

- *A draw over the whole vocabulary* (`sample_full`): `samp_w` writes the weights
  `fast_exp((l - max) / T)` (the host's polynomial, operation for operation) and their sums per
  1024 in order; `samp_draw` adds those in double precision and subtracts the weights from
  `u * total` in token order, rounded at each step, until the remainder is at most 0. That
  subtraction is sequential on the host; on the device one block runs it 8,192 weights at a
  time: while the remainder stays in one binade each step is an integer count of its ulp (the
  weight rounded to nearest, a tie to the even result: a two-way function of the parity,
  composed in a block scan), the same rounded values, and the step that leaves the binade or
  reaches 0 is done in double precision as it is.
- *Cut draws* (`cut_candidates`), in five kernels: the count of the tokens taken (all with
  top-k; without, those whose weight reaches the host's threshold) per 16 high bits of their
  rank key, over the whole grid (`samp_hist`); the key at or above which the k first (with
  top-k) or the first 2,048 are (`samp_thr`); those tokens gathered (`samp_compact`); then one
  block ranks them (a bitonic sort, ties by token id), adds their weights in order and makes
  the top-p and min-p cuts and the draw (`samp_cut`). Without top-k, past 2,048 tokens taken
  (top-p over a flat distribution), the first 2,048 by rank serve whenever a cut falls among
  them (the prefix sums up to a cut are those of its first tokens alone), and those above the
  threshold's 16 bits alone when the ties there would not fit. Otherwise the pass sets a flag
  and leaves its penalized logits: the host picks (the same `pick`), and the pass queued after
  it, which ran from no token of the reply's, runs again from the host's token; for the next
  16 passes the chain then keeps one pass in flight instead of two, so that a pass whose host
  chooses costs no pass run for nothing (`OXINFER_CUDA_CHAIN_CANDIDATES=N`: a smaller limit,
  for tests). A top-k above 2,048 keeps one-token steps.
- Greedy with a repetition penalty: the penalty, the argmax, the token marked as seen.

**Results** (RTX 5080, Threadripper 9970X at load averages of 5 to 11, `OXINFER_AB_SAMPLING=T,K,P,7
dec_ab MODEL 300 3 off:chain=0 on:chain=1 -- device=cuda`: 300 tokens of the corpus' prompt,
the sampler reseeded before each run, three rounds alternated, medians; tok/s):

| model | sampling (T, top-k, top-p) | chain off | chain on | |
|---|---|---:|---:|---:|
| Llama-3.2-1B Q4_K_M | greedy (the chain of December 21) | 725.1 | 764.7 | 1.055 |
| | 0.7, 64, 0.95 (the command line's top-k and top-p) | 618.0 | 719.9 | 1.165 |
| | 1.0, -, - (whole vocabulary) | 528.5 | 725.9 | 1.374 |
| | 0.6, -, 0.9 (Llama's `generation_config`) | 515.7 | 716.5 | 1.389 |
| | 1.0, -, 0.95 | 397.2 | 521.8 | 1.314 |
| Qwen3.5-0.8B bf16 | greedy | 401.0 | 421.3 | 1.051 |
| | 0.7, 64, 0.95 | 335.5 | 405.2 | 1.208 |
| | 1.0, -, - | 286.5 | 414.7 | 1.447 |
| | 0.6, -, 0.9 | 277.7 | 406.3 | 1.463 |
| | 1.0, -, 0.95 | 266.0 | 393.1 | 1.478 |

The reply's tokens are the same with the chain on and off (one hash per configuration). Without
a chain, the host's choice was most of the gap between a sampled and a greedy reply: from the
rates above, 0.5 ms a token over Llama's whole vocabulary and 0.56 ms for top-p 0.9 (the
weights, then a sort of the candidates), against 0.07 ms on the device (the whole vocabulary;
top-k 64 and top-p 0.9 about the same, 0.08 to 0.09). Llama at T 1.0, top-p 0.95 is the
slowest: more than 2,048 tokens before the top-p cut at many positions, where the host
chooses (a version that ended the chain there ran it at 484 tok/s here and at 183.5 against
208.1 on a DGX Spark, a pass lost at each). On flat random logits over 128,256 tokens (`OXINFER_SAMP_BENCH=1` of
the kernels' test, the worst case) a pick takes 91 us over the whole vocabulary (86 of them the
draw, a block's sequential walk through the binades of the remainder), 75 us with top-k 64 and
90 us with top-p 0.9; a first version of the cut (one block making four passes of a radix
select over the vocabulary) took 173 and 358.

**DGX Spark** (GB10, the same build, Llama-3.2-1B Q4_K_M, the same `dec_ab` runs, load average
0.1 to 2.7; the machine a member of a live cluster whose server held no model): greedy 263.2
-> 271.0 tok/s, T 0.7 top-k 64 top-p 0.95 244.7 -> 261.9, the whole vocabulary 253.4 ->
265.3 (a reply of 170 tokens), T 0.6 top-p 0.9 250.9 -> 262.3, T 1.0 top-p 0.95 208.7 ->
210.7; the same tokens on and off. A step there is 3.7 ms of kernels, so the host's 0.1 to
0.2 ms between two steps weigh less than on the RTX 5080. `tests/cuda_chain.rs` passes there
for Llama and Gemma 4 (greedy and sampled); its Qwen3.5 checks fail by design (no chains on
an integrated device that updates recurrent states in place: `None`, as documented above).

**Correctness.** `cuda::decode::chain::tests::sampled_picks_match_host`: the device's choice
against `DeviceSampling::pick` over vocabularies of 1,500 to 262,144 (not multiples of 1024),
logits of three spreads, ties, -inf, NaN, -0 and +inf, 13 samplings (whole, top-k 1 to 2000,
top-p 0.5 to 0.999, min-p, mixes, penalties, greedy with a penalty) and uniforms at 0, just
below 1 and between: every token the device chose is the host's; where the flag was set, the
logits left are the penalized ones bit for bit. `tests/cuda_chain.rs` (`check_sampled`): nine
samplings on tiny Llama (bf16, int8, Q4 tables, 300 passes), Gemma 4 and Qwen3.5 checkpoints
through `generate::decode_chain`: the host's tokens from the same seed, the sampler's state and
seen tokens after the chain as after host steps, the next step's logits bit for bit, after
whole chains, stops after the 1st and 6th token, and with at most 16 candidates on the
device (most passes left to the host, the passes after them run again); also with
`OXINFER_CUDA_CHAIN_SWAP=0`, `OXINFER_CUDA_GRAPH=0` and `OXINFER_CUDA_PINNED_STATES=0`.

**Batched rows' host time** (the same day). At 8 rows of Llama-3.2-1B Q4_K_M a step's host time
after its kernels was 0.41 ms (`OXINFER_CUDA_DECODE_TRACE=1`): the logits 0.24 (4.1 MB through
page-locked memory), the rows' new keys and values 0.075 down into a fresh pageable buffer and
0.1 appended to the 128 host caches one after the other; then `forward_batch` copied the
logits into the rows' vectors on one thread, out of a buffer it zeroed anew at each step. Now
the keys and values come down into the plan's page-locked buffer and go from there into every
cache in one parallel region (`LayerCache::push_all`): 0.024 and 0.035 ms; the logits' buffer
is the thread's from step to step and the rows are copied out across the pool (`qwen_batch.rs`).
`rows_bench MODEL 256 2,4,8`, five rounds alternated with the build before, medians (tok/s): 2
rows 1259.0 -> 1302.0, 4 rows 2031.7 -> 2158.3, 8 rows 2641.7 -> 2968.4. `ROWS_CHECK=1` gives 2
and 8 rows the logits of one-token steps bit for bit (0 of 260 tokens differ).

#### RTX 5080, CUDA: launches that wait less, and more candidates on the device (December 22)

After the chains, a Llama-3.2-1B Q4_K_M step was 1.27 ms of kernels in 217 launches (`OXINFER_CUDA_DECODE_TRACE=1`,
one-token steps run as a recorded graph), and the per-op trace (`=3`) gave 33 norms and 16 RoPE launches of 2 to 4
us each and the 2048-wide matvecs at 370 to 520 GB/s. That trace puts an event after every op and runs the step
op by op: each op's time there includes a launch, and a matvec over 16 rows of Qwen3.5-0.8B (32 KB) shows as 4.4 us.
In the graph the cost of a launch is about 1 us: 33 launches fewer saved 33 us of the 1.27 ms (below). What was
changed:

- *A norm and its matvec's int8 rounding in one launch* (`dnorm_q8`). A norm whose row the next matvec takes on
  the int8 kernels (the K-quant and Q8_0 matvecs of the GGUF files) ran as `dnorm`, then `dq8_x` inside the
  matvec's op. `dnorm_q8` has a block as wide as `dnorm`'s (each block sums the squares with the same threads in
  the same order, so its factor has the same bits), then a warp per block of 32 writes the norm's values and
  rounds them as `dq8_x` does; the matvec finds its rows made (`q8_last`). One-token steps, chains and batched
  rows; `OXINFER_CUDA_NORM_Q8=0`: as before.
- *Programmatic dependent launch in the recorded steps.* A kernel of a graph started only once the one before it
  had ended. The decode kernels that wait for the grids before them (`griddepcontrol.wait`, `PDL_WAIT`) before
  they touch memory now follow the node before them by a programmatic edge (`cuGraphAddDependencies_v2`, compute
  capability 9.0 on, CUDA 12.3 drivers on), and each lets the next one launch at its start (`PDL_GO`): its blocks
  are resident when the one before ends. The matvecs ask their warp's weight rows into L2 before they wait
  (weights: nothing before them writes them). Kernels: the norms, RoPE, the attention and its combine, the
  elementwise ops, `dq8_x` and the int8 matvecs (`mvq_K`, `mvqp_K`, `mvq3_K`), and on a discrete card the
  one-token f32 / bf16 / q8 / q4 matvecs and the Gated DeltaNet conv and rule (on a DGX Spark those two slowed
  Qwen3.5-0.8B: 137.7 -> 135.4 tok/s with the edges, 129.7 with the matvecs' prefetch; there they keep plain
  edges and the module has no prefetch). `OXINFER_CUDA_PDL=0`: plain edges (the int8 matvecs still prefetch,
  1.5% of a Llama step then: 787 -> 776 tok/s).
- *8192 candidates of a sampled pass ranked on the device* (`samp_cut`). Past 2048 candidates without a cut among
  the first, a pass left its token to the host and the pass after it ran again, the next 16 with one pass in
  flight: Llama at T 1.0, top-p 0.95 left 52 of 300 tokens to the host (`[cuda chain (sampled, N candidates)
  ...]` now gives the count), 4096 candidates 30, 8192 candidates 6. `samp_cut` now takes 12 bytes a candidate of
  dynamic shared memory (the keys, then the ranked ids and weights over them, and the prefix sums): 8192 where a
  block may have 96 KiB (compute capability 8.6, 8.9, 9.x, 12.x), else 4096 or 2048. The same arithmetic in the
  same order; a top-k above the device's candidates keeps one-token steps as before.

Ops of a step after these (`OXINFER_CUDA_DECODE_TRACE=1`, `OXINFER_GPU_CHAIN=0`): Llama-3.2-1B Q4_K_M 1.27 ->
1.18 ms, Qwen3.5-0.8B 2.32 -> 2.22 ms.

**Results** (RTX 5080, Threadripper 9970X at load averages of 27 to 40; `54b131f4` against this round, both
`--profile ci`, the two binaries alternated three times; `parity_bench MODEL pp= tg=128 reps=5 device=cuda
lookup=0 draft=none mtp=0`, then `[OXINFER_AB_SAMPLING=T,K,P,7] dec_ab MODEL 300 3 steps:chain=0 chain:chain=1
-- device=cuda`; medians of the three, tok/s):

| model | | before | after | |
|---|---|---:|---:|---:|
| Llama-3.2-1B Q4_K_M | `parity_bench` tg128 | 766.8 | 827.4 | 1.079 |
| | greedy, one-token steps | 718.6 | 773.1 | 1.076 |
| | greedy, chained | 764.6 | 824.8 | 1.079 |
| | 0.7, 64, 0.95, chained | 717.9 | 770.5 | 1.073 |
| | 1.0, -, - (whole vocabulary), chained | 725.4 | 778.9 | 1.074 |
| | 0.6, -, 0.9, chained | 719.5 | 772.6 | 1.074 |
| | 1.0, -, 0.95, chained | 510.4 | 661.7 | 1.296 |
| Qwen3.5-0.8B bf16 | `parity_bench` tg128 | 420.5 | 436.9 | 1.039 |
| | greedy, one-token steps | 397.9 | 408.5 | 1.027 |
| | greedy, chained | 421.3 | 428.2 | 1.016 |
| | 0.7, 64, 0.95, chained | 404.5 | 411.4 | 1.017 |
| | 1.0, -, -, chained | 414.5 | 421.6 | 1.017 |
| | 0.6, -, 0.9, chained | 406.0 | 413.0 | 1.017 |
| | 1.0, -, 0.95, chained | 392.8 | 406.2 | 1.034 |

The sampled one-token steps (the host samples) moved between runs by up to 15% at this load either way and are
not in the table. Each change alone (two rounds alternated, `parity_bench` tg128): the norm and its rounding
765.1 / 766.5 -> 786.5 / 787.0 (Llama); the programmatic edges 775.6 / 775.6 -> 826.9 / 827.0 (Llama), 414.9 /
415.2 -> 436.5 / 436.4 (Qwen3.5-0.8B); the candidates (`dec_ab`, T 1.0 top-p 0.95, three processes alternated)
547.0 / 547.9 / 550.3 -> 673.6 / 673.6 / 674.8 (Llama), 400.7 -> 406.8 (Qwen3.5-0.8B).

**DGX Spark** (GB10, the same commits built there, `nice 10` with the machine's live server idle, load average
0.2 to 0.8; `dec_ab` as above, medians, tok/s): Llama-3.2-1B Q4_K_M with `OXINFER_CUDA_PDL=0` / `1` 265.9 /
265.7 -> 276.8 / 276.3 in one-token steps, 269.3 / 268.9 -> 281.6 / 279.8 chained; Qwen3.5-0.8B (no chains
there) 138.1 -> 138.9; Llama at T 1.0, top-p 0.95 with 2048 / 8192 candidates 215.0 / 215.7 -> 222.1 / 221.8 (the
host still chose 73 of 300 there).

**Correctness.** None of this changes a value: `cuda::tests::norm_q8_matches_norm_then_rounding` checks
`dnorm_q8`'s rows against `dnorm`'s and its bytes and scales against `quantize_act` (which `dq8_x` matches) bit
for bit, over 64 to 4096 values a row, with and without weights, rows apart, of very different magnitudes, of
zeros and of a single value. With the edges and without, with 2048 candidates and 8192, and against `54b131f4`:
the same 300 tokens (one hash per configuration, greedy and four samplings, chained and in steps, both models);
`ROWS_CHECK=1 rows_bench MODEL 64 2,8`: 0 of 132 and 0 of 528 tokens differ, logits bit for bit (both models;
on the DGX Spark with 32 tokens, 0 of 68 and 0 of 272). `cuda::` (61 tests), `cuda::decode::chain` and `tests/cuda_chain.rs`,
`cuda_rows_split`, `cuda_plain_turn`, `cuda_mtp`, `cuda_qwen4`, `cuda_states_kept`, `cuda_streamed_check` and
`cuda_kv_room` pass on both machines. `tests/cuda_chain.rs` now checks, where the plans update recurrent states
in place (a DGX Spark), that Qwen3.5's greedy and sampled chains are declined and leave the session and the
sampler as they were (`oxinfer::cuda::chains_recurrent`), instead of failing there.

**Tried, not kept.** Fewer rows per warp for the bf16 matvecs over few rows (`dmv`'s 4 rows a warp against 2 and
1: each row's sum is the same): Qwen3.5-0.8B's 1024-row matrices, 64 blocks of 16 rows on 84 SMs, were as fast
with 256 blocks (the per-op trace within 5% either way). The int8 matvecs' threads per block and the staged
rows (`OXINFER_CUDA_MV_THREADS=64` / `256`, `OXINFER_CUDA_MV_STAGE=1`): 788.4 / 784.0 / 777.3 against 787.9 tok/s.
A 2048 x 2048 Q4_K matrix is 2.4 MB, 2.6 us at 900 GB/s: a launch and a wave's tail are of its size, which is
what the edges took. The chain's own kernels (`chain_embed`, the argmax, `samp_*`) with programmatic edges:
821.7 / 821.3 against 822.3 / 822.6.

**Not done.** RoPE in the q / k / v matvecs' epilogue: the GGUF q / k / v launch (`mvq3_K`) has a warp per row
and a head's rows in several blocks; the 16 RoPE launches of a Llama step now have programmatic edges, about 1 us
of the step's 1.18 ms each before. The `dq8_x` of the attention's output and of the gate / up pair's (32
launches a Llama step, with edges now) could go into the attention's and the pair's epilogues the same way as the
norm's. Qwen3.5-0.8B's norms ahead of the bf16 matvecs (49 a step) could go into the matvec's prologue with the
norm's sum of squares redone per block.

#### RTX 5080, CUDA: rounding in the epilogues, cut draws past 8192 candidates, logits in pieces (December 22)

What the section above left open, then the batched rows and the prompts measured for what is left:

- *The int8 rounding of the attention's output and of the gate / up pair's in their own launches.* The o and down
  matvecs of a GGUF step took their input to int8 with a `dq8_x` launch each, 32 a Llama-3.2-1B step. The attention's
  combine (`dattn_combine_q8`, `dattn_combine_tq8` over batched rows; it also rounds where the attention kernel wrote
  the output itself, unsplit) and the int8 pair (`mvqpq_K`: 32 rows a block of 256 threads, 4 a warp, so that a block
  holds a block of 32 of its output; its rounded rows into a second buffer, `q8y`, while it reads `q8x`) now round as
  `dq8_x` does, the same operations (`q8_round32` / `dq8_round32`). A step: 185 -> 153 launches. The pair with 2 rows a
  warp (512 threads) ran Llama at 807.8 tok/s against 825.8 without the rounding, with 8 (128 threads) 783.7, with 1
  (1024 threads) 818.7; 4 rows a warp, 835.6. On a DGX Spark the pairs read their rows staged through shared memory
  (`MV_STAGE`), which 4 rows a warp do not: there the combine rounds and the pairs keep `dq8_x` (Llama chained 280.5
  tok/s without either, 274.7 with both, 282.3 with the combine alone). `OXINFER_CUDA_EPI_Q8=0`: as before; `=attn` /
  `=pair`: the combine alone / the pairs too.
- *A cut draw past `samp_cut`'s 8192 candidates goes on on the device* (`samp_more`). Without top-k, when no top-p cut
  fell among the first 8192 by rank, the pass left its token to the host and the pass after it ran again: 73 of 300
  Llama tokens at T 1.0, top-p 0.95 on a DGX Spark, 6 on the RTX 5080 (the replies differ: the Spark's prefill GEMMs
  are its own, so are the logits). It was not the Spark's shared memory: both take 8192 candidates a block.
  `samp_cut` now leaves the first 8192's ids and prefix sums in global memory, and one block of `samp_more` goes on
  round after round: the next 8192 by rank among those after the last taken (a radix select over the logits' order:
  four passes of 8 bits over the vocabulary, a histogram in shared memory; then those at or above it gathered and
  ranked), their prefix sums on from the last, one sequential sum in rank order as the host's, until a cut; the draw
  bisects the sums of every round (they do not decrease: the host's first index at or above `u` times the last). At
  most 16 rounds (`OXINFER_CUDA_CHAIN_ROUNDS`; 0: as before), then the host's choice as before; also when the ties at
  a round's threshold would not fit and none is above it.
- *Every cut draw cheaper, the same results.* `samp_thr` read its 64 bins a thread one by one (52 us): 16 vectors
  (11 us). The bitonic sort of up to 8192 keys exchanges within a warp's 32 R keys through registers and shuffles
  (the same compare-exchanges in the same order), only the longer strides through shared memory. The sequential
  prefix sums make eight, store them, then check the eight for a cut, and stop at the first cut where the cuts are
  not relative to the top-k set's sum. `OXINFER_SAMP_BENCH=1` (flat logits over 128,256 tokens, the worst case): top-k
  64 78 -> 36 us a pick, top-p 0.9 275 -> 168 us, T 3 with top-p 0.95 (98,288 candidates before the cut, 12 rounds of
  `samp_more`) 1176 us; `samp_more` was 450 us a round with a load a thread at a time, 85 with four in flight.
- *Batched rows' logits in pieces.* At 8 rows a step's logits are 4.1 MB (Llama) to 7.9 MB (Qwen3.5-0.8B): down into
  page-locked memory, then copied into the rows' buffer on the pool's threads, 0.7 to 0.9 ms of a Qwen3.5-0.8B step of
  5.5 to 6 (`OXINFER_CUDA_DECODE_TRACE=1`). From 3 MB they now come down in 8 pieces, asynchronous copies with an
  event after each, each piece copied on while the next come down: 0.37 to 0.69 ms (`OXINFER_CUDA_STAGE_PIPE=0`: as
  before).

**Results** (RTX 5080, Threadripper 9970X at load averages of 8 to 12; `91c468cf` against this round, both
`--profile ci`, the two binaries alternated three times; `parity_bench MODEL pp=512 tg=128 reps=3 device=cuda lookup=0
draft=none mtp=0`, `[OXINFER_AB_SAMPLING=T,K,P,7] dec_ab MODEL 300 1 steps:chain=0 chain:chain=1 -- device=cuda`,
`rows_bench MODEL 256 2,4,8`; medians of the three, tok/s):

| model | | before | after | |
|---|---|---:|---:|---:|
| Llama-3.2-1B Q4_K_M | `parity_bench` tg128 | 827.9 | 840.8 | 1.016 |
| | greedy, one-token steps | 778.6 | 788.1 | 1.012 |
| | greedy, chained | 825.4 | 836.0 | 1.013 |
| | 0.7, 64, 0.95, chained | 771.2 | 808.6 | 1.048 |
| | 1.0, -, - (whole vocabulary), chained | 779.6 | 789.7 | 1.013 |
| | 0.6, -, 0.9, chained | 773.2 | 811.1 | 1.049 |
| | 1.0, -, 0.95, chained | 676.8 | 774.9 | 1.145 |
| | 2 / 4 / 8 rows | 1315.5 / 2182.7 / 3019.1 | 1326.9 / 2171.2 / 3120.3 | 1.009 / 0.995 / 1.034 |
| | `parity_bench` pp512 | 35729 | 35609 | 0.997 |
| Qwen3.5-0.8B bf16 | `parity_bench` tg128 | 436.9 | 437.1 | 1.000 |
| | greedy, one-token steps / chained | 409.4 / 428.9 | 409.6 / 428.7 | 1.000 |
| | 0.7, 64, 0.95, chained | 412.3 | 419.0 | 1.016 |
| | 1.0, -, -, chained | 422.3 | 421.9 | 0.999 |
| | 0.6, -, 0.9, chained | 413.5 | 420.3 | 1.016 |
| | 1.0, -, 0.95, chained | 406.8 | 417.0 | 1.025 |
| | 2 / 4 / 8 rows | 643.8 / 955.7 / 1317.1 | 645.1 / 1044.3 / 1359.3 | 1.002 / 1.093 / 1.032 |
| | `parity_bench` pp512 | 23652 | 23680 | 1.001 |

The rows at this load move by several percent from run to run (Llama 8 rows 2922.7 to 3105.9 before, 2979.8 to 3240.7
after); with the logits in pieces alone, alternated in one build: Llama 8 rows 3018.4 / 2973.4 / 3008.2 -> 3178.0 /
3249.0 / 3182.3, Qwen3.5-0.8B 4 rows 951.5 / 967.1 -> 1021.1 / 1047.9 (`OXINFER_CUDA_STAGE_PIPE=0` / `1`). The
epilogues alone, alternated in one process (`dec_ab ... off:OXINFER_CUDA_EPI_Q8=0 on:OXINFER_CUDA_EPI_Q8=1`, five
rounds): Llama chained 824.0 -> 832.0 and 826.0 -> 835.6, one-token steps 755.9 -> 767.3. Qwen3.5-0.8B's matvecs are
bf16 (no int8 rounding): its sampled gains are the cut draws'.

**DGX Spark** (GB10, the same commits built there, `nice 10` with the machine's live server idle, load average 0.3 to
0.6; `dec_ab` as above, alternated three times, medians, tok/s, Llama-3.2-1B Q4_K_M): greedy one-token steps 273.4 ->
273.6, chained 282.5 -> 282.0; chained, T 0.7 top-k 64 top-p 0.95 269.5 -> 273.7, the whole vocabulary (a reply of 170
tokens) 275.3 -> 273.8, T 0.6 top-p 0.9 270.7 -> 274.7, T 1.0 top-p 0.95 222.4 -> 258.9 (the host chose 73 of 300
tokens before, none after). The same tokens before and after.

**Correctness.** None of this changes a value. `cuda::tests::attn_combine_q8_matches_combine_then_rounding`:
`dattn_combine_q8` / `dattn_combine_tq8` against `dattn_combine` / `dattn_combine_t` then `quantize_act` (which
`dq8_x` matches), outputs, bytes and scales bit for bit, split and not, with and without a gate, splits that saw no
key, head dimensions 64 to 256, rows of very different magnitudes; `ggml_matvec_and_gemm_match_definition` checks
`mvqpq_K`'s outputs against `mvqp_K`'s and its rounding against `quantize_act` for every int8 format, SiLU and GELU.
`cuda::decode::chain::tests::sampled_picks_match_host` now runs each case with the kernels' 8192 candidates and with
64 a round (most cut draws through `samp_more`'s rounds): every token the device chose is `DeviceSampling::pick`'s
(2503 picks; 425 left to the host, the logits left bit for bit), on both machines. The same 300 tokens before and
after (one hash per configuration, every row of the tables); `ROWS_CHECK=1 rows_bench MODEL 64 2,4,8`: 0 of 132, 264
and 528 tokens differ, logits bit for bit (both models). `cuda::` (59 tests, 5 ignored), `cuda::decode::chain` and
`tests/cuda_chain.rs`, `cuda_rows_split`, `cuda_plain_turn`, `cuda_mtp`, `cuda_qwen4`, `cuda_states_kept`,
`cuda_streamed_check` and `cuda_kv_room` pass on both machines.

**Tried, not kept.** Qwen3.5-0.8B's 49 norms in the prologue of the bf16 matvec after each (`dmv_*n`: every block
summing the squares as `dnorm`'s block of 1024 does, the same threads' partial sums in the same order, so the norm's
bits, checked against `dnorm` then `dmv_bf` bit for bit): 428.4 -> 407.8 tok/s chained with 4 warps a block (each of a
matvec's 64 to 384 blocks reading the whole row and waiting for its sum before its first weight), 429.1 with 8, 425.3
with 16; a norm's launch with programmatic edges costs about what its prologue does.

**What is left.** Prompts: Llama-3.2-1B's pp512 (per-op trace, `OXINFER_CUDA_DECODE_TRACE=3`) is the GEMMs: the down
matrices (2048 x 8192, Q6_K in half the layers of Q4_K_M) 3.4 ms of 13.3, at about 60% of the gate / up pair's rate
per product; Qwen3.5-0.8B's is the Gated DeltaNet recurrence (`dgdn_seq*`, 5.4 ms of 21, a block or a warp per value
head's columns through the 512 tokens in order). Batched rows: the kernels (8 rows of Llama: the gate / up pairs 0.62
ms, the down matrices 0.46, the head 0.27, the attention 0.26 of 1.97).

#### RTX 5080, CUDA: prompts in chunks of the delta rule, the down GEMMs' input (December 22)

The prompt hot spots the section above left: Qwen3.5's Gated DeltaNet recurrence, a token after
the other through a pass, and Llama-3.2-1B's down matrices at about 60% of the gate / up pairs'
rate per product.

**What the prompt passes promise.** A fast prefill plan (the default) is not a one-token step's
bits: its GEMMs round to f16 or int8 rows by tiles the pass's rows choose, its attention is the
tensor cores', and the delta rule's recurrence already summed in another order than the decode
kernel (`dgdn_seqw_HDK`, 4e-7 of the largest value; platforms.md). What is kept is that the
passes over a prompt follow from the prompt alone ([what a prompt keeps of its
session](#what-a-prompt-keeps-of-its-session-december-17)), which any kernel whose results depend
only on the pass keeps; and `gpu_exact=1` plans keep the decode kernel's order (`dgdn_seq_HDK`,
`dgdn_rule_split_matches` bit for bit). So a chunked form of the rule, which changes the
rounding, can be the fast plans' default, and the exact plans keep theirs.

- *The delta rule in chunks of 32 tokens* (flash-linear-attention's WY form). Over a chunk with
  S the state before it, the token-by-token update unrolls into D = U - W S, the outputs g Q S +
  P D and the next state g_last S + K~^T D, where W, U (T = (I + A)^-1 diag(beta) by forward
  substitution) and P depend on the chunk's keys, values and decays only. `dgdn_ca_HDK` builds W,
  U and P for every chunk and head at once (U where the outputs go after); `dgdn_cb_HDK_JW` walks
  the chunks in order, a block per JW columns of a head's state held in shared memory, the next
  chunk's rows coming into registers while a chunk's products run. Every exponent is of a
  difference G_t - G_i with i <= t (at most 1). Fast plans on a discrete card; a unified-memory
  device keeps the warps (not measured there: `OXINFER_CUDA_GDN_SPLIT=chunk` takes it),
  `OXINFER_CUDA_GDN_SPLIT=warp` the warps, `OXINFER_CUDA_GDN_JW=16 / 32 / 64` a width (by default
  the blocks about as many as the SMs: 32 columns for Qwen3.5-0.8B's 16 value heads, 64 for the
  4B's 32). The rule of a 512-token step by kernel (`dgdn_bench`, us a layer): Qwen3.5-0.8B's
  shapes 278 -> 134 (the recurrence 260 -> 38 + 78), the 4B's 472 -> 207 (449 -> 63 + 121).
- *A gate / up pair rounds its output for the down GEMM.* A prompt's int8 pair (`gemmqp_K`)
  wrote its f32 output, then the down GEMM's `dq8_t` read it again and rounded it (512 x 8192
  floats a Llama layer). Where the op after the pair is the int8 GEMM over its output, the pair's
  epilogue rounds it too (a warp holds a row's 32 outputs, a lane 8 of them: `dq8_t`'s
  operations, its bits and its flag) into a second set of rows (`q8y`, as the one-token steps'
  `mvqpq_K` does), and the down GEMM takes them: 16 launches fewer a Llama step. Tiles a step at
  a time only (the 64-row tile over groups has 16 outputs a warp); `OXINFER_CUDA_EPI_Q8=0`: as
  before.
- *The single int8 GEMMs' activation rows a sector at a time.* A row's 32 bytes of a step were
  two 16-byte copies by one thread (a warp's copy half of 32 sectors); two neighbouring threads
  now copy a row. `ggml_bench` at 512 rows, us: Q4_K 2048 x 8192 136 -> 132, Q6_K 2048 x 8192 187
  -> 176, Q6_K 4096 x 12288 509 -> 475. The pairs ran slower so (Q4_K 4096 x 12288 709 -> 781)
  and keep the old copies.
- *Matrices of at most 128 outputs on the 64-row tile.* Qwen3.5's beta and decay projections (Q8_0,
  32 outputs by 2560 on the 4B) took the 128- or 256-row tiles, two to eight tiles each split over
  many blocks: Q8_0 32 x 2560 over 512 rows 26 -> 14 us, over 2048 25 -> 20 (and shares of the
  groups split past a margin of 4 groups there, 8 elsewhere).

**Results** (RTX 5080, Threadripper 9970X at load averages of 7 to 10; `99f28a4f` against this
round, both `--profile ci`, the two binaries alternated three times; `parity_bench MODEL
pp=512,2048 tg=0 reps=5 device=cuda lookup=0 draft=none mtp=0`, medians of the three runs'
medians, tok/s; the step's device time from `OXINFER_CUDA_DECODE_TRACE=1`, two runs of five
steps alternated, ms):

| model | pp512 before | after | | ops of a 512-token step | launches |
|---|---:|---:|---:|---|---|
| Llama-3.2-1B Q4_K_M | 36026 | 36721 | 1.019 | 12.1 / 12.5 -> 12.0 / 12.2 | 225 -> 209 |
| Qwen3.5-0.8B bf16 | 23874 | 26693 | 1.118 | 18.5 / 18.5 -> 15.9 / 15.6 | 553 -> 571 |
| Qwen3.5-4B Q4_K_M | 8702 | 10019 | 1.151 | 50.5 / 51.1 -> 42.9 / 42.7 | 569 -> 561 |
| Qwen3-8B Q4_K_M | 7101 | 7260 | 1.022 | 67.1 / 67.8 -> 66.9 / 66.2 | 505 -> 469 |

At 2048 tokens a pass is four steps of 512 whose new keys and values go to the session's caches
in host memory between them (`[cuda decode: 33.6 MB of new keys and values staged: 7 to 9 ms
waiting for them to land, 3 to 5 ms copying them ...]` on Llama), and that part moved with the
machine's other jobs: Llama pp2048 ran at 37.5k tok/s at the start of the day and at 9.2k to
12.4k during these runs, with either binary. pp2048 medians all the same: Llama 12267 -> 10401,
Qwen3.5-0.8B 15332 -> 15136, Qwen3.5-4B 9036 -> 10474, Qwen3-8B 2718 -> 2930 (runs of a
binary 0.65 to 1.4 times apart).

**Correctness.** `cuda::tests::dgdn_chunks_match_rule`: the chunked rule against `dgdn_rule_t`
(outputs after the norm and gate, and states) within 1.6e-6 of the largest value, over passes of
1, 31, 32, 33, 65 to 300 tokens, head dimensions 32 to 128 by 64 to 256, grouped and tiled heads,
decays near 1 and near 0, at every width of columns. On the models (`pf_check`, 64 greedy
tokens, first-step KL over the 20 largest log-probabilities): Qwen3.5-0.8B at 512 and 2000
tokens, the same 64 tokens as the warp kernel, KL 7e-6 / 2e-6 (the warp kernel against the exact
order: 5e-6 / 2e-6); Qwen3.5-4B Q4_K_M against the CPU, at 300 / 700 / 1500 / 2000 tokens:
chunks 7.8e-4 / 7.8e-6 / 6.0e-5 / 7.1e-4, warps 1.1e-4 / 2.6e-6 / 1.7e-4 / 6.3e-4, the exact
order 9.9e-4 / 3.4e-6 / 3.2e-4 / 6.0e-4 (the fast GEMMs' spread; greedy prefixes 11, 32, 32 and
32 of 32 with chunks). The pair's rounding changes no bit: Llama's logits the same with and
without it (`pf_check --require-same`, 512 and 1500 tokens), and
`ggml_int8_gemm_matches_exact_over_rounded_rows` checks the pairs' bytes and scales against
`dq8_t` of their outputs bit for bit (every int8 format, SiLU and GELU). `cuda::` (59 pass;
`prefill_flash_attention_matches_definition` fails as on master, its fix is elsewhere),
`cuda_chain`, `cuda_rows_split`, `cuda_plain_turn`, `cuda_qwen4`, `cuda_mtp` and
`cuda_states_kept` pass.

**Tried, not kept** (the int8 GEMM, `ggml_bench` at 512 rows, Q4_K / Q6_K 2048 x 8192: 136 /
187 us). The down shapes have 32 tiles of 256 steps over 84 SMs, so stream-K splits most of them;
other tiles and shares (`OXINFER_CUDA_GEMMQ_TILE`, `_STEPS` 4 to 32) were slower or the same:
128 x 128 148 / 211, 64 x 128 over groups 158 / 241. Without the scaling of the sums (a wrong
result, for the bound) 110 / 164, without the MMAs at all 108 / 127, without the activations'
loads 115 / 157, without the weights' 127 / 153: the time is spread, no one part. An int8 MMA sum to float by an integer add
and a subtraction (the same bits as I2F) 142 / 196; three stages of activations, the weights
two steps ahead 141 / 195; 128 x 128 tiles two blocks an SM 170 / 286; the scratch of stream-K
in the threads' order (coalesced) 140 / 181 (the Q4_K pairs 489 -> 541); Q6_K's two halves
summed by their int8 scales in integers before one conversion 191. The delta rule's
substitution in four partial sums gained nothing alone; at two blocks an SM (`__launch_bounds__
(256, 2)`) `dgdn_ca_128` 50 -> 38 us.

**What is left.** Prompts of Qwen3.5 GGUF models: the recurrent states go up before a pass and
come down after it (`states up 2135 us ... states down 1721 us` of a 4B pass of 44 ms; 0.9 and
0.6 ms of Qwen3.5-0.8B's 16 ms). The chunked recurrence's second kernel is half of the rule
(121 of 207 us on the 4B); computing the chunks' states first and the outputs after over every
chunk at once (FLA's two kernels) would take the output products out of the sequential part.
Qwen3.5-0.8B (bf16): its gate and up matrices are two f16 GEMMs and a pass (3.4 ms of 16.4; the
int8 formats have one launch for both), the 16-output beta and decay products 0.66 ms in 36
launches. Llama's and Qwen3-8B's steps are their GEMMs (Qwen3-8B: gate / up 27.9 ms, down 16.3,
of 68), the int8 GEMM at about 45% of what its MMAs with their scaling give (277 TFLOP/s, see
[The int8 prefill GEMM](platforms.md#the-int8-prefill-gemm)).

#### RTX 5080 and DGX Spark, CUDA: prompts' recurrent states, the chunked rule on the GB10 (December 22, second round)

The hot spots the section above left, in its order: the recurrent states of Qwen3.5 GGUF prompt
passes going up and down around every pass, the chunked rule's sequential kernel, Qwen3.5-0.8B's
gate / up pair and few-output products, the chunked rule on a unified-memory device, and the
keys and values of a 2048-token prompt reaching the session's host caches.

- *The states up under the first kernels, down straight into the host's.* A prompt step on
  page-locked states (`PageVec`s on a discrete card) sends each state up on the copy stream, the
  op that first reads it waiting for its copy (`ms.pend`, as a rewind's copies down are waited
  for): the later layers' states arrive under the first layers' kernels. They come down straight
  into the host's states as their last writer finishes; before, a prefill plan copied them into
  its pinned buffer and then the 50 MB of the 4B into the host's states on the CPU, after the
  step's check, because a step the check declines must leave the host's states as they were. A
  snapshot of the states on the device (the slot's `snap` buffers, 52.7 MB for the 4B, taken
  behind the copies up) now gives them back when a step is declined. And Qwen3.5 marks the
  states of a prompt that ran wholly on the device as kept (`qwen.rs`, one line), so the first
  step after it does not send them up again. Qwen3.5-4B Q4_K_M, a 512-token step
  (`OXINFER_CUDA_DECODE_TRACE=1`): `states up 2140 us` -> `146 us`, `states down 1800 us` ->
  `3 us`. `OXINFER_CUDA_STATES_UP_ASYNC=0` and `OXINFER_CUDA_PF_STATES_DIRECT=0`: as before. (A
  unified-memory device's steps run on the host's states in place: no copies to save there.)
- *The chunked rule on a unified-memory device.* `OXINFER_CUDA_GDN_SPLIT=chunk` against the
  defaults on a DGX Spark (`parity_bench MODEL pp=512 tg=0 reps=5 device=cuda lookup=0
  draft=none mtp=0`, this round's build there, alternated three times, medians of five, tok/s;
  the machine's live server idle):

  | model (value heads) | default before | chunks |
  |---|---|---|
  | Qwen3.5-0.8B bf16 (16) | warps: 11233 / 11215 / 11137 | 12328 / 12337 / 12081 |
  | Qwen3.5-4B Q4_K_M (32) | block per head: 4431 / 4415 / 4400 | 4347 / 4373 / 4323 |
  | Qwen3.5-9B Q4_K_M (32) | block per head: 2844 / 2826 / 2862 | 2825 / 2821 / 2814 |

  So the chunks replace the warps there too, and heads of 32 and more keep the block per head.
  The default width (64 columns, 32 blocks for the 0.8B's 16 heads on the GB10's 48 SMs) beat
  `OXINFER_CUDA_GDN_JW=32` (12442 / 12250 against 12479 / 12474) and `=16` (11978 against
  12295).

**Results** (RTX 5080, Threadripper 9970X shared with other jobs, the card too at times: the
runs' slowest repetitions fell to a fraction; `b2b0b3fb` against this round, both `--profile
ci`, alternated three times; `parity_bench MODEL pp=512 tg=0 reps=5 device=cuda lookup=0
draft=none mtp=0`, the three runs' medians, tok/s):

| model | pp512 before | after |
|---|---|---|
| Qwen3.5-4B Q4_K_M | 9766 / 9893 / 9324, later 9814 / 9806 / 9815 | 10573 / 10526 / 10532, later 9909 / 10268 / 10116 |
| Qwen3.5-0.8B bf16 | 25997 / 26102 / 26117 | 27022 / 26895 / 27447 |
| Llama-3.2-1B Q4_K_M (no recurrent states) | 37595 / 36349 / 35799 | 37654 / 37178 / 36906 |

**Correctness.** Nothing here changes a value. `cuda::tests::ggml_plans_match_single_token_steps`
now also runs the fast prefill plan on page-locked states, against ordinary memory's hidden
states, keys, values and states bit for bit, and declines steps (a non-finite input) after a
step that kept its states on the device and after one that sent them up again: the host's states
and caches are as before each (without the snapshot put back the check fails). `pf_check`
Qwen3.5-4B Q4_K_M at 512 and 1500 tokens: the same 64 tokens and first-step log-probabilities as
before (`--require-same`). On the GB10, `dgdn_chunks_match_rule` and `dgdn_rule_split_matches`
pass, and `pf_check` Qwen3.5-0.8B at 512 / 2000 tokens gives the warps' 64 tokens with the
chunks, first-step KL 5.6e-6 / 1.4e-6 (the exact order against the warps: 4.2e-6 / 1.9e-6).
`cuda::` (60 pass), `cuda_chain`, `cuda_rows_split`, `cuda_qwen4`, `cuda_states_kept`, `cuda_mtp`
and `cuda_plain_turn` pass.

**Tried, not kept.**
- *The chunked rule in FLA's two kernels* (`dgdn_bench`, us a layer, Qwen3.5-4B's shapes / the
  0.8B's at 512 tokens): the chunks' states first (D = U - W S and the update only, each chunk's
  state from before it written out), then the outputs of every chunk, head and column at once,
  the same sums in the same order (bit for bit against `dgdn_cb`). The first kernel took 95 / 53
  for the one kernel's 121 / 78, but the second 99 / 53 with a block per 32 columns and 45 / 28
  with a thread per column reading its column of the states once: the states written and read
  again (32 MB a layer of the 4B at 512 tokens, 128 MB at 2048) cost more than the products they
  take out of the sequential part. In all 140 / 81 against 121 / 78.
- *Fewer threads a block in the sequential kernel* (four rows of D and of Q S a thread instead
  of two, so that each column of S read from shared memory serves twice the products; the same
  bits): 121 -> 113 at 64 columns on the 4B's shapes, slower at 16 and 32 (762 / 183, the
  registers a thread spilled), the 0.8B's best width 78 -> 93. Not worth a second kernel set.
- *Few-output matrices over windows of 8 tokens in one launch* (the multi-token matvec with a
  grid row per window instead of a grid row per token, for Qwen3.5-0.8B's 16-output beta and
  decay products): 663 -> 590 us over the step's 36 by the per-op trace, the step's device time
  16.84 against 16.85 ms (the trace's events add more to such small ops than they take).

**What is left.** The keys and values of a 2048-token prompt: each 512-token step's 33.6 MB go
from the pinned buffer into the session's caches on the stager's thread while the step's kernels
run, and on this host that copy took 11 to 150 ms for 33.6 MB (`compact_stall` of `/proc/vmstat`
rising by 520 to 690 over two passes, with or without `OXINFER_HUGE_PAGES=0`: the memory's first
writes waited for the system, which other jobs were filling) where the kernels take 44 ms;
copying it on eight threads did not change that. Prefaulting the caches' room before the pass,
or keeping the copy behind the next step's kernels (the next step's room must not move under it:
`LayerCache::stage` reserves), are the ways left; both are outside the CUDA files. Qwen3.5-0.8B
(bf16): its GEMMs run near the card's f16 rate with f32 sums (52 to 60 TFLOP/s); the gate / up
pair as one launch would save its GLU pass (about 0.25 ms of 16.8), but on the f16 GEMM's
stream-K tiles the activation needs the split tiles' sums first (the int8 pair's waiting blocks,
`gemmq_K`, or a pass after). The chunked rule's sequential kernel: 64 blocks for the 4B's
shapes on 84 SMs, each chunk about 7.5 us of mostly shared-memory traffic.

#### DGX Spark, CUDA (November 2026)

On a DGX Spark (GB10, 121 GB shared between the CPU and the GPU) against llama.cpp's CUDA backend
built there (master `94f3af3`, `llama-bench -ngl 99 -p 512,2048 -n 128 -r 3`), `parity_bench`
with `device=cuda lookup=0 draft=none mtp=0`, tok/s over two to five interleaved runs:
Llama-3.2-1B Q4_K_M 5173-5243 / 4137-4188 / 177-179 (pp512 / pp2048 / decode) against
20368-21213 / 21107-22577 / 224-249, Qwen3.8-27B UD-Q3_K_XL 258 / 231-239 / 12.4 against
994-1001 / 995 / 15.3-15.9. What the device's shared memory changes (the driver's free-memory
figure, weights held twice, copies of pages not yet mapped, memory the GPU reads in place), what
was measured and kept or not, and where the remaining time goes:
[DGX Spark](platforms.md#cuda-speed-and-memory-on-the-gb10). After the later rounds
([Prompts on the GB10](platforms.md#prompts-on-the-gb10), then
[The int8 prefill GEMM](platforms.md#the-int8-prefill-gemm), November 28, on a second Spark
against llama.cpp `6d8a888`): Llama-3.2-1B Q4_K_M 15636-15839 / 16853-17211 at 512 / 2048
prompt tokens against 19404 / 21708, Qwen3.8-27B UD-Q3_K_XL 810-825 / 836-838 against 974 / 983.

#### DGX Spark, CUDA: multi-token steps (December 2026)

A round on text generation on one DGX Spark (GB10, 121 GiB shared with the CPU, driver
580.173.02, kernel 6.17), December 2. "Before" is `1ae6120`, "after" this round on top of it,
both `--release` and built on the machine; llama.cpp is master `94f3af3` built there with CUDA.
The machine was a member of a running cluster whose server held no model in memory, and its
GPU showed 0% before the runs; one job ran at a time, the load average 0.7 to 2.7. Commands (`M` a GGUF file or a model folder):

```sh
llama-bench -m M -ngl 99 -p 64,512,2048 -n 128 -r 3
parity_bench M device=cuda lookup=0 draft=none mtp=0 pp=64,512,2048 tg=128      # median of 3
rows_bench M 24 1,2,3,4,8          # batched decode steps (the server's concurrent requests)
ROWS_CHECK=1 rows_bench M 24 2,4,8 # every batched row against its one-token step
oxinfer --model M --prompt P --max-tokens 400 [--no-draft --no-lookup | --draft auto] [--temp 0.7 --seed 7]
OXINFER_CUDA_DECODE_TRACE=2 parity_bench M device=cuda lookup=0 draft=none mtp=0 pp=8 tg=6 reps=1
```

`P` is "Write a detailed explanation of how a four-stroke internal combustion engine works,
covering each stroke." (prose) or "Write a Python class implementing an LRU cache with get and
put in O(1), with type hints, docstrings and unit tests." (code).

**Where the time went.** Plain decoding of one stream, tok/s, and prompts at 64 / 512 / 2048
tokens (this round changed neither):

| | pp64 | pp512 | pp2048 | tg128 |
|---|---:|---:|---:|---:|
| Llama-3.2-1B Q4_K_M, llama.cpp | 8180 | 21608 | 22928 | 248.1 |
| before / after | 6571 / 6392 | 16057 / 15932 | 17312 / 17257 | 211.1 / 210.6 |
| Qwen3-8B Q4_K_M, llama.cpp | 1796 | 3630 | 3635 | 44.2 |
| before / after | 1512 / 1492 | 3111 / 3122 | 3140 / 3112 | 39.9 / 39.8 |
| Qwen3.8-27B UD-Q4_K_M (16.6 GB), llama.cpp | 526 | 860 | 1018 | 13.66 |
| before / after | 471 / 465 | 823 / 814 | 831 / 829 | 11.3 / 11.3 |

A token of the 27B is 86 to 87 ms of kernels (the per-op trace): 82 to 84 the 396 matvecs,
15.5 GB of weights at 185 to 189 GB/s, the norms 1.2, the Gated DeltaNet rule and convolution
1.5, attention 0.5; then 2.1 to 2.6 ms for the recurrent states' copy to the host (149 MB) and
0.13 ms of host between two steps. The GPU does not wait for the host: a step is the read of
the weights. What a step of several tokens cost was the surprise. The file's matrices are
IQ4_XS (5.7 GB), Q5_K (5.2), Q4_K (3.1), Q6_K (1.8) and IQ4_NL (0.4), and only Q4_K, Q6_K and
Q8_0 have a matvec that reads a weight once for several tokens (`mvqt_K`): the others were
read once per token. So a speculative verification of 8 tokens took 451 to 455 ms, 5.2 plain
steps (4 tokens: 248 ms), the cost-aware policies rightly drafted next to nothing (`--draft
auto`: 10.7 to 10.9 tok/s against 11.2 plainly), and N concurrent requests shared little more
than one request's rate: 148 ms for a step of 2 rows, 496 ms for 8.

**What changed.**

- *Multi-token steps on the prompt GEMMs* (`CudaBackend::build_plan_fast`, what
  `Backend::decode_plan_multi_fast` gives on a unified-memory device): a multi-token plan
  (speculative verification, batched rows; the recurrent ops token by token with their inputs
  kept for a rewind, as before) whose matmuls over the formats without `mvqt_K` run as the
  prefill plans' tensor-core GEMMs, each weight read once for the step. The GEMM is taken from
  2 tokens on there (8 on a discrete card, as before: `OXINFER_CUDA_GEMM_MIN`), which also
  serves prompt chunks of 2 to 7 tokens (the 27B: 4 tokens 252 -> 114 ms, 2 tokens 152 -> 114).
  `OXINFER_CUDA_MULTI_FAST=0` gives the exact plans back (`1`: the fast ones on a discrete
  card, where they were not measured), `OXINFER_CUDA_MULTI_GEMM=all` takes the GEMM for every
  GGUF format, and `gpu_exact=1` / `--exact-verify` keep the one-token kernels as before.
  (Since [December 17](#dgx-spark-cuda-exact-rows-december-17) the exact plans read each
  weight once too and are the default again; the GEMM plans only with
  `OXINFER_CUDA_MULTI_FAST=1`.)
- *Batched rows take them by default* from 2 rows on such a device
  (`Backend::fast_rows_from`, `batch::fast_for`); the server's `batch_fast=0` keeps the exact
  rows. A row then differs from its one-token step by the GEMMs' rounding (below), so a reply
  may depend on the requests decoded with it, as with `batch_fast=1` elsewhere.
- *The speculative defaults stay on* on such a device (`Backend::prefers_plain_decode`, which
  an RTX 5080's measurements had set for every CUDA device; `OXINFER_CUDA_PLAIN_DECODE=1`
  for plain decoding): MTP for Qwen3.5-4B / 9B, and a DSpark draft that is beside the model or
  in the download cache (nothing is fetched; `--draft auto` fetches). The policies price a
  verification from a table measured here (`spec_cost::VerifyBackend::CudaFast`).
- *A verification pass keeps its snapshot buffers* (`QwenSession::gpu_snap`): the recurrent
  states from before a pass (149 MB on the 27B) were allocated again by every pass that
  followed a plain step. A verification of 2 or 3 drafts after plain steps: 131 to 134 ms ->
  95 to 101, the step after it 92 -> 88. The states come back in parallel at a rewind (a
  rejected draft: 17 to 18 ms -> 12 to 17).
- *DSpark's policy does not count a length's first verification as it was* (it may build the
  plan: 205 to 248 ms where the later ones take 100 to 110) but as the prior prices it, so one
  such round no longer ends the drafting of a reply.

**Results.** Batched decode steps of the 27B, ms a step (tok/s of all rows together):

| rows | 1 | 2 | 3 | 4 | 8 |
|---|---:|---:|---:|---:|---:|
| before | 88.6 (11.3) | 148.4 (13.5) | 206.7 (14.5) | 263.9 (15.2) | 495.8 (16.1) |
| after | 88.4 (11.3) | 101.3 (19.7) | 109.7 (27.3) | 117.8 (33.9) | 151.7 (52.7) |

Llama-3.2-1B and Qwen3-8B Q4_K_M hold Q4_K and Q6_K matrices only and keep the exact plans:
4.85 / 5.41 / 5.78 / 6.89 ms at 1 / 2 / 4 / 8 rows before and 4.90 / 5.37 / 5.87 / 7.04 after,
and 25.3 / 26.1 / 27.8 / 33.0 against 25.4 / 26.2 / 27.7 / 33.2.

A verification of k drafts of the 27B with its DSpark draft (`RadixArk/Qwen3.8-27B-DSpark`,
`--draft auto --spec-draft-fixed --draft-tokens k`, 120 tokens of the prose prompt, per target
forward with what it commits and rewinds): 144, 196, 248, 298 and 451 to 455 ms at k = 1, 2, 3,
4 and 7 before (10.0, 9.9, 9.3, 8.0 and 6.0 tok/s); 100, 101, 103, 105, 107, 109 and 111 ms at
k = 1 to 7 after (13.4, 16.7, 18.2, 18.6, 18.3, 18.3 and 18.4 tok/s).

Replies of 400 tokens, decode tok/s, prose / code, before -> after:

| | plain (`--no-draft --no-lookup`) | no option | `--draft auto` | `--draft auto --temp 0.7` |
|---|---|---|---|---|
| Qwen3.8-27B UD-Q4_K_M (its draft in the cache) | 11.2 / 11.2 -> 11.3 / 11.3 | 11.1 / 11.2 -> 16.9 / 31.2 | 10.9 / 10.8 -> 19.4 / 30.7 | 10.7 / 10.7 -> 19.5 / 19.7 |
| Qwen3.5-9B `--quant q4` (MTP) | 42.8 / 43.1 -> 43.1 / 43.1 | 43.9 / 44.0 -> 56.0 / 62.3 | | (no option, `--temp 0.7`) 41.8 / 41.0 -> 49.7 / 50.6 |
| Qwen3-8B Q4_K_M (`deepseek-ai/dspark_qwen3_8b_block7`) | 39.0 / 39.2 -> 39.3 / 39.1 | not run | 60.8 / 92.0 -> 62.1 / 96.6 | 55.1 / 82.6 -> 63.2 / 75.9 |

(One run each. Qwen3-8B's verification runs the exact kernels before and after: its rows
differ by what two runs differ by, and show what the default now gives when the draft is in the
cache. Sampled replies of the 27B without a draft: 11.2 before and after.)

**Agreement.** Plain greedy replies (400 tokens, the two prompts) are byte for byte the
"before" build's on the three models. `ROWS_CHECK=1 rows_bench` over 26 steps: Llama-3.2-1B's
batched rows are their one-token steps' logits bit for bit at 2, 4 and 8 rows (the exact
plans); the 27B's differ by a mean KL of 1.2e-4, 1.8e-4 and 2.0e-4, with the same token on 52
of 52, 103 of 104 and 207 of 208 rows (the largest difference of one logit 0.9 to 2.5).
`OXINFER_CHECK_SPEC=1` (every verified position against its one-token forward, 4 drafts a
round, 60 tokens of the code prompt): the largest logit difference of a position 0.40 at
worst. Greedy replies with the draft against plain greedy: the 27B's code reply identical, its
prose reply parts at byte 1617 of 1705; Qwen3-8B's two identical.
`cuda::tests::ggml_plans_match_single_token_steps` runs the fast plans (f16 and int8 GEMMs) in
steps of 1 to 8 tokens, as batched rows of eight sequences, and through a rewind inside a
step, against one-token steps (within 5% of the largest value, the int8 prefill plan's bound).
The library's tests on the machine (`cargo test --profile ci --lib`, the CUDA and Vulkan ones
on the GB10): 833 of 834 pass in one run of all of them, the other a cluster timing test
(`stall::a_member_that_makes_no_progress_is_passed_over`) that passes when its module runs
alone (three runs).

**Measured and not kept.**

- *The GEMM for every format.* The `mvqt_K` formats are faster on their matvec at these sizes:
  Llama-3.2-1B Q4_K_M at 2 / 4 / 8 rows 8.0 / 8.3 / 8.8 ms on the GEMMs against 5.3 / 5.7 / 6.9,
  the 27B 106.8 / 123.6 / 155.1 against 103.4 / 118.5 / 152.2 with its Q4_K and Q6_K matrices on
  the matvec.
- *The GEMM for oxinfer's own Q4* (`--quant q4`: the prefill plans' `K_OQ4`): Qwen3.5-9B's MTP
  verification took 56 ms a forward where the exact multi-token matvec takes 36 to 38
  (39.0 / 46.3 tok/s against 54.5 / 60.4). Those weights keep the exact plans.

**What is left against llama.cpp**, by size:

- *One stream, plainly*: 0.83 (27B), 0.90 (Qwen3-8B) and 0.85 (Llama-3.2-1B) of llama.cpp's
  rate. On the 27B it is the matvecs: memory the driver allocates is read at 220 GB/s here
  ([platforms](platforms.md#cuda-speed-and-memory-on-the-gb10)) and the file's mix at 185 to
  189. By format (`cuda::tests::ggml_bench`, `BENCH_T=8`, 17408 x 5120 / 5120 x 17408):
  IQ4_NL 225 / 196 GB/s, IQ4_XS 207 / 176, Q5_K 190 / 172, Q4_K 196 / 191 on its int8 matvec
  (183 / 174 on f32), Q6_K 173 / 169 on int8 (182 / 177 on f32). Read from the kernels and not
  measured: a K-quant's lanes each load their superblock's header and a pair of lanes the same
  32 bytes of nibbles, where IQ4_NL's lanes load disjoint blocks. Kernels for them were not
  written in this round; by the rates above an int8 matvec for Q5_K at Q4_K's rate would be
  worth 1 to 2 ms of a token's 89. The states' copy is 2.6% of a token.
- *Batched rows*: of an 8-row step's 152 ms, 45 are the rows' recurrent states and caches
  coming down one session after the other.
- *Prompts*: 0.82 to 0.95 on the 27B, 0.83 to 0.86 on Qwen3-8B, 0.74 to 0.78 on
  Llama-3.2-1B, as the earlier rounds left them.

**A split across the two Sparks, on their GPUs** (measured only; `split_bench M --device cuda
--prompt 512 --decode 64 --sessions 4`, the last 32 layers in `oxinfer split-worker --device
cuda` on the other Spark over the direct link, two runs each): decoding 88.4 to 88.8 ms a
token on one machine and 91.2 to 91.6 split, so 2.8 to 2.9 ms a token for the link; the
512-token prompt 803 to 815 tok/s against 728 to 744. Four sessions at once: 33.6 to 33.7
tok/s on one machine and 16.6 split, because a split's rows go to the worker one by one and
take no batched step (on one machine with exact rows, `OXINFER_CUDA_MULTI_FAST=0`: 15.1). The
129 rows of logits of the split run are those of the whole model with exact rows, bit for bit
(the same hash).

**Not run:** a discrete card (its plans are what they were unless `OXINFER_CUDA_MULTI_FAST=1`),
the server end to end with concurrent requests (the rows above are `forward_batch` in a
benchmark), the Gemma / Llama family's verification on the fast plans, Qwen3.8-27B in bf16 or
with `--quant`, UD-Q3_K_XL, long contexts, and Qwen3-8B without an option.

#### DGX Spark, CUDA: decode kernels (December 2026)

A round on one stream's decoding on the same kind of machine (a second DGX Spark, GB10, driver
580.173.02), December 4. "Before" is `3e72d6a` (v0.0.31), "after" this round on top of it, both
`--release` and built on the machine; llama.cpp is master `94f3af3` built there with CUDA. The
machine was a member of a running cluster whose server held GLM-5.3 on the CPU (its weights in
the page cache, idle during the runs); one job ran at a time, and the builds compared alternate
within a job. Commands as in the round above (`parity_bench ... pp=64 tg=128`, median of 3, two
jobs: ranges; `llama-bench -p 0 -n 128 -r 3`; `rows_bench M 24 1,2,4,8`).

**Where the time went.** A token of Qwen3.8-27B UD-Q4_K_M (15.4 GB) before: 85.2 to 85.4 ms of
kernels (`OXINFER_CUDA_DECODE_TRACE=1`), 82.3 to 84.1 of them the 396 matvecs (183 to 187 GB/s
over the file's formats), then 2.1 to 2.8 ms bringing the recurrent states down and 0.15 to 0.38
ms of host; the step ran op by op (its launches overlapped, 2.7 ms), because the states' copies
were queued between the layers. llama.cpp's token is 76 ms (13.15 tok/s). Llama-3.2-1B Q4_K_M:
4.58 ms of kernels, nearly all the 73 matvecs, against llama.cpp's 4.39 ms token. A kernel
streaming 2 GB reads this memory at 220 GB/s ([platforms](platforms.md#cuda-speed-and-memory-on-the-gb10)),
and the int8 GEMM of 8 tokens read Q4_K at 237 GB/s where its one-token matvec read it at 195:
the matvecs' loads, not the memory. In those kernels each lane loads the pieces of its own block
of 32 values (a K-quant's superblock header, its 32 bytes of nibbles, Q6_K's 2-byte aligned
words, Q5_K's 32 high-bit bytes that eight lanes share); load hints were tried first and changed
nothing (below).

**What changed** (four commits, each with its own numbers):

- *Matvec rows through shared memory* (`MV_STAGE`, `mv_staged` in `inkling_cuda.cu`): a warp's
  lanes load 4 superblocks of its rows together as consecutive 8-byte words into shared memory,
  the next group's loads in flight while each lane takes its block of the last one, in the plain
  loop's order (the same sums, bit for bit). GB/s of weights (`cuda::tests::ggml_bench`,
  `BENCH_T=8`, 17408 x 5120 / 5120 x 17408, two runs each):

  | | before | after |
  |---|---|---|
  | Q4_K, int8 matvec | 195-196 / 190-192 | 228-229 / 225-228 |
  | Q6_K, int8 matvec | 172-173 / 168-169 | 215-221 / 217-220 |
  | Q8_0, int8 matvec | 219-228 / 227-228 | 230-231 / 228-230 |
  | Q3_K | 140-146 / 121-127 | 186-196 / 178-182 |
  | IQ3_S | 156-165 / 139-142 | 204-211 / 193-194 |
  | IQ3_XXS | 173-177 / 151-152 | 214-217 / 189-195 |
  | IQ2_S / IQ2_XXS / Q2_K | 246-251 / 217-218, 262-272 / 206-208, 225-252 / 223-239 | 261 / 239, 260-261 / 231-232, 250-251 / 227-238 |

  IQ4_XS (f32), IQ4_NL and Q4_0 were level or behind (IQ4_NL 218-222 / 172-177 against 206-221
  / 182-194, Q4_0 260-262 / 280-281 against 260 / 231-257) and keep the plain loop, as do rows
  that are not 8-byte aligned and a block's rows past 32 KB of shared memory (Q8_0's gate / up
  pairs, the IQ2 formats' pairs of 8 rows a warp). On a unified-memory device only
  (`OXINFER_CUDA_MV_STAGE=0` / `1`: never / on any device).
- *Int8 matvecs for Q5_K and IQ4_XS* (`mvq_K` and its family, which Q4_K, Q6_K and Q8_0 had):
  the step's x rounded to int8 per block of 32 as for those formats (and as llama.cpp rounds
  it), Q5_K's fifth bits and IQ4_XS's table (by byte permutes) into dp4a. IQ4_XS 217-218 /
  185-201 on the f32 matvec -> 218-220 / 216-219; Q5_K 225-226 / 211-212 (rows staged) ->
  227-231 / 226-229. Unstaged, the int8 Q5_K was behind its f32 matvec (183-185 / 179-182
  against 192-194 / 177-182). On a unified-memory device only then, on a discrete card too
  since [December 17](#cuda-on-a-discrete-card-1-2-4-and-8-requests-on-an-rtx-5080-december-17)
  (`OXINFER_CUDA_MVQ_MORE=0` keeps the f32 matvec). Their multi-token steps keep the GEMM: with the int8 sweep over several
  tokens (`mvqt`, `OXINFER_CUDA_MVQT_MORE=1`) the 27B's 2- and 4-row steps were faster (82.0 /
  94.1 ms against 91.0 / 100.8) but its 8-row steps slower (125.6 against 120.6), and with
  DSpark's 8-token verifications on it the cost-aware policy stopped drafting (code prompt 29.7
  -> 20.3 tok/s, 211 forwards for 399 tokens where it took 90). (What made those steps slow
  was the file's other formats, read once per token beside the sweep; with their own sweeps
  the exact step is the faster one: [December 17](#dgx-spark-cuda-exact-rows-december-17).)
- *Recurrent states where the host has them.* The GB10 reads and writes the host's pageable
  memory through the host's page tables (ATS, `CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES`):
  a kernel streaming a 149 MB `std::vector` read and wrote it in 1.45 to 1.50 ms, a device
  buffer in 1.73 to 1.80, and `cuMemcpy` of it down took 2.66 ms. A one-token step now runs the
  Gated DeltaNet kernels on the session's own state buffers: nothing goes up or down, and the
  step is one graph again. Batched rows do the same where nothing can decline the step after its
  kernels ran (the exact plans); the fast plans' rows, whose f16 range check may, bring their
  states down by a copy kernel once the check has passed instead of through the pinned buffer one
  session after the other. `OXINFER_CUDA_HOST_STATES=0` copies as before.
- *Verification steps and rewinds in place.* The exact multi-token plans (oxinfer's Q8 / Q4
  weights, bf16: those whose step nothing declines after its kernels) run on the host's states in
  place too; the states from before a step are kept on the device (the device snapshot
  `DecodePlan::snapshots_states` of the discrete-card round, here taken from the host's buffers
  by a kernel), and a rejected draft's replay restores them and runs in place. Qwen3.5-9B
  `--quant q4` with MTP (its default), 400 tokens, prose / code: 54.5-54.7 / 61.5 -> 58.7 / 65.5
  tok/s with the same 140 / 125 forwards (measured before the device snapshot was merged in).
  The GGUF files' fast plans still copy.

**Results.** One stream, tg128, tok/s:

| | before | after | llama.cpp |
|---|---:|---:|---:|
| Llama-3.2-1B Q4_K_M | 206.8-211.6 | 242.8-250.2 | 228.0 |
| Qwen3.8-27B UD-Q4_K_M | 11.2-11.3 | 13.9-14.1 | 13.15 |
| Qwen3.8-27B UD-Q3_K_XL (12.2 GB) | 12.8-12.9 | 16.0 | 15.57 |
| Qwen3.5-0.8B bf16 (safetensors) | 113.8-114.4 | 132.5-132.7 | |
| Qwen3.5-9B `--quant q4` | 42.8-43.1 | 47.7-47.8 | |

(The two Qwen3.5 rows gain from the states alone: their matvecs are not ggml's.) On the 27B
each change was taken out in turn: 13.9 to 14.0 with all three, 13.0 with the states copied,
12.5 with the f32 Q5_K / IQ4_XS matvecs, 12.6 without the staged rows. Its token after: 71.4 to
71.5 ms of kernels in one graph, the matvecs 378 launches (the int8 formats' q / k / v in one),
no states' copy, 0.11 to 0.13 ms of host between steps. Llama-3.2-1B's gain is the staged rows
alone (206.8 without them).

Batched decode steps (`rows_bench`), ms a step at 1 / 2 / 4 / 8 rows (tok/s of all rows):

| | before | after |
|---|---|---|
| Qwen3.8-27B UD-Q4_K_M | 88.8-89.7 / 101.1-102.4 / 117.6-119.1 / 151.6-152.7 (52.4-52.8 at 8) | 71.8-72.0 / 91.1 / 100.4-100.6 / 120.3-120.9 (66.2-66.5) |
| Llama-3.2-1B Q4_K_M | 4.84-4.87 / 5.30-5.36 / 5.76-5.77 / 6.93-6.95 (1150-1155) | 4.06-4.07 / 4.67-4.73 / 5.11-5.20 / 6.58 (1216) |
| Qwen3.5-0.8B bf16 | 8.47-8.59 / 11.16-11.37 / 14.48-14.75 / 21.25-21.52 (372-376) | 7.51-7.62 / 9.54-9.58 / 10.95-10.98 / 14.19 (564) |
| Qwen3.5-9B bf16 | 70.4-71.8 / 76.9-77.0 / 85.6-85.9 / 105.5-105.8 (75.6-75.9) | 68.2 / 72.8 / 77.2 / 87.7 (91.2) |


**Agreement.** The staged rows and the states in place change no bit: with
`OXINFER_CUDA_MVQ_MORE=0` the 400-token greedy replies (the two prompts of the round above) of
Llama-3.2-1B, the 27B UD-Q4_K_M and UD-Q3_K_XL, and Qwen3.5-0.8B and 9B `--quant q4` are byte
for byte the "before" build's, and the GPU's
logits differ from the CPU path's by the same mean KL (`OXINFER_GPU_DECODE_CHECK=1`, 48 steps:
5.91e-4 on Llama-3.2-1B, 9.11e-5 on the 27B); the batched rows of Llama-3.2-1B, Qwen3.5-0.8B and
Qwen3.5-9B bf16 (`ROWS_CHECK=1`, exact plans, states in place) are their one-token steps' logits
bit for bit, as before. The int8 Q5_K / IQ4_XS matvecs round x: the 27B's mean KL against the
CPU path 9.11e-5 -> 1.25e-4, the same argmax at all 48 steps, and its greedy replies part from
the f32 matvec's at byte 1390 of 1691 (prose) and 333 of 1540 (code), UD-Q3_K_XL's prose at
byte 271 of 1700; its fast batched rows
against one-token steps: mean KL 1.1e-4 / 1.5e-4 / 1.7e-4 at 2 / 4 / 8 rows, 0 / 1 / 1 tokens
of 52 / 104 / 208 different (before: 1.2e-4 / 1.8e-4 / 2.0e-4, 0 / 1 / 1). The library's CUDA,
Qwen, split, DSpark and batch tests on the GB10 (`cargo test --release`, 121 of them): 120 pass
in every run, among them `cuda::tests::ggml_matvec_and_gemm_match_definition` over every format with the staged
rows (f32, int8 and the gate / up pairs, against the definition within 2e-6 of the summed
magnitudes). `inkling::cuda::tests::lora_side_paths_match_the_cpu_and_switch_per_pass` fails in
most runs of them all with a kernel launch error (901), taking one other test running beside it
(a different one each time) with it, and so it did with this round's first test build (the
int8 Q5_K / IQ4_XS kernels only, which that test does not use); alone, both pass, and without it
the others pass in two runs out of two.

**With the discrete-card round's state changes** (`65748ee`: the states from before a
verification kept on the device, `OXINFER_CUDA_STATE_SNAP=0` turns it off; no upload after a
rewind's replay; page-locked states and MTP drafts on the device, both off on an integrated
device), 400 tokens, prose / code, two runs each:

| | `3e72d6a` | `65748ee` | `65748ee`, `STATE_SNAP=0` | `65748ee`, `OXINFER_MTP_GPU=1` | this round | this round, `STATE_SNAP=0` | this round, MTP on the device (default) |
|---|---|---|---|---|---|---|---|
| Qwen3.5-9B `--quant q4`, MTP | 54.1-54.3 / 61.1-61.2 | 55.8-56.0 / 62.9-63.2 | 54.7-55.0 / 62.0-62.2 | 57.1-57.2 / 63.6-64.1 | 58.2-58.7 / 65.4-65.5 | 58.1-58.3 / 65.0-65.2 | 59.1-60.5 / 65.6-67.6 |
| Qwen3.8-27B UD-Q4_K_M, `--draft auto` | 15.4-18.9 / 27.7-27.9 | 16.7-19.9 / 27.7-30.0 | 16.4-17.3 / 29.8 | | 18.5-18.7 / 21.0-30.5 | | |

The 9B's replies are the same bytes in every column. The device snapshot gains 2 to 3% on the
9B on its own and nothing measurable once the states are in place (the snapshot is then a
kernel's copy of the host's states); MTP drafts on the device gain another 2 to 3% there, and
are now the default on a unified-memory device too. The 27B's GGUF verification runs on the fast
plans, which take neither the snapshot nor the states in place: its rows above move with the
cost-aware policy, which drafts from round to round on measured times and in one of the two
code runs of this round stopped drafting (205 forwards for 399 tokens against 90 to 96 in the
other runs): plain steps 25% faster leave a verification of 8 tokens (100 to 110 ms) dearer
against them than it was (88 ms). Its greedy replies with the draft also differ between runs of
one build (both builds' prose parted from the other run's at byte 1390), so they are not
compared. Page-locked states were not measured on the GB10: they have no switch there, and the
states in place leave them nothing to copy on the plans that take those.

**Measured and not kept.** Loads of the weights through the read-only path (`ld.global.nc`) or
with a 256-byte L2 prefetch (`.L2::256B`): every format within 1% of the plain loads. Two blocks
a lane per loop iteration, their loads issued together: Q4_K int8 195-196 / 191 -> 203 / 194,
Q5_K's f32 matvec 194-206 / 177-183 -> 185-194 / 179-183, IQ4_XS level (mixed, not kept). The f32 matvec staged for IQ4_XS, IQ4_NL and Q4_0
(above). The GEMM for every format in the 27B's batched rows (`OXINFER_CUDA_MULTI_GEMM=all`: 98.5
/ 107.7 / 125.6 ms at 2 / 4 / 8 rows).

**What is left**, by size:

- *Q6_K and IQ4_XS* stay a little under the other formats (217-221 and 216-221 GB/s against
  227-231), and the 5120-row shapes under the 17408-row ones by 1 to 7%.
- *Speculative verification on the fast plans* (GGUF files: the 27B with its DSpark draft) still
  copies the recurrent states up and down; the exact plans no longer do.
- *Split rows* (a model split across the two Sparks): not looked at in this round; four sessions
  were 16.6 tok/s split against 33.6 on one machine in the round above.
- *Prompts*: not changed.

**Not run:** a discrete card (every change is for a unified-memory device or an ATS one only, and
a discrete card compiles and runs what it did), Qwen3-8B (its file was not on the machine), the
server end to end, long contexts.

#### DGX Spark, CUDA: exact rows (December 17)

A round on the multi-token decode steps of GGUF dense models on one DGX Spark (GB10, 121 GiB
shared with the CPU), December 17: batched rows (the server's concurrent requests) and
speculative verification (prompt lookup, a DSpark draft, an MTP head). "Before" is `ff71837`,
"after" this round on top of it, both `--profile ci` and built on the machine, which was a
member of a running cluster whose server held no model; one job ran at a time. Commands as in
[the round of December 2](#dgx-spark-cuda-multi-token-steps-december-2026), and through the
server the harness of [server.md](server.md#concurrent-requests-on-cuda-the-families-on-a-dgx-spark)
with 300 tokens a reply.

**What was wrong.** On such a device a multi-token step of every GGUF format but Q4_K, Q6_K
and Q8_0 ran on the prompt's GEMMs (`build_plan_fast`, the default there since December 2),
because the exact step read those formats' weights once per token. Qwen3.8-27B UD-Q4_K_M's 8
requests ran at 58 to 64 tok/s in all, but no reply was the one its request gets alone (0 of
2, 4 and 8 over 300 tokens, parting after 82 to 1120 characters), and with `batch_fast=0`
they were 20 tok/s. A lone request was not the plain greedy reply either: its prompt-lookup
rounds were verified on the same GEMM plans.

**What a one-token step computes, and why a fast row was not it.** A matvec of a GGUF matrix
on this device is one of two kernels (`inkling_cuda.cu`):

- *int8* (`mvq_K`; Q4_K, Q6_K, Q8_0, and since December 4 Q5_K and IQ4_XS): the step's x is
  rounded to int8 per block of 32 (`dq8_x`: q = round(127 x / max|x|), as the CPU's decode
  kernels and llama.cpp round it); a block's sum of products is an integer (dp4a, exact in
  any order); the block's float is `xd d s0 acc - m s1 xd'` (Q4_K, Q5_K), `xd d acc` (Q8_0) or
  `xd d (s0 a0 + s1 a1)` with two scales per block; a lane adds the blocks b = lane, lane +
  32, ... in order, the 32 lanes are added as a tree (offsets 16, 8, 4, 2, 1), and the row's
  sum is multiplied by the matrix's factor.
- *f32* (`mv_K`; every other format then): the weights dequantized to floats, 32 float
  products a block added in a fixed order, lanes and tree as above.

The fast rows ran Q5_K and IQ4_XS (67% of UD-Q4_K_M's weights) on the int8 GEMM (`gemmq`):
the same integers per block, but the floats are scaled and added one after the other along
the row with fused multiply-adds, in the GEMM's split of the row: the same value to rounding,
other bits. And they ran IQ4_NL, Q3_K and IQ3_S (4.2% of that file, 54% of UD-Q3_K_XL with
IQ3_XXS, IQ2_S, IQ2_XS, Q2_K and IQ2_XXS) on that GEMM too, where their one-token step was
the f32 matvec: there the difference is x's rounding to int8.
`ROWS_CHECK=1 rows_bench` on the build of before, 12 steps: UD-Q4_K_M's fast rows differ from
their one-token steps by a mean KL of 2.1e-4 at 2 rows and 2.3e-4 at 8 (the largest
difference of a logit 0.89, another top token on 2 of 112 rows); with Q5_K and IQ4_XS on
their exact sweep and only the 4.2% on the GEMM (`OXINFER_CUDA_MVQT_MORE=1`) 1.5e-4 and
2.0e-4 (1.47, 1 of 112), so most of it came from the few matrices whose one-token step was
in floats. UD-Q3_K_XL: 1.5e-4 and 7.3e-4 (the largest 16.1, 3 of 112), and 1.7e-4 and 5.6e-4
(14.7, 2 of 112) with only the float formats on the GEMM.

**What changed.**

- *The int8 sweep for Q5_K and IQ4_XS* (`mvqt_K`, which they had since December 4 behind
  `OXINFER_CUDA_MVQT_MORE=1`) is their multi-token step: 8 tokens in one read of the weights,
  each token the bits of its one-token launch (the same loads, the same order of sums per
  token). It was left off on December 4 because an 8-row step of the 27B was slower with it
  than on the GEMMs (125.6 ms against 120.6); the rest of that step was the formats below,
  read once per token.
- *Int8 matvecs for the other formats `MQ` reads* (`mvq_rest`: IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_XS,
  IQ2_S, IQ1_S, IQ1_M, whose int8 blocks the routed experts already used, and IQ4_NL, Q4_0,
  Q3_K and Q2_K, new: IQ4_NL's table by byte permutes, Q4_0's nibbles less 8, Q3_K's two bits
  and high bit less 4 with its two 6-bit scales a block, Q2_K's two bits with the two scales
  and two minima of a block, the minima over x's own sums per 16). This changes those formats' one-token
  step on this device, from float products to the int8 products the CPU's decode kernels and
  llama.cpp take, as December 4 did for Q5_K and IQ4_XS; it costs a one-token step nothing
  (table below) and gives the format the sweep. On a unified-memory device only at first;
  on a discrete card too once measured there, where one token is faster as well
  ([the RTX 5080's rows](#cuda-on-a-discrete-card-1-2-4-and-8-requests-on-an-rtx-5080-december-17);
  `OXINFER_CUDA_MVQ_REST=0` keeps the f32 matvecs).
- *A sweep for the f32 matvecs* (`mvft_K`, `mvpft_K` for a gate / up pair): 8 tokens in one
  read, each token's 32 products a block added as its one-token launch adds them. Taken for
  the formats where it is faster than a grid row per token (`mvft_kind`: F32, F16, BF16,
  Q4_1, Q5_0, Q5_1, and Q8_0, Q5_K, IQ1_S, IQ1_M when they are on the f32 matvecs,
  `gpu_exact`); `OXINFER_CUDA_MVFT=0` / `1`: none / every format. Not on a discrete card,
  which gained nothing from it.
- *What a matvec stores is written out* (`MVF_OUT`: the row's sum times the factor, rounded,
  then added to what is there, rounded). The compiler had fused the product and the sum in
  the sweep and not in the one-token kernel: the same source, other bits, on a matrix with a
  factor added to a residual. Found by `ggml_plans_rows_match_in_other_formats`, not by the
  kernels' own test, whose matrices had no factor (they have now).
- *The exact plans are the default again* for batched rows and verification
  (`Backend::fast_rows_from` is None, `decode_plan_multi_fast` the exact plan);
  `OXINFER_CUDA_MULTI_FAST=1` gives the GEMM plans back, and `batch_fast=1` alone no longer
  does on CUDA. The policies price a verification on such a device from a table of its own as
  before (`Backend::steps_bound_by_reads`, `spec_cost::VerifyBackend::CudaFast`), measured
  again (below).

**The kernels.** `cuda::tests::ggml_sweep_bench` (`BENCH_KINDS`), us for 17408 x 5120 / 5120 x
17408, one token and 8 tokens:

| | f32, one token | f32, 8 tokens: a grid row each | f32 sweep | int8, one token | int8 sweep of 8 |
|---|---:|---:|---:|---:|---:|
| IQ4_NL | 198 / 244 | 1562 / 1692 | 1560 / 1626 | 194 / 192 | 204 / 200 |
| Q4_0 | 193 / 191 | 1513 / 1432 | 1528 / 1596 | 193 / 190 | 200 / 201 |
| Q3_K | 192 / 200 | 1429 / 1417 | 1671 / 1877 | 149 / 147 | 194 / 207 |
| IQ3_S | 156 / 155 | 1239 / 1177 | 1555 / 1611 | 147 / 137 | 190 / 191 |
| IQ3_XXS | 142 / 144 | 1085 / 1063 | 1552 / 1605 | 124 / 112 | 181 / 182 |
| IQ2_XXS | 87 / 99 | 605 / 606 | 1619 / 1821 | 52 / 56 | 155 / 181 |
| IQ2_XS | 96 / 110 | 659 / 673 | 1624 / 1829 | 62 / 60 | 161 / 180 |
| IQ2_S | 107 / 119 | 721 / 744 | 1631 / 1832 | 83 / 75 | 173 / 183 |
| IQ1_S | 153 / 165 | 1137 / 1141 | 462 / 487 | 48 / 50 | 149 / 167 |
| IQ1_M | 194 / 206 | 1464 / 1496 | 418 / 456 | 52 / 58 | 154 / 164 |
| IQ4_XS | 189 / 207 | 1476 / 1521 | 1554 / 1635 | 186 / 188 | 208 / 269 |
| Q5_K | 244 / 258 | 1929 / 1876 | 1567 / 1617 | 239 / 235 | 249 / 317 |
| Q4_K | 193 / 203 | 1498 / 1495 | 1574 / 1639 | 191 / 192 | 213 / 221 |
| Q6_K | 312 / 307 | 2461 / 2375 | 1945 / 3254 | 303 / 301 | 317 / 446 |
| Q8_0 | 381 / 376 | 3012 / 3008 | 1629 / 1901 | 381 / 377 | 389 / 616 |
| Q2_K | 117 / 121 | 877 / 875 | 1549 / 1605 | 90 / 81 | 214 / 265 |
| F32 | 1493 / 1464 | 11832 / 11647 | 2363 / 2457 | | |
| F16 | 729 / 719 | 5779 / 5595 | 957 / 1918 | | |
| Q5_0 | 305 / 302 | 2396 / 2312 | 472 / 822 | | |

A one-token launch is the read of the weights in either kernel (190 to 260 GB/s). Eight
tokens on the int8 sweep cost 1.0 to 1.6 of one token: the integer products of 8 tokens fit
in the time of the read. The f32 sweep of a format with a lane per block of 32 does not: a
lane loads the 32 floats of each of the 8 tokens for its 18 bytes of weights (1 KB of x a
block), 1.5 to 1.9 ms whatever the format, no better than the read per token it replaces.
So the answer for those formats is the int8 kernel, and the f32 sweep is kept for the formats
on the matvec of four values a lane (floats, Q4_1, Q5_0, Q5_1: the only ones left without an
int8 matvec) and for `gpu_exact`.

**Results.** `rows_bench`, ms a step at 1 / 2 / 4 / 8 rows (tok/s of the 8 rows together):

| | before, fast rows (the default) | before, `batch_fast=0` | after |
|---|---|---|---|
| Qwen3.8-27B UD-Q4_K_M | 71.6 / 92.1 / 100.2 / 120.1 (66.6) | 71.7 / 116.6 / 209.3 / 392.6 (20.4) | 71.7 / 75.7 / 81.6 / **92.8 (86.2)** |
| Qwen3.8-27B UD-Q3_K_XL | 62.2 / 101.1 / 121.1 / 130.9 (61.1) | 62.3 / 109.0 / 205.1 / 391.9 (20.4) | 60.9 / 64.1 / 70.9 / **83.8 (95.4)** |
| Llama-3.2-1B Q4_K_M (Q4_K and Q6_K: exact before) | 4.06 / 4.19 / 4.47 / 5.58 | 4.07 / 4.20 / 4.50 / 5.57 | 4.04 / 4.20 / 4.45 / 5.43 |
| Qwen4-35B-A3B UD-Q4_K_M (planes: exact before) | 21.0 / 24.7 / 35.9 / 56.1 | 18.2 / 23.4 / 32.7 / 54.2 | 20.0 / 24.0 / 34.6 / 54.0 |
| Qwen4-35B-A3B GSQ-RCO IQ2_S (exact before) | 14.3 / 18.8 / 27.4 / 49.3 | 14.2 / 18.3 / 35.8 / 44.2 | 13.8 / 18.2 / 26.4 / 44.1 |

(Qwen4's two columns of before are the same plans: the spread between them is what two runs
differ by on that model.) `OXINFER_CUDA_MULTI_FAST=1` after the round changes nothing on
these files: the GEMMs are for the formats without an int8 sweep, and they have none left
(UD-Q3_K_XL 61.0 / 64.0 / 69.7 / 83.1). With UD-Q3_K_XL's Q2_K matrices (0.7% of its
weights) still on the f32 matvec, read once per token, its exact steps were 60.6 / 65.4 /
73.4 / 86.3, and 61.0 / 70.8 / 80.2 / 101.1 with those matrices on the GEMM.

Through the server (`draft=none`, 300 tokens a reply; tok/s of a request / of all the
requests, and how many replies are the text the request gets alone):

| | 1 | 2: each / all | 4 | 8 | alone |
|---|---:|---:|---:|---:|---|
| Qwen3.8-27B UD-Q4_K_M, before | 13.6 | 10.6 / 21.0 | 9.7 / 37.7 | 8.2 / 63.9 | 0/2, 0/4, 0/8 |
| after | 13.8 | 12.9 / **25.4** | 11.8 / **45.4** | 10.3 / **78.7** | 2/2, 4/4, 8/8 |
| Qwen3.8-27B UD-Q3_K_XL, before | 15.5 | 9.6 / 19.0 | 8.8 / 34.3 | 7.7 / 59.3 | 1/2, 1/4, 0/8 |
| after | 16.0 | 15.1 / **29.8** | 13.5 / **51.8** | 11.5 / **88.1** | 2/2, 4/4, 8/8 |
| Qwen4-35B-A3B UD-Q4_K_M (200 tokens), before, two servers | 55.2, 52.2 | 80.1, 72.2 all | 108.8 all | 127.9, 124.1 all | 2/2, 4/4, 8/8 |
| after, two servers | 52.5, 55.6 | 73.1, 80.6 all | 108.4 all | 125.7, 129.3 all | 2/2, 4/4, 8/8 |
| Inkling-2-Mini UD-IQ3_XXS (100 tokens), before | 44.9 | 31.5 / 62.3 | 17.3 / 49.5 | 11.1 / 74.0 | 2/2, 4/4, 8/8 |
| after | 41.7 | 31.9 / 63.2 | 17.3 / 50.1 | 11.0 / 79.0 | 2/2, 4/4, 8/8 |
| Llama-3.2-1B Q4_K_M, before | 257.1 | 220.0 / 436.7 | 192.4 / 753.1 | 144.6 / 1129.4 | 2/2, 4/4, 0/8 (8/8 with 16 sessions) |
| after | 257.5 | 210.9 / 418.7 | 192.8 / 753.9 | 145.9 / 1135.8 | 2/2, 4/4, 0/8 (8/8 with 16 sessions) |

The 27B's eight requests are 23% and 49% faster in all than on the fast rows, and four times
the exact rows of before. Qwen4, Inkling-2 and Llama ran the same plans before and after
(Qwen4's two servers of each build show what a server differs from the next by).

Llama's 0 of 8 is not its rows (`ROWS_CHECK=1` with sessions of 80 tokens: 0 of 2416 rows
differ at 8 rows over 300 steps, 0 of 1510 at 5): it is the prompt. The harness reads N
warm-up requests before the N it times, and a server of 8 sessions then has no unused session
left at N = 8, so each timed request keeps the 31 prompt tokens it shares with the warm-up
request that had its session (the chat template's start) and reads the other 47, where
alone it read all 78 in one pass; the two readings round differently. With `--parallel 16`
the 8 requests find unused sessions and 8 of 8 replies are the request's alone, before and
after (1080 and 1072 tok/s in all). (Fixed the same day, [below](#what-a-prompt-keeps-of-its-session-december-17).) The count of replies
that are the request's alone is the count of sessions never used: 3 of 5, 2 of 6, 1 of 7 and
0 of 8 at 5, 6, 7 and 8 requests, the same replies with `max_batch=4`, `lookup=0`,
`gpu_chain=0`, `OXINFER_CUDA_ROWS_GRAPH=0` and `OXINFER_CUDA_MVQT=0`, each request parting at
the same character in every run. Qwen3.8's sessions have recurrent states and keep no such
prefix, which is why the 27B's 8 of 8 hold with the same harness.

**One stream and prompts** (`parity_bench`, the median of 3, tok/s at pp64 / pp512 / pp2048 /
tg128, before -> after): Qwen3.8-27B UD-Q4_K_M 471 / 831 / 843 / 13.7 -> 461 / 823 / 836 /
13.8, and run again after / before / after 462 / 826 / 839, 463 / 820 / 830, 464 / 819 / 831
(the prompts did not change: a run differs from the next by 1%); UD-Q3_K_XL 437 / 832 / 844 /
16.0 -> 441 / 835 / 849 / 16.3; Llama-3.2-1B Q4_K_M 6494 / 15942 / 17579 / 248.8 -> 6455 /
16189 / 17542 / 249.7; Qwen4-35B-A3B UD-Q4_K_M 543 / 1916 / 2220 / 55.1 -> 545 / 1934 / 2205 /
57.1; Inkling-2-Mini UD-IQ3_XXS (pp64 / pp512 / tg128, two runs each) 199-204 / 763-766 / 44.7
-> 197-199 / 757-760 / 44.6-44.7 (its decode steps are kernels of its own: 44.7 with
`OXINFER_CUDA_MVQ_REST=0` too).

**A request alone.** A verification of k drafts of the 27B UD-Q4_K_M with its DSpark draft
(`--draft DIR --spec-draft-fixed --draft-tokens k --no-lookup --prompt-cache none`, 120 tokens
of the prose prompt, `OXINFER_DEBUG_DRAFT=1`: the median verification pass and the mean of
what a round rewinds): 76.8 + 0.9, 78.4 + 1.7, 80.0 + 2.7, 81.4 + 3.4, 82.8 + 3.7, 84.3 + 3.9
and 86.5 + 4.1 ms at k = 1 to 7 against 72.5 for a plain step (17.2, 21.9, 23.3, 24.2, 23.7,
23.7 and 23.7 tok/s); before, on the GEMM plans, 95.5 + 2.9, 95.4 + 5.7, 96.0 + 8.6, 96.6 + 11.0, 98.1 +
12.0, 98.7 + 12.4 and 99.6 + 12.9 ms (14.3, 18.0, 19.3, 20.0, 19.5, 19.8 and 20.0 tok/s): the
exact plans also keep the recurrent states where the host has them, which the GEMM plans
copied. `spec_cost`'s table for such a device is now 1.07
to 1.25 of a plain step at 2 to 8 tokens (1.13 to 1.26 on the GEMMs, against a step of 88.4
ms then). Replies of 400 tokens, decode tok/s, prose / code, `--prompt-cache none`, one run
each:

| | plain (`--no-draft --no-lookup`) | `--no-draft` (prompt lookup) | no option (its draft in the cache) | no option, `--temp 0.7 --seed 7` |
|---|---|---|---|---|
| before | 13.7 / 13.7 | 13.7 / 14.0 | 21.1 / 31.5 | 20.2 / 32.5 |
| after | 13.8 / 13.8 | 14.4 / 15.1 | **25.4 / 38.5** | 23.3 / 36.4 |

After, the greedy reply with prompt lookup and the one with the draft are the plain greedy
reply byte for byte on both prompts. Before, the code prompt gave three replies (parting at
characters 301 to 367 of 1530) and the prose prompt two. Through the server with the draft
(no `draft=none`; 300 tokens): 15.4 -> 19.0 tok/s alone, 21.3 / 64.2 -> 25.4 / 75.3 in all at
2 / 8 requests, and 0 of 2 and 1 of 8 replies the request's alone -> 2 of 2 and 8 of 8.

The plain greedy reply itself is not the build of before's on a file with the formats that
moved to int8: UD-Q4_K_M's part at character 1529 of 1700 (prose) and 341 of 1535 (code).

**Agreement.** `ROWS_CHECK=1 rows_bench`, 12 steps at 2, 4 and 8 rows: 0 of 196 rows differ
from their one-token steps and the largest difference of a logit is 0, on Qwen3.8-27B
UD-Q4_K_M and UD-Q3_K_XL, Llama-3.2-1B Q4_K_M and Qwen4-35B-A3B UD-Q4_K_M (8 steps on
GSQ-RCO IQ2_S: 0 of 140). Tests, on the machine: `cuda::tests::ggml_matvec_and_gemm_match_definition`
compares every format's f32 sweep and pair sweep with its grid rows bit for bit (two modes,
with and without a factor, this device's rows per warp and 0, 1 and 3) and the new formats'
int8 matvecs with the definition over the rounded x; `ggml_int8_blocks_match_dequantization`
reads IQ4_NL, Q4_0 and Q3_K's int8 blocks against their dequantization (Q2_K's, with minima,
through the matvec's check);
`ggml_plans_match_single_token_steps` (Q4_K, Q8_0, IQ4_XS, Q6_K, IQ3_S, Q5_K, Q3_K, Q4_0) and
the new `ggml_plans_rows_match_in_other_formats` (IQ4_NL, IQ2_XS, IQ3_XXS, IQ1_S, IQ2_S,
IQ1_M, IQ2_XXS, Q2_K, Q4_1) run a graph with attention and Gated DeltaNet layers in steps of
8 tokens and as batched rows of eight sequences against one-token steps, bit for bit, on the
f32 and on the int8 matvecs.
Against the CPU path (`OXINFER_GPU_DECODE_CHECK=1`, 48 steps of the prose prompt): the 27B
UD-Q4_K_M's logits differ from the CPU's by a mean KL of 1.4e-4, and 1.3e-4 with
`OXINFER_CUDA_MVQ_REST=0` (the f32 matvecs of before); UD-Q3_K_XL's by 1.5e-4 and 1.1e-4; the
same top token on 48 of 48 steps and the same mean of a step's largest logit difference
(0.170 and 0.178) either way. The means are a few steps' (the largest step 2.4e-3 and 1.1e-3
on UD-Q4_K_M): the int8 matvecs are neither closer to the CPU's kernels than the f32 ones nor
measurably farther. `cargo test --lib cuda::` (48 tests) and the seven `tests/cuda_*.rs` (11
tests: the Inkling-2 rows, drafts and exact passes, MiniCPM, MTP, plain turns, Qwen4) pass on
the machine.

**Left.**

- *Qwen4-35B-A3B's rows* are what they were (18 to 20 / 24 / 34 / 54 ms a step): its formats
  had their sweeps already, and its added row is arithmetic spread over the step
  ([qwen4.md](qwen4.md#a-batched-step-per-op-and-as-a-graph-december-16-later): at 8 rows the
  dense sweeps over its three planes 25.4 ms against 17.8 for one row, the routed experts
  17.5 against 5.2, the Gated DeltaNet rules, attention and norms 13 more). An exact
  tensor-core sweep (per-block integers by `mma`, the floats added in the one-token order)
  was designed and not built: for one plane the dp4a sweep is already the read, so it could
  only take back the dense sweeps' 7.6 ms and part of the expert pairs' 8.6 at 8 rows, at most
  a fifth of that step.
- *Routed experts* in Q2_K, Q3_K, IQ4_NL or Q4_0 kept the f32 expert matvecs (`mvxq_kind`),
  not measured then: no file on the machine had such experts. They take the int8 ones since
  ([below](#routed-experts-in-q2_k-q3_k-iq4_nl-and-q4_0-december-17)).
- *With `gpu_exact`* (every matvec in floats) the formats with a lane per block of 32 are
  read once per token as before: their f32 sweep is no faster.
- *A prompt's prefix kept in a session* gives another reply than the whole prompt read at
  once (Llama-3.2-1B above; the prompt's passes round by what they read together). Not the
  rows, and not looked into further.
- *Not run:* a discrete card in that round (it was measured later the same day, and takes the
  int8 matvecs and their sweeps too:
  [the RTX 5080's rows](#cuda-on-a-discrete-card-1-2-4-and-8-requests-on-an-rtx-5080-december-17)),
  Gemma 4 26B-A4B and Qwen3-8B (not on the machine), sessions of
  thousands of tokens, more than 8 requests.

#### Which configurations put Qwen3.8-27B's rows at 15 to 22 tok/s (December 17)

Qwen3.8-27B had been seen at 15 to 22 tok/s for all its concurrent requests together on a DGX
Spark, against 86 for the figures above. Every switch that could account for it was run on
the same machine and build (`rows_bench`, 6 steps, `--profile ci`; ms a step turned into tok/s
of the rows together, at 1 / 2 / 4 / 8 rows):

| configuration | UD-Q4_K_M | UD-Q3_K_XL |
|---|---|---|
| default | 14.1 / 26.9 / 50.7 / **86.0** | 15.4 / 30.5 / 51.1 / **81.5** |
| `OXINFER_CUDA_GRAPH=0` (no graphs) | 14.0 / 26.4 / 49.0 / 85.4 | |
| `batch_fast=1` / `OXINFER_CUDA_MULTI_FAST=1` | 14.4 / 27.2 / 50.8 / 87.8 | |
| sessions of 2,000 tokens (`OXINFER_ROWS_CTX=2000`) | 14.1 / 25.7 / 46.8 / 76.5 | |
| `OXINFER_CUDA_MVQ_REST=0` (Q3_K, IQ3, IQ2, Q2_K on f32 matvecs) | 14.3 / 26.1 / 46.0 / 73.4 | 16.2 / 23.1 / 29.4 / 34.1 |
| `OXINFER_CUDA_MVQT_MORE=0` (no sweep for Q5_K, IQ4_XS and the rest) | 14.4 / 18.1 / 20.6 / **22.0** | 16.2 / 24.6 / 31.0 / 35.2 |
| `OXINFER_CUDA_MVQ_MORE=0` (Q5_K, IQ4_XS on f32 matvecs) | 13.2 / 16.7 / 19.4 / **20.9** | 16.1 / 23.2 / 29.0 / 32.7 |
| `OXINFER_CUDA_MVQT=0` (no sweeps at all) | 14.4 / 15.8 / 16.5 / **16.9** | |
| `OXINFER_CUDA_MVQ=0` (no int8 matvecs) | 13.2 / 14.4 / 15.4 / **15.8** | 15.7 / 17.5 / 18.6 / **19.2** |
| `gpu_exact=1` (`OXINFER_METAL_MMA=0`: every matvec in floats) | 13.2 / 14.5 / 15.4 / **15.8** | 15.7 / 17.1 / 18.3 / **19.1** |

So the band is a step whose matrices are read once per token, and nothing else gives it: not
the quantization (both files are at 81 to 86 by default, every format of theirs has a sweep),
not graphs, not the fast rows, not long sessions, not a tensor off the swept path (the trace of
a default 8-row step has no `matvec-ggml` launch left). Three ways to be there:

- a build from before this round's sweeps of Q5_K and IQ4_XS (67% of UD-Q4_K_M) with
  `batch_fast=0`: the 14.0 / 16.9 / 18.9 / 19.7 measured on December 16, which is where the
  figure came from;
- exact mode (`gpu_exact=1`, `--gpu-exact`): the int8 matvecs are off, so are their sweeps.
  An 8-row step is then 509 ms of which 495 ms are 378 f32 matvec launches
  (`OXINFER_CUDA_DECODE_TRACE=2`). The f32 sweep does not help (`OXINFER_CUDA_MVFT=1`: 13.1 /
  13.9 / 15.0 / 15.4, the formats with a lane per block of 32 are read once per token in it
  too). That is the documented price of exact mode, not a fault: the same mode decodes one
  request at 13.2 tok/s against 14.1;
- one of the switches above set in the environment of the server.

**More than 8 rows ran one by one.** One thing in the same band was a fault: a batched step of
more than 8 sessions (`max_batch` above 8, or a caller's own `forward_batch`) found no plan for
its rows and ran every session alone, so 16 rows cost 16 one-token steps: 1,157.8 ms a step,
13.8 tok/s in all, "0 of 18 steps as rows". Such a step is now split evenly into steps of at
most 8 rows (`qwen_batch.rs`, and `model_gpu.rs` for the Gemma family):

| rows | 8 | 9 | 12 | 16 |
|---|---|---|---|---|
| before, ms a step (tok/s) | 93.0 (86.0) | | | 1,157.8 (13.8) |
| after | 93.4 (85.7) | 160.6 (56.0) | 169.4 (70.8) | 184.6 (86.7) |

`ROWS_CHECK=1`, 6 steps: 0 of 96 tokens at 12 rows and 0 of 128 at 16 differ from their
one-token steps, largest logit difference 0. A ninth row is a second read of the weights, so 9
requests are slower in all than 8 (56 against 86): `max_batch=8` stays the default.

**The same through the server (December 18).** `oxinfer serve --parallel 24` with
Qwen3.8-27B UD-Q4_K_M on the same Spark, 9, 12, 16 and 24 streamed greedy requests at once (24
different essay prompts of about 32 tokens, 128 tokens each), each count on a server just
started so that every session holds nothing. With the default `max_batch` a step takes the 8
requests that have waited longest, so 9 or 24 requests run as steps of 8 in turn, each
request in 8 steps of 9 or of 24; nothing runs one request at a time:

| drafter (model options) | 9 at once: tok/s in all (each) | 12 | 16 | 24 | first token at 24 | alone |
|---|---|---|---|---|---|---|
| none (`draft=none,lookup=0,mtp=0`) | 65.4 (7.7 to 9.2) | 64.4 (5.6 to 6.7) | 67.7 (4.4 to 5.4) | 68.6 (3.0 to 3.6) | 0.44 to 9.78 s | 13.7 tok/s |
| prompt lookup (`lookup=1`) | 66.8 (7.8 to 9.2) | 65.5 (5.7 to 7.1) | 68.4 (4.5 to 5.4) | 68.6 (3.0 to 3.6) | 0.44 to 9.61 s | 13.6 to 13.7 |
| MTP (`mtp=1`, unsloth's `mtp-Qwen3.8-27B-Q4_0.gguf`) | 65.2 (7.6 to 9.5) | 65.5 (5.5 to 6.9) | 66.9 (4.3 to 5.4) | 67.4 (2.9 to 3.6) | 0.55 to 10.44 s | 23.4 to 25.8 |
| DSpark (`draft=RadixArk/Qwen3.8-27B-DSpark`) | 63.7 (7.5 to 9.3) | 62.9 (5.5 to 7.0) | 64.9 (4.3 to 5.4) | 64.0 (2.8 to 3.5) | 0.64 to 12.13 s | 17.4 to 19.4 |
| the defaults (no model option) | 66.2 (7.8 to 9.3) | 66.0 (5.8 to 6.9) | 68.5 (4.4 to 5.4) | 68.8 (3.0 to 3.6) | 0.44 to 9.54 s | |

- Of the batched steps of each run, 138 of 148 to 382 of 387 had 8 rows (the others are the
  first and last tokens' steps), at 98 to 100 ms a step. With a drafter the requests decode
  plainly as rows while another request decodes, as designed: a drafter serves the request
  that is alone.
- Every reply, 61 of 61 in each of the five configurations (and the lone requests of the
  MTP, DSpark and lookup servers), is the text the same prompt gets alone on the server
  without a drafter: the rows are the exact ones, the drafters' rounds too.
- The totals are 64 to 69 tok/s where `rows_bench` gives 86 because the runs include the 24
  prompts: a prompt of 32 tokens is one pass of 0.3 s on this model whatever its length
  (the weights are read once), prompts are read one after the other with a batched step of
  the running replies between two of them, and so the last of 24 requests has its first
  token after 9.5 to 12 s (0.44 s alone). On sessions that already held the same prompts
  (one token to read) the same runs give 78.6 / 75.5 / 79.6 / 80.1 tok/s in all and a last
  first token after 1.1 to 3.6 s. Reading the prompts of requests that arrive together as
  rows of one pass is not done; since later that day their last tokens are rows of one
  step and what they share is read once
  ([requests that come together](server.md#requests-that-come-together): 24 requests with
  one system prompt, the last first token after 6.8 s for 12.5, 61.5 tok/s in all for
  51.6).
- `max_batch=24` (one batched step for all, split into steps of 8 inside): 171 ms a step at
  9 requests, 179 ms at 12, 293 ms at 24; whole runs 46.0 / 61.1 / 71.5 tok/s in all (the
  first on fresh sessions, the other two on sessions that held their prompts), every reply
  the lone request's. No better than the default at any count: the default stays 8.
- Two requests on the MTP server are 25.2 tok/s in all (12.7 to 12.8 each), what one request
  alone gets from its MTP layer (23.4 to 25.8): two plain rows cost one pass of the weights
  as two drafted tokens do.

On the RTX 5080 (Qwen3.5-4B Q4_K_M, `--parallel 24`, sessions that held the prompts): 229
tok/s alone; 662 / 686 / 732 / 756 tok/s in all at 9 / 12 / 16 / 24 requests (74 to 83, 58 to
67, 47 to 50 and 33 to 35 each), first tokens after 0.01 to 0.43 s, 954 of 975 steps with 8
rows, every reply the lone request's; with no model option 673 / 701 / 677 / 631. Qwen4 and
Inkling-2 were not in the Spark's cache then: they follow.

**Qwen4 and Inkling-2 through the server, and the drafters past 8 rows on the RTX 5080
(December 18, later).** The same run with the files copied from the other Spark's cache:
24 different essay prompts, 128 tokens each, streamed and greedy, each count on a server
just started (`--parallel 24 --prompt-cache none`), with the prompts' last tokens as
rows ([requests that come together](server.md#requests-that-come-together)).
"Each" is a request's tokens a second from its first token to its last; "alone" is one
request on the same server, with and without its prompt's time. First tokens are min /
median / max.

DGX Spark, Qwen4-35B-A3B UD-Q4_K_M (unsloth GGUF, 35.2 GB of weights; prompts of 59 to 61
tokens: 16 tokens every conversation starts with, 67 ms, and the rest, 92 ms):

| drafter (model options) | 9 at once: tok/s in all (each) | 12 | 16 | 24 | first token at 24 | alone |
|---|---|---|---|---|---|---|
| none (`draft=none,lookup=0,mtp=0`) | 113.5 (13.3 to 15.7) | 109.6 (9.8 to 11.4) | 116.8 (7.7 to 9.2) | 114.3 (5.1 to 6.0) | 0.20 / 2.99 / 5.52 s | 51.5 (56.0) |
| MTP (`mtp=1`, the file's own layer) | 109.0 (12.5 to 15.8) | 105.8 (9.0 to 11.4) | 112.0 (7.4 to 9.2) | 108.9 (4.8 to 6.0) | 0.21 / 3.56 / 6.99 s | 55.2 (60.2) |

- 383 of 391 batched steps at 24 requests have 8 rows (379 of 388 with `mtp=1`), 56 to 58
  ms a step: 8 rows cost 3.2 lone steps.
- Every reply (62 in each configuration) is the text its prompt gets alone on the server
  without a drafter. With `mtp=1` the requests decode plainly as rows while another
  decodes, as Qwen3.8-27B's do; the MTP layer serves the request that is alone (60.2 tok/s
  for 56.0 on these essays).
- First tokens at 9 / 12 / 16: 0.19 / 1.11 / 2.04 s, 0.19 / 1.55 / 2.73 s, 0.19 / 2.03 /
  3.67 s without a drafter; 0.21 / 1.28 / 2.42 s, 0.21 / 1.83 / 3.27 s and 0.22 / 2.41 /
  4.44 s with `mtp=1`, whose prompts' last tokens are passes of their own.

DGX Spark, Inkling-2 Mini as released (thinkingmachines/Inkling-2-Mini, 20.2 GB, 18.3 GB of
weights on the device; prompts of 47 to 50 tokens: 12 tokens every conversation starts
with, 0.12 s, the rest, 0.20 s, and the last token, 0.03 s):

| drafter (model options) | 9 at once: tok/s in all (each) | 12 | 16 | 24 | first token at 24 | alone |
|---|---|---|---|---|---|---|
| none (`draft=none,lookup=0,mtp=0`) | 69.0 (8.1 to 10.8) | 69.3 (6.1 to 8.2) | 69.5 (4.8 to 6.2) | 69.7 (3.3 to 4.1) | 0.54 / 7.67 / 13.27 s | 29.8 (33.7) |
| MTP (`mtp=1`, the release's `mtp.safetensors`) | 68.1 (8.1 to 11.0) | 67.9 (6.2 to 8.3) | 67.9 (4.6 to 6.1) | 68.5 (3.1 to 4.1) | 0.57 / 8.59 / 13.81 s | 28.1 (31.7) |
| none, before the checkpoints' fix below | 44.8 (5.7 to 10.9) | 44.7 (4.0 to 8.2) | 45.1 (3.1 to 6.2) | 45.6 (2.1 to 4.1) | 1.63 / 21.75 / 36.60 s | 24.0 (34.0) |
| MTP, before | 39.0 (5.1 to 11.1) | 39.4 (3.6 to 8.4) | 39.6 (2.8 to 6.2) | 39.8 (1.8 to 4.1) | 2.00 / 27.22 / 46.13 s | 23.5 (31.8) |

- 376 of 392 batched steps at 24 requests have 8 rows (378 of 391 with `mtp=1`), 88 ms a
  step. Every reply, 62 of 62 in each configuration and build, is the text its prompt gets
  alone without a drafter, and the 24 lone replies of the two builds are the same files.
- **The first run found a second of each request spent on its checkpoints.** A lone request
  had its first token after 1.57 s where its three passes take 0.35 s. With
  `OXINFER_GPU_PLAN_DEBUG=1` (which now says what a session's buffers, a recorded pass and
  a checkpoint took): "a checkpoint at 12: 7.8 MB read from the device in 0.526 s", and
  0.532 s for the one at 33, the two a new prompt takes. A checkpoint of a session on the
  device was 656 transfers (the last rows of 48 slots' caches, three rows of each of their
  four convolution rings), each issued as the vector it fills was allocated. They now go
  through one buffer on the device and one transfer (`DevSess::copy_pieces`, a restore the
  same way): 0.009 to 0.014 s a checkpoint, a request of 30 prompt tokens and 4 of reply
  0.51 s for 1.57 on a new session and 0.34 s for 0.90 on a session that held its start.
  The same 656 transfers issued after every vector is there
  (`OXINFER_INKLING_CKPT_STAGE=0`) take 0.016 to 0.060 s.
- The first tokens that remain are the prompts read one after the other, 0.35 s each: on a
  device Inkling-2 keeps a pass of its own for a prompt's last token (its rows give no
  hidden states for the prompt's head) and its sessions have no snapshot to share.
- Alone, the MTP head gave these essays nothing (31.7 tok/s for 33.7).

RTX 5080 (16 GB, 1.9 GB of it another process's), the same 24 essays (prompts of 47 to 50
tokens), `--profile ci`:

| model, drafter (model options) | 9 at once: tok/s in all (each) | 12 | 16 | 24 | first token at 24 | alone |
|---|---|---|---|---|---|---|
| Qwen/Qwen3.5-4B (`quant=q4`), none (`draft=none,lookup=0,mtp=0`) | 420.3 (51.5 to 57.4) | 422.6 (36.6 to 47.8) | 430.5 (28.8 to 33.7) | 433.3 (19.5 to 22.7) | 0.05 / 0.77 / 1.44 s | 176.4 (190.2) |
| Qwen/Qwen3.5-4B, MTP (`mtp=1`, the release's `mtp.*`) | 403.0 (49.1 to 60.4) | 402.8 (36.1 to 45.4) | 411.1 (27.5 to 33.4) | 416.6 (18.8 to 22.8) | 0.06 / 0.95 / 1.78 s | 177.1 (192.2) |
| Inkling-2-Mini UD-IQ2_XXS (unsloth GGUF, 8.5 GB), none | 174.9 (21.5 to 28.4) | 173.6 (16.3 to 21.4) | 165.4 (14.0 to 49.0) | 167.7 (11.2 to 22.8) | 0.43 / 8.55 / 12.55 s | 93.7 (112.7) |
| Inkling-2-Mini, DSpark (`draft=dspark-Inkling-2-Mini-Q8_0.gguf`) | 169.8 (21.4 to 29.7) | 170.2 (15.4 to 22.0) | 162.2 (13.8 to 46.8) | 164.9 (11.4 to 22.6) | 0.46 / 8.65 / 13.01 s | 82.2 (95.5) |

- Past 8 requests the steps are steps of 8 rows with either drafter: 382 of 391 at 24
  requests for Qwen3.5-4B without a drafter and 379 of 389 with `mtp=1`; 367 of 394 for
  Inkling-2 Mini and 374 of 396 with its DSpark draft. No request ran on the host
  (`host_fallbacks` 0).
- Every reply, 62 of 62 in each of the four configurations, is the text its prompt gets
  alone on the server without a drafter.
- With a drafter the totals are 2 to 5% under the plain server's and the first tokens a
  little later (Qwen3.5-4B at 24: 0.95 s in the middle for 0.77): the requests decode
  plainly as rows either way, and a decoder with a drafter reads its prompt's last token as
  a pass of its own where the plain one's is a row. Alone, the MTP layer gave these essays
  nothing on this card (192.2 tok/s for 190.2) and the DSpark draft cost Inkling-2 Mini 15%
  (95.5 for 112.7).
- Inkling-2 Mini's sessions live on the card, which holds 12 of them beside the weights
  (the run of 16 ends with 109 steps of 4 rows): from the 13th on a request waits for a
  place, so the first tokens at 16 and 24 requests are those of a second round (0.43 /
  2.51 / 9.78 s at 16; 0.42 / 1.78 / 2.80 s at 12, 0.43 / 1.32 / 2.07 s at 9).

#### Routed experts in Q2_K, Q3_K, IQ4_NL and Q4_0 (December 17)

The four formats whose dense matrices moved to the int8 matvec in the round above still ran
their routed experts in floats (`mvx_K`, `mvxs_K`, and `mvxg_K` over a step of several
tokens): the gate / up pairs and the down sums of the few experts a token is routed to. `MQ`
reads the four as int8 since that round, so the experts' int8 kernels (`mvxq_K`, `mvxsq_K`;
with planes `mvxqp_K`, `mvxsqp_K`) take them now, as they took every other quantized format:
x and the activations rounded to int8 per block of 32, the stored integers against them, a
grid row per token of a step. `OXINFER_CUDA_MVXQ_REST=0` keeps the four in floats
(`OXINFER_CUDA_MVXQ=0` every format).

No published Qwen4 file with such experts was on the machine (unsloth's UD-Q4_K_M has them
in Q4_K, Q5_K, Q6_K and IQ4_XS), so the 123 expert tensors of UD-Q4_K_M were requantized
with the crate's own quantizer (`ggml_quant::quantize_row`, no importance matrix; the rest of
the file as it is) into three files: every expert in Q3_K, the gate / up in IQ4_NL with the
down in Q4_0, and every expert in Q2_K. They measure the kernels, not a quantization anyone
ships. One DGX Spark, `rows_bench`, 24 steps, ms a step at 1 / 2 / 4 / 8 rows, the same
build with the switch and without, one after the other per file:

| experts | in floats | on int8 |
|---|---|---|
| Q3_K | 18.4 / 25.0 / 36.1 / 57.6 | **17.5 / 22.7 / 32.0 / 50.7** |
| IQ4_NL gate / up, Q4_0 down | 18.2 / 23.6 / 33.0 / 50.9 | **17.4 / 22.3 / 30.9 / 50.4** |
| Q2_K | 17.0 / 21.9 / 30.0 / 47.1 | **16.8 / 21.3 / 28.9 / 45.6** |

(The build before the change against the one after, a round earlier: 18.9 / 24.6 / 38.0 /
59.9 -> 17.5 / 22.5 / 31.9 / 50.8, 19.2 / 23.0 / 34.8 / 53.5 -> 16.7 / 22.3 / 31.1 / 49.2 and
17.0 / 21.4 / 30.3 / 49.6 -> 16.9 / 21.3 / 29.0 / 45.7.) One row gains 1 to 5%, eight rows 1
to 12%: Q3_K the most (its float kernel decodes two bit planes and a scale per 16 for every
lane), Q2_K the least. `ROWS_CHECK=1`, 12 steps at 2, 4 and 8 rows: 0 of 196 rows differ from
their one-token steps on each of the three files, and the largest difference of a logit is 0.
That was so before the change too (`mvxg_K` gave each token its one-token sums in floats):
the rows were exact already, they are now on the same kernels as the dense matrices and a
little faster. `cuda::tests::ggml_experts_match_definition` runs four more pairs of formats
on the int8 plans (Q3_K / Q2_K, Q2_K / Q3_K with fused gate / up rows, IQ4_NL / Q4_0, Q4_0 /
IQ4_NL fused): the single-token plan within 3e-2 of the largest output of the definition in
f64 with one plane and 1e-4 with three, a step of 8 tokens the one-token steps' bits; with
the eight `cuda::tests::ggml_*` tests it passes on the machine.

A published file with such experts is ggml-org's Gemma 4 26B-A4B Q4_0 (every matrix in
Q4_0, the experts' gate / up and down among them). Decoding alone, `parity_bench ... pp=64
tg=128 reps=3 device=cuda lookup=0 draft=none mtp=0`, two rounds in turn with the switch and
without: 67.8 and 68.1 tok/s with the experts in floats, **72.6 and 72.5** on int8 (7% more;
the prompt is not concerned, 691 to 704 tok/s at 64 tokens either way). Its steps of several
rows were not measured (`rows_bench` loads the Qwen and Llama families).

#### The FLUX kernels' GELU (December 17)

`fx_gelu` in `cuda_flux.cu` (the MLP's activation of FLUX.1, Chroma, Qwen-Image and SD3
passes on CUDA) still computed the tanh GELU as `0.5 a (1 + tanhf(t))`, the form the language
models' kernels left on December 16: the sum cancels for negative gates, on a `tanhf` that
the kernels' `--use_fast_math` makes the hardware's approximation. It is `a / (1 + exp(-2
t))` now, the CPU's form (`kernels::gelu_tanh`). On a DGX Spark, the new
`cuda::flux::tests::gelu_matches_definition` (the kernel over gates of -8 to 8 against the
function in f64, value by value): a value's largest relative difference was 1.0 (a far
negative gate's value was lost whole; those values are small, which is why a whole pass
stayed inside its bound) and is 8.2e-6, 6.9e-6 from the CPU's. The passes with
exact operands (`InputPrecision::Split`) are 1.7e-7 to 2.0e-7 in relative L2 from their
definition where they were 1.0e-6 to 1.2e-6 (FLUX double and single blocks with and without
a mask, Qwen-Image's variant, SD3), the level of the SwiGLU passes, which never took the
kernel (1.9e-7 before and after); the tests' bound for them goes from 2e-5 to 6e-7. The
passes with f16 operands keep 2.5e-4 to 3.2e-4, f16's own rounding. No image was generated
for this: the measurements are the five `cuda::flux::tests`. Metal's kernels have the old
form with a `precise::tanh` (not the fast one) and were not touched.

#### The precise prompt on CUDA, model by model (December 17)

What the prompt kernels that give the CPU's text cost on a DGX Spark, and what was done with
each (the measurements are in the models' pages):

| model | the precise prompt costs | by default |
|---|---|---|
| Gemma 4 26B-A4B Q4_0 ([gemma-4-26b.md](gemma-4-26b.md#cuda-what-the-precise-prompt-costs-by-length-december-17)) | 32% of the prompt speed at 100 tokens, 23% at 1,000, 18% at 2,000, 13% at 4,000, 8 to 12% at 8,000 | fast, as before: a pass is at most 2,048 tokens, and a rule on the prompt's length would make a reply depend on what its session held. `--prefill-gemm exact` (10 of 10 short texts the CPU's against 4) |
| Qwen4-35B-A3B UD-Q4_K_M ([qwen4.md](qwen4.md#cuda-in-the-cpus-planes-december-16)) | 45% at 100 tokens, 40% at 1,000, 39% at 8,000 | fast, as before. The decode steps' int8 sweeps as a prompt kernel: 157 tok/s against the precise prompt's 1315 |
| Inkling-2 Mini AD-Q4_K ([inkling.md](inkling.md)) | 17% at 100 tokens, 20% at 1,000, 19% at 8,000 | exact, as before (17 of 17 texts the CPU's against 3 with `gpu_exact=0`) |
| DeepSeek V4.1 UD-IQ1_S, passes under 1,536 tokens ([deepseek-v4.md](deepseek-v4.md#cuda-passes-under-1536-tokens-which-of-the-cpus-products-december-17)) | nothing for the attention's output projection; with exact experts a prompt 60% longer at 57 tokens, 27% at 634, 19% at 809, 14% at 999, 2% at 1,302 | the projection exact at every length and all exact from 1,024 tokens (both new); `--prefill-gemm exact` below |

#### What a prompt keeps of its session (December 17)

The 0 of 8 of Llama-3.2-1B above, taken apart on the same machine. `examples/prefix_check`
feeds one prompt to a session that held nothing, to the session that then holds it (the
request sent again), and to sessions that read its first K tokens followed by others, and
compares 64 greedy tokens and the bits of each step's 20 largest log-probabilities.
Llama-3.2-1B Q4_K_M, 78 tokens of prose, before:

| the session held | CUDA (GB10): kept, tokens the same, largest difference at the first step | CPU (the Spark's) |
|---|---|---|
| the prompt (its last token read again) | 77, 64 of 64, 0.16 | 77, 64 of 64, 0.13 |
| its first 1 or 8 tokens | 1 / 8, the same bits | the same bits |
| its first 31 | 31, 20 of 64, 0.21 | the same bits |
| 32, 33, 39, 45 | 64, 64, 16 and 64 of 64, 0.15 to 0.19 | the same bits |
| 76 (two tokens read) | 76, 16 of 64, 0.08 | 76, 17 of 64, 0.14 |

(No step has the fresh session's bits where a difference is given. At 600 tokens on CUDA every
session that kept something differs: 16 of 64 tokens after the first 1 or 598, the others the
same tokens with other bits.) Three things differ, none of them the batching:

- **The last token read again.** A session that holds the whole prompt reads its last token
  once more for the logits, as a one-token step: the decoding kernels (int8 activations per
  block of 32 against the stored weights, one token), where the prompt's pass computed that
  position with the prompt's GEMM. On every device: 0.13 on the CPU with the default prompt
  GEMM and 0.08 with `--prefill-gemm exact`, 0.16 on CUDA, 0.09 with
  `OXINFER_CUDA_GEMM_I8=0`, and 6.7e-6 with `gpu_exact=1` (the exact prompt plan against the
  one-token step: other bits still).
- **A short pass.** On the CPU a pass of fewer than 8 tokens runs on the decoding kernels (the
  two tokens after the first 76, and the 0.14); passes of 33 to 77 tokens have the bits of the
  whole prompt's pass at the same positions.
- **CUDA's int8 prompt GEMM by the rows of a step.** `gemmq_K` takes its tile from the step's
  rows (64 x 128 over groups of 8 steps up to 64 rows, 128 x 128 or 256 x 128 past that) and
  shares the tiles' steps among the blocks by stream-K, the parts of a tile added in the
  blocks' order: the same sums in another association. With one tile forced
  (`OXINFER_CUDA_GEMMQ_TILE=128x128` or `256x128`) every pass of the 78-token prompt has the
  whole pass's bits, down to two rows; with `64x128g` none has; with the f16 GEMM
  (`OXINFER_CUDA_GEMM_I8=0`, `--prefill-gemm exact`) or the exact plan (`gpu_exact=1`) all
  have at this length. So a suffix of 47 tokens read alone (the timed requests above) is not
  the 47 last rows of a pass of 78.
- **A reply's tokens** are the decoding kernels' too: a next turn that kept its conversation's
  cache kept entries a session reading the conversation as a prompt does not compute. (What
  [server.md](server.md#concurrent-requests) listed for a model with a draft
  or an MTP head holds for every model.)

**What changed** (`prompt_reuse=exact`, the default; engine / per-model server key, `any`
gives the behaviour of before). Rather than make every kernel of every backend give a row the
same bits in every pass (the grouped GEMMs of the routed models take their tiles from the
tokens each expert gets), the passes over a prompt follow from the prompt alone, and a session
keeps only what such passes computed:

- A prompt is cut (`generate::prompt_cuts_at`) after the head its conversations share (the
  chat template's start, the system prompt and the tools), after each earlier turn's prompt
  less its last token (found by rendering the conversation up to each reply: the latest two
  for a next turn, all of them when a conversation is read from its start), and before its own
  last token, which is always a one-token step. Sessions with checkpoints (Inkling-2,
  DeepSeek V4 / V4.1, Qwen3.5 / 3.6 / 3.8) were cut at the first and the last already; now
  every session of the families the engine feeds in parts is (Gemma, Llama and the other
  models on the Qwen path, Qwen4 among them: its sessions take checkpoints too, below), and
  the command line's own loops with them.
- A session remembers where the passes behind its entries ended (`Engine::passes`), and so
  does a snapshot of the prompt cache (its footer's `passes`). A prompt keeps a session's or a
  snapshot's entries up to the last of those ends that is one of its own cuts, after the same
  cut as in the prompt. Entries a reply's steps computed are never kept: the next turn reads
  the reply again, as a prompt.
- Not changed then: `Engine::send` (the engine's own conversation going on) still fed what
  follows after the whole cache; the families the engine did not feed in parts (Mistral,
  Kimi, Nemotron, LongCat, Ripple, Raon) and the Qwen sessions that go back neither to any
  position nor to a checkpoint (Qwen4's with n-gram and indexer state, an MTP head's without
  recurrent layers) kept what they kept before. `send` and those families follow the rule
  since, and Qwen4's sessions take checkpoints ([the second](#the-second-round-chunks-other-requests-other-families-december-17)
  and [the third
  round](#the-third-round-sessions-that-could-not-go-back-send-chunk-ends-december-17)).

**After.** `prefix_check` on the same machine: every line has the fresh session's bits (64
of 64 steps, the 20 largest log-probabilities of each), on CUDA at 78, 600 and 2500 tokens
and on the CPU at 78 and 600. A raw prompt keeps a session's cache only when it is the same
prompt, so the sessions that read its first K tokens keep nothing there; a conversation
keeps up to its cuts (tests `engine::tests::a_reply_does_not_depend_on_what_its_session_held`:
on a tiny Qwen3, a tiny Llama, a tiny Qwen3.5 and a tiny Qwen4, the bits of the 64 largest
log-probabilities of 12 steps after the same request, another question, a question that
starts as this one, another system prompt, a raw prompt of its first 5 to all but 2 tokens,
and of a second and a third turn against the conversation read from its start;
`a_reply_does_not_depend_on_the_snapshot_it_starts_from`: the same from the prompt cache;
`tests/server.rs` `chats_on_used_sessions_match_alone`).

Through the server on the Spark (`serve --parallel 8 --prompt-cache none --learn-dir none
--preload`, `device=cuda`, greedy, streamed; a system prompt and eight questions of 74 to 100
prompt tokens). "Alone" is each request first on a server of its own. Then one server reads
eight other questions at once (every session has served a request), the eight at once, the
eight again one by one, a next turn of the first two (the reply sent back, 32 tokens asked)
and three new questions. Replies equal to the ones alone, the tokens kept, and the time to
the first token (the machine was building at the same time: the times of a row differ by a
few ms from run to run):

| | 8 at once on used sessions | the 8 again | a next turn (2) | a new question on a used session |
|---|---|---|---|---|
| Llama-3.2-1B Q4_K_M, before | 0 of 8 (46 kept), 1180 tok/s in all | 0 of 8 (all but the last token), 5.5 ms | 1 of 2 (374 of 392, 314 of 331 kept), 9.2 to 9.7 ms | 46 of 82 to 89 kept, 9.1 to 9.2 ms |
| after | **8 of 8** (44 kept), 1178 tok/s | **8 of 8**, 5.3 ms | **2 of 2** (74 of 361, 85 of 403), 26 to 28 ms | 44 kept, 12.5 to 12.9 ms |
| Qwen3.5-0.8B bf16 (checkpoints), before | 8 of 8 (22 kept), 606 tok/s | 8 of 8, 10.1 ms | 2 of 2 (356 of 378, 367 of 389: the whole cache), 28 to 32 ms | 22 of 65 to 72 kept, 28 to 40 ms |
| after | 8 of 8 (22 kept), 599 tok/s | 8 of 8, 10.3 ms | 2 of 2 (56 of 378, 67 of 389), 44 to 48 ms | 22 kept, 31 to 44 ms |
| Inkling-2-Mini UD-IQ3_XXS (checkpoints; 100 tokens), before | 8 of 8 (29 kept) | 8 of 8, 73 ms | 2 of 2 (55 of 168, 67 of 180), 1.08 to 1.16 s | 29 of 64 to 71 kept, 0.29 to 0.87 s |
| after | 8 of 8 (29 kept) | 8 of 8, 74 ms | 2 of 2 (55 of 168, 67 of 180), 1.01 to 1.07 s | 29 kept, 0.29 to 0.83 s |
| Qwen4-35B-A3B UD-Q4_K_M (`mtp=0`; 200 tokens, 92 to 96 prompt tokens; [below](#qwen4-sessions-go-back-to-checkpoints-december-17)), before | 8 of 8 (0 kept), 129.8 tok/s | 8 of 8 (0 kept), 142 to 156 ms | 1 of 2 (293 of 323, 292 of 322: the whole cache), 392 ms and 1.28 s | 0 of 90 to 92 kept, 139 to 143 ms |
| after | 8 of 8 (45 kept), 131.2 tok/s | 8 of 8 (all but the last token), 24 to 36 ms | **2 of 2** (93 of 323, 92 of 322), 184 to 185 ms | 45 kept, 118 to 123 ms |

Llama's 0 of 8 are 8 of 8, at once and one by one, at the same rate in all. What it costs is
on the prompt's side. A new conversation on a used session reads from the head it shares (44
tokens: the template's start and the system prompt, two fewer than the tokens the two prompts
happened to share) and ends on a one-token step: 3.5 ms more on Llama-3.2-1B (a step is 4 ms;
`prefix_check`, raw prompts on a fresh session: 78 tokens in 14.7 ms against 11.5, 600 in 40.9
against 37.5, so 28% of a short prompt's time and 9% at 600 tokens; `prompt_cut_min=128`
reads a prompt under 128 tokens whole, 11.7 ms, and keeps nothing of it:
[below](#a-minimum-before-a-prompts-first-cut-december-17)). A next turn reads the
last reply again, 300 tokens here: 17 ms more on Llama-3.2-1B and on Qwen3.5-0.8B, where the
reply took 1.2 s and 2.2 s to write. Qwen3.5's sessions read their prompts in these passes
before; what changed for them is the next turn, which kept the whole cache when the reply
came back as the model wrote it (and 2 of 2 were the replies alone here all the same). Inkling-2's
replies lose their thinking when they come back, so its next turns read them again before
too: nothing changed for it (a routed model whose sessions keep checkpoints).

**Not covered, and what is left.**

- A Qwen model with an MTP head and no recurrent layers: its session goes back neither to
  any position nor to a checkpoint, keeps nothing of another request and the whole cache of
  its own conversation going on, as before. The same for the families the engine does not
  feed in parts, and for `Engine::send`. (Qwen4's sessions were in this list until they took
  checkpoints: [below](#qwen4-sessions-go-back-to-checkpoints-december-17).)
- A raw completion that grows (a text read again with more at its end) kept nothing, where
  it had kept the shared prefix: its only cut was before its last token. Done since: its
  passes end every prefill chunk, and it keeps the chunks ([the second
  round](#the-second-round-chunks-other-requests-other-families-december-17)).
- A prompt read while other requests decode was said here to be read in chunks of 512: it is
  only with `decode_chunk=512`, which is not the default (0: the model's chunk, beside other
  requests as alone). With it the passes did differ, and so did the replies; they no longer
  do (the second round).
- The kernels themselves were not changed: CUDA's int8 prompt GEMM still rounds by the rows
  of a step, the last position of a prompt and a short pass are still other kernels than a
  long pass. The engine no longer compares the two.
- Metal and a discrete CUDA card were not run: the rule is the engine's (the passes follow
  from the prompt and nothing else is kept), and the tiny models' tests ran on the CPU
  (the tiny Qwen4's also on CUDA and on Metal, below).

#### Qwen4 sessions go back to checkpoints (December 17)

A Qwen4 session (Qwen4-35B-A3B and the other models on the `qwen4exp` graph) has state that
is not cut back: the Gated DeltaNet layers' recurrent and convolution states and the n-gram
block's convolution state. It took a checkpoint only where a reply decoded beside other
requests started, its prompts were read in one pass, and `prompt_reuse=exact` left it out: a
request kept nothing of another one (not the system prompt, however long) and a conversation
kept its whole cache, reply included. Its sessions now take the checkpoints Qwen3.5's take
(`QwenSession::checkpoint`: the recurrent states and the n-gram conv state, 66.2 MB for
Qwen4-35B-A3B; the KV caches, the indexer's keys and the n-gram contexts keep every position
and are cut back), its prompts are read in the passes above, and what a prompt keeps of a
session is what a session that held nothing computes.

Qwen4-35B-A3B UD-Q4_K_M, CUDA on a DGX Spark, through the server as above (`serve --parallel
8 --prompt-cache none --learn-dir none --preload`, `device=cuda`, greedy, streamed; a system
prompt and eight questions of 92 to 96 prompt tokens, 200 tokens each; "alone" is each
request, and each next turn's conversation, first on a server of its own). Replies equal to
the ones alone, the tokens kept and the time to the first token:

| | before | after |
|---|---|---|
| 8 at once on sessions that served 8 other questions | 8 of 8 (0 kept), 129.8 tok/s in all | 8 of 8 (45 kept: the template's start and the system prompt), 131.2 tok/s |
| the 8 again, one by one | 8 of 8 (0 kept), 142 to 156 ms | 8 of 8 (all but the last token kept), 24 to 36 ms |
| a next turn (2; the reply sent back, 32 tokens asked) | 1 of 2 (293 of 323, 292 of 322 kept), 392 ms and 1.28 s | **2 of 2** (93 of 323, 92 of 322), 184 to 185 ms |
| the same right after the 8 were decoded at once on a new server | 1 of 2, 386 and 406 ms | **2 of 2**, 181 and 185 ms |
| a new question after the same system prompt | 0 of 90 to 92 kept, 139 to 143 ms | 45 kept, 118 to 123 ms |
| another question after a system prompt of 3663 tokens | 0 of 3709 kept, 1.62 s | 3663 kept, 134 ms |
| that system prompt read for the first time | 1.72 s | 1.74 s |
| a new conversation with a system prompt of its own (9; 82 to 85 tokens, nothing to keep) | 135 to 147 ms | 211 to 237 ms |
| turns 2, 3 and 4 of one conversation (each reply sent back as the model wrote it) | 293 of 323, 366 of 395, 443 of 472 kept, 398 to 407 ms | 93 of 323, 322 of 413, 412 of 497 kept, 184, 139 and 135 ms |
| with `mtp=1`: 8 at once on used sessions | 8 of 8, 110.1 tok/s (one run) | 8 of 8, 129.7 tok/s (127.6 to 129.9 in three runs) |
| with `mtp=1`: a next turn (6) | 1 of 6, 400 to 435 ms | **6 of 6**, 215 to 242 ms |
| with `mtp=1`: the same right after the 8 were decoded at once | 2 of 6, 196 to 225 ms | **6 of 6**, 219 to 250 ms |

The next turns are the replies of a server that reads the conversation first, with and
without the MTP head, after a reply decoded alone and after one decoded beside seven others
(with `mtp=1` that reply is decoded with plain batched steps from a checkpoint of its start,
and the next prompt used to run its tokens again from there for the layer's rows: a prompt
pass over the reply alone, which no session reading the conversation runs; now the session
goes back to the turn's prompt less its last token and reads the reply with the new message,
as a session that held nothing does). They are also faster than before, though they read
the reply again: before, a next turn read the 29 or 30 new tokens after the whole cache, a
pass under the 32 tokens the device's prompt plan takes, so on the host (13 ms a token); now
it reads 230 tokens on the device. `prompt_reuse=any` keeps the whole cache as before and
that short pass with it: turns 2 to 4 after 434, 397 and 397 ms.

What it costs is the first prompt of a conversation whose head the session does not hold:
two prompt passes (the head, then the rest) and a one-token step where one pass read the
whole prompt, 211 to 237 ms against 135 to 147 for 82 to 85 tokens. A short prompt pass of
this model costs nearly what a longer one does (a pass of 38 tokens takes 92 ms, of 83
tokens 109, of 231 tokens 170: `prefix_check` on the build before; of the 90 ms of a
46-token pass on the device the routed experts take 42 and the other matvecs 38), so the
head's pass comes on top of the prompt's. With the head on the session (every
conversation after the first with a system prompt) a new question is read sooner than before
(118 to 123 ms against 139 to 143), and a long head is read once instead of every time
(134 ms against 1.62 s after 3663 tokens). Raw prompts on a fresh session (`prefix_check`,
one pass before, a pass and the last token's step now): 78 tokens 106 -> 127 ms, 600 tokens
300 -> 318 ms, 2500 tokens 1.14 -> 1.17 s; the same prompt again 21 to 23 ms (the whole
prompt read again before). Every line of `prefix_check` has the fresh session's bits (64
of 64 steps, the 20 largest log-probabilities of each) at 78, 600 and 2500 tokens, and at
600 with `mtp=1`.

**Memory.** A checkpoint is 66.2 MB (the 30 Gated DeltaNet layers' states and the n-gram
conv state), a session keeps two (`prompt_checkpoints`; the head's and the last prompt's),
and three while a reply is decoded beside others with `mtp=1`. The server's anonymous memory
after the same 21 requests on 8 sessions: 2.76 GB before, 3.71 GB after, 2.76 GB with
`prompt_checkpoints=0` (which keeps nothing of a session: turns 2 to 4 are then read from
the start, 385 to 595 ms). A checkpoint is one allocation: as a vector per state (2 MB
each) the allocator kept the freed ones and the same requests left 4.76 GB. Its states are
copied in parallel: a prompt's two checkpoints cost it 17 to 46 ms copied one state after
the other (228 to 281 ms for the new conversation above), under 10 ms now.

**Tests.** `engine::tests::a_reply_does_not_depend_on_what_its_session_held` runs the tiny
Qwen4 plain, with its MTP layer and with a loop adapter on the CPU;
`tests/gpu_qwen4_reuse.rs` the same requests on CUDA (the Spark) and on Metal (an M3 Ultra),
prompts read in chunks of 48 and of 1024, plain and with MTP, and four conversations decoded
together whose next turns follow one by one: the bits of the 64 largest log-probabilities of
12 steps are those of a session that held nothing; `tests/server.rs`
`qwen4_chats_on_used_sessions_match_alone` through the server with `mtp=0` and `mtp=1`.

**Left.** The cut after the head costs a conversation's first prompt a pass on this model
when the head is short (about 85 ms here): a head not worth a pass of its own could stay with the
rest, which would change the cuts of every family; an option since, off by default for what it
costs the requests after the first ([below](#a-minimum-before-a-prompts-first-cut-december-17)). A prompt pass under 32 tokens
ran on the host for Qwen4 (0.4 s for 29 tokens), and a short message after a short reply
took that path: on the device since ([below](#qwen4-prompt-passes-under-32-tokens-december-17)).
A discrete CUDA card was not run with the real model (the tiny model's
batched steps keep their states on the card in `tests/cuda_states_kept.rs`; that test ran on
the Spark, whose memory is unified).

##### The second round: chunks, other requests, other families (December 17)

What the first round left open, on the same DGX Spark (`device=cuda` unless said; master
`57ec2445` is "before").

**A prompt beside other requests.** `contend.py`-style check: a server with `parallel=2`, six
prompts of 577 to 2813 tokens, each sent alone and then while another request decodes a long
reply; the reply's text and the first step's log-probabilities compared.

| | before: text, log-probabilities | after |
|---|---|---|
| Llama-3.2-1B Q4_K_M, CUDA, default | 6 of 6, 6 of 6 | 6 of 6, 6 of 6 |
| Llama-3.2-1B Q4_K_M, CUDA, `decode_chunk=512` | 3 of 6, 0 of 6 (up to 0.16) | 6 of 6, 6 of 6 |
| Qwen3.5-0.8B, CUDA, `decode_chunk=512` | 6 of 6, 0 of 6 (2e-3 to 5e-3) | 6 of 6, 6 of 6 |
| Llama-3.2-1B Q4_K_M, CPU, default and `decode_chunk=512` | 6 of 6, 6 of 6 | not run again |

So by default a prompt was already read in the same passes beside other requests as alone
(`decode_chunk` is 0: the text above that said 512 was wrong). With `decode_chunk=N` it was
not: the cap applied only while another request decoded. It now applies always
(`batch::Group::prompt_chunk`), so the passes are the prompt's and the option's alone; the
cost is that a server with `decode_chunk` set reads a prompt in those smaller chunks when it
is alone too, and nothing for the others. (The CPU's replies were the same before: its prompt
kernels give a row the same bits in a pass of 512 as in a longer one.) Test
`engine::pool_slots::tests::a_reply_does_not_depend_on_the_other_requests` (a pool of two, a
tiny model, a prompt past the cap read while the other slot counts as decoding) fails on the
rule of before.

**One rule for the passes.** A pass ends at a message cut or `prefill_chunk` tokens after the
last cut (`generate::pass_ends`; a run of an image's soft tokens is not split where the model
needs it whole). The same list is what a session records, what a snapshot's footer holds,
and what a new prompt is compared with: every pass end up to the place kept, not the last two
(a snapshot read with another chunk had its last ends right and an earlier one wrong: test
`a_snapshot_read_in_other_passes_is_not_kept`).

**A raw completion that grows** keeps the chunks it shares with its session
(`a_raw_prompt_that_grows_keeps_its_chunks`: every reply bit for bit the fresh engine's).

Llama-3.2-1B Q4_K_M on CUDA (chunks of 2048 there), `/v1/completions`, one text sent seven
times, each time longer, 32 tokens of reply each; the same seven prompts each on a server
just started for the comparison:

| prompt | before: kept, time | after: kept, time | a fresh server |
|---|---|---|---|
| 350 tokens | 0, 0.14 s | 0, 0.12 s | 0.13 s |
| 1050 | 0, 0.16 s | 0, 0.15 s | 0.15 s |
| 2284 | 0, 0.23 s | 0, 0.22 s | 0.22 s |
| 2783 | 0, 0.26 s | 2048, 0.14 s | 0.25 s |
| 3784 | 0, 0.33 s | 2048, 0.20 s | 0.32 s |
| 3785 | 0, 0.32 s | 2048, 0.20 s | 0.32 s |
| 4909 | 0, 0.40 s | 2048, 0.35 s | 0.40 s |

7 of 7 replies the fresh server's, before and after. A prompt under one chunk keeps nothing,
and a session that was never read past a chunk's end has only the ends before it (the 4909
tokens keep 2048: the session before held 3785, no 4096).

**A next turn finds its cuts without rendering each turn.** A session and a snapshot keep, for
each cut, a hash of what was rendered to find it (`pass_keys`); a next turn whose earlier
messages hash the same takes the positions (`a_next_turn_does_not_render_the_turns_before`).

**Other families.** Mistral, LongCat, Ripple and Amazon Ergo sessions go back to any position
and follow the rule (Ripple in the engine test on its tiny fixture; LongCat, Ergo and Ripple
module tests compare a cut-back session bit for bit with one that never held the rest;
Mistral has no tiny fixture and was not run). `Engine::send` on DeepSeek's format, which
renders the conversation whole, follows it too. Kimi and Raon keep a recurrent state per
layer that goes back only inside the last pass, Nemotron's Mamba states do not go back: they
kept nothing of another prompt and all of their own conversation, as before (checkpoints
since: the third round).

**What a next turn costs on a larger model.** Qwen3.8-27B (UD-Q4_K_M GGUF), CUDA on the
Spark, `think=0`, one request at a time, no prompt cache on disk; a first turn whose reply is
cut at 300 or 2000 tokens, then the next turn (a short user message, a reply of 300 tokens).
Two runs each, both given.

| reply before | `prompt_reuse` | next turn keeps | first token | whole next turn |
|---|---|---|---|---|
| 300 tokens | `exact` | 70 of 397 | 0.63 s, 0.62 s | 5.03 s, 5.04 s |
| 300 tokens | `any` | 370 of 397 | 0.24 s, 0.21 s | 4.67 s, 4.68 s |
| 2000 tokens | `exact` | 71 of 2098 | 2.56 s, 2.53 s | 25.03 s, 24.53 s |
| 2000 tokens | `any` | 2071 of 2098 | 0.24 s, 0.23 s | 21.65 s, 21.75 s |

The last reply is read again as a prompt: 0.4 s after 300 tokens (the next turn 8% longer),
2.3 s after 2000 (13% and 16% longer in the two runs, 14% over both; the turn that wrote
those 2000 tokens took 138 s, against which it is under 2%). It is paid once per reply: the
same next turn sent again keeps all but its last token under both settings (0.08 to 0.09 s
to the first token). Against a next turn with a short reply the share is larger: the 2.3 s
do not depend on it. `prompt_reuse=any` on the model gives the time back and the dependence
on the session with it.

Left then: `Engine::send` on the formats that append a turn to the context; a session with
checkpoints keeps no chunk end of a raw prompt (both done in [the third
round](#the-third-round-sessions-that-could-not-go-back-send-chunk-ends-december-17)); the
discrete card and Metal were not run for this round.

##### The third round: sessions that could not go back, send, chunk ends (December 17)

What the second round left open. Tiny models on the CPU for the rule (lib tests on the
DGX Spark: 1082 passed with `--skip cuda:: --skip vulkan::`; a Vulkan test did not end there
in 12 minutes, which was not looked into: those tests run none of this code), Llama-3.2-1B
Q4_K_M through
`serve` there for the measurements.

**Kimi, Raon, Nemotron.** A Kimi or Raon session's recurrent states go back only inside the
last pass and Nemotron's Mamba states not at all, so these sessions kept nothing of another
prompt and the engine read their prompts in one piece. They now keep checkpoints of those
states at pass ends, as Qwen3.5's do (`KimiSession::checkpoint`, `RaonSession::checkpoint`,
`NemotronSession::checkpoint`, with `reachable` and `cut_to`; the caches of their attention
layers hold every position and are cut back), the engine reads their prompts in parts, and
they follow the rule: a new conversation keeps the head it shares, a next turn its earlier
turns' cuts. What a checkpoint holds, and so what one costs in memory: Kimi K3 6.3 MB for
each of its 69 KDA layers (96 heads of 128 x 128 floats), about 430 MB; Raon-1 Nano 1.05 MB
for each of its 18 RDA layers, 19 MB; Nemotron-H Lightning 2.1 MB for each of its 23 Mamba
blocks, 48 MB. `prompt_checkpoints` (2 by default) caps them and 0 turns them off, and with
it everything these sessions keep of another prompt. Tests
`kimi::`, `raon::` and `nemotron::tests::checkpoint_cut_back_matches_fresh` (a session cut
back to a checkpoint of position 24, then 8, of 30: the logits of what follows bit for bit
those of a session that never held the rest), and the three in the engine tests below. Not
run: the released models, and these families on a GPU (none of the three is in that
machine's cache; the checkpoints read the host's buffers, which their GPU steps write after
every step).

**Mistral** has a tiny fixture (`mistral4::tiny::write_tiny`: five layers of 32 with a NoPE
layer, a layer on another's latent cache, three full indexers choosing 6 keys, a dense layer
and four routed experts) and is in the engine tests: `mistral4::tests::tiny_model` (passes of
40, 17 and 1 tokens within 5e-3 of one pass of 70; a session cut back to 40 bit for bit one
that never held the rest).

**The engine tests, on eight tiny models** (dense Qwen3, Llama, Ripple, Mistral: any
position; Qwen3.5, Kimi, Raon, Nemotron: checkpoints), the bits of the 64 largest
log-probabilities of every step against an engine that held nothing:
`a_reply_does_not_depend_on_what_its_session_held` (after the same request, another
question, a question that starts alike, another system prompt, raw prompts of its first 5 to
all but 2 tokens, a second and a third turn), `a_raw_prompt_that_grows_keeps_its_chunks`
(seven of them, Ripple not among them) and
`sessions_that_go_on_match_the_conversation_alone`.

**`Engine::send` on the formats that append a turn** (every one but DeepSeek's) put the
turn after the whole cache: the reply's entries were the decoding kernels', and a second
reply was not the one of a session that reads the conversation. With `prompt_reuse=exact`
the cache is now kept up to where the previous prompt was cut, before its last token, and
that token, the reply (as the model wrote it, thinking included) and the new turn are read
as a prompt (`Engine::append_turn`). The test sends three turns and compares each reply with
an engine that held nothing and reads the session's tokens in the passes of a prompt (8 of
8 models, 3 of 3 turns), and, for the formats that send a reply back as written (Qwen's,
Llama's, Mistral's), with `Engine::chat` given the messages (4 of 4 models, 3 of 3 turns,
and the same recorded passes); Ripple's and Kimi's formats mark a past reply otherwise and
Raon's trims it, so `chat` renders other tokens for them. The cost is the one of a next
turn of `chat`: the last reply read again (the table above). The turn still goes after the
whole cache where the session cannot go back to that cut: `prompt_checkpoints=0` on a
session with checkpoints only (tested), a context from `Engine::complete` or from a snapshot
without its passes, soft tokens of an attachment in the part to read again, interventions.

**A chunk end before the last cut.** A session with checkpoints kept the head's end and each
prompt's last cut, so a raw completion that grew kept nothing unless a chunk had ended at
that cut. It now takes one more checkpoint where the last pass before the last cut ends,
when the last part is read in several passes; a prompt that grows goes back to it. The
bound: `prompt_checkpoints` + 1 per session (3 by default: the lowest, the chunk end, the
last cut), the extra one only while the last prompt had such a pass end, each of the size
given for the model (Qwen3.5-4B 50 MB, Qwen3.8-27B 150 MB, Inkling-2-Mini 650 MB with f32
caches and 180 MB with q8, DeepSeek-V4.1-Flash 22 MB, and the three above). On the tiny
Qwen3.5, Kimi, Raon and Nemotron with chunks of 8, prompts of 21, 22, 39, 40, 41 and 60
tokens of one text keep 0, 16, 16, 32, 32 and 40, as the sessions that go back anywhere do
(Qwen3.5 before: nothing, but for the 60 after the 41, whose last cut a chunk ended at; the
other three nothing at all); the test counts the checkpoints after each (3 at most, the last
two at the chunk end and the last cut). A prompt shorter than the session's goes back to the
latest checkpoint the session still has of its chunks (16 of 30 after the 60, where a
session that goes back anywhere keeps 24). Not measured on a released model with
checkpoints: the saving is the prefill of the chunks kept, as in the Llama table above.

**Beside another request, on the CPU too.** The second round ran the CPU before its change
only. Llama-3.2-1B Q4_K_M, `serve --parallel 2`, six raw prompts of 538 to 2631 tokens, each
alone on one server and then, on another just started, while another request decodes (a
count to 3000, checked to be still writing when the reply ends); the text of 24 tokens,
the five largest log-probabilities of the first step and every step's own compared:

| | text | log-probabilities |
|---|---|---|
| CPU, default | 6 of 6 | 6 of 6 |
| CPU, `decode_chunk=512` | 6 of 6 | 6 of 6 |
| CUDA, default | 6 of 6 | 6 of 6 |
| CUDA, `decode_chunk=512` | 6 of 6 | 6 of 6 |

(And the CPU with `decode_chunk=512` against the CPU without: 6 of 6 and 6 of 6, its chunk
being 512 already.)

**What `decode_chunk=512` costs a prompt read alone.** Since the second round the cap
applies whether or not another request decodes. The same model and machine, the time to the
first token of a raw prompt new to the server, the median of five prompts of each length
(their range in brackets):

| prompt | CPU, default | CPU, `decode_chunk=512` | CUDA, default (chunks of 2048) | CUDA, `decode_chunk=512` |
|---|---|---|---|---|
| 544 tokens | 0.400 s (0.396 to 0.407) | 0.408 s (0.388 to 0.468) | 50 ms (42 to 52) | 54 ms (46 to 62) |
| 1790 | 1.59 s (1.55 to 1.70) | 1.64 s (1.54 to 1.74) | 119 ms (112 to 127) | 131 ms (117 to 138) |
| 2619 | 2.53 s (2.50 to 2.60) | 2.57 s (2.55 to 2.59) | 163 ms (159 to 167) | 170 ms (167 to 171) |
| 5359 | 7.13 s (7.07 to 7.17) | 7.22 s (7.12 to 7.28) | 329 ms (324 to 337) | 347 ms (344 to 358) |
| 10731 | 22.6 s (22.4 to 23.4) | 22.8 s (22.7 to 23.2) | 714 ms (709 to 724) | 756 ms (743 to 763) |

On the CPU the chunk is 512 with or without the option: the same passes, and the 0.5% to
3.5% between the columns are inside the runs' ranges. On CUDA the prompt is read in chunks
of 512 where it was read in chunks of 2048: 4% to 11% longer (4 to 42 ms; 16,300 tok/s
against 15,400 at 5359 tokens). Under the 10% to 15% that correctness may cost, so the cap
stays the same alone and beside other requests, and the option stays off by default.

**Caches of the integration tests.** `tests/*.rs` link the library as a program does, so
the lib tests' own directories did not apply: `tests/cuda_*.rs` wrote kernel modules to
`~/.cache/oxinfer/kernels` and `tests/oxideav_e2e.rs` snapshots to the default prompt
cache. `tests/isolate` sets `OXINFER_PROMPT_CACHE` and `OXINFER_KERNEL_CACHE` to
directories under `$TMPDIR` before `main` in every integration test. Under a fake `HOME` on
the Spark, files under `~/.cache/oxinfer` after a run: `cuda_plain_turn` 1 kernel module
before, 0 after; `oxideav_e2e`'s `qwen_image_frame_matches_file` 1 module and 1 snapshot
before, 0 and 0 after; the real directories 135 and 106 files before and after.

Left: an MTP head's sessions on a model without recurrent layers (Qwen4's take checkpoints
since: [above](#qwen4-sessions-go-back-to-checkpoints-december-17)); the released Kimi, Raon, Nemotron and
Mistral models, a GPU for those families, the discrete card and Metal were not run.

##### Qwen4 prompt passes under 32 tokens (December 17)

A Qwen4 prompt pass of 2 to 31 tokens ran on the host: the device's prompt plan was asked
only from 32 tokens (`PREFILL_GPU_MIN`), though a step of the plan takes any number of
tokens (the last chunk of a long prompt always did). With sessions that go back to
checkpoints such passes are common: a short message after a short reply, a question after a
system prompt the session holds, the end of a prompt after a cut. They now take the plan, as
the other families' short passes do (`OXINFER_PREFILL_GPU_SMALL=0`: on the host, as
before).

Qwen4-35B-A3B UD-Q4_K_M, CUDA on a DGX Spark (the machine's cluster server idle), the model's
own calls (`prefill_hidden`), a session back at a checkpoint after 300 tokens, best of 5,
ms: the pass on the host as before, on the plan now, and as one-token steps on the device
(what the batched one-token rows cost a session alone):

| tokens | 2 | 3 | 4 | 5 | 8 | 15 | 24 | 29 | 31 | 32 | 40 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| host (before) | 58.6 | 79.6 | 101 | 126 | 178 | 261 | 346 | 404 | 416 | | | |
| the prompt plan | 37.0 | 39.1 | 40.6 | 42.8 | 47.3 | 59.7 | 67.6 | 73.2 | 74.2 | 75.4 | 81.3 | 97.9 |
| one-token steps | 29.3 | 43.9 | 58.6 | 73.3 | 117 | | | | | | | |

A pass of the plan costs about 35 ms and 1.3 ms a token up to 32, a one-token step 14.6 ms:
the plan is ahead from 3 tokens, and at 2 tokens 8 ms behind, for which no second path was
made (a pass of one token was a device step already).

Through the engine (`Engine::chat`, greedy, `mtp=0`, the time to the first token, three
conversations each; the tokens read are the reply, the template's and the new message, the
last of them as a one-token step), each reply compared with the one of a session that held
nothing (the 20 largest log-probabilities of 12 steps, bit for bit):

| | before | after |
|---|---|---|
| a next turn, 16 tokens read (71 kept) | 253 to 272 ms | 94 to 97 ms |
| 18 read | 282 to 296 ms | 99 to 101 ms |
| 22 read | 321 to 335 ms | 105 to 107 ms |
| 27 read | 365 to 379 ms | 110 to 112 ms |
| 35 read (the plan before too) | 117 to 120 ms | 114 to 116 ms |
| 39 read | 119 to 123 ms | 119 to 122 ms |
| 56 read | 134 to 139 ms | 134 to 137 ms |
| a question after the system prompt the session holds, 9 read (52 kept) | 199 to 206 ms | 85 to 88 ms |
| 12 read | 217 to 230 ms | 87 to 94 ms |
| 18 read | 271 to 293 ms | 99 to 102 ms |
| 30 read | 372 to 387 ms | 106 to 110 ms |
| 41 read | 114 to 116 ms | 113 to 116 ms |
| a new conversation with a system prompt of its own and a short question (6; 86 to 88 tokens, nothing kept) | 355 to 364 ms | 214 to 218 ms |
| the same, 90 to 95 tokens (12) | 359 to 369 ms | 217 to 223 ms |
| the same, 115 to 118 tokens (6) | 364 to 377 ms | 223 to 228 ms |

Every reply of both columns has the fresh session's bits (14 kinds of requests, 3 or 6
conversations each), and with `mtp=1` after the change as well (next turns of 16 to 27
tokens read after 107 to 125 ms, the new conversations after 238 to 264 ms). A chat prompt
reads 9 tokens at least after a head the session holds (the template's and one word), so a
pass under 8 tokens is the table above's alone. The new conversations of the first round
(211 to 237 ms) had questions of 32 tokens and more after the head; with a short question
the rest of the prompt was a pass on the host, 355 ms and more. `prefix_check` (raw prompts)
with `prefill_chunk=16` and `=24`, every pass under 32 tokens: 78 tokens 64 of 64 steps with
the fresh session's bits on each line, 600 tokens the same, and with `mtp=1`; such chunks
cost what the passes cost (78 tokens in passes of 16: 326 ms, in one pass 126 ms).

**Metal.** The same requests on an M3 Ultra (`device=metal`, the same file), where the
prompt plan takes the short passes too (a pass of 2 or 3 tokens at a session's start divided
by zero in the plan's indexer scores, a row of no blocks: fixed): a next turn of 16 to 27
tokens read 145 to 214 ms before, 62 to 86 after; a question after the system prompt the
session holds, 9 to 30 read, 127 to 230 ms before, 57 to 68 after; a new conversation with
a short question, 86 to 95 tokens, 217 to 233 ms before, 144 to 165 after (115 to 118
tokens: 231 to 235, 155 to 157); passes of 32 tokens and more as before (35 to 82 read: 75
to 94 ms). Every reply with the fresh session's bits, before and after.

**One pass or two.** What a pass costs on the Spark now, a session that holds nothing,
best of 5, the pass alone (the last token's step, 17 ms with its logits, comes after it):

| tokens | 2 | 5 | 15 | 29 | 31 | 32 | 38 | 40 | 83 | 231 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ms | 43.4 | 48.8 | 65.6 | 82.0 | 84.0 | 85.8 | 89.0 | 89.9 | 104 | 165 |

(38, 83 and 231 tokens: 92, 109 and 170 ms on the build before, the same passes.) A pass
is 40 ms and more whatever it reads, and 0.4 to 0.5 ms a token past 32: a head of 52 tokens
and a rest of 35 as two passes cost about 94 + 78 ms where one pass over the 87 costs 105,
which is the 214 to 218 ms above (with the last token's step and two checkpoints) against
about 135 for one pass. The cuts were not changed (an option since:
[below](#a-minimum-before-a-prompts-first-cut-december-17)).

**Tests.** `tests/gpu_qwen4_reuse.rs` (the tiny Qwen4 on CUDA): passes of 2 to 31 tokens at
a session's start, after a pass and after going back to a checkpoint do not have the host's
bits (the test fails with `OXINFER_PREFILL_GPU_SMALL=0`), are within 2e-3 of them, and a
session that went back computes the bits of one that did not; the requests of the round
before also with chunks of 20, plain and with MTP. The same test on Metal (an M3 Ultra).

##### Nemotron-H's short passes on Metal, and the other families (December 17)

The same question for the other families: which of them read a prompt pass of 2 to 31
tokens on the host though their device's prompt path takes one.

**Nemotron-H on Metal: one did.** Its prompt plan (`NemotronModel::gpu_prefill`) was asked
from 32 tokens, and its step takes any number. Passes of 2 to 31 tokens now take it
(`OXINFER_PREFILL_GPU_SMALL=0`: the host, as before). Nemotron 3.5 Lightning 30B-A3B Q4_0
(ggml-org's GGUF) on an M3 Ultra through `oxinfer serve`, the machine's cluster server
idle: a first turn, then the conversation sent back with a next message, the time to the
next turn's first token, three conversations each, each run twice:

| the next turn reads | before | after |
|---|---|---|
| 18 tokens (42 kept) | 137 to 144 ms | 60 to 64 ms |
| 28 tokens (42 kept) | 163 to 176 ms | 65 to 71 ms |

And the replies: the next turn's 12 tokens with their 5 log-probabilities each are those of
a server that held nothing and read the whole conversation (60 and 70 tokens, on the plan)
in 6 of 6 conversations after, in 0 of 6 before: the host's pass rounded the end of the
prompt otherwise than the plan had rounded its start, so until now a next turn of this
model on Metal depended on what its session held.

Test: `tests/gpu_nemotron_short.rs`, the tiny Nemotron-H (`nemotron::tiny`, 128 wide with
heads of 64 and stored in bf16, the sizes and formats the plan takes) on Metal: passes of 2
to 31 tokens at a session's start, after a long pass, after a short one and after going
back to a checkpoint do not have the host's bits (the test fails with
`OXINFER_PREFILL_GPU_SMALL=0`), are within 5e-3 of them, and a session that went back
computes the bits of one that did not; through the engine with chunks of 20, 48 and 1024,
a request after the same one, after another question, after a short one and after three
have the reply of a session that held nothing, and so have two next turns. Run on the M3
Ultra, also with `OXINFER_METAL_TUNE=m5`. On CUDA the test says that there is no plan and
stops.

**The others have no device prompt path to take.** A prompt plan exists for the Qwen models
(`qwen.rs`, Qwen4 included: [above](#qwen4-prompt-passes-under-32-tokens-december-17)), for
Gemma (`model.rs`, short passes since the same change), for DSpark drafts, for Inkling-2
(its own passes) and for Nemotron-H on Metal. The families asked about here read a prompt pass of any length on the host, giving the
backend the matrix products it wants one by one (`Backend::wants`: from 32 tokens on CUDA,
16 on Metal, and from a size on):

| family | CUDA | Metal |
|---|---|---|
| Nemotron-H | no plan (the CUDA plans do not take Mamba-2 blocks) | fixed, measured above |
| DeepSeek V4 | host passes, products offloaded | the same |
| DeepSeek V4.1 | host passes, products offloaded | the same; its device pass is the verification of up to 16 drafted tokens, not a prompt path |
| GLM-5 | host passes, products offloaded | the same |
| Mistral | host passes, products offloaded | the same |
| Kimi | host passes, products offloaded | the same |
| Raon | host passes, products offloaded | the same |
| LongCat | host passes, products offloaded | the same |

For these a pass of 2 to 31 tokens is the host's because every product of it is under the
backends' own sizes, not because a plan was not asked; whether single products of so few
tokens would pay for their dispatch was not measured (it is the kernels' choice, not the
plan's, and was left alone). Nothing was run on real weights of these seven for this: none
was downloaded, and DeepSeek V4.1 (217 GB on the Spark that has it, 121 GB of memory) could
not be loaded beside the machine's server.

##### A minimum before a prompt's first cut (December 17)

What `prompt_reuse=exact` costs the first prompt of a conversation whose head no session
holds (a head pass, a pass over the rest and a one-token step where one pass read it all),
and what removing that costs the requests after it. Three questions, measured on the DGX
Spark (CUDA, the cluster server idle; `e2cf7a7c` is "before").

**The option.** `prompt_cut_min=N` (engine / C API / per-model server key, `--prompt-cut-min`
on the command line; 0 by default): a prompt is cut only where it has N tokens or more
before the cut, a prefill chunk at most (`generate::prompt_cuts_min`). That holds for every
kind of cut: the head's end when the head is that long, an earlier turn's prompt less its
last token when that prompt was, and the prompt less its own last token when the prompt is.
A shorter system prompt is read with the first message in one pass; a prompt shorter than N
is read whole, its last token in the pass, without the one-token step. Whether a cut is
there follows from its position alone, so two prompts that share their tokens up to a cut
both have it or both lack it, and the passes are still a function of the prompt and the
options: a reply does not depend on what its session held, under any N. What is not cut is
not kept. A session that read a prompt whole holds no pass end of it (`Engine::passes` is
`[0]`, and no snapshot of it is stored): the same prompt sent again, another question after
the same short system prompt and the turn after a short conversation read from the start
(the next turn in the passes of the conversation given whole, `Engine::send` too), and from
the turn whose prompt has N tokens on the cuts are as before. A session with checkpoints
takes none for a prompt without a cut.

**Through the server** (`serve --parallel 8 --prompt-cache none --learn-dir none --preload`,
`device=cuda`, greedy, streamed, the time to the first token in ms; a system prompt of 20
words and eight questions, 200 tokens each, "alone" each request and each next turn's
conversation first on a server of its own; then on one server eight other questions at
once, the eight at once, the eight again one by one, a next turn of the first two, three new
questions, six conversations each with a system prompt of 60 words of its own and a question
of four or five words, another question after each of those system prompts, four turns of
one such conversation, and three questions after a system prompt of 4,283 to 4,706 tokens).
"0" is the default and gives the times of the build before; "128" is `prompt_cut_min=128`:

| | Llama-3.2-1B Q4_K_M: 0 | 128 | Qwen3.5-0.8B bf16: 0 | 128 | Qwen4-35B-A3B UD-Q4_K_M (`mtp=0`): 0 | 128 |
|---|---|---|---|---|---|---|
| prompt tokens of the eight, of which the head | 75 to 82, 52 | | 57 to 64, 30 | | 68 to 75, 43 | |
| each of the eight alone, on a server just started | 22.5 to 37.6 | 13.3 to 15.6 | 51.8 to 63.9 | 43.2 to 53.1 | 205 to 220 | 133 to 137 |
| 8 at once on used sessions: replies equal alone, kept, tok/s in all | 8 of 8, 52, 897 | 8 of 8, 0, 924 | 8 of 8, 30, 438 | 8 of 8, 0, 444 | 8 of 8, 43, 120.7 | 8 of 8, 0, 116.4 |
| the 8 again, one by one: equal alone, kept | 8 of 8, all but the last token | 8 of 8, 0 | 8 of 8, all but the last | 8 of 8, 0 | 8 of 8, all but the last | 8 of 8, 0 |
| their first token | 5.5 to 6.7 | 13.7 to 15.2 | 10.3 to 11.7 | 27.1 to 33.7 | 23.8 to 26.6 | 129 to 140 |
| a next turn (2): equal alone, kept | 2 of 2, 81 of 217, 77 of 299 | 2 of 2, 0 | 2 of 2, 63 of 178, 59 of 285 | 2 of 2, 0 | 2 of 2, 74 of 229, 70 of 294 | 2 of 2, 0 |
| its first token | 18.6 to 20.7 | 23.1 to 30.8 | 30.8 to 36.3 | 43.3 to 50.3 | 155 to 182 | 204 to 238 |
| a new question on a used session (the head kept, or 0) | 12.0 to 13.3 | 13.4 to 14.1 | 25.7 to 29.7 | 27.8 to 33.1 | 94 to 104 | 128 to 136 |
| a new conversation with a system prompt of its own (6; 101 to 102, 84 to 85, 95 to 96 tokens) | 24.8 to 26.6 | 13.4 to 15.0 | 51.7 to 65.3 | 23.2 to 31.5 | 217 to 237 | 141 to 145 |
| another question after each of those (90, 69, 82 kept, or 0) | 13.1 to 14.0 | 13.8 to 15.2 | 24.7 to 26.8 | 22.8 to 30.5 | 82 to 85 | 125 to 141 |
| one of them sent again | 6.5 | 14.5 | 11.3 | 24.6 | 26.6 | 143 |
| turns 2, 3 and 4 of one such conversation | 13.6, 14.1, 18.2 | 20.3, 13.5, 15.9 | 29.4, 26.7, 28.3 | 36.1, 28.7, 28.9 | 126, 123, 124 | 186, 129, 140 |
| the long system prompt read for the first time (4306, 4720, 4731 tokens) | 275 | 279 | 433 | 439 | 2.31 s (2.21 s in a second run) | 2.20 s |
| another question after it (all of it kept) | 19.8 to 20.1 | 19.1 to 20.2 | 35.7 to 43.0 | 37.3 to 44.3 | 106 to 116 | 105 to 107 |

(Llama's eight alone at 0 were 22.2 to 25.9 in a second run, its 8 at once 812 tok/s: the
rates of a row differ by that much from run to run. The second run of each model at 0 is
the build with the option, `prompt_cut_min=0`: the times of the build before. The build
with the default at 0, run again at both settings on Llama and Qwen4: a new conversation
24.8 to 28.0 and 13.8 to 15.1 ms on Llama, 218 to 242 and 128 to 149 on Qwen4; another
question after its system prompt 13.0 to 13.8 and 13.8 to 15.1, 82 to 87 and 128 to 147.)
Every reply
that was compared is the reply alone under both settings, as the rule has it: 8 of 8 at
once, 8 of 8 again and 2 of 2 next turns on each of the three models.

With 128 the first prompt after a system prompt no session holds takes 35% to 55% less
(Qwen4 141 to 145 ms for 217 to 237, Qwen3.5-0.8B 23 to 32 for 52 to 65, Llama 13 to 15 for
25 to 27), and a long system prompt is read once and kept as before. The price is on every
request after the first one. On the two small models a new question after a head the session
would have held costs 1 to 3 ms more (the head read again, the one-token step saved), the
second turn of a short conversation 7 ms more (23% and 49%), a request sent again 8 to 22 ms
more. On Qwen4 each of those is 32 to 56 ms, 60 ms and 105 to 116 ms more: a new question after the
same system prompt goes from 82 to 104 ms to 125 to 141. So a system prompt under N tokens
pays once without the option and at every request with it, and the option is ahead only
while a head serves few requests: about two on Qwen4 (85 ms saved once, 32 to 56 lost at
each request after), ten on the small ones. Two larger dense models, the same requests with
64 tokens each and without the servers alone: Qwen3.8-27B UD-Q4_K_M 530 to 544 ms -> 288 to
314 for a new conversation, 213 to 218 -> 274 to 320 for another question after its system
prompt, turn 2 322 -> 420, the request again 90 -> 301; Qwen3.5-9B bf16 464 to 545 -> 130
to 151, 317 to 328 -> 134 to 163, turn 2 210 -> 305, again 87 -> 148. (On Qwen3.5-9B bf16
the option is ahead for the later requests too, because a short pass after a checkpoint is
slow there: 15 to 27 tokens after the head take 230 to 360 ms where the 85 tokens of the
whole prompt take 135, and a question of 22 to 24 tokens after the long system prompt 620 to
650 ms. Since found: the model's MTP layer was on, and its decoder read a pass under 32
tokens on the host; [below](#short-passes-a-session-that-starts-over-and-plain-decodings-bits-under-a-drafter-december-17).)

That is why the default stays 0. A server reads a given system prompt for the first time
once per session, and every request after that is the common case, which the cut makes
faster on every model measured but one. `prompt_cut_min=128` on a model is for a server
whose requests each bring a short system prompt of their own, or one request per prompt:
there it removes the head's pass and the last token's step. Between the two is no setting:
the passes have to follow from the prompt alone, so a head cannot be cut for the sessions
that hold it and left with the rest for the one that does not.

**Raw prompts (`prefix_check`), a session that held nothing**, the prompt's time in ms at 0
(the build before: the same within 3% with `prompt_cut_min=0` of this one) and at 128, and
the same prompt sent again:

| tokens | Llama-3.2-1B: 0 | 128 | again: 0, 128 | Qwen3.5-0.8B: 0 | 128 | again: 0, 128 | Qwen4-35B-A3B: 0 | 128 | again: 0, 128 |
|---|---:|---:|---|---:|---:|---|---:|---:|---|
| 78 | 15.2 | 11.7 | 4.4, 11.7 | 26.4 | 21.1 | 8.3, 20.2 | 124 | 107 | 21.4, 107 |
| 127 | 16.2 | 12.6 | 5.2, 12.6 | 29.5 | 22.8 | 8.4, 22.4 | 151 | 130 | 20.9, 130 |
| 129 | 16.2 | 16.9 | 4.4, 4.5 | 28.8 | 29.1 | 7.9, 7.8 | 151 | 152 | 21.1, 21.3 |
| 200 | 19.8 | 19.8 | 4.4, 4.6 | 32.0 | 33.3 | 8.4, 8.0 | 180 | 180 | 22.1, 21.1 |
| 600 | 43.9 | 42.6 | 4.6, 4.6 | 59.1 | 60.2 | 8.4, 7.9 | 319 | 317 | 21.7, 20.7 |

Every line of the 36 runs has the fresh session's bits (32 of 32 steps, the 20 largest
log-probabilities of each: the prompt on a fresh session, sent again, and after sessions
that read its first 1 to all but one tokens followed by others).

**The last token's step.** It is there so that a prompt the cache holds whole and a prompt
read for the first time both compute the last token with the same kernel. It costs 3.5 ms
on Llama-3.2-1B (23% of a 78-token prompt's 15.2 ms, 22% at 127, 8% at 600), 5 to 7 ms on
Qwen3.5-0.8B (20% to 23%, 10% at 600) and 17 to 20 ms on Qwen4-35B-A3B (14%, 6% at 600).
Two other ways to the same guarantee. The last pass computed again when the cache holds the
whole prompt: no step, and a request sent again costs the last pass (11.7 ms for 4.4 on
Llama at 78 tokens, 107 for 21 on Qwen4), a next turn the tokens after the cut before; that
is what the option does for a prompt under N tokens, with the costs of the table above. A
cut at the prompt's end with the logits of its pass kept by the session: no step and
nothing read again, but the next turn's rendering has to keep the prompt's last token (an
opened thought does not stay; a reply given back without its thinking parts from the prompt
earlier still), and a session, a checkpoint and a snapshot would each hold a row of logits;
not done. Otherwise the one-token step is the cheapest: it is paid once per prompt, and
what it buys is a request sent again after one step and a next turn that keeps its prompt.

**The next turn.** It reads the previous prompt's last token, the reply and the new message
less its last token in one pass (the cuts are the previous prompt less its last token and
the new one less its own; Qwen4's turn 2 above: 81 tokens read, 126 ms), so the reply read
again shares its pass with the new message already. A cut that kept the previous prompt's
last token would take one row out of that pass (under 0.5 ms on Qwen4) and would need the
rendering to keep that token, as above. Not changed.

**A session that starts over** costs Qwen4 up to 24 ms before its first pass
(`Engine::reset`: a new session, whose 30 layers' states are page-locked allocations): in
the times above of every prompt read from its start, the new conversations at 0 included.
Since done, 0.4 to 1.1 ms: [below](#short-passes-a-session-that-starts-over-and-plain-decodings-bits-under-a-drafter-december-17).

**Tests.** `engine::tests::a_prompt_is_not_cut_below_the_minimum` (a tiny Qwen3, Llama,
Mistral, Qwen3.5, Kimi and Qwen4 on the CPU; minimums of 0, the head, the head and one, the
prompt less one, the prompt, and one past the chunk: where the passes end, what the request
sent again, the request after another question and two next turns keep, and each reply bit
for bit the one of a session that held nothing: a head as long as the minimum has its pass
and is kept by the next conversation, a shorter one is read with the question),
`sessions_that_go_on_match_alone_under_a_cut_minimum` (`Engine::send`, three turns on four
tiny models, the first prompt whole and the later ones cut, and nothing cut: each reply and
the passes recorded are those of `Engine::chat` given the conversation), and
`tests/gpu_qwen4_reuse.rs` on CUDA under minimums of 128 and of a chunk.

#### DGX Spark CPU (November 2026)

An NVIDIA DGX Spark: 10 Cortex-X925 (3.9 GHz, 2 MiB of L2 each) and 10 Cortex-A725 (2.8 GHz,
512 KiB of L2 each), aarch64 Linux (Ubuntu 24.04, kernel 6.17), 121 GiB of unified LPDDR5x.
`--devices` reports `neon dotprod i8mm bf16 fp16 sve sve2`; there is no SME, and the SVE vectors
are 128 bits on both kinds of core. CPU only (`device=cpu`, 20 threads by default; the machine's
GPU is under [CUDA](platforms.md#cuda)). Two other sessions built and ran models on the same
machine throughout (load averages 8-21 from them; a lock kept the timed runs themselves apart),
so the figures are low for this CPU and only interleaved runs compare.
`examples/parity_bench.rs` as in the matrix (`lookup=0 draft=none mtp=0`, a warm-up pass per
size, then one run), the configurations alternated over three rounds: the median, with the
lowest and highest of the three in brackets. "Before" is master `a3284a2`; llama.cpp is master
`94f3af3` (2026-11-22) built on the machine without CUDA, `llama-bench -r 1` on 10 and on 20
threads in the same rounds. Prompt processing, tok/s:

| model | pp512 before | after | llama.cpp 10 thr | 20 thr |
|---|---|---|---|---|
| Llama-3.2-1B Q4_K_M (bartowski) | 857 [821-859] | 1370 [1356-1377] | 270 [221-277] | 342 [317-355] |
| Llama-3.2-1B Q8_0 | 866 [849-879] | 1546 [1522-1578] | 283 [278-288] | 352 [348-358] |
| Qwen3.5-9B `--quant q4` | 184 [182-184] | 302 [299-304] | | |
| Qwen3.5-9B `--quant q8` | 182 [179-185] | 289 [288-292] | | |
| Qwen3.8-27B UD-Q3_K_XL (unsloth GGUF) | 48.3 [43.9-48.3] | 76.2 [71.5-76.5] | 6.2, 6.3 | 8.4 [8.4-8.4] |
| Qwen3.8-27B UD-Q4_K_M (one round) | 47.8 | 82.8 | | 12.9 |

| model | pp2048 before | after | llama.cpp 10 thr | 20 thr |
|---|---|---|---|---|
| Llama-3.2-1B Q4_K_M | 630 [589-643] | 1029 [1027-1063] | 253 [208-259] | 323 [300-330] |
| Llama-3.2-1B Q8_0 | 646 [627-648] | 1158 [1147-1180] | 269 [265-269] | 335 [332-336] |
| Qwen3.5-9B `--quant q4` | 176 [176-177] | 279 [278-282] | | |
| Qwen3.5-9B `--quant q8` | 173 [172-175] | 274 [270-274] | | |
| Qwen3.8-27B UD-Q3_K_XL | 47.1 [46.1-47.4] | 73.0 [69.3-73.4] | 6.2 (one round) | |
| Qwen3.8-27B UD-Q4_K_M (one round) | 47.1 | 79.5 | | |

Decoding (64 tokens after a 16-token prompt for Llama 1B, 32 for the 9B, 24 for the 27B), tok/s:

| model | before | after | llama.cpp 10 thr | 20 thr |
|---|---|---|---|---|
| Llama-3.2-1B Q4_K_M | 118 [112-119] | 120 [118-122] | 103 [69-111] | 40.9 [13.0-41.9] |
| Llama-3.2-1B Q8_0 | 81.9 [79.2-82.0] | 81.0 [79.7-81.5] | 71.6 [71.3-72.8] | 32.7 [31.7-36.3] |
| Qwen3.5-9B `--quant q4` | 25.0 [24.9-25.4] | 25.2 [25.1-25.2] | | |
| Qwen3.5-9B `--quant q8` | 13.4 [13.0-13.6] | 13.4 [13.4-13.5] | | |
| Qwen3.8-27B UD-Q3_K_XL | 7.1 [6.9-7.2] | 7.2 [7.0-7.2] | 4.7, 4.5 | 4.9 [4.8-4.9] |
| Qwen3.8-27B UD-Q4_K_M (one round) | 7.3 | 7.3 | | 5.6 |

(The 27B's llama.cpp runs take minutes each at these speeds, so its 10-thread column has two
rounds at 512 tokens and one at 2048. The "after" column of Llama-3.2-1B Q4_K_M is the same
binary as the others; its three rounds ran in the group of the per-change runs below. The
"after" columns were measured before the f32 GEMM change below, which leaves this path alone:
the two builds alternated three more rounds at 1411 / 1082 against 1389 / 1073 on Llama 1B
Q4_K_M, pp512 78.0 against 76.5 on the 27B and 305 against 302 on the 9B q4.) So a prompt
runs 1.55-1.8x faster than before on every model, and decoding is unchanged, as it should be:
nothing in it was touched, and it is bound by memory (below). Against llama.cpp at its better
thread count the prompt is 3.2-4.4x faster on Llama 1B and 6.4-9.1x on the 27B files, and
decoding 1.1-1.5x faster. llama.cpp's prompt processing gains 24-35% from the second ten
threads and its decoding falls to 0.4-0.5x with them on Llama 1B (level on the 27B).

What changed. All of it applies on aarch64 Linux only: Apple's cores, Android and Windows keep
the kernels and defaults they had, since none of this could be measured on them, and x86-64 has
its own kernels.

- **Int8 prefill GEMM** (`src/kernels_i8gemm.rs`; `fast`, the default of a language model's
  prompt, and `int8`): two changes, neither of which moves a bit of the result.
  *Column blocks.* Each tile of 4 rows used to pass over every token of its pool job, so every
  4 rows read the job's int8 activations again: 4.5 MB for 256 tokens of the 27B's 17408-wide
  matrices, more than a core's L2 here. A job is now a group of 32 rows, unpacked once, and the
  columns go in blocks of 512: the group's weights of one block (16 KiB) stay in L1 while the
  job's activations of that block (128 KiB) pass once from L2, the partial f32 sums kept
  between blocks. *SMMLA.* Where the CPU has i8mm the kernel is `SMMLA` in place of `SDOT` by
  element: weight rows and tokens go two by two, 8 bytes of each per register, and one
  instruction adds 32 products into a 2 x 2 tile of int32 sums (8 rows x 4 tokens per kernel
  call: 8 instructions per 8 inputs, from 4 weight and 2 activation loads). The integer sums
  per block of 32 (per 16 for the formats with a scale per 16) and the f32 operations after
  them are the SDOT kernel's, in the same order. `examples/gemm_bench.rs`, one core, 512 x
  2048, 256 tokens, SDOT with column blocks against SMMLA: Q4_K 310 -> 394, Q6_K 272 -> 370,
  Q8_0 334 -> 458 GFLOP/s on a Cortex-X925 and 99 -> 129, 91 -> 112, 109 -> 149 on a
  Cortex-A725. On 20 threads at 256 tokens (Q4_K, two passes at load averages 17-18, both
  given), master against this: 5120 x 17408 1.50 / 1.59 -> 3.91 / 3.89 TFLOP/s, 17408 x 5120
  3.15 / 2.98 -> 4.63 / 4.62, 4096 x 4096 2.68 / 2.68 -> 3.96 / 3.96, 2048 x 8192 1.71 / 1.74
  -> 3.29 / 3.26, 2048 x 2048 2.92 / 3.01 -> 3.10 / 3.29.
- **Prompt attention as the per-head loop.** [CPU round 3](#cpu-round-3-november-2026) moved
  the Qwen-family prompt attention (which GGUF Llama files also take) to score and value GEMMs.
  As on x86-64, the loop it replaced is faster here once it has kernels: `kernels::dots` scores
  eight keys at a time per head and `kernels::weighted_values` keeps the output sums of up to
  four heads that share a value row in registers over 16 columns while the keys pass (NEON,
  the scalar loops' bits), and a prompt chunk goes through `model::attention_blocked`: the
  query heads of one KV head for 8 tokens take the keys, then the values, in chunks of about
  32 KiB, instead of every token streaming all the keys and values it sees. The loop gives a
  prompt chunk the bits of one-token attention; the GEMMs summed in another order. One round
  on Llama-3.2-1B Q4_K_M with an earlier build of the int8 GEMM, pp512 / pp2048: the GEMMs
  971 / 600, the loop with its kernels one token at a time 966 / 659, in blocks 1345 / 1048.
- **f32 prefill GEMM** (`prefill_gemm=exact`, and float-stored weights in any mode). The same
  fault: every 8 rows streamed the whole packed prompt (18 MB at 256 tokens x 17408 inputs)
  from memory, so 20 threads ran at what the memory delivers. It is cache-blocked by columns
  now as the AVX-512 one is (`gemm_blocked` in `kernels.rs`, 8 rows x 8 tokens per step): a
  pool job of 32 rows x 256 tokens dequantizes 8 rows of a 256-column block (8 KiB), multiplies
  them with the job's token panels of that block (256 KiB, in L2) and keeps its partial sums
  between blocks; bf16 weights take the same path. Each output is still one fused multiply-add
  chain over the columns in order, so the results are bit-identical (unit test against the 8x8
  GEMM over whole rows, and the logits below). `gemm_bench`, 20 threads, 256 tokens, two
  passes at load averages 17-18, master against this: Q4_K 5120 x 17408 0.67 / 0.68 -> 1.54 /
  1.54 TFLOP/s, 17408 x 5120 0.93 / 0.94 -> 1.62 / 1.64, 4096 x 4096 0.92 / 0.91 -> 1.62 /
  1.62, 2048 x 8192 0.85 / 0.85 -> 1.15 / 1.15, 2048 x 2048 1.26 / 1.28 -> 1.21 / 1.21 (the
  one shape whose activations already fit a Cortex-X925's L2); BF16 0.65 / 0.65 -> 1.56 /
  1.55, 0.91 / 0.99 -> 1.63 / 1.62, 0.96 / 0.98 -> 1.27 / 1.28, 0.78 / 0.77 -> 1.16 / 1.16,
  1.10 / 1.14 -> 1.17 / 1.18.
- **`--devices`** prints the kernels a prompt takes here (`kernels: prompt matmuls: int8 GEMM on
  SMMLA (i8mm), column-blocked; prompt attention: per-head NEON loop`).

Each change of the default path alone, in the same binary with one switch
(`OXINFER_I8_MMLA=0 OXINFER_I8_KB=0 OXINFER_I8_JOB_ROWS=0`: the previous int8 GEMM;
`OXINFER_I8_MMLA=0`: the blocked SDOT GEMM; `OXINFER_ATTN_NEON=0`: the GEMM attention;
`threads=10`), in the rounds of the tables above, tok/s (medians of three, the 27B's of two):

| model | all on | previous int8 GEMM | blocked SDOT GEMM | GEMM attention | 10 threads |
|---|---|---|---|---|---|
| Llama-3.2-1B Q4_K_M pp512 / pp2048 | 1378 / 1068 | 1068 / 863 | 1200 / 973 | 1110 / 785 | 1270 / 946 |
| Llama-3.2-1B Q8_0 pp512 / pp2048 | 1546 / 1158 | 1068 / 871 | 1332 / 1038 | 1178 / 804 | 1202 / 1026 |
| Qwen3.5-9B `--quant q4` pp512 | 302 | 186 | | 298 | 253 |
| Qwen3.5-9B `--quant q8` pp512 | 289 | 185 | | 289 | 231 |
| Qwen3.8-27B UD-Q3_K_XL pp512 | 76.2 | 49.2 | | 76.0 | 65.0 |

(The Q4_K_M row was measured with the pool variant of "not kept" below switched on, in all its
columns.) The 9B has attention in a quarter of its layers and the 27B's prompt is nearly all
matmuls, so the attention change is Llama's. Decoding on 10 threads against 20: 117 / 120
(Llama 1B Q4_K_M), 80.7 / 81.0 (Q8_0), 23.3 / 25.2 and 12.9 / 13.4 (the 9B), 6.0 / 7.2 (the
27B): every core is worth having, and 20 stays the default.

`prefill_gemm=exact`, which the f32 GEMM serves, tok/s (three rounds; master, then this):

| model | pp512 before | after | pp2048 before | after |
|---|---|---|---|---|
| Llama-3.2-1B Q4_K_M | 488 [484-490] | 661 [659-665] | 405 [403-409] | 579 [579-583] |
| Qwen3.5-9B `--quant q4` | 66.5 [66.3-68.3] | 106 [105-106] | | |
| Qwen3.8-27B UD-Q3_K_XL | 17.3 [16.3-17.6] | 30.8 [28.2-31.1] | | |

(Llama 1B with the per-head attention and the whole-row GEMM, `OXINFER_GEMM_KB=0`: 536 / 483,
so the blocks are 1.2x there and the attention 1.1-1.2x.) Float-stored weights take the f32
GEMM in every mode, so their default prompt gains the same: Qwen3.5-9B without `--quant`
(bf16), two rounds, pp512 67.8 / 67.3 -> 98.2 / 97.0 tok/s, decoding 8.1 either way.

Results. `examples/qwen_greedy_dump.rs`, a 2,600-character prompt (709 tokens for Llama, 736
for the Qwen models) fed as one batch and 16 greedy tokens, the 17 logits rows compared byte
for byte against master:

- `prefill_gemm=exact` with the GEMM attention (`OXINFER_ATTN_NEON=0`): identical on
  Llama-3.2-1B Q4_K_M, Qwen3.5-9B q4 and bf16 and the 27B UD-Q3_K_XL (and Llama-3.2-1B Q8_0 on
  the build before the f32 GEMM change), and with `OXINFER_GEMM_KB=0` beside the blocks. So
  the blocked f32 GEMM changes nothing, and neither does the thread count or the affinity
  (the same bytes from 10 threads pinned to the Cortex-X925s).
- `prefill_gemm=int8` with the GEMM attention: identical on the same models, with the SMMLA GEMM
  and with the blocked SDOT one.
- The per-head loop in blocks against the same loop one token at a time: identical.
- The per-head loop against the GEMM attention (what a default run changes), exact GEMMs: the
  last prompt position's distribution differs by a KL of 4.6e-12 (Llama 1B Q4_K_M), 1.1e-12
  (Q8_0), 4.3e-8 (the 9B q4) and 1.6e-11 (the 27B), the same figures as on x86-64; the 16 greedy
  tokens are the same on Llama 1B Q4_K_M and the 9B, and part at a near tie on Q8_0 (the
  sixth token, 0.138 against 0.136) and on the 27B (the fifth, 0.128 against 0.127).
- With the int8 GEMM the same change of summation order is amplified by the rounding of the
  activations at every matmul, as [x86-64 CPU prefill](#x86-64-cpu-prefill-november-2026)
  describes: KL 4.6e-3, 1.1e-3, 3.5e-3 and 9.5e-4 against master's int8 prefill, where the
  int8 prefill is 3.7e-3, 1.5e-4, 3.1e-3 and 2.4e-3 from the exact one of the same build; the
  top token of the last prompt position is the same in all of them.

Where the time goes (`--profile`, one run of master and one of this under the lock, 20
threads, load averages 8-16):

- Llama-3.2-1B Q4_K_M, 2503-token prompt: 1.8 -> 1.1 ms per token (542 -> 928 tok/s), the
  matmuls 1.5 -> 0.6 and attention 0.9 -> 0.4 (the two timers overlap in master's GEMM
  attention). Then 24 tokens at that context: 13.4 -> 12.2 ms each, the matmuls 8.7 -> 8.2
  (0.80 GB per token at 92-97 GB/s), attention 4.1 -> 3.5, the LM head 1.9.
- Qwen3.5-9B q4, 736 tokens: 5.5 -> 3.4 ms per token, the matmuls 4.9 -> 2.7, attention and
  the Gated DeltaNet 0.5. Decoding 40-42 ms per token, the matmuls 36-37 of it: 4.46 GB per
  token at 120-123 GB/s.
- The 27B UD-Q3_K_XL, 736 tokens: 21.1 -> 14.7 ms per token, the matmuls 19.4 -> 12.8,
  attention and the Gated DeltaNet 1.5 -> 1.3. Decoding 143-150 ms per token, the matmuls
  133-140 of it (12.2 GB per token at 87-92 GB/s), the LM head 7, attention and the states 7.

So a prompt is the int8 GEMM (87% of the 27B's time, 79% of the 9B's, about half of Llama
1B's), which now runs at 3.3-4.6 TFLOP/s on 20 threads against 10 x 0.39-0.46 + 10 x 0.13-0.15
for its kernel on one core of each kind; and decoding is the reading of the weights.

What the machine gives:

- `membench`: 33.5 GB/s of plain reads on one thread, 63 on 2, 99-107 on 4, 128 on 8 and
  126-131 on 12 to 18; the bf16 matvec 127-134 GB/s on 12 to 18 threads. `matvec_bench` (a 2 GB
  ring of Q4_K matrices, so every call reads from memory): 5120 x 17408 at 65 / 107 / 102 /
  108 / 116 / 113 GB/s on 4 / 8 / 10 / 12 / 16 / 20 threads against 123-131 of plain
  streaming. The 9B q4 decodes at that wall (4.46 GB per token at 120-123 GB/s in the
  matmuls); the 27B UD-Q3_K_XL at 87-92 GB/s is short of it because its formats (Q3_K and the
  i-quants) cost more per byte: `kernel_bench`, 5120 x 17408, one token, ns per 256 weights on 20 threads / one
  Cortex-X925 / one Cortex-A725: Q4_K 1.01 / 5.1 / 13.4, IQ4_XS 1.01 / 4.8 / 13.8, Q3_K 1.02 /
  8.2 / 26.6, IQ3_XXS 1.04 / 12.6 / 31.4 (Q3_K's 110 bytes in 1.02 ns are 108 GB/s, IQ3_XXS's
  98 bytes 94 GB/s).
- The multiply-add instructions alone, operands in L1, one core (a C probe, GCC 13 `-O3`,
  eight accumulators), instructions per ns and products per ns on a Cortex-X925 / a
  Cortex-A725: `SDOT` with both operands loaded 7.3 and 116 / 3.4 and 55; `SDOT` by element,
  one load per four 14.6 and 233 / 5.5 and 88; `SMMLA` with both operands loaded 7.5 and 240 /
  2.9 and 94; SVE `SDOT` 7.0 and 112 / 2.9 and 46; `FMLA` 7.3 and 29 / 2.8 and 11; `BFDOT` 7.3
  and 58 / 3.3 and 27; `BFMMLA` 7.3 and 116 / 2.8 and 45. So `SMMLA` issues at `SDOT`'s rate
  here for twice the products (on Apple's cores at half the rate,
  [CPU round 3](#cpu-round-3-november-2026)), SVE at 128 bits gives what NEON gives, and the
  SMMLA GEMM's 458 GFLOP/s on Q8_0 is 229 G products/s, at the instruction's rate.
- Cores: a Cortex-A725 runs the int8 GEMM at a third of a Cortex-X925's speed (129 against
  394 GFLOP/s on Q4_K) and the f32 GEMM at 0.28x (41 against 146), where the kernel's
  `cpu_capacity` says 0.70.

Measured and not kept:

- **Keeping the slow cores off the end of a parallel region.** The pool hands out blocks one
  at a time, so a slower core takes fewer; what remains is a block taken by a slow core near
  the end, which the others wait for. A variant in which workers that find themselves on a
  Cortex-A725 (`sched_getcpu` against `cpu_capacity`) leave the last 30 blocks of a region to
  the others: pp512 / pp2048 1378 / 1068 against 1370 / 1029 (Llama 1B Q4_K_M), 1581 / 1202
  against 1546 / 1158 (Q8_0), pp512 299 against 302 and 296 against 289 (the 9B), 78.8 against
  76.2 (the 27B); decoding 119 / 120, 80.1 / 81.0, 23.9 / 25.2, 13.3 / 13.4, 7.2 / 7.2. From
  -1% to +4% on prompts and 0 to -5% on decoding, inside the spread of a shared machine: the
  pool is as it was.
- **10 threads**, one per Cortex-X925: the table above (0.78-0.92x on prompts, 0.83-1.0x
  decoding); pinned to those cores (`taskset`) master ran Llama 1B Q4_K_M at 612 / 542 tok/s
  and 108 decoding against 735 / 593 and 114 on 20 threads.
- **Transparent huge pages** for the weights (the system has them on `madvise`):
  `GLIBC_TUNABLES=glibc.malloc.hugetlb=1`, which makes malloc ask for them, changed neither
  the plain reads (128-131 GB/s on 12 threads and 34 on one, either way) nor the bf16 matvec
  (127 -> 134 on 12 threads, 133 -> 132 on 18): decoding is at the memory's rate, not the
  TLB's. Nothing was added to the loader.
- **SVE / SVE2 kernels**: 128-bit vectors that issue no faster than NEON's (the probe above).
- **bf16 instructions**: `BFMMLA` multiplies four times `FMLA`'s products per instruction at
  the same rate, but on operands rounded to bf16 (8 bits of mantissa), which is neither the
  exact GEMM nor the documented int8 rounding; no kernel was built on it.
- **Two tiles per call in the SDOT kernel** (8 chains instead of 4): +10% on a Cortex-X925 and
  +4% on a Cortex-A725 for Q4_K and Q8_0, 0.66x / 0.76x for Q6_K, whose sums per 16 inputs no
  longer fit the registers. Kept for the formats without them, where the CPU has no i8mm.
- **Other SMMLA tiles** (row pairs x token pairs per call, one Cortex-X925, Q4_K / Q6_K /
  Q8_0 GFLOP/s): 4 x 2, the one kept, 394 / 370 / 458; 4 x 3 399 / 328 / 433; 4 x 4 398 / 195
  / 428; 2 x 2 342 / 322 / 402; 2 x 3 366 / 360 / 434; 2 x 4 369 / 338 / 440.
- **Other blocks for the int8 GEMM** (20 threads, 256 tokens, Q4_K, 5120 x 17408, second of
  two passes): 32-row jobs with 512 columns 3.95 TFLOP/s, with 1024 columns 3.57, with 2048
  3.46; 16-row jobs 2.60; 64-row jobs 3.57-3.73. The 2048-wide shapes were within the noise
  of each other.

Where oxinfer is still behind or bound on this machine:

- **Decoding** is where a model's weights leave memory at 113-130 GB/s, and the low-bit
  formats do not reach that: the 27B UD-Q3_K_XL streams 87-92 GB/s, where the Q3_K and
  IQ3_XXS decode kernels take 1.6x and 2.5x Q4_K's time per weight on a Cortex-X925. Their
  unpackers are the place to look for that file; the Q4 and Q8 models are at the memory's
  rate.
- **The exact GEMM** stays 2.1-2.9x slower than the int8 one (pp512 661 against 1370 on Llama
  1B, 106 against 302 on the 9B, 30.8 against 76.2 on the 27B): an `FMLA` multiplies 4
  products where an `SMMLA` multiplies 32, and there is no SME here to make up for it.
- **Prompts** are at the SMMLA instruction's rate on the Cortex-X925s, so what is left is
  outside the GEMM: on Llama 1B the attention (0.4 of 1.1 ms per token at 2.5k tokens) and
  the dequantization of activations and rows around the kernel; and a Cortex-A725 adds a
  third of a big core where its two vector pipelines allow no more.
- Not measured here: mixture-of-experts files (their grouped GEMM takes the same int8 kernel),
  Gemma (whose prompt attention was `attention_prefill` already and still is), and anything
  with the machine to itself.

#### CPU decode: activations in int8 planes (December 2026)

The decode kernels multiply quantized weights with activations rounded to int8, one scale per
block of 32 (per 256 for the K-quants): 7 bits a value, 1e-2 of a product. They can now take
an input as several planes (`quant::ActPlanes`, `quant::QAct::planes`): the usual rounding,
then the rounding of what it left with a scale of its own, 127 times smaller, and again; two
planes are 7e-5 of a product's scale from the float product and three 4e-7 (every quantized
weight type: `ggml::tests::activation_planes_are_nearly_exact`). A token's planes are rows of
the same kernels' activations (`decode_rows`: P times the tokens, each weight block unpacked
once for all of them, the outputs added in the planes' order), so nothing was written per
weight format, each token of a pass keeps the bits of its one-token step, and one plane is
the code as it was. On x86-64 a token's planes take the kernel of four rows at a time, which
was written for one token and now takes up to three (`kernels_ggml_x86::rows4`; the
one-row kernel it replaces there took 1.6 to 2.9 times as long for two planes of a
block-of-32 format, 141 against 88 us for NVFP4 and 234 to 244 against 120 to 127 for Q8_0,
and it also serves ordinary passes of 2 and 3 tokens on CPUs without AVX-512 VNNI, to the
same bits; `OXINFER_ROWS4_TOKENS=1` is the one-row kernel).

What a plane costs, a 2304 x 2304 matvec over a ring of matrices larger than the caches
(`examples/matvec_bench TYPE THREADS 2304x2304`, `OXINFER_ACT_PLANES=1/2/3`; two rounds, us):

| | 1 plane | 2 | 3 |
|---|---:|---:|---:|
| Threadripper 9970X, 8 threads: NVFP4 | 68 / 74 | 88 / 87 | 111 / 110 |
| Q8_0 | 111 / 109 | 126 / 121 | 139 / 154 |
| Q4_K (activations per 256) | 53 / 58 | 57 / 58 | 60 / 62 |
| Q6_K | 85 / 85 | 96 / 95 | 120 / 120 |
| 32 threads: NVFP4 | 72 / 73 | 85 / 89 | 98 / 102 |
| Q8_0 | 88 / 84 | 99 / 99 | 113 / 119 |
| DGX Spark, 20 threads: NVFP4 | 34 | 37 | 42 |
| NVFP4, 2304 x 1152 | 23 | 30 | 38 |

The x86-64 kernels are bound by their arithmetic at these sizes (36 to 65 GB/s where the
machine streams 75 to 82), so a plane is 12 to 27% of a block-of-32 matvec and 5 to 8% of a
Q4_K one; a DGX Spark's decoding is bound by the weights' bytes (5.4 GB a token at 100 GB/s
over 20 threads) and three planes cost a token 5 to 10% there (Inkling-2-Mini, the first
model that took them by default: [inkling.md](inkling.md#verification), with what they buy,
a decode step 4e-11 in KL from the float pass where it was 1e-3, and no token routed to
another expert). Passes of several tokens pay each plane in full on both.

Other models keep one plane (DeepSeek V4 / V4.1 take two since, for their steps and on aarch64
for their prompts' passes: [what one plane did there](deepseek-v4.md#deepseek-v41-flash-1214-ad-mxfp4-on-the-real-weights));
`OXINFER_ACT_PLANES=2` or `3` gives them to every model's decode
products (four digits: dense matrices, the experts' gate / up, their down, a dense MLP's
down). Their tiny checkpoints pass their tests with one, two and three planes (the whole
library suite, x86-64). On the Spark (`examples/decode_kl MODEL TEXT 256`: 256 tokens decoded
one at a time against the same tokens on the f32 prompt GEMM, the next-token distribution
every 8 tokens; two rounds in turn):

| CPU decode, 1 / 2 / 3 planes | mean KL from the float pass | same top token of 32 | tok/s |
|---|---|---|---|
| Llama-3.2-1B Q4_K_M | 5.1e-4 / 9.0e-9 / 2.5e-11 | 32 / 32 / 32 | 126-128 / 121-122 / 111-113 |
| Llama-3.2-1B Q8_0 | 6.5e-4 / 8.4e-9 / 1.6e-11 | 30 / 32 / 32 | 82 / 81 / 80 |
| Qwen3.5-0.8B (int8 from the release) | 1.6e-3 / 1.1e-8 / 1.0e-11 | 32 / 32 / 32 | 105-114 / 102-113 / 99-108 |
| Qwen4-35B-A3B UD-Q4_K_M | 2.2e-2 / 5.6e-4 / 9.4e-12 | 29 / 32 / 32 | 27.0 / 25.1-25.8 / 23.8-24.6 |

A model without a router loses 5e-4 to 2e-3 to one plane and nothing discrete; Qwen4-35B-A3B
routes its tokens as Inkling-2 does and is 2e-2 away with one plane (a median of 1.6e-2: most
positions, not a few), still 9e-5 to 6e-4 with two (a median of 1e-7 and a few positions of
1e-3 to 1e-2) and the float pass with three, for 4 to 7% and 9 to 12% of its decode speed
there.

**December 15: real weights on x86-64, Qwen4, the prompt, passes.** Decoded with
`examples/planes_check` (a prompt on the float kernels, 200 greedy tokens with each number of
planes, the float pass of the prompt and the text as the reference; seven prompts, six of 24
to 73 tokens and one of 430 to 460). DGX Spark: 20 threads, load 14 to 20 from the job itself.
Threadripper 9970X: 16 threads on cores 0 to 15, other sessions' jobs at load 50 to 175
throughout, so the best of its rounds and ratios only.

| 1 / 2 / 3 planes | mean KL of a step, the texts | texts parting from the float pass's | tok/s |
|---|---|---|---|
| Inkling-2-Mini AD-Q4_K, Spark, 7 texts | 3.0e-4 to 4.0e-3 / 3.3e-10 to 1.1e-4 / 8.2e-12 to 1.5e-4 | 3 / 0 / 2 | 21.3-22.2 / 20.0-20.9 / 19.0-20.0 |
| Inkling-2-Mini AD-Q4_K, 9970X, 7 texts | 5.9e-4 to 5.2e-3 / 1.4e-9 to 1.3e-4 / 1.7e-11 to 1.5e-4 | 5 / 1 / 1 | 8.5 / 7.8 / 7.1 and 7.8 / 6.7 / 6.1 (two prompts, best of 3 rounds) |
| Qwen4-35B-A3B UD-Q4_K_M, Spark, 7 texts | 1.8e-3 to 2.9e-2 / 7.5e-6 to 3.7e-3 / 1.6e-10 to 5.8e-5 | 6 / 4 / 0 | 26.4-27.4 / 24.5-25.6 / 23.1-24.2 |

(The text that parts with two and three planes on the 9970X does so at the step where one
of the Spark's two three-plane texts does, which points at a tie rather than the rounding.)
Two planes still move
routes on both CPUs and both models (Inkling-2: a step of 3e-4 to 1e-2 in four of the seven
texts on the Spark, 8 steps of 200 in the story and 39 of 460 positions of a prompt fed
through the decode kernels on the 9970X, none with three), and a third costs the 9970X about what the second does (6 to
14% then 10 to 21% of the decode speed, where the Spark pays 5 to 7% and 9 to 11%). The
defaults since: **three planes for Inkling-2 on every CPU** and **for Qwen4's routed models**
(two for the output head; `OXINFER_INKLING_ACT_PLANES`, `OXINFER_QWEN_ACT_PLANES`, a field of
each model). Qwen4 was not decoded on x86-64.

The prompt's matmuls round their activations to int8 once under the engine's default
(`fast`), which is one plane: each position's next-token distribution against the float
GEMM's, and what the steps after it are worth (Spark; three-plane steps, 200 tokens):

| prompt GEMM | Inkling-2: mean KL (short prompts; the long one, same top token of 460) | texts parting, of 7 | tok/s, the long prompt | Qwen4: mean KL (short; long, same top of 430) | texts parting | tok/s, long |
|---|---|---|---|---|---|---|
| `fast` | 1.3e-3 to 5.2e-3; 3.9e-3, 446 | 6 | 132 to 133 | 5.3e-3 to 4.3e-2; 2.0e-2, 401 | 5 | 170 |
| `int8x2` | 1.4e-9 to 5.8e-4; 2.5e-5, 458 | 3 | 91 | 7.6e-9 to 1.8e-2; 1.2e-3, 421 | not run | 110 |
| `f32` | 0 | 2 | 72 to 73 | 0 | 0 | 104 to 105 |

Both read their prompts with the exact kernels on the CPU now (`inkling::PROMPT_GEMM`,
`qwen::ROUTED_PROMPT_GEMM`, a `prompt_gemm` field of each model, applied where no GEMM was
chosen: `OXINFER_PREFILL_GEMM=fast` is the choice before): 45% and 39% of a long prompt's
speed on the Spark, 43% for Inkling-2 on the 9970X (68 to 72 -> 39 to 41 tok/s, where
`int8x2` was the float GEMM then). Every other model's prompt is as it was.

A pass of several tokens has its tokens times the planes for rows, and beyond the 16 of the
multi-token kernels it ran a token's rows at a time. Runs of whole tokens through the
multi-token kernels are possible now (`decode_rows`, `quant::QAct::row_groups`,
`OXINFER_PLANE_GROUP_ROWS`; the same bits in every arrangement:
`ggml::tests::activation_planes_are_nearly_exact`) and were slower in every measurement, so
the default is what it was (Inkling-2-Mini AD-Q4_K on the Spark, a 7-token pass with three
planes: 221 to 228 ms a token at a time, 259 to 262 in runs of 12 + 9 rows, 274 to 294 in
runs of 9, 6 or 3; two planes, 14 rows at once 176 to 177, a token at a time 187 to 190; one
plane 112 to 113; the table is in [inkling.md](inkling.md#verification)).

Other families, on tiny random checkpoints only (Spark; three random prompts of 48 tokens, 64
greedy steps each with the matrices as Q8_0; mean KL of a step from the float pass, and
steps with the float pass's top token of 64):

| tiny checkpoint | 1 plane | 2 planes | 3 planes |
|---|---|---|---|
| Inkling-2 (`inkling::tiny`) | 2.4e-1 to 3.8e-1, 5 to 13 | 6.9e-8 to 1.9e-2, 56 to 64 | 2.2e-10, 64 |
| Qwen4 routed (`qwen::tiny::write_qwen4`) | 2.8e-6 to 2.9e-6, 63 to 64 | 5.1e-11 to 5.3e-11, 64 | 1.6e-11 to 1.7e-11, 64 |
| Qwen routed (`qwen::tiny`) | 5.0e-5 to 6.3e-5, 61 to 62 | 7.2e-10 to 4.2e-7, 63 to 64 | 1.1e-11 to 1.2e-11, 64 |
| Qwen dense (`qwen::tiny`) | 4.5e-5 to 9.8e-5, 60 to 63 | 6.2e-10 to 8.4e-10, 64 | 1.2e-11, 64 |
| MiniCPM (`minicpm::tiny`) | 8.6e-3 to 1.6e-2, 58 | 6.8e-9 to 7.4e-9, 64 | 2.1e-10 to 2.2e-10, 64 |
| GLM-5.3-Flash (`tools/glm5_tiny.py --flash`) | 8.0e-4 to 2.3e-3, 55 to 58 | 1.4e-10 to 1.5e-10, 64 | 1.0e-13 to 1.3e-13, 64 |
| Gemma MoE (`tools/moe_lora_tiny.py`, the model alone) | 3.3e-2 to 4.3e-2, 43 to 48 | 6.2e-8 to 1.2e-7, 64 | 1.1e-11 to 1.4e-11, 64 |

A tiny random model does not tell the families apart: the dense one loses as much to one
plane as the routed one beside it, the tiny Qwen4 a thousandth of what the real file does, and
the tiny Inkling-2 a hundred times more. So these say that two and three planes work in each
family's kernels (their lib tests pass with one, two and three as well) and nothing about
its default: GLM-5.3-Flash and the Gemma MoE keep one plane until a real file of theirs is
decoded this way. Not surveyed: Mistral Large 4 (its tiny generator needs a converter the
machine's `transformers` does not have), ERNIE and DeepSeek V4 (their tiny checkpoints have
widths that are not multiples of 32, so their matrices do not quantize at load; DeepSeek's
planes are another change's).

**December 15, later: the prompt GEMM's planes on x86-64, a third plane, the other
families.** The int8 prompt GEMM of x86-64 (AVX-512 VNNI, `vpdpbusd`) takes one to three
activation planes as the aarch64 one does, with the same planes (a plane's step is 1/254 of
the one before; each kernel is held to the scalar form of the planes by a test, and to the
float product: 1e-4 of the output's scale with two planes, 3e-6 with three). `int8x3` is a
kernel of its own on both (`--prefill-gemm int8x3`). The GEMM alone
(`examples/gemm_bench`, 4096 x 4096, 512 tokens, GOP/s, best of 7 interleaved rounds, two
runs; 9970X: 16 threads on cores 16 to 31 beside other sessions' jobs at load 107 to 118;
Spark: 20 threads, load 5 to 6):

| | 9970X `f32` | `int8` | `int8x2` | `int8x3` | Spark `f32` | `int8` | `int8x2` | `int8x3` |
|---|---|---|---|---|---|---|---|---|
| Q8_0 | 2492-2760 | 6586-7544 | 3531-4047 | 1852-2100 | 1398-1407 | 4604-4608 | 2047-2087 | 1387-1404 |
| Q4_K | 2607-2659 | 6998-7343 | 4249-4307 | 2253-2296 | 1601-1609 | 4106 | 1938-1940 | 1327-1333 |
| Q6_K | 2655-2673 | 6388-6525 | 2433-2450 | 1143-1157 | 1405-1408 | 3877-3966 | 1702-1713 | 1178-1181 |
| Q4_0 | 2432-2652 | 7436-7597 | 3909-4031 | 2043-2047 | 1603-1612 | 4759-4770 | 2099-2122 | 1393-1398 |

Two planes are 1.4 to 1.6 times the float GEMM on the 9970X (0.92 on Q6_K, the format with a
scale per 16 values) and 1.2 to 1.5 on the Spark; three are 0.74 to 0.86 of it on the 9970X
(0.43 on Q6_K) and 0.83 to 1.0 on the Spark. At 16 to 128 tokens on the 9970X (same cores, load
82 to 84, one run) `int8x2` is 1.2 to 1.7 times `f32` on Q8_0 and Q4_K and 0.88 to 1.02 on Q6_K,
and `int8x3` 0.44 to 0.93 of it: never the faster one there. One thread, 2048 x 2048 x 256,
Q8_0: 247 / 696 / 332 / 166.

DeepSeek V4 / V4.1 take the two-plane GEMM for a prompt's passes on x86-64 as on aarch64
since (`DeepSeek4Model::exact_prefill`): the tiny V4.1 with int8 matrices reads prompts of 8
to 64 tokens within 1.1e-4 of the float pass's logits (0.31 with one plane), a 40-token
prefill within 6.6e-5 (0.32), and its steps after a pass cut at eleven places are 6.4e-5
away (0.26 with one plane): `deepseek4::v41::tests::steps_reach_the_float_pass_cpu`. The
real files were not run on x86-64: 82.5 GB over a link shared at 9 MB/s to a machine at
load 100.

Inkling-2 and Qwen4 again, with the third plane as a prompt GEMM (Spark, 20 threads, the
load the job's own: 5 to 19; another set of seven prompts than above, six of 16 to 86 tokens
and one of 471 (Inkling-2) or 457 (Qwen4); the steps are three-plane steps, 200 greedy
tokens, and what is counted is the texts that part from the float pass's):

| prompt GEMM | Inkling-2-Mini AD-Q4_K: mean KL of a position (short prompts; the long one, same top token of 471) | texts parting, of 7 | tok/s: short, long | Qwen4-35B-A3B UD-Q4_K_M: mean KL (short; long, same top of 457) | texts parting | tok/s: short, long |
|---|---|---|---|---|---|---|
| `fast` (one plane) | 5.3e-4 to 3.7e-3; 6.1e-3, 450 | 5 (steps 177, 3, 15, 191, 54) | 45 to 87; 127 to 128 | 4.1e-3 to 3.1e-2; 3.8e-2, 424 | 6 (41, 4, 18, 0, 17, 21) | 77 to 139; 165 to 166 |
| `int8x2` | 8.7e-10 to 4.6e-5; 2.0e-4, 469 | 1 (58, the long one) | 35 to 60; 92 | 5.0e-9 to 2.8e-4; 3.1e-3, 451 | 3 (103, 19, 30) | 66 to 104; 122 to 123 |
| `int8x3` | 1.3e-11 to 9.3e-7; 1.4e-11, 471 | 0 | 30 to 49; 74 | 3.3e-11 to 5.4e-11; 6.7e-11, 457 | 2 (103, 44) | 55 to 83; 99 |
| `f32` | 0 | 0 | 24 to 46; 74 | 0 | 2 (103, 44) | 41 to 76; 93 to 94 |

Three planes give the float prompt's texts on both models (the two Qwen4 texts that part after a
float prompt part at the same steps after three planes, with the same mean KL of their steps to
three digits: the three-plane steps' own distance, not the prompt's), and two planes still do
not. Prompt by prompt the three-plane GEMM is 1.04 to 1.23 times the float one on Inkling-2's
short prompts and 1.07 to 1.34 times on Qwen4's, as fast on Inkling-2's long prompt and 1.06
times on Qwen4's (more than the GEMM alone at 512 tokens says: the models' matrices and prompts
are not the benchmark's). So the routed models' prompt GEMM is **`int8x3` on an aarch64 CPU
without SME** (other than Apple's, below) and the exact kernels elsewhere (`kernels::routed_prompt_gemm`, which
`inkling::default_prompt_gemm` and `qwen::default_prompt_gemm` return): on x86-64 the three
planes are slower than the float GEMM at every length of the GEMM alone (no real file was read
there this time), and with SME the exact kernels are the SME ones, where three planes were not
measured. (Not on Apple's CPUs either, since the next paragraph.)

**An Apple CPU: the M3 Ultra, December 16.** The same check on a Mac Studio (M3 Ultra, 24
performance and 8 efficiency cores, no SME; `--device cpu`, 32 threads, the machine's live
server idle beside it; Inkling-2-Mini AD-Q4_K; another set of seven prompts, six of 21 to 48
tokens and one of 542; `examples/planes_check`, 200 greedy three-plane steps, two rounds of
each prompt GEMM in turn, which agree within 9%):

| prompt GEMM | mean KL of a position: the six short prompts; the long one, same top token of 542 | texts parting from the float text, of 7 (at step) | prompt tok/s: short, long |
|---|---|---|---|
| `fast` (one plane) | 7.1e-4 to 3.5e-3; 4.6e-3, 528 | 6 (144, 8, 8, 9, 53, 172) | 73 to 100; 209 to 211 |
| `int8x2` | 1.1e-9 to 1.7e-9 on five and 1.4e-4 on one; 4.1e-5, 542 | 1 (47) | 59 to 80; 164 |
| `int8x3` | 1.3e-11 to 2.1e-11 on five and 1.4e-4 on the same one; 1.5e-11, 542 | 2 (47, 175) | 50 to 66; 131 to 132 |
| `f32` | 0 | 1 (175) | 48 to 65; 134 |

The steps after a prompt run at 27.6 to 28.3 tok/s after the short prompts and 24.2 to 24.4
after the long one, whatever read the prompt. The text that parts at step 175 after the float
prompt is the three-plane steps' own (6.7e-4 in mean KL over its 200 steps, 1e-10 on the
other six), and it parts at the same step after `int8x3`. The one at step 47 is another
matter: that prompt (26 tokens) is 1.4e-4 from the float pass with two planes and with three
alike, the same figure to three digits (1.9e-2 of the logits' scale, where a third plane
leaves 2e-6 on the other prompts), so it is not a plane's rounding; it reads as one position
whose experts both int8 GEMMs choose otherwise than the float one (not looked into further,
and these prompts were not run on the Spark). What decides here is the speed: prompt by
prompt the three planes are 1.00 to 1.08 times the float GEMM on the short prompts and 0.98
times on the long one, where the Spark had 1.04 to 1.23 and 1.00. On this CPU the float GEMM
is as fast as three int8 planes, so there is nothing to take a rounded prompt for:
`kernels::routed_prompt_gemm` returns the exact kernels on Apple's CPUs (`target_vendor =
"apple"`) since, with or without SME, for Inkling-2, the routed Qwen4 models and Gemma 4
26B-A4B alike (only Inkling-2 Mini was read; Qwen4-35B-A3B and Gemma 4 26B-A4B take the
same GEMM by the same rule, on the Spark's figures for their accuracy and this machine's for
the two GEMMs' speeds). `--prefill-gemm int8x3` or `fast` selects the others as before. The
lib tests of the families (`inkling`, `qwen`, `gemma`, `deepseek4`, `kernels`, `quant`,
`ggml`: 206 tests) pass there with `OXINFER_ACT_PLANES` unset, 2 and 3 (in one run of eight
with it unset, `inkling::train::tests::gradient_window` found two gradients it holds equal
1e-7 apart; it passed in the seven others and six times alone. The cause, found on December
17: the transposed product of the backward pass (`lin_t` in `inkling_train.rs`) summed its
rows in as many parts as the pool had threads, and other lib tests swap the process's pool
for one of 1 to 4 threads while they run, so the two backward passes the test compares could
sum in different orders. The parts are now 32 whatever the pool, added in order: the same
bits with 1, 2, 3, 5, 8 and 24 threads, test `gradients_do_not_depend_on_the_thread_count`,
which fails with the old partition at 2 threads as `gradient_window` beside it does), and so
do the macOS-only integration tests (`deepseek41_dspark_metal`, `gemma_moe_gpu`, `gpu_chain`,
`inkling_draft_metal`, `inkling_exact_metal`, `metal_split_attention`, `qwen4_metal`: 15
tests), `gemma_moe_gpu` with Gemma's three CPU planes.

Qwen4-35B-A3B on the CPU against CUDA (the same Spark, UD-Q4_K_M, the seven prompts, 200
greedy tokens with `examples/qwen_greedy_dump`, which reads the prompt with the prompt's
kernels now; load 2 to 11): the CPU with its defaults (three planes, the prompt on `int8x3`)
writes the same 200 tokens as with the prompt on the float GEMM in all seven (logits within
3e-4 in six; 2.1 at one step of the seventh, without another token). CUDA writes the CPU's
text in one of the seven and parts in six, after 11, 25, 19, 1, 18 and 13 tokens, where the
CPU has its token ahead by 0.02 to 0.47 and CUDA the other by 0.003 to 0.47; over the steps
before they part the two devices' logits are 1.3 to 2.9 apart. With CUDA's prompt on its f16 GEMM
(`OXINFER_PREFILL_GEMM=exact`) the six part after 11, 46, 55, 17, 18 and 13 tokens, 1.3 to
3.7 apart before. So what is between the two devices is CUDA's own rounding (f16 operands,
int8 rows in its decode plans), not the CPU's: nothing was changed on the CUDA side here.

The other routed families, by `planes_check` (steps with one, two and three planes after a
float prompt, the same after a `fast` prompt, and the prompt GEMMs):

**Gemma 4 26B-A4B** (`ggml-org/gemma-4-26B-A4B-it-GGUF:Q4_0`, 14.6 GB; Spark, 20 threads,
load 0 to 20, the job's own; the seven prompts, 16 to 85 tokens and 456):

| 200 greedy steps after a float prompt | 1 plane | 2 planes | 3 planes |
|---|---|---|---|
| mean KL of a step from the float pass, the seven texts | 4.0e-3 to 1.2e-1 | 3.2e-6 to 2.2e-2 | 2.7e-11 to 6.1e-5 |
| steps of the 1400 more than 1e-4 away | 1146 | 438 | 7 |
| steps with another top token | 12 | 1 | 0 |
| texts that part from the float pass's (at step) | 5 of 7 (2, 1, 2, 0, 80) | 1 of 7 (75) | 0 of 7 |
| tok/s: the short prompts, the long one (two rounds in turn) | 36.0 to 38.1, 30.6 to 31.7 | 34.7 to 35.9, 30.1 to 30.2 | 31.9 to 34.1, 27.5 to 28.9 |

| prompt GEMM | mean KL of a position, the six short prompts | the long prompt: mean KL, same top token of 456 | texts parting after it, of 7 (three-plane steps) | tok/s: short prompts, the long one |
|---|---|---|---|---|
| `fast` (one plane; the engine's default) | 4.6e-1 to 2.6 | 5.1e-1, 275 | 6 (four from their first token) | 133 to 219, 178 to 181 |
| `int8x2` | 1.1e-3 to 1.9e-1 | 3.1e-2, 414 | 4 (two from their first token) | 93 to 134, 135 to 138 |
| `int8x3` | 1.8e-9 to 7.1e-4 | 1.5e-9, 456 | 0 | 72 to 100, 106 to 107 |
| `f32` | 0 | 0, 456 | 0 | 33 to 70, 98 to 100 |

One plane costs this model more than the two above: a prompt's positions are 0.5 to 2.6 in
mean KL from the float pass, with another top token at 181 of the long prompt's 456 positions
and at 17 of a short one's 27 (the decode kernels with one plane give the same on a prompt
fed seven tokens at a time, 2.3 and 1.4 on two prompts: it is the rounding, not the GEMM),
and four of the seven texts start with another token. Two planes leave one text in seven
parting in the steps and four after the prompt; three give the float pass's text in all
seven, after a float prompt and after `int8x3`. So the Gemma models with routed experts take
**three planes** (two for the output head) and the routed models' prompt GEMM by default
(`model::MOE_DECODE_PLANES`, `model::default_prompt_gemm`, the `act_planes` and
`prompt_gemm` fields of `Model`; `OXINFER_GEMMA_ACT_PLANES=1` and
`OXINFER_PREFILL_GEMM=fast` are what was before; since December 19 a dense model of that
family, CellGemma E4B, takes **two planes** on its steps and keeps the fast prompt GEMM, for
1 to 9% of its decode speed: [CellGemma](cellgemma.md#the-cpus-steps-in-two-planes), which
also has what one plane costs MiniCPM5, Llama, Orpheus, Qwen3.8 and Raon). With these defaults on the Spark: 32.2 to
33.8 tok/s on the short prompts and 27.0 to 27.9 on the long one (10 to 12% under one
plane), and a prompt at 72 to 100 and 106 to 107 tok/s where `fast` read it at 133 to 219
and 178 to 181 (the float GEMM: 33 to 70 and 98 to 100, so three planes are 1.4 to 2.2 times
it on the short prompts and 1.07 times on the long one). Not measured on x86-64, where this
model's prompt takes the exact kernels as the two others' do (the file is 14.6 GB behind a
link of 4.6 MB/s to that machine), nor with SME. The dense Gemma models are as they were.

Not run on real files: GLM-5.3-Flash (its smallest GGUF is 109 GB), DeepSeek V4 (82.5 GB,
no longer on the Sparks) and Mistral Large 4.

Tiny random checkpoints of the three families that had none that quantized (Spark, 20
threads, load 2; three random prompts of 48 tokens, 64 greedy steps, matrices as Q8_0; mean
KL from the float pass, and steps or positions with the float pass's top token):

| tiny checkpoint | steps: 1 plane | 2 planes | 3 planes | prompt: `fast` | `int8x2` | `int8x3` |
|---|---|---|---|---|---|---|
| ERNIE 5.5 (`tools/ernie55_tiny.py --wide`) | 9.0e-1 to 1.2, 17 to 23 of 64 | 2.5e-6 to 1.4e-2, 63 to 64 | 2.0e-9 to 2.1e-9, 64 | 6.5e-1 to 9.9e-1, 11 to 20 of 48 | 3.6e-6 to 4.5e-6, 48 | 6.1e-10 to 8.0e-10, 48 |
| Mistral Large 4 (`tools/mistral4_tiny.py`) | 2.4 to 4.4, 5 to 11 | 6.9e-7 to 1.4e-6, 64 | 3.0e-10 to 4.3e-10, 64 | 8.6e-1 to 1.3, 16 to 24 | 1.4e-6 to 3.5e-2, 47 to 48 | 2.4e-10 to 4.8e-10, 48 |
| DeepSeek V4 (`deepseek4::tiny`, hidden 256) | 1.2e-2 to 2.9e-2, 62 | 6.9e-9 to 7.6e-9, 64 | 8.8e-12 to 1.2e-11, 64 | 7.2e-3 to 1.7e-2, 44 to 47 | 8.3e-9 to 1.3e-8, 48 | 4.5e-12 to 6.4e-12, 48 |
| DeepSeek V4.1 (`deepseek4::v41::tiny`, hidden 256) | 4.3e-2 to 1.6e-1, 55 to 60 | 1.1e-8 to 1.4e-8, 64 | 2.6e-11 to 3.4e-11, 64 | 1.2e-2 to 2.3e-1, 42 to 47 | 1.2e-8 to 1.5e-8, 48 | 1.1e-11 to 1.4e-11, 48 |

With one plane every text of the twelve parts from the float pass's (steps 0 to 29), as
every text does after a `fast` prompt whatever the steps' planes; with two planes one of the
twelve parts (ERNIE, step 47), with three none. The tiny DeepSeek models give the same on
the 9970X (two planes 6.7e-9 to 1.3e-8 and 64 of 64, the two-plane prompt 8.6e-9 to 1.5e-8).
As above, these say that the planes work in each family's kernels and not what a real file
loses: ERNIE and Mistral Large 4 keep one plane (the ERNIE generator's low ranks are 64 with
`--wide`, so that its matrices quantize; Mistral's needs the converter of `transformers`'
main branch, which no release up to 5.24.0 ships: loaded from that file by path, the
generator writes the checkpoint).

**December 16: the planes on CUDA, Qwen4.** The CUDA plans rounded a row to one int8 plane
(decode matvecs, prompt GEMMs) and ran a prompt's attention on f16 operands, which left
Qwen4-35B-A3B's texts the CPU's in one of seven prompts. A graph can now ask for planes
(`Graph::act_planes`; the Qwen4 graph asks for the model's three, the generic graph for its
model's, which is Gemma 4 26B-A4B's three): `dq8_p` rounds a row to them and the int8
matvecs of the steps take the planes of a row against one unpacking of each block of the
weights. That is the default. The prompt keeps its fast kernels by default; with
`--prefill-gemm exact` (`prefill_gemm`, `OXINFER_PREFILL_GEMM`: the setting of the CPU's
prompt kernels) a prompt plan of such a graph runs its dense matmuls and its grouped experts
on the exact GEMM (`gemmi_K`, `gemmix_K`) and its tensor-core attention with each operand as
two f16 halves. DGX Spark, UD-Q4_K_M, seven prompts of 200 greedy tokens, `parity_bench` best
of 3 in three rounds (load 2 to 6):

| CUDA | texts that are the CPU's | mean KL of a step from the CPU's float pass | pp512 | pp4096 | tg128 |
|---|---|---|---:|---:|---:|
| one plane, f16 attention (before; `OXINFER_CUDA_ACT_PLANES=1`) | 1 of 7 | 8.2e-4 to 2.6e-2 | 1943 to 1964 | 2322 to 2343 | 60.6 to 60.7 |
| **default: three planes in the steps, the fast prompt** | 3 of 7 | 5.2e-10, 2.5e-4; 8.3e-4 to 1.2e-2 on five | 1944 to 1973 | 2307 to 2351 | 58.4 |
| **`--prefill-gemm exact`: the precise prompt too** | **7 of 7** | **the CPU's (3.1e-10 to 1.0e-9; 2.5e-4, 1.5e-3)** | 1143 to 1149 | 1426 to 1429 | 58.4 to 58.5 |
| `--prefill-gemm int8x3` (the int8 GEMMs once per plane) | 7 of 7 | the CPU's | 816 | 994 | |
| `--prefill-gemm int8x2` | 4 of 7 | 2.1e-9 to 5.7e-3 | 1139 | 1359 | |
| every product exact (`OXINFER_METAL_MMA=0`) | 7 of 7 | the CPU's | 356 | 337 | 51.4 |

The steps lose 4% (10% with MTP: 87.5 -> 78.7). The precise prompt costs 39 to 41% of the
prompt speed, and no part of it is enough alone (the dense matmuls, the experts or the
attention back on the fast kernels, or planes in a part of the layers only: 3 to 6 of 7), so
it is a setting and not the default
([qwen4.md](qwen4.md#cuda-in-the-cpus-planes-december-16) has the attribution, part by part,
and the switches). Graphs without planes are unchanged: Qwen3.8-27B UD-Q4_K_M gives
master's logits bit for bit, Inkling-2-Mini AD-Q4_K master's figures against the CPU.

Gemma 4 26B-A4B (ggml-org's Q4_0, the same machine and prompts; its CPU side has three planes
since December) takes the same setting through the generic graph. Q4_0 has no int8 matvecs on
CUDA, so its steps were float products already and the planes change nothing there; its
prompt was the difference:

| CUDA, Gemma 4 26B-A4B Q4_0 | texts that are the CPU's (parting at step) | pp512 | pp4096 | tg128 |
|---|---|---:|---:|---:|
| before (`OXINFER_CUDA_ACT_PLANES=1`) | 4 of 7 (111, 3, 69, 1) | 1912 to 1948 | 894 to 898 | 66.9 to 67.4 |
| **default** (the same kernels) | 4 of 7 (111, 3, 69, 1) | 1914 to 1934 | 890 to 904 | 67.6 to 67.9 |
| **`--prefill-gemm exact`** | 6 of 7 (111) | 1390 to 1393 | 777 | 67.6 to 67.7 |

The precise prompt costs 28% at 512 tokens and 14% at 4096, so it stays a setting here too
([gemma-4-26b.md](gemma-4-26b.md#cuda-the-precise-prompt-december-16)).

#### Earlier comparisons (llama-server, op-by-op Metal prefill)

Same GGUF file in both engines, same prompt tokens (llama.cpp gets the text oxinfer's chat
template produces), greedy, 256 generated tokens (fewer when the model ends its turn) after a
short code prompt and a short prose prompt, plus prompt processing of 512 and 2048 tokens.
llama.cpp is commit 4df29be4 with HauhauCS's FastMTP patch, driven through `llama-server`
(one warm-up request per server start); oxinfer runs as a fresh CLI process per measurement.
M5 Max, 18 cores, 128 GB, with other jobs running: runs alternate between the engines, each
configuration ran 3 times, cells are the median with [min-max], and the load average is
recorded per run (medians 9-15 here; tok/s of the CPU-only rows varied by 2x during a heavier
spell, so treat small differences as noise). "Metal" is llama.cpp's default (every layer on the
GPU) and, in the tables of this section, oxinfer with prefill GEMMs on the GPU and everything else
on the CPU, which was its default before GPU decoding (see
[Decoding on the GPU](#decoding-on-the-gpu) for the current default); "CPU" is
`--device none -ngl 0` / `--device cpu` with each engine's default thread count (llama.cpp 6,
oxinfer 18). The oxinfer default and speculative rows were rerun after the Metal matrix-unit
prefill and the multi-token GGUF decode kernels landed (load ~11-12); the oxinfer CPU rows and
the llama.cpp rows are from the earlier runs.

Qwen3.8-27B (HauhauCS Aggressive, `Q4_K_P`, 17.9 GB; speculative rows use the embedded MTP
head, or the 32k-vocabulary FastMTP sidecar with `--mtp-from`):

| Engine | pp512 tok/s | pp2048 tok/s | Decode, code | Decode, prose | Drafts accepted (code / prose) |
|---|---|---|---|---|---|
| llama.cpp Metal | 650 [620-703] | 577 [538-720] | 24.2 [23.3-26.2] | 24.9 [24.1-25.2] | |
| llama.cpp Metal, MTP depth 2 | | | 29.5 [22.5-30.4] | 22.0 [19.9-22.7] | 84% / 61% |
| llama.cpp Metal, MTP depth 3 | | | 34.2 [26.0-35.3] | 24.0 [19.2-28.5] | 76% / 49% |
| llama.cpp Metal, FastMTP depth 3 | | | 37.7 [32.1-39.0] | 25.3 [22.5-26.9] | 78% / 42% |
| llama.cpp CPU | 20.8 [18.9-21.2] | 19.0 [18.9-20.4] | 6.7 [6.2-6.9] | 6.8 [6.3-6.9] | |
| oxinfer (Metal prefill) | 234 [233-252] | 209 [204-233] | 11.6 [11.1-12.0] | 11.7 [10.5-12.3] | |
| oxinfer `--mtp` | | | 21.0 [19.6-21.4] | 15.2 [14.7-15.2] | 80% / 50% |
| oxinfer `--mtp-from` FastMTP | | | 21.5 [21.2-22.3] | 15.0 [14.4-15.1] | 78% / 46% |
| oxinfer CPU | 24.2 [21.4-27.8] | 23.3 [20.8-27.2] | 10.6 [10.3-11.9] | 11.5 [10.8-11.8] | |

(`llama-bench` on the same file in a quiet moment: pp512 744, pp2048 642, tg256 25.5 tok/s.)

Llama-3.2-1B-Instruct (bartowski) and Orpheus 3B (text generation through the chat template, so
the code / prose replies are short: 29-33 tokens for code on Orpheus Q4_K_M; Orpheus Q8_0 replies
only 2-31 tokens and is left out), llama.cpp built from source (ggml 0.20.0), load average 6-8,
3 runs each, CPU rows with each engine's default thread count as above. llama.cpp gets token
ids (no second BOS):

| Model | Engine | pp512 tok/s | Decode, code | Decode, prose |
|---|---|---|---|---|
| 1B Q4_K_M | llama.cpp Metal | 16323 [16266-16451] | 404 [400-423] | 406 [404-408] |
| | llama.cpp CPU | 582 [529-613] | 162 [72-165] | 161 [71-166] |
| | oxinfer (Metal prefill) | 2048 [1164-3012] | 223 [139-227] | 225 [225-229] |
| | oxinfer CPU | 617 [582-665] | 231 [221-235] | 225 [221-235] |
| 1B Q8_0 | llama.cpp Metal | 16956 [16880-17214] | 305 [301-305] | 304 [303-305] |
| | llama.cpp CPU | 748 [677-749] | 159 [158-160] | 159 [158-160] |
| | oxinfer (Metal prefill) | 3012 [1969-3012] | 163 [163-166] | 161 [159-165] |
| | oxinfer CPU | 610 [533-617] | 164 [150-171] | 166 [152-170] |
| Orpheus 3B Q4_K_M | llama.cpp Metal | 5320 [4066-6098] | 190 [189-191] | 191 [189-192] |
| | llama.cpp CPU | 204 [187-209] | 68 [67-69] | 65 [65-66] |
| | oxinfer (Metal prefill) | 1313 [914-1384] | 94 [91-94] | 88 [87-89] |
| | oxinfer CPU | 226 [204-229] | 94 [94-100] | 89 [89-92] |

On the CPU oxinfer decodes 1.4x faster than llama.cpp on Q4_K_M at the default thread counts
(6 vs 18), but with 12 threads each (1B Q4_K_M, code) the gap is 5% (214-215 vs 221-227 tok/s);
Q8_0 is on par. llama.cpp runs the whole pass on the GPU and decodes 1.8-2.2x faster than
oxinfer's GPU-prefill-only path; with GPU decoding oxinfer is on par (table in
[Decoding on the GPU](#decoding-on-the-gpu)).
Greedy outputs: oxinfer's Metal and CPU runs agree with each other on every workload but
one (Orpheus prose, from token 3), and every CPU divergence between the engines within 64
tokens (at tokens 0, 26, 46 and 62) is at the token where llama.cpp's own Metal and CPU runs
diverge too (near ties); 7 of the 12 workload / backend pairs above are identical over the 64
tokens compared.

Zawen-v0.1-35B-A3B (Qwen3.5-MoE, 256 experts, converted with llama.cpp's `convert_hf_to_gguf.py`
+ `llama-quantize`; the checkpoint has no MTP weights, but the converter still writes
`nextn_predict_layers = 1` from `config.json`, which llama.cpp then refuses to load, so
`gguf_set_metadata.py` set it to 0 and `block_count` to 40; oxinfer loads either file):

| Engine | Q4_K_M pp512 | pp2048 | Decode code / prose | Q8_0 pp512 | pp2048 | Decode code / prose |
|---|---|---|---|---|---|---|
| llama.cpp Metal | 3001 [2998-3007] | 3065 [2381-3091] | 110 / 111 | 2700 [2603-2798] | 2476 [1732-2730] | 80.7 / 81.0 |
| llama.cpp CPU | 124 [122-125] | 117 [116-119] | 47.5 / 46.5 | 156 [150-164] | 153 [141-157] | 43.2 / 43.8 |
| oxinfer (Metal prefill) | 277 [274-280] | 294 [290-296] | 63.9 / 64.0 | 210 [210-230] | 236 [234-237] | 45.2 / 45.0 |
| oxinfer CPU | 157 [154-161] | 146 [143-151] | 54.8 / 55.2 | 122 [112-146] | 111 [106-136] | 46.4 / 43.2 |

Qwen3.5-0.8B (`Q8_0` converted with `convert_hf_to_gguf.py`, keeps the MTP layer):

| Engine | pp512 | pp2048 | Decode code / prose | MTP decode code / prose (accepted) |
|---|---|---|---|---|
| llama.cpp Metal | 14930 [14924-15158] | 16034 [15939-16088] | 280 / 281 | depth 2: 332 / 276 (67% / 47%); depth 3: 335 / 250 (59% / 35%) |
| llama.cpp CPU | 809 [797-811] | 748 [739-768] | 161 / 165 | |
| oxinfer (Metal prefill) | 1969 [1896-1969] | 1829 [1812-1845] | 183 / 184 | `--mtp`: 198 / 152 (61% / 36%) |
| oxinfer CPU | 826 [813-826] | 747 [739-779] | 173 / 172 | |

With 12 threads for both engines on the CPU (a separate interleaved run, load ~15), llama.cpp
pulls ahead on prompts: 27B pp512 27.4 vs 18.4 tok/s, decode 9.4 / 8.4 vs 8.0 / 9.7; Zawen Q4_K_M
pp512 197 vs 129, decode 60.5 / 60.1 vs 58.9 / 56.9.

Where the differences come from:

- **Decode with a GPU**: llama.cpp runs the whole forward pass on the GPU; the rows above have
  oxinfer decode on the CPU (`--profile` on the 27B: matmuls stream 16.9 GB/token at ~200 GB/s, 85
  of 95 ms per token), hence the 2.2x on the 27B and 2x on the MoE. oxinfer now runs the whole
  decode pass on the GPU too ([Decoding on the GPU](#decoding-on-the-gpu)): at the time on par
  with llama.cpp on the 1B models, ahead on Qwen3.5-0.8B (1.27x), Zawen (1.2-1.3x) and Gemma 4
  26B-A4B (1.13x), behind on Orpheus 3B and the 27B (~0.9x). Since the
  [Metal decode round](#metal-decode-round-november-2026) it is ahead on every model measured
  there (1.04-1.21x; Q5_K matvecs at the other formats' 550-590 GB/s; the 27B not re-measured).
- **Prefill with a GPU** (2.8x on the 27B, 10x on the MoE, 8x on 0.8B): only the dense GEMMs
  run on the GPU. They now use the M5 matrix units (half inputs, f32 accumulation; 144 -> 234
  tok/s at pp512 on the 27B, before that f32 simdgroup tiles at ~8.4 TFLOP/s against llama.cpp's
  ~35). Attention and the Gated DeltaNet scan stay on the CPU (2.6 ms/token, now the larger part
  of oxinfer's 27B prefill), and each layer's activations make a round trip through host memory.
  On the MoE, the GPU expert path takes fused `gate_up` weights (safetensors checkpoints: Zawen Q4
  prefill 165 -> 353-379 tok/s) and, since GPU decoding landed, GGUF's separate gate and up
  tensors as well (Zawen Q4_K_M, 695-token prompt: 292 -> 548 tok/s; the GGUF rows above predate
  it).
- **CPU prefill**: llama.cpp repacks K-quants at load (`CPU_REPACK`, interleaved rows for the
  i8mm `SMMLA` instructions) and multiplies in int8; oxinfer dequantizes to f32 and runs an
  FMA GEMM. It is ahead on K-quants only while llama.cpp uses its default 6 threads, and behind
  on Q8_0 even then.
- **MoE decode** on the CPU is not bandwidth-bound (Zawen Q4_K_M: 521 matmul calls per token at
  ~21 us, 170 GB/s over only 1.9 GB): dispatch and per-expert overhead dominate. On the GPU the
  routed experts of a layer are two dispatches (gate/up pairs, weighted down) reading through
  per-expert address tables.
- **Speculative decoding**: acceptance is the same in both engines (78-80% code, 46-50% prose
  on the 27B). The multi-token GGUF kernels (each weight block unpacked once per verification
  pass instead of once per token pair) made oxinfer's verification passes cheap enough that MTP
  now gains 1.8x on code and 1.3x on prose on the 27B (11.6 -> 21.0 / 11.7 -> 15.2 tok/s; it was
  1.35x / 1.04x), more than llama.cpp's 1.4-1.55x / ~1x, though llama.cpp's GPU decode still
  leads in absolute terms (34-38 tok/s on code). On 0.8B every draft step reads the 248k-row LM
  head, so prose loses in both engines.
- **Load**: oxinfer's spin-waiting pool on all 18 cores loses the most when other processes
  compete for cores (27B decode fell to 3-6 tok/s at load averages of 30-90, while llama.cpp's
  GPU decode stayed at ~20); `--threads 12` was faster than 18 in that state.

Output agreement (first 64 greedy tokens, same in all three repetitions): oxinfer matches
llama.cpp Metal token for token on the code prompt for every model and on the prose prompt for
the 27B; on prose the texts part at token 48 (0.8B), 25 (Zawen Q4_K_M) and 21 (Zawen Q8_0) after
an identical prefix. llama.cpp's own CPU and Metal backends part as early or earlier on the same
prompts (27B: tokens 53 / 20, 0.8B prose: 9, Zawen: 25 / 18-30), and oxinfer's CPU and Metal
paths always agree with each other, so these are rounding-order differences at near-ties rather
than a model error. Speculative decoding (embedded MTP or FastMTP) gives exactly the plain greedy
tokens in both engines.

To rerun (`tools/bench/bench.py --help` lists the configurations; `--max-load N` waits for a
quieter machine before each run):

```sh
cargo build --release
tools/bench/bench.py --model M.gguf --sidecar FastMTP.gguf --llama-bin ~/llama.cpp/build/bin \
    --reps 3 --tag mymodel --out results.jsonl
tools/bench/summarize.py results.jsonl          # medians, acceptance, greedy agreement
```

### Nemotron-H prompts (Mamba-2's chunked scan)

NVIDIA Nemotron 3.5 Lightning 30B-A3B, ggml-org's Q4_0 GGUF, M5 Max, one session under the
benchmark lock (`pf_ab`: plans built, best of 5; `llama-bench` de30697, 3 repetitions):

| | 511 tokens | 2,047 | 3,055 |
|---|---|---|---|
| oxinfer, Mamba-2 scan chunked (`pf_ssd_*`) | 3,575 tok/s | 3,748 | 3,984 |
| oxinfer, token by token (`OXINFER_PF_SSD=0`) | 2,723 | 2,773 | 3,000 |
| llama.cpp (pp512 / pp2048) | 2,990 | 2,378 | |

The scan went from about 200 to 37 ms of GPU time per 2,048-token chunk
([Nemotron](nemotron.md#on-metal)). The CLI's one-shot prompt (3,056 tokens, 1,690-1,810 tok/s)
also builds the plans, 1.1-1.5 s of it the routed experts' tiled copies.

## Large buffers on transparent huge pages (Linux)

A pass allocates its large buffers anew (a layer's activations, attention operands, the
results a device copies back), each a mapping of its own from the allocator, whose first
write faults one 4 kB page at a time. The CLI's allocator (`huge_alloc::HugeAlloc`) asks for
transparent huge pages on allocations of 4 MB or more, which a system with
`/sys/kernel/mm/transparent_hugepage/enabled` at `madvise` or `always` then gives 2 MB at a
fault; `OXINFER_HUGE_PAGES=0` turns the hint off. A library user installs it with
`#[global_allocator]` (the measuring examples do). The buffers of a decode step and of a
speculative round do not take the hint (`huge_alloc::hinted`), and the allocator times the
first write to each hinted range: where it waited for the system to find a huge page (0.5
ms or more; zeroing a free one takes about 0.1) the hint is taken back and left out for 1 s,
doubled up to 64 s while tries still wait (`OXINFER_HUGE_PAGES=always` keeps it whatever
it costs). On a machine with 22 of 125 GB free in pieces the hint cost a restored
conversation of 0.67 GB 9.6 to 165.8 s for 0.3
([the runs](server.md#a-fourth-round-what-the-third-left)).

What it changes depends on how much a pass allocates. A streamed routed model whose prompt
passes run mostly on the host path gains a quarter to a third of the prompt's time
(DeepSeek V4.1 Flash 1214 UD-IQ1_S on a DGX Spark, 2,042 tokens: 97 s -> 68 s on the CPU,
85 s -> 55 s with CUDA; [the runs](deepseek-v4.md#the-prompts-page-faults-huge-pages-december-16)).
A resident model on device plans, whose buffers live for the session, does not change
(Qwen4-35B-A3B UD-Q4_K_M on a DGX Spark, CUDA: pp512 1968 to 1991 -> 1976 to 1994 tok/s,
pp4096 2341 to 2357 -> 2344 to 2365, tg128 59.3 to 59.5 -> 59.4; the CPU: pp512 139.5 to
144.0 -> 144.5 to 144.9, tg128 23.0 to 23.3 -> 22.7 to 23.6). Results are the same bits
(the logits of 48 greedy steps of three Qwen models, CPU and CUDA). Not measured: the gain
on x86-64 or a discrete card (only what the hint costs there when memory is fragmented),
macOS (the allocator is the system's there).

## Image generation against stable-diffusion.cpp and mflux

November 2026, M5 Max, same files where the engines read them (GGUF transformers, the same
diffusers / BFL VAE), same size, steps, sampler and guidance; seconds per denoising step at steady
state, text encoders and VAE decode apart. stable-diffusion.cpp master 82c19c8 (Metal, flash
attention auto), mflux 0.24 on MLX 0.32.5.

| model | engine | per step | text | VAE decode |
|---|---|---|---|---|
| FLUX.1 [schnell] Q4_0, 1024^2, 4 steps | oxinfer before | 3.5-4.2 s | 0.6 s | 2.4-2.9 s |
| | oxinfer, whole-pass GPU plan + device VAE | 1.9 s | 0.6 s | 0.54-0.62 s |
| | stable-diffusion.cpp | 5.2 s | 4.9 s | 4.2 s |
| | mflux `-q 4` | 2.6-2.7 s | 0.1-0.2 s | 0.5-0.7 s |
| same, final interleaved run on a loaded GPU | oxinfer / mflux `-q 4` | 2.45 s / 3.08 s | 0.6 s / 0.09 s | 0.54 s / 0.52 s |
| same, T5 and CLIP as one GPU pass each (bf16 T5), interleaved | oxinfer / mflux `-q 4` | 1.9-2.4 s / 2.6-3.1 s | 0.10 s / 0.08-0.22 s | 0.42-0.58 s / 0.48-0.75 s |
| FLUX.1 [schnell] Q8_0, 1024^2 | oxinfer before / after | 5.0 s / 2.5 s | 0.6 s | 0.56 s |
| | stable-diffusion.cpp | 6.7-6.8 s | | 4.2 s |
| | mflux `-q 8` | 3.2-3.8 s | 0.1-0.4 s | 0.5-1.0 s |
| Qwen-Image-2512 Q4_0, 1024^2, true CFG 4 (2 passes) | oxinfer before (per-operation) | 10.1 s | 3.3 s | 2.0 s |
| | oxinfer, whole-pass GPU plan | 4.9-5.4 s | 3.4 s | 2.4 s |
| | stable-diffusion.cpp | 12.4 s | 12.8 s | 46 s (untiled) |
| SD 1.5 fp16, 512^2, CFG 7.5, Euler | oxinfer before (two UNet passes) | 0.60 s | 0.06 s | 0.56 s |
| | oxinfer, whole-pass UNet plan (batched CFG) | 0.10-0.15 s | 0.06 s | 0.10 s |
| | oxinfer, CLIP as one GPU pass | | 0.01 s | |
| | oxinfer, 64-wide GEMM tiles, lazy softmax (interleaved) | 0.067-0.095 s (GPU 65.5 ms, was 94.8) | 0.02 s | 0.09-0.13 s |
| | oxinfer, attention in registers, fused GEGLU, spread group-norm sums (interleaved) | 0.055-0.06 s (GPU 47.7 ms, was 65.5) | 0.02 s | 0.09-0.13 s |
| | stable-diffusion.cpp (batched CFG) | 0.24-0.30 s | 0.43 s | 1.23 s |
| SD-Turbo, 512^2, 1 step | oxinfer before / after | 0.30 / 0.08-0.09 s | 0.09-0.13 s | 0.57 / 0.10 s |
| | stable-diffusion.cpp | 0.15-0.23 s | 0.24 s | 1.17-1.19 s |
| SDXL base 1.0 fp16, 1024^2, CFG 5, 20 Euler steps | oxinfer, whole-pass UNet plan | 0.47-0.62 s | 0.18 s | 0.45-0.50 s |
| | oxinfer, 64-wide GEMM tiles, lazy softmax, text plan (interleaved) | 0.36-0.39 s (was 0.47-0.50 on the same runs) | 0.04-0.05 s | 0.39-0.41 s |
| | oxinfer, attention in registers, fused GEGLU, spread group-norm sums (interleaved) | 0.30 s (GPU 289-304 ms a step, was 353-372) | 0.04-0.05 s | 0.39-0.41 s |
| | stable-diffusion.cpp (`--force-sdxl-vae-conv-scale`) | 0.83-1.04 s | 0.78-1.0 s | 4.1-4.3 s |

FLUX.1: the transformer now runs as one GPU plan per pass (see [FLUX.1](flux.md), "Whole passes
on the GPU"); per pass at 1024^2 the GEMMs take about 1.25 s (~83 TFLOP/s of the 104 TFLOP),
attention 0.55 s (13 TFLOP), the row kernels 0.1 s, the modulation vectors 5 ms (they took
155 ms on the CPU). The VAE decoder and encoder run as one device plan too (see
[Stable Diffusion](stable-diffusion.md)): FLUX.1 decode at 1024^2 2.9 -> 0.57 s, encode
1.75 -> 0.3 s. The T5 and CLIP encoders now run as one device plan each too (see
[FLUX.1](flux.md), "Text encoders on the GPU"): 0.5-0.6 s -> 0.10 s in the CLI (T5 48 ms warm
with bf16 weights, CLIP 2.6 ms), against mflux's 0.2 s first and 0.08-0.09 s repeated encodes
with 4-bit weights; the downstream image is as close to the exact encoders' as before (33.6 dB
against 32.4 dB). Quantized T5 weights are not faster on the plan (56-61 ms) and move the picture
(q8: 23 dB), so the default stays bf16.

Attention round (`flash_attn128_mma`, all its users): the running row maximum of the online
softmax now moves only when a block's scores exceed it by more than 8 (probabilities stay below
e^8, inside half range), and the output's rescaling is skipped for key blocks where no row of
the threadgroup moved. FLUX.1 passes with the GEMMs left out (attention + row kernels) went from
0.75-1.1 s to 0.67-0.91 s in interleaved runs on a shared GPU (about -20% of the attention);
one-step FLUX.1 [schnell] at 512^2 against the CPU: 37.9 dB as before (49 dB from the previous
GPU output).

Qwen-Image runs FLUX.1's plan with double blocks only (text padded to the GEMM tile, compact
attention operands, f32 attention, Edit-2511's reference-token modulation, LoRA side paths; see
[Qwen-Image](qwen-image.md)): 5.2 -> 2.7 s per pass at 1024^2, of which attention ~1.15 s; an
Edit-2511 + Lightning pass over 8.3k tokens 16.5 -> 10-11 s. Its attention then takes queries and
keys as hi / lo half pairs on the half-precision matrix units (scores as exact as with f32
operands): 2.7 -> 2.4-2.7 s per pass (interleaved on a loaded GPU: 4.9 -> 4.4 s, the
per-operation path 10.4 s, stable-diffusion.cpp 33-34 s per step against 8.6 s).

UNet round (see [Stable Diffusion](stable-diffusion.md#image-generation), "A third round"): the
UNet GEMMs took 128 x 128 output tiles wherever the outputs divided by 128, and those ran at
60-75% of the speed of 128 x 64 tiles on every shape measured (64 x 64 on the lowest levels);
with 64-wide tiles, a base-2 online softmax whose maximum moves lazily and the probabilities
written over the scores, a guided SD 1.5 step takes 94.8 -> 65.5 ms of GPU time and an SDXL one
467 -> ~365 ms, with the GEMMs' outputs the same bit for bit. The prefill GEMMs over bf16 weights
had the same 128-wide tiles on the matrix units: FLUX.1 [schnell] from its bf16 diffusers folder
1.95 -> 1.7 s per 1024^2 step, Qwen3.5-4B (bf16) prefill of 1800 tokens 3340-3530 -> 3730-3810
tok/s, the same outputs. The text's cross-attention keys and values are now computed once per
generation (SD, SDXL: the session keeps them; SD 3's `context_embedder` and pooled projection
too), bit-identical and about 0.3% of a step.

Attention in registers (see [Stable Diffusion](stable-diffusion.md#image-generation), "A fourth
round"): the UNet's flash kernels and FLUX.1's `flash_attn128_mma` / Qwen-Image's
`dit_flash128_hilo` no longer pass the scores and probabilities of a key block through
threadgroup memory. Each SIMD-group runs its own queries (`execution_simdgroup` matmuls); the
row maxima and sums come from `reduce_rows` over the score tensor, the exponentials are taken in
place, and the probabilities go to the second product as a left-input cooperative tensor
(`get_left_input_cooperative_tensor`). SD 1.5's 4096-token self-attention 2.56 -> 1.15 ms,
SDXL's 3.4 -> 1.55 ms; over 128-wide heads (`metal::unet::tests::fa128_bench`, 4608 tokens x 24
heads) the half kernel 10.3 -> 5.9-6.2 ms and the split-precision one 15.4-15.7 -> 13.5 ms, both
with key blocks of 32 (with 64-key blocks the register kernels were no faster than the old ones,
the split-precision one half as fast), every variant 2.0e-4 from a float64 softmax as before. FLUX.1 [schnell] Q4_0 1024^2: 1.83-1.97 -> 1.70-1.73 s
per step (interleaved), 39.3 dB against the CPU after one step at 512^2 (38.8 dB before);
Qwen-Image-2512 Q4_0 1024^2 CFG 4: 2.23-2.39 -> 2.18-2.26 s per pass (noise level on the shared
GPU; its images 48 dB from the previous ones). With the GEGLU fused into the feed-forward GEMM and
the group-norm statistics spread over channels, a guided SD 1.5 step takes 65.5 -> 47.7 ms of
GPU time and an SDXL one 353-372 -> 289-304 ms.

SDXL base (the public fp16 files, 1024^2, 20 steps): oxinfer samples in 9.6-12.9 s against
18.0-20.4 s; on the same torch CPU noise and the same ("trailing") timesteps the images are
47.6 dB (oxinfer) and 44.9 dB (stable-diffusion.cpp) from diffusers in float32, 43.5 dB from each
other (see [Stable Diffusion XL](stable-diffusion.md#stable-diffusion-xl)).

## FLUX.1 and Chroma on CUDA: whole transformer passes

December 2026, one RTX 5080 (16 GB) beside a 64-core AVX-512 CPU, the machine shared with other
jobs. A FLUX.1 or Chroma transformer pass used to send each matmul and each attention to the
device as a round trip through host memory, which left the GPU about as fast as the CPU (26 s
per 1024x1024 pass against 35 s). It now runs as one device plan with the activations kept
there ([FLUX.1](flux.md#whole-passes-on-cuda) has the design, the agreement and the fallbacks).
Seconds per pass, steady state, as the device times it:

| Transformer | Tokens a pass | CPU | CUDA per operation (before) | whole passes | whole passes, `--inputs half` |
|---|---|---|---|---|---|
| FLUX.1 [dev] Q4_0 GGUF | 1536 (512x512) | 10.9 s | 9.00 s | 0.64 s | 0.30 s |
| | 4608 (1024x1024) | | 26.7 s | 2.22 s | 1.01 s |
| Chroma1-HD Q4_0 GGUF | 1536 | 9.7 s | 8.90 s | 0.64 s | 0.30 s |
| | 4608 | | 26.6 s | 2.23 s | 1.02 s |
| Chroma1-HD, `--quant q8` | 1536 | 9.5 s | 8.88 s | 0.64 s | |
| | 4608 | | 26.3 s | 2.22 s | 1.05 s |

A 40-step Chroma image at 1024x1024 (80 passes) is 212 s end to end where the per-operation
path needed about 35 minutes. The default feeds every product pairs of float16 halves (the
CPU's results to float32 rounding: first-step velocities 4.2e-6 from the CPU path's);
`--inputs half` feeds single halves (3e-4 to 1.4e-3 per pass, 38 to 48 dB after 4 steps at
512x512). Of a 1024x1024 pass, 1.54 s are the projections' GEMMs and 0.6 s the attention
(`half`: 0.70 and 0.25 s); everything between them is 0.08 s. Against the card's tensor-core
ceiling for float16 products summed in float32 (118 TFLOP/s, a register-only loop) a pass's 59.5
TFLOP of projections and 14.9 TFLOP of attention would take 0.63 s with one product per operand
pair and 1.39 s with the default's two and three: both forms run at 62% of that.

## Image generation on CUDA: end to end

December 2026, one RTX 5080 (16 GB, 2.3 GB of it in use by the desktop) beside a 64-core
AVX-512 CPU, the machine shared with other jobs (one run each, not repeated). Whole runs from
the command line with the pipelines' own text encoders and VAE, the weights in the page cache:
`oxinfer --model MODEL --device cuda -p "a photograph of a golden retriever on a farmhouse
porch" --seed 42` with the size and steps of each row, the stages as the CLI reports them.
"Before" is the commit before this round (1ae6120).

| Pipeline | | text | denoise (per pass) | VAE decode | wall |
|---|---|---|---|---|---|
| FLUX.1 [dev] Q4_0 GGUF, 1024x1024, 8 steps | before | 5.25 s | 351.4 s (43.9 s) | 25.9 s | 398.3 s |
| | after | 4.81 s | 19.5 s (2.44 s) | 0.93 s | 29.5 s |
| Chroma1-HD Q4_0 GGUF, 1024x1024, 3 guided steps (6 passes) | before | 8.01 s | 14.82 s (2.47 s) | 6.50 s | 31.8 s |
| | after | 7.55 s | 14.64 s (2.44 s) | 0.90 s | 25.4 s |
| SD 3.5 medium Q4_0 GGUF, 1024x1024, 4 guided steps (8 passes) | before | 5.12 s | 48.3 s (6.04 s) | 17.9 s | 73.1 s |
| | after | 3.48 s | 3.68 s (0.46 s) | 0.88 s | 9.4 s |
| SD 3 medium bf16, 1024x1024, 4 guided steps (8 passes) | before | 4.87 s | 40.9 s (5.11 s) | 26.3 s | 74.1 s |
| | after | 3.54 s | 2.90 s (0.36 s) | 0.88 s | 8.7 s |
| Qwen-Image-2512 Q3_K_M GGUF, 1024x1024, 2 steps, true CFG 4 (4 passes) | per operation | 3.4 s | 101.6 s (25.4 s) | 0.6 s | 109.3 s |
| | whole passes | 3.1 s | 10.8 s (2.69 s) | 0.6 s | 17.2 s |
| SDXL base 1.0, 1024x1024, 6 guided steps (12 UNet passes) | before | 0.29 s | 57.0 s (4.75 s) | 6.42 s | |
| | after | 0.29 s | 57.1 s (4.76 s) | 0.91 s | 68.1 s |
| SDXL-Turbo, 512x512, 4 steps | before | 0.29 s | 5.07 s (1.27 s) | 1.60 s | 14.6 s |
| | after | 0.30 s | 5.13 s (1.28 s) | 0.24 s | 13.3 s |
| SD-Turbo, 512x512, 1 step | before | 0.15 s | 0.86 s | 1.61 s | 6.7 s |
| | after | 0.10 s | 0.86 s | 0.25 s | 5.4 s |

The SDXL-Turbo "after" row is from a build without LTO (the `ci` profile); SDXL base's "before"
run also downloaded files, so it has no wall time.

Four things changed (the designs, the fallbacks and the agreement are in each model's page):

- With a bf16 T5 beside a GGUF FLUX.1 transformer, T5's weights stayed on the card (the encode
  asked for a device plan CUDA does not have, which took a copy of every layer first), so the
  transformer had no device memory, its whole passes were declined and most of it ran on the
  CPU: 43.9 s a pass where the device takes 2.21 s ([FLUX.1](flux.md#around-the-passes-on-cuda)).
  The 2 s passes of the section above were measured with text states read from files.
- `AutoencoderKL` (FLUX.1, Chroma, SD 3, Stable Diffusion, SDXL) decodes and encodes with its
  activations on the device instead of one convolution at a time through host memory: 6.4 to
  6.5 s to 0.9 s at 1024x1024 (17.9 to 26.3 s where T5 had left it no device memory), 1.6 s to
  0.25 s at 512x512.
- Stable Diffusion 3 / 3.5 and Qwen-Image run the FLUX.1 whole-pass plan
  ([SD 3](sd3.md), [Qwen-Image](qwen-image.md)): 6.04 to 0.46 s a pass for SD 3.5 medium
  (0.40 s on the device), 5.11 to 0.36 s for SD 3 medium, 25.4 to 2.69 s for Qwen-Image-2512
  (2.26 s on the device).
- A prompt and its negative prompt go through T5 in one batch (Chroma, SD 3).

Every before / after pair of images differs by at most 1 of 255 in any value (72.0 dB FLUX.1,
91.5 dB Chroma, 79.4 dB SD 3.5 medium, 74.3 dB SD 3 medium, 88.3 dB SD-Turbo, 89.2 dB
SDXL-Turbo, 87.2 dB SDXL base; Qwen-Image's two paths: 58.9 dB apart, at most 7 of 255 in any value (the other pipelines' pairs: at most 1; the first-step velocities were not compared, and the larger gap was not traced)).

What is still slow, by what the runs above spend:

- **The SD / SDXL UNet** had no whole-pass plan on CUDA: 4.75 s per 1024x1024 SDXL pass, each
  convolution, linear layer and attention a round trip through host memory (half of the 57 s is
  copying results back). It has one now (next section).
- **T5**: 3.3 to 4.8 s a prompt, layer by layer with the weights visiting the card, the
  attention and norms on the CPU; `--device cpu` encodes in 2.8 to 2.9 s warm. It is the largest
  stage of an SD 3 run now (3.5 s of 9.4 s) and the second of a FLUX.1 run. CUDA has no T5
  device pass.
- **The passes themselves** for FLUX.1 and Chroma (2.2 s at 1024x1024 with the default operands,
  about 1 s with `--inputs half`): unchanged in this round.
- **Loading** float32 Stable Diffusion checkpoints (2.4 to 3.2 s for SD-Turbo, 4.5 to 6.5 s for
  SDXL-Turbo: read and rounded to bf16 at every start), more than the rest of a Turbo run.

Not run in this round: the video pipelines (MiniMax-H3 has its own CUDA engine; LTX-2.5 and
LongCat-Video were not timed), OmniGen2, Step1X-Edit, BAGEL, Janus, MOSS-Image and
Nemotron-Image on CUDA, FLUX.1 Kontext with the bf16 transformer, any card other than this one.

### Round 2: the SD / SDXL UNet and FLUX.2 [klein] as device plans (December 2026)

The same RTX 5080 (2.5 GB of it used by the desktop), the machine shared with other agents'
builds and GPU jobs; every timed run held the machine's lock for heavy jobs, the binaries
before and after alternated, two runs each where a range is given (one where a single value
is). Release builds; "before" is 3e72d6a (v0.0.31). Same commands as above (`--seed 42`,
the golden-retriever prompt for SD; FLUX.2's own prompt, see [FLUX.2](flux2.md#on-cuda)).

| Pipeline | | load | text | denoise (per pass) | VAE decode | wall |
|---|---|---|---|---|---|---|
| SD-Turbo, 512x512, 1 step | before | 2.3-3.0 s | 0.11-0.13 s | 0.79-0.80 s | 0.21-0.22 s | 4.7-5.2 s |
| | UNet plan | 2.4-2.5 s | 0.11-0.13 s | 0.16-0.18 s (55 ms on the device) | 0.23-0.24 s | 3.9-4.2 s |
| SDXL-Turbo, 512x512, 4 steps | before | 5.5-6.6 s | 0.33-0.34 s | 5.41-5.61 s (1.35-1.40 s) | 0.22-0.27 s | 12.9-13.8 s |
| | UNet plan | 5.3-5.5 s | 0.32-0.33 s | 0.88-0.95 s (0.22-0.24 s; 104 ms on the device) | 0.24-0.27 s | 8.0-8.3 s |
| SDXL base 1.0, 1024x1024, 6 guided steps (12 passes) | before | 5.2-5.6 s | 0.29-0.31 s | 58.4-62.5 s (4.87-5.21 s) | 0.94-0.96 s | 66.4-71.0 s |
| | UNet plan | 6.0-6.2 s | 0.27-0.30 s | 4.00-4.03 s (0.33-0.34 s; 602 ms a batch of two on the device) | 0.94-0.97 s | 12.7-12.8 s |
| FLUX.2 [klein] 4B bf16, 512x512, 4 steps | before | 0.2-0.3 s | 1.3-1.4 s | 18.3-18.5 s (4.57-4.62 s) | 0.2 s | 21.3-21.8 s |
| | whole passes | 0.2-0.3 s | 1.3-1.4 s | 2.6 s (0.43 s on the device) | 0.2 s | 5.7-6.1 s |
| FLUX.2 [klein] 4B bf16, 1024x1024, 4 steps | before | | 1.5 s | 60.6 s (15.2 s) | 0.9 s | 64.8 s |
| | whole passes | | 1.3-1.4 s | 6.6-6.8 s (1.42 s on the device) | 1.0 s | 10.6-11.2 s |

Every before / after pair of images differs by at most 1 of 255 in any value (SD-Turbo 77.6 dB,
SDXL-Turbo 76.1 dB, SDXL base 79.1 dB, FLUX.2 81.6 dB at 512x512 and 80.0 dB at 1024x1024).

- **The UNet** ([Stable Diffusion](stable-diffusion.md), "The UNet as one device plan on CUDA";
  `src/cuda_unet.rs`): Metal's pass graph (`gpu::unet::Session`) run with the activations on
  the device, the convolutions as the FLUX.1 plan's split GEMM over tap rows written by one
  kernel with the group norm, SiLU and upsampling folded in, FLUX.1's flash attention with
  heads padded to 64 or 128. Its profile on the SDXL base batch (`OXINFER_GPU_PROFILE=1`): GEMMs
  464 ms, attention 86 ms, norms and tap rows 34 ms, the rest 22 ms. SD 1.5 (heads of 160 at its
  lowest level) is declined and keeps the per-operation path; no SD 1.5 checkpoint was at hand
  to time it.
- **FLUX.2 [klein]** ([FLUX.2](flux2.md#on-cuda)): FLUX.1's whole-pass plan with a SwiGLU
  kernel, the shared modulations repeated per block, the text entering embedded. The first
  pass also uploads the 7.8 GB of weights (about 1 s).

- **Loading** float32 SD / SDXL checkpoints: the tensors are read, converted, reordered and
  rounded to bf16 on the thread pool instead of one thread (bit-identical weights). Under one
  hold of the lock, alternating, after a warm-up: SD-Turbo 3.4-7.4 -> 2.2-2.4 s, SDXL-Turbo
  6.9-8.4 -> 3.9-4.6 s, SDXL base 6.7-7.9 -> 3.9-4.2 s (the "load" column of the table above
  is before this change).

What this leaves, by what the runs above spend: loading (still the largest stage of a Turbo
run: the reading itself and what stays serial), the UNet's GEMMs with split operands (single
halves, as Metal's plan takes them, would roughly halve them and move the images; not done),
FLUX.2's text encoder (1.3-1.4 s), and T5 (unchanged, see above).

## Video generation on the CPU (MiniMax-H3 / Sulphur-3)

With `--device cpu` (on Metal: the table after this one; on CUDA:
[video.md](video.md#on-cuda)). M5 Max, 18 cores, a 448x256 clip of 22 frames (784 video + 74
audio + 350 text rows), 20 Euler forwards, one run each under the benchmark lock
([video.md](video.md#sulphur-3) has the setup and the clips):

| transformer (SulphurAI/Sulphur-3 unless named) | a forward | 20 forwards + VAEs | peak resident |
|---|---|---|---|
| `quantized/s3_w4a8` (4-bit codebook codes, decoded to int8 at load) | 31.0 s | 685 s | 33.8 GB |
| `s3` (pruned bf16) with the 2.0B corrector (1.7 s a step) | 33.2 s | 721 s | 62.4 GB |
| Comfy-Org's pruned int8 ConvRot H3 + the rank-128 `minimax_S3_tuned_normal` LoRA | 33.3 s | 685 s | 29.7 GB |
| the Ref2VA int8 ConvRot hybrid, one image reference (1261 rows) | 32.1 s | 424 s (12 forwards) | 37.1 GB |

Of a bf16 forward (`--profile`, 20 forwards): the four projections 88% (`qkv_proj` 164 s,
`fc1` 216 s, `fc2` 121 s, `out_proj` 55 s), attention 57 s; the W4A8 file splits the same way
(its int8 rows cost what bf16 rows do: products are float32 on decoded rows).

On Metal (the transformer, the video VAE decoder and the corrector as whole GPU passes,
[video.md](video.md#on-metal); a `--profile ci` build, the same requests):

| transformer | a forward | the clip | against the CPU |
|---|---|---|---|
| `quantized/s3_w4a8` | 1.7 s | 41.9 s | 16x (velocities within 7.3e-4) |
| `s3` with the corrector (0.3 s a step) | 2.0 s | 64.6 s | 11x |
| Comfy-Org's int8 ConvRot + LoRA | 1.8 s | 48.8 s | 14x |
| the Ref2VA hybrid, one reference (text encoder included) | 1.6 to 1.8 s | 41.9 s | 10x |
| `s3_w4a8`, 448x256, 124 frames (4908 rows) | 10.4 s | 251 s | |
| `s3_w4a8`, 672x384, 124 frames (10,088 rows) | 46 s | 969 s | |
| Comfy-Org's pruned FP8 (scaled) | 1.6 s | 36.7 s | 17x (638 s; velocities within 6.5e-4 / 3.0e-3 at the first / second forward) |
| `lilcheaty/MiniMax-H3-NVFP4`'s pruned NVFP4 | 1.2 to 1.7 s | 44.3 s | 17x (773 s) |
| Comfy-Org's pruned FP8 + the 4-step 768p LoRA, 1344x768, 22 frames (7480 rows), 4 forwards | 25.9 s | 158 s | 9x (1452 s; a forward 299 to 339 s) |

MiniMax-H3-Image (Comfy-Org's W4A8 single file, 6 steps, [video.md](video.md#minimax-h3-image-on-metal)):
a 1024x1024 canvas in 1.5 s a step on Metal against 28 s on the CPU, the picture (text encoder
included) in 17.0 s against 189 s.

## Speech to text against whisper.cpp

November 2026, M5 Max, LibriSpeech test-clean 672-122797 (496 s, long-form), greedy, English,
timestamps; oxinfer bf16 against whisper.cpp master 092fa10 (f16 ggml files); seconds for the
whole file, best of two alternated runs (details and word error rates in
[Whisper](whisper.md#speech-to-text-whisper), "Speed against whisper.cpp"):

| Model | Metal: oxinfer / whisper.cpp | CPU: oxinfer / whisper.cpp |
|---|---|---|
| tiny | 0.71 / 1.62 s (2.29x) | 1.18 / 2.67 s (2.26x) |
| base | 1.07 / 2.28 s (2.13x) | 2.24 / 4.29 s (1.92x) |
| small | 2.26 / 4.22 s (1.87x) | 6.88 / 12.24 s (1.78x) |
| large-v3-turbo | 2.84 / 4.89 s (1.72x) | 24.9 / 42.6 s (1.71x) |
| medium | 5.45 / 9.71 s (1.78x) | 21.0 / 31.9 s (1.52x) |
| large-v3 | 8.98 / 14.13 s (1.57x) | 42.2 / 68.5 s (1.62x) |

On the CPU the encoder's self-attention runs on the SME tiles where present (scores and
weighted values as outer products, the softmax on NEON): a large-v3-turbo window 1.34 -> 1.09 s,
the CPU column 1.39 / 2.67 / 8.15 / 32.4 / 24.7 / 45.5 s before from tiny to large-v3, with the
same transcripts (see [Whisper](whisper.md), "On the CPU").

On Metal the encoder and the decoder run as whole device passes (`crate::gpu::whisper`): the
encoder's GEMMs, attention and row work in one pass per batch of windows with the
cross-attention keys and values left on the device, each decoder step one command buffer, and
greedy decoding chained 8 steps per submission with the token choice (suppression, timestamp
rules, argmax) on the GPU, the steps past a window's end skipped on the device. A large-v3 /
medium decoder step streams 1.9 / 1.0 GB (bf16 weights, half cross-attention keys and values)
through 11 dependent stages a layer: 4.8 / 2.8 ms a token (about 390 / 350 GB/s, against 7.6 /
5.0 ms for whisper.cpp; before the fused stages, 5.9 / 3.4 ms).

## Audio models on an x86-64 CPU

December 2026, Threadripper 9970X (32 cores / 64 threads, AVX-512), `--device cpu`, 16 threads
unless said, each line runs alternated with the build before under the benchmark lock on a
machine shared with other builds. Seconds of compute, and the real-time factor (compute over
audio; below 1 is faster than real time). The inputs: 14.6 s of speech synthesized by Orpheus at
24 kHz (`speech.wav`), the same eight times over (116.7 s), its first 6.06 s for the stream,
and the 25 s synthetic stereo clip of `tools/ref_demucs.py clip`. Details, commands and the
outputs' differences are in each model's page.

| | before | now | output against before |
|---|---|---|---|
| Whisper tiny, 116.7 s file to text ([whisper.md](whisper.md)) | 1.73 + 0.82 s (0.022) | 0.01 + 0.78 to 0.81 s (0.007) | same transcript |
| Whisper base | 1.72 to 1.79 + 1.52 to 1.54 s (0.028) | 0.01 + 1.51 to 1.53 s (0.013) | same transcript |
| Whisper small | 1.70 to 1.73 + 5.19 to 5.32 s (0.060) | 0.01 to 0.02 + 4.95 to 5.82 s (0.043 to 0.050) | same transcript |
| resampling 120 s to 16 kHz (`audio::resample`, 32 threads) | 1.76 to 1.81 s | 0.8 to 1.3 ms | identical from 24 and 48 kHz, 6e-8 from 44.1 kHz |
| voice isolator, offline, 14.6 s ([voice-isolation.md](voice-isolation.md)) | 25.3 to 25.5 s (1.74) | 14.9 to 15.0 s (1.03); 32 threads 13.1 s (0.90) | 3.0e-8, 144.5 dB |
| voice isolator, realtime checkpoint, pieces of 500 ms | 17.8 s (1.22) | 11.7 s (0.80) | 3.0e-8, 142.3 dB |
| voice isolator, realtime checkpoint, 20 ms pushes, 6.06 s | 13.3 to 13.5 s (2.2; p99 push 75 ms) | 9.5 to 10.0 s (1.6; p99 58 ms) | 3.0e-8, 142.1 dB |
| Demucs `htdemucs`, 25 s ([demucs.md](demucs.md)) | 4.25 to 4.27 s (0.17) | 3.78 to 3.92 s (0.15) | 2.1e-6, 125.8 dB |
| SNAC 24 kHz, decoding 116.7 s, whole command ([orpheus.md](orpheus.md#the-snac-codec)) | 9.4 to 9.6 s (0.08) | 4.3 to 4.5 s (0.04) | identical |
| SNAC 24 kHz, encoding 116.7 s | 7.04 to 7.06 s (0.06) | 2.71 to 3.02 s (0.02 to 0.03) | identical codes |
| Audio8 TTS, 16.8 s utterance, greedy ([audio8-tts.md](audio8-tts.md)) | 13.3 to 13.5 s (0.79 to 0.80), codec 3.79 to 3.84 s | 12.8 to 12.9 s (0.76 to 0.77), codec 3.24 to 3.31 s | 3.1e-5, 98.1 dB |
| Orpheus 3B Q4_K_M, 14.6 s utterance ([orpheus.md](orpheus.md)) | 45.1 s (3.09): 27.4 tokens/s, SNAC 1.12 s | 44.3 s (3.04): 27.4 tokens/s, SNAC 0.42 s | identical |

Slower than real time after this: Orpheus (its language model at 24 to 33 tokens per second
on 8 to 32 threads for the 82 of real time; twice the threads from 16 give 3%), the voice
isolator fed 20 ms at a time (31 to 33 ms a push), and its offline pass on 16 threads by 3%.

What the time was, by what a profile showed (stack samples under `gdb`, `--profile`, and the
user and system times of the commands):

- **Memory mapped, faulted in and unmapped per layer.** The voice isolator's offline pass
  spent 77 s of system time in a 29 s run, SNAC's decode of a long clip 26 s against 35 s of
  user time: their layers' buffers are 75 to 717 MB each, above the size from which the
  allocator maps and unmaps every one. Kept and reused through a pass
  (`kernels::ScratchScope`, as Demucs and the language models' prompts already did): SNAC
  9.5 -> 4.4 s by that and Snake's copy alone, and the first build of the voice isolator that
  kept them (with the f32 GELU and the vectorized softplus) ran the offline pass in 19.2 s
  against 26.7 s, 6 s of system time left. Whisper (14% of its time in the system), Demucs
  (8%) and Audio8 (4%) are not in this case.
- **Loops left at the baseline instruction set.** `kernels::wide` runs a closure compiled for
  AVX-512 or AVX2, but only when the compiler inlines the closure into those copies: a large
  one stays a single function compiled for SSE2 that the copies call (four values a step,
  and a libm call per value where an exponential rounds). Demucs's GLU and the resampler's
  dot product were in that case (12 instructions and a jump), and the voice isolator's scan,
  softplus and GELU, and SNAC's Snake had no wide copy at all. `kernels::wide_fn!` (added to
  `kernels.rs`, nothing else there changed) defines such a loop from a named
  `#[inline(always)]` function, which is compiled into each copy whatever its size.
- **A trigonometric resampler.** See the table.
- **Attention.** Whisper's encoder, the voice isolator and now Demucs share the blocked
  attention of `sd::ops`, whose products take 16 x 16 tiles with AVX-512 (the same bits) and,
  for these models, vectorized exponentials.
- **Many short parallel regions.** A streaming step of the voice isolator is some eighty
  products of 92 rows; each was three regions. One region each now (x86-64).

Measured and not kept, or without effect: splitting a stream's products by rows into tasks
that each call the shared driver (the weights were then read once per task, 14.1 s against
14.1 s); the vector-width loops of Demucs alone (1%) and of SNAC alone on a long clip
(nothing, while its buffers were still mapped per layer); 32 threads instead of 16 for
Audio8's codec (3.45 s against 3.70 s).

Not run (their weights were not on the machine and were not fetched): ZONOS3-Mini, Fish Audio
Drama 3 (41.5 GB), Raon-1, LFM3's speech, Nemotron's transcription, Whisper medium and large,
`htdemucs_ft` and `htdemucs_6s`, the 32 and 44 kHz SNAC models.

## Vision encoders on an x86-64 CPU

December 2026, Threadripper 9970X (32 cores / 64 threads, AVX-512) with an RTX 5080, bf16
weights, 32 threads. Each line is the release build before and after, run one after the other
under the benchmark lock on a machine shared with other jobs (the load average at the start of
each run is given: 40 to 85 on 64 hardware threads, so the absolute times move by up to 2x
between runs; the ratios of neighbouring runs are what to read). "Encoder" is the image's
whole line (preprocessing, the tower, the projection), "first token" that plus the prompt's
prefill. Replies are greedy and were compared to their end (64 tokens for Qwen, the whole
document for Unlimited-SVG and Unlimited-OCR-2).

| model, input, device | encoder before -> after | first token before -> after | reply |
|---|---|---|---|
| Unlimited-SVG, 512x512 shapes (2048 view), cpu | 77.7 s (load 44), 53.4 s (82) -> 15.1 s (85), 7.1 s (65) | 81.0, 54.5 -> 17.6, 8.3 s | identical (279 tokens) |
| Unlimited-SVG, the same, cpu, quieter (ci build, load 40) | 36.8 s -> 5.4 s | 37.8 -> 6.2 s | identical |
| Unlimited-SVG, 800x500 chart, cpu | 43.2 s (65) -> 6.7 s (60) | 44.3 -> 7.7 s | identical (332 tokens) |
| Unlimited-SVG, 512x512 shapes, cuda | 43.2 s (58) -> 6.5 s (52) | 44.4 -> 7.7 s | identical |
| Unlimited-OCR-2, A4 text page (1024 view + 6 tiles of 640), cpu | 8.8 s (50) -> 4.1 s (53) | 9.7 -> 5.0 s | identical (246 tokens) |
| Unlimited-OCR-2, the same, cuda | 9.3 s (55) -> 4.4 s (55) | 10.4 -> 5.5 s | identical |
| Qwen3.5-0.8B, 512x384 (192 tokens), cpu | 0.18, 0.18 s -> 0.17, 0.17 s | 0.38 -> 0.36 s | identical |
| Qwen3.5-0.8B, 512x384, cuda | 0.19 s -> 0.18 s | 0.39 -> 0.42 s | identical |
| Qwen3.5-0.8B, 1024x768 (768 tokens), cpu | 0.93, 0.94 s -> 0.83, 0.95 s | 1.44, 1.50 -> 1.36, 1.59 s | identical |
| Qwen3.5-0.8B, 1024x768, cuda | 1.17 s -> 0.87 s | 1.43 -> 1.12 s | identical |
| Qwen3.5-0.8B, 4000x3000 JPEG (11750 tokens), cpu | 115.8 s (57) -> 55.8 s (66) | 148.0 -> 90.3 s | identical |
| Qwen3.5-0.8B, the same, cpu, quieter (ci build) | 91.6 s -> 37.8 s | | |
| Qwen3.5-0.8B, 4000x3000 JPEG, cuda | 162.4 s (73) -> 48.1 s (50) | 163.2 -> 49.1 s | identical |
| Qwen3.5-4B, 512x384, cpu / cuda | 0.45 / 0.54 s -> 0.42 / 0.46 s | 1.30 / 1.64 -> 1.26 / 1.62 s | identical |
| Qwen3.5-4B, 1024x768, cpu / cuda | 2.84 / 2.95 s -> 2.40 / 2.57 s | 5.63 / 4.27 -> 5.32 / 3.86 s | identical |
| Qwen3.5-9B, 1024x768, cpu | 3.77 s -> 2.82 s | 7.84 -> 6.67 s | identical |

**What the profiles showed** (stage timers around each operation of the encoders, under the
lock):

- **Unlimited-SVG / Unlimited-OCR-2 (SAM ViT-B into CLIP-L).** At 2048 pixels the SAM's four
  global-attention blocks over 16384 tokens took 7.4 to 8.0 s each, 31 of the 37 s: per head,
  the whole `[16384, 16384]` score matrix (1 GB) was written by one GEMM, softmaxed row by row
  with a libm exponential per score, transposed for the second GEMM, one head after the other;
  the eight windowed blocks ran 100 windows x 12 heads as 1200 small calls each. Now one task
  per (window or grid, head, 4 blocks of 32 queries) streams blocks of 64 keys with an online
  softmax (`src/vision_attn.rs`): 0.24 to 0.27 s for the global grid's 12 heads, 27 to 30 ms
  for the 100 windows (the kernel alone, `unlimited_ocr::tests::sam_attention_bench`). The encoder's 5.4 s is now: the linear layers 2.4 s
  (the shared bf16 GEMM at 0.6 to 1.5 TFLOP/s; 768-wide outputs are the slow ones), the global
  attention 1.1 s, the windows' attention 0.4 s, norms, copies and GELU 0.6 s, CLIP 0.55 s, the
  neck 0.3 s.
- **The kernel's layout.** The blocked attention of `sd::ops` (`attention_fast`) on the same
  global grid without positions takes 0.44 to 0.50 s, and 0.60 to 0.67 s with the libm
  exponential (`attention`, which the image towers used). Its products run on the prefill GEMM's
  micro-kernel, whose `[token, row]` outputs are stored one value at a time (256 scalar stores
  for 1024 multiply-adds at these 64-deep products), and its softmax walks each query's row of
  scores. `vision_attn` lays everything out along the queries: scores `[key, query]`, sums
  `[channel, query]`; both products are a broadcast key or value element times a vector of 16
  queries, stored whole, and the softmax, the rescaling and SAM's two position terms run on the
  same vectors. A first version on the shared micro-kernel with the scores transposed was
  0.40 to 0.42 s; a portable version left to the compiler (the same loops, no intrinsics) took
  4.4 s (the 8 x 32 sums were not kept in registers), so the products are AVX-512 intrinsics and
  the module is used on x86-64 with AVX-512 only (elsewhere the previous paths, unchanged).
- **Memory, at 47000 tokens.** A head's keys and values are then 24 MB, past the L3 cache; one
  block of 32 queries per task read them 1469 times per head (5 TB per Qwen3.5-0.8B tower):
  49.7 s of attention. Four blocks of queries per task, each block of keys used by all four
  from the core's caches: 27.8 s.
- **Qwen3.5's tower on CUDA.** The GPU attention (`gpu::Backend::attention`) holds a `[queries,
  keys]` matrix per head and repacks the keys and values on the host, one thread, for each chunk
  of queries `qwen_vision::attention_chunked` hands it: 0.34 s for the 12 layers' attention at
  1024x768 against 0.29 s on the CPU, and at 4000x3000 the tower took longer with the GPU
  than without (162 against 116 s in the table's pair, 98 against 91 s in a quieter one). The tower's attention now runs on the CPU kernel whatever the
  device (`OXINFER_TOWER_ATTN_REF` set: the previous path); its linear layers stay on the GPU.
- **Preprocessing** is milliseconds: a 4000x3000 JPEG decodes in 79 ms (the PNG of the same
  picture 152 ms), Unlimited-SVG's 2048 view (resize, pad, normalize) 26 to 61 ms, Qwen's
  smart resize and patches 46 to 62 ms; at 1024x768 9 to 41 ms in all. Not changed.

Outputs: the replies above are identical. The encoder features against the previous build:
Unlimited-SVG at most 3.0e-3 (shapes) and 6.6e-3 (chart) for features of magnitude 4.7 to 4.9
(mean differences 1.1e-5; the packed embeddings 2.0e-3 and 3.9e-3), Unlimited-OCR-2's page
8.4e-4 (magnitude 2.9), Qwen3.5-0.8B 1.1e-4 / 2.7e-4 and Qwen3.5-4B 5.3e-5 / 1.2e-3 at 512 /
1024 pixels (magnitude 4 to 9; means below 1e-6). The kernel differs from a plain softmax
attention only by rounding (queries scaled before the product, running maxima,
`kernels::fast_exp`); `vision_attn::tests` and `unlimited_ocr::tests::sam_attention_blocked_matches`
hold it within 1e-5 of `sd::ops::attention` and of the previous SAM attention.

What remains slow: the large image on Qwen3.5 (48 to 56 s of tower for 11750 tokens, 3.2e11
query-key pairs at the kernel's rate of about 0.09 ns per pair on 32 loaded cores; with a GPU
active it is still the CPU's work: a GPU attention that streams the keys exists for FLUX only,
`cuda_flux.cu`, and was not wired here), and the shared bf16 GEMM for the SAM's linear layers (2.4 of the 5.4 s;
on the GPU the same layers are no faster, the 200 MB outputs' copies back cost what the GPU
saves). Shared kernels touched: none changed (`sd::ops`, the GEMM and `cuda.rs` are as they
were); `vision_attn` is new and used by `unlimited_ocr` and `qwen_vision` only.

### The towers' attention kernel, round 2 (December 2026)

Timed stage by stage on one core (a copy of the kernel's loop, 128 queries against 32768 keys of
64 channels), the online softmax took 1.1 to 1.6 ns a query-key pair, more than the two
products together (0.61 + 0.72): the compiler had left its loops over `[f32; 32]` arrays at about
8 cycles a pair. It is now written with AVX-512 intrinsics (`vision_attn::x86::softmax_block`,
`exp16`: `fast_exp`'s operations in the same order, so the same bits; 0.21 ns a pair). With the
softmax out of the way, register tiles of 64 queries x 4 keys (or channels) beat the 32 x 8 ones:
0.43 + 0.47 against 0.51 + 0.54 ns for the two products on one core; a task now takes two blocks
of 64 queries (the 47000-token case had shown no difference between 2, 4 and 8 blocks of 32
queries a task: the kernel was bound by its arithmetic, not by memory). Each query's
arithmetic is unchanged, so the outputs are bit-identical to before (the bench's checksums,
and the tower's features below, compare equal; `vision_attn::tests::softmax_block_matches_portable_bitwise`
holds the softmax step and the exponential to the portable loop and `fast_exp` bit for bit).

Threadripper 9970X, before (`6e0844c`) and after alternated under the lock, load average 27 to 45:

| | before | after |
|---|---|---|
| kernel, one core, 3000 tokens x 12 heads (ns a query-key pair) | 1.96 / 1.97 | 1.19 / 1.20 |
| kernel, 32 threads, 12000 tokens x 12 heads (s) | 0.158 to 0.167 | 0.086 to 0.100 |
| kernel, 32 threads, 47000 tokens x 12 heads (s, one tower layer) | 2.40 | 1.31 |
| Qwen3.5-0.8B tower, 4000x3000 JPEG (11750 tokens), `qwen_tower_dump --cpu` (s) | 36.6 / 35.6 | 25.5 / 25.1 |

The image (a synthetic 4000x3000 JPEG, not the photo of the table above) gives byte-identical
features in both builds. By the kernel's time per layer above, about 16 s of the 25 is still
attention (12 layers); on one core the two products take about 2.2 and 2.5 cycles a pair (at
the 5.2 GHz `/proc/cpuinfo` showed) against the 2 that two 512-bit FMA pipes allow, so what is
left there is mostly the arithmetic itself.

### The towers' attention kernel, round 3: the exponential, and aarch64 (December 2026)

Stage by stage on one core (`vision_attn::tests::bench_stages`: one task's loop, 128 queries
against 4096 keys of 64 channels), the softmax step was 0.19 ns of about 1.0 ns a query-key pair,
most of it `fast_exp`'s 27 vector operations. The kernels now evaluate the same polynomial with
fused multiply-adds, the multiple of ln 2 rounded to even and the power of two applied with
`vscalefps` (`vision_attn::exp_fma`: 12 operations, within 4e-7 of `fast_exp`, which the test
checks over a sweep). The two products then run at about 2 cycles a pair each, the FMA pipes'
limit, so the kernel's arithmetic is now mostly the products.

The same kernel now runs on aarch64 (`vision_attn::arm`: the AVX-512 kernel's operations on
4-wide NEON registers, register tiles of 4 keys or channels x 16 queries, 4 elements of a key
or value row loaded as one vector and taken lane by lane, so the same bits; tests on the Spark
hold the products to a scalar fused loop and the softmax step to the portable one, bit for bit).
The Qwen tower takes it when no GPU is active (`OXINFER_TOWER_ATTN_REF=1` restores the chunked
attention), SAM's attention (`unlimited_ocr`) always.

Threadripper 9970X, the previous build and this one alternated under the lock:

| | before | after |
|---|---|---|
| one core, ns a pair: scores / softmax / `P V` / total (load 9 to 13) | 0.40-0.46 / 0.19 / 0.40-0.46 / 0.98-1.11 | 0.39-0.41 / 0.10-0.11 / 0.39-0.41 / 0.88-0.93 |
| kernel, 32 threads, 47000 tokens x 12 heads (s, one tower layer; load 31) | 1.195-1.223 | 1.060-1.127 |
| Qwen3.5-0.8B tower, 4000x3000 (11750 tokens), `qwen_tower_dump --cpu` (s; load 17 to 38) | 24.43 / 23.90 | 24.16 / 22.26 |

DGX Spark (GB10: 10 Cortex-X925 + 10 Cortex-A725, 20 threads), `qwen_tower_dump --cpu` built
with the `ci` profile, the previous build (the chunked attention, `sd::ops::attention` on the
CPU) and this one alternated: 133.8 / 132.6 -> 71.4 / 70.8 s. The kernel alone there: one X925
core 2.14 ns a pair (scores 0.80, softmax 0.50, `P V` 0.84), one A725 core 7.59; 20 threads,
47000 tokens x 12 heads, 4.62 to 4.70 s a layer.

The image is a new synthetic 4000x3000 JPEG (`magick -seed 7 -size 4000x3000 plasma:fractal
-quality 90`; the previous round's was not kept); on the 9970X the build before took 22.45 /
22.97 s on it at load 10 to 24. The new exponential changes the last bits: the features differ
from the previous build's by at most 6.1e-4 (rms 2.1e-6) for features of magnitude up to 5.1,
and `vision_attn::tests::matches_plain_attention` holds at 1e-5. The Spark's features are
byte-identical to the 9970X's; the chunked attention the Spark took before was up to 4.4e-2 (rms
9.3e-5) from them. With the attention near the products' limit, what is left of the tower's
time is in the kernel's multi-core rate (about 1.3 ns a pair per core on 32 threads against
0.88 on one, on a shared machine) and the tower's linear layers.

### The towers' attention kernel, round 4: the NEON softmax, the M3 Ultra, SAM and CUDA (December 2026)

**The NEON softmax step.** On one X925 core the softmax step was 0.50 ns of 2.15 ns a pair
(23%). It kept the maxima and sums of all 16 query vectors of a block live down the block's keys:
with the exponential's constants that is more than NEON's 32 registers. It now takes 8 vectors at
a time (`arm::G`; 4 vectors: 0.43 ns). The exponential (`arm::exp4`) rounds the multiple of ln 2
by adding 1.5 * 2^23 instead of `FRINTN`, and adds the integer to the polynomial's exponent bits
instead of building the power of two with `FCVTZS` and multiplying (4 vectors: 0.41 ns; then 2
vectors 0.46, 8 vectors 0.39), and clamps below only, the step's arguments being at most 0 (8
vectors: 0.37): 14 operations against 16 and two conversions. Both give `exp_fma`'s bits (the
sweep of `softmax_block_matches_portable_bitwise`, for arguments up to 88 on NEON), so the
outputs are unchanged and still equal to the AVX-512 kernel's. Builds alternated, ns a query-key
pair (`vision_attn::tests::bench_stages`, 128 queries x 4096 keys of 64 channels, pinned with
`taskset` on the Spark) and seconds:

| | before | after |
|---|---|---|
| DGX Spark, one X925 core: softmax / total | 0.50-0.51 / 2.15-2.17 | 0.37-0.38 / 2.01-2.03 |
| DGX Spark, one A725 core: softmax / total | 1.71 / 7.55 | 1.30 / 7.15 |
| M3 Ultra, one core: softmax / total | 0.376-0.378 / 2.46 | 0.346-0.348 / 2.43 |
| kernel, 47000 tokens x 12 heads: DGX Spark, 20 threads (s; load 4 to 15) | 4.66-4.85 | 4.45-4.55 |
| kernel, the same: M3 Ultra (s) | 2.87-2.90 | 2.84-2.87 |
| Qwen3.5-0.8B tower, 4000x3000, `qwen_tower_dump --cpu`: DGX Spark (s, the tower line) | 70.7 / 71.3 | 67.5 / 67.8 |
| the same: M3 Ultra (s) | 42.3 / 42.3 | 41.3 / 40.5 |

The two products are now most of the time: on the X925 0.80 + 0.85 of the 2.0 ns.

**The M3 Ultra.** The tower with `--cpu`, the build before the NEON kernel (`0a5230e`, the chunked
attention on the CPU) against the one with it (`85957a8`), whole runs of `qwen_tower_dump`
alternated: 68.4 / 68.2 -> 42.0 / 41.8 s. The M3 Ultra did not need other blocking for this
kernel: its softmax step took 0.38 ns with 16 vectors, 0.37 with 4 and 0.36 with 8 (the same
exponential, both clamps), less of a change than on the X925, and its products run at 1.04 ns a
pair each (the X925: 0.80 and 0.85), so it takes the same code. Its features are byte-identical
between the builds of this round, and differ from the Spark's by at most 5.9e-4 (rms 2.0e-6; the
same pixels): the kernel's bench checksums are equal on both machines, so the difference is in
the tower's other layers. The previous chunked attention was up to 4.4e-2 (rms 9.3e-5) from the
kernel there too.

**SAM's attention** (`unlimited_ocr::tests::sam_attention_bench`: the 128 x 128 global grid and 100
windows of 14 x 14, 12 heads, with the relative positions), the previous path
(`OXINFER_SAM_ATTN_REF=1`: per grid and head, the whole score matrix) against the kernel, steady
runs, s:

| | previous path | NEON kernel (round 3) | this round |
|---|---|---|---|
| DGX Spark, global 128 x 128 | 8.42-9.80 | 0.62-0.64 | 0.59-0.60 |
| DGX Spark, 100 windows | 0.149-0.154 | 0.045-0.048 | 0.048-0.051 |
| M3 Ultra, global 128 x 128 | 1.38-1.45 | 0.376-0.391 | 0.373-0.397 |
| M3 Ultra, 100 windows | 0.168-0.188 | 0.0117-0.0135 | 0.0115-0.017 |

**With an accelerator.** On aarch64 the Qwen tower took the kernel only when no GPU was active.
`qwen_tower_dump` on the 4000x3000 image (the tower line, s):

| | the GPU's attention | the CPU kernel beside the GPU's linear layers | `--cpu` |
|---|---|---|---|
| DGX Spark, CUDA | 146.4 / 144.8 | 62.3 / 62.3 | 67.5 / 67.8 |
| M3 Ultra, Metal | 13.1 / 13.2 (the first run 26.7 s in all: the shaders' compilation) | 37.7 / 37.5 | 41.3 / 40.5 |

So the tower now takes the kernel beside CUDA too (`qwen_vision::fast_attention`; that build: 60.6 /
61.2 s on the Spark), and keeps the GPU's attention beside Metal (and the other backends, not
measured on aarch64). On the Spark the
features beside CUDA are within 2.4e-5 of `--cpu`'s (rms 1.3e-7), where its GPU attention was up
to 8.9e-3 from them (rms 2.3e-5).

### The towers' attention kernel, round 5: one tower on every machine, and Vulkan (December 2026)

**The M3 Ultra's 5.9e-4.** Round 4 left the M3 Ultra's features up to 5.9e-4 (rms 2.0e-6) from
the DGX Spark's, which were byte-identical to x86-64's. `OXINFER_TOWER_TRACE=PREFIX` now makes
`Qwen35Tower::encode_deep` write every op's output (`OXINFER_TOWER_TRACE_ROWS=N`: the first `N`
rows of each), and `tools/tower_trace_compare.py A B` compares two such dumps op by op. On the
same pixels (512x384 and 1024x768 synthetic JPEGs, `qwen_tower_dump --cpu`, Qwen3.5-0.8B), M3
Ultra against the Spark:

| op | max difference | values that differ |
|---|---|---|
| patch embedding, LayerNorms, the four linear layers, the attention kernel, tanh GELU (equal inputs) | 0 | none |
| RoPE `sin` table (f32 `sinf`, macOS libm against glibc) | 1.5e-8 (one ulp) | 0.05% |
| RoPE `cos` table | 0 | none |
| block 0's `k` after RoPE (first effect of the `sin` table) | 2.4e-7 | 0.02% |
| block 0's attention output | 4.8e-7 | 0.69% |
| merger's exact GELU (f32 `expf`), with the RoPE fixed and equal inputs | 1.2e-7 | 0.42% |
| features, before (512x384 / 1024x768) | 1.5e-4 / 5.4e-4 (rms 1.5e-6 / 2.5e-6) | 99% |
| features, RoPE fixed (both sizes) | 2.4e-7 (rms 4.2e-9) | 14% |
| features, both fixed (512x384, 1024x768, 4000x3000) | 0 | none |

So the 5.9e-4 was rounding, not an error: one ulp of `sinf` on 1 angle in 2000, carried through
12 blocks, then one ulp of `expf` in the merger. Neither libm is wrong; the tower now takes both
in f64 and rounds to f32 (the angle itself stays the f32 product, as in the reference), so the
features are byte-identical on the M3 Ultra, the Spark and the Threadripper 9970X at all three
sizes (MD5 of the 4000x3000 features equal on the three). All of this is the `--cpu` tower; the
accelerators' linear layers round differently (below). The change moves x86-64's own features by up to 2.5e-4 (rms
2.0e-6) at 1024x768, the size of the old difference; it was not rerun against transformers this
round (no machine at hand had it installed).

**Vulkan.** The Vulkan backend runs the tower's linear layers (bf16 GEMM) and has no attention.
On x86-64 the tower already took the CPU kernel whatever the device; on aarch64 it took it only
with no GPU or CUDA, so beside Vulkan it fell to the CPU's chunked attention. It now takes the
kernel beside every backend but Metal. `qwen_tower_dump` (now with `--device`) on the 4000x3000
image, the tower line, two runs each:

| | `--cpu` | CUDA | Vulkan, CPU chunked attention (before) | Vulkan, kernel (now) |
|---|---|---|---|---|
| DGX Spark (GB10 via NVIDIA's Vulkan driver; load 1 to 19, under the bench lock) | 65.2 / 66.4 s | 59.5 / 60.3 s | 127.9 / 127.6 s | 60.1 / 60.4 s |
| Threadripper 9970X + RTX 5080 (load 11 to 41) | 24.5 / 25.1 s | 20.6 / 22.7 s | (the kernel already) | 22.4 / 25.3 s |
| the same, 1024x768 | 0.63 / 0.64 s | 0.47 / 0.58 s | | 0.65 / 0.64 s |

Vulkan's features are byte-identical to CUDA's on both machines (and the Spark's to the 5080's),
and 3.6e-5 (rms 1.8e-7) from `--cpu`'s at 4000x3000, 6.0e-6 (rms 1.1e-7) at 1024x768, features
up to 5.1. The M3 Ultra has no Vulkan loader installed (MoltenVK), so Vulkan there was not
checked. On the Spark the Vulkan loader also tries the freedreno driver and prints an error for
it before taking NVIDIA's; harmless.

**The DGX Spark, rechecked.** The Spark's numbers above (65-66 s `--cpu`, 60 s beside CUDA) are
1 to 4% below round 4's (67.5 / 67.8 and 60.6 / 61.2 s), on this round's build.

### Gemma 3's tower as whole passes on CUDA (December 23)

Gemma 3's SigLIP tower (27 layers of 1152 over 4096 patches of 14 pixels) ran layer by layer on
CUDA: each matmul went up and came back through host memory, and the attention
(`Backend::attention`) packed its per-head operands on the host. It now runs as one device pass
(`gpu::unet::Session::vit`, `cuda_unet.rs`): the split bf16 GEMM of the UNet plans, the flash
attention over pairs of halves with the heads of 72 padded to 128, LayerNorm and a GELU-tanh
kernel between them; the patch embedding, the 4x4 pooling, the norm and the projection stay on
the host. `gemma3_vision_check --time` (the bee, 896x896, gemma-3-4b-it bf16; the second and
third passes, then 4 copies in one call; `OXINFER_SD_UNET_GPU=0` the layer-by-layer path in the
same process):

| Machine | Layer by layer | Whole passes | 4 images in one call |
|---|---|---|---|
| RTX PRO 6000 (shiro) | 2.38 / 2.40 s | 0.139 / 0.144 s | 0.55 s |
| RTX 5080 (mizuki, a test suite running beside) | 3.18 / 3.46 s | 0.34 / 0.37 s | 1.41 s |

On the RTX 5080 with `OXINFER_GPU_PROFILE=1` (each stage waits for the device) a pass's device
time goes 43% to the attention, 37% to the GEMMs and 12% to the bias / residual / GELU
kernels; the attention's padding (72 of 128 channels used) is what is left to take. Batching
does not cut the time an image (the pass is bound by the device), but every image gets the bits
it gets alone. The soft tokens are 9.4e-4 from transformers' float32 ones (layer by layer:
1.6e-3); Metal keeps its layer-by-layer path (1.65 s on the M3 Ultra).

### Gemma 3's tower: heads of 72 padded to 96 on CUDA, to 128 on Metal (December 23)

**CUDA.** The flash kernel (`flash_body` of `minimax_h3/cuda.cu`) took heads of 64 and 128 only,
so the tower's heads of 72 ran as 128: 44% of the score and value products were zeros. It now
takes any multiple of 32 in blocks of 64 queries (`u_attn96` in `cuda_unet.cu`: the query tile
read 4 words at a time, the value rows shared out over all 256 threads, 3 output tiles a warp;
64 and 128 compile to the code they did), and the UNet sessions pad heads of 65 to 96 to 96.
The extra channels are zeros either way, which add exactly nothing to the scores (each 32-wide
step's products are summed on their own, then added) or to the outputs kept: the soft tokens
are the same values. `gemma3_vision_check --time` (the bee, 896x896, gemma-3-4b-it bf16; the
second and third passes, then 4 copies in one call), each machine alternating the two paddings
in one build (3 runs each):

| Machine | Heads padded to 128 | to 96 | 4 images in one call (128 / 96) |
|---|---|---|---|
| RTX 5080 (mizuki, another agent's jobs beside) | 0.329-0.337 s | 0.285-0.293 s | 1.28-1.35 / 1.13-1.20 s |
| RTX PRO 6000 (shiro) | 0.150-0.157 s | 0.132-0.141 s | 0.58-0.60 / 0.52-0.53 s |

On the RTX 5080 with `OXINFER_GPU_PROFILE=1` the attention went from 283 to 201 ms of a profiled
pass (GEMMs 210 / 206 ms). Against transformers in float32 (`tools/ref_gemma3_vision.py`, the bee,
`--last 8 --gen 24`) the soft tokens are 9.441e-4 from its values either way, the prompt's KL
5.7e-6, 24/24 greedy tokens; `cuda::flux::unet::tests::vit_matches_reference` (heads of 72) rel L2
2.6e-7 against float32 as before, and the FLUX.1 / SD3 / UNet flash tests (64, 128) as before.
What was left in the attention: 72 of 96 channels used.

**Heads of 80 (December 24).** `flash_body` now takes any multiple of 16 in blocks of 64 queries
(`u_attn80` in `cuda_unet.cu`), and the UNet sessions pad heads of 65 to 80 to 80 (Gemma 3's
tower; SD 1.x has heads of 80 too, but its heads of 160 keep its passes off the device): the scores' last step is 16 wide (channels 64 to 79,
where 96's 32-wide step adds the zero products of 80 to 95 to the same accumulators, which leaves
them as they are), the queries and keys are read as 16-byte pieces dealt over all 256 threads, and
the 10 output tiles go 3, 3, 2, 2 over a row's 4 warps. Every output channel is the same chain of
products as with 96: the same bits. `cuda::flux::unet::tests::vit_matches_reference` now pads to 80
and checks the pass padded to 96 gives the same bits (rel L2 2.62e-7 / 2.66e-7 / 2.56e-7 against
float32, as with 96); the FLUX.1 / SD3 / UNet tests print the same numbers before and after (the
64, 96 and 128 instances compile from the same code paths). `gemma3_vision_check --time` (the
bee, 896x896, gemma-3-4b-it as ggml-org's Q4_K_M GGUF with its f16 `mmproj`: only the tower runs;
the second and third passes, then 4 copies in one call), alternating the two paddings in one build
(a switch of a test build), 3 runs each, the GPU otherwise idle:

| Machine | Heads padded to 96 | to 80 | 4 images in one call (96 / 80) |
|---|---|---|---|
| RTX 5080 (mizuki) | 0.253-0.255 s | 0.243-0.254 s | 1.01-1.03 / 0.96-0.98 s |
| RTX PRO 6000 (shiro) | 0.125-0.129 s | 0.122-0.123 s | 0.474-0.482 / 0.454-0.458 s |

On the RTX 5080 with `OXINFER_GPU_PROFILE=1` the attention went from 198 to 182 ms of a profiled
pass (GEMMs 163 ms both); the soft tokens are 3.519e-4 from the layer-by-layer path's with either
padding. A split of the output tiles that gives every warp 5 of the 40 (16-row, 8-channel) tile
products instead of up to 6 (each warp 3 tiles for one 16-row half, 2 for the other) measured the
same (184 ms on the RTX 5080, 0.120-0.123 s a pass on the RTX PRO 6000): not kept. The scores'
products went 48 to 40 words and the values' 12 to 10 tiles, but the rest of a step (the
exponentials of 64 x 64 scores, the shared-memory traffic of P) does not shrink with the head.

**Metal.** The tower runs layer by layer there, its attention `Backend::attention`, which took the
flash kernel for heads of 64 and 128 only: heads of 72 went through per-head GEMMs (the scores of
a head as a 4096 x 4096 matrix, the operands packed per head on the host). Heads of 65 to 127 now
take the f32 flash kernel of 128 with zeros past their width (the scale their own). M3 Ultra,
the same command alternating (a switch of a test build), 3 runs each:

| | Per-head GEMMs | Flash, padded to 128 |
|---|---|---|
| tower, one image (passes 2, 3) | 1.743-1.757 s | 0.995-1.047 s |
| 4 images in one call | 6.53-6.54 s | 3.68-3.71 s |

Against the reference: the soft tokens 1.5e-1 from it before, 2.1e-1 now (the tower on Metal was
already that far, from something other than its attention, whose kernels are float32 either
way and within 4e-7 of the definition; the CPU's tower is 1.3e-3: its products' half-precision operands, now float32 on M1 to M4,
[Gemma 3 images](multimodal-input.md#gemma-3-images)), the prompt's KL 2.9e-5 -> 1.1e-5, 24/24 greedy tokens both. The backend's
attention against the definition in float64 (`tests/metal_families.rs`, 96 x 96, 2 heads of
72): 3.0e-7 through the GEMMs, 3.6e-7 through the padded flash.

## Quantization quality

Q8 and Q4 are both measured against the bf16 output distribution (itself within 1e-4 of the
transformers float32 reference). KL divergence of the next-token distribution on a test prompt is
about 1e-5 nats for Q8 and 3e-5 nats for Q4 on E4B, with the same top-5 tokens. Google also
publishes `gemma-4-*-it-qat-q4_0-unquantized` checkpoints trained for Q4_0; they load the same
way (`--quant q4` on that directory) but did not measure better than Q4 of the regular weights
here, and they are a different fine-tune (KL 0.03 from the regular model).

## Pre-quantized checkpoints

`--quant` normally quantizes the bf16 weights at every start. `--save-quantized DIR` writes the
result instead, so later runs (and browsers) load the int8 / int4 blocks as they are:

```sh
./target/release/oxinfer --model google/gemma-4-E4B-it --quant q4 --save-quantized models/gemma-4-E4B-it-q4
./target/release/oxinfer --model models/gemma-4-E4B-it-q4 -p "Hello"     # precision comes from the file
```

The output is ordinary safetensors: each quantized matrix `X` becomes `X.q8` (I8) + `X.q8s` (F32
scales) or `X.q4` (U8, two nibbles per byte) + `X.q4s` (F16 scales), in exactly the in-memory
layout of the kernels, so the loader borrows them without copying (`QBuf`). Only the tensors the
model reads are written: Qwen keeps its MTP head and its vision tower (in bf16), Gemma's vision
and audio towers are left out; `__metadata__` records the precision. Shards are at most 1 GiB (one allocation must stay under 2 GiB in wasm32), and large
tensors start on 16 KiB boundaries so Metal wraps them in place. The embedding tables are stored
quantized too and dequantized one row per token; tables that are only ever looked up (Gemma's
per-layer embeddings, Qwen 27B's untied input embedding) go to separate `model-tables-*` shards,
which the browser host keeps outside wasm memory. `OXINFER_TABLE_QUANT=bf16|q8|q4` overrides
their precision (default: the model's).

| Model | bf16 checkpoint | Q4 file | Load (in RAM) | KL vs bf16: Q4 at load / Q4 file |
|---|---|---|---|---|
| E2B-it | 10.2 GB | 2.6 GB | 0.40 s | 6.5e-4 / 5.9e-4 |
| E4B-it | 16.0 GB | 4.2 GB | 0.48 s (was 1.51 s) | 0.167 / 0.181 |
| Qwen3.8-27B | 55.6 GB | 15.1 GB | 2.55 s (4.6 s with `--mmap` before) | 0.130 / 0.133 (vs Q8) |

The KL column uses one fixed prompt whose last-token distribution is unusually sensitive; what it
shows is that the file adds nothing on top of Q4 itself (the per-layer embedding table at Q4 is
within noise of keeping it at higher precision). Q8 files match Q8-at-load the same way (E4B
7.1e-5 vs 6.7e-5). On Qwen3.5-0.8B, Q4 is too lossy in either form (KL ~1.3); use Q8 there.

## Release comparison and greedy agreement

Use a local Qwen3.5 checkpoint with MTP tensors. Build the examples on each revision with
the same compiler and profile, keeping each revision's binaries in a separate directory.
The following commands assume the repository root, Linux with CUDA, and Python 3.8 or newer.
On Apple Silicon, export `OXINFER_TEST_GPU=metal` for `check_greedy.sh` and pass
`--devices cpu,metal` to `release_compare.py`. For CPU-only timings use `--devices cpu`.

```sh
model=/path/to/Qwen3.5-0.8B
out=/tmp/oxinfer-current
cargo build --locked --profile ci --no-default-features --features gpu \
  --target-dir "$out" --example pf_check --example parity_bench
tools/bench/with-lock.sh tools/bench/check_greedy.sh "$out/ci/examples/pf_check" "$model"

# With parity_bench built separately on the two releases
tools/bench/with-lock.sh python3 tools/bench/release_compare.py --model "$model" \
  --binary v0.0.37=/tmp/oxinfer-37/ci/examples/parity_bench \
  --binary v0.0.38=/tmp/oxinfer-38/ci/examples/parity_bench > results.jsonl
```

[`check_greedy.sh`](../tools/bench/check_greedy.sh) uses the first 128 and 512 tokens of
[`corpus.txt`](../tools/bench/corpus.txt) by default. Supply other lengths after the model
argument. Each run generates up to 32 greedy tokens with eight threads, prompt lookup off,
`gpu_exact=1` and `fast_verify=0`. The script compares plain decoding with fixed-depth MTP
(three draft tokens) with and without probability logging. A speculative run that proposes
zero tokens or any difference in token IDs or trace lengths fails the check. Early end of
sequence can shorten all traces equally.

For manual comparisons, `pf_check --compare A B` reports the common greedy prefix and the
first step's top-token overlap. It computes the largest absolute log-probability difference
on the shared IDs and KL after renormalizing each distribution on those IDs. Always check the
overlap alongside KL. A single shared token yields zero conditional KL regardless of its
original probability. Use `--require-same` to enforce token agreement.

[`release_compare.py`](../tools/bench/release_compare.py) starts a fresh process for each
version and backend and reverses version order on alternate rounds. Each process warms up,
then measures prompt processing at 128 and 512 tokens and generation of 32 tokens after a
16-token prompt. The runner requests the same corpus and eight threads, disables prompt
lookup and drafting, and stops on an unexpected device, thread count or reported token count.
Each JSON line gives median rates across three repetitions and that process's peak resident
memory from `wait4`. RSS includes resident mapped pages and host allocations. GPU memory
is separate. Use more rounds on an idle host to investigate small differences.

### Local comparison on Qwen3.5-0.8B

The following ranges span two rounds each on a shared Linux machine with an AMD Ryzen
Threadripper 9970X and GeForce RTX 5080. Both releases used the same bf16 checkpoint and
`ci` profile. Throughput is in tokens per second.

| Revision | Device | Prompt 128 | Prompt 512 | Generate 32 | Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|
| 0.0.37 | CPU | 606–763 | 810–907 | 25.8–28.7 | 1885–1887 |
| 0.0.38 | CPU | 727–728 | 930–956 | 26.5–27.3 | 1886–1890 |
| 0.0.37 | CUDA | 4784–5056 | 8083–8560 | 301–321 | 2020–2021 |
| 0.0.38 | CUDA | 4996–5398 | 8670–8707 | 306–307 | 2019–2021 |

Host memory stayed within 5 MiB across releases per backend. The spread between rounds
limits the conclusions we can draw about small changes in speed.

A separate alternating comparison of 0.0.38 with the updated engine and benchmark on the
same host found peak RSS within 5 MiB of the release in both rounds on each backend.
CPU generation measured 36.6–38.9 tok/s on the release and 38.2–38.4 on the updated build.
CUDA measured 294–311 and 313–316 tok/s respectively. The two comparisons ran at different
times and show how much absolute rates can change with the machine's load.

### Greedy agreement on the same machine

With the engine changes through `eaea79c`, all 32 generated IDs agreed across CPU, CUDA
and both MTP runs for each prompt below. The first-step column compares plain CPU and CUDA
over all 20 top tokens, which were shared in each case. The accepted and proposed counts
were identical on both devices with probability logging on and off.

| bf16 checkpoint | Prompt tokens | MTP accepted / proposed | First-step max absolute log-probability difference |
|---|---:|---:|---:|
| Qwen3.5-0.8B | 128 | 17 / 39 | 1.24e-5 |
| Qwen3.5-0.8B | 512 | 20 / 31 | 2.48e-5 |
| Qwen3.5-4B | 128 | 22 / 27 | 1.38e-5 |

These checks cover the specified greedy prompts and exact GPU mode. Sampling and other
precision settings can give different sequences.

### M3 Ultra and DGX Spark

The same 0.8B check ran on an Apple M3 Ultra and two NVIDIA GB10 systems. The weights
and tokenizer had matching SHA-256 hashes on all four machines. The three additional GPU
traces matched the x86 CPU's 32 IDs at both 128 and 512 prompt tokens. Both Sparks also
returned byte-identical top-20 traces to each other. Against each machine's own CPU, the
largest first-step log-probability difference was 1.764e-5 on Metal and 2.623e-5 on CUDA.
MTP accepted 17 of 39 and 20 of 31 proposals respectively for the two lengths on all three.

One timing round per machine with the same eight threads and three repetitions, using the
benchmark at `82d0e9b` on ARM and the same engine and examples on x86. The rates are
medians in tokens per second. RSS accounting differs between macOS and Linux.

| Host | Backend | Prompt 128 | Prompt 512 | Generate 32 | Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|
| Threadripper 9970X | CPU | 844 | 963 | 31.4 | 1910 |
| RTX 5080 | CUDA | 5108 | 7636 | 286.0 | 2041 |
| M3 Ultra | CPU | 709 | 720 | 129.8 | 1963 |
| M3 Ultra | Metal | 1489 | 2057 | 298.5 | 2096 |
| DGX Spark A | CPU | 799 | 832 | 49.9 | 1894 |
| DGX Spark A | CUDA | 3806 | 5773 | 141.6 | 1764 |
| DGX Spark B | CPU | 868 | 903 | 62.9 | 1886 |
| DGX Spark B | CUDA | 3983 | 6020 | 142.5 | 1766 |

The [Inkling rollback tests](extra-tests.md) also ran on the RTX 5080 with AD-IQ2_M and
on one Spark with Q8_0. Replaying after rolling back 1, 3, 7 or 64 positions gave zero
maximum absolute logit difference in both cases. Prompt lookup proposed 22 and 16 tokens
respectively and preserved each device's 64-token greedy result. No separate draft model
was available for these two checkpoints.

## Short passes, a session that starts over, and plain decoding's bits under a drafter (December 17)

Four things looked into together; `examples/turn_time.rs` (the first token of a
conversation's next turn, on the session that holds it and on one that held nothing),
`examples/prefix_check.rs` (which now prints what starting over costs) and
`examples/draft_exact.rs --bits` are the tools. Every reply compared below has the bits of
a session that held nothing.

**A short pass after a checkpoint.** Qwen3.5-9B's slow short passes were its MTP decoder's,
not the model's: `MtpDecoder::prefill_chunks` read a prompt chunk through
`forward_hidden_mm`, which runs 2 to 31 tokens on the host, where plain decoding
(`prefill_hidden`) takes the device's prompt plan for them. The decoder now reads its
chunks as plain decoding does (`QwenModel::prefill_hidden_rows`). First token of a next
turn, ms, three conversations of 2 runs or more (the new message read: 20 to 22, 28 to 30
and 44 to 46 tokens; in brackets the same prompt on a session that held nothing):

| | before: about 22 read | about 30 | about 46 | after: about 22 | about 30 | about 46 |
|---|---:|---:|---:|---:|---:|---:|
| DGX Spark, Qwen3.5-9B bf16, MTP (the default) | 397 to 406 | 469 to 485 | 208 to 261 (827 to 1157) | 190 to 193 | 193 to 196 | 189 to 194 (405 to 419) |
| the same, `mtp=0` | 171 to 173 | 172 to 175 | 173 to 177 (351 to 361) | 167 to 176 | | (347 to 357) |
| Qwen3.5-0.8B, MTP | 48 to 58 | 48 to 58 | 36 to 38 (112 to 140) | 28.4 to 33.4 | | (70 to 75) |
| the same, `mtp=0` | 25 to 28.6 | | (60 to 65) | the same | | |
| Qwen4-35B-A3B UD-Q4_K_M, MTP | 113 to 118 | 125 to 127 | 141 to 146 (286 to 322) | 106 to 113 | 118 to 131 | 137 to 143 (277 to 350) |
| the same, `mtp=0` | 104 to 109 | 111 to 128 | 127 to 149 (257 to 289) | 99 to 104 | 110 to 114 | 124 to 128 (250 to 284) |
| Qwen3.8-27B UD-Q4_K_M | 210 to 250 | | (453 to 514) | 215 to 230 | | |
| the same with its DSpark draft | 228 to 248 | | (524 to 565) | 226 to 240 | | (509 to 533) |
| Llama-3.2-1B Q4_K_M | 11.5 to 12.9 | | (27.5 to 29.5) | the same | | |
| Inkling-2-Mini Q8_0 (11 and 19 tokens read) | 156 to 394 | 402 to 474 | (535 to 1028) | the same | | |
| M3 Ultra (Metal), Qwen3.5-4B bf16, MTP | 164 to 210 | 167 to 189 | 114 to 133 (355 to 535) | 92.5 to 94.8 | 92.5 to 94.8 | 106 to 108 (246 to 264) |
| the same, `mtp=0` | 85.8 to 86.3 | 84.9 to 86.7 | 96.2 to 97.1 (223 to 240) | 84.8 to 85.3 | 84.4 to 86.6 | 96.5 to 96.9 |
| M3 Ultra, Qwen3-8B Q4_K_M | | | | 66.8 to 67.3 | 66.9 to 67.5 | 87.0 to 87.3 (178 to 200) |

(Qwen4 had its own short plan already, so its figures moved within their spread.
Inkling-2's vary from run to run by more than their size on that machine, in both builds;
its passes run on the device whatever their length.) With the MTP layer off a pass of
Qwen3.5-9B bf16 costs about 115 ms whatever its length under a hundred tokens, the 18 GB of
weights read once, and the last token's step 60: 170 ms for a next turn against 135 for a
whole prompt of 85 tokens in one pass is that, not a slow path.

What the other families do with a pass of 2 to 31 tokens, read from the code and not
measured (the Spark's hub cache holds none of them): Gemma, Qwen, Llama and Inkling-2 run
it on the device (Inkling-2 on Metal up to 16 tokens without the prompt arena); DeepSeek
V4 and V4.1, GLM-5, Mistral Large 4, Kimi, Raon, Nemotron and Longcat read it with the
host's loop, which hands single matrix products to the backend from 32 rows on CUDA and 16
on Metal.

**Measured on CUDA for the one of them that fits these machines (December 18).** Of those
families only Raon-1 nano (7.1 GB of bf16 safetensors) is small enough to fetch; the others'
smallest files are 97 GB and more (DeepSeek V4.1's 233 GB is on the Spark but is read from
storage there, where a pass is the storage's time), and tiny fixtures scaled up would say
nothing. On Raon the 32-row rule is not what keeps a short pass on the host: CUDA also asks a
product for 1e9 of work (2 x rows x outputs x inputs), and Raon's largest matrices (6144 x
1536) reach that from 53 rows. So both floors were moved (`OXINFER_CUDA_MIN_T`,
`OXINFER_CUDA_MIN_FLOPS`, read once, for measuring), `turn_time`, 3 runs, the first token of a
next turn that reads 21 / 25 / 38 tokens, ms:

| rows from, work from | DGX Spark (unified) | RTX 5080 (16 GB of its own) |
|---|---|---|
| 32, 1e9 (the default) | 110 to 115 / 116 to 122 / 153 to 159 | 133 to 140 / 137 to 140 / 162 to 174 |
| 16, 8 or 2 with 1e9 | 112 to 117 / 113 to 124 / 153 to 158 (nothing moves: the work rule holds) | |
| 32, any work | 112 to 113 / 118 to 120 / 114 (270 the first time) | |
| 16, any work | 97 to 98 / 101 to 105 / 114 to 115 | 125 to 127 / 130 to 136 / 149 to 153 |
| 8, any work | 98 / 102 to 105 / 114 to 119 | |
| 2, any work | 93 to 96 / 98 to 99 / 110 to 112 | 125 to 127 / 132 to 133 / 150 to 151 |

The figures are the first of three conversations (the other two were within the same ranges
where they were looked at). Every reply has the bits of a session that held nothing: all nine
rows at the default and with the floor Raon has now (12 of 12 steps, or all 8 and 11 of the
two replies that end sooner), the measured row at the other settings; and the greedy text of
a 72-token prompt is the CPU's with either floor. The next turns of the chat format read 21 tokens at least, so
16, 8 and 2 rows are one measurement: nothing here says anything about passes of 2 to 15
tokens.

What it costs: the products need the matrices on the device. The Spark reads them where the
host has them, so nothing more is held, and the first prompt of a run (72 tokens) takes 0.33 s
in place of 0.27. The RTX 5080 holds copies: 2.1 GB more of the card (4,317 MiB at a run's
peak against 2,199) and a first prompt of 0.37 to 0.39 s in place of 0.27 to 0.28, for next
turns 3% to 10% sooner.

So Raon's passes of 16 tokens and more hand every product to the device on a unified-memory
CUDA device (`raon::CUDA_FLOOR`, `gpu::with_matmul_floor`), and nowhere else: with the
default now, the Spark's next turns are at 93 to 100 / 98 to 106 / 109 to 118 ms (13% to 30%
sooner) and a prompt read by a session that held nothing at 212 to 244 ms in place of 254 to
311. A card of its own keeps its floor for Raon, and DeepSeek V4 / V4.1, GLM-5, Mistral Large
4, Kimi and Longcat keep theirs everywhere: none of them was measured, and their weights
come from storage on any machine here, where a product on the device is a copy per pass.
Metal is as it was (16 rows; not touched).

**A session that starts over.** A prompt that shared nothing with its session's began
with `Engine::reset`, a new session. Traced on the Spark
(Qwen4-35B-A3B UD-Q4_K_M, `prefix_check tokens=78`, `OXINFER_CUDA_DECODE_TRACE=1`): 12.7
to 23.5 ms, of which the device's part was 2.4 ms to free its state and, at the next
prompt's first pass, 3.3 to 3.8 ms for its 61 state buffers (66.2 MB) and 0.5 ms for the KV
copies (256 positions, 13.1 MB). The rest was the host's: the 61 recurrent states, page
aligned and zeroed, and the conversation's checkpoints, 66 MB each in one allocation,
unmapped there and mapped again, page by page, when the next prompt took its own. Keeping
the states alone left 7 to 10 ms. `QwenModel::renew_session` zeroes the states in place (in
parallel, 0.3 to 1.0 ms), cuts the caches to nothing, keeps the device state and at most 3
of the checkpoints' allocations for the next conversation's; an MTP decoder starts over
around the same session. A prompt that shares nothing with its session's starts over this
way (`Engine::start_over`); `Engine::reset`, which a pool also calls to let go of an idle
session's caches, still makes a new session, so that the memory goes back. Starting over
now takes 0.36 to 1.05 ms with and without the MTP
layer, and a prompt of 78 tokens read from its start 120 to 121 ms for 128 to 130. What
is cleared is what a conversation wrote: the states are written whole by any prompt, the
caches are cut and not zeroed. A session whose caches hold room for more than 4096
positions is still made anew, so that a long conversation's memory goes back; an idle
session keeps up to three checkpoints' allocations (200 MB for Qwen4, 450 MB for
Qwen3.8-27B), as it did while its conversation lasted.

**Exact rounds and plain decoding's bits.** Two things kept a drafter's replies from
plain decoding's bits, both in how the decoder read its prompt and neither in its rounds.
A reply's first logits came from the host's head where plain decoding takes the device's
matrix-vector kernels (`logits_device`): that was the DSpark decoder's first step. And the
MTP decoder's short prompt chunks ran on the host (above), so its caches had other rounding
and every step after did. With both read as plain decoding reads them, replies with plain
decoding's bits (8 prompts, 100 steps of 4 log-probabilities each, on a session that held
nothing and on a used one; 60 steps for Qwen3.8-27B):

| | before | after | tok/s before -> after |
|---|---:|---:|---|
| M3 Ultra, Qwen3-8B Q4_K_M, its DSpark draft, `fast_verify=0` | 0 of 8 | 8 of 8 | 100.3 to 103.1 -> 100.3 to 101.9 |
| M3 Ultra, Qwen3.5-4B bf16, its MTP layer (exact by default) | 0 of 8 | 8 of 8 | 94.0 -> 97.1 to 97.7 |
| DGX Spark, Qwen3.5-9B bf16, its MTP layer (CUDA: always exact) | 0 of 8 | 8 of 8 | 24.3 to 24.6 -> 24.4 to 24.8 |
| DGX Spark, Qwen3.8-27B UD-Q4_K_M, its DSpark draft | 0 of 8 | 8 of 8 | 21.9 to 23.6 -> 22.5 to 24.0 |

It costs nothing, so "exact" now means plain decoding's bits: on CUDA for every drafter by
default, on Metal for an MTP layer and prompt lookup by default and for a DSpark draft with
`fast_verify=0`. `tests/gpu_draft_plain_bits.rs` holds an MTP layer and a DSpark draft to
it on CUDA and Metal (a reply, the request again and a next turn, with the policies' own
rounds and with every round drafting).

**Exact DSpark rounds under plain decoding on Metal.** The policy did price its exact
rounds with the exact kernels' prior (`CostPrior::detect(fast_verify)`), and on most runs
it drafted little: 1806 of 1990 rounds plain steps at 9.55 ms, 155 rounds of 2 drafts
verified at 3.2 + 20.6 ms for 2.36 tokens. One run in three or four was far worse: a plain
step that the machine's other work held up once (97 ms among steps of 10) moved the
policy's moving average of the plain step from 10 to 28 ms, draft rounds at 14 ms a token
then won against it, and as a policy that drafts every round runs no plain step, nothing
measured it again: 650 rounds to the end of the session, 84 tok/s. The plain step's cost
is now the median of the last 5 (`spec_cost::PlainCost`), and a policy that drafts round
after round takes a plain step every 64 rounds, 2 more at once when that one is not within
25% of what it holds; the MTP policy has the same. Qwen3-8B Q4_K_M with its DSpark draft,
8 prompts of 300 tokens on a used session, 3 runs each, the cluster's server on the
machine:

| | before, tok/s | after |
|---|---:|---:|
| plain decoding | 106.2 to 107.3 | 106.5 to 108.7 |
| exact, prompt lookup off | 84.9 to 105.3 | 100.7 to 104.0 |
| exact | 96.8 to 102.8 | 101.5 to 103.9 |
| fast (the default for a DSpark draft on Metal) | 119.6 | 118.4 to 120.4 |

Exact DSpark rounds stay 3% to 5% under plain decoding: the probes (2% of the plain steps'
time by the policy's budget, and what a probe costs beside its own round, the draft's
context caught up and the device's chain of plain steps left). Not removed; the default on
Metal for a DSpark draft stays the fast kernels. Qwen3.5-4B with its MTP layer: 101.9 to
102.6 for 79.5 to 79.8 plain, as before. On CUDA, where the rounds are exact by default,
drafting is far ahead of plain decoding (the table above: 24 tok/s against 13.6 to 14.0
with the MTP layer, 22.5 to 24.0 against 13.3 to 13.7 with the DSpark draft) and the same
policy code runs.

## A lone CPU request through the server (December 17)

On an M3 Ultra a request alone on the CPU got 39 to 42 ms a token from the server where a
one-token step of the same model takes 24 ms (Qwen4-35B-A3B UD-Q4_K_M) and 31 (Inkling-2
Mini). Two causes, both in how the reply's steps reach the thread pool, none in the HTTP
path (a sample of the server during a reply: the request's thread is in the model's
forward pass all the time, nothing in sampling or in writing the stream).

**The request thread's QoS.** The thread that starts a parallel region runs a share of it,
and the region ends when its slowest share does. The pool's threads run at the
user-interactive class, and so does the thread that made the pool (the command line's main
thread). A server's request thread is made later and kept the default class: macOS
scheduled its share behind the others'. `Pool::run` now gives the thread that starts a
region the pool's class the first time it does (`pool::join_qos`; Apple only, nothing
elsewhere). This was the whole difference between the server and `oxinfer run`: 38.7 to
41.5 ms a token against 31 before, 31.7 to 32.4 against 31 with it.

**Rounds without a draft on every thread.** Prompt lookup is on by default, and a reply
with nothing to copy from its prompt is decoded as rounds without a draft: one-token steps,
but not on the threads of one. Plain decoding's steps stop at the performance cores
(`pool::decode_scope`: 24 of the M3 Ultra's 32 threads,
[above](#cpu-decode-threads-on-the-m3-ultra-december-2026)); a round kept all 32, and each
region of its step waited for the shares on the efficiency cores: 31 ms where the plain
step takes 24.7, on the command line as on the server (`--no-lookup` gave 40.4 tok/s where
the default gave 31.0). A round without a draft now takes the decode scope
(`lookup::LookupRounds`, and the DSpark and MTP decoders' rounds without a draft); rounds
that verify drafts keep every thread, as before.

M3 Ultra, the machine's cluster server idle, a 36-token prompt and 200 greedy tokens,
three requests each (two runs for the command line), `device=cpu`:

| | before | the QoS alone | both |
|---|---|---|---|
| Qwen4-35B-A3B UD-Q4_K_M, server, ms a token | 38.7 to 41.5 | 31.7 to 32.4 | 24.6 to 25.3 |
| the same, `oxinfer run`, tok/s | 31.6 to 32.3 | 31.0 | 40.2 to 40.4 |
| Inkling-2 Mini AD-Q4_K, server, ms a token | 45.2 to 45.8 | | 29.3 to 29.6 |
| the same, `oxinfer run`, tok/s | 27.2 to 27.7 | | 32.8 to 33.5 |

The server and the command line now agree with each other and with the one-token step
(Qwen4: 24.6 to 25.3 ms a token for 24.8; Inkling-2 Mini: 29.3 to 29.6 for 30.2). The
replies are the same tokens: the number of threads does not change a step's bits.

**The MTP and DSpark decoders' rounds, timed (December 18).** Their rounds without a draft
took the decode scope with the lookup's and had not been timed. Same machine, same 200
greedy tokens, `device=cpu`, a build with the two decoders' scope taken out against the
current one, twice each on the command line and three requests through `oxinfer serve`:

| | before | after |
|---|---|---|
| Qwen4-35B-A3B UD-Q4_K_M `--mtp`, `oxinfer run`, tok/s | 28.2, 31.9 | 37.9, 38.0 |
| the same, ms a main forward (192 or 193 for 199 tokens) | 33 | 26 |
| the same through the server (`mtp=1`), ms a token | 31.5 to 34.5 | 25.0 to 25.5 |
| DeepSeek V4.1 Flash AD-MXFP4 with its DSpark draft, `oxinfer run`, 59 tokens, tok/s | 4.9, 5.0 | 5.0, 5.1 |

On the CPU the cost-aware MTP policy drafts in 12 to 14 of Qwen4's 193 rounds (6 or 7
drafts of 12 to 14 accepted), so nearly every round is one without a draft and the whole
reply gains what a lookup reply gained: a fifth less time a token, on the command line and
through the server.
The DSpark figure says nothing either way: the 433 GB model streams from storage on this 96
GB machine (the reply stalled on reads for 65% of its time, 411 to 423 ms a forward), and
its 27 rounds drafted 34 tokens of which 32 were accepted: few are without a draft, and the
rounds that verify one keep every thread. No DSpark target that fits in memory is on that machine; its server was not timed.

Where there was no gap, nothing changed. Metal on the same machine (Qwen4 UD-Q4_K_M, 300
tokens): the server 9.6 ms a token before and after, the command line 101.8 to 103.3 tok/s
(9.7 to 9.8 ms). A DGX Spark (20 cores, none slower by enough for the decode scope to leave
them out; Linux has no QoS class): the CPU server 42.2 to 42.5 ms a token before and 42.2
after (single runs of 47 to 52 on both, the machine being shared), the command line 22.2 to
23.1 tok/s before and 23.3 to 23.4 after; on CUDA the server 17.4 to 19.3 ms a token and
the command line 54.8 to 57.3 tok/s (17.5 to 18.2 ms) before, 16.9 to 19.3 ms and 56.8 to
57.2 tok/s after.

Test: `pool::tests::a_thread_that_starts_a_region_has_the_pools_qos` (Apple). Not run: an
M5, DSpark and MTP rounds without a draft on the CPU (the same scope, not timed), the
efficiency cores of other machines.
