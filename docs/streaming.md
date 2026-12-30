# Streaming weights from flash (models larger than RAM)

`--stream` (Qwen3.5 / Qwen3.8, Gemma 4 / Gemma 3 including 26B-A4B's experts, Mistral Large 4, on by default when its checkpoint does not fit in the device's memory, `--no-stream` / `stream=off` turning that off; implies `--mmap`) runs a model whose weights do not fit in memory
by reading them in place from the mapped file while a reader thread fetches the next layers. It
is aimed at phones: HauhauCS's Qwen3.8-27B GGUFs (Q2_K_P 10.7 GB, Q4_K_P 17.9 GB) on a 12 GB
iPhone. Every forward pass reads the units (decoder layers, LM head, MTP layer, draft head)
cyclically, so an LRU page cache smaller than the model never hits: each page is gone before its
next use. With `--cache-budget-gb F` oxinfer manages the cache itself instead: a fixed resident
set of `F` minus the read-ahead window stays cached (draft units first, since a round runs them
up to 8 times, then evenly spaced layers so the reader can work ahead while they compute) and
every other unit is dropped from the cache right after use. The page cache then holds the
resident set plus the window and nothing else, so each pass reads exactly the streamed bytes.

[Nemotron-H text models](nemotron.md#streaming-weights) also support explicit
`--stream` on the CPU. This includes Nemotron-Labs Cascade 3 in BF16,
supported GGUFs and copies made with `--save-quantized`. The model reads
only the experts selected for the current pass unless prediction is enabled.

## Choosing a cache or split

| Goal | Starting point |
|---|---|
| Open a frequently used model faster | Convert [Qwen4 MLX](qwen4.md#mlx-4bit) or [Glimmer NVFP4](muse-glimmer.md#mapped-nvfp4) once with `--save-quantized DIR`. Reopen `DIR` with `--mmap`. Allow disk space for both copies during conversion. |
| Limit the host page cache used for streamed weights | Use `--stream --cache-budget-gb 6` for a 6 GB budget. [Cascade 3](nemotron.md#streaming-weights) supports this on CPU. Leave room for the session, scratch space, and other applications. |
| Keep frequently used MoE experts in the host cache | Use `--expert-cache-mb` for streamed models. [Split LookAtMyQuant packs](lookatmyquant.md#cpu-expert-cache-in-split-packs) have a separate `--cold-cache-mb` setting. |
| Keep split Qwen4 experts on the GPU | LookAtMyQuant on [Metal](lookatmyquant.md#keeping-every-expert-on-metal) and [CUDA](lookatmyquant.md#keeping-every-expert-on-cuda) accepts `--gpu-cache-mb 3072` for a bounded cache, `all` for preloading, or `auto` for automatic sizing. |
| Run on a busy CUDA card | [`OXINFER_GPU_SPLIT=free`](performance.md#using-the-available-memory-on-a-shared-cuda-card-december-30) sizes a supported hybrid plan to the memory currently available. Streamed Glimmer uses this by default. |
| Avoid reading the same prompt again | Use [session snapshots and the prompt cache](sessions.md) to reuse the state computed from the tokens. |

Use `--profile` for a split pack or `--stream-trace` for streamed weights.
On a server, [Status](server.md#status-cancelling-and-the-caches) shows
the bytes read and cache usage while the model stays loaded.

## How the reader works

Darwin details that decided the design (measured on an M5 Max): a clean file page only leaves
the cache through `msync(MS_INVALIDATE)` (`madvise(MADV_DONTNEED / MADV_FREE)` leave it cached);
`fcntl(F_RDADVISE)` and `pread` read at 13-14 GB/s while demand faults from compute threads
manage 2-3 GB/s and `MADV_WILLNEED` ~5 GB/s, so the reader issues `F_RDADVISE` per 8 MB and then
touches the pages (mapping a 16 KB page costs ~1 us, so above ~7 GB/s the touching, not the SSD,
limits the reader); a full `mincore` costs ~15 ms per GB, so cached chunks are recognized from
three probe pages; `msync(MS_INVALIDATE)` itself costs ~50 ms per GB, so an evictor thread drops
used units instead of the compute thread (160 ms per pass on Q2_K_P at an 8 GB budget). Metal
wraps the mapped weights without copying for GPU prefill, but a live no-copy buffer keeps its
pages from being evicted, so streamed units get per-call buffers that are released after each
matmul (`Lin::set_transient_device`). A pass's embedding rows are read through the streamer
before the lookup (with priority over the read-ahead) rather than faulting in page by page.

| Option | Meaning |
|---|---|
| `--stream` | stream weights from the mapped file, reading ahead in execution order |
| `--cache-budget-gb F` | page cache the model may use (resident set = F - prefetch window; streamed units evicted after use) |
| `--memory-limit-gb F` (`memory_limit_gb`) | the memory the model may use, as an iOS app's limit: streaming, its budget and Inkling-2's GPU fit are decided on it (a phone's 6-8 GB tried on a desktop) |
| `--resident-mb N` | resident set size instead of the budget's |
| `--prefetch-mb N` | read-ahead window (default 768) |
| `--resident-mode M` | `cache` (clean file pages, default), `lock` (`mlock`), `copy` (anonymous memory over the same addresses) |
| `--flash-mbps N` / `OXINFER_FLASH_MBPS` | emulate storage that reads N MB/s (the reader sleeps per uncached byte) |
| `--stream-io M`, `--stream-threads N` | `advise` (default on Apple), `pread` or `touch`; reader threads (default 2; off Apple the parts a pass waits for are read by up to 16) |
| `--stream-trace` | one line per token / speculative round, and one per prefill: bytes read vs cache hits, stall time |
| `--stream-gpu M` | `auto` (default: dense models decode on the GPU, MoE models measure both on their first tokens and keep the faster), `on`, `off` (Qwen3.5 / 3.8, Gemma 4 / 3; engine / C API / server key `stream_gpu`) |
| `--stream-predict N` | DeepSeek V4.1 GPU decoding: while experts miss, the experts the next N layers' routers predict are read with the misses (0 off, at most 4; default 2 while the part cache has room for a step's experts, none once it is full; engine / C API / server key `stream_predict`, `gpu::set_stream_predict`; `OXINFER_DS41_PREDICT` overrides) |
| `--expert-cache-mb N` | MoE: page cache kept for recently used routed experts (default: what the budget leaves after the resident set) |
| `--expert-predict` | MoE: guess the next layer's experts and read them ahead (off by default, see below) |
| `--cold-start` (`cold_start`) | drop the model's pages from the page cache before the first pass, as after a reboot (default: use what an earlier run left cached, see below) |
| `--threads N`, `--qos C`, `--efficiency-threads N` | compute threads; their QoS class on Apple platforms (`interactive` default, `initiated`, `utility`, `background` = efficiency cores only); how many of them run at background QoS |

With `--mtp`, streaming defaults to up to 8 drafts with a cost-aware draft length
(`--mtp-cost`): each round picks the length with the most expected tokens per second from the
measured round time at each length and the measured acceptance at each draft position. When a
pass streams 5-12 GB, verifying 9 tokens costs about what verifying 1 does, so long drafts pay
off; in RAM the same policy settles on 2-3. Long drafts stay exact: `--mtp` verifies up to
`draft + 1` tokens on the batch-invariant decode kernels (`MtpOptions::exact`,
`kernels::set_decode_max_tokens`; greedy output checked token for token against plain greedy
over 160 tokens with 8 drafts, embedded layer and FastMTP sidecar). The rewind after a partial acceptance replays
the delta rule instead of keeping per-token states, so an 8-draft round needs one extra copy of
the recurrent state (151 MB on Qwen3.8-27B) rather than eight.

Verification passes of 3-16 tokens on GGUF weights run multi-token kernels (`kernels_ggml.rs`)
that unpack each weight super-block once for all tokens of the pass; before, the decode kernels
ran in token pairs and unpacked every block once per pair, which on HauhauCS's files (Q2_K_P is
mostly IQ3_XXS and IQ3_S grid formats, Q4_K_P mostly Q5_K) made unpacking the main cost. There
are two variants, both repeating the one-token kernels' f32 operations in the same order (the
integer sums are exact either way), so every row stays bit-identical whatever the token count
and the speculative greedy output equals plain greedy; no exactness switch is needed:

- SDOT, one weight row at a time against all tokens: Q4_K, Q5_K, IQ4_XS, and every format
  without i8mm;
- SMMLA (Armv8.6 i8mm, detected at run time: A15 / M2 and later, so the A19 Pro and the M5) on
  2x2 tiles of rows and tokens, the activations interleaved per token pair, from 4 tokens on:
  the formats with integer scales per 16 (Q2_K, Q3_K, Q6_K, IQ2/IQ3/IQ1), where SDOT needs many
  extra instructions to apply the scales. On the M5's cores SMMLA issues at half SDOT's rate
  for twice the multiply-adds (5 vs 10.5 G instructions/s per core, ~9-cycle latency) and does
  not overlap other vector work, so it buys nothing for the per-32 f32-scale formats.

The blocks-of-32 formats (Q8_0, Q4_0, IQ4_NL, MXFP4, Q4_1, Q5_0, Q5_1) and oxinfer's Q4 run
their one-token kernels on column groups of up to 8 tokens instead (see
[Multi-token passes and MoE experts on the CPU](speculative-decoding.md#multi-token-passes-and-moe-experts-on-the-cpu));
`Pairs` turns that off too.

`kernels::set_multi_token_kernels(MultiTokenKernels::{Auto, Dot, Pairs})` (or
`OXINFER_MULTI=auto|dot|pairs`) picks them (`Pairs` is the previous behaviour, for comparisons);
`kernels::cpu_has_i8mm()` reports the feature. One core, a 4096 x 5120 matrix, ns per 256
weights per token (`examples/kernel_bench.rs`):

| Format | 1 token | 4 tokens: pairs / SDOT / auto | 9 tokens: pairs / SDOT / auto | 9 tokens speed-up |
|---|---|---|---|---|
| IQ3_XXS | 20.6 | 11.3 / 6.9 / 6.0 | 12.2 / 5.2 / 4.1 | 2.9x |
| IQ3_S | 23.1 | 12.5 / 7.7 / 7.0 | 13.6 / 5.4 / 4.8 | 2.8x |
| Q2_K | 10.3 | 7.3 / 5.5 / 5.5 | 7.6 / 4.9 / 4.5 | 1.7x |
| Q3_K | 10.7 | 7.6 / 5.4 / 5.0 | 8.0 / 4.3 / 4.0 | 2.0x |
| Q6_K | 10.3 | 6.8 / 5.0 / 4.7 | 7.2 / 4.2 / 3.8 | 1.9x |
| Q4_K | 6.2 | 4.5 / 3.7 / 3.7 | 4.8 / 3.3 / 3.3 | 1.5x |
| Q5_K | 9.7 | 6.0 / 4.6 / 4.5 | 6.6 / 3.7 / 3.7 | 1.8x |
| IQ4_XS | 6.8 | 4.5 / 3.5 / 3.5 | 4.8 / 3.0 / 3.0 | 1.6x |

Whole verification passes (recording forward plus the LM head over every token,
`examples/pass_bench.rs`, the old and new kernels alternating pass by pass, best of 5):

| Model | Threads | 1 token | 2 tokens | 4 tokens: old / new | 9 tokens: old / new |
|---|---|---|---|---|---|
| Q2_K_P | 3 | 0.54 s | 0.65 s | 1.77 / 1.00 s | 3.04 / 1.14 s (2.7x) |
| Q2_K_P | 6 | 0.50 s | 0.54 s | 0.75 / 0.43 s | 1.74 / 0.67 s (2.6x) |
| Q4_K_P | 3 | 0.30 s | 0.46 s | 0.99 / 0.76 s | 1.71 / 1.03 s (1.7x) |
| Q4_K_P | 6 | 0.16 s | 0.21 s | 0.40 / 0.31 s | 0.91 / 0.59 s (1.55x) |

(Best of 5; the machine was shared, so single passes varied by up to 40%. One- and two-token
passes run the same kernels as before.)

The activation quantization for several tokens now runs vectorized and in parallel, with the
same values as before.

MoE models (Zawen-v0.1-35B-A3B and other Qwen3.5/3.6 MoE checkpoints) stream only the experts a
pass routes to: a MoE layer's unit holds its attention / DeltaNet weights, the router and the
shared expert, and each routed expert is an on-demand part of it (`UnitSpec::parts`) that the
layer requests once routing is known (`StreamHook::need_parts`), read with priority over the
read-ahead and then kept in a part cache sized by what the budget
leaves (`StreamOptions::part_cache_bytes`). A pass that used at least half of a unit's parts, 16 or more,
(a prefill chunk, which routes to nearly every expert of every layer and does so again at the
next chunk) only fills free room: with more experts than the cache holds, read in a cycle,
least-recently-used would evict each one just before its next use (DeepSeek V4.1, a 32k-token
prompt: 82% of the needed experts cached instead of 51%, 79.4 tok/s instead of 74.6). Such a
pass can name the parts to keep all the same (`StreamHook::keep_parts`, the most wanted first,
up to two thirds of the cache spread over the units): they enter as the most recently used
parts do. DeepSeek V4.1 names the experts of the last 24 tokens of a prompt, which the first
decode steps route to: 40 experts missed a step of 240 over the first 10 tokens instead of 86
on a 96 GB M3 Ultra ([the runs](deepseek-v4.md#deepseek-v41-flash-1214-ad-mxfp4-on-the-real-weights)). Zawen in oxinfer Q4 (19.5 GB), 6 GB budget at
2 GB/s, 3 threads, plain greedy: 0.13 -> 7.3 tok/s (14.2 -> 0.12 GB read per token: the dense
part, 1.1 GB, is resident and 78% of the requested experts come from the 4.1 GB part cache),
same tokens as without streaming. Guessing the next layer's experts from the residual stream
(`--expert-predict`) hides part of the remaining stall (77% -> 44% of the time) but the wrong
guesses read 27% more bytes, which the flash cannot afford: 6.9 tok/s, so it is off by default.

**Concurrent Qwen4 requests on the CPU.** Each group of up to 15
independent sessions reads a layer once. The reader gathers their token
and n-gram rows together, and reads each selected expert once per group.
Attention, recurrent states and n-gram histories stay separate. The
output mixer and language head share one read even for a single session.

On Qwen4-35B-A3B GSQ-RCO IQ2_S with the Q8_0 n-gram table, a 1.6 GB
cache kept 23 of 41 units resident. These are medians from three
alternating runs on eight Threadripper 9970X cores. Each session had
a different ten-token prefix, followed by two warmup steps and five
timed steps. A step generates one token per session.

| Sessions | Streamed units per step | MiB read per step | Aggregate tok/s |
|---:|---:|---:|---:|
| 2 | 36 → 18 | 2,215 → 1,323 | 2.4 → 4.2 |
| 4 | 72 → 18 | 4,312 → 1,608 | 2.8 → 5.9 |

To reproduce the comparison, run the command again with
`OXINFER_ROWS_SERIAL=1`. For a separate check against solo logits,
use `ROWS_CHECK=1` and leave out `OXINFER_ROWS_SERIAL`.

```sh
OXINFER_ROWS_CPU=1 OXINFER_ROWS_STREAM=1.6 OXINFER_ROWS_CTX=10 \
  cargo run --profile ci --example rows_bench -- "$MODEL" 5 2,4
```

**Prediction for Qwen4 and Nemotron-H.** On single-token CPU steps with
`--expert-predict`, Qwen4 estimates its expert inputs from the residual
streams before attention. Nemotron-H estimates the next router from the
previous block's input. The reader tries the higher-scoring half of the
estimate. Each forward pass still computes and uses the actual route.

In two cold 48-token greedy completions per model, the reader's predictions
were used 87% of the time on Qwen4 GSQ IQ2_S (224 MiB expert cache) and
87% on Cascade 3 Q4 (420 MiB). Both matched the text with prediction off.
Mean decode reads increased from 9.46 to 10.15 GB and from 22.25 to
25.47 GB respectively. Decode times varied under load, with no consistent
gain. Leave prediction off on bandwidth-limited storage.

**Expert cache priority.** With a mixture of experts, consecutive steps
can read different weights even if one step fits in the cache. A scan in
layer order can then evict a frequently used expert just before it is
needed. For sparse routes the cache remembers the last 32 passes through
the routed layers, including visits before an eviction. Two prior
selections give an expert one extra pass of priority, up to 16. A selection
in the preceding three passes counts twice. A tie goes to the most recent
access. Unused predictions earn no priority. Broad prompt scans still
follow the policy above. The weight budget stays the same.

These are misses during 22 timed steps per width, replaying the actual
Qwen4-35B-A3B GSQ-RCO IQ2_S CPU routes through the previous and current
cache policies. The previous policy favored repeated selections only when
one step was unlikely to fit. The measurements use 47-token excerpts from
`tools/bench/corpus.txt`, two warmup steps and a shared cache across widths.
A miss can still be served from the operating system's page cache.

| Expert budget | 1 session | 4 sessions | 8 sessions |
|---:|---:|---:|---:|
| 224 MiB | 4,808 → 4,829 | 22,727 → 19,563 | 39,743 → 35,899 |
| 1,416 MiB | 2,340 → 2,281 | 11,886 → 9,722 | 22,991 → 20,403 |
| 2,250 MiB | 1,539 → 1,539 | 6,644 → 5,949 | 17,997 → 12,941 |

```sh
OXINFER_ROWS_CPU=1 OXINFER_ROWS_STREAM=4 OXINFER_ROWS_EXPERT_MB=1416 \
OXINFER_ROWS_CTX=47 OXINFER_ROWS_CORPUS=tools/bench/corpus.txt \
cargo run --profile ci --all-features --example rows_bench -- "$GGUF" 22 1,4,8
```

The benefit depends on the prompts. With synthetic 24-token prompts
and 1,416 MiB the same comparison gave 5,868 → 5,944 misses with four
sessions and 20,871 → 11,873 with eight.

**Earlier measurements against least recently used eviction.**
On Qwen4-35B-A3B GSQ-RCO IQ2_S, two 64-token greedy CPU completions
with `--stream --cold-start --cache-budget-gb 3` each made 20,480 expert
requests. The table shows the streamer's estimate of GB read during
decode, before and after favoring repeated selections. All outputs
matched. The larger cache already held a step's experts and the
difference there was small.

| `--expert-cache-mb` | Python moving average | Lighthouse story |
|---:|---:|---:|
| 144 | 16.48 → 12.11 | 17.37 → 11.99 |
| 224 | 16.24 → 10.71 | 17.36 → 10.08 |
| 512 | 7.16 → 7.08 | 6.45 → 6.57 |

On NVIDIA's Nemotron-Labs-Cascade-3-30B-A3B BF16 release,
`--stream --cold-start --cache-budget-gb 5 --prefetch-mb 512`
left 0.78 GB for the 58.76 GB of routed experts. In 48 tokens of the
story, 845 of 6,624 expert requests hit the cache, up from zero. Reads
fell from 128.44 GB to 111.55 GB. The reply matched the regular mapped
run. This budget still requires substantial storage bandwidth.

Starting state. Streaming used to drop every page of the model from the page cache when it
started (`StreamOptions::cold_start`, then on by default), so that each run started as after a
reboot: a second run of the same model read everything again. It now keeps what an earlier run
left (`cold_start` off by default; `--cold-start`, engine / C API / server key `cold_start=1`, for
the old start): the on-demand parts found cached (three pages of each span resident) fill the part
cache, oldest first out like the others, within its budget, and the cached parts it has no room
for are dropped. DeepSeek V4.1 IQ1_M, 128 greedy tokens after a short prompt: 15-16 tok/s on the
second run instead of 10-11 (the experts of the previous run are hits).

**Planning scattered reads.** Embedding and n-gram lookups sort the requested
pages by address and combine overlapping ranges within each file. On Linux x86-64
with 4 KiB pages, the first 2,048 tokens of `src/qwen4exp.rs` (at `3438c0c2`)
using the mapped Qwen4-35B-A3B MLX 4-bit release requested 98,304 ranges
across the code, scale and bias tables. Both planners selected the same 65,231
pages. Median planning time over seven alternating runs fell from 2.90 s to
3.68 ms. At 512 tokens the same check took 213 ms and 0.82 ms. These figures
exclude page-cache probes, I/O and the forward pass.

With the same lookup pages already resident, a second test timed the
entire `StreamHook::need_ranges` call, including page-cache probes. Each
single-page row needs only one residency check, even if a different row
misses. Median time over five requests per build went from 293 ms to
10.0 ms at 512 tokens and from 3.20 s to 31.9 ms at 2,048 tokens. The
page counts and sampled bytes agreed. This test measures the reader on
a warm cache and excludes model computation.

On-demand reads (routed experts, DeepSeek V4.1's engram rows) request every missing chunk first
(asynchronous advisory reads on Darwin, `madvise(WILLNEED)` elsewhere) and touch the chunks after,
instead of one read in flight per reader thread. The engram rows of a 2048-token prefill chunk are
~50k scattered pages of a 110 GB table: 2.0 -> 0.85 s per engram layer. To find a request
already cached, each chunk's middle page is probed (one `mincore`, ~1 us however small; three
pages a chunk cost a warm V4.1 decode step 2.2 ms, one costs 1.0): a chunk the OS emptied is
still found and read in bulk, one it thinned out faults its missing pages in where they are used.

Measured on the M5 Max with the phone's limits emulated (`--cache-budget-gb`, `--flash-mbps`;
greedy, a 40-token answer to a short prompt, CPU decoding; "3 threads" approximates the
iPhone's 2 performance + 4 efficiency cores), before the multi-token kernels. Pass times were
within a few percent between repeated runs even with other jobs on the machine, since the
emulated storage dominates:

| Model | Budget | Flash | Resident / streamed per pass | Plain | `--mtp` (cost-aware, up to 8) |
|---|---|---|---|---|---|
| Q2_K_P | 4 GB | 1 GB/s | 3.1 / 7.1 GB | - | 0.35 tok/s (2.60 tok/pass) |
| Q2_K_P | 6 GB | 2 GB/s | 5.2 / 4.9 GB | 0.39 tok/s | 0.90 tok/s; 3 threads 0.91; FastMTP sidecar 0.73 |
| Q2_K_P | 8 GB | 3 GB/s | 7.1 / 2.9 GB | 0.91 tok/s; 3 threads 0.89 | 2.07 tok/s; 3 threads 1.57 (compute-bound: picks 1-4 drafts) |
| Q4_K_P | 4 GB | 1 GB/s | 3.0 / 13.9 GB | 0.069 tok/s | - |
| Q4_K_P | 6 GB | 2 GB/s | 5.0 / 12.0 GB | 0.15 tok/s | 0.39 tok/s; 3 threads 0.39; sidecar 0.31; fixed 1-3 drafts 0.37 |
| Q4_K_P | 8 GB | 3 GB/s | 7.0 / 10.2 GB | - | 0.66 tok/s |

A pass takes 1.04-1.14x the time the emulated storage needs for its bytes (88-97% of the
bandwidth used), and the page cache held by the model stays at or under the budget (sampled
with `mincore` at exit). Tokens per pass depend on the text, not on the IO: with 8 drafts every
round, 2.4-2.5 on prose, 2.8-3.3 on an explanation and 4.3-4.5 on code (embedded MTP layer a
little ahead of the FastMTP sidecar everywhere), so long drafts multiply the IO-bound speed by
2.3-4x. Sampling (`--temp 0.7`) streams the same way (1.03 tok/s at 6 GB / 2 GB/s on Q2_K_P).
Without a budget (`--stream` alone, the model cached) streaming costs nothing: 10.5 vs 10.9 tok/s
for `--mmap` on Q4_K_P.

With no throttle the Mac's SSD streams a 10 GB pass in ~1.3 s (7-8 GB/s, bounded by mapping the
pages). Prefill streams the weights once per chunk: on the GPU (`--device metal`, mapped weights
wrapped without copying) a 1138-token prompt on Q4_K_P at 6 GB / 2 GB/s took 13.9 s, near the
12 s the two passes' IO needs, against 53.7 s on the CPU.

## GPU decoding with streamed weights (mixed GPU / CPU)

With Metal, streamed Qwen3.5 / 3.8 models (dense, MoE and Qwen3.8-Flash-Next) and Gemma 4 / Gemma 3
(dense, E2B / E4B with their per-layer embedding projection as a unit, 26B-A4B with its routed
experts) decode on the GPU too, single tokens and multi-token MTP / DSpark verification alike (`--stream-gpu auto|on|off`, engine and
C API key `stream_gpu`, `gpu::set_stream_decode`). With CUDA, streamed models (dense and MoE)
decode on the GPU where it reads the host's pageable memory in place (a DGX Spark's GB10,
`cuda::stream_units`, see "CUDA (DGX Spark)" below). On a discrete CUDA card
a model whose decoder layers stream usually decodes on the host
([why](performance.md#streamed-weights-and-cuda-decode-plans-december-23)).
Dense Muse Glimmer can keep device copies of all or part of the decoder
([example](muse-glimmer.md#streaming-on-discrete-cuda-cards)). On Metal:

- The resident set is chosen as for the CPU (the units a round uses most first: the MTP layer,
  the LM head when drafts share it; then whole decoder layers evenly spaced, so the reader works
  ahead while they compute) and its weights are wrapped once, as no-copy Metal buffers over the
  mapping, the same wraps for the single- and multi-token plans. They stay wired.
- Every other layer is a streamed unit of the plan (`gpu::decode::Graph::units`, `UnitGate`): the
  step enters the unit (waiting for the reader if it is not there yet), wraps the unit's memory
  (a few buffers per layer, 0.05-0.2 ms each), encodes the layer into a command buffer of its own
  and commits it, then enters the next unit while the GPU runs this one. Once the GPU finished a
  unit its wraps are released and the unit is left, so the evictor can drop its pages; at most two
  streamed units are in flight. Runs of resident layers share one command buffer.
- Routed experts (MoE) stay on-demand parts of their layer. The command buffer ends at the expert
  op: the routing is read back, the chosen experts are read (or found in the part cache) and
  wrapped, and their addresses go into the op's tables. Wraps of the experts the part cache keeps
  are kept too (in the queue's residency set), and released when the cache lets the expert go.
- On the CPU: the MTP drafts (the MTP layer is resident), the embedding lookup, sampling; reading
  is the reader thread's.

DeepSeek V4.1 goes further: a whole token is one stream of command buffers with no routing read
back. Every expert the part cache holds stays wrapped, its GPU addresses in per-layer tables the
expert kernels index with the GPU router's choice; the wrapped (wired) memory is the part cache,
90 GB on the 128 GB Mac. A chosen expert the cache does not hold is a miss, read after the pass,
and the token runs again from the first layer that missed; with a full part cache the pass
first goes on over the later layers to list their misses while the first ones are read (see
[DeepSeek V4.1 decode on the GPU](deepseek-v4.md#decode-on-the-gpu-a-whole-token-per-command-stream)).
Wired, the part cache is memory the system cannot take back. A prefill pass that routes to most
experts of every layer reads several times the part cache and keeps none of it there (above), so
the plan lets go of every wrap before such a pass (one that could choose half of a layer's
experts: 32 tokens for 384 experts and 6 a token) and wraps the part cache again at the first
decode step, after the cache has dropped the parts whose pages the system took meanwhile
(`StreamHook::prune_parts`: the first, middle and last page of each span are probed). DeepSeek
V4.1 Flash 1214 AD-MXFP4 on a 96 GB M3 Ultra, 63 GB of part cache, a 217-token prompt after
another prompt's run: 48-75 s with the wraps held, 21 s without
([the runs](deepseek-v4.md#deepseek-v41-flash-1214-ad-mxfp4-on-the-real-weights)).

Darwin / Metal facts this rests on (M5 Max, measured with small Swift programs): creating a no-copy
buffer touches nothing; the first command buffer that uses it wires the whole buffer (about 20 ms
per GB when the pages are cached; uncached pages are read in at 4-6 GB/s on the way), so units are
wrapped exactly, never as one buffer over the file. Wired pages survive `msync(MS_INVALIDATE)`:
after the buffer is released they stay wired for another 50-260 ms (a live buffer keeps them about
a second after its last use), so the evictor checks that a drop worked and tries again every 100 ms
(`msync` calls on still-wired pages slowed the reader). The reader no longer touches the pages of
units the GPU reads, since the GPU maps them itself (touching cost the reader ~60 ms per GB: 0.69
to 0.89 tok/s on Q2_K_P at 8 GB / 3 GB/s). Because of the release lag, the page cache briefly holds
up to ~0.25 s of reads (750 MB at 3 GB/s) beyond the budget.

**Discrete CUDA cards and Muse Glimmer.** Each upload holds one unit's
mapped pages until the copy completes. The card keeps the last layers
and the output projection. The host's cache gives priority to the first
layers, which run on the CPU when the model spans both devices. The reader
wraps at the end of those layers and goes idle if they all fit in the host
cache. A pass that falls back to the CPU can still request any layer.

**CUDA (DGX Spark).** On a unified-memory device whose GPU walks the host's page tables
(`CU_DEVICE_ATTRIBUTE_INTEGRATED` and `PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES`: the GB10),
CUDA's decode plans take a streamed model's layers as Metal's do, with nothing to wrap: the kernels
read a streamed matrix where the mapping has it (`CudaBackend::host_weight`, no copy), and the
resident layers keep their device copies as without streaming. A step enters each unit before its
first kernel launches (waiting for the reader if needed); a resident unit is left once its kernels
are launched, a streamed one once an event after its last kernel completed, at most two in
flight, so the evictor can drop its pages while the GPU runs the next units. Routed experts stay
on-demand parts of their layer and are never copied to the device (a copy would read every
expert of the model): the plan's expert tables point into the mapping, and before a layer's
expert kernels the step reads its tokens' routing back (a copy of a few bytes that waits for the
router, once per routed layer: the host learns the choice as its own steps do), enters the chosen
experts (`UnitGate::need_parts`: from the part cache or read with priority) and launches; the layer
is left once the device ran them. One-token and multi-token (verification) decode plans, and a
streamed model's batched rows (several sessions as the rows of one step of the exact multi-token
plan, which enters units and experts as a one-token step does; elsewhere a streamed model's rows
are its sessions' steps one after the other); no CUDA graphs and no greedy chains for such plans
(the units are entered between launches). Prompts run on the device's prefill plans (since
December 24; before, the host's passes with the device's products): each chunk (the held
model's: 512 tokens for a dense model, 2048 with routed experts; 1024 for a dense model that would
not fit the device held, which has no held run to match, `UnitGate::held_fits`) enters the units layer by layer,
so a streamed unit is read once for all the chunk's tokens, and a routed layer's experts are
entered as the union of the chunk's routing (read back in one copy, entered most chosen first;
`OXINFER_STREAM_DEVICE_PROMPT=0`: the host's passes). A
streamed MoE model whose device is measured (`--stream-gpu auto`) and settled on the host keeps
its batched rows there too.
Taking the routing wait off the launching thread (a thread of its own entering the experts, the
device waiting on a pinned word) was measured slower and not kept
([numbers](performance.md#streamed-prompts-on-a-dgx-sparks-device-december-24)), and so was
reading ahead the experts the next routed layer's router picks from this layer's input (decode
at 10 GB 40.1 -> 37.7 tok/s; at 14 GB nothing is left to read ahead: with nothing dropped after
use the steps run at the same 70.7 tok/s).
The GB10 reads the mapping through this process's page tables, and its translations of a
file's large folios outlive a partial unmapping (measured December 24, a CUDA program alone, no
oxinfer: 6 units of 700 KB of a just-written file cycled as the streamer does, read by kernels
that check every word; the CPU read the file's bytes every time). Once `MADV_DONTNEED` dropped
part of a huge (2 MB, PMD) mapping, or part of a 64 KB run of contiguous entries (arm64's
`contpte`), and the dropped pages were reused, the device read other bytes there: 3 of 3 runs of
2000 passes with huge mappings, 6 of 25 with large folios on 4 KB entries. So where a device
reads the mapping (`UnitGate::device_maps`) its huge pages go (`MADV_NOHUGEPAGE`, and the huge
mappings made before dropped whole) and the evictor drops whole 64 KB runs only, inside a unit's
or part's span (the pages around them stay cached): 0 of 25 runs then. In oxinfer this was the
tiny Qwen3's streamed steps differing from the held model's after the evictor had dropped a
unit, rarely (1 of 40 runs) or, with anything that slows the steps (each unit mapped on entry, a
checksum of each unit after its kernels), in up to half the runs; with the fix 60 of 60 under
that load. Every unit and part (expert) the device reads is also in the page tables first
(`MADV_POPULATE_READ`, once until it is dropped; a unit's chunks the reader found cached, the
others it touched as it read them), and a part is never dropped while `need_parts` marks it in use: without the mapping, a prompt after `cat`
cached the file whole met values out of range on the device, the whole runs above or not
(Qwen3-30B-A3B's experts: every run; Qwen3-8B's layers: 1 of 6; why is not known: a CUDA program
reading such pages alone read them right). The kernel's own reclaim can still split a large folio
the device reads (not seen at the budgets measured: no memory pressure).
A plan holds the streamer weakly (`UnitGate::weak`, Metal's plans too): a verification plan a session keeps past its
model must not keep the reader running while the files are unmapped (that crashed the exit of a
streamed run with prompt lookup). Matrices are read where the file has them: GGUF data is 32-byte
aligned; a safetensors file whose header leaves its data 8 bytes off 16 (as Qwen3-4B's first two
shards do) has its bf16 rows loaded as two 8-byte halves where the kernels take 16 bytes
otherwise (the same values, so the same bits; 8% slower over the in-place matrices, below).
Declined, the steps then being the host's (`OXINFER_GPU_PLAN_DEBUG=1` says why): a card with
memory of its own (each streamed layer would cross the bus every token),
`OXINFER_CUDA_STREAM_UNITS=0`, other formats not 16-byte aligned, routed experts that are not
parts of their unit. The one-token steps, the batched rows and the prompts (in chunks) are the bits of the same model
held in memory (`tests/cuda_streamed_units.rs`: the same kernels over the same bytes; the tiny
Qwen3 as GGUF and as 8-bytes-off bf16 safetensors, the tiny Qwen3 MoE as GGUF).

**Metal, after the weak hold (M3 Ultra, December 23).** Metal's plans held the streamer itself
until then: a session's verification plan kept it alive after its model let go of it
(`tests/metal_streamed_units.rs` fails so on the code before). The exit of a streamed run with
prompt lookup did not crash on the Mac before either (7 runs), but the reader could run on over
unmapped files the same way; a plan whose streamer is gone now fails its step instead of
wrapping pages that are no longer mapped. Run there: `tests/metal_streamed_units.rs` (the tiny
Qwen3 as Q8_0, Q4_K and BF16 GGUF files streamed with nothing and with half resident: one-token
steps and a verification pass give the held model's logits bit for bit, and the streamer is
dropped while a session that verified still lives), `stream::` lib tests (9), `gpu_gemma_ring`; and
Qwen3.5-9B Q4_K_M (5.7 GB) with `--stream --cache-budget-gb 3` on the GPU (33 units, 2.15 GB
resident, 2.95 GB streamed a pass; one-token and 8-token plans): 6 runs of 48 tokens with prompt
lookup on, each exiting 0 (4 of 6 drafts accepted); 160 tokens with lookup (110 passes, 3.3
tok/s, the reader stalling the steps 91% of the time) and without (2.0 tok/s) give the text of
the model held in memory (114.5 tok/s), byte for byte.

Qwen3.8-27B UD-Q4_K_M (16.6 GB) on a DGX Spark, 48 greedy tokens after a 91-token prompt,
`--stream --cache-budget-gb B --stream-threads 8 --no-lookup`, `--stream-gpu off` and `on`
alternated three times (medians; the runs in
[performance](performance.md#streamed-units-on-a-dgx-spark-december-23)):

| budget | streamed per pass | CPU steps | GPU steps |
|---|---|---|---|
| 14 GB | 2.44 GB | 35.71 s, 1.34 tok/s | 35.50 s, 1.35 tok/s |
| 15 GB | 1.32 GB | 21.08 s, 2.28 tok/s | 20.07 s, 2.39 tok/s |
| 16 GB | 0.44 GB | 8.00 s, 6.0 tok/s | 5.76 s, 8.3 tok/s |

The reader brings 3.2-3.3 GB/s there, so with a gigabyte and more to read per token both wait
for it (the GPU's steps 95% stalled); with little to read the GPU's compute shows. At 16 GB the
GPU's runs also read less: a streamed unit is left only once the GPU ran it, by when the reader
has often taken it up again for the next pass, and the evictor then leaves it cached (7.6-9.5 GB
read over the 48 tokens against 20.3-20.8 GB).

Streamed MoE on the same Spark: Qwen3-30B-A3B Q4_K_M (18.6 GB; its dense part, 0.77 GB, resident
at every budget, the 17.6 GB of routed experts read on demand into a part cache of the budget less
that and the read-ahead window), 48 greedy tokens after a 117-token prompt, the same command,
`--stream-gpu off` and `on` alternated three times (decode medians):

| budget | part cache | CPU steps | GPU steps |
|---|---|---|---|
| 6 GB | 4.42 GB | 5.75 s, 8.3 tok/s | 5.14 s, 9.3 tok/s |
| 10 GB | 8.42 GB | 1.48 s, 32.5 tok/s | 1.27 s, 37.8 tok/s |
| 14 GB | 12.42 GB | 1.33 s, 36.2 tok/s | 0.96 s, 50.0 tok/s |

At 6 GB both wait for the experts the cache misses (9.4-9.5 GB read over the 48 tokens, stalled
77% of the time on the host, 85% on the device); with the experts cached the device's steps gain
15-38%. The file held whole decodes at 93.6 tok/s on the device: the streamed steps' remaining
cost is the routing read back per layer and the experts entered there. The text was the same in
every run, held or streamed, on either device.

Batched rows of a streamed model on the Spark (`examples/rows_bench.rs` with
`OXINFER_ROWS_STREAM=GB`, sessions of 64 tokens, mean ms a step): Qwen3-4B bf16 safetensors at a
4 GB budget (5.02 GB streamed per pass from storage) takes 1.36-1.39 s a step whatever the rows,
so 8 rows decode 5.9 tok/s where its sessions one after the other gave 0.7; Qwen3-30B-A3B at 10 GB,
1 / 2 / 4 / 8 rows: 21.7 / 20.3 / 31.2 / 43.3 tok/s on the device, 20.0 / 15.8 / 23.9 / 34.4 on the
host. The rows are the one-token steps' tokens and logits bit for bit (`ROWS_CHECK=1`: 0 of 40
tokens differ, largest logit difference 0).

Which device runs a step: dense models decode on the GPU. A MoE step waits for its routing once per
layer (40 round trips per token on Qwen3.5-35B-A3B, ~1 ms each with the GPU work they wait for),
which on the M5 Max costs about what decoding on the CPU does, so with `stream_gpu` unset these
models time their first steps on both (after two warm-up steps each, four measured) and keep the
faster (`gpu::decode::DeviceChoice`; it prints its decision). Short bursts of GPU work between
CPU work also run slower than the same work back to back: on the M5 Max a one-token expert step
(six IQ1_S experts of 2304 x 5120, resident random weights) takes 0.30 ms of GPU time when steps
follow each other, 0.87 ms as soon as the GPU idles 0.1 ms or more between them (the clock drops;
a thread keeping tiny command buffers going does not hold it up). DeepSeek V4.1's feed-forward
block on the GPU (shared and routed experts in one plan per layer, the rest of the layer on the
CPU) therefore took 1.0 ms of GPU time per layer and decoded at 7.9 tok/s against 11.0 on the CPU
(same text); it was not kept. Starting a layer that is still being
read on the CPU was not done: a 9-token verification pass spends ~0.1 s computing on the GPU against
~1 s of reading at 3 GB/s, so there is nothing for the CPU to hide.

Exactness: a streamed plan runs the same kernels on the same weights as the resident one, so its
tokens are the resident GPU's. Over 200 greedy tokens of two prompts (code and prose) on Q2_K_P,
streamed GPU decoding at 8 and 4 GB budgets gave exactly the resident GPU's tokens, and so did MTP
with fast verification (the default) and with `--exact-verify` (streamed and resident). Qwen3.5-35B-A3B
streamed on the GPU at 6 GB gave the resident GPU's 200 tokens, and Qwen3.8-Flash-Next UD-Q4_K_XL at
8 GB / 3 GB/s the resident GPU's 12 tokens. CPU decoding, streamed or not, gives the CPU's tokens
(identical between the two); those can part from the GPU's at a near-tie, as without streaming (the
prose prompt did after some tokens on both models), and so can the first steps of a MoE model whose
device is being measured.

Measured on the M5 Max with the phone's limits emulated (`--cache-budget-gb`, `--flash-mbps`; not
on a phone), greedy, a short prompt, plain = 24 tokens (12 for Q4_K_P at 4 GB), MTP = 40 tokens
(cost-aware, up to 8 drafts, 3.25-3.55 tokens per pass), prompt lookup off, CPU decoding on 6
threads unless noted; load average 6-30 from other jobs. Resident / streamed: what the budget keeps
resident and what each pass reads (with MTP the MTP layer joins the resident set):

| Model | Budget / flash | Resident / streamed | Plain GPU / CPU | MTP GPU / CPU | MTP, 3 threads: GPU / CPU |
|---|---|---|---|---|---|
| Q2_K_P | 4 GB / 1 GB/s | 3.1 / 6.9 GB | 0.14 / 0.14 tok/s | 0.44 / 0.43 tok/s | |
| Q2_K_P | 6 GB / 2 GB/s | 5.2 / 4.9 GB | 0.37 / 0.36 | 1.13 / 1.15 | |
| Q2_K_P | 8 GB / 3 GB/s | 7.1 / 2.9 GB | 0.95 / 0.93 (3 threads 0.94) | 2.96 / 3.10 | 3.03 / 2.87 |
| Q4_K_P | 4 GB / 1 GB/s | 3.0 / 13.9 GB | 0.071 / 0.069 | 0.25 / 0.24 | |
| Q4_K_P | 6 GB / 2 GB/s | 5.0 / 12.0 GB | 0.154 / 0.147 | 0.55 / 0.51 | |
| Q4_K_P | 8 GB / 3 GB/s | 7.0 / 10.0 GB | 0.27 / 0.24 (3 threads 0.24) | 0.87 / 0.75 | 0.88 / 0.82 |

Every pass read what the plan says (6.9-7.0 / 4.5-5.1 / 2.9-3.1 GB for Q2_K_P, 13.7-13.9 / 11.9 /
9.9-10.0 GB for Q4_K_P) and took 1.0-1.15x the emulated reading time: on the Mac both devices are
flash-bound, the GPU slightly ahead on Q4_K_P. What differs is the compute left over: at 8 GB / 3
GB/s with MTP the GPU computed 0.10 s (Q2_K_P) / 0.18 s (Q4_K_P) per 9-token pass and waited for
the flash 89-98% of the time, the CPU 0.46 / 0.83 s on 6 / 3 threads for Q2_K_P (waiting 59 / 27%
of the time) and 1.5 s on 3 threads for Q4_K_P.
A phone's CPU, slower than three M5 Max cores, crosses the reading time there; its GPU stays under it
(see the projection below).

MoE: Qwen3.5-35B-A3B in oxinfer Q4 (20.9 GB; 1.1 GB of dense weights resident, 18.1 GB of routed
experts read on demand, the rest of the budget a part cache of recently used experts), plain
decoding, 64 tokens; Qwen3.8-Flash-Next UD-Q4_K_XL (4.5 GB resident: attention, Gated DeltaNet,
shared experts, routers, hyper-connections, LM head; 78 GB of routed experts on demand; its 29 GB
n-gram table is read a few rows per token from the mapping, outside the budget), 32 tokens. The page
cache at exit was within the budget in every run:

| Model | Budget / flash | Expert cache | Experts from the cache | GB read per token | GPU | CPU (6 / 3 threads) |
|---|---|---|---|---|---|---|
| 35B-A3B | 4 GB / 1 GB/s | 2.1 GB | 63% | 0.21 | 2.8 tok/s | 3.0 / 2.6 tok/s |
| 35B-A3B | 6 GB / 2 GB/s | 4.1 GB | 76% | 0.13-0.14 | 5.1 | 5.8 / 5.3 |
| 35B-A3B | 8 GB / 3 GB/s | 6.1 GB | 84% | 0.09 | 10.0 | 12.3 / 12.1 |
| Flash-Next | 6 GB / 2 GB/s | 0.65 GB | 0% | 1.2-1.5 | 0.8 | 1.0 / 1.0 |
| Flash-Next | 8 GB / 3 GB/s | 2.65 GB | 47% | 0.77-0.80 | 1.8 | 1.8 / 2.2 |

Here the CPU wins on the Mac: the GPU spends ~40 ms per 35B-A3B token beyond waiting for the flash
(40 routing round trips, wrapping newly read experts), the CPU ~20 ms on 6 threads and ~27 on 3,
which is why `stream_gpu` left unset measures both (it chose the CPU in every run). On a phone,
with a slower CPU, the measurement may go the other way. Kept expert wraps are released as soon as
the part cache lets the expert go (checked after every step): an earlier version released them
only when their layer came round again, which kept a token's worth of experts wired beyond the
budget (and looked faster: Flash-Next at 6 GB read 0.9 instead of 1.2-1.5 GB per token).

Gemma 4, same emulation, plain greedy decoding of a code prompt (12-48 tokens), prompt lookup off,
two interleaved rounds (each cell: round 1 / round 2; load average 2-15 from other jobs; CPU on all
18 threads, in parentheses on 6): gemma-4-31B-it in oxinfer Q4 (17.3 GB), ggml-org's
gemma-4-12B-it Q8_0 (12.7 GB), ggml-org's 26B-A4B Q4_0 (14.5 GB: 1.7 GB of dense weights, 13 GB of
routed experts read on demand, 30 layers):

| Model | Budget / flash | Resident / streamed | GPU | CPU | `auto` |
|---|---|---|---|---|---|
| 31B Q4 | 6 GB / 2 GB/s | 5.2 / 12.1 GB | 0.162 / 0.159 tok/s | 0.158 / 0.153 (0.154 / 0.153) | GPU |
| 31B Q4 | 8 GB / 3 GB/s | 7.1 / 10.1 GB | 0.279 / 0.290 | 0.270 / 0.278 (0.275 / 0.280) | GPU |
| 12B Q8_0 | 4 GB / 2 GB/s | 3.1 / 9.6 GB | 0.206 / 0.206 | 0.197 / 0.197 (0.200 / 0.201) | 0.208 / 0.207 (GPU) |
| 26B-A4B | 4 GB / 1 GB/s | 1.7 GB + 1.5 GB expert cache | 2.1 / 2.0 | 2.1 / 2.0 (2.1 / 2.1) | 2.1 / 2.1 (CPU) |
| 26B-A4B | 6 GB / 2 GB/s | 1.7 GB + 3.5 GB expert cache | 5.6 / 5.6 | 6.4 / 6.5 (6.4 / 6.4) | 6.8 / 6.7 (CPU) |
| 26B-A4B | 8 GB / 3 GB/s | 1.7 GB + 5.5 GB expert cache | 10.0 / 10.0 | 12.9 / 12.9 (12.7 / 12.6) | 12.6 / 12.6 (CPU) |

The dense models are flash-bound on both devices (stalled on the reader 97-100% of the time), the
GPU a few percent ahead; on a phone the CPU's share of a pass grows (as for Qwen above) while the
GPU's stays small. The 26B-A4B waits for its routing 30 times per GPU step (~50 ms per token
beyond the CPU's at 8 GB), so `auto` timed both on the first tokens and kept the CPU in every run
(GPU 125 / CPU 73 ms per token at 8 GB / 3 GB/s, 219 / 122 at 6 GB / 2 GB/s).

Gemma exactness, checked step by step with `OXINFER_GPU_DECODE_CHECK=1` (every GPU step also run
on the CPU) and a hash of both outputs per step: E4B (1.5 GB budget, its PLE projection a
streamed unit), 12B Q8_0 (4 GB), 31B Q4 (6 GB) and 26B-A4B (4 GB with every dense layer resident;
1.5 GB with 9 of its 31 units streamed), 32-48 steps each: the streamed GPU's output was
bit-identical to the resident GPU's at every step, the streamed CPU's to the resident CPU's, and
the greedy tokens matched. GPU and CPU differ as without streaming (KL up to 1e-2; on E4B the 19th
token differed). The 31B with a DSpark draft (`--draft` RedHatAI speculator) verifying on the GPU
while streamed, with fast and with `--exact-verify` verification, gave the plain resident GPU's
tokens.

With the CLI defaults for a streamed dense model (MTP, prompt lookup on top) a code prompt on Q2_K_P
at 8 GB / 3 GB/s decoded 63 tokens at 5.7 tok/s, 6.3 tokens per pass (lookup found nothing to copy
from a fresh prompt; the same without it).

Defaults from the device (`stream::DeviceMemory`, `stream::auto_stream`): a Qwen or Gemma
checkpoint streams without being asked when it is larger than the device holds, and the budget is
picked from the device. Where the OS limits apps (iOS: `os_proc_available_memory`, which the
increased-memory-limit entitlement raises), the budget is what the app may still use minus 1 GB
(KV cache, recurrent states, activations, the app itself), at most 60% of the device's memory; on
other systems streaming starts above 60% of the memory and the budget is 70% of it. With GPU
decoding the budget is also capped at 85% of Metal's `recommendedMaxWorkingSetSize`, since the
resident layers stay wired for the GPU. A streamed dense Qwen with an MTP layer drafts with it by
default (up to 8 drafts, cost-aware; `--no-draft` / `draft=none` for plain decoding), MoE models do
not (their verification reads the experts of every drafted token). So on a 12 GB iPhone with 6 GB
left to the app and an 8 GB working set, Qwen3.8-27B Q2_K_P loads with a 4.9 GB budget (4.0 GB of
it resident), GPU decoding and MTP, without options; `OXINFER_DEVICE_MEM_GB`, `OXINFER_APP_MEM_GB`
and `OXINFER_GPU_WORKING_SET_GB` override what is detected (to try a phone's defaults elsewhere), and
`oxi_engine_info_json` reports both the device figures and the streaming plan. In the iOS Simulator
(the test app in `ios/`, those three variables set to 12 / 6 / 8 GB through `SIMCTL_CHILD_`), the
27B loaded that way and answered correctly ("Hello there, how are you?"; a functional check only:
the Simulator's GPU copies the wrapped buffers and runs at 1 token/s).

Projected for an iPhone 17 Pro Max (not measured on a device: no iPhone was available), assuming
sustained sequential reads of 1-3 GB/s (iPhone NVMe reads are usually quoted around 1.5-2.5 GB/s),
a page-cache budget of 4-8 GB (the 12 GB device minus the OS, the app's own memory and other apps),
the measured 90% bandwidth efficiency and the bytes per pass and 3.25 tokens per MTP pass of the
emulated runs above (tokens per pass depend on the text: 2.4-4.5). A pass then takes the larger of
its reading time and its compute time. Compute on the phone is an estimate: GPU decoding ~0.4 s per
9-token pass (the A19 Pro's GPU at a fifth to a sixth of the M5 Max's, which needs 0.10-0.18 s, and
LPDDR5X bandwidth for the resident weights), CPU decoding ~1.5 s (Q2_K_P) / 2.5 s (Q4_K_P) per
9-token pass (the M5 Max's 3 cores need 0.83 / 1.5 s; 2 performance + 4 efficiency cores assumed
1.7x slower):

| Budget | Q2_K_P plain / `--mtp`, 1 GB/s | 2 GB/s | 3 GB/s | Q4_K_P plain / `--mtp`, 1 GB/s | 2 GB/s | 3 GB/s |
|---|---|---|---|---|---|---|
| 4 GB | 0.13 / 0.41 | 0.26 / 0.82 | 0.39 / 1.24 | 0.065 / 0.21 | 0.13 / 0.41 | 0.19 / 0.62 |
| 6 GB | 0.19 / 0.57 | 0.37 / 1.15 | 0.56 / 1.72 | 0.075 / 0.24 | 0.15 / 0.48 | 0.22 / 0.72 |
| 8 GB | 0.31 / 0.94 | 0.62 / 1.89 | 0.93 / 2.83 (CPU: 2.17*) | 0.09 / 0.29 | 0.18 / 0.57 | 0.27 / 0.86 |

(tokens/s with GPU decoding; * where CPU decoding would be compute-bound: at 8 GB / 3 GB/s a pass
reads in 1.15 s, which the GPU's ~0.4 s keeps up with and an estimated 1.5 s of CPU verification
does not. Everywhere else both are flash-bound and equal.) Q2_K_P is the practical choice: about 1
token/s with 6 GB at 2 GB/s and 2-3 with 8 GB at 3 GB/s, with MTP (the default when streaming).

With the multi-token kernels (same prompt, 40 tokens, base = the commit before them; best of
two interleaved rounds on a machine shared with other jobs, which also read the same model files
and so sometimes lent cache hits to the IO emulation, mostly on Q4_K_P):

| Model | Budget / flash | MTP | base tok/s (s per pass) | new tok/s (s per pass) | GB read per pass |
|---|---|---|---|---|---|
| Q2_K_P | 6 GB / 2 GB/s | embedded | 0.82 (2.98) | 0.91 (2.84) | 5.1 |
| Q2_K_P | 6 GB / 2 GB/s | FastMTP sidecar | 0.74 (3.11) | 0.84 (2.90) | 5.2 |
| Q2_K_P | 8 GB / 3 GB/s | embedded | 1.39 (1.76) | 1.71 (1.43) | 3.1 |
| Q2_K_P | 8 GB / 3 GB/s | FastMTP sidecar | 1.19 (1.92) | 1.93 (1.27) | 3.2 |
| Q2_K_P, 6 threads | 8 GB / 3 GB/s | embedded | 1.75 | 2.00 | 3.1 |
| Q4_K_P | 6 GB / 2 GB/s | embedded | 0.46 | 0.40 | 10.0-11.9 |
| Q4_K_P | 6 GB / 2 GB/s | FastMTP sidecar | 0.34 | 0.31 | 9.6-12.1 |
| Q4_K_P | 8 GB / 3 GB/s | embedded | 0.77 | 0.67 | 7.3-9.3 |
| Q4_K_P | 8 GB / 3 GB/s | FastMTP sidecar | 0.54 | 0.54 | 8.6-9.0 |

(The Q4_K_P differences follow the bytes read per pass, which varied with the cache hits the
other jobs' reads of the same file lent: base 7.3 GB per pass against new 8.5 GB in the 8 GB
embedded runs, for example.)

Where the flash is the bottleneck (6 GB at 2 GB/s, and every Q4_K_P setting) nothing changes:
a pass already took about the time its bytes need. Where the CPU was (Q2_K_P at 8 GB / 3 GB/s)
the faster verification shows up directly, and the cost-aware policy drafts longer.
Greedy output was the same 40 tokens in every run (plain, embedded MTP layer, FastMTP sidecar,
old and new kernels), and `OXINFER_CHECK_SPEC` (every verification compared with one-token
forwards) found no difference over a 77-token answer with 8 drafts every round (embedded layer
and sidecar, Q2_K_P, which runs both kernel variants).

Phones have performance and efficiency cores (A19 Pro: 2 + 4). The pool hands out work block by
block, so a pool spanning both kinds lets the slower cores take fewer blocks; `--threads 6`
(the default `interactive` QoS, which iOS schedules on both kinds) is the setting to start from.
`pool::PoolOptions { threads, qos, efficiency_threads }` (`pool::init_with`, engine keys
`threads`, `qos`, `efficiency_threads`) sets the QoS class and keeps chosen workers on the
efficiency cores; `pool::cpu_cores()` reports the core counts. On the Mac (6 + 12 cores, no
efficiency cores in the phone's sense, loaded by other jobs) background-QoS threads were starved
by the other work (a 9-token Q2_K_P pass: 0.63 s on 6 interactive threads, 1.2 s with 4 of them
at background QoS, 6 s with all six), so the phone's balance has to be measured on the phone.

From the library (everything above is reachable without the CLI):

```rust
use oxinfer::qwen_mtp::{MtpDecoder, MtpOptions};
use oxinfer::stream::{StreamOptions, attach_qwen};

let files = ModelFiles::open(&path, false)?; // false: memory-mapped
let mut model = QwenModel::load(QwenConfig::load(&path)?, &files, Quant::Q4)?;
let mut mtp = model.load_mtp(&files)?;
let mut opts = StreamOptions::default();
opts.cache_budget = Some(6_000_000_000);
let streamer = attach_qwen(&mut model, Some(&mut mtp), &[&files], 8, opts)?;
let mut mo = MtpOptions::default();
(mo.draft_tokens, mo.cost_aware, mo.exact, mo.stop) = (8, true, true, stop);
let mut dec = MtpDecoder::new(&model, &mtp, mo);
// ... prefill / push, then per step:
let before = streamer.stats();
let tokens = dec.step(&mut sampler, max_new);
let io = streamer.stats() - before; // bytes_read, bytes_cached, stall, io_busy, ...
```

`Streamer::plan()` reports the resident set and the bytes streamed per pass (and any weight that
is a RAM copy instead of a view of the file, and the on-demand expert bytes and their cache),
`cached_bytes()` the model's current page-cache footprint, `set_flash_bytes_per_sec` changes the
emulated bandwidth while running, `StreamStats` also counts expert requests and part-cache hits
and the eviction time, and `MtpStats::costs` holds what the draft policy measured. The engine
API takes the same settings as keys (`expert_cache_mb`, `expert_predict`, `qos`,
`efficiency_threads`).
