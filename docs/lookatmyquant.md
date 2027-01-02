# LookAtMyQuant (Qwen4-35B-A3B in 3.5 GB)

[shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB)
is [Qwen4-35B-A3B](qwen4.md) packed by LookAtMyQuant's compiler as a *split* checkpoint
(`qwen4-packed-1-split`): the dense weights, the output head, the embedding and 1345 of the
10240 routed experts stay in memory (2.9 GB), the other 8895 experts (8.6 GB) and the n-gram
table (6.9 GB) are read from storage as tokens need them. 18.6 GB on disk, 140 files. oxinfer
reads it as it is (nothing re-quantized, nothing converted):

```sh
./target/release/oxinfer --model shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB -p "What is 17 times 23?"
./target/release/oxinfer --model shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB --router-mode fast -p "..."
./target/release/oxinfer serve --model shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB
```

Text and thinking (`--think`) in [Qwen4](qwen4.md)'s chat format, the checkpoint's
`tokenizer.json` and template (the prompt ids are the reference runtime's, below); tool calls go
through the same format but were not exercised on this pack. `oxinfer serve` was checked with
the pack as a model with `router_mode=fast` (a chat completion). No images (the pack has no
vision tower) and no MTP layer.

## Options

| | CLI | engine / server / C API key | default |
|---|---|---|---|
| the experts' router set | `--router-mode MODE` | `router_mode` | the manifest's default (`stock`) |
| the host cold-expert cache | `--cold-cache-mb N` | `cold_cache_mb` | 256 MiB |
| the Metal or CUDA cold-expert cache | `--gpu-cache-mb N`, `all` or `auto` | `gpu_cache_mb` | automatic sizing |

The split carries two router sets in `steering.safetensors` (`split.routers.{stock,fast}`):
`stock`, the model's own (byte for byte the checkpoint's `mlp.gate.weight` in all 40 layers),
and `fast`, trained to route to resident experts more often (the card: 59.3 instead of 141 MB
of cold experts read per token, at lower accuracy). The mode is chosen when the model loads;
the server takes it per model (`router_mode=fast` among the model's options). A checkpoint
without router sets refuses a mode; the 5.3-13.5GB split lists four (`stock`, `balanced`,
`sweetspot`, `turbo`), which the option takes as its manifest names them.

Use `--profile` on a split pack to see cold expert hits, misses and MiB read
since load. The counters include CPU, CUDA and Metal reads. Resident experts
bypass the cache. The hit rate appears after the first cold lookup. The host
cache size can fall to zero when the device keeps its own cache.

In Rust, `Engine::cold_expert_stats()` returns these counts across the sessions
sharing the model. `ColdStats::hit_ratio()` gives the fraction of cold lookups
served from cache, or `None` before the first lookup. `ColdStats::device`
reports the actual capacity of active CUDA and Metal plans. The CLI and
[server status page](server.md) show how many slots the plans allocated,
how many are preloaded and how much memory they reserved for those slots.
A demand-loaded cache can be partly empty while still reserving its full size.

For CPU passes, `--profile` includes dense and routed table products
in `matmul` time and streamed weight bytes. The bucketed head's
matrix products count there as well as in the overall `lm_head`
timer, so the categories overlap. Separate timings cover cold
expert reads, input rotation and gathering, the activation between the
two projections and the final rotation and weighted sum.

The CLI's `--profile` report also lists cold expert traffic by phase.
`ColdStats` and the server's `cold_experts` object include four counters
with `hits`, `misses` and `bytes_read` in each.

| Phase | What counts |
|---|---|
| `prompt` | A multi-token pass looks up each distinct cold expert once per layer. A repeat that finds everything cached still counts its hits. |
| `decode` | A single-token pass, including the last token of some prompts and batches of independent sessions. |
| `preload` | Reads to fill the device cache in advance. Once resident, these experts bypass lookups. |
| `prefetch` | Reads predicted by the Metal plan. An expert used later can count as a hit in `decode`. |

For demand alone, use the two fields under `prompt` or `decode` to
compute `hits / (hits + misses)` when the denominator is nonzero. The
overall ratio includes misses from preloading and prefetching. File
reads can be served by the operating system's page cache.

## How it is read

The format follows the reference runtime ([ShinMegamiBoson/lookatmyquant](https://github.com/ShinMegamiBoson/lookatmyquant),
MIT; `runtime_cuda/qwen4/codec.py`, `runtime_cuda/inkling/formats.py`, `runtime_cuda/qwen4/model.py`
and the MLX engine `runtime_mlx/qwen4/model.py`, at `2d6dfc6`), whose decoders `src/lamq.rs`
ports:

- **Packed linears** (`layer_XX_packed.safetensors`, `lin.<module>.*`): rows of codes in a
  rotated basis, `y = Q R x` with `R = H diag(s_in) / sqrt(n)` (the normalized Sylvester
  Hadamard matrix after the input's signs). `Q` is a per-row f16 scale times a table value per
  weight: Lloyd-Max codes (`lm4` / `lm5` / `lm6` / `lm8`: an index into 16 to 256 levels) or row
  trellis codes (`rtr1` to `rtr4`: weight `c` of a row of `n` is the 12-bit window at bit
  `(n - 1 - c) k` of the row's little-endian bit stream, an index into 4096 values;
  `luts.safetensors` holds the tables). They load as new ggml kinds (`LAMQ_LM4` ...
  `LAMQ_RTR4`) whose block scales are the row scales then the table, with the rotation as the
  weight's Hadamard fold ([`crate::hadamard`]). The few `nvfp4r` linears (E2M1 values, E4M3
  scales per 16, rotated per block of 16) are decoded to f32 at load (12 MB here).
  `stage4_row_scale.*` multiplies the row scales; the distillation's rank-16 adapters
  (`lora.<layer>.<module>.{A,B}` on the attention, Gated DeltaNet and shared-expert linears,
  about 28 MB by the card) are attached as always-on LoRA updates.
- **Embedding and head** (`embed_packed`, `head_packed`): 12 row buckets each (bf16, lm8,
  lm6 / lm5, rtr4, rtr3, rtr2), each with its own input signs; the head's logits are computed per
  bucket and put back in vocabulary order.
- **Routed experts**: gate/up `[1024, 2048]` and down `[2048, 512]` per expert, with an input
  rotation (shared by a layer's experts for gate/up), an output rotation each, rtr2-rtr4 codes
  here (lm5-lm8 and nvfp4r experts in other builds). The hot ones are slabs of the layer files;
  the cold ones are read with `pread` from `layer_XX_cold.bin` (4096-byte aligned entries) into a
  bounded cache. The CPU groups routes in one pass and reads its missing experts in parallel.
  It reuses buffers from evicted experts. For table codes alone, both projections borrow
  directly from the read buffer. When an expert includes `nvfp4r`, the CPU repacks each
  such projection into its own blocks, copies any remaining table codes into the cache,
  and returns the original read buffer for reuse. On the small synthetic split pack,
  this reduces cached bytes per expert from 32,552 to 27,648 for an `rtr3` gate/up and
  `nvfp4r` down, and from 27,688 to 13,824 with `nvfp4r` on both sides. The size of the
  read from disk stays the same.
- **N-gram table** (`ple_ngram.bin`, 160M rows of 128 in 21 buckets): a row is found through
  `ple_ngram_index.bin` (a bucket byte per row, read with `pread`; the per-block bucket counts,
  3.3 MB, kept in memory) and read with `pread`, then decoded and rotated back. Nothing of the
  6.9 GB is mapped, so its pages never count in the process's memory.
  With more than 64 lookups in a pass, repeated n-grams can copy a decoded row from
  the same pass. A small index records the output offsets and checks the full row
  number before reuse. It is discarded after the pass. On the 10.6 GB pack with
  the stock router, two 128-token chunks from the start of `tools/bench/corpus.txt`
  took 4,021 row reads instead of 4,096. Repeating “The quick brown fox jumps over
  the lazy dog.” on separate lines took 841 reads for the same number of tokens.
  The prompt logits and six greedy steps matched the previous build bit for bit
  on each backend tested (x86 CPU and RTX 5080 with a 512 MiB expert cache).
  On an M3 Ultra, both CPU and Metal read 2,030 rows for the first 128 tokens
  of that corpus and 534 for its first 16 token IDs repeated eight times,
  down from 2,048 for each input. The stock router used 256 MiB on the host
  and a 512 MiB GPU cache on Metal. Logits matched each backend’s previous
  results byte for byte. On the corpus the CPU and Metal also chose the
  same token at all 32 positions checked.
- **The rest** (norms, gates, routers, the hyper-connections' inject weights, the final mixer,
  convolutions, the QSA indexer) is bf16 under transformers' names in `steering.safetensors`,
  which the checkpoint opens as its ordinary tensors: the model is then
  [`QwenModel`](qwen4.md)'s Qwen4 graph.

On the CPU the new kinds run on a decode kernel of their own (passes of up to 8 tokens: a row
decoded 8 weights per 64-bit read, fused with the dot product, f32 activations) and longer passes
on the f32 path's tiled GEMM over decoded rows. On Metal the prompt's dense GEMMs run on
`gemm_LAMQ_*` (the generic GEMMs with a decoder per kind, within 1e-4 of the CPU's rows), the
input rotated on the CPU; a prompt's routed experts and decoding run on the GPU (below). On
CUDA the decode plan also lends its packed weights to prompt passes longer
than eight tokens. The device can run the routed experts, input rotations
and dense table-code projections. Where both LoRA factors are available,
CUDA applies the adapter to the original input. Other updates stay on the
host. Set `OXINFER_LAMQ_GPU_DENSE=0` for the CPU dense path or
`OXINFER_LAMQ_GPU_PROMPT=0` to disable both packed GPU prompt paths.

## CPU table products on x86-64

### AVX2 trellis lookup and larger expert batches (December 31)

A trellis row now uses a separate kernel for each code width. It extracts
eight 12-bit indices with constant shifts, reads the table with independent
loads and multiplies by eight inputs at a time with AVX2. This applies to
one-token and batched passes. When a routed expert receives more than eight
tokens, the CPU processes them in groups and reuses its packed weights from
cache. Lloyd-Max codes use the same grouping. A tail of one token keeps
the prompt's reduction order.

The Lloyd-Max kernels handle 16 weights at a time with AVX-512F and
eight with AVX2. On AVX2, the 16 or 32 values of LM4 and LM5 fit in
vector registers. LM6 and LM8 use independent table loads. Long dense
projections and embedding lookups use the same decoders to expand a
packed row directly to scaled floats. The portable implementation
still handles widths that do not form whole groups and CPUs without AVX2.

On the 10.6 GB split pack with the stock router and a 256 MiB host cache,
the median prompt rate rose from 41.4 to 46.0 tokens/s and decoding from
6.5 to 7.7 tokens/s. The two builds ran in A/B/B/A order on a shared
Threadripper 9970X, with 12 threads on CPUs 16–27. Each CLI run used the
first 495 bytes of `tools/bench/corpus.txt` as a raw prompt (119 tokens)
and generated 24 greedy tokens with prompt caching and lookup drafting
disabled. In a separate comparison, the logits for every position of the
first 170 bytes and eight greedy steps matched byte for byte.

### Paired trellis rows with AVX-512F (December 31)

With AVX-512F the CPU broadcasts eight inputs across two output rows
of RTR1, RTR2, RTR3 or RTR4. Each half of the register retains the
eight running sums of the AVX2 kernel. An odd last row uses AVX2.

For trellis experts receiving more than eight tokens at input widths
up to 4,096, the paired kernel packs adjacent groups of eight input
values for up to 24 tokens. The largest tile needs 384 KiB of reusable
scratch per worker. The lookup and summation order for each token
stays the same. Shorter batches and wider inputs keep the original
activation layout.

In a separate A/B/B/A run on the same split pack, the median CLI
prompt rate went from 43.3 to 49.3 tokens/s with 12 threads on CPUs
0–11. The runs used the same 119-token prompt and generated 20 greedy
tokens. At four threads the prompt rate went from 19.6 to 20.7 tokens/s
and decoding stayed near 2.6 tokens/s. The host was shared, so timings
varied. Every prompt and greedy logit in the separate byte comparison
matched again.

### Lloyd-Max lookups on AVX-512F

The LM4, LM5 and LM6 kernels extract sixteen codes by shuffling the
bytes of one vector into four words. The last group stays inside
the packed row, including rows of 32 weights. For LM8 matrix products,
a worker checks whether the table's second half mirrors its first
half with the sign bit reversed. Only exact matches take the smaller
128-entry lookup.

The table gives **nanoseconds per 256 weights per token** for the
matrix product on a Threadripper 9970X. Each value is the median of
three cores' median thread CPU times, with seven interleaved passes
per build and core. Each matrix had 1,024 rows of 2,048 weights,
processed in tiles of 64 rows. The 10.6 GB split supplied all four
tables and the LM6 and LM8 output head codes. LM4 and LM5 used
repeating bytes 0 through 255. All inputs and row scales were synthetic.

| Format | 1 token | 2 tokens | 4 tokens | 8 tokens |
|---|---:|---:|---:|---:|
| LM4 | 16.65 → 14.94 | 10.73 → 9.25 | 8.39 → 7.47 | 8.37 → 8.22 |
| LM5 | 37.82 → 23.37 | 21.30 → 9.52 | 14.12 → 7.64 | 10.77 → 7.68 |
| LM6 | 44.13 → 20.54 | 24.23 → 12.08 | 15.45 → 9.49 | 11.08 → 8.31 |
| LM8 | 34.93 → 25.93 | 19.84 → 16.62 | 12.98 → 11.68 | 10.19 → 9.48 |

All outputs matched bit for bit. On the full split pack, every logit
of 68 prompt tokens and eight greedy steps matched at chunk sizes
3, 8 and 64. In two A/B/B/A runs of the 119-token CLI prompt with
24 greedy tokens, 12 threads, stock routing and a 256 MiB host cache,
the medians were 57.4 and 58.9 prompt tokens/s and 7.1 and 7.15 decode
tokens/s. These small differences fall within the shared host's
run-to-run variation.

### Earlier AVX-512F measurements (December 30)

The first AVX-512F implementation handled widths divisible by 32. Two to
eight tokens shared the same decoded values and each kept eight running
sums in the original order. This saved a temporary float row and a separate
dot product per token. LM4, LM5, LM6 and LM8 also used this path for one
token. A single token on an RTR matrix kept the scalar table lookup, which
was faster than a vector gather in the one-token test.

The table gives **nanoseconds per 256 weights per token** before and after
the change. A one-thread kernel test alternated seven passes per version on
each of three Threadripper 9970X cores. Each entry is the median of the three
median thread CPU times. The matrices used 4,096 rows of 2,048 columns from
the 10.6 GB split pack's output head, repeating LM8's 2,048 rows twice, with
synthetic inputs and row scales.

| Format | 1 token | 2 tokens | 4 tokens | 8 tokens |
|---|---:|---:|---:|---:|
| LM6 | 78.0 → 47.2 | 69.8 → 25.9 | 44.9 → 17.1 | 32.2 → 12.2 |
| LM8 | 64.0 → 37.1 | 65.0 → 23.7 | 42.3 → 15.0 | 31.1 → 11.4 |
| RTR2 | unchanged | 111.2 → 81.1 | 73.8 → 45.3 | 46.4 → 27.3 |
| RTR3 | unchanged | 118.2 → 83.7 | 72.3 → 45.3 | 48.1 → 28.8 |
| RTR4 | unchanged | 117.0 → 89.3 | 73.4 → 46.3 | 47.2 → 28.4 |

Every output matched the previous kernel bit for bit. The full split pack
also gave byte-identical logits with four-token chunks on the prompt
`Once upon a time` and three greedy steps. Whole-model throughput varied
with other work on the host and the cost of bringing in experts from disk.

### Concurrent CPU sessions

On the CPU, concurrent Qwen4 requests share a pass in groups of up to
eight. The pass reads each selected cold expert once per layer, even
when several sessions select it. The cache counts that as one decode
visit. Each session keeps the same reduction order as a solo decode.
Longer batches split into balanced groups. The GPU plans continue
to run one session at a time.

On a 3.5-10.6GB split pack, the stock router and a 256 MiB host cache,
all logits matched the individual requests at widths 2, 4, 8 and 15.
These were 12-token synthetic prompts followed by five decode steps
per session (including two warmup steps). To repeat the comparison:

```sh
ROWS_CHECK=1 OXINFER_ROWS_CPU=1 OXINFER_ROWS_CTX=12 OXINFER_ROWS_EXPERT_MB=256 \
cargo run --profile ci --all-features --example rows_bench -- "$pack" 3 2,4,8,15
```

For throughput, omit `ROWS_CHECK` and time five steps after the warmup.
`OXINFER_ROWS_SERIAL=1` runs the sessions one at a time. These are the
ranges from two runs per mode on a shared Threadripper 9970X with twelve
pinned threads. Throughput varied with the other jobs. Read volume was
much more stable and counts expert file reads even when the OS cached
the data.

| Sessions | Serial tok/s | Batched tok/s | Serial MiB/step | Batched MiB/step |
|---|---:|---:|---:|---:|
| 2 | 2.2–3.3 | 5.2–8.3 | 264 | 256 |
| 4 | 2.8–3.3 | 6.6–10.3 | 682–683 | 638 |
| 8 | 3.4–4.1 | 8.8–9.0 | 1,198–1,199 | 960–961 |

## Decoding on Metal

A pack's decode steps run on a plan of their own (`src/lamq_metal.rs`, kernels in
`src/lamq_metal.metal`): the model's one-token graph (the Qwen4 graph of the other checkpoints,
built for a pack: the folded weights' input transforms as ops of their own, the routed experts
as placeholders, no head) with

- the table-code linears on matvec kernels that read the codes in place (the mapped layer files
  wrapped once as buffers), the row scales and tables from a constants buffer, the kind's table
  staged in threadgroup memory for the tall matrices (the bf16, f16 and f32 matrices take the
  same kernel); the distillation's LoRA updates added by the matvec itself;
- the backend's own decode kernels for the norms, Gated DeltaNet, QSA attention, routing and the
  n-gram block; the hyper-connection read as three kernels of the plan's;
- the routed experts as five dispatches a layer over the k chosen ones (gate/up rows, the output
  transform and SiLU and the down projection's input transform, the down rows, its output
  transform, the weighted sum), each expert's format read from a descriptor: the resident
  experts in place in the mapped layer file and the cold ones in a shared Metal buffer,
- the bucketed head: each bucket's input transform and rows.

The ops are put in stages by what they read and write (about 770 barriers a token).
On a split pack with demand loading, the host commits all of a step's command buffers ahead.
Each layer's routing signals a shared event. The host reads the chosen experts back, reads the missing cold
ones from the layer's cold file (in pieces of 128 KB over all threads) into the cache and
writes their descriptors, then signals the device on. Meanwhile the device runs the shared
expert, and the host reads ahead the experts the next layer's router chooses from this layer's
input (`OXINFER_LAMQ_PREFETCH=0` turns that off). The KV caches stay authoritative on the
host (device copies synced before a step, the new rows appended after); the recurrent states
are the host's memory wrapped in place.

With demand loading on the M3 Ultra, a typical step took 34 ms. The GPU
spent about 20 ms on dependent stages and 9 ms on the 40 round trips to
the host. The device hid most of the cost of the reads. `OXINFER_LAMQ_GPU=0` keeps decoding on the CPU;
`OXINFER_LAMQ_TRACE=1` prints each step's times, `OXINFER_LAMQ_PROFILE=1` each kind of stage's
(every stage then in a command buffer of its own).

A prompt pass (more than 8 tokens) runs its routed experts on the same device, through the
decode plan's buffers and cold-expert cache: the layer's (expert, token) pairs grouped by
expert, each expert's codes decoded once for up to 8 of its tokens, the plan's transform
kernels per pair, each token's sum in ascending expert order, in batches of experts the cache
holds (the cold ones read into it first); the rest of the pass is the CPU path with its dense
GEMMs on Metal. Its arena grows with the chunk (about 35 MB for 256 tokens, 135 MB for 1024).
Each projection can mix table codes and nvfp4r. For an nvfp4r gate/up
matrix, each token uses that expert's own block signs in the 16-value
input transform. These rotated rows share space with the later down
outputs. The grouped matvec decodes each block once for up to eight
tokens. The tiny split pack tests both projections, including a cold
nvfp4r down matrix. `OXINFER_LAMQ_GPU_PROMPT=0` keeps prompt experts on the CPU.

Against the CPU path on the same Mac (`OXINFER_GPU_DECODE_CHECK=1`: every step also run on the
CPU from the same state; the story prompt, 24 steps): the same argmax at every step, KL at most
6.4e-12, logits at most 2.3e-5 apart. Greedy, 128 tokens after the story and the code prompts:
the same text as the CPU's (`--device cpu`). A prompt and 32 greedy tokens (`qwen_greedy_dump`,
the first 3000 characters of `docs/sessions.md` as raw text, chunks of 256) against `--cpu`:
33/33 steps identical, the top-10 log-probabilities within 5e-4. The matvec and expert kernels against the CPU's
decoding (`lq_mv_matches_cpu`, `experts_match_cpu`: every table-code kind, nvfp4r expert sides,
codes at unaligned addresses): within 2.4e-7 (relative); the tiny pack's decoding on Metal
against its CPU decoding (`tiny_pack_decodes_on_metal`, `OXINFER_LAMQ_METAL_TEST=1`): within
2e-3 of the logits' range, as far as the CPU path's own one-token and one-pass logits are apart
on that model (1.5e-3).

### Keeping every expert on Metal

```sh
pack=shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB
oxinfer --model "$pack" --device metal --gpu-cache-mb all -p "What is a red giant?"
oxinfer serve --model "qwen=$pack,device=metal,cold_cache_mb=256,gpu_cache_mb=4096"
```

With `--gpu-cache-mb all`, Metal tries to put every cold expert on the
GPU when building the plan. On macOS it can read directly from mapped
files. Otherwise it reads each cold expert into a shared buffer.
The plan checks the system and app memory reserves, Metal's working set and
buffer limit, and leaves 1 GiB for sessions. If the experts do not fit, it
uses the default demand-loaded cache. `--profile` shows the actual allocation
and how many experts were preloaded.

When every expert is resident, including on a whole pack, the GPU selects
the routed experts' addresses in ascending expert order. One command buffer
can run a decode step without stopping for the host at each layer.

On macOS, Metal can use the cold files directly without copying them to
another buffer. With `auto` (the default) or a numeric GPU budget, all
pages must already be in memory. A numeric budget must also fit the
entire set of files, including padding and rounding each file up to
a 16 KiB page. Only `all` can ask macOS to read missing files in parallel
and check that their pages are in memory. Metal skips direct mapping
under memory pressure or with an explicit numeric `--cold-cache-mb`.
The files can use at most half the room left after the reserves above.
As with the other mapped weights, leave the files unchanged while the
model is loaded.

If a mapping is unavailable, `all` tries the shared buffer and `auto` loads
experts on demand within the host budget (256 MiB by default). On iOS
`auto` always uses that budget. To keep the 256 MiB cache on every run,
pass `--gpu-cache-mb 256`.
A numeric `--gpu-cache-mb` sets a separate Metal budget in MiB. If
direct mapping is unavailable, Metal loads experts on demand within it.
The cache always holds enough slots for the current step and prefetch,
even with a zero budget. Each served model's `gpu_cache_mb`, including `auto`,
overrides the process-wide `OXINFER_LAMQ_GPU_CACHE_MB` setting.

On an M3 Ultra (96 GiB), the 3.5-10.6GB split with the stock router gave
the following results. Each run used 128 and 512 raw tokens from
`tools/bench/corpus.txt` twice, each followed by 64 greedy tokens with no
draft, lookup or prompt cache. The table gives medians across two loads
with warm files, in opposite order, and eight decodes per setting.

| Metal plan | Cold slots | Load, seconds | Decode, tok/s |
|---|---:|---:|---:|
| `--gpu-cache-mb 256` | 203 | 1.45 | 27.8 |
| `--gpu-cache-mb 4096` (uniform slots) | 3,256 | 1.57 | 30.7 |
| Earlier plan with a 13,000 MiB demand cache | 10,335 | 1.91 | 31.3 |
| `--gpu-cache-mb all` | 8,895 | 2.32 | 52.1 |

Preloading used 8.55 GB, with no further cold reads during either prompt
or decoding. Every run produced the same token IDs. In a separate check
of 32 steps after each prompt, all three current settings matched the
earlier plan's top-five log probabilities bit for bit.

### Warm files on macOS

After the [Hadamard changes](#hadamard-transforms-on-metal), the same M3
Ultra could reuse 8.55 GB of warm files. The table compares the demand
cache with automatic sizing. Each launch used the stock router, the
`ci` profile, raw corpus tokens and greedy decoding with no draft,
lookup or prompt cache. Generated token IDs and top-five log probabilities
matched bit for bit.

| Measurement | `--gpu-cache-mb 256` | `auto` |
|---|---:|---:|
| Warm load | 1.42 s | 1.48 s |
| Warm load and first token, 8-token prompt | 1.74 s | 1.78 s |
| Cold load and first token, 8-token prompt | 3.64 s | 3.65 s |
| 32-token prompt and one output token, already loaded | 567 ms | 462 ms |
| 128-token prompt and one output token, already loaded | 1.13 s | 0.97 s |
| Decode 64 tokens after a 128-token prompt | 29.3 tok/s | 57.3 tok/s |
| Decode 64 tokens after a 512-token prompt | 30.0 tok/s | 57.0 tok/s |

These are medians of four warm launches per setting for the short
requests and two launches per setting for each other comparison, in
opposite orders. Fresh APFS clones supplied the cold files. On both cold
starts `auto` used the 256 MiB cache. Load times include the device check.
The short prompts can still use the CPU cache. The two 64-token runs
made no further cold reads with the mapped files.

With `--gpu-cache-mb all` on the same Mac and split pack, reusing warm
files reduced median load time from 2.20 to 1.42 seconds and the peak
memory footprint reported by `/usr/bin/time -l` from 10.40 to 1.84 GB.
The 8.55 GB of file-backed weights still occupy the system page cache.
Each build had two warm starts in opposite orders. A cold APFS clone
per build took 4.08 and 4.06 seconds respectively. Both cold starts and
a separate warm run with `--cold-cache-mb 256` used the shared buffer.
After both 128 and 512 raw prompt tokens, all 32 greedy outputs and
top-five log probabilities matched bit for bit across these runs.

The same direct mapping now works on a cold start with
`--gpu-cache-mb all`. Metal asks macOS for the pages and touches each
layer that still has pages missing. Three fresh APFS clones took 4.21 to
4.27 seconds to load, with a median peak process footprint of 1.82 GB.
Two earlier cold starts with the shared buffer took a median 4.09 seconds
and 10.39 GB. The two prompts and 32-token decodes above matched bit
for bit. A cold start with `auto`
still used the 256 MiB demand cache, and an explicit
`--cold-cache-mb 256 --gpu-cache-mb all` still used the shared buffer.

#### A numeric budget large enough for warm files

With `--gpu-cache-mb 8192`, the same M3 Ultra can now use all 8,895
experts in place when the 40 cold files are already in the page cache.
Metal reports 8,554,561,536 bytes after page rounding. At 8,159 MiB the
mapping fit. At 8,158 MiB the plan used 8,892 demand slots instead.
An explicit `--cold-cache-mb 256` kept the demand cache at 8,192 MiB.

The table compares two runs per build in opposite order on the
3.5-10.6GB pack with the stock router and the `ci` profile. Each run
used the first 128 and 512 raw tokens of `tools/bench/corpus.txt` with
48 greedy tokens after each, no draft, lookup or prompt cache. The
figures are medians. Generated IDs and top-five log probabilities matched
bit for bit, including the two boundary budgets above.

| Warm files, 8,192 MiB | Demand cache | Direct mapping |
|---|---:|---:|
| Load | 1.58 s | 1.41 s |
| Peak process footprint (`/usr/bin/time -l`) | 10.80 GB | 2.27 GB |
| Prompt, 128 / 512 tokens | 128.5 / 344.4 tok/s | 169.5 / 374.9 tok/s |
| Decode after 128 / 512 tokens | 34.8 / 33.1 tok/s | 56.2 / 55.8 tok/s |

The footprint excludes the system file cache. Repeating with a fresh
APFS clone for each run kept demand loading in both builds. Median load
time was 3.16 seconds in both and peak footprint was 10.79 and 10.76 GB.

### Mixed-size cold experts on Metal

Metal uses the [same slot planner as CUDA](#mixed-size-cold-experts-on-cuda).
A slot holds an expert of its own size class. Predictions cannot evict
an expert still in flight. These measurements predate the smaller
[per-group reservations](#small-gpu-caches) used by both backends.

On the same split pack and Mac, each run used the two prompts above twice,
each followed by 32 greedy tokens. The totals include loading and device
checks, prefetches and reads served by the OS file cache. Token IDs and
top-five log probabilities matched bit for bit at all five budgets.

| Budget, MiB | Slots before | Slots after | GB read before | GB read after |
|---:|---:|---:|---:|---:|
| 256 | 203 | 203 | 61.07 | 61.07 |
| 1,024 | 814 | 1,085 | 41.31 | 38.59 |
| 4,096 | 3,256 | 4,447 | 18.29 | 13.39 |
| 6,144 | 4,884 | 6,689 | 10.63 | 7.49 |
| 8,192 | 6,512 | 8,895 | 8.03 | 7.46 |

With smaller reservations per size class and priority for frequently
selected experts, the same M3 Ultra held 265 slots at 256 MiB and 545 at
512 MiB. The stock router took the first 128 tokens of
`tools/bench/corpus.txt` followed by 64 greedy tokens. The table compares
two runs per budget and build, reversing budget order. Checksums of all
generated IDs and top-five log probabilities matched.

| Budget, MiB | Slots | GB read per request | Prompt tok/s | Decode tok/s |
|---:|---:|---:|---:|---:|
| 256 | 203 → 265 | 22.74 → 22.55 | 115.0 → 112.1 | 26.9 → 28.7 |
| 512 | 407 → 545 | 23.39 → 17.66 | 115.4 → 117.7 | 26.9 → 29.8 |

These reads exclude loading and include bytes served from the OS file
cache. Subtracting a separate run with one output token, the 63 additional
tokens accounted for 18.11 → 17.91 GB at 256 MiB and 18.91 → 13.15 GB
at 512 MiB.

Repeating the comparison with per-phase counters, the 256 and 512 MiB
caches served 15 and 111 of the prompt's 4,377 cold expert lookups from
their slots. At 512 MiB, prompt misses read 4.144 GB, decode misses
4.103 GB and prefetch 9.414 GB. Disabling prediction
(`OXINFER_LAMQ_PREFETCH=0`) increased reads on decode misses to 7.94 GB
but cut total reads to 12.08 GB. With `--gpu-cache-mb all`, Metal
preloaded 8,895 cold experts (8.54 GB) and the request needed no
further reads. Both controls produced the same checksum.

### Hadamard transforms on Metal

Compiling separate one-, two- and three-stage butterfly passes keeps the
intermediate values in registers. Each pass still uses the original
addition order and one threadgroup barrier. On the M3 Ultra with the
stock router, decoding went from 28.2 to 31.1 tok/s with the 256 MiB
cache and from 50.8 to 59.9 with `--gpu-cache-mb all`. These are medians
of four runs per setting in opposite build order, each with 96 greedy
tokens after the first 128 tokens of `tools/bench/corpus.txt`. Both cache
settings matched the earlier top-five log probabilities bit for bit over
32 steps after the 128- and 512-token prompts.

For Qwen4's four streams of width 2,048, the last three stages of the
8,192-value hyper-connection transform now use fixed loop counts. Each
thread combines eight values in the same order. Other widths or smaller
transform blocks still use the general kernel. If a 1,024-value group
would span two streams, Metal uses the single-group path when possible.
This keeps each stream's normalization and residual update independent.

On the M3 Ultra, an isolated test of the second kernel (`lq_hca2`) with
synthetic inputs took 6.0–7.1 µs per dispatch, down from 11.3–11.4 µs.
These are medians of nine batches of 1,024 dispatches with barriers in
each of two runs.

With the 3.5-10.6GB split, stock router and `--gpu-cache-mb all`, decoding
128 greedy tokens after the first 128 or 512 tokens of
`tools/bench/corpus.txt` went from 58.9 to 61.5 and 59.2 to 61.6 tok/s,
respectively. These are medians of twelve decodes per prompt per version,
from four loads in opposite orders.
CPU builds overlapped part of the resident tests. With a 256 MiB cache,
96 tokens after the 128-token prompt showed no clear change at about
29 tok/s. Both cache settings preserved the checksums of the generated
token IDs and the top five log probabilities at every step.

With all experts resident, the checksums also matched for 48 and 72
tokens after a 2,304-token prompt. Timings at that depth varied. One
48-token comparison fell from 54.2 to 51.4 tok/s. Over six 72-token
replies per version in opposite orders the median went from 56.2 to
57.9 tok/s. A separate check with `OXINFER_GPU_DECODE_CHECK=1` agreed
with the CPU's argmax on all 61 steps, including warmup, with a maximum
logit difference of 1.81e-5.

### Packed codes on Metal

The dense prompt projections, expert projections and decode kernels share
a reader for groups of eight codes. It reads unaligned bytes with 32-bit
loads. At the end of a trellis row it supplies zeros for any missing
bytes. Two threads split each dense block of 32 weights, decoding 16
each. In a prompt's routed experts two adjacent rows share the input
loads for up to eight tokens.

On the M3 Ultra (96 GiB, `ci` profile) with the 3.5-10.6GB split, stock
router and `--gpu-cache-mb all`, these are median prompt rates over two
loads in opposite build order. Each load ran the first 128, 512 and
1,024 raw tokens of `tools/bench/corpus.txt` twice, without a draft,
lookup or prompt cache. All 32 greedy steps after each prompt matched
the previous build's token IDs and top-five log probabilities bit for bit.

| Prompt tokens | Before, tok/s | Packed reader and row sharing, tok/s |
|---:|---:|---:|
| 128 | 135.9 | 157.2 |
| 512 | 233.8 | 257.1 |
| 1,024 | 282.3 | 297.7 |

With the packed reader alone, the same comparison over 128 greedy
steps gave 57.0 and 57.2 tok/s after 128 and 512 prompt tokens, up from
55.1 and 56.1. The pack's 22 Metal kernels also use the kernel cache.
Compiling that library took 103 ms and loading it again took under 1 ms.

A dense projection with a LoRA adapter can also run its base product
on Metal. The CPU rotates the input for that product and adds the
adapter update from the original input once the result is back.
Repeating the 32-step comparison above gave 185.7, 341.5 and 387.0
prompt tokens/s at 128, 512 and 1,024 tokens, up from 157.1, 258.3 and
299.5. All output IDs and top-five log probabilities matched bit for bit.

For Metal's full-precision GEMMs, large inputs and outputs now use the
CPU pool for transfers between the model and Metal's staging buffers.
On the same Mac and pack with `--gpu-cache-mb auto` using warm files,
the same comparison at 128, 512 and 1,024 tokens gave 188.8, 359.9 and
411.8 prompt tokens/s, up from 178.6, 341.6 and 386.2. All output IDs
and top-five log probabilities matched.

During decode, the dense and routed expert kernels now copy four table
entries per thread into threadgroup memory. Packed loads also work
when the table follows an odd number of row scales.

On the same M3 Ultra with the 3.5-10.6GB split, stock router and
`--gpu-cache-mb all`, median decode rates rose from 56.72 to 58.50
tokens/s after 128 prompt tokens and from 57.16 to 58.77 after 512.
Each `ci` build ran twice in opposite orders, with two passes per load
using the first tokens of `tools/bench/corpus.txt` and no draft, lookup
or prompt cache. All 128 greedy IDs and top-five log probabilities after
each prompt matched bit for bit.

## Decoding on CUDA

`src/lamq_cuda.rs` runs the same one-token graph with kernels of its own (`src/lamq_cuda.cu`:
the Metal plan's matvec, expert and hyper-connection kernels with warps for SIMD-groups, and
the graph's other ops), one launch after the other on the default stream (about 1540 a token).
The pack's mapped files, the constants and the LoRA factors are copied to device memory once.
With a bounded cache the host copies each layer's routing back, reads the missing
cold experts from the cold file into page-locked memory (pieces of 128 KB over all threads),
copies them into a device cache and writes the descriptors. On a discrete card that cache takes
half the free device memory past 1 GB, at most every cold expert (`OXINFER_LAMQ_GPU_CACHE_MB`
sets it). On a card that shares the host's memory it takes the pack's cache size (not run on
one). The device copies any missing KV rows up before a step and the new rows back
after it. Consecutive steps reuse the device's copy of the recurrent states, saving
a 66.2 MB upload per token on the 3.5-10.6GB pack. The host receives updated states
after every step. On a discrete GPU, a page-locked state can come down as soon
as its layer finishes while the next layers run. Cloned sessions use ordinary
host memory and copy the states back at the end. A host edit, rewind, new session
or failed step invalidates reuse. `OXINFER_LAMQ_TRACE=1` shows the transfer
times and whether the copies were reused and overlapped.
A prompt's routed experts are grouped by expert as on Metal. CUDA handles both
table codes (`lq_pgemm`) and nvfp4r (`lq_pnv`), including different formats on
the gate/up and down projections. The tiny split pack tests a hot nvfp4r
gate/up and a cold nvfp4r down projection against CPU logits.

When a layer needs several batches of cold reads, CUDA can upload one
batch while the host reads the next. This adds a second page-locked staging
buffer (10.5 MB on the 3.5-10.6GB pack). If page locking fails, reads and
uploads use a single buffer in sequence. CUDA queues a round's uploads
together and waits once for the round, including on a single decode step.
It still reads only the experts the current layer selects.

On an RTX 5080 with the 3.5-10.6GB stock router, two 256-token prompts
each ran for 64 greedy steps. With a 128 MiB cache, median upload time
per step in `OXINFER_LAMQ_TRACE` dropped from 8.75–8.79 to 7.69–7.79 ms
in two runs per version. All logits matched for the 128 MiB, 512 MiB
and fully resident caches. This measures the copies within the step.
File read times varied with the host's page cache.

RTX 5080 (16 GB, PCIe 4 x16; the local machine, 64-core x86, the files in the page cache, other
jobs running: load average 35-50), the `-3.5-10.6GB` pack, `--profile ci` builds, the chat
prompts above, prompt lookup off, two runs each:

| | CPU (`--device cpu`) | CUDA |
|---|---|---|
| decoding, story / code, 128 greedy tokens | 9.8-9.9 / 9.9-10.7 tok/s | 47.3-47.4 / 46.0-46.2 tok/s |
| the same with the pack's 256 MB device cache (`OXINFER_LAMQ_GPU_CACHE_MB=256`, 203 slots) | | 25.5-25.6 / 28.8-28.9 tok/s |
| prompt, 905 / 4017 tokens (the prompts of the Metal table) | 63-80 / 71-78 tok/s | 113-141 / 121 tok/s (the experts on the CPU: 94 / 88) |
| peak resident set, 128 tokens | 3.30-3.38 / 3.55-3.56 GB | 4.15-4.19 GB |
| device memory (`nvidia-smi`, 256 tokens) | | 7.6 GB, 4.4 GB of it the cold-expert cache (3389 slots) |

With 203 slots a step read about 310 MB of cold experts (7 ms) and copied them up (13 ms); with
3389, 15-30 MB. A step now takes about 15 ms: about 8 ms waiting for the device's routing, the
rest launches and cold reads (`OXINFER_LAMQ_TRACE=1` splits it).

Against the CPU path on the same machine (`OXINFER_GPU_DECODE_CHECK=1`, the story prompt, 24
steps): the same argmax at every step, KL at most 5.3e-12, logits at most 1.5e-5 apart.
Greedy, 128 tokens, story and code: the same text as `--device cpu`. `qwen_greedy_dump` (the
first 3000 characters of `docs/sessions.md`, chunks of 256, 32 tokens) against `--cpu`: 33/33
steps identical, the top-10 log-probabilities within 5e-4. The tiny pack on CUDA against its
CPU decoding (`tiny_pack_decodes_on_cuda`, `OXINFER_LAMQ_CUDA_TEST=1`, a device cache of 6
slots): within 2e-3 of the logits' range. Not checked: shiro's RTX PRO 6000, the DGX Sparks
(memory shared with the host), the other builds on CUDA.

### Prompt buffers on the host

For multi-token Qwen4 prompts, the host can reuse the wide residual
projection buffers from layer to layer. This includes LookAtMyQuant
prompts with CUDA projections. The temporary pool empties after the
last active pass. A model with layer streaming leaves this pool closed.

On the RTX 5080 with the stock 10.6 GB pack, 12 host threads and a
4096 MiB device cache, median prompt throughput went from 172 to
185 tokens/s for 128-token chunks, 157 to 183 for 512 and 106 to 147
for 1024. Each process read two chunks of each of two prompts from
`tools/bench/corpus.txt` and generated 24 greedy tokens after each
prompt. Rates exclude the first chunk and generation. There were three
interleaved runs per build and length on a shared host. Absolute times
varied with load. The logits returned at both chunk boundaries and every
decode step matched across these runs.

For chunks of 128 to 2048 tokens, Qwen4 can run the host-driven
Gated DeltaNet recurrence on CUDA. The CPU computes the gate factors.
The GPU preserves the order and rounding of the host's sums. While the
GPU works, the CPU computes two output channels and their final state.
A mismatch disables this path and retries on the CPU from the old state.
Shorter chunks stay on the CPU to avoid transferring the recurrent state.

With the same RTX 5080, pack, cache and corpus, two interleaved runs
per setting gave the following rates in tokens/s (combined time of
the last three chunks per run). The control enabled all the other
prompt operations with `OXINFER_PREFILL_GPU=plan,attn,router`.

| Chunk | CPU recurrence | CUDA recurrence |
|---:|---:|---:|
| 128 | 199 | 209 |
| 512 | 219 | 242 |
| 1024 | 203 | 219 |

Every returned logit matched at the chunk boundaries and through the
24 greedy tokens per prompt. At 64 tokens the timings overlapped.

### Keeping every expert on CUDA

Use `--gpu-cache-mb all` to load every cold expert into device memory
when the decode plan is built. Each served model can have its own budget.
An explicit option, including `auto`, overrides the process-wide
`OXINFER_LAMQ_GPU_CACHE_MB` setting.

```sh
pack=shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB
oxinfer --model "$pack" --device cuda --gpu-cache-mb all -p "What is a red giant?"
oxinfer serve --model "qwen=$pack,device=cuda,cold_cache_mb=256,gpu_cache_mb=3072"
```

Eager loading trades a larger initial read and
more device memory for no further cold reads. If the compressed, page-aligned
experts would leave less than 1 GiB of usable memory, the plan keeps the
normal demand-loaded cache. A number instead of `all` sets a cache budget
in MiB and keeps demand loading. The minimum number of slots needed
for a forward pass still applies, even for a budget of zero. `OXINFER_GPU_PLAN_DEBUG=1` reports the
cache size or `cold cache all resident`.

With every expert resident, including on packs with no cold experts, a
CUDA kernel selects the descriptors in ascending expert order. The device
checks all layers' selections once per token. This avoids a routing transfer
and wait at each MoE layer. On the 3.5-10.6GB split pack, the RTX 5080
loaded 8,895 cold experts (8.54 GB) up front. The two 128-token chunks
of the first prompt below and all 64 greedy steps matched the ordinary
cache's logits byte for byte.

### Mixed-size cold experts on CUDA

When a split pack has experts of different sizes, the CUDA cache groups slots
by expert size rounded up to 4 KiB. When space permits, it reserves
enough slots per group to hold any one layer. It divides the remaining
bytes in proportion to the footprint of the remaining experts. The GPU
memory budget and the router stay the same.

On an RTX 5080 with the 3.5-10.6GB pack and `OXINFER_LAMQ_GPU_CACHE_MB=4722`,
the cache held 5,132 experts, up from 3,754. Five sessions each used a different
256-token prompt from `tools/bench/corpus.txt` in two 128-token chunks and
generated 64 greedy tokens. These are total cold expert reads across the
five sessions, including reads that hit the OS file cache. All logits after
each chunk and generated token matched byte for byte.

| Router | Phase | Uniform slots | Grouped slots |
|---|---|---:|---:|
| stock | Prompt | 16,059 (15.44 GB) | 10,053 (9.90 GB) |
| stock | Decode | 2,683 (2.51 GB) | 852 (0.84 GB) |
| fast | Prompt | 8,872 (8.65 GB) | 5,783 (5.72 GB) |
| fast | Decode | 1,263 (1.19 GB) | 397 (0.38 GB) |

Within a size group, CUDA can also give an expert one extra pass of
eviction priority per repeat in a prompt chunk, capped at eight. Only
the layer's busiest experts qualify, and only where its share of the
cache holds at least a fifth of the active cold experts. Replaying the
five sessions' recorded routes through the slot allocator at 3,072 MiB
reduced total prompt and decode reads from 26.46 to 21.41 GB with the
stock router, and 14.60 to 13.46 GB with fast routing. These figures
measure bytes fetched, including reads served by the OS file cache.

### Small GPU caches

When the cache cannot fit a layer of every size class at once, Metal and
CUDA try a smaller reservation per class, capped at the layer's peak.
Metal allows for three routing sets to cover work in flight and predictions.
CUDA finishes reading a batch's slots before reusing them and needs one
routing set per class. The minimum for the whole cache stays at three sets
on both devices, capped at the number of cold experts. The planner keeps uniform
slots when these minima consume over half the budget or the grouped
layout would hold fewer experts. A prompt batch ends before any size
class overflows. The next batch continues in expert order, preserving
the sums.

On an RTX 5080, the 256 MiB cache for the stock 10.6 GB pack grew
from 265 to 273 expert slots. Across two sessions with two 128-token
chunks from `tools/bench/corpus.txt` and 48 greedy steps each, decode
reads fell from 16.46 to 15.73 GB. Prompt reads rose from 15.59 to
15.66 GB. With 512-token chunks, decode reads fell from 18.38 to
17.56 GB and prompt reads rose from 21.00 to 21.07 GB. The returned
logits matched for both lengths. These numbers describe data movement.
Elapsed times on the shared host varied between runs.

During decode, an expert can keep its place across a change in routes.
The GPU cache remembers 32 passes of selections per expert, with the
last three weighted twice. Each pair of prior selections earns one
extra pass of priority, up to 16. A prediction alone earns none.

On the RTX 5080, with the same five sessions as above, these changes
reduced transfers during decode. The table includes the cost during
prompt processing, which sometimes rose. Each run matched the previous
version's logits byte for byte after each prompt chunk and decode step.

| Router | Budget (MiB) | Slots | Prompt (GB) | Decode (GB) |
|---|---:|---:|---:|---:|
| stock | 256 | 203 → 265 | 39.17 → 39.27 | 57.08 → 55.79 |
| stock | 512 | 407 → 545 | 37.32 → 37.69 | 47.59 → 38.78 |
| stock | 768 | 804 → 804 | 36.09 → 35.78 | 32.02 → 29.86 |
| fast | 256 | 203 → 265 | 30.11 → 30.31 | 40.90 → 39.98 |
| fast | 512 | 407 → 545 | 28.40 → 28.41 | 31.43 → 27.38 |

### CUDA kernel measurements

The CUDA kernels now keep the Hadamard butterflies in registers, read
aligned inputs four floats at a time, and use constant shifts for the
2–4 bit trellis and 4, 5, 6 and 8 bit Lloyd-Max codes. In a routed
expert, four rows of a trellis matrix share the same input values.
The order of the dot products is unchanged.

These CUDA event timings use an RTX 5080, the 3.5-10.6GB pack, the stock
router and a 4,722 MiB cache. The prompt was the first 256 tokens of
`tools/bench/corpus.txt` in two chunks. The decode rows give median
time per kernel launch over 16 greedy steps. Timing each launch separately
adds overhead. The logits matched byte for byte after both chunks and
every decode step.

| Kernel | Before | After |
|---|---:|---:|
| Prompt expert matrix products, all 160 launches | 330 ms | 154 ms |
| Decode Hadamard transform (`lq_fold`) | 7.10 µs | 6.03 µs |
| Decode matrix-vector product (`lq_mv`) | 8.83 µs | 8.00 µs |
| Decode expert gate and up projections (`lq_xgu`) | 44.26 µs | 20.59 µs |
| Decode expert down projection (`lq_xdn`) | 23.81 µs | 14.27 µs |

For 2,048 inputs, each warp now transforms a row and then a column
of two 32 × 32 tiles. The final butterfly combines the tiles. The
attention kernel also unrolls eight reads of the value cache at a
time, keeping the addition order for both dense and selected positions.

On the same RTX 5080 and pack with all 8,895 cold experts resident
and the stock router, two runs of 2,160 greedy steps after the same
256-token prompt took 35.7 and 37.0 seconds before these two changes,
32.8 and 33.5 seconds after. The timings exclude loading and prefill.
The machine was shared. All four runs produced byte-identical logits
after both prompt chunks and at every decode step, including after
sparse attention started selecting blocks.

For the four 2,048-wide streams, the final hyper-connection transform
now uses a fixed eight-way butterfly. On the same card, the average
time per `lq_hca2` launch dropped from 10.3–10.4 to 8.3–8.4 µs over
two pairs of runs. A separate 2,160-step run matched every logit of
the earlier version. The kernel measurement excludes other operations
and host wait time.

## CPU expert cache in split packs

With the default 256 MiB, cold experts used early in one pass can fall
out of the cache by the time the next pass reaches them. The host now
keeps track of recent visits even after eviction, with one small counter
per visited expert. During decoding, repeated routes normally earn up
to eight passes of extra priority. In a small cache, enough experts can
reach that limit to evict one another in layer order. When even the
first eviction candidate has more than six passes of priority left,
the visit count can grow to 32. This favors experts used every pass
over those used every second or third pass. The count halves for each
four passes without a visit. During prefill, priority depends on the
share of rows that use the expert. The cache still accounts for the
actual bytes of the weights and read buffers. `--cold-cache-mb` sets the same limit as before.

On the 3.5-10.6GB Qwen4 35B split pack, five consecutive prompts from
`tools/bench/corpus.txt` used two 128-token chunks and 64 greedy steps
each. Each router ran with its own 256 MiB cache, shared across the five
sessions. All returned logits matched byte for byte against the previous
CPU implementation. These are cold expert reads, which the operating
system can serve from its file cache.

| Router | Phase | LRU reads | Reads with route priority |
|---|---|---:|---:|
| stock | Prompt | 40,677 | 39,274 |
| stock | Decode | 81,271 | 53,817 |
| fast | Prompt | 31,047 | 29,763 |
| fast | Decode | 38,594 | 37,217 |

### Frequent routes in small CPU caches

On the same split pack, four fresh CLI sessions each generated 80
greedy tokens from prompts about odd numbers, a flute, SQL and a
balcony garden. The prompts totaled 446 tokens. These are totals over
the four sessions for each router and budget, with the eight-pass
limit and then with the adaptive limit. The two builds alternated
which ran first. All greedy outputs matched. A separate check with
the stock router compared all logits for a 68-token prompt in chunks
of 64 and 64 greedy steps. The adaptive cache at 32 MiB matched the
original 256 MiB run byte for byte.

| Router | Cache | Decode misses | MiB read during decode |
|---|---:|---:|---:|
| stock | 32 MiB | 82,237 → 78,173 | 75,729 → 71,980 |
| fast | 32 MiB | 50,309 → 46,500 | 47,484 → 43,916 |
| stock | 256 MiB | 45,240 → 45,240 | 41,794 → 41,793 |
| fast | 256 MiB | 24,275 → 24,276 | 22,932 → 22,933 |

Prompt reads were unchanged. At the default 256 MiB, the small
differences in decode traffic were within the variation from reusing
buffers of different sizes. Wall time on the shared host varied in
both directions.

### CPU prompt memory

Long prompts can select hundreds of cold experts in one layer. The CPU
looks up every selected cold expert once and holds on to the cache hits.
If the layer uses more than 64 cold experts, it projects the active
experts in groups of at most 64, in the original order. The next group
can reuse buffers from evicted experts. Table codes across the groups
share one rotation of the input.

The table gives medians of four runs per build in ABBA order twice,
on the 3.5-10.6GB split pack (Linux, Threadripper 9970X, CPUs 0–11,
12 threads, `ci` profile, CPU only). Each fresh CLI process read the first
1,770 bytes of `tools/bench/corpus.txt` as a raw prompt (453 tokens) and
generated three greedy tokens with `--mmap`, `--no-lookup` and
`--prompt-cache none`. Peak anonymous memory is the maximum sampled
`RssAnon` in MiB, which excludes file mappings. The process's minor
page faults include model load and generation.

| Router | Cache | Previous peak | Grouped peak | Previous faults | Grouped faults |
|---|---:|---:|---:|---:|---:|
| stock | 256 MiB | 1,451 | 1,340 | 496,802 | 426,070 |
| stock | 32 MiB | 1,174 | 1,007 | 692,735 | 308,044 |
| fast | 256 MiB | 1,415 | 1,332 | 455,130 | 391,815 |

Prompt reads stayed at 5,409 for stock and 4,218 for fast. Cache
occupancy depends on the sizes of reused buffers. During generation,
fast read one extra expert and stock read the same number. The
generated text matched in all comparisons. Throughput varied with
other jobs on the host. In a separate check, every logit matched
bit for bit for 68 prompt tokens and eight greedy steps at prompt
chunk sizes of 3, 8 and 64.

### CPU reads during generation

A decode step often has fewer missing experts in a layer than CPU
threads. If every missing entry is at least 256 KiB in that case,
the workers read it in 128 KiB pieces and convert the complete entries
in parallel. Each expert still counts as one miss. A larger batch can
already keep the workers busy, so they read entire entries.

The table compares whole reads with split reads on the same Linux
machine and pack as above, with a 256 MiB cache, four runs per build
in ABBA order twice. The raw prompt used the first 495 bytes of
`tools/bench/corpus.txt` (119 tokens), followed by 32 greedy tokens.
The read columns show median milliseconds per generated token in
`--profile`'s `expert reads` phase, including conversion. The OS could
serve reads from its file cache.

| Router | Whole reads | Split reads | Previous tok/s | New tok/s |
|---|---:|---:|---:|---:|
| stock | 18.15 | 11.95 | 5.90 | 6.15 |
| fast | 10.35 | 6.55 | 7.35 | 7.20 |

The read phase took less time for both routers. Whole-model speed
varied with other work on the host. Each router produced the same
text in every run. A separate stock check matched every logit for
68 prompt tokens and eight greedy steps at chunk sizes 3, 8 and 64.

## GPU expert cache in split packs (December 21)

The pack's hot experts stay resident. On CUDA and Metal, the cache for cold
experts keeps its existing size. Three changes affect which experts it keeps.

- The cache marks all hits in a batch before assigning slots to misses. An
  early miss used to evict a later hit in the same batch. A sorted index
  replaces a scan of every slot on each miss.
- After processing a prompt chunk, each layer's most frequently selected
  cold experts keep normal priority. The rest become the first candidates for
  reuse. The cache allows up to one layer's worth of slots for these transient
  experts, capped at half its capacity. This helps when consecutive chunks
  would otherwise cycle through more experts than fit.
- If the cache holds fewer slots than the number of layers times the route
  width, repeatedly decoded experts get up to eight extra passes of eviction
  priority. Counts halve after four passes without a visit. Only actual routes
  earn that priority. Slots still in use by the device remain protected
  independently of their priority, including during Metal prefetch.

### M3 Ultra

The measurements use the 3.5-10.6GB split checkpoint, stock router and
`ci` profile. Reads count cold expert entries fetched into device slots,
including predictions. The operating system can satisfy them from its file
cache. The logits after prefill and at each greedy step matched byte for byte.

A 128-token prompt used 4,377 distinct cold experts. With 5,500 MiB
(4,372 slots), the original cache reread 4,267 / 4,180 / 4,117 / 4,040
entries on four repeats. Protecting the batch's hits cut that to 200 on
each repeat. Keeping the busiest experts cut it further to 10 / 8 / 8 / 8.
Median prompt throughput rose from 110.5 to 127.0 to 128.1 tokens/s.

With eight **different** consecutive 128-token chunks of
`tools/bench/corpus.txt` and a 4,096 MiB cache, favoring the busiest
experts cut prompt reads from 31,048 to 13,821 (30.16 to 13.22 GB).
Prompt throughput rose from 114.1 to 116.0 tokens/s across two run orders.
At 5,500 MiB the same workload needed slightly more reads, 9,678 to 9,838,
with similar throughput (116.4 to 116.6 tokens/s in one run).

At the default 256 MiB (203 slots), the next comparison isolates the decode
priority change with prefetch on. Each session generated 64 greedy tokens.
The first row uses two model loads with three sessions each per build, the
second two loads with one session each. The table gives medians.

| Prompt | Decode reads before | With priority | Decode tokens/s before | With priority |
|---|---:|---:|---:|---:|
| 128 tokens | 25,353 | 19,039 | 22.71 | 24.84 |
| 8 × 128 tokens | 24,626 | 19,211 | 24.05 | 25.38 |

## Agreement with the reference runtime

The reference is `runtime_mlx` (MLX 0.32.5, the repository at `2d6dfc6`, on the M3 Ultra) fed
the same token ids (`tools/lamq_logits.py`, run with `python -I`). Its chat rendering
(`tools/lamq_prompt.py`, the checkpoint's template through transformers) and oxinfer's
(`--no-system`) give the same prompt ids.

Teacher-forced, 512 tokens, the next-token distribution after every 8th (`decode_kl
--against`; oxinfer one token at a time and in passes of 8, the reference in passes of 8 and
one token at a time; KL over the whole vocabulary, mean / max, and argmax agreement):

| pair | prose (`docs/sessions.md`) | code (`src/b64.rs`) |
|---|---|---|
| oxinfer (passes of 8) vs the reference (passes of 8) | 1.16e-2 / 6.5e-2, 63/64 | 1.08e-3 / 4.1e-2, 64/64 |
| oxinfer (passes of 8) vs the reference (one token at a time) | 1.25e-2 / 9.2e-2, 63/64 | 7.3e-4 / 1.4e-2, 64/64 |
| the reference against itself (passes of 8 vs one token) | 9.7e-3 / 8.2e-2, 62/64 | 1.1e-3 / 2.7e-2, 64/64 |
| oxinfer against itself (one token vs passes of 8) | 5.0e-3 / 4.0e-2, 62/64 | 9.0e-4 / 3.5e-2, 64/64 |

oxinfer is as close to the reference as the reference is to itself with the same tokens fed
differently (it computes in bf16 and f16 where oxinfer keeps f32).

Greedy, the chat prompts without a system prompt, 128 tokens after the prompt
(`qwen_greedy_dump --cpu` against `tools/lamq_logits.py ... greedy`):

| prompt | same greedy steps | first difference |
|---|---|---|
| "What is 17 times 23?" | 61/129 | after the reply's `<|im_end|>` (the reference's next token 248046 at 0.53, oxinfer's 198 at 0.29): the whole reply identical |
| "Write a Python function that checks whether a number is prime." | 129/129 | none |
| "Write a short story about a lighthouse keeper who finds a message in a bottle." | 6/129 | a near tie (0.367 / 0.313 in the reference) |

## Speed and memory

Mac Studio M3 Ultra (32 cores, macOS 27.2.1), the files in the page cache, builds without LTO;
128 greedy tokens after the chat prompts above, prompt lookup off, two runs each:

| | CPU (`--device cpu`) | Metal |
|---|---|---|
| decoding, story / code | 17.2-17.2 / 17.4-18.2 tok/s | 29.0-29.1 / 29.0-29.1 tok/s |
| decoding with prompt lookup (the default), story | 15.4 | 25.2 (the drafts' verification passes run on the CPU) |
| decoding with a 1 GB cold-expert cache, story | 18.5 | 30.6 |
| decoding with `--router-mode fast`, story | 18.5 | 27.8 |
| prompt, 40 tokens | 54-56 tok/s | 50-51 tok/s |
| prompt, 750 tokens (chunks of 256, the CLI's default) | 110.4 tok/s | 124.3 tok/s |
| prompt, 3316 tokens (chunks of 1024) | 117.2 tok/s | 133.7 tok/s |
| prompt, 905 tokens, chunks of 1024 (the default with a GPU) | | 252 tok/s (the experts on the CPU: 128) |
| prompt, 905 tokens, chunks of 256 | | 158 tok/s (95) |
| prompt, 4017 tokens, chunks of 1024 | | 275 tok/s (136) |
| prompt, 4017 tokens, chunks of 256 | | 165 tok/s (98) |
| peak resident set / footprint, the 4017-token prompt in chunks of 1024 | | 3.43 / 3.27 GB (6.01 / 3.42 GB) |
| peak resident set (40-token prompt + 200 tokens) | 3.39 GB | 3.01 GB |
| peak footprint (dirty memory) | 1.26 GB | 1.82 GB |
| the same with a 1 GB cache (128 tokens) | 4.29 / 1.99 GB | 4.60 / 3.22 GB |

(Decoding and memory measured on 2026-12-10 with the Metal decode plan; the 40-, 750- and
3316-token prompt rows are the earlier measurement, before a prompt's experts ran on the GPU;
the 905- and 4017-token ones (`Summarize this document in three sentences.` then the first
3500 or 14000 characters of `docs/sessions.md`, 8 tokens generated) on 2026-12-10, in
parentheses with `OXINFER_LAMQ_GPU_PROMPT=0`.) The Metal plan's footprint adds its cold-expert
cache (256 MB, a buffer of its own, filled as experts are read), its constants (the row scales
and tables, 21 MB) and the KV copies to what the prompt left (the CPU cache it empties).

The reference runtime on the same Mac (its own greedy loop, `stream_qwen4`, MLX on the GPU;
`tools/lamq_logits.py ... speed`, the same prompt ids, 127 tokens, two runs): 7.2-7.4 tok/s on
the story prompt, 8.4 on the code one.

The resident set counts the mapped hot weights' pages (2.9 GB of files) as macOS reports it,
the n-gram table and the cold experts never (read into the 256 MB cache). A prompt pass reads
most cold experts of every layer once per chunk (about 190 MB a layer), so prompts are bound by
the CPU's work on the routed experts, not storage, once the files are cached.

## iOS and iPadOS

The pack runs through the C API (`ios/`, `include/oxinfer.h`) as other models do, the weights
mapped (clean pages, not charged to the app), the cold experts and the n-gram table read with
`pread` (no mapping: nothing grows the app's footprint beyond the cache). Its memory is the
same as on the Mac: about 1.3-1.5 GB of footprint, 2.9 GB of mapped weights. The engine never
streams it (its resident files, 3.1 GB, are what weight streaming would decide on).

Verified in the iOS Simulator (iPhone 16 Pro, iOS 18.6, Xcode's Simulator on the M3 Ultra;
`ios/capi_greedy.c` built for `aarch64-apple-ios-sim`, run with `xcrun simctl spawn`, the model
read from the Mac's cache), the story prompt above, no system prompt, 200 greedy tokens:

| | output | peak resident set (sampled every 0.2 s) |
|---|---|---|
| Simulator, CPU (`device=cpu`) | identical to the Mac's (`capi_greedy` on macOS, `device=cpu`) | 3.36 GB |
| Simulator, Metal (the default) | identical to the Mac's with `OXINFER_METAL_MMA=0` (the Simulator's GPU has no matrix units), and to the CPU's | 3.80 GB |
| Simulator, Metal, the decode plan (2026-12-10; `capi_greedy` with the plan on macOS and the Simulator, and with `device=cpu` on macOS) | identical to the Mac's (Metal and CPU) | 7.83 GB |
| Simulator, an 8 GB phone's budget (`OXINFER_DEVICE_MEM_GB=8`, `OXINFER_APP_MEM_GB=5`) | identical; no streaming chosen | |

(The Simulator's Metal copies the weights it takes for the prompt's GEMMs into buffers of its
own, where a device or a Mac wraps the mapped pages in place: hence the larger figure there; the
decode plan wraps all 2.9 GB of mapped files, which the Simulator copies too, and keeps the
recurrent states as copies it fills and reads back every step.)
The C API library builds for `aarch64-apple-ios` (`cargo build-capi --target aarch64-apple-ios`,
as `ios/build-rust.sh` does), and the cross-checks CI runs for that target pass.

**Not verified**: a real iPhone or iPad. The speed there, flash reads of the cold experts
(141 MB a token in `stock` mode, by the card) and how jetsam treats the mapped weights near the
app's limit are unmeasured; the Simulator's speed means nothing (its GPU is the host's behind a
virtualization layer, its CPU the Mac's). A download in the app takes 18.6 GB of storage
(`Documents/hub/`).

## Other LookAtMyQuant builds

The author's other Qwen4-35B-A3B builds are the same format (surveyed from their manifests and
layer metadata):

| Repository | format | Status |
|---|---|---|
| `-3.5-10.6GB` | split, routers `stock` / `fast`; dense lm5-lm8, rtr3-rtr4, nvfp4r; experts rtr2-rtr4 | run (above) |
| `-11.4GB` (18.45 GB) | whole (`qwen4-packed-1`: all 10240 experts in memory, 9.7 GB of them), the split's source | run on the CPU, see below |
| `-19.1GB` (26.1 GB) | whole, 16.9 GB of experts; experts also lm5-lm8 and nvfp4r (their gate/up or down as E2M1 with E4M3 scales per 16, read from the unrotated input through a rotation of 16) | run on the CPU, see below |
| `-14.7GB` (20 GB on disk) | whole; experts rtr3-rtr4 | run on the CPU and Metal, see below |
| `-5.3-13.5GB` (20 GB on disk) | split, router modes `stock`, `balanced`, `sweetspot` (its default), `turbo`; 2225 hot experts | run on the CPU and Metal, see below |
| `-drafter` (EAGLE-3) | a draft model for LookAtMyQuant's runtime | not supported |

The two whole builds against the reference, as above (teacher-forced, 512 tokens, the last of
every 8; KL mean / max, argmax), and their speed on the M3 Ultra's CPU (the story prompt, 128
greedy tokens, prompt lookup off, two runs):

| | prose | code | the reference against itself, prose | decoding |
|---|---|---|---|---|
| `-11.4GB` | 1.30e-2 / 0.10, 63/64 | 8.4e-4 / 1.5e-2, 64/64 | | 20.0, 20.7 tok/s |
| `-19.1GB` | 3.03e-2 / 0.54, 62/64 (against the reference one token at a time: 2.60e-2 / 0.36, 62/64) | 2.49e-3 / 7.9e-2, 64/64 | 2.88e-2 / 0.21, 60/64 | 21.5, 22.0 tok/s |

The 19.1GB build moves more between the reference's own two ways of feeding the same tokens
than the others do, and oxinfer is within that. A whole build keeps its experts mapped: the
11.4GB build's peak resident set was 7.55 GB after 128 tokens (footprint 1.26 GB), the pages
of the experts touched so far.

The `-14.7GB` and `-5.3-13.5GB` builds needed no new format support. On the M3 Ultra
(2026-12-10, as in the speed table above: 128 greedy tokens after the story and code prompts,
prompt lookup off; the decode check is `OXINFER_GPU_DECODE_CHECK=1` on the story prompt, 24
steps; "same text": the CPU's and Metal's 128 tokens identical on both prompts):

| | decoding, story / code: CPU | Metal | peak resident set / footprint: CPU | Metal | decode check (argmax, max KL, max logit difference) | same text |
|---|---|---|---|---|---|---|
| `-14.7GB` (two runs each) | 20.8 / 21.8-21.9 tok/s | 40.0-41.3 / 41.1-41.2 tok/s | 9.67-10.50 / 1.21 GB | 2.19-2.20 / 1.65-1.67 GB | 24/24, 1.4e-11, 1.9e-5 | yes |
| `-5.3-13.5GB`, `stock` | 17.2 / 17.4 | 31.7 / 31.5 | 4.50-4.78 / 1.11-1.14 GB | 1.78 / 1.29-1.30 GB | 24/24, 1.4e-11, 1.9e-5 | yes |
| `-5.3-13.5GB`, `balanced` | 17.2 / 18.2 | 31.9 / 31.9 | 4.53-4.93 / 1.08-1.17 GB | 1.78 / 1.29-1.30 GB | 24/24, 1.8e-11, 1.7e-5 | yes |
| `-5.3-13.5GB`, `sweetspot` | 18.2 / 18.5 | 32.9 / 35.1 | 4.85-5.30 / 1.04-1.12 GB | 1.78 / 1.30 GB | 24/24, 1.2e-11, 2.0e-5 | yes |
| `-5.3-13.5GB`, `turbo` | 18.2 / 18.8 | 33.8 / 34.7 | 4.89-5.23 / 1.03-1.12 GB | 1.78 / 1.30 GB | 24/24, 3.0e-11, 2.5e-5 | yes |

Prompts (the 905- and 4017-token prompts of the speed table, chunks of 1024, Metal; in
parentheses with `OXINFER_LAMQ_GPU_PROMPT=0`): `-14.7GB` 347 / 375 tok/s (145 / 158), peak
resident set 2.13 / 3.17 GB (13.30 / 15.91); `-5.3-13.5GB` (`sweetspot`) 333 / 363 tok/s
(145 / 148), 1.70 / 2.75 GB (4.94 / 6.64). The whole build's CPU resident set counts its mapped
experts' pages as they are touched; the Metal plan's reads of the same mapping are not counted.
Not checked: these two against the reference runtime, on CUDA, or in the Simulator. Both were
deleted from the Mac after the runs (20 GB each).

## Tools

```sh
# On a Mac with the reference installed in a venv (numpy, mlx, mlx-lm, safetensors), its
# repository at REF: the reference's logits for oxinfer's comparison tools.
python -I tools/lamq_logits.py REF MODEL_DIR passes ids.txt lamq.bin        # decode_kl --against lamq.bin
python -I tools/lamq_logits.py REF MODEL_DIR greedy ids.txt 128 lamq.bin    # qwen_greedy_dump --compare
python -I tools/lamq_logits.py REF MODEL_DIR speed ids.txt 128              # its own decode loop, timed
python -I tools/lamq_prompt.py REF MODEL_DIR "What is 17 times 23?"         # its chat rendering, as ids
```

The decoders are checked against the reference's code transcribed (`decode_trellis_np`,
`unpack_lm_codes_np`, the E4M3 table: `lamq::tests`), and a tiny synthetic pack of the tiny
Qwen4 model (every format, adapters, row scales, buckets, resident and cold experts, nvfp4r
experts, two router sets) runs as a transformers checkpoint holding its effective weights
(`tiny_pack_runs_as_its_dense_twin`), so CI checks the format without the 18 GB download.
