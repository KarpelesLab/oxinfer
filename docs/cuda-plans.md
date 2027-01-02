# CUDA prompt and decode plans on GB10

These measurements use one DGX Spark (GB10, driver 580.173.02), the
`ci` profile and oxinfer's default kernels. Prompt and decode results
are checked against the earlier build on the same input and device.

## Concurrent model loads

When different CUDA backends need the same kernel at the same time, one
NVRTC call builds the image. Each backend loads its own module. The shared
result lasts until the final caller finishes. Different sources, targets
and compiler options can still compile independently.

Four backends on one Spark requested the Q4_K kernels together. Each trial
started without an oxinfer disk entry. The table gives the median of four
runs per build, alternating the order. Elapsed time starts after backend
initialization. User CPU time includes the entire test process.

| NVIDIA compiler cache | Previous elapsed | Shared elapsed | Previous user CPU | Shared user CPU |
|---|---:|---:|---:|---:|
| Warm | 480 ms | 133 ms | 447 ms | 125 ms |
| Disabled | 9.13 s | 8.39 s | 33.80 s | 8.20 s |

With the oxinfer disk entry already present, a separate warm check took
13 ms before and 12 ms after the change. All four backends received
distinct module handles in every trial.

## Temporary storage

The plan uses one 256-byte aligned region for split attention, the
Gated DeltaNet recurrence, stream-K partials, affine Q4 row sums, the
int8 expert matvec inputs and grouped expert projections. The compute
stream finishes each operation before starting the next. The grouped
expert path consumes the gate and up projections before reusing their
space for the down projections. This order holds when sending expert
weights in pieces too.

The rounded activations for a grouped down projection reuse the FP16
input rows after the gate and up projections finish reading them.
The plan sizes the second int8 input buffer to the widest pair output
that could feed another matrix product. The scales of expert matvec
inputs share the temporary region with their values. State and KV
copies run asynchronously and keep separate buffers.

| Model | Planned tokens | Earlier arena (MiB) | Shared scratch (MiB) | With row reuse (MiB) |
|---|---:|---:|---:|---:|
| Qwen4-35B-A3B UD-Q4_K_M | 2048 | 1003 | 860 | 823 |
| MiniCPM5-15B-A2.5B Q4_K_M | 2048 | 1038 | 855 | 819 |
| Qwen3.8-27B UD-Q4_K_M | 512 | 380 | 366 | 366 |

`OXINFER_GPU_PLAN_DEBUG=1` reports the size of the plan's device
activation arena. Weights and session caches are outside this figure.
The earlier build was `551d3cf2`.

On Qwen4 the same row reuse reduced the arena from 840 to 822 MiB
with `OXINFER_CUDA_GEMM_I8=0` and from 900 to 862 MiB with either
`OXINFER_PREFILL_GEMM=int8x3` or `OXINFER_CUDA_PREFILL_PLANES=3`.
Each configuration kept its own `pf_check` trace for 24 greedy
tokens and their top 20 log probabilities after 2100 prompt tokens.

## Rounding during prompt processing

In a single-plane int8 prompt, Qwen4's hyper-connection update and
normalization can also round the four normalized streams for the next
projection. Grouped experts can round their activations while computing
them. A down-projection LoRA update still receives the original FP32
activations. Multiple planes keep their separate rounding pass.
`OXINFER_CUDA_EPI_Q8=0` disables these fusions along with the existing
int8 epilogues.

The Qwen4 UD-Q4_K_M figures below isolate these fusions after scratch
reuse. Each entry gives the medians of five warm passes in tokens/s
in two rounds run in opposite orders.

| Prompt tokens | Separate rounding | Fused rounding |
|---:|---:|---:|
| 160 | 1043.1 / 1033.5 | 1044.0 / 1047.1 |
| 512 | 1883.3 / 1882.8 | 1930.9 / 1921.7 |
| 2048 | 2490.9 / 2468.4 | 2564.9 / 2556.5 |

```sh
cargo build --profile ci --example parity_bench --example pf_check
target/ci/examples/parity_bench "$MODEL" pp=160,512,2048 tg=0 reps=5 device=cuda lookup=0 draft=none mtp=0
OXINFER_GPU_PLAN_DEBUG=1 target/ci/examples/pf_check "$MODEL" tools/bench/corpus.txt trace.tsv \
    tokens=2100 n=48 top=20 device=cuda lookup=0 draft=none mtp=0
```

On all three builds, Qwen4 produced identical FP32 hidden rows and
chunk-end logits after chunks of 128, 511, 2048, 2048, 319, 2047 and
1 tokens from repeated `docs/sessions.md`, followed by identical logits
at 12 teacher-forced steps. With `pf_check`, 48 greedy tokens and their
top 20 log probabilities matched byte for byte after prompts of 160, 512
and 2100 tokens. MiniCPM5 and Qwen3.8 also matched over 24 greedy tokens
and their top 20 log probabilities after 160 and 2100 prompt tokens.

## Batched decoding

Two of Qwen4's Q8_0 projection shapes benefit from smaller groups
on GB10 when the plan rounds the input in multiple int8 planes.

- For a 256- or 512-wide input and at least 2048 output rows, groups
  of 8 or 16 lanes cover one row. This keeps the same 32-element
  blocks and skips the stages of the reduction that only added zeros.
- For joined projections with too few output rows to keep the GPU
  busy, the first kernel gave each grid row two tokens. Qwen4's
  8192-wide input projects to just 256 and 4 rows. Eight sessions
  used 132 thread blocks in place of 33 on the Spark's 48 SMs.
  The four-token kernel below now handles groups up to eight.

These are aggregate tokens/s for Qwen4-35B-A3B UD-Q4_K_M in two rounds
run in opposite orders. Each run uses a 137-token synthetic prompt per
session, two warmup steps and 32 timed steps.

| Sessions | Earlier kernels | Smaller groups |
|---:|---:|---:|
| 1 | 55.4 / 55.4 | 55.7 / 55.6 |
| 2 | 85.5 / 85.1 | 86.2 / 88.1 |
| 4 | 124.2 / 125.0 | 131.0 / 131.3 |
| 8 | 157.0 / 157.3 | 169.7 / 169.3 |

```sh
cargo build --profile ci --example rows_bench
target/ci/examples/rows_bench "$MODEL" 32 1,2,4,8
ROWS_CHECK=1 OXINFER_ROWS_CORPUS=tools/bench/corpus.txt \
    target/ci/examples/rows_bench "$MODEL" 12 2,3,4,5,6,7,8
```

The check compares each batch with one-token steps from copies of
its sessions. Across all 490 tokens, including the warmup steps, the
largest logit difference and mean KL divergence were both zero.

## Batched QSA

Qwen4's QSA kernels can pool keys, score and select blocks, attend
and combine partial results across sessions in five launches per layer.
Every session uses its own position and KV cache. At eight sessions this
replaces forty launches per layer and lets a single grid cover all
eight rows. `OXINFER_CUDA_ROWS_FUSED=0` requests per-session launches
for these and other operations.

The comparison starts from the smaller projection groups above.
Each pair of figures gives aggregate tokens/s in two reversed rounds
on Qwen4-35B-A3B UD-Q4_K_M, with 32 timed steps at 137 prompt tokens
and 48 at 2100. At 2100 tokens the indexer selects a subset of blocks.

| Prompt tokens | Sessions | Per-session QSA | Batched QSA |
|---:|---:|---:|---:|
| 137 | 2 | 87.3 / 87.7 | 86.3 / 86.1 |
| 137 | 4 | 130.1 / 130.3 | 134.5 / 134.2 |
| 137 | 8 | 169.5 / 168.9 | 177.4 / 176.5 |
| 2100 | 4 | 109.5 / 112.6 | 123.0 / 122.8 |
| 2100 | 8 | 143.0 / 142.1 | 162.5 / 162.1 |

```sh
OXINFER_ROWS_CTX=2100 target/ci/examples/rows_bench "$MODEL" 48 4,8
ROWS_CHECK=1 OXINFER_ROWS_CTX=2046 target/ci/examples/rows_bench "$MODEL" 12 3,8
```

The check starts before the indexer selects blocks and crosses that
boundary in the recorded CUDA graph. All 154 tokens matched, with zero
logit difference and zero KL divergence against the one-token steps.

## Gated DeltaNet during prompt processing

GB10's block recurrence for a 128 × 128 state uses four blocks per
value head. Each covers 32 independent columns of the state. All four
warps handle the same columns, with each warp accumulating 32 key
dimensions in order. Each lane reads its next inputs two tokens ahead.
The four partial sums combine in the original order.

This gives Qwen4 128 blocks on the Spark's 48 SMs, up from 32. The
earlier and new kernels took 1341 and 758 μs per launch in separate
Nsight Systems profiles of a 2048-token prompt. The table gives
end-to-end prompt throughput from two rounds in opposite orders,
each the median of five warm passes with the command above.

| Qwen4 prompt tokens | One block per head | Four blocks per head |
|---:|---:|---:|
| 160 | 1038.4 / 1043.7 | 1050.4 / 1048.6 |
| 512 | 1910.1 / 1921.8 | 1940.2 / 1943.4 |
| 2048 | 2551.1 / 2559.8 | 2631.3 / 2635.7 |

Qwen3.8-27B UD-Q4_K_M showed no consistent end-to-end change.
Across four runs per build (two with four repeats, two with five),
the 2048-token medians ranged from 836.4 to 847.3 before and 812.4
to 857.0 after. Both models retained their earlier `pf_check` traces.
The kernel test checks the raw outputs and final state bit for bit.

## Q8_0 tensor-core sweeps

The first GB10 kernel reads 16 Q8_0 weight rows for up to eight
tokens. Each integer matrix multiply handles the 32 values of one
quantization block. The kernel applies each scale separately and sums
the three planes and the blocks in the same order as a one-token
step. This applies to single and joined projections with 16-byte
aligned weights and input widths from 1024 through 8192 in multiples
of 1024. The smaller groups above still handle narrow projections.
The default threshold is six tokens. `OXINFER_CUDA_PLANES_MMA=0`
keeps the earlier dot products for these and NVFP4 sweeps.

Qwen4-35B-A3B UD-Q4_K_M aggregate tokens/s in two rounds run in
opposite orders, with 40 timed steps at 137 prompt tokens and 48
at 2100. The earlier build includes the batched QSA kernels.

| Prompt tokens | Sessions | Integer dot products | Tensor cores |
|---:|---:|---:|---:|
| 137 | 4 | 130.8 / 133.0 | 132.8 / 132.9 |
| 137 | 6 | 160.8 / 160.3 | 172.2 / 172.0 |
| 137 | 7 | 169.6 / 168.9 | 185.7 / 185.1 |
| 137 | 8 | 175.9 / 176.1 | 196.5 / 196.9 |
| 137 | 12 | 156.2 / 160.0 | 170.9 / 171.7 |
| 137 | 16 | 169.6 / 172.2 | 192.5 / 192.3 |
| 2100 | 6 | 146.8 / 146.9 | 150.8 / 155.8 |
| 2100 | 8 | 160.6 / 161.5 | 176.8 / 178.8 |

```sh
target/ci/examples/rows_bench "$MODEL" 40 4,5,6,7,8,12,16
ROWS_CHECK=1 OXINFER_ROWS_CORPUS=tools/bench/corpus.txt \
    target/ci/examples/rows_bench "$MODEL" 12 4,5,6,7,8,9,15,16
ROWS_CHECK=1 OXINFER_ROWS_CTX=2046 target/ci/examples/rows_bench "$MODEL" 10 6,8
```

All 980 corpus tokens and 168 tokens across the QSA threshold
matched one-token steps with zero logit difference and zero KL.

## Bounding attention grids

A sliding window bounds how many chunks a query can use. QSA keeps
at most its budget of complete blocks plus the positions in one
partial block. Qwen4 keeps 512 blocks of four, so a query sees up to
2051 keys. Its attention kernel uses chunks of at least 256 keys,
which bounds the launch at nine chunks per head. The kernel still
chooses the actual chunks from each session's position.

On Qwen4 the eight-token decode arena fell from 60 to 53 MiB
when reserving nine partials per head in place of 64. The prefill
arena keeps its space for selection masks. Aggregate throughput
on eight sessions after 2100 prompt tokens was similar, 179.7 and
179.3 tokens/s before, 180.2 and 178.8 after. The 154 tokens in the
QSA boundary check above matched again, as did `pf_check` traces
with `OXINFER_CUDA_QSA_FA=0` exercising the split prompt path.

## Mistral 5 index and router

On GB10 the 128-wide indexer for four or eight heads can copy four
floats at a time from the host into shared memory. The router overlaps
copies of its next 32 columns with its dot products on a full tile of
32 experts and 32 tokens. Both paths keep the host's eight independent
sums and their rounding order. Inputs starting between aligned groups
of four floats still work through the scalar paths.

These are median microseconds for 31 calls after five warmups in two
rounds run in opposite orders. The measurements include the backend's
host checks. The indexer scored 32 queries ending at the indicated key
count. The router computed logits for 512 experts and 1024 tokens.

| Operation | Earlier | With aligned copies |
|---|---:|---:|
| Index, 4 heads, 16384 keys | 120 / 119 | 108 / 108 |
| Index, 4 heads, 131072 keys | 848 / 842 | 700 / 697 |
| Index, 8 heads, 16384 keys | 211 / 210 | 191 / 192 |
| Index, 8 heads, 131072 keys | 1535 / 1515 | 1316 / 1324 |
| Router, 3072 inputs | 1077 / 1080 | 502 / 502 |
| Router, 5632 inputs | 1989 / 2033 | 896 / 894 |

NemoChonk Nano 95B A7B Preview processed 16384 prompt tokens at
530.6 / 527.9 tokens/s before and 536.2 / 534.2 after. The binary
hidden states, logits and selected positions matched at 4096 and
16384 tokens. Rewinding to the prompt and repeating 12 steps gave
the same 3145728 logits in each run.

```sh
for i in $(seq 1 12); do cat tools/bench/corpus.txt docs/sessions.md; done > /tmp/nano-corpus.txt
cargo build --profile ci --example mistral5_check
target/ci/examples/mistral5_check --long "$NANO" /tmp/nano-corpus.txt 16384 \
    --chunk 1024 --steps 12 --dump nano.bin --dump-hidden nano.hidden --locks
```

## Mistral 5 recurrent scan

In the Gated DeltaProduct scan, each GB10 thread block advances 32
value channels of one head. While computing a token it stages the next
token's keys, query, factors and values in the other shared buffer.
Inputs aligned only to a float take scalar copies. The same eight lanes
still compute each dot product in host order.

Median microseconds per backend call under the same timing protocol,
including the state copy and checks of the first and last channels.
These use head-major updates.

| Heads | Tokens | Earlier | Pipelined |
|---:|---:|---:|---:|
| 24 | 512 | 785 / 784 | 528 / 526 |
| 24 | 1024 | 1486 / 1490 | 960 / 956 |
| 40 | 512 | 1036 / 1036 | 928 / 928 |
| 40 | 1024 | 1944 / 1947 | 1722 / 1729 |

The scan test compares every output and the entire final state under
both update orders. The Nano runs above retained all three binary
dumps at both prompt lengths. End-to-end throughput at 16384 tokens
was similar, 538.6 / 534.1 tokens/s before and 536.6 / 539.9 after.

## Packed MXFP4 experts

The GB10 sweep for large batches of Mistral 5 experts computes four
output rows per warp across up to eight tokens. It now stages the next
128 input columns while computing the current ones. The warp reduces
all the sums together. On a full tile each XOR exchange leaves each
lane with half as many sums, keeping the same additions for each
output. Up to 32 lanes write the results together. The last incomplete
token group writes only its own rows.

Nano prefill on the 16384-token test above improved from
542.4 / 535.9 to 582.8 / 578.8 tokens/s. Hidden rows, logits and
selected positions matched byte for byte at 4096 and 16384 tokens.
The kernel test compares a tiled job against the two-row sweep on
every output of groups of one through eight tokens.

## Qwen4 routed pairs

These first tests on GB10 grouped the gate and up projections in
strips of 64 output rows. The shorter strips below now cover groups
of six to 32 sessions. Visiting the same rows of all sessions
together lets sessions choosing the same expert reuse its weights in
L2. This applies to Q4_K, Q5_K and IQ4_XS pairs with three input planes,
2048 inputs and 512 outputs. Each warp computes the same row in the same
order, including when a LoRA needs its two projections separately.

These are Qwen4-35B-A3B UD-Q4_K_M aggregate tokens/s from two runs in
opposite orders. The corpus prompts are 137 consecutive tokens starting
at evenly spaced offsets in `tools/bench/corpus.txt`. This first test
used strips only for groups of eight. At 12 sessions the runner made
two groups of six, so neither used the new grid.

| Prompt | Timed steps | Sessions | Earlier grid | Strips |
|---|---:|---:|---:|---:|
| Synthetic, 137 | 40 | 8 | 200.4 / 198.4 | 211.2 / 211.9 |
| Synthetic, 2100 | 48 | 8 | 181.6 / 180.2 | 183.5 / 190.1 |
| Corpus | 36 | 8 | 181.5 / 181.9 | 190.4 / 189.2 |
| Corpus | 36 | 12 | 161.3 / 160.4 | 160.9 / 161.2 |
| Corpus | 36 | 15 | 170.4 / 176.0 | 180.5 / 180.9 |
| Corpus | 36 | 16 | 181.4 / 181.7 | 189.6 / 190.0 |

```sh
OXINFER_ROWS_CORPUS=tools/bench/corpus.txt target/ci/examples/rows_bench "$MODEL" 36 8,9,10,11,12,13,14,15,16
ROWS_CHECK=1 OXINFER_ROWS_CORPUS=tools/bench/corpus.txt target/ci/examples/rows_bench "$MODEL" 10 7,8,9,13,15,16
ROWS_CHECK=1 OXINFER_ROWS_CTX=2046 target/ci/examples/rows_bench "$MODEL" 8 8,13
```

All 1026 tokens compared against individual steps had identical logits.
The 7102 prompt hidden rows and the traces above still matched.

The same strips also helped groups of six and seven. These runs
compare that extension against a build that used them for eight only.

| Prompt | Timed steps | Sessions | Eight only | Six to eight |
|---|---:|---:|---:|---:|
| Synthetic, 137 | 72 | 6 | 173.1 / 173.1 | 173.8 / 179.2 |
| Synthetic, 137 | 72 | 7 | 187.5 / 187.7 | 195.8 / 195.8 |
| Corpus | 48 | 6 | 148.3 / 159.1 | 164.2 / 163.6 |
| Corpus | 48 | 7 | 162.4 / 170.5 | 176.8 / 176.6 |
| Corpus | 48 | 12 | 150.2 / 161.1 | 166.0 / 165.3 |
| Corpus | 48 | 14 | 161.4 / 169.2 | 175.8 / 175.1 |

```sh
OXINFER_ROWS_CORPUS=tools/bench/corpus.txt target/ci/examples/rows_bench "$MODEL" 48 6,7,12,14
ROWS_CHECK=1 OXINFER_ROWS_CORPUS=tools/bench/corpus.txt target/ci/examples/rows_bench "$MODEL" 10 6,7,12,14
ROWS_CHECK=1 OXINFER_ROWS_CORPUS=tools/bench/corpus.txt target/ci/examples/rows_bench "$MODEL" 8 11,13,15
ROWS_CHECK=1 OXINFER_ROWS_CTX=2046 target/ci/examples/rows_bench "$MODEL" 8 6,7
```

All 988 tokens in these three checks had the same logits as
individual steps, including the uneven groups and the QSA boundary.

## Glimmer NVFP4 batched decoding

On GB10 the NVFP4 attention projections can assign two warps to each
token's 1024 input bytes in a plane. The warps also load the scales,
one warp per token. Each thread now knows which token and plane to load
without dividing by the batch size. Weight rows with 4096 or 6656
inputs use only full or half tiles, so their addresses can also use
constant divisors. The tensor-core products and sums stay the same.

These are aggregate tokens/s on Muse-Glimmer-1.5-30B-NVFP4. Each
entry gives two runs in opposite orders and uses the median time for
a step after two warmups.

| Sessions | Earlier | New loads |
|---:|---:|---:|
| 4 | 53.5 / 53.4 | 53.7 / 53.3 |
| 6 | 76.5 / 75.9 | 78.2 / 77.4 |
| 7 | 88.4 / 87.5 | 90.4 / 89.5 |
| 8 | 99.2 / 99.6 | 102.0 / 101.6 |

```sh
cargo build --profile ci --example glimmer_check
target/ci/examples/glimmer_check --rows "$GLIMMER" 28 4,6,7,8 137
target/ci/examples/glimmer_check --rows "$GLIMMER" 5 2,3,4,5,6,7,8,9,13,16 137 --check-rows
```

All 511 rows in the second check matched solo logits. A separate
comparison with the earlier binary used 65 sessions in groups of 2,
4, 6, 7, 8, 9, 13 and 16. In each group session `i` started with
`137 + i` prompt tokens and took six forced steps. All 91,931,840
logits across prompts and steps matched byte for byte.

## Glimmer NVFP4 prompt processing

Each half warp computes one block maximum over its 16 activations,
including when the row ends halfway through a warp. In a prompt the
quantizer can now also write the half rows for the following GEMM.
The FP32 quantized values stay available, and the same overflow
report can trigger a rescaled pass.

The following table gives warm median prompt tokens/s on the same
Glimmer checkpoint. Each round uses five passes. Results at 160
tokens were close in the second round.

| Prompt tokens | Earlier | With half rows |
|---:|---:|---:|
| 160 | 531.5 / 532.7 | 541.1 / 533.0 |
| 512 | 825.1 / 818.2 | 840.0 / 838.1 |
| 1024 | 822.5 / 825.4 | 843.6 / 840.8 |

```sh
target/ci/examples/parity_bench "$GLIMMER" pp=160,512,1024 tg=0 reps=5 device=cuda lookup=0 draft=none mtp=0
target/ci/examples/pf_check "$GLIMMER" tools/bench/corpus.txt trace.tsv \
    tokens=512 n=24 top=20 device=cuda lookup=0 draft=none mtp=0
```

The Glimmer logit comparisons above still matched. The 24 greedy
tokens and top 20 log probabilities also matched byte for byte after
512, 1024 and 2048 prompt tokens. A kernel test covers rounding ties,
padded rows, very small values, non-finite inputs and overflow.

### Half-precision weight tiles

The GB10 prompt GEMM uses byte permutations to expand four E2M1
codes at a time. Multiplying each code by 256 leaves only the high
byte of its FP16 representation to look up. Shifting the E4M3 scale
into FP16 divides it by the same factor. The product is exact even
for the smallest nonzero scale. Multiplying all 256 scale bytes and
all 16 codes by an identity matrix reproduces the CPU weights.

These Glimmer runs repeat the prompt benchmark with 2048 tokens
added. Each entry gives the median of five passes in tokens/s in
two rounds run in opposite orders.

| Prompt tokens | Earlier | FP16 unpacking | With tile reordering |
|---:|---:|---:|---:|
| 160 | 531.4 / 529.4 | 629.8 / 623.1 | 631.9 / 621.7 |
| 512 | 845.0 / 842.7 | 912.6 / 905.7 | 967.7 / 959.8 |
| 1024 | 847.3 / 841.1 | 914.0 / 905.8 | 970.0 / 958.9 |
| 2048 | 845.2 / 843.2 | 913.6 / 900.5 | 968.6 / 959.1 |

For a wide NVFP4 down projection the GB10 stream-K kernel also
reorders tiles within each block. A block that starts partway through
a tile can save that part for last. More blocks then start reading the
same input columns together, so the activations stay in L2 for more
readers. The kernel still splits the same tiles at the same positions
and sums the partials in the same order. This applies to the 256-row
tile for at least 512 prompt rows and 16384 input columns, with
fewer output columns than inputs.

A kernel test compares a wide projection with whole tiles against
three stream-K grids, using operands whose sums are exact. The full
Glimmer logit comparisons and all three corpus traces still matched.

## Grouped expert lists

One CUDA warp scans expert counts and their tile counts before each
grouped prompt GEMM. Each thread then writes the tiles of one expert.
The entry offsets span all experts, and the tile offsets start at zero
for each piece when sending experts to a card in pieces. The test
checks the whole tile table, empty pieces, experts with more than one
tile and the permutation of token slots for up to 1024 experts.

These are median microseconds per grouping kernel in two rounds in
opposite orders. Each round took five samples of 64 calls. Each token
had eight slots with uniformly sampled expert IDs.

| Experts | Tokens | Serial offsets | Warp scan |
|---:|---:|---:|---:|
| 128 | 160 | 18.45 / 18.46 | 4.20 / 4.18 |
| 256 | 160 | 34.81 / 34.83 | 6.14 / 6.15 |
| 256 | 2048 | 51.24 / 51.24 | 20.50 / 20.50 |
| 1024 | 160 | 120.39 / 120.34 | 10.03 / 10.03 |
| 1024 | 2048 | 141.39 / 141.38 | 24.60 / 24.60 |

These timings isolate the grouping kernel. Qwen4's 7102 hidden rows,
chunk-end logits, forced steps and the three prompt traces above
matched the earlier build.

## Mapped Glimmer weights on GB10

On a unified-memory CUDA device that can read the host's mapped pages,
Glimmer can now enter each streamed unit once for a complete prompt
chunk or a group of up to eight sessions. The streamer can release
the unit after the GPU finishes with it. This also works when only
some layers are resident. For a prompt, the reader fetches the token
embedding rows together before running each chunk. On GB10,
`OXINFER_STREAM_DEVICE_PROMPT=0` leaves prompt processing on the
host while CUDA can still decode a batch on mapped units. A discrete
card keeps its separate copies.

The mapped copy takes about 17.4 GB in addition to the NVFP4 release.
These timings use a warm file cache to isolate repeated passes over
each layer. Storage bandwidth also matters when evicting after every
use. See [mapped NVFP4](muse-glimmer.md#mapped-nvfp4).

```sh
target/ci/oxinfer --device cpu --model "$GLIMMER" --save-quantized glimmer-mapped
OXINFER_STREAM_KEEP=1 target/ci/examples/glimmer_check --rows glimmer-mapped 10 4,8 137 --stream
```

The decode benchmark uses a 137-token prompt per session, two warmup
steps and ten timed steps. These are aggregate tokens/s from the median
step time in each of two runs in opposite orders. Both builds streamed
all 52 layers and the head. The earlier build ran one session at a time.
Each batch now visits all 53 units just once. The first session's logits
matched its solo run on all twelve steps in each test.

| Sessions | Earlier units/step | Batched units/step | Earlier tokens/s | Batched tokens/s |
|---:|---:|---:|---:|---:|
| 4 | 212 | 53 | 5.4 / 5.3 | 22.9 / 22.4 |
| 8 | 424 | 53 | 5.5 / 4.9 | 46.2 / 43.4 |

For prompt timing, `Model::forward_hidden` processed synthetic
prompts on fresh sessions with `set_kv_half(true)`. Each result is
the median of three passes after one warmup. With
`OXINFER_CUDA_STREAM_UNITS=0`, the first declined plan can change
the automatic KV format of later sessions, so both runs fixed it
at FP16. Each run reproduced its hidden rows on every repeat.

| Prompt tokens | Stream units disabled (tokens/s) | CUDA prompt plan (tokens/s) |
|---:|---:|---:|
| 137 | 29.1 | 541.3 |
| 512 | 108.3 | 954.6 |

The host fallback and CUDA plan can round differently. To isolate
the effect of streaming, a separate comparison ran CUDA with all
weights held in memory and with streamer residency limits of zero
and 8 GiB. Groups of 2, 4, 7, 8, 9 and 13 sessions took prompts of
`137 + i` tokens followed by five forced steps. All 6061 hidden
rows and 43,440,320 logits matched byte for byte at both limits.
The tiny checkpoint test also compares against the CPU, with
eviction enabled and no resident host layers.

## Float routers in decode plans

For aligned routers on GB10 a block loads inputs 256 columns at a
time while computing the previous tile. Each warp reuses four rows
of weights over 16 tokens for prompts of at least 64 tokens. Smaller
passes use two rows and eight tokens. Each score keeps the one-token
kernel's dot products over groups of eight and the same reduction order.

On Qwen4-35B-A3B UD-Q4_K_M, Nsight Systems measured mean kernel
times of 218 to 82 μs at 512 tokens and 886 to 279 μs at 2048.
The two profiles used the prompt benchmark above with two and three
timed passes respectively. End-to-end prompt rates varied more than
the gain. At 2048 tokens two runs in opposite orders gave 2601 and
2633 tokens/s before, 2580 and 2695 after.

The 7102 prompt hidden rows and three greedy traces above matched.
Across batches of 2 through 9, 13 and 16 sessions the 730 tokens
after 137-token corpus prompts also had identical logits to solo steps.

## Qwen4 groups of 9 to 16 sessions

On GB10, Qwen4 can run up to 16 exact decode rows in one verification
plan. Two groups of eight use the same Q8_0 weights and scales in
the tensor-core sweeps above. The first version split larger batches
into groups of at most 16, as measured here. A separate plan now
handles up to 32 independent sessions, described below.

Qwen4-35B-A3B UD-Q4_K_M aggregate tokens/s in two rounds in opposite
orders, 48 steps after the 137-token corpus prompts above.

| Sessions | Groups up to 8 | Groups up to 16 |
|---:|---:|---:|
| 4 | 125.7 / 130.0 | 129.9 / 129.4 |
| 8 | 184.8 / 189.1 | 190.2 / 190.0 |
| 9 | 134.1 / 136.3 | 195.5 / 195.6 |
| 12 | 163.6 / 165.0 | 213.6 / 213.5 |
| 14 | 171.6 / 173.8 | 220.6 / 219.4 |
| 16 | 186.8 / 188.6 | 235.6 / 234.6 |
| 24 | 184.7 / 189.6 | 216.6 / 216.4 |
| 32 | 185.4 / 190.5 | 239.7 / 238.3 |

```sh
OXINFER_ROWS_CORPUS=tools/bench/corpus.txt target/ci/examples/rows_bench "$MODEL" 48 4,8,9,12,14,16,24,32
```

Logits matched solo steps on 2580 corpus tokens at widths 2 through
17, 19, 24, 31 and 32, and on 550 tokens starting at position 2046
at widths 9, 13, 16 and 17. The prompt hidden rows and three greedy
traces above matched again.

For four or more sessions on GB10, Qwen4 reuses the calling thread's
logits buffer and splits it across the CPU pool. Smaller groups and
other backends keep their serial copy. On M3 Ultra, using the pool
reduced two sessions from 179.8 to 151.7 tokens/s. The buffer
holds about 15 MiB at 16 sessions. Over 72 timed steps the change
took eight sessions from 188.3 / 190.3 to 192.0 / 191.9 tokens/s
and 16 sessions from 231.2 / 233.6 to 237.3 / 236.3. All 714 tokens
checked with the batch size changing from run to run matched solo
logits.

## Qwen4 groups of 17 to 32 sessions

On GB10, the exact Qwen4 runner can advance up to 32 sessions in
one plan step. Every session has its own position, attention caches,
recurrent states and residual streams. Keeping them in one grid
gives the GPU more work per launch and lets experts reuse weights
across sessions. Each projection still splits its rows to fit the
kernel's own tile.

The 32-row plan only accepts independent sessions. Speculative
verification stays at 16 tokens. Larger batches split into groups
of at most 32. If a plan declines, the runner retries at 16 and
then eight rows. On CUDA this 32-row plan is specific to exact
Qwen4 batches on GB10.

The CUDA tests compare logits and MTP residuals with one-token
steps through reordered batches, graph replay and a return to
solo decoding. A separate test counts plan steps for groups of
up to 65 sessions. On Qwen4-35B-A3B UD-Q4_K_M the logits matched
on 3,712 tokens after 137-token corpus prompts at widths 2, 4, 8,
9 and 16 through 33. They also matched on 1,370 tokens at widths
34, 48, 63, 64 and 65, on 405 with the sweeps disabled and on
511 starting at position 2,046 across the QSA threshold.

```sh
ROWS_CHECK=1 OXINFER_ROWS_CTX=2046 target/ci/examples/rows_bench "$MODEL" 5 17,24,32
OXINFER_ROWS_CORPUS=tools/bench/corpus.txt target/ci/examples/rows_bench "$MODEL" 48 16,17,20,24,31,32,33
```

Aggregate tokens/s after warming both builds, with two rounds in
opposite orders. These results isolate the change in plan width.
Both builds use Q8_0 sweeps of at most 16 rows.

| Sessions | 16-session cap | 32-session cap |
|---:|---:|---:|
| 16 | 248.7 / 248.2 | 247.8 / 248.2 |
| 17 | 189.6 / 197.3 | 233.2 / 232.6 |
| 20 | 203.4 / 212.7 | 246.0 / 247.8 |
| 24 | 218.6 / 226.7 | 269.4 / 269.2 |
| 31 | 240.0 / 251.7 | 293.2 / 294.2 |
| 32 | 245.0 / 256.6 | 296.0 / 295.9 |
| 33 | 211.9 / 221.4 | 242.7 / 242.7 |

## Qwen3.5 MoE groups of 9 to 16 sessions

On GB10 the exact 16-token verification plan can also advance
independent sessions of a resident Qwen3.5-style MoE with Gated
DeltaNet. Each row updates only its own attention cache and
recurrent states. Larger batches split evenly. A declined plan
retries in groups of at most eight. Fast batches and streamed
weights retain the eight-row limit, as does the server's default
`max_batch`.

On Qwen3.6-35B-A3B BF16, two rounds in opposite orders with
137-token corpus prompts gave these aggregate tokens/s for
40 timed steps. Both builds use the native BF16 expert strips.

| Sessions | Eight-row limit | 16-row limit |
|---:|---:|---:|
| 8 | 89.6 / 99.6 | 98.0 / 98.5 |
| 9 | 78.0 / 75.7 | 92.6 / 84.3 |
| 10 | 80.9 / 76.6 | 87.1 / 98.2 |
| 12 | 79.5 / 86.4 | 104.3 / 96.8 |
| 15 | 96.1 / 89.0 | 101.0 / 112.4 |
| 16 | 93.9 / 101.2 | 120.8 / 119.5 |

Every logit matched one-token steps at all 800 positions over
widths 9 through 16. The `cuda_rows_split` integration test
checks unequal prompt lengths and the number of plan steps
at and beyond each model's limit.

```sh
OXINFER_ROWS_CORPUS=tools/bench/corpus.txt target/ci/examples/rows_bench "$MODEL" 40 8,9,10,12,15,16
ROWS_CHECK=1 OXINFER_ROWS_CORPUS=tools/bench/corpus.txt target/ci/examples/rows_bench "$MODEL" 6 9,10,11,12,13,14,15,16
```

## Q8_0 sweeps of up to 32 rows

The three-plane GB10 kernels now share a tile of 16 output rows
across up to four groups of eight inputs. An extra 16 bytes per
weight row spread shared-memory reads across more banks. A half
block finishes each group of scores, keeping the order of the
one-token reductions. Single and joined projections have the same
alignment and width requirements as before.

For 24 and 32 sessions the 24-step profiles with two warmups took
2,912 tensor-core sweep launches in place of 5,824. At 24 sessions
their total time fell from 473.8 / 473.5 to 354.7 / 351.5 ms. At
32 it fell from 514.8 / 514.1 to 399.1 / 398.6 ms. At eight and
16 sessions the totals were within 2% of the earlier runs.

Aggregate tokens/s with 48 timed steps, using the 32-session plan in
both builds. As above, the two rounds ran in opposite orders.

| Sessions | 16-row sweeps | Up to 32-row sweeps |
|---:|---:|---:|
| 8 | 193.3 / 193.8 | 193.6 / 193.0 |
| 16 | 248.6 / 248.8 | 248.0 / 249.0 |
| 17 | 225.9 / 231.9 | 251.7 / 251.0 |
| 20 | 240.5 / 247.4 | 269.1 / 269.8 |
| 24 | 264.0 / 267.8 | 283.5 / 285.2 |
| 31 | 283.2 / 281.5 | 308.7 / 309.1 |
| 32 | 285.6 / 294.3 | 309.9 / 310.5 |

All prompt hidden rows, chunk logits, forced steps and greedy traces
matched the original build. The row checks matched solo logits for
2,720 tokens at 137-token corpus prompts, 567 starting at position
2,046 and 485 with `OXINFER_CUDA_PLANES_MMA=0`.

## Scoring pooled QSA keys on GB10

Qwen4's indexer has four heads of 128. Eight lanes now score a pooled
key together. Each lane keeps one of the eight partial sums per head.
Warp shuffles add them in the original order, followed by the ReLU
and the sum over heads. Each block works on 32 keys at a time and
can cover more keys in strides, so a captured grid handles the full
range of context lengths. Short contexts still skip scoring and the
16-query prefill tiles keep their existing path.

Two Nsight Systems runs in opposite orders, after 4,097 prompt tokens
on Qwen4-35B-A3B UD-Q4_K_M, gave the following average launch times.
The one-session profiles include ten launches at the prompt boundary.
The eight-session figures count only batched launches.

| Sessions | Launches | Original (µs) | Eight lanes per key (µs) |
|---:|---:|---:|---:|
| 1 | 510 | 68.45 / 68.88 | 10.03 / 7.89 |
| 8 | 500 | 77.77 / 77.72 | 25.26 / 25.55 |

End-to-end aggregate tokens/s without the profiler, after warming
both builds. The two rounds again ran in opposite orders.

| Prompt tokens | Sessions | Timed steps | Original | Eight lanes per key |
|---:|---:|---:|---:|---:|
| 4,097 | 1 | 96 | 55.0 / 55.0 | 56.9 / 56.9 |
| 4,097 | 8 | 96 | 205.4 / 205.2 | 207.6 / 208.2 |
| 16,385 | 1 | 128 | 54.4 / 54.4 | 56.3 / 56.2 |

The three entry points matched the generic kernel on every score,
including partial rotary embeddings and the untouched padding. Solo
and batched logits agreed on all 472 tokens at widths 2, 8, 17 and
32 starting at position 2,046. The 48-step trace after a 16,389-token
prompt matched the previous build, as did the hidden rows, logits
and forced steps in the shorter tests.

```sh
ROWS_CHECK=1 OXINFER_ROWS_CTX=2046 target/ci/examples/rows_bench "$MODEL" 6 2,8,17,32
OXINFER_ROWS_CTX=4097 target/ci/examples/rows_bench "$MODEL" 96 1,8
OXINFER_ROWS_CTX=16385 target/ci/examples/rows_bench "$MODEL" 128 1
```

## MiniCPM5 routed experts on GB10

MiniCPM5-15B-A2.5B Q4_K_M routes each token to 16 experts with
2,048 inputs and 512 intermediate values each. Starting at four
sessions, the Q4_K gate and up projections visit 16 outputs at a
time across sessions before moving to the next 16. Sessions that
share an expert can reuse its weights in cache. The Q4_K and Q6_K
down projections use two slots per warp and interleave 128 output
rows across sessions starting at five sessions. Each token still
adds all 16 slots in order.

Aggregate tokens/s over 72 timed steps after 137-token corpus prompts.
Both builds warmed up first. The two rounds ran in opposite orders.
The 16-session comparison uses two groups of eight in both builds.

| Sessions | Original | Tiled experts |
|---:|---:|---:|
| 1 | 118.5 / 120.3 | 122.0 / 122.2 |
| 2 | 166.5 / 166.7 | 169.9 / 169.7 |
| 3 | 199.8 / 200.0 | 203.9 / 203.8 |
| 4 | 212.9 / 220.9 | 238.9 / 238.4 |
| 5 | 232.5 / 236.6 | 270.4 / 270.3 |
| 6 | 244.6 / 248.1 | 290.5 / 290.4 |
| 7 | 255.2 / 258.3 | 310.8 / 308.6 |
| 8 | 265.7 / 266.4 | 339.6 / 338.9 |
| 16 | 258.0 / 263.1 | 336.4 / 336.1 |

The CUDA tests compare both down formats against the general kernel
with and without addition. Gate/up comparisons include raw projections
for LoRA. Hidden rows, chunk logits and forced and greedy steps
matched the original build. Solo and batched logits matched on
3,094 tokens starting at position 137 and 530 starting at position
512.

```sh
ROWS_CHECK=1 OXINFER_ROWS_CORPUS=tools/bench/corpus.txt target/ci/examples/rows_bench "$MODEL" 12 2,3,4,5,6,7,8,9,11,13,16,17,24,31,32,33
ROWS_CHECK=1 OXINFER_ROWS_CTX=512 target/ci/examples/rows_bench "$MODEL" 8 3,4,6,7,8,9,16
OXINFER_ROWS_CORPUS=tools/bench/corpus.txt target/ci/examples/rows_bench "$MODEL" 72 1,2,3,4,5,6,7,8,16
```

### Sixteen MiniCPM5 sessions per plan

GB10 now groups up to 16 sessions in a single exact decode step for
resident MiniCPM5 models with sigmoid routing. For MiniCPM5-15B-A2.5B
Q4_K_M, 16 concurrent sessions produced about 453 tokens/s in total.
Eight sessions still use the same plan. A seventeenth session starts
a new group.

Each column gives two runs of 48 timed steps with separate 137-token
corpus prompts. The builds were warmed up and run in ABBA order.

| Sessions | Eight-row limit (tokens/s) | Sixteen-row limit (tokens/s) |
|---:|---:|---:|
| 8 | 331.1 / 334.1 | 334.7 / 334.2 |
| 9 | 261.4 / 259.5 | 347.5 / 348.2 |
| 12 | 288.4 / 290.2 | 382.7 / 380.6 |
| 16 | 337.5 / 338.7 | 454.8 / 451.3 |
| 17 | 287.9 / 288.3 | 342.8 / 342.3 |
| 24 | 331.9 / 332.3 | 389.7 / 388.8 |
| 32 | 337.7 / 339.3 | 455.6 / 451.2 |

Batched logits matched each session's individual logits exactly at
all eleven widths checked, including the transitions at 16 and 32.

```sh
OXINFER_ROWS_CORPUS=tools/bench/corpus.txt target/ci/examples/rows_bench "$MODEL" 48 8,9,12,16,17,24,32
ROWS_CHECK=1 OXINFER_ROWS_CORPUS=tools/bench/corpus.txt target/ci/examples/rows_bench "$MODEL" 4 8,9,11,13,15,16,17,23,31,32,33
```

## Sixteen-session decode with mixed GGUF weights

For dense Qwen-family plans on GB10, including Llama, the scheduler
can take 16 sessions together when more than half the feed-forward
gate matrices have a 16-row kernel. Each kernel shares one weight read
across 9 to 16 rows in the usual single-plane mode. Other formats can
still use two shorter sweeps. This applies to resident models using
exact batched steps. To serve 16 simultaneous requests, set both model
options `parallel=16` and `max_batch=16`. The default `max_batch=8` still
caps a server step at eight sessions.

The additional formats are Q4_0, Q8_0, Q3_K, Q5_K, Q6_K, IQ2_XS, IQ2_S,
IQ3_XXS, IQ3_S, IQ4_NL and IQ4_XS. For IQ3_S, targeting three resident
blocks per SM helped single matrices. With 17,408 output rows and
5,120 columns, a 16-row sweep took 372 µs instead of 660 µs. Two
eight-row sweeps took 420 µs.

These figures are aggregate tokens/s for the earlier and current
settings on one Spark. Each pair of numbers averages two runs in
ABBA order with separate 137-token corpus prompts. Each run used
16 timed decode steps per width, or 64 on Llama. MiniCPM5 already
used the wider plan and tests the change to the weight kernels alone.

| Sessions | Qwen3.8-27B UD-Q4_K_M | Qwen3.8-27B UD-Q3_K_XL | Llama-3.2-1B-Instruct Q4_K_M | MiniCPM5-15B-A2.5B Q4_K_M |
|---:|---:|---:|---:|---:|
| 8 | 81.3 → 84.5 | 94.4 → 95.2 | 1556.1 → 1559.8 | 341.5 → 341.7 |
| 9 | 52.2 → 91.3 | 61.5 → 100.1 | 1009.0 → 1733.7 | 347.8 → 362.2 |
| 12 | 66.9 → 104.4 | 77.8 → 112.5 | 1273.5 → 2005.5 | 386.0 → 397.4 |
| 16 | 83.9 → 113.3 | 95.0 → 119.7 | 1569.2 → 2171.1 | 455.0 → 467.1 |
| 17 | 62.8 → 88.1 | 73.9 → 97.9 | 1218.7 → 1658.0 | 341.1 → 347.6 |
| 24 | 79.6 → 104.7 | 95.3 → 112.2 | 1567.9 → 2015.2 | 391.9 → 405.9 |
| 32 | 83.3 → 105.5 | 95.2 → 119.7 | 1564.8 → 2174.8 | 455.8 → 468.1 |

Eight sessions use the earlier kernels in both builds. The timings
there give an indication of run-to-run variation. Across the four
models, all 864 tokens checked at widths 9, 12, 16 and 17 had exactly
the logits of separate one-token steps. The device kernel tests
also cover partial rows, strides, gate and up pairs and joined
projections.

```sh
OXINFER_ROWS_CORPUS=tools/bench/corpus.txt target/ci/examples/rows_bench "$MODEL" 16 8,9,12,16,17,24,32
ROWS_CHECK=1 OXINFER_ROWS_CORPUS=tools/bench/corpus.txt target/ci/examples/rows_bench "$MODEL" 2 9,12,16,17
```

## Tensor cores for exact GGUF steps on GB10

Q4_K, Q5_K and IQ4_XS can use integer tensor cores in the
single-plane plan. While eight warps process 16 output rows, the
block stages the next 1,024 columns of packed weights. Each integer
dot still spans one 32-column group. Its scales, partial sums and
final reduction use the same order as an independent one-token step.
Unaligned weights and widths that leave partial tiles keep their
prior kernels.

For single and joined projections, the switch starts at 9 sessions
for Q4_K and 12 for Q5_K and IQ4_XS. Here are aggregate tokens/s
before and after this change alone, measured on one Spark in ABBA
order with 16 timed steps per width, or 96 for Llama. Separate
checks on the same checkpoints matched the logits of one-token
steps at all 864 positions.

| Sessions | Qwen3.8-27B UD-Q4_K_M | Qwen3.8-27B UD-Q3_K_XL | Llama-3.2-1B-Instruct Q4_K_M | MiniCPM5-15B-A2.5B Q4_K_M |
|---:|---:|---:|---:|---:|
| 9 | 91.5 → 93.8 | 100.4 → 100.9 | 1,707.0 → 1,738.5 | 355.3 → 363.4 |
| 12 | 104.5 → 118.5 | 112.0 → 118.7 | 1,996.9 → 2,091.8 | 395.1 → 410.2 |
| 16 | 113.2 → 140.6 | 116.8 → 132.9 | 2,159.7 → 2,341.6 | 464.9 → 485.6 |

### Up to 32 sessions on dense GGUFs

A resident dense GGUF can take 32 sessions in one exact step on
GB10 when its hidden width is a multiple of 1,024 and over half
its feed-forward gates have Q4_K, Q5_K or IQ4_XS tensor-core
kernels. Set `parallel=32` and `max_batch=32` for 32 simultaneous
requests. This leaves the default server batch size of eight
unchanged. Qwen3.8-27B UD-Q4_K_M and Llama-3.2-1B-Instruct Q4_K_M
used the 32-session plan here. Qwen3.8-27B UD-Q3_K_XL kept
the 16-session limit.

From 16 sessions the gate projection can write into the same output
buffer that the up projection then reads and replaces with the
activated product. This also works at the previous 16-session limit.
Remaining projections can process two groups of 16 in one plan.
If the plan declines a step, smaller groups still apply.

For the two checkpoints eligible for the new limit, aggregate
tokens/s on the same Spark compare the previous 16-session plan
with the new plan and gate kernels. Each cell averages two runs
in ABBA order with 16 timed steps per width, or 96 for Llama.

| Sessions | Qwen3.8-27B UD-Q4_K_M | Llama-3.2-1B-Instruct Q4_K_M |
|---:|---:|---:|
| 16 | 141.9 → 142.9 | 2,339.3 → 2,453.2 |
| 17 | 90.1 → 132.4 | 1,666.0 → 2,128.4 |
| 24 | 120.3 → 163.2 | 2,112.4 → 2,672.8 |
| 32 | 142.6 → 186.1 | 2,355.4 → 3,022.2 |

The three checkpoints had exactly matching logits in comparisons
against one-token steps at 16, 17, 24, 32 and 33 sessions. The
comparison covered 1,464 positions. The CUDA integration test also
checks plan step counts and individual logits at 63, 64 and 65
sessions on a small mixed GGUF.

```sh
OXINFER_ROWS_CORPUS=tools/bench/corpus.txt target/ci/examples/rows_bench "$MODEL" 16 16,17,24,32
ROWS_CHECK=1 OXINFER_ROWS_CORPUS=tools/bench/corpus.txt target/ci/examples/rows_bench "$MODEL" 2 16,17,24,32,33
```

## MiniCPM-o 5.5 on GB10

The [AtomicChat Q4_K_M checkpoint](https://huggingface.co/AtomicChat/MiniCPM-o-5_5-Uncensored-GGUF/tree/b71cc2aa44bbd5d12baf3802a4aa334f46ac7c2b)
selects eight of 256 experts per token. Each has 2,048 hidden
channels and 512 intermediate channels. On the single-plane path,
the Q4_K gate and up projections interleave 16 output rows across
the batch when it contains at least seven sessions. Starting at
two sessions, the Q5_K down projection visits 64 outputs across
the batch before proceeding to the next strip. Each warp takes
two output rows of one expert and the block adds all eight slots
in order.

At eight sessions, Nsight Systems recorded 400 launches of each
kernel. Total time fell from 131.87 to 108.83 ms for the gate and
up pairs and from 81.40 to 70.02 ms for the down sums. With the
eight-session limit held fixed, 56 timed steps gave 220.0 / 219.6
tokens/s before the change and 234.5 / 233.8 after it.

Together with the 16-row Qwen3.5 MoE plan, these kernels gave
the following aggregate tokens/s. Both builds ran twice in
opposite orders, after warmup, with 137-token corpus prompts
and 64 timed steps.

| Sessions | Original | Expert strips and 16-row plan |
|---:|---:|---:|
| 1 | 71.5 / 71.5 | 71.5 / 71.6 |
| 4 | 162.0 / 162.3 | 163.8 / 163.8 |
| 7 | 208.2 / 208.5 | 218.6 / 218.5 |
| 8 | 219.2 / 218.6 | 233.4 / 233.2 |
| 9 | 171.7 / 171.5 | 216.8 / 217.0 |
| 10 | 181.4 / 181.4 | 228.2 / 228.3 |
| 12 | 196.5 / 196.4 | 244.5 / 245.2 |
| 15 | 211.6 / 211.5 | 270.0 / 269.1 |
| 16 | 218.6 / 219.0 | 274.8 / 275.2 |

The 16-row build matched every one-token logit over 800 positions
at widths 9 through 16. A separate run with 19 sessions of unequal
lengths rotated the active sessions, varying the batch size between
two and 19. All 187 logit vectors matched bit for bit. The new
kernels also matched the original 7,102 hidden rows, seven chunk
logits, 12 forced steps and three 48-step greedy traces.

The grouped prompt path starts at 768 tokens on this model.
Traces at 767, 768 and 769 tokens matched. Prompt speed varied
more than decode speed. Over two rounds of five passes, median
throughput at 2,048 tokens went from 3,880 / 3,895 to
4,019 / 3,902 tokens/s. At 1,536 it went from 3,759 / 3,750
to 3,709 / 3,756 tokens/s.

```sh
OXINFER_ROWS_CORPUS=tools/bench/corpus.txt target/ci/examples/rows_bench "$MODEL" 64 1,4,7,8,9,10,12,15,16
ROWS_CHECK=1 OXINFER_ROWS_CORPUS=tools/bench/corpus.txt target/ci/examples/rows_bench "$MODEL" 6 9,10,11,12,13,14,15,16
```

## Groups of 16 for packed MXFP4

On GB10 a packed Mistral 5 expert can share one weight tile across
16 tokens. Its last partial group stays beside the full groups in
the same launch. Allowing 64 accumulators per thread costs occupancy,
so the initial version ran on batches of at least 64 jobs where
at least a third had 16 tokens. Eight-token sweeps handled the rest.
The host output limit of 256 KiB per job still applies.

With the Nano command above, 16384 prompt tokens went from
560.5 / 555.3 to 578.6 / 575.5 tokens/s in two rounds run in
opposite orders. The hidden rows, logits and selected positions
matched byte for byte at 4096 and 16384 tokens. All 3145728 logits
of the 12 replayed steps matched in each run.

Groups of 9 to 15 now share that tile too. For each such group the
GPU loads the weights once and stages only the requested inputs. The
same threshold counts every group longer than eight. A shortened input
slice and a sentinel past the output in the mixed-group test check the
last partial group.

On Nano at 16,384 tokens, the time per call in the expert phase went
from 24.04 / 23.47 to 22.81 / 23.10 ms. Prompt throughput changed
from 590.9 / 598.0 to 604.1 / 598.9 tokens/s. At 4,096 tokens it
varied from 533.0 / 532.8 to 546.1 / 521.5 tokens/s. Both lengths
matched across builds on all hidden rows, logged positions and logits,
including all 3,145,728 logits of the 12 replayed steps.

## Qwen4 expert down projections

For Q5_K and Q6_K on GB10 a half warp takes 512 columns of one
expert's down projection. The block combines all eight experts in
slot order. This applies to 2048 outputs with three activation planes.
Above eight sessions the grid visits 64 output rows of all sessions
together to reuse weights. At 16 sessions the 880 launches in the
20-step corpus profile with two warmup steps took 243.2 ms in
place of 294.2 ms.

The first run in each series was slow enough to obscure the
end-to-end gain. For 16 sessions after 137-token corpus prompts,
96 timed steps gave 210.3 / 238.5 tokens/s before and 246.1 / 246.8
after. Starting with the new kernel and warming up each build first,
72 steps gave 239.0 / 239.1 before and 234.0 / 248.1 after.

On Qwen4 the 1118 corpus tokens and 256 tokens starting at position
2046 matched solo logits. Qwen4, MiniCPM5 and Qwen3.8 each matched the
7102 hidden rows, chunk logits, 12 forced steps and 48 greedy steps
with top 20 log probabilities after 160, 512 and 2100 prompt tokens.

On GB10 the compiler can use 48 registers per thread when targeting
five resident blocks of 256 threads. For 2,000 launches per profile,
mean kernel times at one, eight and 16 sessions changed as follows.
Each pair comes from two rounds in opposite orders.

| Sessions | Original, μs | Five blocks per SM, μs |
|---:|---:|---:|
| 1 | 35.35 / 35.80 | 33.84 / 33.56 |
| 8 | 176.83 / 175.80 | 167.97 / 168.52 |
| 16 | 293.35 / 294.00 | 278.19 / 278.73 |

The full 96-step rates stayed within the variation between controls.
At 16 sessions the original runs gave 236.7 / 246.1 tokens/s and
the new ones 240.9 / 243.4. The Qwen4 prompt and greedy traces
matched again. All 2,652 tokens after 137-token corpus prompts and
273 starting at position 2,046 matched solo logits.

## Short groups of routed experts

On GB10 the grouped prompt GEMM for Q4_K, Q5_K, Q6_K and IQ4_XS
prefetches the first 256 columns of weights before copying the
activations. When an expert has at most 16 tokens left, the block
takes a 16-row tile. Half its threads load the activation rows and
all eight warps multiply them. A test compares 16- and 17-token
tails against a split that leaves no short tail.

Prompt tokens/s for Qwen4-35B-A3B UD-Q4_K_M and MiniCPM5-15B-A2.5B
Q4_K_M. Each entry gives the median of seven runs in each of two
rounds in opposite orders after warmups.

| Model | Tokens | Original | First tile prefetched, 16-row tails |
|---|---:|---:|---:|
| Qwen4 | 160 | 1058.3 / 1070.1 | 1112.2 / 1102.6 |
| Qwen4 | 512 | 1976.8 / 1996.7 | 2049.1 / 2034.1 |
| Qwen4 | 2048 | 2690.3 / 2708.4 | 2705.1 / 2695.7 |
| MiniCPM5 | 160 | 2371.3 / 1808.9 | 2499.8 / 2510.4 |
| MiniCPM5 | 512 | 4200.6 / 4209.4 | 4326.8 / 4324.9 |
| MiniCPM5 | 2048 | 5266.7 / 5296.9 | 5373.7 / 5369.5 |

```sh
target/ci/examples/parity_bench "$MODEL" pp=160,512,2048 tg=0 reps=7 device=cuda lookup=0 draft=none mtp=0
```

For Qwen4, Nsight Systems recorded 1080 grouped launches in the 512- and
2048-token profile with three repetitions. They took 1088 ms in place
of 1169 ms. The 160-token MiniCPM5 control varied widely. The hidden
rows, logits and greedy traces above matched on all three models.

## Reusing Q4_K and Q5_K codes during prefill

On GB10, two consecutive 32-column steps of the prompt GEMM can use
the same packed bytes. Each stream-K segment still loads its first
step, including segments that start on an odd step. For single matrices
the 256-row tile now places four warps across its 128 output columns.
On this Spark the CUDA compiler's stack allocation for the Q4_K and
Q5_K kernels dropped from 24 bytes per thread to zero. Paired gate and
up matrices retain the 64 columns per warp needed for rounding.

These are prompt tokens/s on one GB10. Each cell gives the earlier
and current kernel, averaging two process medians in ABBA order.
Each process ran five timed repetitions per length with the same
corpus tokens. Times exclude initial compilation.

| Checkpoint | 160 tokens | 512 tokens | 2,048 tokens |
|---|---:|---:|---:|
| Qwen3.8-27B UD-Q4_K_M | 517 → 525 | 796 → 807 | 856 → 870 |
| Qwen3.8-27B UD-Q3_K_XL | 480 → 489 | 791 → 797 | 854 → 858 |
| MiniCPM5-15B-A2.5B Q4_K_M | 2,493 → 2,535 | 4,521 → 4,549 | 5,752 → 5,819 |
| Llama-3.2-1B-Instruct Q4_K_M | 9,942 → 10,483 | 17,061 → 17,092 | 18,791 → 19,133 |

For each checkpoint the 7,102 prompt hidden rows, logits after seven
chunks and logits for 12 forced steps matched byte for byte. The
first chunk had 128 tokens, followed by 511, 2,048, 2,048, 319,
2,047 and one token.

```sh
target/ci/examples/parity_bench "$MODEL" device=cuda lookup=0 draft=none mtp=0 pp=160,512,2048 tg=0 reps=5
```

## Combining partial int8 prompt tiles

When several blocks compute one prompt tile, the block producing the
final result adds the other blocks' partial sums in order. For 64 and
128 rows, each thread now stores four adjacent accumulators together.
The next block reads them in the same order. This makes both transfers
contiguous. The 256-row tile retains its previous layout because
bundling 128 accumulators per thread increased register spills.
Comparing the work bounds before division also saves two integer
divisions per contributing block in a typical launch. The scratch
size and summation order stay the same.

The short prompts below used two runs per build in ABBA order on
one DGX Spark. Each cell compares the average of two process medians
in prompt tokens/s with seven timed repetitions per length.

| Checkpoint | 64 tokens | 96 tokens | 128 tokens | 160 tokens | 256 tokens |
|---|---:|---:|---:|---:|---:|
| MiniCPM5-15B-A2.5B Q4_K_M | 1,366 → 1,377 | 1,837 → 1,831 | 2,239 → 2,287 | 2,541 → 2,539 | 3,437 → 3,481 |
| Llama-3.2-1B-Instruct Q4_K_M | 6,743 → 6,869 | 8,390 → 8,783 | 10,593 → 11,160 | 11,088 → 10,899 | 15,736 → 15,806 |

Qwen3.8-27B UD-Q4_K_M stayed close to its earlier throughput. With
five repetitions in the same order, 128, 256, 512 and 2,048 tokens
went from 471, 748, 811 and 869 to 476, 757, 813 and 869 tokens/s.

A separate seven-repetition run at 512 and 2,048 tokens gave
4,606 → 4,611 and 5,847 → 5,839 tokens/s on MiniCPM5, and
17,397 → 17,634 and 19,313 → 19,118 on Llama. The clearest gains
were on short prompts. All three checkpoints' hidden rows and logits
matched byte for byte on the 7,102-token comparison above.

```sh
target/ci/examples/parity_bench "$MODEL" device=cuda lookup=0 draft=none mtp=0 pp=64,96,128,160,256 tg=0 reps=7
target/ci/examples/parity_bench "$MODEL" device=cuda lookup=0 draft=none mtp=0 pp=160,512,2048 tg=0 reps=7
```

## Longer prompts with GGUF experts on GB10

With 2,048 hidden channels, a 512-column expert intermediate and at
least 24 assignments per expert on average, the int8 prompt plan
stages four 32-column steps at a time for Q4_K, Q5_K and Q6_K down
projections. This fits two blocks per SM. Each still prefetches a
whole 256-value superblock, and each row keeps the same order of
products and additions.

For separate Q4_K gate and up weights the plan also multiplies
both matrices together and rounds the activated products in the
same launch. It scatters the int8 values and their two scales back
to the original token and slot positions. This requires a single
plane and a whole expert table. The plan keeps separate launches
when an adapter needs the float activations.

On MiniCPM5-15B-A2.5B Q4_K_M the switch is at 240 prompt tokens.
Five passes per round after warm-up gave these median tokens/s
in two rounds run in opposite orders.

| Tokens | Original | Four steps and paired projections |
|---:|---:|---:|
| 512 | 4302.6 / 4309.7 | 4547.4 / 4514.2 |
| 1024 | 5045.8 / 5035.5 | 5408.6 / 5377.3 |
| 1536 | 5273.7 / 5272.1 | 5689.1 / 5654.2 |
| 2048 | 5359.0 / 5338.1 | 5718.0 / 5724.3 |

This model and Qwen4-35B-A3B UD-Q4_K_M matched the original
7,102 hidden rows, seven chunk-end logits, 12 forced steps and
three 48-token greedy traces byte for byte. The CUDA test
`gb10_four_step_experts_match_eight_steps` checks store and add,
SiLU and GELU, and shuffled groups on either side of the 16- and
32-row tile boundaries.

## Combining partial Stream-K tiles

CUDA's half-precision prompt and encoder GEMMs divide work among
blocks. When several blocks own pieces of one tile, the second
kernel adds the pieces in the original block order. It now uses the
offset of each split within its tile to find the contributing blocks,
skips out-of-range outputs early and reads and writes four aligned
outputs together. Unaligned rows and partial output
groups keep scalar accesses.

On a DGX Spark running Cohere Transcribe 2 BF16, two Nsight Systems
profiles each recorded 13,964 launches of `gemmhk_fix`. The mean time
fell from 16.66 to 6.38 µs per launch. In a separate ABBA comparison
with the decoder held fixed, median encoder times changed as follows.

| Recording | Earlier | Current | Warm samples per build |
|---:|---:|---:|---:|
| 24 s | 78.2 ms | 74.0 ms | 10 |
| 150 s | 433.7 ms | 404.2 ms | 6 |
| 321 s | 924.8 ms | 863.8 ms | 6 |

The token sequences and sums of chunk log probabilities matched.
`stream_k_fixes_partial_tiles_in_block_order` checks the bits across
all three tile shapes, including grids with empty blocks, output
padding, and row and column tails.

On native BF16 MiniCPM5-15B-A2.5B, the build preceding this change
and the integrated build produced identical bytes for all 7,102
hidden rows, the logits after each of seven prompt chunks and the
logits of 12 forced steps.

## BF16 lookahead on GB10

The native BF16 prompt GEMM fetches the next 32 input columns while
multiplying the current tile. It holds packed weights and FP32 inputs
in registers until the previous tile leaves shared memory. Each
output still sums its columns in order. On the 128-output tile,
letting the compiler use the register budget of one 256-thread
block per SM mattered. Without that hint the same lookahead slowed
that tile down.

Two warm Nsight Systems profiles of Nano at 4096 tokens measured
1600 to 1502 ms for 1072 launches of the 128-output tile and 58.8
to 50.9 ms for 192 launches of the 64-output tile. At 16384 tokens
Nano ran at 523.6 / 543.4 tokens/s before and 544.4 / 540.2 after,
in opposite orders with separate kernel caches warmed by 1024-token
prompts. The difference is smaller than the variation between controls.
The hidden rows, selected positions and logits at 4096 and 16384
tokens matched byte for byte, including all 3145728 logits of
each 12-step replay.

## Narrow Q8_0 projections in Qwen4

Two projections of the hyper-connections have 8192 input columns
and just 260 output rows between them. The earlier 33 blocks per
grid row left some of GB10's 48 SMs idle. At up to eight sessions,
each block now takes two output rows and up to four tokens. This
gives 130 blocks per grid row, even for a single session.

Nsight Systems measured 1760 launches per batch size in a 20-step
corpus profile with two warmup steps. Mean kernel times went from
17.2 to 15.0 μs at one session and 21.1 to 20.0 μs at eight. At
16 sessions this would have raised the time from 41.2 to 43.7 μs,
so larger batches keep the two-token sweep. Single-session generation
went from 55.9 / 55.5 to 56.1 / 56.3 tokens/s in two rounds in opposite
orders, each the median of five 128-token runs.

The Qwen4 hidden rows, logits and greedy traces above matched.
All 1040 tokens after 137-token corpus prompts and 290 tokens
starting at position 2046 matched the solo logits.

## Mixing Qwen4's four streams on GB10

On prompts of at least 256 tokens the single-plane integer plan can
project 256 channels into 8,192 Q8_0 gates and immediately use them to
mix the four streams. This saves writing and reading 32 KiB of gates
per token per mixer. Each 64-token block preserves the order of the
Stream-K partial sums of the original projection. The separate path
handles intervening LoRA updates, incompatible tiles and
`OXINFER_CUDA_EPI_Q8=0`.

Qwen4-35B-A3B UD-Q4_K_M prompt tokens/s from `parity_bench`, medians of
seven warm passes per round, with the two rounds in opposite orders.

| Prompt tokens | Separate projection and mix | Fused |
|---:|---:|---:|
| 256 | 1522.7 / 1511.3 | 1560.8 / 1557.0 |
| 512 | 2104.3 / 2102.9 | 2140.9 / 2134.2 |
| 1024 | 2500.9 / 2496.5 | 2578.9 / 2570.1 |
| 2048 | 2775.1 / 2771.0 | 2912.9 / 2901.8 |

The 7,102 hidden rows, seven chunk-end logits and 12 forced steps above
matched byte for byte. So did the 48-token greedy traces including the
top 20 log probabilities after prompts of 512 and 2,100 tokens.

Prefetching activations and weights two blocks ahead on the wide Q8_0
projections improved the 2,048-token medians again, from 2,915 / 2,887
to 2,969 / 2,965 tokens/s in the same comparison. At 512 tokens the
gain was smaller, from 2,137 / 2,131 to 2,149 / 2,143 tokens/s. In a
separate three-pass profile the 764 Q8_0 launches at 2,048 tokens took
532 ms in place of 576 ms. The row, logit and greedy checks still
matched byte for byte.

## Grouped IQ experts on GB10

For the 64 × 128 mapped half-precision GEMM tile, two threads per
output row unpack two consecutive 32-value IQ blocks into shared
memory together. The matvec decoder supplies signed grid entries and
local scales. The integer product fits exactly in FP16, so the final
multiply by the stored scale keeps the single rounding of the original
FP32 unpack. The identity and sum projections agree exactly for IQ1_S,
IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S.

Qwen4-35B-A3B GSQ-RCO IQ2_S prompt tokens/s, medians of five warm
passes per round in opposite orders.

| Prompt tokens | Single blocks | Paired blocks |
|---:|---:|---:|
| 160 | 890.4 / 866.8 | 1125.1 / 1123.6 |
| 512 | 1739.4 / 1694.6 | 2088.5 / 2096.8 |
| 2048 | 2438.0 / 2404.5 | 2765.6 / 2780.4 |

The same 7,102-row comparison and both 48-token traces above matched
byte for byte on this checkpoint.

## Runtime LoRA and native Q4 on GB10

A live adapter can now stay in the CUDA prompt plan with native Q4
or Q8 weights. The plan checks that every operation can process all rows
of a step together. That check used to miss the two LoRA operations
and send the prompt through the host path.

On a DGX Spark the down projection reuses each group of eight rank
components across eight prompt rows. The up projection reuses each
coefficient across the same number of rows. Both keep the original order
of sums, including the optional gate and per-adapter strengths. This
applies to ranks divisible by eight, up to 256. Projections of width
4,096 and above use tiles from 32 tokens. Widths of 1,024 to 4,095
use them from 128 tokens. The tiled down projection also requires a whole
number of 1,024-element chunks.

The first table gives prompt tokens/s from `parity_bench` on Qwen3.5-9B BF16
with the rank-32 Ajax adapter. Each entry gives the medians of five
warm passes per round, run in opposite orders with
`device=cuda lookup=0 draft=none mtp=0`.

| Prompt tokens | Row kernels | Tiled LoRA |
|---:|---:|---:|
| 128 | 773 / 737 | 873 / 883 |
| 511 | 1,248 / 1,157 | 1,609 / 1,605 |
| 2,048 | 1,324 / 1,282 | 1,727 / 1,708 |

The native Q4 GEMM also fetches the next block's half scale and codes
before the current matrix multiply. Each signed nibble is exact in FP16,
so multiplying pairs of them by the scale gives the same single rounding
as multiplying in FP32 and converting to FP16. The next table uses
`pewdsiepie/Ajax-9B-GPTQ-Int4` with its bundled adapter, again with
five warm passes per round. Decode over 20 tokens stayed at 23.7 to
24.2 tokens/s.

| Prompt tokens | Former host fallback | CUDA plan with paired Q4 |
|---:|---:|---:|
| 128 | 315 / 298 | 1,068 / 1,052 |
| 512 | 478 / 459 | 1,870 / 1,787 |
| 2,048 | 497 / 472 | 2,016 / 1,974 |

In a separate comparison on CUDA, changing only the Q4 unpack raised
512-token throughput from 1,827 / 1,817 to 1,910 / 1,901 tokens/s and
2,048-token throughput from 1,964 / 1,950 to 2,049 / 2,036 tokens/s.

Both the BF16 LoRA tiling and the Q4 unpack change reproduced all 7,102
hidden rows, seven chunk-end logit vectors and 12 forced steps byte for
byte. Moving the GPTQ prompt from the host to the GPU changed rounding.
All 19 greedy choices matched, with a maximum KL divergence of 1.11e-5.

On the same model, unpacking the 133 GPTQ matrices took 141–154 ms
with 12 CPU threads and warm files, down from 742–773 ms. Each worker
checks and converts the scales while it repacks its share of the codes.
The expanded weights matched an independent decoding of all 4,991,221,760
codes and 38,993,920 group scales. Unquantized projections stay in BF16.
With the adapter and CUDA enabled, warm `Engine::load` time for the
whole checkpoint fell from 1.89 / 1.86 s to 0.86 / 0.86 s.

## Prefetching native Q8 scales on GB10

The 512 × 64 tile can also fetch the next block of signed Q8 codes
and its FP32 scale before the matrix multiply. It keeps the scale and
the product in FP32 until the tile is rounded to FP16. Smaller tiles
keep their existing load order. Holding the extra bytes in registers
on those tiles slowed 128-token prompts from 1,187 to 940 tokens/s
and 256-token prompts from 1,784 to 1,594 tokens/s in a trial.

The table compares the two prefetch changes separately on Qwen3.5-9B
with no adapter. The original BF16 checkpoint was quantized at load
with `quant=q4` or `quant=q8`. Each entry gives two medians of five
warm prompt passes in tokens/s, with the run order reversed in the
second round.

| Quantization | Tokens | Original unpack | Prefetched codes and scales |
|---|---:|---:|---:|
| Q4 | 512 | 2,259 / 2,179 | 2,349 / 2,358 |
| Q4 | 2,048 | 2,454 / 2,379 | 2,520 / 2,531 |
| Q8 | 512 | 2,079 / 2,053 | 2,093 / 2,074 |
| Q8 | 2,048 | 2,218 / 2,183 | 2,261 / 2,228 |

For Q8, all 7,102 hidden rows and 19 logit vectors matched byte for
byte. The identity test covers both Q4 and Q8 on the 512 × 64 tile
and all three smaller tile shapes, including partial output tiles.

## Shorter strips for Qwen4 routed pairs

On GB10, groups of six to 32 sessions run gate and up projections in
strips of 16 output rows per token. Each warp handles 32 input
blocks per iteration. For Q5_K, fixing the projection sizes and
plane count during compilation also helped. Q4_K and IQ4_XS keep
these parameters at run time.

In the 20-step corpus profile above, the 880 launches of these pairs
at eight sessions took 235.5 ms in place of 247.5 ms. At 16 sessions
they took 361.6 ms in place of 379.8 ms.

For 72 timed steps in opposite orders, eight sessions went from
192.4 / 193.0 to 195.4 / 195.3 tokens/s and 16 went from 244.3 / 245.2
to 248.2 / 249.4. Above eight sessions this comparison also includes
the return to the earlier Q8_0 sweep described above.

The 1040 corpus tokens, 290 longer-context tokens and Qwen4 traces
above matched again. Disabling the weight sweeps with
`OXINFER_CUDA_MVQT=0` gave the same logits as solo steps on all
273 tokens checked.

## Three-plane Qwen4 projections with mixed GGUF formats

On GB10, Q4_K, Q5_K and IQ4_XS can now use tensor cores for the
three int8 planes of a decode row. The same weight tile feeds up to
32 sessions. The kernel adds the three dots of each 32-value block
before adding the result to that lane's sum. Both single and joined
projections keep the solo order of additions.

The default starts at six sessions. The input width must be a multiple
of 1,024 from 1,024 to 8,192, with 16-byte aligned weight rows.
Gate/up pairs keep their earlier sweep. `OXINFER_CUDA_PLANES_MMA=0`
disables tensor-core plane sweeps, including those for Q8_0.

Qwen4-35B-A3B GSQ-RCO IQ2_S aggregate tokens/s on a DGX Spark.
Each run used 137-token prompts from different offsets in
`tools/bench/corpus.txt`, two warmup steps and 40 timed steps.
The second round reversed both build order and session counts.
The earlier build already used the Q8_0 tensor-core sweeps.

| Sessions | Earlier | Mixed-format sweeps |
|---:|---:|---:|
| 1 | 73.4 / 77.2 | 76.8 / 77.0 |
| 4 | 156.3 / 168.2 | 166.3 / 168.1 |
| 6 | 176.1 / 185.9 | 210.0 / 210.5 |
| 8 | 186.8 / 201.1 | 238.1 / 238.8 |
| 9 | 183.2 / 196.8 | 234.2 / 233.2 |
| 12 | 199.6 / 211.3 | 252.0 / 249.9 |
| 16 | 211.0 / 222.7 | 269.9 / 270.3 |
| 17 | 199.7 / 213.9 | 263.8 / 263.2 |
| 24 | 204.5 / 229.3 | 284.6 / 284.4 |
| 32 | 210.6 / 233.2 | 300.3 / 299.9 |

Batched logits matched the solo steps at all 745 positions after
the corpus prompts. All 344 positions starting at 2,046 also matched,
as did 344 with tensor-core plane sweeps off.

## Low-bit Qwen4 experts on GB10

Qwen4's three-plane expert path can share gate and up projection
weights across sessions for IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S and
IQ3_S. The grid groups 16 output rows across sessions and starts at
six requests. For IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S the down
projection can also sum eight slots in one block. Both paths require
a hidden size of 2,048 and expert width of 512.

These are aggregate tokens/s for Qwen4-35B-A3B GSQ-RCO IQ2_S.
The earlier build already includes the mixed-format sweeps above.
Each run used 137-token prompts at different offsets in
`tools/bench/corpus.txt`, two warmup steps and 56 timed steps. The
second run reversed the build order and session counts. This repeats
a comparison with a noisy baseline, which ranged from 251.9 to 293.4
tokens/s at 32 sessions.

| Sessions | Earlier | With low-bit experts |
|---:|---:|---:|
| 1 | 76.4 / 76.6 | 77.2 / 77.0 |
| 4 | 163.2 / 162.0 | 166.2 / 165.1 |
| 6 | 206.4 / 206.8 | 214.6 / 212.9 |
| 8 | 233.9 / 234.5 | 246.1 / 246.1 |
| 9 | 229.2 / 229.6 | 242.1 / 242.1 |
| 12 | 245.8 / 246.1 | 263.1 / 264.1 |
| 16 | 265.2 / 266.1 | 286.8 / 288.9 |
| 24 | 277.8 / 279.1 | 305.3 / 305.8 |
| 32 | 295.3 / 294.4 | 323.3 / 324.2 |

The batched logits matched solo steps at 966 positions with GSQ-RCO
IQ2_S, including a 33-session split, and at 248 positions with
UD-Q4_K_M. Separate tests compare the raw gate and up results, their
activated products and the weighted down sums against the general
kernels on generated matrices of each supported type.

For prompts, the grouped FP16 kernel for these IQ experts can skip
the second set of 32 rows when at most 32 tokens selected the expert.
All warps still stage weights for the tile. On the same Qwen4 GGUF,
`parity_bench` gave the following median prompt tokens/s over five
passes after warming each length. The second run reversed build order
and prompt lengths.

| Tokens | Earlier | With empty rows skipped |
|---:|---:|---:|
| 64 | 538.6 / 539.8 | 545.4 / 548.9 |
| 137 | 1029.4 / 1031.5 | 1041.2 / 1047.3 |
| 256 | 1565.2 / 1558.7 | 1578.0 / 1597.2 |
| 512 | 2138.8 / 2125.6 | 2136.8 / 2156.3 |
| 1024 | 2525.6 / 2518.1 | 2518.1 / 2520.0 |
| 2048 | 2809.9 / 2821.4 | 2808.0 / 2835.3 |

The gain was 1.3–1.6% for 64 to 256 tokens on average. The changes
at 1,024 and 2,048 tokens were within 0.3%. All 7,102 hidden rows
in a separate check matched bit for bit, as did logits at the seven
chunk boundaries and after 12 more decode steps.

## Single-plane Q8_0 and half tiles on GB10

For 17 to 32 sessions a single-plane Q8_0 projection can use the
same 16-output tensor-core tile as Q4_K, Q5_K and IQ4_XS. All four
32-session kernels now handle an extra 512 columns after the full tiles
of 1,024. They skip the unused weight copies and dot products in that
last tile. Kinds with other widths and unaligned weight rows keep the
shorter sweeps.

Llama-3.2-1B-Instruct Q8_0 aggregate tokens/s after 137-token corpus
prompts, two warmup steps and 96 timed steps. The second round reversed
the build order and session counts. The first round also had slower
steps at 9 to 16 sessions, which use the existing kernels. Repeating
the comparison for 192 steps at 8, 9, 12, 15 and 16 sessions gave
averages within 1% at each width.

| Sessions | Earlier | With 32-session Q8_0 |
|---:|---:|---:|
| 1 | 176.6 / 176.5 | 176.3 / 176.5 |
| 8 | 1154.1 / 1167.0 | 1164.9 / 1166.3 |
| 16 | 1834.8 / 1821.7 | 1674.8 / 1847.2 |
| 17 | 1248.8 / 1242.0 | 2099.5 / 2279.6 |
| 20 | 1420.9 / 1413.9 | 2608.7 / 2598.6 |
| 24 | 1597.2 / 1590.1 | 2953.9 / 2957.1 |
| 31 | 1812.6 / 1795.3 | 3504.6 / 3510.9 |
| 32 | 1838.2 / 1822.0 | 3574.9 / 3571.4 |
| 33 | 1519.6 / 1507.8 | 2005.7 / 2033.7 |
| 48 | 1832.5 / 1827.9 | 2941.1 / 2943.5 |
| 65 | 1514.2 / 1642.9 | 2748.7 / 2701.9 |

Solo and batched logits matched at 1,842 positions including the splits
at 33, 48 and 65 sessions, and at 524 with `OXINFER_CUDA_MVQT=0`.

### Three-group sweeps and aligned inputs

On GB10 a three-group sweep handles 17–24 sessions. Each group
covers eight rows. A matrix with a multiple of 1,024 input columns
uses a 32-session kernel without the 512-column tail check.

The table shows Qwen3.8-27B UD-Q4_K_M aggregate tokens/s after
137-token corpus prompts, two warmup steps and 28 timed steps.
The second run reversed the order of builds and session counts.
The first build predates the half tiles above.

| Sessions | Before half tiles | With separate tiles |
|---:|---:|---:|
| 16 | 140.8 / 144.2 | 145.0 / 144.6 |
| 17 | 131.0 / 132.7 | 137.9 / 137.6 |
| 24 | 158.8 / 163.8 | 171.0 / 170.8 |
| 25 | 166.2 / 167.7 | 167.7 / 167.6 |
| 32 | 168.0 / 185.9 | 160.0 / 187.4 |

Against the earlier half-tile kernel, 24 sessions went from
156.4 / 159.3 to 170.8 / 170.6. The two 32-session runs disagreed
(176.3 / 181.0 to 185.8 / 158.5). Repeating with 64 timed steps
at 24, 25 and 32 sessions gave the following results.

| Sessions | Earlier half tiles | With separate tiles |
|---:|---:|---:|
| 24 | 157.3 / 160.3 | 170.8 / 169.0 |
| 25 | 161.5 / 163.6 | 168.2 / 166.3 |
| 32 | 177.5 / 165.8 | 187.6 / 185.5 |

Across the five session counts in the first table, batched logits
matched solo steps at 456 positions with Qwen3.8 and 570 with
Llama-3.2-1B-Instruct Q8_0.

## Host cache growth during batched CUDA decode

When at least four layer caches fill on the same step, the caller
can allocate the next buffers and let the CPU pool copy independent
layers. It uses this path for one-token appends with at least four
decode threads and less than 4 MiB per key or value buffer. Batches
of up to eight layers bound live copies of the old data at 64 MiB.
Larger caches keep their usual growth path. Allocation and release
stay on the caller's thread. Allocating on the workers left room
stranded in separate allocator arenas and increased peak RSS.

A DGX Spark decoded 32 Llama-3.2-1B-Instruct Q8_0 sessions from
different offsets in the benchmark corpus. The 217-token prompts
used two warmup steps and 50 timed steps. The 441-token prompts
used two warmup steps and 82 timed steps. The table gives the
full duration of the step that appended the 257th or 513th token
and the peak process RSS from `/usr/bin/time`. The second run
reverses build order. These runs used `rows_bench` with the CLI's
allocator and per-step timing, and `OXINFER_CUDA_DECODE_TRACE=1`.

| Appended token | Earlier ms | Parallel ms | Earlier MiB | Parallel MiB |
|---:|---:|---:|---:|---:|
| 257 | 157.9 / 148.3 | 79.2 / 76.7 | 2299.7 / 2300.1 | 2296.2 / 2296.1 |
| 513 | 206.1 / 201.2 | 129.1 / 125.1 | 2888.4 / 2888.2 | 2886.1 / 2887.5 |

Median step time across each run was 9.1–9.3 ms at the shorter
prompt and 10.7–10.9 ms at the longer one. Most steps only appended
a row to existing buffers. The latency gain came at the two capacity
boundaries. An allocator able to grow the buffers in place can avoid
those copies altogether.

With eight sessions, 880-token prompts and 152 timed steps, the
step appending token 1,025 took 81.2 / 82.0 ms before and 59.5 /
59.8 ms after. The median across those runs stayed between 8.2
and 8.3 ms. A single session saw no material change.

Batched logits matched the solo logits at all 2,436 checked positions
across 2, 8, 16 and 32 sessions, including the growth step. A unit
test covers mixed FP32, FP16 and Q8 caches at a partial final block.

## Glimmer with independent Q8_0 or Q4_K rows

On GB10, resident Glimmer GGUFs with unquantized MLP inputs and a
single int8 plane can use up to 32 independent rows for Q8_0 and Q4_K.
The smaller plans remain available if the wider plan cannot run.
Speculative verification still takes at most 16 tokens.

The following rates are for **generated weights**. The fixture uses
`glimmer::tiny::tiny_config` with one full-attention layer, width 6,656,
an MLP width of 19,968, 32 query heads and eight KV heads of 128, and
a 32,768-token vocabulary. `write_tiny_gguf_as` quantized all matrices to
the indicated kind. The small vocabulary and single layer make these
rates specific to the fixture. A full Glimmer checkpoint was unavailable.

Each cell gives aggregate tokens/s in two rounds in opposite orders.
`glimmer_check --rows` uses the median of 72 timed steps after two
warmup steps and 137-token prompts. `--check-rows` matched the solo
logits at all 1,456 positions across both formats.

| GGUF | Sessions | Earlier | Wider plans |
|---|---:|---:|---:|
| Q8_0 | 9 | 1296.6 / 1298.9 | 2524.2 / 2449.7 |
| Q8_0 | 16 | 2124.3 / 2161.9 | 3939.9 / 3922.0 |
| Q8_0 | 17 | 1584.1 / 1586.7 | 4034.5 / 4019.3 |
| Q8_0 | 24 | 2141.7 / 2177.5 | 5418.6 / 5396.8 |
| Q8_0 | 32 | 2133.0 / 2162.1 | 6872.2 / 6825.0 |
| Q8_0 | 33 | 1793.3 / 1846.7 | 3979.0 / 3967.7 |
| Q4_K | 9 | 3807.8 / 3818.1 | 3816.7 / 3807.0 |
| Q4_K | 16 | 4741.0 / 4763.9 | 4775.0 / 4749.3 |
| Q4_K | 17 | 3770.9 / 3778.5 | 5845.0 / 5832.1 |
| Q4_K | 24 | 4332.8 / 4354.1 | 7288.4 / 7309.3 |
| Q4_K | 32 | 4745.5 / 4731.6 | 8677.1 / 8786.7 |
| Q4_K | 33 | 4184.2 / 4153.0 | 5193.6 / 5273.3 |

Repeating the generated-weight check with the three-group sweep
above raised the 24-session Q4_K rates from 7246.5 / 7240.7 to
8138.0 / 8109.7 and Q8_0 from 4973.8 / 5227.1 to 5308.7 / 5263.5.
At 32 sessions the changes were within 1% for both formats. All
1,456 checked positions again matched solo logits.

## Single-token MXFP4 experts

For Nano's native packed 768- and 4096-input projections on GB10, a
warp still computes two rows in the same order. Unrolling four input
groups per iteration lets the compiler fetch more packed weights ahead
of the products. The same 5,432 single-token expert launches took
637.9 ms before and 596.4 ms after in two Nsight Systems profiles.

After a 1,024-token prompt the two 96-token runs in each build gave
19.6 / 19.6 and 19.7 / 19.8 tokens/s in opposite orders. All 25,165,824
logits matched on replay in each run. The prompt hidden rows, logged
indexer positions and logits also matched across builds at both 1,024
and 4,096 tokens.

## Short Mistral 5 groups

GB10 can score the indexer from two query rows and compute selected
attention from eight. These paths require direct reads of host pages.
The indexer still requires 4,194,304 products by default. A single
step uses the CPU, as does a dense prefix shorter than 32 rows.

The table times Nano's hidden rows after a checkpoint at 16,384 tokens.
Each entry gives two runs in opposite orders, with one warm-up and
11 timed passes of the same suffix per run. The CPU column turns off
device scoring and attention with `OXINFER_MISTRAL5_DEVICE_INDEX=0`
and `OXINFER_MISTRAL5_DEVICE_ATTN=0`. Both columns use the same build.

| Suffix rows | CPU median (ms) | GB10 median (ms) |
|---:|---:|---:|
| 2 | 62.5 / 61.6 | 60.2 / 60.5 |
| 4 | 85.0 / 85.7 | 80.1 / 80.1 |
| 8 | 139.5 / 131.1 | 122.2 / 121.7 |
| 16 | 229.1 / 229.4 | 193.1 / 192.8 |
| 31 | 376.4 / 376.1 | 318.6 / 320.7 |

All hidden rows, the final token's selected positions at every attention
layer and its entire logit vector matched byte for byte, including the
one- and 32-row controls. The checks also passed at 4,096 tokens.

## Direct BF16 inputs

For complete 64-row tiles with aligned inputs and outputs, GB10 reads
the activations directly from host pages when all weights are BF16.
The same synchronization that protects the output buffers also keeps
the input alive. An unaligned input still uses staging. Padding, mixed
weights and the host-page switch retain their previous behavior.

On Nano at 4,096 tokens, copy-in time fell from 215.5 / 218.4 ms to
35.6 / 35.3 ms. The GPU spent longer on the products themselves. Adding
all three reported CUDA stages gave 1,878 / 1,932 ms before and
1,854 / 1,801 ms after. Whole-prompt throughput rose slightly from
531.6 / 535.2 to 535.3 / 539.0 tokens/s. At 8,192 tokens the same CUDA
total fell from 3,779 / 3,786 to 3,634 / 3,625 ms, while whole-prompt
rates varied from 569.2 / 567.9 to 580.3 / 554.5 tokens/s. The 1,535-,
4,096- and 8,192-token runs matched every saved hidden row, selection
and logit across builds.

## Native BF16 routed experts

GB10 can reuse BF16 expert weights in L2 across sessions. For 2,048
inputs, 512 intermediate values and 8 or 16 selected experts, the gate
and up projections visit 16 outputs at a time across sessions. The down
projection visits 64 and unrolls four slots at a time. Each lane still
adds its weighted products in slot order before the warp reduction.
Expert LoRA updates keep the separate launches.

MiniCPM5-15B-A2.5B in BF16 ran 64 timed steps after 137-token corpus
prompts. Both builds warmed up first. Each cell gives aggregate tokens/s
in two rounds run in opposite orders.

| Sessions | Separate launches | Tiled experts |
|---:|---:|---:|
| 1 | 42.1 / 43.4 | 44.0 / 43.9 |
| 2 | 55.3 / 55.5 | 61.5 / 61.4 |
| 3 | 60.6 / 61.4 | 74.8 / 74.7 |
| 4 | 63.9 / 65.0 | 85.2 / 85.2 |
| 6 | 68.1 / 69.2 | 103.0 / 103.1 |
| 8 | 69.7 / 71.7 | 119.9 / 119.9 |

All 900 batched positions matched the solo logits exactly. The same
7,102 hidden rows, seven chunk-end logits, 12 forced steps and three
48-step greedy traces matched the previous build. The CUDA test checks
both slot counts, padded strides, 8- and 16-byte weight alignment and
addition to an existing output.

```sh
OXINFER_ROWS_CORPUS=tools/bench/corpus.txt target/ci/examples/rows_bench "$MODEL" 64 1,2,3,4,6,8
ROWS_CHECK=1 OXINFER_ROWS_CORPUS=tools/bench/corpus.txt target/ci/examples/rows_bench "$MODEL" 10 2,3,4,5,6,7,8,9,15,16
```

Qwen3.6-35B-A3B in BF16 also matched those output checks. Over 48
timed steps with eight sessions, aggregate throughput rose from
75.9 / 74.7 to 95.0 / 95.9 tokens/s. Four sessions went from
64.8 / 63.3 to 73.2 / 70.7 tokens/s.

For longer prompts, native BF16 experts of this shape use the existing
128-row grouped GEMM when the number of assignments per expert averages
at least 96. The 64-row tile still handles shorter steps. On MiniCPM5
this changes the tile at 960 prompt tokens. Over five passes per build
in each order, median prompt throughput rose from 3,479 / 3,456 to
3,536 / 3,561 tokens/s at 1,024 tokens, and from 4,150 / 4,106 to
4,369 / 4,371 at 2,048 tokens. The 959-, 960- and 961-token traces
matched the smaller tile, as did the 7,102-row comparison.

## Lossless BF16 weight compression

[DFloat11](https://arxiv.org/abs/2504.11651)
codes the exponent separately from the sign and fraction. Its name
describes a typical average size. The original BF16 bits, including
signed zeros and NaN payloads, survive the round trip.

| `OXINFER_CUDA_DFLOAT11` | Device storage |
|---|---|
| `auto` or unset | Try selected BF16 projections to avoid a CPU/GPU split on discrete CUDA cards. |
| `0` | Keep the original weights. |
| `1` | Request compression for every eligible BF16 upload, even if the original fits. |

Automatic selection uses the dense Qwen (including Llama) and Gemma split
planners. It requires resident weights and measured step and prompt plans.
It skips one-shot CLI replies capped at 64 tokens or fewer and logit dumps.
The cutoff estimates the work needed to recover the initial encoding cost.
It does not limit a reusable server, engine or chat. An explicit layer count
overrides automatic selection. The normal split policy still uses total
card capacity. For a shared GPU, [`OXINFER_GPU_SPLIT=free`](performance.md#using-the-available-memory-on-a-shared-cuda-card-december-30)
bases the decision on available memory.

The planner counts weights, KV cache, plan buffers and a reserve, crediting
weights already on the device. It skips a trial if even a one-third saving
would be insufficient. It tries large matrices first and defers the second
member of each pair to reduce peak workspace. The planner checks the actual
compressed byte counts and remaining free memory before committing the
uploads. A failed trial releases its temporary allocations and leaves the
original split available. Later allocations can still fail if other work
takes the memory.

The device holds one compressed copy of each eligible matrix. A CUDA
kernel reconstructs it before each projection with integer operations.
The regular BF16 matvec and GEMM kernels consume the result, so the
same reduction order and precision settings apply. Each plan reuses
its own space for one matrix or a fused gate/up pair. A prompt chunk
or a batch of sessions pays for one reconstruction per projection.
Generating one token at a time pays that cost at every step.

The encoder runs on the host. This option leaves the checkpoint and
host weights unchanged. It applies to matrices of 262,144 to
33,554,432 elements, with input widths divisible by 32 and fewer than
65,536 output rows. This keeps large vocabulary heads native and
bounds the plan workspace at 128 MiB. Routed expert tables, GGUF and
quantized matrices retain their storage. If the kernel is unavailable
or compression gives no saving, upload uses the usual BF16 path.

```sh
cargo build --profile ci --example parity_bench
OXINFER_GPU_PLAN_DEBUG=1 OXINFER_CUDA_DFLOAT11=1 target/ci/examples/parity_bench \
    "$MODEL" pp=512 tg=16 reps=1 device=cuda lookup=0 draft=none mtp=0
```

With plan debugging on, the `DFloat11` line reports the original and
compressed sizes of the distinct matrices in each plan and the bytes
of workspace in its arena. The model shares the compressed allocations
between plans. Step, prompt and verification plans each count one workspace,
independent of how many rows they process. Disable plan
debugging for throughput measurements, as it synchronizes each launch.

On Qwen3-0.6B, 196 matrices occupied 572.1 MiB instead of 840 MiB.
The decode and 1,024-token prompt plans each used another 12 MiB,
saving 243.9 MiB across those allocations. All 7,102 hidden rows,
the seven chunk-end logits, 12 forced steps and three 48-step greedy
traces matched native BF16 byte for byte. All 900 batched token
positions matched individual steps with zero maximum logit difference.
Qwen3.5-0.8B passed the same checks. Its 150 eligible matrices took
646.1 MiB, down from 948 MiB, with two 14 MiB workspaces for a net
saving of 273.9 MiB.

On an RTX 5080, caching prefix and boundary lookups in shared memory and
prefetching sign and fraction bytes improved throughput with DFloat11
forced on. These are tokens/s from two runs in opposite orders, each the
median of five warm passes. Both builds used the same BF16 math kernels.

| Model | Workload | Original decoder | Updated decoder |
|---|---|---:|---:|
| Qwen3-0.6B | 128-token prompt | 13224 / 13214 | 14644 / 14569 |
| Qwen3-0.6B | 96 generated tokens | 259.1 / 259.2 | 319.1 / 325.6 |
| Qwen3.5-0.8B | 128-token prompt | 10550 / 10219 | 11547 / 11399 |
| Qwen3.5-0.8B | 96 generated tokens | 261.4 / 254.2 | 324.7 / 325.9 |

On a DGX Spark the original decoder reduced throughput relative to BF16.
These are tokens/s from two warm runs in opposite orders, each the
median of three passes with `pp=160,512,2048 tg=64 reps=3`.

| Model | Workload | BF16 | DFloat11 |
|---|---|---:|---:|
| Qwen3-0.6B | 2048-token prompt | 16929 / 17213 | 14784 / 14456 |
| Qwen3-0.6B | 64 generated tokens | 168.8 / 168.8 | 115.7 / 114.8 |
| Qwen3.5-0.8B | 2048-token prompt | 13652 / 13598 | 11866 / 11911 |
| Qwen3.5-0.8B | 64 generated tokens | 134.6 / 133.9 | 90.3 / 91.1 |

Repeating the comparison on a DGX Spark with the updated decoder showed
why automatic compression skips integrated CUDA devices. On Qwen3.5-0.8B,
the updated kernel raised generation from 90.6 / 90.7 to 99.8 / 100.1
tokens/s with compression enabled, while native BF16 reached 134.6 / 135.9.
Both compressed runs matched the native hidden rows, logits and greedy
traces. See [DFloat11 under memory pressure](dfloat11.md#when-compression-avoids-a-split)
for a comparison on a discrete GPU.

## Dense BF16 batches on GB10

A warp can now apply a native BF16 matrix to as many as 32
sessions at once. Each block stages 256 columns of inputs in shared
memory. The warp reads one weight chunk per output row and reuses it
for each session. A butterfly sums several outputs together, keeping
the order of additions used by one-token steps.

Dense Qwen-family plans on GB10 use up to 32 sessions when most gate
projections can use these tiles. Widths that leave a partial input
tile keep the standard kernels. The BF16 module loads on the first
multi-token plan that needs it.

The table gives aggregate decode tokens/s on one DGX Spark with native
Qwen3.5 weights. Both runs used two warmup steps and 137-token prompts
from different offsets in the same corpus. The second run reversed
the build and session-count order. The 0.8B model ran 84 timed steps
per batch size and the 9B model ran 36.

| Qwen3.5 | Sessions | Earlier kernels | Tiled kernels |
|---|---:|---:|---:|
| 0.8B | 2 | 255.6 / 258.7 | 266.4 / 267.4 |
| 0.8B | 4 | 456.2 / 458.2 | 495.1 / 493.3 |
| 0.8B | 8 | 747.2 / 750.3 | 871.8 / 868.4 |
| 0.8B | 9 | 500.3 / 505.2 | 939.3 / 931.8 |
| 0.8B | 16 | 744.2 / 748.8 | 1360.5 / 1343.9 |
| 0.8B | 17 | 592.3 / 593.2 | 1294.5 / 1287.0 |
| 0.8B | 24 | 742.3 / 751.3 | 1614.5 / 1613.1 |
| 0.8B | 32 | 744.3 / 748.9 | 1909.2 / 1898.8 |
| 9B | 2 | 28.6 / 29.4 | 30.1 / 30.0 |
| 9B | 4 | 53.7 / 55.9 | 58.3 / 58.9 |
| 9B | 8 | 99.9 / 101.5 | 112.5 / 112.6 |
| 9B | 9 | 60.0 / 62.0 | 121.4 / 123.4 |
| 9B | 16 | 98.6 / 101.7 | 200.2 / 205.4 |
| 9B | 17 | 72.9 / 76.0 | 191.1 / 196.1 |
| 9B | 24 | 97.3 / 101.8 | 237.8 / 262.6 |
| 9B | 32 | 97.5 / 101.5 | 323.1 / 329.3 |

```sh
cargo build --profile ci --example rows_bench
export OXINFER_ROWS_CORPUS=tools/bench/corpus.txt
target/ci/examples/rows_bench "$MODEL" 84 2,4,8,9,16,17,24,32
ROWS_CHECK=1 target/ci/examples/rows_bench "$MODEL" 8 2,3,4,5,8,9,16,17,24,31,32
```

The check compared the batched logits with independent one-token
steps at 11 batch sizes. With eight timed steps on 0.8B and four
on 9B, it covered 1,510 token positions
on 0.8B and 906 on 9B, including warmups. Maximum logit
difference and mean KL divergence were zero.

## Native Q8 batches on GB10

For native Q8, a tile spans 512 input columns and up to 16 sessions.
The GPU reuses each weight chunk and its scale across the sessions.
The Q8 kernels load on first use. Dense Qwen-family plans can group
16 sessions when most gate projections qualify. Wider batches split
across multiple plans.

These are aggregate decode tokens/s on a DGX Spark. Both builds
quantized the original Qwen3.5 checkpoints to Q8 at load time.
Each session started with 137 corpus tokens. After two warmup steps,
we timed 64 steps for 0.8B and 24 for 9B. The second run reversed
the order of builds and batch sizes.

| Qwen3.5 | Sessions | Earlier kernels | Tiled kernels |
|---|---:|---:|---:|
| 0.8B | 2 | 398.6 / 391.9 | 420.1 / 423.8 |
| 0.8B | 4 | 669.4 / 666.2 | 752.4 / 748.9 |
| 0.8B | 8 | 934.9 / 940.0 | 1252.8 / 1252.5 |
| 0.8B | 9 | 721.0 / 717.8 | 1275.9 / 1283.4 |
| 0.8B | 16 | 950.5 / 938.8 | 1722.5 / 1721.4 |
| 0.8B | 24 | 945.7 / 933.6 | 1518.9 / 1499.7 |
| 0.8B | 32 | 952.9 / 934.6 | 1738.1 / 1710.3 |
| 9B | 2 | 47.3 / 48.1 | 50.4 / 50.3 |
| 9B | 4 | 88.6 / 90.6 | 95.9 / 96.3 |
| 9B | 8 | 149.0 / 154.6 | 180.0 / 178.2 |
| 9B | 9 | 97.0 / 100.2 | 189.9 / 189.6 |
| 9B | 16 | 145.3 / 155.3 | 292.7 / 293.8 |
| 9B | 24 | 151.2 / 155.0 | 238.8 / 239.2 |
| 9B | 32 | 150.1 / 155.9 | 293.0 / 294.4 |

The check compared the batched logits with independent one-token
steps at 10 batch sizes. With six timed steps on 0.8B and four
on 9B, it covered 728 token positions
on 0.8B and 546 on 9B, including warmups. Maximum logit
difference and mean KL divergence were zero.

```sh
export OXINFER_ROWS_CORPUS=tools/bench/corpus.txt OXINFER_ROWS_QUANT=q8
target/ci/examples/rows_bench "$MODEL" 64 2,4,8,9,16,24,32
ROWS_CHECK=1 target/ci/examples/rows_bench "$MODEL" 6 2,3,4,5,8,9,12,15,16,17
```
