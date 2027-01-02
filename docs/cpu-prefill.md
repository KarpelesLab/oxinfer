# CPU prompt and decode benchmarks

## Qwen4 on a DGX Spark

The ARM CPU rounds each source token once for all its experts. The gate
and up projections share the packed input and run in one thread pool
pass. On Linux with i8mm, SMMLA handles adjacent tokens in pairs.
Short or fragmented groups can use SDOT to avoid wasting lanes at
expert boundaries.
The prompt reuses large activation buffers across layers.

Median prompt tokens/s on Linux with 20 CPU threads, from
[`9d3979b3`](https://github.com/KarpelesLab/oxinfer/commit/9d3979b39dfd9f0c0cf3f8d65bc58355ef391d71)
through the [ARM packing changes](https://github.com/KarpelesLab/oxinfer/commit/32ca4b84bc019b41edf3a15240eaec8ae1c73f67).
Both GGUFs used memory mapping and three activation planes.

| Qwen4 35B A3B | 16 tokens | 64 tokens | 128 tokens | 512 tokens |
|---|---:|---:|---:|---:|
| [UD-Q4_K_M](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | 75.19 → 75.84 | 127.00 → 145.19 | 137.41 → 161.89 | 170.96 → 195.14 |
| [GSQ-RCO-IQ2_S](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | 70.09 → 72.61 | 115.29 → 135.47 | 124.47 → 152.65 | 156.53 → 178.18 |

All prompt hidden states and four successive greedy logit vectors
matched byte for byte. Decode stayed within 2.2% of the earlier rate.
For longer prompts, the CPU usually works in 512-token chunks. The
table below compares prompt tokens/s and peak resident memory for
2,048 tokens at two chunk sizes.

| GGUF | Four passes of 512 | One pass of 2,048 | Peak GiB after changes, four passes / one |
|---|---:|---:|---:|
| UD-Q4_K_M | 174.3 → 195.7 | 126.16 → 198.01 | 16.8 / 18.2 |
| GSQ-RCO-IQ2_S | 160.4 → 180.7 | 120.22 → 184.15 | 10.2 / 11.6 |

Peak resident memory rose about 120 MiB for one 2,048-token
pass and 17–42 MiB for four passes of 512. The cumulative hashes of
the prompt and greedy decode matched across builds and chunk sizes.
Short decode timings were variable. After four 512-token passes,
GSQ fell from 26.9 to 24.3 tokens/s over four steps. In a 32-step
check it gave 27.6 → 27.4 tokens/s. UD-Q4_K_M gave 24.5 tokens/s
in both builds over 32 steps.

Loading [Qwen3.8 27B UD-Q4_K_M](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)
into RAM on the Spark interleaved 9.91 GB of dense weights in place,
including Q5_K rows. Prompt throughput rose from 33.31 to 41.04 tokens/s
at 16 tokens, 74.27 to 80.70 at 128 and 80.53 to 84.40 at 256. Decode
stayed within 0.4% of the earlier rate. Automatic repacking skips Q5_K
expert banks. On Qwen4, interleaving these added 136 ms at load and
changed throughput by less than 1%. Set `OXINFER_REPACK=1` to include
them or `0` to disable repacking.

## Qwen3.5 on x86-64

With AVX2, FMA, F16C and AVX-VNNI, the 256-bit prompt kernel processes
eight token lanes at a time. It handles up to two tokens per expert in
a smaller layout. AVX-512 VNNI remains preferred where enabled and
handles up to four tokens in its short kernel. Explicit `exact` and
`f32` remain available. Routed Qwen4 keeps `exact` on x86-64.

[Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) used native
quantization of the floating checkpoint and four pinned Linux threads
on a shared Threadripper 9970X. `OXINFER_SIMD=avx2` restricted this
AVX-512-capable machine to 256 bits. Other CPUs may perform differently.

The table compares median prompt tokens/s using the earlier 256-bit
fallback (`OXINFER_PREFILL_GEMM=f32`) and `auto` with AVX-VNNI.

| Weights | 16 tokens | 64 tokens | 128 tokens | 256 tokens |
|---|---:|---:|---:|---:|
| Q4 | 273.20 → 486.27 | 393.80 → 841.55 | 414.13 → 925.91 | 435.74 → 951.45 |
| Q8 | 275.34 → 309.50 | 394.52 → 573.91 | 423.60 → 667.30 | 428.74 → 783.63 |

Prompt hashes matched the 512-bit VNNI path at all four lengths.
Float activation rounding differs. In a separate check using 16 slices
of the project README, all five greedy choices per slice matched the
float path for both quants, covering 160 predictions.

The native 256-bit decoder processes four rows together. Q4 converts all
four block scales in one F16C instruction even on plain AVX2. AVX-VNNI
also shares each activation load across four dot products. The table
compares median tokens/s for 16 greedy steps with the [initial 256-bit kernel](https://github.com/KarpelesLab/oxinfer/commit/09c29c3ec3ec08265a1aebf5b3145d4d2ad7fc8d)
and the [four-row kernel](https://github.com/KarpelesLab/oxinfer/commit/d3c4d0c5fdf06f7e8f71c6895b5af335a7b1563e),
using the same int8 prompt precision.

| Weights | After 16 tokens | After 64 | After 128 | After 256 |
|---|---:|---:|---:|---:|
| Q4 | 54.07 → 75.45 | 57.25 → 76.41 | 54.64 → 74.30 | 54.94 → 76.41 |
| Q8 | 39.22 → 41.75 | 41.80 → 43.92 | 40.55 → 42.46 | 41.35 → 39.20 |

Prompt hidden states and all 16 logit vectors matched byte for byte.
Q8 had mixed results. In a 32-step follow-up after 256 tokens, Q8
rose from 14.69 to 31.96 tokens/s with one worker and from 39.30 to
41.09 with four.

## Repeating the measurements

Use the same versions of [pass_bench](../examples/pass_bench.rs) and
[gemm_bench](../examples/gemm_bench.rs) in both builds. Set `Q4` and
`GSQ` to the first shard of each GGUF, `Q38` to the Qwen3.8 GGUF and
`Q35` to the Qwen3.5 checkpoint directory. Adjust the core IDs to your host.

```sh
cargo build --locked --profile ci --no-default-features \
  --example pass_bench --example gemm_bench
bench=target/ci/examples/pass_bench

# ARM
for model in "$Q4" "$GSQ"; do
  PASS_PROMPT=1 PASS_DECODE=4 "$bench" "$model" 20 16,64,128,512 3
  PASS_PROMPT=1 PASS_DECODE=4 "$bench" "$model" 20 1024,2048 2
  for steps in 4 32; do
    PASS_PROMPT=1 PASS_DECODE="$steps" PASS_CHUNK=512 "$bench" "$model" 20 2048 2
  done
done
PASS_PROMPT=1 PASS_DECODE=4 PASS_HEAP=1 "$bench" "$Q38" 20 16,128,256 3

# x86-64
for quant in q4 q8; do
  for mode in f32 auto; do
    OXINFER_SIMD=avx2 OXINFER_PREFILL_GEMM="$mode" \
      PASS_PROMPT=1 PASS_QUANT="$quant" \
      taskset -c 27-30 "$bench" "$Q35" 4 16,64,128,256 3
  done
  OXINFER_SIMD=avx2 PASS_PROMPT=1 PASS_QUANT="$quant" PASS_DECODE=16 \
    taskset -c 27-30 "$bench" "$Q35" 4 16,64,128,256 3
done

# Synthetic grouped matrices with four tokens per expert on one thread
EXPERTS=4 GEMMS=f32,int8,int8x3 ROUNDS=31 \
  target/ci/examples/gemm_bench Q4_K,Q6_K 1 512 2048 4
```

Run configurations in A–B–B–A order for six samples per length (four
for the long prompts). Each process warms every length once. The prompt
timer covers only model forward passes, excluding model load, session
creation, hashing and the final logit projection. The decode checks
above included greedy token selection in the timer except for chunked
runs. The current example times only the forward pass. For peak memory
on Linux, run the example under `/usr/bin/time -v`. Compare hashes at
the same activation precision and chunk size. Small differences in
timing can reflect host load.
