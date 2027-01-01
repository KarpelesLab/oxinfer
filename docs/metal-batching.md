# Batched decoding on Metal

An M3 Ultra can run up to 16 independent sessions in one exact decode
pass with resident Qwen4, Qwen3.5-style MoE with Gated DeltaNet and
Muse Glimmer NVFP4 models. Glimmer uses one activation plane. Each
session has its own KV cache and separate state for recurrent layers.
The smaller plan handles up to eight sessions. Above 16, the scheduler
minimizes the number of 8-row matrix tiles. For example, 24 requests
run as 16 and 8.

The server still defaults to eight requests per batch. Set `max_batch`
to at least the desired concurrency to use the wider plans.

## Results

The table shows aggregate tokens per second before (`cc57ba93`) and
after the changes on an M3 Ultra (96 GiB, macOS 27.2.1, Rust 1.100.1).
Each model was resident. All sessions used a 37-token prompt and the
exact decode kernels. Divide by the number of sessions to get the mean
rate per request.

| Checkpoint | 8 sessions | 9 sessions | 12 sessions | 16 sessions | 24 sessions | 32 sessions |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 UD-Q4_K_M | 371.7 → 364.9 | 268.8 → 343.5 | 316.9 → 391.0 | 369.6 → 439.2 | 365.9 → 404.0 | 371.0 → 441.9 |
| Qwen4 GSQ-RCO IQ2_S | 326.0 → 324.7 | 249.6 → 296.3 | 285.2 → 335.0 | 324.7 → 368.9 | 322.0 → 351.6 | 322.9 → 368.8 |
| MiniCPM-o 5.5 Q4_K_M | 438.3 → 436.4 | 303.1 → 417.9 | 365.9 → 473.9 | 438.9 → 523.3 | 430.8 → 489.3 | 434.5 → 522.1 |
| Glimmer NVFP4 | 183.6 → 183.7 | 107.7 → 126.2 | 141.6 → 162.1 | 183.4 → 201.8 | 183.2 → 195.2 | 183.1 → 201.6 |

At 16 sessions the gains ranged from 10.0% to 19.2%. Eight-session rates
changed by −1.8% to +0.1%. Crossing a tile boundary can still lower
throughput, as the Glimmer results at eight and nine sessions show.
Wider plans need more scratch memory and can increase per-request
latency. One request uses the ordinary single-token path. The optional
fast kernels keep their existing batch limits.

## Reproducing the measurements

Use absolute paths to the first shard of each [Qwen4](qwen4.md)
GGUF (`Q4` for unsloth UD-Q4_K_M and `IQ` for ISTA-DASLab GSQ-RCO
IQ2_S), AtomicChat's `MiniCPM-o-5_5-Uncensored-Q4_K_M.gguf` (`AT`) and
the [Muse Glimmer 1.5 30B](muse-glimmer.md) NVFP4 release directory
(`GLIM`). In a temporary checkout of each revision, build a copy of
the example with 64 repetitions of the tokenized corpus. Offsets in the repeated
corpus can map back to the same original token. In particular, every session
starts with the same prompt at 8, 16 and 32 sessions in this historical
Qwen comparison. The first decode inputs differ by session.

```sh
sed 's/get_ids().to_vec()/get_ids().repeat(64)/' examples/rows_bench.rs > examples/metal_rows.rs
cargo build --locked --profile ci --all-features --example metal_rows --example glimmer_check
export OXINFER_BATCH_FAST=0 OXINFER_ROWS_CTX=37 OXINFER_ROWS_CORPUS=tools/bench/corpus.txt
for model in "$Q4" "$AT" "$IQ"; do
    sh tools/bench/with-lock.sh target/ci/examples/metal_rows "$model" 22 8,9,12,16,18,20,24,32,33
done
sh tools/bench/with-lock.sh target/ci/examples/glimmer_check --rows "$GLIM" 20 8,9,12,16,18,20,24,32 37
```

Both harnesses discard two warmup steps. The Qwen harness reports the
mean step time and Glimmer the median. The table uses median throughput
across three processes per revision for Qwen (new, old, old, new, new,
old), and two for Glimmer (old, new, new, old).

Run the Qwen example with `ROWS_CHECK=1` and Glimmer with `--check-rows`
separately from timing. Every checked session matched its own one-token
Metal logits, including 18, 24, 25 and 33 sessions. These comparisons
are backend-specific. CPU activation quantization and bulk prefill can
change greedy choices between CPU and Metal.

For new runs, use `rows_bench` directly.
It spaces the prompt starts across the original corpus and wraps at the
end when a prompt crosses the boundary. This keeps the inputs varied
even when the total prompt length exceeds the corpus.

```sh
cargo build --locked --profile ci --all-features --example rows_bench
export OXINFER_BATCH_FAST=0 OXINFER_ROWS_CTX=37 OXINFER_ROWS_CORPUS=tools/bench/corpus.txt
sh tools/bench/with-lock.sh target/ci/examples/rows_bench "$Q4" 38 8,9,12,16,24,32
```
