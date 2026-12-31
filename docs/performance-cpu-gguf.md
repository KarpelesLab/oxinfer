# GGUF decoding on x86-64 with AVX-512 VNNI

On an AMD Ryzen Threadripper 9970X running Linux, Gemma 3 1B decoded 46% faster
on one thread and 7% faster on eight. The biggest savings come from its 1,152-wide
rows. The [x86 kernels](../src/kernels_ggml_x86.rs) now read an overlapping
final group of 256 weights and skip the repeated blocks. This keeps the
original addition order and stays within the row. AVX2 follows its existing path.

## Decode throughput

Each cell gives median tokens/s from [v0.2.1](https://github.com/KarpelesLab/oxinfer/commit/cc57ba933505603acc5e7d7d59232872a2c987bb)
to the updated CPU kernels, generating 16 tokens after a 16-token prompt. Both
builds used Rust 1.101.0 and the CPU-only `ci` profile. The machine was shared.
Small changes can be within run-to-run variation.

| GGUF checkpoint | 1 thread | 8 threads |
|---|---:|---:|
| [Gemma 3 1B IT](https://huggingface.co/unsloth/gemma-3-1b-it-GGUF) Q4_K_M | 16.25 → 23.65 | 35.60 → 38.00 |
| [Gemma 4 E2B IT](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF) Q4_K_M | 11.75 → 15.90 | 21.00 → 20.55 |
| [Qwen3 4B Instruct 2507](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF) Q3_K_M | 9.25 → 11.65 | 14.00 → 12.95 |

Eight threads gave mixed results. Qwen3 decode fell 7.5% at that thread count,
with rates of 12.9–16.2 before and 11.8–13.4 after. Prompt processing also
varied. On one thread, Gemma 3's 16-token prefill fell from 121.45 to 112.05
tokens/s while Qwen3's rose from 29.15 to 34.20.

In a separate correctness check on these three files and Qwen3 IQ4_XS, the
returned prompt hidden states and all logits matched v0.2.1 byte for byte.
This covered 1- and 16-token prompts, five greedy steps and both thread counts.

## What the kernels save

For one thread on synthetic matrices, the Q8_0 and Q5_0 kernels with 2,048
rows of 1,152 inputs went from 13.09 to 5.06 and 18.16 to 6.62 ns per 256
weights respectively. Four adjacent Q8_0 rows can share a reduction when the
input is exactly 256 values. With 8,192 rows that reduced 5.79 ns to 3.09 ns.
[Qwen4 35B A3B](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
IQ2_S has 80 such matrices. The 312 Q8_0 matrices in
[MiniCPM-o-5.5](https://huggingface.co/AtomicChat/MiniCPM-o-5_5-Uncensored-GGUF)
Q4_K_M all have at least 512 inputs and bypass this specialization.

Q4_K and Q5_K pair activation columns and prefetch rows with 4,096 or more
inputs. With one column they pair rows from separate halves of the range, as do
Q3_K, Q6_K and IQ4_XS. For 2,048 rows of 2,560 inputs, two-column Q4_K fell
from 3.62 to 2.26 ns per 256 weights per token. One-column Q6_K fell from
6.28 to 5.58 ns. Two-column Q6_K, a control, rose from 3.50 to 3.69 ns.
These small matrices can fit in cache. With multiple threads reading a
whole model, memory bandwidth can limit the gains.

## How to repeat the measurements

Use the same compiler and cores in both checkouts. Set `MODEL` to a local GGUF
from the table, then run from each repository root.

```sh
cargo build --locked --profile ci --no-default-features \
    --example parity_bench --example kernel_bench
bin=target/ci/examples
for threads in 1 8
do
    taskset -c "8-$((7 + threads))" "$bin/parity_bench" "$MODEL" \
        device=cpu threads="$threads" mmap=1 mmproj=none draft=none lookup=0 \
        prompt_cache=none pp=16 depth=16 tg=16 reps=3
done
taskset -c 8 "$bin/kernel_bench" Q8_0 1 8192 256 1
taskset -c 8 "$bin/kernel_bench" Q8_0,Q5_0 1 2048 1152 1
taskset -c 8 "$bin/kernel_bench" Q4_K,Q5_K,Q3_K,Q6_K,IQ4_XS 1 2048 2560 1,2
```

[parity_bench](../examples/parity_bench.rs) takes prompt IDs from the
[benchmark corpus](../tools/bench/corpus.txt) and warms each size before timing it.
For each model and thread count, run the two versions in A B B A order with A at
v0.2.1. Take the median of the six rates in the two `tg16 @ d16` lines per version.
[kernel_bench](../examples/kernel_bench.rs) reports the best of 15 passes in ns
per 256 weights per token. For the kernel times use A B B A B A A B order and
the median of each version's four `t1 pairs` or `t2 auto` times.
