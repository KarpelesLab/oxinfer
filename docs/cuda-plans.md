# CUDA prompt and decode plans on GB10

These measurements use one DGX Spark (GB10, driver 580.173.02), the
`ci` profile and oxinfer's default kernels. Prompt and decode results
are checked against the earlier build on the same input and device.

## Temporary storage

The plan uses one 256-byte aligned region for split attention, the
Gated DeltaNet recurrence, stream-K partials, affine Q4 row sums, the
int8 expert matvec inputs and grouped expert projections. The compute
stream finishes each operation before starting the next. The grouped
expert path consumes the gate and up projections before reusing their
space for the down projections. This order holds when sending expert
weights in pieces too. The activations needed by the down projection,
cached rows, and asynchronous state and KV copies have separate storage.

| Model | Planned tokens | Earlier arena (MiB) | Shared scratch (MiB) |
|---|---:|---:|---:|
| Qwen4-35B-A3B UD-Q4_K_M | 2048 | 1003 | 860 |
| MiniCPM5-15B-A2.5B Q4_K_M | 2048 | 1038 | 855 |
| Qwen3.8-27B UD-Q4_K_M | 512 | 380 | 366 |

`OXINFER_GPU_PLAN_DEBUG=1` reports the size of the plan's device
activation arena. Weights and session caches are outside this figure.
The earlier build was `551d3cf2`.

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
