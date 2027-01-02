# Vulkan generation

With `--device vulkan`, discrete GPUs and the NVIDIA GB10 automatically try
whole-token decode steps on supported resident dense models. Each step
submits the token's operations together and keeps the attention cache on the
GPU. The CPU still samples. The first prompt can take longer while the plan
uploads weights and builds the device cache.

Set `OXINFER_VULKAN_PLAN=0` for individual matrix products or
`OXINFER_VULKAN_PLAN=1` to try whole steps even on a short job or another
device. See [Vulkan](platforms.md#vulkan) for eligibility, fallback and memory use.

## Routed GGUF models

With resident GGUF weights, oxinfer can upload each layer's expert
projections once. The CPU chooses experts.
One Vulkan submission computes the selected gate and up products, the
activation, down products and weighted sum. Longer prompts can group
tokens by expert in tiles of 32 tokens and 64 output rows. Short or
sparse batches use matrix-vector products instead.

Each projection bank must fit in a single device buffer. A layer that
doesn't fit keeps the host path. The CPU copy remains mapped. Inspect
the expert submission count with `--profile`. Set `OXINFER_VULKAN_MOE`
to `0` to disable expert banks, `prompt` to use them for batched prompts
only or `1` to try them for both prompts and decode. Outside a bank,
individual expert projections can still run on the GPU if they meet
the matrix size threshold. See [platforms](platforms.md#vulkan) for
limits and automatic selection.

### Discrete GPUs

Discrete GPUs try to keep experts resident for both prompts and decode
unless a one-shot CLI job dumps logits or requests at most eight tokens.

On a shared RTX 5080 with ten host threads, MiniCPM5-15B-A2.5B Q4_K_M
gave the following median tokens/s with and without resident experts.
Both runs used the previous minimum of 2,097,152 elements for individual
matrix-vector products to isolate the effect of expert residency.
Each configuration ran twice, in opposite order, with three repetitions
at each length and 48 greedy decode steps.

| Prompt tokens | Prompt off | Prompt on | Decode off | Decode on |
|---:|---:|---:|---:|---:|
| 16 | 72 | 219 | 28.2 | 73.9 |
| 32 | 121 | 316 | 31.1 | 72.4 |
| 128 | 245 | 585 | 29.3 | 67.7 |
| 512 | 349 | 709 | 26.2 | 57.4 |

The new discrete GPU minimum of 524,288 elements keeps smaller
projections on the device too. In a separate run with 1,536 fixed input
tokens and a CPU f32 reference at every 16th token, this improved both
speed and agreement. The host path used one activation plane. Results
are repeatable within a setting but can differ across settings.

| Expert banks | Minimum elements | Decode tokens/s | Mean KL divergence | Top token matches |
|---|---:|---:|---:|---:|
| Off | 2,097,152 | 29.6 | 0.006209 | 92/96 |
| On | 2,097,152 | 47.1 | 0.006727 | 89/96 |
| On | 524,288 | 55.8 | 0.000233 | 94/96 |

With the new minimum, a 128-token prompt and 16 greedy decode steps on
the same model, the automatic setting and `1` produced matching prompt
and decode hashes. Both submitted 432 expert layers during the final
16 steps (27 per token). The `prompt` setting matched the prompt hash
and submitted no expert layers during those steps. Without the bank,
individual projections brought the total for those steps to 9,153
Vulkan submissions, compared with 2,241 with the bank.

To measure throughput and compare distributions on a local file, run

```sh
for banks in 0 1 1 0; do
  OXINFER_VULKAN_MOE=$banks OXINFER_VULKAN_GEMV_MIN=2097152 \
    PASS_PROMPT=1 PASS_DEVICE=vulkan PASS_CHUNK=512 PASS_DECODE=48 \
    cargo run --profile ci --features gpu --example pass_bench -- "$MODEL" 10 16,32,128,512 3
done
OXINFER_ACT_PLANES=1 cargo run --profile ci --features gpu --example decode_kl -- \
  "$MODEL" tools/bench/corpus.txt 1536 --step 16 --device vulkan --gpu-prompt
```

### DGX Spark

The GB10 shares memory with the CPU. A reusable engine, chat or server
automatically uses the GPU for batched prompts and the CPU for expert
decode. In a separate Qwen4 Q4_K_M run after a 256-token prompt, moving
expert decode to the GPU reduced throughput from 24.45 to 21.48 tokens/s.

On Qwen4-35B-A3B, the table compares CPU experts with GPU prompt experts.
Both paths used the same Vulkan backend for dense projections and 20 host
threads. Rates are medians in tokens/s across two runs per mode, each
with two repetitions per length and 40 decode steps.

| Weights | Prompt tokens | Prompt CPU | Prompt GPU | Decode after CPU prompt | Decode after GPU prompt |
|---|---:|---:|---:|---:|---:|
| UD-Q4_K_M | 32 | 117.31 | 114.89 | 24.34 | 23.91 |
| UD-Q4_K_M | 256 | 228.53 | 287.37 | 24.32 | 23.39 |
| GSQ-RCO IQ2_S | 32 | 106.38 | 113.17 | 24.74 | 24.62 |
| GSQ-RCO IQ2_S | 256 | 205.44 | 296.89 | 24.20 | 24.06 |

Including startup and weight uploads, the entire benchmark took longer
with GPU prompt experts, from 15.93 to 18.62 seconds for Q4_K_M and
16.19 to 16.68 seconds for IQ2_S. Single-reply CLI jobs therefore skip
the upload on the GB10 by default. For a long prompt, use `prompt` to
try the GPU explicitly.

```sh
for mode in 0 prompt prompt 0; do
  OXINFER_VULKAN_MOE=$mode OXINFER_VULKAN_GEMV_MIN=33554432 \
    PASS_PROMPT=1 PASS_DEVICE=vulkan PASS_DECODE=40 PASS_CHUNK=256 PASS_PROFILE=1 \
    cargo run --profile ci --no-default-features --features gpu \
    --example pass_bench -- "$MODEL" 20 32,256 2
done
```

## GGUF shader specialization

On discrete GPUs and the NVIDIA GB10, oxinfer asks the Vulkan driver to
compile each packed GGUF projection for its weight type on first use.
It keeps one pipeline per format and operation (matrix or vector) across
layers and sessions on that device. The driver can then remove branches for
other weight formats. A failed specialization falls back to the original
pipeline and is remembered for the life of the backend.

First use can add compilation time. The automatic choice skips a single
CLI reply capped at eight tokens or fewer. Set
`OXINFER_VULKAN_SPECIALIZE=0` for the general shader, or `1` to try
specialization on another GPU or a shorter job. This switch is independent
of whole-token decoding.

On a shared RTX 5080, Llama 3.2 1B Instruct Q4_K_M gave the following
median rates in tokens/s. Each row compares the earlier binary with
specialization enabled. Each process ran five repetitions after warm-up,
including 64 greedy steps. The earlier binary ran twice and the new one
four times, interleaved with two runs of the general shader.

| Prompt tokens | Prompt before | Prompt specialized | Decode before | Decode specialized |
|---:|---:|---:|---:|---:|
| 16 | 508 | 591 | 253 | 296 |
| 64 | 1,301 | 1,425 | 250 | 290 |
| 128 | 1,432 | 1,613 | 253 | 289 |
| 512 | 1,742 | 1,802 | 229 | 261 |
| 2,048 | 1,427 | 1,460 | 178 | 193 |

The prompt and logit hashes matched in all eight runs. A separate
`device_matmul` sweep matched hashes for 20 packed formats at nine token
counts and four matrix shapes. Median speedups by shape ranged from
1.03× to 1.12×. Individual timings varied, including some slower cases.
Only the RTX 5080 was measured for this change.

```sh
for opt in 0 1; do
  OXINFER_VULKAN_SPECIALIZE=$opt PASS_PROMPT=1 PASS_DEVICE=vulkan \
    PASS_CHUNK=512 PASS_DECODE=64 cargo run --profile ci --features gpu \
    --example pass_bench -- "$MODEL" 10 16,64,128,512,2048 5
done
```

## Short replies

For a single CLI reply capped at eight tokens or fewer, automatic selection
keeps individual matrix products. A reusable engine or chat can amortize
startup across replies. The cutoff is a heuristic. The savings for a short
reply can be smaller than the run-to-run variation.

The table gives median wall time in seconds for three fresh CLI processes
per setting on a shared RTX 5080, including model load. The two values in
each cell are individual products and whole steps, in that order. Use
the recipe below with the prompt `Explain the history of physics in ten paragraphs.`
and the indicated token limits. This produced 20–22 prompt tokens.

| Model | 8 output tokens | 32 output tokens |
|---|---:|---:|
| Qwen3-0.6B BF16 | 1.06 / 1.09 | 1.29 / 1.21 |
| Qwen3.5-0.8B BF16 | 1.27 / 1.30 | 1.48 / 1.61 |
| Qwen3-4B-Instruct-2507 IQ4_XS | 1.62 / 1.51 | 2.07 / 1.91 |

## Single-session throughput

Medians in tokens/s over three separate CLI invocations of each configuration
on Linux. Each run used a roughly 280-token prompt, up to 96 greedy tokens,
no prompt cache, no drafting and no lookup. The RTX 5080 used 12 host threads
and the DGX Spark GB10 used 16. The machines were shared with other work.
The prompt columns include work such as the initial weight upload within
that phase. They exclude checkpoint loading. The decode columns measure
generation after the prompt.

| GPU | Model | Individual prompt | Whole-step prompt | Individual decode | Whole-step decode |
|---|---|---:|---:|---:|---:|
| RTX 5080 | Qwen3-0.6B BF16 | 724 | 663 | 77.1 | 253.3 |
| RTX 5080 | Qwen3-0.6B Q8 | 885 | 755 | 87.2 | 284.0 |
| RTX 5080 | Qwen3-0.6B Q4 | 988 | 885 | 89.1 | 284.6 |
| RTX 5080 | Qwen3-4B-Instruct-2507 IQ4_XS | 254 | 184 | 40.8 | 70.5 |
| RTX 5080 | Qwen3-4B-Instruct-2507 Q3_K_M | 255 | 178 | 41.6 | 72.7 |
| RTX 5080 | Qwen3-4B from [DFloat11](dfloat11.md), expanded BF16 | 164 | 140 | 45.0 | 75.9 |
| RTX 5080 | Gemma 3 1B IT Q4_K_M | 696 | 639 | 95.1 | 177.4 |
| RTX 5080 | Gemma 4 E2B IT Q4_K_M | 363 | 288 | 54.7 | 98.1 |
| RTX 5080 | Qwen3.5-0.8B BF16 | 746 | 680 | 118.2 | 176.5 |
| RTX 5080 | Qwen3.5-0.8B Q8 | 730 | 833 | 109.5 | 202.3 |
| RTX 5080 | Qwen3.5-0.8B Q4 | 947 | 987 | 109.7 | 212.3 |
| GB10 | Llama 3.2 1B Instruct Q8_0 | 904 | 850 | 78.0 | 103.5 |
| GB10 | Llama 3.2 1B Instruct Q4_K_M | 1039 | 1018 | 113.5 | 122.3 |
| GB10 | Qwen3.5-0.8B BF16 | 754 | 774 | 70.9 | 104.9 |
| GB10 | Qwen3.5-0.8B Q8 | 870 | 1014 | 112.3 | 148.9 |
| GB10 | Qwen3.5-0.8B Q4 | 941 | 1157 | 179.8 | 196.6 |

These measurements cover the first working whole-step versions for each
family, with f32 caches. The Qwen3.5 measurements include the parallel
state copy. It reads mapped recurrent state directly on the GB10.
The Gemma measurements precede the sliding-window memory changes below.

## Runtime LoRA

A dense model with an active adapter can keep a whole-token plan. On a
shared RTX 5080 these were two pairs of fresh processes per format,
with the same 85-token input and 19 decoded tokens. All replies were
identical. The ranges are decode throughput in tokens per second.
Startup and prompt times varied with host load.

| Ajax-9B with its rank-32 adapter | Individual products | Whole steps |
|---|---:|---:|
| GGUF Q4_K_M | 7.5–8.3 | 19.4–30.8 |
| GGUF Q8_0 | 7.7–8.6 | 20.1–24.7 |

```sh
for plan in 0 1; do
  OXINFER_VULKAN_PLAN=$plan oxinfer --device vulkan --threads 12 --mmap \
    --model pewdsiepie/Ajax-9B-GGUF:Q4_K_M --temp 0 --no-draft \
    --prompt-cache none --max-tokens 36 --profile \
    --prompt 'List the first ten numbers spelled out, in order.'
done
```

For each quantization, a second test ran 32 fixed tokens at strengths
1, 0, 0.5, −0.75 and 1 again. The first and last logit arrays matched
bit for bit on each of Vulkan and CUDA. Across backends, at strength 1
the top token agreed at 30 of 32 positions on Q4_K_M and 32 of 32 on
Q8_0. Mean KL divergence from CUDA was 0.00070 and 0.00072 respectively.

## Recurrent state transfers

On discrete GPUs, a Vulkan step can transfer the new Qwen3.5 recurrent
state directly to the session's spare host pages. This avoids copying
the state a second time on the CPU. The previous pages remain available
for recovery until the step succeeds.

On a shared RTX 5080, Ajax-9B Q4_K_M with its adapter decoded 128 tokens
after an 89-token prompt. Each row summarizes three fresh processes.
Host load varied during the runs. The final profile's copy-out time
counts cumulative host work after GPU submissions complete. The device
transfer itself is included in GPU time.

| Host state | Median tokens/s | Range | Median copy-out |
|---|---:|---:|---:|
| Single set, staging copy | 22.8 | 18.4–23.2 | 1,269 ms |
| Two sets, direct transfer (default) | 25.2 | 22.8–29.0 | 231 ms |

In a separate comparison, the logits matched byte for byte before and
after this change on both Q4_K_M and Q8_0. Each test used the same 32
input tokens at each of the five adapter strengths above.

```sh
for mapped in 0 1 1 0 0 1; do
  OXINFER_VULKAN_MAPPED_STATES=$mapped oxinfer --device vulkan --threads 10 --mmap \
    --model pewdsiepie/Ajax-9B-GGUF:Q4_K_M --temp 0 --no-draft \
    --prompt-cache none --max-tokens 128 --profile \
    --prompt 'Give me the first hundred numbers spelled out in English, separated by commas.'
done
```

## Reproduce a comparison

Run in Bash. Use `--quant q4` or `--quant q8` for the corresponding
safetensors tests. For a GGUF, set `model` to its filename.

```bash
model=Qwen/Qwen3-0.6B
prompt="$(printf 'This is a factual historical timeline. Please explain your examples in simple language. %.0s' {1..16})Write a short lesson on the history of physics. Discuss the important discoveries in chronological order and how they changed our understanding of the natural world."
for plan in 0 1; do
  for run in 1 2 3; do
    OXINFER_VULKAN_PLAN="$plan" OXINFER_GPU_CHECK=0 oxinfer \
      --model "$model" --threads 12 --prompt-cache none --no-system \
      --prompt "$prompt" --temp 0 --seed 1 --device vulkan --max-tokens 96 \
      --profile --no-draft --no-lookup
  done
done
```

Check that the profile counts whole steps with the option enabled. Unset
`OXINFER_VULKAN_PLAN` to test automatic selection.
For a separate accuracy check, set `OXINFER_GPU_CHECK=1` and
`OXINFER_GPU_CHECK_TRACE=1`. Quantized CPU and Vulkan runs can choose
different tokens because their activation precision and reduction order
can differ. The device check compares logits against CPU inference.

## Gemma session memory

A longer variant of the same test repeated the introductory sentence 160
times for 2,437 prompt tokens, then generated 128 tokens on the RTX 5080.
Both models produced byte-identical text before and after the sliding-window
change with f32 caches. The device now retains just 512 rows for each
sliding layer and 4,096 for each global layer at this length.

| Model | f32 session | f16 session |
|---|---:|---:|
| Gemma 3 1B IT Q4_K_M | 57,065,472 bytes | 28,753,920 bytes |
| Gemma 4 E2B IT Q4_K_M | 63,504,384 bytes | 32,047,104 bytes |

These are the device session allocations reported by
`OXINFER_GPU_PLAN_DEBUG=1`. They include f32 score buffers in both modes.
Weights, shared workspaces and the host cache are separate. The host
retains all rows for snapshots, cache rewinds and CPU fallback.
Choose `--kv-cache f16` to halve key and value storage. Half precision
can change the output.
