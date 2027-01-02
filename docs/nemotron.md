# Nemotron-H: Nemotron 3.5 Lightning, Nemotron-Labs Cascade 3 (text) and Transcribe (speech to text)

NVIDIA's Nemotron-H models run on one language model code (`src/nemotron.rs`): the chat
models Nemotron 3.5 Lightning and [Nemotron-Labs Cascade 3](#nemotron-labs-cascade-3) (the
same architecture; the one run on its released bf16 weights against an independent
reference, on the CPU, Metal and CUDA), and the speech model Nemotron 3.5 Transcribe:

| | Nemotron 3.5 Lightning (`nemotron_h`) | Nemotron 3.5 Transcribe (`nemo_speechlm`) |
|---|---|---|
| checkpoints | nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16, its GGUFs (ggml-org/, bartowski/, llama.cpp `nemotron_h_moe`), and the earlier Nemotron-H / Nemotron 3 models of the same `model_type` | nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B (NeMo's export, one 67.5 GB safetensors file) |
| what it is | a chat model: 52 blocks of 2688, 31.6B parameters, about 3.5B read per token | the same language model, fine-tuned, behind a 730M-parameter audio side (`src/nemotron_asr.rs`) |
| use | `--prompt`, `--chat`, `--tools`, the server's chat endpoints | `--transcribe FILE`, the server's `/v1/audio/transcriptions` and `/v1/audio/translations`; also a text model (`--prompt`) |

```sh
./target/release/oxinfer --model ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF:Q4_0 --prompt "Why is the sky blue?"
./target/release/oxinfer --model nvidia/Nemotron-Labs-Cascade-3-30B-A3B --think --prompt "Is 91 a prime number?"
./target/release/oxinfer --model nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B --transcribe talk.mp3
./target/release/oxinfer --model nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B --quant q8 --transcribe talk.mp3 --format json
./target/release/oxinfer --model nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B --transcribe talk.mp3 --translate
./target/release/oxinfer --model nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B --transcribe meeting.mp3 \
    --initial-prompt "Transcribe this audio with punctuation and capitalization. Put speaker tags <spk:0> <spk:1> <spk:2> <spk:3> on the transcription."
./target/release/oxinfer serve --model nemotron=nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B,quant=q8
curl -s localhost:8080/v1/audio/transcriptions -F model=nemotron -F file=@talk.mp3
```

## The language model (Nemotron-H)

As transformers' `NemotronHForCausalLM`: a stack of single-mixer blocks, `x += mixer(rms_norm(x))`,
the mixer of each block given by the config's `layers_block_type` (Lightning: 23 Mamba-2, 6
attention and 23 MoE blocks, `MEMEM*EMEMEM*E...`):

- **Mamba-2**: one projection of the 2688-wide input gives a gate (4096), the convolution input
  `x | B | C` (4096 + 8 x 128 + 8 x 128) and a time step per head (64 heads of 64). A causal
  depthwise convolution (kernel 4, with bias) and SiLU; then per head a 64 x 128 state,
  `S <- exp(dt A) S + dt x B^T` with `dt = softplus(dt + bias)` and `A = -exp(A_log)`,
  read as `S C + D x`, the 8 heads of a group sharing `B` and `C`. The read times `silu(gate)` is
  RMS-normed per group and projected out. The state is 2 MB per block whatever the context; the
  reference computes a prompt through the chunked scan (128 tokens at a time) and oxinfer token
  by token, the same recurrence.
- **Attention**: grouped-query causal attention (32 heads of 128 over 2 key-value heads) with no
  position encoding at all: the Mamba blocks carry the order.
- **MoE**: a sigmoid router with a selection bias, the top 6 of 128 experts renormalized and
  scaled by 2.5, plus one shared expert. The experts are two-layer MLPs with a squared ReLU,
  `down(relu(up x)^2)`, with no gate projection: they do not run on the shared expert code of
  the other MoE models (`moe.rs`), which is built around `act(gate) * up`.
- **MLP**: the same two-layer MLP, dense. Lightning has none; the earlier Nemotron-H models
  that do were not loaded (the tiny checkpoints have one).

**The time step is not clamped**, and this is where the references disagree. The config carries
`time_step_limit: [0, inf]`, the clamp of the Mamba-2 scan, and `time_step_min: 0.001`, the lower
end of the range `dt_bias` is initialized in. NVIDIA's training code (Megatron-LM's Mamba mixer,
and NeMo Automodel's `nemotron_v3` layers, the backend the Transcribe checkpoint was trained
with), its serving code (vLLM's, which the model card's numbers come from) and llama.cpp give the
scan `dt_limit = (0, inf)`: no clamp, and that is what oxinfer does. transformers 5.24 instead
floors `dt` at `time_step_min` whenever it runs the scan over several tokens (a prompt), and
does not in its cached one-token steps, so its uncached forward and its cached decoding are two
different functions of the same weights. The floor is not small on the real weights: at the last
prompt positions of a transcription request it moves the logits by up to 17 (mean KL 0.28 between
the two; the top token stays). oxinfer reproduces transformers exactly when asked to
(`NemotronSession::dt_min`, which the check tools set), and that is how the agreement below is
measured; the default follows NVIDIA's own stack.

Not done: the multi-token prediction head (`mtp.*`, the `mtp-*` GGUF files: an attention block
and a MoE block behind `eh_proj(enorm(embedding) | hnorm(hidden))`; transformers does not run it,
NeMo Automodel's `nemotron_v3/mtp.py` and llama.cpp do, so there is a reference), expert groups
and the MoE latent projection (no released checkpoint uses them),
and speculative decoding of any kind: verifying a draft means going back to an earlier position
when it is refuted. Mamba states can only return to saved positions, so prompt-lookup rounds
are off too.

### Streaming weights

Use `--stream` to read Nemotron-H text weights from a mapped checkpoint.
Streamed passes run on the CPU even with `--stream-gpu on`. The engine and
server use `stream=on` and report the model's device as `cpu`. Memory
mapping alone keeps the usual device selection.

```sh
./target/release/oxinfer --model nvidia/Nemotron-Labs-Cascade-3-30B-A3B \
  --stream --cache-budget-gb 8 --prompt "Is 91 a prime number?"
./target/release/oxinfer --model nvidia/Nemotron-Labs-Cascade-3-30B-A3B \
  --mmap --quant q4 --save-quantized cascade3-q4
./target/release/oxinfer --model cascade3-q4 --stream --cache-budget-gb 5 --chat
```

Use the original BF16 weights, a supported GGUF, or a previously saved
quantized copy. On-load quantization and the transposed expert stacks
in NeMo speech checkpoints need separate storage and cannot stream in
place. The [streamer](streaming.md) reads the dense projections, shared
experts and output head in execution order. After routing, each layer
requests the union of experts selected by the current prompt chunk or
batch. Each expert's two projections share one cache entry. The recurrent
state and attention caches stay in the session and are saved as usual.

**Sizing the expert cache.** With the original BF16 Cascade 3 checkpoint,
both budgets below kept the same 3.68 GB of shared weights resident. The
larger budget left room to cache 12 GiB of the 58.76 GB of routed experts.
On a shared x86 Linux host, the same 122-token reply used 16,836 expert
lookups in each run. Increasing the cache saved about 55% of the reported
decode reads. Elapsed times varied with host load.

| Streaming options | Expert hits | Decode reads, GB | Decode time, s |
|---|---:|---:|---:|
| `--cache-budget-gb 5` (0.51 GB for experts) | 1,646 | 291.69, 292.18 | 105.31, 116.47 |
| `--cache-budget-gb 18 --expert-cache-mb 12288` | 10,002 | 130.22, 131.67 | 53.79, 82.09 |

The runs used `--device cpu --mmap --stream --threads 12 --prompt-cache none
--think --temp 0 --max-tokens 144` with “What is 17 times 23 plus 5?
Answer briefly.” The second pair ran in reverse order. All four replies
matched byte for byte. The stream counters measure requested data.
The OS may serve some of those reads from its own cache.

### Session snapshots

Nemotron-H text generation, including Lightning and Nemotron-Labs Cascade 3, uses
the [prompt cache](sessions.md) across requests and restarts. Set `--prompt-cache none`
or `prompt_cache=none` to disable automatic disk storage. To continue one conversation
explicitly, run both commands with the same model and options.

```sh
model=nvidia/Nemotron-Labs-Cascade-3-30B-A3B
oxinfer --model "$model" --mmap --quant q4 --think -p "Is 91 prime?" --save-session prime.oxsnap
oxinfer --model "$model" --mmap --quant q4 --think --load-session prime.oxsnap -p "And 97?"
```

Each file holds the position, time step limits, Mamba-2 convolution rows and state matrices,
attention keys and values, and token history. A restore resumes at the saved position.
Earlier in-memory checkpoints and device scratch buffers stay out of the file. For a
branching conversation, the cache can restore a shared system prompt or the preceding
prompt up to its last token. Changing `OXINFER_NEMOTRON_KEEP`, the activation planes or
the embedding table setting selects a separate cache entry.

On a Threadripper 9970X, `examples/session_check.rs` with the NVIDIA Cascade 3
checkpoint (`382ac0c7`, `--cpu --mmap --quant q4 --threads 12`) read 1,153 prompt tokens
in 10.29 s, wrote a 64.1 MB snapshot in 46 ms and restored it in 54 ms. At each of
32 greedy steps the original, restored and freshly recomputed sessions gave identical
logits, bit for bit. These times exclude model loading.

For repeated CLI runs, quantize once and open the saved weights by path.

```sh
oxinfer --model "$model" --mmap --threads 12 --device cpu --quant q4 --save-quantized cascade3-q4
oxinfer --model cascade3-q4 --mmap --threads 12 --device cpu --think -p "$(cat prompt.txt)" --max-tokens 16
```

On the same CPU, writing the 19.1 GB copy took 137 s including the initial load.
Opening that copy took 2.4 s and then 0.5 s, compared with 92 s and 52 s loading
and quantizing the original in each process. A repeat of a 460-token prompt restored
459 tokens in 24 ms. It took 2.88 s end to end with the saved weights, including
16 generated tokens. Both copies gave identical text (`--no-draft --no-lookup`).
File cache state and competing workloads affect these timings.

### On CUDA

Since December 20 the CUDA plans take the model (before, they declined it at its first Mamba-2
op and it computed on the CPU): a one-token step as a whole (`dmamba2_t`: the state update of
a step's tokens in order, a block per head, with explicit fused multiply-adds; the
convolution with its bias; the grouped RMSNorm; the squared ReLU of the MLPs and of the routed
experts), the plan for several conversations in one step (requests at once and the image
model's batches: each row the bits of its session's one-token step, the Mamba-2 op a launch a
row), and prompt passes on the prefill plan, the routed experts as GEMMs grouped by expert:
bf16 and GGUF experts, and `--quant q8` / `q4` ones through the kernels the dense matrices
of such a plan already took (`K_OQ8`, `K_OQ4`). The last was missing at first: a plan with
q8 or q4 experts was declined, for every routed model, and the prompt was the host's pass
with its matrix products on the device, at 140 to 480 tokens a second on a DGX Spark, twice
as fast or as slow from one run to the next. On the plan the 4,616-token prompt is read at
1,566 tok/s as q8 and 2,243 as q4 (the Q4_K_M GGUF: 1,774, bf16: 835; the first runs after
a build, with these kernels to compile, read it at 490 to 910 and 385 to 665). `OXINFER_CUDA_OWN_EXPERTS=0`
declines it as before. A process that asks for a precise prompt (`--prefill-gemm exact`,
`int8x2`, `int8x3`: activations in planes) keeps the host's pass for these formats: the
grouped GEMMs are half precision, one plane's rounding. Figures on a DGX Spark:
[Nemotron-Labs Cascade 3](#speed-and-memory).

A model too large for a discrete card (since December 22) is split between host and device:
its first blocks on the CPU, the others and the head on the card, each block's Mamba-2 states
and keys and values on the side that runs it (`NemotronModel::device_layers`; before, every
pass was the host's). NVIDIA-Nemotron-3.5-Lightning-30B-A3B Q4_0 (18.9 GB) on a 16 GB RTX 5080,
blocks 15..52 on the card: pp512 about 400 tok/s, pp2048 460 to 510, tg64 48 to 54, where the
host alone gives 150 to 320, 160 to 230 and 18 (figures and conditions in
[performance](performance.md#models-larger-than-the-card-long-prompts-nemotron-h-december-22)).

On a discrete CUDA card, the native Q4 and Q8 routed experts now share one allocation per
layer, including their scales and any offsets. With the saved Cascade 3 Q4 checkpoint above
and `--mmap`, an RTX 5080 with 13.5 GiB available placed 34 of the 52 layers on the device
using `OXINFER_GPU_SPLIT=free`. Separate allocations fit 22 layers after 12 retries. The
grouped upload needed no retries. With both runs fixed at 22 layers on the card, the grouped
upload left another 4.12 GiB free after the prompt. All 131,072 logits matched bit for bit
after 48 prompt tokens and each of six further steps using the same input tokens. Set
`OXINFER_CUDA_BULK_UPLOAD=0` to use separate allocations.

### On Metal

One-token steps run as a whole on Metal (the decode plan of
[Nemotron-Labs-Image](nemotron-image.md#speed): Mamba-2, sigmoid routing and squared-ReLU
experts in one submission), and prompt passes of 2 tokens and more on its prefill plan (until
December 17 from 32 tokens, shorter ones on the host:
[the measurements](performance.md#nemotron-hs-short-passes-on-metal-and-the-other-families-december-17);
`OXINFER_PREFILL_GPU_SMALL=0` for that; chunks of
2048 tokens, `OXINFER_PREFILL_TOKENS`, with the activations on the device for the whole chunk:
matrix-unit GEMMs, the routed experts as grouped GEMMs over each expert's tokens, Mamba-2's scan
chunked as matrix products (below), the convolution's tokens in parallel). `--gpu-decode off`
keeps both on the CPU (an accelerator taking the prompt's matmuls), `OXINFER_PREFILL_GPU=0` the
prompts alone.

ggml-org's Q4_0 GGUF of Lightning on the M5 Max (greedy, the machine shared with other jobs,
`tools/bench/with-lock.sh` held):

| | oxinfer | llama.cpp de30697 (Metal) |
|---|---|---|
| decoding, 34-token prompt | 153 tok/s (before the prefill plan and the experts fix below: 93) | 104 tok/s (`llama-cli`), `llama-bench` tg128 115 |
| decoding after a 3,056-token prompt | 136 tok/s (70) | |
| prefill, warm (`pf_ab`: the plans built, best of 5) | 3,575 tok/s at 511 tokens, 3,748 at 2,047, 3,984 at 3,055 (token by token scan: 2,723 / 2,773 / 3,000) | `llama-bench` pp512 2,990, pp2048 2,378 (same session; 3,390 / 2,761 on a quieter machine) |
| prefill, one-shot CLI (3,056 tokens, plan built in the run) | 1,690-1,810 tok/s: 1.1-1.5 s of it is building the plans; with `OXINFER_GPU_EXPERT_TILES=0` 0.08 s and 4,040-4,270 tok/s; since the checkpoint's experts are given back after the build ([below](#on-metal)), 3,719 tokens in 1.15 s (base 1.28-2.4 s, tiles off 0.78 s) | |

Decoding and prompts are ahead of llama.cpp (prompts 1.2x its pp512, 1.6x its pp2048). A
one-shot run pays for the prefill plan once: almost all of it is the routed experts' tiled
copies (`tiled_experts`, 46 matrices of 342 MB at 14 to 31 ms each, the time of filling fresh
private GPU memory rather than of the copy kernel: one reading whole rows into threadgroup
memory was no faster), which make warm prompts 5 to 8% faster and stay for the process's later
prompts and its decoding. Of the 1.1 to 1.5 s, the copies' GPU time was 0.58 s (the same copy into
memory it had already filled took 2 to 3 ms a matrix instead of 8 to 20): the rest was each MoE
layer giving the checkpoint's experts back (`release_copied`, a thread per layer, ~0.45 s of
system time a layer) while the next layers wrapped and released their buffers under the same
memory-map lock (a layer's tables 22 ms before the first releases started, 64 to 88 ms after).
The pages are now given back once the plan is built (`release_copied_later`, up to an eighth of
the machine's memory held meanwhile): the plan takes ~0.6 s, the prompt's first token comes
0.15 to 0.25 s sooner on this model (more on the others, see
[the performance notes](performance.md#metal-expert-tiles-round-10-one-copy-november-2026)), at
the cost of a higher peak footprint while the build lasts (36.9 GB against 21.9). The copies'
own 0.6 s stays: what was tried to make them cheaper (below the table in the performance notes)
did not.

**The scan.** Mamba-2's recurrence `S_t = exp(dt_t a) S_{t-1} + dt_t x_t B_t^T`, `y_t = S_t C_t`
ran token after token, a SIMD-group per state row (`dec_mamba2_t`): of 266 ms of GPU time for
1,024 tokens (`OXINFER_PF_PROFILE=1`, every op in a command buffer of its own) it took 88 ms, a
third. Prefill plans now run it in chunks of 64 tokens as products of 8x8 float32 SIMD-group
matrices (Mamba-2's SSD form, `src/metal_ssd.metal`): `pf_ssd_chunk`, a threadgroup per chunk
and head, computes `C B^T` masked by the decays `exp(cs_t - cs_s) dt_s` (cs the running sum of
`dt a`) times `X` (the chunk's own term) and the chunk's part of the state; `pf_ssd_state`, a
threadgroup per head and 16 state rows, walks the chunks in order, adds `exp(cs_t) C S_prev`,
the `D` skip and the gate, and carries the state. Per 2,048-token chunk the scan went from about
200 ms to 37 ms; the routed experts' grouped GEMMs (159 ms) and the Mamba-2 input projections
(63 ms) are now the largest. Heads of 64 and states of up to 256 take it (every Nemotron-H
release); `OXINFER_PF_SSD=0` keeps the token-by-token kernel. Earlier attempts at the
recurrence (8 rows per SIMD-group with B and C loaded once, inputs loaded ahead) were 1.1 to
2.2x slower.

The squared-ReLU experts had run on the pair kernels with the up matrix in both slots, reading
it twice; they now skip the second matrix (mode 9 of `mvx_*_pair` / `mvxt_*_pair`), the same
bits for half the work. Agreement (`OXINFER_GPU_DECODE_CHECK=1`, each step against the CPU from
the same state, 100 greedy steps after the CPU's prefill): mean KL 3.4e-3 (4.1e-3 before),
the same top token at every step; the CPU rounds the activations to int8 for the quantized
blocks. The prefill plan against the CPU's logits after the 3,056-token prompt: KL 1.5e-3, the
host path (GPU matmuls) 2.2e-3, the two 3.1e-4 apart, the same top token; with the chunked scan
2.5e-3, and on three other prompts of 2,263 to 2,860 tokens 1.6e-2 / 4.4e-3 / 1.0e-2 against the
token-by-token scan's 1.8e-2 / 4.0e-3 / 1.1e-2 (the two scans 2.7e-4 to 8.8e-4 apart; the scan
alone agrees with the recurrence to 4.8e-7 relative, `mamba2_chunked_scan_matches_recurrence`); the two paths'
greedy continuations stay on the same summary of the prompt, worded differently after a few
dozen tokens.

### The decode kernels' rounding

Over quantized matrices (`--quant q8` / `q4`, a saved copy, a GGUF file) the CPU's decode
kernels round each activation to int8 before its products, and CUDA's int8 matvecs do the
same (Metal's products are float). Until December 20 Nemotron-H did that in one plane, 7 bits
a value, where the other routed models take three
([platforms](platforms.md#the-cpus-own-rounding)). On this family one plane is as large an
error as `q8`'s own rounding of the weights. Nemotron-Labs Cascade 3 on an M3 Ultra's CPU,
the 161 positions of a text fed one token at a time, against the bf16 reference (mean KL, and
at how many positions the top token is the reference's):

| | one plane (before) | two | three (now) | float activations (one pass on the exact products) |
|---|---|---|---|---|
| the saved q8 copy | 2.8e-2, 138 | 1.40e-2, 141 | 1.41e-2, 142 | 1.41e-2, 142 |
| the saved q4 copy | 9.8e-2, 131 | 6.7e-2, 140 | 6.5e-2, 141 | 6.5e-2, 141 |
| Q4_K_M GGUF | 0.115, 128 | 0.105, 131 | 0.105, 129 | 0.105, 129 |

A reply's 24 steps after the thinking prompt, as q8: 8.3e-4 with one plane, 1.3e-4 with two or
three. [Nemotron-Labs-Image](nemotron-image.md)'s steps, which spread their probability over
196,560 visual tokens, were 6.5e-3 nats each from Metal's float products with one plane and
are 0.000000 from them with three (277 steps of an image); on a DGX Spark, where the device
rounds too, the two roundings were 1.56 nats apart one step after `<s>` and the load's check
took the device out of use.

So the model's steps take three planes on the CPU and on CUDA (`nemotron::DECODE_PLANES`; two
for the output head's input, whose rounding moves the logits and nothing after them).
`OXINFER_NEMOTRON_ACT_PLANES=1` is the rounding before (one digit for every product, or five:
dense projections, the experts' up, their down, a dense MLP's down, the head). What it costs,
decode tokens a second of a 256-token essay with one, two and three planes:

| | 1 | 2 | 3 |
|---|---|---|---|
| M3 Ultra CPU, the saved q4 copy | 55.0 | 54.8 | 53.4 |
| M3 Ultra CPU, the saved q8 copy | 46.0 | 45.7 | 45.4 |
| M3 Ultra CPU, Q4_K_M GGUF | 62.9 | 59.7 | 57.5 |
| DGX Spark CPU, `--quant q4` | 32.3 | 30.9 | 30.2 |
| DGX Spark CPU, `--quant q8` | 26.4 | 28.0 | 27.8 |
| DGX Spark CUDA, `--quant q4` | 57.6 | 59.8 | 57.9 |
| DGX Spark CUDA, `--quant q8` | 45.5 | 47.7 | 51.6 |

(The Spark's figures move by a few percent between runs: other work shares the machine.)
On the tiny checkpoint the device's steps are now 0.00000 nats from the CPU's in `q8` and
`q4` (0.0027 and 0.0014 with one plane), and
`nemotron::tests::decode_steps_round_activations_in_planes` holds the steps to the float
products.

**A prompt on the CPU is not changed, and is rounded the same way.** A language model's prompt
runs on the engine's default GEMM (`fast`: the activations in one int8 plane), and the 161
positions read as one pass are then 3.0e-2 (140 of 161) as q8, 9.6e-2 (134) as q4 and 0.114
(132) on the GGUF file, against 1.4e-2, 6.5e-2 and 0.105 with float activations.
`--prefill-gemm int8x2` (the server's `prefill_gemm`, `OXINFER_PREFILL_GEMM`) gives the float
pass's figures (1.40e-2 and 142, 6.5e-2 and 140, 0.105 and 131) and reads the 4,616-token
prompt at 397 tok/s where `fast` reads 560 on the M3 Ultra (`exact`: 252, `int8x3`: 289).
The generic loader's routed models and Inkling-2 take the precise prompt by default;
Nemotron-H keeps `fast` (a prompt 29% slower is past what precision is given here without
being asked). A device's prompt plans are not concerned (float or half-precision activations).

### Checkpoints

Told apart by their tensor names:

- the release (`backbone.layers.{l}.mixer.*`, one module per expert), which `save_pretrained`
  writes too;
- NeMo's speech LM export (`llm.model.layers.{l}.mixer.*`): Mamba's `A_log`, `D` and `dt_bias`
  under `_fp32_params`, and the experts stacked with the two matrix axes swapped
  (`gate_and_up_projs` `[128, 2688, 1856]`, `down_projs`). They are transposed into owned
  matrices at load, at the precision asked for: by their sizes 59 GB in bf16 on top of the
  mapped file (the test machine's 125 GB hold it), 30 GB with `--quant q8`, 15 GB with
  `--quant q4`; 53 to 69 s on 64 cores;
- llama.cpp GGUF files (`nemotron_h`, `nemotron_h_moe`), named onto transformers' tensors
  (`nemotron::gguf_name`): a block with key-value heads is attention, one with a feed-forward
  width and a router is MoE, the others Mamba-2; `ssm_a` holds `-exp(A_log)`. The `pixtral`
  pre-tokenizer is Mistral's tekken split. An MTP block stored after the model's is skipped.

`--quant q8|q4` quantizes the matrices of a bf16 checkpoint at load as for the other families,
and `--save-quantized DIR` writes the quantized copy. Under `q4` only the routed experts are
4-bit: the matrices every token goes through (Mamba-2's two projections, the attention's, the
shared experts, the head) and a saved copy's embedding table are q8, as in ggml-org's Q4_0
GGUF of Lightning (Q4_0 experts, Q8_0 elsewhere). They are 6% of the parameters and most of
the error: [the measurements on Cascade 3](#what---quant-q4-keeps-in-q8).
`OXINFER_NEMOTRON_KEEP=weight:q4` loads everything in 4 bits as before December 20 (parts of
tensor names with a precision each, `in_proj:bf16,lm_head:q8`, the first that matches).

Until December 20 a saved copy did not load ("cannot find the token embedding": the embedding
and the release's per-expert matrices were looked for under their float names only);
`nemotron::tests::saved_quantized_checkpoints_load` saves and reloads the tiny model in the
three layouts.

### Chat format

The templates are ChatML with three particulars. They always write a system turn, empty when
there is no system prompt and no tools (`<|im_start|>system\n<|im_end|>\n`). Tools are declared
in that turn as XML (`<function>`, `<name>`, `<parameters>` with one `<parameter>` per property,
the keys the template does not know as elements of their own) and called as Qwen 3.5 does,
`<tool_call><function=NAME><parameter=K>...`, the results returned as `<tool_response>` blocks.
The reply opens with `<think>`: `--think` leaves it open, without it the block is closed at once
(`<think></think>`), which is also how the templates write a past reply without reasoning.

The releases' templates differ in the details, and a checkpoint is rendered as its own template
does (`chat::NemotronChat::for_template`, told apart by a line each has alone; a checkpoint
without a template, or with another, as Lightning):

| | 3.5 Lightning, Transcribe | Nemotron 3 Nano | Nemotron-Cascade 2 | Nemotron-Labs Cascade 3 |
|---|---|---|---|---|
| the reply's opening with thinking | `<think>\n` | `<think>\n` | `<think>\n` | `<think>` |
| tool results | a `user` turn | a `user` turn | a `user` turn | a `tool` turn |
| the system prompt when none is given | none | none | "You are a helpful and harmless assistant." and a line forbidding tools | none |
| a past reply's reasoning `R` before its text `C` | `<think>\nR</think>C` | `<think>\nR\n</think>\nC` | `<think>\nR\n</think>\nC` | `<think>R</think>C`, both trimmed |
| reasoning of the replies before the last user message | dropped (`<think></think>`) | dropped | dropped | kept |

The last row is the templates' `truncate_history_thinking`, on by default in all but Cascade 3's:
`--keep-reasoning` (`ChatConfig::keep_reasoning`, a request's `truncate_history_thinking: false`
or `drop_thinking: false`) keeps the reasoning for the first three, `--drop-reasoning`
(`ChatConfig::drop_reasoning`, `truncate_history_thinking: true`) drops it for Cascade 3. A
dropped reply that called tools keeps its text (Cascade 3's and Nano's trimmed, Lightning's as
it is).

Every conversation is rendered whole, as the template renders it (not turn by turn: the
reasoning of a past reply and what is dropped depend on what follows). `tools/ref_nemotron_chat.py`
renders 42 conversations (system prompts, thinking on and off, tools with every kind of
parameter, calls with and without text and reasoning, several calls and results, kept and
dropped reasoning, a reply to continue) through each of the four templates with Jinja;
`tests/data/nemotron_chat.json` holds the 168 texts, which
`engine_chat::nemotron_tests::nemotron_conversations_match_the_templates` reproduces, and
`server::openai::tests::nemotron_cascade3_requests_render_as_the_template` through the bodies of
`/v1/chat/completions` (42) and `/v1/messages` (40: Anthropic's format has no place for a
reply's reasoning without a text or call after it).

A reply is split as the release's parser splits it (Cascade 3's
`scripts/nano_v3_reasoning_parser.py`, vLLM's DeepSeek-R1 parser with one change): with
thinking, the text up to `</think>` is the reasoning and the rest the answer, neither trimmed,
and a reply that never closes the block is all reasoning; without thinking, everything is the
answer. Tool calls are the `<tool_call><function=NAME><parameter=K>` blocks above (the model
card names vLLM's `qwen3_coder` parser for them).

What differs from the release, on purpose:

- Thinking is off unless asked for (`--think`, `think=on` in a server's model spec, a request's
  `enable_thinking` or `reasoning_effort`), as for every family here; the templates' own default
  is on.
- Cascade 3's template can also return tool results in a `user` turn (`render_tool_as_user`,
  off by default); that switch is not offered.
- Cascade 2's `reasoning_budget` (a line appended to the system prompt) is not written.
- Without thinking, a `</think>` the model writes anyway is left out of the answer; the
  release's parser would call what precedes it reasoning.
- A tool given with an empty description is declared without a `<description>` element, as a
  tool given without one (the templates would write an empty element for the former).
- The model card's sampling (temperature 1.0, top-p 0.95) is not applied by itself: the
  defaults are oxinfer's, as for every model.

[Runtime interventions](interventions.md#runtime-interventions-neuron-edits-steering-abliteration-sae-features):
the residual stream after the embeddings and after each block (there is no point inside a
block); neurons are the input of `down_proj` of a dense MLP, of the shared expert and of the
routed experts. Checked without a reference only.

## Nemotron-Labs Cascade 3

nvidia/Nemotron-Labs-Cascade-3-30B-A3B (13 shards, 63.2 GB in bf16, 31.6B parameters) is
Lightning's model with other weights: the same 52 blocks in the same order, no MTP head, no
`time_step_limit` in its config (so no clamp of the Mamba time step, as its own code has
none), `<|im_end|>` (11) as its end token, positions up to 1,048,576. Its
`modeling_nemotron_h.py` is Nemotron-Cascade 2's. It loads by repo id or by path, as bf16, with
`--quant q8|q4`, from a copy written by `--save-quantized`, and from its GGUF conversions:

```sh
./target/release/oxinfer --model nvidia/Nemotron-Labs-Cascade-3-30B-A3B --think --prompt "Is 91 a prime number?"
./target/release/oxinfer --model Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF:Q4_K_M --chat --tools
./target/release/oxinfer --model nvidia/Nemotron-Labs-Cascade-3-30B-A3B --mmap --quant q8 --save-quantized cascade3-q8
./target/release/oxinfer serve --model cascade=nvidia/Nemotron-Labs-Cascade-3-30B-A3B,think=on
```

Its prompts are its template's ([Chat format](#chat-format): `<think>` without a line break,
tool results in a `tool` turn, past reasoning kept). A raw completion (`--raw`,
`/v1/completions`) starts with `<s>`: the release's tokenizer puts it before plain text (its
post-processor; transformers, vLLM and llama.cpp feed plain text that way) and no chat template
writes it. Until December 20 oxinfer fed plain text without it, to every Nemotron-H; on 152
tokens of English text the reference gives a mean negative log-likelihood of 2.954 with it
and 3.009 without.

### Agreement on the real weights

`tools/ref_nemotron_h.py` is a numpy reference written from the model's definition, independent
of oxinfer and of PyTorch (the release's Python is read, never run): the weights as the shards
store them, every operation in float32, the recurrence one token after the other. It renders a
conversation with the release's own template (Jinja) and tokenizer (`tokenizers`), and
`examples/nemotron_check.rs` compares oxinfer with what it writes. Four inputs: a system
prompt and a question with thinking on (32 tokens) and off (33), each with the reference's own
24 greedy tokens fed one by one after it; a question with a tool declared, thinking off (301
tokens, 40 steps); and 161 tokens of English text after `<s>`, every position compared (no
chat format, the flat distributions of running text). M3 Ultra and a DGX Spark.

| oxinfer | chat prompts' last 16 positions: largest logit difference, mean KL, same top token | their 24 decode steps | 161 positions of text: mean KL, same top token |
|---|---|---|---|
| CPU, bf16 (both machines) | 9.9e-5, 8.5e-11, 16/16 (the tool prompt: 1.0e-4, 3.6e-10, 4/4) | 4.4e-5, 3.7e-12, 24/24 (9.5e-5, 4.7e-11, 40/40) | 1.2e-10, 161/161 |
| CPU, bf16, with transformers' time step floor (0.001) | 4.43, 8.8e-2, 15/16 | | 0.21, 120/161 |
| Metal, bf16 | 0.87, 3.3e-3, 16/16 | 0.68, 3.0e-6, 24/24 | 3.4e-3, 155/161; read one token at a time (the decode plan) 5.0e-10, 161/161 |
| CUDA, bf16 | 0.31, 1.1e-4, 16/16 | 0.68, 4.4e-6, 24/24 | 4.0e-3, 157/161; one token at a time 4.2e-6, 161/161 |
| CPU, `--quant q8` | 1.28, 6.5e-3, 16/16 | 1.55, 5.9e-5, 24/24 | 1.3e-2, 141/161 |
| CUDA, `--quant q8` | 1.36, 8.5e-3, 15/16 (the host's pass, before the prompt plan: 1.28, 6.5e-3, 16/16) | 1.56, 7.8e-5, 24/24 | 1.3e-2, 140/161; one token at a time 1.3e-2, 142/161 |
| CPU, the saved q8 copy | 1.24, 6.6e-3, 15/16 | 1.59, 1.3e-4, 24/24 | 1.4e-2, 142/161 |
| CPU, `--quant q4` | 3.31, 3.3e-2, 15/16 | 4.35, 4.3e-3, 24/24 | 6.6e-2, 141/161 |
| Metal, `--quant q4` | 3.32, 3.3e-2, 15/16 | 4.40, 3.9e-3, 24/24 (thinking off: 4.1e-2) | 6.6e-2, 139/161 |
| CUDA, `--quant q4` | 3.09, 4.0e-2, 15/16 (the host's pass: 3.31, 3.3e-2) | 4.37, 4.2e-3, 24/24 (thinking off: 4.0e-2) | 6.7e-2, 140/161; one token at a time 6.6e-2, 141/161 |
| CPU, the saved q4 copy | 3.31, 3.3e-2, 15/16 | 4.05, 5.3e-3, 24/24 | 6.5e-2, 141/161 |
| CPU, Jpluethe's Q4_K_M GGUF (other weights than the reference's: the file's own rounding) | 4.19, 4.2e-2, 15/16 | 3.47, 1.1e-2, 23/24 (thinking off: 4.4e-2, 21/24) | 0.105, 129/161 |
| CUDA, the same file | 5.03, 3.6e-2, 15/16 | 3.67, 9.6e-3, 24/24 | 0.110, 131/161; one token at a time 0.105, 130/161 |
| Metal, the same GGUF | 4.20, 4.2e-2, 15/16 | 3.40, 1.2e-2, 23/24 (thinking off: 4.4e-2, 21/24) | 0.106, 130/161 |

The q8, q4 and GGUF rows on the CPU and on CUDA are with the decode steps' activations in
three planes ([the decode kernels' rounding](#the-decode-kernels-rounding); with one, the
q8 steps were 8.7e-4 where they are 5.9e-5), and the CPU and CUDA columns then agree to the
last digit shown. The tool's prompt passes run on the exact products; a prompt from the
command line or a server on the CPU is rounded more (the same section).

In bf16 the CPU is the reference to float32 rounding, and the floor rows show that the floor
of transformers' own Nemotron-H code is not this release's arithmetic: applying it moves the
logits by up to 4.4. A device's one-token steps are the reference's too; its prompt plans
(half-precision activations in their matrix products, on Metal and on CUDA alike, as for
every family: [platforms](platforms.md)) are 3e-3 to 4e-3 nats from it on running text, and
CUDA keeps the attention's keys and values in half precision (the 4e-6). From the command
line (`--temp 0`, the same two questions), the prompt ids are the reference's and so are the
24 tokens of the reply: in bf16, `--quant q8` and `--quant q4`, on the CPU, on Metal and on
CUDA, from the saved copies and again loaded by repo id from a cache directory (with the
activations in one plane `--quant q4` on the Spark's CPU parted from them at the twelfth
token, a near tie; the Q4_K_M GGUF has other weights and parts after 5 to 6, on the CPU and
on Metal alike).

#### What `--quant q4` keeps in q8

With every matrix in 4 bits (the load until December 20) the model was 0.34 nats from the
bf16 one over the 161 positions of text, the same top token at 105 of them, and its replies
parted from bf16's after two tokens. Where the error comes from, each group loaded in q8
with the rest in q4 (`OXINFER_NEMOTRON_KEEP`), M3 Ultra:

| in q8 | mean KL, same top token of 161 | GB read a token | Metal decode | CPU decode |
|---|---|---|---|---|
| nothing (all q4) | 0.340, 105 | 1.81 | 147 tok/s | 74 to 76 |
| the routed experts only (85% of the parameters) | 0.316, 109 | | | |
| Mamba-2's output projections and the attention | 0.221, 117 | 2.03 | 144 | 70 |
| and Mamba-2's input projections | 0.130, 132 | 2.39 | 137 | 62 |
| and the shared experts | 0.085, 139 | 2.65 | 137 | 58 |
| and the head: every matrix but the routed experts (the load now) | 0.066, 141 | 2.85 | 133 | 55 |
| everything (`--quant q8`) | 0.013, 141 | 3.62 | 132 | 46 |

No single group carries it (each alone leaves 0.26 to 0.33); the matrices every token goes
through carry it together, and the routed experts, most of the file, almost none. So
`--quant q4` keeps those matrices in q8, as ggml-org's Q4_0 conversion of Lightning does
(Q4_0 experts, Q8_0 elsewhere): the same top token as q8 as often, 2.85 GB read a token
instead of 1.81, a file of 18 GB instead of 17. The price is speed where decoding is bound
by memory bandwidth: 9% on Metal, 25 to 28% on the CPUs and on the Spark's CUDA (58 tok/s
against 80), still 1.2 to 1.3 times `--quant q8` there. A copy saved with its embedding
table in 4 bits was at 0.131, 133 (the load from bf16 keeps the table in bf16): saved copies
store the table in q8 (0.065, 141). `OXINFER_NEMOTRON_KEEP=weight:q4` is the old load.

**What differs from the release's code**, besides the chat format's list above:

- The release's PyTorch fallback for several tokens (no `mamba_ssm` kernel) gives head `h`
  the `B` and `C` of group `h % 8`; its own cached one-token step, the Mamba kernels, llama.cpp
  and oxinfer give it group `h // 8`. A prompt run through that fallback is therefore not the
  model the cached steps continue. oxinfer and the reference follow the kernels.
- No time step floor (above).

### Tools and reasoning

With thinking on, the model reasons, then calls: asked "What is 17 * 23 + 5? Use the
calculator." with a `calculate` tool it writes one call (`expression: 17 * 23 + 5`), and after
the result "The result of 17 * 23 + 5 is **396**.", through `/v1/chat/completions` and
`/v1/messages`, streamed and not, on Metal and on CUDA, in bf16, q8 and q4. With thinking off
the same request is answered without a call ("The result of 17 * 23 + 5 is 400." in bf16; a
weather question with a `get_weather` tool gets an invented forecast; the 4-bit forms write
a call in a syntax of their own, `<function=calculate>` or `<|tool_calls>`, which is text):
that is the model, not the prompt. At the first position of the reply the reference's two
best logits are `<` (24.46) and `The` (24.42), `<tool_call>` has a probability of 0.056, and
the reference's own greedy reply is a malformed call (`<|tool_call>>`, then the end token).
For automatic tool choice, keep thinking on as in the model card.

When a call is mandatory, set `tool_choice` to `"required"` or name the
function. Constrained decoding then enforces the call syntax and the
supported part of the [parameter schema](server.md#structured-outputs-forced-tool-calls-and-log-probabilities).
On the converted Cascade 3 Q4 weights on a Threadripper 9970X, three
greedy requests with thinking off each produced one complete call and
an end-of-turn token. Both `NemotronModel::forward` and `Engine::send`
passed the same three requests with the Cascade 3 template and one tool
per request. The engine used 12 CPU threads and mapped weights.

| Request | Constraint | Parsed arguments |
|---|---|---|
| Calculate 17 × 23 + 5 | Expression of 1–72 characters | `{"expression":"17 * 23 + 5"}` |
| Get the 3-day forecast for Paris | City of 2–30 characters, integer days from 1 to 7 | `{"city":"Paris","days":3}` |
| Look up ZIP code 75001 | Five-character string through a local `$ref` | `{"zip":"75001"}` |

With automatic choice, the same three requests produced all three
calls and the arguments above when thinking was on. With thinking off,
only the weather request produced a call. The model answered the
arithmetic question with 400 and said it would look up the ZIP code
without calling the tool. These were greedy `Engine::send` runs on
the same CPU Q4 checkpoint, with a fresh conversation for each request.

The application runs the tool and returns its result. After the required
calculator call the test changed the choice to `ToolChoice::Auto` and passed
`396` to `Engine::send_tool_results`. The engine reused 309 prompt
tokens and answered `17 * 23 + 5 = **396**` without another call.

Saving a [session snapshot](sessions.md#resuming-a-pending-tool-call)
after the calculator call and restoring it before supplying the result
gave the same 16 generated tokens, log probabilities and 377 context
tokens as the uninterrupted run. The restored run read the 362-token
prompt again. Without the saved messages the answer text agreed, but
the history had only 375 tokens and the log probabilities differed.

A separate JSON schema request with `no_repeat_ngram_size=8` required
a city of 2–20 characters and integer days strictly between 0 and 8.
The engine returned `{"city": "Paris", "days": 3}`. All 120 tokens in the three required calls,
the reply to the calculator and the JSON reply, including stop tokens, had finite
log probabilities for the chosen token and the top five alternatives.

### GGUF conversions

In the December 20 survey of 48 conversions (13 repositories, headers
only), 47 gave the original 52 blocks and the template's 17 prompt tokens.
Some write four sizes even for a matrix (`[1, 1, 131072, 2688]` in
synthetic0x's two-part BF16 file). Others have layers whose tensors are
all outside the first shard. The loader handles both. The embedded
template selects Cascade 3's chat format.

**ShimQuant on the CPU.** The remaining layout, BoldingBuilds'
ShimQuant, now loads too. These files pad matrix rows to complete
256-weight blocks for K and IQ quants. The loader checks the original
widths in `lattice.pad.orig_ne0.*`, keeps the quantized matrices as
stored and adds zeroes to each input row. For example, the residual
stream still has 2,688 values even where a matrix stores 2,816 columns.
Only the matrix inputs grow. The device plans require the original
widths, so this layout runs on the CPU, including with `--stream`.

Two BoldingBuilds conversions ran on a Threadripper 9970X with 12 threads.
The same 85-token prompt asked for two sentences on why the sky looks
blue. For each file the greedy answer matched byte for byte between
`--mmap` and `--mmap --stream --cache-budget-gb 3`.

| Community checkpoint | File size | Decode tokens |
|---|---:|---:|
| Cascade3-30B-A3B-Abliterated-recipeM-ShimQuant | 11.2 GB | 67 |
| Nemotron-3.5-Lightning-30B-A3B-ShimQuant-IQ3_XXS | 12.6 GB | 56 |

The abliterated checkpoint has modified weights. The NVIDIA Cascade 3
results elsewhere on this page refer to the original model. Unit tests
also compare a small model before and after padding with nonzero values,
including Q8_0 experts and simultaneous sessions.

Jpluethe's Q4_K_M (24.5 GB; 25
matrices in Q8_0, 110 in Q5_0, the experts in Q4_K) ran on its real weights (the tables above
and below); `:Q4_0-experts-Q8_0` of the same repository is 18.9 GB (its name ends in `Q8_0`:
ask for it by its whole tag). On a DGX Spark's CUDA device the Q4_K_M file's prompts run on
the prefill plan (1,774 tok/s on the 4,616-token prompt, the passphrase found) and it decodes
at 62 to 66 tok/s; `oxinfer doctor` agrees with the CPU on every pass (0.0030 nats at most),
`OXINFER_CUDA_WRONG=1` is caught at load (47.79 nats) with the CPU's reply after, and the
server's checks pass as on the other forms. Its greedy reply parts from the CPU's at the
sixth token (the place where this file parts from the bf16 reply, a near tie: the steps
themselves are within 1e-8 nats of the CPU's, `OXINFER_GPU_DECODE_CHECK=1`, and the CPU gives
its own reply with every prompt GEMM); on Metal it is the CPU's. llama.cpp itself adds `<s>` before a chat prompt for these files
(`add_bos_token`), which the release's template and oxinfer do not.

MLX, oMLX and exl3 conversions are not read (no loader for those layouts of this family).

### Speed and memory

Greedy, one run each; "prompt" is a 4,616-token prompt (a text with a passphrase in its
middle, asked for at the end: every row answers `violet-otter-7391`), "decode" 256 tokens of
an essay. Peak memory is the process's peak footprint (macOS).

**M3 Ultra (96 GB), Metal**

| | load | prompt | decode | peak |
|---|---|---|---|---|
| bf16 | 12.5 s | 2,330 tok/s | 90 tok/s | 66.0 GB |
| `--quant q8` | 39 s | 2,743 | 132 | 101 GB without `--mmap` (the bf16 file in memory beside the q8 matrices: more than the machine has), 37.9 GB with it |
| `--quant q4 --mmap` | 4.2 s | 2,820 | 133 | 21.6 GB |
| the saved q8 copy (33 GB) | 7.1 s | | 133 | 35.6 GB |
| the saved q4 copy (18 GB) | 1.2 to 2.5 s | | 137 | 21.7 GB |
| Q4_K_M GGUF | 4.7 s | 2,617 | 135 | 27.2 GB |

A 13,221-token prompt in bf16: 2,292 tok/s, the passphrase found.

**M3 Ultra, CPU (32 threads)**

| | prompt | decode | peak |
|---|---|---|---|
| bf16 | 254 tok/s | 19 tok/s | 63.9 GB |
| `--quant q4 --mmap` | 556 | 54 | 19.7 GB |
| the saved q4 copy | | 54 | 19.3 GB |
| the saved q8 copy | | 46 | 35.9 GB |
| Q4_K_M GGUF | 544 | 57 | 25.2 GB |

`--quant q8|q4` of the 63 GB release needs `--mmap` on a machine of 96 GB (or a saved copy):
without it the load holds the bf16 file and the quantized matrices together, and a q8 run on
the CPU was then 3 times slower than it should be (compressed memory).

**Threadripper 9970X, CPU (eight threads)**

The 128-wide Mamba-2 state update uses eight running sums on AVX2.
On AVX-512F four state rows share each load of B and C. Each row
adds the low eight products and then the high eight to keep the
original floating-point order.

On the saved Cascade 3 Q4 checkpoint the prompt profiler's
`attention` category, which includes the 23 Mamba-2 cores and six
attention blocks, went from **8.43 to 3.53 ms per call**. These are
medians of four runs per build on the shared host, alternating A, B,
B, A twice. Both builds used the `ci` profile without default features
and cores 0–7. Whole-prompt throughput ranged from 76 to 147 tok/s
before and 133 to 164 tok/s after. Model reads and host load varied.
Decode was comparable at 9.4–10.5 and 8.4–10.4 tok/s.

```sh
taskset -c 0-7 target/ci/oxinfer --offline --raw --model "$CASCADE_Q4" \
    --device cpu --threads 8 --mmap --prompt-cache none --no-lookup \
    --temp 0 --max-tokens 12 -p "$(head -c 1490 tools/bench/corpus.txt)" --profile
```

All eight replies matched. Separately, every hidden row and logit
of 64 prompt tokens in chunks of 7 or 64, plus four teacher-forced
steps' logits, matched the prior build byte for byte in each test
with AVX-512 and with `OXINFER_SIMD=avx2`.

**DGX Spark (GB10, 121 GB unified, 20 cores), `--mmap`**

| | load | prompt | decode | device memory |
|---|---|---|---|---|
| CUDA, bf16 | 0.2 s (the file in the page cache) | 835 tok/s; 1,198 on the 13,221-token prompt | 31 tok/s | 61.0 GB (the machine's available memory falls by as much: the mapped file is page cache) |
| CUDA, `--quant q8` | 16 s | 1,566 (the prefill plan; 490 to 910 in the first runs after a build; the host's pass before it: 140 to 400; the CPU alone: 268) | 46 to 52 | 35.5 GB with the prompt plan (34.5 without), beside 30 GB of q8 matrices on the host |
| CUDA, `--quant q4` | 10.5 s | 2,243 (the same; 385 to 665 in the first runs; before: 260 to 480; the CPU alone: 352) | 56 to 58 | 19.6 GB (18.6 without), beside 19 GB on the host |
| CUDA, Q4_K_M GGUF | 0.3 s | 1,774 (its experts have a kernel over a step's tokens: the prompt is on the prefill plan) | 62 to 66 | 24.4 GB peak in the process |
| CPU, bf16 | 0.2 s | 154 | 16 | |
| CPU, `--quant q4` | 10.5 s | 352 | 30 | |
| CPU, Q4_K_M GGUF | 7.2 s | 354 | 34 | |

Before December 20 the CUDA rows were the CPU's (the plans declined the model).

**Requests at once** (an isolated server, `--parallel 8`, eight different essays of 200
tokens, greedy; tokens a second in all, and each reply compared with the one its request
gets alone: the same in every cell):

| | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| M3 Ultra Metal, bf16 | 89 | 131 | 167 | 175 |
| M3 Ultra Metal, the saved q4 copy | 135 | 189 | 215 | 271 |
| M3 Ultra Metal, Q4_K_M GGUF | 134 | 144 | 181 | 213 |
| DGX Spark CUDA, bf16 | 33 | 43 | 56 | 64 |
| DGX Spark CUDA, `--quant q8` | 48 to 54 | 53 to 71 | 77 to 85 | 91 to 95 |
| DGX Spark CUDA, `--quant q4` | 58 | 80 | 101 | 115 |
| DGX Spark CUDA, Q4_K_M GGUF | 67 | 92 | 112 | 125 |
| M3 Ultra CPU, the saved q4 copy | 53 | 69 | 81 | 85 |
| M3 Ultra CPU, Q4_K_M GGUF | 57 | 69 | 73 | 70 |
| M3 Ultra CPU, bf16 | 31 | 37 | 49 | 50 |
| DGX Spark CPU, `--quant q4` | 28 | 34 | 38 | 41 |
| DGX Spark CPU, Q4_K_M GGUF | 30 | 35 | 38 | 36 |

The requests share a step (`TextLm::forward_batch`; until December 20 they took turns, one
step each, and the total stayed what one request gets: 56 at every width on the M3 Ultra's
CPU with the saved q4 copy, 30 on the DGX Spark's). On a device: up to 16 sessions in its
plan for several conversations, which CUDA did not have for this family. On the CPU: up to 7
sessions in bf16, 15 with quantized matrices (q8, q4, GGUF), as rows of one pass on the
decode kernels, the matrices every token goes through read once for all of them, and what
is a session's own (its Mamba-2 convolutions and states, its attention over its own cache,
its routed experts) row by row. Either way each row has the bits of its session's step
alone (`gpu_nemotron_short` on the devices,
`nemotron::tests::requests_at_once_read_the_weights_once_on_the_cpu`). The CPU gains less
than a device, since the routed experts, most of what a step reads, stay a read per request
(and with three planes of activations a wide pass costs more than with one: 8 requests of
the saved q4 copy made 105 tokens a second in all before the planes, and the GGUF file's 8
make no more than its 4).

### The server

An isolated `oxinfer serve` (`--parallel 8`, greedy requests), with the bf16 release, the
saved q4 copy and the Q4_K_M GGUF on Metal, and with bf16, `--quant q8`, `--quant q4` and
the Q4_K_M GGUF on CUDA: the same request twice gives the same reply; streamed replies are the unstreamed ones
(text, reasoning, tool calls, on both APIs); `/v1/messages` gives the reasoning as a
`thinking` block equal to `/v1/chat/completions`' `reasoning_content`; a second turn after a
reply with reasoning works; a raw completion returns its text and the log probabilities of
its tokens (prompt of 6 tokens for 5 of text: `<s>`); and 1, 2, 4 and 8 requests at once each
get the reply they get alone (the same checks pass on the M3 Ultra's CPU with the saved q4
copy and with the GGUF file). One defect of the server showed here and is fixed: a
`/v1/messages` reply cut inside its reasoning by `max_tokens` had an empty `text` block after
its `thinking` block when unstreamed, and none when streamed.

### Device self-check

`oxinfer doctor` on Metal: every pass within rounding of the CPU (bf16: at most 0.00009 nats;
the saved q8 copy 0.0085, the saved q4 copy 0.0099, the GGUF 0.012: a prompt plan's
half-precision activations); on CUDA: bf16 at most 0.00029 nats, `--quant q8` 0.00003 and
`q4` 0.00013 (the steps 0.00000: the int8 matvecs round the activations as the CPU's kernels
do, in the same three planes; the rest is the prompt plan's half precision). With `OXINFER_METAL_WRONG=1`
the load's check catches the device (42.65 nats at the first compared position in bf16,
41.42 for the GGUF), with `OXINFER_CUDA_WRONG=1` too (47.80 nats in bf16, 47.85 as q8, 46.88
as q4); the run goes on on the CPU and gives the CPU's 24 tokens.

## Speech to text (Nemotron 3.5 Transcribe)

A speech LM: the audio becomes soft tokens that take the place of `<|audio|>` tokens in the
prompt of the language model, which then writes the transcript. The audio side follows
transformers' `Nemotron3_5TranscribeForConditionalGeneration`, a port of NeMo's
`AudioPerceptionModule` with its `ParallelExpertEncoder`:

- **Features**: pre-emphasis 0.97, a centered STFT (512 points, a 25 ms Hann window every 10 ms),
  128 Slaney mel bins of the power spectrum, `ln(x + 2^-24)`. The window and the filter bank are
  the checkpoint's own bf16 tensors. `samples / 160` frames are valid; nothing is normalized
  here.
- **Speech recognition encoder** (600M): the features normalized per mel bin over the recording,
  eight frames stacked per position (80 ms, 12.5 positions per second) and projected to 1280; 32
  pre-norm transformer layers with LayerNorm on the queries and keys of each head, rotary
  positions on half of each head, and GELU MLPs. A recording longer than 500 positions (40 s) is
  encoded in chunks of 500 that see 50 positions of context on each side.
- **Speaker encoder** (Nemotron 3 Diarization, a streaming Sortformer, 99M): the raw features
  through 31 layers of 512 of the same kind, a projection to 192, a sub-pixel convolution back to
  one frame per 10 ms and a two-layer head give the activity of up to eight speakers in order of
  arrival. Chunks after the first also attend to positions kept from the earlier ones: a FIFO of
  the latest 40, and the arrival-order speaker cache of 188 the FIFO overflows into, compressed
  to its best-scored positions per speaker (log-odds of the speaker with the others silent,
  boosted for the strongest, a silence slot per speaker).
- Each position's speaker activities (mean probability over its eight frames, above 0.5) go
  through a LayerNorm and select fixed sinusoidal speaker embeddings, added to the LayerNorm'd
  encoder output; a linear projection to 2688 gives one soft token per position.

The prompt is NeMo's training prompt through the chat template: an empty system turn, the
instruction, a space and the audio tokens in the user turn, and a reply that opens with a closed
`<think></think>`. The default instruction is the model card's verbatim transcription prompt
(`Audio transcription. Language: as spoken. Wording: verbatim, including fillers and repetitions.
Formatting: punctuation and capitalization. Output: transcript only.`). Decoding is greedy up to
`<|im_end|>`, at most twice the audio tokens plus 64 tokens, and the model card's loop guardrail
is applied to the text (a character repeated more than 20 times, or a block repeated 20 times,
becomes one copy).

The same commands as [Whisper](whisper.md#speech-to-text-whisper), with these differences:

| | |
|---|---|
| `--transcribe FILE` | the whole recording is one prompt and one segment (the model card allows up to an hour; nothing longer than 97.6 s was tried); several files are transcribed one after the other |
| `--initial-prompt TEXT` (the server's `prompt`) | replaces the instruction: any prompt of the model card (omit fillers, context terms, speaker tags `<spk:N>`, a translation into another language, a question about the audio) |
| `--translate` (`/v1/audio/translations`) | `Please translate the given speech to English.` |
| `--language` | not used: the model transcribes the language as spoken and does not report one |
| `--timestamps`, `--format srt\|vtt`, `verbose_json` | one segment or cue from 0 to the end of the recording |
| `--word-timestamps` | refused: the word timestamp head is not read (below) |
| `--beam`, `--best-of`, `--fallback`, `--prefix`, `--condition-on-prev` | Whisper's; refused or without effect |
| `--temp T` | samples at that temperature instead of greedy decoding |
| `--quant q8\|q4` | the language model's matrices; the encoders stay bf16 |

Through the library, `whisper::Transcriber` loads either family (`info().family`), and
`Transcriber::speech_lm()` gives the `nemotron_asr::SpeechLm` for requests beyond transcription
(a system prompt, reasoning, a token callback).

Not done:

- **Word timestamps and diarization output.** The checkpoint has a CTC head for them
  (`ctc_timestamp.*`: a transposed convolution, two transformer layers and a classifier over a
  23,862-piece SentencePiece vocabulary, on the speech encoder's states), which transformers
  force-aligns the transcript on (`align_word_timestamps`, with the speaker activities). Neither
  the head nor the alignment is implemented, so there are no word or segment times, and the
  speaker activities are used inside the model only.
- **MTP speculative decoding** (the checkpoint's `llm.mtp.*`, a repeated layer trained for two
  predict depths) and the DFlash2 draft; see the language model's list above.
- **Batching**: several recordings are transcribed one after the other.
- **Audio in a chat** (`--audio` with `--prompt`, the server's chat endpoint with audio parts).
- The FP8 and NVFP4 variants of the checkpoint were not looked at.

## Agreement

transformers 5.24 (the commit that adds `nemotron3_5_transcribe`), float32 on the CPU, eager
attention.

### Tiny random checkpoints

`tools/nemotron_tiny.py` (the language model: 11 blocks of every type, Mamba-2 over several scan
chunks with heads below the time step floor, grouped-query attention, MoE and a dense MLP)
compared by `examples/nemotron_check.rs`; weights rounded to bf16 so that oxinfer's bf16 matmuls
are exact.

`nemotron_check` runs the three combinations: transformers' floor in every pass (its uncached
forward), the floor in the prompt only (its cached decoding), and no floor (oxinfer's default).

| check, with transformers' floor | prefill: max logit diff / mean KL | 16 greedy decode steps: cached, uncached |
|---|---|---|
| the release's layout, 150 tokens | 2.6e-6 / 1.0e-13 (150/150 top-1) | 2.6e-6, 1.8e-6 (16/16) |
| 150 tokens in passes of 7, of 1 | 3.1e-6, 3.1e-6 | 2.7e-6, 1.8e-6 |
| the module's own layout (stacked experts) | 2.6e-6 | 2.6e-6, 1.8e-6 |
| NeMo's layout (experts transposed at load) | 2.6e-6 | 2.2e-6, 2.2e-6 |
| as a GGUF (`tools/nemotron_gguf.py`) | 2.4e-6 | 2.6e-6, 1.9e-6 |
| the release's tokenizer and chat template, 33 tokens (`--tokenizer DIR --chat FILE`) | 3.3e-6 / 1.1e-13 (33/33) | 3.4e-6, 3.8e-6 (16/16) |

The greedy tokens are the reference's at every step. Without the floor the same checkpoint is
1.05 away from transformers over the prompt (145/150 top-1) and 0.38 over the decode steps: its
`dt_bias` is drawn so that some heads sit below the floor, which is what makes the rows above a
test of it.

The command line end to end on the last checkpoint: the prompt text is the template's, its 33
token ids are the reference tokenizer's, and the 16 greedy tokens are the reference's (this
prompt is too short for the floor to change a token).

llama.cpp (master, CPU) reads the tiny GGUF (without the dense MLP block, which its
`nemotron_h_moe` does not have), which makes `tools/nemotron_gguf.py`'s layout the published
one. Over the prompt's last position and 16 greedy steps its logits are within 2.7e-2 of
oxinfer's unclamped ones (mean KL 4.7e-6, 17/17 top-1) and within 8.9e-2 of transformers' (mean
KL 4.7e-5): it does not floor the time step either. The remaining 2.7e-2 was not traced.

`tools/nemotron_asr_tiny.py` (the whole speech model: the real feature extractor, both encoders
with two layers each and chunks of 20 positions, so that 9.3 s of synthetic audio take 6 chunks
with context, fill the FIFO and compress the speaker cache; the projection; a 7-block language
model), compared by `examples/nemotron_asr_check.rs`:

| | max difference (largest value) |
|---|---|
| log-mel features, 936 frames | 5.3e-4 (16.6); mean 1.7e-6 |
| speech encoder states | 5.3e-5 (4.4) |
| speaker logits | 2.3e-4 (114) |
| soft tokens | 6.8e-5 (9.0) |
| logits over the 134 prompt positions (117 audio), with transformers' floor | 2.1e-5, mean KL 5.1e-12, 134/134 top-1 |
| 12 greedy steps after it (cached, no floor) | 6.0e-6, 12/12 |
| the same without any floor (the default) | 5.4e-3 and 1.4e-2, 134/134 and 12/12 |

### The real weights

nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B (67.5 GB) against transformers on the CPU
(`tools/ref_nemotron_asr.py`: the audio tower in float32, the language model in bf16, activations
included, so its logits are bf16 numbers: steps of 0.5 at the size of the top logits), compared
by `examples/nemotron_asr_check.rs` with oxinfer's weights in bf16 and its arithmetic in float32.
Two recordings of the model card: `en-Alice_woman.wav` (9.3 s, one speaker, 116 audio tokens,
one encoder chunk, the default prompt) and `diarization_example.mp3` (97.6 s, seven speakers
active, 1220 audio tokens, three encoder chunks, the speaker cache filled and compressed, the
model card's speaker-tag prompt).

| | 9.3 s | 97.6 s |
|---|---|---|
| log-mel features: max difference (largest value 16.6) | 2.9e-4, mean 1.4e-6 | 2.3e-4, mean 1.0e-6 |
| speech encoder states (largest value 19) | 1.9e-5 | 4.0e-4 |
| speaker logits (largest value 39) | 5.0e-5 | 2.3e-4 |
| soft tokens (largest value 3.7) | 2.3e-6 | 1.7e-4 |
| with transformers' floor: logits of the last 4 prompt positions, mean KL | 8.2e-3 (4/4 top-1) | 2.5e-4 (4/4) |
| the reference's greedy tokens fed one by one: mean KL, same next token | 9.8e-7, 34/34 | 9.3e-3, 510/518 |
| without the floor (the default): prompt positions, mean KL | 0.28 (4/4) | 2.9e-2 (4/4) |
| the reference's tokens fed one by one: mean KL, same next token | 4.1e-5, 34/34 | 3.8e-2, 502/518 |

The audio side is the reference's to float32 rounding. The language model follows transformers
when given its floor: the 8 of 518 next tokens that differ on the long recording are all places
where the reference's two best logits are within 2.0 of each other (three of them exact bf16
ties). Without the floor 16 differ, with margins up to 3.5: the floor is a real difference
between transformers and NVIDIA's stack, not noise.

Transcripts, decoding freely on the CPU:

- The 9.3 s recording gives the reference's text exactly, in bf16, `--quant q8` and `--quant
  q4`, on the command line and through the server (json, text, verbose_json, srt):
  "So just to clarify, we've had nineteen to twenty year olds on our podcast so far, and if you
  don't mind me asking, how old are you?" With `prompt=Please translate the given speech to
  French.` the server answers "Juste pour préciser, nous avons déjà eu des jeunes de dix-neuf à
  vingt ans sur notre podcast. ..."; `/v1/audio/translations` gives the English text again.
- The 97.6 s recording (bf16, the default, so without transformers' floor) gives a
  speaker-tagged transcript of 513 tokens against the reference's 518. It differs from
  transformers' in capitalisation ("Nematron Three", "Voice"), in the spelling of two names
  nobody could know ("QTie" for "QT Py", "Raspie" for "Raspbi"), in one word ("knows" for
  "names") and in the passages where several voices talk over each other, which the two
  transcribe differently: 344 words against 350, 90% of them the same in sequence. This
  transcript was not compared with NeMo or vLLM, which could not be run here (they need a GPU
  that holds the model), so which of the two is closer to NVIDIA's own output is not
  established.

Speed on 64 x86 cores (CPU; the language model is not run on the 16 GB GPU): the checkpoint loads
in 53 to 69 s (the experts are transposed, and quantized with `--quant`); the 9.3 s recording
takes about 0.4 s in the encoders and 4.3 s (q8) or 2.8 s (q4) in the language model, 1.6 to 3
times real time; the 97.6 s one 6.6 s and 78 s in bf16 (1280 prompt tokens, then 513 tokens at about 8
per second), 1.2 times real time.

**On a DGX Spark's CUDA device** (since December 20; before, the language model ran on its
CPU): as `--quant q8` and `q4` the 9.3 s recording gives the CPU's transcript (1.3 s in all
as q4, 7 times real time); the load's check runs (`OXINFER_CUDA_WRONG=1`: caught one step
after `<s>`, 78.6 nats, and the CPU's transcript after); `oxinfer doctor` as q8 reads
0.00005 nats at most. The 97.6 s recording as q8 is transcribed in 18.7 s (505 tokens, 5.2
times real time; the CPU: 28 s, 502 tokens, 3.5 times). Its transcript is not the CPU's to
the end, and neither is the CPU's own from one prompt GEMM to another:

| the 97.6 s recording, q8 | words | the same text as the CPU's exact prompt up to character |
|---|---|---|
| CPU, `--prefill-gemm exact` or `int8x2` (the same text) | 350 | |
| CPU, the default (`fast`) | 351 | 1104 (a speaker tag inside the passage where the voices overlap) |
| CUDA, the prompt on its plan | 352 | 1319 |
| CUDA before the prompt plan took q8 experts (the host's pass, products on the device) | 348 | 248 (the name: "Qtile" for "Qtie", one of the two nobody could know) |

**In bf16 the device does not take the model there.** NeMo's export stores the experts with
their axes swapped, and they are transposed into the host's own memory: 63 GB of the machine
after the load, where a mapped checkpoint's pages are given back. The device's copy is 62 GB
more, in the same 131 GB. Tried, it loaded in 263 s (the CPU: 89 s), the process reached
118.7 GB, and the machine was left with 1 GB free and its 15 GB of swap full. A device that
shares the host's memory now takes a Nemotron-H model only if its copy leaves an eighth of
the machine available (`nemotron::unified_room`); otherwise the model computes on the CPU
and the load says so:

```
[device: cpu for this model: the cuda (sm_121)'s copy of its weights (62.4 GB) would leave the machine 4.8 GB of its 131 GB (67.2 GB are available beside what the host holds; --quant q8 or q4 takes less of both)]
```

The run is then the CPU's (the same transcript, 61 GB left available at the lowest, no
swap). When loaded for chat, the model reports `cpu` in `Engine::info()`, the server's Status
view and `/v1/cluster`. The engine skips the device self-check for this model. Other models in
the same process still have the GPU.

Cascade 3 and Lightning in bf16 are not concerned (their files are mapped, 56 GB stay
available beside the device's copy), nor is any `--quant`. `OXINFER_NEMOTRON_DEVICE_ROOM=0`
takes the device whatever the memory.

The Transcribe checkpoint also answers as a plain chat model (`--prompt "What is the capital of
France? One word."` gives "Paris"), on the same code as Lightning.

ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF Q4_0 (18.9 GB; Q4_0 experts, Q8_0 for the
other matrices, float32 norms and routers) against llama.cpp (master, CPU) on a 27-token chat
prompt, with `tools/llama_logits_dump.cpp` feeding llama.cpp's own greedy tokens to both:

| | max logit diff | mean KL | same top-1 |
|---|---|---|---|
| the prompt's last position | 0.41 | 2.1e-4 | 1/1 |
| 32 greedy steps | 1.24 | 1.9e-3 | 31/32 |

Both answer "The sky appears blue because sunlight ..." and continue with different, equivalent
wordings from the step that differs on. On the command line the same file answers in two
sentences about Rayleigh scattering, reasons with `--think` (91 = 7 x 13, not prime), and with
`--tools` calls the calculator (`17 * 23 + 5` -> 396) and states the result: 15 tokens per second
on 64 x86 cores, where llama.cpp decodes 17. The loader reports 2.73 GB read per decoded token.
The bf16 safetensors release of Lightning (65.8 GB) was not downloaded: its tensor layout is the
one `save_pretrained` writes, which the tiny checkpoints cover, and the same architecture runs
from the Transcribe checkpoint's weights.

## Questions about recordings

Use the Nemotron 3.5 Transcribe speech language model for a written
answer about recorded speech. The web UI and MCP tool `oxinfer_answer_audio`
accept the same `file` and `prompt` as the API. Find compatible models
by filtering for `audio-question-answering`.

```sh
curl -s localhost:8080/v1/audio/answers -F model=nemotron -F file=@talk.wav \
  -F 'prompt=Which dates did the speaker mention?' -F max_new_tokens=128
```

Optional controls include `system`, `think` (default false), `temperature`
(0–2, default 0), `seed`, `max_new_tokens` (1–4096) and `prefill_chunk`
(1–1024, default 256). Multiple files receive separate answers in input
order. Each result includes `text`, duration, processing time, finish
reason, token usage and timings for features, encoding, prefill and decoding.
