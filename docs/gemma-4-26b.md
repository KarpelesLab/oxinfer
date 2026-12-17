# Gemma 4 26B-A4B (MoE)

`google/gemma-4-26B-A4B-it` is the dense Gemma 4 layer (30 layers, 25 sliding with a 1024-token
window and 8 KV heads of 256, 5 global with 2 KV heads of 512 and keys reused as values) with a
mixture of experts next to the MLP. Every layer runs both, on the same residual stream:

- the dense GELU MLP (2112 wide) as usual, its output RMS-normed (`post_feedforward_layernorm_1`);
- a router reading the residual RMS-normed without weight, times a learned scale / sqrt(hidden):
  softmax over 128 experts, the top 8 renormalized, each weight times a learned per-expert scale;
- the 8 chosen GELU experts (704 wide, fused `gate_up_proj`) on the residual through their own
  norm (`pre_feedforward_layernorm_2`), their weighted sum RMS-normed (`post_feedforward_layernorm_2`);
- the two outputs added, normed again (`post_feedforward_layernorm`) and added to the residual.

There are no per-layer embeddings and no KV sharing (unlike E2B / E4B). The vision tower (27
layers of 1152) standardizes its pooled output (`std_bias`, `std_scale`), and with
`use_bidirectional_attention: "vision"` (also 12B / 31B) the soft tokens of one image attend to
each other both ways on the sliding layers (global layers stay causal; a prefill chunk never
splits an image). Its chat template closes an empty thought channel in the generation prompt
when thinking is off (`<|turn>model\n<|channel>thought\n<channel|>`), which oxinfer reproduces.

The routed experts share the Qwen MoE machinery (`moe.rs`): decode batches the 8 experts' input
projections into one matmul, prefill runs all experts as one grouped matmul (on the matrix units
on M5 / A19), `--quant q8|q4` and `--save-quantized` quantize them (a Q4 copy is 13 GB, text only
like the E2B / E4B copies), and `--stream` reads them on demand from storage (with
`--cache-budget-gb 12`: 4.8 GB of dense weights resident, 46 GB of experts read as routed, 5.4
tok/s with the experts mostly in the page cache). The same model loads from llama.cpp GGUF files (`gemma4` architecture, text
only: ggml-org, unsloth and bartowski publish them) and from `mlx-community/gemma-4-26b-a4b-it-4bit`
(4-bit `switch_glu` experts, the router in 8 bits).

```sh
./target/release/oxinfer --model google/gemma-4-26B-A4B-it --mmap -p "Write a haiku about the ocean."
./target/release/oxinfer --model google/gemma-4-26B-A4B-it --mmap --image photo.jpg -p "What is in this picture?"
./target/release/oxinfer --model ggml-org/gemma-4-26B-A4B-it-GGUF:Q4_0 -p "Hello"
./target/release/oxinfer --model mlx-community/gemma-4-26b-a4b-it-4bit -p "Hello"
```

Agreement with transformers (float32 compute on the bf16 weights; five chat prompts of 21-1758
tokens, the longest well past the sliding window, and one image question; last-token logits, then
the 2-32 greedy tokens oxinfer generated fed back to the reference, which must pick each of them):

| oxinfer | max logit diff | KL | same top 1 | other |
|---|---|---|---|---|
| bf16, CPU | 1e-4 - 3e-4 (image: 0.03) | < 4e-9 (image: 6e-7) | 6/6 | same top 10 in the same order; 147/147 greedy tokens |
| bf16, Metal (half-precision matrix units) | 0.004 - 0.44 | < 1.3e-4 | 6/6 | |
| `--quant q8` | 0.38 - 1.1 | 7e-11 - 3.8e-3 | 6/6 | |
| `--quant q4` | 4.8 - 15 | 2e-8 - 0.04 | 6/6 | |
| GGUF Q8_0 (ggml-org) | 0.37 - 1.1 | 1e-11 - 4e-4 | 5/5 | text only |
| GGUF Q4_0 (ggml-org) | 11 - 26 | 2e-6 - 0.07 | 5/5 | text only |
| MLX 4-bit (mlx-community) | 5.5 - 14 | 3e-10 - 0.11 | 6/6 | |

(Every row against the same bf16-weight reference, so the quantized rows measure the quantization;
the 1758-token prompt is the hardest.) One trap when building that reference: transformers loaded
in bf16 rounds the embedding scale buffer, sqrt(2816) = 53.07, to 53.0, which on its own moves the
router logits by 3e-3 and flips expert choices; the float32 reference restores it. With it
restored, every one of the 750-4170 routing decisions per prompt is the same in both.

On the Q8_0 GGUF, oxinfer and llama.cpp (CPU) pick the same next token on all five prompts; their
top-20 log-probabilities differ by 0.2-1.9, but against the float32 forward pass on the bf16
weights oxinfer is the closer of the two on every prompt (0.05-0.66 against 0.25-1.90), so the gap
is llama.cpp's int8 activations rather than a different reading of the file. The GGUF tokenizer,
rebuilt from the vocabulary and merges, gives the same ids as `tokenizer.json` (this README, ten
languages, emoji, special tokens).

Speed on an M5 Max (18 threads, `--mmap`, the page cache warm; prefill of the 1758-token prompt,
decode of 256 tokens of code; median of 2 runs while other jobs kept the load average near 4.5, so
lower bounds):

| weights | device | prefill tok/s | decode tok/s |
|---|---|---|---|
| bf16 (7.6 GB read per token) | CPU | 152 | 30 |
| bf16 | Metal (default) | 544 | 30 |
| `--quant q8` | CPU | 139 | 48 |
| `--quant q8` | Metal | 571 | 48 |
| `--quant q4` | CPU | 136 | 68 |
| `--quant q4` | Metal | 576 | 70 |
| GGUF Q8_0 (2046-token prompt) | CPU / Metal | 133 / 605 | 44 / 45 |
| GGUF Q4_0 (2046-token prompt) | CPU / Metal | 130 / 603 | 61 / 60 |
| MLX 4-bit | CPU / Metal | 133 / 225 | 65 / 64 |

Decode runs on the CPU on either device (one token per pass reads the weights once, and the CPU
reaches the memory bandwidth). Prefill attention runs as GEMMs (on the GPU for a chunk that starts
the context), which took the Metal prefill from 325 to 540 tok/s and the CPU one from 117 to 150.
The MLX experts stay on the CPU in prefill (the GPU's grouped expert kernels take plain Q4, not
MLX's affine form), hence its lower Metal number. An image costs about 0.8 s in the vision tower
on Metal (its 4304-wide MLP is zero-padded to whole GPU tiles), 5 s on the CPU.

Against llama.cpp on the same GGUF files (`tools/bench/bench.py`: same prompt tokens, greedy,
llama.cpp through `llama-server`, oxinfer as a fresh process per run; M5 Max at load 4-5; median of
2 runs for Q4_0, 1 for Q8_0):

| file | engine, device | prefill 512 | prefill 2046 | decode (256 tokens of code) |
|---|---|---|---|---|
| Q4_0 | llama.cpp, Metal | 3230 | 3006 | 122 |
| Q4_0 | oxinfer, Metal | 564 | 603 | 60 |
| Q4_0 | llama.cpp, CPU | 144 | 127 | 57 |
| Q4_0 | oxinfer, CPU | 138 | 130 | 61 |
| Q8_0 | llama.cpp, Metal | 2912 | 2888 | 94 |
| Q8_0 | oxinfer, Metal | 512 | 605 | 45 |
| Q8_0 | llama.cpp, CPU | 148 | 130 | 45 |
| Q8_0 | oxinfer, CPU | 148 | 133 | 44 |

On the CPU the two are level; with the GPU, llama.cpp runs the whole pass there (5x the prefill,
2x the decode) while oxinfer keeps attention, routing and decode on the CPU. The greedy outputs
agree: Q4_0 identical for 64 tokens on both devices, Q8_0 splitting at a near tie after 31-48.

### Why the Metal prefill drifts further from the CPU here than on dense models

After a 2681-token raw prompt (9 kB of this repository's documentation), the last-token
distribution of the Metal prefill (whole-pass plan, matrix units) is a KL of 0.21-0.29 from the
CPU's on the Q4_0 GGUF, where dense models sit at 1e-5 to 1e-4. Neither path is wrong; the model
amplifies rounding through its routing, and this prompt position amplifies it most:

- Routing is crowded. The router logits spread by about 0.8-1.1 over the 128 experts, so the 8th
  and 9th are a median 0.04-0.07 apart; 1.4% of tokens have them within 1e-3, 13% within 1e-2.
  Half-precision operands on the matrix units move the router logits by 9e-5 at the first layer,
  enough for 6 of the 2681 tokens to swap an expert there; each swap changes that token by a few
  percent, attention carries it to later tokens, and by the last layer 800-1000 tokens route
  differently (router logits 2e-2 apart). The swapped experts held 4-9% of their token's routing
  weight on average, the smallest shares, as near-ties do.
- Even two f32 CPU GEMMs (`--prefill-gemm sme` and `f32`, differing only in summation order, 1e-7
  apart after the first layers) disagree by a KL of 0.044 at that position: one near-tie at layer
  12 grows into 10-12 differing routes per layer and a 6% different last hidden state.
- llama.cpp shows the same: its Metal and CPU backends are a KL of 0.64 apart on the same tokens
  (Q4_0), and Q4_0 against Q8_0 is a KL of 4.9 at this position in both engines. llama.cpp Metal is
  0.05 from oxinfer's CPU path and 0.25 from its Metal plan. Other prompts are calmer: the same
  prompt on the Q8_0 file gives 4e-3 (Metal plan against CPU), another 3k-token document 2e-3.
- The paths agree layer by layer up to that amplification. With the pass cut after its first L
  layers, the final hidden states of the plan and of the per-operation GPU path (CPU code, GPU
  matmuls) differ from the CPU's by the same amount at every depth (median per token 1.4e-4 at
  L = 1, 3e-4 at 6, 2e-3 at 12, 2e-2 at 18, 8e-2 at 30), with no step in the first 1024, the next
  1024 or the tokens past the 2048-token plan step; with exact f32 matmuls (`OXINFER_METAL_MMA=0`,
  which skips the plan) the GPU is a KL of 3.5e-6 to 3e-4 from the CPU. The plan's sliding / global
  attention (heads of 256 and 512 in the flash kernel), routing weights, GELU experts,
  per-expert scales and the dense MLP beside them match the CPU on a tiny random checkpoint of
  this layout to rounding (`tests/gemma_moe_gpu.rs`: bf16 / Q8 / Q4, plan steps of 64 tokens past
  a 48-token window, then GPU decode steps; 1e-3 to 3e-3 per token, against 0.37 with SiLU
  experts).
- Greedy decoding agrees where it can: on three chat prompts (64, 62 and 2716 tokens), 200 tokens
  of oxinfer on Metal (plan prefill, GPU decode) are identical to llama.cpp Metal's, with or
  without matrix units. The CPU decode (int8 activations, as llama.cpp's CPU backend) leaves them
  at near-ties after 80, 137 and 34 tokens; llama.cpp's CPU backend leaves its Metal one after 5
  and 122 tokens (and agrees for all 200 on the second prompt). `OXINFER_GPU_DECODE_CHECK=1` puts single GPU and CPU decode steps (same caches) at
  a KL of about 1e-3, up to 0.09 at a routing near-tie.

### The CPU's int8 activations: three planes (December 2026)

The CPU's decode kernels and its prompt GEMM round activations to int8 per block of 32, and
this model's routers turn that into other experts
([performance.md](performance.md#cpu-decode-activations-in-int8-planes-december-2026)).
Measured with `examples/planes_check` on a DGX Spark (20 threads, load 0 to 20 from the job
itself; `ggml-org/gemma-4-26B-A4B-it-GGUF:Q4_0`; seven raw prompts: code, prose, a question,
Rust, a story, JSON of 16 to 85 tokens, and a long one of 456), each prompt read by the float
kernels, then 200 greedy tokens with one, two and three int8 planes, against the float pass of
the prompt and the text:

| 200 greedy steps after a float prompt | 1 plane | 2 planes | 3 planes |
|---|---|---|---|
| mean KL of a step from the float pass, the seven texts | 4.0e-3 to 1.2e-1 | 3.2e-6 to 2.2e-2 | 2.7e-11 to 6.1e-5 |
| steps of the 1400 more than 1e-4 away | 1146 | 438 | 7 |
| steps with another top token | 12 | 1 | 0 |
| texts that part from the float pass's (at step) | 5 of 7 (2, 1, 2, 0, 80) | 1 of 7 (75) | 0 of 7 |
| tok/s: the short prompts, the long one (two rounds in turn) | 36.0 to 38.1, 30.6 to 31.7 | 34.7 to 35.9, 30.1 to 30.2 | 31.9 to 34.1, 27.5 to 28.9 |

and the prompt by the kernel of its matmuls (each position's next-token distribution against
the float GEMM's; the steps after it with three planes):

| prompt GEMM | mean KL of a position, the six short prompts | the long prompt: mean KL, same top token of 456 | texts parting after it, of 7 (three-plane steps) | tok/s: short prompts, the long one |
|---|---|---|---|---|
| `fast` (one plane; the engine's default) | 4.6e-1 to 2.6 | 5.1e-1, 275 | 6 (four from their first token) | 133 to 219, 178 to 181 |
| `int8x2` | 1.1e-3 to 1.9e-1 | 3.1e-2, 414 | 4 (two from their first token) | 93 to 134, 135 to 138 |
| `int8x3` | 1.8e-9 to 7.1e-4 | 1.5e-9, 456 | 0 | 72 to 100, 106 to 107 |
| `f32` | 0 | 0, 456 | 0 | 33 to 70, 98 to 100 |

With one plane everywhere (what ran before) a prompt's positions are 0.5 to 2.6 from the
float pass, the top token another at 181 of the long prompt's 456 positions, and four of the
seven texts start with another token than the float pass's; the decode kernels with one
plane give the same distance on a prompt fed seven tokens at a time (2.3 and 1.4 on two of
the prompts), so it is the rounding and not one kernel. The model now loads with **three
planes** (two for the output head) and reads its prompts with the routed models' GEMM
(`int8x3` on an aarch64 CPU without SME other than Apple's, the exact kernels elsewhere):
`OXINFER_GEMMA_ACT_PLANES=1` and `OXINFER_PREFILL_GEMM=fast` give what ran before, and a GEMM
chosen with `--prefill-gemm` or by the server is kept. With the defaults on the Spark the
seven texts are the float pass's, at 32.2 to 33.8 tok/s on the short prompts and 27.0 to 27.9
on the long one (10 to 12% under one plane), and a prompt is read at 72 to 100 and 106 to 107
tok/s (133 to 219 and 178 to 181 before). Not measured: x86-64 (the exact kernels there) and
an Apple CPU with SME. The GPU plans are not changed by this.

### CUDA: the precise prompt (December 16)

The CUDA graph of this model carries the CPU's planes now (`Graph::act_planes`, set from
`Model::act_planes` by the generic graph, as the Qwen4 graph does:
[qwen4.md](qwen4.md#cuda-in-the-cpus-planes-december-16)). What that selects on CUDA:

- decode steps: the int8 matvecs in three planes, for the formats that have int8 matvecs
  there (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS). Q4_0 has none, so the file measured here ran its
  steps on float products before and does now: same texts, same speed;
- the prompt: the fast kernels by default (one int8 plane or f16 GEMMs, f16 attention), and
  with `--prefill-gemm exact` (`prefill_gemm`, `OXINFER_PREFILL_GEMM=exact`) the exact GEMMs
  for the dense matmuls and the grouped experts and the split-halves attention.

One DGX Spark, ggml-org's Q4_0 (14.6 GB), `examples/pf_check` (`n=200 top=0 lookup=0
draft=none`): the seven raw prompts of the Qwen4 measurement (51 to 53 tokens for the short
ones, 544 for the long one), 200 greedy tokens, CUDA's text against the CPU's (three planes,
its default prompt GEMM); `parity_bench` best of 3, two rounds at load 2 to 5:

| CUDA | texts that are the CPU's (parting at step) | pp512 | pp4096 | tg128 |
|---|---|---:|---:|---:|
| before (`OXINFER_CUDA_ACT_PLANES=1`) | 4 of 7 (111, 3, 69, 1) | 1912 to 1948 | 894 to 898 | 66.9 to 67.4 |
| default: the planes, the fast prompt | 4 of 7 (111, 3, 69, 1) | 1914 to 1934 | 890 to 904 | 67.6 to 67.9 |
| `--prefill-gemm exact` | 6 of 7 (111) | 1390 to 1393 | 777 | 67.6 to 67.7 |

The precise prompt costs 28% of the prompt speed at 512 tokens and 14% at 4096 (where the
time goes at 4096 was not attributed), which is too much for a default at the common
lengths: the prompt stays fast unless asked. The seventh text (the Rust prompt) parts at step 111 with every
product exact on the device too (`OXINFER_METAL_MMA=0`: the same 200 tokens as with the
precise prompt), and the CPU with its f32 prompt GEMM gives the CPU's text: it is the steps,
the CPU's three int8 planes against the device's float matvecs, at a step where the CPU has
its token at a log-probability of -0.97 over -1.86 and the device the other at -1.32 over
-1.85. Not measured: a file whose formats have the int8 matvecs on CUDA (unsloth's Q4_K_M),
where the steps take the planes (4% of the decode speed on Qwen4), and a CPU float pass as
the reference of both (the next section has it).

### CUDA against the CPU's float pass: the GELU (December 16)

Which of the two is nearer the float pass, the CPU's three planes or the device's float
products: `examples/planes_check --device G --dump DIR` runs each prompt as the engine does on
the device and `--check DIR`, a CPU process, compares the CPU's run and the device's with a
float pass (the CPU's exact prompt GEMM over the prompt and the run's own 200 tokens). The
seven prompts of the measurement above are gone; these are seven of the same kinds (code,
prose, a question, Rust, a story, JSON of 44 to 59 tokens, a long one of 642) and 24 more of
16 to 60 tokens (code in five languages, SQL, YAML, a shell script, prose in four languages,
a proof, a recipe, a dialogue, an e-mail). One DGX Spark, the same Q4_0 file, load 3 to 17
from the job.

The device was the one off. Over the 31 prompts with the precise prompt
(`--prefill-gemm exact`), 201 distributions each:

| 31 texts of 200 greedy tokens, against the float pass | CPU (three planes) | CUDA before | CUDA now |
|---|---|---|---|
| mean KL of a step, by text | 1.2e-11 to 5.3e-4 | 6.6e-11 to 4.3e-3 | 2.6e-12 to 5.3e-4 |
| texts with a mean KL over 1e-6 | 8 | 22 | 10 |
| steps of the 6231 more than 1e-4 away | 53 | 565 | 57 |
| texts that part from the float pass's (at step) | 0 | 1 (1) | 0 |
| texts that are the CPU's | | 30 | 31 |

and it was so with every product exact on the device too (`OXINFER_METAL_MMA=0`: the same
figures, 566 steps), and with the prompt's tokens after the first fed as steps
(`--split 1`): not the prompt's kernels, not the float matvecs. With the prompt read on the
host path and the steps on the device (`OXINFER_PREFILL_GPU=0`) four of the worst texts came
to 6e-10 to 1e-4 in mean KL over 60 steps (the CPU's: 2e-10 to 1e-4; with the device's prompt
7e-4 to 1.4e-2), and a device step compared with the CPU's step from the same caches
(`OXINFER_GPU_DECODE_CHECK=1`) is within 1e-8 in KL at every position: each step is right to
that, and what it leaves in the caches is not. The keys and values a prompt's steps wrote,
against a float pass's, by layer (the SQL prompt, 41 tokens; the keys' largest difference over
the layer's largest key):

| layer | 0 | 1 | 5 | 10 | 11 | 13 to 29 |
|---|---|---|---|---|---|---|
| CPU steps | 3e-7 | 6e-7 | 3e-6 | 8e-6 | 5e-6 | 9e-6 to 5e-5 |
| CUDA steps before | 3e-7 | 6e-6 | 8e-6 | 1.4e-4 | 1.7e-2 | 0.11 to 0.32 |
| CUDA steps now | 3e-7 | 9e-7 | 3e-6 | 1.2e-5 | 1.6e-5 | 1.3e-5 to 6.7e-5 |

Layer 0's keys and values (a norm and a matvec) agree; what comes after its MLP does not.
The cause is the GELU of the gate / up pairs and of the experts: the CUDA kernels took it as
`0.5 g (1 + tanhf(t))`, which cancels for negative gates, with a `tanhf` that
`--use_fast_math` (the kernels' build) makes the hardware's approximation. They take
`g / (1 + exp(-2t))` now, the same function in the CPU's form (`kernels::gelu_tanh`), and the
logits' soft cap a tanh from `expf`. Sums in double in the float matvecs changed nothing
(tried, not kept). The SQL prompt's first distribution was 0.52 in KL from the float pass
before and its 201 are within 6e-9 now; the YAML prompt's text parted at its second token (the float pass
has its token at a log-probability of -0.82 over -1.50, the device had the other at -1.26
over -1.27: not a near tie) and is the CPU's now.

Speed, `parity_bench` best of 3, three rounds in turn at load 2 to 6: pp512 1918 to 1963 ->
1929 to 1956, pp4096 894 to 907 -> 898 to 904, tg128 68.7 to 69.2 -> 68.8 to 69.0 tok/s:
no cost, so it is not an option.

The default prompt (the fast kernels) is as before: 6 of the 31 texts are the CPU's (1.2e-4
to 2.5e-1 in mean KL from the float pass, 25 parting, eleven of them at their first or
second token), and `--prefill-gemm exact` gives 31 of 31 for a quarter of the prompt speed
(the 642-token prompt: 1820 to 1911 against 1392 to 1398 tok/s, two runs each; 28% at 512
tokens in the table above), over the 15% a default may cost.
The change reaches every model whose graph has a tanh GELU on CUDA (the Gemma families'
language models); the SiLU models compute what they did (the logits of 48 greedy
steps of Qwen4-35B-A3B UD-Q4_K_M and Qwen3.5-0.8B on CUDA are byte-identical before and after). The FLUX kernels (`cuda_flux.cu`) had the same form and take
the new one since December 17
([performance](performance.md#the-flux-kernels-gelu-december-17)); Metal's (`metal.rs`, whose
`precise::tanh` is not the fast one) keeps it, not measured.

### CUDA: what the precise prompt costs by length (December 17)

Whether the precise prompt could be the default at some lengths, on the build that also runs
this file's Q4_0 matrices on the int8 matvecs in three planes (the dense ones since the exact
rows of December 17, the routed experts since the same day:
[performance](performance.md#routed-experts-in-q2_k-q3_k-iq4_nl-and-q4_0-december-17)). One
DGX Spark, the Q4_0 file, `parity_bench MODEL pp=... tg=0 reps=3 device=cuda lookup=0
draft=none mtp=0`, best of 3, two rounds in turn (load 2 from the job):

| prompt tokens | the fast prompt (default), tok/s | `--prefill-gemm exact` | what the precise prompt costs |
|---:|---:|---:|---:|
| 100 | 974 and 974 | 660 and 655 | 32 to 33% |
| 250 | 1638 and 1643 | 1157 and 1171 | 29% |
| 500 | 1966 and 1956 | 1399 and 1401 | 28 to 29% |
| 1,000 | 1832 and 1836 | 1402 and 1387 | 23 to 24% |
| 2,000 | 1438 and 1432 | 1163 and 1169 | 18 to 19% |
| 3,000 | 1115 and 1113 | 936 and 939 | 16% |
| 4,000 | 918 and 917 | 796 and 799 | 13% |
| 6,000 | 657 and 655 | 589 and 589 | 10% |
| 8,000 | 514 and 514 | 454 and 471 | 8 to 12% |

From 250 tokens on the precise kernels add about the same time to every token, 0.16 to 0.25
ms (0.17 s of a 1,000-token prompt, 0.32 s of 2,000, 1.04 s of 6,000; 0.5 ms a token at
100), and the share falls with the length
because the fast prompt itself slows down: 1.39 s for 2,000 tokens, 9.1 s for 6,000 and 15.6
s for 8,000, where the matmuls at the rate of a 500-token prompt would take 4.1 s. The rest
grows with the square of the length (the attention over the whole prompt); it was not
attributed further, and Qwen4-35B-A3B on the same machine reads 8,000 tokens at the rate of
1,000 ([qwen4.md](qwen4.md#cuda-in-the-cpus-planes-december-16)). (It has been since: the
five global layers ran their attention on the float kernel, and no longer do. The fast
prompt reads 8,000 tokens in 3.1 s now and the shares of this table are those of
[the next section](#cuda-the-global-layers-attention-on-the-tensor-cores-december-17).)

So the precise prompt is within the 10 to 15% a default may cost from about 3,500 tokens and
over it below, where most prompts are. It was not made the default by length, for two
reasons:

- A prompt is exact only if all of it is. A pass's kernels follow from that pass alone (its
  position and length: what `prompt_reuse=exact` rests on,
  [sessions.md](sessions.md)), and a prefill pass here is at most 2,048 tokens, at which
  length the precise kernels cost 18 to 19%. A rule on the whole prompt's length instead
  would make a reply depend on what its session held: a conversation that grows past the
  length would keep a prefix read on the fast kernels where the same conversation sent whole
  is read on the precise ones.
- At these lengths the precise prompt gives the CPU's text less surely. 200 greedy tokens
  after raw prompts, CUDA against the CPU (`pf_check`, `n=200 top=0 lookup=0 draft=none
  mtp=0`):

  | prompts | the fast prompt: texts that are the CPU's (parting at token) | `--prefill-gemm exact` |
  |---|---|---|
  | ten of 41 to 652 tokens (a question, code, a story, French, SQL, a proof; four cuts of a README of 257 to 652) | 4 of 10 (14, 72, 20, 7, 19, 2) | **10 of 10** |
  | 2,100 and 3,000 tokens of two documents | 1 of 2 (7) | 2 of 2 |
  | 6,000 tokens of three documents | 0 of 3 (118, 22, 76) | 2 of 3 (7) |

  The 6,000-token text that parts does so at its seventh token; which of the two is nearer
  the float pass there was not measured (the CPU's own prompt is three int8 planes on this
  machine, not the float pass).

`--prefill-gemm exact` (`prefill_gemm`, `OXINFER_PREFILL_GEMM=exact`) stays the switch. The
ten short prompts are also the check that the int8 experts of this file left the agreement
where it was: 31 of 31 before them on other prompts, 10 of 10 here.

Whether the decode steps' exact kernels could read the prompt was measured on Qwen4-35B-A3B:
a prompt fed in passes of 8 tokens on the int8 sweeps is exact by construction and runs at
157 tok/s, an eighth of the precise prompt
([qwen4.md](qwen4.md#cuda-in-the-cpus-planes-december-16)). Not measured here: a discrete
card, where the shares may differ.

### CUDA: the global layers' attention on the tensor cores (December 17)

Why the fast prompt slowed down with length. `OXINFER_CUDA_DECODE_TRACE=2` on the same DGX
Spark and file, an 8,000-token prompt (four passes of up to 2,048 tokens), ms per pass:

| pass (tokens before it) | attention, 30 layers | routed experts | dense matmuls | all the rest | the pass |
|---|---:|---:|---:|---:|---:|
| 2,048 (0) | 780 | 309 | 169 | 121 | 1,379 |
| 2,048 (2,048) | 2,362 to 2,525 | 309 to 345 | 166 to 169 | 121 | 2,942 to 3,145 |
| 2,048 (4,096) | 4,197 to 4,473 | 311 to 643 | 167 to 210 | 121 | 4,782 to 5,435 |
| 1,856 (6,144) | 5,247 to 5,269 | 348 to 501 | 175 to 191 | 98 | 5,868 to 6,044 |

Nothing but the attention grows: no cache is uploaded again (`KV caches up` is one copy of
0.13 s for the prompt's 8,192 positions, 1 us on the later passes), nothing falls back to the
host, the passes do not read one another's tokens again. And of the attention it is the five
global layers. The 25 sliding layers (8 KV heads of 256, a 1,024-token window) ran on the
tensor cores (`dfattnx_256`: under 2 ms a layer and pass, whatever the position). The global
layers have 2 KV heads of 512, and the tensor-core kernel existed for head dimensions 64,
128 and 256 only: they took the float kernel of the multi-token plans (`dattnt`, 8 tokens a
launch), 0.15 s a layer on the first pass and 1.05 s on the last, where every one of 1,856
tokens reads 8,000 keys of 512 floats.

`dfattn_512` and `dfattnx_512` are that kernel at head dimension 512 (key tiles of 16, their
f16 copies in dynamic shared memory: up to 67 KB a block, past the 48 KB a block has without
asking). The same pass's attention is 52, 106, 178 and 259 to 290 ms (all 30 layers), and
the prompt, `parity_bench`, best of 3, tok/s:

| prompt tokens | the fast prompt, before | after | `--prefill-gemm exact`, before | after | what the precise prompt costs now |
|---:|---:|---:|---:|---:|---:|
| 100 | 974 | 1,009 | 655 to 660 | 675 | 33% |
| 250 | 1,638 to 1,643 | 1,774 | 1,157 to 1,171 | 1,238 | 30% |
| 500 | 1,956 to 1,966 | 2,403 | 1,399 to 1,401 | 1,608 | 33% |
| 1,000 | 1,832 to 1,836 | 2,789 | 1,387 to 1,402 | 1,852 | 34% |
| 2,000 | 1,427 to 1,438 | 2,924 | 1,163 to 1,169 | 1,912 | 35% |
| 3,000 | 1,113 to 1,115 | 2,789 | 936 to 939 | 1,795 | 36% |
| 4,000 | 917 | 2,845 | 796 to 799 | 1,797 | 37% |
| 6,000 | 652 to 657 | 2,679 | 589 | 1,671 | 38% |
| 8,000 | 514 | **2,595** | 454 to 471 | 1,575 | 39% |

("Before" at 2,000 to 8,000 was measured again on the new build with
`OXINFER_CUDA_FATTN_512=0`: 1,427 / 917 / 653 / 515, the figures of the section above.) An
8,000-token prompt takes 3.1 s in place of 15.6 s, a 2,000-token one 0.68 s in place of
1.40 s, and the model reads 8,000 tokens at 89% of its rate at 2,000. On the same machine
Qwen4-35B-A3B UD-Q4_K_M reads 2,000 tokens at 2,376 tok/s and 8,000 at 2,235 (94%), and the
dense Qwen3.8-27B UD-Q4_K_M at 826 and 801 (97%). The precise prompt gained as much (its
attention is the same kernel) and so costs 30 to 39% of the prompt speed at every length now,
no longer a tenth at the long ones: that the cost fell to 8 to 16% from 3,000 tokens was the
slow attention's doing, and there is no length left at which the precise prompt would fit a
default.

What it changes in the values: the global layers' keys, values and probabilities are two f16
halves now, as the sliding layers' were, in place of f32. `pf_check`, 48 greedy tokens after
the first N tokens of `docs/server.md`, CUDA against the CPU:

| tokens | before: tokens that are the CPU's, KL at the first step | after | `--prefill-gemm exact` |
|---:|---|---|---|
| 700 | 2 of 48, 2.9e-3 | 48 of 48, 5.1e-5 | 48 of 48, 1.7e-10 |
| 3,000 | 48 of 48, 1.3e-2 | 48 of 48, 4.1e-3 | 48 of 48, 1.4e-7 |
| 6,000 | 48 of 48, 8.3e-4 | 48 of 48, 8.2e-4 | 48 of 48, 6.1e-7 |

No further from the CPU than before on these three (the fast prompt's distance is the int8
plane and the f16 GEMMs, not the attention). `cuda::tests::prefill_flash_attention_matches_definition`
runs both kernels at 512 against the f64 definition (windows, gates, grouped heads, a partial
last tile). `OXINFER_CUDA_FATTN_512=0` keeps the float kernel. On an RTX 5080 the kernel
alone (`cuda::tests::fattn_bench`, 2,048 queries of 8 heads over 2 KV heads of 512):
`dfattnx_512` 4.0 ms after no position and 26.4 ms after 6,144, `dfattn_512` 1.8 and 12.0
ms.

**The whole model on that card (December 18).** unsloth's UD-IQ2_XXS (9.9 GB: the Q4_0 does
not fit 16 GB beside the 1.9 GB another program holds), `parity_bench`, best of 3, two rounds
in turn with `OXINFER_CUDA_FATTN_512=0` (before) and without (after), tok/s:

| prompt tokens | before | after |
|---:|---:|---:|
| 500 | 4,848 to 4,976 | 5,917 to 6,193 |
| 2,000 | 3,484 to 3,568 | 5,995 to 7,990 |
| 4,000 | 1,305 to 1,462 | 1,521 to 1,648 |
| 8,000 | 152 | 144 |

Decoding 184 to 189 tok/s either way. The kernel is 19% to 28% faster at 500 tokens and 68%
to 124% at 2,000. Past one pass of the prefill plan (2,048 tokens) the card's part is no
longer what a prompt costs: the two passes of 4,000 tokens take 260 and 275 ms on the device
(`OXINFER_CUDA_DECODE_TRACE=1`) and the prompt 2.5 s, the rest on the host between and after
them (0.3 to 0.6 s and 1.7 to 1.9 s). At 8,000 tokens the session's copy of its caches (3.7 GB
at 8,192 positions) no longer fits beside the weights: "no VRAM for the KV caches" under
`OXINFER_GPU_PLAN_DEBUG`, nothing without it, and the prompt is read on the host at 106 to 152
tok/s; the card was at 15,392 MiB at 4,000.

**Where the host's time went, and a session that starts over (December 18).** Timers in the
plan (`OXINFER_CUDA_DECODE_TRACE=1` prints them) put the 2 s on one thing: the first writes
to the session's caches. A pass of 2,048 tokens brings 0.9 GB of new keys and values down;
they land in the plan's pinned buffer 2 ms after the kernels that wrote them, and a host
thread copies them into the session's caches under the later layers' kernels. That copy took
1.3 to 2.0 s a pass (1.1 to 1.7 s of it the page faults alone, measured by writing zeros
first; 0.05 s once the pages exist), beside 0.24 to 0.26 s of kernels: a new session's caches
are memory nothing wrote yet. It is not the transfer, and not huge pages
(`OXINFER_HUGE_PAGES=0`: 1.3 to 1.6 s). Copying on the pool's threads made it worse (5 to 7 s
a pass, 300 to 350 tok/s: the faults of many threads on one mapping wait for each other), so
that was not kept.

What a server pays it for was a choice of the engine's, not the card's: a request that
shares nothing with its session's conversation started a new session
(`Engine::start_over`), and so wrote fresh memory at every prompt. A Gemma session now starts
over in its own caches, as a Qwen session does (`Model::renew_session`: the caches cut to
nothing, their memory and the device's copies kept, up to 8,192 positions of room; the logits
after it are a new session's bit for bit, on the host and on the device:
`tests/gpu_gemma_renew.rs`). `parity_bench ... start_over=1` measures it, best of 3, two
rounds in turn, tok/s:

| prompt tokens | a new session | a session that starts over |
|---:|---:|---:|
| 500 | 5,774 to 6,214 | 6,679 to 6,735 |
| 2,000 | 989 to 1,604 | 8,295 to 8,327 |
| 4,000 | 1,228 to 1,414 | 7,888 to 7,897 |

(The 2,000-token row of the table above was a session whose caches the 500-token run had
grown; here each length runs after a warm-up of its own, so the new session writes 0.9 GB of
fresh memory at 2,000 too.) A session's first long prompt still pays the faults once: the
command line, and the first request of each of a server's sessions.

At 8,000 tokens the copy of the caches still does not fit the 16 GB card (3.5 GB for 8,192
positions beside 9.9 GB of weights and the 1.9 GB another program holds; nothing of the same
server is idle to unload). The request runs on the host, 386 tok/s for the prompt on this
build, and now says so: `[device: no memory for the copy of the session's KV caches (3520 MB
for 8192 positions): this request runs on the host where the device had no room]`, the
request's entry and `GET /health` (docs/server.md, "A request left to the host").

Against the CPU (`pf_check`, 48 greedy tokens after the first N tokens of `docs/server.md`), on
this 2-bit file, whose distributions are flatter than the Q4_0's:

| tokens | before: tokens that are the CPU's, KL at the first step | after | after, `--prefill-gemm exact` |
|---:|---|---|---|
| 700 | 4 of 48, 1.9e-4 | 21 of 48, 2.1e-4 | 48 of 48, 1.9e-10 |
| 2,000 | 16 of 48, 2.5e-2 | 48 of 48, 1.1e-2 | 48 of 48, 1.9e-7 |
| 3,000 | 0 of 48, 4.0e-2 | 0 of 48, 8.1e-2 | 48 of 48, 6.3e-6 |

With the exact products the new attention gives the CPU's 48 tokens at every length, so the
kernel is right on this card too; what parts the fast prompt from the CPU is its int8 plane
and f16 products, as on the Spark, and more so at 2 bits (the CPU's own first choice is then
often one of several near ties). Not run: Metal, whose kernels are other ones.
