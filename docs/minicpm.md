# MiniCPM5-15B-A2.5B

`openbmb/MiniCPM5-15B-A2.5B` (`minicpm5_moe`, `MiniCPM5MoEForCausalLM`; 28 layers of 2048,
15B parameters of which 2.5B are active per token, 30.0 GB of bf16 safetensors) runs on the
Qwen code path (`qwen.rs`), configured by `minicpm.rs`. Text, thinking and tool calls, on the
CPU and with whole decode steps on a CUDA card. llama.cpp's GGUF conversions
(`openbmb/MiniCPM5-15B-A2.5B-GGUF`) load too. Verified on the released weights against
transformers' modeling code (`modeling_minicpm5_moe.py`) written out in float32.

```sh
oxinfer -m openbmb/MiniCPM5-15B-A2.5B -p "What is 17*23?"
oxinfer -m openbmb/MiniCPM5-15B-A2.5B --think -p "How many primes are there below 100?"
oxinfer -m openbmb/MiniCPM5-15B-A2.5B-GGUF:Q4_K_M -p "What is the capital of Australia?"
```

## The architecture

There is no modeling code in the repository; transformers (5.25 and later) has
`MiniCPM5MoeForCausalLM`, and llama.cpp has `minicpm5_moe`. Unlike MiniCPM 1 to 4 there is no
muP-style scaling (no `scale_emb`, `scale_depth` or `dim_model_base` in the config or the code).

- Pre-norm decoder, RMSNorm (`weight * x`, eps 1e-6), 130,560-token vocabulary, untied head.
- Full attention in every layer: 32 query heads and 2 KV heads of 128, RoPE on the halves
  (theta 5e6), no query / key norms, no biases. The attention output is gated per channel:
  `q_proj` holds, for each head, its 128 query rows then 128 gate rows (transformers renames it
  `q_gate_proj`), and the heads' output is multiplied by `sigmoid(gate)` before `o_proj`. This is
  Qwen3.5's gated full attention, which the Qwen code path already runs (on the GPU too).
- Layer 0 (`first_k_dense_replace`): a dense SwiGLU MLP of 8192.
- Layers 1-27: DeepSeek-V3-style MoE. The router (`mlp.gate.weight`, float32) scores the 160
  experts by `sigmoid(logit)`; the 16 with the largest `sigmoid(logit) + e_score_correction_bias`
  are chosen (one group: no group-limited routing), weighted by their sigmoid scores renormalized
  over the 16, times `routed_scaling_factor` 3.66. Experts are SwiGLU of 512; one shared expert
  (512, not gated) is added. This is the routing MiniMax M2 already had on the CPU; the GPU decode
  plan now has it too (below).

What `minicpm.rs` sets on the Qwen config: all layers full attention, the output gate on, no
query / key norms, plain RMSNorm, sigmoid scoring with the selection bias, the shared expert's
width (`moe_intermediate_size * n_shared_experts`) and the per-layer dense / sparse kinds. It
refuses what it does not run: `use_gated_attention: false`, `n_group > 1`,
`norm_topk_prob: false`, another activation, RoPE scaling.

The GPU decode plan (`QwenModel::gpu_graph_mode`) used to require softmax routing and a gated
shared expert; it now also takes sigmoid routing with an ungated shared expert. The CUDA backend's
`dtopk` kernel got the sigmoid mode Metal's `dec_topk` already had (mode 2: chosen by
`sigmoid(logit) + bias`, weighted by the renormalized sigmoid scores times the factor), for one-
token steps and for prefill plans.

### GGUF

llama.cpp's converter splits `q_proj` into `attn_q` (the queries) and `attn_gate` (the gates);
the loader interleaves the two matrices back per head, row by row in their ggml format (both
must share it, as they do in openbmb's files), so the rest of the code sees the checkpoint's
layout. The metadata maps to the same config (`gguf.rs`, `minicpm5_config`), and the tokenizer's
`minicpm5` pre-tokenizer (digits in groups of up to three, then Qwen2's split without the digit
rule, no normalizer) is rebuilt as the `tokenizer.json` has it.

## Chat format

`chat::MiniCpmChat`: `<s>`, then ChatML turns written as they are (nothing trimmed). The
generation prompt opens a thinking block (`<think>\n`); without thinking it is closed at once
(`<think>\n\n</think>\n\n`). Tools are declared as JSON in the system turn, after the system
prompt (or in place of a `<tool_def_sep>` it holds), with the template's usage guidelines; calls
are `<function name="NAME"><param name="KEY">VALUE</param></function>` (`<function`,
`</function>`, `<param` and `</param>` are tokens), strings bare, other values as JSON, a value
holding `<`, `&` or a line break inside `<![CDATA[...]]>`; results come back as a user turn of
`<tool_response>` blocks. A unit test (`minicpm::tests::chat_matches_template`) holds the
prompts byte-identical to the release's `chat_template.jinja` rendered by jinja2 with thinking on
and off, a system prompt, tools with and without one, and a round of two calls (one in CDATA)
and their results. `<|im_end|>` (130073) ends a turn.

The prompt's token ids are the `tokenizers` library's for the same text (checked on the prompts
of the agreement table).

## Agreement

The reference is `tools/ref_minicpm5.py`: transformers' `MiniCPM5MoeForCausalLM` written out with
torch alone (the transformers here predates the model), reading the bf16 weights into float32
one layer at a time. Last-position logits of a chat prompt:

| check | max logit diff | KL | top token |
|---|---|---|---|
| bf16, "What is 17*23?" (20 tokens, no thinking), CPU | 1.6e-3 | 1.1e-8 | same ("17") |
| bf16, the same, CUDA | 6.3e-2 | 3.5e-6 | same |
| bf16, a 1338-token summary prompt with thinking, CPU | 0.26 | 2.9e-5 | same |
| bf16, the same, CUDA (prefill plan) | 0.28 | 8.5e-7 | same |
| Q4_K_M GGUF against the reference on its dequantized weights (`--gguf`), CPU | 0.67 | 2.2e-2 | same |
| the same, CUDA | 0.66 | 6.6e-3 | same |
| llama.cpp (CPU) on the same Q4_K_M file against that reference | 1.8 | 2.1e-2 | same |

Logits reach 21 to 26. The Q4_K_M rows are as close to the float32 reference on the file's own
weights as llama.cpp is (both quantize the activations on the CPU); against the bf16 reference
the Q4_K_M file itself is at KL 0.12 (llama.cpp) to 0.15 (oxinfer, CPU), its quantization's
cost. The prompt's token ids are the `tokenizers` library's for both prompts, and the GGUF's
rebuilt tokenizer gives the same ids.

GPU decoding against the CPU on the same weights (`OXINFER_GPU_DECODE_CHECK=1`): the same top
token at every step (12 steps), KL at most 1.3e-12, logits within 5e-5; on the Q4_K_M file
the same tokens (5 steps), KL at most 1.2e-5 (the CPU quantizes the activations to 8 bits).

`minicpm::tests::tiny_model_matches_definition` runs a tiny random checkpoint (3 layers of 256,
a dense first layer then two MoE layers of 8 experts, 3 per token, a shared expert, heads of 128)
against the definition computed in f64, in one pass and token by token;
`tests/cuda_minicpm.rs` does the same with the CUDA decode and prefill plans.

## Speed

`examples/parity_bench` (warm, `lookup=0 draft=none`), RTX PRO 6000 Blackwell (sm_120) otherwise
idle; the CPU rows on the same machine (192 x86 cores, AVX-512, 96 threads) under a load
average of 30 to 60 from other jobs, so they are lower bounds:

| checkpoint | device | prefill pp512 / pp2048 (tok/s) | decode tg128 (tok/s) |
|---|---|---|---|
| bf16 safetensors (30.0 GB) | CUDA | 607-619 / 587-596 | 194 |
| Q4_K_M GGUF (9.1 GB) | CUDA | 1239-1245 / 1232-1235 | 302 |
| bf16 safetensors | CPU | 464-500 / - | 19-20 (tg64) |
| Q4_K_M GGUF | CPU | 713-720 / - | 60-61 (tg64) |

A decoded token reads 4.99 GB of bf16 weights (1.54 GB at Q4_K_M): the 16 routed experts and the
shared one of 27 layers, the attention, and the 130,560-row head (0.53 GB in bf16). Prompt-lookup
drafting (on by default) gives 1.1-1.4 tokens per forward on chat answers. Both prefills were
bound by the routed experts read per token (below: the experts are now GEMMs grouped by expert).

**December 9**, the same card (otherwise idle) and `parity_bench` settings, best of 3, tok/s;
"before" is master `8e01551`, "grouped (gemmi)" master `52d121a` (the DGX Spark round below,
measured here), "after" the experts on the fast f16 GEMM grouped by expert (`gemmhx_K`, see
[Qwen4](qwen4.md#cuda-prompts-and-adapters-december-9)), the bf16 checkpoint's experts included
(its prefill plans read them as the ggml BF16 format, the same rows):

| checkpoint | | pp512 | pp4096 | tg128 |
|---|---|---:|---:|---:|
| bf16 safetensors | before | 646 | 644 | 197.7 |
| | after | 14110 | 9110 | 196.2 |
| | + 2048-token steps | **13828** | **19198** | 200.6 |
| Q4_K_M GGUF | before | 1226 | 1242 | 305.2 |
| | grouped (gemmi) | 9332 | 9151 | |
| | after | 15594 | 15154 | 305.2 |
| | + 2048-token steps | **15681** | **20441** | 310.5 |

The bf16 checkpoint's experts were not grouped before (only GGUF experts were): they ran as each
token's `dmvx_bf` matvecs in every prefill step. Against the CPU path (`pf_check`, a 2100-token
prompt and 32 greedy tokens): bf16 32 of 32 greedy tokens the CPU's (as before), the last prompt
position's top-20 within 0.11 in log-probability; Q4_K_M KL 2.2e-5 over the top 20 (5.9e-6
before), 17 of 32 tokens the CPU's (11 before; a near tie splits the text).

### Metal (M3 Ultra)

Mac Studio, M3 Ultra (80-core GPU, 96 GB, no GPU matrix units), macOS 27.2.1, otherwise idle
(load average under 2; the user's server idle), `parity_bench` under `caffeinate -d -i -u`
(`lookup=0 draft=none`), best of 3 after a warm-up pass. Whole decode steps and prompts run on
the GPU plans (the same graph as CUDA's; `dec_topk`'s sigmoid mode). The GGUF's greedy text is
coherent and the GPU step agrees with the CPU's (`OXINFER_GPU_DECODE_CHECK=1`: the same top token
at every step, KL 3e-8 to 2.2e-3, the CPU's int8 activations against the GPU's f32).

| checkpoint | pp512 | pp4096 | tg128 |
|---|---|---|---|
| Q4_K_M GGUF | 3029 | 3007 | 194.4 -> 203.5 (`dec_topk`, below) |
| bf16 safetensors (30.0 GB, loaded into memory) | 2644 | 2841 | 117.1 |

The bf16 checkpoint's GPU steps agree with the CPU's at KL 1e-13 or less (logits within 7e-5, the
same top token at every step); its decoding reads 4.99 GB a token, 584 GB/s at 117 tok/s.
llama.cpp (the Homebrew build 5780 on that Mac) does not know `minicpm5_moe`. Where the
Q4_K_M step goes (`OXINFER_DEC_ONLY`, 5.1 ms a token before the change below): the dense
matvecs (attention, shared expert, the 130,560-row head) 1.9 ms, the routed experts with their
routing 2.2 ms, attention 0.27, norms / GLUs / RoPE 0.38; 1.54 GB a token is 300-310 GB/s. The
prompt's GEMMs run at 19-22 TFLOP/s (the SIMD-group half GEMMs' rate on this GPU); at 4096
tokens attention over the second 2048-token chunk is a third of that chunk's 760 ms.

- **`dec_topk` with 160 experts, 16 chosen** (`metal_decode.metal`): the one-barrier path (each
  SIMD-group's own top k, then SIMD-group 0 picks from the candidates) took at most 64
  candidates, so MiniCPM5's 5 SIMD-groups x 16 fell back to 16 rounds of two threadgroup
  barriers each, in every layer. The candidate stage now holds 4 a lane (128): the same picks in
  the same order, the dumped logits of 48 greedy steps bit-identical; tg128 194.4-195.5 ->
  201.8-203.5 tok/s (alternated twice).

### DGX Spark (GB10)

One DGX Spark (GB10, sm_121, unified memory, driver 580.173.02), December 9, the machine's
cluster server idle (GPU at 0%, GLM not loaded), `parity_bench ... device=cuda lookup=0
draft=none mtp=0`, warm, best of 3, the `ci` profile (no LTO). Q4_K_M GGUF, tok/s:

| | pp512 | pp4096 | tg128 |
|---|---:|---:|---:|
| before | 284 | 283 | 103 |
| routers and top-k batched | 324 | 323 | 103 |
| + routed experts grouped by expert | **2228** | **2600** | 103 |
| bf16 safetensors, before | 86 | 86 | 44.6 |
| bf16, after (the bf16 experts grouped too, below) | **1719** | **2162** | 44.8 |

Before, a prefill step ran the routed experts as each token's matvecs (`mvx_K` / `mvxs_K`, the
decode kernels): every token read its 16 experts' rows, 28 MB a layer, so a prompt was bound by
memory at about the rate of a decoded token's experts (88% of the step's device time; the RTX PRO
6000's 1240 tok/s above was the same bound at its bandwidth). The router's f32 matvec and its
top-k also ran once per token (333,504 launches for a 4096-token prompt, 9% of the time). Now a
prefill step of 16 tokens or more (`OXINFER_CUDA_MOE_GEMM=N`: from N tokens, `0`: never):

- every token's router matvec in one launch (`dmv_f32_t`) and every token's top-k in one
  (`dtopk_t`), each token's arithmetic the one-token kernels' (the same bits);
- the (token, slot) rows sorted into a segment per expert on the device (`dgx_plan`), the gate
  and up products of each segment's tiles of up to 64 rows on the tensor cores (`gemmi_K`, the
  stored values exact and the activations as split halves, over the decode plan's tables of the
  experts' matrices: `GemmP::wtab`), the activation (`dglu_t`), the down products weighted by
  the slots' weights, then each token's slots summed in order (`dgx_combine`).

The grouped experts are closer to a float32 prefill than the per-token kernels were: the last
prompt position of a 700-token prompt against the CPU path's f32 GEMM (`OXINFER_PREFILL_GEMM=exact`)
is at KL 2.6e-3 (6.3e-3 with the per-token matvecs, 1.8e-2 for the CPU's default int8 GEMM),
the same top token. After them a 4096-token prompt's device time is 68% the grouped GEMMs, 8%
the dense layers' int8 GEMM, 6% attention, 4% each the routers and the combination.

The bf16 checkpoint's experts (the decode plan's own bf16 kernels, `dmvx_bf_*`, a token at a
time) go into a prefill plan as the ggml BF16 format (2 bytes a value: tables of `W` over the
same device copies), so its prompts take the same grouped GEMMs (`gemmi_30`): 86 -> 1719 /
2162 tok/s. The last position of the 700-token prompt against the CPU path: KL 1.2e-4 (3.7e-4
before), the same top token. Decoding (bf16: 4.99 GB a token) is at about 220 GB/s already.

**Again with `gemmhx_K`.** The table above was measured with the grouped experts on `gemmi_K`;
later the same day, with the f16 `gemmhx_K` path above, the same machine and settings:
"gemmi_K" is master `b7a08e5` built again, "master" `50b94ae`, "after" this round's two
changes for unified memory ([Qwen4](qwen4.md#dgx-spark-gb10), [platforms](platforms.md#prompts-on-the-gb10)),
tok/s:

| | pp512 | pp4096 | tg128 |
|---|---:|---:|---:|
| Q4_K_M, gemmi_K | 2252 | 2556 | 102.3 |
| Q4_K_M, master (`gemmhx_K`) | 3519 | 3992 | 102.6 |
| Q4_K_M, after | **3455** | **4358** | 102.9 |
| bf16, gemmi_K | 1684 | 2135 | 44.9 |
| bf16, master | 2376 | 3188 | 45.0 |
| bf16, after | **2411** | **3743** | 44.7 |

The f16 GEMMs take 1.4-1.6x `gemmi_K`'s prompts here too. After: graphs with routed experts
take 2048-token steps on unified memory as on discrete cards (MiniCPM5's 1024 before, through
the small-graph rule): pp4096 Q4_K_M 4030 -> 4377, bf16 3170 -> 3706 (pp512 is one step either
way). Against the CPU path (`pf_check`, 2100 tokens then 32 greedy tokens): bf16 32 of 32 tokens
the CPU's (KL over the top 20 3.9e-5 after, 5.2e-5 with `gemmi_K`); Q4_K_M 8 of 32 either way
(the same split, KL 3.9e-4 after, 7.1e-4 with `gemmi_K`); after against `gemmi_K` 32 of 32 on
both.

#### Routed experts quantized at load on a DGX Spark (December 21)

The CUDA prompt plan added for [Nemotron-H](nemotron.md) also handles MiniCPM5's
16 selected experts per MoE layer. On the released MiniCPM5-15B-A2.5B safetensors,
`OXINFER_GPU_PLAN_DEBUG=1` confirmed that CUDA built a 2,048-token prompt plan for
both quantizations. With `OXINFER_CUDA_OWN_EXPERTS=0` it declined the plan at
the experts and the host ran the prompt with matrix products on the GPU.

Median tokens/s over three warm runs with `parity_bench` at `8f0d2779` (`ci`
profile, GB10, 20 host threads, `device=cuda lookup=0 draft=none prompt_cache=none
pp=512,2048 tg=32 reps=3`). The decode measurement follows a separate short prompt.

| Quantization | Prompt path | 512 tokens | 2,048 tokens | Decode |
|---|---|---:|---:|---:|
| `quant=q8` | Host | 338.4 | 510.1 | 72.1 |
| `quant=q8` | CUDA | 2,855.0 | 3,859.6 | 72.5 |
| `quant=q4` | Host | 310.7 | 485.0 | 111.1 |
| `quant=q4` | CUDA | 3,241.5 | 4,038.7 | 113.2 |

On the first 2,100 tokens of `tools/bench/corpus.txt`, `pf_check` gave the same
32 greedy tokens on both paths at q4. At q8 the paths agreed on six tokens.
At the seventh, the host path preferred token 978 over 30 by 0.100 in log
probability and CUDA preferred 30 by 0.034. A CPU float32 pass on the same
q8 weights preferred 978 by 0.048.

To measure the effect beyond that split, we used `planes_check` with its input
cut to the same 2,100 token IDs as `pf_check` and `-n 31`. Each run reproduced
its 32 greedy tokens. The reference for each distribution was a float32 CPU
pass over that run's prompt and continuation, using the same quantized weights.
Mean KL divergence from the reference fell from 3.39e-3 to 1.74e-3 nats for
q8 and from 3.01e-3 to 1.34e-3 for q4. The reference agreed on the top token
at 29 of 32 positions on the host path and 30 on CUDA for q8, and 31 on both
for q4. These results cover one prompt.

## Not done

- MTP / DSpark: openbmb publishes a DSpark draft (`openbmb/MiniCPM5-15B-A2.5B-DSpark`); it was
  not tried. Prompt-lookup drafting (the default) works.
- The other MiniCPM5 models (`MiniCPM5-2B`, `MiniCPM5-1B`: dense) were not looked at.
- The GPTQ, MLX and LiteRT releases are not read; of the GGUFs only Q4_K_M was run (the BF16
  and Q8_0 files take the same path).

```sh
# the checks above (MODEL_DIR: the downloaded checkpoint; GGUF: gguf-py on PYTHONPATH)
python tools/ref_minicpm5.py MODEL_DIR --prompt "What is 17*23?" --out ref.f32
oxinfer -m MODEL_DIR -p "What is 17*23?" --dump-logits ox.f32
python tools/ref_minicpm5.py MODEL_DIR --gguf FILE.gguf --prompt "What is 17*23?" --out ref_q4.f32
```
