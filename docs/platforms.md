# Platforms and accelerators

The CPU path is the reference and works everywhere; everything else is detected at run time and
loaded with [`dlsym`](https://crates.io/crates/dlsym), so one binary runs with or without the
libraries present and nothing GPU-related is needed at build time. `--devices` prints what was found:

```
CPU: aarch64 on macos, 18 logical cores
  features: neon dotprod i8mm bf16 fp16
  memory: 137.4 GB
GPU (metal #0): Apple M5 Max, memory 115.4 GB (unified with CPU)
```

| Platform | Compute | Status |
|---|---|---|
| Apple Silicon (macOS, iOS) | NEON kernels (GGUF Q8_0 / Q4_0 / Q4_K / dense Q5_K / Q6_K weights interleaved four rows at a time for CPU decoding when read into memory, `cpu_repack`; CPU prefill GEMMs on the SME tiles on M4 and later, `prefill_gemm`) + Metal GEMM for prefill; on M5 / A19 the GPU matrix units (prefill GEMMs and MoE experts), on M1-M4 the same half-input GEMMs on SIMD-group matrices; single-token decode entirely on the GPU (Llama 3, Qwen3 / 3.5 / 3.8 incl. MoE, Gemma 3 / 4 incl. 26B-A4B) | measured; the f32 GEMM gives bit-identical logits to the CPU path, the matrix units and their SIMD-group versions (default) ~3e-4 relative per product (`OXINFER_METAL_MMA=0` for bit-identical); iOS: runs in the Simulator (CPU and Metal; `ios/`), Inkling-2 Mini there greedy-identical to the Mac on CPU, Metal and streamed ([iOS / iPadOS](inkling.md#ios--ipados)) |
| Apple Neural Engine (macOS 15 / iOS 18) | Core ML, for ANEMLL-converted models | measured on macOS; builds for iOS; see [Core ML](coreml.md#core-ml--apple-neural-engine) |
| x86-64 (Linux, Windows, macOS) | AVX2 + FMA + F16C handle bf16 and f32 dot tiles, prefill GEMM, Q8, Q4, every GGUF format and decode attention. CPUs below AVX2 and `OXINFER_SIMD=scalar` use the portable kernels. `--devices` prints the active set. AVX-512F runs the [f32 prefill GEMM](performance.md#x86-64-cpu-kernels-november-2026) in cache-blocked 16 × 16 tiles with the same bits as AVX2. For language model prompts, `prefill_gemm=fast` uses int8 activations with [AVX-512 VNNI](performance.md#x86-64-cpu-prefill-november-2026) or [AVX-VNNI](cpu-prefill.md) and f32 otherwise. `prefill_gemm=exact` keeps the f32 GEMM. `OXINFER_SIMD=avx2` caps the vector width at 256 bits and still allows AVX-VNNI. Qwen-family prompt attention uses AVX2 or AVX-512 per head with the bits of one-token attention. Gated DeltaNet and element-wise passes use AVX2 or AVX-512 with the scalar loops' bits. Q4 multi-token products use token pairs and LoRA dot products use the portable loop. | executed on Linux on one Zen 5 CPU (Threadripper 9970X); Windows and macOS compile only. Every AVX2 kernel is tested directly against its scalar fallback (bit for bit for the integer parts, GGUF rows and attention; 1e-6 of the summed magnitudes for the f32 sums). Qwen3.5-0.8B on 5 prompts, AVX2 against scalar: last-prompt-token logits within 4.8e-5 (bf16, Q8, Q4), same top 10; 64 greedy tokens identical in 14/15 runs, and bf16 within 5e-5 of transformers float32 with the same argmax (5/5). Q8 decode steps differ between the two by 0.4-0.6 in the largest logit (same top 1 on 317/320 teacher-forced steps), as far as either is from bf16: the integer block sums are identical (a build with the AVX2 integer path and the scalar order of f32 additions gives the scalar logits bit for bit over 169 steps), the f32 additions are ordered differently, and re-quantizing activations to int8 at every matmul amplifies that. Llama-3.2-1B GGUF (Q4_K_M, Q8_0): decode-kernel passes (`--prefill-chunk 1`) give bit-identical logits and greedy text to the portable path (10/10); with the f32 prefill GEMM the last hidden state differs by rounding (up to 1.8e-4 on values up to 17) and the logits by either ~2e-5 or 1.6e-3 to 5.7e-3: the LM head of the last token is a one-token pass on int8 activations, and the larger figure appears exactly when that rounding moves one to three of the 2048 int8 activations by one step (7/16 pseudo-random prompts on Q4_K_M, 5/16 on Q8_0; an f32 LM head pass on the same states stays within 1e-4 on all 32); on the 5 chat prompts 4.8e-3 / 3.5e-5 at most, 48 greedy tokens identical in 3/5 and 5/5 |
| Linux / Windows + NVIDIA | CUDA driver API + NVRTC-compiled kernels (`cuda.rs`): prefill GEMMs (bf16, Q8, Q4, affine Q4, the GGUF block formats, FP8 E4M3 with its scales per tensor, row, block or MXFP8 run: [FP8](#fp8-e4m3-weights-december-27)), MoE experts (resident or streamed), convolutions, group / layer norms, attention; whole decode steps, single-token and multi-token (speculative verification), over the same formats; whole-pass prefill plans for GGUF weights ([below](#cuda)); whole FLUX.1 / Chroma transformer passes with the activations kept on the device ([FLUX.1](flux.md#whole-passes-on-cuda)); Inkling-2 / Mini whole prefill and decode passes on kernels of its own (every GGUF format but the ternary / 1-bit ones, NVFP4, MXFP8); loaded as a native binary, so a toolkit newer than the driver works | measured on Linux on one RTX 5080 (NVRTC 13.4, driver CUDA 13.2) and one RTX PRO 6000 Blackwell (Inkling-2), see [CUDA](#cuda), and on aarch64 on one DGX Spark (GB10, compute capability 12.1, NVRTC 13.0, unified memory), see [DGX Spark](#dgx-spark-aarch64-linux); Windows and other GPUs not run |
| Linux on aarch64 (Arm's Cortex / Neoverse cores) | The repository builds for aarch64 Linux GNU with NEON, dotprod and fp16. The [int8 prompt GEMM](cpu-prefill.md) checks for i8mm at run time. It uses `SMMLA` where available and `SDOT` otherwise. Both work in column blocks with identical results. The f32 prefill GEMM (`prefill_gemm=exact`, float-stored weights) is cache-blocked by columns too, bit-identical to the whole-row one; a Qwen-family prompt's attention is the per-head loop on NEON kernels over blocks of queries (the bits of one-token attention) in place of the score and value GEMMs. SVE / SVE2 are not used (128-bit vectors on these cores issue no faster than NEON) and the bf16 instructions neither. `--devices` prints the kernels chosen; `OXINFER_I8_MMLA=0`, `OXINFER_I8_KB=0`, `OXINFER_GEMM_KB=0` and `OXINFER_ATTN_NEON=0` give the previous ones back | measured on one DGX Spark (10 Cortex-X925 + 10 Cortex-A725, no SME), see [DGX Spark CPU](performance.md#dgx-spark-cpu-november-2026): each new kernel is tested against the one it replaces bit for bit, `prefill_gemm=exact` logits with the GEMM attention are byte-identical to the previous build's (Llama-3.2-1B Q4_K_M and Q8_0, Qwen3.5-9B q4, Qwen3.8-27B GGUF), and the per-head loop moves the last prompt position by a KL of 1e-12 to 4e-8; the test suite, Qwen3.5-0.8B against transformers float32 and the three devices against each other are under [DGX Spark](#dgx-spark-aarch64-linux); with an NVIDIA GPU, CUDA and Vulkan as on x86-64; other Arm servers and SME machines running Linux not run |
| Android (aarch64) | NEON kernels | cross-compiles (`aarch64-linux-android`) |
| Vulkan (any GPU with a Vulkan 1.0 driver) | compute shaders through the Vulkan loader (`vulkan.rs`, SPIR-V embedded in the binary): prefill and decode matrix products (bf16, Q8, Q4, affine Q4 and selected GGUF formats), plus whole decode steps on supported resident dense models | measured on Linux on one RTX 5080 (NVIDIA driver, Vulkan 1.4): prefill-only logits bit-identical to the CPU path and the same greedy text for four weight formats, see [Vulkan](#vulkan); the same on one integrated device, a DGX Spark's GB10 ([DGX Spark](#dgx-spark-aarch64-linux)); other vendors, Windows, Android and MoltenVK not run |
| wasm32 (WASI) | simd128 kernels (bf16, Q8, Q4), threads via wasi-threads | measured: Qwen3.5-0.8B Q8 at 123 tok/s decode with 16 threads under wasmtime 30, identical output to native; see below |
| Browser (Chrome 137+) | simd128 kernels + WebGPU GEMM for prefill (WGSL, via JSPI) | measured in headless Chrome 155: Qwen3.5-0.8B Q8 prefill 34 -> 231 tok/s, identical output; Firefox/Safari run the CPU path (no JSPI) |

What the GPU does and does not do: every backend only takes prefill-sized matmuls (`t >= 16`
tokens and enough FLOPs to amortize the ~0.15 ms it costs to submit and wait for a Metal command
buffer). Weights are not copied on Apple Silicon: quantized matrices and the safetensors blob
live in page-aligned memory and are wrapped as shared `MTLBuffer`s. The Metal GEMM (64x64 tile per
threadgroup, `simdgroup_float8x8`, weights dequantized to f32 in threadgroup memory) runs at
~10 TFLOP/s for bf16 and ~7.5 for Q4, against ~1.3 TFLOP/s for the NEON GEMM.

On M5 / A19 (Apple10-family GPUs, whose cores have matrix units) the GEMMs run on those instead,
through Metal 4 tensor operations (`matmul2d` from MetalPerformancePrimitives, compiled at run
time with the rest of the shaders; nothing is needed at build time). Input rows are converted to
half with a power-of-two scale per row (no overflow, no subnormals), quantized weights are
dequantized per 64-wide K step into threadgroup memory as half (Q8_0 and Q4_0 in half arithmetic,
which gives the same values: their products are exact in f32 and rounded once either way), bf16
weights are read as bfloat straight from device memory, and accumulation is f32: every format
with a GEMM (bf16, Q8, Q4, the GGUF types, FP8 E4M3 with 128x128 block scales) has a matrix-unit
version. Kernel throughput at 2048 tokens is ~60 TFLOP/s for
bf16 and ~50 for Q4 (against ~11 for the f32 GEMM); per call, copies and submission included
(`membench gpu`, 17408 x 5120):

| Tokens | bf16 f32 GEMM / matrix units | Q4 | Q4_K | Q8_0 |
|---|---|---|---|---|
| 256 | 9.7 / 10.5 TFLOP/s | 11.0 / 19.8 | 10.7 / 18.1 | 10.9 / 18.0 |
| 512 | 11.7 / 24.4 | 11.6 / 28.9 | 11.5 / 28.2 | 11.5 / 28.3 |
| 1024 | 12.0 / 41.4 | 11.6 / 42.1 | 11.7 / 38.7 | 11.7 / 37.1 |
| 2048 | 12.2 / 43.8 | 11.8 / 42.6 | 11.5 / 39.6 | 12.1 / 40.6 |

The products are accurate to ~3e-4 relative (half operands) instead of bit-identical to the CPU;
`OXINFER_METAL_MMA=0`, the engine option `gpu_exact=1` or `oxinfer::gpu::set_exact(true)` keep
the f32 GEMM (`gpu_moe=0` / `set_moe_offload(false)` keep the experts on the CPU). MoE layers (Qwen3.5/3.6-35B-A3B) run their routed
experts in one submission per layer: the tokens are gathered into one segment per expert, a
grouped GEMM walks per-expert tiles for the gate/up projection, then SiLU, the grouped down
projection and the weighted combination, all on the GPU (the expert weights are kept resident
with an `MTLResidencySet`; making them resident per submission cost more than the GEMMs).
Prefill and decode plans run the routed experts of GGUF checkpoints on tiled copies (each band
of 64 rows stored block column by block column, so that a tile's K step reads one run of memory:
the same results, 3-7% faster prefill passes on an M5 Max); the checkpoint's experts are then let
go (pages of a GGUF file read into memory mapped back from the file, of a mapped one dropped from
the page cache; CPU paths read them from the file again), so the copies take no extra memory. On
GPUs with matrix units, not on iOS; engine option `gpu_expert_tiles=0|1`, `--gpu-expert-tiles`,
`OXINFER_GPU_EXPERT_TILES=0|1`.

If the matrix-unit library fails to compile on such a GPU (a driver or SDK that rejects one of
its kernels), oxinfer falls back to the SIMD-group kernels below, which still work but are 2-3x
slower and have no whole-pass image plans. That is no longer silent: a `[WARNING: ...]` line
says so at once and again after the CLI's `[device: ...]` line, the server's `GET /health` and
`/api/web/activity` report `"degraded": true` with the `warnings`, the library has
`gpu::warnings()` / `gpu::degraded()` and the C API `oxi_warnings()` (a JSON array). A kernel
whose pipeline fails, and a GPU backend that fails to start (`--device auto` then runs on the
CPU), are reported the same way. `OXINFER_METAL_MMA_BREAK=1` injects a compile error into that
library to see it.

GPUs without matrix units (M1-M4) get the same GEMM kernels, under the same names and with the
same operands and rounding (half input rows with a power-of-two scale, weights dequantized to
half, f32 sums), on 8x8 SIMD-group matrices (`MMA_UNITS 0` in `MMA_SHADER_SRC`): the prefill
plans, the grouped expert GEMMs and the op-by-op path take them, as on M5. On an M3 Ultra they
run at 19-22 TFLOP/s at 512-2048 tokens (Q4_K / Q6_K / Q8_0 / Q4_0, 64-token tiles), 15-19 at
32-token tiles. Attention keeps the f32 SIMD-group kernels there, and the matrix-unit attention,
diffusion sessions and Inkling-2's engine stay M5 / A19 only. See
[M3 Ultra](performance.md#m3-ultra-november-2026).

For dense prompts, a final 32-token tile on SIMD-group matrices computes
only the 8-row blocks that hold input. A 16-row tile splits its four
SIMD-groups two ways over tokens and two ways over outputs, so each
group reuses the same input across 32 weight rows. A split-K projection
keeps its full tile.

On the M3 Ultra, median prompt tok/s on raw benchmark corpus prefixes,
eight passes per version in both orders, with drafting and caching off.
All three greedy IDs and their top-five log probabilities matched at
each length.

| Model | 11 tokens | 16 tokens | 24 tokens | 45 tokens |
|---|---:|---:|---:|---:|
| Qwen4 UD-Q4_K_M | 226 → 245 | 312 → 336 | 419 → 447 | 665 → 708 |
| Qwen4 GSQ-RCO IQ2_S | 222 → 245 | 306 → 337 | 415 → 445 | 652 → 699 |

Single-token decode runs entirely on the GPU where the model and its weight formats are supported
(`--gpu-decode on`, the default; `off`, the engine / speaker option `gpu_decode=0` or
`oxinfer::gpu::set_decode(Some(false))` keep it on the CPU): the model describes one token's
forward pass as a graph of device ops (`gpu::decode`), the Metal backend compiles it once into
kernels and buffer bindings, and each token is one command buffer (plus a small first one, so the
GPU starts while the rest is encoded) with a single wait. The host only looks up the input
embedding (and Gemma's per-layer-embedding row) and samples from the logits. What runs on the GPU:

| Model family | On the GPU per token |
|---|---|
| Llama 3.x (safetensors, GGUF), Orpheus TTS | RMSNorm, Q/K/V matvecs, RoPE (rotate-half or GGUF's interleaved pairs), KV append, attention, output projection + residual, fused SiLU gate/up, down + residual, final norm, LM head (skipped when only the hidden state is wanted, as Orpheus's restricted audio head runs on the CPU) |
| Qwen3 (dense) | the same plus per-head Q/K RMSNorm |
| Qwen3 MoE (Qwen3-30B-A3B, 235B-A22B, Coder-30B-A3B; safetensors, GGUF) | Qwen3's attention; the router as one f32 matvec, top-k + softmax, the chosen experts as for Qwen3.5 MoE, no shared expert; dense layers where `mlp_only_layers` / `decoder_sparse_step` put them |
| Qwen3.5 / 3.6 / 3.8 (dense) | full attention layers with the output gate and partial RoPE; Gated DeltaNet layers: in/z/b/a projections, causal conv + SiLU over the conv state, the gated delta rule (state rows in registers, read and written once) with the gated RMSNorm; the recurrent states are the host's own page-aligned memory, updated in place |
| Qwen3.5 MoE (Zawen-35B-A3B, ...) | router and the shared expert's gate as one f32 matvec, top-k + softmax, the chosen experts' gate/up and weighted down matvecs read through per-expert address tables (fused or GGUF split gate/up), the shared expert scaled by its sigmoid gate |
| MiniCPM5 MoE (safetensors, GGUF) | Qwen3.5's gated full attention without Q/K norms; a dense first layer; router as one f32 matvec, top-k of `sigmoid(logit) + bias` weighted by the renormalized sigmoid scores (`dtopk` mode 2), the experts as for Qwen3.5 MoE, the ungated shared expert added (see [MiniCPM5](minicpm.md)) |
| Gemma 4 E2B / E4B / 26B-A4B, Gemma 3 | per-layer embeddings, sliding and full attention (two RoPE tables, head size up to 512), KV sharing across layers, value norms, K = V layers, sandwich norms (each fused with the next norm), GELU-tanh MLPs, 26B-A4B's routed GELU experts beside the dense MLP (router scale, per-expert scales), layer scalars, the softcapped head |

Matvec kernels exist for bf16, oxinfer's Q8 and Q4 (also MLX affine Q4) and every GGUF format
with a GEMM (specialized kernels for F16, Q4_0, Q8_0, Q4_K, Q5_K and Q6_K; the others through
their GEMM dequantizers): one SIMD-group or more per row (4 from rows of 2048 values), lanes
taking consecutive chunks of a row so a SIMD-group reads contiguous memory, the nibbles (Q5_K's
fifth bits merged in) of a word unpacked four at a time as bytes, K-quant scales decoded without
branches; 540-595 GB/s streaming large matrices of an M5 Max in each of these formats (Q4_K,
Q5_K, Q6_K, Q8_0, Q4_0 alike; `cargo test --release --lib decode_mv_bench -- --ignored`), less in
a decode pass, where each matvec waits for the op before it (see
[Metal decode round](performance.md#metal-decode-round-november-2026)).
Attention scores 32 keys per SIMD-group step (one lane per key), reads each key and value row
once for the query heads sharing it (up to 512 keys one query head per threadgroup, so short
contexts spread over more of the GPU; each head's arithmetic is the same either way), loads
value rows a few at a time, and splits long contexts over up to 64 threadgroups per head group.
Activations stay f32 end to end (the CPU kernels quantize them to int8 for the quantized
formats), and so do the KV caches: the host caches stay authoritative and the device keeps a
copy per session, appending what CPU passes added (prefill chunks, speculative verification) and
forgetting what a rewind dropped. Not on the GPU: models with LoRA adapters attached, streamed
weights (`--stream`), bidirectional configurations, the vision / audio towers, and WebGPU (no
decode graph backend yet). Multi-token passes run on multi-token plans (speculative
verification, bit-identical to one-token steps) and prefill plans (below).

**Q6_K with several sessions on Metal.** On M3-class GPUs with
verified fused multiply-add chains, large Q6_K projections can run
on SIMD-group matrices. Each of the four eight-value groups in a
chunk keeps its two independent four-term sums. The kernel applies
the four sub-block scales in the same order as a one-token step.
Gate/up pairs, small projections and steps of up to three tokens
keep their vector kernels.

On an M3 Ultra running Qwen3-8B `Q4_K_M`, these are median aggregate
tokens/s over four runs per `ci` build in opposite orders.
`rows_bench` took 48 timed steps after two warm-up steps, with
137 tokens from different offsets in `tools/bench/corpus.txt` per
session. A separate check from two through eight sessions compared
280 logit vectors against independent sessions. The largest
difference was zero.

| Sessions | Before | Q6_K matrix products |
|---:|---:|---:|
| 1 | 110.9 | 109.9 |
| 2 | 125.9 | 123.8 |
| 3 | 159.9 | 159.3 |
| 4 | 204.3 | 208.6 |
| 5 | 231.9 | 261.3 |
| 6 | 257.2 | 289.6 |
| 7 | 285.8 | 330.1 |
| 8 | 316.5 | 364.7 |

Prefill passes of 32 tokens and more run whole on the GPU too, for every model with a decode
graph (Llama 3, Qwen3, Qwen3.5 / 3.6 / 3.8 dense and MoE, Gemma 3 / 4 incl. 26B-A4B,
Qwen3.8-Flash-Next): the graph without its LM head compiled as a prefill plan
(`MetalBackend::build_plan_pf`, chunks of up to 2048 tokens), the activations on the device for
the whole chunk, the matmuls as matrix-unit GEMMs (their SIMD-group versions on M1-M4), the
routed experts as grouped GEMMs, and plain
causal or sliding-window attention as flash attention on the matrix units (`metal_pfmma.metal`,
as llama.cpp's `kernel_flash_attn_ext_tensor`: S = Q K^T and O += P V with `matmul2d`, an online
softmax in threadgroup memory, over half copies of the cache rows that the RoPE kernel writes for
the chunk and `pf_kv_half` converts for up to 6144 earlier positions; Gemma's unscaled scores in
f32, see [Metal prefill round 5](performance.md#metal-prefill-round-5-november-2026)), or else on
8x8 SIMD-group matrices (`metal_pfflash.metal`: 32 queries per threadgroup sharing the key reads;
heads of 256 and 512 split their dimensions over SIMD-groups; `OXINFER_PF_MMA_ATTN=0`). RMSNorms,
Gemma's add-norms and the SwiGLU / GeGLU before a GEMM write its half input rows themselves.
The compiled ops run in stages by dependence rather than in graph order (`pf_schedule`, see
[Metal prefill round 6](performance.md#metal-prefill-round-6-november-2026)): a MoE layer's dense
feed-forward runs beside its routed experts' GEMMs, and Gemma 4's MoE layer tail (the experts'
combine, the post norms and the residual step) is one kernel.
Token tiles are 128 rows, 64 for narrow outputs (fewer than 160 threadgroups of 128 rows: e.g.
Llama-3.2-1B's 2048-wide projections at 512 tokens), 32 below that, and a last partial tile of
up to 64 rows runs as 32-row tiles rather than one padded tile (513 tokens: 544 rows instead of
640); residual adds happen in the GEMMs' stores, and the MoE routers run as an f32 GEMM of
32x32 tiles. Only the new keys and values come back to the host caches, each layer's while the
GPU runs the later layers (a pass is 8 command buffers; MoE passes are cut at every MoE layer
anyway, for the routing). Interventions, captured layers,
streamed weights, M-RoPE position lists and Gemma image prompts keep the op-by-op path
(`OXINFER_PREFILL_GPU=0` forces it, `OXINFER_PF_FLASH=0` the per-token attention kernels,
`OXINFER_PF_SSD=0` the token-by-token Mamba-2 scan). The
last-token distribution is as close to the CPU path's as before or closer (Qwen3-8B Q8_0, 2.5k
tokens: KL 2.2e-5 -> 6.4e-6; Gemma 4 12B Q8_0: 1.0e-4 -> 5.5e-5; Llama-3.2-1B Q4_K_M 2.5e-5 ->
2.3e-5), and greedy output is unchanged on the models checked (Llama 1B, Orpheus, Qwen3-8B / 14B,
Qwen3.5-9B, Qwen3.8-27B, Gemma 4 12B / 26B-A4B; 2 prompts x 64 tokens each). CUDA runs the same graphs, see [CUDA](#cuda).

Before that, forwarding only the matmuls of decode passes to the GPU was measured and lost: on
the 27B GGUF (`OXINFER_METAL_MIN_T=1`) a pass cost ~257 submissions with CPU work in between
(~50 ms of submit-and-wait alone), so plain decode dropped from 10.7 to 5.5 tok/s.


## When a GPU fails, or computes something else

Two things can go wrong on a GPU that the CPU path does not know: a pass can fail part of the
way, and a device can return other numbers than the CPU for the same model (a GPU generation or
a system version the kernels were never run on, a driver fault, a file layout only one of the
two paths reads right). Both used to be silent. Measured on a Mac Studio (M3 Ultra, 96 GB,
macOS 27.2) with Qwen4-35B-A3B (unsloth's UD-Q4_K_M, 35.2 GB), December 17.

### The device self-check

When a language model is loaded for a GPU, a fixed sentence (`The capital of France is Paris,
and the capital of Italy is`: 13 tokens with Qwen's tokenizer) is run through it twice, on the
device and on the CPU: the prompt as one pass, its last two tokens as decode steps. The three
next-token distributions are compared (Kullback-Leibler divergence of the device's from the
CPU's, in nats). Above 0.25 nats (as the logits are, or brought to one spread where they are
flat: [a flat distribution](#a-flat-distribution), below), or with a value that is not a
number, the device is taken out of use for the whole process: every model computes on the CPU from then on, the reason is
printed as a `WARNING` line and kept (`GET /health` answers `"degraded": true` with it under
`"warnings"`, the Status view shows it, `oxi_warnings` returns it), and the model's device reads
`cpu (metal failed its self-check)` in `GET /api/web/activity` (the Status view) and in what
a cluster's peers are told; it read `metal` there until December 18, whatever had happened
since the load. (`GET /v1/models` has no device field: `/health` is where an API client sees
it.) Slow and right rather than fast and wrong. Through a test server on the M3 Ultra with
Qwen3-8B Q4_K_M and the fault injected: `/health` `"degraded": true` with the warning (44.91
nats after the prompt), the model's device `cpu (metal failed its self-check)`, and the
reply `Red, Blue, Green.`; without the fault `metal` and `"degraded": false`.

On Metal the check then runs the two other ways a reply's tokens are computed, where the
model has them, as long as 0.5 s of the load has not gone into it:

- **a chain**: a few greedy steps queued ahead in one submission (`gpu_chain`: the argmax on
  the device), compared with the device's own one-token steps from the same state. The same
  tokens and the same distributions within the tolerance; the CPU is not the reference here,
  because two sound computations may part at a near tie and the chain goes on from its own
  token;
- **rows**: one step of two conversations decoded together, as the server's batched requests
  are, each row against the CPU's step of that conversation.

`OXINFER_GPU_CHECK_EXTRAS=0` leaves both out, `1` runs them whatever the time taken. The load
stops at the first pass that differs; `oxinfer doctor` goes on and prints all of them.

**A model whose short passes the device does not run.** The families without a decode plan
on Metal (Mistral Large 4, GLM-5.3 and GLM-5.3-Flash, LongCat, Kimi, Ripple, Raon,
DeepSeek V4; Mistral 5 until December 19, whose steps have since been command buffers of the
family's own on the device, compared as steps and rows:
[Mistral 5](mistral-5.md#on-a-mac-metal)) compute their one-token steps and short prompt passes
on the CPU with either device; the GPU takes the matrix products of a prompt's longer passes,
from 16 tokens and from a size of product on. The check's 13 tokens and two steps therefore
ran nothing on the GPU, were run a second time on the CPU, agreed with themselves, and the
device was kept without having been used: until December 18 a wrong device was not caught at
the load of such a model, and nothing said so. The check now counts what the device ran. Where
that is nothing, the sentence is fed again and again as one prompt pass of 16, 32, 64 and 128
tokens in turn, until the device runs products of it; that pass is then run on the CPU and
the two compared (one position, shown as `prefill`). A model that says it has no steps on
the device (each of the families above) goes straight to that pass. Where the device takes
the last token's output projection and nothing of the layers at any length, the first such
pass is the one compared.

In that pass the host's share, on both sides, runs on its exact prompt products. By default
a prompt pass of quantized weights (`--quant q8` / `q4`, a GGUF file) rounds its activations
to int8 on the CPU, where a device's products of the same weights take them in float32, and
a pass on the device leaves the matrices it has no kernel for to the host: two sound
computations are then that rounding apart, and a routed model turns it into another choice
of experts (the tiny Mistral Large 4 on CUDA: 0.26 nats as `q8`, above the tolerance, and
0.05 as `q4`; 0.00000 with the exact products). What is compared is the device's products,
as a reply's prompt runs them. `OXINFER_GPU_CHECK_PRODUCTS=1` sends any model to that pass
and `0` any model to its steps (to measure with). Where no length reaches the device (a
model too small for the GPU to take anything of it; a load that has spent 0.75 s finding
out), nothing is compared and the load says so in one line, as on CUDA. Batched rows that
the CPU computed (a family without a decode plan on this GPU) are no longer rows of the
comparison either: `oxinfer doctor` listed them as `ok` whatever the device did.

On the released Mistral 5 Nano (63.3 GB, M3 Ultra): the old check took 1.10 s for 5 positions
and 0 passes on the GPU; the new one 0.81 to 0.85 s for a 16-token pass, 112 products on the
GPU, 0.00000 nats. Whole runs 5.19 to 5.25 s with it, 4.64 to 4.66 s without. With
`OXINFER_METAL_WRONG=1`: 9.66 nats, caught, the reply the sound one; before, the load passed
and the reply was not language ([Mistral 5](mistral-5.md#on-a-mac-metal)).

```
[device self-check: nothing compared, the device ran none of this model's passes (no decode plan for it here, and a prompt pass of up to 128 tokens sent it no product): its passes on the device, if longer prompts have any, are unchecked]
```

What rounding alone gives, device against CPU, on the M3 Ultra (`oxinfer doctor`, below; the
largest of 8 positions, a 13-token and a 611-token prompt):

| Model | largest divergence, nats |
|---|---|
| Qwen4-35B-A3B UD-Q4_K_M (unsloth) | 0.0005 |
| Qwen4-35B-A3B IQ2_S (ISTA-DASLab) | 0.0017 |
| Qwen4-35B-A3B Q4_K_M (OpenUncensored's single file) | 0.0006; 0.0074 after a 96-token chat prompt |
| Qwen4-35B-A3B LookAtMyQuant | 0.0000 |
| Qwen3-8B Q4_K_M | 0.0008 |
| MiniCPM5-15B-A2.5B Q4_K_M | 0.0033 |
| Inkling-2-Mini AD-Q4_K | 0.0000 |
| CellGemma E4B (safetensors) | 0.0000 |

A device whose passes return other values (injected: `OXINFER_METAL_WRONG=1` reverses the hidden
states and makes them four times too large) is 12.6 to 13.6 nats away on Qwen4-35B-A3B; the
check catches it, and the 64 tokens that follow are the CPU's (30.0 tok/s in place of 101).
Without the check the same run printed nine empty lines.

Cost: 0.58 s on Qwen4-35B-A3B on the M3 Ultra, of which about 0.2 s is the first pass's kernel
start-up that the first prompt would have paid anyway (that prompt's 96 tokens then take 0.15 s
in place of 0.35 s). It runs by default on Metal and on CUDA (below); on Vulkan it runs when
asked for.

#### A flat distribution

The divergence in nats says how far apart two distributions are, and two flat ones are never
far apart: sets of logits that have nothing to do with each other are about their variance
apart, so from a spread (the standard deviation of the logits over the vocabulary) of half a
logit down, any device passed. It was seen: a GPU that ran Qwen3.5's delta rule on more
threads than it takes gave the tiny model logits 0.85 to 1.3 from the CPU's at 0.04 to 0.07
nats ([Threads a threadgroup](#threads-a-threadgroup)). The tiny Qwen3.5 and Qwen4 of the
tests (spreads of 0.22 to 0.32) were 0.37 to 0.67 nats from a device whose passes return
other values, not far above the tolerance, and the same kind of model with its output
projection a hundred times smaller was 0.007 from it: kept.

Since December 19 the comparison is made a second time where the CPU's logits are flatter
than a spread of 1: both sets are multiplied by the one factor that brings the CPU's to a
spread of 1, and the divergence is taken again. Both figures are held to 0.25 nats. At a
spread of 1, logits that have nothing to do with each other are 0.9 to 1.0 nats apart and a
device that returns one value for every token 0.5, whatever the model's own spread; rounding
that moves every logit by a seventh of the spread is 0.01. Logits that are one value up to
rounding (a spread under a thousandth of their size) are not scaled. A model whose logits
are spread by 1 or more is compared as before, once: the second figure is then the first,
and what was measured of sound devices stands. The warning says which criterion failed, and
so does `oxinfer doctor` (which prints each position's spread).

On an RTX 5080, the tiny models as bf16 / `q8` / `q4` (`tests/cuda_check_margins.rs`,
`tests/cuda_products_check.rs`, `tests/cuda_streamed_check.rs`; a sound device at the load
and in the doctor's passes, then the injected fault, nats as the logits are and at a spread
of 1):

| tiny model | spread | sound, at most | wrong device, at least | wrong, at a spread of 1 |
|---|---|---|---|---|
| Qwen3.5 dense | 0.22 to 0.32 | 0.0002 (0.0031 at a spread of 1) | 0.41 | 5.5 |
| Qwen3.5 MoE | 0.22 to 0.32 | 0.00005 (0.0010) | 0.37 | 5.4 |
| Qwen4 | 0.22 to 0.32 | 0.0000 | 0.64 | 5.0 |
| Qwen3, Llama | 2.4 to 3.3 | 0.00002 | 4.8 | the same |
| Gemma | 2.4 to 3.3 | 0.0000 | 10.1 | the same |
| Inkling-2 | about 1 | 0.0083 (`q4`, the doctor's long prompt) | 4.0 | 4.0 |
| MiniCPM | about 1 | 0.0007 | 5.2 | 5.4 |
| Nemotron-H (128 wide: Mamba-2 heads of 64, a state of 64) | about 4 | 0.0000 in bf16, `q8` and `q4` (the routed experts in 4 bits, the rest in 8; the activations in three planes since December 20: 0.0027 and 0.0014 with one) | 39.7 in its steps and prompts (`q8` / `q4` prompts on the prefill plan since December 20: 0.0070 / 0.0010 from the CPU's there, sound) | the same |
| the families compared by their prompt products (Mistral 5, Mistral Large 4, GLM-5.3 and Flash, LongCat, Kimi, Ripple, Raon, DeepSeek V4 and V4.1) | 1 and more | 0.0000 | 1.08 (Kimi), 4.6 to 17.2 | the same |
| Qwen3 with its output projection and embeddings a hundredth of their size (a flat model made for the test) | about 0.03 | 0.0000 | **0.007 at most: passed by the first criterion at every position** | 5.4: caught |
| Qwen3.5 streamed, by its prompt products | 0.2 to 0.3 | 0.0000 | **0.05: passed by the first** | 0.88: caught |
| Gemma (the flat tiny one) streamed, by its prompt products | under 1 | 0.0000 | **0.01: passed by the first** | 0.79: caught |

On real weights the least spread at the positions the check reads is 0.88 (Orpheus 3B) to
3.0 (CellGemma E4B), so the second criterion is the first there, and a sound device's
figures are the ones measured before (the table above and those under [On CUDA](#on-cuda)).
Not run on Metal: the criterion is the comparison's, the same code for every backend, and it
can only add a failure where the first found none; the Metal tests' sound figures (logits
within 0.007 of the CPU's on a tiny Qwen3.5 of spread 0.24: 0.0005 nats at a spread of 1)
are far inside it.

#### A distribution that does not move

Both criteria read the next-token distribution, and a model can have one that the device's
share of a pass does not move. The sharp tiny Gemma of the tests gives the token it was fed
9 logits more than any other, through its residual stream and its tied embeddings, whatever
its layers add. Streamed, with every product of its prompt pass wrong on the device, its
distribution is 0.00004 nats from the CPU's by either criterion: until December 19 that
device was kept. The products are used on that path (the check counts them, and the other
logits move by up to 7.3) and the injected fault reaches every one of them (each
submission's results come back reversed and four times too large); what does not move is
the one figure the check read.

Where the reference is exact, the logits themselves are now compared (the third
criterion): the root mean square over the vocabulary of the differences between the
device's logits and the CPU's, less their mean difference (which no distribution reads), as
a fraction of the CPU's spread, held to 0.1. It applies to a prompt pass compared by its
products on CUDA, where the device's products take float32 activations and the CPU's half
runs on its exact prompt products, so that two sound computations differ by the order of
their sums and nothing else. It is not applied to a pass compared with the CPU as a reply
computes (decode steps, the Metal passes): rounding there moves the logits of tokens of no
weight by more than it moves the distribution (Inkling-2 on Metal: up to 3 logits on such
tokens), which is why the first two criteria read the distribution.

| pass compared by its products, CUDA | sound, logits apart (of their spread) | wrong device | 
|---|---|---|
| the sharp tiny Gemma streamed, bf16 / `q8` / `q4` (0.00004 to 0.00005 nats: passed by both criteria of the distribution) | 0.000000 | **0.97 to 0.98: caught** |
| the other streamed tiny models (Qwen3, Llama, Qwen3.5, the flat Gemma, MiniCPM, Inkling-2), each format | 0.000000 | 1.29 to 1.44 |
| the ten families checked by their products, tiny, each format, in memory and streamed | 0.000005 at most | 0.57 (Kimi) to 1.57 |
| Llama-3.2-1B Q4_K_M streamed (DGX Spark) | 0.00000 | 1.30 |
| Raon-1 nano streamed | 0.00000 | 1.74 |
| Inkling-2-Mini UD-IQ1_S streamed (a pass of 128 tokens) | 0.00001 | 1.70 |
| DeepSeek V4.1 Flash UD-IQ1_S (217 GB, streamed) | 0.00001 | 1.66 |

Unrelated logits are 1.4 spreads apart; the tolerance is a tenth of a spread, ten thousand
times what a sound device gave and a sixth of the nearest wrong one (the tiny Kimi, whose
distribution is the flattest of them and which the first criterion catches at 1.1 nats)
(`tests/cuda_streamed_check.rs`: the sharp Gemma with the fault is asserted to pass both
distribution criteria and fail this one; `tests/cuda_products_check.rs`). The trace of a
load (`OXINFER_GPU_CHECK_TRACE=1`) prints the figure on every backend, and `oxinfer doctor`
on the rows it is held on. **Not held on Metal**, where it was not measured: a prompt pass
compared by its products there has the same two criteria as before.

**What it still does not find.** A fault in a pass the check does not run. The load compares
one pass, of 32 tokens or three steps: a device that is right there and wrong on a kernel
only longer prompts or other layers reach is found by `oxinfer doctor` (a 611-token prompt)
or not at all. And on the passes compared with the CPU as a reply computes, a fault that
leaves the distribution where it was (none is known on a real model, whose next token
depends on its layers).

#### The CPU's own rounding

The reference is the CPU as a reply computes. On quantized weights (`--quant q8` / `q4`, a
GGUF file) the CPU's decode kernels round each activation to int8 planes (one, on the Qwen
and Llama path; two for a dense model of the Gemma family since December 19, below; three
for the routed models); a
device's float products of the same weights do not. On most models that is inside the
tolerance (the tables). On CellGemma E4B loaded as `--quant q8` on a DGX Spark with one
plane it was not: one step after `<bos>` and one more token, the CPU's step was 0.50 nats
from the CUDA device's (`q4`: 0.31), and 0.00001 and 0.00000 from it with the CPU's
activations in two planes and three (`OXINFER_ACT_PLANES`). The load took a sound device out
of use every time, and `oxinfer doctor`, which did not run that step, read "agrees".

Since December 19 a position that differs from the CPU as a reply computes is compared with
the CPU's exact products (activations in three planes, exact prompt products) before the
device is blamed; the device goes out of use when it is beyond the tolerance of both. A
device that computes something else is nats from either (the injected fault on that model:
29.2 and 34.2). The load says so, and the doctor's report has the load's own steps as a
third block on CUDA:

```
[device self-check: 1 position compared with the CPU's exact products: its decode kernels' one-plane rounding of the activations alone is 0.50 nats from the device on this model]
```

That was the check's half. The other half was the CPU's: a step half a nat from the model's
own exact products is a wrong step, device or no device, and the reply of that model on the
CPU parted from the exact one at the 24th or the 43rd token of a 60-token reply (`q4`: the
8th, or the first). A dense model of the Gemma family now takes two planes on the CPU's
decode kernels by default (routed models already took three), which costs its steps 1 to 2%
as `q8` and 3 to 9% as `q4` and brings them to 0.0000001 nats of the exact ones
([CellGemma](cellgemma.md#the-cpus-steps-in-two-planes) has every figure and the switch
back). With it the load's check on that model compares three positions with the CPU as a
reply computes and needs no second reference: 0.00001 nats in `q8` and in `q4`, the logits
0.0005 and 0.0004 of their spread apart. The comparison with the exact products stays, for
the models and positions where one plane is still what the CPU computes: the Qwen and Llama
path, whose decode plans on a CUDA device round as the CPU's one plane does (its steps are
0.00003 to 0.005 nats from the exact ones on the four models measured, and moving the CPU
alone would move the two sides of this check apart; the figures are on the CellGemma page).

Nemotron-H was the one routed family still on one plane; since December 20 its steps take
three on the CPU and in a CUDA device's int8 matvecs (two for the head's input). One plane
was as large an error as `q8`'s rounding of the weights on Nemotron-Labs Cascade 3 (2.8e-2
against 1.4e-2 nats from the bf16 reference over a text fed token by token), and on
Nemotron-Labs-Image, whose head spreads its probability over 196,560 visual tokens, the
CPU's and the Spark's roundings were 1.56 nats apart one step after `<s>`
([Nemotron 3.5](nemotron.md#the-decode-kernels-rounding) has the figures and the cost: 0 to
3% of a step on the saved copies, 9% on a Q4_K_M GGUF file on an M3 Ultra's CPU).

#### Every family on Metal (December 18)

The injected wrong device reached the Qwen graph's decode plans and nothing else: Inkling-2's
engine, its drafter's, DeepSeek V4.1's plans, the LookAtMyQuant packs' expert sums, the
chains, the batched rows, the prompt attention of the generic plan and the drafters' small
products all computed as a sound device under `OXINFER_METAL_WRONG=1`. `OXINFER_METAL_WRONG=1
oxinfer doctor` on Inkling-2 Mini therefore said that the device agreed: the switch did
nothing there, the comparison itself was real. One switch now reaches every Metal pass that
hands hidden states, logits or tokens back to the host, and `OXINFER_METAL_FAIL_AT` every
command buffer the host waits for.

With that, per family, on tiny random models at the sizes the device's kernels take
(`tests/metal_families.rs`, one test on a Mac; `lamq::tests::metal_family_lamq` for the
packs): which passes of the load's check run on the device, whether a fault in that kind of
pass alone is caught, and what the model does then.

| Family (tiny model) | passes of the check on the device | each kind wrong alone, nats | then |
|---|---|---|---|
| Qwen3.5 / 3.8 (Gated DeltaNet), also with its MTP layer and with a DSpark draft | prompt, steps, chain, rows | 0.43 to 0.84, caught | the CPU's logits bit for bit |
| Qwen3.5 with experts | prompt, steps, rows | caught | the same |
| Qwen4 | prompt, steps, rows (no chain on Qwen4) | 0.65 to 0.79, caught | the same |
| Qwen3, Llama (the generic plan) | prompt, steps, chain, rows | 17 to 95, caught | the same |
| Gemma (CellGemma's graph) | prompt, steps, chain, rows | caught | the same |
| Inkling-2, also with its MTP layer | prompt, steps, chain, rows | 3.8 to 7.2, caught | the same: the sessions made from then on take float32 caches, as a load on the CPU (below) |
| DeepSeek V4.1, also with a DSpark draft and with the vision tower | prompt, steps, rows | 6.8 to 42, caught | the CPU's logits bit for bit |
| Nemotron-H | prompt, steps, rows | 51.9 to 52.5, caught | the same |
| Muse Glimmer, bf16 and the NVFP4 release's layout (December 20; asked for with `OXINFER_METAL_GLIMMER_TEST=1`) | prompt, steps, chain, rows (the NVFP4 layout's prompt as rows of its decode plan, on float32 products: a tiny random model's quantizers are held to the CPU on those alone) | NVFP4 layout 4.0 to 8.6, caught | the same |
| LookAtMyQuant pack (Qwen4) | prompt (the experts' sums), steps, rows | steps 1.09, rows 0.95, caught; the prompt's sums alone 0.05 on the tiny pack, 9.9 on the real one | the same |
| Mistral Large 4 | none of the short prompt and steps (no decode plan on Metal); a prompt pass of 128 tokens sends its products (19 passes; `tests/metal_products_check.rs`) | 6.22, caught | the CPU's logits bit for bit |
| Mistral 5 (its steps on the device since December 19) | a prompt pass of 128 tokens (30 passes) and 4 steps | steps 260.2, rows 207.7, caught (17.24 for the prompt pass alone, before) | the same |
| GLM-5.3-Flash, GLM-5.3 | the same (13 and 11 passes) | 7.89 and 12.96, caught | the same |
| LongCat | the same (12 passes) | 4.94, caught | the same |
| Kimi | the same (32 passes) | 1.10, caught | the same |
| Ripple | the same (25 passes) | 7.10, caught | the same |
| Raon | the same (12 passes) | 10.99, caught | the same |
| DeepSeek V4 (V4.1 has its plan, above) | the same (16 passes) | 9.26, caught | the same |
| Mistral Large 4, 32 wide (no product of it has a kernel on the GPU) | none | nothing compared, and said | |
| Inkling-2 with a picture, tiny | none at these sizes | | |

A sound M3 Ultra is within 0.013 of the CPU on those nine (nats, and the largest difference
of a logit: Mistral Large 4 0.013, DeepSeek V4 0.0061, GLM-5.3 0.0024, GLM-5.3-Flash 0.0009,
the others 0.0000), and with the kernels of GitHub's runners (`OXINFER_METAL_TUNE=m5
OXINFER_METAL_RESIDENCY=0`) the same figures.

The same nine in the formats their weights are loaded in (`--quant q8`, `q4`; Mistral 5 is
bf16 only), December 19, as on CUDA (`tests/cuda_products_check.rs`). Nats between a sound
M3 Ultra and the CPU in the check's pass, and with every pass wrong:

| | bf16 | q8 | q4 |
|---|---|---|---|
| Mistral 5 | 0.00000, wrong 17.24 | | |
| Mistral Large 4 | 0.00001, wrong 6.22 | 0.00053, wrong 4.65 | 0.00009, wrong 7.08 |
| GLM-5.3-Flash | 0.00000, wrong 7.89 | 0.00000, wrong 8.03 | 0.00000, wrong 7.83 |
| GLM-5.3 | 0.00000, wrong 12.96 | 0.00000, wrong 12.96 | 0.00000, wrong 12.92 |
| LongCat | 0.00000, wrong 4.94 | 0.00000, wrong 4.94 | 0.00000, wrong 5.02 |
| Kimi | 0.00000, wrong 1.10 | 0.00000, wrong 1.08 | 0.00000, wrong 1.11 |
| Ripple | 0.00000, wrong 7.10 | 0.00000, wrong 7.10 | 0.00000, wrong 7.10 |
| Raon | 0.00000, wrong 10.99 | 0.00000, wrong 10.99 | 0.00000, wrong 10.99 |
| DeepSeek V4 | 0.00000, wrong 9.26 | 0.00001, wrong 9.23 | 0.00000, wrong 9.08 |

The largest for a sound device is 0.00053 nats, a five-hundredth of the tolerance (0.25),
and the largest difference of a single logit 0.080 (Mistral Large 4 in q8; 0.042 in q4,
0.011 for DeepSeek V4 in q8). The test holds a sound device to a tenth of the tolerance
and a wrong one to twice it, in every format. Nothing had to be changed for q8 and q4.
With the kernels of GitHub's runners (`OXINFER_METAL_TUNE=m5 OXINFER_METAL_RESIDENCY=0`)
every figure of the table is the same.

The tiny models' distributions are flat, hence figures under 1 nat for a whole pass reversed;
the real ones (M3 Ultra, files from the machine's cache, `oxinfer doctor` sound and with
`OXINFER_METAL_WRONG=1`, the largest and the smallest of the positions of each kind):

| Model | sound: prompt / step / chain / rows | injected: prompt / step / chain / rows |
|---|---|---|
| Inkling-2-Mini AD-Q4_K | 0.00037 / 0.00178 / 0.00000 / 0.00000 | 25.7-55.1 / 80.4-106.7 / 41.2-109.9 / 69.8-83.0 |
| CellGemma E4B (safetensors), with `<bos>` | 0.00001 / 0.00001 / 0.00000 / 0.00000 | 37.6-45.7 / 130.6-202.1 / 172.9-210.4 / 111.7-215.2 |
| Qwen3-8B Q4_K_M | 0.00022 / 0.00063 / 0.00000 / 0.00638 | 36.6-41.3 / 86.7-114.2 / 52.5-130.2 / 36.4-68.3 |
| Qwen4-35B-A3B UD-Q4_K_M (unsloth) | 0.00014 / 0.00052 / none / 0.00000 | 50.3-62.2 / 78.2-110.6 / none / 52.3-67.1 |
| Qwen4-35B-A3B IQ2_S (ISTA-DASLab) | at most 0.00171 | 50 to 104 |
| Qwen4-35B-A3B LookAtMyQuant 3.5 | 0.00000 at every position | 9.9-11.6 / 14.4-75.5 / none / 49.0-68.3 |
| Qwen3.5-0.8B (safetensors, bf16) | 0.00000 at every position | 34.7-39.1 / 77.6-129.9 / 54.7-113.5 / 65.6-73.8 |
| Qwen3.8-27B IQ2_XS with its MTP layer (ISTA-DASLab, 8.77 GB) | 0.00028 / 0.00021 / none / 0.00035; the 611-token prompt 0.00264 | 36.2-36.4 / 71.4-100.1 / none / 53.5-69.6 |

These are the first comparisons of Inkling-2 and of a Gemma model on Metal that compare the
device with the CPU (see below), and CellGemma's first with its `<bos>`. With the fault
injected each of these loads says `device: cpu (the GPU failed its self-check)` and answers
in language (Inkling-2 Mini 35 tok/s in place of 88, Qwen4 34 in place of 88, CellGemma 25
in place of 58 to 69); with the check off the same runs print text that is not language.
The Qwen3.5 file is the 0.8B checkpoint and the Qwen3.8 file the smallest GGUF of the 27B
(`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF:IQ2_XS-mtp`), both fetched for this. On the Qwen3.8 file
`oxinfer doctor` ends with "the device agrees with the CPU within rounding on every pass"
(13 rows compared, the same likeliest token in each) and, with the fault injected, with "the
device does NOT compute this model as the CPU does" (13 of 13 rows `DIFFERENT`, exit 1).

**Inkling-2 once the device is out of use.** A Metal load of Inkling-2 keeps its attention
caches in half precision unless `kv_cache` says otherwise, a load on the CPU in float32, and
the two round differently from the third token on. A model whose device was taken out of use
went on with the half-precision caches and so was within rounding of a CPU load, not equal
to it. Now the precision left to the default follows the device: a session made while the
device is out of use has float32 caches (`Inkling2Model::kv_now`), an engine's session made
before that is replaced at the start of the next conversation, and a chat request that would
have continued such a session starts from its prompt instead. `tests/metal_families.rs`
asserts for every family, Inkling-2 and its MTP variant included, that the logits after the
device left are those of a load with `device=cpu`, bit for bit. (A `kv_cache` that was asked
for is kept. A session that is fed with `send` in the library after the device left goes on
with the caches it has: within rounding, as before.)

What the check costs at load, whole `oxinfer -p "Name three colors." --max-tokens 24 --temp 0`
runs, twice each (the check's own time in brackets):

| Model | check off | three positions | with the chain and the rows (the default) | and a 64-token prompt pass |
|---|---|---|---|---|
| Inkling-2-Mini AD-Q4_K | 1.96-1.97 s | 2.42-2.44 (0.48) | 2.71-2.74 (0.78-0.80) | 3.70-3.72 (1.77) |
| CellGemma E4B | 1.67 | 1.97-1.98 (0.42-0.43) | 2.31-2.32 (0.72-0.73) | 2.70-2.71 (1.12) |
| Qwen3-8B Q4_K_M | 0.71 | 0.92-0.93 (0.26) | 1.13 (0.46-0.47) | 1.46 (0.79) |
| Qwen4-35B-A3B UD-Q4_K_M | 0.91-0.93 | 1.31-1.32 (0.58-0.59) | 1.41-1.42 (0.70) | 1.94-1.96 (1.21-1.23) |
| Qwen4-35B-A3B LookAtMyQuant 3.5 | 2.43-2.63 | 3.32-3.35 (0.96) | 3.62-3.63 (1.24-1.25) | 5.18-5.21 (2.78-2.79) |
| Qwen3.5-0.8B | 0.42-0.43 | 0.51 (0.12) | 0.59 (0.20-0.21) | 0.69 (0.29-0.30) |

The chain and the rows add 0.08 to 0.34 s to a load. **A prompt pass of 64 tokens is not in
the load's check**: on the models of 8B and more it adds 0.33 to 1.55 s more (32 tokens 0.21 to 0.66 s, 128 tokens 0.57 to
1.39 s, measured per model), nearly all of it the CPU's half of the comparison (Qwen4: 0.07 s
on the device, 0.46 s on the CPU), which is over the 0.3 s a load can give to it. The check
for the prompt kernels of long prompts is `oxinfer doctor` (a 611-token prompt; sound
devices 0.00000 to 0.00007 nats on that pass on these models), and
`OXINFER_GPU_CHECK_PREFILL=N` adds a pass of N tokens to a load for whoever wants it there.

| `OXINFER_GPU_CHECK` | |
|---|---|
| unset | on for Metal and CUDA, off elsewhere |
| `1` | on, any backend |
| `warn` | on; a disagreement is recorded as a warning and the device stays in use |
| `0` | off |

`OXINFER_GPU_CHECK_TRACE=1` prints its time and the largest divergence found, with the time and
the number of device passes of each kind. A check that is left out on CUDA, or that compared
nothing, says so and why in one line on stderr without it (below). Limits: the check
is a few positions of one short prompt. It does not run the prefill kernels of long prompts
(`oxinfer doctor` does; see the costs above), it does not run when the model has no logits to
read (Amazon Ergo, Unlimited-OCR, Core ML), it compares nothing, and says so, for a model
none of whose passes of up to 128 tokens the device runs, and a fault that only shows
under memory pressure or after minutes of use passes it.

**Pictures, sound and video.** The image, audio and video models (SD, FLUX, the DiTs, Whisper
and the other encoders, the vision towers of the chat models) run on Metal through the
backend's own products (matmul, attention, convolutions, norms), not through a decode plan.
They have no check at load and none is planned: there are no logits to compare, a reference
on the CPU costs a denoising step or an encoder pass (seconds to minutes), and each model's
page gives the device's distance from the CPU measured once (`OXINFER_GPU_CHECK=1` on those
models recomputes every device op on the CPU and prints the worst). A device taken out of
use by a language model's check is out of use for them too. A failed command buffer there
loses nothing: those products keep no state on the device between two calls, they say that
they computed nothing and the caller computes on the CPU (`tests/metal_families.rs`: the
attention with each of its command buffers failed, and with the wrong device, which the
switch reaches too).

On a GPU without residency sets (before macOS 15, `OXINFER_METAL_RESIDENCY=0`, the paravirtual
GPU of macOS virtual machines) DeepSeek V4.1 has no decode plan, since the plan reaches the
experts through their addresses: its prompt pass sends products to the device (6 passes in
the load's check) and its steps and rows are the host's (none). The families' test holds it
to that there: a wrong prompt pass is caught (6.81 nats on the tiny model) and takes the
device out of use, no fault of the device's step or rows kernels shows in rows the host
computes, the rows are the CPU's bit for bit, and a request with failed command buffers ends
with the clean reply's tokens (log-probabilities within 3e-5: the pass ran again on the CPU).
With residency sets every kind of pass runs on the device and is held to it as before. Run on
the M3 Ultra with `OXINFER_METAL_TUNE=m5 OXINFER_METAL_RESIDENCY=0`, as the runner's GPU, every
Metal test binary and the Metal tests of the library pass.

#### On CUDA

On CUDA the check is decode steps only: the sentence's first three tokens, one step each, the
device's step and then the CPU's at every position (`OXINFER_GPU_CHECK_STEPS=N` for N steps; `0`
for the prompt pass and two steps, as on Metal). The prompt pass is left out because CUDA's
prompt kernels are the fast ones by default and their rounding is a documented, wider thing
(each family's page gives it; `oxinfer doctor` prints it); the decode kernels are what every
token of a reply goes through. The check stops at the first position that is wrong, and after
the first position once the CPU has taken more than 0.15 s (a dense 27B model's CPU step alone
is 1 s: one position is compared there, three on the others).

**The families without a decode plan on CUDA** (Mistral 5, Mistral Large 4, GLM-5.3 and
GLM-5.3-Flash, LongCat, Kimi, Ripple, Raon, DeepSeek V4 and V4.1) have no decode steps on the
device: until December 18 their check ran one step on the host and said that nothing was
compared, and what their long prompt passes send to the device (matrix products; for some
the attention of a chunk that starts the context, the routed experts, the output projection)
was unchecked. Each now says so (`TextLm::products_checked`) and its load compares a prompt
pass of the sentence repeated to 32, 64 or 128 tokens, the first the device takes products
of (the device's floor is 32 tokens and 1e9 multiply-adds a product; Raon's own is 16 tokens
on unified memory). `OXINFER_CUDA_WRONG=1` now makes those products wrong, all four kinds,
as well as the decode plans' passes.

Mistral 5 has since (December 19) the matrix products of its steps on a CUDA device too, and
on a DGX Spark its release's MXFP4 experts read by the device where the host has them
(`Backend::matvec_rows`, `Backend::matvec_packed`; the experts' pages are locked in memory
first, because the device read pages of a mapped file wrong once the system had taken them
back): its load compares a prompt pass and a
step, and the fault is injected into both
([Mistral 5](mistral-5.md#steps-on-a-cuda-device); `tests/cuda_mistral5_steps_check.rs`). On a device that reads the host's
memory (a DGX Spark) the routed experts of a GGUF file are read where the file is mapped as
the release's are, their pages locked from the load on a thread of its own; a lock the
system refuses, or one past `OXINFER_CUDA_LOCK_MAX_GB`, leaves them to the host with a line
saying so (`tests/cuda_mistral5_gguf_experts.rs`).

They were not opted in at first because the distance of a sound device from the CPU in such
a pass had not been measured. It was, December 18, on the tiny models at widths the card
takes, in each format the weights load in (`tests/cuda_products_check.rs`, RTX 5080). With
the host's default prompt products: 0.00000 nats in bf16 on all nine, and as `q8` / `q4`
0.26 / 0.05 on Mistral Large 4 (above the tolerance), 0.0008 / 0.0003 on GLM-5.3, 0.0001 on
DeepSeek V4 as `q4`, 0.00001 and less elsewhere. None of it is the card's: its products of
bf16, `q8`, `q4` and GGUF matrices take float32 activations (the half-precision and int8
GEMMs are the prefill plans', which these families do not have), and the distance is the
host's int8 rounding of the activations in the matrices the card left to it (a GGUF
matrix's activations go to the card as two halves each: float32 but for the last bits). With the host's
exact products in the check's pass (above), sound and with the fault injected:

| Family (tiny model, RTX 5080) | sound, bf16 / q8 / q4 | wrong, bf16 / q8 / q4 |
|---|---|---|
| Mistral 5 (bf16 only) | 0.00000, the CPU's bits | 17.24 |
| Mistral Large 4 | 0.00000 each | 6.22 / 4.64 / 7.07 |
| GLM-5.3-Flash | 0.00000 each | 7.89 / 8.03 / 7.83 |
| GLM-5.3 | 0.00000 each | 12.96 / 12.96 / 12.92 |
| LongCat | 0.00000 each | 4.94 / 4.94 / 5.02 |
| Kimi | 0.00000 each | 1.10 / 1.08 / 1.11 |
| Ripple | 0.00000 each | 7.10 each |
| Raon | 0.00000 each | 10.99 each |
| DeepSeek V4 | 0.00000 each | 9.26 / 9.23 / 9.09 |
| DeepSeek V4.1 | 0.00000 each | 7.51 / 7.47 / 8.39 |

Each wrong device is caught at the load and the model's logits are then those of a load on
the CPU, bit for bit. Kimi's 1.1 nats is its tiny model's flat distribution (four times the
tolerance all the same).

On real weights, a DGX Spark (December 18). Raon-1 nano (7.1 GB of bf16 safetensors, the
one of these families whose release fits this work's downloads), `-p "Name three colors."
--max-tokens 24 --temp 0`, twice each:

| format | the check (one 32-token pass, device + CPU) | sound | `OXINFER_CUDA_WRONG=1` | whole run, off -> on |
|---|---|---|---|---|
| bf16 | 0.47 to 0.49 s (0.36 to 0.38 + 0.10) | 0.00000 nats | 19.35, caught | 2.14 to 2.58 -> 2.76 to 3.78 s |
| `--quant q8` | 0.32 s (0.20 + 0.12) | 0.00000 | 20.16, caught | 2.74 to 2.76 -> 2.99 to 3.03 s |
| `--quant q4` | 0.27 s (0.16 + 0.11) | 0.00000 | 10.80, caught | 2.32 to 2.66 -> 2.48 to 3.07 s |

With the fault caught the reply is the sound one ("Three colors are red, blue, and green.")
from `device: cpu (the GPU failed its self-check)`; with the check off the same run prints
a date in Korean, or `any() or method() or method()`. `oxinfer doctor` agrees at 32 and at
600 tokens (0.00000 nats, the same likeliest token) in each format. For the products of a
GGUF file, whose kernel is another (the stored blocks, the activations as two halves each),
no release of these families is small enough: Llama-3.2-1B Q4_K_M was run as such a family
runs (`--gpu-decode off`, `OXINFER_PREFILL_GPU=0`, `OXINFER_GPU_CHECK_PRODUCTS=1`: the host's
pass with its products on the device): 0.00000 nats sound, 11.57 with the fault, the check
0.13 s. And the released Mistral 5 Nano (63.3 GB) on a DGX Spark, measured the same day
before the exact products were the check's (its products are float32 ones either way):
0.00000 nats on the sound device in 1.37 and 2.22 s (0.81 and 1.67 s on the device, 0.55 s
on the CPU), a whole `-p "Name three colors." --max-tokens 24 --temp 0` run in 5.93 and
6.96 s against 4.75 s twice with `OXINFER_GPU_CHECK=0`; with the fault injected 14.36 nats
at position 31, the device out of use and the reply the sound one word for word (6.67 s);
`oxinfer doctor --model` 0.00000 nats on the 32-token pass and at the three positions of its
611-token prompt (16.7 s), and 12.99 to 15.84 nats at all four with the fault, exit 1
([Mistral 5](mistral-5.md)).

DeepSeek V4.1 Flash on a DGX Spark (December 19; the UD-IQ1_S conversion with its DSpark
draft, 217 GB on a machine of 121 GB, so it streams and its check is the switch's, below):
the pass of 32 tokens 0.00000 nats from the CPU's, the logits 0.00001 of their spread apart,
in 5.3 s (2.7 s on the device, 2.5 s on the CPU; 14.5 s the first time, the files not yet in
the page cache); with the fault injected 15.09 nats, the device out of use and the reply
("Red, blue, and green.") the sound one and the one of `--device cpu`, word for word;
`oxinfer doctor` 0.00000 nats on that pass in 67 s.

**Not run on real weights**: Mistral Large 4 (378 GB the smallest conversion found), GLM-5.3
(93 GB; the GLM-5.3-Flash on the machine is its running server's), LongCat (138 GB), Kimi
(580 GB), DeepSeek V4 Flash (82.5 GB) and Ripple (57 GB) on CUDA: the line this was measured
over gave 3 to 3.6 MB/s on December 19 as on the 18th, five hours for the smallest. Mistral 5 Nano was run on a card with its
own memory on December 19 (an RTX 5080, the `IQ1_S` and `MXFP4_MOE` conversions, whose
trunks fit its 16 GB): the load's check 0.02231 and 0.00185 nats in 1.5 to 2.1 s, 30.55 and
31.59 with the fault and the reply then the CPU's byte for byte
([Mistral 5](mistral-5.md#a-card-with-its-own-memory)). There the check had been left out
for want of room for the whole model (26.1 GiB asked of 13.7 free) while the steps ran on
the card: a family whose steps put only part of the model on the device now says how much
(`TextLm::device_weight_bytes`), and the check asks for that.

A load does not wait on this pass without end: where its half on the device takes more than
5 s (a model that reads its weights from storage for it), the CPU's half is not run, and the
load says that the model's passes on the device are unchecked (`oxinfer doctor` runs both).

On a card with less free memory than the weights and an eighth more the check is left out as
for every model (below).

Measured December 17 on a DGX Spark (unified memory) and an RTX 5080 (16 GB of its own), whole
`oxinfer -p "Name three colors." --max-tokens 24 --temp 0` runs with the check off and on, twice
each; the check's own time is mostly the device's first step (kernels, plans, a model's first
read of its weights), which the first request pays when the check does not:

| Model | machine | positions | check's own time | whole run, off -> on | largest divergence, nats | wrong device (`OXINFER_CUDA_WRONG=1`) |
|---|---|---|---|---|---|---|
| Qwen3.8-27B UD-Q4_K_M | Spark | 1 | 1.50-1.57 s | 3.57-3.81 -> 3.87-3.99 s | 0.00016 (0.00039 over 3 steps) | 31.1 |
| Qwen3.8-27B UD-Q3_K_XL | Spark | 1 | 1.28-1.39 s | 3.26-3.27 -> 3.51-3.71 s | 0.00017 (0.00032 over 3) | 30.8 |
| Qwen4-35B-A3B UD-Q4_K_M | Spark | 3 | 2.08-2.09 s | 4.72-4.78 -> 4.65-4.76 s | 0.00000 | 50.5 |
| Qwen4-35B-A3B IQ2_S (ISTA-DASLab) | Spark | 3 | 1.24-1.31 s | 3.44-3.46 -> 3.56-3.62 s | 0.00000 | 51.1 |
| Gemma 4 26B-A4B Q4_0 (ggml-org) | Spark | 3 | 1.07-1.08 s | 3.41 -> 3.51-3.57 s | 0.00000 | 32.9 |
| MiniCPM5-15B-A2.5B Q4_K_M | Spark | 3 | 0.82-0.85 s | 2.16-2.26 -> 2.22-2.29 s | 0.00589 | 23.5 |
| MiniCPM5-15B-A2.5B safetensors | Spark | 3 | 3.68-3.77 s | 5.70-6.35 -> 6.18-6.21 s | 0.00000 | 22.3 |
| Inkling-2-Mini AD-Q4_K | Spark | 3 | 0.30 s | 3.33-3.48 -> 3.51-3.66 s | 0.00000 | 28.3 |
| Inkling-2-Mini UD-IQ3_XXS | Spark | 3 | 0.28 s | 2.86-2.87 -> 3.13-3.23 s | 0.00000 | 28.2 |
| Orpheus 3B Q4_K_M | Spark | 3 | 0.27 s | 1.46-1.52 -> 1.61-1.62 s | 0.00080 | 12.1 |
| Llama-3.2-1B Q4_K_M | Spark | 3 | 0.20 s | 1.23-1.25 -> 1.28-1.30 s | 0.00073 | 16.0 |
| Llama-3.2-1B Q8_0 | Spark | 3 | 0.16-0.17 s | 1.19-1.21 -> 1.27-1.31 s | 0.00039 | 16.9 |
| Qwen3.5-0.8B safetensors | Spark | 3 | 0.21-0.22 s | 1.25 -> 1.33-1.35 s | 0.00000 | 30.5 |
| Mistral 5 Nano safetensors (63.3 GB; December 18, one prompt pass of 32 tokens) | Spark | 1 | 1.37-2.22 s | 4.75 -> 5.93-6.96 s | 0.00000 | 14.4 |
| Mistral 5 Nano safetensors (December 19: a prompt pass and a step, the steps on the device) | Spark | 2 | 1.80-2.24 s | prompt and reply 2.95 s twice -> 2.23-4.27 s | 0.00000 | 32.3 |
| Mistral 5 Nano `IQ1_S` GGUF (23.9 GB, the trunk on the 16 GB card; December 19) | RTX 5080 | 2 | 1.9-2.1 s | | 0.02231 | 30.6 |
| Mistral 5 Nano `MXFP4_MOE` GGUF (53.4 GB, the trunk on the card; December 19) | RTX 5080 | 2 | 1.46 s | | 0.00185 | 31.6 |
| Llama-3.2-1B Q4_K_M | RTX 5080 | 3 | 0.10 s | 0.91-1.00 -> 0.94-1.01 s | 0.00075 | 16.0 |
| Llama-3.2-1B Q8_0 | RTX 5080 | 3 | 0.15 s | 1.10-1.21 -> 1.13-1.15 s | 0.00049 | 16.9 |
| Qwen3.5-0.8B safetensors | RTX 5080 | 3 | 0.21 s | 1.18-1.29 -> 1.33-1.34 s | 0.00000 | 30.5 |
| Orpheus 3B Q4_K_M | RTX 5080 | 3 | 0.23 s | 1.44-1.51 -> 1.55-1.69 s | 0.00036 | 12.1 |
| MiniCPM5-15B-A2.5B Q4_K_M (9.1 GB on the 16 GB card) | RTX 5080 | 3 | 0.59-0.61 s | 3.14-3.18 -> 3.20-3.37 s | 0.00552 | 23.4 |

A healthy device is at most 0.006 nats from the CPU and the injected fault at least 12: the
0.25 tolerance is 40 times the first and a fiftieth of the second. A run costs 0 to 0.45 s more
with the check than without. With the fault injected and the check off, Llama-3.2-1B prints
text that is not language; with the check on, the reply is the CPU's (Qwen3.8-27B: 5.3 s for
the run in place of 3.9 s).

Measured again December 19 on the DGX Spark with both criteria and the formats a checkpoint
is quantized to at its load (`--quant q8` / `q4`), which the table above does not have: the
load's check on a sound device and with the fault injected, and the doctor's report (9 to 11
positions: the short prompt, the long one, the load's steps):

| Model | format | least spread of the logits | sound device at the load, nats | the doctor's largest | wrong device (`OXINFER_CUDA_WRONG=1`) |
|---|---|---|---|---|---|
| Llama-3.2-1B | Q4_K_M | 1.20 | 0.00073 | 0.00073 | 16.05 |
| Orpheus 3B | Q4_K_M | 0.88 | 0.00080 | 0.00096 | 12.07 (15.81 at a spread of 1) |
| MiniCPM5-15B-A2.5B | Q4_K_M | 1.67 | 0.00589 | 0.00589 | 23.47 |
| MiniCPM5-15B-A2.5B safetensors | bf16 | 1.63 | 0.00000 | 0.00056 | 22.32 |
| | `q8` | 1.63 | 0.01093 | 0.01093 | 22.26 |
| | `q4` | 1.72 | 0.01880 | 0.01880 | 22.59 |
| CellGemma E4B safetensors | bf16 | 3.00 | 0.00000 | 0.00002 | 26.80 |
| | `q8` | 2.64 | 0.00001 (**0.50** with the CPU's steps in one plane, as they were until that day; 0.00018 from its exact products) | 0.046 | 29.19 |
| | `q4` | 2.58 | 0.00001 (**0.31**; 0.00056) | 0.035 | 34.16 |
| Qwen3.8-27B | UD-Q4_K_M | 2.31 | 0.00016 | 0.0032 | 31.06 |
| | UD-Q3_K_XL | 2.32 | 0.00017 | 0.0097 | 30.78 |

Every spread but one is above 1, where the second criterion is the first; Orpheus's 0.88
makes its figures 1.3 times larger at a spread of 1. The two CellGemma rows in bold are the
false alarm the check raised until that day and what the CPU's steps are now
([The CPU's own rounding](#the-cpus-own-rounding); the check on that model costs a whole
run 0.1 to 0.2 s of 4.9 as `q8` and 0.2 to 0.6 s of 3.5 as `q4`). With it, a sound device is at most
0.019 nats from the CPU at a load (MiniCPM5 as `q4`) and 0.048 in the doctor's passes, and
the injected fault at least 12: the tolerance is 13 times the first and a forty-eighth of
the second.

Where the check is left out on CUDA, so that it cannot take or wait for memory that requests
are entitled to, and cannot blame a device for something else:

- the device has no room for the model just now: less free than the weights and an eighth more
  and 1 GiB on a card with its own memory, less than 2 GiB on unified memory. The check's steps
  would free idle sessions' copies, wait for running requests' (`--plan-room-wait`) or use up
  the model's one wait before any request came. The model's requests then take the room as
  they did before, unchecked;
- the weights are streamed from storage (`--stream`, or a checkpoint too large for the
  machine's memory): the check's passes read weights of their own from storage and push a
  conversation's out of the page cache. `OXINFER_GPU_CHECK_STREAMED=1` runs it all the
  same, whatever its pass takes: the sentence repeated to 32, 64 and 128 tokens in turn
  until the device takes products of one. Off by default for every family, by what it costs
  (the table below).

  A streamed checkpoint has no decode plan on CUDA, whatever its family: its steps are the
  host's, and the device takes the matrix products of its prompt passes from 32 tokens on.
  What there is to check is therefore one prompt pass of 32 tokens, on the device and on the
  CPU, as for the families without a decode plan. Until December 19 the switch ran the
  decode steps of a streamed Qwen, Llama, Gemma or MiniCPM and compared nothing ("the device
  ran none of this model's steps"), and the command-line runs that decode with the MTP layer
  (a streamed Qwen3.5 / 3.8 by default) or a DSpark draft ran no check and said nothing;
  both run that pass now. It matters: with the fault injected and the check left out, each
  of the five models below answers a prompt of 194 to 271 tokens with text that is not language
  (`**2.** **,** **,** **, and**`, `kz ！  lbugpwdpdpdp`); with the switch the fault is
  caught at the load and the reply is the CPU's.

  Measured December 19 on a DGX Spark, each checkpoint forced to stream (`--stream`; all of
  them fit its memory, so their files stayed in the page cache, which is the cheapest case
  a streamed check has), whole `oxinfer --stream -p "Name three colors." --max-tokens 16
  --temp 0 --prompt-cache none` runs, three each:

  | Model | whole run, check left out | with `OXINFER_GPU_CHECK_STREAMED=1` | more | the check's own time (device, CPU) | sound, nats | wrong device |
  |---|---|---|---|---|---|---|
  | Llama-3.2-1B Q4_K_M | 1.13-1.16 s | 1.27-1.31 s | 12% | 0.15 s (0.07-0.08, 0.06) | 0.00000 | 11.57 |
  | MiniCPM5-15B-A2.5B Q4_K_M | 2.33-2.37 s | 2.88-2.99 s | 25% | 1.20-1.25 s (0.33, 0.31) | 0.00000 | 10.69 |
  | MiniCPM5-15B-A2.5B safetensors (bf16) | 6.00-6.25 s | 8.77-8.86 s | 44% | 3.50-3.58 s (3.09-3.15, 0.29) | 0.00000 | 14.58 |
  | CellGemma E4B safetensors (bf16) | 2.46-2.48 s | 3.37-3.44 s | 38% | 0.97-1.01 s (0.62-0.66, 0.23-0.24) | 0.00000 | 52.28 |
  | Qwen3.8-27B UD-Q4_K_M (MTP decoding) | 4.26-4.48 s | 6.77-6.92 s | 57% | 3.02-3.09 s (1.48-1.54, 1.23-1.25) | 0.00000 | 13.42 |
  | Mistral 5 Flash (258 GB on the 121 GB machine, read from storage; December 18) | 13.3, 13.8 s | 27.4, 41.2 s | 2 to 3 times | 6.9, 12.7 s | 0.00000 | 13.96 |
  | Raon-1 nano safetensors (7.1 GB, bf16) | 1.65-1.67 s | 2.01-2.12 s | 22 to 28% | 0.56-0.60 s (0.40-0.42, 0.10) | 0.00000 | 19.35 |
  | Inkling-2-Mini UD-IQ1_S (7.8 GB; passes of 32, 64 and 128 tokens, the device takes the last) | 5.41-5.52 s | 12.67-12.71 s | 2.3 times | 7.53-7.55 s (2.28-2.31, 2.26-2.29 for the pass of 128) | 0.00000 | 5.22 |
  | DeepSeek V4.1 Flash UD-IQ1_S with its DSpark draft (217 GB on the 121 GB machine: streamed by default, its files in the page cache as far as they fit) | 6.11-6.41 s | 11.08-11.76 s | 80% | 5.33-5.36 s (2.65-2.68, 2.47-2.49) | 0.00000 | 15.09 |

  One model of eight is inside the 10 to 15% a check may cost to run unasked, and it is the
  one nobody streams (0.8 GB); the others cost 22 to 133% of a short run with their files in
  memory, and a checkpoint that is streamed because it does not fit reads every layer from
  storage twice for it ([Mistral 5](mistral-5.md#flash)). So the switch stays a switch, for
  the Qwen and Llama path, Gemma, MiniCPM, Mistral 5, Raon, Inkling-2 and DeepSeek V4.1 as
  measured, and for the other families that stream (Mistral Large 4, DeepSeek V4, Kimi,
  Ripple, LongCat, GLM-5.3), **which were not measured**: no checkpoint of theirs was on
  the machine but its running server's GLM-5.3-Flash, and the smallest of the others is five
  hours of its line. Every wrong device of the table is caught at the load and the reply is
  then the CPU's. The decode steps alone, which is what the switch ran for the first four
  before, cost 0 to 4% and compare nothing.

  Inkling-2-Mini is the model whose row was a defect until that day. Streamed, a DGX Spark
  takes its products from 128 tokens on, and its pass of 32 tokens on the host takes 1 s,
  more than a load gives the shorter passes (0.75 s) before it stops: with the switch on the
  load took 1.4 s more, said "nothing compared ... a prompt pass of up to 128 tokens sent it
  no product" of a pass of 32, and the injected fault, which turns the reply to a prompt of
  651 tokens into another, went by. A check that was asked for now goes on to the longest
  pass whatever the shorter ones took, and a load that does stop says how far it went and
  names the doctor (`tests/cuda_check_reach.rs`: a tiny streamed Qwen3 with a floor its
  passes of 32 and 64 tokens are under and no time for them, sound and with the fault).
  `oxinfer doctor` of a streamed checkpoint of a family that has a decode plan (Qwen, Llama,
  Gemma, MiniCPM, Inkling-2) said until then that the device ran none of the model's passes
  and that the model computed on the CPU, exit code 0, with the fault as without it: it
  compares the load's pass and its long prompt now (Llama-3.2-1B Q4_K_M `--stream`: 0.00000
  to 0.00003 nats at four positions, 10.2 to 18.3 with the fault, exit code 1; Inkling-2-Mini
  0.00000 and 5.2 to 16.8; Raon-1 nano 0.00000 and 10.0 to 19.4);
- the device ran none of the check's steps (a layer kind without a kernel, `--gpu-decode
  off`, no room for the plan), or, for a family without a decode plan, no product of a prompt
  pass of up to 128 tokens (matrices the card has no kernel for: widths that are not
  multiples of 64 outputs and 32 inputs): nothing is compared and the CPU is not run a
  second time for nothing;
- the family is one the check does not run: Unlimited-OCR (its prompts are pages; the
  products its passes send to the device are unchecked) and Amazon Ergo (it computes on the
  CPU whatever the device: nothing to compare).

Each of these is said once at the load, on stderr (the server's log), since the model's
passes on the device are then unchecked:

```
[device self-check: left out, 0.9 GiB free on the device where its steps may take 3.9]
[device self-check: left out, the checkpoint is streamed from storage (OXINFER_GPU_CHECK_STREAMED=1 runs it): the products of its prompt passes on the device are unchecked]
[device self-check: nothing compared, the device ran none of this model's steps (no decode plan for it, or no room for one now)]
[device self-check: nothing compared, the device ran none of this model's passes (no decode plan for it, and a prompt pass of up to 128 tokens sent it no product: no room on it now, matrices it has no kernel for, or products it takes of longer passes only): its passes on the device, if longer prompts have any, are unchecked (`oxinfer doctor --model ...` compares a prompt of 600 tokens)]
[device self-check: left out, the device check does not run Unlimited-OCR (its prompts are pages, not text): the products its passes send to the device are unchecked]
```

`GET /health` stays `ok` in both cases: nothing is wrong with the device. The model's entry
in `GET /api/web/activity` carries the same reason as `device_check` beside `device` (since
December 19; absent when the check compared the device with the CPU, `off
(OXINFER_GPU_CHECK)` when it was switched off), so that a model whose passes on the device
are unchecked says so where its device is read (`tests/cuda_products_check.rs` asserts it
for a tiny Mistral 5 loaded streamed, `tests/cuda_streamed_check.rs` for a tiny Qwen3,
Llama, Qwen3.5, Gemma and MiniCPM in bf16, `q8` and `q4`, with what the switch then
compares and catches).

**On a full card (December 18).** The RTX 5080 (16 GB, 1.9 to 2.4 GB of it another
program's), Qwen3.5-4B Q4_K_M (2.7 GB of weights, 3.1 GB of the card once a request has run),
`oxinfer serve --preload`, and Gemma 4 26B-A4B UD-IQ2_XXS (9.9 GB) from the command line:

| the card at the load | the check | the load | the card after the load | first request (96 tokens) |
|---|---|---|---|---|
| free (14 GiB) | 3 positions, 0.37 to 0.40 s, 0.00057 nats | 1.6 s (1.1 s with the check off) | 5,443 MiB (2,657 with the check off; 5,763 to 5,775 after a request either way) | 0.47 s (0.65 with the check off) |
| another server holds 3 such models (4.5 GiB free) | 3 positions, 0.35 s, 0.00057 | 1.4 s (1.1 s off) | 14,633 MiB (11,821 off; 14,939 to 14,951 after a request either way) | 0.48 s (0.63 to 0.66 off), 202 tok/s over the request |
| another server holds 4 (0.9 GiB free) | left out, with the line above | 1.0 s (1.0 s off) | 14,941 MiB either way | 19.2 s either way: it waits 15 s for room (`--plan-room-wait`), then decodes on the host |
| Gemma 4 26B-A4B, the card free | 3 positions, 0.71 to 0.72 s, 0.00000 nats (26.3 with `OXINFER_CUDA_WRONG=1`: caught, the reply the CPU's) | whole run 4.75 to 5.20 s (4.29 to 4.31 off) | | prompt of 81 tokens in 0.25 s (0.75 to 0.77 off) |
| Gemma 4 26B-A4B, another server holds 2 Qwen (7.0 GiB free, less than the weights) | left out, with the line above | whole run 4.83 to 5.16 s (4.86 to 5.74 off) | peak 13,123 to 14,831 MiB (13,521 to 13,909 off) | the plan finds no room: prompt and steps on the host, 24 tok/s, as without the check |

- No sound device failed: `GET /health` answered `"degraded": false` with no warning in
  every run (about thirty checked loads, up to nine in one server).
- The check takes nothing a request does not take: what it puts on the card at the load
  (the weights, the plan's buffers) is what the model's first request would have put there,
  and the card holds the same afterwards with the check and without. It moves 0.3 s from
  the first request to the load (0.17 s of them come back at the first request).
- It also makes the server's own bookkeeping true. Six copies of the 4B preloaded with the
  check off stay loaded with 2,499 MiB of the card in use, because a load without the check
  puts 0.3 GB on the card and leaves the weights for the first request; after requests to
  four of them the card is full (14,917 MiB) and a request for a fifth waits 15 s for room
  and decodes on the host (19.2 s for 96 tokens), with four idle models of the same server
  holding the card. With the check each load holds its weights, so the load that finds the
  card short unloads the least recently used model ("unloaded m1 (2.7 GB) to make room on the
  GPU"), and a request for an unloaded model loads it again in 1.2 s and runs on the card:
  1.8 s for the same 96 tokens. A request of a model whose weights are not on the card yet,
  beside idle models of the same server that fill it, waited and went to the host when the
  check was off or left out; it now has the least recently used idle model that a request
  used unloaded ("unloaded m1 (2.7 GB) to make room on the device for a request of another
  model") and runs on the card: 0.86 s for the 96 tokens of the fifth model in the same run
  (six preloaded with `OXINFER_GPU_CHECK=0`, four used, the card at 14,659 MiB), where it
  took 19.2 s. A request that still ends on the host says so (docs/server.md, "A request
  left to the host").
- A command-line run did not ask for room before its check (`devcheck::load_rows`; the
  engine's load did): beside the two Qwen models, Gemma's check built what it could of the
  plan (the card's peak 15,085 MiB against 14,823), compared nothing and took 0.49 s. It
  asks now (`devcheck::weights_on_disk` for the bytes), and says so.

A session's copies on a discrete card are freed when the check ends (the card's memory in use
was 1,930 MiB before and after a checked load on the RTX 5080). `OXINFER_CUDA_WRONG=1` is the
CUDA counterpart of `OXINFER_METAL_WRONG=1` (decode plans' hidden states and logits reversed and
four times too large; tests use `gpu::inject_wrong`).

Two families' checks used to compare the device with itself, on Metal as on CUDA: Inkling-2's
engine and the Gemma family's decode plans, once built, did not look at whether the thread's
passes were the CPU's (`gpu::on_cpu`), so the reference ran on the device too, and a device
that failed another model's check kept computing them. Both now go to the CPU there (the
injected fault was 0.00000 nats on Inkling-2 before, 28.3 now; `oxinfer doctor` printed
0.00000 at every position of Gemma 4 26B-A4B with the fault's 26 to 49 nats to find). The
0.0000 of Inkling-2-Mini and CellGemma in the first Metal table above were such comparisons;
measured again on the Mac on December 18 with the comparison real, they are 0.00178 and
0.00001 ([every family on Metal](#every-family-on-metal-december-18)).

With the comparison real, Gemma needed its `<bos>`: the check's sentence was fed without it,
and Gemma 4 26B-A4B is then far outside its training from the first token, with flat
distributions on which two sound computations part (CUDA against the CPU's three int8
planes, Q4_0: 1.38 nats after the 9-token prompt, 0.26 to 0.33 at a step, the likeliest
token another). The check and the doctor now put `<bos>` first where the tokenizer has one
(`Engine::check_ids`): the same file is 0.074 nats after the prompt and 0.0002 to 0.0036 at
the steps, CellGemma E4B 0.00002. The load's three steps on CUDA are 0.00000 either way.
The doctor's long prompt is the nearest a sound device comes to the tolerance: 0.145 nats at
a step after Gemma 26B-A4B's 602 tokens on the fast prompt kernels (0.022 after the prompt
itself), a rounding the model's page describes; the load check does not run those kernels.
The Gemma family's command-line runs (`oxinfer --model ... -p`) had no check at load and
have the engine's now.

### `oxinfer doctor`

`oxinfer doctor --model M` (also `--doctor`; the options of a run that choose the model and the
device apply) loads the model and prints a report to send when a model's text is wrong on a
GPU: the machine (`--devices`), the system version, the GPU backend's own account of the device
(name, the class of kernels chosen, working set, largest buffer, whether matrix units and
residency sets are in use, the thread limits of the decode kernels that reduce over SIMD groups
of 32; on CUDA: the card's name, compute capability, multiprocessors, the driver's CUDA
version, total and free memory, whether it is the machine's or the card's own, and which decode
paths are on), the tensors of a GGUF file the loader does not read, the model, then the device
against the CPU position by position: a short prompt with
four decode steps, a 611-token prompt (the prefill kernels) with two, and on CUDA the load's
own check (the sentence's first tokens as decode steps from an empty session). It applies the
load's criteria (0.25 nats as the logits are and, where they are flat, brought to a spread of
1; a position beyond it is compared with the CPU's exact products before it counts), prints
each position's spread, says which criterion a position failed, and exits with an error when
one did. Nothing of the user's is in the report but
the model's path. 3.7 s after the load for Qwen4-35B-A3B on the M3 Ultra (0.7 s and 3.0 s).

```
GPU backend: metal
  device: Apple M3 Ultra; kernel class m3 (M1-M3, A14-A17) (OXINFER_METAL_TUNE=m3|m5 overrides)
  memory: working set 77.8 GiB, largest buffer 58.3 GiB, allocated now 0.00 GiB, page 16384 bytes
  matrix units: none (their half-precision kernels on SIMD-group matrices); residency sets: on
  kernel dec_gdn_rule: up to 1024 threads a group, execution width 32
short prompt: 13 tokens, the last 4 as decode steps, device then CPU in 0.67 s
  prompt position    8: likeliest token    6511 (device)    6511 (CPU), 0.00003 nats apart, largest logit difference 0.057: ok
  step   position    9: likeliest token     314 (device)     314 (CPU), 0.00000 nats apart, largest logit difference 0.060: ok
verdict: the device agrees with the CPU within rounding on every pass
```

(The Mac's report as it read before December 19: its rows now end `, logits' spread 2.46:
ok` as the CUDA ones below, and a `criteria:` line precedes the verdict. Not run again on
the Mac.)

On CUDA (RTX 5080, Llama-3.2-1B Q4_K_M: 0.16 s and 0.26 s after the load, though the first
report on the machine took 17 s in all and the next ones 1 s, which was not looked into; DGX
Spark, Qwen3.8-27B UD-Q4_K_M: 2.8 s and 9.3 s, at most 0.0032 nats; Gemma 4 26B-A4B Q4_0: 2.2
s and 4.5 s, at most 0.145):

```
GPU backend: cuda (sm_121)
  device: NVIDIA GB10; compute capability 12.1, 48 multiprocessors; driver's CUDA version 13.0
  memory: 121.7 GiB, 39.9 GiB free now (shared with the host: the kernels read the host's weights and states in place); pageable host memory through the host's page tables
  decode: graphs on; int8 matvecs on (experts on), swept over a step's tokens on
short prompt: 13 tokens, the last 4 as decode steps, device then CPU in 0.29 s
  prompt  position    8: likeliest token    6864 (device)    6864 (CPU), 0.00017 nats apart, largest logit difference 0.201, logits' spread 2.46: ok
  step    position   10: likeliest token   10057 (device)   10057 (CPU), 0.00056 nats apart, largest logit difference 0.230, logits' spread 2.27: ok
long prompt: 611 tokens, the last 2 as decode steps, device then CPU in 0.53 s
  prompt  position  608: likeliest token   15704 (device)   15704 (CPU), 0.00002 nats apart, largest logit difference 0.185, logits' spread 2.39: ok
the load's check: the first 3 tokens as decode steps from an empty session, device then CPU in 0.04 s
  step    position    0: likeliest token   16309 (device)   16309 (CPU), 0.00035 nats apart, largest logit difference 0.159, logits' spread 1.20: ok
  step    position    1: likeliest token     315 (device)     315 (CPU), 0.00073 nats apart, largest logit difference 0.331, logits' spread 2.40: ok
criteria: at most 0.25 nats between the two next-token distributions, as they are and, for logits flatter than that, brought to a spread of 1; a position beyond it is compared with the CPU's exact products before it counts (the load's check applies the same)
verdict: the device agrees with the CPU within rounding on every pass
```

(Llama-3.2-1B Q4_K_M on a DGX Spark, December 19; some rows left out.) A position that fails
reads `DIFFERENT (the next-token distribution)` or, on a distribution too flat for that
figure, gives both figures (`0.00680 nats apart` and `5.42 nats at a spread of 1` on the
flat model of the tests) and `DIFFERENT (the logits brought to a spread of 1 (a distribution
too flat for its divergence to tell))`; the verdict names the criteria that failed.

A model whose passes the device does not run (no room, no kernel) gets "the device ran none of
this model's passes" in place of a comparison of the CPU with itself. For a model that is
checked by its prompt products (a family without a decode plan on the device) the report
says what it ran; until December 18 it read "13 tokens, the last 4 as decode steps" above
that one row:

```
short prompt: the device ran none of its 10 tokens and 4 decode steps (the host computes them); the sentence repeated to 32 tokens as one prompt pass, device then CPU in 0.55 s
  prefill position   31: likeliest token      44 (device)      44 (CPU), 0.00000 nats apart, largest logit difference 0.000: ok
long prompt: 600 tokens, the last 2 as decode steps, device then CPU in 2.84 s
  prompt  position  597: likeliest token   23244 (device)   23244 (CPU), 0.00000 nats apart, largest logit difference 0.000: ok
  step    position  598: likeliest token     310 (device)     310 (CPU), 0.00000 nats apart, largest logit difference 0.000: ok
verdict: the device agrees with the CPU within rounding on every pass
```

(Raon-1 nano on a DGX Spark.)

### A start that takes 13 s more on a Mac

A run with the check on once took 19 s on the M3 Ultra where its repeats took 5.2 s (4.7 s
with the check off). It is not the check: the Metal backend compiles its kernels from source
(then one library for every family's kernels), and that took 13.4 s whenever the compiled
library was not at hand. Since December 19 oxinfer keeps it itself, so the wait is paid
once per build of oxinfer on a machine, at its first start, and never again; and that first
start compiles less than it did ([below](#compiling-less-the-first-start-of-a-build)):

| M3 Ultra, macOS 27.2, a tiny model of each family, the whole `oxinfer --prompt` run | library compiled | library kept by macOS | library kept by oxinfer |
|---|---|---|---|
| Qwen3.5 | 13.7 s | 0.10 s | 0.10 s |
| Inkling-2 (its own library of 814 kernels beside the backend's) | 17.9 s | 0.26 s | 0.27 s |
| DeepSeek V4.1 (two small libraries of its own) | 13.8 s | 0.20 s | 0.19 s |
| Qwen3.5 and Inkling-2 in turn, each start after the first two | | 0.10 s, 0.27 s | 0.10 s, 0.27 s |
| "library and pipelines ready in" (`OXINFER_METAL_TRACE=1`) | 13.4 to 13.7 s | 24 ms | 29 ms |

**Where the 13.4 s go.** All of it is Metal's compiler turning the source into a library
(`newLibraryWithSource`); making the pipelines of the kernels a start needs takes 5 ms. The
library is 2458 kernels from 0.8 MB of source. Compiled in growing parts: the GEMMs,
convolutions and attention 0.4 s; the decode kernels written by hand 1.2 s; the
matrix-vector kernels instantiated for each weight format (27 formats, 1906 kernels)
10.3 s; the image, video, audio and matrix-unit kernels 1.5 s. Inkling-2's library takes
4.1 to 4.4 s more, DeepSeek V4.1's two about 0.5 s together.

**What macOS keeps.** It has a cache of compiled libraries of its own
(`com.apple.metal/.../libraries.data` under the user's cache directory), one for every
program without a bundle, held to about 1.1 GB a file. While a library is in it a start
takes 24 ms. On this machine the file was full, and what it then keeps is not reliable: the
libraries of two kernel classes (`OXINFER_METAL_TUNE=m5` and without) were compiled, both
found again in the next four starts, and both gone in the two starts after those, with
nothing else compiled in between (13.6 s and 13.5 s again). That is the 13 s that came back
at each change of build or kernel class.

**What oxinfer keeps.** Each library goes to the kernel cache, the directory of the CUDA
modules: `~/.cache/oxinfer/kernels` (`OXINFER_KERNEL_CACHE=DIR`, or `0` for none), one
file `metal-<key>.lib` a library: 42.8 MB for the backend's, 12.4 MB for Inkling-2's. The
key is a hash of the source, the language version, the system's build and the GPU's name,
so another build of oxinfer, a system update, another GPU or another kernel class is
another file, and the two classes above start in 29 ms each in turn. The 96 files used
last stay (a library is now a file of its own for each weight format, below); older ones
are removed when a new one is written. Reading the file, checking it and handing it to
Metal takes 23 ms.

A file is written under a temporary name and renamed, and is used only when its header
names the key, its length and checksum hold, Metal loads it and it has the count of
kernels it was stored with (Metal itself takes a library with flipped bits without a
word); a file cut short, damaged or of another system is removed and the library compiled
and stored again (`src/metal_libcache.rs`, with tests of each case). The library read back
is the one compiled: its functions carry the same hashes in the same order.

Compiling when oxinfer is built is not taken: the build needs nothing of Xcode today, and a
Mac with the command line tools alone, as this one, has no `metal` compiler (`xcrun metal`:
not found).

Storing uses `serializeToURL:error:` on the library, which Metal's headers declare for
dynamic libraries and binary archives, not for a plain library (it answers to it on macOS
27.2). Where a library does not, nothing is stored and a start compiles as before; the
documented way, a dynamic library, was tried and is no way: making one from this source
ran 112 s and failed.

Ruled out on the way: the check's own first passes (the nine tiny models of
`tests/metal_products_check.rs` load and are checked, sound and wrong, in 2.5 s in all once
the library is kept, 16 s when it is compiled), a wait in the check's path (it has none: its
only budgets end it sooner), and the first run of a new file as such (a copy of the program
under another name starts in 24 ms).

#### Compiling less: the first start of a build

The matrix-vector kernels of the weight formats a model does not use were most of the
13.4 s, so since December 19 they are not compiled for it. The source is cut the same way
on every start. The initial split was as follows.

- the backend's library is everything but the per-format matrix-vector kernels (556
  kernels): 3.2 s to compile;
- each weight format has a library of its own with all of that format's kernels (27
  formats, 1904 kernels in all), compiled the first time a kernel of the format is asked
  for: 0.28 s (F32) to 0.88 s (Q4_K) each, and kept like the others (2 ms to read back).

| M3 Ultra, the whole `oxinfer -p "Say hi." -n 4` run, a source no cache has seen (`OXINFER_METAL_SALT`), second of two | one library | a library a format | either, libraries kept |
|---|---|---|---|
| Qwen3-8B Q4_K_M (Q4_K, Q6_K) | 14.7 s | 5.7 s | 1.1 s |
| Qwen4-35B-A3B UD-Q4_K_M (Q8_0, F32, IQ4_XS, Q5_K, bf16, Q4_K, Q6_K) | 14.8 s | 8.5 s | 1.2 s |
| Inkling-2-Mini AD-Q4_K (Q8_0, and Inkling-2's own library) | 20.2 s | 10.5 s | 2.4 s |
| "library and pipelines ready in" | 13.6 to 13.7 s | 3.2 s | 30 ms / 12 ms |
| the kernel cache after the Qwen3-8B run | 1 file, 41 MB | 3 files, 12 MB | |

Why this cut and no finer one. A kernel compiled without the others is not the same code:
of the first 225 kernels, compiled alone, 115 have another function hash than in the whole
library, so a library made of what one model needs would make a kernel's code depend on
what was loaded. Here each library is always the same source, compiled whole, so a
kernel's code is the same on every start and for every model; what is left to show is
that the cut itself changes no result, and that is held by results rather than by hashes:

- every format's kernels of one token against the CPU's products
  (`metal::decode::tests`, each kernel variant of each format): the values they return,
  written out with `OXINFER_MV_DUMP`, are the same 4,446,240 bytes from the formats'
  libraries, from the one library (`OXINFER_METAL_LIBRARIES=one`) and from the build
  before;
- the tiny Qwen3.5, Qwen3.5 MoE and Nemotron-H of `tests/metal_families.rs` give the same
  bits as the build before (`OXINFER_METAL_FAMILIES_BITS=1`: nine hashes of the steps of
  chained, single and batched decoding), and the released files of the table above the
  same text as the build before at temperature 0;
- the library's tests and the integration tests pass as before (below, with the limits).

`OXINFER_METAL_LIBRARIES=one` still compiles a single library. With
the original split each cold start spent 3.2 s compiling the backend
library. Compiling seven format libraries in sequence took another
4.2 s for Qwen4. Inkling-2 spent 4.4 s compiling its own kernels.

Several step sizes can share a compiled kernel. The SIMD-group matrix
kernels use one tile for one through eight tokens and two for nine
through sixteen. The four-token sweeps read the actual count at run
time. Sharing those kernels cut the number of kernels across the format
libraries from 2,454 to 2,159 on the M3 Ultra. The Q8_0
hyper-connection read and Q6_K matrix kernels later added one and
eighteen kernels respectively, bringing the count to 2,178.

With Qwen4-35B-A3B GSQ-RCO IQ2_S on that Mac, loading with an empty
kernel cache took 13.99 and 14.06 s, down from 15.59 and 15.72 s.
The two builds ran in opposite orders with the `ci` profile, all
features and on-demand loading. With cached kernels both
took 0.78–0.79 s. All runs matched the greedy token IDs and top-five
log probabilities over four steps after the same 64 prompt tokens.

#### Loading only the GGUF prompt kernels a model uses

On the SIMD-group matrix path, 25 GGUF formats each have four dense
and three grouped GEMMs. Each set of seven now lives alongside its
format's matrix-vector kernels. This removes 175 kernels from the
main library. FP8, NVFP4 and the Metal 4 matrix-unit GEMMs stay in
the main library. The backend creates GGUF GEMM pipelines on demand.

M1–M3 Ultra GPUs start loading format libraries in parallel when
opening a mixed GGUF. Automatic loading requires at least two formats
used by multiple matrices each. It skips singletons such as embedding
tables that may only be read on the host. Other GPUs load on demand.
Set `OXINFER_METAL_PRECOMPILE=0` or `1` to load on demand, or a value
of two or more to request that many workers and include singletons.

Each worker checks the same kernel cache and compiles the same source
as on-demand loading. Only one warmup runs at a time. Concurrent
requests share each library. The worker limit respects available CPUs
and allows one GiB of reported memory headroom per worker. With at
least 16 available CPUs and 16 GiB of headroom, the cap rises from
four to eight. `OXINFER_METAL_LIBRARIES=one` disables precompilation.
Use `OXINFER_METAL_TRACE=1` to see which libraries are read or compiled.

On the 96 GiB M3 Ultra, time from `Engine::load` to the first streamed
token fell by 35% on Qwen3.5 and 37–49% on Qwen4 with cold kernels,
averaging two runs. The table gives both runs in seconds. The paired
cached runs measure the same interval in fresh processes.

| Model | Cold before | Cold after | Cached before | Cached after |
|---|---:|---:|---:|---:|
| Llama 3.2 1B Q4_K_M | 7.935 / 7.817 | 6.901 / 5.837 | 0.273 / 0.272 | 0.266 / 0.265 |
| Qwen3.5 9B Q4_K_M | 11.116 / 10.306 | 7.384 / 6.603 | 0.920 / 0.929 | 0.923 / 0.920 |
| Qwen4 35B A3B UD-Q4_K_M | 13.440 / 12.642 | 8.493 / 7.865 | 0.920 / 0.920 | 0.909 / 0.907 |
| Qwen4 35B A3B GSQ-RCO IQ2_S | 17.981 / 15.172 | 9.220 / 7.796 | 0.816 / 0.793 | 0.796 / 0.803 |
| CellGemma E4B BF16 | 9.928 / 7.740 | 6.562 / 6.525 | 1.675 / 1.703 | 1.678 / 1.692 |

The two builds ran in both orders with all features, the `ci` profile,
macOS 27.2.1 and [startup timing](performance.md#measuring-startup-and-time-to-the-first-token).
Each pair used a fresh `OXINFER_METAL_SALT` and repeated it immediately.
The OS file cache was left alone. Hashes of the four reply tokens
matched across all runs for each model.

```sh
target/ci/examples/parity_bench "$MODEL" device=metal lookup=0 draft=none mtp=0 \
    startup=1 pp= tg=0 hash=1
```

#### Loading media kernels on first use

The default SIMD-group path also stores media operators in five
independent libraries. Diffusion transformers and CLIP share row
operations. UNet, Cohere ASR, voice isolation and ONNX each have a
library of their own. Using an image or audio model loads just the
groups it needs. A change to one group's shader source leaves the
text library and the other groups cached. Matrix-unit devices,
`OXINFER_METAL_MMA=0` and `OXINFER_METAL_LIBRARIES=one` keep the
previous layout.

This second change cut the M3 Ultra's main library from 538 kernels
to 426. Across the same five files and run order above, median time
to prepare the main library and its pipelines fell from 3.995 to
3.646 seconds with cold shaders and from 14 to 13 ms with cached
shaders. The cold measurement covers ten starts per build. It excludes
loading the model's format libraries. The first cold run of the new
build took 4.474 seconds, including 805 ms creating pipelines.
End-to-end results varied. With cold shaders, average time to the
first token fell from 6.99 to 6.28 seconds for Qwen3.5 and rose from
5.88 to 5.97 seconds for Llama 1B. All reply token hashes matched.

### Threads a threadgroup

A Metal kernel is dispatched with a number of threads a threadgroup, and a pipeline takes at
most `maxTotalThreadsPerThreadgroup` of them, which goes by the kernel (its registers, its
threadgroup memory) and by the GPU. Without Metal's validation layer a dispatch above it is
not refused: it computes something else and reports no error.

The Gated DeltaNet rule of a decode step (`dec_gdn_rule`: Qwen3.5 / 3.8, and the
LookAtMyQuant packs of them) keeps a value head's state in registers on `hdk / 32 * hdv`
threads, 512 for heads of 128 by 128. An M3 Ultra takes 1024 threads of it. The paravirtual
GPU of macOS virtual machines (GitHub's macOS arm64 runners, macOS 26.7) takes 448, and there
every decode step, batched row and verification pass of the tiny Qwen3.5 of the tests had
logits 0.85 to 1.3 from the CPU's and another likeliest token, where the prompt passes (128
threads of `pf_gdn_rule`) were within 0.002. Since v0.0.6 (October 28), on any device that
takes fewer than 512 threads of that kernel; no other device that does is known here. The
load's self-check compares distributions: on the tiny model's nearly flat ones those logits are
0.04 to 0.07 nats from the CPU's, under its 0.25, so the device stayed in use and the reply was
0.96 to 1.09 from the CPU's log-probabilities of its own tokens. (What it gives on a released
Qwen3.5 on such a device was not measured: there is none here.)

Since December 18:

- the plans ask the pipeline what it takes and, where it is less than the kernel needs, use
  `dec_gdn_rule_s` (`max(hdk, hdv)` threads: 128 for those heads; a column's state is read
  twice instead of kept in registers), whose values are within 1e-5 of the other kernel's;
  `oxinfer doctor` prints both limits. On the runner (448 threads of `dec_gdn_rule`, whose
  threadgroup memory is 6272 bytes; 1024 of `dec_gdn_rule_s`, 2176 bytes) the tiny Qwen3.5's
  steps are then within 0.002 of the CPU's logits and its replies, plain, with its MTP layer
  and with a DSpark draft, 0.0005 to 0.0013 from the CPU's log-probabilities, as on the M3
  Ultra (0.0006 to 0.0013);
- every dispatch is held to its pipeline's limit: since December 19 every Metal dispatch of
  the crate, of language, image, audio and video models alike (below). One above it is
  left out and takes the GPU out of use for the process, with the warning "kernel K was
  dispatched with N threads a threadgroup where this GPU takes M of it": such a GPU then
  computes on the CPU, slower, rather than something else;
- `tests/metal_families.rs` compares every family's reply but Inkling-2's with the CPU's of the
  same tokens, and the sound device's rows of the load's check with the CPU's logits (within
  0.05; 0.007 at most on the M3 Ultra), where it held the Qwen3.5 families to their own bits
  only.

`OXINFER_METAL_MAX_THREADS=448` on another Mac makes the plans choose as that device does (the
tests and the families' test pass with it on the M3 Ultra; the kernel it leaves out still runs
right there, so it does not reproduce the fault).

#### A device that takes fewer threads (December 19)

Until then the net above was all a device with lower limits had for most kernels: one
dispatch above a limit and every model of the process computed on the CPU. And it was
under the language models' passes only. Now:

**One place dispatches.** `src/metal_guard.rs` alone sets a pipeline on an encoder and
dispatches it, for every family: language, image (the diffusion transformers, the UNets,
the VAEs), audio (Whisper, Cohere Transcribe, the vocoders) and video (LTX). It notes what
each pipeline takes when it is set and holds each dispatch to it. `tests/metal_dispatch_guard.rs`
reads the sources on every platform: no other file of the crate names the selectors that
set a pipeline or dispatch one, the guard checks before each of its two sends, and the
kernels it dispatches in smaller threadgroups are written for that (below). The other half
is at run time: with `OXINFER_METAL_THREADS_STRICT=1` a dispatch above its limit panics,
and the tests run so under `OXINFER_METAL_MAX_THREADS`.

**What the kernels are dispatched with** on the M3 Ultra, where every pipeline takes 1024
(`OXINFER_METAL_THREADS_LOG=1` prints each kernel's; the library's tests and the integration
tests together dispatch 825 kernels): 158 on 32 threads a threadgroup, 91 on 64, 6 on 72
or 96, 411 on 128, 162 on 256, 4 on 512 (`dec_gdn_rule`, `dec_gdn_rule_t`,
`dec_qk_rope_t`, `dec_topk`) and 22 on 1024 (the argmax over the vocabulary and the
embeddings' norms of the decode plans, of DeepSeek V4.1 and of Inkling-2: `mk_argmax`,
`dec_amax_fin`, nine `d41_*`, `ink_amax`, `ink_embed_bf`, `ink_mix5`, `idr_argmax`;
`dec_loop_blend`, `dec_ple_gate`, `dec_qsa_topk`; the shared Metal draws `ink_samp` and
`ink_fsamp`). Some of these counts go by the model (a row's length, a head's width): a
released Qwen4 has `dec_rms_norm` and `dec_hc_post_norm` on 256, the tiny models on 32.

**A path at lower limits**, by how a kernel uses its threadgroup:

- a thread an element (66 kernels: the element-wise ones, the copies, the convolutions'
  and GEMMs' helpers; they read their position in the grid and nothing of the
  threadgroup): dispatched in threadgroups of what the device takes over the same
  elements. The same bits;
- a row a threadgroup, the threads striding over it (52 kernels or families of them: the
  norms, `dec_add_norm`, the argmax over the vocabulary, the embeddings, the top-k of the
  routers, RoPE, Inkling-2's and DeepSeek V4.1's mixes and norms): they ask how many
  threads their threadgroup has and are dispatched with what the device takes, in
  multiples of 32. A sum is then taken over other parts of the row, so the values are
  within rounding, not the same bits; a maximum or an index is the same;
- written for 8 SIMD-groups, 256 threads (37 kernels or families: the attention kernels of
  decoding and of prompt passes `dec_attn_*`, `dec_attv_*`, `pf_attn_*`, `pfa_*`,
  `pffs_*`, DeepSeek V4 / V4.1's and Inkling-2's, the prompt passes' norms, activations,
  router and MoE tail, the LoRA kernels, the LookAtMyQuant matrix-vector kernels): the
  shaders name that count `OX_SG`, and where a device takes fewer than 256 threads of one
  the library is compiled a second time with `OX_SG` 4 and the kernel dispatched on 128
  threads (the keys, rows or heads a SIMD-group took spread over 4 instead of 8; twice the
  threadgroups where a SIMD-group took a row of its own). Two of them, Inkling-2's gate
  and soft cap, do the 8 SIMD-groups' work in two passes and give the same bits; the
  others sum in another order;
- chosen by the plan, which asks the pipeline: the Gated DeltaNet rule (`dec_gdn_rule_s`,
  above), the routers' top-k (a logit a thread where the device takes as many threads as
  there are experts, else `dec_topk_s` / `pf_topk_s`, which stride), the tiled expert
  kernels (16 rows on 8 SIMD-groups, else on 4), the 512-wide heads of a prompt pass on
  the matrix units (`pfm_512` on 256 threads, else `pffs_512`), Inkling-2's draw on the
  device (1024 threads: below that the host draws from the logits the device hands
  back).

With the full limit every kernel is compiled from the same tokens as before (`OX_SG` is 8)
and dispatched as before.

**Held by results.** On the M3 Ultra `cargo test --release --lib` (1198 passed, 44 ignored)
and `cargo test --release --test '*'` (50 binaries, 109 passed, 11 ignored) pass as
before, with the kernels of GitHub's runners (`OXINFER_METAL_TUNE=m5
OXINFER_METAL_RESIDENCY=0`: 1198, and 107, two tests running their second process only
with residency sets), and with `OXINFER_METAL_MAX_THREADS=448`, `256` and `128`, each
with `OXINFER_METAL_THREADS_STRICT=1` (1198 and 109 each time): the same comparisons
with the CPU at the same tolerances, and no dispatch above a limit. What the tests had to
learn: a geometry of the tiled expert kernels, the wide delta rule and DeepSeek V4.1's
256-thread kernels are asked of the device before they are run directly, and the two
tests of Inkling-2's sampled chains skip where the host draws
(`Inkling2Model::device_draws`).

Released files, M3 Ultra, a prompt of 370 to 390 tokens and 128 tokens decoded at
temperature 0, median of 3 runs each, tok/s of the prompt / of decoding, the load's
self-check on:

| | the build before | full limit (1024) | 448 | 256 | 128 |
|---|---|---|---|---|---|
| Qwen3-8B Q4_K_M | 1026 / 104.3 | 1028 / 105.3 | 1026 / 102.1 | 1026 / 98.1 | 1009 / 86.5 |
| Qwen4-35B-A3B UD-Q4_K_M | 1380 / 104.2 | 1386 / 110.4 | 1379 / 101.3 | 1371 / 99.1 | 1370 / 93.3 |
| Inkling-2-Mini AD-Q4_K | 702 / 82.7 | 706 / 81.5 | 697 / 77.9 | 698 / 73.9 | 694 / 62.1 |
| MiniCPM5-15B-A2.5B Q4_K_M | 2196 / 197.0 | 2191 / 196.0 | 2194 / 195.9 | 2194 / 196.3 | 2183 / 168.2 |
| Qwen4-35B-A3B LookAtMyQuant 3.5 | 145 / 27.6 | 146 / 27.3 | 144 / 26.8 | 146 / 26.2 | 141 / 21.1 |

The self-check's largest distance is the same at every limit as at the full one and as
with the build before: 0.00638 nats for Qwen3-8B, 0.00750 for MiniCPM5, 0.00000 for the
three others (the prompt pass, two steps, a chain's two tokens and two batched rows of
each).

At the full limit each gives the text of the build before, byte for byte. Qwen3-8B and the
LookAtMyQuant pack give that text at every limit; Qwen4, Inkling-2-Mini and MiniCPM5 give
another continuation at some (sums in another order move a near tie at temperature 0),
every one on the device, with no warning. Decoding is up to 8% slower at 448
and up to 10% at 256 (what ran on 1024 or 512 threads: the argmax over the vocabulary,
the delta rule) and 14 to 24% slower at 128 (attention and the other 256-thread kernels
over 4 SIMD-groups instead of 8); prompt passes within 3%. (Qwen4's decoding at the full
limit ran at 104 to 111 tok/s over six runs of this build, the figure being the last
three's median; at 104 in the two runs of the build before.)

**What is left.** Below 128 threads no kernel has a narrower variant: the net. And a
kernel's threads can go by the model: a head's width for the delta rule
(`dec_gdn_rule_s`: `max(hdk, hdv)` threads, 128 for the released Qwen3.5 / 3.8 / Qwen4),
the experts for Inkling-2's router (a thread an expert), so a model larger than the ones
above can still meet the net at 128, said by its warning. None of this was run on a GPU
that has a lower limit itself, only under `OXINFER_METAL_MAX_THREADS` on one that takes
1024 (the paravirtual GPU of the CI runners runs the tiny models of the tests).

### Metal failures

A pass on Metal is one or several command buffers. One that comes back in error (the system
could not wire the memory the pass needs, a timeout, a device fault) used to be taken as "the
pass did not happen": the pass ran again on the CPU. But the buffers before it had run, and a
part of the failed one too. The Gated DeltaNet states, which the device updates in place, then
held a part of the pass, and the KV caches the rows of the buffers that completed: the CPU's
pass added to both a second time, and every later step on the device was refused because the
caches were one row ahead, without a word. With failures injected on Qwen4-35B-A3B
(`OXINFER_METAL_FAIL_AT`, below): one failed buffer gave other text than the clean run and 29 to
30 tok/s for the rest of the conversation; every third buffer failing on a 6418-token prompt
gave `ororororor`, every buffer failing `TheTheTheThe`.

Now a failed pass leaves the session as it was before it:

- the rows the completed buffers appended to the KV caches are cut back;
- for Qwen4 the recurrent states go back to the session's latest checkpoint at or before the
  position (the start without one) and the tokens since, which the session keeps for its n-gram
  contexts, run again on the CPU; the next pass is on the device again;
- other Qwen-family models with recurrent layers (Qwen3.5 / 3.8) do not keep their tokens: a
  multi-token pass puts back the states it copied before starting, a one-token step those of a
  checkpoint of that very position; without either, a warning says that this conversation's
  replies may be wrong until it starts again;
- a conversation with images since its last checkpoint cannot be replayed (the image embeddings
  are not kept): the same warning.

The failure is said once, with the system's error text, as a degraded-mode warning (`WARNING`
on stderr, `GET /health`). With the first buffer of a run failing, the 64 tokens are now those
of the clean run and decoding stays on the device (101.7 tok/s; the 96-token prompt took 0.96 s
in place of 0.35 s, its CPU pass); the same with buffers 3, 9 and 20 failing.
`tests/qwen4_metal_fail.rs` fails each of the first 40 command buffers of a conversation in
turn, and four sets of several, with and without a checkpoint: every pass's logits stay within
2.4e-5 of the clean run's (the device against the CPU: 2.4e-5); with the recovery taken out the
19th buffer already gives logits 5% off.

Why this matters on a smaller Mac: nothing in these runs fails on the 96 GB M3 Ultra, with or
without the 64 GB choices (`OXINFER_EMULATE_MEM_GB=64`). A report of garbled Qwen4 text on an M2
Max with 64 GB (v0.0.40) was not reproduced here on any of v0.0.40, v0.0.41 and this build
([qwen4.md](qwen4.md#the-publishers-gguf)); injected failures are the one way this machine
produced such text, and a machine with less memory and a slower GPU is where a command buffer
is likelier to fail. The warning now carries the system's reason when it does.

#### Every family: the clean reply or a named error (December 18)

The rule: after a failed command buffer a turn ends with the reply a clean run gives, or with
an error that says what happened. Never with text computed from a state that is part of one
pass and part of another. `tests/metal_families.rs` fails every command buffer of a request in
turn, then sets of several (three in a row, five spread, the last ones), on each family's tiny
model: a 70-token prompt and 12 tokens of reply, a 40-token prompt, a picture where the model
takes one, and three conversations decoded together as the server batches them. Each run must
give the clean run's tokens with log-probabilities within 0.02 of it, or fail with the named
error; a clean run after each must be the first clean run bit for bit. (For Inkling-2,
Qwen3.5 / 3.8 and Nemotron-H the run itself must be the clean run bit for bit or the named
error, also for a second turn of 40 and of 70 tokens in the conversation the session holds:
below.) (A reply of other
tokens passes only if a CPU that is given those tokens finds their log-probabilities as near
its own as the clean reply's are: what a half-written state gives is 2.4 to 3.4 away on the
model where this was tried.)

| Family | what a failed buffer costs | of the sets failed (alone; three together) |
|---|---|---|
| Qwen4 | the pass again on the CPU from the session's tokens, then the device again | all recovered |
| Qwen3, Llama, Gemma (no state updated in place) | the rows cut back, the pass on the CPU | all recovered (log-probabilities within 4e-6 to 3e-3), but the three buffers in a row on Qwen3 and Llama, where the output rows' product fails twice (below): the named error |
| DeepSeek V4.1, with a DSpark draft, with a picture | the same; a failed draft pass is a round without a draft | all recovered (within 4e-5) |
| LookAtMyQuant pack | the experts' sums on the CPU | all 36 recovered (within 5e-7) |
| Inkling-2, with its MTP layer | the pass again on the device, once: a pass of up to 16 tokens, a prompt pass of up to 64 (the device's rings hold the rows it overwrote), a longer prompt pass of a session that held nothing (from the start). Failing again, or a longer prompt pass in a conversation the session holds: the request fails | all the clean reply bit for bit, or the named error: 39 and 2 of 41; the 40-token prompt 13 and 2 of 15; a second turn of 40 tokens 22 and 3 of 25, of 70 tokens 19 and 6; three together 23 and 3 of 26; with MTP 33 and 2 of 35, 13 and 3 of 16, 26 and 2 of 28, 22 and 5 of 27 |
| Qwen3.5 / 3.8, with experts, with its MTP layer | the pass again on the device, once, from the recurrent states before it: a step writes the new states beside the old ones, a prompt or verification pass copies them first. Failing again: the request fails | all the clean reply bit for bit, or the named error (every set of one buffer recovered; the named ones are buffers failing in a row): 37 and 1 of 38; the 40-token prompt 15 and 1 of 16; a second turn 22 of 22 and 26 and 1 of 27; three together 24 of 24; with experts the same and 26 and 1 of 27 twice; with the MTP layer 38 and 1 of 39, 15 and 1, 26 and 1, 27 and 1 |
| Qwen3.5 with a DSpark draft | the same; a failed draft pass is a round without a draft | 42 the clean reply bit for bit and 1 the named error of 43; 15 and 1 of 16 |
| Nemotron-H | the same with its Mamba-2 states | 29 and 2 of 31; 14 and 1 of 15; a second turn 24 of 24 and 21 and 1 of 22; three together 28 of 28 |

The named error is a 500 with code `gpu_pass_failed` from the server (an error event on a
stream) and the text `gpu: a pass failed on the device part of the way ...`; the library's
call panics with that text, the pool resets the session, and the next request of the
conversation starts from its prompt. Decoded together, the other conversations of the step
fail with it too where the step's rows share its command buffers and its states (Inkling-2;
a step of Qwen3.5 or Nemotron-H rows that fails twice is run for each conversation alone).
Before, the Qwen3.5 case went on
with a warning ("this conversation's replies may be wrong"), Inkling-2 and Nemotron-H went
on without one, a failed chain panicked without a name, and a failed batched step said `a
batched decode step failed` and no more.

**A failed pass runs again on the device, not on the CPU (December 18, later).** The first
form of this rule let a pass that failed run again on the CPU. For the families
without state on the device that is the clean reply within rounding. For Inkling-2 it was not always: with three
conversations decoded together, 5 of 26 failure sets gave other tokens at a near tie, since
a pass computed on the CPU rounds otherwise than the same pass on the device, and a reply
then told that a buffer had failed. And Qwen3.5 / 3.8 and Nemotron-H failed the request for
most decode steps (27 of 38 and 21 of 31 sets), because the device updated their recurrent
states in place and nothing held the states from before the step.

Now, for Inkling-2, Qwen3.5 / 3.8 and Nemotron-H, a failed pass is put back and run again on
the device, once. The same kernels on the same inputs give the same bits, so the reply is the
clean run's bit for bit, which the test now asserts for these families (no tolerance, no
comparison with the CPU); a pass that fails twice in a row ends the request with the named
error. What it took:

- **Decode steps of the recurrent families write the new states beside the old ones**
  (`DecodePlan::step_aside`, `step_rows_aside`): each session has a second set of buffers for
  its Gated DeltaNet or Mamba-2 states, the step's kernels read one set and write the other,
  and after a step that succeeded the session exchanges the two (two pointers, no copy). A
  step that fails has changed nothing it read. The chained greedy passes rotate three sets
  the same way, so that a chain that fails keeps the states of its last pass that completed.
  Cost: nothing measurable per token (Qwen3.8-27B IQ2_XS on the M3 Ultra, 300 tokens, three
  runs each: greedy 37.7, 37.7 and 38.2 tok/s with the states aside, 37.7, 37.7 and 37.8 in
  place; sampled 37.5, 37.5, 37.5 against 37.4, 37.5, 37.5); once a session, the second set
  is allocated at its first step; and as much host memory again as the states, 19 MB a session for
  Qwen3.5-0.8B and 149 MB for Qwen3.8-27B, which the session's size counts.
  `OXINFER_METAL_STATES_ASIDE=0` writes in place as before (a failed step is then the named
  error); the test runs its recurrent families both ways and the 9 replies (one conversation,
  40 chained tokens, three together) are the same bit for bit.
- **A prompt pass copies the recurrent states before each chunk** on Metal (a 1509-token
  prompt on Qwen3.8-27B: 387.1 to 387.7 tok/s with the copies, 388.4 to 388.7 without, three
  runs each, 0.3%; the same switch turns them off) and puts them back to run the chunk again; a verification pass does so with
  the copy it already took for its rewind, and the replay of its kept tokens runs again from
  that copy too. Before, a prompt pass in a conversation the session held had no states to go
  back to (a checkpoint exists only for some positions).
- **Inkling-2's passes run again on the device**: its caches are rings indexed by position
  that keep 64 rows beyond the window, so a pass of up to 64 tokens is written again over
  what it wrote; a longer prompt pass of a session that held nothing starts over from the
  first token; a longer one in a conversation the session holds has overwritten rows of the
  positions before it and is the named error (6 of the 52 sets of the 70-token second turn).
- **The product of a few rows** (`matvec_rows`: a prompt's last row through the output
  matrix, a drafter's heads) keeps nothing on the device and runs again there once; it was
  the one place where a Qwen3.5 reply decoded with two others came out 4.8e-7 from the clean
  one (the row after the prompt, computed on the CPU after the failure). Failing twice it is
  the named error for every family, a drafter's head included.

On the real file (Qwen3.8-27B IQ2_XS, `oxinfer --max-tokens 80`, `OXINFER_METAL_FAIL_AT`):
with buffer 12 failed, and with buffers 30, 55 and 120, the greedy reply is the clean run's
byte for byte, at 36.4 and 35.7 tok/s against 36.5; sampled (`--temp 0.7 --seed 5`), the same
with buffer 25 and with 40, 90 and 150 (36.3 and 34.3 against 36.4); with buffers 100 and
101, a step and its second run, the request ends with the named error.

Left as it was: Qwen4, Qwen3, Llama, Gemma, DeepSeek V4.1 and the LookAtMyQuant packs run a
failed pass again on the CPU and give the clean reply's tokens with log-probabilities within
4e-6 to 3e-3 of it, not its bits (their rows of the table).

**Inkling-2's tiny model and the device's prompt kernels.** While the first form of the test
was written, Inkling-2's tiny model gave replies 0.3 to 2.6 from the CPU's log-probabilities
on some prompts, and the test chose prompts where it did not. That is the tiny model's
conditioning and not a fault of the kernels (`tests/inkling_prompt_metal.rs`, 60 prompts of
17 to 130 tokens, the stream entering each of the 26 layer applications compared token by
token with the CPU's):

| | prompts with a token whose stream jumps (more than 5% of the scale) | streams before a jump | logits of the others |
|---|---:|---:|---:|
| device, prompt kernels (half-precision operands) | 47 of 60 | within 7.0e-3 | |
| device, decode kernels, the prompt fed 16 tokens a pass (float32) | 0 of 60 | within 1.5e-5 | 0.0000 nats |
| CPU against CPU, its input rows moved by a relative 1e-3 | 56 of 60 | within 1.2e-2 | |
| the same, 1e-4 | 28 of 60 | within 1.8e-3 | |
| the same, 1e-5 | 0 of 60 | within 1.7e-4 | 0.0002 nats |
| the same, 1e-6 | 0 of 60 | within 2.7e-5 | 0.0000 nats |
| device, prompt kernels, the same weights with every token through all 8 experts | 0 of 60 | within 3.0e-3 | 0.0087 nats |

The tiny checkpoint sends each token to 2 of 8 experts by a router of random weights, where
the third expert's score is often within 1e-4 of the second's. The prompt kernels multiply
operands rounded to half precision (a relative 2e-4 to 5e-4), which is enough to send a token
to another expert at some layer: its stream then jumps by 0.2 to 0.6 of the scale at that
token and layer (the same token and layer for every prompt that shares the prefix), and the
reply is another one. There is no threshold at 64 tokens: jumps appear from 17 tokens on, and
a longer prompt has more tokens that can meet a near tie. The CPU does the same against
itself when its input moves by as much, the float32 decode kernels never do, and with
nothing to route the prompt kernels are within 0.0087 nats on all 60 prompts. A trained
router does not sit on ties: Inkling-2 Mini is within 0.00178 nats of the CPU at every
position `oxinfer doctor` compares, its 611-token prompt included. The failure test no longer
chooses its prompts and no longer compares Inkling-2 with the CPU: it asks for the clean
run's bits.

**The validation layer.** With `MTL_DEBUG_LAYER=1` (Metal's API validation) the Metal tests
gave two errors, both a buffer a kernel declares and does not read in that case, left
unbound: the multi-token RoPE kernel (`dec_qk_rope_t`: the two buffers for the half rows a
prefill plan writes beside the f32 cache, when the plan writes none and in a batched row's
step; 1865 messages in the part of the run looked at) and the one-token attention with the
rotation folded in (`dec_attnr_*`: its table of cosines and sines when no dimension is
rotated, 289 messages). Both are bound now, to the arena and to a word of zeros (this is
what an older note called "dummy buffers for the `dec_qk_rope_t` validation messages").
Twelve test binaries (`metal_families`, `qwen4_metal*`, `gpu_chain`, `gpu_qwen4_reuse`,
`gpu_draft_plain_bits`, `gpu_nemotron_short`, `inkling_exact_metal`, `inkling_draft_metal`,
`deepseek41_dspark_metal`, `metal_split_attention`) then pass under the layer without a
message. Its warnings (redundant bindings, an encoder ended without work: 748 of those) are
not errors and were left.

### Switches for reproducing another machine

For reproducing on one Mac what another would do. None changes a default.

| Variable | |
|---|---|
| `OXINFER_EMULATE_MEM_GB=N` | the machine's memory as every decision that reads it sees it (which weights stream, which experts are wrapped per pass, the session cache's share): `64` on a 96 GB machine takes the choices of a 64 GB one. The memory itself is not limited |
| `OXINFER_METAL_RESIDENCY=0` | no residency sets, as before macOS 15: buffers are bound per pass |
| `OXINFER_EMULATE_MEM_PRESSURE=N` | the system's memory pressure as every decision that reads it sees it (`kern.memorystatus_vm_pressure_level`: 1 normal, 2 warning, 4 critical): `2` has Mistral 5 stream a release it would keep whole, or give the routed experts its device holds back at the next pass ([Mistral 5](mistral-5.md#on-a-mac-metal)) |
| `OXINFER_METAL_MAX_BUFFER_GB=N` | a buffer above N GiB is refused, as a device refuses one above its `maxBufferLength` (58.3 GiB on the 96 GB M3 Ultra, about 0.6 of the memory). `OXINFER_METAL_WRAPS=1` prints the wrapped buffers of 256 MB and more: Qwen4-35B-A3B's largest is 0.39 GiB (weights are wrapped tensor by tensor) |
| `OXINFER_METAL_MMA=0` | no matrix units (every GEMM in f32) |
| `OXINFER_METAL_MAX_THREADS=N` | every pipeline is taken to have at most N threads a threadgroup: the plans choose their kernels and every dispatch is held as on a device with that limit (448: the paravirtual GPU of macOS virtual machines, see [Threads a threadgroup](#threads-a-threadgroup)) |
| `OXINFER_METAL_THREADS_LOG=1` | prints each kernel's name, the threads a threadgroup it is dispatched with and its pipeline's limit, once per pair |
| `OXINFER_METAL_THREADS_STRICT=1` / `list` | a dispatch above its pipeline's limit panics instead of taking the GPU out of use (the tests' way of finding one), or (`list`) is printed once and dispatched as asked: for listing what a model would meet under `OXINFER_METAL_MAX_THREADS` on a GPU that takes more, never on the device with the lower limit itself |
| `OXINFER_METAL_TUNE=m3` / `m5` | the kernels of that class of GPU |
| `OXINFER_METAL_PRECOMPILE=N` | Load up to N format libraries concurrently when opening a mixed GGUF ([limits and defaults](#loading-only-the-gguf-prompt-kernels-a-model-uses), automatic on M1–M3 Ultra, 0 for on demand) |
| `OXINFER_METAL_LIBRARIES=one` | one library for every kernel of the backend, as before December 19, instead of a library a weight format ([Compiling less](#compiling-less-the-first-start-of-a-build)) |
| `OXINFER_METAL_SALT=text` | a comment at the end of every kernel source, so that no cache (macOS's or oxinfer's) has the libraries: for timing a first start |
| `OXINFER_KERNEL_CACHE=0` / `DIR` | the compiled kernel libraries are not kept (every start compiles them, or finds them in macOS's own cache), or are kept in `DIR` instead of `~/.cache/oxinfer/kernels` ([A start that takes 13 s more on a Mac](#a-start-that-takes-13-s-more-on-a-mac)) |
| `OXINFER_METAL_FAIL_AT=N[,M...]` | the Nth, Mth... command buffers the host waits for are reported as failed though they ran: every family's passes, the chains, the batched rows, the drafters' and the backend's own products |
| `OXINFER_METAL_STATES_ASIDE=0` | Qwen3.5 / 3.8 and Nemotron-H update their recurrent states in place and a prompt pass does not copy them first, as before December 18: a decode step that fails is then the named error ([Metal failures](#metal-failures)) |
| `OXINFER_METAL_WRONG=1` | every pass on the device hands back wrong values (hidden states and logits reversed and four times too large, a chain's tokens changed) |
| `OXINFER_METAL_PIPES=1` | prints each kernel's thread limits as its pipeline is made |
| `OXINFER_GPU_PLAN_DEBUG=1` | prints why a pass was not taken by the device, and a failed buffer's error |

### A reply that went by the thread count

A reply should be the request's and the model's, not the machine's: the same bits with 4
threads as with 32. The kernels are written for that (a row of a product does not depend on
the rows computed beside it, a query's attention not on the other queries), and
`tests/thread_count_bits.rs` now holds every language-model family to it: the tiny model of
each of the 20 (Inkling-2 in two shapes, Qwen3.5 dense and MoE, Qwen4, Qwen3, Llama, Gemma,
MiniCPM, Nemotron, Mistral 5, Mistral Large 4, GLM-5.3 and its Flash, LongCat, Kimi, Ripple,
Raon, DeepSeek V4 and V4.1) as bf16, `q8` and `q4`, on the CPU with pools of 1, 2, 3, 5, 8,
16 and 33 threads, prompts of 530 and 700 tokens and a greedy reply of 6 tokens with its
log-probabilities: 58 runs, the same bits (x86-64, AVX-512; aarch64, a DGX Spark). Since
December 20 a pool of 4 threads is compared too, and Muse Glimmer in four forms (its bf16
release in the three formats, the tiny forms of its INT4 and NVFP4 releases, and bf16 weights
with its quantizers in the three formats): 66 runs, the same bits (x86-64, with the AVX-512
kernels in 62 s and under `OXINFER_SIMD=avx2` in 67 s).

What was found, December 19, each of the same kind: a sum split into as many parts as the
pool had threads, the parts added in their order, so that the number of parts was in the
result's last bits.

| Where | What went by the thread count | Now |
|---|---|---|
| Inkling-2, CPU attention of a few queries past 512 positions (`attend_grouped`: decode steps, short passes) | the keys of a query were read in `threads / (queries x key heads)` slices, at most one per 512 keys, and the slices' partial softmaxes summed: a step's last bits, and now and then a token | one slice per 512 keys the query reads, at most 32, whatever the pool and the other queries |
| Whisper, cross attention | `2 x threads / (queries x heads)` chunks of the audio positions: a transcript's log-probabilities, by `--threads` and by how many hypotheses decoded together | chunks of 256 positions (6 for 30 s) |
| Stable Diffusion's group normalization (`sd::ops::GroupNorm`: the UNet and the VAE) | four chunks of pixels per thread for the per-group sums: an image's last bits | chunks of 256 pixels |
| The `hybrid` and `fast` prompt kernels on a CPU with SME (Apple M4 and later) | the row blocks of a product go to two kernels that round differently (SME, and the int8 GEMM on NEON), by the blocks' numbers, and the blocks' sizes came from the thread count: which rows took which rounding | where the two share a product, blocks laid out as for 16 threads |

With the old slicing the test's six Inkling-2 runs differ from 3 threads on (the replies'
tokens happen to be the same there, their log-probabilities are not). The cost of the new one
is not measurable: the tiny wide Inkling-2 on a loaded 32-core Threadripper, ms per decode
step at 600 / 2000 / 6000 positions of context, before and after: 2.14 / 10.66 / 58.56 and
2.29 / 9.22 / 65.65 with 4 threads, 2.90 / 5.17 / 23.73 and 2.92 / 5.35 / 21.24 with 16, 2.78
/ 4.95 / 15.64 and 2.74 / 5.07 / 15.32 with 32 (each the best of three; the two runs are
minutes apart on a machine doing other work). Whisper's and the group norm's have unit tests
(1 to 40 threads; 1, 2 and 5 queries), not timings: the work is the same, in chunks of a
fixed size. **The SME change was not run**: no machine with SME was at hand (the Mac Studio
is an M3 Ultra); it compiles for `aarch64-apple-darwin`, and on such a Mac the blocks are a
quarter smaller than with 12 threads and a ninth larger than with 18.

Looked at and left as they are, because their parts are whole rows, tokens or elements, each
computed by one thread whatever the split: the attention of every other family (shared
heads, blocked, per head), the matmuls' row blocks and token tiles in every format outside
the hybrid case above, the grouped products of the routed experts, DeepSeek V4's indexer,
the MoE batching, the adapters' training (fixed parts since it was written), the image and
audio models' elementwise passes, the voice isolator's scan, the tokenizer and the readers.

Found by that test on the way, and not a matter of threads: **a float32 checkpoint with a
tied embedding table, loaded as `q8` or `q4`, embedded its tokens with freed memory.** A
float32 or float16 tensor is read through a bf16 copy, which the loader frees once the matrix
is quantized; Gemma's embedding table is the LM head's tensor and went on reading the copy.
The tiny Gemma gave logits of one value on most loads and other logits on others, by what the
process had allocated before, on the CPU as on a GPU. The released Gemma checkpoints are
bf16 and were not affected; a float32 fine-tune loaded with `--quant q8` was. A copy that a
table keeps, or that is handed out twice, is no longer freed
(`tests/float_checkpoint_quant.rs`: six loads of each format in a row, the same bits, the
exact head's token).

## CUDA

**Startup (December 31).** CUDA loads the dense matrix products and
convolutions at startup. The first decode or prompt graph loads the common
graph kernels and the attention kernels for the head widths it uses
(64, 128, 256 or 512). Concurrent requests share these modules. A model
with mixed widths can load several. Mistral 5 uses the dense kernels and
its own device paths, so it can skip compiling the graph kernels. If a
graph module fails to load, CUDA reports the failure once and keeps the
dense kernels available.

On Turing (`sm_75`), native BF16, Q8 and symmetric Q4 short products
use dedicated row kernels. The full GGML and decode graph modules use
operations introduced with Ampere, including warp reductions and
asynchronous copies. Those modules remain unavailable on Turing.
The CPU handles operations that the device declines.

`cargo test --lib turing_native_row_modules_compile -- --ignored`
checks the row modules with NVRTC alone. This covers compilation for
Turing. Inference on a physical Turing card remains unverified.

On an RTX 5080 the default cache files in `~/.cache/oxinfer/kernels/`
include `dense-fast-sm120.bin`, `decode-fast-sm120.bin` and, for a model
with head width 256, `attention-256-fast-sm120.bin`.
`OXINFER_KERNEL_CACHE=DIR` changes the directory and `OXINFER_KERNEL_CACHE=0`
disables oxinfer's cache. The file name identifies the compute capability and fast
math. The source must match byte for byte, including the device's prefetch setting
and the affine Q4 row count. A missing file, a source change or a driver refusal
leads to a new NVRTC compilation.

On a DGX Spark (GB10, CUDA 13.0) with the driver's cache disabled,
`CudaBackend::new(0)` took 48.38 and 48.49 seconds with the original
combined module and 0.98 and 1.00 seconds with the dense module alone
(fresh processes and cache directories, `ci` profile). With cache hits,
the medians of six runs per build in alternating order were 215 and
196 ms. These times exclude opening a model. A graph model still pays
for compiling its graph kernels on the first cache miss.

On Mistral 5 Nano the graph modules stayed unloaded through a 4,096-token
prompt and 16 steps. Every hidden row, final index selection and logit
matched the combined module byte for byte. On Qwen4-35B-A3B UD-Q4_K_M,
which uses graphs, the tokens and top 20 log probabilities matched for
64 greedy steps after 128, 511 and 2,048 prompt tokens.

On the same GB10, fresh `pf_check` processes with that Qwen4 model,
128 prompt tokens and 64 greedy steps took 53.44 and 50.76 seconds
compiling all head widths together, 18.42 and 17.67 seconds with the
256-wide kernels and common graph kernels compiling in parallel (ABBA).
The latter took 22.69 seconds when compiled serially. Dense kernels and
weight formats were cached, the graph caches were empty and the driver's
cache was off. The two modules use the `OXINFER_CUDA_PRECOMPILE` budget
below. With fewer than two workers they load serially.

Each CUDA attention module now covers one head width and one KV cache
format. The plan uses the effective format after any fallback, including
f32 for sparse Qwen4 attention. Other widths and formats load when needed.
For head width 128, compiling just the half-cache attention kernels took
1.78 s on GB10 and 3.92 s on the shared RTX 5080 host, down from 7.44 s
and 14.71 s for all formats. These are single NVRTC calls. Their time can
overlap compilation of the common module. Across all four widths and all
three cache formats, each of the 158 attention kernels had identical
machine code before and after on both architectures.

The common graph module also leaves the large Q4 matrix-vector sweeps
to the first plan that uses them. Symmetric Q4 and affine Q4 have separate
modules. All 121 original kernel bodies across the three modules matched
byte for byte on SM120 and SM121.

With both changes, the first local Qwen3-Reranker-0.6B CLI request on GB10
took the following wall times in seconds (two runs per version, reversed
order). Each cold run used a new oxinfer kernel cache and disabled the
driver cache. Each warm run reused that oxinfer cache in a fresh process.
The model files were warm. The query and three documents were identical,
and the JSON results matched exactly within each weight format.

| Weights | Cold before | Cold after | Warm before | Warm after |
|---|---:|---:|---:|---:|
| BF16 | 18.92, 19.10 | 12.78, 12.70 | 1.03, 0.96 | 0.97, 0.96 |
| `--quant q4` | 19.87, 18.62 | 14.42, 15.30 | 1.23, 1.20 | 1.38, 1.25 |

Neither prompt-only run needed the Q4 sweeps. The BF16 run wrote 5.19 MB
of compiled kernels, down from 8.50 MB.

The CUDA kernels for packed MXFP4 expert rows and native BF16 short
products on GB10 compile separately from the full GGML modules. Native
BF16 reuses the full module when loaded or when the kernel uses
`MV_ROWS`. On that Spark, `mistral5_check --long` with Nano, 512 prompt
tokens, 16 steps and a replay of those steps took 10.69 and 10.84 seconds
with the full modules, 6.54 and 6.55 with the smaller modules (ABBA).
These are wall times with empty kernel caches, the driver cache off and a
warm file cache. The cache files for these two formats together fell from
2.55 to 0.98 MiB. The hidden rows, final selections and logits matched
byte for byte at 511, 512 and 4,096 prompt tokens.

For native Nano prompts on the GB10, the first device pass can compile
the MXFP4 expert rows, BF16 decode products and wide BF16 prompt tiles
concurrently. This uses the same CPU and memory budget as GGUF warmup.
The shorter prompts that fit in one 64-row tile leave the wide kernel
lazy. With the wider prompt tiles and the revised expert sweep, the
512-token test above took 6.79 and 6.77 seconds before parallel warmup
and 6.09 and 6.04 after. Setting `OXINFER_CUDA_PRECOMPILE=0` kept
compilation serial and took 6.70 seconds. All saved outputs matched.

For `--quant q8` and symmetric `--quant q4` the GB10 also compiles
the short row products separately. A full module loaded by a prompt
graph is reused. In the same empty-cache test, including quantization
at load, wall times in seconds were as follows.

| Nano trunk | Full module | Short products with parallel warmup | Short products, serial |
|---|---:|---:|---:|
| `--quant q8` | 10.81, 10.65 | 8.08, 7.99 | 8.51 |
| `--quant q4` | 9.81, 9.74 | 6.63, 6.74 | 7.33 |

Within each quantization the hidden rows, selections and logits matched
byte for byte, both here and at 19, 959 and 4,096 prompt tokens.

Nano's decay, update and indexer gates stay in BF16 when the trunk is
quantized. Their short products now share the same parallel warmup
as the quantized projections.

On December 30, on a shared Threadripper 9970X with an RTX 5080 and NVRTC 13.4,
`CudaBackend::new(0)` took 838 ms before and 123 ms with a cache hit (medians of
five fresh processes per build in alternating order, driver's own cache warm).
These times exclude opening the model. With OmniCoder-9B Q4_K_M, `pf_check`
gave identical tokens and top 20 log probabilities for 64 greedy steps after
64, 256, 511, 512 and 2048 prompt tokens.

For a cold start, `OXINFER_NVRTC_THREADS=8` lets NVRTC split its optimization
passes across up to eight workers per compilation. The count is capped at the
available host parallelism. Values below two or an unset variable leave NVRTC
at its default. Older versions that reject `--split-compile` retry without it.
Split compilation can produce different machine code, so it is opt-in and has
separate cache entries (`-split8.bin` for eight workers).

Measured on the same machine with the driver's cache disabled, one cold
`nvrtcCompileProgram` call took 65.9 s for the main module and 27.4 s with eight
workers. The Q4_K and Q6_K modules took 12.1 and 9.2 s, down to 5.4 and 3.9 s.
OmniCoder-9B gave the same token and log probability traces above.

A mixed-format GGUF load can also compile independent formats concurrently.
`OXINFER_CUDA_PRECOMPILE=4` starts up to four compilers when opening the file,
before uploading weights. It allows one worker per GiB of host memory
headroom, up to the CPU count divided by the NVRTC threads per compiler.
With at least 16 such CPU slots and 16 GiB of headroom the cap rises from
four to eight. On a DGX Spark (integrated SM 12.1) with at least eight
available CPUs and 8 GiB of headroom, the default uses this budget when
at least two formats occur on multiple matrices each. It starts the longer
IQ2 compilations first and skips formats used only once, such as a token
embedding that needs no matrix product. Set `OXINFER_CUDA_PRECOMPILE=0`
to compile on demand, the default elsewhere. An explicit value of two or
more includes singletons. Concurrent requests for the same format share one
compilation.

On a GB10 with 20 CPU threads, the following elapsed times include loading
Qwen3.8-27B, reading 128 prompt tokens and producing eight greedy tokens.
Each build ran twice in ABBA order. Each cold run started with the model
in the file cache, NVIDIA's cache disabled and only the per-format modules
absent from oxinfer's kernel cache. A fresh process then repeated the run
with those modules present.

| GGUF | Previous cold (s) | New cold (s) | Previous warm (s) | New warm (s) |
|---|---:|---:|---:|---:|
| UD-Q3_K_XL | 45.19 / 44.23 | 22.34 / 22.86 | 3.92 / 4.08 | 3.90 / 4.02 |
| UD-Q4_K_M | 22.43 / 22.22 | 14.79 / 14.54 | 4.31 / 4.34 | 4.29 / 4.22 |

Peak RSS for UD-Q3_K_XL rose from 12.98 to 13.68 GiB. Each compiled module,
token and top-20 log probability trace was byte-identical between builds.
The command used the `ci` profile with the `gpu` feature and no defaults.

```sh
CUDA_CACHE_DISABLE=1 OXINFER_KERNEL_CACHE="$cache" \
  target/ci/examples/pf_check "$model" tools/bench/corpus.txt "$trace" \
    n=8 top=20 tokens=128 device=cuda mtp=0 draft=none lookup=0
```

On a GB10 with 20 CPU threads and Qwen4-35B-A3B UD-Q4_K_M, a fresh
`parity_bench` process reading 64 prompt tokens and generating eight took
89.9 s on demand and 67.9 s with automatic preparation. Both runs began
with empty kernel and driver caches and a warm file cache. The next three
processes per setting took a median 4.33 and 4.32 s respectively. Both
produced byte-identical kernel cache files. The tokens and top 20 log
probabilities for 64 greedy steps after 128, 512 and 2048 prompt tokens
also matched byte for byte.

On that RTX 5080, one fresh process per setting loading
Qwen3.8-27B-GSQ-RCO-IQ2_XS-mtp.gguf and processing 32 prompt and 64 greedy
tokens took 153.0 s on demand and 66.3 s with four compilers. The main and chain
modules were cached, all per-format modules were cold, the NVIDIA cache was off
and each NVRTC compilation used its default thread count. Peak RSS rose from
8837 to 9128 MiB. The tokens and top 20 log probabilities were byte-identical.

Measured on an RTX 5080 (16 GB, compute capability 12.0) against a 64-core AVX-512 CPU, with a
3,600-token prompt for the language models; "same" is the CPU path's result compared with `--device
cuda`.

| Model | Exercises | Agreement with the CPU | CPU | CUDA |
|---|---|---|---|---|
| Qwen3.5-0.8B bf16 | GEMM | logits bit-identical, same text | 609 tok/s | 915 tok/s |
| Qwen3.5-0.8B `--quant q8` / `q4` | GEMM | same text | 646 / 632 tok/s | 923 / 927 tok/s |
| mlx-community/Qwen3-4B-4bit | affine Q4 | logits bit-identical, same text | 144 tok/s | 220 tok/s |
| mlx-community/gemma-4-26b-a4b-it-4bit (MoE) | affine Q4 dense layers, attention, routed experts (the layers whose experts fit in VRAM; the rest on the CPU) | logits rel L2 1.3e-3, same top 3: the device attention sums in another order (with it off the dense path is bit-identical; the experts add 1.4e-6) | 112 tok/s | 169 tok/s (149 with the experts on the CPU) |
| Qwen3.5-9B (15.9 GB of streamed weights, more than fits) | layers past VRAM stay on the CPU | logits bit-identical, same text | 94 tok/s | 261 tok/s |
| SD-Turbo, 512x512 | convolutions, norms, attention | 83.4 dB; `OXINFER_GPU_CHECK=1` worst rel L2: attention 3.5e-6, conv+norm 1.5e-6 | UNet 2.56 s, VAE 9.16 s | UNet 0.88 s, VAE 1.83 s |
| whisper-small `--precision bf16` | encoder | same transcript | encoder 1.44 s | encoder 0.50 s |
| FLUX.1-Kontext-dev `--quant q4`, 512x512, 4 steps | GEMM, attention, norms, VAE | 71.3 dB (max pixel diff 1); `OXINFER_GPU_CHECK=1` worst rel L2: attention 4.1e-6, conv+norm 4.1e-7 | 516 s whole run | 47 s whole run |
| Chroma1-HD bf16, 512x512, 4 guided steps (8 passes) | GEMM, attention with the mask's score bias, VAE; the 17.8 GB transformer is more than fits, the rest stays on the CPU | first-step velocity 2.0e-6 from the CPU's, 57.2 dB after the 4 steps (max pixel diff 16: the transformer amplifies rounding, see [Chroma](chroma.md#agreement-with-diffusers)) | 95 s whole run | 92 s whole run |
| FLUX.1 [dev] Q4_0 GGUF, 512x512, 4 steps, whole transformer passes (December 2026) | every block of a pass on the device ([FLUX.1](flux.md#whole-passes-on-cuda)), VAE | first-step velocity 4.2e-6 from the CPU's, 91.2 dB after the 4 steps (per operation: 1.4e-6, 92.2 dB) | 10.9 s per pass | 0.64 s per pass (per operation: 9.0 s); 2.22 s at 1024x1024 (26.7 s) |
| Chroma1-HD Q4_0 GGUF, 512x512, 4 guided steps (8 passes), whole transformer passes | the same with the mask's score bias in the attention kernel | first-step velocities 4.2e-6 / 1.3e-6 from the CPU's, 59.0 dB after the 4 steps (per operation: 58.4 dB) | 9.7 s per pass | 0.64 s per pass (per operation: 8.9 s); 2.23 s at 1024x1024 (26.6 s) |
| Qwen-Image-2512 `--quant q4 --mmap`, 512x512, 4 steps | GEMM, attention, VAE | 56.0 dB (max pixel diff 33) | 718 s whole run | 69 s whole run |
| Step1X-Edit-v1p2 `--quant q4 --mmap`, 4 steps | GEMM, attention, VAE | 70.5 dB (max pixel diff 1) | 3,201 s whole run | 938 s whole run |
| OmniGen2 `--quant q4`, edit at 512x512, 4 steps | GEMM, attention, VAE | 82.4 dB (max pixel diff 2) | 552 s whole run | 73 s whole run |
| BAGEL-7B-MoT `--mmap --max-size 512`, edit, 4 steps | GEMM, attention, VAE | 78.7 dB (max pixel diff 1) | 517 s whole run | 85 s whole run |
| Janus-Pro-1B `--generate-image` | GEMM, image decoder | 95.6 dB (max pixel diff 1) | 84 s whole run | 38 s whole run |

Short inputs stay on the CPU (see `wants`), but opening the device costs about 0.1 s at start-up.

The Qwen3.5-0.8B bf16 row is the op-by-op prompt path, which `OXINFER_PREFILL_GPU=0` still runs
(logits bit-identical to the CPU's). By default the prompts of a model loaded as bf16 now take
whole-pass plans (below): 22,000-25,000 tok/s on this model from 512 tokens on, the first step
within the fast GEMM's rounding of the CPU's ([RTX 5080,
CUDA](performance.md#rtx-5080-cuda-november-2026)).

Prompt speed with `--quant` weights that fit, measured again in November 2026 with llama-bench
style passes (Qwen3.5-9B: q4 391-397 tok/s at 512 tokens and 364-368 at 2048, and where the time
goes): [x86-64 CPU kernels](performance.md#x86-64-cpu-kernels-november-2026).

**Decoding.** Whole decode steps run on the GPU as compiled plans of the decode graph
(`cuda_decode.rs`, the kernels ported from Metal's): matvecs (bf16, Q8, Q4, affine Q4, the GGUF
block formats, see below), norms,
RoPE, attention (split over up to 64 chunks for long contexts), Gated DeltaNet, MoE routing and
experts. 128 greedy tokens after a short chat prompt (fixed system prompt; the default one
carries the time), same machine:

| Model | CPU decode | CUDA decode | Text |
|---|---|---|---|
| Qwen3.5-0.8B bf16 | 35 tok/s | 304 tok/s | identical |
| Qwen3.5-0.8B `--quant q8` | 53 tok/s | 369 tok/s | identical |
| Qwen3.5-0.8B `--quant q4` | 74 tok/s | 421 tok/s | parts (int8 activations on the CPU, below) |
| mlx-community/Qwen3-4B-4bit | 23 tok/s | 172 tok/s | identical |
| Qwen3.5-9B `--quant q4` | 12 tok/s | 107 tok/s | identical |

`OXINFER_GPU_DECODE_CHECK=1` (every GPU step also on the CPU): KL 1e-11 on bf16, also after a
3,700-token prompt (split attention); 1.5e-3 to 3.6e-3 on the quantized formats, whose CPU
kernels quantize the activations to int8 while the GPU keeps them f32. (Those figures are with
the f32 copies of the caches the plans kept then. Since December 22 the device's copies are half
rows by default, as on Metal: half the device memory, the next-token distributions 2.4e-4 to 3.0e-4
nats from the f32 rows' on Qwen3-8B, `--gpu-kv f32` or `gpu_exact` for the f32 rows; see
[Half KV copies on CUDA](performance.md#half-kv-copies-on-cuda-december-22).)

Speculative verification runs as multi-token plans: their matvecs read each weight once for all
the tokens, each token's sum taken exactly as the single-token kernel takes it (the test
`decode_matvecs_match_definition_and_each_other` checks the bits), and the recurrent states are
replayed on a rewind. Greedy output with MTP (Qwen3.5-9B) or a DSpark draft (Qwen3-4B with
`deepseek-ai/dspark_qwen3_4b_block7`) is plain decoding's, token for token. They are slower than
plain GPU decoding here (40 and 154 tok/s against 107 and 172): the drafts run on the CPU, and a
Q4 verification pass is compute-bound on the CUDA cores. So with CUDA decoding they are not the
default (`Backend::prefers_plain_decode`); `--mtp` / `--draft` still use them. Since December the
MTP layer drafts on a discrete card (`Backend::drafts_mtp_on_device`: the layer and the LM head as
one decode plan), the Gated DeltaNet states of a session are page-locked so the copy engine writes
them straight into it, and a verification keeps the states from before it on the device for a
rewind: Qwen3.5-4B bf16 decodes at 90 tok/s plainly and 116 to 122 with MTP (75 and 59 to 65
before), and MTP is the default for Qwen3.5-4B / 9B again
([performance](performance.md#rtx-5080-cuda-november-2026)). On a
unified-memory device (a DGX Spark) they stay the default, and multi-token steps over the GGUF
formats without a multi-token matvec take the prompt GEMMs:
[performance](performance.md#dgx-spark-cuda-multi-token-steps-december-2026).
There, Qwen3.8-27B UD-Q4_K_M with its DSpark draft ran the same prose reply at 15.0 to 19.4 tok/s
from one run to the next: DSpark's cost policy kept a length's first verification (its plan's
build included, 200-248 ms against 95-110 later) as that length's cost, never took that length
again and so never measured it again. Priced from the other lengths instead, with a winning draft
round followed by another, 8 runs of 400 tokens each with the default options (December 6):
prose 14.9-19.4 tok/s (mean 16.9) -> 19.2-21.1 (20.1), code 20.8-29.1 (26.1) -> 24.8-29.1
(27.6). MTP's cost policy now prices its rounds with their rewinds, without the rows a round
catches up on after plain ones, and without a plan's build past a length's first round: on an
RTX 5080, Qwen3.5-9B `--quant q4` with MTP decodes at 146-148 tok/s on code against 131-132
plainly, and on prose the policy decodes plainly (120-121, its rounds not chained on the device
as plain decoding's are).

The multi-token matvecs of oxinfer's own formats then read each weight once for a step's tokens
in practice, not only in name: the Q4 ones had re-read the step's values from their shared tile
once per row and token and unpacked each nibble once per token (a pass of 2 tokens cost 1.63
one-token matvecs on the RTX 5080, of 4 tokens 2.53). They now take a kernel per token count (2,
4, 8), the tile laid out without bank conflicts and filled for the next block of columns while
this one is read, each nibble unpacked once for all the tokens; the Q8 and bf16 ones read each
token's values once for all their rows. Each token's sums are still its one-token step's, bit
for bit (`decode_matvecs_match_definition_and_each_other`; `tests/cuda_qwen4.rs` compares the
logits of passes of 2 to 7 tokens with one-token steps' in bf16, Q8 and Q4). A 12288 x 4096 Q4
matrix (8 copies taken in turn, `decode_matvec_bench`), 2 / 3 / 4 tokens against one: RTX 5080
1.63 / 2.02 / 2.53 -> 1.24 / 1.40 / 1.57; RTX PRO 6000 1.41 / 1.55 / 1.70 after (4096 x 12288:
0.98 / 1.12 / 1.22). Q8 at 2 / 4 tokens 1.48 / 1.81 -> 1.18 / 1.34, bf16 1.46 / 1.63 -> 1.15 /
1.19 (RTX PRO 6000). 128 tokens (the 27B's code reply ends at 105), greedy, prompt lookup off, two
runs each (December 6):

| | code, plain | code + MTP | prose, plain | prose + MTP |
|---|---|---|---|---|
| RTX 5080, Qwen3.5-9B `--quant q4`, before | 131.9, 132.5 | 154.9, 149.0 | 133.2, 131.4 | 122.0, 121.6 |
| after | 131.6, 131.2 | 187.1, 184.1 | 132.0, 131.1 | 133.5, 130.6 |
| RTX PRO 6000, Qwen3.8-27B `--quant q4`, before | 67.2, 67.6 | 102.9, 103.7 | 67.3, 67.7 | 63.6, 64.2 |
| after | 66.9, 67.2 | 138.1, 141.3 | 66.3, 67.1 | 75.7, 74.4 |

With prose MTP now breaks even on the 9B (57% of the drafts accepted, 1.5 tokens per forward)
and wins on the 27B (44-52%, 1.6-1.7). Qwen4-35B-A3B (GGUF, its routed experts read per token):
[Qwen4](qwen4.md#cuda-decoding).

GGUF routed experts are read as stored (tables of the experts' matrices, the router's top k on
the device), and Qwen4-Exp's ops (hyper-connections, n-gram gate, QSA indexer and its sparse
attention) have kernels: Qwen4-35B-A3B UD-Q4_K_M decodes at 88-132 tok/s on an RTX PRO 6000
against 13-17 on that machine's CPU ([Qwen4](qwen4.md#cuda-decoding)). Its MTP layer drafts on
the device too, and a multi-token step launches each op without a matmul once for all its tokens
(each token's arithmetic its one-token launch's; `OXINFER_CUDA_MT_BATCH=0`: a launch per token):
December 6 on that card, 139-153 tok/s plainly and 169-176 with MTP on the code prompt. A plan
uploads every GGUF expert the card lacks in one allocation through page-locked buffers
(`OXINFER_CUDA_BULK_UPLOAD=0`: one matrix at a time): Qwen4's 19.2 GB in 0.75 s, its first token
2.2-2.4 s after the start against 4.3-4.7. A unified-memory device (DGX Spark) does the same since
December 9: there each expert matrix (under 1 MB, below the page pass that bigger uploads get)
went up from pages of the mapped file not yet in the process's page table, at about 0.4 GB/s;
Qwen4's first 97-token prompt took 42.7 s, now 2.2 s (the 19.2 GB in 1.4 s), MiniCPM5's whole
CLI run 16.4 s -> 2.2 s.

On a DGX Spark, bulk uploads now reuse two 8 MiB page-locked buffers.
Discrete GPUs keep up to four 32 MiB buffers. In three warm-file runs
per setting, the median time to allocate and upload 30,720 routed
matrices of Qwen4-35B-A3B fell from 1.21 to 1.00 seconds for UD-Q4_K_M
(19,216 MiB) and from 645 to 538 ms for GSQ-RCO IQ2_S (9,612 MiB).
Both configurations produced identical greedy text per model. The
smaller buffers also leave 112 MiB more host memory unpinned.

The other GGUF MoE families on the same card (192 threads, load averages 100-175; 128 greedy
tokens, prompt lookup off, two prompts; `OXINFER_GPU_DECODE_CHECK=1` over 48 steps of each):

| File (routed experts' formats) | CUDA decode | CPU decode | Same top token as the CPU | KL mean (max) |
|---|---|---|---|---|
| Qwen3.6-35B-A3B UD-Q2_K_XL (gate / up IQ2_XS, down IQ3_XXS / IQ4_XS) | 236-238 tok/s | 30 tok/s | 96 of 96 | 2.0e-4 (5.1e-3), 2.7e-3 (3.8e-2) |
| Qwen3.5-35B-A3B UD-IQ3_XXS (IQ2_S, IQ3_XXS) | 255-259 tok/s | 28 tok/s | 95 of 96 | 5.6e-4 (1.8e-2), 6.2e-3 (0.22, the step that differs) |
| Gemma 4 26B-A4B UD-Q4_K_M (fused gate / up Q4_K, down Q5_1 / Q8_0) | 176 tok/s | 27 tok/s | 95 of 96 (KL 2.6e-4 at the other) | 5.6e-4 (1.1e-2), 1.4e-3 (1.5e-2) |
| Gemma 4 26B-A4B MXFP4_MOE (fused gate / up MXFP4, down Q5_1 / Q8_0) | 180-183 tok/s | - | 95 of 96 (KL 2.8e-3 at the other) | 3.1e-4 (8.8e-3), 1.4e-3 (2.0e-2) |

The two Qwen files are as close to the f32 reference as the CPU's own decode kernels
(`decode_kl --gpu`: 160 tokens of text decoded one at a time, at every 8th against the exact f32
prompt GEMM: KL 1.5e-2 on the GPU against 1.4e-2 for the CPU decode kernels on UD-Q2_K_XL, 8.4e-3
against 8.1e-3 on UD-IQ3_XXS); with the prompt (about 700
tokens) on the prefill plan, `qwen_greedy_dump` against the CPU gives 33 of 33 greedy steps on
UD-IQ3_XXS and 14 of 33 on UD-Q2_K_XL (then a near tie, 0.136 against 0.105). With prompt lookup
on (multi-token verification plans), all four give the same 128 tokens as plain CUDA decoding.
Nemotron-H (Mamba-2, squared-ReLU experts) has its plans since December 20
([Nemotron-Labs Cascade 3](nemotron.md#nemotron-labs-cascade-3)); before, it was declined at
its Mamba-2 op and decoded on the CPU.

Declined (decoding stays on the CPU): interventions, GGUF weights in the ternary / 1-bit formats,
GGUF experts whose gate and up matrices differ in format, and models whose
weights do not all fit in VRAM: Gemma 4 26B-A4B's experts do not on 16 GB
(`OXINFER_GPU_PLAN_DEBUG=1` names the op). Recurrent states go up and down every step (copied back
on a second stream under the remaining layers, on a discrete card straight into the session's
page-locked states; the upload is skipped when nothing on the host wrote them).
The image-model timings include loading and quantizing the weights.

`cargo test --lib cuda::` compares every kernel with a reference computed in f64 from its
definition; it fails if a kernel does not compile or load, and skips without an NVIDIA GPU or NVRTC.

**GGUF weights.** A GGUF file's matrices are copied to the device as stored and read there by
the kernels Inkling-2's engine already had for them (`inkling_cuda.cu`, compiled once per ggml
format the first time a weight of it is uploaded and kept in `~/.cache/oxinfer/kernels`): F32,
F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS,
IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS and MXFP4. Three things run on them:

- **Decode steps**: a matvec per format, activations f32; on discrete cards a warp per row and a
  lane per block of 32 in 128-thread blocks, and a gate / up pair of one format in one launch
  with the activation. Multi-token plans (speculative verification) launch the same kernel with
  a grid row per token, so their results are the single-token steps' bit for bit. On an RTX PRO
  6000 Blackwell (`parity_bench`, tg128): Llama-3.2-1B Q4_K_M 768 tok/s and Qwen3-8B Q4_K_M 169
  (666 / 161 with 4 values per lane and the pairs unfused; llama.cpp `e6d624b` 1067 / 254).
  Q4_K and Q6_K blocks then go through a dot of their own (`blockdot`): the stored integers
  become floats by a byte permute into 2^23's mantissa and one subtraction (no conversion
  instructions), Q4_K applies its scale and min once per block (d sc sum q x - m sum x, sum x
  once per lane and block for every row), Q6_K reads its 2-byte aligned blocks as aligned words
  funnel-shifted (two 16-bit loads per word before) and Q4_K its header in one 16-byte load. The
  matvecs were bound by their arithmetic per value (Q4_K, 1.46 times Q6_K's values per byte, ran
  at 0.7 times its bandwidth); on the shapes alone (`ggml_bench`) Q4_K 12288 x 4096 875 -> 1036
  GB/s, 4096 x 12288 809 -> 970, the 151936-row LM head 895 -> 1128; Q6_K 1158 -> 1369, 1063 ->
  1244, 1154 -> 1318. Decode (tg128 median of 3, a GPU another process was using): Qwen3-8B
  Q4_K_M 161 -> 169 tok/s, Llama-3.2-1B Q4_K_M 866 -> 917.
  An int8 matvec for Q4_K, Q6_K and Q8_0 (x rounded per block of 32 as the CPU's decode kernels
  round it, `dp4a` against the stored integers and each block's sums scaled in f32, as
  llama.cpp's `mmvq`) first measured slower, 662 / 142 tok/s with a row per warp, 638 / 154
  with two, 618 / 152 with four: every block of rows rounded the whole of x into 40 KB of shared
  memory, so two blocks fitted an SM. Rounded once per matvec instead (`dq8_x`, into the plan's
  arena; the bytes and scales of the CPU's `quantize_act`, divisions rounded as its; the q / k /
  v matvecs of a layer round their input once), `mvq_K` / `mvqp_K` run a warp per row and a lane
  per block of 32 as the f32 matvec: from L2 (`ggml_bench`, a matrix that fits it) 12288 x 4096
  Q4_K in 6.9 us against 27.5 (7.8 with the rounding), Q6_K 9.8 against 30.3, so the f32
  matvec was bound by its arithmetic and the int8 one reads at what memory gives. Decode (tg128
  median of 3, the GPU 60-70% busy with another process, so against the f32 matvec in the same
  minutes): Qwen3-8B Q4_K_M 113 -> 133 tok/s, Llama-3.2-1B Q4_K_M 492-544 -> 702-704. It is the
  default; `gpu_exact=1` (or `OXINFER_CUDA_MVQ=0`) keeps f32 activations. Greedy decoding (64
  tokens of four `pf_check` prompts) agrees with the CPU's at least as far as the f32 matvec's:
  all four the same with both on three, and on the fourth (Qwen3-8B, 40 tokens) the int8 one
  agrees with the CPU for all 64 tokens where the f32 one parts at the 43rd. Single-token steps
  run as a CUDA graph (one `cuGraphLaunch` for the step's few hundred kernels). A plan records
  the graph on the second matching step. Graphs belong to one session, even if the next
  session reuses the same addresses. The per-op trace and `OXINFER_CUDA_GRAPH=0` disable
  graph replay. In the original single-token measurements the
  host queues a step in 14 us instead of 415 (Llama-3.2-1B) / 727 (Qwen3-8B), and the GPU's
  time per token goes 969 -> 934 us / 4346 -> 4263 (idle RTX PRO 6000, `--no-lookup`), the
  kernels' own gaps being small already. Consecutive int8 matvecs of one format over one x (a
  layer's q / k / v) run as one launch (`mvq3_K`, each block one matrix's `mvq_K` block, the
  same sums bit for bit, `cuda::tests`), so the small k / v ones do not take the GPU alone:
  934 -> 898 us / 4263 -> 4180; plain decode 844 -> 917 tok/s and 209.8 -> 218.9.
  Multi-token steps of the int8 matvecs (speculative verification, batched rows) sweep the
  weights once for up to 8 tokens (`mvqt_K`, `mvqpt_K`, `mvq3t_K`: a lane's block of a weight row
  loaded and unpacked once, then `mvq_K`'s dot with each token's block of x in turn), each
  token's sums its own launch's bit for bit (`cuda::tests`; `OXINFER_CUDA_MVQT=0`: a grid row
  per token as before). On a unified-memory device (a DGX Spark) every GGUF format the int8
  loader reads has these matvecs and the sweep (all but Q4_1, Q5_0, Q5_1 and the float
  formats, which have an f32 sweep), so a multi-token step of a dense GGUF
  model reads its weights once and is its one-token steps bit for bit
  ([the round](performance.md#dgx-spark-cuda-exact-rows-december-17)).
- **Prompts, whole pass** (`decode_plan_prefill`, steps of up to 512 tokens,
  `OXINFER_CUDA_PREFILL_TOKENS`; `OXINFER_PREFILL_GPU=0` keeps the op-by-op path): the matmuls as
  tensor-core GEMMs. By default (`gemmh_*`) the activations go in as f16 rows (converted once per
  GEMM) and the weights as f16 values (Q4_K and Q6_K unpacked in half arithmetic, the other
  formats through the per-format dequantizer), with f32 sums over the whole input in the tensor
  cores, 128 x 128 tiles, the next step's activations by `cp.async` and its weight bytes
  prefetched into L1 during the current step's products. With `gpu_exact=1` (or
  `OXINFER_METAL_MMA=0`) the weights' integer values go in as stored (exact in f16), the
  activations as pairs of halves and each 16-column step's sums are scaled in f32 (`gemmi_*`,
  within ~1e-6 of f32). On an RTX PRO 6000 Blackwell (`parity_bench`, median of 3), exact /
  default: Qwen3-8B Q4_K_M pp512 3301 / 5249 tok/s, pp2048 2776 / 4122; Llama-3.2-1B Q4_K_M
  16027 / 21645 and 13109 / 16829 (llama.cpp `e6d624b`: 15602 / 15529 and 74052 / 82355). Against
  the CPU's f32 prefill (`prefill_gemm=exact`; `examples/pf_check.rs`, raw corpus text, 512 and
  1500 tokens, 32 greedy tokens), the default's first step is within 0.006-0.02 in
  log-probability over the top 20 (the exact GEMM's 1e-5-2e-3; the CPU's own default int8 GEMM's
  0.06-0.09) and its greedy tokens are the exact GEMM's in all four runs. The GEMM time of a
  512-token Qwen3-8B pass: 106 ms with the per-format dequantizer for every format, 98 with it
  reading cached bytes only (so its arithmetic, not memory, was the cost), 55 with the half
  arithmetic unpacking; 64-row tiles 159; the split GEMM 114. Attention in the default mode is
  a tensor-core kernel over the whole step (`dfattn_*`, head dimensions 64 and 128: a block per
  64 queries of a head, key tiles of 64 as f16 in shared memory, f16 products with f32 sums and
  the softmax online in f32; within ~1e-4 of the f64 definition in `cuda::tests`): a 512-token
  Qwen3-8B pass spends 1.5 ms there instead of 18.1 on the decode kernel in batches of 32
  (`gpu_exact=1` keeps that), so its prompts run at 6165 tok/s at 512 tokens and 5432 at 2048,
  Llama-3.2-1B's at 26871 and 21460, with the same greedy tokens as before on the four
  `pf_check` runs. Longer steps take `dfattn2_*` (from 1024 positions at head dimension 128,
  always at 64; `OXINFER_CUDA_FATTN2=0` / `1` forces one): a 256-thread block holds the heads of
  a GQA group (up to 8) times 128 / heads queries, so a key / value tile serves 128 query rows,
  the tiles come in by cp.async while the previous one is in the MMAs, and the longest blocks go
  first. Per layer on an RTX PRO 6000 (32 / 8 heads): Qwen3-8B 512 tokens after 512 cached 56 ->
  46 us, after 1536 110 -> 91, after 3584 218 -> 164, one 2048-token step 226 -> 182;
  Llama-3.2-1B 512 after 1536 58 -> 49, one 2048-token step 121 -> 100 (a 512-token step after
  none at 128: 30 vs 32 us, so `dfattn` stays there). Its outputs are `dfattn`'s bit for bit
  (the same f16 values and tile order; a warp skips only tiles masked out for all its rows):
  `pf_check` over 2048 tokens identical. Qwen3-8B Q4_K_M prompts of 4096 tokens 11773 -> 12038
  tok/s, 2048 12516 -> 12669 (idle GPU). The tiles are still read as f32: with every SM busy a
  tile of 128 rows takes 4.7 us against 3.2 alone, the L2 bandwidth of the f32 keys and values.
  Host time of a step: the new keys and values go into the host caches in one
  parallel copy for every layer (a parallel region per layer and cache took 11-19 ms of a
  512-token Qwen3-8B step, now 3.4), reserved for the whole prompt and the decode steps after it
  (a power of two of positions, on transparent huge pages where Linux gives them on request; the
  first decode step after a 512-token prompt took 25 ms moving 144 MB, now 6.6) and the device
  copies of every layer's cache are one allocation (a growth allocated, zeroed and freed two
  buffers per layer: ~6 ms per later chunk of a long prompt, now 0.5-1.2); the prompt's LM head
  runs on the GPU (`matvec_rows`, f32 activations; the CPU's head rounds them to int8, which moves
  Qwen3-8B's first-step log-probabilities by up to 0.08). Qwen3-8B Q4_K_M prompts then run at
  7588 tok/s at 512 tokens and 7119 at 2048, Llama-3.2-1B Q4_K_M at 32718 and 33050. The fast
  GEMM's tile follows the launch (128 x 128, 64 x 128 or 64 x 64 rows x outputs, the largest
  giving half the SMs a block: the 1024-wide key and value projections take 64 x 64) and two
  128 x 128 blocks share an SM; the logits do not change (every output sums its steps in the
  same order): Qwen3-8B 7800 / 7608 tok/s, Llama-3.2-1B 36839 / 36425. Where those tiles do not
  fill the GPU's blocks evenly (fewer than eight waves and not whole ones: every GEMM of these two
  models at 512 tokens, e.g. Qwen3-8B's 4096-wide projections give 128 tiles to 188 SMs and its
  gate / up 384 to 376 block slots), the GEMM goes by stream-K (`gemmhk_*`; `OXINFER_CUDA_STREAM_K=0`
  / `1` never / always): two blocks per SM, each taking an equal share of all 128 x 128 tiles'
  32-wide steps; a block writes the tiles it began, and the parts of tiles it took from a later
  step go to a scratch tile per block that a second pass (`gemmhk_fix`, sixteen blocks per tile)
  adds in the blocks' order, so the results are the same from run to run. On the shapes alone
  (`ggml_bench`, `BENCH_SHAPES`, best of 7 on a GPU another process was using): Q4_K 12288 x 4096
  329 -> 266 us, 4096 x 12288 352 -> 271, 1024 x 4096 62 -> 41, 4096 x 4096 137 -> 123; the
  second pass, one block per tile summing up to a dozen parts in turn, had cost 117 us of the
  1024 x 4096 GEMM. The GEMM time of a 512-token Qwen3-8B pass falls from 67-79 to 49-69 ms
  (per-op trace), and prompts (best of 5, a shared GPU): Qwen3-8B 7278 -> 8182 tok/s at 512
  tokens and 6590 -> 7151 at 2048, Llama-3.2-1B 35960 -> 43064 and 34802 -> 40273; greedy
  tokens unchanged on both (`pf_check`, 1500 tokens, 32 greedy: the first step within 0.006 of
  the exact GEMM's log-probabilities). An int8 GEMM in the tensor cores (x rounded to int8 per
  block of 32, `mma.m16n8k32.s8`, each block's sums scaled in f32 as llama.cpp's `mmq`) measured
  even with these tiles on Q4_K and up to 8% faster on Q6_K: the scaling after every 32-wide step
  took ~45% of its time (225 against 401 us without it), so it is not kept. The new keys and
  values (151 MB for a 512-token Qwen3-8B step) came down after the step's kernels and into the
  host caches after that, ~7 ms outside them; they now go down per layer as soon as the op
  writing them has run, on a stream of their own into the pinned buffer, and a host thread
  copies each layer's into the room `LayerCache::stage` gave it while the later layers run,
  taken into the caches (`commit`) only once the step has succeeded (a declined step leaves them
  as they were). `OXINFER_CUDA_KV_ASYNC=0` gives the copy after the kernels back; the logits are
  byte for byte the same (`pf_check`, 1500 tokens). On an idle GPU: Qwen3-8B Q4_K_M 8885 ->
  10440 tok/s at 512 tokens and 9011 -> 10099 at 2048, Llama-3.2-1B Q4_K_M 42667 -> 49734 and
  43800 -> 49713. Then (`parity_bench` / llama-bench `e6d624b`, 5 runs each, idle GPU): Qwen3-8B
  pp512 10490 / 15887, pp2048 10099 / 15402, tg128 220 / 252; Llama-3.2-1B 48674 / 76353,
  48751 / 82510, tg128 1300 / 1062. The weights' unpacking was then most of the GEMM's time
  (a build that skips it, `ggml_bench`: Q4_K 12288 x 4096 261 -> 160 us, Q6_K 355 -> 160). Q6_K
  reads its 2-byte aligned blocks as aligned words funnel-shifted and Q4_K its header in one
  16-byte load there too (Q6_K 355 -> 329 us, Q4_K 261 -> 247); and from 256 rows on the
  stream-K GEMM takes 256 x 128 tiles (`gemmhk2_*`: then 16 warps of 64 x 32 outputs, one 512-thread
  block per SM, 60 KB of dynamic shared memory), so each weight value unpacked serves twice the
  rows: Q4_K 12288 x 4096 240 -> 207 us, 4096 x 12288 257 -> 231, 4096 x 4096 90 -> 79; Q6_K
  329 -> 222, 311 -> 214, 120 -> 84 (`OXINFER_CUDA_GEMM_256=0` keeps the 128-row tiles).
  Prompts on an idle GPU (median of 5), 128-row / 256-row tiles: Qwen3-8B Q4_K_M 11242 / 12315
  tok/s at 512 tokens and 10777 / 12043 at 2048, Llama-3.2-1B Q4_K_M 50230 / 56789 and 50713 /
  55369; the first step within 0.005-0.0075 of the exact GEMM's log-probabilities and the
  greedy tokens the same (`pf_check`, 1500 tokens, 32 greedy). Every thread of a block unpacks
  weights (four a row in the 512-thread 256-row kernel and the 64 x 64 one, eight values each:
  half the threads did before; Q4_K 4096 x 12288 231 -> 197 us, Q6_K 222 -> 215 and 214 -> 206),
  and GEMMs of one input (q / k / v, gate / up) convert it to f16 once (the logits do not
  change). Timed in the kernel (`clock64` per phase, a 256-row step of 32 values): the MMAs took
  ~1870 cycles a warp against ~1020 at the tensor cores' rate, the next step's weight loads
  ~490 (L2 latency: the L1 prefetch did not land in time) and their issue ~370, the barrier and
  wait ~20, every warp in step. So the 256-row tile now runs on 8 warps of 64 x 64 outputs (256
  threads, up to 255 registers: a third fewer fragment loads per MMA) and Q4_K (and Q6_K with
  four threads a row) loads the next step's weight bytes into registers before the current
  step's MMAs, unpacking them after: Q4_K 4096 x 12288 196 -> 170 us, 12288 x 4096 210 -> 186,
  4096 x 4096 82 -> 71, the 128-row kernel 222 -> 204; Q6_K unchanged (205 / 216 -> 199 /
  209: its loads early measured no faster with two threads a row); the same sums in the same
  order (`pf_check` logits identical). Qwen3-8B Q4_K_M prompts 13240 -> 13470 tok/s at 512
  tokens and 12669 -> 13234 at 2048, Llama-3.2-1B 58828 -> 61276 at 512 (idle GPU). Tried and
  dropped: three stages of activations for the 256-row tile (92 KB of shared memory, less L1
  for the weights: Q4_K 196 -> 202 us, Q6_K 205 -> 224); the next step's unpacking between
  the two halves of a step's MMAs (no change). RMSNorm, RoPE, the
  activations, the Gated DeltaNet convolution and delta rule (the state in registers across the
  step's tokens) over all tokens in one launch; attention with the decode kernel, 32 tokens per
  launch; the hidden states, the new keys and values and the recurrent states come back to the
  host. The halves hold activations below 32768 in magnitude: a kernel checks every GEMM input
  on the device, and a step with a larger or non-finite value is dropped whole and runs on the
  CPU path (the op-by-op GEMM checks its input on the host). Run on Qwen3.8-27B, Llama 3.2 1B and Orpheus 3B; Qwen3 and Qwen3.5 GGUF files build the
  same graph and were not run.
- **Prompts, op by op** (interventions, image prompts' position lists, or when the plan cannot
  be built): the same GEMM for the prefill-sized matmuls, the rest on the CPU (the 27B: 213
  tok/s at 512 tokens, against 199 on the CPU alone).

Still on the CPU, automatically: the ternary and 1-bit formats (TQ1_0, TQ2_0, Q1_0, Q2_0, PQ2_0,
PTQ1_0), FP8 matrices whose scale blocks are narrower than 32 columns (every FP8 layout of the
releases goes to the device since December 27: [FP8 E4M3 weights](#fp8-e4m3-weights-december-27)),
Hadamard-folded matrices,
GGUF experts whose gate and up matrices differ in format (GGUF MoE experts otherwise take the
plans since December 2026, checked on Qwen4-35B-A3B, `qwen35moe` and Gemma 4 26B-A4B files
([above](#cuda)) and against the definition in `cuda::tests::ggml_experts_match_definition`),
and models whose weights do not all fit in VRAM. Gemma GGUF files go through the same kernels
(their sandwich norm one token at a time in a prefill plan): not run on this machine; on an RTX
PRO 6000, Gemma 4 26B-A4B's prompt plan and decode steps gave the CPU's 128 greedy tokens on
MXFP4_MOE and the same text up to byte 187 (where one breaks a docstring's line) on UD-Q4_K_M.
Prefill plans exist for GGUF weights and for bf16 matrices (a safetensors checkpoint
loaded without `--quant`: its rows are the ggml BF16 format's, read by that format's GEMM and
matvec, the prompt's LM head included). oxinfer's Q8 / Q4 (`--quant`) take the fast plans
through the same kernels with their block scales read in place (`K_OQ8`, `K_OQ4`), and the
prompt's LM head with them; with `gpu_exact=1`, with experts, a LoRA or a sandwich norm in the
graph, and for MLX affine Q4, those prompts keep the op-by-op path (measured on a DGX Spark:
[Prompts on the GB10](#prompts-on-the-gb10)).

**Prompts of bf16 models, Gated DeltaNet layers, head dimension 256** (RTX 5080; the numbers and
the commands are under [RTX 5080, CUDA](performance.md#rtx-5080-cuda-november-2026)). A prefill
plan's ops beyond the GEMMs, as they are now:

- **Attention at head dimension 256** (Qwen3.5) on the tensor cores as at 64 and 128
  (`dfattn_256`: key tiles of 32, so that the f16 keys and values of a tile fit a block's 48 KB
  of shared memory); before, those prompts took the decode kernel in batches of 32 tokens.
- **The Gated DeltaNet rule** in four launches: the normed queries and keys (`dgdn_qk_t`) and
  beta / decay (`dgdn_bd_t`) of every token at once, the recurrence alone in order, then the
  output norm and gate of every token (`dgdn_out_t`). The recurrence runs a warp per column of a
  head's state (`dgdn_seqw_HDK`: the lanes across the key dimensions, a column's sums by
  shuffles, no barrier, every SM busy) on the fast plans, whose sums go in another order than the
  decode kernel's (4e-7 of the largest value on random inputs); with `gpu_exact=1` a thread per
  column in the decode kernel's order (`dgdn_seq_HDK`: the same states and outputs bit for bit,
  `cuda::tests::dgdn_rule_split_matches`). `OXINFER_CUDA_GDN_SPLIT=0` gives the one kernel back
  (a block per value head, nine barriers a token), `=exact` the exact order on fast plans. Since
  December 22 a discrete card's fast plans run the recurrence in chunks of 32 tokens instead of
  the warps (`dgdn_ca_HDK`, `dgdn_cb_HDK_JW`: flash-linear-attention's WY form, the chunks'
  matrices built at once and only the state carried in order; `=warp` keeps the warps, `=chunk`
  takes the chunks on a unified-memory device too; [the
  measurements](performance.md#rtx-5080-cuda-prompts-in-chunks-of-the-delta-rule-the-down-gemms-input-december-22)).
  Since the second round that day a unified-memory device takes the chunks too where it took
  the warps (fewer than 32 value heads; from 32 on the block per head stays ahead: [the
  measurements](performance.md#rtx-5080-and-dgx-spark-cuda-prompts-recurrent-states-the-chunked-rule-on-the-gb10-december-22-second-round)).
- **The Gated DeltaNet convolution** with a block row per token (`dgdn_conv_p`: a token's output
  takes the kc - 1 inputs before it and its own; the same products in the same order, logits
  byte for byte; `OXINFER_CUDA_GDN_CONV=0`).
- **Recurrent states** go up for a pass's first chunk only (the later chunks find what the chunk
  before left on the device; since December 22 on the copy stream, each state's first reader
  waiting for its copy, and down straight into the host's page-locked states, with a snapshot on
  the device for a declined step), and the **KV caches**, host and device, take room for the whole
  prompt at its first chunk (`generate::prompt_ahead`) instead of doubling every few chunks.

**Concurrent requests** (`oxinfer serve --parallel N`). The plain decode steps of the requests
decoding at once are one batched step (`DecodePlan::step_rows`, as on Metal): a multi-token plan's
launches over the rows, the matvecs with every row in one launch (the int8 GGUF ones in one sweep
of the weights, above), the norms, GLUs, element-wise ops, attention inputs and attention in one
launch for all rows too (`dqk_rope_r` / `dattnr_D_G` read each row's cache from a table of
addresses; `OXINFER_CUDA_ROWS_FUSED=0`: a launch per row), and the Gated DeltaNet ops per row on
the row's own device states. Each row gets its one-token step's bits
(`cuda::tests::ggml_plans_match_single_token_steps`: eight sequences at different positions, f32
and int8 matvecs). A Gated DeltaNet model's rows are bound by their recurrent states, which come
down to the host after every step (19 MB a row for Qwen3.5-0.8B).

Of these, the bf16 plans were run on Qwen3.5-0.8B only (other families loaded as bf16 build the
graphs their GGUF files build), and the batched rows on Llama-3.2-1B Q4_K_M, Qwen3.5-0.8B bf16
and mlx-community/Qwen3-4B-4bit.

Measured on the RTX 5080 against the CPU path (32 threads) and llama.cpp's CUDA backend (master
`e300919`, 2026-11-22, `llama-bench -ngl 99 -p 512,2048 -n 128 -r 3`), `examples/parity_bench.rs`
as in [the llama-bench matrix](performance.md#llama-bench-matrix-november-2026) (`lookup=0
draft=none mtp=0`, median of 3; release build). The oxinfer rows are from the tree with the
[x86-64 CPU prefill](performance.md#x86-64-cpu-prefill-november-2026) work (the CPU's prompts on
its int8 GEMM, the default; `exact`: `prefill_gemm=exact`, the f32 GEMM), at load averages 5-24;
the llama.cpp rows from earlier the same day, at load averages 15-21, beside the
same CUDA code (which measured 539 / 509 / 31.2 on the 27B then). tok/s:

| Model | | pp512 | pp2048 | decode |
|---|---|---:|---:|---:|
| Qwen3.8-27B UD-Q3_K_XL (unsloth, 13.1 GB: IQ4_XS, IQ3_S, IQ3_XXS, IQ2_*, Q2_K-Q6_K, Q8_0, IQ4_NL) | CPU (what `device=cuda` ran before) | 199 (`exact` 81.5) | | 5.1 |
| | CUDA | 537 | 516 | 31.1 |
| | llama.cpp | 2488 | 2476 | 58.1 |
| Llama-3.2-1B Q4_K_M (Q4_K, Q6_K) | CPU | 2405 (`exact` 1235) | | 74 |
| | CUDA | 8485 | 7440 | 498 |
| | llama.cpp | 43978 | 46597 | 755 |
| Llama-3.2-1B Q8_0 | CPU | 2288 (`exact` 1240) | | 48 |
| | CUDA | 8971 | 7617 | 451 |
| | llama.cpp | 46176 | 48477 | 533 |
| Orpheus 3B Q4_K_M (the CPU's and CUDA's decode over 22 tokens) | CPU | 1154 (`exact` 557) | | 32 |
| | CUDA | 2352 | 1605 | 230 |
| | llama.cpp | 18239 | 17757 | 319 |

Agreement with the CPU path (`examples/qwen_greedy_dump.rs`: a raw prompt of 1,500 characters fed
as one batch, then greedy tokens one at a time, the logits of every step compared; four prompts
on the 27B, five on Llama 1B Q4_K_M). The plan's GEMMs keep f32 activations, so the prompt
matches the CPU's f32 GEMM (`OXINFER_PREFILL_GEMM=exact`): last-token distribution within KL
4e-11 to 7e-7 on the 27B (largest logit difference 0.012) and 2e-12 to 1.1e-7 on Llama 1B
(0.005). Against the CPU's default for prompts, the int8 GEMM (`fast`), it differs by that
GEMM's rounding: KL 6e-6 to 8e-3 on the 27B (logits up to 0.62) and 1.3e-4 to 1.5e-3 on Llama
1B (0.28). Decode steps differ as on the other quantized formats (the CPU kernels quantize
activations to int8, the GPU keeps them f32): mean KL 1e-4 to 7e-4 per step (1.2e-3 to 1.6e-3
on one 27B prompt), and with `OXINFER_GPU_DECODE_CHECK=1` on the 27B 1.5e-4 with the same top
token on 40 of 40 steps. Greedy tokens identical to the CPU's:

| | CPU prompt on `exact` | CPU prompt on `fast` (default) |
|---|---|---|
| Qwen3.8-27B, 32 tokens | 3 of 4 (the fourth parts at token 20, 0.337 against 0.335) | 2 of 4 (one parts at token 20, one at the first token, 0.147 against 0.144) |
| Llama-3.2-1B Q4_K_M, 48 tokens | 5 of 5 | 4 of 5 (the fifth parts at token 6, 0.059 against 0.056) |
| Llama-3.2-1B Q8_0, 48 tokens (before the CPU work, when its prompt GEMM was the f32 one) | 3 of 5 (the others part at tokens 26 and 28, 0.097 against 0.091 and 0.054 against 0.053) | |

`cargo test --lib cuda::tests::ggml` checks the matvec and the GEMM of every
format against the dequantized rows' products in f64 (2e-6 of the summed magnitudes), a
graph with an attention layer and a Gated DeltaNet layer over GGUF weights as a single-token, a
multi-token (bit-identical) and a prefill plan (2e-4 of the largest value), and that a load,
run, drop and reload leaves the device's free memory where it was.

**Memory.** GGUF device weights are owned like the other formats': a matrix's copy by its layer,
freed when the model drops it; the plans' arenas, constants and pinned buffers by the plans,
which the model owns; the KV copies and recurrent states by the session. So an unload (the
server's idle unload, a model dropped by the host) returns the device memory: three load / run /
drop rounds leave 14142 MB free after each drop of Llama-3.2-1B Q4_K_M (13116 MB while loaded)
and 14140, 14140 and 14138 MB after the 27B's (1476 MB while loaded), with the same text each
round. Only the compiled kernels of the formats seen stay for the process, as the main module
does.

Where the time goes, and what is left against llama.cpp (0.1-0.2x on prompts, 0.5-0.9x
decoding):

- **Prompts**: the GEMMs, 807 of the 910 ms of a 512-token step of the 27B (attention 28 ms, the
  delta rule 51, the convolutions 11; `OXINFER_CUDA_DECODE_TRACE=2`, which waits for the device
  after every kernel) and 37 of 49 ms on Llama 1B. `gemmi_*` reaches 22-38 TFLOP/s on the 27B's
  shapes (IQ4_XS and Q4_K 36-38, IQ3_S 22-29, IQ2_S 26;
  `cargo test --profile ci --lib ggml_bench -- --ignored --nocapture`), and llama.cpp processes
  4.6x the tokens per second on the same card. In the kernel, by taking each part out in turn:
  unpacking the weights is 20% of the time on IQ4_XS and 40% on IQ3_S, loading and splitting the
  activations 15-25%, the second (low halves) tensor-core product 17%, the f32 scaling of the
  sums under 3%. Measured and not kept: tiles of 256 tokens x 128 outputs with 16-column steps,
  so that a weight is unpacked once per 256 tokens (26-27 TFLOP/s on IQ4_XS against 34-38);
  weights and activations both split into halves, three products and no f32 scaling (25-27);
  plain f16 operands, which are inexact (59 on IQ4_XS, 28 on IQ3_S).
- **Decoding**: of the 27B's 32 ms per token, about 19 are the 497 matvecs by the kernels' own
  rates (12.3 GB of weights: 710-830 GB/s on IQ4_XS, Q4_K and Q5_K, near what the card's memory
  gives, 570-610 on IQ3_S and IQ3_XXS, 360-490 on the IQ2 formats and Q3_K), 6.6 the Gated
  DeltaNet states' copy into host memory after every step (149 MB) and about 3 the other
  kernels.

**Inkling-2 / Inkling-2-Mini** run whole passes on the GPU with an engine of their own
(`src/inkling_cuda.rs`, `inkling_cuda.cu`: the attention residual's mixes, the loop's message
gates, the short convolutions with rings by position, relative-bias attention with sinks, L2 clips
and output gate, the softcapped sigmoid routing and the SiTU experts in their stored formats,
GGUF files included; see [Inkling-2 Mini](inkling.md#the-cuda-engine)). Prefill matches the CPU
path to KL ~4e-11 at every position (a position where two experts tie within f32 rounding now and
then aside), decode steps the CPU's f32 prefill to 1e-10 - 7e-9, greedy text identical; sessions go
back up to 64 positions (prompt lookup, exact verification passes of up to 16 tokens). On an RTX
PRO 6000 Blackwell against llama.cpp's CUDA backend (built from source, `llama-bench`), tok/s:

| Mini checkpoint | engine | pp512 | pp2048 | tg128 | tg128 at 8k / 32k |
|---|---|---:|---:|---:|---:|
| ggml-org Q8_0 | llama.cpp | 3236 | 2747 | 87.8 | 85.7 / 79.7 |
| | oxinfer | 3558 | 4261 | 120.3 | 110.2 / 98.0 |
| unsloth UD-IQ3_XXS | llama.cpp | 3284 | 2784 | 98.2 | 96.0 / 88.3 |
| | oxinfer | 3321 | 3817 | 131.5 | 120.9 / 106.8 |
| AtomicChat AD-Q4_K | llama.cpp | 3243 | 2752 | 96.6 | 94.4 / 87.0 |
| | oxinfer | 3503 | 4033 | 131.1 | 120.2 / 106.4 |
| release (NVFP4) | oxinfer | 3481 | 4227 | 116.4 | 107.5 / 95.8 |

Prefill of 2048 tokens after 32k of context: 2333 tok/s against llama.cpp's 1094 (Q8_0).

### FP8 E4M3 weights (December 27)

Every model's FP8 matrices go to the device (`CudaBackend::upload_fp8`, written for LTX-2.3's
`-fp8` files): the E4M3 bytes as stored and their scales as f32 (MXFP8's E8M0 bytes expanded,
an eighth of the bytes again), read by the `K_F8` kernels of `inkling_cuda.cu` (the prompt
GEMMs, the matvecs and their gate / up pairs, the routed experts, the decode and prefill plans).
A matrix with one scale, or with blocks that all hold one value, takes it as the factor on its
outputs over a unit block scale. Until then these matrices stayed on the CPU, and a decode plan
with one of them was not built. What the loaders make of the releases, and what the device does
with it:

| Layout | Releases (loader) | On the device |
|---|---|---|
| `weight_scale_inv` per 128 x 128 block (f32 or bf16; 64, 256, ... read from the grid) | DeepSeek, Qwen's `-FP8`, Mistral, MiniMax-M2, GLM-5.3, ERNIE (`model::fp8_matrix`) | the blocks' scales, partial blocks at the edges |
| `weight_scale_inv` as E8M0 bytes per run of 32 (MXFP8) | GLM-5.4, MiniMax-M3, Inkling-2's experts; Mistral 5's `qscale_weight` | expanded to f32 |
| `weight_scale` per row (`FP8_DYNAMIC`, lightx2v) | compressed-tensors (Qwen3.8-27B-Heretic-FP8), Qwen-Image's lightx2v files (`model::fp8_scaled`) | one block per row |
| one `weight_scale` (ComfyUI's `scale_weight`, ModelOpt, compressed-tensors per-tensor) | LTX-2.3 `-fp8`, MiniMax-H3, Qwen-Image's ComfyUI files, nvidia/*-FP8 | the factor on the outputs |
| `input_scale` (static activation scale) | ModelOpt, compressed-tensors static | not read, on the CPU either: the activations stay float |
| scale blocks narrower than 32 columns, rows not whole runs of 32 | none of the releases | declined: the CPU runs the matrix |

The kernels read each E4M3 value exactly as a half and the activations as two halves, with f32
sums and the scales applied in f32, so a product is within float32 rounding of the CPU's
(`cuda::fp8_tests`, `OXINFER_FP8_CUDA_TEST=1`: every layout through the GEMM, the matvecs and
the experts, 1.5e-7 of the products' magnitudes from f64, 6.6e-7 from the CPU's own outputs;
tiny Qwen3, Qwen3-MoE (also at width 1024 with experts of 384, many blocks a matrix), Qwen3.5
and Qwen3.5-MoE checkpoints in four of the layouts through the decode and prefill plans,
0.00000 nats and logits within 0.004 of the CPU's).

On real weights (64 greedy tokens of "Explain in three sentences why the sky is blue.";
`oxinfer doctor`: a 13- and a 611-token prompt and their steps, 8 positions):

| Model (layout) | Machine | `oxinfer doctor` | Greedy text | Decode tok/s, CPU / CUDA |
|---|---|---|---|---|
| Qwen/Qwen3-0.6B-FP8 (128 x 128, bf16 scales) | RTX 5080 | 0.00000 nats, logits within 0.014 (the bf16 Qwen3-0.6B: 0.012) | the same 60 tokens | 49.2 / 592 |
| RedHatAI/Qwen3-0.6B-FP8-dynamic (per row) | RTX 5080 | 0.00000, 0.022 | the same 46 tokens | 49.5 / 589 |
| RedHatAI/Llama-3.2-1B-Instruct-FP8 (per tensor, `input_scale`) | RTX 5080 | 0.00000, 0.009 | the same 64 tokens | 29.5 / 398 |
| nvidia/Qwen3-8B-FP8 (ModelOpt, per tensor) | RTX PRO 6000 | 0.00000; 0.009 on the short prompt, 0.28 at the 611-token prompt (its prefill plan's f16 inputs: 0.051 with `OXINFER_PREFILL_GPU=0`) | the same 64 tokens | 13.8 / 138.7 |
| darrellbest/Qwen3.8-27B-Heretic-FP8 (per row; Gated DeltaNet and attention layers) | RTX PRO 6000 | 0.00000, 0.004 on the short prompt; 0.00082 nats at the 611-token prompt (logits 1.29, its prefill plan: 0.00000 and 0.015 with `OXINFER_PREFILL_GPU=0`) | the same 64 tokens | 3.9 / 41.7 |
| Qwen/Qwen3-30B-A3B-FP8 (128 x 128; 128 routed experts, gate and up apart) | RTX PRO 6000 | 0.00009 nats; logits within 0.006 on four of the short prompt's five positions, 1.07 at one (a routing near-tie), 0.36 at the 611-token prompt, 0.49 / 1.10 at its steps | the same 58 tokens | 18.7 / 184.3 |
| Qwen/Qwen3-0.6B-FP8, RedHatAI's -dynamic | DGX Spark | 0.00000; 0.014, 0.021 | the same 60, 46 tokens | 39.2, 40.2 / 242.7, 235.9 |

Qwen-Image-2512 with lightx2v's `qwen_image_2512_fp8_e4m3fn_scaled_4steps_v1.0.safetensors`
(per-row scales), 512x512, 4 steps, seed 1, RTX PRO 6000 against its host CPU (192 cores): the
whole transformer passes 56.3 dB from the CPU's image (max pixel difference 23), op by op
(`--no-device-passes`) 61.1 dB (7); a pass 1.29 s (0.71 s warm) whole, 3.23 s op by op, 4.91 s
on the CPU. (The q4 row of the table above: 56.0 dB.)

The decode plans' expert matvecs read an up matrix's rows with its gate's block scales until
this check (`mvx_K`, `mvxg_K`: no block-scaled format had reached them with gate and up apart):
Qwen3-30B-A3B-FP8's steps were 2.2 to 3.5 logits from the CPU's, one of them with another
likeliest token, inside the self-check's tolerance (0.087 nats), and the tiny MXFP8 experts'
0.08 to 0.14; with each row's own scales 0.004 to 0.006 and 0.001. What stays after a long
prompt is the device's half KV copies and the prefill plan's f16 inputs, by design: on the
model cut to its first 14 layers (a routed model that random, whose choices of experts flip on
rounding), its 611-token prompt and the steps after it are 0.013 to 0.028 nats from the CPU, and
0.000 logits apart with `--gpu-kv f32` and `OXINFER_PREFILL_GPU=0`.

Not run on real weights: DeepSeek, Mistral, MiniMax, GLM and ERNIE's FP8 releases (hundreds of
GB; their layouts are the table's first two rows, run on the tiny checkpoints and in
`cuda::fp8_tests`).

On a unified-memory device (a DGX Spark's GB10) the FP8 matrices are read in place, as the other
formats are, where those are (December 27): in the whole-pass sessions that ask for views (LTX's
transformer) and in the streamed units of decode plans. The E4M3 bytes are read where the host
has them when 16-byte aligned, the f32 block scales too, a single scale is the factor over a unit
scale, and MXFP8's E8M0 scales are expanded into a small device copy; a matrix whose bytes are
not aligned is copied whole, as before. The view's products are the copy's bit for bit
(`cuda::fp8_tests::fp8_views_match_copies`, every layout above, on the GB10). A language model's
resident layers stay copies unless `OXINFER_CUDA_FP8_IN_PLACE=1` (`0`: no FP8 view anywhere):
the decode plans read the mapped file's pages slower than their copies. On the GB10, greedy, 128
tokens of the prompt above, three runs each, copies / in place, the same text and prompt logits:

| Model | Decode tok/s | System memory taken | FP8 read in place |
|---|---|---|---|
| nvidia/Qwen3-8B-FP8 | 27.0 to 27.3 / 22.0 to 22.3 | 8.9 / 5.3 GB | 3.5 GB (the second file's tensors are 8 bytes off 16: copied) |
| Qwen/Qwen3-0.6B-FP8 | 232 to 235 / 190 to 192 | 1.1 to 1.2 / 0.77 GB | 0.42 GB |

(System memory taken: the largest drop of `MemFree` during the run, the file already in the page
cache; the process's peak RSS is the same both ways, 8.2 and 0.97 GB, the mapped file's pages.)

### The int8 prefill GEMM

A round on the prompt GEMMs of GGUF block formats (November 28), on an RTX 5080 (84 SMs, shared
with other jobs, load averages 30 to 130) and a DGX Spark's GB10 (48 SMs). It started from
`f94c13f`, where a prefill plan's GEMMs were 14.5 of the 18.7 ms of a 512-token Llama-3.2-1B
step on the 5080 and 24.6 of 32.6 on the GB10 (`OXINFER_CUDA_DECODE_TRACE=2`), and llama.cpp
processed prompts at 1.6 and 1.5 times the rate.

**What llama.cpp does** (its `ggml-cuda/mmq.cu` and `mmq.cuh` at `2a8bf0f`). For every block
format, on a card with int8 tensor cores (`turing_mma_available`) and at any batch size,
`ggml_cuda_should_use_mmq` takes `mul_mat_q`: the activations are rounded once per matmul to
int8 with a scale and a partial sum per 32 values, the weights go to shared memory as the
integers the file stores (for Q4_K a mask and a shift per word), a 32-wide step is one
`mma.m16n8k32` on int8 per 16 x 8 outputs, and each step's integer sums are scaled in f32
(`sum += dA * dB * C + mA * sB`). Tiles of 128 weight rows by up to 128 tokens, 256 values of K
per iteration, one 256-thread block per SM, stream-K with a second kernel for the tiles two
blocks share, and for Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS and NVFP4 the gate / up pair with its
activation in one launch (up and gate rows alternate in the weight tile). It keeps no f16 or f32
copy of the weights, so it costs no memory; cuBLAS is its path for float weights only.

**What an f16 copy would give.** `ggml_bench` (the plan's GEMM kernels on one matrix; here
512 rows, best of 7 rounds of 5 launches) over the same shapes as ggml F16, the format an f16
copy would be: on the 5080 8192 x 2048 takes 227 us against Q4_K's 205, 2048 x 8192 212 against
193, 2048 x 2048 71 against 65; on the GB10 489 against 321, 518 against 276, 127 against 111.
Weights already in f16 are not faster to multiply: the copy (2 bytes a weight, 3.6 times
Q4_K's 4.5 bits) was not built.

**Where the f16 GEMM's time is.** With the kernel's parts taken out in turn (5080, Q4_K 2048 x
8192, the 256 x 128 stream-K tile: 193 us): without the activations' loads 181, without the
weights' loads and unpacking 176, without either 165, also without the barriers 161; with the
loads and no MMAs 87. A loop of the same MMAs on registers alone takes 155: the f16 kernel is
bound by its tensor-core products, at three quarters of what they give. Those ceilings
(register-only loops in the kernel's place, 8192 x 8192 at 512 rows, TFLOP/s on the 5080 / the
GB10): `mma.m16n8k16` on f16 summing in f32 in place 118 / 105; the same from zero with the
four sums added after 203 / 149 (in the real kernel that form gained nothing: 193 -> 200 us);
f16 accumulators 228 / 104; `mma.m16n8k32` on int8 summing in place 392 / 185; from zero with
a conversion, a multiplication and a fused multiply-add per output and step, the scaling a
block format needs, 277 / 124. So int8 products with their scaling have 2.3 times the f16
ceiling on the 5080 and 1.2 times on the GB10.

**The kernels** (`src/cuda_gemmq.cu`, `gemmq*_K` and `gemmqp*_K`, compiled with each format's
module; `gemmq_launch` in `cuda.rs`). The step's rows are rounded to int8 per block of 32 by
the decode plans' kernel (`dq8_t`: `dq8_x` with a flag for values that are not finite), once
for the GEMMs that share an input. A 256-thread block holds a tile of activations and weight
rows in shared memory, the weights as their stored integers (Q4_K and Q5_K a mask and a shift a
word, Q6_K and Q3_K the two bit planes, Q8_0 as stored, IQ4 through a 16-entry table held in
four words and `__byte_perm`, IQ3 through the grids with the signs applied a word at a time),
and each warp runs the MMAs of 64 x 64 or 32 x 32 outputs and scales the sums. Three tiles:

- 256 rows x 128 weight rows, a 32-wide step at a time on two stages of shared memory (the
  next step's activations by `cp.async` and its weight bytes into registers before the current
  step's MMAs): where a block's share is 64 steps and more.
- 128 x 128, the same loop: where shares are shorter (most blocks then leave a part of a tile
  in the scratch, and the smaller tile is less to write and read back).
- 64 x 128 over groups of 8 steps (a 256-wide superblock), up to 64 rows: every load of a
  group is issued at once, then its 8 steps run back to back, and the next group's weight bytes
  are prefetched. A step of so few MMAs waits for its loads: on the 5080 the 64 steps of a
  2048-wide matrix took 23 to 26 us at 64 rows as at 128, with the f16 kernel's plain tiles as
  with this one a step at a time, and on the GB10 a matrix of 128 to 1024 outputs by 2048
  inputs took 26 to 27 us (f16) and 31 to 36 (int8, a step at a time) at 64 rows whatever its
  outputs, against 7 and 11 to 17 with 256 inputs.

Stream-K always, without the f16 kernel's second pass (`gemmhk_fix`: on the GB10 11 to 24 us
of a GEMM, 57 -> 46 us on Q4_K 512 x 2048 with the pass empty, 111 -> 91 on 2048 x 2048 and
275 -> 253 on 2048 x 8192; a GEMM of one tile took 30 us by stream-K, 17 with the pass empty
and 7 as a plain tile launch): a block that takes a tile from a later step on leaves its sums in
the scratch and then writes the launch's number to its word; the block that began the tile
waits for those words and adds the parts in the blocks' order, so the results do not depend
on timing, and whatever follows the sums can be applied by the block that owns the tile. The
blocks of a launch are at most one per SM, all resident; one that has polled 2^24 times sets
the step's flag and the host declines the step (the CPU runs it), which no run here did. The
scratch's round trip costs a block about what 8 groups of steps do (GB10, Q4_K 2048 x 2048 on
a 64 x 256 tile at 64 rows: 35 to 38 us, 17 without the parts' writes and the wait), so the
groups' kernel gives each block whole tiles unless shares of the tiles' groups over every SM
are shorter by more than that. `OXINFER_CUDA_GEMMQ_TILE=256x128`, `128x128` or `64x128g` takes
one tile always, `OXINFER_CUDA_GEMMQ_STEPS=N` sets the least steps (or that margin in groups) of
a block.

A gate / up pair of one format is one launch (`gemmqp_K`; `OXINFER_CUDA_GEMM_PAIR=0` gives the
two GEMMs and the pass over their outputs back): half of a warp's weight rows are the gate's and
half the same rows of the up matrix, so the activations' tile is read once for both products
and the thread that holds both sums writes act(gate) * up.

**On the shapes** (`ggml_bench`, 512 rows unless said, us; f16 is the 256 x 128 stream-K
launch with its second pass, which is what the plans took):

| | f16, 5080 | int8, 5080 | f16, GB10 | int8, GB10 |
|---|---:|---:|---:|---:|
| Q4_K 8192 x 2048 | 205 | 140 | 320 | 331 |
| Q4_K 2048 x 8192 | 193 | 142 | 276 | 279 |
| Q4_K 2048 x 2048 | 65 | 46 | 111 | 97 |
| Q4_K 512 x 2048 | 34 | 26 | 58 | 39 |
| Q4_K 8192 x 2048, 64 rows | 63 | 31 | 88 | 59 |
| Q4_K 2048 x 2048, 64 rows | 25 | 14 | 27 | 25 |
| Q6_K 8192 x 2048 | 220 | 178 | 383 | 426 |
| Q8_0 8192 x 2048 | 238 | 133 | 424 | 409 |
| Q5_K 17408 x 5120 | 1150 | 711 | 1745 | 1706 |
| IQ4_XS 17408 x 5120 | 1039 | 663 | 1483 | 1468 |
| IQ4_XS 5120 x 17408 | 1032 | 621 | 1578 | 2010 |
| IQ3_S 17408 x 5120 | 1114 | 703 | 1622 | 1630 |
| IQ3_XXS 17408 x 5120 | 1095 | 690 | 1624 | 1623 |
| Q3_K 17408 x 5120 | 1216 | 936 | 1817 | 2009 |
| Q6_K 17408 x 5120 | 1049 | 911 | 1537 | 2117 |

(The 64-row f16 figures are the faster of its plain tiles and stream-K; the GB10's Q6_K 17408 x
5120 f16 figure is its 512 x 64 tile.) One matrix run 35 times stays in the GPU's cache; a
step reads each matrix once. With matrices of 75 MB (Q4_K 65536 x 2048 and 16384 x 8192) the
5080 takes 1452 and 1410 us at 512 rows on f16 and 973 and 940 on int8, the GB10 2190 and
2543 against 2345 and 2347; at 64 rows the 5080 takes 392 and 380 against 255 and 244, and 186
and 182 with the next group's weight bytes prefetched (at 512 rows a prefetch 8 or 16 steps
ahead gained nothing: 976 -> 1000 us), the GB10 700 to 770 with every kernel: 75 MB in 0.7 ms
is what its memory gives.

So on the 5080 every format gains, 1.15 times (Q6_K) to 1.8 (Q8_0). On the GB10 the int8 GEMM
is level with the f16 one at 512 rows on the formats with a scale per 32 and behind on those
with a scale per 16 (Q6_K, Q3_K: two 16-wide MMAs and twice the scaling a step); it is ahead
on small matrices and short steps, where the second pass and the loads' latency weighed, and
with the pair in one launch. A unified-memory device therefore keeps the f16 GEMM for Q6_K and
Q3_K (`GgKernels::i8`); `OXINFER_CUDA_GEMM_I8=1` takes the int8 one for them too (Llama-3.2-1B
Q4_K_M on the GB10: 16658 tok/s at 512 tokens by default, 16127 with it; Orpheus 3B 6469 and
6282), `=0` never takes it.

**What the rounding moves.** The int8 GEMM gives the exact GEMM's sums over the rows it rounds x
to, to the order of the f32 additions:
`cuda::tests::ggml_int8_gemm_matches_exact_over_rounded_rows` checks every format on each of the
three tiles over four shapes, the pair against two GEMMs and the activation on the host, within
2e-5 of the largest output. The rounding itself is the decode plans' (their int8 matvecs) and
the CPU's default prompt GEMM's; a prompt on the GPU had f16 operands instead. `pf_check` (raw
corpus text, 32 greedy tokens, the first step's log-probabilities over the top 20 against the
CPU's `prefill_gemm=exact`):

| GB10 | prompt tokens | f16 GEMM | int8 GEMM | `gpu_exact=1` | the CPU's default (its int8 GEMM) |
|---|---:|---:|---:|---:|---:|
| Llama-3.2-1B Q4_K_M | 64 | 0.038 (7) | 0.109 (32) | 0.032 (7) | a token out of the top 20 (7) |
| | 512 | 0.020 (32) | 0.063 (32) | 0.016 (32) | a token out of the top 20 (32) |
| | 1500 | 0.037 (14) | 0.100 (5) | 0.035 (5) | a token out of the top 20 (5) |
| Orpheus 3B Q4_K_M | 64 | 0.035 | 0.056 | 0.034 | 0.068 |
| | 512 | 0.042 | 0.112 | 0.039 | 0.093 |
| | 1500 | 0.049 | 0.068 | 0.050 | 0.099 |
| Qwen3.8-27B UD-Q3_K_XL | 512 | 0.025 (32) | a token out of the top 20 (32) | 0.026 (32) | a token out of the top 20 (27) |

(In brackets, how many of the 32 greedy tokens are the CPU's exact ones; Orpheus, a speech
model, ends a text prompt's continuation within 2 to 23 tokens. The KL divergence over the top
20 is below 4e-3 in magnitude in every cell.) The int8 GEMM moves the first step by 0.06 to 0.11,
or changes which token is twentieth, where the f16 one moves it by 0.02 to 0.05 and the exact
plans by 0.02 to 0.05 as well (what the attention and the other ops differ by): the CPU's
default class.

The f16 GEMM is unchanged (`OXINFER_CUDA_GEMM_I8=0`: the base build's log-probabilities to the
last digit on the seven prompts of the table), and so is `gpu_exact=1`. `prefill_gemm=exact` (or
`f32`, `sme`), the CPU's opt-out of the int8 rounding of a prompt, now also keeps a fast prefill
plan on the f16 GEMM.

**Prompts**, tok/s at 64 / 512 / 2048 / 8192 tokens (`parity_bench` with `device=cuda lookup=0
draft=none mtp=0`, a warm-up per size, median of 5 on the 5080 and of 3 on the GB10; the builds
of a row group run in turn, each run under the machine's lock; llama.cpp `llama-bench -ngl 99
-p 64,512,2048,8192 -n 0 -r 3`, `2a8bf0f` on the 5080 and `6d8a888` built on the Spark):

| RTX 5080 | | pp64 | pp512 | pp2048 | pp8192 |
|---|---|---:|---:|---:|---:|
| Llama-3.2-1B Q4_K_M | before (`f94c13f`) | 9895-10433 | 27036-27411 | 27033-28262 | 23422-23632 |
| | the int8 GEMM, single GEMMs (`OXINFER_CUDA_GEMM_PAIR=0`) | 12135-12316 | 32569-33940 | 31964-33687 | 26189-27577 |
| | with the pair in one launch | 12582-13149 | 34267-35349 | 32994-35580 | 29159-29704 |
| | llama.cpp | 16788-16889 | 44524-44749 | 42834-44686 | 40204-40951 |
| Orpheus 3B Q4_K_M | before | 4520-4655 | 11228-11534 | 10933-11278 | 8951-9141 |
| | single GEMMs | 6710-7287 | 11149-13925 | 12591-13644 | 10374-10637 |
| | with the pair | 7435-7614 | 14316-14719 | 14108-14435 | 10942-11191 |
| | llama.cpp | 7890-8412 | 13260-15304 | 16742-17830 | 14868-15268 |
| Qwen3.8-27B UD-Q3_K_XL | before | 478-501 | 1279-1318 | 1305-1331 | |
| | Q4_K, Q5_K, Q6_K, Q8_0 and the pair | 484-502 | 1289-1313 | 1330-1375 | |
| | with Q3_K, IQ4 and IQ3 | 715-766 | 1725-1776 | 1776-1857 | |
| | llama.cpp (one run) | 697 | 1815 | 2232 | |

| GB10 | | pp64 | pp512 | pp2048 | pp8192 |
|---|---|---:|---:|---:|---:|
| Llama-3.2-1B Q4_K_M | before | 4751-4874 | 13512-13719 | 15011-15060 | 13954-14054 |
| | single GEMMs | 6149-6173 | 13807-13964 | 14765-15039 | 13774-13812 |
| | with the pair | 6215-6416 | 15636-15839 | 16853-17211 | 15603-15680 |
| | llama.cpp | 8438 | 19404 | 21708 | 19491 |
| Orpheus 3B Q4_K_M | before | 1969-2020 | 5897-6015 | 5895-5989 | 5522-5580 |
| | single GEMMs | 2572-2650 | 5758-5803 | 5889-5892 | 5501-5507 |
| | with the pair | 2640-2648 | 6225-6240 | 6417-6437 | 5985-5989 |
| | llama.cpp | 3469 | 8234 | 8352 | 7270 |
| Qwen3.8-27B UD-Q3_K_XL | before | 282-283 | 826-829 | 841-842 | 770-803 |
| | Q4_K, Q5_K, Q8_0 and the pair | 288-290 | 819-825 | 836-838 | |
| | with IQ4 and IQ3, single GEMMs | 417-418 | 788-790 | 803-804 | 784-786 |
| | with the pair | 425-427 | 810-825 | 836-838 | 803-807 |
| | llama.cpp | 558 | 974 | 983 | 968 |
| Qwen3.8-27B UD-Q4_K_M | before | 316 | 810-822 | 829-838 | 746-814 |
| | Q4_K, Q5_K, Q8_0 and the pair (one round) | 384 | 807 | 824 | |
| | with IQ4 and IQ3, single GEMMs | 442-444 | 784-791 | 800-802 | 768-781 |
| | with the pair | 454-458 | 817-822 | 834-836 | 813-815 |
| | llama.cpp | 551-556 | 996-999 | 1007-1012 | 993 |

(Ranges are over the rounds: three on the 5080 for the two small models, at load averages of 40
to 95 and with another job on the GPU outside the lock in some of them, whose rounds are left
out where a build fell to a third of its other rounds; two on the GB10. llama.cpp's 512-token
figure for Orpheus spread over +-1600 to +-3700 in these rounds; the round of November 27 had
18428.) The f16 GEMM of the new build (`OXINFER_CUDA_GEMM_I8=0`) runs at the "before" rates:
Llama-3.2-1B 9871-10237 / 26518-27238 / 26332-27647 / 21987-23742 on the 5080 and 4740-4936 /
13395-13459 / 14878-15006 / 13865-14018 on the GB10.

Against llama.cpp that is 0.76 / 0.78 / 0.78 / 0.73 on Llama-3.2-1B on the 5080 (0.60 / 0.61 /
0.63 / 0.58 before), 0.92 / 0.79 (against the 18428) / 0.83 / 0.73 on Orpheus (0.56 / 0.62 /
0.64 / 0.60) and 1.06 / 0.96 / 0.81 on the 27B (0.70 / 0.72 / 0.59); on the GB10 0.75 / 0.81 /
0.78 / 0.80 on Llama-3.2-1B (0.57 / 0.70 / 0.69 / 0.72), 0.76 / 0.76 / 0.77 / 0.82 on Orpheus
(0.57 / 0.72 / 0.71 / 0.76), 0.76 / 0.84 / 0.85 / 0.83 on the 27B's UD-Q3_K_XL (0.51 / 0.85 /
0.86 / 0.81) and 0.82 / 0.82 / 0.83 / 0.82 on its UD-Q4_K_M (0.57 / 0.82 / 0.83 / 0.79), taking
the middle of each range.

**A 512-token Llama-3.2-1B step now** (ms per kind of op, each op synchronized): on the 5080 the
GEMMs with the activation 10.9 to 11.5 (before: 14.3 to 15.0, and 0.35 to 0.40 for the
activation's pass), attention 1.2 to 1.3, the norms 0.5 to 0.6, RoPE 0.4, the step 14.9 to 16.2
(18.6 to 19.8); a 64-token step 5.2, of which 4.3 the GEMMs (6.6 to 6.8, of which 5.5). On the
GB10 the GEMMs 22.8 to 24.3 (23.5 to 24.6, and 3.6 for the activation's pass), attention 0.8,
the norms 0.9, RoPE 0.8 to 0.9, the step 27.3 to 28.8 (31.8 to 33.2); a 64-token step 8.2, of
which 7.3 the GEMMs (10.9, of which 9.8).

**Measured and not kept.** An f16 copy of the weights (above). The f16 MMAs from zero with their
sums added after, in the f16 kernel (193 -> 200 us). Tiles of 512 x 128 and 256 x 256 on
512-thread blocks, which leave a thread 128 registers, as many as the tile's sums (2322 and 2550
us on Q4_K 2048 x 8192 where 256 x 128 takes 283, GB10); 512 x 64 (415 against 283 on the GB10,
197 against 142 on the 5080); 64 x 256 a step at a time for short steps (the groups replaced it:
34 -> 31 and 26 -> 14 us on the 5080 at 64 rows). Groups of 8 steps at 512 rows, on 128 x 128 or
64 x 128 tiles, and groups of 4 on 256 x 128: one stage of shared memory, so no load overlaps
the MMAs (GB10 356 to 481 us against 283 on 2048 x 8192, 5080 179 to 207 against 142). A
prefetch of the next group in the cache-resident runs on the GB10 (356 -> 387 us at 512 rows on
the 128 x 128 groups; kept for the 64-row tile, where the 5080 gains a quarter on matrices that
are not in its cache).

**What is left.**

- *The int8 kernel against its own ceiling.* On a cache-resident Q4_K 2048 x 8192 it runs at 120
  TFLOP/s on the 5080, where the register-only loop with the scaling gives 277, and at 60 on the
  GB10, where it gives 124. With its parts taken out in turn on the 5080 (a prototype of the 256
  x 128 loop, Q4_K 8192 x 8192, 501 us): without the activations' loads 400, without the
  weights' 434, without either 327, also without the barriers 296; without the minimum's term of
  the scaling 447.
- *Short prompts.* A 64-token Llama-3.2-1B prompt takes 5.0 ms on the 5080 where llama.cpp's
  takes 3.8, and 10.1 against 7.6 on the GB10. Each GEMM input is rounded by a launch of its own
  (64 a step), and the weights of a step come from memory whatever its length: the GB10 gave 75
  MB in 0.7 ms.
- *The GB10 from 512 tokens on.* The int8 GEMM is level with the f16 one there (the "single
  GEMMs" rows: 3% ahead on Llama-3.2-1B, 3 to 5% behind on Orpheus and the 27B), so what those
  prompts gain is the pair's launch, and Q6_K and Q3_K keep the f16 GEMM.
- *The f16 GEMM* keeps its second pass for the formats without the int8 kernels (Q2_K, Q4_0 to
  Q5_1, MXFP4, bf16 and f16, `--quant` weights), for IQ2 and IQ1 by default, and under
  `prefill_gemm=exact`.
- *The other ops of a step*: attention is 1.2 to 1.3 of the 5080's 14.9 to 16.2 ms.

#### Narrow Gated DeltaNet projections and routers

A discrete CUDA card uses one block per output row for a single-token bf16
projection or f32 router with 1024 to 8192 inputs and up to 512 outputs in store
mode. The block computes the products in parallel, then its first warp sums
them in the same order as the larger matrices' kernel.

On Qwen3.8-27B-GSQ-RCO-IQ2_XS-mtp.gguf the 96 projections of 48 by 5120 took
854 µs per step before and 404 µs after (RTX 5080, median over the trace of a
64-token generation). Full logits on the 30 prompts below matched bit for bit.
Across ten warm runs of 192 tokens on the shared machine, median generation
speed rose from 124 to 130 tokens/s on OmniCoder-9B Q4_K_M. Qwen3.8 was within
the run-to-run variation at 64 and 65 tokens/s.

#### Unpacking Q3_K and Q2_K on CUDA

Q3_K reads two adjacent six-bit scales from two aligned half-words, across the
f32, f16 and int8 kernels. The int8 kernels combine bit extraction with the
alignment shift and expand each Q3_K sign bit directly into a byte mask. Q2_K
matvecs also combine the shifts and read adjacent scales together.

On the RTX 5080, a 5120 by 17408 matvec over eight tokens went from 116 to
83 µs for Q3_K and from 111 to 95 µs for Q2_K. These are medians of 19
interleaved measurements rotating through more than 600 MB of weights.
Qwen3-4B-Instruct-2507-Q3_K_M.gguf gained from 286 to 301 tokens/s generating
128 tokens, and from 9158 to 10057 prompt tokens/s at 512 tokens (ten warm
`parity_bench` runs per build). Greedy tokens and top 20 log probabilities
matched byte for byte through 64 steps after prompts of 64, 128, 512 and 2048
tokens. Batches of two through eight rows matched single-token logits bit for bit.

#### Optional int8 prompts for IQ1 and IQ2

On CUDA, `--prefill-gemm int8` enables int8 activations for IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS and
IQ2_S in dense products, gate / up pairs and grouped experts. The weights stay in their GGUF
format. The default keeps the existing f16 GEMM for these formats. On unified memory the dense
and paired kernels still prefer f16 for formats with a scale per 16 values (here IQ1_M, IQ2_XS
and IQ2_S). `OXINFER_CUDA_GEMM_I8=1` forces those onto int8 too.

Qwen3.8-27B-GSQ-RCO-IQ2_XS-mtp.gguf on an RTX 5080, prompt tokens/s, median of ten warm
`parity_bench` runs per setting with MTP and prompt caching off (December 30, 2026).

| Prompt tokens | Default | `--prefill-gemm int8` |
|---:|---:|---:|
| 64 | 585 | 930 |
| 128 | 991 | 1231 |
| 512 | 1438 | 1764 |
| 2048 | 1363 | 1718 |

The new rounding can change generated text. On 30 prompts (ten prefix lengths from 32 to 2048
tokens each of `tools/bench/corpus.txt`, `src/qwen.rs` and `docs/qwen4.md`), both settings gave
the same first greedy token as the exact CUDA path. Mean full-vocabulary KL from that path at
the last prompt token was 1.97e-4 by default and 4.71e-4 with int8. The default logits matched
the previous build bit for bit. On the corpus with 32, 512 and 2048 prompt tokens the two
settings agreed on the first 6, 8 and 64 of 64 greedy tokens respectively.

## Vulkan

Use `--device vulkan` for dense matrix products in prompts and generation. By default the host
runs the generation loop, including attention and sampling. The GPU can multiply bf16,
Q8, Q4, affine Q4 and packed GGUF weights. Eligible products have a multiple of 64 output rows and
a multiple of 32 input columns. F16 GGUF matrices can use multiples of eight in
both dimensions, including the 4,304-wide projections of MiniCPM-o. Unsupported shapes, streamed weights during generation
and allocations that do not fit fall back to the CPU.

`auto` keeps
preferring Metal and CUDA, and takes Vulkan when it is the only backend that starts (never a
software rasterizer such as llvmpipe, which `--device vulkan` still accepts). `--devices` lists
the Vulkan devices next to the others, the same physical GPU included:

```
GPU (cuda #0): NVIDIA GeForce RTX 5080
  memory: 16.6 GB
  driver: CUDA driver 13.2, compute capability 12.0
GPU (vulkan #0): NVIDIA GeForce RTX 5080
  memory: 17.1 GB
  driver: Vulkan 1.4.329 (discrete)
```

With several Vulkan devices, the first discrete one is used, then integrated ones (the larger
memory first within a type); `OXINFER_VULKAN_DEVICE=N` picks the device listed as `vulkan #N`.

- **Nothing at build time, no extension at run time.** `libvulkan` (`vulkan-1.dll`, MoltenVK) is
  opened with `dlsym` when the device is asked for. The GLSL shaders in `src/vulkan/` share the
  weight readers in `weights.glsl`. The binary embeds the checked-in SPIR-V files.
  Run `tools/vulkan_shaders.sh` with `glslc` after editing the sources. They need
  only Vulkan 1.0 core: the 8- and 16-bit weights are read as 32-bit words, so neither 16-bit
  storage nor `shaderInt8` is required; the device must allow compute workgroups of 256
  invocations with 16 KiB of shared memory (checked at start-up, an error otherwise).
- **Memory.** Unified memory is not assumed. On discrete devices the weights are copied once into
  device-local buffers through a host-visible staging buffer (a layer the first time it is used),
  and each submission transfers the inputs and results together. Short products with
  up to 64 KiB of activations and results use the mapped host buffers directly.
  For a staged prompt, an input or output of at least 2 MiB uses existing host
  workers to copy chunks of 256 KiB. The queue is available to other requests
  during the copy. Only one prompt at a time can borrow staging buffers this
  way. Smaller transfers, concurrent submissions and single-threaded runs
  keep the serial copy.
  On integrated devices the shaders work in host-visible buffers throughout.
  `OXINFER_VULKAN_STAGED=0|1` forces either mode. A weight matrix larger than the device's
  `maxStorageBufferRange` or `maxMemoryAllocationSize` is split by rows over several buffers, and
  a batch whose activations exceed them runs as several token ranges. A matrix that does not fit
  in device memory stays on the CPU: with `VK_EXT_memory_budget` the heap's budget is checked
  (512 MB kept free), otherwise the allocation's failure decides. Device weights are freed with
  their layer.
- **GGUF.** Both kernels read F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K,
  Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL,
  IQ4_XS and MXFP4 directly. A mixed file such as Q4_K_M keeps each matrix in its
  own format. Each IQ1–3 buffer includes a 1–16 KiB lookup table. The GPU expands
  eight weights per lane at the point of use.
  The upload restores CPU-interleaved rows in
  chunks of up to 32 MiB. The CPU retains its interleaved copy. Other types and
  matrices with external scales use the host path.
- **Routed GGUF experts.** Discrete GPUs try to keep experts resident for prompts
  and generation. They skip the upload on short one-shot jobs as for whole decode
  steps below. On the GB10, reusable engines, chat and servers use those banks
  for batched prompts and run the selected experts on the CPU for decode.
  Single-reply CLI jobs skip the upload on the GB10 at any reply length.
  The host picks the experts. One submission per layer computes
  the gate and up products, activation, down product and weighted sum. Expert banks
  must fit the device's buffer and memory limits. Unsupported layers, streamed
  weights, expert neuron edits and active expert adapters keep their existing paths.
  Set `OXINFER_VULKAN_MOE=0` to disable the resident banks, `prompt` to try them
  for batched prompts only or `1` to try them for both prompt and decode.
  These overrides also apply to single replies. See `--profile` for the number
  of expert submissions and [Vulkan measurements](performance-vulkan.md#routed-gguf-models)
  for throughput and startup costs.
- **Generation.** For 1–15 tokens, `gemv.comp` assigns 32 lanes to a dot product and
  reduces their partial sums in f32. Each group computes eight rows for one token.
  The minimum resident matrix size defaults to 524,288 elements on discrete GPUs and
  33,554,432 on integrated and software devices. Set `OXINFER_VULKAN_GEMV_MIN` to a
  number of elements to tune it. `--gpu-decode off` or `OXINFER_GPU_DECODE=0` disables
  this path. The first use includes uploading the weights, so very short replies can
  take longer. `--profile` reports GPU submissions, including a separate GEMV count.
  Time individual shapes with `T=1,4,64 membench gpu 4096 4096 --device vulkan`.
- **Whole decode steps.** Discrete GPUs and the NVIDIA GB10 try whole steps
  automatically. One-shot CLI jobs that dump logits or request at most eight
  output tokens keep the individual matrix kernels to limit startup time.
  A chat, engine or server can reuse the plan across replies. Other integrated
  GPUs, virtual GPUs and software drivers keep individual kernels by default.
  Set `OXINFER_VULKAN_PLAN=0` to use individual kernels or `OXINFER_VULKAN_PLAN=1`
  to try whole steps regardless of device type and reply limit. Neither setting
  changes device selection. `--gpu-decode off` or `OXINFER_GPU_DECODE=0` disables
  both decode paths. To see the automatic choice, run
  `oxinfer --device vulkan --model Qwen/Qwen3-0.6B --profile`.
  On resident dense models including Qwen3, Qwen3.5, Llama 3, Gemma 3 and Gemma 4 E2B,
  a single submission can run
  the projections, normalization, rotary positions, attention, gated MLP and logits
  for one token. The host samples the token. Look for a nonzero `whole steps` count
  in the profile. Use `OXINFER_GPU_CHECK=1 OXINFER_GPU_CHECK_TRACE=1` to compare with
  CPU inference on load. Gated DeltaNet supports a four-tap convolution and
  128-wide key and value heads. Unsupported graphs, including routed experts, still
  use the individual matrix kernels where possible. The same fallback applies
  if a decode shader fails to compile or a device allocation cannot fit. The
  Gated DeltaNet shader is needed only on models using that layer.
  Dense [runtime LoRA](lora.md#gpu-plans) uses a separate optional shader.
  Its f32 matrices stay on the device while their strengths can change per step.
  See [prompt and generation
  measurements](performance-vulkan.md) for the effect on throughput.
- **Cache space.** A whole step needs a second copy of the keys and values on
  the device, plus one f32 score per query head per position. The default is f32.
  Use `--kv-cache f16` for half-size keys and values on both the host and device.
  The session format takes precedence over `--gpu-kv`. The shaders use packed
  pairs of halves and f32 arithmetic. Rounding can change generated tokens.
  A q8 session uses the individual matrix kernels. The allocation grows in
  powers of two from 64 positions. Sliding attention caps each layer at its largest
  window rounded up to a power of two, reusing those rows in a ring. A shared layer
  keeps the full prefix if any reader requires it. The host keeps every position.
  Before allocating the cache, oxinfer checks the buffer limits and the combined
  storage for keys, values, scores and recurrent state against the reported heap
  budget, keeping 512 MiB free. Individual allocations still check the actual
  memory requirements returned by the driver.
  After prompt processing, growth, cache release or a rewind past overwritten rows,
  oxinfer restores the required prefix or suffix from the host. Ordinary steps upload
  only changed rows and return new ones to the host for recovery. Set
  `OXINFER_GPU_PLAN_DEBUG=1` to see the session allocation in bytes.
  Qwen3.5 also keeps a device copy of the recurrent state (about 19 MB on the
  0.8B model). Each step returns it to the host for snapshots and fallback.
  With staged Vulkan, single-token decoding transfers the new state directly
  into a second set of host pages. The two sets swap only after the GPU
  finishes successfully. This saves a CPU copy and costs one extra set of
  states per session. If the driver cannot supply a coherent mapping,
  oxinfer copies through a staging buffer. Set `OXINFER_VULKAN_MAPPED_STATES=0`
  to keep a single host set and use the staging copy on every step.
  See the [Ajax measurements](performance-vulkan.md#recurrent-state-transfers).
- **Prompt arithmetic.** For 16 or more tokens the kernel is a tiled GEMM (a 64 x 64 tile of outputs
  per workgroup, weights dequantized to f32 in shared memory), each output one accumulator taking
  one `fma` per input in order, as the CPU prefill GEMM does. Vulkan lets a driver compile `fma`
  as a separate multiply and add, so bit-identity with the CPU is a property of the driver, not
  of the backend.

The shorter reduction order can change the last bits. Quantized decode also keeps
activations in f32 where CPU kernels can round them to int8. Use `--gpu-decode off`
to reproduce the earlier prefill-only setup. In that setup on an RTX 5080 (NVIDIA driver,
Vulkan 1.4.329), compared with AVX-512 on the CPU, the logits
after a 1,823-token prompt are bit-identical (`--dump-logits`, files
equal byte for byte) and greedy decoding (up to 64 tokens) gives the same text, for

| Model | Weights |
|---|---|
| Qwen3.5-0.8B | bf16 |
| Qwen3.5-0.8B `--quant q8` | Q8 |
| Qwen3.5-0.8B `--quant q4` | Q4 (also with `OXINFER_VULKAN_STAGED=0`) |
| mlx-community/Qwen3-4B-4bit | affine Q4 |

On a DGX Spark's GB10 (an integrated device) the same holds for the first three, the quantized
ones against the CPU's f32 prompt GEMM: [DGX Spark](#dgx-spark-aarch64-linux).

On Linux with an RTX 5080 and ten host threads, the staged transfers gave
the following warm Qwen3.5-0.8B prompt rates in tokens/s. Each cell shows
the serial and parallel transfer builds, in that order. The two builds
used the same GPU routing and shaders. All fifteen hidden-state hashes
matched across builds.

| Native quant | 32 tokens | 128 | 256 | 512 | 1024 |
|---|---:|---:|---:|---:|---:|
| BF16 | 579 / 578 | 1024 / 1143 | 1327 / 1698 | 1496 / 1918 | 1513 / 1935 |
| Q8 | 776 / 729 | 1507 / 1541 | 1458 / 1730 | 1446 / 1938 | 1544 / 1902 |
| Q4 | 836 / 825 | 1513 / 1633 | 1345 / 1580 | 1437 / 1863 | 1442 / 1902 |

These are medians of ten passes per build on a shared host, in two
five-pass blocks with the order reversed. The 32-token case uses the same
serial path in both builds. The benchmark excludes model loading, the
first pass at each length and generation. Run this command to measure Q4.

```sh
PASS_PROMPT=1 PASS_DEVICE=vulkan PASS_QUANT=q4 cargo run --profile ci \
  --no-default-features --features gpu --example pass_bench -- \
  /path/to/Qwen3.5-0.8B 10 32,128,256,512,1024 5
```

The raw GGUF kernels unpack four Q4_K or Q5_K weights from each aligned
32-bit load. The Q5_K kernel extracts four high bits together too. Both
keep the same floating-point scale and offset operations. Rebuild the
embedded shaders with `tools/vulkan_shaders.sh` after editing their source.

To isolate a projection from routing, loading, and token sampling, run
`device_matmul`. It times a resident weight including transfers of input
and output rows. Use `metal` or `cuda` in place of `vulkan` to measure
another backend. The last argument sets host threads.

```sh
cargo run --profile ci --no-default-features --features gpu --example device_matmul -- \
  vulkan 4096 4096 1,3,8,16,32,64,128,256 33 Q4_K,Q5_K,Q6_K,Q8_0,IQ4_XS 10
```

On an RTX 5080, the median change in projection throughput over six
matrix shapes was as follows. Actual model gains depend on the share of
time spent in these formats and on which layers the backend accepts.

| GGUF type | 1 token | 8 | 32 | 128 | 256 |
|---|---:|---:|---:|---:|---:|
| Q4_K | +9.8% | +24.0% | +6.2% | +3.8% | +3.0% |
| Q5_K | +8.6% | +36.8% | +11.3% | +6.3% | +8.9% |

Each shape used the ratio of median durations over four blocks per
shader, 33 timed samples per block, in ABBA then BAAB order. Output ×
input sizes were 1280 × 4096, 2048 × 2048, 2048 × 6144, 4096 × 4096,
6144 × 2048 and 6400 × 2560. All 240 output hashes matched between
shaders across the five formats and eight token counts above.

Use `upload` in place of the token counts to measure preparation of one
weight on the device. The `_x4` suffix starts with four CPU rows
interleaved. The timer includes allocation and the Vulkan transfer. It
excludes making the host matrix, freeing the result and running inference.

```sh
OXINFER_VULKAN_STAGED=1 cargo run --profile ci --no-default-features --features gpu \
  --example device_matmul -- vulkan 4096 4096 upload 17 Q4_K,Q4_K_x4,Q8_0,Q8_0_x4,IQ2_S 4
```

On the RTX 5080, combining staged copies and restoring interleaved rows in
parallel reduced the following upload times. The four host workers used
the same CPU affinity for both builds. Times are medians of four block
medians per build, with one warm-up per block and alternating build order.

| Matrix | Samples per block | Q4_K interleaved (µs) | Q8_0 interleaved (µs) | IQ2_S (µs) |
|---|---:|---:|---:|---:|
| 512 × 2048 | 35 | 215 → 179 | 469 → 330 | 130 → 107 |
| 2048 × 2048 | 35 | 631 → 423 | 1849 → 966 | 200 → 176 |
| 4096 × 4096 | 17 | 3119 → 1482 | 8417 → 4749 | 508 → 431 |
| 8192 × 4096 | 11 | 9623 → 4208 | 27839 → 9476 | 1279 → 973 |

Plain Q4_K and Q8_0 skip row restoration. Both were about 7% slower on
the two smallest shapes in this run and within 3% at 4096 × 4096.

`cargo test --lib vulkan::` runs the kernels in both memory modes against the exact (f64)
product of the dequantized weights, the same product in the kernel's order of operations and the
CPU kernels, for each format; the f16 scale decoding on every finite value; batches of several
outputs; weights split over several buffers and batches split over token ranges (the limits
lowered, results bit-identical to the unsplit path); declined shapes; freed memory; concurrent
calls. `bit_identity_report` prints how many outputs differ from the fma-ordered reference on the
machine at hand (none here). The tests skip without a Vulkan device.

Instances and devices are created and destroyed one at a time in a process
(`platform::gpu::vulkan::lifecycle`): with NVIDIA's 580.173 driver on a DGX Spark, threads doing
so at once could leave a driver thread spinning in its exit handler, `vkDestroyDevice` waiting
for it and every later call waiting for the loader.

## DGX Spark (aarch64 Linux)

One NVIDIA DGX Spark, November 2026: 10 Cortex-X925 and 10 Cortex-A725 cores (`neon dotprod i8mm
bf16 fp16 sve sve2`, no SME), a GB10 GPU sharing the system's 131 GB, Ubuntu 24.04, kernel
6.17, driver 580.173.02 (CUDA 13.0, compute capability 12.1), NVRTC 13.0.88 from the toolkit's
`sbsa-linux` libraries, Vulkan 1.4.312, Rust 1.100. It is the first aarch64 Linux machine and
the first CUDA device outside x86-64 that oxinfer ran on; the aarch64 kernels had run on Apple
Silicon only. Two other jobs measured speed on the machine at the same time, so nothing in the
first part is a timing; the CUDA backend's speed and memory are
[below](#cuda-speed-and-memory-on-the-gb10), and the CPU's under
[DGX Spark CPU](performance.md#dgx-spark-cpu-november-2026).

```
CPU: aarch64 on linux, 20 logical cores
  features: neon dotprod i8mm bf16 fp16 sve sve2
  memory: 130.7 GB
GPU (cuda #0): NVIDIA GB10
  memory: 130.7 GB (unified with CPU)
  driver: CUDA driver 13.0, compute capability 12.1
GPU (vulkan #0): NVIDIA GB10
  memory: 98.0 GB (unified with CPU)
  driver: Vulkan 1.4.312 (integrated)
GPU (vulkan #1): llvmpipe (LLVM 20.1.2, 128 bits)
  memory: 130.7 GB
  driver: Vulkan 1.4.318 (cpu)
```

Before that listing the Vulkan loader prints `TU: error: ... failed to open device
/dev/dri/renderD128 (VK_ERROR_INCOMPATIBLE_DRIVER)`: Mesa's Turnip driver (one of the eleven
ICDs Ubuntu installs) trying NVIDIA's render node when the loader enumerates devices. It is not
oxinfer's and changes nothing; `VK_LOADER_DRIVERS_DISABLE='*freedreno*'` removes the line.

**What the platform changed.**

- *Unified memory under CUDA.* The device reports `CU_DEVICE_ATTRIBUTE_INTEGRATED`, and is
  listed as unified. Its `cuMemGetInfo` gives the system's `MemFree` (108.61 GB of 130.66 with
  `MemAvailable` at 118.28): the page cache, which the kernel gives back on demand and which
  holds the model files just read, counts as used. What a load may put on the device is
  therefore taken from the system's available memory less the reserve every load leaves
  (`cuda::usable_free`), for the GEMM weights, the Inkling-2 and MiniMax-H3 engines and the
  server's eviction. The device's copy of the weights is a second one in the same memory:
  Qwen3.5-0.8B bf16 read into memory holds 1.76 GB resident and 1.75 GB on the device (1.75 GB
  resident on the CPU alone). A checkpoint is therefore mapped on such a device, so that the
  host's copy is page cache the system takes back ([below](#cuda-speed-and-memory-on-the-gb10), with the
  figures for larger models); weights that `--quant` makes at load are still held twice.
  `--models` counts two copies, so models up to 60 GB are listed as decoding on the GPU here. The test that a dropped model returns its device memory
  prints the figures on such a device instead of asserting them (every process moves them by
  more than its 164 MB). Pinned memory (`cuMemAllocHost`) works as on a discrete card.
- *Host-to-device copies.* `cuMemcpyHtoD` may return with a copy of 64 KB or less from pageable
  memory still queued on the default stream. The Inkling-2 and MiniMax-H3 engines launch their
  kernels on a stream that does not wait for that one, so they now wait for each copy. On the
  Spark the race showed as `inkling::cuda::tests::matvecs_and_gemms_match_definition` failing
  2 times in 14 runs beside the other CUDA tests (a matvec reading its input before it
  arrived); none in 48 runs since. `inkling::cuda::tests::small_ops_match_cpu`, reported flaky
  on x86-64 (about 1 run in 16), uploads its inputs the same way; it did not fail in any run
  here, before or after.
- *Streamed weights read in place* (December 2026). The GB10 also reports
  `CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES`: its kernels read the
  host's pageable memory where it lies. A model streamed from storage (`--stream`) therefore
  decodes on the GPU here (`cuda::stream_units`): the layers outside the resident set are read
  from the mapped file's pages by the decode kernels, each layer entered before its kernels
  launch and left once they ran, as Metal does; a discrete card declines such plans (each
  streamed layer would cross the bus every token) and decodes on the host. Matrices must be
  16-byte aligned (GGUF files are), bf16 ones 8-byte aligned (a safetensors file whose header
  leaves its data 8 bytes off: read in 8-byte halves); routed experts are entered as their tokens
  choose them (the routing read back once per layer); a streamed model's batched rows are one
  step of the exact multi-token plan, and its prompts run on the prefill plan (each chunk reads a
  streamed unit once, a routed layer's experts as the union of the chunk's routing; Qwen3-30B-A3B
  at 14 GB pp2048 268 -> 1388 tok/s, Qwen3-8B at 4 GB 415 -> 1187); `OXINFER_CUDA_STREAM_UNITS=0`
  turns it off. The streamer maps each expert before the GPU reads it, takes the mapping's huge
  pages away and drops whole 64 KB runs only (the GPU's translations of a large folio outlive a
  partial unmapping, [streaming](streaming.md#gpu-decoding-with-streamed-weights-mixed-gpu--cpu)). Qwen3.8-27B
  Q4_K_M streamed: 6.0 -> 8.3 tok/s with 0.44 GB to read per token, level with the host where a
  gigabyte and more is read; Qwen3-30B-A3B Q4_K_M at a 14 GB budget 36.2 -> 50.0 tok/s
  ([streaming](streaming.md#gpu-decoding-with-streamed-weights-mixed-gpu--cpu),
  [numbers](performance.md#streamed-units-on-a-dgx-spark-december-23)).
- *Vulkan devices one at a time*, see [Vulkan](#vulkan): the suite hung in 2 of 9 runs before,
  in none of 22 since.
- Nothing else needed a change: `libcuda.so.1` and `libnvrtc.so` are found by name through
  `ld.so.conf`, NVRTC compiles every kernel for `sm_121` with the same options, feature
  detection is the standard library's (SME from `AT_HWCAP2`: absent, so its tests return at
  once), pages are 4 KB against Apple's 16 KB, and the thread pool takes all 20 cores.

**Test suite.** `cargo fmt --check`, `cargo clippy --all-targets --all-features` and
`--all-targets --no-default-features` (both with `-D warnings`) are clean. `cargo test --profile
ci --all-features`: 463 unit tests pass and 11 are ignored (benchmarks and tests that need files
not in the repository), the server's 10 offline tests pass and its 9 that fetch models are
ignored, as are the 2 Inkling-2 rollback tests (weights) and the 4 media round trips; 9 doc
tests pass (`tests/gemma_moe_gpu.rs` is for Apple Silicon and has no test here). The 23 CUDA tests (main backend, GGUF kernels and plans, Inkling-2 and MiniMax-H3
engines) and the 9 Vulkan tests run on the GB10 in both memory modes, none skipped. Compiled
out on this target: the x86-64 kernels' tests and the Metal and Core ML ones.
`bit_identity_report` (CUDA and Vulkan): no output of the bf16, Q8 and Q4 prefill GEMMs differs
from the CPU kernels.

**Agreement.** Qwen3.5-0.8B on five chat prompts of 56 to 87 tokens and one of 2,064 (7,000
characters of documentation and a question), `--dump-logits` for the last prompt token and 64
greedy tokens without a system prompt. The reference is transformers 5.24 with PyTorch 2.15 in
float32 on the CPU (`tools/ref_logits.py`'s comparison, the model loaded once). "exact" is
`OXINFER_PREFILL_GEMM=exact`, the f32 prompt GEMM.

| Qwen3.5-0.8B, CPU against transformers float32 | Largest logit difference | KL | Same top token | Same 64 tokens |
|---|---|---|---|---|
| bf16 | 4.2e-5 to 1.1e-4 | 2e-11 to 1.7e-10 | 6 of 6 (same top 10 in order) | 6 of 6 |
| `--quant q8` | 0.34 to 0.65 | 4.3e-4 to 9.6e-3 | 6 of 6 | 1 of 6 |
| `--quant q8`, exact | 0.24 to 0.40 | 2.4e-4 to 3.3e-3 | 6 of 6 | 2 of 6 |
| `--quant q4` | 4.3 to 6.1 | 0.33 to 1.35 | 3 of 6 | 0 of 6 |
| `--quant q4`, exact | 4.5 to 6.0 | 0.33 to 1.26 | 3 of 6 | 0 of 6 |

The Q4 row is the quantization of a 0.8B model, not the kernels: the same weights give the same
logits on the three devices below, and the kernels match their f64 definitions in the tests.

| Against the CPU path | Device | Prompt logits | Same 64 tokens |
|---|---|---|---|
| Qwen3.5-0.8B bf16 | CUDA | bit-identical on the five short prompts (the two of 85 and 87 tokens have matmuls on the device, the others stay under its thresholds); 4.1e-5 at most on the long one (KL 1.2e-11), the same bits in three runs | 6 of 6 |
| | Vulkan | bit-identical, 6 of 6 | 6 of 6 |
| Qwen3.5-0.8B `--quant q8`, exact on both | CUDA | bit-identical on the five; 1.2e-5 on the long one | 3 of 6 |
| | Vulkan | bit-identical, 6 of 6 | 6 of 6 |
| Qwen3.5-0.8B `--quant q4`, exact on both | CUDA | bit-identical on the five; 1.0e-2 on the long one (KL 5.2e-7) | 3 of 6 |
| | Vulkan | bit-identical, 6 of 6 | 6 of 6 |
| Qwen3.5-0.8B `--quant q8` / `q4`, defaults | CUDA | bit-identical on the three shortest; on the others 0.34 to 0.58 / 0.53 to 0.58 (KL 3.4e-4 to 4.9e-3), same top token | 2 / 1 of 6 |
| | Vulkan | 0.30 to 0.48 / 0.39 to 0.52 (KL 3e-4 to 6.8e-3), same top token 6 of 6 | 3 / 2 of 6 |
| Qwen3.5-9B `--quant q4`, exact on both | CUDA | bit-identical on 3 of 6, 2.3e-5 to 3.8e-3 on the others (KL 3e-13 to 3e-9), same top 10 | 5 of 6 |
| Qwen3.5-9B `--quant q4`, defaults | CUDA | 0.25 to 0.76 (KL 2.8e-5 to 1.5e-2), same top token 5 of 6 (the other prompt has two tokens 0.2 apart, and the exact CPU run picks CUDA's) | 3 of 6 |
| Llama-3.2-1B Q4_K_M (GGUF), chat prompts | CUDA, prefill and decode plans | 0.25 to 0.45 (KL 3.8e-5 to 4.1e-3), same top token 6 of 6 | 4 of 6 |
| Qwen3.5-0.8B bf16, one image (448 x 336, 140 image tokens) | CUDA / Vulkan | 6.4e-5 / 8.2e-5 (KL 2e-12) | yes / yes |
| SD-Turbo, 512 x 512, one step | CUDA (convolutions, norms, attention) | image 79.8 dB against the CPU's (535 pixels differ, by 1); `OXINFER_GPU_CHECK=1` worst rel L2: attention 1.6e-6, conv+norm 1.4e-6, linear+norm 2.6e-7 | |

(The CUDA rows for bf16, `--quant q8` and `--quant q4` are those of the op-by-op prompt path,
which `OXINFER_PREFILL_GPU=0` still runs: by default their prompts of 32 tokens and more now
take the prefill plans, f16 operands as the GGUF plans do. What that moves here is measured in
[Prompts on the GB10](#prompts-on-the-gb10).)

How to read the rows that are not bit-identical:

- *The long bf16 prompt on CUDA.* CUDA also takes the first chunk's attention, which sums in
  another order than the CPU's. With the attention kept on the CPU (a build made for this
  check) the logits of the 2,064-token prompt are the CPU's bit for bit, as Vulkan's are, which
  takes the matmuls only. The 9B's three prompts that differ are those of 85 tokens and more,
  where its 16 heads pass the device attention's threshold.
- *Defaults on quantized weights.* On the CPU a language model's prompt takes the int8 GEMM
  (activations rounded to int8, as in decoding) and the GPUs keep f32, so a default run compares
  two roundings: the differences are those between `fast` and `exact` on the CPU alone (0.29 to
  0.57 on these prompts). With `exact` on both sides the GEMMs agree to the bit.
- *Greedy text on quantized weights under CUDA.* Decode steps run on the GPU with f32
  activations and on the CPU with int8 ones. `OXINFER_GPU_DECODE_CHECK=1` over 64 tokens of the
  five prompts (every GPU step also on the CPU): bf16 KL 1.6e-12 on average with the same token
  on 271 of 271 steps; Q8 4.2e-4, 267 of 267; Q4 5.0e-4, 305 of 309; Llama-3.2-1B Q4_K_M
  2.3e-4, 251 of 252. These Vulkan measurements used prefill only (`--gpu-decode off`).

Llama-3.2-1B Q4_K_M with `examples/qwen_greedy_dump.rs` as in [CUDA](#cuda) (five raw prompts of
1,500 characters fed as one batch, 48 greedy tokens): against the CPU's f32 prompt GEMM the
last-position distribution is within KL 1.3e-12 to 6.4e-7 (largest logit difference 1.8e-5 to
5.1e-3) and the greedy tokens are identical on 3 of 5 (the others part at the second and third
generated token, 0.109 against 0.108 and 0.058 against 0.056); against the CPU's default int8
GEMM, KL 2.2e-4 to 2.9e-3 (0.16 to 0.48) and 2 of 5.

The image prompt against transformers (`tools/ref_vl.py`, float32): pixel values identical,
image features within 1.4e-4 (1.6e-5 relative), logits within 1.0e-4 (KL 1.0e-7) with the same
top 10, and the same 64 greedy tokens.

### Exact MoE router logits on the GB10

A CUDA device that reads host pages directly now computes large prompt
routers in `moe::router_logits`. Each block shares the inputs and f32 weights
of 32 tokens and 32 experts, preserving the CPU's eight partial sums and
rounding each multiplication and addition separately. The host checks five
logits per call. If any bit differs, the CPU recomputes that call and handles
later calls. Widths must be multiples of 32 and a pass must have at least
32 tokens and 2²⁴ products. `OXINFER_DEVICE_ROUTER=0` keeps it on the CPU.

These timings cover the router matrix product alone. Run
`cargo test --profile ci --lib router_logits_bench -- --ignored --nocapture`
on a DGX Spark to compare every output bit on generated data. Medians of
eleven runs on one GB10, in microseconds, include the checks on CUDA.

| Tokens | Experts | Width | CPU (20 threads) | CUDA |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 256 | 2048 | 264 | 84 |
| 128 | 128 | 4096 | 669 | 153 |
| 128 | 512 | 3072 | 2726 | 214 |
| 512 | 512 | 3072 | 10572 | 605 |

### CUDA speed and memory on the GB10

Measured on the same machine while two other jobs took turns on it (load averages 3 to 18): each
number is the median of the three passes of one `examples/parity_bench.rs` run, and the runs of
the builds compared alternate. "Before" is the tree at v0.0.17, without the free-memory figure
above and without what follows. The discrete cards of [CUDA](#cuda) were not measured again:
each change applies only to a device that reports `CU_DEVICE_ATTRIBUTE_INTEGRATED`, and a
discrete card runs the code it ran before. Memory here is in units of 2^30 bytes, as
`/proc/meminfo` counts it: the machine's 131 GB are 121 of them.

**What the driver calls free memory.** `cuMemGetInfo` reports the system's free pages
(`MemFree`), without the page cache: with 87 GB of files cached it reported 37 GB free, and
fourteen 4 GB allocations still succeeded, the cache shrinking to 53 GB as the last ones came
(the driver's figure was 1.4 to 3.6 GB while 73 to 90 GB were available). The backend refused
every weight that did not fit in that figure, so a machine that had read its model files decoded
on the CPU without saying so. With `MemFree` at 13.4 to 21.4 GB of 121 (97 to 99 GB cached),
before / after taking what the system counts as available less its reserve (`cuda::usable_free`,
above):

| | decode tok/s | memory taken | whole run |
|---|---|---|---|
| Qwen3.5-9B `--quant q8` | 13.0 (no decode plan: CPU) / 22.5 | 38.5 / 22.4 GB | 40.3 / 27.6 s |
| Qwen3.8-27B UD-Q3_K_XL | 6.4 / 11.5 | 26.9 / 14.7 GB | 53.0 / 34.6 s |

(the memory and the time include the next change).

**Every weight was held twice.** A checkpoint read into memory and then copied to the device
occupies the same physical memory twice here: the 13.1 GB Qwen3.8-27B GGUF took 25.1 to 26.8 GB
(`MemAvailable` before the run less its minimum during it; 14.5 GB of it the process's own
pages), Qwen3.5-9B `--quant q8` 34.6 to 38.5 GB. On a unified-memory device the checkpoint is
now mapped instead (`Backend::prefers_mapped_weights`; `OXINFER_CUDA_MAP=0` reads it as
before): the file's pages are page cache the system takes back, and the device's copy is the
one that counts. The same runs then take 13.3 to 14.7 GB and 19.1 to 22.4 GB. What `--quant`
makes at load is still held twice, once for the CPU's kernels and once on the device, and
`--models` still counts two copies of every weight on such a device, which is now the upper
bound and not the rule for GGUF and bf16 files.

One model is held twice whatever the file: Nemotron 3.5 Transcribe in bf16, whose experts
are stored with their axes swapped and transposed into the host's own memory at load (63 GB
of the machine). The device's copy of it, 62 GB more, was admitted weight by weight by the
reserve above and left the machine 1 GB free with its swap full. A Nemotron-H model now
stays on the CPU when the device's whole copy would not leave an eighth of the machine
available ([Nemotron 3.5](nemotron.md#the-real-weights)).

Copying from a mapping needed one more thing: the driver copies host memory that is not in the
process's page table yet, in pieces that do not start on a page boundary (a tensor of a GGUF
file, a buffer just allocated), at 0.32 GB/s (1 GB of a mapped file in 32 MB pieces: 3.4 s, all
of it user time in the driver; 5.3 GB/s for pieces that start on one), and at 17 GB/s once the
pages are there. A mapped 27B took 28.1 s to build its decode plan that way. Uploads on such a
device now read a byte of every page first, on the thread pool, and results coming down have
their pages written first (the callers' output buffers are fresh allocations). Loading the 27B
GGUF and answering a 568-token prompt with 32 tokens, whole run: 12.4 to 13.8 s read into
memory, 35.4 to 36.1 s mapped without the page pass, 9.1 to 9.9 s mapped with it. The prompts of weights without a prefill plan (bf16, Q8, Q4:
the op-by-op GEMMs, whose outputs come down after every launch) spent 10.7 to 11.8 s of a
benchmark run's 31 to 33 s of device calls in those copies, 2.9 s now:

| Qwen3.5-9B, tok/s | pp512 | pp2048 | decode | memory taken |
|---|---:|---:|---:|---:|
| `--quant q4`, before | 246-274 | 256-300 | 40.2-41.5 | 26.9-34.7 GB |
| `--quant q4` | 353-355 | 345-349 | 42.3 | 8.8-13.7 GB |
| `--quant q8`, before | 277 | 322-347 | 13.1 (CPU) or 22.9 | 34.6-37.5 GB |
| `--quant q8` | 359 | 351 | 23.1 | 19.1-22.0 GB |
| bf16, before | 277 | 357 | 13.5 | 36.0 GB |
| bf16 | 363 | 347 | 13.7 | 17.5-18.2 GB |

(two or three runs each where a range is given.) Qwen/Qwen3.8-27B in bf16 (56 GB of
safetensors, which no 16 GB card holds) with `--quant q4`, before / now (one run / two): 84.6 /
108.5-108.7 tok/s at 512 prompt tokens, 101.7 / 101.1-104.7 at 2048, 13.2 / 13.0-13.4 decoding;
84.0 / 31.4-31.6 GB taken; the benchmark with its load and quantization 241 / 173-186 s.

**Reading the host's memory in place** was measured and not kept. The driver registers host
memory (anonymous or a mapped file, `cuMemHostRegister` with a device mapping) at the host's
own address, so a kernel can read a checkpoint where it is. A kernel reading 2 GB once, a
64 KB window 32 times over, and 256 scattered words per thread:

| memory | read | written | 64 KB window, again and again | scattered reads |
|---|---:|---:|---:|---:|
| `cuMemAlloc` | 220 GB/s | 185 GB/s | 1333 GB/s | 3499 M/s |
| `cuMemAllocHost` (page-locked) | 201-214 | 167-169 | 228 | 16 |
| `cuMemHostAlloc`, write-combined | 219-226 | 184-191 | 230 | 3173 |
| registered, 4 KiB pages | 168-172 | 113 | 329 | 24 |
| registered, transparent huge pages | 154-166 | 110-115 | 374 | 2596 |
| registered mapping of a file | 168 | | | |

Only a device allocation is read again from the GPU's cache, and a GEMM reads each weight tile
once per tile of tokens. Llama-3.2-1B Q4_K_M with its weights registered in place: 1111 tok/s at
512 prompt tokens and 117 decoding, against 5295 and 169 from device allocations; copied into
page-locked host allocations 2309 and 130, write-combined ones 2484 and 148. The Gated DeltaNet
states (149 MB on the 27B, down to the host after every token) in page-locked memory that the
kernels write directly: 2.3 ms a token for the host's copy, against 2.1 ms through the device
copy and its pinned buffer; not kept either. What was kept later is the other way round: the
GB10 walks the host's page tables (ATS), so the one-token steps' kernels now read and write the
session's own pageable state buffers, with no copy at all
([DGX Spark, CUDA: decode kernels](performance.md#dgx-spark-cuda-decode-kernels-december-2026)).

**GGUF matvecs.** Unlike the formats above, decoding GGUF weights was bound by the kernel: the
27B's 12.2 GB at 11.4 tokens a second are 139 GB/s. On a unified-memory device a lane of the
matvec now takes whole blocks of 32 values and a warp two rows (eight for the IQ2 formats), so
that what a block's values share is decoded once per block and each block of the input is
loaded once for the rows (`MV_ROWS` in `inkling_cuda.cu`; `OXINFER_CUDA_MV_ROWS=N` for every
format, 0 the warp-per-row kernel; discrete cards take one row per warp in 128-thread blocks,
`OXINFER_CUDA_MV_THREADS`, and fuse a gate / up pair: see [GGUF weights](#cuda)). GB/s of weights by format, 17408 x 5120 and 5120 x 17408,
two passes each, before / after: IQ4_XS 156 / 201, IQ4_NL 154 / 204, Q4_0 180 / 222, Q8_0 184 /
207, Q5_K 154 / 180, Q6_K 153 / 172, IQ3_XXS 148 / 167, Q4_K 146 / 161, Q2_K 208 / 221, Q3_K
129 / 136, IQ3_S 148 / 154, IQ2_XXS 155 / 222, IQ2_XS 187 / 226, IQ2_S 186 / 197 (formats not
in the list keep the other kernel: not measured). The sums are taken in another order; the test
`ggml_matvec_and_gemm_match_definition` holds every variant to the same 2e-6 of the summed
magnitudes.

Against llama.cpp's CUDA backend built on the machine (master `94f3af3`,
`llama-bench -ngl 99 -p 512,2048 -n 128 -r 3`) on the same files, `examples/parity_bench.rs`
with `device=cuda lookup=0 draft=none mtp=0`; "before" is the tree these changes started from,
with memory free (it decodes the 27B at 6.4 tok/s with the page cache full, above); tok/s, two
to five runs each:

| | | pp512 | pp2048 | decode | memory taken |
|---|---|---:|---:|---:|---:|
| Llama-3.2-1B Q4_K_M | before | 5029-5484 | 3993-4214 | 153-171 | 1.6-3.6 GB |
| | now | 5173-5243 | 4137-4188 | 177-179 | 1.5-2.5 GB |
| | llama.cpp | 20368-21213 | 21107-22577 | 224-249 | 1.7-2.0 GB |
| Qwen3.8-27B UD-Q3_K_XL | before | 251-260 | 238-241 | 11.0-11.4 | 25.4-26.2 GB |
| | now | 258 | 231-239 | 12.4 | 14.0-17.8 GB |
| | llama.cpp | 994-1001 | 995 | 15.3-15.9 | 13.9-14.2 GB |
| Qwen3.8-27B UD-Q4_K_M (16.6 GB: IQ4_XS, Q5_K, Q4_K, Q6_K; one run, two of now) | before | 279 | 257 | 9.1 | 34.0 GB |
| | now | 278 | 256-257 | 11.1-11.2 | 17.9 GB |
| | llama.cpp | 1012 | 1026 | 13.0 | 17.2 GB |

What is left against llama.cpp is in the kernels, 0.25x on prompts and 0.75 to 0.86x decoding.
A 512-token step of the 27B is 1.92 s, 1.73 s of it the GEMMs (attention 53 ms, the delta rule
79, the activations 27); on Llama 1B 68 of 91 ms (attention 17). `gemmi_*` reaches 12 to 18
TFLOP/s on the 27B's shapes here (IQ4_XS 17-18, Q4_K 16-17, IQ3_XXS 18, Q5_K, Q6_K and Q3_K
12.6 to 14.6, IQ3_S 12), about half of what it does on the RTX 5080. A token of the 27B is 80
ms, 76 of them the matvecs (160 GB/s over the file's mix of formats, IQ3_S and Q3_K the
slowest) and 2.2 the recurrent states' copy.

MiniMax-H3's engine copies its blocks with bindings of its own and reads their pages first in
the same way: one 448x256 clip of 124 frames in 67.5 to 68.7 s with every block on the device,
against up to 160.7 s before ([On CUDA](video.md#on-cuda)).

Agreement with the CPU path, measured here (`examples/qwen_greedy_dump.rs`: three raw prompts
of 1,500 characters fed as one batch, then greedy tokens one at a time, every step's logits
compared; the CPU on its f32 prompt GEMM):

| | last prompt token, KL (largest logit difference) | decode steps, mean KL | greedy tokens identical |
|---|---|---|---|
| Llama-3.2-1B Q4_K_M, 48 tokens | 5.0e-12 to 3.0e-7 (0.005) | 3.1e-4 to 5.2e-4 | 3 of 3 |
| Qwen3.8-27B UD-Q3_K_XL, 32 tokens | 1.4e-12 to 4.2e-7 (0.0045) | 2.3e-4 to 4.3e-4 | 2 of 3 (the third parts at token 10, 0.196 against 0.195) |
| Qwen3.5-9B `--quant q4`, 32 tokens | 3.1e-12 to 2.4e-7 (0.0032) | 5.1e-4 to 2.5e-3 | 3 of 3 |
| Qwen3.5-9B bf16, 32 tokens | 7.4e-12 to 1.7e-11 | 2.8e-12 to 7.9e-12 | 3 of 3 |

`OXINFER_GPU_DECODE_CHECK=1` (every GPU step on the CPU too) over 42 to 48 tokens: mean KL
1.0e-12 on Qwen3.5-9B bf16, 2.0e-4 with `--quant q4` and 2.5e-4 with `--quant q8` (the same top
token at every step of the three), 3.2e-4 on Llama 1B Q4_K_M (42 of 42), 1.0e-4 on the 27B
GGUF (47 of 48) and 1.0e-4 on the bf16 27B with `--quant q4` (48 of 48). The prompts of bf16
and `--quant` weights are not bit-identical to the CPU's here because these are long enough for
the device's attention, which sums in another order (see the rows above).

Against the tree these changes started from, both on CUDA: every logit of the prompt and of 32
greedy steps is bit-identical on Qwen3.5-9B bf16 and `--quant q4` (one prompt each); on the
GGUF files (three prompts of Llama 1B, one of the 27B) the prompt's last-token logits show no
difference (KL 0) and the decode steps differ by the matvec's order of sums, mean KL 1.7e-10 to
1.1e-8, with the same 48 and 32 tokens.

**Inkling-2 Mini** has an engine of its own on CUDA, which copies its weights and results with
driver bindings of its own. On this machine it now reads its weights' pages before the uploads
(Q8_0's 27.3 GB on the device in 1.5 s instead of 88 to 98), writes its outputs' pages before
the downloads (2048-token prompts 5 to 7% faster) and takes whole blocks of 32 per lane in its
decode kernels (one-token steps 2 to 10% faster): Q8_0 at 815-819 / 947-949 / 32.9-33.7 tok/s
(pp512 / pp2048 / tg128) against llama.cpp's 756 / 598 / 30.4, in 28.0 GiB; on the CPU 164 at
512 prompt tokens (`prefill_gemm=fast`) and 19.0 decoding against llama.cpp's 48-51 and 9.4. The four checkpoints measured, the profile, the agreement with
master and with the CPU, and what was not kept are in
[inkling.md](inkling.md#dgx-spark-gb10-unified-memory).

**Not run on this machine:** the affine-Q4 MLX checkpoints, MoE models other than Inkling-2
Mini, GGUF files other than Llama-3.2-1B Q4_K_M / Q8_0, Qwen3.8-27B UD-Q3_K_XL / UD-Q4_K_M and
Inkling-2 Mini's, Inkling-2 Small (MiniMax-H3 ran one clip, above), Whisper, the image and
video pipelines other than SD-Turbo and that clip, speculative decoding, streamed weights and
the server with a model.

### Prompts on the GB10

A second round on the same machine (November 27 and 28), on prompts. It ran beside the round on
the RTX 5080 ([RTX 5080, CUDA](performance.md#rtx-5080-cuda-november-2026)), which gave the
plans bf16 weights, the attention at head dimension 256, the Gated DeltaNet rule in separate
launches and the keys' and values' room for a whole prompt; "master" below is the tree with
that round (`f742f89`), measured here, and "first" the tree both rounds started from
(`b36e8a1`). One GPU job ran at a time (the machine's lock; other agents' CPU jobs ran beside,
load averages 1 to 20). Commands:

```sh
# tok/s at 64 / 512 / 2048 / 8192 prompt tokens and 128 decoded, median of 3 after a warm-up
cargo run --release --example parity_bench -- MODEL device=cuda lookup=0 draft=none mtp=0 \
    pp=64,512,2048,8192 tg=128            # device=cpu for the CPU rows; quant=q4 / q8 as said
llama-bench -m FILE.gguf -ngl 99 -p 64,512,2048,8192 -n 128 -r 3      # llama.cpp master 94f3af3
# where a 512-token step goes: every op synchronized, GPU time per kind of op, host time around
OXINFER_CUDA_DECODE_TRACE=2 cargo run --release --example parity_bench -- MODEL device=cuda pp=512 tg=0 reps=1
```

`MODEL` was the file or folder under `~/.cache/oxinfer/hub` (a repository name asks the hub at
every load, which the site's link did not always answer).

**What this round changed**, each on master's tree:

- *A read past the last Q8_0 block.* Qwen3.8-27B UD-Q4_K_M ran on the CPU with `device=cuda`,
  without a message: 68 / 77 / 65 tok/s at 64 / 512 / 2048 prompt tokens on master (the GPU at
  0%; the CPU alone 68 / 80 / 77, and 7.3 decoding). The int8 matvec of the decode plans loaded
  nine aligned words around a block's 32 bytes, two to four bytes past a Q8_0 block's end; a
  1024 x 5120 Q8_0 matrix is 1360 pages of 4 KiB, the page after it was not mapped, the first
  decode step faulted (`CUDA_ERROR_ILLEGAL_ADDRESS`, which stays with the context) and every
  later step was declined. The ninth word is now the block's last two bytes; a failed copy to
  the device is a recorded warning, and `OXINFER_GPU_PLAN_DEBUG=1` names the first op after
  which the device reports an error. The file then runs at 315 / 784 / 790 / 763 and 11.2.
  (UD-Q3_K_XL has Q8_0 matrices of that size too and did not fault: where an allocation ends
  is the driver's.)
- *A plan for Q8 and Q4 weights* (`--quant`; master's plans take GGUF and bf16). Their prompts
  ran op by op, an f32 GEMM without the tensor cores per matmul and every output through the
  host. Fast plans now take them through the kernels the GGUF formats have (`K_OQ8`, `K_OQ4`:
  the stored values with their block scales read in place, Q4's as the checkpoint's f16).
  `gpu_exact=1`, affine Q4, and graphs with experts, a LoRA or a sandwich norm keep the
  op-by-op path. Qwen3.5-9B `--quant q4` at 64 / 512 / 2048 / 8192 tokens: 344 / 415 / 391 /
  306 -> 910 / 2290 / 2340 / 2246; `--quant q8` 343 / 424 / 401 / 311 -> 716 / 1970 / 2015 /
  1966.
- *The LM head after a Q8 or Q4 prompt* on the device (master's takes bf16 and GGUF): unless
  `gpu_exact`, a matrix of 32768 outputs and more alone; a draft's layers in those formats stay
  on the CPU. `--quant q4` 910 / 2290 / 2340 / 2246 -> 952 / 2355 / 2383 / 2265; `--quant q8`
  716 / 1970 / 2015 / 1966 -> 767 / 2011 / 2065 / 1980.
- *Weights read twice per step* (unified memory only). The stream-K GEMM's 256 x 128 tiles
  read each weight once per 256 rows. For bf16 that read is the bound here (`ggml_bench`, 512
  rows: BF16 17408 x 5120 at 36.6 TFLOP/s where Q4_K reaches 69.2), so matrices of 8 bits a
  weight and more, of 16 MB and more, take 512 x 64 tiles (`gemmhk5_K`: a weight read once per
  512 rows, the activations' tile for every 64 outputs; `OXINFER_CUDA_GEMM_512=0` / `1` never /
  always). `ggml_bench`, 256 x 128 -> 512 x 64, TFLOP/s: BF16 17408 x 5120 36.6 -> 51.1, 5120
  x 17408 38.9 -> 50.6, 8192 x 2048 31.6 -> 43.4; Q6_K 57.6 -> 57.9, 52.8 -> 53.9, 46.0 ->
  49.1; Q4_K 69.2 -> 60.6, 52.7 -> 60.4, 56.2 -> 50.4; IQ4_XS 62.4 -> 51.9; IQ3_S 58.2 -> 49.2
  (the tree before the rebase on master; the kernel is the same). Prompts with it off / by
  default at 512 / 2048 / 8192 tokens: Qwen3.5-9B bf16 1665 / 1710 / 1693 -> 2014 / 2032 /
  2001; `--quant q8` 1992 / 2004 / 1956 -> 2055 / 2095 / 2039; Llama-3.2-1B Q8_0 11917 / 13087
  / 12385 -> 12081 / 13212 / 12457. On every format (`=1`, the earlier tree) the block formats
  lost 5 to 10% (Llama-3.2-1B Q4_K_M 14529 -> 13826 at 512 tokens, Qwen3.5-9B `--quant q4`
  2447 -> 2283, the 27B's UD-Q4_K_M 830 -> 769 and UD-Q3_K_XL 840 -> 759) and Qwen3.5-0.8B's
  bf16 matrices, 13 MB and less, 2%. On an RTX 5080 (shared at the time) `ggml_bench` has the
  tile 4 to 6% behind on Q4_K's six shapes: discrete cards keep 256 x 128.
- *Steps of 512 tokens for every model* (unified memory only). A graph of at most 100,000
  activation floats a token now takes steps of 1024 (`OXINFER_GPU_PLAN_DEBUG=1` prints the
  figure: Llama-3.2-1B 29706, Qwen3.5-0.8B 35879, Qwen3.5-9B 79943, Qwen3.8-27B 109671).
  `OXINFER_CUDA_PREFILL_TOKENS=512` / default, one build, 512 / 1024 / 2048 / 8192 tokens:
  Qwen3.5-0.8B 11335 / 11888 / 12067 / 11513 -> 11467 / 13139 / 13557 / 12754; Llama-3.2-1B
  Q4_K_M 13745 / 13986 / 13895 / 13131 -> 13647 / 14734 / 14900 / 14017; Qwen3.5-9B `--quant
  q4` 2433 / 2466 / 2455 / 2354 -> 2429 / 2462 / 2453 / 2386. The 27B with steps of 512 / 1024
  / 2048 (UD-Q3_K_XL at 2048 tokens, the earlier tree): 847 / 829 / 816, so it keeps 512.
  (Later, December 9: once a step's outputs stopped coming down into unwritten pages, below,
  the bound became 50,000 floats. pp4096 with 512 / 1024-token steps: Llama-3.2-1B Q4_K_M 16562
  / 17505 and Qwen3.5-0.8B 11801 / 12812 keep 1024; Qwen3.5-9B bf16 2128 / 2046 and CellGemma
  1826 / 1711 take 512 again. Graphs with routed experts take 2048-token steps here too, as on
  discrete cards: [Qwen4](qwen4.md#dgx-spark-gb10), [MiniCPM5](minicpm.md#dgx-spark-gb10).)
- *A step's outputs into written pages* (December 9, unified memory). A prefill step's hidden
  rows (and a batched step's) came down with `cuMemcpyDtoH` straight into the caller's buffer,
  which for a prompt is freshly allocated: the driver filled pages not yet in the page table
  at about 0.13 GB/s, 79-84 ms for a 1024-token step's 10 MB of CellGemma (3 ms once the pages
  were written first, as `CudaBackend::dtoh` already did for other downloads). Steps of more
  than one token now take that path: CellGemma pp512 2707 -> 3578, Qwen4-35B-A3B UD-Q4_K_M
  1083 -> 1366 (one-token steps reuse their buffers and keep the plain copy).
- *The delta rule's recurrence with many value heads* (unified memory only). Master's
  recurrence runs a warp per column of a head's state, 32 x 48 blocks of 128 threads for the
  27B on this GPU's 48 SMs. The rule of a 512-token step, by recurrence kernel, Qwen3.5-0.8B
  (16 value heads, 18 layers) / Qwen3.5-9B (32, 24) / Qwen3.8-27B (48, 48), ms: a warp per
  column 10.8 / 25.7 / 75, a thread per column (`OXINFER_CUDA_GDN_SPLIT=exact`) 19.2 / 28.6 /
  66.8, the one kernel (`=0`) 23.6 / 36.6 / 80. `dgdn_seqb` keeps a block per value head, the
  head's state over 512 threads' registers, three barriers a token and the token's normed
  query and key in shared memory, the next token's rows prefetched, in the thread-per-column
  kernel's order (its states and outputs bit for bit, `dgdn_rule_split_matches`): 15.4 ms on the 9B and 34 on the 27B.
  It is taken here from 32 value heads on (`OXINFER_CUDA_GDN_SPLIT=warp` / `block` takes one
  always; discrete cards keep the warps). With the warps / by default, one build, 512 / 2048 /
  8192 tokens: Qwen3.5-9B `--quant q4` 2358 / 2391 / 2312 -> 2435 / 2491 / 2415; bf16 1988 /
  1993 / 1987 -> 2038 / 2056 / 2009; the 27B's UD-Q3_K_XL 787 / 791 / 765 -> 830 / 844 / 817;
  UD-Q4_K_M 776 / 781 / 762 -> 830 / 836 / 811.

**Where it stands.** tok/s at 64 / 512 / 2048 / 8192 prompt tokens, then decoding 128 tokens;
the CPU rows are oxinfer's (20 threads; `--quant q4` and the 27B: one pass, 32 tokens decoded).

| | | pp64 | pp512 | pp2048 | pp8192 | decode |
|---|---|---:|---:|---:|---:|---:|
| Llama-3.2-1B Q4_K_M | first | 4934 | 14636 | 14412 | 10256 | 220.9 |
| | master | 4957 | 14607 | 14670 | 13412 | 220.7 |
| | now | 5084 | 13834 | 15080 | 14204 | 215.6 |
| | llama.cpp | 8203 | 21039 | 22293 | 20223 | 242.5 |
| | CPU | 1208 | 1384 | 1073 | 526 | 126.6 |
| Qwen3.5-0.8B bf16 | first | 794 | 2168 | 2108 | 1399 | 116.0 |
| | master | 3102 | 11048 | 11806 | 11240 | 119.4 |
| | now | 3123 | 11005 | 12720 | 12144 | 115.6 |
| | CPU | 759 | 849 | 807 | 719 | 73.3 |
| Qwen3.5-9B bf16 | first | 192 | 443 | 414 | 320 | 13.7 |
| | master | 569 | 1650 | 1710 | 1653 | 13.8 |
| | now | 588 | 2062 | 2080 | 2056 | 13.8 |
| Qwen3.5-9B `--quant q4` | first | 342 | 412 | 390 | 303 | 43.2 |
| | master | 344 | 415 | 391 | 306 | 41.9 |
| | now | 965 | 2435 | 2509 | 2416 | 42.3 |
| | CPU | 259 | 295 | 283 | | 25.2 |
| Qwen3.5-9B `--quant q8` | master | 343 | 424 | 401 | 311 | 22.9 |
| | now | 755 | 2142 | 2218 | 2155 | 23.0 |
| Qwen3.8-27B UD-Q4_K_M | master (on the CPU, above) | 68 | 77 | 65 | | |
| | now | 320 | 821 | 835 | 810 | 11.2 |
| | llama.cpp | 552 | 1013 | 1012 | 984 | 13.2 |
| | CPU | 68 | 80 | 77 | | 7.3 |
| Qwen3.8-27B UD-Q3_K_XL | master | 284 | 791 | 794 | 772 | 12.7 |
| | now | 285 | 832 | 845 | 817 | 12.8 |
| | llama.cpp | 552 | 996 | 998 | 968 | 16.1 |
| Inkling-2 Mini AD-Q4_K (its own engine, unchanged; the first tree) | | 238 | 836 | 949 | 879 | 42.2 |
| | llama.cpp (`-fa 1`) | 512 | 812 | 634 | 511 | 36.0 |
| | CPU (`prefill_gemm=fast`) | 84 | 142 | 143 | | 19.8 |

(Master's 27B UD-Q4_K_M run was stopped during the 8192-token prompts. The "now" rows are one
run of the tree that carries all of the above.) Against llama.cpp on the same
files that is 0.62 / 0.66 / 0.68 / 0.70 on Llama-3.2-1B's prompts and 0.89 decoding, 0.58 /
0.81 / 0.83 / 0.82 and 0.85 on the 27B's UD-Q4_K_M, 0.52 / 0.84 / 0.85 / 0.84 and 0.80 on its
UD-Q3_K_XL. Master and this tree run in turn (three rounds
on Llama-3.2-1B, two on Qwen3.5-0.8B, medians of 3): Llama-3.2-1B 13653-13925 / 13888-14012 at
512 tokens, 14284-14538 / 15092-15342 at 2048, 13229-13361 / 14105-14357 at 8192;
Qwen3.5-0.8B 11094-11129 / 10950-10994 at 512, 11730-11930 / 12765-12909 at 2048, 11264-11289
/ 12093-12154 at 8192; at 64 tokens 4841-5282 / 4853-5211 and 3151-3175 / 3089-3094. The
1024-token steps are what moves these two, from 1024 tokens on.

**A 512-token step now** (ms of GPU time per kind of op, each op synchronized; then all of a
prompt of that length in the same run):

| | GEMMs | delta rule | its convolution | attention | activations | norms | RoPE | step | prompt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Llama-3.2-1B Q4_K_M | 24.0-24.7 | | | 0.8-0.9 | 3.4-3.5 | 1.1 | 0.8-0.9 | 32.0-33.0 | 36.2 |
| Qwen3.5-0.8B bf16 | 22.2-22.3 | 10.3-10.5 | 2.2 | 0.7-0.8 | 1.2-1.3 | 1.0-1.1 | 0.3 | 38.5-38.9 | 44.8 |
| Qwen3.5-9B `--quant q4` | 149-151 | 15.2-15.6 | 3.7-3.8 | 1.9 | 11.1-11.2 | 4.1 | 0.9 | 187-191 | 201 |
| Qwen3.5-9B bf16 | 173-174 | 15.5 | 3.6 | 2.0-2.3 | 11.0 | 4.4-4.5 | 0.9 | 213-217 | 232 |
| Qwen3.8-27B UD-Q4_K_M | 475-478 | 34.1-34.4 | 8.9-9.1 | 5.7-6.0 | 32.1-32.2 | 10.9 | 2.4-2.5 | 572-578 | 600 |
| Qwen3.8-27B UD-Q3_K_XL | 473-474 | 33.8-34.1 | 8.9-9.0 | 5.8-6.1 | 32.1 | 10.9-11.3 | 2.4-2.7 | 565-571 | 592 |

**Agreement** (`examples/pf_check.rs`: raw corpus text cut to 512 and to 1500 tokens, 32 greedy
tokens, the top 20 log-probabilities of the first step, which is the prompt's; against the CPU
with `prefill_gemm=exact`, its f32 prompt GEMM, and the same for `gpu_exact=1`, the exact plans
for GGUF and bf16 weights and the op-by-op path for Q8 / Q4):

| | default against the CPU's f32 prompt: first step, largest difference | 32 tokens | `gpu_exact=1` against the CPU's | 32 tokens |
|---|---|---|---|---|
| Qwen3.5-0.8B bf16 | 4.4e-3 / 3.6e-3 | same / same | 2.8e-5 / 2.5e-5 | same / same |
| Qwen3.5-9B bf16 | 6.7e-3 / 2.9e-3 | same / same | 3.6e-5 / 3.5e-5 | same / same |
| Qwen3.5-9B `--quant q4` | 3.8e-2 / 1.9e-2 | 2 of 32 / same | 5.3e-2 / 2.6e-2 | same / 1 of 32 |
| Llama-3.2-1B Q4_K_M | 2.0e-2 / 3.7e-2 | same / 14 of 32 | 1.6e-2 / 3.5e-2 | same / 5 of 32 |
| Qwen3.8-27B UD-Q4_K_M | 2.9e-2 / 1.9e-2 | same / same | 2.7e-2 / 2.0e-2 | 2 of 32 / same |

Where the 32 tokens part, both paths do so on one prompt or the other: the decode steps after
the prompt round differently on the two devices (f32 activations here, int8 on the CPU for
quantized weights). The 29 CUDA tests of the library (`cargo test --profile ci --lib
cuda::`) pass on the GB10 on this tree, among them the Q8 / Q4 plans against single-token steps
(`quant_weights_prefill_plan_matches_single_token_steps`), their LM head's rows, the 512 x 64
tile in every ggml format and the recurrence kernels against each other.

**Measured and not kept, or left as it was** (the earlier tree, before the rebase).
`OXINFER_CUDA_STREAM_K=0` (Llama-3.2-1B 14442 -> 13805 tok/s at 512 tokens, the 27B UD-Q3_K_XL
844 -> 551), `OXINFER_CUDA_GEMM_256=0` (13381 and 564), `OXINFER_CUDA_KV_ASYNC=0` (13601) and
steps of 256 tokens (12640): the defaults stay. Steps of 2048 tokens against 1024, at 2048 /
8192 prompt tokens: Llama-3.2-1B 16172 against 15208 and 10602 against 10582, Qwen3.5-0.8B
14004 against 13606 and 11141 against 11646; 1024 was taken, with half the arena. The 512 x 64
tile for the 4-bit and 3-bit formats (above). This round's own attention at head dimension
256, delta rule in three launches, convolution per token and bf16 plans were the same work as
master's and gave way to it; of them only the recurrence kernel above came back, where it
measured ahead.

**What is left**, by size:

- *The GEMM kernel.* It is 57 to 83% of a step (the table), at 40 to 69 TFLOP/s on Q4_K by
  shape (`ggml_bench`: 2048 x 2048 40.6, 8192 x 2048 56.2, 2048 x 8192 64.3, 17408 x 5120 69.2;
  the 512 x 2048 key and value projections 25.4). llama.cpp takes 24.3 ms for all of a
  512-token Llama-3.2-1B prompt, these GEMMs alone 24 ms. That kernel is the same on a
  discrete card and was not changed here. (The round after took it up, with the short prompts
  and the activations' pass of the two points below: [The int8 prefill
  GEMM](#the-int8-prefill-gemm).)
- *Short prompts.* A 64-token step reads and unpacks every weight as a 512-token one does:
  Llama-3.2-1B 9.5 of its 10.7 ms in the GEMMs (0.6 of llama.cpp at 64 tokens), and Inkling-2
  Mini 0.26 s for 64 tokens against 0.61 s for 512, its experts' `gemmi_12` 86 ms of a 64-token
  pass and 205 ms of a 512-token one (238 tok/s against llama.cpp's 512, where it leads from
  512 tokens on).
- *The activations' passes.* SiLU(gate) x up reads two f32 rows and writes one and its f16
  copy: 3.4 ms of Llama-3.2-1B's 32 (0.2 ms a layer over rows of 16.8 MB), 11 of the 9B's
  189, 32 of the 27B's 575; the f32 row is written whether or not anything reads
  it again.
- *The host around a step*: the table's last two columns; the 27B's recurrent states take 6 ms
  of a step up and down.
- *Decoding* is where it was: 0.79 to 0.91 of llama.cpp, the matvecs at what the section above
  measured.
