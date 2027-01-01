# Lossless BF16 compression with DFloat11

[DFloat11](https://arxiv.org/abs/2504.11651) stores the sign and fraction of a
BF16 weight in one byte and gives common exponents shorter codes. A value's
original bits survive, including subnormals, signed zeros and NaN payloads.
The average size depends on the exponent distribution.

## Run a published checkpoint

```sh
oxinfer --model DFloat11/Qwen3-4B-DF11 --quant bf16 --prompt 'Explain gravity.'
```

The hub loader fetches the numbered layer files as well as the residual weights
in `model.safetensors`. For an existing local copy use its directory. The
[upstream format](https://github.com/LeanModels/DFloat11) reader supports the
v0.2.0 layout for dense Qwen3 and Llama projections with 8 bytes per decoder
thread and 512 threads per block. It checks the order and dimensions of each
group against the config and split positions. This path has been tested with
published Qwen3-4B weights. Other architectures and layouts can use a local
pack made from their original BF16 safetensors.

Direct loading expands compressed weights into **host RAM**. Budget for the
BF16 model. To use memory mapping or stream a model that is too large for
RAM, unpack it once and load the ordinary safetensors directory. Choose
`--quant bf16` for lossless weights. Applying a further Q4 or Q8 conversion
changes the values.

The tokenizer still converts text to token IDs. Embedding lookup uses those
IDs to select rows of a weight matrix. DFloat11 compresses the BF16 values
in weight matrices, so it needs no changes to the tokenizer or prompts.

## Pack, check and restore a directory

```sh
oxinfer dfloat11 pack ./Qwen3-0.6B ./qwen-packed
oxinfer dfloat11 verify ./qwen-packed
oxinfer --model ./qwen-packed --quant bf16 --prompt 'Explain gravity.'
oxinfer dfloat11 unpack ./qwen-packed ./qwen-bf16
```

Input directories need `config.json` and single or sharded model safetensors.
Use a new output directory. Conversion works a group at a time. It copies
standard tokenizer, processor, generation and license files. Keep the
original if the model has custom assets, code or safetensors metadata.
Packing selects BF16 matrices of at least 4 KiB when compression saves space.
The other tensors retain their original types and bytes. The pack uses the
five DFloat11 buffers for each matrix with an oxinfer-specific shape map in
`dfloat11_config`. Use `unpack` to exchange weights with ordinary safetensors
loaders. Tensor order, sharding and headers can change.

`verify` validates shapes, prefix tables, restart positions and the exponent
stream. The format has no checksum. Verify file hashes against a trusted
source when checking for content changes.

| Model and source | Original weight files | Compressed weight files | Stored fraction |
|---|---:|---:|---:|
| Qwen3-0.6B, local pack | 1,503,300,328 B | 1,020,912,867 B | 67.91% |
| Qwen3.5-0.8B, local pack | 1,746,942,600 B | 1,188,035,770 B | 68.01% |
| Qwen3-4B, local pack | 8,044,982,000 B | 5,468,964,439 B | 67.98% |
| Qwen3-4B, published DF11 | 8,044,982,000 B | 5,725,196,902 B | 71.16% |

These are safetensors file sizes including headers. The published 4B pack
leaves the token embedding uncompressed. The recovered names, shapes, types
and SHA-256 hashes of the tensor payloads agreed with the originals for all
311, 488 and 398 tensors respectively. The 4B comparison used
[Qwen's original checkpoint](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c)
and [the published DF11 files](https://huggingface.co/DFloat11/Qwen3-4B-DF11/tree/618eddad93ca71dacf56cef22e69c5968357dd6e).

## Host loading and verification

Loading, unpacking and verification can split streams of at least 65,536
values across CPU workers. Each worker checks that its final bit position
and value count agree with the next worker's starting point. The workers
write to disjoint parts of the same output buffer. Small streams and
single-threaded runs use the serial path.

These are median seconds to open or verify local packs with a warm filesystem
cache on 12 physical cores of a Ryzen Threadripper 9970X. The before and
after builds ran in alternating order, five times each for the smaller models
and three for 4B. Open measures `ModelFiles::open` including BF16 expansion.
It excludes model initialization and device upload.

| Local pack | Open before | Open now | Verify before | Verify now |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 1.246 | 0.271 | 0.612 | 0.129 |
| Qwen3.5-0.8B | 1.524 | 0.303 | 0.713 | 0.128 |
| Qwen3-4B | 7.265 | 1.291 | 3.310 | 0.524 |

Median peak resident memory for the 4B open stayed near 7,937 MiB. These
speedups depend on available cores. Single-core tests showed no consistent gain.

On an M3 Ultra, opening a local pack of the 56 BF16 vision tensors from
Qwen3-VL-30B-A3B-Instruct-FP8 went from 185 ms to 29 ms with 24 workers
and 186 ms to 36 ms with 32. With one worker it went from 182 ms to 179 ms.
These are five-run medians for the 325 MB vision shard alone. All tensor
names, shapes, types and payload bytes matched the original at each setting.

## Save CUDA memory

```sh
OXINFER_GPU_PLAN_DEBUG=1 oxinfer \
  --device cuda --model Qwen/Qwen3-4B --quant bf16 --prompt 'Explain gravity.'
```

The default, `OXINFER_CUDA_DFLOAT11=auto`, keeps native BF16 when it fits.
If a supported dense Qwen, Llama or Gemma model would split across CPU and
a discrete CUDA GPU, oxinfer tries compressing selected projections. It keeps
the compressed weights only if the savings cover the shortfall and workspace
for the whole model. When the model is still too large, it keeps the usual
split. An explicit layer count takes precedence.

Encoding costs time on the first prompt. Auto skips one-shot CLI replies
capped at 64 tokens or fewer, logit dumps, streamed models and routed experts.
Chat and server sessions can spread the cost over many replies.
Use `OXINFER_CUDA_DFLOAT11=0` to disable device compression or
`OXINFER_CUDA_DFLOAT11=1` to request it for every eligible upload, including
on integrated GPUs. Both settings can read packed checkpoints.

GPU compression works independently of the checkpoint format. At upload,
oxinfer encodes eligible BF16 matrices on the CPU, including weights
recovered from a packed checkpoint. A CUDA kernel restores them into a
reusable workspace before the normal math kernels run. Native embeddings,
large vocabulary heads, routed expert tables and quantized weights keep
their existing storage. See [CUDA plans](cuda-plans.md#lossless-bf16-weight-compression)
for eligibility and workspace accounting. Omit the debug flag for timing.

On an RTX 5080, 252 Qwen3-4B projections used 4,941,310,764 bytes in place
of 7,266,631,680 bytes. The 512-token prompt plan and one-token decode plan
each reserved 99,614,720 additional bytes, leaving 2.13 GB saved across
these allocations. First-token logits were byte-identical for two prompts across both
checkpoint choices and both CUDA storage settings.

Decompression adds work on every token. Even with the faster decoder,
forcing compression can be slower than native BF16 when both fit.

### When compression avoids a split

The table shows warm Qwen3-4B generation in tokens/s on a real RTX 5080
with simulated memory budgets. Each result is the median of three 48-token
passes with 12 host threads. The benchmark uses a reusable engine, so the
one-shot CLI cutoff does not apply.

| Budget (MiB) | CPU layers with compression off | Compressed projections in auto | Off | Auto |
|---:|---:|---:|---:|---:|
| 9,700 | 0 | 0 | 91.2 | 89.3 |
| 9,200 | 3 | 40 | 50.5 | 74.4 |
| 8,800 | 5 | 66 | 38.4 | 66.3 |
| 8,350 | 7 | 129 | 28.5 | 68.1 |
| 8,000 | 8 | 231 | 24.1 | 55.9 |

At 8,800 MiB, forcing all 252 projections gave 49.9 tokens/s. At 9,700 MiB
both settings ran native BF16. The machine was shared and timings vary.
With 128- and 513-token prompts, the first 17 full logit vectors per
prompt were byte-identical across native BF16, automatic compression at
8,800 and 8,000 MiB, a local pack at 8,800 MiB and forced compression.

The first reply can still take longer. In fresh processes at 8,800 MiB,
the first 128-token prompt after model load took 0.615 s with a split
and 0.993 s with automatic compression. The next 48 steps took 1.387 s
and 0.727 s respectively (three-run medians). The estimated break-even
point for 8,000 to 9,200 MiB was 27 to 47 steps on this system.

To reproduce the warm benchmark, set `MODEL` to the local Qwen3-4B directory.
The card budget is specific to the benchmark executable.

```sh
cargo build --profile ci --all-features --example parity_bench
for mode in 0 auto 1; do
  OXINFER_BENCH_CARD_MB=8800 OXINFER_CUDA_DFLOAT11="$mode" OXINFER_GPU_CHECK=0 \
    target/ci/examples/parity_bench "$MODEL" pp=128 tg=48 reps=3 \
      device=cuda quant=bf16 lookup=0 draft=none mtp=0 threads=12
done
```
