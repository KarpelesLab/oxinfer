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
| Qwen3-4B, published DF11 | 8,044,982,000 B | 5,725,196,902 B | 71.16% |

These are safetensors file sizes including headers. The published 4B pack
leaves the token embedding uncompressed. The recovered names, shapes, types
and SHA-256 hashes of the tensor payloads agreed with the originals for all
311, 488 and 398 tensors respectively. The 4B comparison used
[Qwen's original checkpoint](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c)
and [the published DF11 files](https://huggingface.co/DFloat11/Qwen3-4B-DF11/tree/618eddad93ca71dacf56cef22e69c5968357dd6e).

## Save CUDA memory

```sh
OXINFER_CUDA_DFLOAT11=1 OXINFER_GPU_PLAN_DEBUG=1 oxinfer \
  --device cuda --model Qwen/Qwen3-4B --quant bf16 --prompt 'Explain gravity.'
```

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

The option trades time for memory. With the original Qwen3-4B checkpoint
on that RTX 5080, generation fell from 85.5 to 41.6 tokens/s (median of
four runs, 280 input tokens, 96 generated tokens). The first prompt in
a process also pays for encoding the projections before upload.
On a DGX Spark, warm single-session
Qwen3-0.6B generation went from 169 to 115 tokens/s and Qwen3.5-0.8B from
134 to 91 tokens/s. Leave the option off when speed matters and BF16 fits.
