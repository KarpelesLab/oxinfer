# FLUX.1 Kontext: image editing from instructions (and FLUX.1 text to image)

FLUX.1 Kontext [dev] edits an image the way an instruction says: "make it night", "put a red
knitted hat on the dog", "change the text on the sign to ...". The same transformer family does
text to image as FLUX.1 [schnell] and [dev]. `src/flux/` follows diffusers'
`FluxKontextPipeline` and `FluxPipeline`. A diffusers FLUX folder, or a FLUX GGUF transformer,
switches oxinfer to it ([Chroma](chroma.md), a FLUX.1 [schnell] derivative with its own
modulation network, a token mask and true guidance, runs through the same pipeline):

```sh
# editing: --init-image is the picture, --prompt the instruction (34 GB download, bf16)
./target/release/oxinfer --model unsloth/FLUX.1-Kontext-dev --init-image photo.png \
    -p "Make it night, with the porch lamps lit" --guidance 2.5 -o night.png
# the transformer as a GGUF quant (6.8 GB at Q4_0); T5, CLIP, VAE and tokenizers then come from
# unsloth/FLUX.1-Kontext-dev (--base), without its 24 GB transformer
./target/release/oxinfer --model QuantStack/FLUX.1-Kontext-dev-GGUF:Q4_0 --text-quant q8 \
    --init-image sign.png -p 'Change the text on the sign to "OXINFER CAFE"' -o cafe.png
# quantize the bf16 checkpoint at load instead (q8 / q4), T5 included
./target/release/oxinfer --model unsloth/FLUX.1-Kontext-dev --quant q4 --init-image in.png -p "..." -o out.png
# text to image with FLUX.1 [schnell] (4 steps, no guidance)
./target/release/oxinfer --model city96/FLUX.1-schnell-gguf:Q4_0 \
    -p "a photograph of a golden retriever on a farmhouse porch" --size 1024x768 -o dog.png
```

| Flag | Meaning |
|---|---|
| `--init-image FILE` | the image to edit (PNG, JPEG, WebP, ...); without it, text to image |
| `-p TEXT` | the instruction (editing) or the prompt |
| `--steps N`, `--guidance F`, `--seed N` | 28 steps (4 for schnell); distilled guidance 3.5 as diffusers (BFL suggests 2.5 for edits); seed 42 |
| `--size WxH` | output size, rounded to multiples of 16 (sets `--max-area` to W x H unless given; default: the input's aspect ratio at 1024^2 pixels; diffusers would rescale any size to 1024^2) |
| `--max-area N` | editing: output pixels, default 1048576 (1024^2), rounded to multiples of 16 |
| `--no-auto-resize` | editing: keep the input at its own size (rounded down to 16) instead of the closest of Kontext's 17 preferred ~1 MP resolutions |
| `--quant bf16\|q8\|q4` | transformer precision when stored as float; `--text-quant` sets T5's (default: `--quant`) |
| `--transformer SPEC` | a transformer replacing the folder's: GGUF file or `org/name:QUANT` |
| `--text-encoder SPEC` | a T5 encoder GGUF (`city96/t5-v1_1-xxl-encoder-gguf:Q8_0`) replacing `text_encoder_2/` |
| `--no-text-device-passes` | encode T5 and CLIP layer by layer instead of one GPU pass each (`text_device_passes=0`) |
| `--inputs split\|half` | CUDA: the operands of the transformer's whole passes, pairs of halves (`split`, the default) or single halves (2.2 times as fast, a pass 3e-4 to 1.4e-3 off; load option `inputs`, see [below](#whole-passes-on-cuda)) |
| `--base SPEC` | with a GGUF `--model`: where T5, CLIP, the VAE and the tokenizers come from (default `unsloth/FLUX.1-Kontext-dev`) |

**What runs.** The prompt goes through CLIP-L (the pooled embedding, `sd::clip`) and the T5 v1.1
XXL encoder (512 tokens padded with `<pad>`, attended like any token as diffusers does; 256 for
schnell). For an edit, the input is resized with Pillow-exact Lanczos (diffusers'
`VaeImageProcessor`) to the preferred resolution closest to its aspect ratio, encoded by the VAE
(posterior mean, `(z - 0.1159) * 0.3611`), packed in 2x2 patches and appended to the noise tokens
with RoPE index 1 on the first axis (the noise is at index 0, text tokens at 0, 0, 0). The output
size is the requested one rescaled to `max_area` (Python's round-half-even, then multiples of 16).
Sigmas are `linspace(1, 1/steps)` shifted by `mu`, linear in the number of noise tokens between
(256, 0.5) and (4096, 1.15) (`FlowMatchEulerDiscreteScheduler`, dynamic shifting); FLUX.1 [schnell]
uses no shift. Each step runs the transformer on `[text; noise; reference]` with the guidance scale
as an input (guidance distillation: one pass per step, no unconditional pass; `true_cfg_scale` with
a negative prompt adds one, as in diffusers), drops the reference tokens from its output, and takes
an Euler step `x += (sigma_next - sigma) * v`. The latents are unpacked and decoded by the VAE.

**Weights.** A diffusers folder or repo (`model_index.json`) loads every component; repo ids fetch
only what the pipeline reads (component folders, not the top-level single-file checkpoints), so
`unsloth/FLUX.1-Kontext-dev` is about 34 GB. The transformer loads from `transformer/` (bf16, borrowed
from the mapped shards; `--quant q8|q4` quantizes at load) or from a GGUF file in the original
black-forest-labs layout (city96 / QuantStack quants, any GGUF block format, zero-copy; fused
`qkv` / `linear1` rows are split into separate layers without copying). The modulation vectors are
computed with float activations even for quantized weights (a single row would otherwise take the
int8 decode kernels, a 1e-3 error steering every block).

| Repository | What | Size | License |
|---|---|---|---|
| unsloth/FLUX.1-Kontext-dev (ungated copy of the gated black-forest-labs/FLUX.1-Kontext-dev) | the whole pipeline, diffusers layout | 23.8 GB transformer + 9.5 GB T5 + 0.4 GB CLIP / VAE (bf16) | FLUX.1 [dev] Non-Commercial License |
| QuantStack/FLUX.1-Kontext-dev-GGUF | Kontext transformer as GGUF, Q2_K to Q8_0 | 4.0 GB (Q2_K), 6.8 GB (Q4_0), 12.7 GB (Q8_0) | FLUX.1 [dev] Non-Commercial License |
| city96/FLUX.1-schnell-gguf | FLUX.1 [schnell] transformer (text to image) | 6.8 GB (Q4_0) - 23.8 GB (F16) | Apache 2.0 |
| city96/FLUX.1-dev-gguf | FLUX.1 [dev] transformer (text to image) | same | FLUX.1 [dev] Non-Commercial License |
| city96/t5-v1_1-xxl-encoder-gguf | the T5 encoder as GGUF (`t5encoder`) | 2.9 GB (Q4_K_M), 5.1 GB (Q8_0) | Apache 2.0 |

The FLUX.1 [dev] license (which covers Kontext [dev]) allows non-commercial use of the weights;
it claims no rights over outputs, which may be used commercially except to train a competing
model, and asks for content filtering or review of outputs and AI-generation disclosure where the
law requires it. Read `LICENSE.md` in the repository before use. FLUX.1 [schnell] and the T5
encoder are Apache 2.0.

In the library (`Pipeline::load` takes the same specs as `--model`; `LoadOptions` has `quant`,
`text_quant`, `transformer`, `text_encoder`, `base`, `device`, `cache_dir`, `vae_encoder`, `loras`, `vae`, `redux`,
`device_passes`, `text_device_passes`, `inputs`;
`Options` are diffusers' call arguments, see `examples/flux_edit.rs`):

```rust
use oxinfer::flux::{LoadOptions, Options, Pipeline};
let pipe = Pipeline::load("QuantStack/FLUX.1-Kontext-dev-GGUF:Q4_0", &LoadOptions::default())?;
let photo = oxinfer::media::Media::new().load_image("photo.png".as_ref())?; // any video::RgbImage
let mut opts = Options::default();
opts.guidance = Some(2.5);
(opts.width, opts.height) = (Some(photo.width), Some(photo.height));
let (img, timings) = pipe.edit(&photo, "Make it night", &opts, &mut |step, steps| { eprint!("\r{step}/{steps}"); true })?;
std::fs::write("night.png", oxinfer::png::encode_rgb(img.width, img.height, &img.rgb))?;
let (img, _) = pipe.generate("a red fox in the snow", &Options::default(), &mut |_, _| true)?; // text to image
```

`edit_picture` takes an oxideav `Picture` and `Image::to_picture` returns one (feature
`oxideav`); `cancel_handle()` stops a run from another thread. The C API has `oxi_flux_load`
(`key=value` options), `oxi_flux_edit_rgb`, `oxi_flux_edit_file`, `oxi_flux_generate` (JSON
options, the image through the `oxi_image_fn` callback, steps through `oxi_step_fn`, which can
cancel), `oxi_flux_cancel` and `oxi_flux_free` (`include/oxinfer.h`).

**Reusable parts** (Step1X-Edit, OmniGen2 and BAGEL use the same VAE; Qwen-Image and others the
same scheduler):

| Module | What | API |
|---|---|---|
| `flux::vae` | the 16-channel FLUX `AutoencoderKL`: encoder (new; diffusers' asymmetric-padding downsampler) and `sd::vae::VaeDecoder`, normalization, 2x2 packing | `Vae::load(dir, encoder)`, `Vae::load_bfl(ae.safetensors, encoder)` (BFL layout), `encode(rgb, h, w) -> (latents, lh, lw)`, `decode(latents, lh, lw)`, `pack` / `unpack`, `rgb8_to_unit` / `unit_to_rgb8`, `chw_to_hwc` |
| `flux::sched` | `FlowMatchEulerDiscreteScheduler`: shift, dynamic shifting (exponential / linear), shift_terminal, inverted sigmas | `FlowMatchEuler::load(json)`, `calculate_shift`, `plan(base_sigmas, mu)`, `flux_plan(steps, seq)`, `step`, `scale_noise` |
| `flux::rope` | rotary embeddings over n-axis token ids (FLUX's 16/56/56 split, any split) | `Rope::new(ids, axes, theta)`, `Rope::flux_ids`, `apply(x, heads)` |
| `flux::transformer` | `DoubleBlock` / `SingleBlock` (load from diffusers or BFL names, forward), `FluxTransformer`, `timestep_proj`, `ln_mod` | `FluxTransformer::load(path, quant)`, `forward(img, n_img, txt, n_txt, pooled, t, guidance, rope)` |
| `flux::t5` | T5 v1.1 encoder (relative position buckets, gated GELU), safetensors or GGUF | `T5Encoder::load(dir, tokenizer_dir, quant)`, `encode(text, len)` |
| `flux::weights` | linear layers from safetensors / GGUF at bf16, q8, q4 or any GGUF type, row splitting | `Loader { files, quant }`, `dense`, `split`, `rows`; `Dense::forward`, `forward_vec` |

**Agreement with diffusers** (`tools/ref_flux.py` runs diffusers 0.42 / transformers 5.22 stage by
stage on the same inputs and noise, `OXINFER_FLUX_DUMP=dir` writes oxinfer's stages; float32 on
both sides, oxinfer with `OXINFER_METAL_MMA=0` unless noted):

| Stage | rel L2 | |
|---|---|---|
| T5-XXL, 512 tokens (bf16 weights as stored) | 2.0e-5 | |
| CLIP-L pooled embedding | 1.7e-6 | |
| VAE encode (512x512 reference image) | 4.8e-5 | weights fp16 -> bf16 |
| VAE decode | 5.6e-7 | 97.5 dB |
| transformer, 2 double + 2 single blocks of the bf16 checkpoint, 2560 tokens | 2.9e-6 | `OXINFER_FLUX_LAYERS=2,2` vs the truncated diffusers model |
| transformer, 1 + 1 blocks of a Q4_0 GGUF, weights dequantized by gguf-py | 2.8e-6 | |
| whole transformer (19 + 38 blocks), Q4_0 GGUF, one step | 5.6e-6 | vs diffusers' GGUF loader, 2560 tokens |
| Kontext edit, 512x512, 8 steps, Q4_0 GGUF, CPU | latents 3.1e-3 | 55.1 dB vs diffusers f32 |
| FLUX.1 [schnell] Q4_0, 512x512, 4 steps | latents 9.4e-4 | 61.6 dB |
| same, Metal matrix units (half-precision operands, the default) | latents 5.2e-2 | 37.8 dB (half-precision attention too); the same image to the eye |
| Kontext edit, bf16, 28 steps, Metal default vs diffusers bf16 on MPS | | 43.4 dB |

T5 at `--text-quant q8` is 1.9e-2 from bf16; city96's Q8_0 T5 GGUF is 11% off, almost all of it
from its quantized token-embedding table (rows reach 231 in magnitude; the same weights in
transformers give the same 11%), so the T5 GGUF files are for memory, not fidelity.

**Text encoders on the GPU.** With matrix units (the default; `--no-text-device-passes`, the
`text_device_passes=0` load option, `OXINFER_T5_DEVICE_PASS=0` / `OXINFER_CLIP_DEVICE_PASS=0`, or
`--no-device-passes` turn it off) T5 and CLIP each run as one device plan per encode
(`src/metal_t5.rs`): the residual stream stays in f32 device rows for all 24 (12) blocks, the
projections are the transformer's matrix-unit GEMMs on scaled half inputs (64-token tiles at
these row counts: 69 -> 48 ms against 128-token ones), attention runs on f32 operands with T5's
relative-position bias (CLIP's causal mask) added to the scores in the kernel, and the RMS /
layer norms, the gated GELU and the residual adds are row kernels. Before, only the matmuls ran
on the GPU, one submission each, with the attention, norms and activations on the CPU. FLUX.1
[schnell] (256 T5 tokens), M5 Max, as the CLI reports it (the first encode of a process) and
warm (`OXINFER_FLUX_TRACE=N` encodes N times):

| | T5 first / warm | CLIP-L first / warm | text in the CLI |
|---|---|---|---|
| layer by layer (before) | 470-560 ms / 350-400 ms (2.35 s cold from disk) | 33-35 ms / 16-24 ms | 0.50 s |
| one device pass each | 85-104 ms / 48 ms | 11-15 ms / 2.6 ms | 0.10 s |
| mflux `-q 4` (T5 and CLIP at 4 bits, MLX) | | | 0.20 s first, 0.08-0.09 s next |

512 tokens (FLUX.1 [dev], Kontext): 95 ms warm. Accuracy, FLUX.1 [schnell] Q4_0, 1024x1024,
4 steps, same seed; "exact" is the layer-by-layer path with `OXINFER_METAL_MMA=0` (f32 matmuls;
2.0e-5 from transformers), the images are each run's with the exact encoders' embeddings fed to
the same default transformer:

| Encoders | T5 states vs exact | CLIP pooled vs exact | image vs the exact encoders' |
|---|---|---|---|
| layer by layer, half GEMM inputs (before) | 3.3e-3 | 2.4e-4 | 32.4 dB |
| one device pass each | 3.7e-3 | 3.6e-4 | 33.6 dB |

The two default paths are 2.3e-3 apart (33.9 dB between their images): the half-precision GEMM
inputs set both errors. Quantized T5 weights run on the same plan (any GGUF block format, or
`--text-quant q8|q4` at load) but are not faster here (the encode is compute-bound: 56-61 ms warm
against 48 ms for bf16) and they move the picture, so the default stays at the stored bf16:

| T5 weights | T5 states vs bf16 | image vs bf16 T5 (1024x1024, 4 steps) | T5 in memory |
|---|---|---|---|
| `--text-quant q8` | 5.3e-2 | 23.0 dB | 5.2 GB |
| `--text-quant q4` | 0.51 | 12.4 dB | 2.6 GB |
| city96 Q8_0 GGUF | 0.17 | 16.3 dB | 4.9 GB |
| city96 Q4_K_M GGUF | 0.48 | 12.8 dB | 2.8 GB |

All of these are clean pictures of the prompt: under 25 dB the composition moves (the dog's pose,
the door, the wreaths), not the quality. (The block-by-block path gives the same errors for q8 and
q4: 5.0e-2 and 0.51 from the exact states.) The same plans run SD 1.x / 2.x / XL's CLIP encoders
(see [Stable Diffusion](stable-diffusion.md)) and SD 3's T5.

**Speed and memory** on the M5 Max (18 cores, 128 GB, shared with other jobs: load average 12-27
during these runs, so take the numbers as upper bounds). Per denoising step, steady state (the
first step also uploads the weights); an edit at 1024x1024 has 8704 tokens per pass (512 text +
4096 noise + 4096 reference), 512x512 with `--no-auto-resize --max-area 262144` 2560:

| Transformer | Metal, 1024^2 | Metal, 512^2 | CPU, 1024^2 | CPU, 512^2 | peak footprint (1024^2, Metal) | max RSS |
|---|---|---|---|---|---|---|
| bf16 (mapped) | 9.4 s | 1.9 s | | 41 s | 12.7 GB | 15.6 GB |
| `--quant q8` | 12.4 s | | | | 31.5 GB | 52.7 GB |
| `--quant q4` | 10.7 s | | | | 22.3 GB | 50.5 GB |
| Q8_0 GGUF (`--text-quant q8`) | 10.9 s | | | | 18.2 GB | 24.4 GB |
| Q4_0 GGUF (`--text-quant q4`) | 13.8 s | 1.6 s | 208 s | 43 s | 15.6 GB | 23.1 GB |

A whole 28-step 1024^2 edit takes 4.5-6.5 minutes on Metal (text encoding 1-2 s, VAE encode
2 s, decode 3-4 s) and about 1.6 hours on the CPU alone; at 512^2 it is about a minute on Metal.
The peak footprint counts the process's own memory (quantized copies, activations, Metal
buffers), max RSS adds the mapped weight pages, which the OS can drop and re-read: bf16 and GGUF
weights are used in place from the mapped files, so a machine with less RAM than the weights
streams them from storage (slowly) instead of failing; `--quant q8|q4` makes in-memory copies
and reads the bf16 files once at load (mapped, so the RSS shows them; the footprint is what
stays). For small machines the GGUF files are the way: a Q4_0 transformer with a Q4_K_M T5
(`--text-encoder city96/t5-v1_1-xxl-encoder-gguf:Q4_K_M`) is 9.7 GB on disk, all of it mapped.
On Metal, every matmul runs on the GPU (M5's matrix units: half-precision operands) and
attention uses a fused kernel on the matrix units (`flash_attn128_mma`: 7.2 -> 3.6 s per 1024^2
step against the f32 kernel; since November 2026 with the scores and probabilities in each
SIMD-group's matrix registers over key blocks of 32, 1.7x the speed of the threadgroup-memory
version over 4608 tokens, see [Performance](performance.md): 1.83-1.97 -> 1.70-1.73 s per Q4_0
1024^2 step). `OXINFER_METAL_MMA=0` gives the f32 kernels (the exact rows of the
agreement table, 2-2.5x slower).

**Whole passes on the GPU** are on by default with Metal half GEMMs. Disable them with
`--no-device-passes`, the `device_passes=0` load option or `OXINFER_FLUX_DEVICE_PASS=0`.
M1–M4 use SIMD-group GEMMs with the f32 `flash_attn128` kernel. On M5 the matrix units
run both GEMMs and attention. The transformer
runs as one plan (`gpu::dit::FluxSession`, `src/metal_dit.rs`): the joint `[text; image]`
sequence stays in device buffers for all 57 blocks, encoded into ten command buffers per pass.
The layer norms and modulations, biases, QK RMS norms with the interleaved RoPE, GELU-tanh, the
single blocks' `[attention | MLP]` concatenation and the gated residuals are row kernels that
write the next GEMM's half-precision input directly; the per-block modulation vectors (78
matrix-vector products of `silu(temb)`) are one f32 submission. The arithmetic is that of the
per-operation path (same GEMMs and attention kernel), the row work now in f32 on the GPU instead
of f64 / f32 on the CPU: against a CPU-only run (`--device cpu`), FLUX.1 [schnell] Q4_0 at 512^2
is 38.0 dB per-operation and 37.9 dB with whole passes after one step, 34.2 and 34.0 dB after
four (the half-precision operands set that floor either way). The text tokens' count must be a
multiple of 128 (the usual T5 lengths are 256 and 512). Widened inputs from control LoRAs
take the per-operation path. Supported attention LoRAs run in the whole pass.
Some FLUX.1 Fill GGUFs store the image input and output projections in f32.
Metal can recover their bf16 form when every value round-trips exactly.

FLUX.1 [schnell] Q4_0 (city96 GGUF), 1024x1024, 4 steps, M5 Max, against
stable-diffusion.cpp (master 82c19c8, Metal, the same GGUF, T5 fp16, `ae.safetensors`) and mflux
0.24 (MLX 0.32.5, the bf16 checkpoint quantized to 4 bits at load):

| | per step (steady) | text encoders | VAE decode |
|---|---|---|---|
| oxinfer, per-operation (before) | 3.5-4.2 s | 0.6 s (2.6 s cold) | 2.4-2.9 s |
| oxinfer, whole passes | 1.9 s | 0.6 s | 2.4-2.9 s |
| oxinfer, whole passes, device VAE and text encoders | 1.9-2.4 s | 0.10 s | 0.42-0.58 s |
| stable-diffusion.cpp | 5.2 s | 4.9 s | 4.2 s |
| mflux, `-q 4` | 2.6-2.7 s | 0.1-0.2 s (T5 at 4 bits) | 0.5-0.7 s |

At 512x512 a step is 1.48 -> 0.61 s. Q8_0 / `-q 8`: oxinfer 4.97 -> ~2.5 s per step, mflux 3.8 s.
With the transformer in bf16 (the diffusers folder as stored), the GEMMs now take 128 x 64 output
tiles on the matrix units instead of 128 x 128 ones, which ran 25-30% slower there: 1.95 -> 1.7 s
per 1024^2 step of FLUX.1 [schnell], the same image bit for bit. The VAE encoder's half-precision
error (latents 1.3e-2 from the op-by-op encoder, an edit 52.8 dB) is explained in
[Stable Diffusion](stable-diffusion.md#image-generation) ("Why FLUX.1's encoder is further
off"): its mid-block attention is so peaked (scores up to 480) that it amplifies the rounding of
the layers before it. The only part of a pass that depends on the prompt alone is the text
tokens' input projection (`context_embedder`: 512 x 4096 -> 3072, 13 GFLOP, about 0.15 ms of a
1.7-1.9 s pass); the double blocks modulate the text stream with the timestep, so nothing else is
static across steps, and the projection stays in the pass.

### Whole passes on CUDA

December 2026. On an NVIDIA GPU the transformer runs through the same interface
(`gpu::dit::FluxSession`; `src/cuda_flux.rs`, kernels in `src/cuda_flux.cu`), FLUX.1's and
[Chroma](chroma.md)'s, with the same switches (`--no-device-passes`, `device_passes=0`,
`OXINFER_FLUX_DEVICE_PASS=0`). The joint `[text; image]` rows stay in float32 device buffers
for all 57 blocks; a pass uploads its latent tokens, text states, modulation vectors, rotary
tables and the layers' biases and norm weights (about 25 MB at 1024x1024) and downloads the
prediction. Before, each matmul and each attention was a round trip through host memory, and the
layer norms, QK norms, RoPE and GELU ran on the CPU. The weights are the layers' own device
copies in the format they are stored in (bf16, any GGUF block format with device kernels,
`--quant q8|q4`), uploaded during the first pass. Every product runs on the tensor cores
(float16 operands, float32 accumulation), in one of two forms (`--inputs`, the `inputs` load
option, `OXINFER_FLUX_INPUTS`):

- `split`, the default: every projection is the split GEMM the per-operation path already
  launched (`gemmi_K` of `src/inkling_cuda.cu`: the weights' values as stored, each float32
  input row as a pair of halves `hi + lo 2^-11`), and the attention (MiniMax-H3's flash kernel
  of `src/minimax_h3/cuda.cu`, which keeps no score matrix) takes its queries, keys,
  probabilities and values as pairs of halves: the CPU's results to float32 rounding.
- `half`: the language models' fast prompt GEMM (`gemmh_K` by stream-K: float16 rows against the
  weights' values rounded to float16) and single-half attention operands in blocks of 128
  queries: 2.2 times as fast.

What sits between the products is row kernels that write the next GEMM's input rows or the
attention's half planes directly: the layer norm with its modulation, the QK RMS norm with
RoPE, GELU, the single blocks' `[attention | MLP]` rows, the gated residuals with the biases.
Chroma's token mask is a rank-one bias on the flash kernel's scores (`FLASH_BIAS`). FLUX.1's
modulation vectors are one submission of float32 matrix-vector products, as on Metal; Chroma's
come from its approximator on the CPU (about 0.1 s a step).

Seconds per transformer pass on an RTX 5080 (16 GB, 2.3 GB of it in use by other processes)
beside a 64-core AVX-512 CPU, the machine shared with other jobs; text to image, the text
embeddings read from files, steady state as the device times it (`--profile`; the first pass
also uploads the weights, 0.5 to 3 s). Peak GPU memory is the process's by `nvidia-smi` over the
whole run, VAE decode included:

| Transformer | Size (tokens a pass) | per operation (before) | whole passes, `split` | whole passes, `half` | peak GPU memory | max RSS |
|---|---|---|---|---|---|---|
| FLUX.1 [dev] Q4_0 GGUF | 512x512 (1536) | 9.00 s | 0.64 s | 0.30 s | 8.8 GB (8.8 before) | 8.0 GB |
| | 1024x1024 (4608) | 26.7 s | 2.22 s | 1.01 s | 11.6 GB (11.9 before) | 9.9 GB |
| Chroma1-HD Q4_0 GGUF | 512x512 (1536) | 8.90 s | 0.64 s | 0.30 s | 6.9 GB (6.9 before) | 6.3 GB |
| | 1024x1024 (4608) | 26.6 s | 2.23 s | 1.02 s | 9.7 GB (10.0 before) | 8.3 GB |
| Chroma1-HD bf16, `--quant q8` | 512x512 (1536) | 8.88 s | 0.64 s | | 12.0 GB (12.0 before) | 42.0 GB |
| | 1024x1024 (4608) | 26.3 s | 2.22 s | 1.05 s | 13.7 GB (14.0 before) | 45.0 GB |

A FLUX.1 Kontext [dev] edit at 512x512 (`--quant q4`, 2560 tokens a pass, 4 steps, its own text
encoders) went from 14.6 to 1.26 s per pass as the CLI reports it, 82.6 to 23.8 s for the whole
run (loading and quantizing the 23.8 GB checkpoint included). A 40-step Chroma image at
1024x1024 (80 passes, the Q4_0 GGUF with `--text-quant q8`) takes 212 s where the per-operation path needs about 35
minutes (80 x 26.6 s, not run again): 5.8 s for the two prompts, 183 s of passes (2.29 s each with the approximator) and
16.4 s of VAE decode; 13.6 GB of GPU memory at its peak, 23.5 GB max RSS.

Agreement, 512x512, 4 steps, the same text embeddings in every run; the velocity is the first
step's (rel L2), the image the result of the 4 steps:

| Run | Reference | first-step velocity | image |
|---|---|---|---|
| FLUX.1 [dev] Q4_0, per operation (before) | CPU (`--device cpu`) | 1.4e-6 | 92.2 dB |
| FLUX.1 [dev] Q4_0, whole passes, `split` | CPU | 4.2e-6 | 91.2 dB |
| FLUX.1 [dev] Q4_0, whole passes, `half` | CPU | 3.4e-4 | 48.3 dB |
| Chroma Q4_0, per operation (before); prompt / negative prompt | CPU | 1.5e-6 / 1.0e-6 | 58.4 dB |
| Chroma Q4_0, whole passes, `split` | CPU | 4.2e-6 / 1.3e-6 | 59.0 dB |
| Chroma Q4_0, whole passes, `half` | CPU | 5.9e-4 / 2.8e-4 | 40.9 dB |
| Chroma `--quant q8`, whole passes, `split` / `half` | CPU, `--quant q8` | 1.0e-5 / 1.4e-6; 1.3e-3 / 4.3e-4 | 51.4 dB; 37.8 dB |
| Chroma Q4_0, whole passes, `split` / `half` | diffusers 0.35 float32 (its GGUF loader, PyTorch 2.9, CPU), same noise | 7.0e-6 / 2.9e-6; 1.4e-3 / 6.2e-4 | |
| Kontext `--quant q4` edit, whole passes, `split` | per operation on CUDA | 2.0e-5 | 88.7 dB |

At 1024x1024 the `split` pass of FLUX.1 [dev] is 2.0e-6 from the per-operation one at the first
step, and `half` 4.9e-4 from `split` (52.2 dB after 4 steps; Chroma: 6.8e-4 / 5.1e-4, 57.4 dB
after 2). Chroma's later steps and images agree less than FLUX.1's on every path because that
network amplifies rounding once the latents carry an image (see
[Chroma](chroma.md#agreement-with-diffusers)); the fourth step's velocity from the device's own
latents is 2.2e-4 / 9.4e-4 from diffusers' (the CPU path with the bf16 checkpoint: 1.7e-4 /
2.2e-3). A small
random network (2 double + 2 single blocks, 130 tokens, bf16 weights) is checked against the
definitions in float64 by `cuda::flux::tests::passes_match_definition`: `split` 1.2e-6, `half`
3.1e-4, with and without a mask.

Where a pass's time goes (Chroma Q4_0, 1024x1024, `--profile`: each stage then waits for the
device):

| Stage | `split` | `half` |
|---|---|---|
| projections (GEMM) | 1539 ms | 702 ms |
| attention | 593 to 615 ms | 245 ms |
| QK norm + RoPE planes, value planes | 23 ms | 18 ms |
| layer norm + modulation | 10 ms | 7 ms |
| GELU, attention rows as GEMM inputs | 36 ms | 26 ms |
| gated residuals, biases | 13 ms | 13 ms |
| upload / download | 1.5 / 0.2 ms | 1.5 / 0.2 ms |
| a pass | 2.23 s | 1.02 s |

A pass at 4608 tokens is 59.5 TFLOP of projections (12 x 3072^2 multiply-adds per token and
block) and 14.9 TFLOP of attention products. This card's tensor cores give 118 TFLOP/s on
float16 products summed in float32 in place (a register-only loop, see
[platforms](platforms.md#the-int8-prefill-gemm)): 0.63 s for such a pass with one product per
operand pair, and 1.39 s with `split`'s two products per projection and three per attention
product. Measured: `half` 1.02 s (the GEMM at 85 TFLOP/s, the attention at 61), `split` 2.23 s
(77 and 75 TFLOP/s of products): 62% of that ceiling either way, and 93 to 96% of a pass is the
two product kernels. Guidance passes are not batched: the GEMM runs at the same 83 to 85 TFLOP/s on
1536 rows as on 4608, so two sequences in one launch would save only the 1.5 ms of uploads.

The per-operation path still runs what the plan declines, after one line saying why
(`[flux: no whole passes on cuda ...]` or `[flux cuda: no whole-pass plan (...)]`): a layer
without a device copy (the checkpoint does not fit the card: Chroma's 17.8 GB and Kontext's
23.8 GB of bf16 on 16 GB, where `--quant q8|q4` or a GGUF quant fit; or a weight format without
device kernels), unsupported LoRA side paths, an activation of 32768 or more (the halves' range), no device
memory left for the activations (about 1.1 GB at 4608 tokens with `split`, allocated after the
weights); and without a line: `--no-device-passes`, `gpu::set_exact`, `OXINFER_GPU_CHECK=1`
(which compares each device operation with the CPU's), control LoRAs' widened inputs and text
lengths that are not a multiple of 128 (Redux image prompts), as on Metal. `OXINFER_FLUX_DUMP`'s activations after
the first double block and after the last block are the per-operation path's: whole passes
write the velocities only.

Not done, in the order the profile suggests: a stream-K tile for the split GEMM (`gemmi_K`
still takes 64 x 64 tiles, the fast GEMM 256 x 128 by stream-K) and 128-query blocks for the
split attention; streaming the layers that do not fit (a bf16 checkpoint on a 16 GB card falls
back as a whole); a T5 device pass ([below](#around-the-passes-on-cuda)); batches of sequences.
Measured on this one card only: other NVIDIA GPUs, Windows and the static Linux build were not
run (the kernels are compiled by NVRTC at first use and cached like the other CUDA modules, with
no build-time dependency).

### Around the passes on CUDA

December 2026, the same RTX 5080 (16 GB, 2.3 GB of it in use by the desktop), the machine
shared with other jobs. The times above are the transformer's with the text states read from
files. A whole run from the command line, with its own text encoders and VAE, was slower than
their sum, for three reasons that are now fixed:

- **T5's weights stayed on the card.** With a bf16 T5 (9.3 GB, the default beside a GGUF
  transformer) the pipeline lets T5's weights only visit the device, so that the transformer
  has the memory. But the encode first asked for T5's whole-pass plan, which took a device copy
  of every layer before finding that CUDA has no such plan, and nothing freed them: the card
  was full before the transformer's first layer, the whole passes were declined (`[flux: no
  whole passes on cuda ...]`) and most of the transformer ran on the CPU. The plan is now asked
  for first, and never with weights that only visit. (Chroma's masked encode never asked, and
  `--text-quant q8|q4` or text states from files hid it, which is how the numbers above were
  made.)
- **The VAE went through host memory at every layer.** `AutoencoderKL` (FLUX.1's, SD 3's,
  Stable Diffusion's) now decodes and encodes with its activations kept on the device
  (`src/sd/vae/dev.rs` over `src/cuda_vae.rs`, the engine of [Qwen-Image's
  VAE](qwen-image.md)): the convolutions on the tensor cores (kernels as float16, exact for
  bf16-rounded weights, the activations as pairs of halves), the group norms with float64
  statistics, the ResNets' shortcut projections and the mid block's four attention projections
  as 1x1 convolutions; only the mid block's attention product is the host's. Buffers that are
  no longer read go back to the device when an allocation fails, and the transformer's pass
  buffers are released before the decode. `OXINFER_SD_VAE_GPU=0` keeps the per-layer path.
- **Two prompts were two encodes.** Chroma's prompt and negative prompt (and SD 3's) go through
  T5 together: every layer's matmul covers both, so the weights visit the device once.

`oxinfer --model city96/FLUX.1-dev-gguf:Q4_0 --device cuda -p "a photograph of a golden
retriever on a farmhouse porch" --size 1024x1024 --steps 8 --seed 42` (text to image, its own
T5 and CLIP; the weights in the page cache), and the same prompt with
`--model silveroxides/Chroma1-HD-GGUF:Q4_0 --negative "blurry, low quality" --steps 3`
(6 passes), as the CLI reports the stages:

| | load | text | denoise (per pass) | VAE decode | wall | peak GPU memory (all processes) |
|---|---|---|---|---|---|---|
| FLUX.1 [dev] Q4_0, 1024x1024, 8 steps, before | 1.8 s | 5.25 s | 351.4 s (43.9 s) | 25.9 s | 398.3 s | 15.6 GB |
| after | 2.9 s | 4.81 s | 19.5 s (2.44 s) | 0.93 s | 29.5 s | 10.6 GB |
| Chroma1-HD Q4_0, 1024x1024, 3 guided steps, before | 1.1 s | 8.01 s | 14.82 s (2.47 s) | 6.50 s | 31.8 s | 11.6 GB |
| after | 1.1 s | 7.55 s | 14.64 s (2.44 s) | 0.90 s | 25.4 s | 8.9 GB |

A FLUX.1 Kontext [dev] edit with a reference kept at 1024x1024 (`--model
unsloth/FLUX.1-Kontext-dev --quant q4 --init-image dog.png --no-auto-resize --max-area 262144
--size 512x512 --steps 4 --guidance 2.5`: 512 text + 1024 noise + 4096 reference tokens a pass)
went from 207.0 s to 32.7 s of wall time: the VAE encode from 4.36 to 0.73 s, the decode from
7.10 to 0.22 s, and the passes from 46.7 to 2.99 s each, because the old VAE path's staging
buffers had left the plan without its 1.2 GB of activations (`[flux cuda: no whole-pass plan (no
device memory for the activations of 5632 tokens (1223 MB)) ...]`); text 2.98 and 3.06 s (T5 at
q4, resident), loading and quantizing the 23.8 GB checkpoint 4.4 and 15.0 s (the page cache's
state, not the code). The two images differ by at most 1 of 255 (79.1 dB).

The images before and after differ by at most 1 of 255 in any value (72.0 dB for FLUX.1, where
the transformer left the CPU; 91.5 dB for Chroma, where only the VAE and the text batch
changed). `sd::vae::dev::tests::stacks_match_host` checks the device's decoder and encoder
against the host's on a tiny VAE (2.3e-6 and 1.2e-6 at most), `flux::t5::tests::batch_matches_single`
the batch against single encodes.

What is left of a FLUX.1 run outside the passes is T5: 3.3 to 4.8 s for one prompt (3.3 s
warm, `OXINFER_FLUX_TRACE=3`). Its weights visit the device layer by layer, each matmul's
result comes back through host memory, and the attention with its relative-position bias, the
norms and the gated GELU run on the CPU: of a warm encode, about 1.1 s is inside the device's
matmul calls (0.09 s copying in, 0.26 s of kernels, 0.75 s copying out: a third of the run's
device statistics over three encodes, CLIP's and the modulations' small parts included) and the
other 2.2 s are the uploads of the 9.3 GB of weights and the CPU's part, which were not
separated. On the CPU alone
(`--device cpu`) an encode takes 2.8 to 2.9 s warm, so the device gains nothing there. CUDA has
no T5 device pass (Metal's is described under "Text encoders on the GPU" above); it was not
written in this round.
The first pass also uploads the transformer's 6.8 GB: a pass takes 2.21 s on the device
(`--profile`), and the 2.44 s the CLI reports over 8 passes include that upload and the
modulation vectors.

**Sample edits** (FLUX.1 Kontext [dev] Q8_0, guidance 2.5, 28 steps, 1168x880 from 1024x768 inputs
that FLUX.1 [schnell] generated): "Put a red knitted hat on the dog" keeps the dog, porch and
lighting and adds a knitted beanie with a pom-pom; "Make it night time, with the porch lamps lit"
darkens the scene with both wall lamps glowing; 'Change the text on the sign from "FRESH BREAD" to
"OXINFER CAFE"' rewrites the carved shop sign in the same typeface and wood, leaving the rest of the
storefront unchanged; "Turn this photo into a watercolor painting" restyles the whole picture.

**More FLUX.1 modes.** `Pipeline::render(prompt, &Inputs, &Options, progress)` runs all of them
(`Inputs { references, init, mask, control, image_prompts }`; `generate` and `edit` are shortcuts),
and the CLI picks the mode from the flags and the transformer's input width:

```sh
# several reference images for Kontext ("the woman from the first image wearing the hat from the second")
./target/release/oxinfer --model QuantStack/FLUX.1-Kontext-dev-GGUF:Q4_0 --init-image woman.png \
    --init-image hat.png -p "The woman wears the hat" -o out.png
# a LoRA (here a few-step one: 8 steps instead of 28) on a GGUF transformer
./target/release/oxinfer --model city96/FLUX.1-dev-gguf:Q4_0 --steps 8 \
    --lora alimama-creative/FLUX.1-Turbo-Alpha/diffusion_pytorch_model.safetensors -p "a red fox in the snow" -o fox.png
# image to image (FluxImg2ImgPipeline) and inpainting by mask blending (FluxInpaintPipeline)
./target/release/oxinfer --model city96/FLUX.1-dev-gguf:Q4_0 --init-image photo.png --strength 0.6 -p "an oil painting" -o oil.png
./target/release/oxinfer --model city96/FLUX.1-dev-gguf:Q4_0 --init-image photo.png --mask mask.png --strength 0.85 -p "a red sofa" -o sofa.png
# FLUX.1 Fill (a 384-channel transformer: FluxFillPipeline; guidance 30 is BFL's setting)
./target/release/oxinfer --model flux1-fill-dev-Q4_0.gguf --init-image photo.png --mask mask.png --guidance 30 -p "a red sofa" -o sofa.png
# FLUX.1 Canny / Depth: BFL's control LoRA on FLUX.1 [dev] (or a 128-channel Canny / Depth transformer)
./target/release/oxinfer --model city96/FLUX.1-dev-gguf:Q4_0 --lora flux1-canny-dev-lora.safetensors \
    --control-image edges.png --guidance 30 -p "a glass house in a forest" -o house.png
# FLUX.1 Redux: an image as the prompt (variations; -p adds text)
./target/release/oxinfer --model city96/FLUX.1-dev-gguf:Q4_0 --redux Runware/FLUX.1-Redux-dev --image-prompt photo.png -p "" -o variation.png
# BFL single-file checkpoints: the transformer and the autoencoder
./target/release/oxinfer --model flux1-dev.safetensors --vae ae.safetensors -p "a red fox in the snow" -o fox.png
```

| Flag | Meaning |
|---|---|
| `--init-image FILE` (repeated) | Kontext: several references. Each is VAE-encoded on its own (resized to its own preferred resolution) and appended as its own token sequence |
| `--ref-layout offset\|index\|diffusers` | where the references' tokens sit (RoPE ids `[index, row, column]`; one reference is `[1, y, x]` in all three). `offset` (default; ComfyUI's default for FLUX Kontext): index 1 for all, each reference beside or below the previous ones, whichever keeps the canvas more square. `index` (ComfyUI's `index` method): reference i at index i + 1, all at the origin. `diffusers`: the ids of diffusers' community `pipeline_flux_kontext_multiple_images.py` (every reference resized to the first one's size, index 1, reference i shifted by i x the grid height along the columns). BFL's own code and diffusers' `FluxKontextPipeline` take one image only |
| `--strength F` | `--init-image` becomes the start of an image-to-image run instead of a Kontext reference: the image is noised to step `int(steps * (1 - F))` of the schedule and denoised from there (default 0.6 as diffusers; 1 for Fill) |
| `--mask FILE` | inpaint `--init-image`: white is repainted (resized like the image, luma thresholded at 50%). FLUX.1 Fill reads the masked image's latents and the mask as 320 more input channels per token; any other FLUX.1 blends in latent space as diffusers' `FluxInpaintPipeline` (after each step the kept region is reset to the image at that step's noise level, mask sampled per latent pixel) |
| `--control-image FILE` | the edge / depth map (as an image; computing Canny edges or depth is up to you) for FLUX.1 Canny / Depth: its latents ride along every noise token (128 input channels) |
| `--image-prompt FILE`, `--redux SPEC`, `--image-prompt-scale F` | FLUX.1 Redux: the image through SigLIP so400m/14 at 384 px and the Redux projector into 729 tokens appended to the T5 tokens (repeatable); the scale multiplies them |
| `--lora FILE[:SCALE]` | LoRA files on the transformer (repeatable; a local file or `org/name/file.safetensors`) |
| `--vae SPEC` | the autoencoder from BFL's `ae.safetensors` (or a diffusers `vae` folder) |

**LoRAs** add two small matrix products to each targeted projection,
`y = W x + scale * alpha / rank * up (down x)`. The base matrix `W` keeps its stored format
(mapped bf16, any GGUF block format, q8 / q4). This avoids requantization, which can erase
small updates, and saves a full copy of the transformer.

CUDA and Metal can keep both products on the device in a whole FLUX.1 pass. This covers the
QKV and output projections of double and single blocks, including all four [HunyuanWorld-1.0](hunyuan-world.md)
adapters. The factors must be exactly representable in bf16 after applying the scale. The
products use the same input precision as the base projection. The per-operation path adds the
update in f32 on the CPU and remains available for other adapter shapes and precisions.

Supported key layouts include diffusers / PEFT (`transformer.<module>.lora_A.weight`,
alpha from the `lora_adapter_metadata` header), kohya / ai-toolkit (`lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight`
with `.alpha`, `lora_transformer_*`), BFL / ComfyUI (`[diffusion_model.]double_blocks.0.img_attn.qkv.lora_A.weight`,
with `lora_B.bias` and the QK-norm scales of BFL's control LoRAs, whose `img_in` update widens the
input to 128 channels) and XLabs (`double_blocks.0.processor.qkv_lora1.down.weight`). Modules on
BFL's fused matrices (`qkv`, `linear1`, the final modulation) are split by rows over the layers
oxinfer keeps. A key that is not a low-rank pair (DoRA, LoKr, LoHa) or a module that matches no
layer is an error; text-encoder modules (`lora_te1_*`, `text_encoder.*`) are not applied and the
load line says how many there were (`[lora FILE x1: 504 modules applied, rank 64]`). Few-step
LoRAs keep the model's scheduler; give `--steps` yourself.

To compare a HunyuanWorld adapter on CUDA or Metal with the CPU, run this test
from the checkout with local paths to the matching FLUX transformer and adapter.

```sh
OXINFER_FLUX_MODEL=/models/flux1-fill-dev-Q4_0.gguf \
OXINFER_WORLD_ADAPTER=/models/HunyuanWorld-PanoDiT-Image/lora.safetensors \
cargo test --profile ci --no-default-features --features gpu --lib -- \
    --ignored world_device_pass --nocapture
```

The test requires a whole device pass and checks the prediction against the CPU on the
same 15 synthetic image tokens and 128 text rows. It uses zero text embeddings by default.
To supply cached embeddings, set `OXINFER_FLUX_DUMP` to a folder containing `t5_in.bin`
(128 × 4096) and `pooled_in.bin` (768), both little-endian f32. Add
`OXINFER_FLUX_LAYERS=1,1` to run only the first double and single blocks.

With the zero embeddings above, FLUX.1 Fill Q4_0 and PanoDiT-Image, the prediction
after all 57 blocks differed from the CPU by 7.8e-6 relative L2 on an RTX 5080
(split inputs) and 7.4e-4 on an M3 Ultra.

**Single files.** `--model` (or `--transformer`) takes a BFL-layout safetensors file
(`flux1-dev.safetensors`, `flux1-kontext-dev.safetensors`, also with ComfyUI's
`model.diffusion_model.` prefix; bf16 / fp16 / f32, not fp8) the way it takes a GGUF: names are
remapped to the same layers (fused `qkv` / `linear1` split by rows, zero-copy), the configuration
comes from the tensor shapes, the other parts from `--base`. `--vae ae.safetensors` loads the
autoencoder from BFL's layout.

Measured against diffusers 0.42 with `tools/ref_flux_ext.py` (it runs both sides on the same
noise). On a tiny random-weight pipeline from `tools/flux_tiny.py` (2 + 2 blocks, the real
tokenizers; float32 on both sides, CPU), end to end:

| Check (`--mode all`) | final latents, rel L2 | image |
|---|---|---|
| image to image (strength 0.6 of 6 steps; 0.35 of 10 with a resize) vs `FluxImg2ImgPipeline` | 2.3e-6, 2.8e-6 | 86.9, 84.6 dB |
| inpainting (strength 0.8; 1.0) vs `FluxInpaintPipeline` | 2.2e-6, 1.9e-6 | 86.9, 84.3 dB |
| Fill (384 channels; strength 1 and 0.7) vs `FluxFillPipeline` | 2.7e-6, 2.7e-6 | 85.3, 85.6 dB |
| control (128 channels) vs `FluxControlPipeline` | 1.7e-6 | 88.9 dB |
| 3 Kontext references, `offset` / `index` / `diffusers` ids vs a diffusers Kontext loop over ComfyUI's / the community pipeline's ids | 1.6e-6, 1.6e-6, 1.5e-6 | 87.0, 87.0, 86.5 dB |
| LoRA, PEFT keys, vs `load_lora_weights` | 3.3e-6 | 84.3 dB |
| LoRA, kohya keys (fused `qkv` / `linear1`, per-module alpha); XLabs keys; PEFT x0.7 + kohya x-0.5 | 2.3e-6, 2.2e-6, 2.3e-6 | 89.0, 85.2, 85.6 dB |
| BFL control LoRA (`lora_B.bias`, norm scales, 128-channel `img_in`) on a 64-channel model vs `FluxControlPipeline` | 3.6e-6 | 83.9 dB |
| BFL single-file transformer + `ae.safetensors` vs the diffusers folder (and with the kohya LoRA) | 1.9e-6 (2.3e-6) | 88.2 dB (89.0) |
| Redux (tiny SigLIP + projector) vs `FluxPriorReduxPipeline` | 1.9e-6, tokens 6.4e-7 | 84.6 dB |

diffusers' converters for kohya / XLabs / BFL LoRA keys and for single files assume FLUX.1's
3072-wide layers and cannot read a tiny model, so for those rows the reference merges
`W + scale * alpha / rank * up @ down` into the BFL-layout weights in Python and runs the diffusers
pipeline on the result; where diffusers samples the VAE posterior the reference takes its mode,
as oxinfer does. On real weights (FLUX.1 [dev] Q4_0 GGUF, one transformer call at 256x256 against
diffusers' GGUF loader with `load_lora_weights`, on oxinfer's own text embeddings; f32, CPU):

| Check (`--mode step`, `--mode redux-tokens`) | rel L2 |
|---|---|
| alimama-creative/FLUX.1-Turbo-Alpha (PEFT keys, 504 modules, rank 64); the LoRA itself moves the prediction by 0.20 | 2.7e-6 |
| XLabs-AI/flux-RealismLora (XLabs keys, 76 modules, rank 16); moves the prediction by 0.12 | 3.8e-6 |
| BFL's flux1-canny-dev-lora (control LoRA, 314 low-rank modules of rank 64-128 with biases + 152 norm scales), 256x192 with a control image, vs `FluxControlPipeline`'s loader with `--fix-norm-out` | 1.7e-6 |
| the same against diffusers 0.42 as it is | 3.9e-2 |
| Redux tokens (SigLIP so400m + projector of FLUX.1-Redux-dev, bf16 weights) vs transformers | 9.2e-6 |

The last row is diffusers: its converter for BFL control LoRAs swaps the (shift, scale) halves of
`final_layer.adaLN_modulation.1`'s `lora_A` rows as well as `lora_B`'s, but `lora_A`'s rows are
rank components, not output channels, so the product changes; `--fix-norm-out` swaps them back in
the reference (with only that change the two agree, also on 1 + 1 blocks in f32: 1.8e-6). oxinfer
applies the update as BFL's own code does.

FLUX.1 Fill dev Q4_0 was exercised with real weights for [HunyuanWorld photo outpainting
and scene and sky completion](hunyuan-world.md#local-checks). The 128-channel Canny / Depth
transformers have only been checked with tiny models. Other gaps include BFL's 24 GB
single files (the same tensors as the GGUF files, which load through the same BFL-layout
path), end-to-end generations with the few-step LoRAs above and picture quality for
multi-reference Kontext on the real model. Redux' SigLIP resize
is Pillow's bicubic (transformers' PIL processor; its torchvision processor antialiases
differently).

Not supported: IP-Adapter (XLabs, InstantX), ControlNets, DoRA / LoKr / LoHa LoRAs and LoRAs on
the text encoders, fp8 single-file checkpoints, masks or `--strength` together with Kontext
references (diffusers' `FluxKontextInpaintPipeline`), the C API and server for the modes above
other than LoRA / VAE loading and `strength` (use the library's `Pipeline::render`), and the
browser build (the weights exceed its 4 GB).
