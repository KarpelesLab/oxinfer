# Stable Diffusion: image generation and editing

## Image generation

A diffusers folder (one with `model_index.json`) switches oxinfer to text-to-image with Stable
Diffusion 1.x / 2.x, which includes SD 1.5, SD 2.1 and the one-step SD-Turbo, and with Stable
Diffusion XL (see [below](#stable-diffusion-xl)) (`src/sd/`):

```sh
./target/release/oxinfer --model models/sd-turbo -p "a red fox in a snowy forest" -o fox.png
./target/release/oxinfer --model models/sd-v1-5 -p "a watercolor lighthouse" --negative "blurry" \
    --steps 25 --guidance 7.5 --sampler euler_a --size 512x512 --seed 7 -o lighthouse.png
```

With `--init-image FILE` the same models edit an image instead (image-to-image, inpainting with
`--mask`, instruction edits with InstructPix2Pix): see [Editing images](#editing-images).

Turbo models (recognised by name) default to 1 step without guidance, others to 25 Euler-ancestral
steps at guidance 7.5. The CLIP tokenizer and text encoder, the UNet (ResNets, spatial transformers
with GEGLU, skip connections), the VAE and the [samplers](sd-samplers.md) run locally.
Choose `dpmpp_2m` (DPMS / DPM++), `dpmpp_2m_karras`, `unipc`, `ddim`,
`kdpm2` or `dpmpp_2m_sde_karras` (Spot's DPM++ 2M SDE Karras) for generation
or editing. KDPM2 evaluates the UNet twice per step except at the end.
Activations are channels-last. Large convolutions can read pixels directly on
the CPU and GPU. Other CPU convolutions unfold neighborhoods into bounded
chunks for the same matrix multiplication kernels as the language models.
The loader accepts fp16, bf16 and fp32 weights and normally stores them in bf16.

`tools/ref_sd.py` runs diffusers on the same noise and compares every stage (`OXINFER_SD_DUMP=dir`).
With the weights rounded to bf16 on both sides the outputs agree to about 1e-6 (79 dB PSNR on
the SD-Turbo image, 75 dB on SD 1.5 after 4 guided steps), so the only difference from the fp32
reference is the bf16 weight storage (47 dB).

512x512 on the M5 Max:

| | Text | UNet pass | VAE decode | SD-Turbo image | SD 1.5, 25 steps + guidance |
|---|---|---|---|---|---|
| CPU only (18 threads) | 0.08 s | 0.91 s | 2.87 s | 3.9 s | |
| Metal, op by op (`gpu_pass=0`) | 0.08 s | 0.37 s | 0.66 s | 1.1 s | 16 s |
| Metal, whole passes (default) | 0.07 s | 0.05 s (batch of 2: 0.10 s) | 0.10 s | 0.3 s | 2.8 s |
| Metal, + CLIP as one device pass (default) | 0.01 s | | | | |
| Browser (Chrome, WebGPU, one CPU thread) | 0.2 s | 1.1 s | 1.9 s | 3.2 s | |

**SD-Turbo on CPU.** Large 3×3 convolutions on AVX2 with FMA, AVX-512 and
NEON keep a few input rows per worker. They can also read the original
pixels during 2× nearest-neighbor upsampling. A 512×512 frame with 256
channels would otherwise require a separate 256 MiB buffer. Large 1×1
projections with small weight matrices can read the input directly too.
CLIP and the UNet share the input preparation for attention projections.

These measurements used the float32 SD-Turbo checkpoint, the `ci` build
profile, and `--no-default-features`. Times exclude model loading. The VAE
rows compare the original unfold path with direct convolution and the
updated group normalization. They give medians of three runs on a fixed
latent (`sd::ops::Rng` seeded with 2027, normal samples scaled by 0.5).
The encoder takes the decoder's RGB output. The Threadripper was shared
with other jobs.

| CPU | Workers | 256×256 operation | Before | After |
|---|---:|---|---:|---:|
| Threadripper 9970X | 16 | VAE decode | 1,997 ms | 426 ms |
| Threadripper 9970X | 16 | VAE encode | 996 ms | 227 ms |
| M3 Ultra | 8 | VAE decode | 1,153 ms | 781 ms |
| M3 Ultra | 8 | VAE encode | 540 ms | 354 ms |

On the M3 Ultra, a further change to read upsampled pixels on demand
and reuse frames for normalization reduced peak resident memory from
1.77 to 1.54 GB in a 512×512 decode followed by an encode. In a separate
comparison, grouping projections and processing activations and layer
normalization in parallel reduced median CLIP time from 106 to 71 ms
over 15 different prompts of 77 tokens including padding. The float32
output hashes matched before and after each change on the same machine.

**Whole passes on Metal.** On a GPU with matrix units (M5, A19), the CLIP text encoders, every
UNet pass and the VAE decode run as one device plan (`src/gpu_unet.rs`, `src/metal_unet.rs`): the model describes the
pass as a graph of convolutions, concatenations and transformer blocks, the activations stay in
device buffers between ops and between steps, and the guidance branches of a step run as one batch
(both CFG passes in one, InstructPix2Pix's three in one). Activations are f32 in a padded
channels-last layout (each image with a border of zero pixels), so a 3x3 convolution is nine
shifted GEMMs accumulated into the same tile on the matrix units (`matmul2d`, half inputs, bf16
weights, f32 sums), with the group norm and SiLU applied while the half inputs are written;
strided convolutions and narrow inputs (the 4 latent channels) go through an unfolded copy.
The GEMM tiles are 128 rows x 64 outputs (64 x 64 where 128-row tiles would leave the GPU's
cores with fewer than 128 threadgroups). Attention is a fused flash kernel over heads padded to a
multiple of 16 (48 for SD 1.5's 40, 64, 80, 128, 160; a VAE's single head of 512 in value chunks
of 128) in which each SIMD-group owns 16 or 32 queries and keeps the scores, their exponentials,
the probabilities (fed straight back as the left operand of the second product) and the output
in its matrix-unit registers, with the row maxima and sums in row-reduction tensors; an online
softmax in base 2 whose running row maximum moves only when a block's scores pass it by more
than 5 (in log2 units), so most key blocks skip rescaling the output; the probabilities, at most
2^5, go to half scaled by 2^10, so that the thousands of tiny ones of a long row keep their
precision. The feed-forward's first GEMM computes the value and gate outputs of a tile side by
side and stores the GEGLU's half product directly. The text's cross-attention keys and values depend on the prompt
only: the first pass of a generation computes them into buffers the session keeps, the other
steps read them (the session compares the half-precision contexts of the batch with the ones
they were computed from, so a new prompt recomputes them); the op-by-op path below keeps them
per prompt in the UNet the same way (`Unet::clear_text_cache` frees them; the pipeline does at
the end of each generation). Both give the same output bit for bit. Layer norms, GEGLU, residual adds, skip concatenation and 2x
upsampling are fused into row kernels or the GEMMs' stores. Inputs without a norm are scaled by
a power of two when their largest magnitude passes half's range (the SDXL VAE's activations
do), and the products scaled back. `gpu_pass=0` (`Pipeline::set_gpu_pass(false)`, the
C API's and the server's load option, or `OXINFER_SD_GPU_PASS=0`) keeps the op-by-op path below
(`OXINFER_CLIP_DEVICE_PASS=0` only for the text encoders);
`OXINFER_GPU_CHECK=1` and exact mode (`OXINFER_METAL_MMA=0`) use it too. FLUX.1's VAE decoder is
the same code, so it takes the same plan: 1024x1024 FLUX.1-schnell decodes in 0.57 s instead of 2.9 s
(66.9 dB against the op-by-op decode of the same latents; mflux, on MLX, takes 0.5-0.7 s). The
VAE encoders (SD's for image-to-image and inpainting, FLUX's for its edits) run the same way:
SD 1.5 at 512x512 0.44 -> 0.10 s (posterior mean 6.6e-4 from the op-by-op one, the image after
10 img2img steps 58.3 dB), FLUX.1 at 1024x1024 1.75 -> 0.28-0.34 s (latents 1.3e-2 apart, the
image after a 2-step edit 52.8 dB; SD's encoder on the same 1024x1024 picture 3.5e-3).

The text encoders' plan (`src/metal_t5.rs`, shared with FLUX.1's T5 and CLIP) keeps the residual
stream in f32 on the device, runs the projections on the matrix-unit GEMMs (scaled half inputs)
and the causal attention on f32 operands: SD 1.5's text context 0.07 -> 0.01 s (3.9e-4 from the
layer-by-layer encoder, the 20-step image 56.4 dB), SD-Turbo's OpenCLIP-H 0.10 -> 0.02 s (6.7e-4,
58.6 dB), SDXL-Turbo's two encoders 0.19 -> 0.05 s (context 1.2e-4, pooled 2.4e-4, image 51.5 dB).

On earlier Apple GPUs (M1–M4), the same CLIP and T5 plans use SIMD-group matrices.
They keep 64-wide attention heads in f32 and apply CLIP's causal mask or T5's
relative-position bias while computing attention. On an M3 Ultra, SD-Turbo's
77-token CLIP pass took 10–11 ms warm across three prompts, down from 95–106 ms
layer by layer. The relative RMS difference in the text context was 0.00060–0.00077.
Use `OXINFER_CLIP_DEVICE_PASS=0` or `OXINFER_T5_DEVICE_PASS=0` to disable one plan.

The UNet and VAE also run whole passes on the SIMD-group kernels
(`src/metal_unet_sg.metal`). Each threadgroup handles a 64 × 64 convolution tile
or 32 attention queries. The projections, activation buffers and cached
cross-attention keys and values use the same layouts as the matrix-unit path.
The same `gpu_pass=0` and `OXINFER_SD_GPU_PASS=0` controls apply.

With SD-Turbo VAE weights on an M3 Ultra, a warm 512 × 512 decode of a fixed
synthetic latent took 212 ms, down from 702 ms op by op. The two outputs
agreed to 77.5 dB PSNR before conversion to bytes. Encoding a synthetic
512 × 512 RGB image took 107–108 ms, down from 465–478 ms, with a relative
RMS difference of 0.00032 in the latent means.

**Why FLUX.1's encoder is further off.** Against the encoder in float32 on the CPU (1024x1024,
the same picture), stage by stage (both paths stopped after each down block and around the middle
block in a debugging build; relative L2 of the activations):

| After | down 0 | down 1 | down 2 | down 3 | mid ResNet 1 | mid attention | mid ResNet 2 | latent means |
|---|---|---|---|---|---|---|---|---|
| FLUX.1 VAE | 1.2e-3 | 2.5e-3 | 1.6e-3 | 1.4e-3 | 2.9e-3 | 4.6e-3 | 5.1e-3 | 9.3e-3 |
| SD 1.5 VAE | | | | | | | | 2.4e-3 |

Nothing in the plan is wrong: each op's own error is that of rounding its GEMM inputs to half.
The middle block's attention run in float64 on the plan's own input reproduces the plan's output
to 1.6e-5, and its conv_out with half inputs adds 6e-5. What grows is the error coming in. The
down blocks' half inputs leave 2.9e-3 by the middle block. Its single-head attention over the
16384 latent pixels then amplifies that input error to 4.6e-3. That attention is extremely peaked
in FLUX.1's VAE: scores reach 480 (the row maximum sits 26 above the median on average), against
58 in SD 1.5's. The output norm and convolution amplify it again in the 16 mean channels, which
are small next to the log-variance ones (moments overall 2.0e-3, means 9.3e-3; against the
op-by-op Metal path, itself rounded to half, the 1.3e-2 above). Running these GEMMs at f32
precision (hi / lo half pairs) would about double the encoder's GEMM time. The edits only see a 52.8 dB difference, so the
half-precision encoder stays. `OXINFER_METAL_MMA=0` gives the exact one.

Against the op-by-op path (512x512, same seed): the first guided SD 1.5 UNet output differs by
5.2e-4 (relative L2), the image after 20 Euler steps at guidance 7.5 by 53.4 dB (8-bit PSNR; the
latents 4.2e-3), the SD-Turbo image by 52.7 dB, SDXL-Turbo (2 steps) 50.1 dB with a first UNet
output 2.3e-4 apart; the VAE alone (same latents) 66 dB. That is the half-precision rounding of
the GEMM inputs (diffusers' fp16 inference rounds every activation), below the 47 dB the bf16
weight storage already costs against the float32 reference.

Against [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) (master 82c19c8,
Metal, flash attention, cond and uncond in one batch) on the same fp16 weights, M5 Max, 2026-11-26
(the GPU shared with other jobs: ranges over interleaved runs):

| | oxinfer | stable-diffusion.cpp |
|---|---|---|
| SD 1.5 512x512, 20 Euler steps, guidance 7.5: sampling | 2.05-2.90 s (0.10-0.15 s/step) | 4.72-6.02 s (0.24-0.30 s/step) |
| text encoder | 0.06-0.07 s | 0.43 s |
| VAE decode | 0.10 s | 1.21-1.26 s |
| SD 1.5 768x768, same: sampling | 6.77-7.63 s (0.34-0.38 s/step) | 12.3-16.7 s |
| VAE decode | 0.28 s | 2.39-2.50 s |
| SD-Turbo 512x512, 1 step: text | 0.10-0.13 s | 0.24 s |
| UNet | 0.09 s (the first pass, with the session's setup) | 0.15-0.23 s |
| VAE decode | 0.10 s | 1.17-1.19 s |

Before this (op by op, CFG branches one after the other): SD 1.5 0.60 s/step, VAE 0.56 s. A second
round took the guided SD 1.5 step's GPU time from 98.1 to 94.7 ms (q / k / v projections, and the
cross-attention's query, key and value, encoded without barriers between them) and measured
these at under 1 ms each: heads of 40 padded to 48 instead of 64, padded score / probability
rows in threadgroup memory (kept), group-norm sums shifted by the group's first value (kept, for
the precision). The step's GPU time splits roughly as convolutions 33 ms, attention 29 ms, the
transformer projections and feed-forward 22 ms, group norms 4 ms (`OXINFER_UNET_SKIP=conv3,flash,
lin,qkv,gn,...` leaves kinds of dispatches out to measure them).

A third round (November 2026; GPU time per guided SD 1.5 512x512 step, `OXINFER_PF_PROFILE=1
OXINFER_UNET_TIME=1` prints each pass's): **94.8 -> 65.5 ms**, SDXL at 1024x1024 467 -> 361-373 ms.
End to end (release builds interleaved, the GPU shared with a running `oxinfer serve`): SD 1.5
512x512, 20 guided Euler steps, sampling 1.93-2.44 -> 1.33-1.89 s (0.067-0.095 s a step;
stable-diffusion.cpp 4.33-5.35 s on the same runs), SDXL base 1024x1024 9.4-10.0 -> 7.2-7.7 s
(0.36-0.39 s a step; stable-diffusion.cpp 0.83-1.04 s), text 0.06 -> 0.02 s and 0.18 -> 0.04-0.05
s with the text encoders' plan (`src/metal_t5.rs`), the VAE decode unchanged.

- **GEMM tiles.** The 128 x 128 output tiles taken when the outputs divide by 128 ran at 60-75% of
  the speed of 128 x 64 tiles on every UNet shape (`metal::unet::tests::un_gemm_bench`, ignored:
  8192 rows x 320 x 9 taps 0.47 -> 0.29 ms, 2048 x 640 x 9 0.44 -> 0.26 ms, 2048 x 640 -> 5120 0.42
  -> 0.33 ms; 52-60 TFLOP/s now), and on the lowest levels (512 rows x 1280 x 9) 64 x 64 tiles
  beat both (0.66 -> 0.25 ms): 94.8 -> 73.7 ms, the same output bit for bit (each output's sums
  run over the same K in the same order). The prefill GEMMs over bf16 weights had the same
  choice: on the matrix units their 128-token tiles now take 64 outputs too (FLUX.1 [schnell] in
  bf16 at 1024^2 1.95 -> 1.7 s per step, Qwen3.5-4B bf16 prefill of 1800 tokens 3340-3530 ->
  3730-3810 tok/s, the same results).
- **Lazy softmax** (above): 73.7 -> 67.5 ms. The SD 1.5 image moves by 56.6 dB; the SDXL base
  image against diffusers in float32 on the same noise is 44.5-44.7 dB, against 45.1 dB before
  (the same difference as from exp2 alone, i.e. trajectory noise).
- **Probabilities over the scores:** the half probabilities of a key block now overwrite its f32
  scores in threadgroup memory (each pair of lanes reads its row into registers first, and the
  pair runs in one SIMD-group) instead of a buffer of their own: 26 -> 17 KB a threadgroup,
  67.5 -> 65.5 ms, the same output. FLUX.1's attention kernels (`flash_attn128_mma`,
  `dit_flash128_hilo`) do the same (24 -> 16 KB; no change in FLUX.1's step time measurable on
  the shared GPU, the same images).
- **Text keys and values once per generation:** 94.8 -> 94.6 ms. They were 32 small GEMMs per
  step, already encoded without barriers beside the query; the op-by-op path saves the same 1%.

Left after it (min of interleaved runs, GPU shared): convolutions 21 ms (0.93 TFLOP per step at 45
TFLOP/s), attention 17-19 ms (0.3 TFLOP with the heads padded to 48: score bound, about 80 G scores
a second), the transformer projections and feed-forward 11 ms (0.34 TFLOP at 31 TFLOP/s: K of
320-1280), the group norms 4.6 ms, the attention's q / k / v projections 4 ms.

A fourth round (November 2026, same measure): **65.5 -> 47.7 ms** per guided SD 1.5 512x512 step,
SDXL at 1024x1024 353-372 -> 289-304 ms (min / median of interleaved runs on a shared GPU). End to
end, 20 guided steps of SD 1.5 sample in 1.1-1.2 s (1.3-1.6 s before on the same runs), SDXL base
in 5.9 s (7.4-7.6 s).

- **Flash attention in registers** (`un_flash_body`): the scores of a key block came out of the
  matrix units into threadgroup memory, two lanes per row read them back for the softmax and wrote
  the half probabilities over them for the second product, with three threadgroup barriers per
  block. Now each of the 4 SIMD-groups of a threadgroup runs alone over its own queries
  (`execution_simdgroup` matmuls): `reduce_rows` gives the block's row maxima and sums from the
  score tensor, the exponentials are taken in place (`map_iterator` reads each element's row
  maximum), the probabilities are converted to a half destination tensor and handed to the
  second product with `get_left_input_cooperative_tensor`, and only the rescaling factors of a
  block where a maximum moved (and the final 1 / sum) pass through threadgroup memory, MQ floats
  inside the SIMD-group. Measured kernels (`metal::unet::tests::un_flash_bench`, ignored; 2
  images): SD 1.5's 4096 x 4096 x 8 heads of 40 2.56 -> 1.15 ms (105 -> 233 G scores/s), its
  77-key cross-attention 0.14 -> 0.05 ms, 1024 x 1024 x 8 heads of 80 0.29 -> 0.14 ms, SDXL's
  4096 x 4096 x 10 heads of 64 3.4 -> 1.55 ms, the VAE's single head of 512 over 4096 pixels 2.17
  -> 1.8 ms. Queries per SIMD-group and keys per block are chosen per width (32 and 64 for heads
  of 48 over many keys, 32 and 32 for 64, 16 and 64 for the others and for the text's 77 keys;
  32-query tiles at 80 wide, 64-key blocks at 64 wide or 32-key blocks at 80 and 160 were
  slower). Against the softmax in float64 on the same half operands every variant is 2.6-3.1e-4
  apart (the half output's rounding), the old kernel as well. Keeping the queries in a left-input
  cooperative tensor loaded once instead of reading them each block was slower (spills).
  54.4 ms per step.
- **GEGLU in the GEMM** (`un_gemm_geglu`): the feed-forward's first GEMM wrote f32 rows of
  [value | gate] (8192 x 2560 floats at the top level, 84 MB) that a row kernel read back for the
  half GEGLU. One 64 x 64 tile now accumulates its value outputs and the matching gate outputs
  side by side and stores `value * gelu(gate)` as half: 0.42 -> 0.29 ms (8192 x 320 -> 2 x 1280),
  0.32 -> 0.27 ms (2048 x 640 -> 2 x 2560), and the 84 MB scratch buffer is gone.
- **Group-norm statistics** spread over channels: a threadgroup per chunk of 32 pixels (more for
  a VAE's full-size tensors, at most 256 chunks an image), image and block of 256 channels, a
  thread per channel, the partial sums per channel; the second stage sums a group's channels and
  chunks with 64 threads. Before, a chunk of 64 pixels was one threadgroup for all channels, which
  left the 8x8 and 16x16 levels with 2-8 threadgroups: the norms 4.3 -> 1.3 ms a step.

The SD 1.5 image after these against diffusers in float32 (`tools/ref_sd.py`, same noise, 20
Euler steps at guidance 7.5): 37.0 dB before, 36.8 after the attention, 36.7 after all three (the
op-by-op path: 36.9 dB), the first guided UNet output 6.77e-4 -> 6.72e-4 from the reference, i.e.
the differences are the trajectory's; SDXL base against diffusers' float32 image 45.2 -> 44.8 dB
(44.5-45.2 over the earlier rounds). Left: convolutions 21 ms (now 40% of the step; 52-59
TFLOP/s on the shapes above 8x8, 29 TFLOP/s at 8x8, where 1280-channel 3x3 convolutions over 200
padded rows give 80 threadgroups), the projections and feed-forward 9 ms, attention 7.6 ms, the
q / k / v projections 3.5 ms, group norms 1.3 ms.

A fifth round, on the convolutions (November 2026, same measure): **47.7 -> 43.1 ms** per guided
SD 1.5 512x512 step (min 42.9), SDXL at 1024x1024 286-288 -> 276-281 ms, the SD 1.5 VAE decoder
62.0 -> 60.0 ms.

- **Tiles by waves** (`plan` in `src/metal_unet.rs`): the M5 Max GPU runs 160 GEMM threadgroups
  at once (4 per core, either tile size), and a tile takes about as long alone as beside others
  (1280 outputs over 11520 inputs: 20-160 threadgroups of 64 rows all take 0.19-0.25 ms, 180 take
  0.32, 200 take 0.41). A convolution over padded rows leaves a last, partial wave that costs a
  whole one: 8712 rows x 320 outputs at the 64x64 level are 345 tiles of 128 rows (2.16 waves run
  as 3), 2312 x 640 at 32x32 are 190 (1.19 as 2), and the 8x8 level's 80 tiles filled half a
  wave. Now the tiles past the last full wave are split along their inputs (taps x channels) into
  parts that fill it (6 parts of 512 inputs for the 25 left at 64x64), each part stores an f32
  block, and `un_gemm_red` sums them and applies the store (bias, residual, layout); the choice
  between 128-row and 64-row tiles and the split come from a wave count estimate (the GPU's core
  count from IOKit's `gpu-core-count`; `OXINFER_GPU_CORES` overrides it, `OXINFER_UNET_SPLIT=0`
  turns splitting off). Measured (`un_gemm_bench`, kernel `plan`): 8712 x 320 x 9 -> 320 0.307 ->
  0.289 ms, 2312 x 640 x 9 -> 640 0.330 -> 0.312 ms, 200 x 1280 x 9 -> 1280 0.193 -> 0.142 ms.
- **Small levels unfolded:** 3x3 convolutions over inputs whose borders would be more than a fifth
  of the padded rows (16x16 and 8x8 in SD 1.5: 648 rows for 512 pixels, 200 for 128) run on
  unfolded rows instead (`un_im2col`, now 4 halves a thread), so no products are spent on
  borders and the split tiles fill the waves: 128 x 11520 -> 1280 in 0.088 ms (0.19 ms on the
  padded rows), 512 x 11520 -> 1280 in 0.25 ms (160 tiles of 64 rows, one wave; 0.37-0.41 ms on
  the 648 padded rows). `OXINFER_UNET_UNFOLD=N` unfolds the 3x3 convolutions of at most N pixels
  instead (unfolding 32x32 too gave nothing measurable on SDXL).
- **Cooperative stores** for f32 row destinations (projections, residual adds, the padded rows of
  convolutions): the tile's bias and residual (loaded as a cooperative tensor) are added in its
  registers and the tile stored with one `store` instead of element by element. 8192 x 320 ->
  2560 ran at 29 TFLOP/s with the per-element stores, 58 with the cooperative one; in the pass
  47.7 -> 47.2 ms. The padded outputs' border rows now hold the products of zero rows instead of
  zeros: every reader of a padded tensor (the half prep, the norms' statistics, the unfold, the
  output copy) takes only its interior.

The SD 1.5 image against diffusers in float32 (`tools/ref_sd.py`, same noise, 20 Euler steps at
guidance 7.5): 36.8 dB (36.7 before); SDXL base 45.2 dB (44.8). Left per SD 1.5 step: 3x3
convolutions over padded rows 10.5 ms, unfolded ones 6.9 ms (plus their copies), 1x1 convolutions
1.3 ms, the projections and feed-forward 9.1 ms, attention 7.6 ms, q / k / v 3.5 ms.

A sixth round, on the transformers' short GEMMs (November 2026, same measure): **43.1 -> 39.4
ms** per guided SD 1.5 512x512 step (min 39.2), SDXL at 1024x1024 276-292 -> 260-264 ms, the
SD 1.5 VAE decoder 60.1-60.3 -> 59.4-59.9 ms.

- **Lean 1x1 GEMMs** (`un_gemm_lean_body`, `Cx::lean`): the projections, q / k / v and the
  feed-forward's second GEMM ran through the convolutions' kernel, whose general epilogue (split
  parts, per-image biases, the input scale, a residual's registers held whether or not one is
  added) cost these short products (320 to 1280 inputs) a third of their time: 8192 x 320 ->
  320 took 0.067 ms, 0.041 ms without it (`un_gemm_bench`, warm GPU). They now run a kernel with
  only a bias and, as a template choice, a residual, in 64-row tiles up to 1280 inputs.
- **q / k / v in one dispatch, stored whole:** the three projections of a self-attention run as
  one grid (its y picks the weights and the destination), and their half heads are stored with
  one cooperative store per tile instead of element by element. Heads that the flash kernels
  pad (SD 1.5's 40 -> 48) take padded copies of their weights (each head's rows then zero rows,
  made once per session, 0.25 MB a matrix; SDXL's heads of 64 need none), so the padding comes
  out of the GEMM. 8192 x 320 -> 3 x 384 in 0.109 ms against about 0.2 for three. q / k / v
  3.5 -> 2.3 ms a step; the cross-attention's text keys and values (once per generation) go the
  same way.
- **Fewer passes:** the GEGLU's half tile is stored at once (0.29 -> 0.255 ms at 8192 x 320 ->
  2 x 1280); the last block's feed-forward writes proj_out's half input directly (the f32 to half
  pass is gone); proj_out and the output projection of an attention store their padded rows with
  one cooperative store when an image row is a multiple of 64 pixels (a 64-row tile is one image
  row); the convolutions over padded rows skip the first image's top border row and the last
  one's bottom one (fewer tiles: 0.3 ms a step); a convolution's input scale (`un_amax`) goes to
  a slot of its own, zeroed by the host before the pass, instead of a clearing dispatch.

Tried and dropped: unfolding straight from the f32 input with the norm applied on the way (no
`un_prep` pass for the unfolded convolutions: no faster, each input is normalized for each of the
nine taps), flash attention over heads of 40 (the matrix units want products over multiples of
16; a dynamic one ran 6% slower than the padding to 48), unfolding the 32x32 level too (0.1 ms,
within noise). The SD 1.5 image against diffusers in float32: 36.3 dB (36.8 before; the first
guided UNet output 6.71e-4 -> 6.74e-4 from the reference, so the difference is the trajectory's:
the intermediate builds gave 36.8 and 37.4 dB for changes of rounding order only); SDXL base 45.1
dB (44.9-45.2). Left per SD 1.5 step: 3x3 convolutions over padded rows 10.2 ms, unfolded ones
5.4 ms plus 0.8 ms of unfolding copies, the projections and feed-forward 9 ms, attention 7.4 ms,
q / k / v 2.3 ms, the norms' preparation passes 1.7 ms, group-norm statistics 1.3 ms, layer norms
0.8 ms.

Op by op (other GPUs, or `gpu_pass=0`), convolutions, attention and the group and layer norms run on the GPU: each norm is fused
into the convolution or projection that consumes it (a statistics kernel, then normalization and
SiLU applied while the input is loaded), and attention runs its two products as GPU matmuls with a
softmax kernel between them. What stays on the CPU is element-wise: residual adds, the GEGLU gate,
upsampling and skip concatenation. `OXINFER_GPU_CHECK=1` recomputes every device op on the CPU and
prints the worst relative error per kind (about 4e-6 for attention, 1e-6 for the fused norms, on
Metal and WebGPU). SDXL runs through this pipeline (see [Stable Diffusion XL](#stable-diffusion-xl));
SD 3 / 3.5 and FLUX.1 have their own pipelines (see
[Stable Diffusion 3 / 3.5](sd3.md#stable-diffusion-3--35-text-to-image-and-image-to-image) and
[FLUX.1 Kontext](flux.md#flux1-kontext-image-editing-from-instructions-and-flux1-text-to-image)).

**LoRA.** `--lora FILE[:SCALE]` (repeatable, scale 1 by default) merges a LoRA into the UNet and
text-encoder weights at load, `W += scale * alpha / rank * up @ down` in f32 before the bf16
conversion, so generation runs at the base model's speed (`src/sd/lora.rs`). Convolution LoRAs
(LoCon: a `[rank, in, 3, 3]` down and a `[out, rank, 1, 1]` up) are merged the same way. Both
common layouts are read: kohya / A1111 (`lora_unet_down_blocks_0_..._to_q.lora_down.weight`,
`.alpha`, `lora_te_text_model_...`) and diffusers / PEFT (`unet.<module>.lora_A.weight`, `.lora.down`,
`text_encoder.`, with the alpha from the `lora_adapter_metadata` header). For PEFT
rank-stabilized adapters (`use_rslora`), the divisor is `sqrt(rank)`.

For a raw PEFT export, pass the directory containing `adapter_model.safetensors` and
`adapter_config.json` so the loader can read the training alpha, alpha patterns and
rank scaling. The same directory works as a local `lora.ID` registration. A wrapped
`base_model.model.` file also reads its neighboring configuration when present.
Use the repository ID to fetch both files together.

**DoRA** adapters can supply a `lora_magnitude_vector` or `dora_scale` for each
low-rank pair. At strength 1 each updated row takes its learned magnitude. The
norm spans all input channels and kernel positions, including for convolutions.
Other strengths interpolate the change from the incoming weight to this normalized
row. Zero leaves the incoming weight unchanged, and negative values reverse the
change. Stacking follows the supplied order. The same rules apply to fixed and
per-request adapters.

**LyCORIS** adapters can also use Tucker LoCon (`lora_mid.weight` between
the input and output projections) or LoHa (`hada_w1_a`, `hada_w1_b`,
`hada_w2_a`, `hada_w2_b`, with optional spatial cores `hada_t1` and
`hada_t2`). LoHa multiplies the two reconstructed updates element by
element, then applies the strength once. Both paths support the original
SDXL UNet names. Fixed and selectable adapters use the same merge code.

**LoKr** uses a Kronecker product. The loader accepts full factors
(`lokr_w1`, `lokr_w2`), factored matrices (the corresponding `_a` and `_b`
keys), and a `lokr_t2` convolution core. For a LyCORIS pair of full
matrices the file already carries the trained scale. For a decomposed
factor the multiplier includes alpha divided by its rank. The merge
expands only the two factors and applies the product directly to each
output row.

A check on SDXL Base 1.0 sampled seven rows per changed matrix at
strength −0.625, including the last row and boundaries of merge tiles.
The NumPy and Rust f32 results matched exactly for 722 LoHa matrices,
700 full LoKr matrices, and an 876-matrix LoKr with factored layers
and changes to both text encoders. Fixed and selectable loading gave
the same pixels in the 512×512 single-step switching check on CUDA.

Keys without a matching layer and unsupported variants such as full weight
diffs are skipped and reported. A file with no matches, incompatible shapes or invalid
DoRA magnitudes gives an error.
`FILE` may also be a Hugging Face path, `org/name/file.safetensors` (or `org/name` when the repo
holds one safetensors file), fetched into the cache like models; or download it yourself:

```sh
curl -L -o lcm-lora.safetensors \
    https://huggingface.co/latent-consistency/lcm-lora-sdv1-5/resolve/main/pytorch_lora_weights.safetensors
./target/release/oxinfer --model models/sd-v1-5 --lora lcm-lora.safetensors \
    --sampler lcm -p "a red fox in the snow" -o fox.png
./target/release/oxinfer --model models/sd-v1-5 --lora KoRo8888/ufotable_artstyle_locon_v1:0.8 \
    -p "a girl standing in a forest, anime screencap" -o forest.png
```

Choose `--sampler lcm` for the latent consistency schedule. The CLI, C API
and server default to four steps and guidance 1 with this sampler. The
library exposes `Sampler::Lcm` and `Pipeline::sampling_defaults`.
With a 1,000-step training schedule and the standard 50-step distillation
grid, four evaluations run at 999, 759, 499 and 259. Each prediction
receives fresh noise except the last. Generation rejects more steps than
the distillation grid supports. Select the sampler explicitly for an LCM
adapter. Other models retain their existing defaults.

For SD 1.5 with the 278-module LCM-LoRA, four LCM steps at 512×512 and
guidance 1 on an RTX 5080 gave 83.3 dB against Diffusers 0.43.0 on CPU
with the same noise draws and bf16-rounded weights. The final latent
relative L2 error was 1.59e-6.

Against diffusers' `load_lora_weights` + `fuse_lora` (`tools/ref_sd.py --lora`, bf16 weights on
both sides), on SD 1.5: LCM-LoRA (kohya keys, 278 UNet modules including convolutions), 4 Euler
steps, 79.6 dB; the ufotable LoCon (kohya, 278 UNet + 72 text-encoder modules) at 0.8, 20 steps
at guidance 7.5, 78.4 dB, and the same file re-saved by diffusers in the PEFT layout gives the
identical image; both together (LCM 1.0 + ufotable 0.6), 82.3 dB. Scale 0 reproduces the base
model bit for bit. In the library, `sd::Pipeline::load_with_loras(dir, &[LoraSpec { path, scale }],
report)` does the same (`examples/sd_lora.rs`); in the browser build, `web_sd_load` takes the
LoRA files (`sdLoad(dir, [{ path, scale }])` in `oxinfer.js`).

### LoRAs from CivitAI

A LoRA can be named by where it is on CivitAI instead of a file, wherever a LoRA file is taken
(`--lora`, a server's `lora=` and `lora.ID=`, `LoraSpec`, the FLUX, Moss Image and Qwen-Image
pipelines' `--lora` too):

```sh
# a version of a model (the two numbers of its page's URL), at strength 0.9
oxinfer --model frankjoshua/albedobaseXL_v21 --lora civitai:120096@135931:0.9 \
    -p "pixel art, a lighthouse on a cliff at sunset" -o lighthouse.png
# the model's newest version; its page's URL; its AIR
oxinfer --model ... --lora civitai:120096
oxinfer --model ... --lora 'https://civitai.com/models/120096?modelVersionId=135931'
oxinfer --model ... --lora urn:air:sdxl:lora:civitai:120096@135931
```

The version is looked up with CivitAI's API, its primary safetensors file is fetched into the
cache (`civitai--MODEL/VERSION/`) and checked against the SHA-256 CivitAI lists, and a line
says what it is: its name, its kind and base model, and the trigger words its author gives,
which go in the prompt (`[civitai:120096@135931: Pixel Art XL (v1.1), LORA for SDXL 1.0]`,
with `; trigger words: ...` when there are any). A version that is in the cache is used without asking
again, offline too; a model named without a version means its newest one, so CivitAI is asked
each time and the cache's newest stands in when it does not answer. Pickle files (`.pt`,
`.ckpt`) are never fetched, and a version its author offers for on-site generation only is
refused with that reason.

**The API key.** CivitAI gives many files to a logged-in account only (HTTP 401 without one).
Create an API key at civitai.com/user/account and set `CIVITAI_TOKEN`; on a server an admin
sets it once for every member of the cluster
([The CivitAI API key](server.md#the-civitai-api-key)). The key is sent to civitai.com and to
no other host.

**What loads.** The file formats are the ones above: kohya / A1111 LoRA and LoCon, DoRA,
LyCORIS LoHa and LoKr, for SD 1.x, 2.x and SDXL (which covers Illustrious, NoobAI and Pony
LoRAs: they are SDXL). The LoRA must be for the base model's family: an SDXL LoRA on an SD 1.5
checkpoint matches no layer and is an error. Textual inversions (embeddings), and checkpoints,
which CivitAI has as single files, are not read from there: see
[Community checkpoints](#community-checkpoints) for the latter.

Checked against a local server standing in for CivitAI (`hf::offline_tests`, `hf::civitai`):
the forms above, the choice of file, the redirect, the checksum, the key going to CivitAI's
host alone, the cache. Against civitai.com itself (January 2, 2027): Pixel Art XL, which needs
no login, fetched with its SHA-256 verified and merged into `frankjoshua/albedobaseXL_v13`
(722 UNet modules, a 1024x1024 image in 20 steps on CUDA), and a file that needs a login
refused with the message that says where the key is set. No run here had a CivitAI key: a
download made with one was checked against the local server only.

### High-resolution refinement on SD 1.x

Use `--hires-fix` to draw at the base size, resize the decoded RGB image
with bicubic interpolation and refine it with image-to-image. Both passes
share the model, LoRAs, positive and negative prompts, prompt weighting,
CLIP layer, guidance and sampler. Each pass starts its own schedule and
random stream at the same seed. A batch advances the seed once per image.

```sh
oxinfer --model stable-diffusion-v1-5/stable-diffusion-v1-5 \
  -p "a watercolor lighthouse on a rocky headland" --negative "blurry" \
  --size 512x512 --steps 25 --guidance 7.5 --seed 7 --clip-skip 2 \
  --sampler dpmpp_2m_sde_karras --hires-fix --hires-scale 1.5 \
  --hires-steps 36 --hires-strength 0.5 -o lighthouse-768.png
```

The defaults produce a 768×768 final image from a 512×512 base. At
strength 0.5 the encoder adds noise at the midpoint of a 36-step schedule
and runs its last 18 steps. Progress covers both passes, 43 steps in this
example. Lower strength preserves more of the first image. Higher strength
can move objects or change the composition. More pixels also take more
time and GPU memory, especially in the UNet and VAE.

| CLI | JSON | Default | Meaning |
|---|---|---|---|
| `--hires-fix` | `hires_fix` | off | Enable a second pass for SD 1.x text-to-image |
| `--hires-scale` | `hires_scale` | 1.5 | Over 1 through 4. Round each side to the nearest UNet multiple (64 for SD 1.5), ties up. At least one side must grow and neither may exceed 4096 |
| `--hires-steps` | `hires_steps` | 36 | Schedule length from 1 to 200, subject to the sampler's own limit |
| `--hires-strength` | `hires_strength` | 0.5 | Over 0 through 1. The step count times strength must leave at least one whole step |
| `--clip-skip` | `clip_skip` | 1 | Count CLIP layers from the end. 1 selects the last, 2 the penultimate. Both use final layer normalization |

Supplying a scale, strength or step count enables refinement. Combining
one of these with `hires_fix: false` is an error. CLIP skip also works
on its own for SD 1.x generation and editing. It applies to both branches
of guidance, including weighted and masked prompt chunks.

The [image API](server.md#reproducing-stable-diffusion-images),
`oxinfer_generate_image` in MCP and `oxi_sd_generate` in the C API use
the JSON keys above. In Rust set `params.hires_fix = Some(oxinfer::sd::HiresFix::default())`
and `params.clip_skip = 2`. Use `pipeline.hires_size(&params)?` to preview the
final dimensions. A pipeline needs encoder weights in its VAE for refinement.

### Generating a batch

Call `Pipeline::generate_batch(&params, edit, count, progress)` to share the
text encoding, cross-attention cache, resized edit inputs and VAE encoding
within one request. Pass `None` for text to image or `Some(&edit_input)` for
an edit. Each image still draws its own noise from the seed plus its index,
wrapping at 64 bits. The first image's timings include the shared work.
Return false from the progress callback to stop the batch. The server uses
this path for `n` on both generation and edit requests.

### Several images from one prompt

Use `--num-images` with 1 to 10 to share the prompt encoding, cross-attention
keys and values and, for an edit, the VAE encoding of the source and mask.
For example, this writes `lake-0.png` through `lake-3.png` with seeds 51
through 54. For a single image the requested name stays unchanged.

```sh
oxinfer --model models/sd-v1-5 --lora lcm-lora.safetensors --sampler lcm \
    --num-images 4 --seed 51 -p "A mountain lake with pine trees" -o lake.png
```

The same options work with `--init-image` and `--mask`. In HTTP and MCP
requests use `"n": 4`. One batch uses the same adapter stack throughout.

The [image API](server.md#reproducing-stable-diffusion-images), MCP and
Image Studio also accept a sampler and prompt syntax per request. In the
native studio, choose **Stable Diffusion** in **Pipeline settings**.
For example, choose `euler_trailing`, four steps and guidance 0 for
SDXL-Lightning's four-step LoRA. The sampler follows the request, so
switching back to the base can restore its own schedule.

### Repeating prompts

For a series of requests using the same prompt, set `clip_cache=4` on the
server model, or call `set_clip_cache(4)` on a Rust `Pipeline` or
`AdapterPipeline`. Each CLIP encoder can then keep the last four unmasked
token sequences and their embeddings. For example, a positive and a negative
prompt use two entries. An SDXL pipeline has two encoders. Switching a
UNet-only LoRA can reuse both encoders. A LoRA that changes text weights
gets a separate cache for the changed encoder.

The default only caches empty conditioning. Zero disables caching. A positive
limit retains token IDs and embeddings in process memory across requests,
including those from other users of that model. Each entry holds at most
1 MiB of embeddings. Entries leave on eviction or unload. Changes to the
cache limit clear existing entries. This cache is independent of the count
and weight budget for LoRA blends.

### Switching LoRAs

Use [named adapters on the server](server.md#per-request-stable-diffusion-loras)
to try several styles on one SD 1.x, 2.x or XL checkpoint. The native web UI
and MCP clients can choose the same IDs. In Rust, the equivalent is
`sd::adapters::AdapterPipeline`. The second argument to `load` is the
permanent adapter list. The third is the number of additional blends to keep.

```rust
use oxinfer::sd::{adapters::AdapterPipeline, lora::LoraSpec};
use std::path::Path;

let mut studio = AdapterPipeline::load(Path::new("/models/sdxl"), &[], 2, &mut |_| {})?;
let params = studio.base().params("A mountain village at dawn");
let ink = LoraSpec::new("/styles/ink.safetensors", 0.8);
// Optional at startup. The matching request can reuse the merge.
studio.warm_loras(std::slice::from_ref(&ink), &mut |_| {})?;
let (styled, _) = studio.with_loras(&[ink], &mut |_| {}, |pipe| {
    pipe.generate(&params, &mut |_, _| {})
})?;
let (plain, _) = studio.base().generate(&params, &mut |_, _| {})?;
```

`warm_loras` does the CPU merge without generating an image. It returns
an error if the stack would evict another cached stack or exceed the
weight budget. For an ordinary request, `with_loras` handles eviction
automatically and can run an oversized blend once. A warm blend uses the
same cache as any other blend and may be evicted later. On the server
and in C, use `lora_warm=ink:0.8` for the same effect.

In C, register files on the handle and pass the IDs in JSON to either
`oxi_sd_generate` or `oxi_sd_edit_rgb`. The image callback receives the
zero-based index after the batch succeeds. Omit `loras` on a subsequent
call to return to the base with any permanent merges.

```c
OxiSd *studio = oxi_sd_load("/models/sdxl", "lora.ink=/styles/ink.safetensors;lora_cache=2;lora_warm=ink:0.8", NULL, NULL);
if (studio) {
    int n = oxi_sd_generate(studio, "A mountain village at dawn",
        "{\"n\":2,\"loras\":[{\"id\":\"ink\",\"scale\":0.8}]}",
        save_image, NULL, NULL);
    if (n < 0) fprintf(stderr, "%s\n", oxi_last_error());
    oxi_sd_free(studio);
}
```

Preparing a mix reads the selected adapters and builds the changed
layers from the original checkpoint, applying fixed and selected deltas in
order before rounding once. Each mix shares the tokenizers, VAE, unchanged
weight buffers and their device weights. CUDA also reuses the pipeline's
UNet and CLIP activation buffers across mixes. The attention caches and
any device state tied to changed weights stay with each mix.
Reusing an identical ordered list of files and scales avoids
another merge. The least recently used mix goes first when the cache is full.
The server queues requests for one image model. Each sees only its own mix.

CUDA checks free device memory before switching. It reserves up to 5 GiB
(one third of the card at most) for temporary buffers, based on a 1024×1024
SDXL decode. Under pressure it releases inactive GPU copies in least-recent
order, then copies of base matrices replaced by the active blend. Host
blends stay cached. Switching large styles may therefore need a fresh upload.
This is a planning estimate, and larger resolutions or another GPU user
can still exhaust memory.

On a 16 GiB RTX 5080, SDXL base 1.0, SDXL-Lightning's four-step adapter
and LCM-LoRA-SDXL each produced the same pixels with fixed and selectable
loading in the switching check at 512 and 1024 pixels per side. Both adapters
replace 788 UNet matrices. A 1024×1024 switch that previously ran out of
GPU space and took 40.7 s through the fallback path took 1.45 s to
generate after the merge. These are single-step switching checks with
guidance 1. For four-step LCM at 1024×1024, the first selectable merge
took 2.68 s, followed by under 1 ms per selection of the same blend.

To precompute two strengths of LCM-LoRA for SD 1.5 on a server, use
the same file and ID for both. The quotes protect the `|` from the shell.

```sh
oxinfer serve --preload --model 'studio=/models/sd15,lora.lcm=/styles/lcm.safetensors,lora_cache=2,lora_warm=lcm:0.75|lcm'
```

On an M3 Ultra, a cold SD 1.5 LCM-LoRA merge took 306 ms. With both
strengths preloaded, the first HTTP request at 0.75 took 0.854 s.
Switching to 1, then to the base, then back to 0.75 took 0.809, 0.810
and 0.812 s. A fixed 0.75 merge took 0.828 s and returned the same PNG
as both 0.75 requests. These single-request timings used 512×512,
four LCM steps, guidance 1 and seed 51. They exclude server startup.
Preloading moves the merge time to startup and retains two sets of
changed matrices.

For a single style, a fixed merge has the smallest memory footprint. The
switchable path keeps the original checkpoint mapped and needs extra RAM
and device memory for changed layers, even with caching disabled. A
high-coverage adapter may change most of a UNet. In Rust,
`studio.set_cache_weight_limit(bytes)` adds a byte limit to the blend count.
`studio.cached_blends()` and `studio.cached_weight_bytes()` report the current
count and the size of changed bf16 matrices. Overlapping updates within a
blend count once. Padding, accelerator copies, activations and the active
request need separate headroom. Neither mode adds a LoRA matrix
multiplication to each denoising step. Use `examples/sd_switch.rs` to time
the first and subsequent uses on your hardware and compare the pixels.

### Stable Diffusion XL

An SDXL diffusers folder (`StableDiffusionXLPipeline` in `model_index.json`, with `text_encoder_2/`
and `tokenizer_2/`) loads through the same pipeline, CLI, library, C API and server entry points;
the model type is read from the folder. SDXL base 1.0 and SDXL-Turbo were run:

```sh
./target/release/oxinfer --model stabilityai/stable-diffusion-xl-base-1.0 \
    -p "a watercolor painting of a lighthouse on a cliff" --negative "blurry" -o lighthouse.png
./target/release/oxinfer --model stabilityai/sdxl-turbo -p "a red fox in a snowy forest" -o fox.png
# image-to-image and inpainting (mask blending), as for SD 1.x
./target/release/oxinfer --model stabilityai/stable-diffusion-xl-base-1.0 --init-image in.png \
    --strength 0.6 -p "an oil painting of a lighthouse at sunset" -o painting.png
# SDXL-Lightning: a few-step LoRA on the base model, over "trailing" timesteps
./target/release/oxinfer --model stabilityai/stable-diffusion-xl-base-1.0 \
    --lora ByteDance/SDXL-Lightning/sdxl_lightning_4step_lora.safetensors \
    --sampler euler_trailing --steps 4 --guidance 0 -p "a red fox in a snowy forest" -o fox.png
```

**Framing an image.** SDXL learned to condition on the size of each training
picture and where it was cropped. You can suggest a larger source or an
off-center crop for one generation or edit. The following command produces a
1024 × 768 image while suggesting a source 2048 pixels wide and 1536 high.

```sh
oxinfer --model stabilityai/stable-diffusion-xl-base-1.0 --size 1024x768 \
    --original-size 1536,2048 --crops-coords-top-left 0,64 --target-size 768,1024 \
    --negative-original-size 256,256 --guidance 5 -p "a lighthouse on a cliff" -o cliff.png
```

Only `--size` sets the output dimensions. The two size hints use positive
integer pixels in **height,width** order and default to the output size.
The crop uses nonnegative **top,left** offsets and defaults to `0,0`.
With guidance above 1 you can also set `--negative-original-size`,
`--negative-target-size` and `--negative-crops-coords-top-left`. Each omitted
negative pair inherits its positive counterpart.

The same settings appear in the web UI under **Pipeline settings → Stable
Diffusion → SDXL framing**. Rust callers can set `original_size`,
`crops_coords_top_left`, `target_size` and their `negative_` counterparts
on `sd::Params` for each request. See `examples/sd_xl.rs`. The
[HTTP API](server.md#reproducing-stable-diffusion-images) accepts these names as JSON arrays.

A CPU comparison with diffusers used all six hints on SDXL base 1.0. The
positive pairs (original, crop, target) were `768,1152`, `4,27`, `640,800`
and the negative pairs were `256,512`, `9,0`, `192,320`. For “green pines”
with negative prompt “snow”, 256 × 256, two Euler steps, guidance 5 and the
same seed-42 noise, the relative L2 errors were 1.27e−5 for the first UNet
output and 1.63e−5 for the final latents. The 8-bit image PSNR was 75.6 dB.
`tools/ref_sdxl.py --bf16-weights` rounded the fp16 checkpoint's matrix and
convolution weights to match oxinfer's storage.

The SDXL implementation in `src/sd/xl.rs` shares the SD 1.x pipeline.

- **Two text encoders**, CLIP ViT-L and OpenCLIP bigG with its text projection. The penultimate
  hidden states of both, concatenated per token (768 + 1280), are the cross-attention context;
  the projected end-of-text state of the second is the pooled embedding. An empty negative prompt
  conditions on zeros when the pipeline says so (`force_zeros_for_empty_prompt`: the base model,
  not Turbo).
- **Added conditioning.** The pooled embedding and six size ids (original size, crop offset,
  target size; each a 256-wide sinusoidal embedding) go through the UNet's `add_embedding` into
  the time embedding. `Pipeline::size_cond` changes the default for any
  positive pairs a request leaves unset.
- **UNet.** Transformer depth per block (1, 2, 10), no attention at the top level, two
  downsamplings (so sizes are multiples of 32), linear projections: all read from the weights.
- **VAE.** The scaling factor (0.13025) comes from the VAE config. Everything here is computed
  in f32, so the original SDXL VAE's fp16 weights decode without the overflow that the "fp16-fix"
  VAE works around in half-precision runtimes (that VAE has the same architecture; not run).
- **Samplers and defaults.** Without `--sampler` an SDXL model uses the scheduler its config names
  (Euler for the base model, Euler ancestral for Turbo), with guidance 5 and 25 steps at
  1024x1024 for the base model and 1 step without guidance at 512x512 for Turbo.
  `--sampler euler_trailing` / `euler_a_trailing` run over "trailing" timesteps whatever the
  config says, which few-step LoRAs such as SDXL-Lightning need on the base model.
  The other [samplers](sd-samplers.md) also work with SDXL.
- **LoRA.** `--lora` reads kohya SDXL files, whose UNet keys follow the original (SGM) layout
  (`lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_q`, `lora_unet_output_blocks_...`,
  `lora_unet_middle_block_...`) with `lora_te1_` / `lora_te2_` for the two text encoders, the
  diffusers-named kohya form (`lora_unet_down_blocks_...`) and the diffusers / PEFT layout
  (`unet.`, `text_encoder.`, `text_encoder_2.`).

`tools/ref_sdxl.py` runs diffusers' `StableDiffusionXLPipeline`, `...Img2ImgPipeline` and
`...InpaintPipeline` (Euler scheduler) on the same random draws, as `tools/ref_sd.py` does for
SD 1.x. On the CPU (x86-64, AVX-512), 512x512 to keep the float32 reference small, weights rounded
to bf16 on both sides (relative L2 error; image also as 8-bit PSNR):

| Run | Text context | Pooled | First UNet output | Final latents | Image |
|---|---|---|---|---|---|
| SDXL-Turbo, 1 step | 1.9e-6 | 2.0e-6 | 4.5e-7 | 9.4e-6 | 2.8e-5, 79.8 dB |
| SDXL-Turbo, 4 steps | 1.9e-6 | 2.0e-6 | 4.5e-7 | 1.0e-5 | 4.2e-5, 78.8 dB |
| SDXL base, 2 steps, guidance 5 | 1.9e-6 | 1.7e-6 | 1.1e-5 | 1.6e-5 | 3.4e-5, 76.2 dB |
| SDXL base, 6 steps, guidance 5 | 1.9e-6 | 1.7e-6 | 2.8e-6 | 1.5e-4 | 2.6e-4, 68.7 dB |
| SDXL base, 6 steps, guidance 7, negative prompt | 1.9e-6 | 1.7e-6 | 3.5e-6 | 1.3e-4 | 3.2e-4, 67.8 dB |
| SDXL base img2img, strength 0.6, 10 steps, guidance 5 (encoder mean 2.6e-5) | 1.9e-6 | 1.8e-6 | 2.3e-5 | 2.3e-4 | 3.2e-4, 68.5 dB |
| SDXL-Turbo img2img, strength 0.5, 2 steps (encoder mean 2.6e-5) | 1.9e-6 | 1.8e-6 | 2.8e-5 | 4.4e-5 | 7.2e-5, 75.8 dB |
| SDXL base inpainting (mask blending), strength 1, 8 steps, guidance 5 | 1.9e-6 | 2.1e-6 | 2.2e-6 | 4.8e-5 | 1.0e-4, 74.7 dB |
| SDXL base inpainting (mask blending), strength 0.7, 10 steps, guidance 5 | 1.9e-6 | 2.1e-6 | 1.5e-5 | 6.9e-5 | 6.9e-5, 75.8 dB |
| + kohya LoRA at 0.9 (SGM names: 722 UNet, 72 + 192 text-encoder modules), 6 steps, guidance 5 | 9.7e-7 | 1.8e-6 | 2.4e-6 | 1.1e-4 | 3.8e-4, 68.5 dB |
| + kohya LoRA with convolutions (SGM names, 788 UNet modules), 6 steps, guidance 5 | 2.0e-6 | 2.4e-6 | 1.7e-6 | 8.1e-4 | 2.6e-3, 62.0 dB |
| + SDXL-Lightning 4-step LoRA (788 UNet modules), `euler_trailing`, 4 steps | 1.9e-6 | 2.0e-6 | 2.4e-7 | 5.7e-5 | 8.5e-5, 75.9 dB |

Each stage agrees to float rounding; over several guided steps the differences grow along the
trajectory (compare the 2-step and 6-step rows of the same prompt and noise). Against the
float32 reference without the bf16 rounding, the weight storage is what shows: 42.7 dB for the
SDXL-Turbo image, and 30.1 dB after 6 guided steps of the base model (text context 1.2e-3, first
UNet output 2.6e-3, the same picture to the eye). On CUDA (RTX 5080) the 6-step base run gives
69.5 dB and the img2img run 69.4 dB against the same references, and `OXINFER_GPU_CHECK=1` reports
at worst 2.5e-6 for attention, 6.9e-7 for the fused convolution norms and 3.5e-7 for the fused
linear norms; a 1024x1024 image at the defaults (25 steps, guidance 5) was generated there too.

Not supported: the SDXL refiner (its own conditioning: one text encoder and an aesthetic score),
SDXL InstructPix2Pix, and single-file checkpoints (`sd_xl_base_1.0.safetensors`: as for SD 1.x,
only the diffusers folder layout is read). A dedicated 9-channel SDXL inpainting UNet takes the
same code path as the SD 1.x one but was not run. Repo ids download the full-precision
safetensors when a repo has both (about 14 GB for SDXL base); a folder holding only the `.fp16`
files (7 GB) loads the same, and the weights are kept in bf16 either way. To fetch only those,
take `model_index.json`, `scheduler/scheduler_config.json`, the four `tokenizer*/` files of each
tokenizer, each component's `config.json` and `text_encoder/model.fp16.safetensors`,
`text_encoder_2/model.fp16.safetensors`, `unet/diffusion_pytorch_model.fp16.safetensors`,
`vae/diffusion_pytorch_model.fp16.safetensors` from
`https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/main/` (ungated) into a
folder and pass that folder to `--model`.

**On CUDA** (December 2026, one RTX 5080 with 2.3 GB of its 16 GB in use by the desktop, the
machine shared with other jobs). The VAE decodes and encodes with its activations kept on the
device (`src/sd/vae/dev.rs`: the convolutions on the tensor cores with the activations as pairs
of halves scaled per frame, so the original SDXL VAE needs no fix; group norms with float64
statistics; the mid block's attention product on the host; `OXINFER_SD_VAE_GPU=0` for the
per-layer path it replaced). The UNet had no whole-pass plan on CUDA then (it has one now, see
below): each convolution, linear layer and attention was a round trip through host memory, which
is where the time below goes
(`--profile` on the SDXL base run: 34 s in convolutions, 15 s in attention and 7 s in linear
layers of the 57 s, 28 s of all that copying results back). As the CLI reports the stages,
`oxinfer --model MODEL --device cuda -p "a photograph of a golden retriever on a farmhouse
porch" --seed 42` with the steps given:

| | load | text | VAE encode | denoise (per UNet pass) | VAE decode | wall |
|---|---|---|---|---|---|---|
| SD-Turbo, 512x512, 1 step, before | 2.9 s | 0.15 s | | 0.86 s | 1.61 s | 6.7 s |
| after | 3.2 s | 0.10 s | | 0.86 s | 0.25 s | 5.4 s |
| SD-Turbo image to image (`--init-image`, `--strength 0.5 --steps 2`: 1 pass), before | 3.2 s | 0.15 s | 1.04 s | 0.79 s | 1.59 s | 7.4 s |
| after | 2.4 s | 0.11 s | 0.24 s | 0.75 s | 0.22 s | 4.3 s |
| SDXL-Turbo, 512x512, 4 steps, before | 6.5 s | 0.29 s | | 5.07 s (1.27 s) | 1.60 s | 14.6 s |
| after | 6.5 s | 0.30 s | | 5.13 s (1.28 s) | 0.24 s | 13.3 s |
| SDXL base 1.0, 1024x1024, 6 steps (guidance 5: 12 passes), before | | 0.29 s | | 57.0 s (4.75 s) | 6.42 s | |
| after | 9.0 s | 0.29 s | | 57.1 s (4.76 s) | 0.91 s | 68.1 s |

The SDXL-Turbo "after" row is from a build without LTO (the `ci` profile), the others from
release builds. The images before and after differ by at most 1 of 255 in any value (87.0 to 89.2 dB for the
three Turbo runs; SDXL base 87.2 dB). Loading is now the largest stage of a Turbo run: the
float32 checkpoints are read and rounded to bf16 (3.5 GB for SD-Turbo's UNet, 10.3 GB for
SDXL's). What remained slow was the UNet; it now has a whole-pass plan on CUDA too (below).

**The UNet as one device plan on CUDA** (`src/cuda_unet.rs`, `cuda_unet.cu`; same machine,
December 2026). The pass graph Metal's plan takes (`gpu::unet::Session`: convolutions,
concatenations, spatial transformers, for the guidance branches of a step in one batch) runs
with every activation in device buffers; a pass uploads its latents, text contexts and
constants (norm gains, biases, the ResNets' time-embedding biases) and downloads the
prediction. The products are the split GEMM of the FLUX.1 plan (`gemmi_K`: the bf16 weights as
stored, float32 input rows as pairs of halves, float32 sums); a convolution is that GEMM over
rows of its taps, written by one kernel that also applies the group norm (its
statistics summed in float64), the SiLU and the 2x nearest upsampling in front of it. The
attention uses FLUX.1's flash kernel over pairs of halves, with zero padding to the next
supported head width (48, 64, 80, 96, 128 or 160 channels). SD 1.5 uses 40, 80 and 160.
At 160 channels a block processes 32 queries to fit in 76 KiB of shared memory. The other
widths use 64 queries per block. The text keys have planes as long as the longer of the
queries and the keys (SD 2's 8x8 level has 64 queries and 77 keys). Layer norms, GEGLU
(erf), biases and residuals are small kernels between the products.

The per-operation path handles unsupported weight layouts, missing device copies, heads
wider than 160, activations of 32768 or more (the halves' range), a VAE attention op,
insufficient device or shared memory, `OXINFER_GPU_CHECK=1` / exact mode and
`OXINFER_SD_UNET_GPU=0`.

Before and after, interleaved (two runs each; the same command as above, `--profile`):

| | load | text | denoise (per UNet pass) | VAE decode | wall |
|---|---|---|---|---|---|
| SD-Turbo, 512x512, 1 step, before | 2.3-3.0 s | 0.11-0.13 s | 0.79-0.80 s | 0.21-0.22 s | 4.7-5.2 s |
| after (55 ms on the device) | 2.4-2.5 s | 0.11-0.13 s | 0.16-0.18 s | 0.23-0.24 s | 3.9-4.2 s |
| SDXL-Turbo, 512x512, 4 steps, before | 5.5-6.6 s | 0.33-0.34 s | 5.41-5.61 s (1.35-1.40 s) | 0.22-0.27 s | 12.9-13.8 s |
| after (103.5 ms a pass on the device) | 5.3-5.5 s | 0.32-0.33 s | 0.88-0.95 s (0.22-0.24 s) | 0.24-0.27 s | 8.0-8.3 s |
| SDXL base 1.0, 1024x1024, 6 steps (guidance 5: 12 passes in 6 batches), before | 5.2-5.6 s | 0.29-0.31 s | 58.4-62.5 s (4.87-5.21 s) | 0.94-0.96 s | 66.4-71.0 s |
| after (602 ms a batch of two on the device) | 6.0-6.2 s | 0.27-0.30 s | 4.00-4.03 s (0.33-0.34 s) | 0.94-0.97 s | 12.7-12.8 s |

The images before and after differ by at most 1 of 255 in any value (SD-Turbo 77.6 dB,
SDXL-Turbo 76.1 dB, SDXL base 79.1 dB; 0.08% to 0.16% of the values differ); SD-Turbo's is
81.1 dB from the `--device cpu` image. The test `cuda::flux::unet::tests::pass_matches_reference`
(convolutions with norms, per-image biases, a residual, stride and upsampling, a concatenation
and a transformer with padded heads, more text tokens than pixels, two images) is 3.5e-7 from
float32. With `OXINFER_GPU_PROFILE=1` a SDXL base batch of two at 1024x1024 spends 464 ms in the
GEMMs, 86 ms in attention, 34 ms in norms and tap rows and 22 ms in the rest. The GEMMs take
every product twice (the split operands): single halves, as Metal's plan takes them, would
roughly halve that but move the images; not done.

**SD 1.5 on a DGX Spark** (GB10, fp16 checkpoint). With 160-channel heads now
supported, the UNet runs both guidance branches together. This comparison
used `OXINFER_SD_UNET_GPU=0` and the default, with the same CLIP and VAE
paths, “mountain lake and pine trees”, 512x512, Euler ancestral, guidance
7.5 and seed 42. Total time starts after model load and ends at RGB pixels.

| Steps | Per-op denoise | Whole-pass denoise | Per-op total | Whole-pass total | RGB PSNR |
|---|---:|---:|---:|---:|---:|
| 1 | 1.739 s | 0.141 s | 1.900 s | 0.304 s | 84.6 dB |
| 20 | 27.832 s | 2.949 s | 28.101 s | 3.262 s | 80.0 dB |

The first row gives medians of six warm images per mode in ABBA order.
The second row is one image per mode in a fresh process with cached
kernels. The largest channel difference in either comparison was 1 in 255.

**Switching adapters on CUDA** reuses the UNet and CLIP workspaces. On
the same SD 1.5 setup, cycling between the base and three cached strengths
(0.5, 0.75 and 1.0) of a 128-layer UNet DoRA adapter reduced peak CUDA
allocations from 6,097 to 4,250 MiB. Nsight Systems measured nine one-step
images with the original VAE allocator. Each strength gave the same bytes
before and after the change, including when selected again after a switch.

**CLIP text encoding on CUDA** now keeps the activations on the device across layers.
It handles causal attention with 64 channels per head, up to 128 tokens, QuickGELU or
erf GELU, and SDXL's penultimate hidden state. Unsupported shapes, exact mode and
`OXINFER_GPU_CHECK=1` use the per-operation path. Set `OXINFER_CLIP_DEVICE_PASS=0`
to select it explicitly. The first use can compile the shared UNet and CLIP module
with NVRTC, which took about 3 s on a DGX Spark with an empty kernel cache.

On that Spark (GB10), SD-Turbo at 512x512 with one step, guidance 0 and seed 42 took
**12.9 ms** for text encoding, down from **88.5 ms**. Median time for the entire image
fell from 394 to 313 ms over 12 warm images per build, alternating the builds in ABBA
order and excluding the first image of each run. The images differed by at most 1 in
255 per channel (85.4 dB PSNR). Across three prompts the largest relative L2 error
of the final hidden state was 2.54e-6 against the per-operation path.

**Dense bf16 layers on CUDA** use a specialized kernel in the UNet, CLIP and ViT
passes. It uses `ldmatrix` for shared-memory reads and accumulates the same three
tensor-core products in float32 as the general kernel. Set
`OXINFER_CUDA_SD_BF16=0` to use the general kernel. On the Spark, after the VAE
and buffer changes below, median SD-Turbo text encoding went from 13.5 to 11.3 ms,
denoising from 104.3 to 87.8 ms, and total time from 270 to 250 ms (512x512,
one step, 14 warm images per build). The output was byte-identical. This path also
avoids compiling the general bf16 module for that model. With both kernel caches
disabled (`CUDA_CACHE_DISABLE=1 OXINFER_KERNEL_CACHE=0`), the first image after load
took 4.59 s, down from 6.82 s in a single comparison.

The kernel now skips one product when every bf16 weight in the matrix is
exactly representable in float16. The other plane of weights is then all
zeros. Both activation planes are kept. Each upload gets its own check
on first use, including matrices replaced by adapters. In a second comparison
on the Spark (20 warm images per build), this reduced median SD-Turbo
denoising from 90.0 to 79.1 ms. The first pass with cached kernels took
9–17 ms longer because it included the check. The final RGB bytes and
the noise predictions at nine sizes from 512 through 1024 were identical.

**Varying image sizes** share one CUDA UNet activation buffer per session. The
planner tracks each tensor through its last use, including skip connections, and
grows storage only when a later layout needs more space. In a single SD-Turbo
session on the Spark, running the text encoder and one UNet pass at each square
size from 512 through 1024 in 64-pixel increments reduced peak CUDA device
allocations from 4,824 to 3,364 MiB (Nsight Systems, including weights). The
noise predictions matched byte for byte at all nine sizes. Warm 512x512 denoising
time was 104 ms in both builds.

**CUDA VAE frame buffers** use the driver's stream-ordered allocator. After
the last use of a frame, later layers can reuse that memory for other
frame sizes. Drivers without memory pools and `OXINFER_VAE_GPU_ASYNC=0`
use the original per-pass pool of buffers matched by size.

SD-Turbo on the Spark used these amounts for temporary buffers. The
stream-ordered columns come from the CUDA pool high-water marks. The
driver returned all reserved bytes at the end of each pass. Median
decode times exclude the first image of each run, with 12 warm images
per mode at 512 and 6 at 1024. The RGB bytes matched exactly.

| Image | Previous buffers | Peak live | Peak reserved | Previous decode | Stream-ordered decode |
|---|---:|---:|---:|---:|---:|
| 512x512 | 1,252.9 MiB | 640.5 MiB | 800 MiB | 152 ms | 146 ms |
| 1024x1024 | 4,963.5 MiB | 2,562 MiB | 3,040 MiB | 740 ms | 691 ms |

**VAE decoding on CUDA** schedules neighboring 3x3 convolution blocks over the same
image region, and computes each pixel's peak magnitude during group norm so scaling
for a convolution reads fewer values. When the pixel count and channel count are
multiples of 64, large single-head attention layers transpose V on the device and
reuse the float32 GEMM and softmax kernels. They process up to 16 MiB of scores at
a time, or one 64-row tile if larger. Small and unaligned shapes still use the
per-operation attention path.

In a separate ABBA comparison on the same Spark with CLIP already on the device,
SD-Turbo's median VAE decode time fell from 210 to 165 ms at 512x512 (16 warm images
per build) and from 1.11 s to 0.71 s at 1024x1024 (8 per build). The RGB output
matched byte for byte at both sizes.

**SD-Turbo end to end on GB10.** The earlier build already ran the UNet
as a whole pass. These medians include CLIP, the UNet, the VAE and returning
the RGB pixels, excluding model load. Both builds used one step, guidance 0,
seed 42 and the same prompt as the SD 1.5 run. Runs alternated in ABBA order,
excluding the first image in each run. The largest change was 1 in 255.

| Image | Warm images per build | Earlier | After CUDA changes | RGB PSNR |
|---|---:|---:|---:|---:|
| 512x512 | 16 | 386 ms | 234 ms | 85.4 dB |
| 1024x1024 | 8 | 1,659 ms | 1,073 ms | 84.6 dB |

**Loading** the float32 checkpoints then took longer than the rest of a Turbo run. Reading a
tensor (and faulting its pages in), turning it into float32, reordering a convolution's kernel
into rows and rounding to bf16 now run over chunks of 256k values on the thread pool instead
of one thread (`sd::ops::Tensors::f32`, `kernel_rows`, `to_bf16_pages`: the same values, the
images bit for bit the same). Under one hold of the lock, after one warm-up run, the two builds
alternated (`--steps 1` at 512x512; "loaded diffusion pipeline in"):

| Pipeline | before | after |
|---|---|---|
| SD-Turbo (3.5 GB float32 UNet) | 3.4-7.4 s | 2.2-2.4 s |
| SDXL-Turbo (10.3 GB) | 6.9-8.4 s | 3.9-4.6 s |
| SDXL base 1.0 (10.3 GB) | 6.7-7.9 s | 3.9-4.2 s |

The rest is the reading itself and what stays serial (the layers one after the other, the
small tensors). The runs before this change had the files in the page cache to varying degrees
(other jobs on the machine read large models in between), which is the spread of the "before"
column.

**Against stable-diffusion.cpp** (master 82c19c8, Metal, flash attention, cond and uncond in one
batch), the same fp16 SDXL base 1.0 files on both sides (stable-diffusion.cpp reads the diffusers
folder's components with `--diffusion-model unet/... --clip_l text_encoder/... --clip_g
text_encoder_2/... --vae vae/...`; its `-m FOLDER` misses `text_encoder_2`), 1024x1024, 20 Euler
steps, guidance 5, M5 Max, 2026-11-26, the GPU shared with other jobs (ranges over interleaved
runs; a sustained run warms the GPU and oxinfer's steps go from 0.47 to 0.61 s within 20 steps):

| | oxinfer (whole-pass UNet plan) | stable-diffusion.cpp |
|---|---|---|
| sampling, 20 steps | 9.6-12.9 s | 18.0-20.4 s (22-28 s with the GPU busier) |
| per step, steady (cond + uncond) | 0.47-0.62 s | 0.83-1.04 s |
| text encoders (both CLIPs, prompt + negative) | 0.18 s | 0.78-1.0 s |
| VAE decode | 0.45-0.50 s | 4.1-4.3 s |
| peak memory footprint | 11.6 GB (weights in bf16, 6.9 GB) | 7.8 GB |

stable-diffusion.cpp decodes the original SDXL VAE in half precision and overflows: without
`--force-sdxl-vae-conv-scale` (or madebyollin's fp16-fix VAE) its image is plain white. oxinfer
runs the VAE in f32 on the CPU path and scales the inputs that leave half's range on the matrix
units, so the original VAE works as it is.

Quality, against diffusers 0.43 in float32 (the fp16 weights upcast, `tools/ref_sdxl.py`, CPU)
on the same initial noise: `torch.randn` of seed 42 on the CPU, which oxinfer reads from the
reference folder (`OXINFER_SD_DUMP`) and stable-diffusion.cpp draws itself with `--rng cpu`. The
two engines' default Euler schedules differ (diffusers' and oxinfer's follow the model's
"leading" timestep spacing, 951 ... 1; stable-diffusion.cpp's `discrete` scheduler its own), so
the like-for-like rows use "trailing" timesteps (999 ... 49): oxinfer `--sampler euler_trailing`,
stable-diffusion.cpp `--scheduler sgm_uniform`, diffusers `timestep_spacing="trailing"`:

| | image vs diffusers (8-bit PSNR) |
|---|---|
| oxinfer, default (leading) | 45.1 dB (text context 1.2e-3, first UNet output 6.2e-4, final latents 1.5e-2) |
| oxinfer, `euler_trailing` | 47.6 dB (latents 9.0e-3) |
| stable-diffusion.cpp, `sgm_uniform` | 44.9 dB |
| stable-diffusion.cpp, default `discrete` (against the trailing / leading references) | 29.4 / 23.2 dB (same picture, other timesteps) |
| oxinfer against stable-diffusion.cpp, both trailing | 43.5 dB |

Both stay close to the float32 reference; oxinfer's gap is mostly the bf16 storage of the
weights (with the reference's weights rounded to bf16 too, the shorter runs of the table above
agree to 68-80 dB), stable-diffusion.cpp's its fp16 weights and activations.

### Community checkpoints

Fine-tunes and merges of SD 1.5 and SDXL load as their base models do, from a diffusers
conversion on Hugging Face. These are in the model catalog (the web GUI's Models view), and each
generated an image here from its repo id, at its defaults (25 steps; guidance 7.5 and Euler
ancestral for SD 1.5, guidance 5 and the repository's scheduler for SDXL) unless noted:

| Model | `--model` | Base | Download |
|---|---|---|---|
| DreamShaper 8 | `Lykon/dreamshaper-8` | SD 1.5 | 4.3 GB |
| Lyriel v1.6 | `frankjoshua/lyriel_v16` (`.bin` weights; v1.2: `Yntec/Lyriel`) | SD 1.5 | 4.3 GB |
| Counterfeit V2.5 | `gsdf/Counterfeit-V2.5` (V3.0: `danbrown/Counterfeit-v3-0`) | SD 1.5 | 4.3 GB |
| Koji v2.1 | `digiplay/Koji_v2.1_diffusers` | SD 1.5 | 4.3 GB |
| DreamShaper XL 1.0 | `Lykon/dreamshaper-xl-1-0` | SDXL | 13.9 GB |
| DreamShaper XL Turbo v2 | `Lykon/dreamshaper-xl-v2-turbo` with `--steps 6 --guidance 2 --sampler euler_a` | SDXL | 13.9 GB |
| AlbedoBase XL v3.1-Large | `John6666/albedobase-xl-v31large-sdxl` (v2.1: `frankjoshua/albedobaseXL_v21`) | SDXL | 6.9 GB (fp16) |
| Hassaku XL (Illustrious) v3.4 | `alwyabdl/Hassaku_XL_Illustrious_v34` (v3.1: `John6666/hassaku-xl-illustrious-v31-sdxl`) | SDXL (Illustrious) | 6.9 GB (fp16) |
| WAI-illustrious-SDXL v17 | `alwyabdl/WAI_Illustrious_v170` (v15: `John6666/wai-nsfw-illustrious-sdxl-v150-sdxl`) | SDXL (Illustrious) | 6.9 GB (fp16) |

These are the newest versions their CivitAI pages list (January 2, 2027; DreamShaper XL's
newest there is its Lightning build, which is not in the list). The repositories in
parentheses were run as well.

**Are the conversions the model?** The last three come from accounts that are not the models'
authors, so their tensors were compared, byte for byte, with the single file CivitAI lists
(its SHA-256 checked first): for WAI v17 and Hassaku v3.4 every tensor of the UNet, the VAE
and both text encoders is in the original, but for `text_projection`, which a conversion
stores transposed. For AlbedoBase XL v3.1 the UNet and both text encoders are the original's
and the VAE is not: the repository ships another VAE (the file Hassaku v3.4's conversion has
too; which VAE it is was not established). The other repositories were not compared.

```sh
oxinfer --model alwyabdl/WAI_Illustrious_v170 --size 1024x1024 \
    -p "1girl, silver hair, kimono, cherry blossoms, masterpiece, best quality" \
    --negative "lowres, bad anatomy, bad hands, worst quality, low quality" -o out.png
oxinfer --model gsdf/Counterfeit-V2.5 --size 512x768 -p "1girl, silver hair, kimono" -o out.png
```

On an RTX PRO 6000 (CUDA, shared with other work, January 2, 2027), 25 steps with guidance:
1.1 s of denoising for a 512x512 SD 1.5 image, 1.5 to 1.7 s at 512x768, 5.3 s for a 1024x1024
SDXL image (0.11 s a UNet pass); loading takes 0.5 s and 1.7 s once the files are in the page
cache. The images were looked at, not compared with diffusers' for these weights: the pipeline
is the one compared above on the base models.

What to know:

- **The anime models** (Counterfeit, Koji, Hassaku, WAI, and Illustrious, NoobAI and Pony
  models generally) are prompted in danbooru tags, with quality tags and a negative prompt.
- **CLIP skip.** SDXL conditions on the penultimate layer of both text encoders.
  For SD 1.5 fine-tunes such as Counterfeit and Koji, use `--clip-skip 2`
  when the checkpoint recommends the normalized penultimate layer.
- **Samplers.** Select `--sampler dpmpp_2m_karras` for DPM++ 2M Karras or
  `--sampler dpmpp_2m_sde_karras` for the stochastic 2M variant.
- **"Turbo" in a name** selects the one-step defaults of SD-Turbo and SDXL-Turbo. DreamShaper
  XL Turbo is a few-step merge, not a one-step model: give it `--steps 6 --guidance 2
  --sampler euler_a` (its page: 4 to 8 steps, CFG 2).
- **Old VAE files.** A VAE saved by diffusers before 0.16 (`query`, `key`, `value`,
  `proj_attn` in its attention block: both Counterfeit repositories) is read as the current
  layout is.
- **New text encoder files.** A conversion made with transformers 5 (the WAI v17 and Hassaku
  v3.4 repositories) saves its first text encoder without the `text_model.` level of names
  and its tokenizers as `tokenizer.json` alone, without `vocab.json` and `merges.txt`: both
  are read, and LoRAs on such an encoder are merged under either naming.
- **Single-file checkpoints are not read**, here as for the base models: a `.safetensors`
  checkpoint from CivitAI, or the one beside the folders in several of these repositories, is
  not loaded (`--model civitai:...` says so). Versions that exist only as a single file
  (AlbedoBase XL v3.1, for one) need a diffusers conversion. The safety checker of a
  repository that has one is neither fetched nor run.
- **LoRAs** go on top as for the base models, [from CivitAI](#loras-from-civitai) too. An
  Illustrious or Pony LoRA is an SDXL LoRA.

### Prompt weighting (compel syntax)

Prompts written for [compel](https://github.com/damian0815/compel) (2.5.1), the prompt-weighting
library people use with diffusers, condition SD 1.x / 2.x and SDXL models the same way here when
the request says so (`src/sd/compel.rs`). It is off by default: plain prompts are read as they
always were (diffusers' own encoding, 77 tokens).

```sh
./target/release/oxinfer --model frankjoshua/albedobaseXL_v13 --prompt-syntax compel \
    -p "a portrait of a woman++ with (red hair)1.2, freckles, (blurry)0.5" \
    --negative "(worst quality, low quality)1.4, watermark" -o portrait.png
```

| Where | How |
|---|---|
| CLI | `--prompt-syntax compel` |
| library | `Params::prompt_syntax = sd::compel::PromptSyntax::Compel`; `Pipeline::text_conditioning` gives the tensors |
| C API | `"prompt_syntax": "compel"` in the options JSON of `oxi_sd_generate` / `oxi_sd_edit_rgb` |
| server | `"prompt_syntax": "compel"` in `POST /v1/images/generations` and `/v1/images/edits` (Stable Diffusion models only) |

`compel` is what `CompelForSD(pipe)` / `CompelForSDXL(pipe)` do (`truncate_long_prompts=False`:
long prompts in several 77-token chunks); `compel-truncate` is `Compel(...)`'s own default
(`truncate_long_prompts=True`: 77 tokens), e.g. `Compel(tokenizer=[tok, tok2],
text_encoder=[te, te2], returned_embeddings_type=PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED,
requires_pooled=[False, True])`. The syntax applies to the prompt and the negative prompt.

The syntax, as compel's parser reads it (the parser here reproduces its pyparsing grammar,
corner cases included):

| Syntax | Meaning |
|---|---|
| `word+`, `word++`, `word-`, `word--` | weight 1.1^n / 0.9^n (no space before the signs; `cat+dog` is one word) |
| `(a phrase)1.3`, `(a phrase)+`, `"a phrase"0.8`, `(a phrase).attend(1.3)` | a weighted group; nested weights multiply. Bare `(a phrase)` does not weight; `(a phrase) 1.3` (space) is text |
| `\(`, `\)`, `\"` | literal characters |
| `("a cat", "a dog").blend(0.7, 0.3)` | a weighted sum of the two conditionings (weights normalized; `.blend(1, 2, no_normalize)` keeps them) |
| `("a cat", "a forest").and()`, `.and(1, 0.5)` | the conditionings one after the other along the tokens, each scaled from the empty prompt's by its weight |
| `a cat.swap(dog)` | compel's prompt-to-prompt: diffusers' pipelines get compel's conditioning of the original text and ignore the edit, so the original text (`a cat`) is what conditions |
| `withLora(name, 0.5)`, `useLora(...)` | parsed and ignored, as `Compel` ignores them |

A1111's `(word:1.3)` is not compel's syntax and is not read as a weight (compel reads it as the
text `word:1 . 3`); neither is it a separate mode here.

What the weights do (compel's `EmbeddingsProvider`, with the defaults of its wrappers):

- each fragment is tokenized on its own; a token of weight `w` becomes `empty + (z - empty) * w`
  where `z` is the encoder's output and `empty` that of the empty prompt (`<bos> <eos> <pad>...`);
  tokens of weight 1 are left as they are;
- a fragment weighted below 1 is also faded out: the prompt is encoded again with that fragment's
  tokens masked out of the attention (`DownweightMode.MASK`; the CLIP encoders here take a key
  mask for this), and the encodings are averaged with weights `1 : tan((1 - w) * pi / 2)` (one more
  encoding per such fragment);
- prompts longer than 75 tokens are cut into 77-token chunks, each `<bos> ... <eos>` and padded,
  after the last `.` before the limit, else the last `,` `;` `:` (or `.`), else the last word end
  (compel's `SplitLongTextMode.SENTENCES`; the wrappers do not copy the first chunk's end token);
- the prompt and the negative prompt are padded to the same length with `empty`;
- SDXL: the penultimate hidden states of both encoders, side by side
  (`PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED`); the pooled embedding is the second encoder's of
  the raw prompt string, weighting syntax included (as compel computes it); SD 1.x / 2.x: the last
  hidden state (`LAST_HIDDEN_STATES_NORMALIZED`);
- an empty SDXL negative prompt is zeros (pooled too), as diffusers does when `CompelForSDXL` is
  called without a negative prompt (`force_zeros_for_empty_prompt`).

Where it differs from compel: compel fails on `.and()` with weights other than 1 under SDXL (it
pads with a tuple), on a prompt that is only `withLora(...)` terms, and on a weight below 1 for a
fragment without tokens; here the first is the same formula as SD 1.x's, the second is the empty
prompt and the third changes nothing.

Verified against compel 2.5.1 with transformers 5.27 and pyparsing 3.3.3 (`tools/ref_compel.py`):

- the parser gives compel's fragments and weights (or fails where compel fails) on 1144 prompts:
  hand-written ones covering every construct and its corner cases, and 1000 random strings of
  syntax pieces (`tests/data/compel_parse.json`, the `parses_like_compel` test), and on 20000 more
  random ones;
- the conditioning of 18 prompt / negative pairs (every construct, prompts of 77 and 154 tokens,
  sentence / phrase / word splits, padding of the shorter side, empty prompts) with AlbedoBase-XL's
  text encoders, against `CompelForSDXL` in float32 with the linear weights rounded to bf16 as
  oxinfer stores them: at most 1.4e-4 off (3.7e-4 in the start token's rows, whose values reach
  786; 9.8e-4 for a non-normalized blend, whose values reach 2357), pooled embeddings 1.5e-5.
  The same with `Compel(..., truncate_long_prompts=True)` over both encoders (`compel-truncate`)
  and with `CompelForSD` over the first encoder alone (the SD 1.x path, last hidden state):
  1.2e-4 and 4.1e-5. Without rounding the reference's weights the difference is that of
  oxinfer's bf16 weights, as with plain prompts (up to 0.1 outside the start tokens);
- a whole AlbedoBase-XL generation (512x512, 4 Euler steps, guidance 5, a 154-token weighted
  prompt and a weighted negative) against diffusers 0.43 fed `CompelForSDXL`'s tensors
  (`tools/ref_sdxl.py --compel --bf16-weights`, same noise): 81.6 dB PSNR on the CPU, 82.1 dB
  with CUDA.

Each fragment weighted below 1 costs one more pass of each text encoder over every chunk (the
text step of the 154-token example above takes 1.4 s instead of 0.3 s); the UNet takes the longer
context of a long prompt as it is.

## Editing images

Give a Stable Diffusion pipeline an image and it edits it instead of starting from noise. What
the edit does follows from the model (the UNet's input channels):

| Model | UNet input | `--init-image` (+ prompt) | `--mask` |
|---|---|---|---|
| timbrooks/instruct-pix2pix, vinesmsuic/magicbrush-jul7 | 8 (latents + image latents) | **instruction edit**: the prompt says what to change | not used |
| stable-diffusion-v1-5/stable-diffusion-inpainting (and other SD inpainting models) | 9 (latents + mask + masked-image latents) | needs a mask | repaints the white part |
| any text-to-image model (SD 1.x / 2.x, SD-Turbo, SDXL, SDXL-Turbo, + LoRAs) | 4 | image-to-image at `--strength` | inpainting by blending |

**Editing with a prompt: InstructPix2Pix.** For "change this picture like so", use
InstructPix2Pix. With the SD 1.5 LCM-LoRA (InstructPix2Pix is a fine-tuned SD 1.5, so the LoRA
fits it) an edit takes 4 UNet passes instead of 60, and the edits look as good:

```sh
./target/release/oxinfer --model timbrooks/instruct-pix2pix --lora latent-consistency/lcm-lora-sdv1-5 \
    --init-image cabin.png -p "make it winter, covered in snow" --steps 4 --guidance 1 -o snowy.png
# Without the LoRA: 20 Euler-ancestral steps, three guided UNet passes each
./target/release/oxinfer --model timbrooks/instruct-pix2pix --init-image cat.png \
    -p "turn the cat into a tiger" --image-guidance 1.5 --guidance 7.5 -o tiger.png
```

`--guidance` (default 7.5) is how strongly the result follows the instruction and
`--image-guidance` (default 1.5) how closely it keeps to the input: each step runs the UNet on
(instruction, image), (no text, image) and (no text, no image) and combines them as diffusers'
`StableDiffusionInstructPix2PixPipeline` does, `uncond + g * (text - image) + ig * (image -
uncond)`. Guidance at or below 1 (as with the LCM-LoRA) turns both off: one pass per step. The
image conditioning is the mode of the VAE encoder's latent distribution, unscaled, concatenated
to the latents.

InstructPix2Pix tends to restyle the whole picture ("add a red car" painted the cabin red in our
test); MagicBrush (`vinesmsuic/magicbrush-jul7`, InstructPix2Pix fine-tuned on human-annotated
local edits, same architecture, CreativeML OpenRAIL-M, PyTorch `.bin` weights which load directly)
added the car and left the rest alone. It is a drop-in alternative at the same 20 guided steps; the
LCM-LoRA does not carry over to it (its scheduler config uses "leading" timesteps, and the 4-step
result was unusable).

**Image-to-image.** With a text-to-image model the image is encoded, noised to `--strength`
(default 0.8) and denoised towards the prompt: as diffusers' `StableDiffusionImg2ImgPipeline`,
the last `int(steps * strength)` steps of the schedule run, starting from `latents + sigma *
noise` at the first of them. Turbo models default to just enough steps for one to run (strength
0.5: 2 steps, 1 run):

```sh
./target/release/oxinfer --model models/sd-turbo --init-image cabin.png --strength 0.5 \
    -p "a cabin in a meadow at sunset, golden hour" -o sunset.png
./target/release/oxinfer --model models/sd-v1-5 --init-image cabin.png --strength 0.6 \
    -p "an oil painting of a cabin in a meadow, van gogh style" -o vangogh.png
```

**Inpainting.** `--mask FILE` marks what to repaint in white (Pillow's luma, binarized at 0.5;
any size, scaled like the image). An inpainting UNet sees the mask and the latents of the image
with the masked part zeroed at every step (diffusers' `StableDiffusionInpaintPipeline`); with a
text-to-image UNet the unmasked area is reset after each step to the input's latents noised to the
next level (diffusers' legacy approach: works, but the seams are weaker). `--strength` defaults to
1 (start from noise in the masked area); below 1 it starts from the noised image as in img2img.

```sh
./target/release/oxinfer --model stable-diffusion-v1-5/stable-diffusion-inpainting \
    --init-image cabin.png --mask cabin_mask.png -p "a red barn" -o barn.png
```

**Sizes.** Without `--size`, an edit runs at the model's area (512x512 for SD 1.5, 768x768 for
SD 2.x) with the input's aspect ratio, each side a multiple of 64 (a 768x512 photo runs at
640x448); with `--size WxH`, at that size. The image and the mask are scaled to cover it (Pillow
bicubic) and centre-cropped; the output has the working size. `--image FILE` is accepted in place
of `--init-image` (the flag the language models use); repo ids of diffusers pipelines download
like other models (`model_index.json`, configs, tokenizer and the fp16 safetensors of each
component; the safety checker and the single-file checkpoints are skipped).

**Library.** `sd::Pipeline::generate_from(&params, &EditInput, progress)` covers all three;
`img2img`, `inpaint` and `edit` (InstructPix2Pix) are shorthands, `edit_kind` says what an input
does with a given model, `edit_size` which size it runs at (`params.width` / `height` 0 pick it),
and `cancel_flag` stops a running generation from another thread. Images are
`video::RgbImage`; with the `oxideav` feature, `EditInput::from_picture` /
`with_mask_picture` take oxideav `Picture`s (any pixel format `Picture::to_rgb` converts), and the
result converts back with `Image::to_video_frame`. `examples/sd_edit.rs`:

```rust
use oxinfer::sd::{EditInput, Pipeline, sched::Sampler};
oxinfer::gpu::init(&oxinfer::platform::detect(), oxinfer::platform::DevicePref::Auto);
let pipe = Pipeline::load(&oxinfer::hf::resolve("timbrooks/instruct-pix2pix", None)?)?;
let image = oxinfer::media::Media::new().load_image("cabin.png".as_ref())?;      // a video::RgbImage
let edit = EditInput::new(image).with_image_guidance(1.5);    // or .with_mask(m), .with_strength(s)
let mut params = pipe.params("make it snowy");                // the model's defaults
(params.steps, params.guidance, params.seed) = (20, 7.5, 1);
(params.width, params.height) = (0, 0);                       // 0 x 0: Pipeline::edit_size
params.sampler = Sampler::EulerAncestral;
let (img, timings) = pipe.generate_from(&params, &edit, &mut |i, n| eprint!("\r{i}/{n}"))?;
```

**C API.** `oxi_sd_load(model, "device=auto;lora=FILE:SCALE;gpu_pass=1", progress, user)`, then
`oxi_sd_generate(s, prompt, options_json, on_image, on_step, user)` with `options_json` such as
`{"init_image": "in.png", "mask": "mask.png", "strength": 0.8, "image_guidance": 1.5, "steps": 4,
"guidance": 1, "seed": 1}` (text to image without `init_image`), or `oxi_sd_edit_rgb(s, prompt,
rgb, width, height, mask_rgb_or_NULL, options_json, ...)` for pixels already in memory;
`oxi_sd_cancel` and returning non-zero from `on_step` stop it (see `include/oxinfer.h`).

**Browser.** Image mode has an InstructPix2Pix preset (with the LCM-LoRA, 4 steps) and, for every
model, an image and a mask upload with the strength or image-guidance setting
(`web_sd_set_input`, `sdSetInput(image, mask, { strength, imageGuidance })` in `oxinfer.js`).

**Agreement.** `tools/ref_sd.py --mode img2img | inpaint | pix2pix` runs diffusers' own
pipelines (Euler scheduler) and records their random draws by role, the initial noise and each
VAE sample, which oxinfer then reads (`OXINFER_SD_DUMP`). Weights rounded to bf16 on both sides,
Metal with `OXINFER_METAL_MMA=0` (the default matrix-unit path rounds activations to half:
about 3e-4 relative, 62-67 dB on the same runs), 512x512, generated test images:

| Edit | Encoder mean | First UNet output | Final latents | Image (rel L2, 8-bit PSNR) |
|---|---|---|---|---|
| InstructPix2Pix, 6 steps, guidance 7.5, image guidance 1.5 | 9.1e-7 | 7.5e-6 | 6.1e-6 | 4.2e-6, 85.8 dB |
| InstructPix2Pix + LCM-LoRA, 4 steps, guidance 1 | 2.1e-6 | 8.3e-7 | 3.1e-6 | 5.8e-6, 86.6 dB |
| SD 1.5 img2img, strength 0.6, 10 steps, guidance 7.5 | 9.1e-7 | 8.0e-6 | 5.7e-6 | 1.5e-5, 79.0 dB |
| SD-Turbo img2img, strength 0.5, 2 steps | 9.1e-7 | 1.7e-6 | 2.8e-6 | 1.7e-5, 77.9 dB |
| SD 1.5 inpainting UNet, strength 1, 10 steps, guidance 7.5 | 1.2e-5 (masked image) | 8.1e-6 | 2.3e-5 | 2.2e-5, 80.0 dB |
| SD 1.5 inpainting UNet, strength 0.75 | 9.1e-7 | 9.9e-6 | 1.3e-5 | 8.8e-6, 81.3 dB |
| SD 1.5 (text-to-image UNet) mask blending, 10 steps | 9.1e-7 | 7.9e-6 | 9.1e-6 | 5.7e-6, 86.1 dB |
| MagicBrush (fp32 `.bin`, "leading" timesteps), 6 steps, guidance 7.5 | 8.1e-7 | 7.5e-6 | 1.0e-5 | 1.1e-5, 84.3 dB |

The encoder's stride-2 convolutions pad one zero row and column after the input only
(`Downsample2D(padding=0)`); `ConvGeom::pad` carries that to the GPU kernels, so the encoder's
convolutions, attention and group norms take the same Metal / CUDA / WebGPU paths as the decoder
(`OXINFER_GPU_CHECK=1`: worst 1.5e-6 relative for the fused norms with `OXINFER_METAL_MMA=0`).

**Timings**, 512x512 on the M5 Max (encode = VAE encoder; the rest as for text to image):

| | Encode | UNet pass | Decode | Whole edit |
|---|---|---|---|---|
| Metal: InstructPix2Pix + LCM-LoRA, 4 steps | 0.43 s | 0.35 s | 0.65 s | 2.5 s |
| Metal: InstructPix2Pix, 20 steps x 3 passes | 0.42 s | 0.33 s | 0.64 s | 21 s |
| Metal: SD-Turbo img2img, strength 0.5 (1 pass) | 0.43 s | 0.26 s | 0.59 s | 1.4 s |
| Metal: SD 1.5 img2img, strength 0.6 (15 steps x 2) | 0.43 s | 0.33 s | 0.60 s | 11 s |
| Metal: inpainting UNet, 25 steps x 2 | 0.47 s | 0.36 s | 0.72 s | 19 s |
| CPU only (18 threads; measured with another 10-core job running, so upper bounds) | 4.2-5.9 s | 3.1-5.5 s | 7.5-9.9 s | LCM edit 38 s, turbo img2img 16 s |
| Browser (Chrome, WebGPU; machine busy): InstructPix2Pix + LCM-LoRA | 3.3 s | 3.0 s | 4.8 s | 20.5 s |

On an idle machine the CPU-only UNet pass is about 0.9 s and the decode 2.9-3.4 s (see Image
generation); the encoder costs about half the decoder. The browser numbers were taken with the
machine loaded too (SD-Turbo text to image took 7.7 s there against 3.2 s quiet), and the
browser output matched the native one.

On a phone the same code runs (iOS and Android cross builds are checked; not measured on a device
for editing): iOS takes the Metal backend like macOS, Android the CPU path. At a few seconds per
CPU UNet pass, the 4-step LCM InstructPix2Pix edit is the realistic choice there; the model needs
about 2 GB of bf16 weights in memory.

**Limits.** SD 1.x / 2.x and SDXL families only (no SD 3 or Flux editing here; no SDXL
InstructPix2Pix); one image per call;
the output has the working size (multiples of 64), not the input's; no paste-back of the
unmasked pixels after inpainting (as diffusers by default: the VAE round trip slightly changes
them); the mask is binary (no feathering); InstructPix2Pix with `--strength` is not a thing
(diffusers has none: it always starts from noise); image guidance needs text guidance above 1, so
the 4-step LCM-LoRA path has no image-guidance knob. Bigger instruction editors
(Qwen-Image-Edit, FLUX.1 Kontext, Step1X-Edit, OmniGen2, BAGEL) need their own architectures;
FLUX.1 Kontext, Qwen-Image-Edit, BAGEL and Step1X-Edit have one, [below](flux.md#flux1-kontext-image-editing-from-instructions-and-flux1-text-to-image),
[after it](qwen-image.md#qwen-image-edit-image-editing-from-instructions-and-qwen-image-text-to-image),
[further on](bagel.md#bagel-image-editing-text-to-image-and-image-understanding-in-one-model) and
[after BAGEL](step1x-edit.md#step1x-edit-image-editing-from-instructions).
