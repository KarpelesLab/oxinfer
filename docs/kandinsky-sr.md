# Kandinsky ImageSR 2.0: super-resolution

Kandinsky ImageSR 2.0 (`kandinskylab/Kandinsky-ImageSR-2.0`; the transformer and pipeline MIT,
the VAE Apache 2.0 from `black-forest-labs/FLUX.1-schnell`; not gated) makes an image 2 or 4
times larger, or enhances it at its own size (x1). It is a 3.95B-parameter transformer on the
FLUX.1 VAE's latents that corrects the latent of the bicubic-upscaled input in one pass: no
prompt, no noise, no seed, no steps. `src/kandinsky_sr/` follows the release's own pipeline
(`kandinsky_image_sr.KandinskyImageSRPipeline` and `KandinskyImageSRBakedTransformer3DModel`,
[github.com/kandinskylab/kandinsky-image-sr](https://github.com/kandinskylab/kandinsky-image-sr),
version 1.1.2), whose blocks are diffusers' `Kandinsky5Transformer3DModel`'s; a folder is
recognised from `model_index.json` (`KandinskyImageSRPipeline`) or `transformer/config.json`.

```sh
# x4 (the default): 8.1 GB download (transformer 7.9, VAE 0.17)
./target/release/oxinfer --model kandinskylab/Kandinsky-ImageSR-2.0 --init-image photo.png -o photo-x4.png
# x2, changing less (creativity 0..8; 4 is the scale's default)
./target/release/oxinfer --model kandinskylab/Kandinsky-ImageSR-2.0 --init-image photo.png --scale 2 --creativity 2 -o photo-x2.png
# x1: the same size, enhanced
./target/release/oxinfer --model kandinskylab/Kandinsky-ImageSR-2.0 --init-image photo.png --scale 1 -o photo-clean.png
```

| Flag | Meaning |
|---|---|
| `--init-image FILE` | the image to upscale (one; `--image` works too); any size |
| `--scale 1\|2\|4` | the output's size over the input's (default 4, the reference's default) |
| `--creativity N` | how much the model changes, 0 to 8: a timestep per level and scale (table below); without it the scale's default, which is level 4 |
| `--one-step-t F` | the timestep itself instead of a level: one of the 26 the model has tables for (not with `--creativity`) |
| `--overlap F` | the fraction of a tile the next one overlaps, 0 to under 1 (default 0.25, the model's) |
| `--quant bf16\|q8\|q4` | precision of the transformer's block matrices (default bf16, as stored) |
| `--device cpu\|cuda\|...` | where it runs (default: the GPU when there is one; see [Speed](#speed)) |
| `--kandinsky-sr KEY=VALUE` | any load option or setting by name (`oxinfer::kandinsky_sr::Options::KEYS`, `Params::KEYS`) |

`-p`, when given, is ignored with a note. `--size`, `--steps`, `--guidance`, `--negative`,
`--strength`, `--mask` and `--lora` are refused.

| Scale | Default `t` | Creativity 0 to 8 |
|---|---|---|
| x1 | 0.05 | 0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118 |
| x2 | 0.15 | 0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30 |
| x4 | 0.244 | 0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38 |

## What runs

- **Tiles.** The model works on 1024 x 1024 output tiles, so on input tiles of 1024, 512 or
  256 pixels at x1, x2 and x4. Tiles start every `int(tile * (1 - overlap))` input pixels (768,
  384, 192), the last one moved back to end at the image's edge. An input smaller than a tile
  is padded by repeating its last row and column, and the padding is cut off the output. The
  number of passes is the number of tiles: one for an input up to 256 x 256 at x4, 25 for
  1024 x 1024 at x4.
- **Upscaling.** Each input tile is scaled to 1024 x 1024 with PyTorch's bicubic filter
  (`F.interpolate(mode="bicubic", align_corners=False)`: `A = -0.75`, no antialiasing, edges
  clamped; `kandinsky_sr::resize_bicubic`) and clamped to [0, 1]. At x1 the tile is used as is.
- **Encoding.** The FLUX.1 VAE's encoder (`crate::flux::vae::VaeEncoder`); the latent is the
  posterior's mean times `scaling_factor` (0.3611), without the `shift_factor` FLUX.1 itself
  subtracts: 16 channels at 128 x 128.
- **Transformer** (`src/kandinsky_sr/transformer.rs`). 50 blocks of 2560 in 20 heads of 128,
  over 4096 tokens (2 x 2 patches of the latent). A block is a self-attention (q / k / v with
  biases, an RMS norm of q and k per head, rotary embeddings on `[t, y, x]` with 32 / 48 / 48
  of a head's 128 dimensions, an image being the frame `t = 0`) and a GELU feed-forward 10240
  wide, each behind a parameter-free layer norm modulated by the timestep and gated. This is
  the visual block of Kandinsky 5 with its text removed: the release was "baked" for the zero
  text the super-resolution model always runs on, so the text encoder, the text blocks and the
  cross-attention are gone, and what they contributed is stored as tables with one row for
  each of 26 timesteps: the timestep embedding (`time_embed_table`), what each block's
  cross-attention added to every token (`xattn_bias_table`), and each block's modulation
  (`visual_modulation_table`). A timestep without a row is refused, as the reference refuses
  it. A bundle whose blocks keep their modulation layer (`baked_visual_modulation: false`)
  loads too; that path ran on a tiny random model only.
- **The rounding of q and k.** diffusers' `Kandinsky5AttnProcessor.apply_rotary` returns q and
  k as bfloat16 whatever precision the model runs in, so they are rounded to bf16 after the
  rotary embedding in float32 too. oxinfer does the same (`SrTransformer::qk_round`). It
  matters for comparisons: see [Verification](#verification).
- **Correction.** One pass gives a flow velocity `v`; the corrected latent is `latent - t v`.
  `t` is the only setting: larger moves further from the input.
- **Decoding.** The corrected latent over `scaling_factor` through the FLUX.1 VAE's decoder
  (`crate::sd::vae::VaeDecoder`), clamped to [-1, 1].
- **Blending.** Each decoded tile is weighted by a Hann window (`0.5 - 0.5 cos(2 pi i / 1024)`)
  along each side, held at 1 over the half of the tile that touches the image's border; the
  output is the weighted mean, then `* 255` truncated to 8 bits as the reference's
  `tensor_to_pil` truncates.

The activations are float32; the weights are the bf16 values as stored (borrowed from the
mapped file; `--quant q8|q4` makes quantized copies of the block matrices at load). The
release itself runs in bfloat16 throughout under autocast, on CUDA.

## Library, server

```rust
let mut pipe = oxinfer::kandinsky_sr::Pipeline::load("kandinskylab/Kandinsky-ImageSR-2.0", Default::default())?;
let mut p = pipe.params(); // x4 at the scale's default timestep
p.scale = 2;
p.creativity = Some(2);
let (img, timings) = pipe.upscale(&image, &p, &mut |tile, tiles| { eprint!("\r{tile}/{tiles}"); true })?; // oxinfer::video::RgbImage in
```

Server: `oxinfer serve --model kandinskylab/Kandinsky-ImageSR-2.0`. The model answers on
`/v1/images/edits` (there is no image in a `/v1/images/generations` request, which is refused):
the uploaded `image` (one) comes back at `scale` times its size. Fields: `scale` (or
`upscale_factor`), `creativity`, `one_step_t`, `overlap`. The route requires `prompt` as for
every model; it is not read. `size` is not read either (the scale sets the size); `steps`,
`guidance`, `negative_prompt`, `strength` and `mask` are refused. `stream` reports every tile,
and a client going away stops the run between tiles. `n` above 1 repeats the same image
(nothing is random). Load options (`quant`, `device`) go in the model spec. There is no C API
entry for this pipeline.

## Verification

Against the release's pipeline (`kandinsky_image_sr` 1.1.2 from GitHub, diffusers 0.43.0,
PyTorch 2.15.0 on the CPU) on the real weights (revision `2b5a3acd` of the repository), with
oxinfer on the CPU (`--device cpu`) unless said otherwise. `tools/ref_kandinsky_sr.py` writes
the reference's stages and `OXINFER_KANDINSKY_SR_DUMP=dir` oxinfer's, and makes oxinfer read
the reference's latent or corrected latent, so each stage is compared on the same input. The
inputs are crops of the model card's poster image scaled down with Pillow. Differences are
relative L2 (maximum absolute difference, largest reference value); PSNR on the float image in
[0, 1] and on the 8-bit one.

Two things about the reference shape what can be compared:

1. **The release runs in bfloat16 and refuses anything else** (its transformer's `forward`
   raises without bf16 autocast). oxinfer computes in float32, so the reference for the
   stage-by-stage comparison is the same modules run in float32: the stored bf16 weights
   exactly, the transformer's `forward` replaced by the same calls on its submodules
   (`--dtype f32` of the script). The release as shipped (`--dtype bf16`, on the CPU) is
   compared at the end.
2. **In float32 the transformer amplifies rounding differences a thousand times**, because q
   and k are rounded to bf16 inside every block (above): a value that falls on the other side
   of a rounding boundary moves by 0.4%. The reference's own output moves by 2.3e-3 (0.16 of
   11.3) when its input latent is multiplied by `1 + 1e-7 noise`, and as much for `1e-6`; the
   difference grows through the blocks (6e-7 after the first, 7e-6 after the fifth, 7.5e-5
   after the tenth, 9.4e-4 after the 25th, 1.6e-3 after the 50th). With that rounding removed
   from the reference the same perturbation moves its output by 1.8e-6. So two correct float32
   implementations agree to about 2e-3 on the transformer's output and no better, and the
   comparison that checks the arithmetic is the one with the rounding off on both sides
   (`--no-qk-round` in the script, `OXINFER_KANDINSKY_SR_QK_ROUND=0` in oxinfer). Removing the
   rounding changes the reference's output by 3.4e-3.

x4 of a 256 x 256 input (one tile, `t = 0.244`):

| Stage | Difference |
|---|---|
| the tile after the bicubic upscale, `[3, 1024, 1024]` | 5.7e-8 (3.6e-7 of 1) |
| the latent (VAE encoder) | 1.5e-4 (0.049 of 4.86), median 1.3e-6 |
| tokens after the first block, on the reference's latent | 1.7e-6 (3.2e-3 of 269) |
| tokens after the 50th block, on the reference's latent | 1.6e-3 |
| the prediction, on the reference's latent | 2.3e-3 (0.165 of 11.3): the reference's own sensitivity |
| the same three with the rounding of q and k off on both sides | 9.9e-7, 2.8e-6, 3.8e-6 (2.8e-4 of 11.3) |
| the decoded tile of that prediction (rounding off) | 118.9 dB; 8-bit 86.8 dB, 0.01% of the bytes differ by 1 |
| VAE decode of the reference's corrected latent | 4.7e-7, 133.9 dB; 8-bit 93.7 dB |
| end to end, rounding off on both sides | 82.8 dB; 8-bit 73.4 dB, 0.28% of the bytes differ, by at most 4 |
| end to end as the model runs (rounding on) | 62.9 dB; 8-bit 58.9 dB, 7.2% of the bytes differ, by at most 21 |
| end to end on CUDA (`--device cuda`, rounding on) | 62.8 dB; 8-bit 58.9 dB, 7.2% of the bytes differ, by at most 16 |

Other scales, sizes and settings, end to end against the float32 reference:

| Run | tiles | Image |
|---|---|---|
| x1, 1024 x 1024, `t = 0.05`, rounding off | 1 | 100.4 dB; 8-bit 83.0 dB, 0.03% of the bytes differ by 1 |
| x2, 512 x 512, `t = 0.15`, rounding off | 1 | 94.1 dB; 8-bit 76.9 dB, 0.13% by 1 |
| x4, 448 x 300 (four overlapping tiles blended), rounding off | 4 | 85.8 dB; 8-bit 74.0 dB, 0.26% of the bytes differ, by at most 3 |
| x4, 200 x 120 (padded to one 256 x 256 tile), rounding on | 1 | 63.0 dB; 8-bit 59.4 dB, 6.2% of the bytes differ, by at most 12 |
| x2, 448 x 300 (padded to one 512 x 512 tile), `--creativity 6` (`t = 0.21`), rounding on | 1 | 67.6 dB; 8-bit 61.6 dB, 4.2% of the bytes differ, by at most 9 |

What the remaining differences are:

- The bicubic upscale, the transformer (with the rounding off) and the decoder agree with the
  reference to float32 rounding on the same input.
- The VAE encoder is where the end-to-end difference without the rounding comes from. It is
  ill-conditioned at 1024 x 1024: the reference's own encoder, given oxinfer's upscaled tile
  instead of its own (5.7e-8 apart), moves its latent by 3.9e-5 (8.8e-3 of 4.86), and run with
  1 thread instead of 32 on the same input by 3.7e-6 (7.9e-4). oxinfer's latent is 1.5e-4 from
  the reference's, with a median difference of 1.3e-6 and a few latent pixels far off (the
  eight largest differences are eight channels of one latent pixel). The encoder's weights are bf16 in this
  release; oxinfer runs them as stored.
- With the rounding on, the transformer's sensitivity (point 2 above) sets the floor: 63 dB.

**The release as shipped.** Run as its model card says but on the CPU (bf16 weights and
activations under CPU autocast; the pipeline accepts that), the release's output is 36.0 dB
from its own modules in float32 (8-bit: 65% of the bytes differ, by up to 137), and its latent
7.7e-2 from the float32 one: bfloat16 activations through the VAE and 50 blocks. oxinfer's
output is 36.0 dB from it too. The release on CUDA, which is how it is meant to run, was not
run here (no CUDA build of PyTorch was installed), so how close its bf16 arithmetic on a GPU
is to either is not known. The pictures of the bf16 run and of oxinfer look the same at a
glance; no perceptual measure was taken.

`--quant q8` and `q4` were run once each (x4 of the 256 x 256 input): 49.5 dB and 31.8 dB from
the float32 reference (see [Speed](#speed)). Not compared with anything: a bundle without baked
modulation on real weights (this repository has none), and images with an alpha channel, an ICC profile or an EXIF orientation (the
reference converts ICC colors to sRGB and applies the orientation; oxinfer's image loader was
not checked for either).

The download: with the repository id as `--model`, oxinfer's hub code fetched
`model_index.json`, the two `config.json` and the VAE's weights into a cache folder emptied of
them; the 7.9 GB transformer file was already there (fetched with curl, its SHA-256 the one the
hub lists) and was taken as it was.

The tests run without weights on a tiny random bundle (`oxinfer::kandinsky_sr::tiny`: 2
blocks of 64, 64-pixel tiles): the three scales, padded and multi-tile inputs, the tile
positions and windows of the reference's `tiling.py`, the timestep of every scale and
creativity level (and of the earlier x1 table), settings by name, a bundle with a modulation
layer, `q8`, refused bundles, and the server's image routes. One of them holds the
reference's output on that bundle (`tools/kandinsky_sr_tiny.py`: the release's pipeline in
float32 on the same files; every 97th byte of the 8-bit image at x4 over three tiles, at x2
and at x1) and requires the same bytes within 1 without the rounding of q and k, within 2
with it.

## Speed

An AMD Ryzen Threadripper 9970X (32 cores, 64 threads, AVX-512; 134 GB RAM) with an NVIDIA
GeForce RTX 5080 (16 GB), the bf16 weights as stored unless said. The machine was shared with
other jobs during the runs (load average 12 to 36); each run held the machine's lock for heavy
jobs. A tile is the same work at every scale: a 1024 x 1024 encode, one transformer pass over
4096 tokens, a 1024 x 1024 decode. The times are per tile.

| Run | tiles | encode | transformer | decode | wall, peak RSS |
|---|---|---|---|---|---|
| `--device cpu`, x4 of 256 x 256 | 1 | 13.7-14.1 s | 18.8-21.1 s | 25.6-28.0 s | 58.9-64.0 s, 11.8 GB |
| `--device cpu`, x4 of 448 x 300 (a comparison run, q / k rounding off) | 4 | 13.1 s | 19.5 s | 25.9 s | 234.8 s, 11.8 GB |
| `--device cpu`, x2 of 512 x 512; x1 of 1024 x 1024 (the comparison runs, q / k rounding off) | 1 | 13.9; 14.6 s | 19.6; 20.8 s | 26.2; 28.0 s | 60.5; 64.4 s, 11.8 GB |
| `--device cpu --quant q8`, x4 of 256 x 256 | 1 | 12.2 s | 18.5 s | 24.5 s | 57.4 s, 16.1 GB |
| `--device cpu --quant q4`, x4 of 256 x 256 | 1 | 12.5 s | 17.9 s | 24.6 s | 56.7 s, 14.0 GB |
| the default device (CUDA), x4 of 256 x 256 | 1 | 0.78 s | 19.3 s | 0.95 s | 21.8 s, 8.5 GB; 12.9 GB on the card |
| CUDA, x4 of 448 x 300 | 4 | 0.74 s | 18.4 s | 0.92 s | 81.1 s, 8.7 GB; 12.9 GB on the card |
| CUDA, x2 of 512 x 512; x1 of 1024 x 1024 | 1 | 0.72; 0.73 s | 18.9; 19.2 s | 0.91 s | 22.0; 21.7 s, 8.5 GB; 12.9 GB on the card |

- On the CPU two thirds of a tile is the VAE (40 s of 60): the encoder and decoder shared with
  the other FLUX-latent pipelines are slow at 1024 x 1024, as [FLUX.2](flux2.md#speed) notes
  for its decoder. PyTorch on the same machine and input (32 threads, same lock) encodes in
  3.3 to 4.5 s and decodes in 6.0 to 7.9 s in float32, and runs the transformer in 25 to 27 s
  (36 to 39 s a tile, 27.9 GB peak RSS); in bf16 as the release runs, 2.2 + 15.2 + 3.3 s
  (20.6 s a tile, 10.6 GB).
- With the CUDA card (the default when there is one) the VAE runs through its existing device
  paths, 0.7 and 0.9 s. The transformer is no faster than on the CPU: its matrix products and
  attention go to the card one operation at a time and the results come back each time (the
  profile of a one-tile run: 7.1 s in attention; over the card's 260 launches, 2.2 s of GPU
  time against 8.2 s copying results out). The output is the same to the comparison's floor
  (62.8 dB against the float32 reference, as the CPU's 62.9 dB; the four tiles 62.9 dB against
  the reference without the rounding).
- The card's memory use rose by 12.9 GB during a run (another process held 2.3 to 2.6 GB of
  the 16 GB, so the card was almost full). What happens on a card with less free memory was
  not tried.
- `--quant q8` and `q4` make quantized copies at load (4.5 and 2.3 GB) while the bf16 file
  stays mapped, so the peak RSS is higher, not lower, and the pass is not faster. The x4
  output is 49.5 dB from the float32 reference with `q8` (8-bit: 28% of the bytes differ, by
  up to 63) and 31.8 dB with `q4` (78%, up to 150).
- The model card's own figures are for an H100: 2.86 s (x2) and 7.96 s (x4) for a
  1024 x 1024 input, eager. A 1024 x 1024 input at x4 is 25 tiles; that was not run here.
- Loading takes 0.1 to 0.2 s with the files in the page cache (they are mapped).

## What is not supported

- The GGUF (`kandinskylab/Kandinsky-ImageSR-2.0-GGUF`) and INT8 ConvRot
  (`kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot`) releases: not downloaded, not tried.
- The un-baked model (a Kandinsky 5 transformer with its text blocks and a text encoder fed
  zeros): the reference pipeline can drive one, oxinfer refuses a transformer without
  `baked_timesteps`.
- Timesteps other than the 26 with tables.
- Tile sizes other than 1024 (the tables are for a 128 x 128 latent; the reference refuses
  others too), several tiles in one pass, and tiles spread over two GPUs
  (`secondary_pipeline`).
- A whole-pass device plan for the transformer: on a GPU its matrix products and attention run
  one operation at a time.
- Kandinsky 6.0 Video Super-Resolution, which the model card points to.
- LoRA files, masks, prompts.
- The reference's color management of the input (ICC to sRGB, EXIF orientation) was not
  checked, and its parallel PNG writer is not reproduced (oxinfer writes PNG its own way).
- The C API.
