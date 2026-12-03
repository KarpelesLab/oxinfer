# FLUX.2 [klein]: text to image and editing from reference images

FLUX.2 [klein] (`black-forest-labs/FLUX.2-klein-4B`, Apache 2.0, not gated) is a 3.9B-parameter
rectified-flow transformer conditioned by Qwen3-4B, on the FLUX.2 VAE's latents. It is
step-distilled: 4 steps, no guidance. The same weights make images from text and edit or
combine reference images. `src/flux2/` follows diffusers' `Flux2KleinPipeline`,
`Flux2Transformer2DModel` and `AutoencoderKLFlux2`; a folder is recognised from
`model_index.json` (a `Flux2...` class) or `transformer/config.json`.

```sh
# text to image: 4 steps, 1024x1024 (16 GB download: transformer 7.8, text encoder 8.0, VAE 0.2)
./target/release/oxinfer --model black-forest-labs/FLUX.2-klein-4B -o fox.png \
    -p "a red fox sitting in a snowy forest, holding a wooden sign that says FLUX"
# editing: --init-image is a reference image, --prompt the instruction; the output takes its size
./target/release/oxinfer --model black-forest-labs/FLUX.2-klein-4B --init-image fox.png \
    -p "make it night, with warm lantern light" -o night.png
# several references ("the fox from the first image next to the ball from the second")
./target/release/oxinfer --model black-forest-labs/FLUX.2-klein-4B --init-image a.png --init-image b.png \
    -p "..." --size 1024x768 -o both.png
# the transformer from a GGUF quant (2.6 GB at Q4_K_M) or from BFL's single file; the text
# encoder, VAE, tokenizer and scheduler then come from --base (default FLUX.2-klein-4B)
./target/release/oxinfer --model unsloth/FLUX.2-klein-4B-GGUF:Q4_K_M -p "..." -o q4.png
./target/release/oxinfer --model black-forest-labs/FLUX.2-klein-4B/flux-2-klein-4b.safetensors -p "..." -o single.png
# quantize the bf16 weights at load instead
./target/release/oxinfer --model black-forest-labs/FLUX.2-klein-4B --quant q8 --text-quant q8 -p "..." -o q8.png
# the same initial noise as diffusers (generator=torch.Generator("cpu").manual_seed(7))
./target/release/oxinfer --model black-forest-labs/FLUX.2-klein-4B --noise torch --seed 7 -p "..." -o same-noise.png
```

| Flag | Meaning |
|---|---|
| `-p TEXT` | the prompt (text to image) or the instruction (editing) |
| `--init-image FILE` | a reference image (repeatable; `--image` works too); each is scaled down to 1024^2 pixels when larger and center-cropped to multiples of 16; at least 64 pixels a side, aspect ratio at most 8 |
| `--size WxH` | output size, floored to multiples of 16 (default: the first reference's size after that crop; text to image 1024x1024) |
| `--steps N`, `--seed N` | 4 steps for a distilled model, 50 for a base one; seed 42 |
| `--guidance F`, `--negative TEXT` | base models: classifier-free guidance (default 4; 1 or less: one pass per step) against the negative prompt (default empty). Distilled models ignore both |
| `--quant bf16\|q8\|q4`, `--text-quant bf16\|q8\|q4` | precision of the transformer's block matrices and of the text encoder when stored as float (default bf16, as stored) |
| `--transformer SPEC` | the transformer from elsewhere: a GGUF file or `org/name:QUANT`, a single safetensors file (BFL or diffusers names), a diffusers folder |
| `--base SPEC` | with a transformer file as `--model`: the pipeline the other parts come from (default `black-forest-labs/FLUX.2-klein-4B`) |
| `--text-encoder SPEC`, `--vae SPEC` | those parts from elsewhere (the VAE: a diffusers folder, or a single file in diffusers' or BFL's layout) |
| `--noise oxinfer\|torch` | the noise generator: oxinfer's (default) or PyTorch's CPU stream |
| `--flux2 KEY=VALUE` | any load option or generation setting by name (`oxinfer::flux2::Options::KEYS`, `Params::KEYS`): `distilled=0` runs a distilled pipeline's folder as a base model, `keep_text_encoder=1` |

`--lora`, `--strength` and `--mask` are refused (see [What is not supported](#what-is-not-supported)).

## What runs

- **Text.** The prompt as a user turn of Qwen3's chat template with thinking off
  (`<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`),
  truncated and padded on the right with `<|endoftext|>` to 512 tokens, through the Qwen3 text
  encoder (`text_encoder/`, a `Qwen3ForCausalLM`: 36 layers of 2560 for the 4B model). The
  conditioning is the residual stream after layers 9, 18 and 27 side by side (transformers'
  `hidden_states[9, 18, 27]`): 512 rows of 7680. The padding is masked as transformers masks it
  (a padding token attends to the prompt's tokens and to no padding, itself included;
  `QwenSession::attend`), and the padding rows are part of the conditioning: the transformer
  attends to all 512. Layers 28 to 36 are not read and not run. The rotary frequencies are
  computed in float32 as transformers computes them (see [Verification](#verification)). The
  text encoder is mapped, run once per call, and dropped (`keep_text_encoder=1` keeps it).
- **Transformer** (`src/flux2/transformer.rs`, on the blocks of `src/flux/transformer.rs`). 3072
  wide, 24 heads of 128, 5 double-stream and 20 single-stream blocks, no biases. Against FLUX.1:
  one set of modulation layers for all blocks (image and text streams of the double blocks, the
  single blocks) instead of one per block; SwiGLU feed-forwards (`silu(gate) * value`, 9216
  wide); single blocks whose q / k / v and feed-forward input are one matrix
  (`attn.to_qkv_mlp_proj`, split by rows at load without copying); no pooled-text vector, and no
  guidance embedding in the Klein models (the timestep embedding alone conditions the
  modulations); rotary embeddings on four axes of 32 at theta 2000: text token `i` at
  `[0, 0, 0, i]`, latent token `(y, x)` at `[0, y, x, 0]`.
- **Latents.** 128 channels at 1/16 of the image size: the VAE's 32 channels in 2 x 2 patches
  (channel `4 c + 2 dy + dx`), normalized per channel with the VAE's batch-norm statistics
  (`(z - running_mean) / sqrt(running_var + 1e-4)`).
- **Editing.** Each reference image is encoded by the VAE (the posterior's mean), patchified
  and normalized the same way, and its tokens are appended to the latent's at
  `[10 k, y, x, 0]` for reference `k` (from 1). The transformer runs over text, latent and
  reference tokens; the velocity of the latent's tokens is kept. The references are clean at
  every step (the same tokens, the step's timestep for all).
- **Sampling.** Euler steps on `linspace(1, 1 / steps, steps)` shifted by `exp(mu)`, with `mu`
  diffusers' `compute_empirical_mu` of the latent's token count and the step count (1.97 for 256
  tokens and 2.03 for 1024 at 4 steps); the timestep given to the model is `1000 sigma`.
- **Guidance.** A distilled model (`is_distilled` in `model_index.json`) runs one pass per step.
  A base model runs the prompt and the negative prompt and combines them as
  `uncond + g (cond - uncond)`; diffusers' pipeline always uses the empty negative prompt,
  `--negative` is oxinfer's addition.
- **Decoding.** The latents de-normalized, unpatchified to 32 channels at 1/8, then the FLUX.2
  VAE's decoder (`post_quant_conv`, 128 / 256 / 512 / 512 channels) through
  `crate::moss_image::Vae`, the decoder [MOSS-Image](moss-image.md) uses. Its float32 weights
  are kept exact.

Weights: the diffusers `transformer/` (bf16, borrowed from the mapping; `--quant q8|q4` makes
quantized copies of the block matrices at load), a single safetensors file in diffusers' names or
in Black Forest Labs' (`flux-2-klein-4b.safetensors`: `double_blocks.N.img_attn.qkv`,
`single_blocks.N.linear1`, `final_layer.adaLN_modulation.1` with its halves swapped; with or
without ComfyUI's `model.diffusion_model.` prefix), and GGUF files in BFL's names (any block
format, used in place). Without a `config.json` the configuration is read from the tensors'
shapes. fp8 and nvfp4 single files are refused with a message.

## The rest of the family

| Model | Status |
|---|---|
| `black-forest-labs/FLUX.2-klein-4B` (distilled; Apache 2.0) | runs; compared with diffusers below |
| its `flux-2-klein-4b.safetensors`, `unsloth/FLUX.2-klein-4B-GGUF` (`Q8_0`, `Q4_K_M` tried) | run as the transformer, the other parts from `--base` (see [Verification](#verification)) |
| `black-forest-labs/FLUX.2-klein-base-4B` (not distilled; Apache 2.0, not gated) | not loaded here. Its `model_index.json` and `transformer/config.json` were read: the same pipeline class, the same transformer configuration and the same file sizes as the 4B, and no `is_distilled`, so it runs with guidance 4 over 50 steps (two passes each). The guidance arithmetic was compared with diffusers on the distilled weights |
| `black-forest-labs/FLUX.2-klein-9B`, `-base-9B` (gated, non-commercial) | not loaded here (no access; their configs could not be read either). Expected to load through the same code: the repository lists the same components with an 18.2 GB transformer and a 16.4 GB text encoder; nothing in `src/flux2/` is fixed to the 4B's sizes, and the loader checks that three layers of the text encoder make the transformer's text width |
| `black-forest-labs/FLUX.2-dev` (gated, non-commercial) | does not run. `Flux2Pipeline` conditions on a Mistral Small 3 encoder (`Mistral3ForConditionalGeneration`, layers 10 / 20 / 30 behind a system message), which is not implemented; the loader says so. Its transformer (diffusers' defaults: 8 + 48 blocks of 6144, a guidance embedding) is the same class: `Flux2Transformer::load` reads a guidance embedder and feeds it the scale, checked on a tiny random model only |
| `black-forest-labs/FLUX.2-small-decoder` | not tried; `--vae` takes a diffusers VAE folder or a single file |
| fp8 / nvfp4 single files | refused with a message |

## Library, server

```rust
let mut pipe = oxinfer::flux2::Pipeline::load("black-forest-labs/FLUX.2-klein-4B", Default::default())?;
let mut p = pipe.params("a red fox in the snow"); // 4 steps for the distilled model
p.references = vec![image]; // editing: oxinfer::video::RgbImage
let (img, timings) = pipe.generate(&p, &mut |i, n| { eprint!("\r{i}/{n}"); true })?;
```

Server: `oxinfer serve --model black-forest-labs/FLUX.2-klein-4B`. `/v1/images/generations` takes
`prompt`, `size`, `n`, `seed`, `steps`, `guidance`, `negative_prompt` and `noise`;
`/v1/images/edits` takes the same with one or several `image` parts, each a reference. `stream`
reports every step, and a client going away stops the run between steps. Load options (`quant`,
`text_quant`, `transformer`, `base`, `vae`, `keep_text_encoder`, `device`) go in the model
spec. There is no C API entry for this pipeline yet.

## Verification

Against diffusers' `Flux2KleinPipeline` (diffusers 0.44.0.dev0 from git, transformers 5.25,
PyTorch 2.15, float32 on the CPU) on the real `black-forest-labs/FLUX.2-klein-4B` weights, with
oxinfer on the CPU (`--device cpu`) and the bf16 weights as stored. `tools/ref_flux2.py` writes
the reference's stages and `OXINFER_FLUX2_DUMP=dir` oxinfer's, and makes oxinfer read the
reference's text states, noise or latents, so each stage is compared on the same input. Prompt
"a red fox sitting in a snowy forest, holding a wooden sign that says FLUX" (29 tokens of 512),
4 steps, the noise of `torch.Generator("cpu").manual_seed(7)`. Differences are relative L2
(maximum absolute difference, largest reference value); PSNR on the float image in [-1, 1]
(peak 2) and on the 8-bit PNG.

| Stage | 256x256 | 512x512 |
|---|---|---|
| text states `[512, 7680]`: the prompt's rows (tokens 1 to 28) | 3.3e-6 (2.0e-4 of 101) | the same prompt |
| text states: the 483 padding rows | 3.5e-5 (1.5e-2 of 263) | |
| one transformer pass (t = 1000) on the reference's text states and noise | 3.9e-6 (6.4e-5 of 7.99) | 5.3e-6 (1.4e-4 of 7.32) |
| latents after 4 steps on the reference's text states and noise | 2.8e-5 (1.1e-3 of 10.4) | 2.6e-5 (1.3e-3 of 9.38) |
| that image | 101.8 dB; PNG 80.0 dB, 0.07% of the bytes differ by 1 | 103.6 dB; PNG 80.2 dB, 0.06% by 1 |
| VAE decode of the reference's latents | 4.6e-7, 136.9 dB; PNG 93.3 dB | 3.7e-7, 139.2 dB; PNG 94.3 dB |
| end to end (oxinfer's text encoder, `--noise torch --seed 7`): first velocity | 5.8e-5 | 1.3e-4 |
| end to end: latents after 4 steps | 4.7e-4 | 8.3e-4 |
| end to end: image | 79.3 dB; PNG 68.0 dB, 1.0% of the bytes differ, by at most 2 | 74.5 dB; PNG 65.3 dB, 1.9%, at most 2 |

Editing ("turn the blue circle into a red apple", a 256x256 input, 256x256 output, 4 steps;
512 text + 256 latent + 256 reference tokens per pass):

| Stage | |
|---|---|
| reference tokens `[256, 128]` (VAE encoder, patchify, batch-norm statistics) | 4.9e-6 (3.0e-5 of 3.55) |
| one transformer pass on the reference's text states and noise | 2.6e-6 (2.6e-5 of 6.53) |
| latents after 4 steps on them, and that image | 3.1e-6; 125.1 dB; PNG 87.1 dB |
| end to end | 102.4 dB; PNG 81.6 dB, 0.04% of the bytes differ by 1 |
| reference tokens of a 1500x1100 input (scaled to 1195x876 with Lanczos, cropped to 1184x864: 3996 tokens) | 4.8e-5 (5.0e-4 of 4.75) |
| one pass with them (256x256 output; the reference's text states and noise); latents after 2 steps; image | 1.8e-5; 3.2e-5; 99.8 dB, PNG 77.4 dB |

Guidance: no base model was downloaded. The distilled weights run as a base model's on both
sides (`--flux2 distilled=0 --guidance 4`; `is_distilled=False` and `guidance_scale=4` in the
reference: two passes per step against the empty prompt, 3 steps, 256x256), end to end with
oxinfer's own text states for both prompts: the first conditional velocity is 5.8e-5 away, the
latents 2.3e-3, the image 61.4 dB (PNG 58.3 dB, 6.8% of the bytes differ, by at most 15). The
weights are not trained for guidance and the picture is oversaturated; the comparison is of
the arithmetic.

What the remaining differences are:

- The transformer and the VAE agree with the reference to float32 rounding on the same input.
- The text states of the prompt's tokens do too. The padding rows are 10 times further apart,
  and that is the network: perturbing the reference's own input embeddings by a relative 1e-6
  moves its prompt rows by 0.9e-6 to 1.0e-6 and its padding rows by 1.6e-5 (layers 18 and 27;
  2.9e-6 at layer 9): 16 times more.
- The end-to-end difference is those padding rows: the reference's own transformer given
  oxinfer's text states moves its first velocity by 5.8e-5, which is the end-to-end figure.
- Qwen3's rotary frequencies matter at this precision. transformers computes
  `1 / theta^(2i / dim)` in float32; rounded from float64 (as oxinfer's Qwen models do) 24 of
  the 64 values are one ulp off, which is nothing at a prompt's positions and up to about
  5e-5 rad of rotation at position 511: the padding rows were 7.1e-5 away and the first velocity
  1.5e-4 before `src/flux2` computed them in float32 (one of the 64 still differs from PyTorch's
  vectorized `pow`).

The noise of `--noise torch` is PyTorch's: the end-to-end rows start from the seed, not from the
reference's dumped noise. The schedule (`sigma` 1, 0.9554, 0.8771, 0.7041 at 256 tokens; 1,
0.9581, 0.8840, 0.7175 at 1024) is checked against the reference's in the unit tests to 2e-7.

Other weights, at 512x512 on the reference's text states and noise (so the transformer alone
differs), against the same float32 reference:

| Transformer | first velocity | image after 4 steps (PNG) |
|---|---|---|
| `black-forest-labs/FLUX.2-klein-4B/flux-2-klein-4b.safetensors` (BFL names, bf16) | 5.3e-6 | 80.2 dB; the same file, byte for byte, as with the folder's `transformer/` |
| `unsloth/FLUX.2-klein-4B-GGUF:Q8_0` | 1.3e-2 | 34.4 dB |
| `unsloth/FLUX.2-klein-4B-GGUF:Q4_K_M` | 0.11 | 21.8 dB |

and with oxinfer's own text encoder (the reference's noise): `--quant q8 --text-quant q8` has the
text states 1.6e-2 and the first velocity 0.11 away (24.9 dB after 4 steps), `--quant q4
--text-quant q4` 0.11 and 0.26 (18.0 dB). The Q8_0 GGUF transformer on exact text states is
1.3e-2 away, which suggests most of the q8 run's difference is its text encoder's; the two were
not run apart. In all four the picture is the same fox, sign and forest with details moved.

The tests run without weights on a tiny random release (`oxinfer::flux2::tiny`): text to image,
an edit with two references, a base model's guidance and negative prompt, the padded prompt's
mask (a padding row equals a single padding token run at that position over the prompt alone),
single-file transformers in diffusers' and BFL's names (bit-identical velocities to the
folder's), a guidance embedder, `q8`, and the server's two image routes.

## Speed

An AMD Ryzen Threadripper 9970X (32 cores, 64 threads, AVX-512; 134 GB RAM), CPU only
(`--device cpu`), the bf16 weights as stored, 4 steps. The machine was shared with other jobs'
builds and tests during the runs (load average 12 to 20); each run held the machine's lock for
heavy jobs. A pass is one transformer forward over the text, latent and reference tokens; a
distilled model runs one per step.

| Run | tokens per pass | per pass | 4 steps | VAE | wall, peak RSS |
|---|---|---|---|---|---|
| 256x256 | 512 + 256 | 2.2-2.5 s | 8.7-9.8 s | decode 1.8-1.9 s | |
| 512x512 | 512 + 1024 | 4.2-4.5 s | 17-18 s | decode 6.6-7.3 s | |
| 1024x1024 | 512 + 4096 | 17.3 s | 69.0 s | decode 27.8 s | 99.6 s, 11.5 GB |
| edit, 256x256 from a 256x256 reference | 512 + 256 + 256 | 2.8 s | 11.2 s | encode 1.0 s, decode 1.6-1.8 s | |
| edit, 256x256 from a 1184x864 reference (2 steps) | 512 + 256 + 3996 | 16.2 s | | encode 13.0 s | |
| edit, 1024x1024 from a 1024x1024 reference | 512 + 4096 + 4096 | 40.1 s | 160.5 s | encode 13.0 s, decode 27.6 s | 203.5 s, 11.6 GB |
| 512x512, `--quant q8 --text-quant q8` | 512 + 1024 | 4.1 s | 16.3 s | decode 4.4 s | 28.1 s, 23.7 GB |
| 512x512, `--quant q4 --text-quant q4` | 512 + 1024 | 4.1 s | 16.3 s | decode 4.4 s | 24.9 s, 19.5 GB |
| 512x512, GGUF Q8_0 transformer (text states from a file) | 512 + 1024 | 4.6 s | 18.4 s | decode 6.9 s | 27.2 s, 5.4 GB |
| 512x512, GGUF Q4_K_M transformer (text states from a file) | 512 + 1024 | 4.3 s | 17.4 s | decode 6.6 s | 25.5 s, 3.7 GB |
| 512x512 from two references (1024x1024 and 256x256) | 512 + 1024 + 4352 | 20.9 s | 83.7 s | encode 13.4 s, decode 6.2 s | |

The text encoder (27 layers over 512 positions) takes 0.8 to 3.6 s per prompt once its files are in
the page cache. The peak RSS counts the mapped weight files (the transformer's 7.8 GB and the
text encoder's 8.0 GB are used in place; the text encoder is dropped before the first step).

diffusers on the same machine and inputs (float32, 32 PyTorch threads, same lock): 3.8 s per
step at 256x256, 6.8 s at 512x512, 4.6 s for the 256x256 edit, 24.0 s with the 3996 reference
tokens, 3.0 s for the text encoder; its VAE decodes in 0.36 s at 256x256 and 1.8 s at 512x512,
where oxinfer's takes 1.8 s and 7 s: the decoder (shared with [MOSS-Image](moss-image.md), its
float32 weights kept exact) is slow here, over a quarter of a 1024x1024 run. Why was not looked
into.

### On CUDA

The transformer runs as one device plan per pass on CUDA: [FLUX.1](flux.md#whole-passes-on-cuda)'s
(`src/cuda_flux.rs`, `crate::gpu::dit::FluxModel` with `swiglu`), with a SwiGLU kernel beside
its GELU one (`fx_swiglu`: the feed-forward's first layer writes the gate rows then the value
rows, the second layer and the single blocks' output projection read half that width), the
three shared modulation vectors repeated into its per-block table (computed once a pass), no
biases (its zero run), the text entering already embedded as Qwen-Image's does, and the
reference tokens as more image tokens. Its products take the default split operands (float32
results to rounding); `OXINFER_FLUX_INPUTS=half` gives single halves. `OXINFER_FLUX_DEVICE_PASS=0`
keeps the per-operation path (every matmul and attention a round trip through host memory,
which is what ran before). The text encoder runs first and is dropped before the first step,
so the 7.8 GB transformer has the card to itself; the VAE decoded on the device before this
already ([`src/sd/vae/dev.rs`](stable-diffusion.md)).

December 2026, one RTX 5080 (16 GB, 2.5 GB of it used by the desktop) beside the CPU above,
shared with other jobs; `oxinfer --model black-forest-labs/FLUX.2-klein-4B --device cuda -p "a
red fox sitting in a snowy forest, holding a wooden sign that says FLUX" --seed 42`, 4 steps,
the weights in the page cache, before and after interleaved:

| Size | | text | denoise (per pass) | VAE decode | wall |
|---|---|---|---|---|---|
| 512x512 | per operation | 1.3-1.4 s | 18.3-18.5 s (4.57-4.62 s) | 0.2 s | 21.3-21.8 s |
| | whole passes | 1.3-1.4 s | 2.6 s (0.43 s on the device) | 0.2 s | 5.7-6.1 s |
| 1024x1024 | per operation | 1.5 s | 60.6 s (15.2 s) | 0.9 s | 64.8 s |
| | whole passes | 1.3-1.4 s | 6.6-6.8 s (1.42 s on the device) | 1.0 s | 10.6-11.2 s |

The first pass also uploads the transformer's weights (about 1 s of the denoise). The images
of the two paths differ by at most 1 of 255 in any value (81.6 dB at 512x512, 80.0 dB at
1024x1024; 0.05% and 0.07% of the values differ). A small random network with SwiGLU MLPs
(`cuda::flux::tests::swiglu_passes_match_definition`) passes the same bounds against a float64
evaluation as the GELU one (relative L2 under 2e-5 with split operands, 5e-3 with halves, with
and without Chroma's mask).

## What is not supported

- FLUX.2 [dev] (its Mistral text encoder; see the table above) and its prompt upsampling.
- LoRA files (`--lora` is refused): FLUX.2's module names differ from FLUX.1's and the single
  blocks' fused matrix needs its own row mapping.
- fp8 / nvfp4 single-file transformers.
- Inpainting (`Flux2KleinInpaintPipeline`), masks, image to image by noising the input
  (`--strength`), and the key-value cache variant for references (`Flux2KleinKVPipeline`): the
  references run through every pass.
- Batches: one image per pass (`n` on the server runs one after the other).
- A whole-pass plan on Metal: Metal's FLUX.1 plan has no SwiGLU kernel and declines these
  passes (the shared kernels then take the matmuls and the attention one operation at a time;
  not timed).
- The C API.
