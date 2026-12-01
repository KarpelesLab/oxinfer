# Chroma: text to image

Chroma1-HD (`lodestones/Chroma1-HD`) is an 8.9B-parameter text-to-image model derived from
FLUX.1 [schnell]. oxinfer runs it through the FLUX.1 pipeline (`src/flux/`, see
[FLUX.1](flux.md)), following diffusers' `ChromaPipeline` and `ChromaTransformer2DModel`; what
differs from FLUX.1 is in `src/flux/chroma.rs`. A diffusers Chroma folder, or a Chroma GGUF
transformer, switches oxinfer to it:

```sh
# 40 steps, guidance 3 against the negative prompt (27.5 GB download, bf16)
./target/release/oxinfer --model lodestones/Chroma1-HD -o shop.png \
    -p "A cozy bookshop on a rainy evening, warm light in the window, photograph" \
    --negative "low quality, ugly, unfinished, out of focus, deformed, blurry, flat colors"
# the transformer as a GGUF quant (5.4 GB at Q4_0); T5, the VAE, the tokenizer and the scheduler
# then come from lodestones/Chroma1-HD (--base), without its 17.8 GB transformer
./target/release/oxinfer --model silveroxides/Chroma1-HD-GGUF:Q4_0 --text-quant q8 \
    -p "a red fox sitting in the snow, photograph" --size 1024x768 --steps 30 -o fox.png
# quantize the bf16 checkpoint at load instead (q8 / q4), T5 included
./target/release/oxinfer --model lodestones/Chroma1-HD --quant q8 -p "..." -o out.png
```

| Flag | Meaning |
|---|---|
| `-p TEXT` | the prompt |
| `--negative TEXT` | what the guidance steers away from (default: the empty prompt) |
| `--guidance F` | classifier-free guidance scale, default 3; at 1 or less there is no negative pass (half the time per step) |
| `--steps N`, `--seed N` | 40 steps; seed 42 |
| `--size WxH` | output size, rounded down to multiples of 16 (default 1024x1024) |
| `--quant bf16\|q8\|q4` | transformer precision when stored as float; `--text-quant` sets T5's (default: `--quant`) |
| `--transformer SPEC` | a transformer replacing the folder's: a GGUF file or `org/name:QUANT` |
| `--base SPEC` | with a GGUF `--model`: where T5, the VAE, the tokenizer and the scheduler come from (default `lodestones/Chroma1-HD` for a Chroma transformer) |
| `--inputs split\|half` | CUDA: the operands of the transformer's whole passes, pairs of halves (`split`, the default) or single halves (2.2 times as fast, a pass 3e-4 to 1.4e-3 off; see [Speed and memory](#speed-and-memory)) |

The defaults (40 steps, guidance 3) are the model card's example; diffusers'
`ChromaPipeline.__call__` defaults are 35 steps at guidance 5. To the server it is an image
model like FLUX.1 (the registry's FLUX kind: `POST /v1/images/generations` with `steps`,
`guidance`, `negative_prompt`, `seed`, `size`; the model catalog of `--models` and of the web
GUI lists it), and the C API's `oxi_flux_*` functions and `flux::Pipeline` load it
(`Options::guidance` is the guidance scale, `Options::negative_prompt` the negative prompt).

Not implemented: image inputs (image to image and inpainting, diffusers'
`ChromaImg2ImgPipeline` / `ChromaInpaintPipeline`; `/v1/images/edits` and `--init-image` answer
with an error), and Chroma pipeline or transformer classes other than `ChromaPipeline` and
`ChromaTransformer2DModel`, which are refused at load. `--text-encoder`, `--vae` and `--lora`
take FLUX.1's code paths and were not tried with Chroma.

## What differs from FLUX.1

The repository is a diffusers pipeline (`model_index.json`: `ChromaPipeline`) with
`transformer/` (`ChromaTransformer2DModel`, 19 double + 38 single blocks of width 3072, bf16 in
two shards), `text_encoder/` (T5 v1.1 XXL, bf16), `tokenizer/` (the SentencePiece `spiece.model`,
no `tokenizer.json`), `vae/` (the 16-channel FLUX autoencoder) and `scheduler/`; a single-file
`Chroma1-HD.safetensors` (17.8 GB) sits beside them (not fetched, not tried). The T5 shards,
the VAE and `spiece.model` have the sha256 of the files in `unsloth/FLUX.1-Kontext-dev`.

| | FLUX.1 | Chroma | Where |
|---|---|---|---|
| text encoders | CLIP-L (pooled vector) + T5-XXL | T5-XXL only, no pooled vector | `flux::Pipeline::load` (`clip` is `None`) |
| T5 padding | attended like any token | masked out of T5's attention with the tokenizer's mask (the states of the padding positions are still computed and used) | `T5Encoder::forward_masked` |
| tokenizer | `tokenizer.json` | built from `spiece.model` the way transformers converts a T5 tokenizer (Unigram pieces + 100 `<extra_id_N>`, `Precompiled` normalizer, Metaspace, `</s>` appended) | `flux::spiece` |
| modulation | per block, a linear layer on the timestep + guidance + pooled-text embedding (3.3B parameters in all, by the model card) | one approximator (`distilled_guidance_layer`: 64 -> 5120, five residual blocks of RMS norm, linear, SiLU, linear, then 5120 -> 3072; 0.28B parameters) run on 344 rows, one per modulation vector: `[timestep features (16) \| guidance features of 0 (16) \| modulation index features (32)]`; rows 0..114 are the single blocks' shift / scale / gate, 114..228 the double blocks' image streams, 228..342 their text streams, 342..344 the head's shift and scale | `chroma::Approximator`, `approximator_input`, `block_order` |
| blocks | double / single stream blocks | the same blocks reading given modulations | `DoubleBlock::forward_mods`, `SingleBlock::forward_mods` |
| attention mask | none | a token mask over `[text; image]`: 1 for the prompt, the first padding token and every image token, 0 for the rest of the padding. diffusers passes it as a float `mask[i] * mask[j]`, which PyTorch's `scaled_dot_product_attention` adds to the scores: a pair of kept tokens gets +1, any pair with a masked token +0. Masked padding is thus attended `e` times less by the kept tokens, not excluded, and masked tokens attend everything unbiased. oxinfer reproduces this | `chroma::text_mask`, `sd::ops::attention_bias` |
| guidance | distilled (an input of the model), one pass per step | classifier-free: a pass for the prompt and one for the negative prompt per step, `uncond + g (cond - uncond)`, when `g > 1`; the approximator runs once per step for both | `flux::Pipeline::render_chroma` |
| scheduler | `linspace(1, 1/steps)` shifted by `mu` (resolution-dependent) | the same sigmas under the config's constant `shift = 3` (`use_dynamic_shifting` is false; the pipeline computes `mu` and the scheduler does not use it) | `flux::sched` (unchanged) |
| VAE, 2x2 packing, RoPE (axes 16 / 56 / 56, text at 0) | | the same | `flux::vae`, `flux::rope` |

The approximator's RMS norms are `torch.nn.RMSNorm` without an `eps`, which PyTorch replaces by
the machine epsilon of the tensor's type: oxinfer uses float32's (1.19e-7), as the float32
reference does. (In bfloat16, as the model card's example runs it, that default is bfloat16's
epsilon, 7.8e-3; not run here.)

## Weights

| Repository | What | Size | License |
|---|---|---|---|
| lodestones/Chroma1-HD | the whole pipeline, diffusers layout | 17.8 GB transformer + 9.5 GB T5 + 0.17 GB VAE (bf16) | Apache 2.0 (model card) |
| silveroxides/Chroma1-HD-GGUF | the transformer as GGUF in the original layout, Q2_K to Q8_0 and BF16 | 3.4 GB (Q2_K), 5.4 GB (Q4_0), 9.7 GB (Q8_0) | Apache 2.0 (model card) |

`--model lodestones/Chroma1-HD` fetches the component folders (27.5 GB), not the single-file
checkpoint. A GGUF file with `distilled_guidance_layer.*` tensors is recognized as Chroma (the
files say `general.architecture = flux`, like FLUX.1's), and its other components come from
`--base` (default `lodestones/Chroma1-HD`); a Chroma transformer over a FLUX.1 base is refused,
and a FLUX.1 one over a Chroma base by the same check. A single safetensors file in the
original layout is detected the same way (not tried). GGUF weights run in their own format (the
quantized blocks zero-copy from the mapped file; the Q4_0 file stores the approximator as
BF16). `--quant q8|q4` quantizes the blocks of the bf16 checkpoint at load; the approximator is
kept as stored either way, since its 344 output rows steer every block. Of the GGUF files, Q4_0
is the one that was run; `--quant q8` and `--quant q4` were each run once at 512x512 (q4 with 4
steps gives the prompt's scene with a coarse grain; how far q8 / q4 at load are from bf16 was
not measured), and `--text-quant q8` with the Q4_0 GGUF and with `--quant q4`.

## Agreement with diffusers

`tools/ref_chroma.py` runs diffusers 0.43 / transformers 5.24 / PyTorch 2.15 (CPU) stage by stage
on the same inputs and noise, and `OXINFER_FLUX_DUMP=dir` writes oxinfer's stages; float32 on
both sides, oxinfer on the CPU (`--device cpu`), the bf16 checkpoint as stored. Prompt "a red fox
sitting in the snow, photograph" (12 tokens), negative prompt "low quality, blurry" (6 tokens),
512x512 (1536 tokens per pass), 4 steps, guidance 3:

| Stage | max abs diff (max abs value) | rel L2 |
|---|---|---|
| T5-XXL states with the attention mask, 512 positions: prompt / negative | 9.5e-6 (2.39) / 8.6e-6 (2.41) | 8.1e-6 / 1.5e-5 |
| text masks (13 and 7 kept tokens of 512) | 0 | 0 |
| approximator output, 344 x 3072, first step | 1.4e-4 (31.0) | 2.2e-6 |
| after the first double block: image / text stream | 1.9e-4 (55.5) / 2.1e-4 (118) | 2.4e-6 / 3.8e-6 |
| after the last single block (image tokens) | 0.49 (4677) | 8.4e-6 |
| velocity of the first step (t = 1000): prompt / negative prompt | 1.5e-5 (5.29) / 1.7e-5 (5.67) | 2.5e-6 / 2.5e-6 |
| velocity of the fourth step (t = 500), from oxinfer's own latents: prompt / negative | 7.3e-3 (4.62) / 9.8e-2 (4.59) | 1.7e-4 / 2.2e-3 |
| latents after 4 steps | 0.13 (3.68) | 6.0e-3 |
| VAE decode of oxinfer's latents | 1.7e-5 (1.04) | 7.9e-7 (95.3 dB) |
| image, end to end | 0.18 | 9.1e-3 (53.4 dB, 8-bit) |

The first step agrees to float32 rounding in every stage, which also settles how the mask acts:
in diffusers itself, the same pass with the mask as a boolean (masked pairs excluded) is 0.22 /
0.19 (prompt / negative prompt, rel L2) from the pass with the float mask the pipeline builds,
and the pass without a mask 0.060 / 0.088. The later steps agree less, and that is the network, not the port: at the fourth step, perturbing diffusers' own
inputs by a relative 1e-6 (Gaussian) moves its float32 output by 4.9e-5 (latents perturbed) and
1.1e-3 (text states perturbed) for the prompt, and by 1.8e-3 and 2.9e-3 for the negative prompt;
at the first step the same perturbations move it by 2.0e-6 / 1.6e-5 and 9.0e-7 / 2.7e-7. The
transformer amplifies rounding differences about a thousandfold once the latents carry an
image, so two correct float32 implementations differ by about 1e-3 per pass there, and the
53 dB after 4 steps is that drift (the pictures are the same to the eye).

The GGUF path against diffusers' own GGUF loader (`--transformer FILE.gguf` of the reference;
`silveroxides/Chroma1-HD-GGUF` Q4_0, same prompts, 512x512, first step): approximator 2.2e-6,
first double block 2.4e-6 / 3.8e-6, last block 1.1e-5, velocities 2.7e-6 (prompt) and 2.4e-6
(negative prompt).

Other devices, same run, against the same float32 reference (the approximator and the T5
attention run on the CPU on every device; CUDA has the matmuls and the masked attention on the
GPU, Vulkan the matmuls):

| Device | first double block | last block | first-step velocities | after 4 steps |
|---|---|---|---|---|
| CPU | 2.4e-6 / 3.8e-6 | 8.4e-6 | 2.5e-6 / 2.5e-6 | 53.4 dB |
| CUDA (RTX 5080) | 2.4e-6 / 4.1e-6 | 1.1e-5 | 2.9e-6 / 2.4e-6 | 54.5 dB (57.2 dB against the CPU run) |
| Vulkan (RTX 5080) | 2.4e-6 / 3.8e-6 | 1.2e-5 | 3.5e-6 / 2.4e-6 | 53.9 dB |

Metal was not run: there the transformer takes the block-by-block path (FLUX.1's whole-pass
device plan has no mask, so Chroma does not use it), with the matmuls on the GPU and the masked
attention on the CPU.

The CUDA row is the per-operation path, which the bf16 checkpoint still takes on a 16 GB card.
Since December 2026 a transformer whose weights fit the card runs as whole device passes there
([FLUX.1](flux.md#whole-passes-on-cuda)), the mask as a rank-one bias on the attention kernel's
scores. With the Q4_0 GGUF at 512x512 (same prompts, the CPU run's text states): the
velocities of the first step are 4.2e-6 / 1.3e-6 from the CPU path's (the per-operation path:
1.5e-6 / 1.0e-6) and the image after 4 steps 59.0 dB from the CPU's (58.4 dB); against
diffusers 0.35 with its GGUF loader in float32 (PyTorch 2.9, CPU, the same noise) the first
step is 7.0e-6 / 2.9e-6 and the fourth, from the device's own latents, 2.2e-4 / 9.4e-4. With
`--inputs half` (single-half operands) the first step is 5.9e-4 / 2.8e-4 from the CPU path's
and the image after 4 steps 40.9 dB. `--quant q8` whole passes against the CPU with `--quant
q8`: 1.0e-5 / 1.4e-6, 51.4 dB after 4 steps (`half`: 1.3e-3 / 4.3e-4, 37.8 dB).

FLUX.1 itself is unchanged by the shared code: FLUX.1 [dev] (city96's Q4_0 GGUF) and FLUX.1
Kontext [dev] (bf16 diffusers folder), text to image at 256x256, 2 steps, give bit-identical
T5 states, pooled vectors, velocities, latents and images before and after, on the CPU and on
CUDA.

## Speed and memory

A 64-core AVX-512 x86-64 machine (134 GB RAM) with an RTX 5080 (16 GB, 2.3 GB of it in use by
other processes), shared with other jobs during the runs. A step is two transformer passes (the
prompt's and the negative prompt's); 1024x1024 has 4608 tokens per pass, 512x512 1536.

| Run | per pass | per step | max RSS | peak GPU memory |
|---|---|---|---|---|
| CPU, bf16, 1024x1024 (2 steps) | 34.9 s | 70 s | 28.9 GB | |
| CUDA, bf16, 1024x1024 (6 steps) | 30.9 s | 62 s | 29.1 GB | 13.1 GB |
| CUDA, Q4_0 GGUF + `--text-quant q8`, 1024x1024 (20 steps), per operation (before December 2026) | 26.1 s | 52 s | 22.4 GB | 13.0 GB |
| CUDA, Q4_0 GGUF + `--text-quant q8`, 1024x1024 (40 steps), whole passes | 2.24 s | 4.6 s | 23.5 GB | 13.6 GB |
| CUDA, Q4_0 GGUF, 1024x1024, whole passes with `--inputs half` (2 steps, text states from files) | 1.02 s | | 8.3 GB | 9.5 GB |
| CUDA, `--quant q8`, 1024x1024, whole passes (2 steps, text states from files); per operation 26.3 s | 2.22 s | | 45.0 GB | 13.7 GB |
| CPU, bf16, 512x512 | 9.9 s | 20 s | | |
| CPU, Q4_0 GGUF, 512x512 | 9.2 s | 18 s | | |
| CPU, `--quant q4 --text-quant q8`, 512x512 | 9.4 s | 19 s | 35.7 GB | |
| CUDA, bf16, 512x512 | 9.8 s | 20 s | 26.4 GB | 12.8 GB |
| CUDA, Q4_0 GGUF, 512x512, per operation (before December 2026) | 9.1 s | 18 s | 14.7 GB | 6.9 GB |
| CUDA, Q4_0 GGUF, 512x512, whole passes / with `--inputs half` (text states from files) | 0.64 s / 0.30 s | | 6.3 GB | 6.9 GB |
| CUDA, `--quant q8`, 512x512, per operation (before December 2026) | 8.7 s | 17 s | 40.0 GB | 11.7 GB |
| CUDA, `--quant q8`, 512x512, whole passes (text states from files) | 0.64 s | | 42.0 GB | 12.0 GB |
| Vulkan, bf16, 512x512 | 9.5 s | 19 s | | |

Encoding the two prompts takes 6-9 s (T5-XXL over 512 positions, twice) and the VAE decode of a
1024x1024 image 6 s when the device has memory left for it, 14-25 s otherwise. At the default 40
steps a 1024x1024 image with the Q4_0 GGUF takes 212 s on this machine since December 2026 (the
40-step row: 5.8 s for the two prompts, 183 s for the 80 passes and the approximator, 16.4 s of
VAE decode), where the per-operation path needed about 35 to 47 minutes (extrapolated from its
rows; the longest run made with it was the 20-step one, 17.7 minutes). The max RSS counts the
mapped weight files (bf16 and GGUF weights are used in place); `--quant q8` reads the bf16 files
once and keeps quantized copies.

Since the same month the VAE decodes on the device with its activations kept there and the
prompt and the negative prompt go through T5 in one batch
([FLUX.1](flux.md#around-the-passes-on-cuda)): `--model silveroxides/Chroma1-HD-GGUF:Q4_0
--device cuda --negative "blurry, low quality" --size 1024x1024 --steps 3 --seed 42` (6 passes,
bf16 T5) went from 31.8 s to 25.4 s of wall time: text 8.01 to 7.55 s, the passes 14.82 to
14.64 s (2.44 s each), the VAE decode 6.50 to 0.90 s, the peak GPU memory 11.6 to 8.9 GB; the
two images differ by at most 1 of 255 (91.5 dB). The decode times in the paragraph above
(6 s, 14 to 25 s without device memory, 16.4 s in the 40-step run) are the per-layer path's.

On CUDA the transformer runs as whole device passes when all of its weights fit the card
([FLUX.1](flux.md#whole-passes-on-cuda): the per-pass times above are the device's, the
profile and the fallbacks are there): a GGUF quant or `--quant q8|q4` on 16 GB, 12 times as
fast as the per-operation path at 1024x1024 and 26 times with `--inputs half`. The two passes of
a guided step run one after the other on the same device weights; they are not batched (the
products are already bound by the tensor cores at one sequence). The bf16 checkpoint (17.8 GB)
does not fit a 16 GB card: it keeps the per-operation path (each matmul and each attention a
round trip through host memory, part of the weights on the CPU), which is no faster than this
CPU (9.5 s per pass at 512x512), and a line says so; it was not run on a larger card. On a
discrete GPU that cannot hold T5 and the transformer together, T5's weights go to the device
for each encode and leave it afterwards (kept there, T5's 9.3 GB filled the 16 GB card before
the transformer's first layer was uploaded).

What the runs looked like (not committed): with whole passes on CUDA, 1024x1024, 40 steps,
guidance 3, the Q4_0 GGUF, the prompt below with the negative prompt of the example above gives
a sharp photograph-like dark shopfront in the rain at dusk, a painted sign in cursive lettering
that reads roughly "loves olibookshop", lit shelves and stacks of books behind the window panes,
a lantern over the door, a potted plant, and a ginger cat sitting on the wet pavement under the
window (awake, not asleep on books). With the per-operation path, 1024x1024, 20 steps,
guidance 3, the Q4_0 GGUF on CUDA, "A cozy bookshop on a rainy evening seen from the street, warm light in the window, a
ginger cat asleep on a stack of books, a hand-painted sign above the door, photograph" gives a
sharp photograph-like dark green shopfront on wet pavement, lit shelves of books, a ginger cat
asleep on books in the window and a painted sign whose lettering reads "Bot of Bokshops" (no
text was asked for). The same prompt at 6 steps with the bf16 checkpoint has the same scene,
soft and grainy, with an illegible sign; 512x512 at 4 steps ("a red fox sitting in the snow,
photograph") is a recognizable fox with coarse texture, the same picture as diffusers' from the
same noise.
