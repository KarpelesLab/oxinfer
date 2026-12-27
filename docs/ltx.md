# Video with sound: LTX-2.5 and LTX-2.3

`Lightricks/LTX-2.5` is a 22B audio-video diffusion transformer: a prompt (and optionally images)
becomes a video with a 48 kHz stereo soundtrack. oxinfer runs the release's pipelines
(github.com/Lightricks/LTX-2's `ltx_pipelines`: `distilled`, `ti2vid_*` with the dev transformer,
`ti2vid_two_stages_hq`, `a2vid_two_stage`, `retake`, `t2a_one_stage`, the DFR temporal rounds)
from its split files: `src/ltx/`. Its predecessor `Lightricks/LTX-2.3` (public, single-file
checkpoints, Gemma 3 12B as the text encoder) runs the same pipelines: [LTX-2.3](#ltx-23).

```sh
# text to video: 768x512, 121 frames (5 s at 24 fps), the two-stage distilled pipeline
./target/release/oxinfer --model Lightricks/LTX-2.5 \
    -p "A golden retriever running through a sunny meadow, cinematic lighting" \
    --size 768x512 --frames 121 -o dog.mp4
# image to video: the image is the first frame
./target/release/oxinfer --model Lightricks/LTX-2.5 --init-image first.png \
    -p "The camera slowly dollies out as wind moves through the grass" -o clip.mp4
# no --frames: the duration head picks the length from the prompt
./target/release/oxinfer --model Lightricks/LTX-2.5 -p "..." -o clip.mp4
# one stage at the full size (no spatial upsampler; sides multiples of 32)
./target/release/oxinfer --model Lightricks/LTX-2.5 -p "..." --size 384x256 --frames 25 --one-stage -o small.mp4
# the dev transformer, guided (ti2vid_two_stages: 30 guided steps at half the size, then the
# distilled LoRA's 3 steps at the full size; without --distilled-lora one guided stage)
./target/release/oxinfer --model Lightricks/LTX-2.5 --transformer dev --distilled-lora -p "..." -o dev.mp4
# the HQ pipeline (res2s sampler, 15 guided steps, the distilled LoRA at 0.25 then 0.5)
./target/release/oxinfer --model Lightricks/LTX-2.5 --transformer dev --distilled-lora --hq -p "..." -o hq.mp4
# audio to video: the video made for a soundtrack, which is kept (its length unless --frames)
./target/release/oxinfer --model Lightricks/LTX-2.5 --audio song.wav -p "A singer on a stage..." -o sing.mp4
# retake: seconds 1.5 to 3 of a video regenerated, the rest kept
./target/release/oxinfer --model Lightricks/LTX-2.5 --video clip.mp4 --retake 1.5:3 -p "..." -o retake.mp4
# text to audio (the dev transformer)
./target/release/oxinfer --model Lightricks/LTX-2.5 --transformer dev --audio-only --frames 121 -p "Rain on a tin roof" -o rain.wav
```

The release repository is gated (accepting its terms shares the account's contact details), so
oxinfer fetches its files from the public mirror `comfyicu/LTX-2.5` (the same files, checked
against the mirror's LFS hashes): `--model Lightricks/LTX-2.5` and `--model comfyicu/LTX-2.5`
download only what a run reads, 39.7 GB by default:

| part | file | size |
|---|---|---|
| transformer (distilled, ComfyUI int8 ConvRot) | `diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors` | 21.5 GB |
| text encoder (Gemma 4 12B and the projections, int8 ConvRot) | `text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors` | 15.4 GB |
| video VAE (convolutional) | `vae/ltx-2.5-video-vae-conv-bf16.safetensors` | 1.45 GB |
| or the diffusion video decoder (DiffVAE, `--vae diff`; its encoder is the convolutional VAE's) | `vae/ltx-2.5-video-vae-bf16.safetensors` | 1.47 GB |
| audio VAE, vocoder, bandwidth extension | `vae/ltx-2.5-audio-vae-bf16.safetensors` | 0.36 GB |
| spatial x2 latent upsampler | `latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors` | 1.0 GB |
| duration head | `model_patches/ltx-2.5-duration-head-bf16.safetensors` | 3.8 MB |

`--model DIR` takes a folder in the release's layout, `--model FILE` one of its transformer
files (the other parts from the folder above it).

| flag | |
|---|---|
| `--size WxH` | multiples of 64 (the first stage runs at half the size), 32 with `--one-stage`; default 768x512 |
| `--frames N` | rounded down to `8 k + 1`; without it the duration head's prediction (1 to 20 s), or 121 without the head |
| `--fps F` | the frame rate (default 24): the positions the transformer sees and the soundtrack's length |
| `--seed N` | the noise seed (`--noise torch`: PyTorch's CPU generator; the reference draws on its device, so a seed does not reproduce its videos) |
| `--init-image FILE` | the first frame (`--strength F`, default 1: kept as is) |
| `--last-image FILE` | the last frame (a guide image, below) |
| `--image FILE@FRAME[:STRENGTH]` | an image for pixel frame `FRAME` (repeatable; 0 is the first frame) |
| `--one-stage` | the distilled schedule at the full size, no upsampler |
| `--temporal-upscale`, `--temporal-rounds N` | twice (N = 2: four times) the frames and the rate, the release's DFR temporal rounds (fetches the temporal upsampler, 0.26 GB) |
| `--no-audio` | no soundtrack decoded (the audio stream is denoised anyway: the model is joint) |
| `--transformer int8\|bf16\|nvfp4\|dev\|dev-bf16\|FILE` | the transformer file (default the distilled int8 one; `distilled`: the release's default distilled file; LTX-2.3's: [below](#ltx-23)) |
| `--distilled-lora` | the release's distilled LoRA (rank 450, 8.9 GB) on the dev transformer |
| `--lora FILE[:SCALE]` | an LTX-2.x LoRA (repeatable) |
| `--exact-attention` | the video self-attention in float32 on Metal (slower; default half operands) |
| `--text-bf16` | fetch the bf16 text encoder (26.3 GB) instead of the int8 one |
| `--vae conv\|diff` | the video decoder: the convolutional VAE (default) or the diffusion decoder ([below](#the-diffusion-decoder-diffvae)) |
| `--text-encoder FILE`, `--vae FILE`, `--audio-vae FILE`, `--upsampler FILE`, `--temporal-upsampler FILE`, `--duration-head FILE` | parts from elsewhere |
| `--sigmas a,b,..,0`, `--stage2-sigmas a,..,0` | other schedules than the distilled ones (or the guided `--steps`) |
| `--eta F` | the ancestral sampler's noise (1, the distilled pipeline's for LTX-2.5; 0: plain Euler, the guided, audio-to-video and text-to-audio pipelines', and LTX-2.3's distilled one) |
| `--steps N` | the guided first stage's steps (default 30, `LTX2Scheduler`) |
| `--cfg F`, `--audio-cfg F` | classifier-free guidance of each stream (default 3 and 7; 1: off) |
| `--negative TEXT` | the CFG pass's prompt (default the release's `DEFAULT_NEGATIVE_PROMPT`) |
| `--stg F`, `--audio-stg F`, `--stg-blocks L\|all`, `--audio-stg-blocks L` | spatio-temporal guidance: the self-attention of blocks `L` skipped (default 1 on block 28; 0: off) |
| `--rescale F`, `--audio-rescale F` | rescale toward the prompt pass's spread (default 0.7) |
| `--modality-scale F`, `--audio-modality-scale F` | guidance away from the pass without audio-video cross-attention (default 3; 1: off) |
| `--skip-step N`, `--audio-skip-step N` | guide one step in `N + 1` (default every step) |
| `--guidance-mode auto\|on\|off`, `--no-guidance` | guidance on or off whatever the transformer (auto: the dev transformer's) |
| `--refine-audio` | the guided pipeline's second stage denoises the soundtrack again (default: the first stage's kept, as the reference) |
| `--enhance-prompt`, `--prompt-enhancer MODEL` | rewrite the prompt first with a Gemma 4 instruct model (default the reference's, `google/gemma-4-E2B-it`; [below](#the-prompt-enhancer)) |
| `--image-crf N` | the H.264 CRF conditioning images are re-compressed at first (default the model's: 18 for LTX-2.5; 0: as they are) |
| `--audio FILE`, `--audio-start S`, `--audio-max-duration S` | audio to video ([below](#audio-to-video)) |
| `--video FILE --retake START:END`, `--keep-audio`, `--keep-video` | a retake of seconds `START` to `END` ([below](#retake)) |
| `--audio-only` | text to audio ([below](#text-to-audio)) |
| `--hq`, `--sampler euler\|res2s`, `--distilled-lora-strengths A,B` | the HQ pipeline, its sampler, the distilled LoRA's strength per stage ([below](#the-hq-pipeline-res2s)) |
| `--noise oxinfer\|torch\|files:DIR` | the noise source (`files:DIR`: the generator seeded `s` reads `DIR/noise_{s}.f32`, for comparisons with the reference) |
| `--device cpu` | everything on the CPU |
| `-o FILE` | `.mp4` (H.264 and AAC), `.webm` (VP9 and Opus), `.avi`, `.webp` or a PNG sequence with a WAV, as for [MiniMax-H3](video.md) |

## What runs

1. **Text** ([`text.rs`](../src/ltx/text.rs)): `<bos>` and the stripped prompt's tokens (at most
   1024) through the text encoder (transformers' `gemma4_unified` Gemma 4 12B: 48 layers, sliding
   and global attention, `attention_k_eq_v`; oxinfer's Gemma 4); all 49 hidden states RMS-normed
   per token and interleaved (`FeatureExtractorV2`), the two aggregate projections (to 4096 for
   video, 2048 for audio); then the transformer's two connectors (8 blocks each over 1024 rows:
   the prompt's rows, then 128 learned registers repeated; RoPE over the row index; a final RMS
   norm). The reference left-pads the tokens to 1024 with an attention mask: that leaves the
   prompt's rows as computed here (relative RoPE, a 1024-token window).
2. **Stage 1** at half the size: noise (video, then audio: 25 latents a second), eight forwards on
   `[1, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0]` with the ancestral Euler
   sampler (eta 1: an Euler step to `sigma_down`, renoised to the next sigma; its own noise
   generator, seeded `seed + 10000`).
3. **Spatial upsampler** (the latents un-normalized by the VAE's statistics, doubled in height and
   width, normalized again), then **stage 2** at the full size: video and audio latents noised to
   `sigma = 0.909375` and three forwards on `[0.909375, 0.725, 0.421875, 0]` (noise seed
   `seed + 20000`).
4. **Decoders**: the convolutional video VAE ([`vae.rs`](../src/ltx/vae.rs)) or the diffusion
   decoder ([`diffvae.rs`](../src/ltx/diffvae.rs), [below](#the-diffusion-decoder-diffvae)), the audio VAE
   decoder (a stereo 64-bin mel spectrogram), the BigVGAN v2 vocoder (16 kHz) and its bandwidth
   extension to 48 kHz ([`audio.rs`](../src/ltx/audio.rs)); the soundtrack cut to the video's
   length (it is a little shorter: `4 n - 3` mel frames for `n` latents, as in the reference).

The transformer ([`dit.rs`](../src/ltx/dit.rs)): two streams (video 4096 wide, 32 heads of 128;
audio 2048, 32 heads of 64) through 48 blocks of self-attention (split RoPE over time, y and x,
or time), text cross-attention (the context rows with a shift / scale of their own), audio-to-video
and video-to-audio cross-attention (RoPE over time), and a GELU feed-forward, each with AdaLN
shift / scale / gate from the row's timestep; every attention normalizes its queries and keys
over all heads and scales each head by `2 sigmoid(to_gate_logits(x))`. Rows of a latent frame an
image conditions have timestep `(1 - strength) sigma` and keep their clean latents after each
step. The first latent frame's rows get the learned keyframe embedding.

Images are first re-compressed as the reference does (`load_conditioning_still`: cropped to even
sides, one H.264 intra picture, decoded back; the compression the model was trained against),
then resized to cover the canvas (bilinear) and center-cropped, then encoded by the VAE
encoder. Frame 0 replaces the first latent frame, as the reference's `ImageReplace`; an image for
any other frame (`--last-image`, `--image FILE@FRAME`) is appended as guide rows, as the
reference's `VideoConditionByKeyframeIndex`: its clean latents at that frame's time, with the
image's strength, dropped after each stage.

The re-compression's CRF comes from the VAE's `model_version` as in the reference (`detect_params`:
LTX-2.4 and later 18, earlier 33). oxideav's H.264 encoder has constant-QP rate control only, so
the picture is coded at QP `CRF + 5`: the frame QP x264 (`-preset veryfast`, the reference's
PyAV encode) gives a lone intra picture at that CRF (measured: CRF 10 / 18 / 25 / 33 give QP
15 / 23 / 30 / 38 with adaptive quantization off, on any content); x264's adaptive quantization
then moves single macroblocks' QP, which oxideav's encoder does not do. On three test images the
result is as far from the original as x264's (PSNR 39.1 / 44.2 / 26.6 dB against x264's 38.4 /
39.1 / 26.4) and 38.6 / 39.6 / 36.5 dB from x264's own output.

### The prompt enhancer

`--enhance-prompt` (`enhance_prompt: true` or a model name in the server and C API,
`Params::enhance_prompt`) runs the release's prompt enhancer ([`enhance.rs`](../src/ltx/enhance.rs),
`LTXGemmaTextEncoder.enhance_t2v` / `enhance_i2v`): LTX-2.5's own text encoder is not an instruct
model, so as in the reference a separate Gemma 4 instruct model (default E2B-it, any Gemma 4 chat
model oxinfer runs with `--prompt-enhancer`) rewrites the prompt with the release's system prompts
(`gemma4_t2v_system_prompt.txt`, `gemma4_i2v_system_prompt.txt`, Apache-2.0, copied from the LTX-2
repository), greedily, up to 600 tokens; with a first-frame image, the image goes first in the user
turn; then `clean_response`. "a cat plays piano in a jazz bar" became a 160-word caption (shot
sizes, camera push-in, the music's tone) in 2 s with E2B-it on Metal; the video follows it. As
the reference's `generate(no_repeat_ngram_size=5)`, no 5 tokens appear twice in the sequence, the
system prompt and the user's prompt included (`ChatConfig::no_repeat_ngram`,
`sampler::NoRepeatNgram`: transformers' `NoRepeatNGramLogitsProcessor`; for any chat model too:
`--no-repeat-ngram N`, the request field `no_repeat_ngram_size`, the C API's `no_repeat_ngram`
setting and the web GUI's chat settings).

### The dev transformer: guidance

A dev transformer (`--transformer dev`, `dev-bf16`, or a `*-dev-*` file) runs the release's
`ti2vid_*` pipelines: the first stage takes `--steps` (30) plain Euler steps on `LTX2Scheduler`'s
schedule, each step guided (`MultiModalGuider`): besides the prompt's pass, a pass on the negative
prompt (CFG), one with the self-attention of block 28 skipped (STG: the value projection straight
to the output projection, no gate) and one without the audio-video cross-attention (modality),
four transformer passes a step; per stream

```text
pred = cond + (cfg - 1) (cond - uncond) + stg (cond - perturbed) + (modality - 1) (cond - isolated)
pred *= rescale std(cond) / std(pred) + 1 - rescale     (std over the rows being denoised)
```

with the release's parameters for LTX-2.3 and later (which LTX-2.5's `model_version` selects):
video CFG 3, audio CFG 7, STG 1 on block 28, rescale 0.7, modality 3. With the distilled LoRA
(`--distilled-lora`) the first stage runs at half the size with the LoRA off, then the spatial
upsampler and the LoRA's 3 unguided steps at the full size, the first stage's soundtrack kept
(`ti2vid_two_stages`; `--refine-audio` denoises it again); without it, one guided stage at the
full size (`ti2vid_one_stage`). The dev transformer with the distilled LoRA and `--one-stage`
runs the distilled schedule instead (the LoRA makes it a distilled model). The distilled LoRA
is switched per stage, read at run time: on the GPU one copy of its side paths (float16, 8.9 GB)
serves every strength, each update's rank columns scaled by its strength now
(`gpu::dit::Lin::side_gains`, `ltx_side_gain`), and none run while it is off.

As the release's loader (`LoRAFuser`: `W += strength B A`), a LoRA's updates are not scaled by
the file's `lora_alpha` metadata: the distilled LoRA's says 450, the rank of its largest updates,
and its smaller ones (the attention gates' rank 32, the timestep embedders' 256, the patchify
layers' 128) are applied as they are (a module's own `.alpha` key, kohya's files, still scales
its update). Before, those were scaled by `450 / rank` (14 times for the gates), and the gates'
updates were left out on Metal: the dev transformer with the distilled LoRA was 0.23 (CPU) and
3.1e-2 (Metal) from the reference on two blocks; it is now 2.8e-6 / 8.5e-5 (the table below).

### Audio to video

`--audio FILE` (`audio_input` in the server and the C API, `Params::audio_input`) runs the
release's `a2vid_two_stage` ([`audio_enc.rs`](../src/ltx/audio_enc.rs)): the video is made for a
soundtrack that stays as it is.

- The waveform (any file oxideav decodes; `--audio-start S`, `--audio-max-duration S` pick a
  window, as `decode_audio_from_file`) is resampled to 16 kHz as
  `torchaudio.functional.resample` does (a Hann-windowed sinc of 6 zero crossings, rolloff 0.99,
  in float32), turned into the stereo log-mel spectrogram of `AudioProcessor` (torchaudio's
  `MelSpectrogram`: 1024-point centered frames every 160 samples, reflect padding, magnitudes,
  64 Slaney mel bins up to 8 kHz with Slaney's norm, `log(max(m, 1e-5))`) and encoded by the
  audio VAE's encoder (`AudioEncoder`: causal 2-D convolutions as the decoder's, two residual
  blocks per level, stride-2 convolutions between levels, the means of `conv_out` normalized by
  the per-channel statistics). A mono file is used for both channels (the reference needs two).
- Without `--frames`, the clip lasts as long as the audio (`num_frames_from_audio_duration`:
  `int(seconds fps)`, at most 1024, snapped to `8 k + 1`); with it, the audio is cut to the clip.
  The latents are cut (or zero-padded) to the clip's `audio_latents`.
- Both stages keep those latents frozen (timestep and sigma 0, noised at scale 0 so the noise
  stream is the reference's); with the dev transformer the first stage is guided on the video only
  (the audio guider has the default parameters; the CFG pass sees the prompt's own audio context),
  the second runs the distilled LoRA. The written soundtrack is the source waveform itself (at its
  own rate), cut to the clip (`replace_chunks_audio`).

### Retake

`--video FILE --retake START:END` (`video_input`, `retake_start`, `retake_end`; `Params::retake`)
runs the release's `RetakePipeline`: seconds `START` to `END` of a video are regenerated from the
prompt and the rest kept.

- The source's frames (cut to `8 k + 1`, and to multiples of 32 pixels; the reference refuses
  other sizes) are encoded whole as `video_latent_from_file` does:
  `VideoEncoder.tiled_encode` with `TileSizeConfig.default()` (tiles of 80 frames sharing 24,
  causal: each after the first starts a latent frame earlier; 768 pixels sharing 64 in height and
  width; trapezoidal blending in latent units; `vae::VideoEncoder::encode_tiled`). Its soundtrack
  goes through the audio encoder (above); a source without one gets a new soundtrack.
- `TemporalRegionMask`: a latent frame (its pixel span with the causal first frame) or an audio
  latent whose time span meets the window is noised and denoised, the rest keeps its latents.
- One stage at the source's size and rate: the distilled schedule with plain Euler steps (the
  reference's retake has no ancestral sampler), guided on `--steps` with the dev transformer.
- `--keep-audio` / `--keep-video` (`regenerate_audio` / `regenerate_video` false) keep that
  stream whole: frozen, noised at scale 0 (the reference noises a frozen stream at scale 1 before
  freezing it, so its kept stream would be noise).

Decoding: oxideav's YUV to RGB conversion rounds where FFmpeg's swscale (the reference's PyAV)
truncates: the frames differ by +0.34 of a level on average, which moves the encoded latents by
2 % (rel L2); fed the same frames, the encoding matches to 4.5e-6.

### Text to audio

`--audio-only` (`audio_only`) runs `t2a_one_stage`: the audio stream alone (no video rows, so no
audio-video cross-attention), with the dev transformer guided on the audio (CFG 7, STG on block
28, rescale 0.7, no modality guidance) over `LTX2Scheduler`'s schedule; the length from `--frames`
(`frames` / `seconds` in the server and C API) or the duration head on the audio context alone. The whole decoded soundtrack is
written (`-o FILE.wav`; the server returns the WAV, the C API writes `out_wav`). On Metal the
transformer session runs the audio stream alone (the video stream's blocks and the audio-video
cross-attention left out): 0.1 s a pass for 5 s of audio (1.1 s on the CPU kernels); 2 s of
audio, 4 guided steps, are 1.3e-3 (latents) and 30 dB (waveform) from the CPU path.

### The HQ pipeline: res2s

`--hq` (`hq`, `Params::hq`) takes `ti2vid_two_stages_hq`'s settings: the res2s sampler (`--sampler
res2s`, `sampler`) in both stages, 15 guided steps on `LTX2Scheduler`'s schedule shifted for the
first stage's latent tokens, video CFG 3 / rescale 0.45 / modality 3, audio CFG 7 / rescale 1 /
modality 3, no STG, and the distilled LoRA at 0.25 in the first stage and 0.5 in the second
(`--distilled-lora-strengths A,B`); the second stage denoises the soundtrack
again alongside the video, but the first stage's is the one decoded (as in the reference).

`res2s_audio_video_denoising_loop` (`legacy_mode`, bong iterations, eta 0.5): per step the
denoised rows at sigma, a midpoint at `sqrt(sigma next)` by the exponential integrator
(`a21 = c2 phi_1(-h c2)`, `h = log(sigma / next)`), SDE noise there, the anchor refined by
fixed-point iterations while `h < 0.5`, the denoised rows at the midpoint, the step
(`b2 = phi_2(-h) / c2`, `b1 = phi_1(-h) - b2`) and SDE noise again; a last evaluation at 0.0011
replaces the final step to 0. Two transformer evaluations a step. The noise comes from two
generators seeded -1 and 9999 (in each stage), every draw normalized to zero mean and unit
variance; the arithmetic is in float64 as the reference's on the CPU. The LoRA's strength is read
at run time, on the CPU and on Metal (one copy of its side paths for both strengths).


### Temporal upscaling: the DFR rounds

`--temporal-upscale` (`--temporal-rounds 2`: twice) runs the release's temporal rounds
(`dfr_pipeline.py`, `dfr_stages.run_one_temporal_round`; [`dfr.rs`](../src/ltx/dfr.rs)):

1. The clip is made on a keyframe canvas: its length padded to whole segments of 24 or 32 frames
   (`resolve_canvas`: the one padding least, ties to 32), with a generated keyframe slot at each
   segment border (`VideoGeneratedKeyframeSlots`: a latent frame of rows per keyframe at one pixel
   frame's time, with the learned keyframe embedding, denoised with the clip; in the second stage
   started from the first stage's slots, upsampled).
2. Each round doubles the latent frames with the temporal upsampler (and the rate; the transformer's
   positions use 60 fps above 30, `conditioning_fps`) and splits the canvas at the keyframe borders
   into `2^round` tiles (`TemporalTilePlan`), each denoised alone on `[0.975, 0.909375, 0.725,
   0.421875, 0]` with the ancestral sampler at eta 0.5 (noise seed `seed + 1000 round + tile`):
   the keyframes at its borders as guides at strength 0.95, a new slot in the middle of each
   segment (started from the nearest latent frame), the first stage's soundtrack of its window
   frozen (resampled to the tile's length). A tile after the first starts on the keyframe plane
   before its border, followed by the previous tile's frames up to the border, all pinned
   (`tile_prefix`, `lead_in_carryover`): the tiles meet on known frames, no blending.
3. The tiles are stitched; every keyframe plane carries over to the next round. The canvas'
   padding is cut at the end: `(frames - 1) 2^rounds + 1` frames.

The release's DFR pipeline runs its second stage with a detailing IC-LoRA that is not among the
release's files (its `detailing_lora` argument is required); here the second stage is the
distilled pipeline's (with the slots), and the shipped soundtrack its refined one. Frame-to-frame
change across a tile border is like anywhere else in the clip (384x256, 49 -> 97 frames: mean
absolute difference 6.1 at the border, 4.3 to 6.3 elsewhere).

## The diffusion decoder (DiffVAE)

`--vae diff` (the server's and the C API's option `vae=diff`, `Paths::video_vae` naming the file
in the library) decodes with the release's "diffusion video decoder"
(`ltx_core.model.video_vae.DiffusionVideoDecoder`, `NADiffusionDecoder` in the file's config), a
neighborhood-attention transformer instead of convolutions:

- stages 1 to 4: the latents un-normalized, a linear `conv_in` to 2048 channels, blocks of RMS
  norm, 3D neighborhood attention (64-wide heads, absolute RoPE over each row's frame, row and
  column with 16 / 24 / 24 of the head's dimensions; windows 3x7x7, 3x7x7, 3x5x5, 3x5x5) and
  SwiGLU (4, 6, 4 and 2 blocks at 2048, 1024, 512 and 512 channels), each stage followed by a
  linear pixel-shuffle upsampler (x2 space, x2 time, x2 all, x2 all; the doubled first frame
  dropped): a 256-channel context at a quarter of the pixel size. The last latent frame is
  repeated twice first and those frames cropped before stage 5 (NATTEN's last-frame border);
  latents smaller than 3x7x7 are edge-padded and the padding cropped from the pixels;
- stage 5: Gaussian noise over the 4x4-patchified pixels at timestep 1, a linear projection,
  then 8 blocks with 11x11x11 windows: the context projected and added, AdaLN-modulated
  attention and SwiGLU (one shared timestep modulation plus a table per block); RMS norm, a
  linear layer to the 48 patch channels. The checkpoint predicts the clean pixels in one step.

Windows shift inward at the volume's borders as NATTEN's do. Stage 5 follows the pipelines'
default decode mode (`DiffVAEMode.CHUNKED_EAGER`): along the width its blocks see the volume
edge-replicated by half a window (the repeated columns at their own, out-of-range RoPE positions),
so the outer columns' windows stay centered; the reference's `COMBINED_COMPILE` mode shifts them
instead. The decode is untiled (the reference tiles only when its device's free memory requires
it). The starting noise is drawn from the run's generator after the denoising stages, as the
reference continues its generator into the decoder.

On Metal every block runs on the device ([`metal_diffvae.rs`](../src/metal_diffvae.rs), one command
buffer per block, the rows in device memory for a stage's blocks): the projections on the
matrix-unit GEMMs, q / k / v normed and rotated into half buffers, the attention on `dv_na3d_k*`
(half operands, float32 arithmetic; a SIMD-group per 32 queries of a row, 4 rows per threadgroup
sharing the staged key rows), the projections and the MLP over chunks of 65536 rows. Without
matrix units, the attention alone runs on the GPU (`ltx_na3d_k*`, float32) and the rest per op.
On CUDA the same session ([`cuda_ltx_na.rs`](../src/cuda_ltx_na.rs), [below](#cuda)): 768x512x121
in 22.9 s on an RTX PRO 6000. `OXINFER_DIFFVAE_GPU=0` keeps the blocks on the CPU;
`OXINFER_DIFFVAE_PROF=1` prints the stages' times.

The default stays the convolutional VAE: the two decode in about the same time on an M5 Max
(table below), the DiffVAE needs about three times the memory at 768x512x121 (untiled), and on
the clips checked (a face, a chalkboard sign) its frames were not visibly sharper, only a little
softer. The release's own pipelines default to the DiffVAE.

| decode (M5 Max, Metal) | convolutional VAE | DiffVAE |
|---|---|---|
| 384x256, 25 frames (4 x 8 x 12 latents) | 2.1 s | 1.6 s (CPU: 30 s; the reference, torch CPU float32: 21 s) |
| 768x512, 49 frames, in a two-stage run | 10.9 s | 11.1 s |
| 768x512, 121 frames (16 x 16 x 24 latents) | 25.2 s, 13 GB peak | 32.4 s (stage 5: 30.2 s), 38 GB peak |

## On the GPU

With Metal (M5's matrix units) every block of both streams runs as one submission per forward
([`metal_ltx.rs`](../src/metal_ltx.rs), `crate::gpu::dit::LtxSession`): the projections on the
matrix-unit GEMMs (int8 ConvRot rows as Q8 blocks over the same mapped bytes, their inputs rotated
on the GPU; bf16 as stored), video attention on `flash_attn128_mma` (half operands), audio and the
cross-attention between the streams on `flash_attn64` (float32), the norms, modulations, gates
and residuals on the `ltx_*` kernels of `metal_ltx.metal`. The rest, also as whole passes:

- the text connectors: the same session (`LtxSession::connector`: both connectors' 8 blocks in
  one submission, int8 ConvRot layers as Q8 twins, the norms and residuals on the blocks'
  kernels with a zero modulation and unit gates); `OXINFER_LTX_GPU=0` keeps them on the CPU;
- the video VAE decoder ([`metal_ltx_vae.rs`](../src/metal_ltx_vae.rs)): the activations in
  `metal_unet.metal`'s padded layout with the frames as its images (plus images holding the
  repeated first / last frames of the time padding), each 3x3x3 convolution three of
  `un_gemm`'s shifted GEMMs (one per time tap, bf16 weights, half inputs: `PixelNorm` + SiLU'd by
  `lv_prep`, or scaled into half's range), the depth-to-space steps and the final patches on
  `lv_d2s` / `lv_out`; one command buffer per block (`OXINFER_LTX_VAE_GPU=0`: the CPU path);
- the video VAE encoder (conditioning images, and a retake's whole clip, tile by tile) in the same
  session: the residual blocks as the decoder's, the space-to-depth steps a convolution over the
  input with its first frame repeated (`lv_prep` reading frame `b - 1`) and `lv_s2d` (its outputs
  rearranged plus the input's channel-group means); `conv_in`'s 48 inputs zero-padded to 64;
  25 frames at 384x256 in 0.25 s instead of 6 s on the CPU kernels;
- the vocoder's two BigVGAN generators ([`metal_ltx_voc.rs`](../src/metal_ltx_voc.rs)): 1-D
  convolutions as shifted GEMMs over their dilated taps, the transposed convolutions one GEMM
  per output phase, the anti-aliased SnakeBeta `lb_act` writing the next GEMM's input as two half
  rows, the value and its remainder (two GEMMs into the same outputs: about 21 bits of each
  input instead of half's 11, the precision the soundtrack needs); the STFT log-mel between them
  and the 3x sinc upsampling stay on the CPU (`OXINFER_LTX_VOC_GPU=0`: the CPU path);
- the text encoder (Gemma 4 12B) runs on the GPU prefill plan with every layer's output copied
  out (`OXINFER_LTX_TEXT_GPU=0`: the host path); the int8 ConvRot file's layers become Q8 views
  of their mapped bytes (the row scale repeated per block of 32, `Model::q8_views_of_i8`) and the
  plan rotates their inputs (`Op::Fold` with ConvRot's regular Hadamard transform, `dec_fold`'s
  radix-4 butterflies): a 12-token prompt in 0.33 s instead of 3.3 s.

- the latent upsamplers (spatial and temporal; [`upsample.rs`](../src/ltx/upsample.rs)) in the VAE's
  session (`LtxVaeSession::upsample`): its padded layout with zero frames around the clip (the
  time padding is zeros here), the 3 x 3 x 3 convolutions as its shifted GEMMs (the spatial
  upsampling's 3 x 3 one a single pass of nine taps), and the group norms (32 groups over every
  frame and position) in two passes over the rows: per-slice partial sums of the values, the
  groups' means, then the squared distances to them, and the per-channel scale and shift that
  the next convolution's input preparation (`lu_prep`, with SiLU) or the residual's end
  (`lu_res`) applies; the depth-to-space steps are the decoder's `lv_d2s`. A 768x512x121 run's
  16 x 8 x 12 latents take 0.15 s instead of 1.3 s per op (4 s on the CPU kernels alone)
  (`OXINFER_LTX_UP_GPU=0`: the CPU path).

GPUs without matrix units (M1 to M4) run the same transformer and connector session: the GEMMs
on their SIMD-group twins (the same kernels' names and rounding: half inputs, float32 sums), the
128-wide heads' attention on the float32 `flash_attn128` (the rows are padded to 128, so its
unchecked query loads stay inside the buffers). On an M3 Ultra a 384x256x25 forward of LTX-2.3
takes 1.9 s there against 7.3 s on the CPU kernels. The VAE session (decoder, encoder, latent
upsamplers) runs there too, its `un_gemm` replaced by `lv_gemm_sg` (the same shifted GEMMs on 8x8
SIMD-group matrices: half weights and inputs, float32 sums; 128 x 64 tiles, the weights staged in
threadgroup memory 32 inputs at a time): LTX-2.3's VAE decode of 768x512x121 in 5.8 s instead of
23.9 s per op (2.7e-4 from the CPU path), the x2 upsampler on 16 x 8 x 12 latents in 0.31 s
instead of 1.35 s (4.5e-4, the M5's 4.6e-4). The vocoder session too, on the same `lv_gemm_sg`
(its rows store as the VAE's, the input still two half rows): on the M3 Ultra LTX-2.3's vocoder
with its bandwidth extension makes 5 s of audio (126 latents, `ltx_check audiobench`) in 0.36 s
instead of 2.01 s on the per-op path (`OXINFER_LTX_VOC_GPU=0`), 2.4e-5 from it (92.5 dB SNR);
against the reference (`ltx23_ref.py audio`, 20 latents) 1.0e-5, the per-op path 1.7e-5. The
DiffVAE session keeps needing matrix units (its per-op path runs instead).

The audio VAE decoder and encoder and the output heads stay on the CPU kernels with per-op GPU
convolutions and matmuls. `OXINFER_LTX_GPU=0` keeps the transformer on the CPU; the
`device=cpu` option of the server and the C API does the same per model. The NVFP4 transformer
runs in the same session: its layers (repacked into ggml's NVFP4 blocks at load) go through
`mma_NVFP4`, which dequantizes the E2M1 codes, the E4M3 scales of 16 values and the tensor-wide
factor into the GEMMs' half tiles (no re-quantization).

### CUDA

On NVIDIA GPUs the same parts run as whole passes ([`cuda_ltx.rs`](../src/cuda_ltx.rs),
[`cuda_ltx_vae.rs`](../src/cuda_ltx_vae.rs), [`cuda_ltx_voc.rs`](../src/cuda_ltx_voc.rs)), on the
kernels the other CUDA plans use:

- the transformer and the text connectors (`LtxSession`): both streams' rows on the device
  through every block; the projections on the language models' fast prefill GEMM (`gemmh*_K`,
  stream-K: f16 rows against the weights' values as f16, f32 sums) over the layers' own device
  copies (bf16, the int8 ConvRot rows' Q8 twins, NVFP4 in ggml's blocks, LTX-2.3's scaled FP8
  rows as their E4M3 bytes (`K_F8`: exact as halves, the matrix's scale on the outputs), the LoRA
  side paths as f16 layers with their run-time gains); on a unified-memory GB10 those copies are
  the mapped file's own pages, locked and read in place (no device allocation; the same speed:
  two full-size blocks at 6144 + 126 rows 0.49-0.55 s a forward either way, the first one
  0.60-0.63 s against 0.69-0.73 s, the outputs bit-identical; `OXINFER_CUDA_WEIGHTS_IN_PLACE=0`
  copies them). Only where a tensor's bytes start 8-byte aligned (the kernels' vector loads):
  LTX-2.3's bf16 checkpoint has 3840 of its 4128 block tensors at 4 mod 16 (an odd number of
  float32 values before them), which are copied as before (a 768x512x121 forward 6.10-6.16 s
  either way); each GEMM input row is f16 after a power of two (its
  largest value in [2^13, 2^14)) that the consumer multiplies back, written straight from the
  norm and modulation (`lt_rms_half`, ConvRot's Hadamard transform in shared memory) or from the
  previous product (`lt_prep`: bias, GELU, the heads' gates, the side path's gains); the gates'
  logits are an f16 GEMM over the queries' input rows (their weights rotated into the ConvRot
  basis); attention on MiniMax-H3's flash kernel (`minimax_h3/cuda.cu`: f16 operands for the
  video stream's 128-wide heads, pairs of halves, about f32, for the 64-wide ones and with exact
  attention), the values scaled per head; `OXINFER_LTX_GPU=0` keeps the CPU path;
- the video VAE decoder and encoder and the latent upsamplers (`LtxVaeSession`) on the
  convolutional-VAE engine of [`cuda_vae.rs`](../src/cuda_vae.rs): each 3x3x3 convolution its
  three-frame implicit GEMM on the tensor cores with the activations as two halves (about f32),
  the time padding by the frames it is given, `PixelNorm` + SiLU its channel norm, the
  depth-to-space / space-to-depth steps and the upsamplers' residual ends in
  [`cuda_ltx_vae.cu`](../src/cuda_ltx_vae.cu), their group norms over every frame from the
  engine's partial sums, LTX-2.3's x1.5 rational resampler its 3 x 3 convolution, a 3 x 3
  depth-to-space and the 5 x 5 blur at stride 2 (`lv_blur`) (`OXINFER_VAE_GPU=0`, or the parts'
  own variables above, keep the CPU); the engine prepares its layers' f16 rows across the
  host's threads (0.1 s a 1024 x 1024 x 27 kernel on one, most of an upsampler's pass before:
  on the Spark the x2 / x1.5 upsamplers 2.2-2.5 s -> 1.3-1.5 s, on the RTX PRO 6000 2.1 / 2.2 s ->
  1.3 / 0.5 s, the same values); `OXINFER_VAE_GPU_HALF=1` feeds the tensor cores each
  activation as one half instead of two (one product a step, not half the time: the kernel is
  not bound by its products; the 768x512x121 decode 12.1 -> 10.1 s on the Spark, 4.6 s both ways
  on the RTX PRO 6000, its frames 2.7e-4 from the CPU instead of 3.6e-6 (max abs 2.2e-3), the
  encoder's latents 8.6e-4 instead of 1.0e-5: off by default);
- the audio VAE decoder in the same session: each causal 3 x 3 convolution centered over its
  input with a zero time row in front (`la_norm` writes the pixel norm and SiLU straight into
  that layout), the nearest x2 upsampling (`la_up`) before the up convolution, whose rows are
  then the reference's after its first one is dropped (`OXINFER_LTX_AUDIO_GPU=0`: per op);
- LTX-2.5's DiffVAE blocks (`NaSession`, [`cuda_ltx_na.rs`](../src/cuda_ltx_na.rs)), as Metal's
  session: a run of blocks' rows on the device, the projections on the prefill GEMM, q / k / v
  biased, normed, rotated (the halo columns of stage 5) and stored as half (`na_heads`), NATTEN's
  windows in `na_attn_k3/5/7/11` (half operands, the key rows staged in shared memory, scores
  and softmax in f32), the projections and the MLP over chunks of 65536 rows;
- the vocoder's generators (`LtxVocSession`): each 1-D convolution its taps' columns times the
  bf16 weights on the split GEMM (`gemmi_K`: f32 columns as pairs of halves), the transposed
  convolutions a GEMM per output phase, SnakeBeta, residuals and the AMP means on the device;
- the text encoders on the CUDA prefill plan (every layer's output copied out): Gemma 3 (bf16)
  as it is, LTX-2.5's int8 ConvRot Gemma 4 with its layers as Q8 views and their inputs rotated by
  an elementwise op of the plan (`dew` kind 10: the regular Hadamard transform, a block per group
  of 256).

Against the CPU path on the same files and fixed random inputs (`examples/ltx_cuda_check.rs`,
DGX Spark: GB10, sm_121, `--profile ci`; LTX-2.5's default int8 files unless said):

| part | rel L2 | CUDA / CPU time |
|---|---|---|
| transformer, 2 blocks, both streams, i2v-style mixed timesteps (384 + 26 rows) | 8.7e-5 / 7.9e-5 | video / audio velocities (Metal: 8.8e-5 / 7.5e-5) |
| the same, STG (video self-attention skipped in block 1, audio in block 0) / isolated (no AV cross-attention) | 9.6e-5 / 1.1e-4, 8.6e-5 / 7.8e-5 | |
| LTX-2.3 distilled 1.1 (bf16), 2 blocks: plain / STG / isolated | 1.3e-4 / 1.0e-4, 1.4e-4 / 1.1e-4, 1.3e-4 / 1.0e-4 | (Metal on the M3 Ultra: 1.3e-4 / 9.8e-5, 1.4e-4 / 1.1e-4, 1.3e-4 / 9.5e-5) |
| transformer, all 48 blocks, 384x256x25 | 2.7e-2 / 6.8e-4; with `--exact-attention` 6.7e-3 / 5.2e-4 | 0.46 / 17.1 s a forward; the CPU itself moves by 5.6e-3 / 1.8e-4 when the latents move by 1e-4 (`LTX_JITTER`): rounding amplified over the blocks, as on Metal |
| a forward at 384x256x121 / 768x512x121 (1536 / 6144 video rows, 126 audio rows) | | 1.45 s / 6.23 s (7.57 s with exact attention), against 82 s / 316 s in the CPU run below |
| text connectors (40 random feature rows, padded to 128 with the registers) | 5.2e-4 / 1.7e-4 | 0.02 / 0.46 s |
| text encoder (int8 ConvRot Gemma 4 on the prefill plan), 33 tokens | all 49 states within 1.4e-3; features 3.4e-4 / 2.5e-4 | 0.10 / 0.87 s |
| LTX-2.3's Gemma 3 (bf16) on the prefill plan, the same prompt | all 49 states within 5.4e-4 | 0.14 / 0.76 s |
| LTX-2.3 distilled 1.1: a forward at 768x512x121 | | 6.1 s |
| LTX-2.3's text connectors (40 random rows), video / audio | 2.0e-3 / 3.1e-4 | 0.02 / 0.32 s, 0.01 / 0.09 s |
| LTX-2.3's VAE decoder 3 x 8 x 12 / encoder (9 frames) / 16 x 16 x 24 | 3.5e-6 / 4.6e-6 | 0.96 / 20.5 s, 0.64 / 11.4 s; 12.5 s |
| LTX-2.3's audio decoder (whole pass, 126 latents) / vocoder | 2.4e-7 / 8.2e-6 | 0.04 / 1.59 s (per op 0.15 s), 0.89 / 4.44 s |
| LTX-2.3's x1.5 upsampler, 13 x 12 x 16 latents | 8.9e-6 | 1.36 / 9.06 s |
| video VAE decoder, 3 x 8 x 12 latents (17 frames of 384x256) / 16 x 16 x 24 (121 of 768x512) | 3.5e-6 | 1.6 / 20.8 s; 12.9 s / 216.2 s (the CPU run below) |
| video VAE encoder, 9 frames of 384x256 | 4.6e-6 | 1.16 / 11.2 s |
| spatial upsampler, 16 x 8 x 12 latents | 9.1e-6 | 2.2 / 8.0 s |
| audio decoder (per-op, 126 latents) / vocoder with BWE (5 s) | 4.2e-7 / 7.3e-6 | 0.15 / 1.6 s, 0.87 / 4.4 s |

The same on an RTX PRO 6000 (shiro: sm_120, 35 GB of its 96 GB free beside a live server that
kept the GPU busy, so the times are upper bounds), LTX-2.3's files:

| part | rel L2 | CUDA / CPU time |
|---|---|---|
| FP8 distilled 1.0, 6 blocks (4 and 5 in FP8): plain / STG / isolated | 1.27e-4 / 1.01e-4, 1.33e-4 / 1.12e-4, 1.27e-4 / 9.7e-5 | 0.03 / 1.32 s a forward |
| FP8, all 48 blocks (384 + 26 rows): plain / STG / isolated | 1.1e-3 / 6.6e-4, 1.3e-3 / 5.9e-4, 5.4e-3 / 6.7e-4 | 0.14 / 7.7 s; the CPU itself moves by 3.7e-4 / 2.2e-4 when the latents move by 1e-4 |
| FP8, a forward at 768x512x121 (6144 + 126 rows) | | 1.23 s |
| NVFP4 dev, 4 blocks (2 and 3 in NVFP4): plain / STG / isolated | 1.28e-4 / 9.8e-5, 1.36e-4 / 1.09e-4, 1.28e-4 / 9.6e-5 | |
| the same with the distilled LoRA 1.1 (switched) at 1 / at 0.25 | 1.26e-4 / 1.01e-4, 1.27e-4 / 9.8e-5 (plain; STG and isolated alike) | 0.05 / 0.9 s |
| x1.5 upsampler, 13 x 12 x 16 latents / 16 x 8 x 12 | 8.9e-6 / 8.7e-6 | 0.49 / 6.5 s (2.2 s before the threaded weight preparation) |
| x2 upsampler 1.1, 16 x 8 x 12 | 9.1e-6 | 1.27 / 7.9 s |
| audio decoder (whole pass, 126 latents) / vocoder | 2.4e-7 / 7.2e-6 | 0.09 / 0.89 s (per op 0.16 s), 0.23 / 1.97 s |
| LTX-2.5's DiffVAE, 2 x 4 x 6 latents (9 frames of 192x128) / 4 x 8 x 12 (25 of 384x256) | 1.6e-4 / 2.0e-4 | 0.34 / 6.8 s, 0.66 / 11.7 s (per op 33 s) |
| the DiffVAE at 16 x 16 x 24 (121 frames of 768x512) | | 22.9 s (stage 5: 14.6 s), 22 GB of device memory at its peak (M5 Max: 32.4 s) |
| LTX-2.5's VAE decoder, 16 x 16 x 24 (121 frames of 768x512) | 3.6e-6 | 4.1 / 177 s |

The tiny random releases' tests (`OXINFER_LTX_CUDA_TEST=1 cargo test --lib ltx_`: they install
the CUDA backend for the test process; without the variable or a GPU they pass without running):
the transformer (bf16, int8 ConvRot, scaled FP8, a switched LoRA at 0.25, LTX-2.3's layout)
2.1e-5 to 4.3e-5 from the CPU, the connectors 2.6e-4 to 3.1e-4, the VAE decoder / encoder / x2 /
x1.5 upsampler / audio decoder 4.7e-7 / 7.6e-7 / 1.1e-6 / 1.3e-6 / 1.1e-6, the vocoder 4.2e-3 (the tiny file's float32 weights rounded to bf16).

Whole runs on the DGX Spark (`--profile ci` build, the machine's live cluster server idle,
LTX-2.5's default files; the CPU run is `--device cpu` with the same seed), frames looked at:

| run | frames | CUDA | CPU | |
|---|---|---|---|---|
| t2v 768x512, two stages (8 forwards at 384x256, 3 at 768x512) | 121 | 65.2 s: text 2.8 s, stage 1 13.8 s, stage 2 19.4 s, VAE 12.3 s, audio 1.3 s | 1854.9 s: text 7.7 s, stage 1 656.1 s (82 s a forward), stage 2 954.5 s (316 s a forward), VAE 216.2 s, audio 4.7 s | a golden retriever running through a meadow toward the camera; the two videos 36.6 dB PSNR apart (35.0 dB luma), the same dog in the same poses; the soundtracks 28.5 dB SNR |
| i2v 768x512 (`--init-image`: frame 60 of that clip) | 121 | 67.4 s | | the first frame is the image; the dog sits down in the grass |
| t2v 768x512, a woman in a kitchen saying a line (no `--frames`: the duration head's 4.77 s) | 113 | 62.5 s | | Cohere Transcribe 2 transcribes the soundtrack as "Good morning. Today we are going to bake fresh bread together." |
| the same prompt as the first, no `--frames` (3.24 s) | 73 | 47.1 s: stage 1 11.2 s, stage 2 12.0 s, VAE 7.3 s | | |
| dev transformer, guided one stage (30 steps x 4 passes), 384x256 | 25 | 83.5 s: stage 70.2 s (0.58 s a pass, the weights' first upload in it) | | a red fox trotting through snow under pines (drawn at this size, as on Metal) |
| the same at 768x512 | 121 | 753.2 s: stage 718.2 s (6.0 s a pass), VAE 14.6 s | | a red fox bounding through deep snow in a pine forest |

LTX-2.3 on the same DGX Spark (distilled 1.1 in bf16, `--model DIR` with the release's files and
Gemma 3 at the top; the CPU run `--device cpu`, same seed), frames looked at:

| run | frames | CUDA | CPU | |
|---|---|---|---|---|
| t2v 768x512, two stages (8 forwards at 384x256, 3 at 768x512) | 121 | 72.4 s: text 3.1 s, stage 1 16.0 s, stage 2 21.0 s, VAE 15.6 s, audio 1.5 s (a second run 72.6 s, the same file byte for byte) | 1417.3 s: text 6.4 s, stage 1 467.4 s (58 s a forward), stage 2 712.5 s, VAE 211.1 s, audio 4.5 s | a golden retriever running down a mown meadow between fences toward the camera; the two videos 44.9 dB PSNR apart (43.8 dB luma), the same dog in the same poses; the soundtracks 34.1 dB SNR |
| i2v 768x512 (`--init-image`: frame 60 of that clip) | 121 | 69.7 s: stage 1 15.5 s, stage 2 19.8 s, VAE 13.5 s | | the first frame is the image (29.6 dB PSNR to it after the CRF 33 re-compression); the dog walks up and sits down in the grass |
| `--upsampler x1.5`, 768x576 (the first stage at 512x384) | 97 | 75.4 s: stage 1 23.1 s, stage 2 18.4 s, VAE 13.9 s | | a red fox crossing a snowy pine clearing at dawn |

LTX-2.3 on the RTX PRO 6000 (`--profile ci` build; the card shared with a live server that held
62 GB of it and kept it busy, so this run's process stayed under 34 GB; the text encoder on the
CPU, `OXINFER_LTX_TEXT_GPU=0`, to leave the room; `--model FILE` with the files in one folder),
frames looked at:

| run | frames | CUDA | CPU | |
|---|---|---|---|---|
| FP8 distilled 1.0 (`ltx-2.3-22b-distilled-fp8`), t2v 768x512, two stages | 121 | 35.4 s: text 2.4 s, stage 1 4.3 s, stage 2 6.3 s, VAE 3.8 s, audio 0.7 s; 32.7 GB of device memory at the peak | 892.7 s (`--device cpu --threads 128`, same seed): stage 1 204.8 s, stage 2 430.4 s, VAE 230.4 s | a golden retriever running through a meadow toward the camera, trees behind; the two videos 39.6 dB PSNR apart (38.0 dB luma), the same dog in the same poses; the soundtracks 36.8 dB SNR |
| FP8, i2v 768x512 (`--init-image`: frame 60 of that clip) | 121 | 51.8 s: stage 1 6.0 s, stage 2 8.0 s, VAE 4.1 s | | the first frame is the image; the dog slows down and sits in the grass, panting |
| FP8, 384x256 one stage | 25 | 19.5 s (stage 5.8 s with the weights' first upload) | | the dog running toward the camera across a meadow |
| dev NVFP4 + `--distilled-lora` (1.1: 1660 layers as side paths), 768x512, two stages (30 guided steps x 4 passes at 384x256, the LoRA's 3 at 768x512) | 121 | 109.0 s: stage 1 41.0 s (1.37 s a step), stage 2 8.3 s, VAE 4.0 s; 33.6 GB at the peak | 3780.1 s (same seed): stage 1 2721.3 s (91 s a step), stage 2 549.0 s, VAE 418.0 s | a red fox trotting through snow between pines in morning light; the two videos 35.4 dB PSNR apart (33.8 dB luma), the same fox on the same path; the soundtracks 29.3 dB SNR |

## Runs and speed

Apple M5 Max (128 GB), `--profile ci` build, each run alone on the machine
(`tools/bench/with-lock.sh`), the default files (distilled int8 transformer, int8 text encoder),
wall time from start to the written `.mp4`, files mapped (resident set 17 to 22 GB):

| run | frames | time | |
|---|---|---|---|
| t2v 768x512, two stages (8 forwards at 384x256, 3 at 768x512) | 121 | 87.8 s | a golden retriever running through a meadow: sharp frames, coherent motion |
| i2v 768x512 (`--init-image`, a red sports car on a coastal road) | 121 | 81.0 s | the first frame is the image; the car drives off into the sunset, the camera follows |
| t2v 768x512, no `--frames` (the duration head: 4.32 s) | 97 | 69.8 s | a woman in a kitchen saying the prompt's line; Whisper large-v3-turbo transcribes the soundtrack as "Good morning. Today we are going to bake fresh bread together." |
| first + last frame 768x512 (`--init-image car.png --last-image` a 1.67x crop of it) | 49 | 47.7 s | the camera pushes in from the first frame to the last one |
| dev transformer + `--distilled-lora` (1660 layers as side paths), 384x256 one stage | 25 | 56.8 s (19 s of it loading the LoRA; 40 GB resident) | the dog running, softer than the distilled file's (the LoRA's gates were 14 times too strong, below) |
| dev transformer, guided one stage (30 steps x 4 passes), 384x256 | 25 | 73.1 s (stage 64.2 s: 0.53 s a pass) | a red fox trotting through snow under pines |
| t2v 384x256 two stages, `--temporal-rounds 2` (DFR: 1 then 2 then 4 tiles) | 25 -> 97 (96 fps) | 45.6 s | the dog trotting, smooth, no visible tile borders |
| t2v 384x256 two stages, `--temporal-upscale`, 49 frames | 49 -> 97 (48 fps) | 63 s (machine shared) | no jump at the tile border (frame 48) |
| t2v 384x256 one stage | 25 | 13.7 s | text 3.3 s, 8 forwards 4.4 s (0.55 s each), VAE 2.1 s, audio 1.3 s |
| the same on the CPU (`--device cpu`, release build) | 25 | 79 s | 7.8 s a forward: the frames look the same as the GPU's |
| t2v 384x256 one stage, `--transformer nvfp4` | 25 | 15.1 s | 0.54 s a forward on the Metal session (int8: 0.49 s); `--device cpu`: 7.5 s a forward |
| t2v 768x512, two stages (the text encoder on the GPU plan, the vocoder's split inputs) | 121 | 51.2 s | text 1.1 s, stages 11.1 + 20.6 s, VAE 3.3 s, audio 0.7 s |
| t2v 384x256 one stage | 25 | 8.6 s | text 0.9 s, stage 3.9 s, VAE 0.4 s, audio 0.3 s |
| the same with `--enhance-prompt` (E2B-it on Metal, the 5-gram ban) | 25 | 11.3 s | text 4.0 s with the rewrite (a 150-word caption) |
| i2v 768x512 (`--init-image`) | 121 | 54.0 s | the image encoder on the GPU |
| audio to video 768x512 (`--audio`: the 4 s line of a generated news anchor) | 89 | 47.1 s | stages 10.9 + 17.6 s; a woman talking to the camera in a kitchen over the kept soundtrack |
| retake 768x512 of seconds 1 to 2.5 of that clip | 97 | 66.9 s | one stage at the full size: 48.0 s with the whole clip's encoding; frames outside the window kept |
| text to audio, dev transformer, 30 guided steps (`--audio-only`, rain on a tin roof) | 5 s | 107.6 s | the audio stream on the CPU kernels: 1.1 s a pass |
| the same with the audio stream alone on the Metal session | 5 s | 10.2 s | stage 7.9 s (90 passes: 0.09 s each); broadband rain-like noise |
| HQ: dev + `--distilled-lora --hq` 768x512 | 121 | 312.9 s | text 11.7 s, stage 1 187.1 s (15 res2s steps: 93 passes at 384x256x121), stage 2 76.0 s; 65 GB resident (the LoRA's side paths at two strengths) |
| the same, one copy of the side paths for both strengths (and the LoRA's gates fixed) | 121 | 361.3 s (machine shared: other agents' builds) | text 28.7 s, stage 1 219.7 s, stage 2 69.7 s; 34 GB peak resident set; the fox trotting through the snow between pines, sharp |
| dev + `--distilled-lora`, 384x256 one stage (the LoRA's gates fixed) | 25 | 60.0 s (machine shared) | 37 GB peak resident set; a sharp dog running in a meadow |
| t2v 768x512 two stages, the spatial upsampler per op / as a whole Metal pass (back to back, machine shared) | 121 | 66.0 / 56.0 s | stage 2 25.3 / 24.2 s: the upsampler took 1.3 s per op (not 15: the 15 s measured before included its first load from disk), 0.15 s whole; the rest of stage 2 is its three transformer passes |

The whole GPU passes of the connectors, the VAE decoder and the vocoder, measured in one locked
session against the build before them (same prompt and seed, `| time |` of the CLI):

| run | before | after | parts before -> after |
|---|---|---|---|
| t2v 768x512x121, two stages | 80.4 s | 53.9 s | text + connectors 3.3 -> 1.4 s, VAE 23.1 -> 3.3 s, audio 4.4 -> 0.6 s (transformer stages unchanged: 35 s) |
| t2v 384x256x25, one stage | 23.2 s | 10.3 s | text 5.8 -> 1.4 s, VAE 3.0 -> 0.4 s, audio 1.2 -> 0.4 s |

Alone: the VAE decode of 768x512x121 takes 23.6 s per op and 3.2 s whole (`ltx_check vaebench`),
both connectors 2.3 s and 0.39 s, the vocoder with its bandwidth extension (5 s of audio) 4.1 s
and 0.29 s (`ltx_check audiobench`).

## Library, C API, server

`oxinfer::ltx::Pipeline::load(Paths)` and `generate(&Params, progress)` (a
`minimax_h3::video::Video`: frames and the soundtrack); `oxinfer::ltx::api::load_with_options`
takes a repository id, folder or file with the server's options. The C API's `oxi_video_load` /
`oxi_video_generate` load LTX-2.5 for any of its names (options `transformer`, `text_encoder`,
`vae` (`conv`, `diff` or a file), `audio_vae`, `upsampler`, `temporal_upsampler`, `duration_head`, `text_bf16`, `temporal`,
`distilled_lora`, `lora`, `device`; parameters `prompt`, `size`, `frames` / `seconds`, `fps`,
`seed`, `one_stage`, `temporal_upscale`, `audio`, `eta`, `sigmas`, `stage2_sigmas`, `noise`,
`first_frame` / `strength`, `last_frame`, `images`, `audio_input` / `audio_start` /
`audio_max_duration`, `video_input` / `retake_start` / `retake_end` / `regenerate_video` /
`regenerate_audio`, `audio_only`, `hq`, `sampler`, `distilled_lora_strengths`; `Params` has
`audio_input`, `retake`, `audio_only`, `sampler`, `distilled_lora_strengths`, and `Params::hq`).
LTX-2.3 loads the same way (`Lightricks/LTX-2.3`, `-fp8`, `-nvfp4`, a folder or a checkpoint;
`transformer` as [below](#ltx-23), `upsampler` also `x2` / `x1.5`, `distilled_lora` also `1.0` /
`1.1`, `text_encoder` a Gemma 3 folder; `ltx::locate` finds the parts of any of them).
LTX-2.3's IC-LoRA ([below](#ic-lora)) takes `video_conditioning` (reference videos:
`FILE[:STRENGTH]` strings or `{"path", "strength"}` objects; `Params::references`),
`stage2_ic_lora`, `conditioning_attention_strength`, `conditioning_attention_mask` (a video),
`audio_input` (the first stage's frozen audio) and `refine_audio` (false: kept in the second
stage; `Params::ic_keep_audio`), the IC-LoRA itself a `lora` option of the load.
The server's `/v1/videos` takes the same request fields for an LTX model (`oxinfer serve
--model Lightricks/LTX-2.5`, `--model Lightricks/LTX-2.3`); its `audio_input`, `video_input`,
`video_conditioning` and `conditioning_attention_mask` are media of the request (a `data:` or
`http(s)://` URL in JSON, `video_conditioning` an array of them or of `{"url", "strength"}`
objects; file parts in a multipart body, repeatable `video_conditioning` parts with a
`video_conditioning_strength` field of one value or one per part), never server paths; an
`audio_only` job has the WAV alone.

## Verification

Against the release's code (`ltx-core` at github.com/Lightricks/LTX-2 c3a7efb, CPU, float32, on
the int8 weights dequantized as ComfyUI's `comfy_kitchen` does, fixed random inputs; the scripts
are `ref_*.py` beside `examples/ltx_check.rs`'s checks):

| part | rel L2 | |
|---|---|---|
| transformer, 2 blocks, both streams, i2v-style mixed timesteps (CPU) | 2.2e-6 / 1.6e-6 | video / audio velocities |
| the same on the Metal session | 8.8e-5 / 7.5e-5 | half-precision GEMM inputs and attention |
| text connectors (video / audio) | 2.4e-6 / 2.4e-6 | `EmbeddingsProcessor.create_embeddings` with 20 valid tokens |
| text encoder, first 6 layers (int8 ConvRot) | 2.7e-6 to 4.8e-6 | transformers' `Gemma4UnifiedTextModel`, same tokens |
| the same on the Metal prefill plan, all 49 states / video and audio features | 4e-5 to 2e-3 / 8.1e-4, 5.9e-4 | from the host path (half GEMM inputs; `ltx_check text`) |
| feature extractor and projections | 1.5e-6 | `FeatureExtractorV2` over oxinfer's 49 hidden states |
| video VAE decoder (3 x 4 x 6 latents) / encoder | 3.5e-6 / 6.0e-6 | `ConvVideoDecoder` / `VideoEncoder` |
| audio decoder (20 latents) / vocoder with BWE | 6.3e-7 / 1.0e-5 | `AudioDecoder`, `VocoderWithBWE` |
| spatial / temporal upsampler | 1.2e-5 / 2.2e-5 | `LatentUpsampler` with the VAE's statistics |
| the same, whole Metal passes: spatial on 16 x 8 x 12 latents (768x512x121's) / temporal on 7 x 8 x 12 | 4.6e-4 / 6.1e-4 | half GEMM inputs (CPU path: 1.3e-5 / 2.8e-5; `ltx_check upsample`) |
| dev transformer with the distilled LoRA (strength 1, and 0.25 switched as the pipelines run it), 2 blocks, CPU / Metal | 2.8e-6 / 1.9e-6; 8.5e-5 / 7.5e-5 | the LoRA fused into the weights as `LoRAFuser` does (`ref_dit_lora.py`, `ltx_check dit` with `LTX_LORA`) |
| the guidance passes, 2 blocks (dev int8; STG: video self-attention skipped in block 1, audio in block 0; modality: no AV cross-attention), CPU / Metal | 2.3e-6 / 1.6e-6, 2.2e-6 / 1.5e-6; 9.7e-5 / 1.1e-4, 8.9e-5 / 7.7e-5 | `LTXModel` with a `BatchedPerturbationConfig` (`ref_dit_ptb.py`) |
| guidance arithmetic (video / audio params, masked rescale) | 0 (bit-identical) | `MultiModalGuider.calculate` (`ref_guider.py`, `ltx_check guider`) |
| audio encoder front end: resampling 48 / 44.1 kHz to 16 kHz, log-mel | 6.3e-8, 8.3e-8 / 7.0e-6, 7.6e-6 | `AudioProcessor` (`torchaudio` 2.11's `resample`, `MelSpectrogram`; `ref_audio_enc.py`, `ltx_check audioenc`) |
| audio encoder (from the reference's mel / end to end) | 1.4e-6 / 1.1e-5 | `AudioEncoder`, `encode_audio` |
| whole-clip video encoding, 384x256, 25 frames | 4.5e-6 | `VideoEncoder.tiled_encode(TileSizeConfig.default())` on the same frames (`ref_clipenc.py`, `ltx_check clipenc`) |
| `LTX2Scheduler(30)` | 6e-8 (one float32 ulp) | the dev schedule |
| DiffVAE decoder, 2 x 4 x 6 latents (edge-padded to 3 x 7 x 7) / 4 x 8 x 12 (CPU) | 8.1e-7 / 8.1e-7 | `DiffusionVideoDecoder`, `CHUNKED` blocks, eager neighborhood attention, the reference's noise injected (`ref_diffvae.py`, `ltx_check diffvae`) |
| the same on the Metal blocks | 1.8e-4 / 2.8e-4 | half GEMM inputs and half q / k / v |
| video VAE decoder, whole Metal pass (3 x 4 x 6 latents) | 2.9e-4 | half GEMM inputs; 2.7e-4 from the CPU path at 768x512x121 |
| video VAE encoder, whole Metal pass: an image / a 25-frame clip (tiled) | 4.9e-4 / 4.4e-4 | `VideoEncoder` / `tiled_encode` (half GEMM inputs) |
| text connectors on the Metal session (video / audio) | 1.6e-4 / 7.6e-5 | half GEMM inputs, int8 file |
| vocoder with BWE, whole Metal passes | 1.9e-3 | GEMM inputs as two halves (54.5 dB SNR against the CPU path on 5 s of audio; with single half inputs 1.8e-2, 34.8 dB: the rounding of each of the two 30-convolution generators' inputs; a precise `sin` in the SnakeBeta changes nothing). A news anchor's line generated at 768x512 (97 frames) is transcribed by Whisper large-v3-turbo word for word: "Good evening. Tonight we report on the new bridge across the river." |

Positions (video and audio) are bit-identical to the reference's.

### The whole pipeline

`ref_pipeline.py` runs the release's own pipeline classes (`DistilledPipeline`,
`TI2VidOneStagePipeline`) on the CPU in float32 on the same int8 files (their builders' load
replaced: int8 ConvRot layers keep their int8 rows and multiply the Hadamard-rotated input), with
the noise read from files: the generator seeded `s` reads `noise_{s}.f32`, in both programs
(`--noise files:DIR`; oxinfer's `OXINFER_LTX_DUMP=DIR` writes its intermediate states). Text,
transformer passes, sampler, guidance, upsampler, decoders: all of it compared at once.

| run | text context (video / audio) | stage 1 video / audio | upsampled | stage 2 video / audio | frames | soundtrack |
|---|---|---|---|---|---|---|
| distilled, 384x256, 25 frames, two stages (8 + 3 steps, ancestral), CPU | 1.1e-6 / 1.4e-6 | 3.9e-4 / 2.7e-5 | 5.9e-4 | 2.7e-3 / 1.8e-4 | PSNR 57.8 dB | SNR 61.3 dB |
| the same on Metal | 8.4e-5 / 1.4e-6 | 3.4e-2 / 1.6e-3 | 5.1e-2 | 0.16 / 1.8e-2 | 27.6 dB | 19.7 dB |
| dev, guided, one stage, 256x160, 17 frames, 6 steps (4 passes each), CPU | 1.1e-6 / 4.8e-6 | 6.1e-4 / 1.6e-4 | | | 65.6 dB | 54.7 dB |
| audio to video (`A2VidPipelineTwoStage`, the distilled transformer, Euler), 384x256, a 1.04 s WAV at 44.1 kHz (25 frames), CPU | 1.3e-6 / 1.0e-6 | 5.1e-5 / 4.7e-5 (the source's latents) | 8.0e-5 | 1.7e-4 / 4.7e-5 | 67.6 dB | the source's samples |
| retake of 0.4 to 0.8 s (`RetakePipeline`, distilled) of a 384x256, 25-frame H.264 + PCM clip, CPU, the same decoded frames | 4.6e-6 / 1.1e-6 | 4.5e-5 / 2.3e-5 | | | 76.0 dB | 83.1 dB |
| text to audio (`T2AOneStagePipeline`, dev, 4 guided steps of 3 passes), 49 frames (2 s), CPU | / 4.8e-6 | / 1.4e-5 | | | | 52.0 dB |
| guided audio to video (`A2VidPipelineTwoStage`, dev: 4 guided steps of 4 passes, then the distilled LoRA's 3 steps), 384x256, 25 frames, CPU | 1.5e-6 / 1.1e-6 | 1.1e-3 / the source's | 2.3e-3 | 4.3e-2 / | 43.5 dB | the source's samples |
| the same, stage 2 from the reference's upsampled latents (`OXINFER_LTX_LOAD`) | | | | 9.8e-4 / | 76.7 dB | |
| the same on Metal | 1.0e-4 / 1.2e-3 | 1.9e-2 / | 3.6e-2 | 0.25 / | 29.2 dB | |
| HQ (`TI2VidTwoStagesHQPipeline` on the distilled transformer, the LoRA at 0: the res2s loop and its guidance), 384x256, 17 frames, 2 steps, CPU | 1.6e-6 / 2.2e-6 | 3.7e-4 / 1.5e-4 | | | | |
| the same with 4 steps (bong iterations) | | 0.25 / 9.9e-2 | 0.36 | 0.58 / | 17.6 dB | 8.1 dB |

(rel L2 of the latents. The pipelines with the distilled LoRA run it as `ref_modes2.py` does: its
updates as float32 side paths on the int8 layers, `y += strength B (A x)`, as `LoRAFuser` fuses
them; `OXINFER_LTX_LOAD=DIR` makes oxinfer start a state, such as the upsampled latents, from
`DIR/{name}.f32`.) On the CPU the whole pipeline follows the reference's to float rounding,
amplified by the ancestral sampler's steps. On Metal the half-precision GEMM inputs and attention
(1e-4 a pass) grow over the steps into a different sample of the same video: the same scene,
motion and sound, details apart (the dog's legs, `side_distilled.png` in the scratch notes).

The HQ pipeline's guided res2s steps amplify float rounding far more than Euler steps do: in the
reference itself a 1e-5 relative change of a midpoint's input moves that evaluation by 1.8e-4.
Every evaluation of the 4-step run matches the reference's to that sensitivity (the first one
3.3e-5; the first midpoint 7e-6 in, 8.4e-4 out), and over its 8 evaluations the two runs become
different samples of the same clip (the same fox in the same snow, placed elsewhere); with 2 steps
(no bong iterations, 4 evaluations) the first stage stays at 3.7e-4. The midpoints' sigmas are
float64 in the reference, and so are their timestep sinusoids here (`StreamIn::t64`).

Nothing but that sensitivity is involved: on the 4-step run (384x256, 17 frames, CPU) oxinfer's
first stage ends 8.0e-2 from the reference (1.6e-2 for the audio), while oxinfer against itself
with the initial noise changed by 1e-6 (relative, about one float32 rounding) ends 9.7e-2 apart
(1.4e-2); the upsampled latents 0.13 and 0.17, the second stage 0.66 and 0.44. The reference run
in float64 (every tensor, `ref_modes2.py` with `REF_F64=1`; its text contexts 6e-6 from the
float32 run's) ends its first stage 0.40 from its own float32 run, further than oxinfer is. With
the dev transformer's guided Euler steps the same holds at a smaller scale: in the guided audio
to video comparison the second stage, 4.3e-2 from the reference, is 9.8e-4 from it when it starts
from the reference's own upsampled latents.

The other transformer files, on one-block copies (block 0 and connector block 0 of the real files,
fetched by HTTP ranges) against the reference on bf16 weights: the bf16 file 6.7e-7 / 8.7e-7 on
the CPU, 5.1e-5 / 1.0e-4 on Metal; the int8 file is 7e-4 / 1.2e-3 from the bf16 reference (its
quantization) and the NVFP4 file 2.7e-2 / 1.6e-2 (its rows correlate 0.9956 with the bf16 ones).
The NVFP4 file on the Metal session is 5.9e-5 / 1.0e-4 from the same file on the CPU (the
precision of the int8 and bf16 sessions; `ltx_check dit` with `LTX_SAVE` and `LTX_DEVICE=metal`).

## LTX-2.3

`Lightricks/LTX-2.3` is the release before LTX-2.5 (public: no terms to accept): the same 22B
audio-video transformer family, in single-file checkpoints that hold every part but the text
encoder, and Gemma 3 12B as the text encoder. Every pipeline above runs on it where the release
has the parts (the reference's own code runs all of them on LTX-2.3, `MODELS-LTX-2.3.md` of
github.com/Lightricks/LTX-2 at c3a7efb).

```sh
# text to video: distilled 1.1, the two-stage pipeline (plain Euler steps), 121 frames
./target/release/oxinfer --model Lightricks/LTX-2.3 -p "A golden retriever running through a sunny meadow" \
    --size 768x512 -o dog.mp4
# the x1.5 spatial upsampler: the first stage at two thirds of the size (sides multiples of 96)
./target/release/oxinfer --model Lightricks/LTX-2.3 --upsampler x1.5 --size 768x576 -p "..." -o x15.mp4
# the FP8 file (distilled 1.0, 29.5 GB), or the dev transformer with the distilled LoRA 1.1
./target/release/oxinfer --model Lightricks/LTX-2.3 --transformer fp8 -p "..." -o fp8.mp4
./target/release/oxinfer --model Lightricks/LTX-2.3 --transformer dev --distilled-lora -p "..." -o dev.mp4
# a checkpoint file alone (its folder's upsamplers and LoRAs; the text encoder fetched)
./target/release/oxinfer --model ~/models/ltx-2.3-22b-distilled-1.1.safetensors -p "..." -o clip.mp4
```

| part | repository / file | size |
|---|---|---|
| checkpoint: distilled 1.1 (the default; transformer, connectors, video VAE, audio VAE, vocoder + BWE, text projections) | `Lightricks/LTX-2.3` `ltx-2.3-22b-distilled-1.1.safetensors` | 46.1 GB |
| or distilled 1.0, dev (bf16) | `ltx-2.3-22b-distilled.safetensors`, `ltx-2.3-22b-dev.safetensors` | 46.1 GB each |
| or FP8 (ComfyUI's scaled `float8_e4m3fn`, blocks 4 to 46; distilled 1.0, dev) | `Lightricks/LTX-2.3-fp8` `ltx-2.3-22b-distilled-fp8.safetensors`, `ltx-2.3-22b-dev-fp8.safetensors` | 29.5 / 29.1 GB |
| or NVFP4 (the dev transformer, blocks 2 to 45) | `Lightricks/LTX-2.3-nvfp4` `ltx-2.3-22b-dev-nvfp4.safetensors` | 21.7 GB |
| text encoder: Gemma 3 12B it (`gemma-3-12b-it-qat-q4_0-unquantized`, bf16, transformers' layout) | `Lightricks/gemma-3-12b-it-qat-q4_0-unquantized` (5 shards, tokenizer, configs) | 24.4 GB |
| spatial x2 upsampler (1.1) / x1.5 (1.0) / temporal x2 | `ltx-2.3-spatial-upscaler-x2-1.1`, `ltx-2.3-spatial-upscaler-x1.5-1.0`, `ltx-2.3-temporal-upscaler-x2-1.0` | 1.0 / 1.09 / 0.26 GB |
| distilled LoRA (rank 384) 1.1 / 1.0 | `ltx-2.3-22b-distilled-lora-384-1.1.safetensors`, `ltx-2.3-22b-distilled-lora-384.safetensors` | 7.6 GB each |

A default run fetches 71.5 GB (the checkpoint, Gemma 3, the x2 upsampler); `--model
Lightricks/LTX-2.3-fp8` or `-nvfp4` take that repository's checkpoint and the rest from the
release. The release names Google's `gemma-3-12b-it-qat-q4_0-unquantized` (gated); Lightricks'
public copy has the same files (names and sizes). ComfyUI's `gemma_3_12B_it` files are not the
same weights (their layer norms differ from the QAT ones: another checkpoint), so they are not
offered. `--model DIR` takes a folder with the release's files at the top (and the text encoder
in `DIR/gemma-3-12b-it-qat-q4_0-unquantized`, else the download cache's, else fetched);
`--model FILE` a checkpoint (the other parts from its folder).

| flag | LTX-2.3 |
|---|---|
| `--lora IC.safetensors --video-conditioning FILE[:S]` | IC-LoRA (below): a reference video (repeatable) for an in-context LoRA; `--stage-2-ic-lora` |
| `--transformer distilled\|distilled-1.0\|fp8\|dev\|dev-fp8\|dev-nvfp4\|FILE` | the checkpoint (`distilled`, `bf16`, `distilled-1.1`: the default); `int8` and `nvfp4` (distilled) are LTX-2.5's |
| `--upsampler x2\|x1.5\|FILE` | the two-stage pipelines' spatial upsampler (x1.5: the first stage at `2/3` of the size; `--size` in multiples of 96) |
| `--distilled-lora`, `--distilled-lora-version 1.0\|1.1` | the distilled LoRA on the dev transformer (default 1.1, the one of distilled 1.1) |
| `--enhance-prompt` | the prompt enhancer: the text encoder itself (below) |
| `--text-encoder DIR` | a Gemma 3 folder |

Everything else is as for LTX-2.5 (guidance, HQ, audio to video, retake, text to audio, LoRAs,
images, `--one-stage`, the noise sources). `--temporal-upscale` is refused: the DFR rounds need
the keyframe embedding, which LTX-2.3's transformers lack (the reference refuses them too,
`assert_stage_supports_generated_keyframes`); its temporal upsampler is checked below and loads
with `--temporal-upsampler`, but no pipeline of the reference uses it on LTX-2.3. `--vae diff`
is refused (no DiffVAE); there is no duration head (without `--frames` a clip has 121 frames, as
the reference's `--num-frames` default).

### What differs from LTX-2.5

From the files and the reference (`ltx-core`, `ltx-pipelines` at c3a7efb):

- **Transformer**: the feed-forwards have biases (`ff.net.0.proj.bias`, `ff.net.2.bias`; LTX-2.5's
  config says `ff_bias: false`), and there is no `keyframes_abs_pos_embedding`. The rest of the
  config is LTX-2.5's (gated attention, split RoPE, the 128-register connectors, the AdaLN
  layout). Both run on the CPU and in the Metal session (`LtxFf`'s optional biases, the
  keyframe rows' embedding skipped without one).
- **Text encoder**: Gemma 3 12B in transformers' layout (oxinfer's Gemma 3: 48 layers of 3840,
  5 sliding layers of a 1024 window to one global one with linear RoPE scaling 8); the same
  49 hidden states, `FeatureExtractorV2` and projections (from the checkpoint:
  `text_embedding_projection.{video,audio}_aggregate_embed`); the tokenizer puts `<bos>` first
  itself; left-padded to 1024 in the reference (valid rows as computed alone: RoPE is relative,
  the window spans the prompt).
- **Sampler**: the distilled pipeline takes plain Euler steps on LTX-2.3 (`DistilledPipeline`'s
  ancestral sampler is from `model_version` 2.5 on, `ANCESTRAL_SAMPLER_SINCE_VERSION`); the same
  sigmas. `--eta 1` gives LTX-2.5's ancestral steps anyway.
- **Images** are re-compressed at CRF 33 (`detect_params`: 18 from 2.4 on).
- **The prompt enhancer** is the text encoder itself (`PromptEncoder` without
  `--prompt-enhancer-gemma-root` on a `gemma3` encoder): `gemma3_t2v_system_prompt.txt` /
  `gemma3_i2v_system_prompt.txt`, sampling at temperature 0.7 with the model's top-k 64 and
  top-p 0.95, up to 512 tokens (`GEMMA3_ENHANCE_GENERATION_KWARGS`); `--prompt-enhancer MODEL`
  takes another instruct model (a Gemma 4 one: the Gemma 4 settings).
- **The x1.5 upsampler** (`rational_resampler: true`, `spatial_scale: 1.5`:
  `SpatialRationalResampler`): a 3x3 convolution to 9 times the channels, a 3x3 pixel shuffle,
  the file's 5x5 binomial blur at stride 2 ([`upsample.rs`](../src/ltx/upsample.rs)); on Metal a
  whole pass in the VAE session as the x2 one (its 3x3 convolution to 9 times the channels, then
  `lu_rational`: the pixel shuffle and the blur in one kernel). The reference's pipelines
  hard-code x2 (`stage_2 = 2 x stage_1`); here the first stage runs at `den / num` of the size for
  either.
- The guidance parameters are LTX-2.5's (`LTX_2_3_PARAMS`: 30 steps, CFG 3 / 7, STG on block 28,
  rescale 0.7, modality 3); the HQ ones too.

FP8 files: the matrices are E4M3 with one float32 `weight_scale` per matrix, as ComfyUI's
"scaled" FP8 (`crate::model::fp8_scaled`): the products run on the decoded weights (the
reference's `fp8-cast` folds the same scale; its `fp8-scaled-mm` also rounds the inputs to FP8
by the calibrated `input_scale`, Hopper only, which is not done here); on CUDA the E4M3 bytes
go to the device as they are, the scale applied to the GEMM's outputs ([CUDA](#cuda)). The NVFP4 file's layers
have their entries in the header's `_quantization_metadata` (no `comfy_quant` tensors) and are
read as LTX-2.5's.

### IC-LoRA

`Lightricks/LTX-2.3-22b-IC-LoRA-*` are in-context LoRAs (public): union control (depth, pose,
edges), motion tracks, and others trained the same way. `--lora FILE --video-conditioning FILE[:S]`
runs the reference's `ICLoraPipeline` ([`ic_lora.rs`](../src/ltx/ic_lora.rs)): the reference
video's first frames (a video file or a folder of frames) resized and center-cropped to the first
stage's size over the LoRA's `reference_downscale_factor` (its metadata: 2 for union control and
motion tracks, so 192x128 references for a 384x256 first stage), every
`reference_temporal_scale_factor`-th frame kept after the first, encoded by the video VAE and
appended to the first stage's rows as clean latents (`VideoConditionByReferenceLatent`, strength
`S`: their denoising mask `1 - S`), at the positions of their own latent grid with height and width
times the factor (time at the reference's rate, moved back to end with the clip). The LoRA is on
in that stage only: the second stage is the plain distilled one without the references (the
reference's `DEFAULT_IC_LORA_STAGES`), unless `--stage-2-ic-lora`. The user LoRAs hang on a run-time
switch for that, on the CPU and in the Metal session alike.

```sh
# a fox following a clip's edges (ffmpeg -vf edgedetect frames in edges/)
./target/release/oxinfer --model Lightricks/LTX-2.3 --lora ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors \
    --video-conditioning edges/ -p "A red fox running through a snowy forest" --size 768x512 --frames 49 -o fox.mp4
```

The rest of `ic_lora.py` and `dubit.py`:

- **Attention strength and masks** (`ConditioningItemAttentionStrengthWrapper`):
  `--conditioning-attention-strength S` scales the references' attention with the clip's rows,
  `--conditioning-attention-mask FILE[:S]` per region and frame by a grayscale video (read at the
  first stage's size, `downsample_mask_video_to_latent`: area means onto each reference's latent
  grid, the first frame alone, then groups of frames), times `S`. The video self-attention gets
  `ln(mask)` in `build_attention_mask`'s block form (`dit::SelfMask`: the clip, the rows before the
  first masked item, each item from then on, no attention between items), computed by groups of
  queries on the attention with rank-one biases. The device sessions take no mask: with one the
  transformer's blocks run on the CPU kernels (the Metal session's attention kernels have no
  bias).
- **Source audio** (`--audio FILE` with references: `ICLoraPipeline`'s `audio`): the first stage's
  frozen target audio, checked to cover the clip on the 25 per second latent grid; the second
  stage denoises it again unless `--no-refine-audio`, which keeps it and the source's waveform as
  the soundtrack (`keep_source_audio`).
- **Tiles** (`--tile`, `--tile-height`, `--tile-width`, default 1024 x 1536:
  `TiledDiffusionModel` over `X0Model`): per step the transformer runs over fixed windows
  (`split_by_size_pinned`, half of each side shared rounded down to 32 pixels, trapezoidal blend
  masks), each with its clip rows, the conditioning rows whose position bounds overlap it (or
  start before 0) at positions moved to its origin, the mask's rows of them and the whole audio
  stream; the denoised video rows are summed by the windows' weights (a conditioning row's: one
  over the windows keeping it), the audio's averaged. A split full-size stage needs
  `--stage-2-ic-lora` (`resolve_ic_lora_stages`). The references are encoded in one pass (the
  reference encodes a tiled stage's references in the VAE's tiles of its decode tiling: the
  same latents while one tile covers them).
- **DubIt** (`--dubit FILE[:S]` with the DubIt IC-LoRA by `--lora`: `DubItPipeline`): the clip
  takes the video's frames (snapped to `8 k + 1`) and rate, the video is the reference of both
  stages with the LoRA on in both, and its soundtrack's latents (the clip's first rows,
  zero-padded) are appended to the audio rows clean at negative times
  (`patchify_audio_reference_latent`: before 0 by their own span and 0.04 s); the second stage takes
  the first stage's audio in their place and keeps it. The reference is encoded in the VAE's
  default tiles (80 frames, 768 pixels: `VideoEncoder::encode_tiled`), as the reference does.

`Lightricks/LTX-2.3-22b-IC-LoRA-DubIt` and `-HDR` (and most of the others but union control and
motion tracks) are gated: their terms need a logged-in account, so they were not run here; the
pipelines' mechanics were checked with the public union-control LoRA in their place
([verification](#verification-1)).

Not done: `hdr_ic_lora` (EXR / HDR references and outputs: scene-linear EXR frames in the ACES
colour spaces, the HDR LoRA's scene embedding in place of the text, HLG MP4 and EXR sequence
outputs); a tiled stage's references encoded in the VAE's decode tiling.

### The default precision

The default is the newest distilled checkpoint, 1.1, in bf16 (46.1 GB): the FP8 file is of
distilled 1.0 (another fine-tune: block 0's gate projection is 5 % (rel L2) from 1.1's),
and on the M3 Ultra it is neither faster nor smaller in use: the same 768x512, 121-frame run took
115.4 s with bf16 and 117.8 s with FP8 (stages 26.7 + 37.0 s and 28.4 + 35.3 s), with 15.8 GB and 16.9 GB of peak resident set (the checkpoints are mapped; the
GEMMs read bf16 and E4M3 rows alike). What FP8 saves is 16.6 GB of download and disk and as much
page cache; its quantization moves every weight matrix by 2.65 % (rel L2 of the decoded E4M3
rows against distilled 1.0's bf16 ones: 21 matrices of blocks 10, 24 and 40, 2.646e-2 to 2.659e-2,
as E4M3's 3 mantissa bits give), where LTX-2.5's int8 ConvRot file stays within 1.2e-3 of its
bf16 transformer's output (the NVFP4 dev file is a fine-tune of its own, 2.3 % from the bf16 dev
file in block 0's bf16 gate: not a quantization of it). `--transformer fp8` (or `--model Lightricks/LTX-2.3-fp8`)
takes it.

### Verification

Against the release's code (`ltx-core` at github.com/Lightricks/LTX-2 c3a7efb, the commit the
LTX-2.5 numbers above use, which runs every pipeline on LTX-2.3), CPU, float32, on the real
LTX-2.3 weights (distilled 1.1 unless said), fixed random inputs
([`tools/ltx23_ref.py`](../tools/ltx23_ref.py) writes the dumps `ltx_check` compares with):

| part | rel L2 | |
|---|---|---|
| transformer, 2 blocks (feed-forward biases, no keyframe embedding), both streams, i2v-style mixed timesteps, CPU | 1.3e-6 / 8.5e-7 | video / audio velocities; positions bit-identical |
| the guidance passes (STG: video self-attention skipped in block 1, audio in block 0; isolated: no AV cross-attention), CPU | 1.5e-6 / 9.3e-7, 1.3e-6 / 9.1e-7 | `LTXModel` with a `BatchedPerturbationConfig` |
| the same three passes in the Metal session (M3 Ultra: SIMD-group GEMMs, f32 attention) | 1.3e-4 / 9.8e-5, 1.4e-4 / 1.1e-4, 1.3e-4 / 9.5e-5 | half GEMM inputs |
| FP8 file, 6 blocks (blocks 4 and 5 in FP8), CPU / Metal | 1.4e-6 / 8.4e-7; 1.3e-4 / 9.7e-5 | the reference on the same E4M3 rows times `weight_scale` |
| distilled 1.0 (`ltx-2.3-22b-distilled`, bf16), 2 blocks, CPU / Metal | 1.4e-6 / 8.2e-7; 1.4e-4 / 1.0e-4 | the guidance passes alike |
| dev FP8 file (`ltx-2.3-22b-dev-fp8`), 6 blocks, CPU / Metal | 1.4e-6 / 8.7e-7; 1.3e-4 / 9.7e-5 | the guidance passes alike (1.5e-6 / 9.4e-7, 1.5e-6 / 8.7e-7 on the CPU) |
| dev FP8 with the distilled LoRA 1.0 (`ltx-2.3-22b-distilled-lora-384`) at strength 1, switched, 6 blocks, CPU / Metal | 2.7e-6 / 1.9e-6; 1.3e-4 / 9.6e-5 | fused as `LoRAFuser` does (232 layers in those blocks) |
| NVFP4 file (dev), 4 blocks (blocks 2 and 3 in NVFP4), CPU / Metal | 1.6e-6 / 8.6e-7; 1.3e-4 / 9.4e-5 | the reference on the rows decoded by an independent reading of the layout (`ltx23_ref.py`: E2M1 pairs high nibble first, E4M3 scales per 16 values in cuBLAS's tiled order, times `weight_scale_2`) |
| dev transformer, 2 blocks, CPU / Metal | 1.3e-6 / 8.6e-7; 1.4e-4 / 9.5e-5 | the guidance passes alike (1.4e-6 to 1.0e-6 on the CPU) |
| dev with the distilled LoRA 1.1 at strength 1 / 0.25 (switched, as the pipelines run it), 2 blocks, CPU / Metal | 2.8e-6 / 2.1e-6, 2.7e-6 / 1.9e-6; 1.3e-4 / 9.3e-5, 1.3e-4 / 9.5e-5 | the LoRA fused as `LoRAFuser` does (`W += strength B A`) |
| transformer, 8 / 24 / all 48 blocks, CPU | 1.4e-6 / 8.4e-7, 1.9e-6 / 1.2e-6, 3.2e-5 / 5.1e-6 | the reference in float32 with each block's weights read just before it runs (`REF_STREAM=1`); over 48 blocks the forward itself moves by 1.8e-5 / 3.7e-6 when its input moves by 1e-6 (`ltx_check dit` with `LTX_JITTER`): float rounding amplified; the STG and isolated passes 1.3e-4 / 4.4e-6, 2.6e-5 / 4.4e-6 |
| the same 8 / 24 / 48 blocks in the Metal session | 1.3e-4 / 9.9e-5, 1.5e-4 / 1.2e-4, 5.1e-3 / 5.7e-4 | half GEMM inputs, amplified alike |
| Gemma 3 text encoder, all 49 hidden states of a 12-token prompt | 0 (embeddings) to 3.1e-6 (the last, normed) | transformers' `Gemma3ForConditionalGeneration` through `LTXGemmaTextEncoder.encode` (left-padded to 1024); the same token ids |
| the same on the Metal prefill plan | 1.7e-5 to 3.6e-4 | half GEMM inputs |
| features (`FeatureExtractorV2`, the checkpoint's projections) / from the reference's states | 1.5e-6 / 1.1e-6 | video and audio alike |
| text connectors on the prompt's features (video / audio), CPU / Metal | 2.2e-6 / 1.1e-6; 3.6e-5 / 1.2e-4 | `EmbeddingsProcessor.process_hidden_states` |
| text connectors on 20 random feature rows (video / audio), CPU | 3.0e-5 / 3.7e-6 | `create_embeddings`; the reference's own float32 run is 6.3e-6 / 1.5e-6 from its float64 run, oxinfer 3.6e-5 / 2.9e-6 (one random row is ill-conditioned: 1.1e-3 there, 1.9e-4 for the reference; on the prompt's features oxinfer is 3.2e-6 / 1.9e-6 from the float64 run, the reference's float32 run 1.5e-6 / 1.9e-6) |
| video VAE decoder (3 x 4 x 6 latents) / encoder (an image) | 3.1e-6 / 5.1e-6 | `vae.*` of the checkpoint |
| audio decoder (20 latents) / vocoder with BWE | 5.4e-7 / 1.1e-5 | `audio_vae.*`, `vocoder.*` |
| spatial x2 / x1.5 (the rational resampler) / temporal x2 upsampler (3 x 4 x 6 latents) | 9.7e-6 / 1.6e-5 / 1.6e-5 | `upsample_video` with the checkpoint's statistics |
| the same, whole Metal passes (M3 Ultra: `lv_gemm_sg`): x2 on 16 x 8 x 12 latents / x1.5 on 13 x 12 x 16 (768x576x97's first stage) and 3 x 4 x 6 | 4.5e-4 / 8.7e-4, 7.9e-4 | half GEMM inputs (CPU path 1.3e-5 / 1.4e-5); 0.31 / 0.35 s against 1.35 / 1.30 s per op (`ltx_check upsample`) |
| video VAE decoder (3 x 4 x 6 latents) / encoder (an image), whole Metal passes on the M3 Ultra | 2.5e-4 / 7.0e-4 | 768x512x121: 5.8 s against 23.9 s per op, 2.7e-4 from the CPU path (`ltx_check vaebench`) |

The whole pipeline against the reference's own pipeline classes (`ltx23_ref.py pipe`:
`DistilledPipeline`, `ICLoraPipeline`, `TI2VidTwoStagesPipeline` at c3a7efb on the CPU in float32,
their bfloat16 replaced by float32, the transformer streamed block by block in float32, Gemma 3 on
its bf16 weights upcast at use; `ltx23_ref.py cmp` against oxinfer's `OXINFER_LTX_DUMP`), the
noise read from the same file in both programs (`--noise files:DIR`), M3 Ultra, distilled 1.1
unless said; a golden retriever in a meadow, 384x256, 25 frames, two stages (8 + 3 Euler steps):

| run | text context (video / audio) | stage 1 video / audio | upsampled | stage 2 video / audio | frames | soundtrack |
|---|---|---|---|---|---|---|
| t2v (`DistilledPipeline`), CPU | 2.2e-6 / 1.1e-6 | 8.0e-4 / 4.0e-5 | 1.1e-3 | 5.5e-3 / 3.6e-4 | PSNR 56.2 dB | SNR 55.0 dB |
| the same on Metal | 4.1e-5 / 1.2e-4 | 7.7e-3 / 1.1e-3 | 1.0e-2 | 3.6e-2 / 2.5e-3 | 39.9 dB | 34.4 dB |
| i2v (a frame of the CPU clip at frame 0, `--image-crf 0`), CPU | 2.2e-6 / 1.1e-6 | 4.5e-5 / 1.4e-5 | 5.7e-5 | 2.2e-4 / 9.3e-5 | 71.9 dB | 61.1 dB |
| the same on Metal | 4.1e-5 / 1.2e-4 | 3.9e-2 / 1.6e-2 | 5.1e-2 | 7.1e-2 / 1.4e-2 | 34.7 dB | 22.7 dB |
| IC-LoRA (`ICLoraPipeline`, union control: the CPU clip's edges as 25 PNG frames, a red fox in a snowy forest), CPU | 1.2e-6 / 9.6e-7 | 5.4e-5 / 1.3e-5 | 6.7e-5 | 2.1e-4 / 9.6e-6 | 70.8 dB | 75.3 dB |
| the same on Metal | 2.6e-5 / 9.6e-5 | 3.0e-3 / 5.2e-4 | 3.7e-3 | 3.4e-2 / 8.8e-4 | 37.7 dB | 35.1 dB |
| dev FP8 + the distilled LoRA 1.0 (`TI2VidTwoStagesPipeline`: 4 guided steps of 4 passes, then the LoRA's 3 steps; the soundtrack kept from stage 1), CPU | 2.2e-6 / 1.1e-6 | 2.2e-3 / 1.5e-4 | 3.2e-3 | 0.14 / (stage 1's) | 31.5 dB | 55.0 dB |
| the same, stage 2 from the reference's upsampled latents (`OXINFER_LTX_LOAD`; oxinfer's own stage-1 audio: see below) | | | | 2.3e-2 / | 46.5 dB | |
| the same without the LoRA (`--distilled-lora-strengths 0,0`, `REF_LORA_STRENGTH=0`) | | | | 1.2e-5 / | 78.3 dB | |
| the dev pipeline on Metal | 4.1e-5 / 1.2e-4 | 4.0e-2 / 2.9e-3 | 5.7e-2 | 0.50 / | 20.3 dB | 33.5 dB |

(rel L2 of the latents; PSNR of the 8-bit frames as written, SNR of the decoded waveform.) With
plain Euler steps LTX-2.3's distilled pipelines stay closer to the reference than LTX-2.5's
ancestral ones above; on Metal the half-precision GEMM inputs give the same clip with small
differences (the frames at 35 to 40 dB). The dev pipeline's distance from the reference is float rounding, amplified: the reference's
own float32 run is as far from its float64 one. Run again on a DGX Spark (CPU, float32; dev FP8 +
the distilled LoRA 1.0, the same prompt, 384x256 x 25 frames, 4 guided steps, the same noise
file), with the reference's stages in float64 (`REF_F64_STAGE=1,2`: the transformer and the
denoising loops; the text encoder, upsampler and decoders as they are):

| run | stage 1 video / audio | upsampled | stage 2 video |
|---|---|---|---|
| the reference in float32 against float64 | 7.6e-4 / 1.4e-4 | 1.7e-3 | 0.15 |
| oxinfer against the reference in float64 | 2.7e-3 / 6.4e-4 | 6.0e-3 | 0.24 |
| oxinfer against the reference in float32 | 3.4e-3 / 7.7e-4 | 7.7e-3 | 0.26 |
| stage 2 alone from the same input (`OXINFER_LTX_LOAD` / `REF_LOAD`: the upsampled video and stage 1's audio): the reference in float32 / oxinfer, against float64 | | | 8.6e-4 / 2.4e-3 |
| the same, 1e-6 relative change of the upsampled latents (`REF_JITTER`, a jittered file), the reference / oxinfer | | | 1.8e-4 / 3.1e-4 |

The guided first stage (CFG 3 and 7, STG) and the LoRA's second stage both amplify, and the
second stage follows the frozen audio of the first through the audio-to-video attention: with
only the upsampled video loaded (the row of the first table above) oxinfer kept its own stage-1
audio, 7.7e-4 off, and its second stage's first velocity was then 1.0e-2 off, against 1.4e-4 for
the same call from the reference's whole input (`REF_DUMP_CALL=2:1`, `ltx_check dit` on the
dump; 3.1e-4 from the float64 call, the reference's float32 1.9e-4). oxinfer is run to run
identical, and its rounding is 1.5 to 3.5 times the reference's (summation orders), the same
order; without the LoRA the second stage stays at 1.2e-5 (it amplifies far less). One forward of
all 48 blocks with the LoRA on random inputs: 9.2e-5 / 5.5e-6 from the float64 reference, which
in float32 is 3.9e-5 / 1.4e-6 from it. On
Metal the dev pipeline gives another sample of the same clip (a man by a flag in a meadow under a
mountain, the dog running at the camera; his shirt and pose differ).

The rest of IC-LoRA and DubIt against the reference's `ICLoraPipeline` / `DubItPipeline` (the
same `ltx23_ref.py pipe` setup; DGX Spark, CPU, float32): the dev FP8 file run as the distilled
pipeline (8 + 3 Euler steps, no guidance: what the pipelines take, the distilled checkpoint
being too large to fetch here), the public union-control LoRA (in place of the gated DubIt one
for DubIt), the text contexts oxinfer's connectors make of random features
(`OXINFER_LTX_FEATURES=5:12`) given to the reference (`REF_CTX`), the noise from the same file;
384x256, 25 frames, the edges of a moving circle and lines as 25 PNG frames:

| run | stage 1 video / audio | upsampled | stage 2 video / audio | frames | soundtrack |
|---|---|---|---|---|---|
| plain (the comparison's baseline) | 2.0e-5 / 3.2e-6 | 3.0e-5 | 8.9e-6 / 3.2e-6 | 84.4 dB | 82.7 dB |
| `--conditioning-attention-mask` (a moving horizontal gradient) at 0.5 (`REF_MASK`, `REF_ATTN=0.5`) | 1.2e-5 / 2.8e-6 | 2.2e-5 | 6.3e-6 / 3.1e-6 | 88.2 dB | 75.4 dB |
| `--audio` (a 2 s stereo WAV: stage 1's frozen audio, refined in stage 2) | 3.4e-5 / 2.4e-4 | 4.7e-5 | 1.4e-5 / 1.8e-5 | 83.8 dB | 64.3 dB |
| `--tile --tile-height 128 --tile-width 192 --stage-2-ic-lora` (stage 2 in 2 x 2 windows) | 2.0e-5 / 3.2e-6 | 3.0e-5 | 5.9e-5 / 5.6e-6 | 77.8 dB | 71.7 dB |
| `--dubit` (the edges as an H.264 + AAC clip, both programs on oxinfer's decode of it: `ltx_check videoin`, `REF_VIDEO_DUMP`) | 3.0e-5 / 6.1e-5 | 3.9e-5 | 3.1e-5 / 6.1e-5 | 78.3 dB | 65.9 dB |

Each piece moves the reference's own run far more than the two programs differ (the mask at 0.5:
0.49 of stage 1's video against the plain run; the source audio: 0.19 of the video). The
source's audio latents (stage 1's, frozen) are the audio encoder's 2.4e-4; DubIt's stage 2 keeps
stage 1's audio (the same 6.1e-5).

Whole runs (Mac Studio M3 Ultra, 96 GB, Metal: the whole-pass transformer session, which GPUs
without matrix units now run, [above](#on-the-gpu); `--profile ci` build, the machine shared with
a cluster server), frames looked at:

| run | frames | time | |
|---|---|---|---|
| t2v 768x512, two stages (8 forwards at 384x256, 3 at 768x512) | 121 | 115.4 s | text 9.1 s, stage 1 26.7 s (3.3 s a forward), stage 2 37.0 s (11.4 s a forward with the upsampler), VAE 24.9 s, audio 2.3 s; a golden retriever running through a meadow toward the camera; 15.8 GB peak resident |
| the same, `--transformer fp8` (distilled 1.0) | 121 | 117.8 s | stages 28.4 + 35.3 s; the dog running, another sample; 16.9 GB |
| a woman in a kitchen saying a line (the prompt's quotes) | 121 | 114.0 s | Cohere Transcribe 2 transcribes the soundtrack as "Good morning! Today we are going to bake fresh bread together." (the prompt's words) |
| i2v 768x512 (`--init-image`: a frame of the dog clip) | 97 | 94.5 s | the first frame is the image (re-compressed at CRF 33); the dog sits down in the grass |
| `--upsampler x1.5`, 768x576 (the first stage at 512x384) | 97 | 116.2 s | stage 1 38.4 s (4.8 s a forward); a fox crossing a snowy pine clearing |
| one stage 384x256 | 25 | 30.2 s | 8 forwards in 15.0 s (1.9 s each); `--device cpu`: 76.1 s, 7.3 s a forward |
| `--enhance-prompt` ("a cat plays piano in a jazz bar"), one stage 384x256 | 25 | 44.8 s | text 23.1 s with Gemma 3's rewrite ("Style: cinematic-realistic. A ginger tabby cat ... playing a miniature grand piano ..."); the video follows it |
| audio to video (`--audio`: the kitchen clip's 5 s soundtrack), 768x512 | 113 | 96.4 s | a bearded man at a studio microphone talking, the source's soundtrack kept |
| retake of seconds 1 to 2.5 of the kitchen clip | 121 | 172.3 s | frames outside the window as they were, inside new ones; the soundtrack still transcribes as the line |
| dev transformer, guided one stage (30 steps x 4 passes), 384x256 | 25 | 231.2 s | 7.2 s a step (1.8 s a pass); a red fox trotting through snow between pines |
| dev + `--distilled-lora` (1.1), 768x512, two stages (30 guided steps at 384x256, the LoRA's 3 at 768x512) | 49 | 340.0 s | stages 272.6 + 21.8 s; the dog running through a meadow; 23 GB peak resident |
| HQ: dev + `--distilled-lora --hq` (res2s, 15 steps x 3 passes, the LoRA at 0.25 then 0.5), 384x256 | 25 | 281.8 s | stages 221.9 + 20.9 s; a fox in the snow (drawn, cartoon-like at this size) |
| text to audio, dev, 30 guided steps (`--audio-only`, rain on a tin roof, distant thunder) | 5 s | 43.0 s | the audio stream alone in the session; broadband noise heaviest in the low frequencies |
| dev NVFP4 file, guided one stage, 384x256 | 25 | 167.0 s | 4.9 s a step (the bf16 dev file 7.2 s); the fox in the snow; 26.6 GB peak resident (the repacked blocks) |
| t2v 768x512 with the VAE's and upsampler's whole Metal passes (`lv_gemm_sg`), the first run's prompt and seed | 121 | 85.5 s | text 0.9 s (warm), stage 1 26.5 s, stage 2 34.8 s, VAE 6.0 s (24.9 s per op above), audio 2.4 s; the golden retriever running through a meadow along a fence |
| `--upsampler x1.5`, 768x576, the same | 97 | 95.2 s | stages 38.2 + 33.2 s, VAE 5.4 s; the fox crossing the snowy clearing; with the per-op upsampler and VAE (`OXINFER_LTX_UP_GPU=0 OXINFER_LTX_VAE_GPU=0`) 110.7 s: VAE 20.8 s, stage 2 33.0 s (the upsampler's 0.35 against 1.3 s is within the stage's spread) |
| IC-LoRA, union control: the t2v clip's edges (`ffmpeg -vf edgedetect`, 49 frames) for "a red fox running through a snowy forest", 768x512 | 49 | 59.5 s | stages 22.5 + 17.0 s; the fox runs the dog's path toward the camera, tree trunks where the fence posts were |
| dev FP8 file (`--transformer dev-fp8`), guided one stage (30 steps x 4 passes), 384x256 | 25 | 159.9 s | stage 153.7 s (5.1 s a step); a red fox trotting through snow between trees (drawn, cartoon-like at this size) |
| dev FP8 + `--distilled-lora --distilled-lora-version 1.0`, 768x512, two stages | 49 | 268.1 s | stages 210.6 + 19.5 s; a golden retriever trotting through a meadow behind branches |

The repository ids resolve through the download cache as a fetch does (`--download-only` on a
cache holding the files: `Lightricks/LTX-2.3` takes distilled 1.1 and Gemma 3,
`--transformer dev --distilled-lora` the dev file and LoRA 1.1, `Lightricks/LTX-2.3-fp8` its
checkpoint), and `oxinfer serve --model ltx23=Lightricks/LTX-2.3` ran a `/v1/videos` job
(384x256, 25 frames, one stage) to an H.264 + AAC file in 90 s.

On the CPU (DGX Spark, GB10: 20 Arm cores, NEON; the same `--profile ci` build, `--device cpu`;
[the CUDA session](#cuda) came later): 384x256, 25 frames, one stage in 148.7 s (15.3 s a forward;
without `--device cpu` the per-op CUDA GEMMs make it 117.5 s, 6.3 s a forward); 768x512, 121
frames, two stages in 23 min 36 s (stage 1 471.3 s: 59 s a forward; stage 2 702.9 s: 234 s a
forward; VAE 212.7 s), 50 GB peak resident set with the mapped checkpoint. The same seed and
prompt as the M3 Ultra's first run above give the same video (the distilled steps are plain Euler):
35.9 dB PSNR between the two H.264 files (34.3 dB luma), the dog's every pose the same; the
soundtracks are 6.9 dB apart (SNR of the decoded AAC: the audio stream follows its latents' small
differences further). The 2 blocks above on NEON are 1.3e-6 / 9.0e-7 from the reference.

## Not done

- x264's adaptive quantization of the re-compressed conditioning images (oxideav's H.264 encoder
  has constant QP only: the frame QP x264 picks is used).
- The guided pipelines' `skip_step` with only one stream skipping a step runs both streams (the
  reference leaves the skipped stream out of that pass); off by default.
- The IC-LoRA pipeline `hdr_ic_lora` ([IC-LoRA](#ic-lora)), and the guidance factories by sigma.
- The chunked long-clip forms of audio to video (`ChunkConfig`: one chunk here) and the release's
  EXR / HDR inputs of retakes.
- oxideav's YUV to RGB conversion rounds where swscale (the reference's PyAV) truncates, which
  moves a retake's source latents by 2 % (above).
- DFR's detailing IC-LoRA second stage and its spatial epilogue (`spatial_upscalings = 2`): the
  LoRA is not part of the release's files.
- The DiffVAE's tiled decode (the reference's memory-driven tiles and its keyframe-anchored
  decode).
- LTX-2.3: the DFR rounds (the reference refuses them without the keyframe embedding);
  `fp8-scaled-mm`'s rounding of the inputs to FP8 by `input_scale` (Hopper-only in the reference:
  the FP8 files' products run on the decoded weights here); `hdr_ic_lora` and a tiled stage's
  IC-LoRA references in the VAE's decode tiling ([IC-LoRA](#ic-lora)); the attention masks in the device
  sessions (the CPU runs the blocks then).
- CUDA: the VAE engine's convolution kernel is the decode's time (95 % of it on the Spark, by
  `nsys`) and runs far from the tensor cores' rate, bound neither by its products (one product a
  step instead of two: 15 % on the Spark, nothing on the RTX PRO 6000) nor by its loads (the
  next step's operands read during the current one's products: the same time, bit-identical);
  where it is bound was not found (no performance counters for this user on either machine).
  The DiffVAE's neighborhood attention runs on the CUDA cores (f32 arithmetic over half
  operands): its stage 5 is most of a 768x512 decode. The weights read in place are for
  unified memory only (a discrete card copies them).
- The NVFP4 file is repacked into ggml's blocks at load (3 s, 18.7 GB of anonymous memory beside
  the mapped file: 34 GB resident at 384x256): the kernels do not read ComfyUI's packing (high
  nibble first, scales in cuBLAS's tiled order) in place.
