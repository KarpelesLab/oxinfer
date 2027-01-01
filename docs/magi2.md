# MAGI-2 (Sand AI)

Sand AI's MAGI-2 family generates video with its soundtrack from a text prompt (and an
optional reference image) in one transformer that sees video, audio and text tokens in a single
sequence. The catalog includes the following checkpoints.

| repo | license | what | status here |
|---|---|---|---|
| `sand-ai/MAGI-2-preview` | Apache-2.0 | 114B / 6B-active MoE transformer (`preview/`, 228 GB bf16) at 512x896, then a dense 6.7B refiner (`refiner/`, 13.5 GB) to 1088x1920; Qwen3.5-27B text encoder, Wan2.2 VAE, TurboVAED fast decoder, Stable Audio Open's VAE | CPU port matching the reference; real weights on CUDA (experts Q4): [a real run](#a-real-run), [Status](#status) |
| `sand-ai/MAGI-2` | MAGI Model Community License (non-commercial) | 482B / 27B-active, 540p / 720p at 25 fps, stereo 44.1 kHz, 16 steps without CFG, no refiner; Qwen/Qwen3.5-27B, MAGI-2-TurboVAED, EAR VAE | config-driven layout from the model card and weight index; **not run with weights** (965 GB bf16) |
| [`AtomicChat/MAGI-2-W3A8`](#atomicchatmagi-2-w3a8) | MAGI Model Community License (non-commercial) | 214.73 GB W3A8 transformer | catalog only |

The port follows the preview's reference implementation (`SandAI-org/MAGI-2-preview`,
Apache-2.0, Copyright 2026 SandAI): `inference/model/magi2_preview.py`, `magi2_refiner.py`,
`inference/pipeline/{inference_engine,sampler,preview_data_proxy,refiner_data_proxy}.py`,
`inference/model/qwen35.py`. Code: `src/magi2/` (`oxinfer::magi2`), CLI `src/magi2_cli.rs`.

## Serving the preview

A server built with `media` can run `sand-ai/MAGI-2-preview` as an asynchronous
video job. Review [memory requirements](#memory-and---quant) and allow about
302 GB of disk space for the complete release. A server download includes
the image encoder and refiner. You can also give a local release folder.

```sh
oxinfer serve --listen 127.0.0.1:8080 --model film=sand-ai/MAGI-2-preview,quant=q4
```

In another terminal, start a small job and keep the returned `id`.

```sh
curl -s localhost:8080/v1/videos -H 'Content-Type: application/json' -d '{
  "model":"film","prompt":"Rain falls on a pond, with the sound of raindrops.",
  "size":"448x256","seconds":2,"steps":20,"seed":42
}'
```

The defaults are 896×512, 10 seconds, 100 steps and seed 42. Set `seconds`
for the duration and use multiples of 32 for each side. Supply an optional
`negative_prompt`. For image guidance use either `first_frame` or an array
of images in `references`. For the second stage set `refine` to a size such
as `1920x1088`. It doubles the frame rate and adds `refiner_steps` (default
5) to the progress total. Local releases need `vae/Wan2.2_VAE.pth` for
images and `refiner/` for refinement.

Poll `GET /v1/videos/{id}`. Once complete, `GET /v1/videos/{id}/content`
returns the video with sound. Add `?variant=audio` for WAV or
`?variant=thumbnail` for PNG. `POST /v1/videos/{id}/cancel` stops the
job between stages or transformer passes. [MCP](mcp.md) exposes the
same fields through `oxinfer_generate_video` and the job through
`oxinfer_video_jobs`. The pipeline name is `magi2-preview`.

A loaded preview reserves its estimated memory and keeps the release
location and settings. Each job loads the weights in stages, freeing the
text encoder before the transformer runs. Model options include `device`,
`steps`, `quant` for the routed experts (default `q4`) and `text_quant` for
the text encoder (default `bf16`). Full MAGI-2 and W3A8 have no server
pipeline.

## The math (preview)

### Sizes

Preview transformer (`configs/magi2_preview.json`): 40 layers, hidden `C = 3072`, 24 query heads
of 128 over 24 key / value heads, 4 hyper-connection streams (the residual is `4 C = 12288`
wide), one attention sink per head. Layers 0, 1, 38, 39 are "multi-modality" (their norms and
projections have one weight set per modality: video, audio, text) and dense (SwiGLU 8192);
layers 2..37 are MoE. Inputs: video latents 48 channels, audio latents 64, text rows 5120.

Refiner (`configs/magi2_refiner.json`): 30 layers of 4096, 32 query heads of 128 over 8 key /
value heads, dense SwiGLU 10920, multi-modality layers 0, 1, 28, 29, per-head attention gate,
no sinks, no hyper-connections, block-local attention.

### One sequence for every modality

Per item of a batch (`SingleData` in `preview_data_proxy.py`), concatenated in this order and
zero-padded to the widest channel count:

1. the video latent `[48, T, H, W]` as `T H W` tokens in `(t, h, w)` raster order (patch 1);
2. the audio latent rows `[L, 64]`;
3. the text rows `[n, 5120]`;
4. per reference image `k`: one row (the prompt's hidden states averaged over the tokens of
   `<Figure k>`, routed as **text**) then the image latent's `h w` tokens (routed as **video**).

Several items (the conditional and unconditional branches of a step) are packed one after
another; attention never crosses items (`cu_seqlens`). The modality of each token picks the
weights in multi-modality layers. Internally the rows are kept stably sorted by modality
(`ModalityDispatcher`); attention runs in token order.

### Coordinates and the rotary embedding

Each token gets a coordinate row `(t, h, w, T, H, W, T_ref, H_ref, W_ref)` (`get_coords`):

- video: its grid position, size `(T, H, W)`, reference = size (`"extra"`);
- audio row `i`: `(i, 0, 0)`, size `(L, 1, 1)`, reference `((L - 1) // 8 + 1, 1, 1)`;
- text row `j` of `n`: `(j - n, 0, 0)`, size `(n, 1, 1)`, reference `(1, 1, 1)`;
- reference image `k`: its pooled row at `(T + 2 + k, -1, -1)` with size and reference
  `(1, h, w)`, its tokens on a `(1, h, w)` grid offset to time `T + 2 + k`.

`ElementWiseFourierEmbed(head_dim)`: `B = head_dim / 8 = 16` bands `1 / 10000^(i / B)` (stored
as `pre_adapter.rope.bands`). Per axis `d`: `scale = (ref - 1) / (size - 1)` (1 when both are
1), `center = (size - 1) / 2` for height and width (0 for time), angle
`(x - center) * scale * band`. The table is `[sin(t, h, w bands) | cos(...)]`: 48 + 48 values,
so text rows (scale 0 in time, 1 x 1 grids) all get the null rotation. It rotates the first
`96` of each head's 128 channels in the rotate-half layout (`x1 cos - x2 sin`,
`x2 cos + x1 sin` over the two 48-wide halves); the last 32 channels are not rotated.

### Diffusion time

The transformer has no AdaLN: the time enters as data. Each video and audio token's diffusion
time `t = timestep / 1000` (text and image tokens: 0) is embedded as
`sinusoidal_embedding_1d(64, t)`: `[cos(1000 t f_i), sin(1000 t f_i)]`,
`f_i = 10000^(-i / 32)`, and **overwrites the first 64 channels** of every embedded row.

### Pre-adapter and post-adapter

`x_row = W_m x + b_m` per modality (`video_embedder` 48 -> 12288, `audio_embedder` 64 -> 12288,
`text_embedder` 5120 -> 12288, float32). The output: video rows through
`final_norm_video` (RMS norm with weight `1 + w` over 12288) and `final_linear_video` (12288 ->
48), audio likewise (-> 64): the velocities.

### Norms

Every RMS norm is `x / sqrt(mean(x^2) + 1e-6) * (1 + w_m)` with the modality's weight set
(`MultiModalityRMSNorm`). The q / k norms run per head (over 128).

### Hyper-connections (mHC)

The residual `s` is `n = 4` streams of `C`. For each sublayer (attention, then MLP) of layer
`l`, with `phi` `[n C, 2n + n^2]` (`mhc_phi_fused_{attn,mlp}`), scalars `alpha_{pre,post,res}`,
biases `b_pre` `[n]`, `b_post` `[n]`, `b_res` `[n, n]` and `k = 1 / sqrt(n C)`:

```
f          = RMSNorm_m(s.flatten(), mhc_norm) @ phi            # [2n + n^2] per token
h_pre      = sigmoid(alpha_pre  k f[0:n]   + b_pre)
h_post     = 2 sigmoid(alpha_post k f[n:2n] + b_post)
h_res      = Sinkhorn(alpha_res k f[2n:] + b_res)               # n x n, 20 iterations
x          = sum_i h_pre[i] s[i]                                 # the sublayer's input [C]
y          = sublayer(x)
s'[i]      = sum_j h_res[i, j] s[j] + h_post[i] y
```

Sinkhorn: `m = exp(h - max(h))`, then 20 times: divide every column by its sum (+1e-12), then
every row by its sum (+1e-12). One `mhc_norm` serves both halves of a layer.

### Attention

```
x      = RMSNorm_m(x, pre_norm)
g      = linear_g_m(x)                       # one gate logit per query head
q,k,v  = linear_qkv_m(x)                     # [24 x 128 | 24 x 128 | 24 x 128]
q, k   = RMSNorm_m(q, q_norm), RMSNorm_m(k, k_norm)   (per head)
q, k   = rope(q), rope(k)
o      = softmax(q k^T / sqrt(128) ; sink) v   # within each packed item
o      = o * sigmoid(g)                      # per head
out    = linear_proj_m(o)
```

Sinks (`attention.sinks`, `[1, 24]`, `FA3VarlenFuncWithSink` with `sink_layout="sh"`): one extra
logit per head in the softmax's denominator with no value, i.e.
`o = o_plain * exp(lse - logsumexp(lse, sink))` (the reference's FA3 extension is not public in
source here; this is its documented correction and what the parity tests' stand-in computes).

### Dense MLP

`swiglu7` over interleaved rows of `up_gate_proj` (even columns gate `g`, odd columns value `u`):
`min(g, 7) * sigmoid(1.702 min(g, 7)) * (clamp(u, -7, 7) + 1)`, then `down_proj`.

### Multi-head MoE (layers 2..37)

```
x      = RMSNorm_m(x, pre_norm)            # 3 modality weight sets in every MoE layer
z      = split_linear(x)                   # 3072 -> 3072
z_h    = z cut into 12 heads of 256
for each head h:  scores_e = sigmoid(z_h . gate[h, e])        e in 0..256
                  E_h      = top-6 of (scores + expert_bias[h])   # the bias only selects
                  p_e      = scores_e / sum_{E_h} scores * 4.9    # route_norm, route_scale
                  y_h      = sum_{e in E_h} p_e W_down[h,e] swiglu7(W_gate[h,e] z_h, W_up[h,e] z_h)
moe    = merge_linear(concat_h y_h)
shared = shared_expert_fc2(swiglu7(shared_expert_fc1(x)))             # 1280 wide
modal  = ms_fc2_m(swiglu7(ms_fc1_m(x)))                               # per modality, 1280 wide
out    = moe + shared + modal
```

`W_gate`, `W_up` are stored `[12 * 256, 256, 1280]` and `W_down` `[12 * 256, 1280, 256]` in the
`x @ W` orientation (transposed at load). `router.expert_bias_ema` is unused at inference.

### The refiner

Same adapters and coordinates (without the time overwrite), plain residual:
`h += attn(h); h += mlp(h)` (the residual in float32 after the first MLP). Attention:
`pre_norm`, `linear_qkv` (32 + 2 x 8 heads), `linear_g` gate, q / k norms, rope, then the block
window of `Magi2RefinerDataProxy` (`attn_config.mode = "window"`, `level = "block"`,
`block_mode = "grid"`): video positions are cut into blocks of `8 x 4 x 4` (`t x h x w`, the
last block of an axis shorter), a video token attends to the video tokens of the blocks within
2 blocks on every axis (a `5 x 5 x 5` neighbourhood, clipped at the edges) and to every
non-video token; a non-video token attends to every token. (The reference reorders the tokens
block by block to express this as ranges for MagiAttention; the result is the same.)

### Text encoding

`Qwen35TextEncoder(skip_layer=2)`: a JSON prompt with a `global_layer` is first rewritten by
`json_to_compact_markdown` (other prompts as given), tokenized by the release's
`text_encoder/tokenizer.json` with an extra pre-tokenizer split, without chat template or special
tokens, at most 7000 tokens, through `Qwen3_5TextModel`; the condition is `hidden_states[-3]`:
the residual after 62 of the 64 layers (`[n, 5120]`), before the final norm (transformers 5.5
records the embeddings, each layer's output, and puts the final norm's output in the last place,
so `[-3]` is layer 61's output; oxinfer captures layer `64 - 2 - 1`). The unconditional branch
encodes the reference's long negative prompt (`use_negative_prompt`).

The extra split is meant to isolate CJK characters, but its pattern's last range,
`\U00020000-\U0002FFFF`, is not an escape the tokenizers library's regex engine knows: it reads
as the characters `U 0 0 0 2 0 0 0`, the range `0-U`, then `0 0 0 2 F F F F`. So the reference
isolates the digits, `: ; < = > ? @` and the capitals `A` to `U` (U+0030..U+0055) and not the
CJK extension planes; the model was conditioned that way, and oxinfer's split does the same
(`<Figure 1>` is 7 tokens: `<`, `F`, `igure`, ...). Round 1 had the intended ranges, which gave
other tokens for any prompt with a digit or a capital past its first letter.

Checked against transformers 5.5.0 (the reference's pin) with the reference's own
`Qwen35TextEncoder` on a tiny random Qwen3.5 in the release's layout
(`Qwen3_5ForConditionalGeneration`: Gated DeltaNet and gated attention layers, a vision tower
the text model leaves out; `tools/magi2_text_tiny.py`, `tests/data/magi2_text/`,
`magi2::text::tests`): the same token ids (plain, CJK, the image-to-video prompts, a structured
prompt of 1432 tokens), `hidden_states[-3]` within 2e-6 .. 2.2e-5 (relative max; `[-2]` and the
final norm's `[-1]` differ by more than 1e-2), the same `<Figure 1>` rows and pooled row
(< 1.4e-5). The reference's `Qwen3_5TextModel.from_pretrained` does load the language model of
the `Qwen3_5ForConditionalGeneration` checkpoint (the script checks a weight).

The release's own `text_encoder/tokenizer.json` with the split gives the reference's token ids
(its `AutoTokenizer` with the same split) for a plain prompt (23 tokens), the image-to-video
prompt (25; the same 6 `<Figure 1>` rows), a mixed CJK / digits / emoji / tab / newline prompt
(54) and the structured sample's markdown (537): `magi2::text::tests::the_release_tokenizer_matches_the_reference`
(ignored; run with `MAGI2_TOKENIZER_CHECK`, on shiro).

### Image to video

`--image FILE` (`--init-image` too; the reference's `--image`; repeated: `<Figure 1>`,
`<Figure 2>`, ...) runs the reference's image path (`Magi2InferenceEngine.evaluate`,
`_encode_images`, `get_special_token`):

1. the prompt: `_ensure_figure_tokens` appends `The first frame refers to <Figure 1>`: a
   structured prompt gets `reference_layer: [that line]` (its compact markdown ends with it),
   any other the words `reference_layer:The first frame refers to <Figure 1>` glued to its end
   (no space, as the reference does). The negative prompt is unchanged;
2. the pixels (`_encode_image`, `ref_image_type = "original"`): the image's long side scaled to
   the generation's long side (the other side truncated), fitted into that box with Pillow's
   LANCZOS and letterboxed on white (`resizepad`), then diffusers'
   `VideoProcessor(vae_scale_factor=32)`: both sides floored to multiples of 32 and LANCZOS
   again, `2 x / 255 - 1`, cast to bfloat16 (`magi2::pipeline::image_pixels`). The reference
   image keeps its own aspect: at 448x256 a 2706x1512 photograph becomes 448x224 pixels,
   `14 x 28` latents (h x w); it is a reference the clip's first frame follows, not the first frame
   itself;
3. the Wan2.2 encoder (`vae/Wan2.2_VAE.pth`, fetched with `--image`) to `[48, 1, h/16, w/16]`;
4. its text row: the prompt's condition averaged over the tokens overlapping `<Figure k>`
   (`get_target_token_indices` from the tokenizer's offsets; zeros if the prompt does not
   mention it);
5. packed after the text rows of both guidance branches (`use_ref_for_uncond`): the pooled row
   (text), then the latent's tokens (video) at time `T + 2 + k` (see the coordinates above).

Checked: the preprocessing equals the reference's (`resizepad` and diffusers'
`VideoProcessor.preprocess` run on a random image, landscape and portrait generations, a
portrait image: every bfloat16 pixel equal, `magi2::pipeline::tests`), the prompt rewriting and
the pooled row as above, the packing and the transformer with a reference image in
`magi2::tiny::tests` (8.1e-7), the Wan2.2 encoder in its own tests. Not done: the reference's
prompt enhancement (an external LLM, for text to video too) and diffusers' EXIF transpose of a
rotated JPEG (oxinfer reads the pixels as stored).

MAGI-2 (full)'s model card lists image to video (and references) with the Wan2.2 encoder for
the first frame; its packing is assumed to be the preview's (inferred, its code was not read).
The same flags are meant for it, but MAGI-2 (full) is not runnable here.

### Sampling (preview stage)

- Lengths: `frames = round(25 s)`, `T = (frames - 1) // 8 + 1` latent frames (32 for 10 s),
  latent `H/16 x W/16`; audio `L = round(25 s)` rows of 64.
- Noise: video `N(0, 1)` `[48, T, h, w]`, audio `N(0, 1)` `[L, 64]` (no audio input exists).
- `FlowUniPCMultistepScheduler` (Wan's flow UniPC: order 2, `bh2`, predict x0, lower order on
  the last step, final sigma 0), `set_timesteps(100, shift=7)`:
  `sigma = linspace(0.999, 0, 101)[:-1]`, `sigma' = 7 sigma / (1 + 6 sigma)`, integer timesteps
  `floor(1000 sigma')` (the model sees `t = timestep / 1000`), one scheduler each for video and
  audio. The model predicts the velocity `v`; `x0 = x - sigma v`.
- Guidance: the conditional and unconditional items (negative prompt; a reference image stays in
  both: `use_ref_for_uncond`) in one packed batch; `v = v_u + 5 (v_c - v_u)` for video,
  `v_u + 7 (v_c - v_u)` for audio. CFG trick, dynamic CFG, skimmed CFG and CFG rescale are off in
  the shipped config.

### Refiner stage

- The preview's video latent (audio dropped) is upscaled `trilinear, align_corners=True` to
  `2 T - 1` frames at `1088/16 x 1920/16 = 68 x 120`.
- Renoised: `x = x sigma + noise sqrt(1 - sigma^2)` with `sigma` the zero-SNR DDPM schedule's
  value at index 220 (`ZeroSNRDDPMDiscretization`: betas `linspace(sqrt(0.00085), sqrt(0.012),
  1000)^2`, `sqrt(cumprod(1 - beta))` rescaled to end at 0).
- 5 UniPC steps at shift 5, guidance 2 (one pass per branch), no audio tokens.

### Decoding

TurboVAED (`turbo_vae/`) decodes the latent (`4 (T - 1) + 1` frames; preview only: 12.5 fps,
with the refiner: 25 fps). Audio: Stable Audio Open's Oobleck VAE decodes `[64, L]` (2048
samples per latent) and the waveform is stretched to 44.1 kHz (`resample(audio, 441 / 512)`;
see [Audio VAEs](#audio-vaes)).

## The VAE interface

The VAEs are separate ports (`src/magi2/wan_vae.rs`, `turbo_vaed.rs`, `audio_vae.rs`,
`ear_vae.rs`) reached through traits in `src/magi2/mod.rs`:

- `VideoDecoder::decode(&self, latent: &[f32] /* [48, t, h, w] */, t, h, w) -> Result<Frames>`
  (RGB8 frames of `16 h x 16 w`, `4 (t - 1) + 1` of them);
- `ImageEncoder::encode_image(&self, rgb: &[f32] /* [3, h, w] in [-1, 1] */, h, w) -> Result<Vec<f32>>`
  (`[48, h / 16, w / 16]`);
- `AudioDecoder::decode(&self, rows: &[f32] /* [l, c] */, l) -> Result<Audio>` (44.1 kHz;
  implemented by `audio_vae::SaoAudioVae` through `decode_preview` and by `ear_vae::EarVae`
  through `decode_normalized`, see [Audio VAEs](#audio-vaes));
- loaders `load_video_decoder(dir, VideoDecoderKind)` (`turbo_vaed::TurboVaed`,
  `wan_vae::WanVae`, see [Video VAE](#video-vae)), `load_image_encoder(dir)`,
  `load_audio_decoder(dir, AudioDecoderKind)`.

## Video VAE

MAGI-2 (and MAGI-2-preview) work in the latent space of the Wan2.2 video VAE (the VAE of
Wan2.2-TI2V-5B): 48 channels, 16x in space, 4x in time (`1 + 4 n` frames are `1 + n` latent
frames). The Wan2.2 VAE encodes the images (I2V's first frame, R2V's references); the clips are
decoded by TurboVAED, a smaller decoder distilled for the same latents. Both are ported from
MAGI-2-preview's code (Apache-2.0, Sand AI): `inference/model/vae2_2.py` and
`inference/model/turbo_vaed.py`. MAGI's `vae2_2.py` has no decode; `WanVae::decode` follows
upstream Wan2.2's `WanVAE_.decode` (Wan-Video/Wan2.2, Apache-2.0).

### Library

```rust
use oxinfer::magi2::wan_vae::{Clip, Latents, WanVae};
use oxinfer::magi2::turbo_vaed::TurboVaed;

// vae/Wan2.2_VAE.pth (a torch.save state dict, read without Python); false: decoder only.
let vae = WanVae::load(Path::new("vae/Wan2.2_VAE.pth"), true)?;
// RGB in [-1, 1], [t, h, w, 3], 1 + 4 n frames, sides multiples of 16.
let clip = Clip::new(1, 512, 896, rgb)?;
let lat: Latents = vae.encode(&clip)?; // [48, 1 + n, h / 16, w / 16], normalized
// The decoders take the same normalized latents.
let video: Clip = vae.decode(&lat, &mut |done, total| {})?; // clamped to [-1, 1]
let turbo = TurboVaed::load_dir(Path::new("turbo_vae"))?; // either release, see below
let video: Clip = turbo.decode(&lat)?;
let rgb8: Vec<u8> = video.to_u8(); // the reference's (x / 2 + 1 / 2) * 255, truncated
// Long clips: frames handed over one at a time (bounded memory).
turbo.decode_with(&lat, &mut |i, frame, h, w| Ok(()))?;
vae.decode_with(&lat, &mut |_, _| {}, &mut |i, frame, h, w| Ok(()))?;
```

`encode` returns what the reference's `Wan2_2_VAE.encode` returns: the posterior mean with the
release's per-channel normalization applied (`(mu - mean) / std`, the 48 constants of
`vae2_2.py`, `wan_vae::MEAN` / `STD`); both decoders undo it first (`z * std + mean`), as
`TurboVAED._sliding_window_decode` does.

### Wan2.2 VAE

A patchify (2x2 pixels to 12 channels, Wan's `c r q` order), then the encoder: causal 3D
convolutions (two zero frames in front, the last two input frames of a chunk cached for the next
one), four down blocks (two residual blocks each, then 2D / 2D+time / 2D+time downsampling
except the last), each with a parameter-free shortcut (`AvgDown3D`: the block's input folded from
time and space into channels and averaged in groups to the output width), a middle block (residual,
single-head attention over a frame's pixels, residual), RMS norm, SiLU and a convolution to 96
channels, of which `conv1` (1x1x1) keeps the first 48 (the mean). The clip goes through in chunks
as the reference's: the first frame alone, then four frames at a time. The decoder mirrors it
(`conv2`, middle, four up blocks of three residual blocks with time+2D / time+2D / 2D upsampling
and `DupUp3D` shortcuts, the head to 12 channels, unpatchify), one latent frame at a time; on the
first latent frame the time upsamplers skip their convolution and the `DupUp3D` shortcuts drop
their first frame, so the first latent frame gives one frame and every other four.

The weights are float32 and the pipeline runs this VAE in float32; the products here are float32
to about 16 significant bits (each weight as two bfloat16 parts on the CPU). The clip's last
chunk stores no causal caches (nothing reads them), so one frame is decoded with its activations
alone: a 1088x1920 image decodes in less than 12 GB of host memory.

Tiling (`WanVae::tiling`, `Tiling::Auto` by default, `OXINFER_MAGI2_WAN_TILING=on|off` at
load): the decode in tiles of 16 x 16 latent pixels every 12, as diffusers'
`AutoencoderKLWan.tiled_decode` with its defaults (256-pixel tiles every 192): each tile is
decoded alone over the whole clip, blended in place, in raster order, with the tile above and the
one to its left over their 64-pixel overlap (linear ramps, on the patchified output), and its
first 192 x 192 pixels kept; then unpatchify and clamp. It is an approximation (each tile's
attention and padding see only the tile). `Auto` tiles once a latent frame decodes to more
pixels than one 1088x1920 frame (counting its four frames after the first): a single 1088x1920
image decodes untiled and exact, a clip at 1088x1920 or 720p in tiles. Memory is then a tile's
activations and caches plus the clip's output (25 MB a frame at 1088x1920, held until the last
tile).

### TurboVAED

Two releases of one network load with `TurboVaed::load_dir` (or `load(config, weights)`):

| | MAGI-2-preview `turbo_vae/` | sand-ai/MAGI-2-TurboVAED |
|---|---|---|
| config | `TurboV3-Wan22-TinyShallow_7_7.json` | `config.json` |
| weights | `checkpoint.ckpt` (1.9 GB training checkpoint) | `model.safetensors` (0.43 GB) |
| tensors | `ema_state_dict.module.decoder.*` (80), plus the raw weights, the discriminator, LPIPS, optimizer state | `decoder.*` (80), float32 |

The released safetensors are exactly the preview checkpoint's EMA decoder weights (all 80
tensors equal bit for bit, checked on the files); `get_turbo_vaed` loads those EMA weights too.
The preview's json adds only `_class_name`, `in_channels`, `scaling_factor` and the training-only
`aligned_feature_projection_*` keys (the projection heads are in the checkpoint, never used to
decode); every architecture key is the same: latent 48, blocks `[64, 128, 256, 512]`, layers
`[2, 2, 2, 3, 3]`, spatio-temporal scaling `[false, true, true, true]`, spatio-only
`[false, true, false, false]`, no depthwise blocks, `use_unpatchify`, windows of 7 then 7.

The network (diffusers' `AutoencoderKLTurboVAED`, LTX-Video's decoder layout with Wan's
resampling): `conv_in` 48 -> 512, three residual blocks, four up blocks (512: 3D upsampler, 3
blocks; 256: 3D, 2; 128: 2D only, 2; 64: none, 2), RMS norm, SiLU, `conv_out` to 12 channels and
the 2x2 unpatchify. Residual blocks are RMS norm (eps 1e-8, no gain), SiLU (ReLU in the blocks
after an upsampler, `is_upsampler_modified`), 3x3x3 convolution, twice, plus the input (through
`norm3` (eps 1e-6) and a 1x1x1 convolution when the width changes). A 3D upsampler is a 3x1x1
time convolution to twice the channels read as two frames (the first chunk's very first frame
dropped), then nearest 2x and a 3x3 convolution.

It is not causal: every 3D convolution repeats the first and last frames for its time padding,
and the latents are decoded in windows (`_sliding_window_decode`): with `t` latent frames padded
(the last repeated) to `7 + 7 k`, the first window is latent frames 0..8 (its last 4 output
frames dropped), then 6..15, 13..22, ... each with one latent frame of context on either side (4
output frames dropped at each end; the last window has no right context). The windows are the
reference's, so the output is the reference's (a different window size would change it). Inside a
window the frames flow through the layers one at a time: a layer emits frame `t` once it has
frame `t + 1`, so at most a few frames per layer are in memory instead of the window's 36 frames
at every layer (at 1088x1920 a 64-channel tensor of a window is 4.8 GB).

The pipeline runs TurboVAED in bfloat16 (weights and activations); here the weights are its
bfloat16 roundings (kernels and biases) and the activations float32.

### The refiner on CUDA

With CUDA active, a refiner forward runs whole on the card (`src/cuda_magi2_refiner.rs`,
`src/cuda_magi2_refiner.cu`; `OXINFER_MAGI2_REFINER_GPU=0` keeps it on the CPU):

- the weights resident as bf16 (13.5 GB), uploaded from the checkpoint once per load; the
  residual rows f32 on the card from the embedders to the output heads; only the latent / text
  rows, the rotary tables and the window's tiles go up, the velocities come down;
- the rows reordered for the window as the reference's `_build_block_order` does: video tokens
  block by block (`8 x 4 x 4`, raster order inside), then audio, then text. A video block's
  queries then read a few contiguous key ranges (per time and height offset of the `5 x 5 x 5`
  neighbourhood, the width neighbours are one run; touching runs merge) plus the non-video rows;
- the attention FlashAttention-2's layout over those ranges (`rf_fa2h`: a block of 8 warps per
  query tile of at most 128 and two query heads of one key head (the 32 over 8 heads share four
  ways), 32 queries a warp, the scores and the softmax in registers, keys 32 a step walking the
  tile's ranges, each range's step masked to it, keys and values double-buffered in shared memory
  by `cp.async`); f16 operands, f32 sums, no score matrix, the per-head gate applied on its
  output. `OXINFER_MAGI2_REFINER_FA=1`: `rf_fa` (one query head a block, 64-key steps, the value
  products summed per step in f32; also for an odd grouping); `=0` or
  `OXINFER_MAGI2_REFINER_SPLIT=1` (operands as pairs of halves): `rf_attn_half` /
  `rf_attn_split` (`flash_body` of `minimax_h3/cuda.cu` with the key loop walking the ranges);
- the projections `m2hg_*` (`src/cuda_magi2_gemm.cu`, shared with the transformer's session): f16
  rows after a power of two per row against the bf16 weights, turned into f16 after `ldmatrix`
  (what the backend's GEMM does per tile: the same products), f32 sums on the tensor cores; a
  block of 8 warps per 128 rows x 256 outputs, 64 x 64 a warp, both operands three 32-wide steps
  ahead in shared memory by `cp.async`, the blocks in groups of 16 row tiles (each group's rows
  stay in L2 while a weight larger than the L2 streams through once per group). The output
  projection adds into the residual in its epilogue, the MLP's up projection computes the
  clamped SwiGLU of its interleaved pairs in its epilogue (f16 times 2^8, no per-row scale:
  `|swiglu7| <= 56`), the down projection adds into the residual; so no f32 rows of the MLP's
  21840 values nor of the projections' outputs. Chunks of 32k rows, per modality in the
  multi-modality layers; RMS norms, q / k norms with the rotary embedding are kernels; the MLP's
  10920 values a row padded to 10944 for the GEMM's 32-wide steps; embedders and heads an f32
  tiled product. `OXINFER_MAGI2_REFINER_HGEMM=0`: the backend's `gemmh*_K`, then `rf_swiglu`
  and `rf_add`.
- the packed rows (`data::pack_refiner`) hold each row's own width (48 values a video token, 5120
  a text row; `Packed::off`) where they were padded to 5120 floats: 0.1 GB at the release's full
  size instead of 10.5 GB.

Checked: `cuda::magi2_refiner::tests` (a random refiner with 128-wide heads, 4 query heads over
2 key heads, multi-modality layers, an unaligned MLP; grids with partial blocks, blocks of more
than 128 tokens, audio and text rows) against the CPU path on an RTX 5080: rel. L2 2.0e-4 to
2.3e-4 (f16 and split operands, every attention kernel and either GEMM alike: the GEMMs' f16
rows dominate); the tiles' key sets equal
`nn::Window`'s. Real refiner (`examples/magi2_refiner_check.rs`, random latents and text rows, all
30 layers, RTX PRO 6000):

| tokens | device vs CPU: rel. max | rel. L2 | device forward | CPU forward |
|---|---|---|---|---|
| 544 (`5 x 8 x 12` + 64 text: one window) | 9.0e-4 | 5.0e-4 | 0.04 s | 3.3 s |
| 11552 (`17 x 24 x 28` + 128 text: clipped windows) | 4.3e-4 | 1.7e-4 | 0.84 s | 258 s |

A refine of real preview latents (shiro, `examples/magi2_refine.rs`): the preview at 896x512,
2 s, 12 steps (`--save-latents`; ~230 s a guided step on the current per-operation path), then
the refiner to 1920x1088: `13 x 68 x 120` latents, 106k video tokens a pass, 5 guided steps of
two passes in 110.5 s (22.1 s a step; a pass 10.0 s: q / k / v 0.9 s, attention 1.6 s, output
projection and MLP 7.4 s), card memory 13.5 GB of weights + 9.7 GB of rows, peak 51.5 GB on the
card with TurboVAED's CUDA decode (49 frames of 1920x1088 in 9.3 s); 145 s from start to the
written clip. The frames are sharp (fur, twigs, snow texture) and follow the preview's fox and
forest frame for frame.

At the release's full size, 1920x1088 x 10 s (`63 x 68 x 120` = 514,080 video tokens + 300 text
rows, random latents: `magi2_refiner_check -- REFINER 63,68,120 300 device 2`, RTX PRO 6000,
the medians of interleaved runs): a forward 30.9 s (q / k / v 3.4 s, attention 10.7 s over 4083
tiles and 84,634 key ranges, output projection and MLP 16.6 s, heads 0.07 s), so about 62 s a
guided step and 5.2 min for the 5 steps; the session holds 13.5 GB of weights + 23.4 GB of rows,
35.9 GB on the card at peak (nvidia-smi, the live server's subtracted). Before `m2hg_*` and
`rf_fa2h` (the backend's GEMMs, `rf_attn_half`): 57.2 s (q / k / v 4.4 s, attention 15.6 s,
output projection and MLP 37.0 s), 26.8 GB of rows, 39.1 GB at peak. The attention alone:
`rf_fa2h` 10.7 s, `rf_fa` 12.0 s, `rf_attn_half` 16.0 s. The output projection and MLP are
4.65e15 FLOP a forward: 280 TFLOP/s (the GEMM reaches 84% of an RTX 5080's `mma.sync` peak, about
half of the RTX PRO 6000's 556). Against the CPU on the real refiner (`5 x 8 x 12` + 64 text):
rel. L2 5.2e-4 (max 8.2e-4 of the largest), as before (5.0e-4).

## Verification

Tiny random weights (`tools/magi2_vae_tiny.py`, run against MAGI-2-preview's own modules on the
CPU, fixtures in `tests/data/magi2_vae/`, 0.74 MB): a Wan2.2 VAE of width 2 / 4 latent
channels as a `.pth` (9- and 1-frame encodes at 32x48, a 3-latent-frame decode), and a TurboVAED
of blocks `[4, 4, 8, 8]` with windows of 3 then 2, as safetensors and as a preview-layout
checkpoint (`ema_state_dict.module.*` with optimizer state), decoding 5 latent frames (two
windows) and 2 (one padded window). `cargo test --lib magi2`: max |diff| over the largest |value|
2.7e-6 (encode), 2.9e-5 (Wan decode, spread over every frame), 2.3e-6 (TurboVAED, both files).

The released weights against the reference on the same weights (`tools/magi2_vae_real.py`, then
`examples/magi2_vae_check.rs`; PyTorch 2.16 CPU, a synthetic 33-frame 256x256 clip, its 9 latent
frames; PSNR on `[0, 1]`):

| | max abs | rel L2 | PSNR |
|---|---|---|---|
| Wan2.2 encode (latents) vs float32 reference | 3.6e-5 | 4.2e-6 | |
| Wan2.2 decode vs float32 reference | 2.0e-5 | 2.2e-6 | 126.4 dB |
| TurboVAED vs float32 reference on the bf16 weights | 6.0e-6 | 7.5e-7 | 135.7 dB |
| TurboVAED vs the pipeline's bfloat16 run | 1.8e-2 | 2.6e-3 | 64.7 dB |
| Wan2.2 encode + Wan2.2 decode vs the input clip | | | 39.6 dB |
| Wan2.2 encode + TurboVAED vs the input clip | | | 38.1 dB |

Both TurboVAED releases give the same numbers.

### On the GPU

On CUDA, TurboVAED's decode runs whole on the device (`cuda_vae`'s engine, the frames
kept on the card, weights as float16 times a power of two per layer (exact for the bf16 weights),
activations as two halves; `OXINFER_MAGI2_VAE_GPU=0` keeps it on the host). The norms are
`vrms` with an epsilon and a ReLU variant. The decode streams its output frames to the caller
one at a time, so neither the device nor the host holds the clip. The Wan2.2 VAE's encode and
decode run whole on the device too (the same engine, `wan_vae::dev`; `OXINFER_MAGI2_VAE_GPU=0`
keeps both VAEs on the host): its float32 layers on the tensor cores with the weights as two
float16 halves (`hi + lo 2^-11`, 22 bits, the float32 weights the layer keeps for the accelerator)
and the activations as two (`vconv_h3`: three products a step, the low halves' product left
out), the norms `vrms`, the `AvgDown3D` / `DupUp3D` shortcuts `vfold_down` / `vfold_up`, the
middle block's single-head attention in float32 (`q k^T` and `p v` on the float32 convolution
kernel, a row softmax `vsoftmax`), the sums `vadd`; the frames go to the host once (the
latents, or the decoded frames one at a time). The tiled decode runs every tile in one pass. The
other models on the engine are unchanged: the float32-weight path is taken only by a pass that
asks for it (`Pass::split_rows`), and a convolution tap on a zero frame (the causal padding) now
skips its steps in `vconv` / `vconv_h`, which adds nothing either way (the longcat, qwen_image,
sd and TurboVAED device tests pass as before). On Metal both run layer by layer (no whole-pass
Metal engine for these networks yet): the convolutions on the GPU one layer at a time, the frames
on the host.

Device against host on the tiny decoder (`turbo_vaed::dev::tests::device_matches_host`, two
windows and a padded one): max |diff| 3.3e-6. The tiny Wan2.2 VAE on the device
(`wan_vae::dev::tests::device_matches_host`) against the reference: 2.0e-6 (9-frame encode),
6.0e-7 (image), 1.5e-5 (decode; the host 2.9e-5); a float32 convolution on `vconv_h3`
(`float32_weights_on_the_tensor_cores`) 2.4e-7 of the largest value from a float64 sum. On the
released weights at 256x256 (`magi2_vae_check`, RTX 5080): TurboVAED 2.3e-6 max abs against the
float32 reference (143.6 dB), 64.7 dB against the pipeline's bfloat16 run; the Wan2.2 encode
4.3e-6 max abs, rel L2 5.2e-7 (the CPU: 3.6e-5) and decode 2.8e-6, 142.7 dB (the CPU: 2.0e-5,
126.4 dB) against the float32 reference: the device is the closer one.

### Speed

mizuki (Threadripper 9970X, RTX 5080 16 GB), `magi2_vae_check`:

| | CPU | CUDA | PyTorch 2.16 CPU (16 threads) |
|---|---|---|---|
| Wan2.2 encode, 33 frames 256x256 | 32.9 s | 0.80 s (5.7 s per layer) | 4.8 s |
| Wan2.2 decode, 9 latent frames to 256x256 | 100.0 s | 3.03 s (16.0 s per layer) | 22.4 s |
| TurboVAED, 9 latent frames to 33 frames 256x256 | 39.6 s | 0.80 s | 8.1 s (float32), 6.8 s (bfloat16) |
| Wan2.2 encode, one 512x896 image | | 0.38 s (1.52 s per layer) | |
| Wan2.2 encode, one 1088x1920 image | | 0.36 s (6.9 s per layer) | |
| Wan2.2 decode, one latent frame to 1088x1920 | | 1.64 s (22.3 s per layer) | |
| Wan2.2 decode, 9 latent frames to 33 frames 512x896 | | 13.3 s (22.5 s tiled) | |
| Wan2.2 decode, 2 / 9 latent frames to 5 / 33 frames 1088x1920 (tiled) | | 13.6 s / 97.8 s | |
| TurboVAED, 15 latent frames to 57 frames 1088x1920 | | 23.7 s | |
| TurboVAED, 63 latent frames to 249 frames 1088x1920 (10 s at 25 fps) | | 79.2 s | |

The Wan2.2 CUDA rows: `magi2_vae_check wan Wan2.2_VAE.pth T H W` with `MAGI2_REPEAT=3`, the
medians of six runs in two interleaved rounds against `OXINFER_MAGI2_VAE_GPU=0` (the per-layer
path, four runs); every call uploads the network's weights again (the engine frees them after a
pass on a discrete card), which is most of the one-image times (0.36 s for 1088x1920 against
0.38 s for 512x896). On the reference script's synthetic clip (`MAGI2_SMOOTH=1`): one 1088x1920
image against the CPU path 2.6e-5 max abs (latents, 112.7 dB) and 8.5e-6 (decode, 129.1 dB);
encode + decode against the input 50.0 dB; tiled against untiled 58.6 dB (that image) and 56.0
dB (33 frames 512x896, `MAGI2_COMPARE_TILES=1`). The 9-latent-frame 1088x1920 tiled decode ran
in less than 12 GB of host memory (`memguard.sh 12`).

Mac Studio M3 Ultra, Metal (per layer), against its own CPU path:

| | Metal | CPU | Metal vs CPU |
|---|---|---|---|
| TurboVAED, 3 latent frames to 9 frames 256x256 | 2.13 s | 7.83 s | max abs 5.0e-4, 95.0 dB |
| TurboVAED, 15 latent frames to 57 frames 1088x1920 | 176.9 s | | |
| Wan2.2 encode, 5 frames 256x256 / decode | 0.56 s / 1.10 s | | max abs 4.1e-4 / 3.0e-3 |
| Wan2.2 encode, one 512x896 image / decode | 0.54 s / 1.46 s | | |

The 1088x1920 TurboVAED decodes take 11.9 GB of device buffers (the pass's high-water mark,
whatever the length). `OXINFER_VAE_GPU_HALF=1` (one float16 product a step) is only 10% faster
(21.2 s for the 15 frames) for 1.4e-3 max abs (90.0 dB against the float32 reference), so the
default stays. MAGI-2 decodes with TurboVAED; the Wan2.2 decode is for checks and other Wan2.2
latents.

### Not done

- Metal engines for both networks (Metal runs them layer by layer).
- The tiled Wan2.2 decode runs its 16 x 16 latent tiles one after another (60 at 1088x1920),
  about 2 s per 1088x1920 frame on the RTX 5080; the tiles are independent and could be batched.
  It holds the clip's output until the last tile (25 MB a frame at 1088x1920).
- The weights go to the device again at every encode / decode call (as for every model on the
  engine on a discrete card).
- The CPU path is 4 to 7 times slower than PyTorch's on the same machine (float32 as bf16 pairs
  for the Wan2.2 VAE, unfolded convolutions).

## Audio VAEs

Both MAGI-2 models carry their soundtrack as latents of 64 channels; an Oobleck autoencoder
(Stable Audio's convolutional VAE: SnakeBeta activations, weight-normalized convolutions, no
attention in the networks) turns them into stereo 44.1 kHz audio. Code: `src/magi2/audio_vae.rs`,
`src/magi2/ear_vae.rs`, CPU only (fast enough, see Speed).

| Model | Audio VAE | Code ported from (license) | Samples per latent |
|---|---|---|---|
| `sand-ai/MAGI-2-preview` | Stable Audio Open 1.0's autoencoder, `stable-audio-open-1.0/model.safetensors` (`pretransform.model.*` only, 0.62 GB of the 4.9 GB file) + `model_config.json` | MAGI-2-preview `inference/model/sa_audio_vae.py`, `inference/pipeline/audio_decoder.py` (Apache-2.0, from stable-audio-tools) | 2048 |
| `sand-ai/MAGI-2` | εar-VAE, `earlab/EAR_VAE` `pretrained_weight/ear_vae_44k.pyt` (0.59 GB, a `torch.save` state dict) | earlab's own code, `model/{ear_vae,autoencoders,transformer}.py` of github.com/Eps-Acoustic-Revolution-Lab/EAR_VAE (Apache-2.0; read from the copy in the earlab/EAR_VAE model repo, whose card and weights are Apache-2.0 too) | 1024 |

εar-VAE is the same Oobleck encoder / decoder (strides 2, 4, 4, 4, 8 instead of 2, 4, 4, 8, 8)
plus a two-block transformer over the latents before the decoder (width 64, two heads of 32 with
rotary embeddings, bias-free LayerNorms, SwiGLU of 256). The encoders' posterior mean is what
`encode` returns (`encode_posterior` gives the standard deviation as well, for sampling).

API (`oxinfer::magi2`):

```rust
// MAGI-2-preview
let vae = audio_vae::SaoAudioVae::load(Path::new("stable-audio-open-1.0"))?; // or load_decoder
let pcm = vae.decode(&latents)?;          // [64, t] -> [2, t * 2048], channel-major
let pcm = vae.decode_rows(&rows)?;        // [t, 64] (the DiT's audio tokens) -> [2, t * 2048]
let pcm = vae.decode_preview(&rows)?;     // the pipeline's decode_audio: then the 441/512 stretch
let z = vae.encode(&pcm)?;                // [2, n] -> [64, ceil(n / 2048)]
// MAGI-2
let vae = ear_vae::EarVae::load(Path::new("ear_vae/pretrained_weight/ear_vae_44k.pyt"))?;
let pcm = vae.decode(&latents)?;          // [64, t] -> [2, t * 1024]
let pcm = vae.decode_normalized(&x)?;     // x * stats.std + stats.mean first
let z = vae.encode_normalized(&pcm)?;     // (mean - stats.mean) / stats.std
```

Notes:
- The preview's pipeline counts 25 audio latents per second (`audio_latent_fps`), that is
  51 200 decoded samples per second, and shortens the decoded waveform to 44.1 kHz with
  `scipy.signal.resample(audio, int(n * 441 / 512))` (an FFT resampling, ported exactly:
  `audio_vae::resample_fft`). Its `SA_RESCALE_MEAN` / `SA_RESCALE_STD` are 0 / 1, so no rescale.
- MAGI-2's `audio_latent_stats.safetensors` (`mean`, `std`, 64 values each, from sand-ai/MAGI-2)
  is loaded as `ear_vae::LatentStats` (picked up by `EarVae::load` when it sits beside the
  checkpoint or in its parent folder). How MAGI-2 applies it is **inferred**, not read from its
  code (its license keeps it out of this port): per channel, `(z - mean) / std` after encoding and
  `x * std + mean` before decoding, as the preview does with its identity rescale. Whether MAGI-2
  also time-stretches like the preview is unknown.
- The checkpoint of Stable Audio Open holds the whole model (745 tensors, the 4.2 GB diffusion
  transformer included); only the 365 `pretransform.model.*` tensors are read. They are contiguous
  in the file, so the parity run fetched just that byte range (HTTP Range) into a 0.62 GB file of
  the same names.
- Audio given to `encode` is zero-padded to whole latents (the reference's convolutions would drop
  the remainder instead).

Parity, CPU float32:
- Tiny random weights (`tools/magi2_audio_tiny.py` against the preview's `sa_audio_vae.py` and
  earlab's code; fixtures `tests/data/magi2_audio_{sao,ear}_tiny.safetensors`; tests
  `magi2::audio_vae::tests`, `magi2::ear_vae::tests`): decoder, encoder posterior, the 441/512
  stretch against scipy, an ELU / tanh variant, the latent transformer alone, the statistics.
- Real weights on mizuki (`tools/magi2_audio_ref.py`, then
  `cargo run --release --example magi2_audio_check -- sao|ear MODEL DIR`): 9.98 s of a real
  stereo music clip (440 320 samples, 215 SAO latents / 430 εar-VAE latents), encoded, and the
  reference's latents decoded by both:

| | encode vs torch (max abs, SNR) | decode vs torch (max abs, SNR) | round trip vs the clip (SNR) |
|---|---|---|---|
| Stable Audio Open | 2.7e-6, 127.2 dB | 2.8e-6, 120.8 dB | 6.13 dB (torch: 6.13 dB) |
| εar-VAE | 3.0e-4, 96.1 dB | 1.4e-6, 125.2 dB | 11.63 dB (torch: 11.63 dB) |
| `decode_preview` vs torch + scipy | | 2.7e-6, 120.6 dB | |

(Waveform SNR is a harsh measure for GAN-trained VAEs, which do not keep the phase; the point is
that ours equals the reference's.)

Speed (mizuki, Threadripper 9970X, shared with other jobs at a load of ~20; release build, CPU,
the same 9.98 s clip; median of 3): Stable Audio Open decodes in 1.47 s (encodes in 1.29 s),
`decode_preview` of the same latents with the stretch 1.73 s; εar-VAE decodes in 1.55 s (encodes
in 1.34 s). PyTorch 2.16 CPU (32 threads) takes 3.39 s and 3.56 s for the same decodes. Peak RSS
of a check run (both networks loaded, 10 s of audio) is 1.5 GB. At ~0.15 s per second of audio
the decode is a small part of a clip's generation, so there is no CUDA / Metal path; one would
follow `src/cuda_ltx_voc.rs` (the convolutions as GEMMs over device buffers).

## MAGI-2 (full)

`sand-ai/MAGI-2`'s code is under the MAGI license and was **not read**. What is here comes from
its public model card, its weight index and the safetensors headers of a few shards (HTTP Range
reads of the first bytes; no shard was downloaded). `DitConfig::from_files` reads every size
from the shapes; `DitConfig::magi2()` holds what they give:

| | preview | MAGI-2 (from the shapes) |
|---|---|---|
| layers, hidden, streams | 40, 3072, 4 | 40, 6144, 4 (`video_embedder` `[24576, 48]`) |
| query / key-value heads | 24 / 24 of 128 | 64 / 8 of 128 (`linear_qkv` `[3 x 10240, 6144]`, `linear_g` `[3 x 64, 6144]`) |
| dense layers (SwiGLU) | 0, 1, 38, 39 (8192) | 0, 1, 38, 39 (16384, `gate_up_proj` `[3 x 32768, 6144]`) |
| MoE split, heads, experts per head, width | 3072, 12 x 256, 256, 1280 | 8192 (`split_linear` `[8192, 6144]`), 16 x 512, 256, 2048 |
| shared / per-modality expert | 1280 / 1280 | 2048 / 2048 |
| active experts | 6 | 8 (model card) |
| sinks | `[1, 24]` | `[64]` |

Layout differences and how they are read (`src/magi2/magi2_full.rs`):

- **mHC (inferred, unverified)**: no `mhc_alpha_*`, `mhc_bias_*` vectors, `mhc_phi_fused_*` or
  `mhc_norm`; instead `mhc_{attn,mlp}.proj.weight` `[nm x 24, 24576]` (72 rows in the
  multi-modality layers, 24 elsewhere) and `mhc_{attn,mlp}.bias` `[24]`. Read as the preview's
  computation with the norm weights (per modality, hence one projection per modality), the
  alphas and `1 / sqrt(n C)` folded into the projection: `f = rms(s) proj_m^T + bias`,
  `h_pre = sigmoid(f[0:4])`, `h_post = 2 sigmoid(f[4:8])`, `h_res = Sinkhorn(f[8:24])`.
- **Fused gate / value rows (inferred)**: `gate_up_proj`, `shared_gate_up_proj`,
  `modality_gate_up_proj` and the experts' `W_gate_up` `[4096, 4096, 512]` are read with gate and
  value interleaved, as the preview's `swiglu7` takes `up_gate_proj` (`GateUp::Halves` is the
  alternative, one switch). The experts are stored `W x` (`W_down` `[4096, 512, 2048]`), not the
  preview's `x @ W`; the router is `router.weight` `[4096, 512]` (float32) with `expert_bias`.
- **No final norm weights (inferred)**: `post_adapter` has only the two heads; a weightless RMS
  norm before them (the preview's weights folded in).
- No `rope.bands` (the default bands, equal to the preview's stored ones).
- Not in the checkpoint, taken from the preview: `route_scale` 4.9, the 64-channel time
  embedding, 20 Sinkhorn iterations, the sampler's shift (the card gives 16 steps without
  guidance). MAGI-2's audio latents are normalized with `audio_latent_stats.safetensors` (see
  Audio VAEs).

Checked (`magi2::tiny::tests`): the tiny preview checkpoint rewritten in MAGI-2's layout with
exactly these foldings gives the preview's output (5.8e-7, rel. max), and a tiny checkpoint in
MAGI-2's own proportions (query heads wider than the hidden size, a split wider than it) loads
with every size read from its shapes and runs. This shows the loader implements the inferred
semantics, not that they are MAGI-2's.

### AtomicChat/MAGI-2-W3A8

`oxinfer --models --kind video` lists
[AtomicChat/MAGI-2-W3A8](https://huggingface.co/AtomicChat/MAGI-2-W3A8)
under MAGI-2. This is a **catalog-only** text-to-video entry. Atomic Chat
quantized the full 482B audio-video transformer. Its
[quantization metadata](https://huggingface.co/AtomicChat/MAGI-2-W3A8/blob/main/quantization.json)
reports 214,730,047,936 bytes across 41 weight shards. The download size
covers those shards alone. The text encoder, tokenizer, TurboVAED video
decoder and EAR audio decoder are separate. The upstream MAGI license
limits use to non-commercial applications.

In the local web interface, open **Models**, clear **Fits this computer**
and search for `AtomicChat/MAGI-2-W3A8`. The MAGI-2 row shows the W3A8
size and availability. Expand it to compare the two versions.

W3A8 is a fixed checkpoint format with groups of 16 weights and a
256-wide rotation. The 72 packed expert banks have their own codebooks
and scales. The full pipeline and those expert banks have no execution
path here. The catalog therefore shows no accelerator or memory estimate
and offers no additional `--quant` settings. Trying to run this repo ID
returns a diagnostic before fetching weights. For local generation in
oxinfer, use `sand-ai/MAGI-2-preview`.

## Verification

Tiny random checkpoints (`src/magi2/tiny.rs`) run through the reference's own Python modules
(`tools/magi2_tiny_ref.py`: float32, pure-torch stand-ins for the Triton / FlashAttention
kernels) give `tests/data/magi2_tiny_ref.json`; `cargo test --lib magi2::` compares:

| what | max abs error / max magnitude |
|---|---|
| preview transformer, one packed guided batch with a reference image (49 tokens, 4 layers: mm dense, 2 MoE, mm dense) | 8.1e-7 |
| preview sampling: 3 guided UniPC steps (video / audio latents) | 2.5e-6 / 3.6e-6 |
| refiner, one forward with the block window (75 tokens, 3 layers) | 3.6e-7 |
| refiner: 2 guided UniPC steps | 3.5e-7 |
| UniPC timesteps (100 at shift 7, 5 at shift 5), sigmas | equal, < 1e-6 |
| zero-SNR sigma at 220, trilinear upscale | < 1e-6, < 1e-5 |
| the tiny preview in MAGI-2's layout (the foldings of [MAGI-2 (full)](#magi-2-full)) against the preview | 5.8e-7 |

Real weights (`tools/magi2_real_ref.py` + `examples/magi2_check.rs` on shiro: the reference's
modules on the CPU in float32 with layers 0 (multi-modality dense), 2 (MoE) and 39 of the real
checkpoint, one guided packed batch of random latents and text rows):

| tokens | ours | rel. max | rel. L2 | forward |
|---|---|---|---|---|
| 117 | CPU, bf16 experts | 3.7e-6 | 2.6e-6 | 0.52 s |
| 3605 | CPU, bf16 experts | 7.8e-4 | 2.6e-5 | 3.95 s |
| 3605 | CUDA (RTX PRO 6000) dense projections and sink attention, bf16 experts | 7.8e-4 | 2.6e-5 | 2.69 s |
| 3605 | the same, Q4 experts | 1.6e-3 | 1.6e-3 | 2.54 s |

#### All 40 layers on a real batch

`examples/magi2_parity.rs` + `tools/magi2_layers_ref.py` on shiro (RTX PRO 6000, PyTorch 2.16
CPU): `magi2_parity prep` encodes the fox prompt of [A real run](#a-real-run) and the negative
prompt with the real text encoder (28 and 429 rows) and samples 20 guided steps at 448x256 2 s
with the whole-pass session (Q4 experts), keeping the inputs of steps 0, 10 and 19 (t = 0.999,
0.874, 0.269; 6829 tokens in the two packed items). The reference's own `TransformerLayer`s run
each batch on the CPU in float32 (the weights as stored), one layer loaded at a time (29 GB),
writing every layer's output, routed selections and selection margins (the 6th biased score
minus the 7th). `magi2_parity layers` loads one layer at a time too and runs each on the three
paths: the CPU, CUDA layer by layer (`OXINFER_MAGI2_SESSION=0`'s path) and the whole-pass
session over that one layer. Chained, the per-layer session is the whole pass: its post-adapter
output equals `prep`'s 40-layer pass bit for bit at all three steps. Each layer is run twice:
from the reference's input to it ("own error": what the layer itself adds) and from the path's
own previous output ("free": what a whole forward accumulates).

| step 10, bf16 experts | CPU | CUDA layer by layer | session |
|---|---|---|---|
| own error per layer, rel. L2: dense / MoE | 6e-7 to 1.2e-6 / 3e-7 to 4.5e-4 | 6e-7 to 1.1e-6 / 3e-7 to 4.6e-4 | 5.5e-5 to 1.5e-4 / 6.2e-4 to 2.8e-3 |
| own selections equal to the reference's (head-rows) | 99.999% | 99.999% | 99.80% |
| the reference's margin at those that differ (median per layer; over all head-rows 3e-3 to 5.5e-3) | 0 to 8e-7 | 0 to 4e-7 | 1.1e-5 to 2.6e-5 |
| free, after layer 2 / 9 / 20 / 39 | 1.1e-4 / 1.8e-2 / 2.8e-2 / 2.8e-2 | 9.8e-5 / 1.6e-2 / 2.7e-2 / 2.9e-2 | 1.5e-3 / 2.7e-2 / 3.3e-2 / 3.1e-2 |
| free selections equal, layers 2 / 9 / 20 / 29 | 100% / 87% / 68% / 27% | 100% / 90% / 70% / 28% | 99.6% / 77% / 65% / 25% |
| velocities (post-adapter), rel. L2 | 3.4e-2 | 3.6e-2 | 3.6e-2 |
| guided x0 prediction (`x - sigma v`, CFG 5 / 7), video / audio | 0.19 / 0.064 | 0.20 / 0.063 | 0.20 / 0.075 |

The reference itself in bfloat16 (`--dtype bfloat16`: its residual and layers in bfloat16 as on
its GPUs) against its float32, same batch: rel. L2 4.1e-3 after layer 0, 4.3e-2 after layer 10,
0.10 after layer 25, velocities 3.6e-2, guided x0 0.20 (video) / 0.11 (audio); its selections
equal float32's for 96% of the head-rows at layer 2, 62% at layer 10, 21% at layer 32.

With Q4 experts (the default) each MoE layer's own error is the quantization's, 3.6e-3 to 2.4e-2
on every path alike; free, the velocities' rel. L2 against the float32 reference:

| step (t) | CPU | layer by layer | session | session's guided x0, video / audio |
|---|---|---|---|---|
| 0 (0.999) | 1.2e-2 | 1.1e-2 | 9.4e-3 | 2.3e-2 / 0.12 |
| 10 (0.874) | 4.0e-2 | 3.9e-2 | 4.0e-2 | 0.23 / 0.087 |
| 19 (0.269) | 2.7e-2 | 2.8e-2 | 2.7e-2 | 5.0e-2 / 2.2e-2 |

So there is no systematic error: every layer's own error is at its arithmetic's level (float32
sums: 1e-6; the session's f16 operands: 1e-4 dense, 1e-3 MoE), and a selection differs only
where the reference's own margin is within that rounding (1e-7 for the CPU, which flips exact
ties only; 1e-5 to 3e-5 for the session, against a typical margin of 4e-3). The network then amplifies
any difference, whatever its source, about twofold a layer until layer 10 or so: the CPU path,
whose layers match the reference to 1e-6, ends as far from it (velocities 3.4e-2) as the
session (3.6e-2) and as the reference's own bfloat16 run (3.6e-2). Classifier-free guidance
(scale 5) multiplies the difference of the two branches into the x0 prediction (0.2 in the
middle of the schedule, for the reference's bfloat16 run too). The session over one chunk of
6829 rows (the run its selections are read from) differs from its default chunks of 4096 by
3e-4 to 6e-4 a layer: the GEMMs' rounding moves a few near-tie selections.

### The transformer on CUDA

On CUDA the preview's transformer runs as whole passes (`src/cuda_magi2.rs`,
`src/cuda_magi2.cu`; `Dit::forward` asks the backend's `magi2_session`, the layers described by
`magi2::dit::dev`): the residual, the four mHC streams of every token in f32 and modality order,
stays on the card from the embedders through the 40 layers to the output heads. A pass uploads
each modality's input rows (48 values a video token, 64 an audio row, 5120 a text row), the time
rows, the permutation to token order and the rotary tables, and downloads the velocities.

- Pre- and post-adapter: the embedders (and their biases) and the two heads as an f32 tiled
  product (`m2_sgemm`, the refiner's `rf_sgemm`) over float32 copies of the weights made at the
  first pass, the time sinusoid written over the first 64 channels in place, the final norms in
  place on the residual before the heads.

- mHC: per half-layer one kernel takes each token's norm of the streams, its 24 coefficients
  (float32 products with `phi`), the sigmoids and the 20 Sinkhorn iterations, and writes the
  sublayer's input; after the sublayer another mixes the streams with its output in place.
- Projections: f16 input rows after a power of two per row against the weights' values as f16,
  f32 sums, one per modality over that modality's rows: the bf16 dense projections (as loaded) on
  `m2hg_store` (`src/cuda_magi2_gemm.cu`, the refiner's GEMM: the bf16 values turned into f16
  after `ldmatrix`, the same products as the backend's; `OXINFER_MAGI2_HGEMM=0`), quantized ones
  on the backend's fast prefill GEMMs (`gemmh*_K`).
- Attention: the q / k norms per head and the rotary embedding write half planes in token order;
  `m2_fa256` runs once per packed sequence, FlashAttention-2's layout: a block of 8 warps per 256
  queries of a head, 32 queries a warp (each key / value fragment read from shared memory serves
  two 16-query tiles), keys 32 a step, the scores and the online softmax in the warp's
  registers (no score matrix, so memory grows with the tokens rather than their square, and no
  shared memory between the two products), the probabilities times 2^14 handed to the value
  product as its A fragments, the keys and values of each 64-key step double-buffered in shared
  memory by `cp.async` (rows swizzled for `ldmatrix`), the value products accumulated on the
  tensor cores (`OXINFER_MAGI2_FA=128`: `m2_fa`, 128 queries and 64 keys a step, 16 queries a
  warp, each step's value products summed in their own accumulators and added in float32: the
  tensor cores' additions truncate, a little closer to float32). The sink is one more logit in every softmax's denominator. Query head
  `h` reads key / value head `h / (heads / kv_heads)` (MAGI-2 full's grouped-query attention).
  The gate and the return to modality order are one kernel. f16 operands
  (`OXINFER_MAGI2_ATTN=split`: pairs of halves, about float32, twice the planes' memory, on
  MiniMax-H3's flash kernel with `FLASH_SINK`, one launch per query head under grouped-query
  attention; `OXINFER_MAGI2_FA=old` runs the f16 operands on that kernel too).
- MoE: the router on the device in float32 (sigmoid scores, the top 6 of score + `expert_bias`,
  ties to the lower expert, the weights; MoE heads up to 512 wide), the entries grouped by
  expert, the experts' gate / up and down products as two grouped GEMMs over all 3072 experts of
  a layer (Q4 / Q8 / bf16 as loaded). The gate / up GEMM computes the clamped SwiGLU in its
  epilogue (`gemmhxa_K`: each 16-column group of its tile takes 8 gate rows and the 8 up rows of
  the same outputs, so a thread holds both halves of its pairs; the activations go out as f16
  times 2^8, which needs no per-row scale since `|swiglu7| <= 56`), then the down GEMM
  (`gemmhx_K`), the weighted sum, the merge plus the shared and the per-modality experts. When
  the entries of a chunk average 128 or more per expert the tiles are 128 entries
  (`gemmhxa2_K` / `gemmhx2_K`: each expert's weights unpacked half as often).
  `OXINFER_MAGI2_MOE_FUSED=0`: f32 gate / up rows and the activation apart (`m2_moe_act`);
  `OXINFER_MAGI2_MOE_TILE=64|128` fixes the tile.
- Everything but attention runs in chunks of 8192 rows (`OXINFER_MAGI2_CHUNK`).
- `OXINFER_MAGI2_SESSION=0` keeps the layer-by-layer path (each matmul through the backend, the
  rest on the CPU). The session declines (one line says why) for heads other than 128 wide,
  query heads that are not a multiple of the key / value heads, more than 256 experts a head or
  MoE heads wider than 512, a layer without device kernels, short VRAM; the caller then runs the
  layer-by-layer path. MAGI-2 (full)'s shapes (64 query heads over 8 key / value heads, MoE heads
  of 512) are taken.

Checks (`cargo test --lib magi2::dit::dev_tests`, with `OXINFER_REQUIRE_CUDA=1` on mizuki's
RTX 5080; a random 4-layer transformer of the device's shapes, 162 tokens in two packed items,
against the CPU path):

| | rel. L2 | rel. max |
|---|---|---|
| every expert active (8 of 8), bf16 or Q4 experts, one chunk or chunks of 40 rows, expert tiles of 64 or 128 | 5.1e-4 | 5.9e-4 to 6.1e-4 |
| the same with split attention operands | 5.0e-4 to 5.1e-4 | 6.7e-4 to 6.9e-4 |
| 3 of 16 experts, four layers | 5.4e-4 | 6.0e-4 |
| 3 of 16 experts, layer 1 alone | 1.9e-2 (per token median 3.0e-4) | 1.0e-1 |
| MAGI-2 (full)'s layout (`tiny::full_tensors_sized`: 8 query heads of 128 over 2 key / value heads, MoE heads of 512, fused mHC projections), every expert active | 7.1e-4 (split: 7.0e-4) | 1.0e-3 (9.7e-4) |

(The last: one token of 162 took another expert, its scores within the device's rounding of a
tie; any change of precision moves such selections.)

Real weights, layers 0, 2 and 39, a guided batch of random latents and text rows at the run
below's size (7022 tokens in two items), Q4 experts, shiro's RTX PRO 6000
(`examples/magi2_dev_check.rs`): the session's forward takes 0.36 s against 3.56 s layer by
layer and 6.25 s on the CPU; against the CPU its rel. L2 is 4.9e-4 (max 5.3e-3 of the largest
value; layer by layer 3.8e-5).

At the reference's preview size (layers 0 and 2, a guided batch of 896x512 10 s: 32 x 32 x 56
latents, 115,638 tokens in two items; same machine, the medians of interleaved runs): one forward
(embedders, the two layers, heads) 1.07 s (chunks of 8192 rows), against 7.06 to 7.21 s before
(the adapters on the host, MiniMax-H3's attention, f32 expert rows, the backend's GEMMs). Per
pass (`OXINFER_GPU_PROFILE=1`), before -> now: attention 690 -> 445 ms for the two layers (8.1e13
FLOP a layer: 364 TFLOP/s of the card's 556 for `mma.sync` f16 with f32 sums, measured;
`m2_fa` 495 ms), the routed experts of layer 2 287 -> 121 ms (185 ms in chunks of 4096 rows,
where the experts average fewer than 128 entries and keep 64-entry tiles; 115 ms in chunks of
16384), the other GEMMs 190 -> 147 ms, mHC 70 -> 65 ms, upload, download and adapters 329 ->
29 ms (plus the adapters' host time before). The session with f16 operands against the session
with pairs of halves (about float32): rel. L2 1.605e-4 with `m2_fa256`, 1.413e-4 with `m2_fa`
(its per-step f32 sums), 1.414e-4 with MiniMax-H3's kernel. Two variants of `m2_fa` were
measured and dropped (no faster): the value products accumulated over every key on the tensor
cores (1.60e-4), and the next step's scores issued before the softmax. By those per-layer times
a guided step of the 10 s preview (40 layers over the 115k tokens) is about 19 s of passes,
against the 48 s a step of the release's run before these changes.

All 40 layers at the 448x256 2 s size (7022 tokens in two items, `magi2_dev_check -- PREVIEW
all q4 7 16 28`): one forward 0.67 to 0.68 s against 1.50 to 1.55 s before; a profiled pass
673 ms (routed experts 268 ms, other GEMMs 160 ms, mHC 80 ms, attention 43 ms, residual mixing
45 ms, routing 35 ms) against 1.26 s (643, 216, 84, 65, 43, 44 ms). Against the layer-by-layer
path the session's 40-layer output moves by rel. L2 6.3e-2 to 6.5e-2 (before: 6.7e-2), the
network's sensitivity described under [A real run](#a-real-run).

### A real run

shiro (RTX PRO 6000 96 GB, 192 cores, 251 GB RAM; the card shared with a live server),
`sand-ai/MAGI-2-preview` from the hub cache:

```text
oxinfer --model sand-ai/MAGI-2-preview \
    -p "A red fox trots through fresh snow in a quiet pine forest at dawn, its breath visible in the cold air, soft crunching footsteps." \
    --size 448x256 --seconds 2 --steps 20 --seed 42 --save-latents r1.safetensors -o r1.mp4
```

Text encoding (Qwen3.5-27B bf16, prompt and negative prompt) 38 s; loading the transformer with
the experts quantized to Q4 at load (dense projections bf16) and the first step 433 s; then about
38 s per guided step (the prompt's and the negative prompt's items, about 3.2k and 3.5k tokens, in one batch); 20 steps in 20.5 min wall, peak
RSS 219 GB (most of it the mapped checkpoint). The 7 x 16 x 28 latents decoded by the
reference's own TurboVAED (PyTorch, CPU) show the fox trotting along its track through the snowy
forest, consistent across the 25 frames; the soundtrack decoded by Stable Audio Open's VAE is
2 s of stereo 44.1 kHz (RMS 0.012).

The same command with the video decoder in (the Rust TurboVAED) wrote the clip itself
(`r2.mp4`: H.264 448x256, 25 frames at 12.5 fps, AAC stereo) in 14.3 min wall with a warm page
cache (load and first step 139 s, then ~37 s a step); its latents equal the first run's bit for
bit (same seed).

With the whole-pass session (above; same command, binary of this change, warm page cache, the
card shared with the live server): text encoding 16 s, loading and the first step 92 s, then
1.3 to 1.9 s per guided step (20 steps in 30 s after the first, against ~38 s a step layer by
layer); 2 min 42 s wall for the whole command with the Rust TurboVAED's clip; peak RSS 231 GB
(the mapped checkpoint). The same command with `OXINFER_MAGI2_SESSION=0`
(layer by layer, the same binary) took 17 min 51 s (~36 s a step). Its latents and the session's
differ (same seed): rel. L2 0.40 on the video latent and 0.095 on the audio's after the 20 guided
steps; both clips show the same forest, light and fox, its pose and track in the snow different
(frames 0, 12 and 24 compared).

The difference is the network's own sensitivity, not the session's error (checked against the
reference on all 40 layers: [All 40 layers on a real batch](#all-40-layers-on-a-real-batch)): one forward of all 40
layers on the batch of the real-weights check above (7022 tokens) moves by rel. L2 6.7e-2
between the session and the layer-by-layer path, and by 6.5e-2 between the session with f16
attention operands and with pairs of halves (about float32), every other operation alike; over
layers 0 to 9 the same two numbers are 9.4e-3 and 9.5e-3, over layers 0, 2 and 39 4.9e-4. Two
layer-by-layer passes of the same process differ by 6.3e-2 when the device's memory changes
which of their operations go to the GPU. A routed expert chosen near a tie (6 of 256 per head
for each of 84k head-rows a layer) changes with any rounding, and 36 MoE layers compound it.
Whole pass of the 40 layers with `OXINFER_GPU_PROFILE=1` (each stage then waits for the
device; 1.26 s against 1.17 s unprofiled): the routed experts 643 ms (grouped GEMMs and the
activation between them), the other projections 216 ms, mHC 84 ms, attention 65 ms, routing
44 ms, residual mixing 43 ms, norms and row conversions 32 ms, the copies 24 ms.

At the reference's preview size, `--size 896x512 --seconds 10 --steps 3` (latents 32 x 32 x 56:
57,344 video tokens an item, about 115k in the guided batch): the first step (with loading) at
141 s, then 54 s and 49 s per step; the process's peak on the card 84.6 GB (87.2 GB on the card
with the live server's), the whole command 263 s with the 125-frame clip written. The flash
attention over two 57k-token sequences in each of the 40 layers is most of a step.

The full two-stage run at the reference's defaults (100 preview steps, 5 refiner steps), one
command, same machine (the card shared with the live server, a warm page cache), binary of
1ad5cf94:

```text
oxinfer --model sand-ai/MAGI-2-preview \
    -p "A red fox trots through fresh snow in a quiet pine forest at dawn, its breath visible in the cold air, soft crunching footsteps." \
    --size 896x512 --seconds 10 --refine 1920x1088 --seed 42 --save-latents full.safetensors -o full.mp4
```

| stage | wall |
|---|---|
| text encoding (both prompts) | 22.6 s |
| loading the transformer (Q4 experts) and the first step | 159 s |
| preview steps 2 to 100 (115k tokens a guided step) | 48.1 s a step, 79.4 min |
| loading the refiner and its first step / steps 2 to 5 (1920x1088, 63 latent frames) | 149 s / 123.6 s a step |
| TurboVAED (249 frames 1920x1088), audio decode, the H.264 + AAC file | 57 s |
| the whole command | 94.1 min |

Peak on the card 84.6 GB (the process; the preview stage), peak RSS 238 GB (most of it the mapped
checkpoint). The process also spent 122,000 s of system time (22 cores' worth on average;
user 13,100 s), which points at waiting threads rather than work. `full.mp4`: H.264 1920x1088,
249 frames at 25 fps (9.96 s), AAC stereo 44.1 kHz (10.03 s). Frames at 0, 2.5, 5, 7.5 and
9.9 s: a sharp red fox walking right to left across fresh snow between tall pine trunks in blue
dawn light, the fur, the trunks' bark and the snow's texture sharp at 1080p, the same fox and
forest throughout as the camera tracks it, its breath a cloud of vapour in the last frames. The
soundtrack is nearly silent: RMS -73 dB, peak -58 dB (the decoder itself turns unit noise of the
same length into -23 dB, the 448x256 2 s 20-step run's latents into -32 dB, and a 896x512 2 s
10-step run's into -48 dB; see [Status](#status)).

The same prompt at `--size 896x512 --seconds 10 --steps 3` on the binary of the session's new
kernels (693e4405, rebased): 19.8 s and 20.0 s for guided steps 2 and 3 (48.1 s above), the
first with loading 192 s after a 72.7 s text encoding (a cold page cache), 330 s for the
command with the 125-frame clip. The drift between the session and the layer-by-layer path was
not re-measured on that binary (the run was stopped: the machine was needed).

`--quant q8` (`--size 448x256 --seconds 2 --steps 10`, same prompt): loading (the experts
quantized to Q8 at load, 123 GB) and the first step 520 s after the text, then 55.6 s a step
(Q4: 1.3 to 1.9 s): the experts do not all fit on the card, which the whole-pass session needs,
so the layers run one operation at a time, the experts the card cannot hold on the CPU; 17.7 min for the
command, peak 94.8 GB on the card, RSS 239 GB. The clip shows the fox in the snowy forest; the
soundtrack RMS -47 dB.

Image to video (`assets/sample_001.jpeg` of the reference, a 2706x1512 clay plate on a clay
table), same machine and build of the CLI:

```text
oxinfer --model sand-ai/MAGI-2-preview --image sample_001.jpeg \
    -p "A small clay figure walks up to the empty white plate on the clay table and looks at it, stop-motion clay animation, soft footsteps." \
    --size 448x256 --seconds 2 --steps 12 --seed 42 -o i2v.mp4
```

Text encoding 28 s, the Wan2.2 encoder (CPU) on the 448x224 reference 3.3 s, load and first step
518 s (cold page cache), then ~40 s a step; 1000 s in all, peak RSS 222 GB. The clip's first
frame is the photograph (the plate, its blue rim, the yellow lamp behind, the table's edge, at
the generation's 448x256 framing); a clay figure walks in from the right in the next frames and
stops by the plate. The soundtrack is 2 s of stereo AAC.

### Memory and `--quant`

`--quant` picks the routed experts' format (217 GB of the preview transformer's 228 GB in bf16);
the dense projections (11 GB), the refiner and the text encoder stay bf16. The stages run one at
a time: the text encoder (54 GB) is loaded, run on both prompts and freed before the
transformer, the Wan2.2 encoder (`--image`) is freed too, the refiner (`--refine`, 13.5 GB) comes
after the transformer is dropped. What the transformer keeps:

| `--quant` | experts | transformer resident | where it fits |
|---|---|---|---|
| `q4` (default) | 61 GB | 72 GB | a 96 GB card (RTX PRO 6000) with its host; the advisor's `--quant q4` |
| `q8` | 123 GB | 133 GB | no single card: the experts the card cannot hold run on the CPU (RTX PRO 6000: 55.6 s a step at 448x256 2 s, 94.8 GB on the card) |
| `bf16` | 217 GB | 228 GB | a host with 256 GB+ of RAM on the CPU (the experts are copied at load, transposed); on a card only the first MoE layers' experts, the rest on the CPU (not measured) |

The checkpoint is memory-mapped while the experts are quantized, so the resident size peaks
higher during the load (219 GB RSS on shiro with q4: file pages the kernel can drop). MAGI-2
(full), by the same arithmetic: 928 GB of its 965 GB are experts, 298 GB with q4, 561 GB q8.

## Status

Done:
- the preview transformer, the refiner, the text conditioning, the token packing, the UniPC and
  zero-SNR schedules, classifier-free guidance and the two-stage pipeline, on the CPU, matching
  the reference's modules (tiny weights; real layers 0, 2 and 39; all 40 real layers one at a
  time on a real batch, every path, bf16 and Q4 experts:
  [All 40 layers on a real batch](#all-40-layers-on-a-real-batch));
- loading the real 228 GB checkpoint with the routed experts quantized at load (Q4 / Q8), on
  CUDA: the dense projections through the backend's GEMMs, the routed experts through its MoE
  kernels (GPT-OSS's `swigluoai` added, gathers past 65535 rows), the sink attention through its
  biased attention; a full guided run with real weights (above);
- the refiner's whole forward on CUDA ([The refiner on CUDA](#the-refiner-on-cuda)): 1920x1088
  refines of real preview latents, about 22 s a guided step for 2 s (measured before its own
  GEMMs and attention) and 62 s for 10 s (114 s before);
- MAGI-2 (full)'s checkpoint layout from its shapes, with the inferred foldings;
- image to video (`--image`): the reference's prompt rewriting, preprocessing, Wan2.2 encoding
  and `<Figure k>` pooling, checked against its code (above) and run with real weights;
- the text encoder's `hidden_states[-3]` and tokenization checked against transformers 5.5 with
  the reference's `Qwen35TextEncoder` (tiny random Qwen3.5), the tokenizer split fixed to the
  reference's actual behaviour;
- the CLI (`--refine`, `--seconds`, `--save-latents`, `--image`, `--quant bf16|q8|q4`), the
  advisor entries with the per-`--quant` sizes;
- the preview transformer as whole passes on CUDA ([The transformer on CUDA](#the-transformer-on-cuda)):
  a 40-layer pass of the 448x256 2 s guided batch in 0.67 s (1.5 s before its FlashAttention-2
  kernels, fused expert activation, own GEMMs and device adapters; ~38 s layer by layer), about
  19 s of passes per step at the reference's 896x512 10 s (measured on two layers; 48 s a step
  before); MAGI-2 (full)'s grouped-query attention and 512-wide MoE heads taken (tiny weights).

Left:
- speed: on the RTX PRO 6000 the attention (`m2_fa256`) and the GEMMs (`m2hg_*`) run at about
  60% and 50% of the card's `mma.sync` peak (86% and 84% on an RTX 5080, whose tensor cores are
  half as fast per SM): shared-memory and L2 traffic per product bound them there (thread-block
  clusters sharing tiles, or larger tiles, are what is left); the routed experts' grouped GEMMs
  (Q4) are the next largest stage; no Metal whole-pass session (Metal runs the layer-by-layer
  path); MAGI-2 (full)'s session is checked on tiny weights of its layout only;
- the Wan2.2 tiled decode runs its tiles one after another and holds the clip's output: batching
  the 60 tiles of a 1088x1920 frame needs a batched convolution in `cuda_vae`'s engine, and
  streaming the frames needs every tile's causal caches at once (tens of GB at 1088x1920); MAGI-2
  decodes with TurboVAED, which streams;
- the soundtrack of the full 10 s run is nearly silent (-73 dB RMS) while shorter runs have
  sound (-32 to -48 dB; the decoder turns unit noise into -23 dB, so the latents themselves are
  quiet); the transformer matches the reference on all 40 layers at 6829 tokens, and at 25,645
  tokens (896x512 2 s) over the layers checked (0 to 2: the audio rows' error equal to the
  others'); the reference pipeline cannot run here to compare its own 10 s output;
- image to video: the reference's prompt enhancement (an external LLM) is not done, nor
  diffusers' EXIF transpose; MAGI-2 (full)'s image path is the preview's by assumption;
- `--quant q8` runs (55.6 s a step at 448x256 2 s, no whole-pass session: the experts do not
  fit on the card); `--quant bf16` with real weights not run end to end (its layers checked
  one at a time against the reference);
- MAGI-2 (full) is not run with weights; its inferred semantics (mHC folding, gate / value
  interleave, final norms, `route_scale`) are unverified;
- the text encoder's hidden states compared with transformers on tiny weights only (the
  release's tokenizer is compared: below).
