# Image, video and audio input

```sh
./target/release/oxinfer --model models/gemma-4-E4B-it --quant q4 \
    --image photo.jpg --audio clip.wav --prompt "Describe the image and transcribe the audio."
./target/release/oxinfer --model Qwen/Qwen3.5-0.8B --video clip.mp4 --prompt "What happens in this video?"
./target/release/oxinfer --model models/Qwen3.8-27B --quant q8 --image a.png --image b.png -p "Compare them."
```

`--image`, `--video` and `--audio` can be repeated; attachments are placed before the text of the
user turn (or of the first turn in `--chat`): images, then videos, then audio. `-p` can be
repeated too: its texts are one message, joined by a newline, and for a model whose template
keeps a message's blocks in order (DeepSeek V4.1) they and the `--image` files stand in the
order given, `-p "Look at this." --image a.png -p "What is it?"` (images only: not with
`--video` or `--audio`). Gemma 4 takes all
three; Qwen3.5 / 3.6 / 3.8 checkpoints that include the vision tower (`model.visual.*`, as the
official ones do) take images and videos. Files are decoded with the pure-Rust
[oxideav](https://crates.io/crates/oxideav-core) crates: PNG, JPEG, WebP, GIF, BMP; WAV, MP3,
FLAC, AAC/M4A, Ogg Vorbis/Opus, MKV audio (resampled to 16 kHz mono); and video (below). A JPEG
image file is decoded as libjpeg does by default (integer inverse DCT, triangular chroma
upsampling), so its pixels are those Pillow gives the models' reference preprocessing; video
frames (Motion JPEG too) keep oxideav's own decoding.

Unlimited-OCR-2 reads page images with its own encoder and prompt: see [Unlimited-OCR-2](ocr.md).
Unlimited-SVG, on the same encoder, redraws one image as SVG: see [Unlimited-SVG](unlimited-svg.md).

- **Gemma 4 vision**: aspect-preserving bicubic resize to at most 280 soft tokens
  (`--max-soft-tokens` accepts 70/140/280/560/1120), 16x16 patches, a 16-layer ViT (hidden 768)
  with axial 2D RoPE and clipped linears, 3x3 patch pooling, then the vision embedder. A 640x480
  image becomes 57x42 patches and 266 soft tokens.
- **Gemma 4 video** (as `Gemma4VideoProcessor`): 32 frames spread uniformly over the clip, each
  through the image tower at 70 soft tokens (frames are batched through the tower), written as
  `mm:ss <|image>` + soft tokens + `<image|>` per frame.
- **Gemma 4 audio**: 128-bin log-mel features (20 ms frames, 10 ms hop), two stride-2 conv layers,
  a 12-layer conformer with chunked local attention and relative position bias, then the audio
  embedder: 40 ms of audio per soft token (750 max, i.e. 30 s).
- **Gemma 3 vision** (gemma-3-4b / 12b / 27b-it; see [below](#gemma-3-images)): every image
  resized to 896x896 with Pillow's bilinear filter, 14x14 patches, a 27-layer SigLIP (hidden
  1152), the 64x64 grid averaged to 16x16 = 256 soft tokens, an RMS norm and the projection;
  written `<start_of_image>` + soft tokens + `<end_of_image>` with a blank line on each side.
- **Qwen vision** (`qwen_vision.rs`, as `Qwen2VLImageProcessorFast` and `Qwen3_5VisionModel`):
  each side resized to a multiple of 32 pixels within the checkpoint's pixel budget (65536 to
  16.7M pixels; `--max-soft-tokens N` caps it at N tokens of 32x32 pixels), 16x16 patches with
  two temporal frames each, emitted in 2x2 merge blocks; a Conv3d patch embedding, learned
  position embeddings bilinearly resampled to the patch grid, axial 2D RoPE, 12 (0.8B) or 27
  (9B, 27B) pre-LayerNorm blocks with bidirectional attention, and a merger folding each 2x2
  block into one token. A 1024x1024 image is 4096 patches and 1024 tokens. The text model places
  the tokens with interleaved M-RoPE (time / height / width positions per rotary frequency; the
  text after an image continues from its largest side). The tower stays bf16 with `--quant`
  (int8 blocks moved the 27-layer tower's outputs by 4%), and `--save-quantized` keeps it.
- **Qwen video** (as `Qwen3VLVideoProcessor`): 2 frames per second (`--video-fps`), at least 4
  and at most 768 (`--video-frames`), resized together within a 25M-pixel budget for the clip;
  every two frames form one temporal patch, prefixed with its time (`<1.2 seconds>`) in the
  prompt.

Soft tokens replace the placeholder embeddings inside the text model (for Gemma, the
per-layer-embedding lookup uses the pad token there, as in the reference). Attention stays
causal but among an image's soft tokens where the model's mask says so: Gemma 3 on every layer,
Gemma 4 (`use_bidirectional_attention: vision`) on its sliding layers. The resize reproduces torchvision's uint8 antialiased
bicubic exactly (what the reference processors run by default; `resample.rs` also has Pillow's,
the PIL backend's), so the pixels fed to the towers are bit-identical to transformers'.

**Video files.** oxideav demuxes MP4, MOV, Matroska / WebM and AVI and decodes H.264 (Baseline
to High, CABAC, B-frames), H.265, AV1, VP8, VP9, MPEG-4 Part 2 and Motion JPEG, all in pure Rust;
every one of these was checked on ffmpeg-made clips (first frames within one level of
ffmpeg's, three for MJPEG). A directory of image files (sorted by name) is read as a video at
`--frames-fps` (default 24, the rate the processors assume). The decoder runs on one thread: a
10-s 1080p clip decodes in 8.4 s (H.264 High), 6.0 s (VP9) or 9.9 s (AV1), against 0.1 s for
ffmpeg, and frames up to the last sampled one are all decoded. Not available: other codecs
(ProRes, Theora, ...), the audio track of a video, and hardware decoding. The same attachments
go through the library (`Engine::send_with_media` with `Attachments`) and the C API
(`oxi_engine_send_media` with a JSON list); frames already decoded by oxideav go through the
library too (see [Using oxinfer from oxideav](library.md#using-oxinfer-from-oxideav-and-other-crates)).

Agreement with transformers 5.20 (float32, CPU; `tools/ref_vl.py` runs the reference processor
and model on the same files and compares with oxinfer's `--dump-mm` / `--dump-logits`):

| Model, input | Tower output vs reference | Last-token logits | 40 greedy tokens |
|---|---|---|---|
| Qwen3.5-0.8B, 500x333 image (160 tokens) | max 2.5e-4, rel 2.4e-5 | max diff 1.9e-4 | identical |
| Qwen3.5-0.8B, 6-s 480x320 video (12 frames, 900 tokens) | max 8.9e-4, rel 2.3e-5 | max diff 2.8e-4 | identical |
| Qwen3.5-0.8B, 500x332 video (8 frames resized to 512x320) | max 6.1e-4, rel 2.8e-5 | max diff 2.2e-4 | identical |
| Qwen3.5-0.8B, 2 images + a video (1390 tokens, 9 M-RoPE spans) | | max diff 2.2e-4 | |
| Qwen3.5-9B tower (27 layers, as 3.8-27B's), CPU | max 6.0e-4, rel 1.3e-5 | | |
| same, Metal with the matrix units (half-precision inputs) | max 0.17, rel 2.4e-3 | | |
| Qwen3.5-9B, 512x384 image (192 tokens), transformers 5.24 | max 1.7e-3, rel 2.1e-5 | max diff 1.7e-4 | identical (32) |
| Qwen3.8-27B tower alone, 224x320 to 1024x1024 (4 images), transformers 5.24 | max 0.010, rel 4.9e-6 to 1.2e-5 | | |
| Gemma 4 E2B, 500x333 image (260 soft tokens) | max 4.2e-5, rel 3.6e-6 | max diff 1.4e-4 | |
| Gemma 4 E2B, 6-s video (32 frames, 1920 soft tokens) | max 6.7e-5, rel 3.2e-6 | max diff 1.2e-4 | identical |

The pixels match bit for bit in every case, and the expanded prompts are identical. These are
float32 references: the same towers run by transformers in bf16 (the dtype the checkpoints are
stored in) are themselves 2.2-4.6% (Qwen3.8-27B), 5-10% (Qwen3.5-9B) and 6-11% (Qwen3.5-0.8B) in
norm from their float32 runs on these images, single values by up to 23, so image features
compared with a bf16 reference differ by that much (`tools/ref_vl.py --tower` prints both; see
[Verifying against the reference](verification.md)). On
Qwen3.8-27B (`--quant q8`), the same video gives: "The video begins with a serene winter scene
featuring a red fox perched on a snow-covered tree branch. [...] As the video progresses, there is
a sudden transition to a completely different scene. The new scene is a watercolor painting of a
lighthouse situated on a rocky outcrop by the sea."

Tower time (M5 Max, 18 threads; load average 4-15 from other work on the machine; the Metal
column has the linear layers and attention on the GPU):

| Tower, input | CPU | Metal |
|---|---|---|
| Qwen3.5-0.8B, 1024x1024 image (4096 patches) | 1.9 s | 0.46 s |
| Qwen3.5-9B / Qwen3.8-27B (27 layers, hidden 1152), 1024x1024 image | 6.5 s | 1.6 s |
| Gemma 4 E2B, 1024x1024 image at 1120 soft tokens (9801 patches) | 12.4 s | 2.3 s |
| Gemma 4 E2B, 32 video frames of 480x320 (1920 soft tokens) | 8.0 s | 2.5 s |

## Gemma 3 images

```sh
./target/release/oxinfer --model unsloth/gemma-3-4b-it --image photo.png -p "Describe this image."
./target/release/oxinfer --model ggml-org/gemma-3-4b-it-GGUF:Q4_K_M --image photo.png -p "Describe this image."
./target/release/oxinfer --model ggml-org/gemma-3-12b-it-GGUF:Q4_K_M --image wide.jpg --pan-and-scan -p "Describe this image."
```

The 4B, 12B and 27B releases (`Gemma3ForConditionalGeneration`) take images, from their
safetensors checkpoints in both layouts (Google's and transformers' before 4.52:
`vision_tower.vision_model.*`, `multi_modal_projector.*`; after: `model.vision_tower.*`), from
MLX copies (mlx-vlm's: the tower as stored, its patch embedding channels last) and from a GGUF
model with llama.cpp's `gemma3` `mmproj` file beside it ([Gemma 3 GGUF](weights.md#gemma-3-gguf)).
The 1B is text only. As the release's processor (`Gemma3ImageProcessor`, its Pillow backend,
`Gemma3ImageProcessorPil` in transformers 5): each image resized to 896x896 with Pillow's
bilinear filter whatever its shape (pan-and-scan, off by default there, with `--pan-and-scan`:
below), scaled to 0..1, normalized with mean and deviation 0.5; a SigLIP
so400m tower (27 pre-norm layers of 1152, GELU in its tanh form) over the 64x64 patches of 14
pixels, its last LayerNorm, then `Gemma3MultiModalProjector`: 4x4 patches averaged into each of
256 soft tokens, Gemma's RMS norm (`1 + weight`) and `mm_input_projection_weight`. In the prompt
an image is `<start_of_image>`, 256 placeholders and `<end_of_image>` with a blank line on each
side, in front of the message's text (the template writes `<start_of_image>` and trims each text
part; the processor adds the rest): `tools/chat_template_diff.py` gives the template's text for
16/16 conversations, the image ones included. The text model attends both ways among an image's
soft tokens on every layer (transformers' `token_type_ids` mask: OR-ed into the global layers'
causal mask and into the sliding ones' before their window), so an image's tokens are read in one
pass whatever the prefill chunk. With an accelerator the tower's MLP width (4304) is zero-padded
to whole tiles so that its matmuls run there. On CUDA the 27 layers run as whole passes with the
activations on the device (the UNet sessions' ViT encoder, `gpu::unet::Session::vit`: the split
bf16 GEMM, the flash attention with the heads of 72 padded to 96); the patch embedding, the
pooling, the norm and the projection stay on the host. A message's images (and their crops) go
through the tower together, 4 a device pass (`Gemma3Vision::encode_many`), each getting the soft
tokens it gets alone (`gemma3_tiny::tests::images_together_are_the_images_alone`,
`cuda::flux::unet::tests::vit_matches_reference`, `gemma3_vision_check --time`). Metal runs the
tower layer by layer, its attention on the flash kernel of 128-wide heads with the heads of 72
zero-padded, its products in float32 on a GPU without matrix units (M1 to M4;
`OXINFER_GEMMA3_TOWER_EXACT=0` gives the half-precision operands back, `=1` asks for float32
anywhere). With half-precision operands the residual's rounding grows layer after layer (the
27th layer's values run up to 3510): `gemma3_vision_check --layers` on the bee (M3 Ultra,
December 23), each hidden state against the CPU's, 4.5e-3 after the first layer, 8.6e-2 after
the 15th, 1.0 after the 18th, 65 after the last, 0.21 in the soft tokens; with float32
operands 1.4e-5, 2.3e-4, 4.1e-3, 0.37 and 4.2e-4. The patch embedding, the norms, the GELU and
the projector are the host's code either way, the attention the float32 flash kernel's. Float32
costs 8% of the tower's time there: 0.94 s an image with half-precision operands, 1.01 s with
float32 ones (the medians of the steady passes of three alternated runs of
`gemma3_vision_check --time`; 4 images in one call 0.84 and 0.86 s an image).
`gpu_gemma3_tower` holds each layer of a tiny tower on the device to the CPU's. On a GPU with
matrix units (M5) the half kernels stay the default; nothing was measured there.

**Pan-and-scan** (`--pan-and-scan`; `pan_and_scan` in the engine's `Attachments`, the C API's
attachments JSON): the release processor's `do_pan_and_scan` with its defaults. An image whose
long side is 1.2 times its short side or more is cut into 2 to 4 crops along it (about one per
square, rounded half up; each `ceil(side / n)` long, the last cut at the edge, at least 256
pixels a side: `gemma3_vision::pan_and_scan_crops`), each resized to 896x896 as the image is; the
prompt has the processor's words around them, `Here is the original image` + the image + ` and
here are some crops to help you see better ` + the crops joined by spaces, each with its blank
lines (256 soft tokens an image and a crop: the bee takes 768, a 1100x3456 strip 1024). Against
transformers 5.27.1 (`tools/ref_gemma3_vision.py --pan-and-scan`, gemma-3-4b-it bf16 on CUDA,
the reference in float32 on the CPU):

| Image (crops) | Pixels, max diff | Prompt ids | Soft tokens, max diff | Prompt, mean KL | Greedy steps, mean KL | Same top token (8 + 24) |
|---|---|---|---|---|---|---|
| bee 5184x3456 (2) | 1.2e-7 | the same (811) | 1.7e-3 | 8.6e-7 | 1.8e-7 | 32/32 |
| Pallas's cat 960x686 (2) | 1.2e-7 | the same (811) | 6.8e-3 | 4.2e-7 | 5.5e-7 | 32/32 |
| 1100x3456 strip of the bee (3, portrait) | 1.2e-7 | the same (1072) | 1.0e-3 | 5.8e-7 | 2.1e-7 | 32/32 |

(The reference script's ids start with two `<bos>`, the template's and the tokenizer's; the
prompts compare equal past it.) `gemma3_vision::tests` hold the crops and the prompt's text to the
processor's for landscape, portrait, cut and refused images.

Agreement with transformers 5.27.1 (float32, eager attention, the Pillow processor;
`tools/ref_gemma3_vision.py` and `examples/gemma3_vision_check`), gemma-3-4b-it from unsloth's
bf16 copy of the release, two pictures of transformers' documentation images (a 5184x3456 bee
on a flower, a 960x686 Pallas's cat) under "Describe this image.": 273 prompt tokens, the logits
of the last 8, then of 24 greedy tokens fed one at a time. The pixels are the reference's to
1.2e-7; soft tokens up to 34.

| Form, device (bee / cat) | Soft tokens, max diff | Prompt, mean KL | Greedy steps, mean KL | Same top token (8 + 24) |
|---|---|---|---|---|
| bf16, CPU (shiro, 192 threads) | 1.3e-3 / 2.5e-2 | 4.8e-9 / 1.4e-9 | 4.6e-10 / 2.1e-8 | 32/32 both |
| bf16, CPU (M3 Ultra; cat) | 2.7e-2 | 1.9e-9 | 2.3e-8 | 32/32 |
| bf16, CUDA (RTX PRO 6000) | 1.6e-3 / 2.1e-2 | 5.6e-9 / 1.8e-9 | 3.4e-8 / 1.4e-7 | 32/32 both |
| bf16, CUDA (RTX PRO 6000), the tower as whole passes, half KV copies (the default; December 23; bee) | 9.4e-4 | 5.7e-6 | 1.6e-8 | 32/32 |
| the same, `gpu_kv=f32` (`OXINFER_GPU_KV=f32`; bee) | 9.4e-4 | 2.1e-9 | 2.1e-10 | 32/32 |
| bf16, Metal (M3 Ultra; half-precision matmul inputs, the tower's too: `OXINFER_GEMMA3_TOWER_EXACT=0`) | 0.15 / 0.15 | 2.9e-5 / 1.9e-5 | 2.9e-6 / 9.0e-5 | 32/32 both |
| bf16, Metal (M3 Ultra; the tower's attention on the padded flash kernel, its products in half precision: `OXINFER_GEMMA3_TOWER_EXACT=0`; December 23; bee) | 0.21 | 1.1e-5 | 1.7e-6 | 32/32 |
| the same, the tower's products in float32 (the default) | 1.3e-3 | 5.1e-6 | 2.8e-8 | 32/32 |
| the same, again with the cat (December 23, the reference made again on the M3 Ultra's CPU; bee / cat) | 1.1e-3 / 1.4e-2 | 5.0e-6 / 7.0e-6 | 2.7e-8 / 1.0e-6 | 32/32 both |
| ggml-org Q4_K_M + mmproj-model-f16, CPU and CUDA | 1.0e-3 / 2.2e-2 | 0.41 / 0.17 | 0.05 / 0.22 | 30/32 / 28/32 |
| the same, Metal (the tower's operands in half precision) | 0.15 / 0.15 | 0.41 / 0.17 | 0.05 / 0.22 | 29/32 / 28/32 |
| the same, Metal, the tower's products in float32 (the default; December 23) | 1.1e-3 / 1.1e-2 | 0.41 / 0.17 | 0.053 / 0.23 | 30/32 / 28/32 |
| mlx-community 4-bit, Metal (the tower's operands in half precision) | 0.15 / 0.15 | 1.07 / 0.59 | 0.03 / 0.25 | 28/32 / 26/32 |
| the same, the tower's products in float32 (the default; December 23) | 1.1e-3 / 1.4e-2 | 1.07 / 0.59 | 0.025 / 0.24 | 28/32 / 26/32 |
| bf16, CPU, against transformers with the plain causal mask | | 0.07 / 0.13 | | 7/8 / 7/8 (prompt) |

The 4-bit forms are as far from the bf16 reference as their text weights make them (the
Q4_K_M text model alone: KL 0.006 to 0.17, [Gemma 3 GGUF](weights.md#gemma-3-gguf)); their
towers' soft tokens are the bf16 tower's to rounding. On Metal the float32 products took the
soft tokens from 0.15 to the CPU's distance (1.1e-3 / 1.4e-2) and left the 4-bit forms' prompt
KL as it was: their distance is the text weights'. With the chat template and its default
system prompt, bf16 on CUDA and Metal begins "The image shows a close-up of a vibrant pink cosmos
flower in a garden setting. A fuzzy, black and yellow bumblebee is actively feeding on the
flower." and "The image shows a **Pallas's Cat** (also known as Manul) in a snowy outdoor
setting."; Q4_K_M sees the bee too and calls the cat a snow leopard cub (asked what animal it is
in one sentence through the server, it answers "This is a Pallas's cat, also known as the Manul,
a wild cat native to Central Asia.", on the OpenAI and the Anthropic endpoint alike).

A tiny random `Gemma3ForConditionalGeneration` (`gemma3_tiny::config_mm`: two SigLIP layers of
32 over 8x8 patches pooled to 16 tokens, the text model of seven layers with the 5:1 pattern)
in both layouts and as GGUF + `mmproj` against the same reference in float32: pixels 1.2e-7,
soft tokens 7.2e-7, prompt logits 3.3e-6 (KL 2.3e-13, 34/34 top tokens), greedy steps 2.5e-6,
while transformers' causal mask is 1.76 away (`gemma3_tiny::tests`; the mask test fails with a
causal mask, or with Gemma 4's sliding-only one).

(The prompt's KL of 5.7e-6 on CUDA, where the CUDA rows above had 5.6e-9, is the device's
half copies of the attention caches, CUDA's default since December 22 (`gpu_kv`, [Half KV
copies on CUDA](performance.md#half-kv-copies-on-cuda-december-22)): every key and value is
rounded to half, the host's caches half beside them, and the prompt's attention reads the
rounded rows too. With `gpu_kv=f32` the same build gives 2.1e-9 on the prompt and 2.1e-10 on
the greedy steps, its soft tokens the same (9.4e-4); the CPU gives 4.8e-9 and 4.6e-10 (shiro,
the bee, December 23, `gemma3_vision_check` against the same reference). The 12B and 27B
below ran on the default half copies.)

The 12B and 27B (unsloth's bf16 copies of the releases; ggml-org's Q4_K_M GGUF files with their
`mmproj-model-f16`), the Pallas's cat, against transformers 5.27.1 in float32 on the CPU, on the
RTX PRO 6000 (the GGUF 27B's queries scaled by `1 / sqrt(hidden / heads)`, the release's
`query_pre_attn_scalar` 168: `gguf::gemma3_config`):

| Model | Soft tokens, max diff | Prompt, mean KL | Greedy steps, mean KL | Same top token (8 + 24) |
|---|---|---|---|---|
| gemma-3-12b-it bf16 | 5.5e-3 | 6.1e-6 | 5.8e-8 | 32/32 |
| gemma-3-12b-it Q4_K_M + mmproj | 7.2e-3 | 0.32 | 0.017 | 30/32 |
| gemma-3-27b-it bf16 | 6.4e-3 | 1.7e-6 | 6.0e-8 | 32/32 |
| gemma-3-27b-it Q4_K_M + mmproj | 8.6e-3 | 0.47 | 0.0094 | 30/32 |

Asked "Describe this image." the Q4_K_M 12B answers "It appears to be a Manul (also known as a
Pallas's cat)" and the 27B "The image shows a Pallas's cat (also known as a manul) walking in the
snow."; given the bee and the cat with `--pan-and-scan` (1678 prompt tokens) and asked what is in
each, both name the bee on the pink cosmos and the Pallas's cat in the snow.

Tower time, one 896x896 image (the second pass; `gemma3_vision_check --time`):

| Machine | CPU | GPU layer by layer | GPU, whole passes (December 23) |
|---|---|---|---|
| shiro (RTX PRO 6000, 192 threads) | 8.1 s | 2.3 to 2.4 s | 0.13 to 0.14 s (4 images in one call: 0.52 to 0.53 s) |
| mizuki (RTX 5080) | | 3.2 to 3.5 s | 0.29 s (4 images: 1.13 to 1.20 s) |
| M3 Ultra | 6.3 s | 0.98 to 1.02 s with float32 products (bf16, Q4_K_M's mmproj and MLX alike, December 23; 4 images: 3.48 to 3.53 s), 0.92 to 0.94 s with half-precision ones (1.75 s before the padded flash attention; 4 images: 3.45 s) | |

The 332-token chat prompt with the image then takes 0.48 s on CUDA (0.43 to 0.45 s in bf16 on
Metal, 0.33 to 0.36 s in Q4_K_M and MLX 4-bit), and the reply decodes at 132 tok/s in bf16 and
275 tok/s in Q4_K_M on the RTX PRO 6000 (on the M3 Ultra, December 23, three alternated runs of
`--image bee.jpg -p "Describe this image." --max-tokens 128 --prompt-cache none`: 86.1 to 86.3
tok/s in bf16, 169.5 to 169.6 in Q4_K_M, 172.3 to 173.7 in MLX 4-bit).

## Qwen2.5-VL

Qwen/Qwen2.5-VL-3B-Instruct, -7B-Instruct (and the other Qwen2.5-VL / Qwen2-VL-style checkpoints,
`model_type` `qwen2_5_vl`) run through the normal engine, with images:

```sh
./target/release/oxinfer --model Qwen/Qwen2.5-VL-3B-Instruct --image fox.png -p "Describe this image."
```

The language model is the Qwen2 transformer (biased query / key / value projections, no query /
key norms, contiguous M-RoPE sections 16 / 24 / 24 over time, height and width) on the Qwen code
path; the vision tower (`src/qwen25_vision.rs`) has 14-pixel patches, axial 2D RoPE, RMSNorm
blocks with a SwiGLU MLP, window attention over 8x8-patch windows in all blocks but
`fullatt_block_indexes` (whole-image attention), and the 2x2 patch merger. The chat format is the
checkpoint's (default system prompt "You are a helpful assistant."). Against transformers 5.20 in
float32 on the 3B model with a 512x512 image (324 image tokens): pixels identical, image features
1.0e-5 relative, last-position logits max diff 1.1e-4 (KL 1.3e-9) on the CPU; on Metal (half-
precision matrix units) 1.9e-3 and KL 1.5e-7; greedy answers identical. Video input and single-
token GPU decoding (biased projections) are not supported for these checkpoints yet (decoding runs
on the CPU: 12 tok/s for the 3B in bf16).

`oxinfer::qwen_vl::QwenVl` is the same model as a conditioning encoder for diffusion pipelines
(Qwen-Image uses it; Step1X-Edit and OmniGen2 use Qwen2.5-VL-7B / 3B the same way):
`QwenVl::load(dir, &QwenVlOptions { quant, mmap, tokenizer_dir, processor_dir, vision })`,
`encode_image(rgb, w, h, max_pixels) -> VlImage` (embeddings, merged grid, `placeholder()` text),
and `hidden_states(text, &images, &layers) -> Hidden` with the final-normed states (transformers'
`hidden_states[-1]`) and the residual stream after any requested layers (`hidden_states[l + 1]`),
M-RoPE positions for the images included. `examples/qwen_vl_hidden.rs` dumps them. It also loads
Qwen3-VL (Qwen-Image-2.1's text encoder is Qwen3-VL-8B), whose vision tower has DeepStack: the
tower's features after three of its layers, each through its own merger, are added to the image
tokens after the language model's first three layers (`VlImage::deep`; tiny-checkpoint prompt
embeddings with an image match transformers 5.23 to 8e-7). The chat engine does not run
DeepStack and refuses such a tower.
