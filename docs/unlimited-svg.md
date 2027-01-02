# Unlimited-SVG: an image redrawn as SVG

Baidu's [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG)
([code and recipe](https://github.com/baidu/Unlimited-SVG); MIT licence, not gated; 3.3B
parameters, 6.7 GB of bf16 safetensors) takes one image and writes an SVG document that redraws
it: grouped, named paths, and `<text>` elements for the text it reads. It is DeepSeek-OCR's
architecture, the one [Unlimited-OCR-2](ocr.md) has, without that model's block-sparse attention:
the same encoder and the same decoder code run both (`src/unlimited_ocr.rs`), with this model's
view, prompt and plain attention in `src/unlimited_svg.rs`. Its `config.json` says `model_type:
deepseek_vl_v2` (DeepSeek-VL2's and DeepSeek-OCR's too), so it is recognised by its architecture,
`UnlimitedSVGForCausalLM`.

```sh
./target/release/oxinfer --model baidu/Unlimited-SVG --image logo.png -o logo.svg
./target/release/oxinfer --model baidu/Unlimited-SVG --image photo.jpg --temp 0.6 -o photo.svg
```

The reply is printed as it is generated; `-o FILE` also writes its `<svg ...>...</svg>` to a file
(the first complete one, as the model card's script cuts it out; the command fails when the reply
has none, which is what a reply cut at `--max-tokens` looks like). For a 512x512 picture of a blue
disc, a yellow triangle, a white dot and a red bar on a pale background, the whole reply:

```xml
<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">
  <g id="background">
    <path fill="#F3F0EA" d="M0 0H1024V1024H0Z"/>
  </g>
  <g id="circular-emblem">
    <path fill="#2C6DDD" d="M512 160A300 300 0 1 1 512 760 300 300 0 1 1 512 160Z"/>
  </g>
  <g id="triangular-symbol">
    <path fill="#FFD83E" d="M512 220 660 600H364Z"/>
    <path fill="#FFFFFF" d="M512 404A56 56 0 1 1 512 516 56 56 0 1 1 512 404Z"/>
  </g>
  <g id="base-bar">
    <path fill="#E6552C" d="M326 800H698C713 800 724 811 724 826V854C724 869 713 880 698 880H326C311 880 300 869 300 854V826C300 811 311 800 326 800Z"/>
  </g>
</svg>
```

In the replies seen here the canvas is always `0 0 1024 1024`: the square view the model looks at,
so a picture that is not square sits in the middle of it and the gray bands of the view are left
out (an 800x500 chart was drawn between y = 192 and y = 832). Nothing is cropped or rescaled
afterwards.

| Flag | |
|---|---|
| `--image FILE` | the picture (one per run) |
| `-o FILE`, `--output FILE` | write the reply's `<svg>...</svg>` to FILE |
| `-p TEXT` | the prompt; the default, and the only one the release uses, is `<image> SVG:` |
| `--max-tokens N` | reply length (default 30000, the model card's) |
| `--temp`, `--top-k`, `--top-p`, `--seed` | sampling; greedy by default, as the model card. It suggests 0 to 0.3 for diagrams, charts and CAD, 0.5 to 0.8 for photos (against repetitive loops) |
| `--no-repeat-ngram N`, `--ngram-window W` | no n-gram of N generated tokens twice within the last W; off, as in the model card's recipe (it sets `no_repeat_ngram_size=0`) |
| `--dump-mm PREFIX`, `--dump-logits FILE`, `--show-tokens`, `--print-prompt` | for comparisons with the reference script |

## What happens to the image

1. **View** (as Pillow does it, following the model card's script). Transparent pixels are
   composited onto white; the image is resized to fit 2048x2048 (bicubic) and centered on gray
   (127). One view, no tiles (`infer(base_size=2048, image_size=2048, crop_mode=False)`). Pixels
   are `x / 127.5 - 1`, rounded to bfloat16 as the model's code rounds them.
2. **Encoder**: the "deepencoder" of [Unlimited-OCR-2](ocr.md#what-happens-to-a-page), a SAM
   ViT-B whose output is the patch embedding of a CLIP ViT-L, both side by side through one
   linear layer. At 2048 pixels the SAM runs on 128 x 128 patches (16384 tokens in its four blocks
   of global attention) and gives 32 x 32 features. Its position tables were trained for 1024
   pixels and are resampled to the larger grid as PyTorch does (antialiased bicubic for the
   embeddings of SAM and CLIP, linear for SAM's relative positions).
3. **Packing**: the 32 rows of 32 features with a learned newline after each, then a separator:
   1057 tokens.
4. **Prompt**: BOS, the 1057 image placeholders, ` SVG:`. No chat roles, no system prompt (the
   code's `plain` template).
5. **Decoder**: 12 layers of width 1280 with 10 heads, a dense MLP in the first layer and
   DeepSeek-V2 mixture-of-experts layers after it (softmax router, the 6 best of 64 experts with
   their probabilities as they are, plus a shared expert). Attention is the plain kind
   (transformers' `LlamaAttention`: every token reads all the tokens before it; rotary positions,
   base 10000): the checkpoint has no router tensors and its `config.json` no
   `sparse_attention_config`. The keys and values of every position are kept (about 123 KB per
   token over the 12 layers).

The reply ends with the end-of-sequence token; there are no page markers and no decoding rules.

## Server and library

`oxinfer serve` takes the picture as an `image_url` part of the user message
([server](server.md)). The text part may be absent, `SVG:` or the model card's request text
`<image> SVG:` (a placeholder written by the client is dropped: the attachment already stands
for it); any other text is fed after the image as it is. Send `"temperature": 0` (or the
temperature wanted) and a `max_tokens` that fits the drawing: the engine's default reply length
is 1024 tokens, and a reply cut there is not a complete document. The reply's `content` is the
model's text, unchanged. One request with the picture alone, one with the model card's text and
one streamed with `SVG:` returned the command line's document for the picture above; with
`max_tokens: 40` the `finish_reason` was `length`.

```rust
use oxinfer::engine::{Attachments, Engine, EngineOptions, Flow};
let mut e = Engine::load("baidu/Unlimited-SVG", &EngineOptions::default())?;
e.config_mut().max_tokens = oxinfer::unlimited_svg::MAX_TOKENS;
let mut picture = Attachments::default();
picture.images = vec!["logo.png".into()];
let reply = e.send_with_media("", &picture, &mut |_| Flow::Continue)?;
let svg = oxinfer::unlimited_svg::extract_svg(&reply.text);
```

`oxinfer::unlimited_svg` has `preprocess` (the view), `prompt_text`, `extract_svg` and the chat
format; the encoder and the decoder are `oxinfer::unlimited_ocr`'s `OcrTower` and `OcrModel`.

## Agreement with the reference

**The checkpoint's own Python code was not run.** The files of a model repository are treated as
data here, so the comparison is with `tools/ref_unlimited_svg.py`: a transcription of that code
into plain PyTorch (float32, CPU), written from reading `modeling_unlimitedsvg.py`,
`deepencoder.py`, `modeling_deepseekv2.py` and transformers 4.46.3's `LlamaAttention`, with the
preprocessing of the model card's script (Pillow) and the release's tokenizer (`tokenizers`).
What this checks is that oxinfer computes what PyTorch and Pillow compute for the same reading of
the model: the resampling of the image and of the position tables, the convolutions, the
attentions, the normalizations, the routing. A misreading of the model's code shared by the
script and by oxinfer would not show in these numbers; what speaks against one is that the
replies are well-formed drawings of the inputs (below), and that the encoder code is, apart from
two comment lines, the file Unlimited-OCR-2 ships, which was compared with Baidu's code
[there](ocr.md#agreement-with-the-reference) at 1024 and 640 pixels.

With torch 2.6.0, Pillow 13.0, tokenizers 0.20.3 (bf16 weights as stored, `--device cpu`):

| Input | Prompt | Pixel values | Encoder features | Packed embeddings | Logits after the prompt | Greedy reply |
|---|---|---|---|---|---|---|
| flat shapes, 512x512 | 1060 tokens | identical | 9.4e-3 | 3.9e-3 | 1.6e-3, same top 10 | 272 of 272 tokens, to the end |
| the same with a transparent background (RGBA) | 1060 | identical | 7.5e-4 | 8.1e-4 | 8.7e-4, same top 10 | 268 of 268, to the end |
| a bar chart with a title and labels, 800x500 | 1060 | identical | 2.1e-3 | 2.0e-3 | 3.1e-4, same top 10 | 298 of 298, to the end |
| a landscape of about 120 flat shapes, 1200x800 | 1060 | identical | 1.3e-2 | 1.6e-2 | 9.8e-4, same top 10 | 2620 of 2620, to the end |

The prompt's token ids are the script's in every case. Differences are the largest over all
values, for encoder features of magnitude 5 (32 x 32 x 2048; their mean difference is at most
1.3e-5), embeddings of magnitude 5 to 6 and logits of magnitude 35 to 60. Replies are compared
to their end, the end-of-sequence token included.

`tools/unlimited_svg_tiny.py` writes a tiny random checkpoint of the decoder in the release's
layout (3 layers, a dense one and two with 3 of 8 experts and a shared expert) and the numbers
two unit tests hold oxinfer to, with no file from the network: the logits after 12 tokens (within
2e-4) and 8 greedy tokens of the script's decoder, and PyTorch's resampling of position tables
to a larger grid (within 2e-5).

Every reply above parses as XML (`xmllint`) and renders (`rsvg-convert`); rendered, the
pictures are recognisably the inputs (the shapes, their colors and places; the chart's title and
its four labels as `<text>`; in the landscape the trees are redrawn approximately, not one for
one). No measure of fidelity was computed.

The original layer-by-layer CUDA path produced the same three documents for the opaque
pictures, byte for byte.

## Speed and memory

### Earlier measurements

These timings predate whole-step GPU decoding. The host was a Threadripper 9970X
(32 threads used) with an RTX 5080 and bf16 weights.

| | `--device cpu` | `--device cuda` |
|---|---|---|
| loading | 1.3 - 2.2 s | the same |
| encoder, one 2048x2048 view | 5.4 - 15 s (was 24 - 78 s) | 6.5 s (was 43 s; it runs on the CPU either way) |
| prompt, 1060 tokens | 0.72 - 0.81 s (1300 - 1470 tokens/s) | 0.81 - 0.84 s |
| reply of 271 / 297 tokens | 44.8 - 49.1 tokens/s | 46.9 - 48.9 tokens/s |
| reply of 2619 tokens | 38.7 - 40.7 tokens/s | 42.0 tokens/s |
| the icon, start to end | 34 s | 33 s |
| the landscape, start to end | 91 s | 93 s |
| peak resident memory | 10.2 GB | 10.4 GB |

The rows other than the encoder's are from the first measurements (the machine less loaded).
The encoder's cost does not depend on the picture. It was the four global-attention blocks of
the SAM over 16384 tokens (a 1 GB score matrix per head, one head after the other: 31 of 37 s);
they now stream blocks of keys without a score matrix (`src/vision_attn.rs`, x86-64 with
AVX-512), and the encoder's 5.4 s (a quiet run; 7 to 15 s with the machine loaded) are its linear
layers (2.4 s), the global attention (1.1 s), the windows' attention (0.4 s), the rest of the SAM
and CLIP. The replies of the shapes and of the chart are the same documents before and after,
the encoder features within 3.0e-3 and 6.6e-3 of the previous build's (magnitude 5, mean
difference 1e-5); see [Performance](performance.md#vision-encoders-on-an-x86-64-cpu). The peak
memory above was measured before that change; the GPU's memory use was not measured (the card
was shared with other jobs during these runs).

The M3 Ultra got its first encoder speedup on December 9. The four global-attention
blocks of SAM use Metal's `sam_relpos` and `sam_attn64`. Each head precomputes
query terms for the rows and columns of the grid, then adds them to scores while
streaming the keys through flash attention. The result was within 2e-4 of the
whole-score-matrix path (`sam_attention_metal_matches`). The 512 × 512 test
picture of flat shapes produced the same 174-token SVG in three alternating
runs. Encoding fell from 2.59–2.69 s to 1.43–1.44 s. The small windows still use
the CPU. Set `OXINFER_SAM_ATTN_GPU=0` to run the global blocks on the CPU too.

### GPU prompt and decoding

When the backend can run the entire decoder, the default path now groups the
prompt into chunks of up to 1,152 tokens and runs each reply step on the GPU.
This includes attention, expert routing, the shared and routed experts and the
output projection. Metal and CUDA can choose the next token and look up its
embedding on the device. This works for greedy decoding, temperature sampling,
top-k, top-p, min-p and repetition penalties. Metal draws need a GPU that can
run the sampler with 1,024 threads per threadgroup. A grammar or a request for
log probabilities keeps the sampler on the host.
The host keeps a copy of the KV cache, so an unsupported operation can fall
back to the layer-by-layer path.

- `OXINFER_PREFILL_TOKENS=512` reduces the prompt workspace. Values from 32 to
  1,152 set the chunk size.
- `OXINFER_PREFILL_GPU=0` disables the whole prompt plan.
- `OXINFER_GPU_CHAIN=0` moves token selection back to the host.
- `OXINFER_DEVICE_SAMPLING=0` keeps plain greedy decoding on the GPU and
  moves sampled draws to the host. The same seed can give different tokens
  near a probability boundary because of rounding.
- `OXINFER_GPU_DECODE=0` disables both whole-step and whole-prompt plans.
  Individual operations can still use the GPU.

On an M3 Ultra, the bf16 feed-forward layers of SAM and CLIP also keep their
intermediate activations on Metal. The table compares the previous layer-by-layer
build with all these changes together. Each cell gives the mean of two runs per
build, alternating in ABBA order. The CLI used the released bf16 weights, a
single 2048 × 2048 view, a 1,060-token prompt, greedy decoding and a 2,500-token
limit. Times exclude model loading.

| Synthetic input | Reply tokens | Image, s | Prompt, s | Reply, s | Reply tokens/s |
|---|---:|---:|---:|---:|---:|
| Emblem | 279 | 1.52 → 1.30 | 0.36 → 0.13 | 2.66 → 0.72 | 105 → 385 |
| Bar chart | 416 | 1.51 → 1.30 | 0.37 → 0.13 | 4.17 → 1.08 | 100 → 387 |
| 6 × 6 tiles | 824 | 1.49 → 1.28 | 0.36 → 0.13 | 8.50 → 2.16 | 97 → 381 |

The SVGs parsed as XML and matched byte for byte. Two longer checks of a dial
gave the same result. Decoding the transparent PNG took 25.63 → 5.96 s
(2,170 tokens) and the JPEG took 22.09 → 5.31 s (1,929 tokens). Each ran once
per build. CPU builds overlapped part of the measurements. These timings are
specific to the M3 Ultra. On CUDA the new path was checked with the tiny decoder.

## Limits and remaining checks

- The CPU reference above comes from a separate PyTorch implementation. A
  direct comparison with Baidu's `infer()` or the vLLM recipe is still open.
- The inputs were synthetic. Photos, scans, dense diagrams and replies longer
  than 2,619 tokens remain untested. The model card describes replies past
  10,000 tokens. Each new token attends to the whole preceding sequence.
- On Metal, `--quant q8` and `--quant q4` (decoder matrices only) and a separate
  bf16 sampling run (`--seed 3 --temp 0.5 --top-k 20 --top-p 0.9`) produced
  parseable SVGs on all three inputs in the table. Quantized replies can
  differ from the previous build. No fidelity metric was measured for these
  runs. This loader does not support `--save-quantized` or GGUF.
- The only view is the model card's single 2048-pixel view. The upstream code
  also offers smaller views and tiles.
- Only PNG files were checked against PyTorch. The JPEG decoder was checked
  [against Pillow](deepseek-v4.md#image-input) separately. The model card's
  script applies EXIF orientation, which was not checked here. File inputs
  composite transparency onto white. Frames passed as
  `Attachments::image_frames` already lack an alpha channel.
- Requests accept one image and one turn. Session snapshots, the prompt cache,
  prompt lookup, speculative decoding, runtime interventions and typed
  decisions are unavailable, as for Unlimited-OCR-2.
- DeepSeek-OCR itself uses the same `model_type` and tensors. Its other
  prompts, tiles and post-processing remain unsupported.
