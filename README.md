# oxinfer

[![CI](https://github.com/KarpelesLab/oxinfer/actions/workflows/ci.yml/badge.svg)](https://github.com/KarpelesLab/oxinfer/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/oxinfer.svg)](https://crates.io/crates/oxinfer)
[![docs.rs](https://img.shields.io/docsrs/oxinfer)](https://docs.rs/oxinfer)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Local inference in pure Rust for language, vision, image, speech and embedding models: run
Hugging Face checkpoints (safetensors, GGUF, MLX) on the CPU of any machine, on Metal, CUDA and
Vulkan GPUs, or in a browser tab. The API and file formats may still change before 1.0.

## Get started

1. **Install it.** On macOS and Linux:

   ```sh
   curl -fsSL https://karpeleslab.github.io/oxinfer/install.sh | sh
   ```

   On Windows (PowerShell):

   ```powershell
   irm https://karpeleslab.github.io/oxinfer/install.ps1 | iex
   ```

   Or take an archive from the [latest release](https://github.com/KarpelesLab/oxinfer/releases/latest),
   or build it: `cargo build --release`.
2. **Run `oxinfer web`.** It opens `http://127.0.0.1:8080/` in your browser.
3. **Pick a model** from the catalog. It shows each model's size and whether it fits this
   machine, downloads it with live progress, and loads it. Then chat (with images), generate
   images, transcribe, synthesize speech or compare embeddings.

The same address serves an OpenAI-compatible API (`/v1`) and Anthropic's (`/v1/messages`). The
*Connect apps* page has ready-to-paste settings for opencode, Claude Code, Aider and the `openai`
SDKs. More in [docs/web.md](docs/web.md).

No install at all: **[try it in your browser](https://karpeleslab.github.io/oxinfer/)** (small
models run in the tab, with WebGPU when the browser has it).

## Quick start: the command line

```sh
cargo build --release          # or take a binary from the GitHub releases
./target/release/oxinfer --models                                   # what this machine can run, with estimated speeds
./target/release/oxinfer --model google/gemma-4-E4B-it -p "Explain RMSNorm in two sentences."
./target/release/oxinfer --model google/gemma-4-E4B-it --chat       # interactive, multi-turn
./target/release/oxinfer --model google/gemma-4-E4B-it --image photo.jpg -p "What is this?"
./target/release/oxinfer --model openai/whisper-small --transcribe talk.mp3
./target/release/oxinfer serve --model google/gemma-4-E4B-it        # OpenAI-compatible HTTP server
./target/release/oxinfer web                                        # the browser GUI, see above
```

A Hugging Face repo id is downloaded to the cache on first use; a local folder or GGUF file works
too. The device is chosen at run time (`--device auto`: a GPU when one starts, else the CPU).
[docs/cli.md](docs/cli.md) has the flags, the release binaries, `--update`, `--models` and
`oxinfer models list` / `rm` for the downloaded models; [docs/library.md](docs/library.md) the
Rust and C API.

## What it is

oxinfer runs chat and vision-language models (dense and mixture-of-experts, up to trillion-parameter
ones streamed from storage), image generation and editing, video, speech to text, text to speech
and embeddings; the full list, with what was checked for each, is in
[Supported models](docs/models.md). No BLAS, no ML framework: weights are read straight out of
the checkpoint files (safetensors, GGUF, MLX) and every operation (matmuls, attention, norms,
RoPE, sampling) is implemented here, with hand-written SIMD kernels (NEON, SME, AVX2, wasm
simd128) and its own thread pool. The CPU path runs everywhere; GPUs (Metal, CUDA, Vulkan, WebGPU
in the browser) are detected at run time, with nothing linked at build time.

Output is validated against the `transformers` float32 reference: on Gemma 4 E2B-it the
last-token logits agree to a max absolute difference of about 1e-4 and greedy decoding produces
identical tokens.

## Goals

1. **Run everything, everywhere.** Any model on any machine: a phone, a browser tab, a laptop with
   no GPU, a server. It may be slow, but it works. A missing accelerator, too little memory or an
   unusual platform should never be the reason a model cannot run. The CPU path is the reference
   and is always there; a 1 TB model on a machine with 1 GB of RAM and no GPU should still produce
   tokens, by reading the weights from storage as it goes (see
   [Streaming weights from flash](docs/streaming.md#streaming-weights-from-flash-models-larger-than-ram)), very slowly.
2. **Then make it fast.** Anything that improves speed on a given machine is in scope: a GPU
   when there is one (Metal, CUDA, Vulkan, WebGPU, detected at run time), the Neural Engine through Core
   ML, quantization, SIMD kernels per CPU (NEON, SDOT / i8mm, AVX2, wasm simd128), speculative
   decoding (MTP, drafters, prompt lookup), prompt caches restored from disk, prefetching and
   caching for weights that do not fit in memory. When
   something is missing, oxinfer falls back to a slower path rather than failing.

Correctness comes first in both: every model and every fast path is checked against the reference
implementation (the [verification](docs/verification.md#verifying-against-the-reference) section and the per-model
notes give the measured agreement), and a speed-up that changes the output must say so and stay
optional.

## Documentation

**Using it**

| | |
|---|---|
| [Command line](docs/cli.md) | building, flags, release binaries and self-update, `--models` |
| [Library use](docs/library.md) | the Rust and C API, features, use from other crates |
| [Supported models](docs/models.md) | every tested checkpoint with its size and measured agreement with the reference |
| [Getting weights](docs/weights.md) | Hugging Face downloads, the mirror, GGUF files, MLX checkpoints |
| [Temporary files](docs/files.md) | signed uploads, reusable media IDs and cluster downloads for agents and applications |
| [OpenAI-compatible server](docs/server.md) | chat, embeddings, images, audio; structured outputs, forced tool calls, log probabilities |
| [Background jobs and HTTPS callbacks](docs/server.md#https-job-callbacks) | Submit a video, media job or background Response, disconnect and receive an optionally signed notification when it finishes. |
| [MCP server](docs/mcp.md) | search the catalog by task, find downloaded models across the cluster and run inference from OpenCode, Claude Code or Codex |
| [Several machines](docs/cluster.md) | a cluster without a master (`--cluster`, `--join`: members authenticated from a shared secret, a measured map of their links, requests routed to the member that should run them, a model too large for one split between two), static peers (`--peer`), one model across two by hand (`split`), with the link's measurements |
| [Inference over homomorphic encryption](docs/fhe.md) | experimental and off by default (the `fhe` cargo feature, `oxinfer serve --fhe`): a documented protocol and a CKKS prototype where the client encrypts the request and decrypts the answer, and the server computes without seeing either; two tiny models, research code, not audited |
| [Web GUI on this machine](docs/web.md) | `oxinfer web`: the browser GUI with native models, the catalog, downloads, the model cache |
| [Tool calling](docs/tool-calling.md) | built-in and caller-defined tools |
| [Session snapshots and the prompt cache](docs/sessions.md) | save and restore conversation state on disk or in memory, share prompt prefixes between requests |
| [Embeddings and reranking](docs/embeddings.md) | dense, sparse and ColBERT vectors, including hybrid BGE-M3 document scoring |
| [Document reranking](docs/server.md#document-reranking) | Qwen3-Reranker scores and orders search results locally |
| [Typed decisions](docs/decisions.md) | JEV and GEV over text and images, Ajax Router for tool selection |
| [Clef-2](docs/clef.md) | Cloudflare's decision model: typed questions about a state (text, JSON, images) scored in one pass, the SystemOne API (`--systemone`, `POST /v1/systemone`) |
| [CellGemma](docs/cellgemma.md) | predicted gene expression responses to drugs, knockdowns and cytokines (`google/cellgemma-e4b` and its dataset decoders) |
| [Runtime interventions](docs/interventions.md) | neuron edits, steering, abliteration, SAE features, GLP vectors ([weightless](https://weightle.ss/)) |
| [Heretic](docs/heretic.md) | `oxinfer heretic`: an ablation with a weight per layer, found by search and kept as hooks or as a LoRA adapter (the method of Philipp Emanuel Weidmann's Heretic) |
| [LoRA adapters](docs/lora.md) | language model adapters in PEFT, MLX and llama.cpp GGUF formats, directional edits, runtime and merged weights |
| [Learning from outcomes](docs/learning.md) | `MODEL@PROFILE`: logged episodes, reported outcomes, a per-profile adapter on the loaded model |

**Text models**

| | |
|---|---|
| [Gemma 4 26B-A4B](docs/gemma-4-26b.md) | the mixture-of-experts Gemma 4 |
| [Qwen3.5 / Qwen3.8](docs/qwen.md) | dense and MoE Qwen (Qwen3 MoE: Qwen3-30B-A3B, 235B-A22B, Coder-30B-A3B), MTP and DSpark speculative decoding |
| [Ajax-9B](docs/qwen.md#ajax-9b) | PewDiePie’s Qwen3.5 agent model with automatic adapter loading, vision and tool calls in BF16, GGUF, MLX and GPTQ |
| [Mistral Large 4](docs/mistral-large-4.md) | 1T parameters streamed from storage, FP8 on the GPU |
| [Mistral 5 Nano and Flash](docs/mistral-5.md) | 95B and 422B MoE with recurrent blocks and a 1M context; the release's MXFP4 experts read in place, image input, its own MTP head |
| [DeepSeek V4 Flash, V4.1 Flash](docs/deepseek-v4.md) | 284B MoE as GGUF; V4.1 (748B with its engram tables, image input) streamed from a 231 GB IQ1_M, long prompts at 66-87 tok/s |
| [GLM-5.3 and GLM-5.3-Flash](docs/glm.md) | hyper-connections, KDA linear attention, MLA with the DSA indexer; text only |
| [ERNIE 5.5 Flash Base](docs/ernie.md) | 280B MoE base model (HCA and MLA-DSA attention); on tiny checkpoints only |
| [Kimi K3.1 Pro, Kimi K3](docs/kimi.md) | 2.8T MoE with linear and sparse attention, on tiny checkpoints only |
| [Amazon Ergo](docs/ergo.md) | 1.1T MoE with local and global attention, its 575 GB of MXFP4 experts read in place from disk; on tiny checkpoints only |
| [LongCat-2.5, LongCat-2.0, LongCat-Flash-Lite-Sparse](docs/longcat.md) | 1.6T MoE with sparse attention and a hashed n-gram embedding; the 69B sibling on its real weights, LongCat-2.5 on tiny checkpoints only |
| [Nemotron 3.5 Lightning, Nemotron-Labs Cascade 3 and Transcribe](docs/nemotron.md) | Mamba-2 / attention / MoE hybrid. Cascade 3 supports CPU streaming, Metal and CUDA decoding, with checks against NumPy. Transcribe is a 34B speech model. |
| [SkyCUA-27B](docs/skycua.md) | Review proposed GUI actions on a screenshot via the local SkyCUA runtime. Use the CLI, web UI, HTTP or MCP. |
| [Neutrino-2](docs/neutrino.md) | text chat through an optional local Fermion server, via CLI, HTTP or MCP |
| [Inkling-2 Small](docs/inkling.md) | 594B MoE with images (relative-bias attention, short convolutions, attention residual); the decoder on tiny checkpoints only |
| [MiniCPM-o 5.5](docs/minicpmo.md) | AtomicChat GGUF chat with local images, video frames and audio input |
| [MiniCPM5-15B-A2.5B](docs/minicpm.md) | 15B MoE (2.5B active) with gated attention, sigmoid-routed experts; bf16 and GGUF, CUDA decoding |
| [Raon-1 nano](docs/raon.md) | delta-rule linear attention and gated MLA on four residual streams, per-layer embeddings |
| [Ripple-65B Preview](docs/ripple.md) | dense 65B with sliding and full attention layers, gated attention, value residuals; run as NVFP4 |
| [Muse Glimmer 1.5 30B](docs/muse-glimmer.md) | dense 30B with images, sliding and global layers, gated attention. NVFP4, INT4, GGUF and bf16 each have a DFlash-2 drafter. The [mapped NVFP4 copy](docs/muse-glimmer.md#mapped-nvfp4) supports streamed CUDA decoding. |
| [Liquid LFM3 and LFM3-Omni](docs/lfm3.md) | conv and attention hybrid for small devices; Omni reads images and audio and answers in text or speech |
| [Qwen3.8-Flash-Next](docs/qwen-flash-next.md) | 125B MoE with an n-gram embedding table |
| [Qwen4](docs/qwen4.md) | Qwen4-35B-A3B uses Qwen3.8-Flash-Next's architecture. GGUF and [mixed-bit MLX](docs/qwen4.md#mlx-4bit) support images and MTP. Includes OpenUncensored and OBLITERATUS variants. |
| [Looped Qwen4](docs/looped-qwen4.md) | a loop adapter running Qwen4-35B-A3B's middle 16 layers 2 or 3 times per token (recurrent depth) |
| [LookAtMyQuant](docs/lookatmyquant.md) | LookAtMyQuant's packed Qwen4-35B-A3B, its 3.5 GB split, CPU, Metal and CUDA expert caches, router modes and iOS |
| [Unlimited-OCR-2](docs/ocr.md) | document OCR: page images to text with layout, block-sparse attention |
| [Unlimited-SVG](docs/unlimited-svg.md) | an image redrawn as SVG markup, on the same encoder and decoder |
| [IBM Granite 4 and TwIL-8B](docs/granite.md) | Granite 4.1 / 4.2 and their fine-tunes, safetensors and GGUF |
| [Image, video and audio input](docs/multimodal-input.md) | the vision and audio towers of Gemma 4 and Qwen, Qwen2.5-VL |

**Images and audio**

| | |
|---|---|
| [Stable Diffusion 1.x / 2.x / XL](docs/stable-diffusion.md) | image generation, editing, inpainting, InstructPix2Pix, fixed and [per-request LoRAs](docs/server.md#per-request-stable-diffusion-loras) |
| [Stable Diffusion 3 / 3.5](docs/sd3.md) | text to image, image to image |
| [FLUX.1](docs/flux.md) | Kontext editing, schnell / dev, Fill, Canny / Depth, Redux |
| [HunyuanWorld-1.0](docs/hunyuan-world.md) | Text or photo to a 360° panorama, scene and sky inpainting ([image API](docs/hunyuan-world.md#image-api)), layered GLB and colored PLY export, offline 3D viewer (`oxinfer world --viewer scene.html`) |
| [Chroma](docs/chroma.md) | Chroma1-HD text to image (a FLUX.1 [schnell] derivative with true guidance), GGUF transformers |
| [FLUX.2 [klein]](docs/flux2.md) | FLUX.2-klein-4B text to image in 4 steps and editing from reference images (Qwen3-4B conditioning); GGUF and single-file transformers |
| [SAM 3](docs/sam3.md) | find objects by text in a still image, export masks, boxes and transparent cutouts on CPU |
| [Kandinsky ImageSR 2.0](docs/kandinsky-sr.md) | super-resolution x2 / x4 and enhancement at x1 of an image, one transformer pass per 1024-pixel tile |
| [Qwen-Image, Qwen-Image-Edit and Qwen-Image-2.1](docs/qwen-image.md) | editing, text to image, ControlNet, layers, 2.1-Turbo and [Chatrlabs Omni v0.2](docs/qwen-image.md#chatrlabs-omni-v02) |
| [MOSS-Image and Kromoss](docs/moss-image.md) | text to image with Qwen3.5-9B conditioning; LoRA / LoKr, DMD turbo LoRAs, curated presets (`--preset kromoss-famegrid`) |
| [Nemotron-Labs-Image](docs/nemotron-image.md) | autoregressive text to image on a 30B-A3B Nemotron-H (visual tokens rendered by its ViT tokenizer); the float32 release and its GGUFs, Metal decoding |
| [MiniMax-H3 video](docs/video.md) | text to video, first / last frame to video, with the stereo soundtrack |
| [LTX-2.5](docs/ltx.md) | text / image / audio to video with a 48 kHz stereo soundtrack, retakes of a video's time window, text to audio: the distilled and guided (dev, HQ res2s) pipelines, upsamplers, duration head, LoRAs; whole transformer passes on Metal |
| [Joi C1-Avatar Turbo](docs/joi.md) | a talking portrait from speech and a motion prompt with Tencent’s local NVIDIA service |
| [LongCat-Video-Avatar](docs/longcat-avatar.md) | a character speaking a recording: image + audio + text to video, long videos, two speakers; curated presets (`--preset longcat-avatar-int8`) |
| [OmniGen2](docs/omnigen2.md), [BAGEL](docs/bagel.md), [Step1X-Edit](docs/step1x-edit.md), [Janus-Pro](docs/janus.md) | instruction editing, unified generation and understanding |
| [Whisper](docs/whisper.md) | speech to text |
| [Nemotron 3.5 Transcribe](docs/nemotron.md#speech-to-text-nemotron-35-transcribe) | speech to text and speech translation with a speech LM |
| [Cohere Transcribe 2](docs/cohere-transcribe.md) | speech to text in 14 languages with word timestamps |
| [Orpheus](docs/orpheus.md) | text to speech, batches, voice cloning, the SNAC codec |
| [ZONOS3-Small](docs/zonos.md#zonos3-small) | speech and sound generation, voice cloning, transcription, translation, captioning and audio chat on CPU |
| [ZONOS3-Mini](docs/zonos.md#zonos3-mini) | text to speech at 44.1 kHz in 43 languages, default voices, cloning from a clip |
| [Audio8 TTS](docs/audio8-tts.md) | text to speech at 44.1 kHz in 23 languages, cloning from a clip and its transcript, its codec |
| [Haru-4B](docs/haru.md) | full-duplex speech to speech at 24 kHz: a recording of the user in, what the model says meanwhile out |
| [Depth Pro 2](docs/depth.md) | metric depth of a photo or a video at full resolution, focal length estimation (`oxinfer depth`) |
| [GroovaMusic](docs/groovamusic.md) | local music research with the separately installed Producer runtime |
| [Voice Isolator](docs/voice-isolation.md) | 48 kHz voice isolation (denoising), offline and as a live stream with 63 ms latency (`oxinfer isolate`) |
| [Demucs](docs/demucs.md) | music source separation at 44.1 kHz: drums, bass, vocals and the rest of a song (guitar and piano too) with Hybrid Transformer Demucs (`oxinfer separate`, Audio → Separate, HTTP and MCP) |
| [OCRia-nano-1](docs/ocr-nano.md) | OCR of images on the CPU or the GPU (Metal) with LiteParse's 4M-parameter ONNX models (line detector, script router, Latin / CJK / right-to-left / world recognizers) on oxinfer's own ONNX interpreter, and LayoutNet with LiteParse's projection and table decoder: layout blocks, tables and Markdown (`oxinfer ocr`, `/v1/ocr`) |
| [Fish Audio Drama 3](docs/fish-drama.md) | text to speech at 44.1 kHz with a 35B MoE, several speakers per text, cloning from a clip and its transcript |

**Under the hood**

| | |
|---|---|
| [DFloat11](docs/dfloat11.md) | lossless BF16 checkpoints, parallel loading and automatic CUDA weight compression |
| [Performance](docs/performance.md) | measurements, GPU decoding, comparison with llama.cpp, quantization |
| [Extra tests](docs/extra-tests.md) | local checkpoints, generated media, CUDA rollback and the ignored test inventory |
| [Speculative decoding](docs/speculative-decoding.md) | drafters, MTP, multi-token passes, prompt lookup |
| [Streaming weights from flash](docs/streaming.md) | [choose a cache or split](docs/streaming.md#choosing-a-cache-or-split), run models larger than RAM, mix GPU and CPU decoding |
| [Platforms and accelerators](docs/platforms.md) | what runs where; CUDA, Vulkan |
| [WebAssembly and the browser](docs/wasm.md) | WASI, WebGPU |
| [Core ML / Apple Neural Engine](docs/coreml.md) | running and converting Core ML models |
| [How it works](docs/internals.md) | the layout of the code |
| [Verifying against the reference](docs/verification.md) | how outputs are compared with `transformers` and others |
| [Core ML model format](docs/coreml-format.md), [llama.cpp notes](docs/llama-modchip/README.md) | reference notes |

## Acknowledgements

<!-- memorial:p-e-w begin (the same block is in README.md and in docs/heretic.md) -->
### In memory of Philipp Emanuel Weidmann (p-e-w)

Philipp Emanuel Weidmann created [Heretic](https://github.com/p-e-w/heretic) and the method
implemented here. He archived the repository on 28 November 2026 with a
[farewell to its community](https://github.com/p-e-w/heretic/issues/601), and died shortly
afterwards. This implementation is dedicated to him, with thanks for the work and for the care
with which he left it to others.

> "In times like these, one should be proud to be labeled a heretic."
>
> Philipp Emanuel Weidmann, [28 November 2026](https://github.com/p-e-w/heretic/issues/601)

Rest in peace.
<!-- memorial:p-e-w end -->

`oxinfer heretic` implements the method of [Heretic](https://github.com/p-e-w/heretic) by
Philipp Emanuel Weidmann (p-e-w): directional ablation with a weight kernel over the layers,
found by a search that weighs the behaviour removed against the change to the model. Heretic is
licensed AGPL-3.0-or-later; oxinfer's implementation was written from the description of the
method and contains none of its code or data. The work Heretic builds on, as it credits it:
[Arditi et al. 2024](https://arxiv.org/abs/2406.11717) for directional ablation,
[Maxime Labonne](https://huggingface.co/blog/mlabonne/abliteration) for abliteration with
non-constant weights, and Jim Lai for
[projected abliteration](https://huggingface.co/blog/grimjim/projected-abliteration). See
[docs/heretic.md](docs/heretic.md).

## License

MIT, see [LICENSE](LICENSE). Model weights carry their own licenses.
