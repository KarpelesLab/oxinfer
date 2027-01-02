use anyhow::{Context, Result, bail};
use oxinfer::chat::{self, ChatFormat};
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use oxinfer::engine::save_quantized;
use oxinfer::engine::{load_tokenizer, resolve_auto_draft, resolve_file, resolve_model_for};

/// The browser build has no file system to write a checkpoint to.
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
fn save_quantized(
    _src: &std::path::Path,
    _out: &std::path::Path,
    _files: &oxinfer::safetensors::ModelFiles,
    _quant: oxinfer::model::Quant,
) -> anyhow::Result<()> {
    anyhow::bail!("--save-quantized is not available on wasm32-unknown-unknown")
}
use oxinfer::generate::{self, Flow, SpecStats, TextStream};
use oxinfer::model::{Model, Quant, Session};
use oxinfer::sampler::Sampler;
use oxinfer::spec_cost::DraftSource;
use oxinfer::tokenizer::Tokenizer;
use oxinfer::{config, drafter, platform, pool, prof, qwen, safetensors};
use std::io::{BufRead, Read, Write};
use std::path::PathBuf;
use std::time::Instant;

/// Large buffers on transparent huge pages where the system gives them to memory that asks
/// (Linux; `OXINFER_HUGE_PAGES=0` for off): a prompt pass allocates gigabytes anew at every
/// layer, and their first write was a fault per 4 kB.
#[cfg(target_os = "linux")]
#[global_allocator]
static ALLOC: oxinfer::huge_alloc::HugeAlloc = oxinfer::huge_alloc::HugeAlloc;

#[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
mod anemll_cli;
mod arktts_cli;
mod bagel_cli;
mod cellgemma_cli;
mod clef_cli;
#[cfg(feature = "server")]
mod cluster_cli;
mod demucs_cli;
mod depth_pro_cli;
#[cfg(all(feature = "fhe", feature = "server"))]
mod fhe_cli;
#[cfg(feature = "media")]
mod fish_cli;
mod flux2_cli;
mod flux_cli;
#[cfg(feature = "media")]
mod gigaam_cli;
#[cfg(feature = "media")]
mod haru_cli;
mod heretic_cli;
mod hunyuan_world_cli;
// SIGHUP restarts `serve` / `web` into the executable on disk.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
mod dfloat11_cli;
#[cfg(all(feature = "server", any(unix, target_os = "fullrust")))]
mod hup;
mod intervene_cli;
mod janus_cli;
mod kandinsky_sr_cli;
#[cfg(feature = "server")]
mod keys_cli;
mod lfm3_omni_cli;
mod longcat_avatar_cli;
mod lora_train_cli;
mod ltx_cli;
mod magi2_cli;
mod minimax_h3_cli;
mod minimax_h3_video_cli;
mod models_cli;
mod moss_image_cli;
mod music_cli;
mod nemotron_image_cli;
#[cfg(feature = "server")]
mod neutrino_cli;
mod ocria_cli;
mod omnigen2_cli;
mod qwen_image_cli;
mod sd3_cli;
#[cfg(feature = "server")]
mod server_cli;
mod split_cli;
mod step1x_cli;
#[cfg(feature = "media")]
mod tts_cli;
mod unlimited_ocr_cli;
mod voice_isolator_cli;
#[cfg(feature = "server")]
mod web_cli;
#[cfg(feature = "media")]
mod whisper_cli;
mod zonos_cli;

struct Args {
    #[cfg(feature = "server")]
    fermion_port: Option<std::num::NonZeroU16>,
    #[cfg(feature = "server")]
    joi_port: Option<std::num::NonZeroU16>,
    #[cfg(feature = "server")]
    skycua_port: Option<std::num::NonZeroU16>,
    #[cfg(feature = "hf")]
    joi_cache: Option<PathBuf>,
    model: PathBuf,
    prompt: Option<String>,
    system: Option<String>,
    no_system: bool,
    tools: bool,
    print_prompt: bool,
    think: bool,
    /// `--reasoning-effort`, and whether it was `none` (thinking off).
    reasoning_effort: Option<chat::ReasoningEffort>,
    reasoning_none: bool,
    /// `--latest-reminder`, `--task`, `--keep-reasoning` (DeepSeek V4 / V4.1).
    latest_reminder: Option<String>,
    task: Option<chat::Task>,
    keep_reasoning: bool,
    /// `--drop-reasoning` (Nemotron-Labs Cascade 3).
    drop_reasoning: bool,
    raw: bool,
    chat: bool,
    max_tokens: usize,
    temperature: f32,
    top_k: usize,
    top_k_set: Option<usize>,
    top_p: f32,
    seed: u64,
    threads: Option<usize>,
    qos: pool::Qos,
    efficiency_threads: usize,
    preload: bool,
    mmap: bool,
    quant: Quant,
    /// `--quant` was given (MAGI-2: its routed experts default to q4, not bf16).
    quant_given: bool,
    kv_cache: Option<oxinfer::inkling::KvCache>,
    profile: bool,
    dump_logits: Option<PathBuf>,
    /// `oxinfer doctor` / `--doctor`: the device against the CPU on the loaded model.
    doctor: bool,
    show_tokens: bool,
    prefill_chunk: Option<usize>,
    prompt_cut_min: Option<usize>,
    draft: Option<PathBuf>,
    no_draft: bool,
    draft_tokens: Option<usize>,
    draft_p_min: Option<f32>,
    draft_device: Option<bool>,
    draft_conf_min: Option<f32>,
    fast_verify: bool,
    /// `--fast-verify`: for every drafter, also those verified exactly by default
    /// (`oxinfer::spec_cost::fast_verify_for`).
    fast_verify_all: bool,
    fast_draft: bool,
    /// Prompt lookup: on/off (None: the default, `oxinfer::lookup::BY_DEFAULT`).
    lookup: Option<bool>,
    lookup_tokens: Option<usize>,
    lookup_min_match: Option<usize>,
    lookup_memory: bool,
    lookup_fixed: bool,
    /// Session persistence (runs the conversation through `oxinfer::engine::Engine`).
    prompt_cache: Option<String>,
    prompt_cache_gb: Option<f64>,
    save_session: Option<PathBuf>,
    load_session: Option<PathBuf>,
    mtp: bool,
    mtp_fixed: bool,
    mtp_from: Option<PathBuf>,
    mtp_cost: Option<bool>,
    stream: bool,
    /// `--no-stream`: never stream (an oversized Mistral Large 4 is then demand-paged).
    no_stream: bool,
    mmproj: oxinfer::pixtral::Mmproj,
    cache_budget_gb: Option<f64>,
    /// `--memory-limit-gb`: the app's memory limit (as iOS's; `EngineOptions::memory_limit`).
    memory_limit_gb: Option<f64>,
    resident_mb: Option<u64>,
    prefetch_mb: Option<u64>,
    resident_mode: oxinfer::stream::ResidentMode,
    flash_mbps: Option<f64>,
    stream_io: Option<oxinfer::stream::IoMethod>,
    stream_trace: bool,
    stream_threads: Option<usize>,
    expert_cache_mb: Option<u64>,
    expert_predict: bool,
    cold_start: bool,
    images: Vec<PathBuf>,
    segment: Option<oxinfer::sam3::Sam3Options>,
    cutout: bool,
    /// `-p` texts (`Some`) and `--image` files (`None`) in the order given.
    blocks: Vec<Option<String>>,
    audios: Vec<PathBuf>,
    caption_audio: bool,
    videos: Vec<PathBuf>,
    video: oxinfer::video::VideoOptions,
    dump_mm: Option<PathBuf>,
    max_soft_tokens: usize,
    pan_and_scan: bool,
    cache_dir: Option<PathBuf>,
    download_only: bool,
    /// `--verify`: check the model's cached files against the hub's hashes and exit.
    verify: bool,
    /// `--refetch`: `--verify`, and fetch the wrong files again.
    refetch: bool,
    save_quantized: Option<PathBuf>,
    // Image generation (diffusers folders).
    output: Option<PathBuf>,
    steps: Option<usize>,
    guidance: Option<f32>,
    negative: String,
    size: Option<(usize, usize)>,
    sampler: Option<String>,
    clip_skip: Option<usize>,
    hires_fix: Option<bool>,
    hires_scale: Option<f64>,
    hires_steps: Option<usize>,
    hires_strength: Option<f32>,
    /// Stable Diffusion: how the prompts are read (`--prompt-syntax`).
    prompt_syntax: Option<String>,
    original_size: Option<(usize, usize)>,
    crops_coords_top_left: Option<(usize, usize)>,
    target_size: Option<(usize, usize)>,
    negative_original_size: Option<(usize, usize)>,
    negative_crops_coords_top_left: Option<(usize, usize)>,
    negative_target_size: Option<(usize, usize)>,
    loras: Vec<oxinfer::sd::lora::LoraSpec>,
    /// Qwen4: a loop adapter (`--loop`, implied by the adapter repository's model reference),
    /// its depth and LoopCD-Hidden omega (see `oxinfer::qwen4_loop`).
    loop_adapter: Option<String>,
    loop_depth: Option<usize>,
    loop_cd: Option<f32>,
    /// LookAtMyQuant split checkpoints: `--router-mode stock|fast` and `--cold-cache-mb`
    /// (`oxinfer::lamq`).
    router_mode: Option<String>,
    cold_cache_mb: Option<usize>,
    gpu_cache_mb: Option<oxinfer::lamq::GpuCache>,
    /// Image editing: the input images (repeatable: Qwen-Image-Edit-2509 / 2511 take several;
    /// the others the first), a mask (white = repaint), strength, image guidance.
    init_images: Vec<PathBuf>,
    /// MiniMax-H3 (video): the frame count and the last keyframe.
    frames: Option<usize>,
    last_image: Option<PathBuf>,
    /// MiniMax-H3 `ref2va` (the release's Ref2VA/): the references in order (images, videos,
    /// audio clips), and the short edge image references are encoded at.
    refs: Vec<PathBuf>,
    ref_image_edge: Option<usize>,
    /// MiniMax-H3: the sigma shifts of the video and audio schedules.
    shift: Option<f32>,
    audio_shift: Option<f32>,
    /// MiniMax-H3: the audio VAE (a folder or ComfyUI's single file) instead of `audio_vae/`.
    audio_vae: Option<String>,
    decode_latents: Option<PathBuf>,
    encode_latents: Option<PathBuf>,
    /// MiniMax-H3: an H3 corrector file (Sulphur-3's `s3_corrector.safetensors`) and its
    /// settings by option name (`corrector_strength`, ...).
    h3_corrector: Option<String>,
    h3_corrector_opts: Vec<(String, String)>,
    /// MiniMax-H3: the GPU attention's operands (`half`, `split`, `f32`).
    h3_attention: Option<String>,
    /// MiniMax-H3: the GPU projections' inputs (`half`, `split`).
    h3_inputs: Option<String>,
    /// MiniMax-H3: the motion / structure guidance fields by name (`still_prompt`, ...).
    h3_guidance: Vec<(String, String)>,
    mask: Option<PathBuf>,
    strength: Option<f32>,
    image_guidance: Option<f32>,
    /// Qwen-Image: the transformer from a GGUF file or another folder.
    transformer: Option<PathBuf>,
    /// Qwen-Image: ControlNet and layer-decomposition flags.
    qwen_image: qwen_image_cli::Flags,
    device: platform::DevicePref,
    devices: bool,
    /// `--models`: what runs on this machine (`--all`: every variant; `--kind K`).
    models: bool,
    /// `--presets`: the curated presets (base, LoRAs, settings).
    presets: bool,
    models_all: bool,
    models_kind: Option<oxinfer::advisor::Kind>,
    models_can: Vec<oxinfer::advisor::Cap>,
    /// `--check-update` / `--update` (`--force`: reinstall the latest release).
    check_update: bool,
    update: bool,
    force: bool,
    embed: bool,
    rerank: Option<String>,
    rank_instruction: Option<String>,
    rank_weights: Option<oxinfer::rerank::RankWeights>,
    top_n: Option<usize>,
    prompt_name: Option<String>,
    similarity: bool,
    sparse: bool,
    colbert: bool,
    dim: Option<usize>,
    // ANEMLL Core ML models.
    coreml_units: Option<String>,
    coreml_prefill: Option<String>,
    // Typed decisions (Jev models).
    decide: Option<String>,
    state: Option<String>,
    question: Option<String>,
    options: Vec<String>,
    decide_json: Option<PathBuf>,
    decision_from: Option<String>,
    // Clef-2 (SystemOne requests).
    systemone: Option<PathBuf>,
    // Speech to text (Whisper models).
    transcribe: Option<PathBuf>,
    language: Option<String>,
    translate: bool,
    timestamps: bool,
    word_timestamps: bool,
    initial_prompt: Option<String>,
    prefix: Option<String>,
    transcript_mode: Option<String>,
    format: Option<String>,
    precision: Option<String>,
    fallback: bool,
    condition_on_prev: bool,
    /// Further `--transcribe` files, transcribed with the first as a batch.
    transcribe_more: Vec<PathBuf>,
    beam: Option<usize>,
    patience: Option<f32>,
    length_penalty: Option<f32>,
    best_of: Option<usize>,
    batch: Option<usize>,
    // Janus-Pro text-to-image.
    generate_image: Option<String>,
    num_images: usize,
    temp_given: bool,
    // Text to speech (Orpheus models).
    speak: Option<String>,
    voice: Option<String>,
    snac: Option<String>,
    speak_stream: bool,
    speak_json: Option<String>,
    speak_more: Vec<String>,
    speak_file: Option<PathBuf>,
    speak_split: bool,
    no_noise: bool,
    unconstrained: bool,
    decode_tokens: Option<PathBuf>,
    dump_pcm: Option<PathBuf>,
    ref_audio: Vec<PathBuf>,
    ref_text: Vec<String>,
    snac_encode: Option<PathBuf>,
    decode_codes: Option<PathBuf>,
    repetition_penalty: Option<f32>,
    min_p: f32,
    /// `--no-repeat-ngram N`: no N tokens twice in the context (0: off).
    no_repeat_ngram: usize,
    // Set explicitly (text to speech has its own defaults).
    temperature_set: Option<f32>,
    top_p_set: Option<f32>,
    max_tokens_set: Option<usize>,
    // Runtime interventions.
    iv: intervene_cli::IvArgs,
    // FLUX.1 / Kontext.
    flux: flux_cli::FluxArgs,
    world: hunyuan_world_cli::Flags,
    // FLUX.2.
    flux2: flux2_cli::Flux2Args,
    // Kandinsky ImageSR.
    ksr: kandinsky_sr_cli::KsrArgs,
    // CellGemma.
    cell: cellgemma_cli::CellArgs,
    moss: moss_image_cli::MossArgs,
    // Nemotron-Labs-Image.
    nemo_image: nemotron_image_cli::NemoImageArgs,
    // LongCat-Video-Avatar.
    avatar: longcat_avatar_cli::AvatarArgs,
    // LTX-2.5 and LTX-2.3.
    ltx: ltx_cli::LtxArgs,
    magi2: magi2_cli::Magi2Args,
    // Stable Diffusion 3 / 3.5.
    sd3: sd3_cli::Sd3Args,
    // BAGEL.
    bagel: bagel_cli::BagelArgs,
    // Unlimited-OCR (and Unlimited-SVG, which runs through the same command).
    ocr: unlimited_ocr_cli::OcrArgs,
}

fn usage() -> ! {
    eprintln!(
        "usage: oxinfer --model DIR|org/name [options]\n\
         \n\
         A HuggingFace repo id is fetched into the cache (~/.cache/oxinfer/hub or $OXINFER_CACHE)\n\
         on first use; downloads resume. Set HF_TOKEN for gated repos.\n\
         \n\
         options:\n\
         \x20 --prompt TEXT        single prompt (default: read from stdin)\n\
         \x20 --joi-cache DIR       build Tencent's local Qwen layer cache under JOI_MODEL_ROOT (hf feature)\n\
         \x20 dfloat11 --help      Pack, verify or unpack lossless BF16 checkpoints\n\
         \x20 music --help         GroovaMusic Producer with its local CUDA research runtime\n\
         \x20 --skycua-port PORT    propose a desktop action via local SkyCUA with --image SCREEN -p TASK (server feature)\n\
         \x20 --joi-port PORT       tencent/Joi-C1-Avatar via Tencent's local service (server feature)\n\
         \x20                       --init-image PORTRAIT [--audio SPEECH | --seconds S] [-p MOTION] -o FILE.mp4\n\
         \x20 --fermion-port PORT   Neutrino-2 via local fermion serve (requires the server feature)\n\
         \x20 --chat               interactive multi-turn chat\n\
         \x20 --system TEXT        system prompt (default: a short one with the local date and zone)\n\
         \x20 --no-system          no system prompt\n\
         \x20 --tools              let the model call built-in tools (date and time, calculator)\n\
         \x20 --print-prompt       print the formatted prompt and exit\n\
         \x20 --think              enable thinking mode\n\
         \x20 --reasoning-effort V with --think: how thoroughly to reason, for the models whose prompt\n\
         \x20                      says it (DeepSeek V4.1: 1-100, low, high (default) or max; DeepSeek\n\
         \x20                      V4: max); none turns thinking off\n\
         \x20 --latest-reminder TEXT  DeepSeek V4 / V4.1: a latest_reminder message (the date, the\n\
         \x20                      place...) after the system prompt\n\
         \x20 --task NAME          DeepSeek V4 / V4.1: the task the reply is for, whose token ends the\n\
         \x20                      prompt (action, query, authority, domain, title, read_url)\n\
         \x20 --keep-reasoning     DeepSeek V4 / V4.1, Nemotron-H: keep the reasoning of past replies in\n\
         \x20                      the prompt (DeepSeek drops it without tools, Nemotron-H but\n\
         \x20                      Cascade 3 that of the replies before the last user message)\n\
         \x20 --drop-reasoning     Nemotron-Labs Cascade 3: drop the reasoning of the replies before the\n\
         \x20                      last user message (its template's truncate_history_thinking)\n\
         \x20 --raw                no chat template (prompt is fed as-is, with <bos> for Gemma, <s> for Nemotron-H)\n\
         \x20 --max-tokens N       max new tokens (default 1024)\n\
         \x20 --temp F             temperature, 0 = greedy (default 0)\n\
         \x20 --top-k N            top-k (default 64)\n\
         \x20 --top-p F            top-p (default 0.95)\n\
         \x20 --min-p F            min-p: cut tokens less likely than F times the most likely (default 0)\n\
         \x20 --no-repeat-ngram N  no N tokens twice in the context, the prompt included (transformers'\n\
         \x20                      no_repeat_ngram_size; default 0: off)\n\
         \x20 --seed N             RNG seed\n\
         \x20 --threads N          worker threads (default: all cores)\n\
         \x20 --qos C              thread QoS on Apple platforms: interactive (default), initiated,\n\
         \x20                      utility, background (efficiency cores only)\n\
         \x20 --efficiency-threads N  of the threads, N at background QoS (efficiency cores)\n\
         \x20 --mmap               map weights from disk instead of copying into RAM\n\
         \x20 --quant bf16|q8|q4   weight precision for streamed matmuls (default bf16)\n\
         \x20 --kv-cache f32|f16|q8|auto  how the attention caches store keys and values: Inkling-2 (default auto: f16 on\n\
         \x20                      Metal, else f32), and Qwen / Llama / Gemma models (f32, f16 or q8: int8 with a\n\
         \x20                      half scale per 32 values, which also sets --gpu-kv q8 unless given; default f16\n\
         \x20                      where a GPU keeps half device copies, --gpu-kv, else f32)\n\
         \x20 --preload            with --mmap, touch all weight pages before starting\n\
         \x20 --profile            print operation timings and cold expert cache statistics\n\
         \x20 --prefill-chunk N    tokens per prefill chunk (default 512 on CPU, 1024 with a GPU backend)\n\
         \x20 --prompt-cut-min N   tokens a prompt has before its first cut (default 0: every cut)\n\
         \x20 --draft DIR          speculative decoding with a DSpark draft (Qwen, Gemma 4, Mistral Large 4,\n\
         \x20                      DeepSeek V4, Muse Glimmer's DFlash-2 drafters: a Hugging Face draft folder /\n\
         \x20                      repo id or a dflash GGUF; greedy\n\
         \x20                      and sampled, same output distribution; `auto`: the one beside the model or\n\
         \x20                      in the download cache, else the model's known draft fetched; see the\n\
         \x20                      README) or a Gemma 4 assistant (drafter) model (greedy only)\n\
         \x20 --no-draft           plain decoding: no DSpark draft (one beside the model or in the download\n\
         \x20                      cache is used by default where it measured faster) nor default MTP\n\
         \x20 --draft-tokens N     max draft tokens per round (default 6 with a drafter, each round the\n\
         \x20                      length, 0 to N, with the most expected tokens per second; 3 with --mtp,\n\
         \x20                      8 with --mtp --stream; DSpark: Mistral Large 4 / DeepSeek V4 3, Qwen /\n\
         \x20                      Gemma 4 the whole block)\n\
         \x20 --spec-draft-n-max N  the same as --draft-tokens\n\
         \x20 --spec-draft-p-min P  DSpark: cut a block before the first draft the draft model gives\n\
         \x20                      less than probability P (default 0.85 when the model streams, else 0)\n\
         \x20 --draft-device D     DSpark: auto (default: the GPU when there is one) | gpu | cpu, where the\n\
         \x20                      draft's matmuls run\n\
         \x20 --spec-draft-fixed   DSpark (Qwen, Gemma 4) and the Gemma 4 assistant: always draft and\n\
         \x20                      verify --draft-tokens (default: DSpark a draft or a plain step,\n\
         \x20                      whichever measures faster, and the most profitable part of each\n\
         \x20                      block verified, fixed when streaming; the assistant the length, 0\n\
         \x20                      included, with the most expected tokens per second)\n\
         \x20 --spec-draft-conf-min C  DSpark: cut a block before the first draft whose confidence-head\n\
         \x20                      estimate of being accepted is below C (default 0: off)\n\
         \x20 --exact-verify       DSpark / MTP / lookup: verify drafts with the one-token kernels, so\n\
         \x20                      greedy output is the plain greedy output token for token (default:\n\
         \x20                      a DSpark draft's rounds on the GPU's fast batched matrix kernels,\n\
         \x20                      whose logits differ from plain decoding in rounding; on Metal an\n\
         \x20                      MTP layer's rounds and prompt lookup's own are exact by default;\n\
         \x20                      --fast-verify asks for the fast kernels for every drafter)\n\
         \x20 --exact-draft        DSpark: run the draft on the exact kernels too (default: its GPU\n\
         \x20                      passes on the fast batched kernels, also with --exact-verify; the\n\
         \x20                      output is the same, the drafts differ in rounding only)\n\
         \x20 --prefill-gemm G    CPU prefill matmuls: auto (default: fast), exact (the same\n\
         \x20                      results as f32: sme with SME, else f32), sme (f32 on the SME\n\
         \x20                      tiles), hybrid (SME + int8x2\n\
         \x20                      at once), fast (SME + int8 at once: fastest, least precise), int8x2\n\
         \x20                      (int8 GEMM with a residual activation plane, close to f32),\n\
         \x20                      int8x3 (two residual planes: f32's precision), int8\n\
         \x20                      or f32 (NEON / AVX2 FMA GEMM); env OXINFER_PREFILL_GEMM\n\
         \x20                      (on CUDA, exact / f32 / int8x3 / int8x2 also select the precise\n\
         \x20                      prompt of routed Qwen4 and Gemma 4: see docs/qwen4.md)\n\
         \x20 --cpu-repack M       on (default) | off: on aarch64 without a GPU backend, interleave a\n\
         \x20                      GGUF model's Q8_0 / Q4_0 / Q4_K / Q6_K matrices four rows at a time\n\
         \x20                      in place at load (faster CPU decoding, same memory and results);\n\
         \x20                      env OXINFER_REPACK=0 for off\n\
         \x20 --cpu-q8k M          on (default) | off: CPU decoding of Q2_K / Q4_K / Q5_K matrices\n\
         \x20                      (aarch64; Q4_K / Q5_K on x86-64) with activations in super-blocks\n\
         \x20                      of 256 (llama.cpp's Q8_K, integer scales per 32) or f32 scales per\n\
         \x20                      32 (slower; results differ by rounding); env OXINFER_Q8K=0 for off\n\
         \x20 --lookup / --no-lookup  prompt-lookup drafting (default on): drafts copied from the\n\
         \x20                      conversation where its last tokens occurred before (quoting, editing,\n\
         \x20                      summarizing), verified like other drafts (exact); rounds without a\n\
         \x20                      match are plain steps. With DSpark / MTP, a long match replaces the\n\
         \x20                      draft model's round when it promises more\n\
         \x20 --lookup-tokens N    prompt lookup: most draft tokens per round (default 10, at most 14)\n\
         \x20 --lookup-min-match N prompt lookup: shortest context match giving a draft (default 2)\n\
         \x20 --no-lookup-memory   prompt lookup: no veto of drafts the model refuted in the same context\n\
         \x20 --lookup-fixed       prompt lookup: verify every match in full (default: cost-aware length)\n\
         \x20 --prompt-cache DIR   keep conversation snapshots (KV caches, recurrent states, tokens) in DIR\n\
         \x20                      (default auto: ~/.cache/oxinfer/prompt-cache; none disables) and restore\n\
         \x20                      the longest one the prompt starts with instead of recomputing it.\n\
         \x20                      In raw mode use a single text prompt. Interventions bypass the cache.\n\
         \x20 --prompt-cache-gb F  size cap of the prompt cache (default 20; least recently used go first)\n\
         \x20 --load-session FILE  start from a session saved with --save-session (same model and options)\n\
         \x20 --save-session FILE  save the session (KV caches, recurrent states, tokens) after the reply\n\
         \x20 --mtp                Qwen3.5/3.8, Mistral 5: speculative decoding with the checkpoint's\n\
         \x20                      multi-token prediction layer (greedy and sampled; same output\n\
         \x20                      distribution); the default for Qwen3.5-4B / 9B (--no-draft: plain\n\
         \x20                      decoding); a GGUF file without the layer takes its release's\n\
         \x20                      mtp-*.gguf sidecar\n\
         \x20 --mtp-fixed         with --mtp, always draft --draft-tokens (default: see --mtp-cost)\n\
         \x20 --mtp-from PATH      implies --mtp, taking the draft head from a second checkpoint,\n\
         \x20                      a GGUF sidecar or a standalone safetensors file\n\
         \x20 --mtp-cost           with --mtp, pick each round's draft length (0 to --draft-tokens) from\n\
         \x20                      measured round times and acceptance (default; --no-mtp-cost: grow\n\
         \x20                      after a fully accepted round, shrink after a fully rejected one)\n\
         \x20 --stream             stream mapped weights with read-ahead (models larger than RAM)\n\
         \x20                      Nemotron-H text runs streamed passes on the CPU\n\
         \x20 --cache-budget-gb F  with --stream, page cache the model may use: a resident set of\n\
         \x20                      F - prefetch stays cached, the other layers are dropped after use\n\
         \x20 --memory-limit-gb F  the memory the model may use, as an iOS app's limit (to try a phone's\n\
         \x20                      6-8 GB here): decides streaming, its budget and Inkling-2's GPU fit\n\
         \x20 --resident-mb N      with --stream, resident set size (instead of the budget's)\n\
         \x20 --prefetch-mb N      with --stream, read-ahead window (default 768)\n\
         \x20 --resident-mode M    cache (default) | lock (mlock) | copy (anonymous memory)\n\
         \x20 --flash-mbps N       with --stream, emulate storage reading N MB/s (or $OXINFER_FLASH_MBPS)\n\
         \x20 --stream-io M        advise (default on Apple) | pread | touch\n\
         \x20 --stream-trace       with --stream, one line of IO statistics per decoding step and per prefill\n\
         \x20 --stream-threads N   with --stream, reader threads (default 2; off Apple up to 16\n\
         \x20                      for the parts a pass waits for)\n\
         \x20 --stream-gpu on|off|auto  with --stream, decode on the GPU: resident layers stay wrapped,\n\
         \x20                      the others are wrapped per pass as they arrive (auto, the default: dense\n\
         \x20                      models on the GPU, MoE models measure both and keep the faster;\n\
         \x20                      DeepSeek V4.1: a whole token per GPU stream unless off)\n\
         \x20 --stream-predict N   with --stream-gpu (DeepSeek V4.1): while experts miss, read the experts the\n\
         \x20                      next N layers' routers predict with the misses (0 off, at most 4; default 2\n\
         \x20                      while the expert cache has room, none once it is full)\n\
         \x20 --expert-cache-mb N  with --stream, page cache kept for recently used MoE experts (which\n\
         \x20                      are read on demand; default: what the budget leaves)\n\
         \x20 --expert-predict     with --stream, read predicted experts ahead (Qwen MoE, Nemotron-H, Mistral Large 4)\n\
         \x20 --cold-start         with --stream, drop the model's pages from the page cache first (default:\n\
         \x20                      use what an earlier run left cached, within the budget)\n\
         \x20 --no-stream          never stream, not even a Mistral Large 4 or Mistral 5 checkpoint larger\n\
         \x20                      than 60% of RAM (streamed by default): it is then memory-mapped and\n\
         \x20                      demand-paged\n\
         \x20 --image FILE         attach an image (repeatable; PNG/JPEG/WebP/GIF/BMP via oxideav)\n\
         \n\
         SAM 3 instance segmentation (facebook/sam3, CPU):\n\
         \x20 --image FILE -p TEXT  find objects matching a short phrase and print JSON scores and boxes\n\
         \x20 -o FILE               write the combined PNG mask (with --cutout: RGBA cutout)\n\
         \x20 --segment-threshold F minimum object confidence (default 0.5)\n\
         \x20 --mask-threshold F    foreground probability cutoff (default 0.5)\n\
         \x20 --max-masks N         keep up to N detections (default 100)\n\
         \n\
         audio and video input:\n\
         \x20 --audio FILE         attach an audio clip (repeatable; WAV/MP3/FLAC/AAC/OGG via oxideav)\n\
         \x20 --video FILE|DIR     attach a video (repeatable; MP4/MOV/MKV/WebM/AVI with H.264, H.265,\n\
         \x20                      AV1, VP8, VP9, MPEG-4 or MJPEG via oxideav), or a directory of frames\n\
         \x20 --video-fps F        frames sampled per second (Qwen default 2; Gemma 4: uniform frames)\n\
         \x20 --video-frames N     most frames sampled (Qwen default 768; Gemma 4: the count, default 32)\n\
         \x20 --frames-fps F       frame rate of a directory of frames (default 24)\n\
         \x20 --max-soft-tokens N  image token budget: Gemma 4: 70, 140, 280 (default), 560 or 1120;\n\
         \x20                      Qwen: merged tokens of 32x32 pixels (default 16384)\n\
         \x20                      DeepSeek V4.1: positions of an image's span (default 1024)\n\
         \x20                      Muse Glimmer: tokens of 28x28 pixels (default and most 4096)\n\
         \x20 --pan-and-scan       Gemma 3: an elongated image goes in with 2 to 4 crops of it besides\n\
         \x20                      (the processor's do_pan_and_scan, off by default)\n\
         \x20                      MiniCPM-o: include up to 9 detail slices on large photos. Cap total image\n\
         \x20                      tokens per photo with --max-soft-tokens\n\
         \x20 --dump-mm PREFIX     write multimodal soft tokens / patches as f32 files (for reference checks)\n\
         \x20 --mmproj FILE|none   Mistral Large 4, Mistral 5, Qwen3.5-family (Qwen3.8-Flash-Next), DeepSeek V4.1,\n\
         \x20                      Muse Glimmer: the vision tower\n\
         \x20                      (llama.cpp mmproj GGUF, path or org/repo/file; default: the checkpoint's,\n\
         \x20                      or the mmproj*.gguf beside a GGUF model, which org/repo:QUANT\n\
         \x20                      fetches with it), or none (nothing fetched)\n\
         \x20 --lora FILE[:SCALE]  Qwen, Llama, Gemma, Inkling-2, DeepSeek V4 / V4.1: a LoRA adapter\n\
         \x20                      applied at run time (repeatable; scale 1): a PEFT folder (adapter_config.json +\n\
         \x20                      adapter_model.safetensors, or org/repo holding one) or a llama.cpp\n\
         \x20                      GGUF adapter (for a GGUF base of its architecture; org/repo/file.gguf),\n\
         \x20                      or an abliterated release's edit.safetensors (its file, folder or\n\
         \x20                      org/repo: the edit alone on the unedited model, any format)\n\
         \x20 --lora-merge         merge the LoRA updates into the weights at load (float weights: exact;\n\
         \x20                      quantized ones are re-quantized, GGUF blocks as Q8)\n\
         \x20 --loop DIR|REPO|none Qwen4: a loop adapter (recurrent depth over the middle layers; its\n\
         \x20                      ckpt_best.safetensors, a folder or org/repo holding it); --model\n\
         \x20                      sliderforthewin/Looped-Qwen4-35B-A3B[:QUANT] implies it (base: unsloth's\n\
         \x20                      GGUF, UD-Q4_K_M by default); none runs the base\n\
         \x20 --loop-depth N       passes over the loop's layers (default 3, the adapter's; 1 = the base)\n\
         \x20 --loop-cd OMEGA      LoopCD-Hidden: push the last pass away from the first (default 0: off)\n\
         \x20 --router-mode MODE   LookAtMyQuant split checkpoints: the experts' router set, one its manifest\n\
         \x20                      lists (3.5-10.6GB: stock, the default, or fast: fewer cold experts read)\n\
         \x20 --cold-cache-mb N    LookAtMyQuant split checkpoints: cache of cold experts (default 256)\n\
         \x20 --gpu-cache-mb N|all|auto   LookAtMyQuant GPU expert cache in MiB, preload all if they fit, or choose automatically\n\
         \x20 --cache-dir DIR      where fetched models are cached\n\
         \x20 --offline            with any command: ask no hub, repo ids load from the cache or fail\n\
         \x20                      (also HF_HUB_OFFLINE=1)\n\
         \x20 --download-only      fetch the model (and drafter) and exit\n\
         \x20 --verify             check the cached files of --model (org/repo, org/repo:QUANT or\n\
         \x20                      org/repo/FILE) against the hub's hashes and exit; fails when one\n\
         \x20                      is wrong, downloads and removes nothing\n\
         \x20 --refetch            --verify, and fetch the wrong files again\n\
         \x20 --save-quantized DIR write a checkpoint with the weights already quantized to --quant (loads\n\
         \x20                      zero-copy with no quantization pass; for browsers, mmap); Qwen keeps\n\
         \x20                      its vision tower (bf16), Gemma's towers are left out\n\
         \x20                      Glimmer NVFP4 saves mapped blocks and keeps its vision tower\n\
         \n\
         image generation (a diffusers folder: Stable Diffusion 1.x / 2.x, SD-Turbo, SDXL):\n\
         \x20 -o, --output FILE     PNG to write (default image.png)\n\
         \x20 --num-images N       1 to 10 images, seed + index (out-0.png, out-1.png, ... for a batch)\n\
         \x20 --steps N            denoising steps (default 1 for turbo models, else 25)\n\
         \x20 --guidance F         classifier-free guidance (default 0 for turbo, 5 for SDXL, else 7.5)\n\
         \x20 --negative TEXT      negative prompt (with guidance > 1)\n\
         \x20 --size WxH           image size, multiples of 64 (32 for SDXL; default the model's)\n\
         \x20 --original-size H,W  SDXL source size hint, height then width (default: output size)\n\
         \x20 --target-size H,W    SDXL target size hint (default: output size)\n\
         \x20 --crops-coords-top-left TOP,LEFT  SDXL crop offset hint (default: 0,0)\n\
         \x20                      Use --negative-original-size, --negative-target-size or\n\
         \x20                      --negative-crops-coords-top-left for the negative branch\n\
         \x20 --sampler NAME       euler or euler_a (default euler_a; SDXL: its scheduler's), or\n\
         \x20                      euler_trailing / euler_a_trailing (few-step LoRAs such as SDXL-Lightning)\n\
         \x20                      lcm for LCM-LoRA (default 4 steps, guidance 1)\n\
         \x20                      dpmpp_2m (DPMS), dpmpp_2m_karras, dpmpp_2m_sde_karras, unipc, ddim, kdpm2\n\
         \x20 --clip-skip N        SD 1.x CLIP layer from the end (1 final, 2 penultimate)\n\
         \x20 --hires-fix          SD 1.x text to image, then upscale and refine with the same seed\n\
         \x20 --hires-scale F      upscale factor (default 1.5, over 1 to 4, enables hires fix)\n\
         \x20 --hires-steps N      refinement schedule length (default 36, 1..200, enables hires fix)\n\
         \x20 --hires-strength F   fraction to denoise (default 0.5, over 0 to 1, enables hires fix)\n\
         \x20 --seed N             noise seed (default 42)\n\
         \x20 --prompt-syntax S    plain (default), compel (compel's weighting: word++, (phrase)1.3,\n\
         \x20                      (\"a\", \"b\").blend(0.7, 0.3), .and(); long prompts in 77-token chunks)\n\
         \x20                      or compel-truncate (compel's syntax, 77 tokens)\n\
         \x20 --lora FILE[:SCALE]  merge a LoRA (kohya or diffusers safetensors; repeatable; scale 1);\n\
         \x20                      FILE may be org/repo/file.safetensors on Hugging Face, or\n\
         \x20                      civitai:MODEL[@VERSION] / a civitai.com URL (CIVITAI_TOKEN)\n\
         \x20 --init-image FILE    edit this image (PNG/JPEG/WebP/...; --image works too): with an\n\
         \x20                      InstructPix2Pix model (timbrooks/instruct-pix2pix) the prompt is an\n\
         \x20                      instruction (\"make it snowy\"); otherwise image-to-image\n\
         \x20 --strength F         image-to-image / inpainting: how much is redrawn, 0..1 (default 0.8;\n\
         \x20                      inpainting 1)\n\
         \x20 --mask FILE          inpaint: white = repaint, black = keep (an inpainting model such as\n\
         \x20                      stable-diffusion-v1-5/stable-diffusion-inpainting, or any model)\n\
         \x20 --image-guidance F   InstructPix2Pix: how closely to follow the input image (default 1.5)\n\
         \n\
         Qwen-Image (Qwen/Qwen-Image-Edit-2511, -Edit-2509, -Edit, Qwen/Qwen-Image): image editing and\n\
         text to image (-o, --steps, --negative, --size, --seed, --lora as above):\n\
         \x20 --init-image FILE    image to edit (repeatable: Edit-2509 / 2511 combine several)\n\
         \x20 --guidance F         true CFG scale (default 4 with negative \" \"; 1 with a Lightning LoRA)\n\
         \x20 --steps N            default 40 (a Lightning LoRA: the steps in its name, 4 or 8)\n\
         \x20 --transformer FILE   the transformer from a GGUF file (e.g. unsloth/Qwen-Image-Edit-2511-GGUF)\n\
         \x20                      or a single safetensors file (FP8 scaled checkpoints)\n\
         \x20 --text-encoder SPEC  Qwen-Image-2.1 only, a Qwen3-VL GGUF file or org/repo:QUANT\n\
         \x20                      Edits use the matching mmproj*.gguf beside the encoder.\n\
         \x20 --strength F         with --init-image: start from the image, 0..1 of the schedule (Qwen-Image:\n\
         \x20                      image to image, default 0.6; edit models: default 1 with --mask)\n\
         \x20 --mask FILE          inpaint the white region of the (first) --init-image\n\
         \x20 --controlnet DIR     a ControlNet (InstantX/Qwen-Image-ControlNet-Union, -Inpainting) with\n\
         \x20 --control-image FILE its condition image (repeatable; with --mask: the image to inpaint),\n\
         \x20 --control-scale F    conditioning scale (default 1; repeatable, one per image),\n\
         \x20 --control-start F, --control-end F   the part of the steps it acts on (default 0 and 1)\n\
         \x20 --layers N           Qwen-Image-Layered: RGBA layers to decompose --init-image into (default 4;\n\
         \x20                      -p is a caption of the image, written by the text encoder without -p;\n\
         \x20                      -o out.png writes out_0.png ...)\n\
         \x20 --resolution N       Qwen-Image-Layered: 640 (default) or 1024\n\
         \x20 --quant q8|q4        transformer and text encoder precision; --mmap, --stream as above\n\
         \x20 --no-device-passes   run the transformer op by op instead of whole passes on the GPU\n\
         \n\
         LongCat-Video-Avatar (meituan-longcat/LongCat-Video-Avatar-1.6 or --preset longcat-avatar-int8;\n\
         see docs/longcat-avatar.md): a 25 fps video of a character speaking (-p, -o, --seed, --frames):\n\
         \x20 --audio FILE         the driving speech (twice: two speakers); --init-image FILE the character\n\
         \x20 --int8               the int8 transformer; --segments N clips chained into a long video\n\
         \x20 --hd                 the 720p buckets; --bbox Y0,X0,Y1,X1 (twice) the two speakers' regions\n\
         \x20 --mix-steps N, --mix-alpha F   DMD LoRA share of the first N of the 8 steps (default 4, 1)\n\
         \x20 --no-distill         the base model alone: --steps, --guidance, --audio-guidance (default 50, 4, 4)\n\
         \x20 --audio-mode para|add, --ref-index N, --mask-frames N, --avatar-base DIR\n\
         \n\
         LTX-2.5 (Lightricks/LTX-2.5, fetched from its public mirror comfyicu/LTX-2.5) and LTX-2.3\n\
         (Lightricks/LTX-2.3, -fp8, -nvfp4; its Gemma 3 text encoder from\n\
         Lightricks/gemma-3-12b-it-qat-q4_0-unquantized); a local folder or transformer file; see\n\
         docs/ltx.md: text / image to video with a 48 kHz stereo soundtrack (-p, -o, --size WxH\n\
         (multiples of 64; 96 with --upsampler x1.5; 32 with --one-stage), --seed, --lora as above):\n\
         \x20 --frames N           rounded down to 8 k + 1 (default: the duration head's prediction; 121)\n\
         \x20 --fps F              frame rate (default 24); --no-audio skips the soundtrack\n\
         \x20 --init-image FILE    the first frame (--strength F, default 1); --last-image FILE the last;\n\
         \x20                      --image FILE@FRAME[:S] a guide image at FRAME (repeatable)\n\
         \x20 --one-stage          the distilled schedule at the full size (no spatial upsampler)\n\
         \x20 --temporal-upscale   twice the frames and rate (DFR rounds: tiles between generated keyframes);\n\
         \x20                      --temporal-rounds 2: four times\n\
         \x20 --transformer int8|bf16|nvfp4|dev|dev-bf16|FILE   the transformer (default int8); LTX-2.3:\n\
         \x20                      distilled (1.1, bf16; default)|distilled-1.0|fp8|dev|dev-fp8|dev-nvfp4\n\
         \x20 --distilled-lora     the release's distilled LoRA on the dev transformer (its 2nd stage);\n\
         \x20                      LTX-2.3: --distilled-lora-version 1.0|1.1 (default 1.1)\n\
         \x20 --upsampler x2|x1.5|FILE   the spatial upsampler (x1.5: LTX-2.3's, the first stage at 2/3)\n\
         \x20 the dev transformer is guided (ti2vid: 30 Euler steps, CFG / STG / modality; one stage\n\
         \x20 without --distilled-lora): --steps N, --cfg F, --negative TEXT, --audio-cfg F, --stg F,\n\
         \x20 --audio-stg F, --stg-blocks L|all, --audio-stg-blocks L, --rescale F, --audio-rescale F,\n\
         \x20 --modality-scale F, --audio-modality-scale F, --skip-step N, --audio-skip-step N,\n\
         \x20 --guidance-mode auto|on|off (--no-guidance: off), --refine-audio (denoise audio in stage 2)\n\
         \x20 --image-crf N        H.264 CRF images are re-compressed at first (default 18; LTX-2.3 33; 0: off)\n\
         \x20 --enhance-prompt     rewrite the prompt first: Gemma 4 E2B-it (LTX-2.3: its Gemma 3 text\n\
         \x20                      encoder); --prompt-enhancer MODEL\n\
         \x20 --audio FILE         audio to video: the soundtrack (kept) the video is made for (length from it\n\
         \x20                      without --frames); --audio-start S, --audio-max-duration S\n\
         \x20 --video FILE --retake START:END   regenerate seconds START to END of the video (--keep-audio,\n\
         \x20                      --keep-video: that stream kept whole)\n\
         \x20 --audio-only         text to audio (-o FILE.wav)\n\
         \x20 --video-conditioning FILE[:S]   IC-LoRA (the in-context LoRA by --lora): a reference video\n\
         \x20                      (depth, pose, edges, ...; repeatable) in the first stage; --stage-2-ic-lora;\n\
         \x20                      --conditioning-attention-strength S, --conditioning-attention-mask FILE[:S]\n\
         \x20                      (a grayscale video); --audio FILE: stage 1's frozen audio (--no-refine-audio:\n\
         \x20                      kept in stage 2 too); --tile (--tile-height N, --tile-width N; default\n\
         \x20                      1024 x 1536): the transformer per window, both stages\n\
         \x20 --dubit FILE[:S]     DubIt (its IC-LoRA by --lora): dub a video with its soundtrack (its frames\n\
         \x20                      and rate; the prompt says the new line)\n\
         \x20 --hq                 the HQ pipeline: res2s sampler, 15 guided steps, distilled LoRA 0.25 / 0.5;\n\
         \x20                      --sampler euler|res2s, --distilled-lora-strengths A,B\n\
         \x20 --vae conv|diff|FILE the video decoder: convolutional (default) or the diffusion one (DiffVAE)
         \x20 --text-encoder FILE, --vae FILE, --audio-vae FILE, --upsampler FILE, --duration-head FILE\n\
         \x20 --sigmas a,b,..,0, --stage2-sigmas a,..,0, --eta F (ancestral noise; 1 LTX-2.5 distilled, else 0), --noise torch\n\
         \x20 --exact-attention    the GPU's video attention on float32 operands (else half)\n\
         \n\
         MAGI-2-preview (sand-ai/MAGI-2-preview or its folder; see docs/magi2.md): text or image to video with\n\
         a stereo soundtrack (-p, -o, --size WxH (multiples of 16, default 896x512), --steps (100),\n\
         --seed, --negative, --quant bf16|q8|q4 for the routed experts (default q4)):\n\
         \x20 --image FILE         image to video: the first frame's reference (--init-image works too;\n\
         \x20                      repeatable: <Figure 1>, <Figure 2>, ...)\n\
         \x20 --seconds S          clip length (default 10)\n\
         \x20 --refine WxH         the refiner to that size (1920x1088), --refiner-steps N (5)\n\
         \x20 --save-latents FILE  the final latents as safetensors\n\
         \n\
         MOSS-Image (lodestones/Kromoss, OpenMOSS-Team/MOSS-Image-*; see docs/moss-image.md): text to\n\
         image (-o, --steps, --guidance, --negative, --size, --seed, --lora as above):\n\
         \x20 --preset ID          a curated stack (--presets lists them): kromoss, kromoss-dmd2 (8 steps),\n\
         \x20                      kromoss-dmd, kromoss-famegrid; also as --model ID\n\
         \x20 --uncond-skip L      blocks left out of the negative branch (default 22; none: plain CFG)\n\
         \x20 --slg-layers L, --slg-scale F, --slg-start F, --slg-stop F   skip-layer guidance\n\
         \x20 --sampler euler|er_sde, --scheduler moss|simple|beta|beta57, --shift F (default 5)\n\
         \x20 --trigger WORD       put first in the prompt unless there; --lora-merge merges low-rank LoRAs\n\
         \x20 --noise torch        PyTorch's CPU noise for the seed (diffusers' and ComfyUI's initial latents)\n\
         \x20 --transformer SPEC, --text-encoder SPEC, --vae SPEC   parts from elsewhere (GGUF, ComfyUI file)\n\
         \x20 --moss KEY=VALUE     any MOSS-Image option or setting by name (gpu_pass=0: per-op GPU path,\n\
         \x20                      exact_attention=1, batch_guidance=0)\n\
         \n\
         MiniMax-H3 (MiniMaxAI/MiniMax-H3, or a single-file transformer of Comfy-Org/MiniMax-H3 with\n\
         --vae): text to video, first / last frame to video (-o, --size, --seed as above; see\n\
         docs/video.md):\n\
         \x20 --frames N           frames at 24 fps, rounded up to 17 n + 5 (default 124: 5.2 s)\n\
         \x20 --steps N            points of the sigma grid: N - 1 forwards (default 50; a turbo\n\
         \x20                      LoRA: the steps in its name plus one)\n\
         \x20 --lora FILE[:SCALE]  a LoRA on the transformer (the 4 / 8-step turbo LoRAs)\n\
         \x20 --shift F, --audio-shift F   sigma shifts (default 12 and 3; a turbo LoRA: 6 for its\n\
         \x20                      768p files)\n\
         \x20 --transformer FILE, --vae FILE, --text-encoder DIR|GGUF   a part from another place:\n\
         \x20                      ComfyUI files, taeh3.safetensors, Qwen3-VL-32B GGUF (text only)\n\
         \x20 --encode-latents FILE convert video or a frame folder to -o clip.h3lt with --model VAE\n\
         \x20                      --audio-vae keeps sound, --audio FILE replaces it. Requires media\n\
         \x20 --decode-latents FILE render saved MiniMax-H3 rows with --model VAE (full or TAEH3)\n\
         \x20                      and optional --audio-vae, with no transformer or prompt\n\
         \x20 --audio-vae DIR|FILE the audio VAE when the model folder has no audio_vae/ (a\n\
         \x20                      single-file --model): the release's folder or ComfyUI's fp32 file\n\
         \x20 --quant q8           the text encoder quantized at load\n\
         \x20 --corrector FILE     an H3 corrector on the video velocity (SulphurAI/Sulphur-3's\n\
         \x20                      s3_corrector.safetensors); --corrector-strength F (1),\n\
         \x20                      --corrector-budget F (0.5), --corrector-floor F (0.001),\n\
         \x20                      --corrector-start N (0), --corrector-end N (-1: the last step)\n\
         \x20 --attention MODE     the Metal transformer's attention operands: f32 (default), split\n\
         \x20                      (queries and keys as half pairs) or half (--device cpu: CPU)\n\
         \x20 --inputs MODE        the Metal transformer's projection inputs: half (default) or\n\
         \x20                      split (hi + lo half pairs: two GEMMs; the default with a --lora)\n\
         \x20 --still-prompt TEXT  motion guidance (Sulphur-3's ComfyUI pack): the prompt's scene\n\
         \x20                      with every motion frozen; --motion-scale F (1), --stg-scale F (1),\n\
         \x20                      --stg-layers 20,21,22 (blocks bypassed for the structure term),\n\
         \x20                      --guidance-until F (0.25 of the steps, from the first)\n\
         \x20 --init-image FILE    the first frame; --last-image FILE the last frame\n\
         \x20 --ref FILE           Ref2VA/: a reference, in the order the prompt names them (repeat;\n\
         \x20                      up to 9 images, 3 videos with their sound, 3 audio clips);\n\
         \x20                      --ref-image-edge N encodes images at a short edge of N (2048)\n\
         \x20 -o FILE              .avi (Motion JPEG and the 32 kHz stereo soundtrack as PCM), .webp\n\
         \x20                      (animated, lossless, slow) or .png (a PNG sequence FILE_0000.png\n\
         \x20                      ...), both with the soundtrack in FILE.wav\n\
         \n\
         OmniGen2 (OmniGen2/OmniGen2): image editing, in-context generation and text to image (-o,\n\
         --steps (default 50), --negative, --seed, --quant, --mmap as above):\n\
         \x20 --init-image FILE    image to edit (repeatable, up to 5: \"the cat from image 1 on the sofa\n\
         \x20                      of image 2\"); none: text to image\n\
         \x20 --guidance F         text guidance (default 5); --image-guidance F image guidance (default 2)\n\
         \x20 --size WxH           output size (default: the input image's, within 1024x1024; a single\n\
         \x20                      input image is resized to it); 1024x1024 without or with several images\n\
         \x20 --image FILE         without -o: ask the model's Qwen2.5-VL about the image (--prompt)\n\
         \x20 --scheduler S        euler (default) | dpmsolver++\n\
         \x20 --teacache F         TeaCache step cache with relative-L1 threshold F (e.g. 0.05); or\n\
         \x20 --taylorseer         TaylorSeer step cache (both skip transformer passes: a different image)\n\
         \x20 --sample-posterior   sample the VAE posterior of input images (default: its mean)\n\
         \n\
         Step1X-Edit (stepfun-ai/Step1X-Edit-v1p2, -v1p1-diffusers): image editing (-o, --negative,\n\
         --seed, --quant, --mmap, --stream as above):\n\
         \x20 --init-image FILE    image to edit (without: text to image)\n\
         \x20 --guidance F         true CFG scale (default 6, against the negative prompt, default \"\")\n\
         \x20 --steps N            default 28 (StepFun's examples use 50)\n\
         \x20 --size WxH           output size (default the input's), also the working area; the input is\n\
         \x20                      center-cropped to that aspect ratio (default: about 1024x1024)\n\
         \x20 --think              v1.2: the VL model rewrites the instruction from the image first\n\
         \x20 --sample-posterior   sample the VAE posterior of the input image (default: its mean)\n\
         \n\
         Janus-Pro (deepseek-ai/Janus-Pro-1B / -7B) and JanusFlow (deepseek-ai/JanusFlow-1.3B): text\n\
         to image, and questions about images:\n\
         \x20 --generate-image T   generate a 384x384 image of T (or --prompt T with -o FILE)\n\
         \x20 -o, --output FILE     PNG to write (default image.png; FILE-N.png for several images)\n\
         \x20 --cfg F              classifier-free guidance weight (default 5, JanusFlow 2; alias\n\
         \x20                      --guidance)\n\
         \x20 --temp F             Janus-Pro: image-token temperature (default 1; 0 = greedy)\n\
         \x20 --steps N            JanusFlow: Euler steps of the rectified flow (default 30)\n\
         \x20 --size WxH           resample the 384x384 image (the models' only size) to WxH\n\
         \x20 --num-images N       images generated together in one batch (default 1)\n\
         \x20 --seed N             sampling seed (default 42)\n\
         \x20 --image FILE         with --prompt: answer a question about the image (repeatable)\n\
         \x20 --chat               a conversation: more questions from standard input, one per line\n\
         \n\
         Nemotron-Labs-Image (nvidia/Nemotron-Labs-Image-30B-A3B and its GGUFs): text to image\n\
         \x20 --generate-image T   generate an image of T (or --prompt T with -o FILE)\n\
         \x20 --size WxH           multiples of 16 (default 1024x1024; also 1184x880, 1248x832, 880x1184)\n\
         \x20 --temp, --top-p, --top-k, --seed, --num-images N, --system TEXT   sampling (0.9, 1, 0, 42)\n\
         \x20 --image FILE         a source image the instruction refers to (repeatable)\n\
         \x20 --unconstrained      sample every token as the reference does (default: the header and row\n\
         \x20                      markers of the size asked for are written)\n\
         \x20 --image-tokenizer P  the ViT tokenizer folder or repo (default: NVIDIA's, fetched)\n\
         \x20 --nemo-image K=V     any option by name (vit_precision=f32, structure=free, ...)\n\
         \x20 --devices           list detected CPU features and GPUs, then exit\n\
         \x20 --doctor            with --model (also `oxinfer doctor --model M`): the GPU against the\n\
         \x20                     CPU on this model, position by position; a report to send when a\n\
         \x20                     model's text is wrong on a GPU\n\
         \x20 --version, -V        print the version, then exit
         \x20 --check-update       compare this binary with the latest GitHub release, then exit\n\
         \x20 --update             download the latest release's binary for this platform and replace this\n\
         \x20                      executable with it (--force: also when already up to date)\n\
         \x20 --auto-update        with any other command: first install the latest release if it is newer\n\
         \x20                      and this executable can be replaced (the next run uses it), else say that\n\
         \x20                      one is available; checked at most once an hour\n\
         \x20 --presets            list the curated presets (base, LoRAs, trigger, settings); --format json\n\
         \x20 --models             list the model catalog and local run estimates, including download size against\n\
         \x20                      the free disk space, memory against RAM and GPU memory, where each decodes\n\
         \x20                      and an estimated tokens/s (CPU kernels are timed for about a second);\n\
         \x20                      --all lists every precision; --kind chat|embedding|image|video|music|speech|tts|segmentation|computer-use,\n\
         \x20                      --can CAP[,CAP] (image-input, tools, image-edit, speech-to-text, ...: the\n\
         \x20                      CAN column) and --model TEXT filter; --device cpu ignores the GPU; --json\n\
         \x20 --device D           auto (default) | cpu | cuda | metal | vulkan\n\
         \x20 --gpu-decode M       on (default) | off: generate a whole token per GPU submission\n\
         \x20                      (Metal; Llama 3, Orpheus, Qwen3, Qwen3.5 / 3.8 dense; CUDA: also\n\
         \x20                      Inkling-2, whose prefill then runs whole on the GPU too)\n\
         \x20                      Vulkan: whole steps on eligible dense models on discrete GPUs and GB10\n\
         \x20                      (except short one-shot jobs), otherwise large decode matmuls. Set OXINFER_VULKAN_PLAN=0|1\n\
         \x20                      to disable or request whole steps (f32 or f16 cache).\n\
         \x20 --gpu-chain M        on (default) | off: greedy decoding chained on the device (the argmax and\n\
         \x20                      the next token's embedding on the GPU, the next pass queued before the\n\
         \x20                      host reads a token; the same tokens)\n\
         \x20 --gpu-kv T           f16 | f32 | q8: precision of the device copies of attention caches\n\
         \x20                      (Metal and CUDA default to f16, Vulkan to f32 with the session cache).\n\
         \x20                      Metal and CUDA also support q8 with a half scale per 32 values.\n\
         \x20 --gpu-expert-tiles M auto (default) | on | off: tiled copies of a GGUF checkpoint's routed\n\
         \x20                      experts for the GPU (faster MoE prefill; decoding reads them too, in\n\
         \x20                      the checkpoint's place: no extra memory; auto: GPUs with matrix units)\n\
         \x20 --gpu-defer-expert-release M  auto (default) | on | off: give the checkpoint's experts\n\
         \x20                      back once the tiled copies' plan is built (faster first prompt, a peak\n\
         \x20                      up to an eighth of RAM higher while it builds) or layer by layer (off);\n\
         \x20                      auto: deferred while a quarter of RAM stays free\n\
         \x20 --dump-logits FILE   write last-prompt-token logits (f32 LE) and exit\n\
         \n\
         ANEMLL Core ML models (a meta.yaml folder; macOS 15 / iOS 18, Apple Neural Engine):\n\
         \x20 --coreml-units U     ane (CPU + Neural Engine, default) | all | gpu (CPU + GPU) | cpu\n\
         \x20 --coreml-prefill M   auto (default: batch if meta.yaml allows it, else single; pad for\n\
         \x20                      tools/coreml_convert.py packages without recurrent state) | batch |\n\
         \x20                      pad (batch + padded last batch: fastest, not bit-exact) | single\n\
         \n\
         retrieval (Qwen3-Reranker or embedding model):\n\
         \x20 --rerank QUERY       rank one document per stdin line, or one -p document, as JSON\n\
         \x20 --rank-instruction S Qwen3-Reranker task (default web search)\n\
         \x20 --rank-weights D,S,C dense, sparse and ColBERT weights for embedding models (1,0,0)\n\
         \x20 --top-n N            number of ranked results to keep (default all)\n\
         embeddings (sentence-transformers models are detected; --embed forces it):\n\
         \x20 --embed              embed the prompt, or each stdin line: one JSON array per line\n\
         \x20 --prompt-name NAME   the model's prompt to prepend (e.g. query, document)\n\
         \x20 --dim N              N dimensions: truncate (Matryoshka) and renormalize, or stella's head of that size\n\
         \x20 --similarity         print the cosine similarity matrix instead\n\
         \x20 --sparse, --colbert  BGE-M3 lexical weights / multi-vector embeddings instead\n\
         \x20 --show-tokens        print token ids\n\
         \n\
         document OCR (baidu/Unlimited-OCR-2; detected from config.json):\n\
         \x20 --image FILE         a page (repeatable, in order; a page alone is also read as tiles)\n\
         \x20 -p TEXT              the instruction (default: Multi page parsing.)\n\
         \x20 --max-tokens N       max new tokens (default 8000 per page)\n\
         \x20 --no-repeat-ngram N  no n-gram of N generated tokens twice within the window (default off)\n\
         \x20 --ngram-window N     the last tokens that rule searches (default 100)\n\
         \x20 --max-page-tokens N  tokens of one page before the next is forced (default 20000)\n\
         \x20 --no-page-guard      do not hold the reply to as many pages as the prompt has\n\
         \n\
         image to SVG (baidu/Unlimited-SVG; detected from config.json):\n\
         \x20 --image FILE         the image to redraw (one)\n\
         \x20 -o, --output FILE    write the reply's <svg>...</svg> to FILE (the reply is printed either way)\n\
         \x20 -p TEXT              the prompt (default: <image> SVG:)\n\
         \x20 --max-tokens N       max new tokens (default 30000)\n\
         \x20 --temp T             sampling temperature (default 0: greedy)\n\
         \x20 --max-soft-tokens N  below a page's tokens with tiles: its global view only (273)\n\
         \n\
         typed decisions (Jev models: a bundle directory or repo id such as autotrust/JEV-9B, or any\n\
         base model with --decision-from):\n\
         \x20 --decide KIND        noul (yes/no), score (0-5) or choice; prints the distribution\n\
         \x20 --state TEXT         what the question is about (a JSON object is used as such)\n\
         \x20 --question TEXT      the question\n\
         \x20 --option TEXT        a choice option (repeatable, Jev 2-256, Ajax-Router 1-93)\n\
         \x20 --image FILE         an image placed before the state text (repeatable; Qwen3.5-family\n\
         \x20                      bases with their vision tower; --max-soft-tokens caps its tokens)\n\
         \x20 --decide-json FILE   /v1/decide requests (an object, an array or one object per line;\n\
         \x20                      - for stdin; images inline in the state); one JSON response per line\n\
         \x20 --decision-from S    the decision assets (adapter, head, configs) of bundle S, a directory\n\
         \x20                      or repo id (org/name/subdir for a subfolder, e.g. autotrust/JEV-9B/vl),\n\
         \x20                      on top of --model (fetches the small files only)\n\
         \x20                      With pewdsiepie/Ajax-Router, use ajax-think-router for 1-5 choices.\n\
         \n\
         decision models (Clef-2: Cloudflare/clef-2):\n\
         \x20 --systemone FILE     SystemOne /v1/systemone requests (an object, an array or one object\n\
         \x20                      per line; - for stdin); one JSON response per line, logits on stderr;\n\
         \x20                      --image / --video are added to every request\n\
         \n\
         speech to text (Whisper models: openai/whisper-*, distil-whisper/*, detected from config.json;\n\
         NVIDIA Nemotron 3.5 Transcribe with --transcribe: one segment per file, --initial-prompt is\n\
         the instruction given to the model, no timestamps, beam search or fallback; Cohere Transcribe 2\n\
         (CohereLabs/cohere-transcribe-2.0): 14 languages, one segment per 35 s chunk, word timestamps,\n\
         no translation, prompt, prefix, beam search or fallback):\n\
         \x20 --transcribe FILE    audio to transcribe (WAV/MP3/FLAC/AAC/OGG via oxideav; any length);\n\
         \x20                      repeat it for several files, decoded together (--batch N at a time,\n\
         \x20                      default 8) with the results each file gets alone\n\
         \x20 --language XX        spoken language (code or name; default: detected from the first 30 s)\n\
         \x20 --translate          translate to English instead of transcribing\n\
         \x20 --timestamps         print timed segments (always on past 30 s of audio)\n\
         \x20 --word-timestamps    also word-level times (cross-attention alignment)\n\
         \x20 --format F           text (default), json, srt or vtt; --json for json\n\
         \x20 --initial-prompt T   context text for the decoder (names, spelling, style)\n\
         \x20 --prefix T           text the transcript starts with\n\
         \x20 --transcript-mode M  Cohere Transcribe: verbatim (default: fillers and repetitions kept) or clean\n\
         \x20 --fallback           temperature fallback on repetitive or unlikely windows (openai defaults)\n\
         \x20 --condition-on-prev  feed each window the previous text\n\
         \x20 --beam N             beam search with N beams (openai-whisper's beam_size) at temperature 0;\n\
         \x20                      --patience P ends it after round(N * P) finished hypotheses (default 1),\n\
         \x20                      --length-penalty A ranks them by logprob / ((5 + length) / 6)^A\n\
         \x20 --best-of N          at temperatures above 0 (--temp, --fallback) keep the best of N samples\n\
         \x20 --precision P        weights: f32 (matches transformers token for token), f16, bf16 (default);\n\
         \x20                      --quant q8|q4 quantizes the decoder (--temp T samples at T)\n\
         \n\
         text to speech (Orpheus TTS: unsloth/orpheus-3b-0.1-ft or canopylabs/orpheus-3b-0.1-ft):\n\
         \x20 --speak TEXT         text to speak (- for stdin); -o FILE writes the WAV (default speech.wav)\n\
         \x20 --voice NAME         tara (default), leah, jess, leo, dan, mia, zac, zoe; \"\" for none\n\
         \x20 --speak-stream       decode audio while generating (sliding windows), report latency\n\
         \x20 --speak-file FILE    a batch: one utterance per line (- for stdin), generated together; so are\n\
         \x20                      several --speak. -o out.wav writes out-1.wav, out-2.wav, ...;\n\
         \x20                      --voice a,b,c gives utterance i the i-th voice (cycling)\n\
         \x20 --speak-split        split the text into sentences, generate them as a batch, join them in -o\n\
         \x20 --snac DIR           SNAC decoder (default hubertsiuzdak/snac_24khz); --precision f32|bf16\n\
         \x20 --repetition-penalty F  default 1.1 (also applies to text generation, default 1 there)\n\
         \x20 --temp, --top-p, --max-tokens, --seed  sampling (TTS defaults 0.6, 0.8, 1200)\n\
         \x20 --speak-json JSON    all speak options as a JSON object (see oxinfer::tts::SpeakOptions)\n\
         \x20 --no-noise           no SNAC noise; --unconstrained samples from the whole vocabulary\n\
         \x20 --decode-tokens FILE decode audio token ids (JSON array) to -o FILE (--model may be a SNAC dir)\n\
         \x20 --dump-pcm FILE      also write the samples as raw f32\n\
         \x20 --ref-audio FILE     voice cloning: a reference clip (WAV/MP3/FLAC/..., raw .f32 at 24 kHz),\n\
         \x20 --ref-text TEXT      with its transcript; repeatable (more pairs: a steadier voice). Best\n\
         \x20                      with the pretrained model (unsloth/orpheus-3b-0.1-pretrained)\n\
         \x20 --snac-encode FILE   (--model a SNAC dir) audio to codes, a JSON array per codebook (-o FILE)\n\
         \x20 --decode-codes FILE  (--model a SNAC dir) such codes back to a WAV (-o FILE)\n\
         \n\
         speech and audio chat (Zyphra/ZONOS3-Small, :Q4_0 by default or :Q8_0, CPU):\n\
         \x20 --speak TEXT         use --system to describe the voice, or --ref-audio FILE [--ref-text TEXT]\n\
         \x20                      for each speaker. --max-tokens counts frames (15/s). For sounds, use\n\
         \x20                      --speak CAPTION --speak-json '{{\"generate\":true}}'\n\
         \x20 --transcribe FILE    add --translate [--language TARGET] for translation (default English)\n\
         \x20 --caption-audio FILE describe a recording, optionally with -p QUESTION\n\
         \x20 -p QUESTION          ask a single question, optionally with --audio FILE\n\
         \n\
         text to speech (ZONOS3-Mini: Zyphra/ZONOS3-Mini, 44.1 kHz; see docs/zonos.md):\n\
         \x20 --speak, --speak-file, --speak-split, --speak-json, --dump-pcm as above\n\
         \x20 --voice NAME         a default voice (Savannah, Imogen, Rupert, ...), a speaker embedding or\n\
         \x20                      reference codes as .npy, \"\" for none; --ref-audio FILE.npy is the same\n\
         \x20 --snac NAME          the codec decoder: keep2 (default), full, or a zac GGUF file\n\
         \x20 --temp, --top-p, --repetition-penalty, --max-tokens, --seed  (defaults 0.75, 0.69, 2.4, 2000 rows)\n\
         \n\
         text to speech (Drama 3: fishaudio/drama-3, 44.1 kHz, 41.5 GB; see docs/fish-drama.md):\n\
         \x20 --speak, --speak-file, --speak-json, --dump-pcm, --mmap as above (long texts are cut into chunks)\n\
         \x20 --ref-audio FILE     voice cloning: a reference clip (or its codes as .npy) with --ref-text TEXT\n\
         \x20 --voice N            the speaker tag (0 to 15) of text without <|speaker:N|> tags\n\
         \x20 --temp, --top-p, --max-tokens, --seed  (defaults 0.7, 0.7, 600 frames per chunk; --temp 0: greedy)\n\n\
         text to speech (Audio8 TTS: Edge0/Audio8-TTS-Realistic-Air, 44.1 kHz; see docs/audio8-tts.md):\n\
         \x20 --speak, --speak-file, --speak-split, --speak-stream, --speak-json, --dump-pcm as above\n\
         \x20 --ref-audio FILE     voice cloning: a reference clip (or its codes as .npy) with\n\
         \x20 --ref-text TEXT      its exact transcript (default: FILE's .txt); without one the model picks a voice\n\
         \x20 --voice NAME         a clip of the model's voices/ folder (NAME.wav with NAME.txt)\n\
         \x20 --temp, --top-p, --max-tokens, --seed  (defaults 0.7, 0.9, 1024 frames; --temp 0 is greedy)\n\
         \n\
         speech to speech (Haru: higurashi-ai/Haru-4B, full duplex at 24 kHz; see docs/haru.md):\n\
         \x20 --audio FILE         a recording of the user, played to the model frame by frame;\n\
         \x20                      -o FILE is what the model says meanwhile (its text on stdout)\n\
         \x20 --system TEXT        the character card; --ref-audio FILE the voice the model speaks with\n\
         \x20 --guidance S         audio guidance (1 to 2, default 1.5); --temp, --top-k, --seed for the text\n\
         \x20                      (defaults 0.7, 25); --speak-json '{{\"speak_first\": true}}'"
    );
    eprintln!("\n{}", intervene_cli::USAGE);
    eprintln!("\n{}", flux_cli::USAGE);
    eprintln!("\n{}", hunyuan_world_cli::USAGE);
    eprintln!("\n{}", flux2_cli::USAGE);
    eprintln!("\n{}", kandinsky_sr_cli::USAGE);
    eprintln!("\n{}", cellgemma_cli::USAGE);
    eprintln!("{}", sd3_cli::USAGE);
    eprintln!("{}", bagel_cli::USAGE);
    #[cfg(feature = "server")]
    eprintln!("\n{}", web_cli::USAGE);
    std::process::exit(2)
}

fn sd_pair(key: &str, value: &str) -> Result<(usize, usize)> {
    let (first, second) = value
        .split_once(',')
        .with_context(|| format!("{key} expects two comma-separated pixel counts"))?;
    let pixel = |s: &str| {
        s.trim()
            .parse::<usize>()
            .with_context(|| format!("{key} expects nonnegative integer pixel counts"))
    };
    let pair = (pixel(first)?, pixel(second)?);
    if key.ends_with("size") && (pair.0 == 0 || pair.1 == 0) {
        bail!("{key} expects positive height,width");
    }
    Ok(pair)
}

fn parse_args() -> Result<Args> {
    let mut a = Args {
        model: PathBuf::new(),
        #[cfg(feature = "server")]
        fermion_port: None,
        #[cfg(feature = "server")]
        joi_port: None,
        #[cfg(feature = "server")]
        skycua_port: None,
        #[cfg(feature = "hf")]
        joi_cache: None,
        prompt: None,
        system: None,
        no_system: false,
        tools: false,
        print_prompt: false,
        think: false,
        reasoning_effort: None,
        reasoning_none: false,
        latest_reminder: None,
        task: None,
        keep_reasoning: false,
        drop_reasoning: false,
        raw: false,
        chat: false,
        max_tokens: 1024,
        temperature: 0.0,
        top_k: 64,
        top_k_set: None,
        top_p: 0.95,
        seed: 42,
        threads: None,
        qos: pool::Qos::UserInteractive,
        efficiency_threads: 0,
        preload: false,
        mmap: false,
        quant: Quant::Bf16,
        quant_given: false,
        kv_cache: None,
        profile: false,
        dump_logits: None,
        doctor: false,
        show_tokens: false,
        prefill_chunk: None,
        prompt_cut_min: None,
        draft: None,
        no_draft: false,
        draft_tokens: None,
        draft_p_min: None,
        draft_device: None,
        draft_conf_min: None,
        fast_verify: true,
        fast_verify_all: false,
        fast_draft: true,
        lookup: None,
        lookup_tokens: None,
        lookup_min_match: None,
        lookup_memory: true,
        lookup_fixed: false,
        prompt_cache: None,
        prompt_cache_gb: None,
        save_session: None,
        load_session: None,
        mtp: false,
        mtp_fixed: false,
        mtp_from: None,
        mtp_cost: None,
        stream: false,
        no_stream: false,
        mmproj: Default::default(),
        cache_budget_gb: None,
        memory_limit_gb: None,
        resident_mb: None,
        prefetch_mb: None,
        resident_mode: oxinfer::stream::ResidentMode::Cache,
        flash_mbps: None,
        stream_io: None,
        stream_trace: false,
        stream_threads: None,
        expert_cache_mb: None,
        expert_predict: false,
        cold_start: false,
        images: Vec::new(),
        segment: None,
        cutout: false,
        blocks: Vec::new(),
        audios: Vec::new(),
        caption_audio: false,
        videos: Vec::new(),
        video: Default::default(),
        dump_mm: None,
        max_soft_tokens: 0,
        pan_and_scan: false,
        cache_dir: None,
        download_only: false,
        verify: false,
        refetch: false,
        save_quantized: None,
        output: None,
        steps: None,
        guidance: None,
        negative: String::new(),
        init_images: Vec::new(),
        frames: None,
        last_image: None,
        refs: Vec::new(),
        ref_image_edge: None,
        shift: None,
        audio_shift: None,
        audio_vae: None,
        decode_latents: None,
        encode_latents: None,
        h3_corrector: None,
        h3_corrector_opts: Vec::new(),
        h3_attention: None,
        h3_inputs: None,
        h3_guidance: Vec::new(),
        transformer: None,
        qwen_image: Default::default(),
        size: None,
        sampler: None,
        clip_skip: None,
        hires_fix: None,
        hires_scale: None,
        hires_steps: None,
        hires_strength: None,
        prompt_syntax: None,
        original_size: None,
        crops_coords_top_left: None,
        target_size: None,
        negative_original_size: None,
        negative_crops_coords_top_left: None,
        negative_target_size: None,
        loras: Vec::new(),
        loop_adapter: None,
        loop_depth: None,
        loop_cd: None,
        router_mode: None,
        cold_cache_mb: None,
        gpu_cache_mb: None,
        mask: None,
        strength: None,
        image_guidance: None,
        device: platform::DevicePref::Auto,
        devices: false,
        models: false,
        presets: false,
        models_all: false,
        models_kind: None,
        models_can: Vec::new(),
        check_update: false,
        update: false,
        force: false,
        embed: false,
        rerank: None,
        rank_instruction: None,
        rank_weights: None,
        top_n: None,
        prompt_name: None,
        similarity: false,
        sparse: false,
        colbert: false,
        dim: None,
        coreml_units: None,
        coreml_prefill: None,
        decide: None,
        state: None,
        question: None,
        options: Vec::new(),
        decide_json: None,
        decision_from: None,
        systemone: None,
        transcribe: None,
        language: None,
        translate: false,
        timestamps: false,
        word_timestamps: false,
        initial_prompt: None,
        prefix: None,
        transcript_mode: None,
        format: None,
        precision: None,
        fallback: false,
        condition_on_prev: false,
        transcribe_more: Vec::new(),
        beam: None,
        patience: None,
        length_penalty: None,
        best_of: None,
        batch: None,
        generate_image: None,
        num_images: 1,
        temp_given: false,
        speak: None,
        voice: None,
        snac: None,
        speak_stream: false,
        speak_json: None,
        speak_more: Vec::new(),
        speak_file: None,
        speak_split: false,
        no_noise: false,
        unconstrained: false,
        decode_tokens: None,
        dump_pcm: None,
        ref_audio: Vec::new(),
        ref_text: Vec::new(),
        snac_encode: None,
        decode_codes: None,
        repetition_penalty: None,
        min_p: 0.0,
        no_repeat_ngram: 0,
        temperature_set: None,
        top_p_set: None,
        max_tokens_set: None,
        iv: Default::default(),
        flux: Default::default(),
        world: Default::default(),
        flux2: Default::default(),
        ksr: Default::default(),
        cell: Default::default(),
        moss: Default::default(),
        nemo_image: Default::default(),
        avatar: Default::default(),
        ltx: Default::default(),
        magi2: Default::default(),
        sd3: Default::default(),
        bagel: Default::default(),
        ocr: Default::default(),
    };
    let mut it = std::env::args().skip(1);
    let mut first = true;
    while let Some(k) = it.next() {
        let mut val = || it.next().with_context(|| format!("{k} needs a value"));
        // `oxinfer doctor --model M`: the subcommand's spelling of `--doctor`.
        if std::mem::take(&mut first) && matches!(k.as_str(), "doctor" | "world") {
            if k == "world" {
                a.world.command = true;
                a.model = oxinfer::hunyuan_world::REPO.into();
            } else {
                a.doctor = true;
            }
            continue;
        }
        match k.as_str() {
            "--model" | "-m" => a.model = PathBuf::from(val()?),
            "--prompt" | "-p" => {
                // Several: the text blocks of one message, in order with the images for the
                // formats that keep it ([`ordered_content`]), joined by a newline for the others.
                let v = val()?;
                a.prompt = Some(match a.prompt.take() {
                    Some(before) => format!("{before}\n{v}"),
                    None => v.clone(),
                });
                a.blocks.push(Some(v));
            }
            #[cfg(feature = "server")]
            "--joi-port" => a.joi_port = Some(val()?.parse().context("--joi-port needs a port from 1 to 65535")?),
            #[cfg(feature = "server")]
            "--skycua-port" => a.skycua_port = Some(val()?.parse().context("--skycua-port needs a port from 1 to 65535")?),
            #[cfg(feature = "server")]
            "--fermion-port" => a.fermion_port = Some(val()?.parse().context("--fermion-port needs a port from 1 to 65535")?),
            #[cfg(feature = "hf")]
            "--joi-cache" => a.joi_cache = Some(val()?.into()),
            "--system" => a.system = Some(val()?),
            "--no-system" => a.no_system = true,
            "--tools" => a.tools = true,
            "--print-prompt" => a.print_prompt = true,
            "--think" => a.think = true,
            "--reasoning-effort" => {
                let v = val()?;
                a.reasoning_none = chat::ReasoningEffort::is_none(&v);
                a.reasoning_effort = Some(v.parse().map_err(|e: String| anyhow::anyhow!("--reasoning-effort: {e}"))?);
            }
            "--latest-reminder" => a.latest_reminder = Some(val()?),
            "--task" => a.task = Some(val()?.parse().map_err(|e: String| anyhow::anyhow!("--task: {e}"))?),
            "--keep-reasoning" => a.keep_reasoning = true,
            "--drop-reasoning" => a.drop_reasoning = true,
            "--raw" => a.raw = true,
            "--chat" => a.chat = true,
            "--max-tokens" | "-n" => {
                a.max_tokens = val()?.parse()?;
                a.max_tokens_set = Some(a.max_tokens);
            }
            "--temp" | "-t" => {
                a.temperature = val()?.parse()?;
                a.temp_given = true;
                a.temperature_set = Some(a.temperature);
            }
            "--top-k" => {
                a.top_k = val()?.parse()?;
                a.top_k_set = Some(a.top_k);
            }
            "--top-p" => {
                a.top_p = val()?.parse()?;
                a.top_p_set = Some(a.top_p);
            }
            "--seed" => {
                a.seed = val()?.parse()?;
                a.world.seed_set = true;
            }
            "--threads" | "-j" => a.threads = Some(val()?.parse()?),
            "--qos" => {
                a.qos = match val()?.as_str() {
                    "interactive" => pool::Qos::UserInteractive,
                    "initiated" => pool::Qos::UserInitiated,
                    "utility" => pool::Qos::Utility,
                    "background" => pool::Qos::Background,
                    q => bail!("--qos: unknown class {q} (interactive, initiated, utility, background)"),
                }
            }
            "--efficiency-threads" => a.efficiency_threads = val()?.parse()?,
            "--preload" => a.preload = true,
            "--mmap" => a.mmap = true,
            "--quant" => {
                a.quant_given = true;
                a.quant = match val()?.as_str() {
                    "bf16" => Quant::Bf16,
                    "q8" | "int8" => Quant::Q8,
                    "q4" | "q4_0" => Quant::Q4,
                    other => bail!("unknown quantization {other} (use bf16, q8 or q4)"),
                }
            }
            "--kv-cache" => a.kv_cache = oxinfer::inkling::KvCache::parse_opt(&val()?)?,
            "--profile" => a.profile = true,
            "--prefill-chunk" => a.prefill_chunk = Some(val()?.parse()?),
            "--prompt-cut-min" => a.prompt_cut_min = Some(val()?.parse()?),
            "--draft" => a.draft = Some(PathBuf::from(val()?)),
            "--draft-tokens" | "--spec-draft-n-max" => a.draft_tokens = Some(val()?.parse()?),
            "--no-draft" => a.no_draft = true,
            "--spec-draft-p-min" | "--draft-p-min" => a.draft_p_min = Some(val()?.parse()?),
            "--spec-draft-conf-min" | "--draft-conf-min" => a.draft_conf_min = Some(val()?.parse()?),
            "--spec-draft-fixed" => a.mtp_fixed = true,
            "--fast-verify" => (a.fast_verify, a.fast_verify_all) = (true, true),
            "--exact-verify" => (a.fast_verify, a.fast_verify_all) = (false, false),
            "--exact-draft" => a.fast_draft = false,
            "--fast-draft" => a.fast_draft = true,
            "--prefill-gemm" => oxinfer::kernels::set_prefill_gemm(val()?.parse()?),
            "--cpu-repack" => {
                let v = val()?;
                oxinfer::ggml::set_repack(match v.as_str() {
                    "on" | "1" => Some(true),
                    "off" | "0" => Some(false),
                    "auto" => None,
                    _ => bail!("--cpu-repack expects on|off|auto, got {v}"),
                })
            }
            "--cpu-q8k" => {
                let v = val()?;
                oxinfer::quant::set_act_q8k(match v.as_str() {
                    "on" | "1" => Some(true),
                    "off" | "0" => Some(false),
                    "auto" => None,
                    _ => bail!("--cpu-q8k expects on|off|auto, got {v}"),
                })
            }
            "--lookup" => a.lookup = Some(true),
            "--no-lookup" => a.lookup = Some(false),
            "--lookup-tokens" => a.lookup_tokens = Some(val()?.parse()?),
            "--lookup-min-match" => a.lookup_min_match = Some(val()?.parse()?),
            "--no-lookup-memory" => a.lookup_memory = false,
            "--lookup-fixed" => a.lookup_fixed = true,
            "--prompt-cache" => a.prompt_cache = Some(val()?),
            "--prompt-cache-gb" => a.prompt_cache_gb = Some(val()?.parse()?),
            "--save-session" => a.save_session = Some(PathBuf::from(val()?)),
            "--load-session" => a.load_session = Some(PathBuf::from(val()?)),
            "--draft-device" => {
                a.draft_device = match val()?.as_str() {
                    "auto" => None,
                    "gpu" => Some(true),
                    "cpu" => Some(false),
                    v => bail!("--draft-device: expected auto, gpu or cpu, got {v:?}"),
                }
            }
            "--mtp" => a.mtp = true,
            "--mtp-fixed" => a.mtp_fixed = true,
            "--mtp-from" => {
                a.mtp_from = Some(PathBuf::from(val()?));
                a.mtp = true;
            }
            "--mtp-cost" => a.mtp_cost = Some(true),
            "--no-mtp-cost" => a.mtp_cost = Some(false),
            "--stream" => {
                a.stream = true;
                a.no_stream = false;
                a.mmap = true;
            }
            "--no-stream" => {
                a.no_stream = true;
                a.stream = false;
            }
            "--mmproj" => a.mmproj = oxinfer::pixtral::Mmproj::parse(&val()?),
            "--cache-budget-gb" => a.cache_budget_gb = Some(val()?.parse()?),
            "--memory-limit-gb" => a.memory_limit_gb = Some(val()?.parse::<f64>()?).filter(|g| *g > 0.0),
            "--resident-mb" => a.resident_mb = Some(val()?.parse()?),
            "--prefetch-mb" => a.prefetch_mb = Some(val()?.parse()?),
            "--resident-mode" => {
                use oxinfer::stream::ResidentMode;
                a.resident_mode = match val()?.as_str() {
                    "cache" => ResidentMode::Cache,
                    "lock" => ResidentMode::Lock,
                    "copy" => ResidentMode::Copy,
                    other => bail!("unknown resident mode {other} (cache, lock or copy)"),
                }
            }
            "--flash-mbps" => a.flash_mbps = Some(val()?.parse()?),
            "--stream-io" => {
                use oxinfer::stream::IoMethod;
                a.stream_io = Some(match val()?.as_str() {
                    "advise" => IoMethod::Advise,
                    "pread" => IoMethod::Pread,
                    "touch" => IoMethod::Touch,
                    other => bail!("unknown streaming IO {other} (advise, pread or touch)"),
                })
            }
            "--stream-trace" => a.stream_trace = true,
            "--stream-threads" => a.stream_threads = Some(val()?.parse()?),
            "--expert-cache-mb" => a.expert_cache_mb = Some(val()?.parse()?),
            "--expert-predict" => a.expert_predict = true,
            "--cold-start" => a.cold_start = true,
            "--segment-threshold" => a.segment.get_or_insert_with(Default::default).threshold = val()?.parse()?,
            "--mask-threshold" => a.segment.get_or_insert_with(Default::default).mask_threshold = val()?.parse()?,
            "--max-masks" => a.segment.get_or_insert_with(Default::default).max_masks = val()?.parse()?,
            "--cutout" => a.cutout = true,
            "--image" => {
                a.images.push(PathBuf::from(val()?));
                a.blocks.push(None);
            }
            "--audio" => a.audios.push(PathBuf::from(val()?)),
            "--caption-audio" => {
                a.caption_audio = true;
                a.audios.push(PathBuf::from(val()?));
            }
            "--video" => a.videos.push(PathBuf::from(val()?)),
            "--video-fps" => a.video.fps = Some(val()?.parse()?),
            "--video-frames" => a.video.max_frames = Some(val()?.parse()?),
            "--frames-fps" => a.video.frames_fps = Some(val()?.parse()?),
            "--dump-mm" => a.dump_mm = Some(PathBuf::from(val()?)),
            "--max-soft-tokens" => a.max_soft_tokens = val()?.parse()?,
            "--pan-and-scan" => a.pan_and_scan = true,
            "--cache-dir" => a.cache_dir = Some(PathBuf::from(val()?)),
            "--download-only" => a.download_only = true,
            "--verify" => a.verify = true,
            "--refetch" => a.refetch = true,
            "--save-quantized" => {
                a.save_quantized = Some(PathBuf::from(val()?));
                a.mmap = true;
            }
            "--devices" => a.devices = true,
            "--doctor" => a.doctor = true,
            "--models" => a.models = true,
            "--presets" => a.presets = true,
            "--check-update" => a.check_update = true,
            // Handled in `main`, before the arguments are read.
            "--auto-update" | "--offline" => {}
            "--update" => a.update = true,
            "--force" => a.force = true,
            "--all" => a.models_all = true,
            "--can" => {
                for v in val()?.split(',') {
                    a.models_can.push(oxinfer::advisor::Cap::parse(v).with_context(|| {
                        let all: Vec<&str> = oxinfer::advisor::Cap::ALL.iter().map(|c| c.as_str()).collect();
                        format!("unknown capability {v} (one of {})", all.join(", "))
                    })?);
                }
            }
            "--kind" => {
                let v = val()?;
                a.models_kind = Some(oxinfer::advisor::Kind::parse(&v).with_context(|| {
                    format!("unknown kind {v} (chat|embedding|image|video|speech|tts|audio|music|depth|segmentation|ocr|computer-use)")
                })?);
            }
            "--output" | "-o" => a.output = Some(PathBuf::from(val()?)),
            "--steps" => a.steps = Some(val()?.parse()?),
            "--guidance" | "--cfg" => a.guidance = Some(val()?.parse()?),
            "--generate-image" => a.generate_image = Some(val()?),
            "--num-images" => a.num_images = val()?.parse()?,
            "--negative" => a.negative = val()?,
            "--sampler" => a.sampler = Some(val()?),
            "--clip-skip" => a.clip_skip = Some(val()?.parse()?),
            "--hires-fix" => a.hires_fix = Some(true),
            "--hires-scale" => a.hires_scale = Some(val()?.parse()?),
            "--hires-steps" => a.hires_steps = Some(val()?.parse()?),
            "--hires-strength" => a.hires_strength = Some(val()?.parse()?),
            "--prompt-syntax" => a.prompt_syntax = Some(val()?),
            "--original-size" => a.original_size = Some(sd_pair(&k, &val()?)?),
            "--crops-coords-top-left" => a.crops_coords_top_left = Some(sd_pair(&k, &val()?)?),
            "--target-size" => a.target_size = Some(sd_pair(&k, &val()?)?),
            "--negative-original-size" => a.negative_original_size = Some(sd_pair(&k, &val()?)?),
            "--negative-crops-coords-top-left" => a.negative_crops_coords_top_left = Some(sd_pair(&k, &val()?)?),
            "--negative-target-size" => a.negative_target_size = Some(sd_pair(&k, &val()?)?),
            "--lora" => a.loras.push(oxinfer::sd::lora::LoraSpec::parse(&val()?)?),
            "--loop" => a.loop_adapter = Some(val()?),
            "--loop-depth" => a.loop_depth = Some(val()?.parse().context("--loop-depth: a number of passes")?),
            "--loop-cd" => a.loop_cd = Some(val()?.parse().context("--loop-cd: a number")?),
            "--router-mode" => a.router_mode = Some(val()?),
            "--gpu-cache-mb" => a.gpu_cache_mb = Some(val()?.parse()?),
            "--cold-cache-mb" => a.cold_cache_mb = Some(val()?.parse().context("--cold-cache-mb: a number")?),
            "--init-image" => a.init_images.push(PathBuf::from(val()?)),
            "--frames" => a.frames = Some(val()?.parse()?),
            "--last-image" => a.last_image = Some(PathBuf::from(val()?)),
            "--ref" => a.refs.push(PathBuf::from(val()?)),
            "--ref-image-edge" => a.ref_image_edge = Some(val()?.parse()?),
            "--shift" => a.shift = Some(val()?.parse()?),
            "--audio-shift" => a.audio_shift = Some(val()?.parse()?),
            "--decode-latents" => a.decode_latents = Some(PathBuf::from(val()?)),
            "--encode-latents" => a.encode_latents = Some(PathBuf::from(val()?)),
            "--audio-vae" => a.audio_vae = Some(val()?),
            "--corrector" => a.h3_corrector = Some(val()?),
            "--attention" => a.h3_attention = Some(val()?),
            "--inputs" => a.h3_inputs = Some(val()?),
            f @ ("--corrector-strength" | "--corrector-budget" | "--corrector-floor" | "--corrector-start" | "--corrector-end") => {
                a.h3_corrector_opts.push((f[2..].replace('-', "_"), val()?))
            }
            f @ ("--still-prompt" | "--motion-scale" | "--stg-scale" | "--stg-layers" | "--guidance-until") => {
                a.h3_guidance.push((f[2..].replace('-', "_"), val()?))
            }
            "--mask" => a.mask = Some(PathBuf::from(val()?)),
            "--strength" => a.strength = Some(val()?.parse()?),
            "--image-guidance" => a.image_guidance = Some(val()?.parse()?),
            "--transformer" => a.transformer = Some(PathBuf::from(val()?)),
            // FLUX (Canny / Depth) and Qwen-Image (ControlNet) both take control images.
            "--control-image" => {
                let v = val()?;
                a.flux.control_image = Some(PathBuf::from(&v));
                a.qwen_image.set(&k, &v)?
            }
            "--controlnet" | "--control-scale" | "--control-start" | "--control-end" | "--layers" | "--resolution" => {
                a.qwen_image.set(&k, &val()?)?
            }
            "--size" => {
                let v = val()?;
                let (w, h) = v
                    .split_once(['x', 'X'])
                    .with_context(|| format!("--size expects WIDTHxHEIGHT, got {v}"))?;
                a.size = Some((w.parse()?, h.parse()?));
            }
            "--stream-predict" => {
                let v = val()?;
                let n: usize = v.parse().map_err(|_| anyhow::anyhow!("--stream-predict expects 0-4, got {v}"))?;
                if n > oxinfer::gpu::STREAM_PREDICT_MAX {
                    bail!("--stream-predict expects 0-4, got {v}");
                }
                oxinfer::gpu::set_stream_predict(Some(n));
            }
            "--stream-gpu" => {
                let v = val()?;
                oxinfer::gpu::set_stream_decode(match v.as_str() {
                    "on" | "1" | "true" => Some(true),
                    "off" | "0" | "false" => Some(false),
                    "auto" => None,
                    _ => bail!("--stream-gpu expects on|off|auto, got {v}"),
                });
            }
            "--gpu-chain" => {
                let v = val()?;
                oxinfer::gpu::set_decode_chain(match v.as_str() {
                    "on" | "1" | "true" => Some(true),
                    "off" | "0" | "false" => Some(false),
                    "auto" => None,
                    _ => bail!("--gpu-chain expects on|off, got {v}"),
                });
            }
            "--gpu-expert-tiles" => {
                let v = val()?;
                oxinfer::gpu::set_expert_tiles(match v.as_str() {
                    "on" | "1" | "true" => Some(true),
                    "off" | "0" | "false" => Some(false),
                    "auto" => None,
                    _ => bail!("--gpu-expert-tiles expects auto|on|off, got {v}"),
                });
            }
            "--gpu-defer-expert-release" => {
                let v = val()?;
                oxinfer::gpu::set_defer_expert_release(match v.as_str() {
                    "on" | "1" | "true" => Some(true),
                    "off" | "0" | "false" => Some(false),
                    "auto" => None,
                    _ => bail!("--gpu-defer-expert-release expects auto|on|off, got {v}"),
                });
            }
            "--gpu-kv" => {
                let v = val()?;
                oxinfer::gpu::set_kv_fmt(match v.as_str() {
                    "f16" | "half" => Some(oxinfer::inkling::KvCache::F16),
                    "f32" => Some(oxinfer::inkling::KvCache::F32),
                    "q8" | "q8_0" => Some(oxinfer::inkling::KvCache::Q8),
                    "auto" => None,
                    _ => bail!("--gpu-kv expects f16|f32|q8, got {v}"),
                });
            }
            "--gpu-decode" => {
                let v = val()?;
                oxinfer::gpu::set_decode(match v.as_str() {
                    "on" | "1" | "true" => Some(true),
                    "off" | "0" | "false" => Some(false),
                    "auto" => None,
                    _ => bail!("--gpu-decode expects on|off|auto, got {v}"),
                });
            }
            "--device" => {
                let v = val()?;
                a.device = platform::DevicePref::parse(&v).with_context(|| format!("unknown device {v} (auto|cpu|cuda|metal|vulkan)"))?;
            }
            "--dump-logits" => a.dump_logits = Some(PathBuf::from(val()?)),
            "--embed" => a.embed = true,
            "--rerank" => a.rerank = Some(val()?),
            "--rank-instruction" => a.rank_instruction = Some(val()?),
            "--rank-weights" => {
                let values = val()?.split(',').map(|s| s.trim().parse::<f32>()).collect::<Result<Vec<_>, _>>()?;
                let [dense, sparse, colbert] = values[..] else {
                    bail!("--rank-weights takes three weights: dense,sparse,colbert")
                };
                let weights = oxinfer::rerank::RankWeights { dense, sparse, colbert };
                weights.validate()?;
                a.rank_weights = Some(weights);
            }
            "--top-n" => a.top_n = Some(val()?.parse()?),
            "--prompt-name" => a.prompt_name = Some(val()?),
            "--similarity" => a.similarity = true,
            "--sparse" => a.sparse = true,
            "--colbert" => a.colbert = true,
            "--dim" => a.dim = Some(val()?.parse()?),
            "--coreml-units" => a.coreml_units = Some(val()?),
            "--coreml-prefill" => a.coreml_prefill = Some(val()?),
            "--decide" => a.decide = Some(val()?),
            "--state" => a.state = Some(val()?),
            "--question" => a.question = Some(val()?),
            "--option" => a.options.push(val()?),
            "--decide-json" => a.decide_json = Some(PathBuf::from(val()?)),
            "--systemone" => a.systemone = Some(PathBuf::from(val()?)),
            "--decision-from" => a.decision_from = Some(val()?),
            "--show-tokens" => a.show_tokens = true,
            "--transcribe" if a.transcribe.is_some() => a.transcribe_more.push(PathBuf::from(val()?)),
            "--transcribe" => a.transcribe = Some(PathBuf::from(val()?)),
            "--beam" => a.beam = Some(val()?.parse()?),
            "--patience" => a.patience = Some(val()?.parse()?),
            "--length-penalty" => a.length_penalty = Some(val()?.parse()?),
            "--best-of" => a.best_of = Some(val()?.parse()?),
            "--batch" => a.batch = Some(val()?.parse()?),
            "--language" => a.language = Some(val()?),
            "--translate" => a.translate = true,
            "--timestamps" => a.timestamps = true,
            "--word-timestamps" => a.word_timestamps = true,
            "--initial-prompt" => a.initial_prompt = Some(val()?),
            "--prefix" => a.prefix = Some(val()?),
            "--transcript-mode" => a.transcript_mode = Some(val()?),
            "--format" => a.format = Some(val()?),
            "--json" => a.format = Some("json".into()),
            "--precision" => a.precision = Some(val()?),
            "--fallback" => a.fallback = true,
            "--condition-on-prev" => a.condition_on_prev = true,
            "--speak" if a.speak.is_some() => a.speak_more.push(val()?),
            "--speak" => a.speak = Some(val()?),
            "--speak-file" => a.speak_file = Some(PathBuf::from(val()?)),
            "--speak-split" => a.speak_split = true,
            "--voice" => a.voice = Some(val()?),
            "--snac" => a.snac = Some(val()?),
            "--speak-stream" => a.speak_stream = true,
            "--speak-json" => a.speak_json = Some(val()?),
            "--no-noise" => a.no_noise = true,
            "--unconstrained" => a.unconstrained = true,
            "--decode-tokens" => a.decode_tokens = Some(PathBuf::from(val()?)),
            "--dump-pcm" => a.dump_pcm = Some(PathBuf::from(val()?)),
            "--ref-audio" => a.ref_audio.push(PathBuf::from(val()?)),
            "--ref-text" => a.ref_text.push(val()?),
            "--snac-encode" => a.snac_encode = Some(PathBuf::from(val()?)),
            "--decode-codes" => a.decode_codes = Some(PathBuf::from(val()?)),
            "--repetition-penalty" | "--repeat-penalty" => a.repetition_penalty = Some(val()?.parse()?),
            "--min-p" => a.min_p = val()?.parse()?,
            "--no-repeat-ngram" => a.no_repeat_ngram = val()?.parse()?,
            "-h" | "--help" if a.world.command => {
                eprintln!("{}", hunyuan_world_cli::USAGE);
                std::process::exit(0);
            }
            "-h" | "--help" => usage(),
            _ if a.iv.parse(&k, &mut val)? => {}
            _ if a.moss.parse(&k, &mut val)? => {}
            _ if a.nemo_image.parse(&k, &mut val)? => {}
            _ if a.avatar.parse(&k, &mut val)? => {}
            _ if a.ltx.parse(&k, &mut val)? => {}
            _ if a.magi2.parse(&k, &mut val)? => {}
            _ if a.world.parse(&k, &mut val)? => {}
            _ if a.flux.parse(&k, &mut val)? => {}
            _ if a.flux2.parse(&k, &mut val)? => {}
            _ if a.ksr.parse(&k, &mut val)? => {}
            _ if a.cell.parse(&k, &mut val)? => {}
            _ if a.sd3.parse(&k, &mut val)? => {}
            _ if a.bagel.parse(&k, &mut val)? => {}
            _ if a.ocr.parse(&k, &mut val)? => {}
            _ => {
                eprintln!("unknown argument {k}");
                usage()
            }
        }
    }
    if a.model.as_os_str().is_empty() && !a.devices && !a.models && !a.presets && !a.check_update && !a.update {
        match &a.moss.preset {
            // `--preset ID` alone: the preset's base model.
            Some(id) => a.model = PathBuf::from(id),
            None => usage(),
        }
    }
    if a.reasoning_none {
        a.think = false;
    }
    Ok(a)
}

/// Whether the command line gives a message's blocks in order: `-p` more than once, among the
/// `--image` files (`-p "Look at this." --image a.png -p "What is it?"`). With one `-p` the
/// images come first wherever they stand, as before.
fn ordered_blocks(args: &Args) -> bool {
    args.blocks.iter().flatten().count() > 1
}

/// The content of the command line's message (`text`, its `-p` texts): for a format that keeps
/// a message's blocks in order (DeepSeek V4.1) and [`ordered_blocks`], the texts and images in
/// the order given; else the attachments, then the text ([`ChatFormat::user_content`]).
fn ordered_content(fmt: &dyn ChatFormat, args: &Args, mm_text: &str, text: &str) -> Result<chat::Prompt> {
    let Some((sep, image)) = fmt.content_blocks().filter(|_| ordered_blocks(args) && !args.images.is_empty()) else {
        return Ok(fmt.user_content(mm_text, text));
    };
    let blocks: Vec<Option<&str>> = args.blocks.iter().map(|b| b.as_deref()).collect();
    chat::Prompt::image_runs(mm_text, sep, image)
        .and_then(|runs| chat::Prompt::blocks(sep, image, &runs, &blocks))
        .context("several -p place the --image files among them: not with other attachments")
}

/// The start of a conversation through its first user message and the generation prompt
/// ([`ChatFormat::first_turn_prompt`]). The formats that render whole conversations (DeepSeek
/// V4 / V4.1) render the conversation of that one message, with `--reasoning-effort`,
/// `--latest-reminder` and `--task`; for another format these two flags are an error.
fn first_turn_prompt(
    fmt: &dyn ChatFormat,
    args: &Args,
    tools: &[oxinfer::tools::ToolSpec],
    content: &chat::Prompt,
) -> Result<chat::Prompt> {
    let system = system_prompt(args);
    let mut turns = Vec::new();
    turns.extend(args.latest_reminder.as_deref().map(chat::Turn::Reminder));
    turns.push(chat::Turn::User(content.clone()));
    turns.extend(args.task.map(chat::Turn::Task));
    let mut conv = chat::Conversation::new(&turns);
    (conv.system, conv.tools, conv.think, conv.effort) = (system.as_deref(), tools, args.think, args.reasoning_effort);
    match fmt.conversation_prompt(&conv) {
        Some(p) => Ok(p),
        None => {
            deepseek_flags_only(args)?;
            Ok(fmt.first_turn_prompt(system.as_deref(), args.think, tools, content))
        }
    }
}

/// An error for `--latest-reminder` and `--task` with a chat format that has neither (what
/// the engine says of [`oxinfer::engine::ChatConfig::latest_reminder`] and `task`).
fn deepseek_flags_only(args: &Args) -> Result<()> {
    if args.latest_reminder.is_some() {
        bail!("--latest-reminder: this model's chat format has no latest_reminder message (DeepSeek V4 / V4.1 have one)");
    }
    if args.task.is_some() {
        bail!("--task: this model's chat format has no task tokens (DeepSeek V4 / V4.1 have them)");
    }
    Ok(())
}

/// A later user message of `--chat` in the decoding loops that append each turn to the
/// context: the end of the reply before it (its stop token was sampled, not fed), then the
/// message and the generation prompt. DeepSeek V4 / V4.1: as their encoders write a message
/// after a context, with `--task` (the reminder opened the conversation).
fn next_turn_prompt(fmt: &dyn ChatFormat, args: &Args, tools: &[oxinfer::tools::ToolSpec], line: &str) -> chat::Prompt {
    let content = chat::Prompt::literal(line);
    let mut turns = vec![chat::Turn::User(content.clone())];
    turns.extend(args.task.map(chat::Turn::Task));
    let mut conv = chat::Conversation::new(&turns);
    (conv.tools, conv.think, conv.effort, conv.continues) = (tools, args.think, args.reasoning_effort, true);
    let turn = fmt
        .conversation_prompt(&conv)
        .unwrap_or_else(|| fmt.user_turn_prompt(&content, args.think));
    fmt.end_of_model_turn_prompt().with(&turn)
}

/// Whether the reply to the command line's prompt starts with reasoning: `--think`, but for
/// the answer to a task (`--task`), which is not split into reasoning and text (its prompt
/// ends with the task's token, not with `<think>`).
fn reply_thinks(args: &Args) -> bool {
    args.think && args.task.is_none()
}

fn default_threads() -> usize {
    pool::default_threads()
}

/// The command line's attachments, prepared for a model of hidden size `hidden`.
fn mm_for(args: &Args, files: &safetensors::ModelFiles, hidden: usize) -> Result<Mm> {
    if mm_request(args).is_empty() {
        return Ok(Default::default());
    }
    oxinfer::mm::prepare(&mm_request(args), files, hidden)
}

/// The attachments of the command line.
fn mm_request(args: &Args) -> oxinfer::mm::MmRequest<'_> {
    {
        let mut v = oxinfer::mm::MmRequest::new(&args.model, &args.images, &args.audios);
        v.videos = &args.videos;
        v.video = args.video.clone();
        v.max_soft_tokens = args.max_soft_tokens;
        v.pan_and_scan = args.pan_and_scan;
        v.dump_mm = args.dump_mm.as_deref();
        v.mmproj = args.mmproj.clone();
        v
    }
}

/// Incremental stdout printer: prints the stable decoded prefix of the token list.
struct Printer {
    stream: TextStream,
    /// What was printed: the reasoning and the reply's text (as the engine splits a reply).
    said: Said,
}

/// A reply as printed: its reasoning and its text.
#[derive(Default)]
struct Said {
    thinking: String,
    text: String,
}

impl Printer {
    fn new(fmt: &dyn ChatFormat, think: bool, tok: &Tokenizer) -> Self {
        if fmt.starts_in_thinking(think) {
            let mut lock = std::io::stdout().lock();
            let _ = lock.write_all(b"\x1b[2m");
            let _ = lock.flush();
        }
        Self {
            // (With `--tools` the built-in tools are declared: a format whose calls are bare JSON,
            // Llama 3's, shows nothing of them, as the engine.)
            stream: TextStream::new(fmt, think, tok).with_tools(&declared_tools()),
            said: Said::default(),
        }
    }

    fn on_token(&mut self, id: u32) {
        if self.stream.on_token(id) {
            let mut lock = std::io::stdout().lock();
            let _ = lock.write_all(if self.stream.thinking() { b"\x1b[2m" } else { b"\x1b[0m\n" });
            let _ = lock.flush();
        }
    }

    fn flush_text(&mut self, tok: &Tokenizer, out: &[u32], final_: bool) {
        let text = self.stream.delta(tok, out, final_);
        if self.stream.thinking() {
            self.said.thinking.push_str(&text);
        } else {
            self.said.text.push_str(&text);
        }
        let mut lock = std::io::stdout().lock();
        if !text.is_empty() {
            let _ = lock.write_all(text.as_bytes());
            let _ = lock.flush();
        }
        if final_ {
            let _ = lock.write_all(b"\x1b[0m");
            let _ = lock.flush();
        }
    }

    /// The decoding-loop callback: prints each new token.
    fn print(&mut self, tok: &Tokenizer, out: &[u32]) -> Flow {
        self.on_token(*out.last().unwrap());
        self.flush_text(tok, out, false);
        Flow::Continue
    }

    /// Prints the rest of a finished reply (without its stop token) and ends the line.
    fn finish(&mut self, tok: &Tokenizer, out: &[u32], eos: &[u32]) {
        let shown = if out.last().is_some_and(|e| eos.contains(e)) {
            &out[..out.len() - 1]
        } else {
            out
        };
        self.flush_text(tok, shown, true);
        println!();
    }
}

/// Greedy speculative decoding with the Gemma 4 drafter, printed as it goes. Produces exactly the
/// plain greedy sequence. `hidden_last` is the final-normed hidden state of the last prompt token.
#[allow(clippy::too_many_arguments)]
fn generate_speculative(
    model: &Model,
    drafter: &drafter::Drafter,
    sess: &mut Session,
    tok: &Tokenizer,
    hidden_last: Vec<f32>,
    k: usize,
    fixed: bool,
    eos: &[u32],
    max_tokens: usize,
) -> (Vec<u32>, SpecStats, f64) {
    let mut printer = Printer::new(&chat::GemmaChat, false, tok);
    let (d, stats) = generate::decode_speculative(model, drafter, sess, hidden_last, k, fixed, eos, max_tokens, &mut |out| {
        printer.print(tok, out)
    });
    printer.finish(tok, &d.tokens, eos);
    (d.tokens, stats, d.secs)
}

/// Streams the model's reply to stdout. Returns (generated ids including stop token, forwards, seconds).
/// `fed` are the tokens just prefilled (the prompt-lookup drafter's context grows with them).
#[allow(clippy::too_many_arguments)]
fn generate<M: oxinfer::dspark::Target>(
    model: &M,
    sess: &mut M::Sess,
    tok: &Tokenizer,
    logits: Vec<f32>,
    sampler: &mut Sampler,
    eos: &[u32],
    max_tokens: usize,
    fmt: &dyn ChatFormat,
    think: bool,
    fed: &[u32],
) -> (Vec<u32>, usize, f64) {
    let (out, n, secs, _) = generate_reply(model, sess, tok, logits, sampler, eos, max_tokens, fmt, think, fed);
    (out, n, secs)
}

/// [`generate`], with the reply as it was printed (its reasoning and its text).
#[allow(clippy::too_many_arguments)]
fn generate_reply<M: oxinfer::dspark::Target>(
    model: &M,
    sess: &mut M::Sess,
    tok: &Tokenizer,
    logits: Vec<f32>,
    sampler: &mut Sampler,
    eos: &[u32],
    max_tokens: usize,
    fmt: &dyn ChatFormat,
    think: bool,
    fed: &[u32],
) -> (Vec<u32>, usize, f64, Said) {
    let mut printer = Printer::new(fmt, think, tok);
    if RAW.load(std::sync::atomic::Ordering::Relaxed) {
        printer.stream = TextStream::continuing(fmt, tok, fed);
    }
    ngram_begin(sampler, fed);
    let stream = STREAM.lock().unwrap().clone();
    let trace = TRACE.load(std::sync::atomic::Ordering::Relaxed);
    let s_start = stream.as_ref().map(|s| s.stats());
    let (mut s_last, mut t_last) = (s_start, Instant::now());
    let mut lookup = LOOKUP.lock().unwrap();
    let lookup_on = lookup.is_some();
    // A drafting head of the model's own (Mistral 5's MTP head) decodes the reply.
    let own = model
        .own_rounds(sess, eos)
        .map(|mut dec| generate::decode_rounds(&mut *dec, &logits, sampler, eos, max_tokens, &mut |out| printer.print(tok, out)));
    let in_rounds = lookup_on || own.is_some();
    let d = match lookup.as_mut() {
        _ if own.is_some() => {
            let d = own.unwrap();
            // As plain decoding does, run the last token unless it is a stop token.
            if let Some(t) = d.unfed {
                model.forward(sess, &[t]);
            }
            eprintln!(
                "[mtp: {} forwards for {} tokens = {:.2} tok/forward]",
                d.forwards,
                d.tokens.len(),
                d.tokens.len() as f64 / d.forwards.max(1) as f64
            );
            d
        }
        Some(lk) => {
            lk.extend(fed);
            lk.opts.stop = eos.to_vec();
            let (d, st) = {
                let mut dec = oxinfer::lookup::LookupRounds::new(model, sess, lk);
                let d = generate::decode_rounds(&mut dec, &logits, sampler, eos, max_tokens, &mut |out| printer.print(tok, out));
                (d, dec.stats.clone())
            };
            // As plain decoding does, run the last token unless it is a stop token.
            if let Some(t) = d.unfed {
                model.forward(sess, &[t]);
                lk.extend(&[t]);
            }
            if d.forwards > 0 {
                eprintln!(
                    "[lookup: {} forwards for {} tokens = {:.2} tok/forward; drafts accepted {}/{} = {:.0}%; {} drafts vetoed so far]",
                    d.forwards,
                    d.tokens.len(),
                    d.tokens.len() as f64 / d.forwards as f64,
                    st.accepted,
                    st.drafted,
                    100.0 * st.accepted as f64 / st.drafted.max(1) as f64,
                    lk.stats.vetoed
                );
            }
            d
        }
        None => generate::decode(model, sess, logits, sampler, eos, max_tokens, &mut |out| {
            // Every token after the first follows one forward pass.
            if let (true, Some(s), Some(s0)) = (trace && out.len() > 1, &stream, &s_last) {
                let now = s.stats();
                eprintln!("[token: {}]", stream_line(&(now - *s0), 1, t_last.elapsed().as_secs_f64()));
                (s_last, t_last) = (Some(now), Instant::now());
            }
            printer.print(tok, out)
        }),
    };
    drop(lookup);
    ngram_end(sampler, &d.tokens);
    printer.finish(tok, &d.tokens, eos);
    if let (Some(s), Some(s0)) = (&stream, s_start) {
        let st = s.stats() - s0;
        eprintln!(
            "[stream: {}; {:.2} GB read per forward]",
            stream_line(&st, d.forwards, d.secs),
            st.bytes_read as f64 / 1e9 / d.forwards.max(1) as f64
        );
    }
    // Tokens generated (plain decoding: one forward each; in rounds, with prompt lookup or the
    // model's own drafting head, fewer forwards).
    let n = d.tokens.len() - usize::from(d.reason == generate::StopReason::Stop);
    (d.tokens, if in_rounds { n } else { d.forwards }, d.secs, printer.said)
}

fn report(prefill_tokens: usize, prefill_secs: f64, decode_tokens: usize, decode_secs: f64) {
    eprintln!(
        "[prefill {} tok in {:.2}s = {:.1} tok/s | decode {} tok in {:.2}s = {:.1} tok/s]",
        prefill_tokens,
        prefill_secs,
        prefill_tokens as f64 / prefill_secs.max(1e-9),
        decode_tokens,
        decode_secs,
        decode_tokens as f64 / decode_secs.max(1e-9),
    );
}

fn report_cold_experts(stats: oxinfer::lamq::ColdStats) {
    let mib = |bytes: u64| bytes as f64 / (1 << 20) as f64;
    let rate = stats
        .hit_ratio()
        .map(|r| format!(" ({:.1}% hit rate)", r * 100.))
        .unwrap_or_default();
    let d = stats.device;
    let device = if d.slots == 0 {
        String::new()
    } else {
        format!(
            " | {:.2} MiB on device ({} slots, {} preloaded)",
            mib(d.bytes),
            d.slots,
            d.preloaded
        )
    };
    eprintln!(
        "[cold experts since load | {} hits, {} misses{rate} | {:.2} MiB read | {:.2} MiB in host cache | {:.2} MiB budget{device}]",
        stats.hits,
        stats.misses,
        mib(stats.bytes_read),
        mib(stats.cached_bytes),
        mib(stats.budget),
    );
    for (phase, t) in [
        ("preload", stats.preload),
        ("prompt", stats.prompt),
        ("decode", stats.decode),
        ("prefetch", stats.prefetch),
    ] {
        if t.hits != 0 || t.misses != 0 {
            eprintln!(
                "[cold experts {phase} | {} hits, {} misses | {:.2} MiB read]",
                t.hits,
                t.misses,
                mib(t.bytes_read)
            );
        }
    }
}

/// `--check-update` / `--update`: the latest GitHub release against this binary.
#[cfg(feature = "update")]
fn run_update(args: &Args) -> Result<()> {
    use oxinfer::update::{CURRENT, Outcome, latest, platform_suffix, update};
    if !args.update {
        let rel = latest()?;
        if rel.is_newer() {
            let binary = match (platform_suffix(), rel.asset()) {
                (_, Some(a)) => format!("{} ({:.1} MB); oxinfer --update installs it", a.name, a.size as f64 / 1e6),
                (Some(s), None) => format!("no {s} binary attached to it"),
                (None, None) => "no binary is published for this platform".to_string(),
            };
            println!("oxinfer {CURRENT}: {} is available ({}): {binary}", rel.version(), rel.html_url);
        } else if rel.pending.is_none() {
            println!("oxinfer {CURRENT} is the latest release");
        } else {
            println!("oxinfer {CURRENT} is the latest release with a binary for this platform");
        }
        if let Some(tag) = &rel.pending {
            println!("({tag} is published, without a binary for this platform yet)");
        }
        return Ok(());
    }
    match update(args.force, &mut |line| eprintln!("[{line}]"))? {
        Outcome::UpToDate(v) => println!("oxinfer {CURRENT} is up to date (latest release: {v}); --force reinstalls it"),
        Outcome::Updated(exe, v) => println!("updated {} from {CURRENT} to {v}", exe.display()),
        _ => {}
    }
    Ok(())
}

#[cfg(not(feature = "update"))]
fn run_update(_args: &Args) -> Result<()> {
    anyhow::bail!("this build has no self-update (the `update` feature)")
}

/// `--models`: the model catalog against this machine.
fn run_models(args: &Args) -> Result<()> {
    pool::init(args.threads.unwrap_or_else(default_threads));
    let hw = oxinfer::advisor::Hardware::detect(args.device, args.cache_dir.as_deref());
    let filter = args.model.to_string_lossy().to_lowercase();
    let rows: Vec<_> = oxinfer::advisor::survey(&hw)
        .into_iter()
        .filter(|r| {
            args.models_kind.is_none_or(|k| r.model.kind == k)
                && args.models_can.iter().all(|c| r.model.can(*c))
                && r.model.repo.to_lowercase().contains(&filter)
        })
        .collect();
    if args.format.as_deref() == Some("json") {
        println!("{}", serde_json::to_string_pretty(&oxinfer::advisor::to_json(&hw, &rows))?);
    } else {
        print!("{}", oxinfer::advisor::render(&hw, &rows, args.models_all));
    }
    Ok(())
}

/// `--auto-update`, before anything else runs: a newer release replaces this executable when it
/// can (the run in progress stays the old version), and is reported otherwise. Never an error.
fn auto_update() {
    #[cfg(feature = "update")]
    {
        use oxinfer::update::{Auto, CURRENT, auto_update};
        match auto_update(&oxinfer::hf::cache_root(), &mut |line| eprintln!("[auto-update: {line}]")) {
            Ok(Auto::UpToDate) => {}
            Ok(Auto::Updated(exe, v)) => eprintln!(
                "[auto-update: {} is now oxinfer {v}; this run continues as {CURRENT}]",
                exe.display()
            ),
            Ok(Auto::Available { version, url, why }) => {
                eprintln!("[auto-update: oxinfer {version} is available ({url}); not installed: {why}]")
            }
            Ok(_) => {}
            Err(e) => eprintln!("[auto-update: the check failed: {e:#}]"),
        }
    }
    #[cfg(not(feature = "update"))]
    eprintln!("[auto-update: this build has no self-update (the `update` feature)]");
}

/// The flags that go with any command and are handled in `main` before it runs.
fn is_global_flag(arg: &str) -> bool {
    arg == "--auto-update" || arg == "--offline"
}

fn main() -> Result<()> {
    // Before any thread exists: every thread then blocks SIGHUP, which the server's own takes.
    #[cfg(all(feature = "server", any(unix, target_os = "fullrust")))]
    if matches!(std::env::args().nth(1).as_deref(), Some("serve" | "web")) {
        hup::block();
    }
    let done = cli();
    // A load that failed on a cached file whose content was never checked: how to check it.
    #[cfg(feature = "hf")]
    if let Err(e) = &done
        && let Some(hint) = oxinfer::hf::damage_hint(&format!("{e:#}"))
    {
        eprintln!("note: {hint}");
    }
    done
}

/// `--verify` / `--refetch`: the model's files in the cache against the hub's hashes
/// ([`oxinfer::hf::verify`]). Fails when a file is not the one the hub lists.
fn run_verify(args: &Args) -> Result<()> {
    let spec = args.model.to_string_lossy();
    if spec.is_empty() {
        bail!("--verify needs --model org/repo, org/repo:QUANT or org/repo/FILE");
    }
    #[cfg(not(feature = "hf"))]
    bail!("--verify needs a build with the hf feature");
    #[cfg(feature = "hf")]
    {
        use oxinfer::hf::Checked;
        let v = oxinfer::hf::verify(&spec, args.cache_dir.as_deref(), args.refetch)?;
        let n = |s| v.count(s);
        let mut parts = vec![format!(
            "{} verified",
            n(Checked::Ok) + n(Checked::Recorded) + n(Checked::Refetched)
        )];
        for (count, what) in [
            (n(Checked::Refetched), "of them fetched again"),
            (n(Checked::NoHash), "without a hash to check against"),
            (n(Checked::Missing), "not in the cache"),
            (n(Checked::Wrong), "WRONG"),
        ] {
            if count > 0 {
                parts.push(format!("{count} {what}"));
            }
        }
        eprintln!("[{spec}: {} files, {}]", v.files.len(), parts.join(", "));
        if n(Checked::Wrong) > 0 {
            bail!(
                "{} of the cached files of {spec} {} not what the hub lists{}",
                n(Checked::Wrong),
                if n(Checked::Wrong) == 1 { "is" } else { "are" },
                if args.refetch {
                    ""
                } else {
                    "; --refetch in place of --verify fetches them again"
                }
            );
        }
        Ok(())
    }
}

fn cli() -> Result<()> {
    // What an earlier update could not delete (Windows: the program was running).
    #[cfg(feature = "update")]
    oxinfer::update::remove_previous();
    if matches!(std::env::args().nth(1).as_deref(), Some("--version" | "-V")) {
        println!("oxinfer {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    // For repo ids; `--auto-update`, asked for by name, still asks GitHub.
    if std::env::args().skip(1).any(|a| a == "--offline") {
        #[cfg(feature = "hf")]
        oxinfer::hf::set_offline(true);
    }
    if std::env::args().skip(1).any(|a| a == "--auto-update") {
        auto_update();
    }
    #[cfg(feature = "server")]
    if std::env::args().nth(1).as_deref() == Some("serve") {
        let rest: Vec<String> = std::env::args().skip(2).filter(|a| !is_global_flag(a)).collect();
        return web_cli::run(&rest, "serve", false);
    }
    #[cfg(feature = "server")]
    if std::env::args().nth(1).as_deref() == Some("web") {
        let rest: Vec<String> = std::env::args().skip(2).filter(|a| !is_global_flag(a)).collect();
        return web_cli::run(&rest, "web", true);
    }
    #[cfg(feature = "server")]
    if std::env::args().nth(1).as_deref() == Some("cluster") {
        let rest: Vec<String> = std::env::args().skip(2).filter(|a| !is_global_flag(a)).collect();
        return cluster_cli::run(&rest);
    }
    #[cfg(feature = "server")]
    if std::env::args().nth(1).as_deref() == Some("keys") {
        let rest: Vec<String> = std::env::args().skip(2).filter(|a| !is_global_flag(a)).collect();
        return keys_cli::run(&rest);
    }
    // (Experimental, in builds with the `fhe` feature: docs/fhe.md.)
    #[cfg(all(feature = "fhe", feature = "server"))]
    if std::env::args().nth(1).as_deref() == Some("fhe") {
        let rest: Vec<String> = std::env::args().skip(2).filter(|a| !is_global_flag(a)).collect();
        return fhe_cli::run_cli(&rest);
    }
    if std::env::args().nth(1).as_deref() == Some("split-worker") {
        let rest: Vec<String> = std::env::args().skip(2).filter(|a| !is_global_flag(a)).collect();
        return split_cli::run(&rest);
    }
    if std::env::args().nth(1).as_deref() == Some("depth") {
        let rest: Vec<String> = std::env::args().skip(2).filter(|a| !is_global_flag(a)).collect();
        return depth_pro_cli::run(&rest);
    }
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    if std::env::args().nth(1).as_deref() == Some("dfloat11") {
        let rest: Vec<String> = std::env::args().skip(2).filter(|a| !is_global_flag(a)).collect();
        return dfloat11_cli::run(&rest);
    }
    if std::env::args().nth(1).as_deref() == Some("music") {
        let rest: Vec<String> = std::env::args().skip(2).filter(|a| !is_global_flag(a)).collect();
        return music_cli::run(&rest);
    }
    if std::env::args().nth(1).as_deref() == Some("isolate") {
        let rest: Vec<String> = std::env::args().skip(2).filter(|a| !is_global_flag(a)).collect();
        return voice_isolator_cli::run(&rest);
    }
    if std::env::args().nth(1).as_deref() == Some("separate") {
        let rest: Vec<String> = std::env::args().skip(2).filter(|a| !is_global_flag(a)).collect();
        return demucs_cli::run(&rest);
    }
    if std::env::args().nth(1).as_deref() == Some("ocr") {
        let rest: Vec<String> = std::env::args().skip(2).filter(|a| !is_global_flag(a)).collect();
        return ocria_cli::run(&rest);
    }
    if std::env::args().nth(1).as_deref() == Some("heretic") {
        let rest: Vec<String> = std::env::args().skip(2).filter(|a| !is_global_flag(a)).collect();
        return heretic_cli::run(&rest);
    }
    if std::env::args().nth(1).as_deref() == Some("lora-train") {
        let rest: Vec<String> = std::env::args().skip(2).filter(|a| !is_global_flag(a)).collect();
        return lora_train_cli::run(&rest);
    }
    if std::env::args().nth(1).as_deref() == Some("models") {
        let rest: Vec<String> = std::env::args().skip(2).filter(|a| !is_global_flag(a)).collect();
        return models_cli::run(&rest);
    }
    let mut args = parse_args()?;
    if args.devices {
        print!("{}", platform::detect().report());
        return Ok(());
    }
    if args.presets {
        if args.format.as_deref() == Some("json") {
            println!("{}", serde_json::to_string_pretty(&oxinfer::advisor::presets_json())?);
        } else {
            for p in oxinfer::advisor::PRESETS {
                let set = |kv: &[(&str, &str)]| kv.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(" ");
                println!("{:<20} {}  {}", p.id, p.base, p.note);
                println!("{:<20} load: {}", "", if p.load.is_empty() { "-".into() } else { set(p.load) });
                println!(
                    "{:<20} defaults: {}{}",
                    "",
                    set(p.defaults),
                    if p.trigger.is_empty() {
                        String::new()
                    } else {
                        format!(" trigger={}", p.trigger)
                    }
                );
            }
        }
        return Ok(());
    }
    if args.models {
        return run_models(&args);
    }
    if args.check_update || args.update {
        return run_update(&args);
    }
    let world = args.world.command || oxinfer::hunyuan_world::is_world(&args.model);
    if world && !args.model.exists() && oxinfer::hunyuan_world::is_world(&args.model) {
        args.model = oxinfer::hunyuan_world::REPO.into();
    }
    if args.verify || args.refetch {
        return run_verify(&args);
    }
    // Only explicitly requested persistence imposes session-mode restrictions. Keep an
    // explicit opt-out through dispatch so ordinary generation cannot turn it back on.
    let cache_off = matches!(args.prompt_cache.as_deref(), Some("" | "off" | "none" | "0"));
    let session = (args.prompt_cache.is_some() && !cache_off) || args.save_session.is_some() || args.load_session.is_some();
    if args.rerank.is_none() && (args.top_n.is_some() || args.rank_instruction.is_some() || args.rank_weights.is_some()) {
        bail!("--top-n, --rank-instruction and --rank-weights go with --rerank QUERY");
    }
    if args.rerank.is_some() && (args.sparse || args.colbert) {
        bail!("--sparse and --colbert output vectors. Use --rank-weights D,S,C with --rerank");
    }
    if args.rerank.is_some() && (args.embed || args.similarity || args.decide.is_some() || args.decide_json.is_some()) {
        bail!("--rerank cannot be combined with embedding or decision mode");
    }
    if session {
        if cache_off {
            args.prompt_cache = None;
        }
        validate_session(&args)?;
    }
    // Resolve repo ids to cached local directories.
    let spec = args.model.to_string_lossy().to_string();
    #[cfg(feature = "hf")]
    if let Some(root) = &args.joi_cache {
        anyhow::ensure!(
            spec.eq_ignore_ascii_case(oxinfer::joi::REPO)
                && !session
                && args.output.is_none()
                && !args.download_only
                && args.audios.is_empty()
                && args.init_images.is_empty()
                && args.images.is_empty(),
            "For cache preparation alone use --model {} --joi-cache DIR",
            oxinfer::joi::REPO
        );
        #[cfg(feature = "server")]
        anyhow::ensure!(
            args.joi_port.is_none() && args.fermion_port.is_none() && args.skycua_port.is_none(),
            "Do not specify a service port with --joi-cache"
        );
        if let Some(threads) = args.threads {
            pool::init(threads);
        }
        let start = std::time::Instant::now();
        return oxinfer::joi::cache::prepare(root, |name, cached| {
            let status = if cached { "verified" } else { "built" };
            eprintln!("[Joi {status} {name} at {:.1}s]", start.elapsed().as_secs_f64());
        });
    }
    #[cfg(feature = "server")]
    if let Some(port) = args.skycua_port {
        anyhow::ensure!(
            spec.eq_ignore_ascii_case(oxinfer::skycua::REPO) && args.joi_port.is_none() && args.fermion_port.is_none(),
            "--skycua-port requires --model {} and no other local service",
            oxinfer::skycua::REPO
        );
        anyhow::ensure!(
            !session
                && !args.download_only
                && !args.chat
                && !args.raw
                && !args.embed
                && !args.tools
                && !args.print_prompt
                && args.rerank.is_none()
                && args.loras.is_empty()
                && !args.quant_given
                && args.videos.is_empty()
                && args.audios.is_empty()
                && args.init_images.is_empty()
                && args.images.len() == 1,
            "SkyCUA takes one --image SCREEN and -p TASK. Use oxinfer serve --skycua-port {port} for multi-step requests."
        );
        let task = match args.prompt {
            Some(text) => text,
            None => std::io::read_to_string(std::io::stdin().lock())?,
        };
        let image = &args.images[0];
        let bytes = std::fs::read(image).with_context(|| image.display().to_string())?;
        let result = oxinfer::server::propose_skycua(port, &task, &bytes)?;
        println!("{}", serde_json::to_string_pretty(&result)?);
        anyhow::ensure!(result["status"] == "ok", "SkyCUA prediction failed");
        return Ok(());
    }
    #[cfg(feature = "server")]
    if let Some(port) = args.joi_port {
        anyhow::ensure!(
            spec.eq_ignore_ascii_case(oxinfer::joi::REPO) && args.fermion_port.is_none(),
            "--joi-port requires --model {} and no --fermion-port",
            oxinfer::joi::REPO
        );
        anyhow::ensure!(
            !session
                && !args.download_only
                && !args.chat
                && !args.raw
                && !args.embed
                && !args.tools
                && !args.print_prompt
                && args.rerank.is_none()
                && args.loras.is_empty()
                && !args.quant_given
                && args.steps.is_none()
                && args.frames.is_none()
                && args.size.is_none()
                && !args.world.seed_set
                && args.videos.is_empty()
                && args.init_images.len() + args.images.len() == 1
                && args.audios.len() <= 1,
            "Joi takes one --init-image PORTRAIT, optional --audio SPEECH or --seconds S, optional -p MOTION and -o FILE.mp4"
        );
        let out = args.output.as_deref().context("Joi requires -o FILE.mp4")?;
        anyhow::ensure!(
            out.extension().is_some_and(|e| e.eq_ignore_ascii_case("mp4")),
            "Joi writes MP4 only"
        );
        let image = args.init_images.first().or(args.images.first()).unwrap();
        let mp4 = oxinfer::server::generate_joi(
            port,
            image,
            args.audios.first().map(PathBuf::as_path),
            args.prompt.as_deref().unwrap_or_default(),
            args.magi2.seconds.map(f64::from),
        )?;
        std::fs::write(out, mp4).with_context(|| format!("writing {}", out.display()))?;
        return Ok(());
    }
    #[cfg(feature = "server")]
    if let Some(port) = args.fermion_port {
        if session {
            bail!("Neutrino-2 manages its cache inside Fermion");
        }
        return neutrino_cli::run(&args, port);
    }
    if oxinfer::groova::is_repo(&spec) || oxinfer::groova::is_checkpoint(&args.model) {
        bail!("{}", oxinfer::groova::STATUS);
    }
    if oxinfer::skycua::is_repo(&spec) || oxinfer::skycua::is_checkpoint(&args.model) {
        bail!("{}", oxinfer::skycua::STATUS);
    }
    if oxinfer::joi::is_repo(&spec) || oxinfer::joi::is_checkpoint(&args.model) {
        bail!("{}", oxinfer::joi::STATUS);
    }
    if (oxinfer::neutrino::is_repo(&spec) && !args.model.is_dir()) || oxinfer::neutrino::is_file(&args.model) {
        bail!("{}", oxinfer::neutrino::STATUS);
    }
    // A loop adapter: given, or implied by its repository's model reference (fetched with it).
    if args.loop_adapter.is_none() {
        args.loop_adapter = oxinfer::qwen4_loop::adapter_of(&spec);
    }
    args.loop_adapter = match args.loop_adapter.as_deref() {
        None | Some("none") | Some("off") => None,
        Some(l) => Some(
            oxinfer::qwen4_loop::resolve(l, args.cache_dir.as_deref())?
                .to_string_lossy()
                .into_owned(),
        ),
    };
    if args.loop_adapter.is_none() && (args.loop_depth.is_some() || args.loop_cd.is_some()) {
        bail!("--loop-depth and --loop-cd go with a loop adapter (--loop)");
    }
    // (A single safetensors file: a BFL FLUX checkpoint, local or `org/name/file.safetensors`.)
    // A preset id (`--model kromoss-famegrid`, or `--preset` with no model): its pipeline
    // resolves the base and the LoRA files.
    let preset = oxinfer::advisor::preset(&spec).is_some();
    args.model = if preset || world {
        args.model.clone()
    } else if spec.ends_with(".safetensors") {
        resolve_file(&spec, args.cache_dir.as_deref())?
    } else if !args.model.exists() && oxinfer::magi2::is_repo(&spec) {
        // MAGI-2: its loader fetches the parts a run reads.
        args.model.clone()
    } else if !args.model.exists() && oxinfer::ltx::is_repo(&spec) {
        // LTX-2.5 and LTX-2.3: their loader fetches the parts a run reads (LTX-2.5's from the
        // public mirror).
        args.model.clone()
    } else if !args.model.exists() && spec == oxinfer::longcat_avatar::AVATAR_REPO {
        // LongCat-Video-Avatar: its loader fetches the parts it reads (one of two transformers,
        // one of Whisper's five weight files) and the base repository's.
        args.model.clone()
    } else if !args.model.exists() && (oxinfer::zonos::small::is_small(&args.model) || oxinfer::zonos::is_zonos(&args.model)) {
        // ZONOS3's repository: its loader fetches the few files it reads.
        args.model.clone()
    } else if !args.model.exists() && oxinfer::fish::is_drama(&args.model) {
        // Drama 3's repository: its loader also fetches the codec.
        args.model.clone()
    } else {
        // (With the repository's own DSpark draft, unless --no-draft, a given draft, MTP or a
        // run that would not draft: a mode that decodes plainly, or a device on which the
        // model does not use it, `dspark::Decodes`.)
        let draft = match args.draft.as_deref().map(|d| d.to_string_lossy()) {
            _ if args.no_draft || never_drafts(&args, &spec, session) => oxinfer::dspark::Fetch::None,
            d => oxinfer::dspark::Fetch::for_load(d.as_deref(), args.mtp || args.mtp_from.is_some(), args.device),
        };
        resolve_model_for(&spec, args.cache_dir.as_deref(), &args.mmproj, draft)?
    };
    // CellGemma's prompts have no system turn (its model card).
    if args.system.is_none() && oxinfer::cellgemma::is_cellgemma(&args.model) {
        args.no_system = true;
    }
    if let Some(d) = &args.draft
        && d.as_os_str() != "auto"
    {
        let spec = d.to_string_lossy().to_string();
        let d = resolve_model_for(
            &spec,
            args.cache_dir.as_deref(),
            &oxinfer::pixtral::Mmproj::None,
            oxinfer::dspark::Fetch::None,
        )?;
        // A draft repository holding several GGUF quantizations: its Q8_0 draft.
        args.draft = Some(oxinfer::dspark::draft_in(&d).unwrap_or(d));
    }
    if let Some(d) = &args.mtp_from {
        let spec = d.to_string_lossy().to_string();
        args.mtp_from = Some(oxinfer::engine::resolve_mtp(&spec, args.cache_dir.as_deref())?);
    }
    // --mtp on a GGUF file without an MTP layer: the release's `mtp-*.gguf` sidecar.
    if args.mtp && args.mtp_from.is_none() && !preset {
        args.mtp_from = oxinfer::engine::mtp_sidecar(&spec, &args.model, args.cache_dir.as_deref())?;
    }
    // A file, or a PEFT adapter folder fetched as one.
    for l in &mut args.loras {
        l.path = oxinfer::lora::resolve(&l.path.to_string_lossy(), args.cache_dir.as_deref())?;
    }
    oxinfer::ajax::include_adapter(&args.model, &mut args.loras)?;
    if args.download_only {
        if world {
            return hunyuan_world_cli::download(&args);
        }
        // These loaders defer all or part of the download, including dependencies of a preset.
        if longcat_avatar_cli::wants(&args) {
            return longcat_avatar_cli::run(&args);
        }
        if ltx_cli::wants(&args) {
            return ltx_cli::run(&args);
        }
        if magi2_cli::wants(&args) {
            return magi2_cli::run(&args);
        }
        if moss_image_cli::wants(&args) {
            return moss_image_cli::run(&args);
        }
        if oxinfer::zonos::small::is_small(&args.model) || oxinfer::zonos::is_zonos(&args.model) {
            let mut opts = oxinfer::zonos::ZonosOptions::default();
            opts.cache_dir = args.cache_dir.clone();
            opts.decoder = args.snac.clone();
            let (model, decoder) = if oxinfer::zonos::small::is_small(&args.model) {
                oxinfer::zonos::small::Small::resolve(&spec, &opts)?
            } else {
                oxinfer::zonos::Zonos::resolve(&spec, &opts)?
            };
            eprintln!("[model at {}, decoder at {}]", model.display(), decoder.display());
            return Ok(());
        }
        if oxinfer::fish::is_drama(&args.model) {
            args.model = oxinfer::fish::Drama::resolve(&spec, args.cache_dir.as_deref())?;
        }
        if args.draft.as_deref().is_some_and(|p| p == std::path::Path::new("auto")) && !args.no_draft {
            let draft = resolve_auto_draft(&args.model, args.cache_dir.as_deref())?;
            eprintln!("[draft at {}]", draft.display());
        }
        if args.flux.text_encoder.is_some()
            && oxinfer::qwen_image::is_qwen_image(&args.model)
            && let Some(encoder) = qwen_image_cli::text_encoder(&args)?
        {
            eprintln!("[text encoder at {}]", encoder.display());
        }
        eprintln!("[model at {}]", args.model.display());
        return Ok(());
    }
    let threads = args.threads.unwrap_or_else(default_threads);
    pool::init_with({
        let mut v = pool::PoolOptions::threads(threads);
        v.qos = args.qos;
        v.efficiency_threads = args.efficiency_threads;
        v
    });
    if oxinfer::zonos::small::is_small(&args.model) {
        return zonos_cli::small(&args);
    }
    if args.caption_audio {
        bail!("--caption-audio requires a ZONOS3-Small model");
    }
    if world {
        return hunyuan_world_cli::run(&args);
    }
    if oxinfer::sam3::is_model(&args.model) {
        return run_segment(&args);
    }
    if args.segment.is_some() || args.cutout {
        bail!("--segment-threshold, --mask-threshold, --max-masks and --cutout require a SAM 3 model");
    }
    // A run is one conversation: its prompts keep the date it started on, past midnight too
    // (the default system prompt's, and the one a chat template writes itself), in every loop
    // below, those that render the conversation again at each turn included.
    let _date = oxinfer::clock::prompt_dated(oxinfer::clock::today());
    if args.rerank.is_some() {
        if oxinfer::embed::is_embedding_model(&args.model) {
            if session || args.rank_instruction.is_some() || !mm_request(&args).is_empty() {
                bail!("embedding reranking takes text and does not use sessions or --rank-instruction");
            }
            return run_embed(&args);
        }
        if args.rank_weights.is_some() {
            bail!("--rank-weights requires an embedding model");
        }
    }
    if session || args.rerank.is_some() {
        return run_session(&args);
    }
    if args.doctor {
        return run_doctor(&args);
    }
    if args.decide.is_some() || args.decide_json.is_some() {
        return run_decide(&args);
    }
    if cellgemma_cli::wants(&args) {
        return cellgemma_cli::run(&args);
    }
    if args.systemone.is_some() {
        return clef_cli::run(&args);
    }
    if args.decision_from.is_some() {
        bail!("--decision-from goes with --decide or --decide-json");
    }
    run(args)
}

/// Session snapshots and the prompt cache belong to generation. Catch conflicting modes
/// before resolving a repository or loading weights.
fn validate_session(args: &Args) -> Result<()> {
    for (enabled, option) in [
        (args.print_prompt, "--print-prompt"),
        (args.dump_logits.is_some(), "--dump-logits"),
        (args.dump_mm.is_some(), "--dump-mm"),
        (args.save_quantized.is_some(), "--save-quantized"),
        (args.download_only, "--download-only"),
        (args.stream_trace, "--stream-trace"),
        (args.iv.make_direction.is_some(), "--make-direction"),
        (args.iv.capture.is_some(), "--capture-activations"),
        (args.embed || args.similarity, "--embed / --similarity"),
        (args.rerank.is_some(), "--rerank"),
        (
            args.decide.is_some() || args.decide_json.is_some() || args.decision_from.is_some(),
            "--decide / --decide-json / --decision-from",
        ),
        (args.systemone.is_some(), "--systemone"),
        (cellgemma_cli::wants(args), "CellGemma prediction"),
        (args.transcribe.is_some(), "--transcribe"),
        (args.speak.is_some() || args.speak_file.is_some(), "--speak / --speak-file"),
        (
            args.decode_tokens.is_some() || args.snac_encode.is_some() || args.decode_codes.is_some(),
            "audio codec commands",
        ),
        (args.generate_image.is_some(), "--generate-image"),
        (args.moss.preset.is_some(), "--preset"),
        (args.output.is_some(), "--output"),
    ] {
        if enabled {
            bail!("{option} cannot be combined with --prompt-cache, --save-session or --load-session");
        }
    }
    if args.raw && (args.chat || args.tools || args.think || args.system.is_some() || !mm_request(args).is_empty()) {
        bail!("--raw sessions take plain text only. Remove --chat, --tools, --think, --system and media attachments");
    }
    if args.load_session.is_some() && (args.system.is_some() || args.no_system) {
        bail!("--load-session keeps the saved system prompt. Remove --system or --no-system");
    }
    if args.load_session.is_some() && args.prompt_cache.is_some() {
        bail!("--load-session continues an explicit snapshot. Remove --prompt-cache to use it");
    }
    Ok(())
}

/// Text generation with session persistence. A fresh prompt can restore a cached prefix.
/// An explicitly loaded session instead continues from its last token.
fn run_session(args: &Args) -> Result<()> {
    use oxinfer::engine::{Engine, EngineOptions, Message, Part, SamplingParams, StreamMode};
    let mut opts = EngineOptions::default();
    opts.kv_cache = args.kv_cache;
    opts.mmproj = args.mmproj.clone();
    opts.memory_limit = args.memory_limit_gb.map(|gb| (gb * 1e9) as u64);
    if let Some(units) = &args.coreml_units {
        opts.set("coreml_units", units)?;
    }
    if let Some(prefill) = &args.coreml_prefill {
        opts.set("coreml_prefill", prefill)?;
    }
    if args.stream {
        opts.stream_mode = StreamMode::On;
        opts.stream = Some(stream_options(args));
    } else if args.no_stream {
        opts.stream_mode = StreamMode::Off;
    }
    if let Some(cost) = args.mtp_cost {
        opts.mtp_cost = cost;
    }
    opts.interventions = args.iv.spec()?;
    if opts.interventions.is_some() {
        if args.save_session.is_some() || args.load_session.is_some() {
            bail!("interventions cannot be combined with --save-session or --load-session");
        }
        eprintln!("[interventions active, bypassing prompt cache]");
    }
    opts.quant = args.quant;
    opts.mmap = args.mmap;
    opts.preload = args.preload;
    opts.device = args.device;
    opts.prefill_chunk = args.prefill_chunk;
    opts.prompt_cut_min = args.prompt_cut_min;
    opts.cache_dir = args.cache_dir.clone();
    opts.draft = if args.no_draft {
        Some("none".into())
    } else {
        args.draft.as_ref().map(|d| d.to_string_lossy().into_owned())
    };
    opts.draft_tokens = args.draft_tokens;
    opts.draft_p_min = args.draft_p_min;
    opts.draft_device = args.draft_device;
    opts.draft_conf_min = args.draft_conf_min;
    opts.fast_verify = args.fast_verify;
    opts.fast_verify_all = args.fast_verify_all;
    opts.fast_draft = args.fast_draft;
    opts.mtp = args.mtp;
    opts.mtp_fixed = args.mtp_fixed;
    opts.mtp_from = args.mtp_from.as_ref().map(|d| d.to_string_lossy().into_owned());
    opts.lookup = args.lookup;
    opts.lookup_tokens = args.lookup_tokens;
    opts.lookup_min_match = args.lookup_min_match;
    opts.lookup_memory = args.lookup_memory;
    opts.lookup_fixed = args.lookup_fixed;
    if opts.interventions.is_some() || args.load_session.is_some() {
        opts.prompt_cache = None;
    } else if let Some(p) = &args.prompt_cache {
        opts.set("prompt_cache", p)?;
    } else if args.save_session.is_some() {
        // An explicit snapshot alone should only write the file the caller named.
        opts.prompt_cache = None;
    }
    opts.prompt_cache_gb = args.prompt_cache_gb;
    opts.loras = args.loras.clone();
    opts.lora_merge = args.moss.lora_merge;
    opts.loop_adapter = Some(args.loop_adapter.clone().unwrap_or_else(|| "none".into()));
    opts.loop_depth = args.loop_depth;
    opts.loop_cd = args.loop_cd;
    opts.router_mode = args.router_mode.clone();
    opts.cold_cache_mb = args.cold_cache_mb;
    opts.gpu_cache_mb = args.gpu_cache_mb;
    let mut e = Engine::load(&args.model.to_string_lossy(), &opts)?;
    if let Some(text) = &args.iv.calibrate_text {
        e.calibrate(text)?;
    }
    if let Some(query) = &args.rerank {
        let docs = rank_documents(args)?;
        let documents = docs.iter().map(String::as_str).collect::<Vec<_>>();
        let mut rank = oxinfer::rerank::RerankOptions::default();
        rank.instruction = args.rank_instruction.as_deref();
        rank.top_n = args.top_n;
        let r = e.rerank(query, &documents, rank)?;
        print_ranking(r);
        return Ok(());
    }
    let info = e.info().clone();
    eprintln!(
        "[{} {} ({}, {}) on {}, loaded in {:.1}s, speculative {:?}]",
        info.model_type,
        info.path.display(),
        info.format,
        info.quant.as_str(),
        info.device,
        info.load_secs,
        info.speculative
    );
    if let Some((dir, n, bytes)) = e.prompt_cache_info() {
        eprintln!("[prompt cache {}: {n} snapshots, {:.2} GB]", dir.display(), bytes as f64 / 1e9);
    }
    // (`--latest-reminder` and `--task`: an error that names the flag, as in the other loops.)
    if e.chat_format().conversation_prompt(&chat::Conversation::default()).is_none() && !args.raw {
        deepseek_flags_only(args)?;
    }
    chat_config(args, e.config_mut());
    e.set_sampling({
        let mut v = SamplingParams::default();
        v.temperature = args.temperature;
        v.top_k = args.top_k;
        v.top_p = args.top_p;
        v.seed = args.seed;
        v.repetition_penalty = args.repetition_penalty.unwrap_or(1.0);
        v.min_p = args.min_p;
        v
    });
    let loaded = match &args.load_session {
        Some(p) => {
            let t = Instant::now();
            // The command promises to append to the saved context. Rendering
            // older messages here would substitute this invocation's system
            // prompt and move a new reminder before the original user turn.
            let n = e.load_session_context(p)?;
            eprintln!("[restored {n} tokens from {} in {:.3}s]", p.display(), t.elapsed().as_secs_f64());
            true
        }
        None => false,
    };
    let mut messages: Vec<Message> = Vec::new();
    let mut media = attachments(args);
    let mut turn = |e: &mut Engine, text: &str| -> Result<()> {
        let mut out = std::io::stdout();
        // (Reasoning and the reply's text are separate messages for some models, Muse Glimmer's
        // for one, with nothing printable between them: a line break where one ends and the
        // other starts, unless the text printed so far ends with one.)
        let (mut thinking, mut at_line_start) = (false, true);
        let mut print = |d: &oxinfer::engine::Delta| {
            if !d.text.is_empty() {
                if d.thinking != thinking && !at_line_start {
                    let _ = out.write_all(b"\n");
                }
                thinking = d.thinking;
                at_line_start = d.text.ends_with('\n');
            }
            let _ = out.write_all(d.text.as_bytes());
            let _ = out.flush();
            Flow::Continue
        };
        // The command line's attachments belong to the first user turn.
        let media = std::mem::take(&mut media);
        let mut base = if loaded { e.context_len() } else { 0 };
        if args.profile {
            prof::reset();
        }
        let mut reply = match (args.raw, loaded) {
            (true, true) => e.complete(text, &mut print)?,
            (true, false) => e.complete_cached(text, &mut print)?,
            (false, true) => e.send_with_media(text, &media, &mut print)?,
            (false, false) => {
                // (The first message, with the command line's blocks in their order.)
                let ordered = ordered_blocks(args) && !media.images.is_empty() && args.prompt.as_deref() == Some(text);
                messages.push(if ordered {
                    let parts = args.blocks.iter().map(|b| b.clone().map_or(Part::Image, Part::Text));
                    Message::user_parts(parts.collect(), media)
                } else {
                    Message::user(text).with_media(media)
                });
                e.chat(&messages, &mut print)?
            }
        };
        for round in 0..=5 {
            println!();
            let s = &reply.stats;
            report(s.prompt_tokens, s.prefill_secs, s.generated_tokens, s.decode_secs);
            if args.show_tokens {
                if let Some(ids) = e.session_tokens().get(base..base + s.cached_tokens + s.prompt_tokens) {
                    eprintln!("[prompt ids ({}): {ids:?}]", ids.len());
                }
                eprintln!("[output ids: {:?}]", reply.tokens);
            }
            if args.profile {
                prof::report(s.prefill_secs + s.decode_secs, s.prompt_tokens + s.generated_tokens);
                if let Some(stats) = e.cold_expert_stats() {
                    report_cold_experts(stats);
                }
            }
            if opts.interventions.is_some() {
                intervene_cli::print_feature_rows(&e.sae_features(), e.tokenizer(), e.session_tokens());
            }
            if s.cached_tokens > 0 {
                eprintln!(
                    "[{} prompt tokens reused ({} restored from the prompt cache in {:.3}s)]",
                    s.cached_tokens, s.restored_tokens, s.restore_secs
                );
            }
            if s.drafted > 0 {
                eprintln!(
                    "[speculative: {} forwards, {:.2} tok/forward, drafts accepted {}/{} = {:.0}%]",
                    s.forwards,
                    s.tokens_per_forward(),
                    s.accepted,
                    s.drafted,
                    100.0 * s.acceptance()
                );
            }
            if !loaded && !args.raw {
                let mut m = Message::assistant(reply.text).with_tool_calls(reply.tool_calls.clone());
                // (The reply goes back with its reasoning, for the chat formats whose encoder
                // keeps that of some past replies: DeepSeek V4 / V4.1 write it when tools are
                // declared or with `--keep-reasoning`, and drop it otherwise. The others
                // render a past reply without it.)
                if !reply.thinking.is_empty() {
                    m = m.with_reasoning(reply.thinking);
                }
                messages.push(m);
            }
            if reply.tool_calls.is_empty() || round == 5 {
                break;
            }
            let results = run_tools(&reply.tool_calls);
            if args.profile {
                prof::reset();
            }
            reply = if loaded {
                base = e.context_len();
                e.send_tool_results(&results, &mut print)?
            } else {
                messages.extend(results.into_iter().map(|r| Message::tool(r.name, r.content)));
                e.chat(&messages, &mut print)?
            };
        }
        let t = Instant::now();
        if e.flush_prompt_cache()? {
            eprintln!("[stored the conversation in the prompt cache in {:.3}s]", t.elapsed().as_secs_f64());
        }
        Ok(())
    };
    if args.chat {
        if let Some(prompt) = &args.prompt {
            turn(&mut e, prompt)?;
        }
        let stdin = std::io::stdin();
        loop {
            eprint!("> ");
            let mut line = String::new();
            if stdin.lock().read_line(&mut line)? == 0 {
                break;
            }
            let line = line.trim_end_matches(['\n', '\r']);
            if !line.trim().is_empty() {
                turn(&mut e, line)?;
            }
        }
    } else {
        let prompt = match &args.prompt {
            Some(p) => p.clone(),
            None => {
                let mut s = String::new();
                std::io::stdin().lock().read_to_string(&mut s)?;
                s
            }
        };
        turn(&mut e, &prompt)?;
    }
    if let Some(p) = &args.save_session {
        let t = Instant::now();
        let n = e.save_session(p)?;
        eprintln!(
            "[saved {} tokens to {} ({:.1} MB) in {:.3}s]",
            e.session_tokens().len(),
            p.display(),
            n as f64 / 1e6,
            t.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

/// `oxinfer doctor --model M` (`--doctor`): loads the model as a run would and prints
/// [`oxinfer::devcheck::report`] to stdout: the machine, the GPU backend's account of the
/// device, and the device's next-token logits against the CPU's on a short and a long prompt,
/// position by position. For a report to send when a model's text is wrong on a GPU. Fails
/// (exit code 1) when the device disagrees.
fn run_doctor(args: &Args) -> Result<()> {
    use oxinfer::engine::{Engine, EngineOptions};
    let mut opts = EngineOptions::default();
    opts.quant = args.quant;
    opts.mmap = args.mmap;
    opts.preload = args.preload;
    opts.device = args.device;
    opts.prefill_chunk = args.prefill_chunk;
    opts.cache_dir = args.cache_dir.clone();
    opts.stream_mode = match (args.stream, args.no_stream) {
        (true, _) => oxinfer::engine::StreamMode::On,
        (_, true) => oxinfer::engine::StreamMode::Off,
        _ => oxinfer::engine::StreamMode::Auto,
    };
    // (A report reads and writes nothing of the user's sessions.)
    opts.prompt_cache = None;
    // (Its own comparison, with the device left in use whatever it finds.)
    oxinfer::devcheck::set_mode(oxinfer::devcheck::Mode::Off);
    let e = match Engine::load(&args.model.to_string_lossy(), &opts) {
        Ok(e) => e,
        Err(err) => {
            // (A file the loader refuses for a tensor it does not know: which ones.)
            for l in oxinfer::devcheck::unread_tensors(&args.model) {
                println!("{l}");
            }
            return Err(err);
        }
    };
    let (report, ok) = oxinfer::devcheck::report(&e)?;
    print!("{report}");
    if !ok {
        bail!("the device does not compute this model as the CPU does");
    }
    Ok(())
}

/// Typed decisions through the engine: one distribution per request.
fn run_decide(args: &Args) -> Result<()> {
    use oxinfer::decide::{DecisionKind, DecisionRequest};
    use oxinfer::engine::{Engine, EngineOptions};
    let mut opts = EngineOptions::default();
    opts.quant = args.quant;
    opts.mmap = args.mmap;
    opts.preload = args.preload;
    opts.device = args.device;
    opts.prefill_chunk = args.prefill_chunk;
    opts.prompt_cut_min = args.prompt_cut_min;
    opts.cache_dir = args.cache_dir.clone();
    opts.decision_from = args.decision_from.clone();
    opts.loras = args.loras.clone();
    opts.lora_merge = args.moss.lora_merge;
    opts.stream_mode = match (args.stream, args.no_stream) {
        (true, _) => oxinfer::engine::StreamMode::On,
        (_, true) => oxinfer::engine::StreamMode::Off,
        _ => oxinfer::engine::StreamMode::Auto,
    };
    let mut e = Engine::load(&args.model.to_string_lossy(), &opts)?;
    let info = e.info().clone();
    let d = e
        .decision_assets()
        .context("this model has no decision assets: use a Jev or Jeff bundle or --decision-from")?;
    eprintln!(
        "[{} {} ({}, {}) on {}, loaded in {:.1}s | decision: {} ({:?}{})]",
        info.model_type,
        info.path.display(),
        info.format,
        info.quant.as_str(),
        info.device,
        info.load_secs,
        d.model_name,
        d.readout,
        match &d.adapter {
            Some(a) => format!(", LoRA r={} on {} modules, {:.0} MB", a.rank, a.modules, a.bytes as f64 / 1e6),
            None => String::new(),
        }
    );
    let (model_name, protocol) = (d.model_name.clone(), d.protocol());
    if !args.videos.is_empty() || !args.audios.is_empty() {
        bail!("decisions take images only (--image): the /v1/decide protocol has no video or audio parts");
    }
    let report = |dec: &oxinfer::decide::Decision| {
        let s = &dec.stats;
        let images = match s.images {
            0 => String::new(),
            n => format!(", {n} image(s) = {} tokens, vision {:.3}s", s.image_tokens, s.vision_secs),
        };
        eprintln!(
            "[{} {} | {} prompt tokens{images}, prefill {:.3}s ({:.0} tok/s), total {:.3}s]",
            dec.kind.as_str(),
            dec.adaptation.as_str(),
            s.prompt_tokens,
            s.prefill_secs,
            s.prefill_tok_s(),
            s.total_secs
        );
    };
    if let Some(path) = &args.decide_json {
        if !args.images.is_empty() {
            bail!("--image goes with --decide; with --decide-json, put the images in each request's state");
        }
        let text = if path.as_os_str() == "-" {
            let mut s = String::new();
            std::io::stdin().read_to_string(&mut s)?;
            s
        } else {
            std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?
        };
        let reqs: Vec<serde_json::Value> = match serde_json::from_str::<serde_json::Value>(&text) {
            Ok(serde_json::Value::Array(a)) => a,
            Ok(v) => vec![v],
            Err(_) => text
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(serde_json::from_str)
                .collect::<Result<_, _>>()
                .context("parse the requests (a JSON object, an array, or one object per line)")?,
        };
        for r in &reqs {
            let mut req = DecisionRequest::from_json(r)?;
            if req.attachments.max_soft_tokens == 0 {
                req.attachments.max_soft_tokens = args.max_soft_tokens;
            }
            let dec = e.decide(&req)?;
            println!("{}", dec.to_json(&model_name, &protocol));
            report(&dec);
        }
        return Ok(());
    }
    let kind = args.decide.as_deref().unwrap_or_default();
    let kind = DecisionKind::parse(kind).with_context(|| format!("--decide {kind}: expected noul, score or choice"))?;
    let state = args.state.clone().unwrap_or_default();
    let state = match serde_json::from_str::<serde_json::Value>(&state) {
        Ok(v @ serde_json::Value::Object(_)) => v,
        _ => serde_json::Value::String(state),
    };
    let question = args.question.clone().context("--decide needs --question")?;
    let mut req = DecisionRequest::new(kind, state, question, args.options.clone()).with_images(args.images.iter().cloned());
    req.attachments.max_soft_tokens = args.max_soft_tokens;
    let dec = e.decide(&req)?;
    let w = dec.options.iter().map(|o| o.chars().count()).max().unwrap_or(0).min(60);
    for (i, (o, p)) in dec.options.iter().zip(&dec.probabilities).enumerate() {
        let bar = "#".repeat((p * 40.0).round() as usize);
        let mark = if i == dec.best_index { '*' } else { ' ' };
        println!("{mark} {o:<w$}  {p:.4}  {bar}");
    }
    if let Some(s) = dec.expected_score() {
        println!("  expected score {s:.3}");
    }
    report(&dec);
    Ok(())
}

fn run(mut args: Args) -> Result<()> {
    *LOOKUP.lock().unwrap() = make_lookup(&args, &[], DraftSource::Lookup);
    *NGRAM.lock().unwrap() = (args.no_repeat_ngram, Vec::new());
    RAW.store(args.raw, std::sync::atomic::Ordering::Relaxed);
    TOOLS.store(args.tools, std::sync::atomic::Ordering::Relaxed);
    // ANEMLL models (meta.yaml + compiled Core ML parts) run on Core ML, not on our kernels.
    #[cfg(all(feature = "gpu", any(target_os = "macos", target_os = "ios"), target_arch = "aarch64"))]
    if anemll_cli::detect(&args.model) {
        return anemll_cli::run(&args);
    }
    let mlmodelc = |d: &std::path::Path| {
        std::fs::read_dir(d).is_ok_and(|rd| rd.flatten().any(|e| e.file_name().to_string_lossy().ends_with(".mlmodelc")))
    };
    if args.model.join("meta.yaml").is_file() && mlmodelc(&args.model) {
        bail!(
            "{}: an ANEMLL Core ML model; these run only in Apple Silicon macOS / iOS builds with the `gpu` feature",
            args.model.display()
        );
    }
    let plat = platform::detected();
    eprintln!("[platform: {}]", plat.summary());
    // Drama 3 runs on the CPU (it was not tried on a device).
    if oxinfer::fish::is_drama(&args.model) {
        if args.speak.is_none() && args.speak_file.is_none() {
            bail!("Fish Audio Drama 3 is a text-to-speech model: --speak TEXT -o out.wav (see docs/fish-drama.md)");
        }
        if matches!(args.device, platform::DevicePref::Gpu(_)) {
            bail!("Fish Audio Drama 3 runs on the CPU only (--device cpu)");
        }
        args.device = platform::DevicePref::Cpu;
    }
    // Amazon Ergo runs on the CPU (see docs/ergo.md): no device is started for it.
    if config::model_type(&args.model).is_ok_and(|m| m == "ergo") {
        if matches!(args.device, platform::DevicePref::Gpu(_)) {
            bail!("Amazon Ergo runs on the CPU only (--device cpu)");
        }
        args.device = platform::DevicePref::Cpu;
    }
    let limit = if args.dump_logits.is_some() {
        Some(0)
    } else {
        (!args.chat).then_some(args.max_tokens)
    };
    let gpu = oxinfer::gpu::init_for_reply(plat, args.device, limit)?;
    // (Again now that the device is known: how lookup's rounds are verified and what they are
    // expected to cost follow from where they run.)
    *LOOKUP.lock().unwrap() = make_lookup(&args, &[], DraftSource::Lookup);
    match gpu {
        Some(b) if b.decodes() && oxinfer::gpu::decode_enabled() => eprintln!(
            "[device: {} (prefill matmuls and, where supported, whole decode steps on the GPU)]",
            b.name()
        ),
        Some(b) if b.hybrid_decode() => eprintln!(
            "[device: {} (large prefill and decode matmuls on the GPU, host-driven generation)]",
            b.name()
        ),
        Some(b) => eprintln!("[device: {} (prefill matmuls on the GPU, everything else on the CPU)]", b.name()),
        None => eprintln!("[device: cpu]"),
    }
    // A degraded mode (kernels that failed to compile, a GPU that failed to start) was warned
    // about as it happened; repeat it after the device line so it is not lost in the load log.
    let warnings = oxinfer::gpu::warnings();
    if !warnings.is_empty() {
        eprintln!(
            "[WARNING: running degraded, slower than this hardware allows ({} warning{}: {})]",
            warnings.len(),
            if warnings.len() == 1 { "" } else { "s" },
            warnings.join("; ")
        );
    }
    // Bigger prefill chunks keep the GPU busier (577 vs 431 tok/s on E4B q4 at 1024 vs 256);
    // on the CPU `generate::CPU_PREFILL_CHUNK`.
    // (Inkling-2: big chunks for its 128 experts, see `oxinfer::inkling::default_prefill_chunk`.)
    let inkling = config::model_type(&args.model).is_ok_and(|m| oxinfer::inkling::is_model_type(&m));
    // (One rule with the engine, `generate::default_prefill_chunk`: the passes over a prompt
    // are then the same in the engine's loop and in a family's own.)
    args.prefill_chunk = Some(
        args.prefill_chunk
            .unwrap_or_else(|| oxinfer::generate::default_prefill_chunk(inkling, gpu.is_some(), device_memory(&args).limits_app())),
    );
    if oxinfer::omnigen2::is_omnigen2(&args.model) {
        if !omnigen2_cli::is_understanding(&args) {
            return omnigen2_cli::run(&args);
        }
        // Questions about images: the model's Qwen2.5-VL as a chat model.
        args = omnigen2_cli::understanding_args(args);
    }
    if let Some(path) = &args.encode_latents {
        if args.decode_latents.is_some() {
            bail!("choose one of --encode-latents and --decode-latents");
        }
        return minimax_h3_video_cli::encode_clip(&args, path);
    }
    if let Some(path) = &args.decode_latents {
        return minimax_h3_video_cli::decode_saved(&args, path);
    }
    if longcat_avatar_cli::wants(&args) {
        return longcat_avatar_cli::run(&args);
    }
    if ltx_cli::wants(&args) {
        return ltx_cli::run(&args);
    }
    if magi2_cli::wants(&args) {
        return magi2_cli::run(&args);
    }
    if moss_image_cli::wants(&args) {
        return moss_image_cli::run(&args);
    }
    if flux2_cli::wants(&args) {
        return flux2_cli::run(&args);
    }
    if kandinsky_sr_cli::wants(&args) {
        return kandinsky_sr_cli::run(&args);
    }
    if oxinfer::flux::is_flux_dir(&args.model)
        || oxinfer::flux::is_flux_gguf(&args.model)
        || oxinfer::flux::is_flux_safetensors(&args.model)
    {
        return flux_cli::run(&args);
    }
    if oxinfer::sd3::is_sd3_dir(&args.model) || oxinfer::sd3::is_sd3_gguf(&args.model) {
        return sd3_cli::run(&args);
    }
    if oxinfer::qwen_image::is_qwen_image(&args.model) {
        return qwen_image_cli::run(&args);
    }
    if oxinfer::minimax_h3::is_h3_image(&args.model) || oxinfer::minimax_h3::is_h3_image_file(&args.model) {
        return minimax_h3_cli::run(&args);
    }
    if oxinfer::minimax_h3::video::is_h3_video(&args.model) {
        return minimax_h3_video_cli::run(&args);
    }
    if oxinfer::bagel::is_bagel(&args.model) {
        return bagel_cli::run(&args);
    }
    if oxinfer::step1x::is_step1x(&args.model) {
        return step1x_cli::run(&args);
    }
    if oxinfer::sd::is_diffusers(&args.model) {
        return run_image(&args);
    }
    if oxinfer::gigaam::is_gigaam(&args.model) {
        #[cfg(feature = "media")]
        return gigaam_cli::run(&args);
        #[cfg(not(feature = "media"))]
        bail!("GigaAM from the command line needs the `media` feature (audio decoding)");
    }
    if oxinfer::rerank::is_reranker(&args.model) {
        bail!("Qwen3-Reranker takes --rerank QUERY and documents on stdin, one per line");
    }
    if args.embed || oxinfer::embed::is_embedding_model(&args.model) {
        return run_embed(&args);
    }
    if oxinfer::lfm3_omni::is_omni(&args.model) && lfm3_omni_cli::wants_speech(&args) {
        return lfm3_omni_cli::run(&args);
    }
    if args.speak.is_some()
        || args.speak_file.is_some()
        || args.decode_tokens.is_some()
        || args.snac_encode.is_some()
        || args.decode_codes.is_some()
    {
        #[cfg(feature = "media")]
        if oxinfer::zonos::is_zonos(&args.model) {
            return zonos_cli::run(&args);
        }
        #[cfg(feature = "media")]
        if oxinfer::fish::is_drama(&args.model) {
            return fish_cli::run(&args);
        }
        if oxinfer::arktts::is_arktts(&args.model) {
            return arktts_cli::run(&args);
        }
        #[cfg(feature = "media")]
        return tts_cli::run(&args);
        #[cfg(not(feature = "media"))]
        bail!("speech synthesis from the command line needs the `media` feature (audio encoding)");
    }
    if oxinfer::arktts::is_arktts(&args.model) {
        bail!(
            "{}: Audio8 TTS is a text-to-speech model: use --speak TEXT -o out.wav",
            args.model.display()
        );
    }
    #[cfg(feature = "media")]
    if oxinfer::haru::is_haru(&args.model) {
        return haru_cli::run(&args);
    }
    if oxinfer::nemotron_image::is_nemotron_image(&args.model) {
        return nemotron_image_cli::run(&args);
    }
    let model_type = config::model_type(&args.model)?;
    if model_type == "whisper" || model_type == oxinfer::cohere_asr::MODEL_TYPE || args.transcribe.is_some() {
        #[cfg(feature = "media")]
        return whisper_cli::run(&args);
        #[cfg(not(feature = "media"))]
        bail!("speech to text from the command line needs the `media` feature (audio decoding)");
    }
    if model_type == "multi_modality" {
        return janus_cli::run(&args);
    }
    let adaptable = matches!(
        model_type.as_str(),
        "gemma4" | "gemma4_text" | "gemma4_unified" | "gemma4_unified_text" | "gemma3" | "gemma3_text"
    ) || matches!(
        model_type.as_str(),
        "qwen3"
            | "qwen3_moe"
            | "qwen3_5"
            | "qwen3_5_text"
            | "qwen3_5_moe"
            | "qwen3_5_moe_text"
            | "qwen3_6"
            | "qwen3_8"
            | "qwen2"
            | "qwen2_5_vl"
            | "qwen3_vl"
            | "lfm3"
            | "lfm3_omni"
            | "llama"
            | "granite"
    ) || model_type.starts_with("minimax")
        || oxinfer::minicpm::is_model_type(&model_type)
        || oxinfer::qwen4exp::is_model_type(&model_type)
        || oxinfer::inkling::is_model_type(&model_type)
        || matches!(model_type.as_str(), "deepseek_v4" | "deepseek_v41")
        || oxinfer::glimmer::is_model_type(&model_type);
    if !args.loras.is_empty() && !adaptable {
        bail!(
            "--lora: LoRA adapters are supported for Qwen, Llama, Gemma, Muse Glimmer, Inkling-2 and DeepSeek V4 / V4.1 models, not {model_type}"
        );
    }
    // Only ordinary generation on snapshot-capable families takes the automatic cache
    // path. Diagnostics, specialized commands and explicit opt-outs keep their own runners.
    // Gemma 3 and Muse Glimmer read attachments and decode with a draft in the engine only
    // (their own runner is the plain text loop): those runs take the engine's path with
    // `--prompt-cache none` too, which then keeps no cache (`run_session` passes the option on).
    let engine_only = ((model_type.starts_with("gemma3") || oxinfer::glimmer::is_model_type(&model_type))
        && (args.draft.is_some() || !mm_request(&args).is_empty()))
        // GLM-5.4's MTP layer and images are the engine's (its own runner is the text loop).
        || (oxinfer::glm5::is_model_type(&model_type) && (args.mtp || !mm_request(&args).is_empty()));
    let generate = |args: Args, uncached: fn(Args) -> Result<()>| {
        if (args.prompt_cache.is_none() || engine_only) && validate_session(&args).is_ok() {
            run_session(&args)
        } else {
            uncached(args)
        }
    };
    match model_type.as_str() {
        "gemma4" | "gemma4_text" | "gemma4_unified" | "gemma4_unified_text" | "gemma3" | "gemma3_text" => generate(args, run_gemma),
        // Muse Glimmer: the Gemma decoder with Glimmer's attention gate and norms.
        mt if oxinfer::glimmer::is_model_type(mt) => generate(args, run_gemma),
        "qwen3" | "qwen3_moe" | "qwen3_5" | "qwen3_5_text" | "qwen3_5_moe" | "qwen3_5_moe_text" | "qwen3_6" | "qwen3_8" | "qwen2"
        | "qwen2_5_vl" | "qwen3_vl" | "lfm3" | "lfm3_omni" => generate(args, run_qwen),
        // Qwen4-Exp and Qwen4.
        mt if oxinfer::qwen4exp::is_model_type(mt) => generate(args, run_qwen),
        // The CLI also accepts base models without the chat template the engine requires.
        "llama" if !chat::Llama3Chat::matches_model(&args.model) => run_qwen(args),
        "granite" if !chat::GraniteChat::matches_model(&args.model) => run_qwen(args),
        "llama" | "granite" => generate(args, run_qwen),
        // MiniCPM5 MoE: gated attention and DeepSeek-style experts on the Qwen code path.
        mt if oxinfer::minicpm::is_model_type(mt) => generate(args, run_qwen),
        // MiniMax M2 / M2.1 / M2.5 / M2.7: the Qwen code path with MiniMax's attention norms and router.
        "minimax_m2" | "minimax_m3_vl" | "minimax_m3_vl_text" | "minimax" | "minimax_text_01" | "minimax_m1" | "minimax_vl_01" => {
            generate(args, run_qwen)
        }
        // Keep tool calls and interventions on the plain Mistral Large 4 loop,
        // matching draft selection before the model is opened (never_drafts).
        "mistral_large4" | "mistral_large4_text" if plain_only(&args) => run_mistral4(args),
        "mistral_large4" | "mistral_large4_text" => generate(args, run_mistral4),
        "deepseek_v4" | "deepseek_v41" | "ernie5_5_moe" => generate(args, run_deepseek4),
        m if oxinfer::glm5::is_model_type(m) => generate(args, run_glm5),
        m if oxinfer::longcat::is_model_type(m) => generate(args, run_longcat),
        "kimi_k3" | "kimi_k31" => generate(args, run_kimi),
        m if oxinfer::mistral5::is_model_type(m) => run_mistral5(args),
        "ergo" => generate(args, run_ergo),
        m if oxinfer::nemotron::is_model_type(m) => generate(args, run_nemotron),
        m if oxinfer::inkling::is_model_type(m) => generate(args, run_inkling),
        m if oxinfer::unlimited_ocr::is_model_type(m) || oxinfer::unlimited_svg::is_model_type(m) => unlimited_ocr_cli::run(&args),
        "ricursive" => generate(args, run_ripple),
        "raon1_nano" => generate(args, run_raon),
        "groovamusic" => bail!("{}", oxinfer::groova::STATUS),
        oxinfer::neutrino::MODEL_TYPE => bail!("{}", oxinfer::neutrino::STATUS),
        oxinfer::skycua::MODEL_TYPE => bail!("{}", oxinfer::skycua::STATUS),
        other => bail!("unsupported model_type {other}"),
    }
}

/// The direct Qwen and Gemma runners also handle cache-disabled
/// generation and logits dumps. Follow EngineOptions for GPU copies.
fn text_kv_cache(args: &Args) -> Option<oxinfer::inkling::KvCache> {
    let kv = args.kv_cache?;
    if kv == oxinfer::inkling::KvCache::Q8 && !oxinfer::gpu::kv_fmt_explicit() {
        oxinfer::gpu::set_kv_fmt(Some(kv));
    }
    Some(kv)
}

/// Attaches the `--lora` adapters to a language model (see `oxinfer::lora`), merged with
/// `--lora-merge`.
fn attach_loras<M: oxinfer::lora::Adaptable>(args: &Args, model: &mut M) -> Result<()> {
    for l in oxinfer::lora::attach_specs(model, &args.loras, &args.model, args.moss.lora_merge)? {
        eprintln!("[LoRA {}]", l.summary());
    }
    Ok(())
}

/// The system prompt in effect: `--system`, else the default one (unless `--no-system`, a raw
/// prompt, or a logits dump, which must match reference renderings without one).
fn system_prompt(args: &Args) -> Option<String> {
    if args.system.is_some() {
        return args.system.clone();
    }
    if args.no_system || args.raw || args.dump_logits.is_some() {
        return None;
    }
    Some(oxinfer::tools::default_system_prompt(args.tools))
}

fn tool_specs(args: &Args) -> Vec<oxinfer::tools::ToolSpec> {
    if args.tools { oxinfer::tools::builtin_specs() } else { Vec::new() }
}

/// The tool calls of a reply (`out`, after the prompt's `fed` tokens; `think`: as it was
/// generated), read as the engine reads them: outside the reasoning (a call the model writes
/// in its reasoning is reasoning, as the printer showed it).
fn reply_calls(
    args: &Args,
    fmt: &dyn ChatFormat,
    tok: &Tokenizer,
    think: bool,
    fed: &[u32],
    out: &[u32],
) -> Result<Vec<oxinfer::tools::ToolCall>> {
    let stream = if RAW.load(std::sync::atomic::Ordering::Relaxed) {
        TextStream::continuing(fmt, tok, fed)
    } else {
        TextStream::new(fmt, think, tok)
    };
    stream.tool_calls(fmt, tok, out, &tool_specs(args))
}

fn run_tools(calls: &[oxinfer::tools::ToolCall]) -> Vec<oxinfer::tools::ToolResult> {
    calls
        .iter()
        .map(|c| {
            let content = oxinfer::tools::run_builtin(c);
            eprintln!("[tool {}({}) -> {content}]", c.name, serde_json::Value::Object(c.arguments.clone()));
            oxinfer::tools::ToolResult::new(c.name.clone(), content)
        })
        .collect()
}

/// After a reply (generated with `think`, after the prompt's `fed` tokens), runs the built-in
/// tools it called, feeds the results back and lets the model continue, for up to 5 rounds.
/// Returns the tokens generated after the last round.
#[allow(clippy::too_many_arguments)]
fn continue_with_tools<M: oxinfer::dspark::Target>(
    args: &Args,
    model: &M,
    sess: &mut M::Sess,
    tok: &Tokenizer,
    eos: &[u32],
    fmt: &dyn ChatFormat,
    sampler: &mut Sampler,
    mut out: Vec<u32>,
    think: bool,
    fed: &[u32],
) -> Result<Vec<u32>> {
    if !args.tools {
        return Ok(out);
    }
    let (mut think, mut fed) = (think, fed.to_vec());
    for _ in 0..5 {
        let calls = reply_calls(args, fmt, tok, think, &fed, &out)?;
        if calls.is_empty() {
            break;
        }
        let results = run_tools(&calls);
        let ids = fmt.tool_results_prompt(&results, args.think).encode(tok)?;
        let t0 = Instant::now();
        let hs = prefill_parts(args, model, sess, &ids, 0, args.prefill_chunk.unwrap_or(256), &[], &[])?;
        let h = model.hidden_size();
        let logits = model.logits(&hs[hs.len() - h..], 1);
        let prefill_secs = t0.elapsed().as_secs_f64();
        let (o, n, secs) = generate(model, sess, tok, logits, sampler, eos, args.max_tokens, fmt, args.think, &ids);
        report(ids.len(), prefill_secs, n, secs);
        (out, think, fed) = (o, args.think, ids);
    }
    Ok(out)
}

/// Loads an image file (PNG, JPEG, WebP, ...) for an edit.
fn load_edit_image(path: &std::path::Path) -> Result<oxinfer::video::RgbImage> {
    #[cfg(feature = "media")]
    return oxinfer::media::Media::new().load_image(path);
    #[cfg(not(feature = "media"))]
    bail!("reading {} needs the `media` feature (image decoding)", path.display())
}

/// Keep the requested name for one image. Add a zero-based index before the
/// extension for a batch, preserving the directory and non-Unicode file names.
fn numbered_image(path: &std::path::Path, index: usize, count: usize) -> PathBuf {
    if count == 1 {
        return path.to_path_buf();
    }
    let mut name = path.file_stem().unwrap_or_default().to_os_string();
    name.push(format!("-{index}."));
    name.push(path.extension().unwrap_or_else(|| std::ffi::OsStr::new("png")));
    path.with_file_name(name)
}

/// Text-to-image and image editing with a diffusers Stable Diffusion folder.
fn run_image(args: &Args) -> Result<()> {
    use oxinfer::sd::{EditInput, EditKind, Pipeline, sched::Sampler};
    let count = args.num_images;
    if !(1..=10).contains(&count) {
        bail!("Stable Diffusion expects --num-images between 1 and 10");
    }
    let t0 = Instant::now();
    let pipe = Pipeline::load_with_loras(&args.model, &args.loras, &mut |line| eprintln!("{line}"))?;
    eprintln!(
        "[loaded diffusion pipeline in {:.2}s{}]",
        t0.elapsed().as_secs_f64(),
        if pipe.turbo { ", turbo" } else { "" }
    );
    let prompt = match &args.prompt {
        Some(p) => p.clone(),
        None => {
            let mut s = String::new();
            std::io::stdin().read_line(&mut s)?;
            s.trim().to_string()
        }
    };
    // The input of an edit: --init-image, or the first --image.
    let edit = match args.init_images.first().or(args.images.first()) {
        Some(path) => {
            let mut e = EditInput::new(load_edit_image(path)?);
            if let Some(m) = &args.mask {
                e = e.with_mask(load_edit_image(m)?);
            }
            e.strength = args.strength;
            e.image_guidance = args.image_guidance;
            Some(e)
        }
        None if args.mask.is_some() => bail!("--mask needs the image to inpaint (--init-image FILE)"),
        None => None,
    };
    let kind = match &edit {
        Some(e) => Some(pipe.edit_kind(e.mask.is_some())?),
        None => None,
    };
    let side = pipe.default_size();
    let (width, height) = match (&edit, args.size) {
        (_, Some(s)) => s,
        (Some(e), None) => pipe.edit_size(e.image.width, e.image.height),
        (None, None) => (side, side),
    };
    let sampler = match args.sampler.as_deref() {
        None => pipe.default_sampler(),
        Some(name) => Sampler::parse(name).with_context(|| format!("unknown sampler {name} (use {})", Sampler::NAMES))?,
    };
    // Turbo models: steps * strength must reach one step (strength 0.5 -> 2 steps, 1 run).
    let strength = args.strength.unwrap_or(match kind {
        Some(EditKind::Img2Img) => oxinfer::sd::DEFAULT_STRENGTH,
        _ => 1.0,
    });
    let params = {
        let mut v = pipe.params("");
        v.prompt = prompt;
        v.negative = args.negative.clone();
        let (steps, guidance) = pipe.sampling_defaults(sampler, kind, strength);
        v.steps = args.steps.unwrap_or(steps);
        v.guidance = args.guidance.unwrap_or(guidance);
        v.seed = args.seed;
        v.width = width;
        v.height = height;
        v.sampler = sampler;
        v.clip_skip = args.clip_skip.unwrap_or(1);
        v.hires_fix = oxinfer::sd::HiresFix::resolve(args.hires_fix, args.hires_scale, args.hires_steps, args.hires_strength)?;
        v.original_size = args.original_size;
        v.crops_coords_top_left = args.crops_coords_top_left;
        v.target_size = args.target_size;
        v.negative_original_size = args.negative_original_size;
        v.negative_crops_coords_top_left = args.negative_crops_coords_top_left;
        v.negative_target_size = args.negative_target_size;
        if let Some(s) = &args.prompt_syntax {
            v.prompt_syntax = oxinfer::sd::compel::PromptSyntax::parse(s)
                .with_context(|| format!("unknown --prompt-syntax {s} (use {})", oxinfer::sd::compel::PromptSyntax::NAMES))?;
        }
        v
    };
    let what = match kind {
        None => String::new(),
        Some(EditKind::Instruct) => format!(
            ", instruction edit, image guidance {}",
            args.image_guidance.unwrap_or(oxinfer::sd::DEFAULT_IMAGE_GUIDANCE)
        ),
        Some(EditKind::Img2Img) => format!(", image to image, strength {strength}"),
        Some(EditKind::Inpaint) => format!(", inpainting (inpainting UNet), strength {strength}"),
        Some(EditKind::InpaintBlend) => format!(", inpainting (mask blending), strength {strength}"),
        Some(_) => String::new(),
    };
    eprintln!(
        "[{}x{}, {} steps, guidance {}, {:?}, seed {}{}{what}]",
        width,
        height,
        params.steps,
        params.guidance,
        sampler,
        params.seed,
        if params.prompt_syntax.is_compel() {
            format!(", {} prompt syntax", params.prompt_syntax.name())
        } else {
            String::new()
        }
    );
    if let (Some(h), Some((w, hgt))) = (params.hires_fix, pipe.hires_size(&params)?) {
        eprintln!(
            "[hires fix: {}x{} -> {w}x{hgt}, strength {}, {} of {} steps, clip skip {}]",
            width,
            height,
            h.strength,
            h.denoise_steps(),
            h.steps,
            params.clip_skip
        );
    }
    let images = pipe.generate_batch(&params, edit.as_ref(), count, &mut |index, step, steps| {
        if count == 1 {
            eprint!("\r[step {step}/{steps}]");
        } else {
            eprint!("\r[image {}/{count}, step {step}/{steps}]", index + 1);
        }
        true
    })?;
    eprintln!();
    let output = args.output.clone().unwrap_or_else(|| PathBuf::from("image.png"));
    for (i, (img, tm)) in images.into_iter().enumerate() {
        let out = numbered_image(&output, i, count);
        std::fs::write(&out, oxinfer::png::encode_rgb(img.width, img.height, &img.rgb))
            .with_context(|| format!("write {}", out.display()))?;
        let seed = params.seed.wrapping_add(i as u64);
        let label = if count > 1 { format!("seed {seed} | ") } else { String::new() };
        eprintln!(
            "[{label}text {:.2}s |{} denoise {:.2}s ({} UNet passes, {:.2}s each) | decode {:.2}s | wrote {}]",
            tm.text,
            if edit.is_some() {
                format!(" encode {:.2}s |", tm.encode)
            } else {
                String::new()
            },
            tm.denoise,
            tm.unet_calls,
            tm.denoise / tm.unet_calls.max(1) as f64,
            tm.decode,
            out.display()
        );
    }
    if args.profile {
        eprint!("[time by operation]\n{}", oxinfer::sd::ops::timing::report());
        if let Some(s) = oxinfer::gpu::active().and_then(|b| b.stats()) {
            eprintln!("  gpu: {s}");
        }
    }
    if oxinfer::sd::ops::gpu_check::on() {
        eprintln!("[gpu check: {}]", oxinfer::sd::ops::gpu_check::summary());
    }
    Ok(())
}

/// Plain generation (single prompt or chat) for any model family, without attachments or drafter.
/// Attachments prepared for the first user turn: placeholder text and soft tokens.
type Mm = (String, Vec<oxinfer::mm::MmFeature>);

/// The device against the CPU on a few tokens, as an engine's load checks it: a device that
/// computes something else goes out of use before the first token (`oxinfer::devcheck`).
/// Every command-line run of a language model held directly: plain decoding, a rendered
/// conversation, and the speculative decoders (the MTP layer, a DSpark draft), whose runs
/// went unchecked and said nothing of it until December 2026 (a Qwen3.5 / 3.8 checkpoint
/// streamed from storage decodes with its MTP layer by default).
fn device_check<M: generate::TextLm + ?Sized>(args: &Args, model: &M, tok: &Tokenizer, chunk: usize) {
    if !iv_requested(&args.iv)
        && !oxinfer::devcheck::at_load(&args.model.display().to_string(), || {
            let mut ids = tok.encode(oxinfer::devcheck::PROMPT, false).ok()?.get_ids().to_vec();
            // (After `<bos>` where the tokenizer has one: `Engine::check_ids`.)
            if let Some(bos) = tok.token_to_id("<bos>") {
                ids.insert(0, bos);
            }
            oxinfer::devcheck::load_rows(model, &ids, chunk, &args.model, args.stream)
        })
    {
        eprintln!("[device: cpu (the GPU failed its self-check)]");
    }
}

fn run_text<M: oxinfer::dspark::Target + oxinfer::intervene::Host>(
    args: &Args,
    model: &M,
    tok: &Tokenizer,
    eos: &[u32],
    fmt: &dyn ChatFormat,
    mm: Mm,
) -> Result<()> {
    let chunk = args.prefill_chunk.unwrap_or(256);
    if intervene_cli::run_capture(
        &args.iv,
        model,
        tok,
        fmt,
        args.raw,
        args.think,
        args.prompt.as_deref(),
        args.output.as_deref(),
        chunk,
    )? {
        return Ok(());
    }
    device_check(args, model, tok, chunk);
    let (mm_text, mut mm_feats) = mm;
    let mut sampler = Sampler::new(args.temperature, args.top_k, args.top_p, args.seed)
        .with_repetition_penalty(args.repetition_penalty.unwrap_or(1.0))
        .with_min_p(args.min_p);
    let mut sess = model.new_session();
    let h = model.hidden_size();
    if args.chat {
        let mut first = true;
        let stdin = std::io::stdin();
        loop {
            eprint!("> ");
            let mut line = String::new();
            if stdin.lock().read_line(&mut line)? == 0 {
                break;
            }
            let line = line.trim_end_matches(['\n', '\r']);
            if line.trim().is_empty() {
                continue;
            }
            let opens = first;
            let text = if first {
                first = false;
                first_turn_prompt(fmt, args, &tool_specs(args), &fmt.user_content(&mm_text, line))?
            } else {
                next_turn_prompt(fmt, args, &tool_specs(args), line)
            };
            let ids = text.encode(tok)?;
            if args.show_tokens {
                eprintln!("[prompt ids: {ids:?}]");
            }
            let shared = if opens {
                shared_head(args, fmt, tok, &tool_specs(args), &ids)
            } else {
                0
            };
            if model.session_len(&sess) == 0
                && let Some(st) = model.iv_state(&mut sess)
            {
                intervene_cli::install(&args.iv, args.cache_dir.as_deref(), model, tok, st, &ids, chunk)?;
            }
            // The attachments belong to the first turn.
            let feats = std::mem::take(&mut mm_feats);
            let overrides = oxinfer::mm::bind(model, &mut sess, &ids, &feats)?;
            let t = Instant::now();
            let hs = prefill_parts(args, model, &mut sess, &ids, shared, chunk, &feats, &overrides)?;
            let logits = model.logits(&hs[hs.len() - h..], 1);
            let prefill_secs = t.elapsed().as_secs_f64();
            prof::reset();
            let (out, n, decode_secs) = generate(
                model,
                &mut sess,
                tok,
                logits,
                &mut sampler,
                eos,
                args.max_tokens,
                fmt,
                reply_thinks(args),
                &ids,
            );
            if args.show_tokens {
                eprintln!("[output ids: {out:?}]");
            }
            report(ids.len(), prefill_secs, n, decode_secs);
            if args.profile {
                prof::report(decode_secs, n);
            }
            continue_with_tools(args, model, &mut sess, tok, eos, fmt, &mut sampler, out, reply_thinks(args), &ids)?;
        }
        return Ok(());
    }
    let prompt = match &args.prompt {
        Some(p) => p.clone(),
        None => {
            let mut s = String::new();
            std::io::stdin().lock().read_to_string(&mut s)?;
            s
        }
    };
    let text = if args.raw {
        chat::Prompt::template(format!("{}{mm_text}{prompt}", fmt.raw_start(tok)))
    } else {
        let content = ordered_content(fmt, args, &mm_text, &prompt)?;
        first_turn_prompt(fmt, args, &tool_specs(args), &content)?
    };
    if args.print_prompt {
        print!("{text}");
        return Ok(());
    }
    let ids = text.encode(tok)?;
    if args.show_tokens {
        eprintln!("[prompt ids ({}): {ids:?}]", ids.len());
    }
    if ids.is_empty() {
        bail!("empty prompt");
    }
    let sink = match model.iv_state(&mut sess) {
        Some(st) => intervene_cli::install(&args.iv, args.cache_dir.as_deref(), model, tok, st, &ids, chunk)?,
        None => None,
    };
    let overrides = oxinfer::mm::bind(model, &mut sess, &ids, &mm_feats)?;
    let shared = shared_head(args, fmt, tok, &tool_specs(args), &ids);
    let t = Instant::now();
    let s0 = prefill_trace_start();
    let hs = prefill_parts(args, model, &mut sess, &ids, shared, chunk, &mm_feats, &overrides)?;
    let logits = model.logits(&hs[hs.len() - h..], 1);
    let prefill_secs = t.elapsed().as_secs_f64();
    prefill_trace_end(s0, ids.len(), prefill_secs);
    if args.profile {
        eprintln!("-- prefill --");
        prof::report(prefill_secs, ids.len());
    }
    if let Some(path) = &args.dump_logits {
        let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(path, bytes)?;
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        idx.sort_unstable_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
        let top = idx[..10]
            .iter()
            .map(|&i| format!("{i}:{:.3}", logits[i]))
            .collect::<Vec<_>>()
            .join(" ");
        eprintln!("[wrote {} logits to {} | top10 {top}]", logits.len(), path.display());
        eprintln!("[prefill {} tok in {:.2}s]", ids.len(), prefill_secs);
        if let Some(sink) = &sink {
            intervene_cli::print_features(sink, tok, &ids);
        }
        return Ok(());
    }
    prof::reset();
    let (out, n, decode_secs) = generate(
        model,
        &mut sess,
        tok,
        logits,
        &mut sampler,
        eos,
        args.max_tokens,
        fmt,
        reply_thinks(args),
        &ids,
    );
    if args.show_tokens {
        eprintln!("[output ids: {out:?}]");
    }
    if let Some(sink) = &sink {
        let all: Vec<u32> = ids.iter().chain(&out).copied().collect();
        intervene_cli::print_features(sink, tok, &all);
    }
    report(ids.len(), prefill_secs, n, decode_secs);
    if args.profile {
        eprintln!("-- decode --");
        prof::report(decode_secs, n);
    }
    continue_with_tools(args, model, &mut sess, tok, eos, fmt, &mut sampler, out, reply_thinks(args), &ids)?;
    Ok(())
}

/// `--chat` in the plain decoding loop (`--prompt-cache none`, no draft) for a chat format that
/// renders a conversation as a whole (DeepSeek V4 / V4.1): each turn the conversation is
/// rendered again as the format's encoder writes it ([`oxinfer::engine::conversation_ids_with`],
/// what the engine feeds), so a past reply's reasoning is where the encoder keeps it (tools
/// declared, `--keep-reasoning`) and gone where it drops it. The session goes back to what it
/// shares with the new prompt (within its rollback, else to the checkpoint taken at the end of
/// the previous prompt) and the rest is fed.
fn run_chat_rendered<M: oxinfer::dspark::CheckpointTarget + oxinfer::intervene::Host>(
    args: &Args,
    model: &M,
    tok: &Tokenizer,
    eos: &[u32],
    fmt: &dyn ChatFormat,
    mm: Mm,
) -> Result<()> {
    use oxinfer::engine::{ChatConfig, Message, SystemPrompt};
    let chunk = args.prefill_chunk.unwrap_or(256);
    if intervene_cli::run_capture(
        &args.iv,
        model,
        tok,
        fmt,
        args.raw,
        args.think,
        args.prompt.as_deref(),
        args.output.as_deref(),
        chunk,
    )? {
        return Ok(());
    }
    device_check(args, model, tok, chunk);
    let (mm_text, mm_feats) = mm;
    let mut sampler = Sampler::new(args.temperature, args.top_k, args.top_p, args.seed)
        .with_repetition_penalty(args.repetition_penalty.unwrap_or(1.0))
        .with_min_p(args.min_p);
    let mut sess = model.new_session();
    let h = model.hidden_size();
    let mut cfg = ChatConfig::default();
    chat_config(args, &mut cfg);
    // (The default system prompt tells the date: the first turn's stays.)
    cfg.system = system_prompt(args).map_or(SystemPrompt::None, SystemPrompt::Text);
    let mut messages: Vec<Message> = Vec::new();
    // The tokens the session holds.
    let mut held: Vec<u32> = Vec::new();
    let stdin = std::io::stdin();
    loop {
        eprint!("> ");
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let line = line.trim_end_matches(['\n', '\r']);
        if line.trim().is_empty() {
            continue;
        }
        // The attachments belong to the first turn.
        messages.push(if messages.is_empty() && !mm_feats.is_empty() {
            Message::user(line).with_media(attachments(args))
        } else {
            Message::user(line)
        });
        // A reply, then for up to 5 rounds the tools it calls and the reply to their results.
        for round in 0..=5 {
            let ids = oxinfer::engine::conversation_ids_with(fmt, tok, &cfg, &messages, &mut |_| Ok(mm_text.clone()))?
                .context("this chat format does not render whole conversations")?;
            if args.show_tokens {
                eprintln!("[prompt ids ({}): {ids:?}]", ids.len());
            }
            // What the session keeps: the tokens it shares with the prompt (one at least is
            // left to feed), as far back as it can go.
            let n = model.session_len(&sess);
            let common = oxinfer::snapshot::common_tokens(&held, &ids).min(ids.len() - 1);
            let keep = if common >= n { n } else { model.reachable(&sess, common) };
            if keep < n {
                if keep == 0 {
                    sess = model.new_session();
                } else {
                    model.cut_to(&mut sess, keep)?;
                }
                held.truncate(keep);
                context_cut(&held);
            }
            if keep > 0 {
                eprintln!("[{keep} prompt tokens reused]");
            }
            if model.session_len(&sess) == 0
                && let Some(st) = model.iv_state(&mut sess)
            {
                intervene_cli::install(&args.iv, args.cache_dir.as_deref(), model, tok, st, &ids, chunk)?;
            }
            let overrides = oxinfer::mm::overrides(&ids, &mm_feats, h)?;
            // The engine's parts (`prompt_parts`): the head every conversation with this
            // system prompt shares, the prompt but its last token, where the next turn comes
            // back to when the encoder writes this reply another way (a checkpoint after
            // each: the session's own rollback is shorter than most replies), then that token.
            let shared = oxinfer::engine::shared_prefix_len(fmt, tok, &cfg, &messages, &String::new, &ids);
            let t = Instant::now();
            let mut hs = Vec::new();
            for p in prompt_parts(args, model, &sess, &ids, (shared, keep, true), &mm_feats, &overrides)? {
                if !p.ids.is_empty() {
                    hs = prefill_logged(model, &mut sess, &ids[p.ids], chunk, &p.over);
                }
                if p.cut {
                    model.checkpoint(&mut sess, 2);
                }
            }
            let logits = model.logits(&hs[hs.len() - h..], 1);
            let prefill_secs = t.elapsed().as_secs_f64();
            prof::reset();
            let thinks = reply_thinks(args);
            let (out, n, decode_secs, said) = generate_reply(
                model,
                &mut sess,
                tok,
                logits,
                &mut sampler,
                eos,
                args.max_tokens,
                fmt,
                thinks,
                &ids[keep..],
            );
            if args.show_tokens {
                eprintln!("[output ids: {out:?}]");
            }
            report(ids.len() - keep, prefill_secs, n, decode_secs);
            if args.profile {
                prof::report(decode_secs, n);
            }
            let calls = if args.tools {
                reply_calls(args, fmt, tok, thinks, &ids[keep..], &out)?
            } else {
                Vec::new()
            };
            // (The reply's tokens the model has run: all but the one it stopped on, at least.)
            let ran = model.session_len(&sess).saturating_sub(ids.len()).min(out.len());
            held = ids;
            held.extend_from_slice(&out[..ran]);
            // (The reply as the engine holds one: with its reasoning in thinking mode.)
            let mut m = Message::assistant(said.text).with_tool_calls(calls.clone());
            if thinks {
                m = m.with_reasoning(said.thinking);
            }
            messages.push(m);
            if calls.is_empty() || round == 5 {
                break;
            }
            messages.extend(run_tools(&calls).into_iter().map(|r| Message::tool(r.name, r.content)));
        }
    }
    Ok(())
}

/// The session went back to the tokens `held`: so do the prompt-lookup drafter's context and
/// the one of `--no-repeat-ngram`.
fn context_cut(held: &[u32]) {
    if let Some(lk) = LOOKUP.lock().unwrap().as_mut() {
        lk.set_tokens(held);
    }
    ngram_cut(held);
}

/// The context of `--no-repeat-ngram` is the tokens `held`.
fn ngram_cut(held: &[u32]) {
    let mut g = NGRAM.lock().unwrap();
    if g.0 > 0 {
        g.1 = held.to_vec();
    }
}

/// The command line's chat settings (`--system`, `--tools`, `--think`, ...).
fn chat_config(args: &Args, c: &mut oxinfer::engine::ChatConfig) {
    use oxinfer::engine::SystemPrompt;
    c.system = match (&args.system, args.no_system) {
        (_, true) => SystemPrompt::None,
        (Some(s), _) => SystemPrompt::Text(s.clone()),
        _ => SystemPrompt::Default,
    };
    c.tools = tool_specs(args);
    c.think = args.think;
    c.reasoning_effort = args.reasoning_effort;
    c.latest_reminder = args.latest_reminder.clone();
    c.task = args.task;
    c.keep_reasoning = args.keep_reasoning;
    c.drop_reasoning = args.drop_reasoning;
    c.max_tokens = args.max_tokens;
    c.no_repeat_ngram = args.no_repeat_ngram;
}

/// The command line's attachments, as a message has them.
fn attachments(args: &Args) -> oxinfer::engine::Attachments {
    let mut media = oxinfer::engine::Attachments::default();
    media.images = args.images.clone();
    media.audios = args.audios.clone();
    media.videos = args.videos.clone();
    media.video = args.video.clone();
    media.max_soft_tokens = args.max_soft_tokens;
    media.pan_and_scan = args.pan_and_scan;
    media
}

fn run_segment(args: &Args) -> Result<()> {
    let [file] = args.images.as_slice() else {
        bail!("SAM 3 takes one --image FILE, a short phrase with -p and an optional -o mask.png");
    };
    let prompt = args
        .prompt
        .as_deref()
        .filter(|p| !p.trim().is_empty())
        .context("SAM 3 needs a short phrase, for example -p 'red bicycle'")?;
    if args.cutout && args.output.is_none() {
        bail!("--cutout requires -o FILE");
    }
    if args
        .output
        .as_ref()
        .is_some_and(|p| p == file || (p.exists() && p.canonicalize().ok() == file.canonicalize().ok()))
    {
        bail!("choose a different path for the output PNG");
    }
    let options = args.segment.unwrap_or_default();
    if options.max_masks == 0 {
        bail!("--max-masks must be positive");
    }
    if matches!(args.device, oxinfer::platform::DevicePref::Gpu(_)) {
        bail!("SAM 3 runs on the CPU. Use --device cpu or auto.");
    }
    let image = oxinfer::depth_pro::decode_image(&std::fs::read(file).with_context(|| file.display().to_string())?)?;
    let (w, h) = (image.width, image.height);
    let model = oxinfer::sam3::Sam3::load(&args.model)?;
    let instances = model.segment(&image.rgb, w, h, prompt, &options)?;
    if let Some(path) = &args.output {
        let png = oxinfer::sam3::union_png(w, h, &instances, args.cutout.then_some(&image.rgb))?;
        std::fs::write(path, png).with_context(|| path.display().to_string())?;
    }
    let data = instances
        .iter()
        .map(|m| serde_json::json!({"score":m.score,"bbox":m.bbox,"area":m.area()}))
        .collect::<Vec<_>>();
    println!(
        "{}",
        serde_json::json!({"object":"image.segmentation","width":w,"height":h,"instances":data})
    );
    Ok(())
}

fn rank_documents(args: &Args) -> Result<Vec<String>> {
    Ok(if let Some(p) = &args.prompt {
        vec![p.clone()]
    } else {
        std::io::stdin().lock().lines().collect::<std::io::Result<_>>()?
    })
}

fn print_ranking(r: oxinfer::rerank::Ranking) {
    println!(
        "{}",
        serde_json::json!({"results":r.results,"usage":{"prompt_tokens":r.prompt_tokens,"total_tokens":r.prompt_tokens}})
    );
}

/// Embeddings for the prompt or each stdin line.
fn run_embed(args: &Args) -> Result<()> {
    let t0 = Instant::now();
    let files = safetensors::ModelFiles::open(&args.model, !args.mmap)?;
    let emb = oxinfer::embed::Embedder::load(&args.model, &files, args.quant)?;
    eprintln!(
        "[loaded embedding model: dim {}, {:?} pooling{}{}, max {} tokens, prompts [{}], {:.2}s]",
        emb.dim(),
        emb.pooling,
        if emb.normalize { ", normalized" } else { "" },
        match (emb.has_sparse(), emb.has_colbert()) {
            (true, true) => ", sparse + colbert heads",
            (true, false) => ", sparse head",
            (false, true) => ", colbert head",
            _ => "",
        },
        emb.max_len,
        emb.prompts.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>().join(", "),
        t0.elapsed().as_secs_f64()
    );
    if let Some(query) = &args.rerank {
        let docs = rank_documents(args)?;
        let documents = docs.iter().map(String::as_str).collect::<Vec<_>>();
        let mut rank = oxinfer::rerank::EmbeddingRankOptions::default();
        rank.top_n = args.top_n;
        rank.dimensions = args.dim;
        rank.query_prompt_name = args.prompt_name.as_deref();
        rank.weights = args.rank_weights.unwrap_or_default();
        print_ranking(emb.rerank(query, &documents, rank)?);
        return Ok(());
    }
    if (args.sparse && !emb.has_sparse()) || (args.colbert && !emb.has_colbert()) {
        bail!("this model has no {} head", if args.sparse { "sparse" } else { "colbert" });
    }
    let fmt = |v: &[f32]| format!("[{}]", v.iter().map(|x| format!("{x}")).collect::<Vec<_>>().join(","));
    // Attachments (EmbeddingGemma 2): one embedding of them and the prompt text, if any.
    let mm = mm_request(args);
    if !mm.is_empty() {
        let t1 = Instant::now();
        let mut e = emb.embed_media(&mm, &files, args.prompt.as_deref().unwrap_or(""), args.prompt_name.as_deref())?;
        if let Some(d) = args.dim {
            e.truncate(d)?;
        }
        println!("{}", fmt(&e.dense));
        eprintln!("[1 input with attachments in {:.2}s]", t1.elapsed().as_secs_f64());
        return Ok(());
    }
    let texts: Vec<String> = match &args.prompt {
        Some(p) => vec![p.clone()],
        None => std::io::stdin()
            .lock()
            .lines()
            .collect::<std::io::Result<Vec<_>>>()?
            .into_iter()
            .filter(|l| !l.trim().is_empty())
            .collect(),
    };
    let t1 = Instant::now();
    let mut vecs = Vec::with_capacity(texts.len());
    for text in &texts {
        let e = emb.embed_with(
            oxinfer::embed::Input::Text(text),
            args.prompt_name.as_deref(),
            args.dim,
            oxinfer::embed::Outputs {
                sparse: args.sparse && !args.similarity,
                colbert: args.colbert && !args.sparse && !args.similarity,
            },
        )?;
        if args.similarity {
            vecs.push(e.dense);
            continue;
        }
        let line = if args.sparse {
            let m: serde_json::Map<String, serde_json::Value> = emb
                .sparse_tokens(&e)
                .unwrap()
                .into_iter()
                .map(|(k, w)| (k, serde_json::Value::from(w as f64)))
                .collect();
            serde_json::Value::Object(m).to_string()
        } else if args.colbert {
            format!("[{}]", e.colbert.unwrap().iter().map(|v| fmt(v)).collect::<Vec<_>>().join(","))
        } else {
            fmt(&e.dense)
        };
        println!("{line}");
    }
    if args.similarity {
        for a in &vecs {
            println!(
                "{}",
                vecs.iter()
                    .map(|b| format!("{:7.4}", oxinfer::embed::cosine(a, b)))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
        }
    }
    eprintln!("[{} texts in {:.2}s]", texts.len(), t1.elapsed().as_secs_f64());
    Ok(())
}

fn run_qwen(mut args: Args) -> Result<()> {
    let t0 = Instant::now();
    if args.mtp && args.draft.is_some() {
        bail!("choose --mtp or a DSpark --draft, not both");
    }
    if let Some(d) = &args.draft
        && d.as_os_str() != "auto"
        && !oxinfer::dspark::is_draft(d)
    {
        bail!("{}: not a DSpark draft", d.display());
    }
    let draft = if args.mtp { None } else { pick_dspark(&args)? };
    args.mmap |= args.save_quantized.is_some();
    let cfg = config::QwenConfig::load(&args.model)?;
    if cfg.is_exp() {
        // Qwen4-Exp: the n-gram table (tens of GB) is read a few rows per token, so the files are
        // always mapped; a checkpoint larger than most of RAM streams as Mistral Large 4's does.
        let size: u64 = oxinfer::safetensors::checkpoint_bytes(&args.model);
        let too_big = oxinfer::qwen4exp::too_big(&args.model);
        if too_big && !args.stream && !args.mmap && !args.no_stream {
            let budget = oxinfer::mistral4::default_stream().cache_budget.unwrap_or(0) as f64 / 1e9;
            args.cache_budget_gb = Some(args.cache_budget_gb.unwrap_or(budget));
            eprintln!(
                "[the {:.0} GB checkpoint does not fit in memory: streaming it (--stream --cache-budget-gb {:.0})]",
                size as f64 / 1e9,
                args.cache_budget_gb.unwrap()
            );
            args.stream = true;
        }
        args.mmap = true;
    } else {
        auto_stream(&mut args);
    }
    let eos = config::load_eos_ids(&args.model);
    let mut files = safetensors::ModelFiles::open(&args.model, !args.mmap)?;
    oxinfer::lamq::configure_caches(&mut files, args.router_mode.as_deref(), args.cold_cache_mb, args.gpu_cache_mb)?;
    if cfg.is_exp()
        && files.is_mlx()
        && let Some(out) = &args.save_quantized
    {
        if !args.loras.is_empty() || args.loop_adapter.is_some() || args.mtp_from.is_some() {
            bail!("--save-quantized: repack the MLX checkpoint without adapters or an external MTP layer");
        }
        return save_planned(&args, out, files, |_| Ok(()));
    }
    if let Some(out) = &args.save_quantized
        && can_plan_save(&args, &files)
    {
        load_tokenizer(&args.model)?;
        return save_planned(&args, out, files, |source| {
            let model = qwen::QwenModel::load(cfg, source, args.quant)?;
            if args.mtp || oxinfer::qwen_mtp::mtp_prefix(source).is_some() {
                model.load_mtp(source)?;
            }
            if let Some(qc) = oxinfer::qwen_vision::QwenMmConfig::load(&args.model)? {
                oxinfer::qwen_vision::QwenVisionTower::load(qc.vision, source)?;
            }
            Ok(())
        });
    }
    let mut model = qwen::QwenModel::load(cfg, &files, args.quant)?;
    if let Some(kv) = text_kv_cache(&args) {
        model.set_kv_cache(kv)?;
    }
    attach_loras(&args, &mut model)?;
    if let Some(l) = &args.loop_adapter {
        let mut lo = oxinfer::qwen4_loop::LoopOptions::default();
        lo.depth = args.loop_depth;
        lo.cd_omega = args.loop_cd;
        model.attach_loop(std::path::Path::new(l), &lo)?;
        let a = model.loop_adapter().unwrap();
        eprintln!(
            "[loop adapter: layers {}-{} run {} time{}{}]",
            a.core_start,
            a.core_end - 1,
            a.depth,
            if a.depth == 1 { " (the base model)" } else { "s" },
            if a.cd_omega() != 0.0 {
                format!(", LoopCD-Hidden omega {}", a.cd_omega())
            } else {
                String::new()
            }
        );
    }
    let tok = load_tokenizer(&args.model)?;
    let qwen2_fmt;
    let model_type = config::model_type(&args.model)?;
    let fmt: &dyn ChatFormat = if model_type.starts_with("minimax") {
        chat::minimax_for_model(&args.model)
    } else if oxinfer::minicpm::is_model_type(&model_type) {
        &chat::MiniCpmChat
    } else if model_type == "granite" {
        if !args.raw && !chat::GraniteChat::matches_model(&args.model) {
            eprintln!("[warning: the model's chat template is not Granite 4's (ChatML); prompts use the Granite 4 format anyway]");
        }
        &chat::GraniteChat
    } else if model.cfg.qk_norm {
        if model.cfg.lfm3.is_some() {
            &chat::Lfm3Chat as &dyn ChatFormat
        } else {
            if !args.raw && chat::model_template(&args.model).is_none() {
                eprintln!(
                    "[warning: the model has no chat template (a base model, or a folder without its tokenizer_config.json); \
                     prompts use Qwen's ChatML format anyway, --raw feeds the prompt as it is]"
                );
            }
            chat::QwenChat::for_model(&args.model)
        }
    } else if model.cfg.attention_bias {
        qwen2_fmt = chat::Qwen2Chat::for_model(&args.model);
        &qwen2_fmt
    } else {
        if !args.raw && !chat::Llama3Chat::matches_model(&args.model) {
            eprintln!("[warning: the model's chat template is not Llama 3's; prompts use the Llama 3 format anyway]");
        }
        chat::Llama3Chat::for_model(&args.model)
    };
    let eos = chat::with_turn_end(fmt, &tok, eos);
    eprintln!(
        "[loaded Qwen: {} layers, hidden {}, {:.1} GB checkpoint ({}), {} weights streaming {:.2} GB/token, {} threads, {:.2}s]",
        model.cfg.num_hidden_layers,
        model.cfg.hidden_size,
        files.total_bytes() as f64 / 1e9,
        if args.mmap || gpu_maps_weights() { "mmap" } else { "in RAM" },
        if files.metadata("format") == Some("gguf") {
            "GGUF".to_string()
        } else if files.is_mlx() {
            match (model.quant, model.has_packed_mlx8()) {
                (Quant::Bf16, true) => "MLX (packed 8-bit)".into(),
                (q, true) => format!("MLX ({q:?} + packed 8-bit)"),
                (q, false) => format!("MLX ({q:?})"),
            }
        } else {
            format!("{:?}", model.quant)
        },
        model.streamed_bytes() as f64 / 1e9,
        pool::threads(),
        t0.elapsed().as_secs_f64()
    );
    note_interleaved(&files);
    // The MTP layer where it is the default (`qwen_mtp::BY_DEFAULT`), unless --no-draft, a draft,
    // or a mode plain decoding serves.
    if !args.mtp
        && draft.is_none()
        && args.draft.is_none()
        && !args.no_draft
        && args.save_quantized.is_none()
        && !plain_only(&args)
        && (oxinfer::qwen_mtp::by_default(&args.model) || (args.stream && model.cfg.num_experts.unwrap_or(0) == 0))
        && oxinfer::qwen_mtp::mtp_prefix(&files).is_some()
    {
        eprintln!(
            "[MTP speculative decoding: {} (--no-draft for plain decoding)]",
            if args.stream {
                "the default when streaming, where a pass costs about the same for 1 or 9 tokens"
            } else {
                "this model's default"
            }
        );
        args.mtp = true;
    }
    // Converted checkpoints keep the MTP layer (loading it marks its tensors for writing).
    let side = match &args.mtp_from {
        Some(d) => Some(safetensors::ModelFiles::open(d, false)?),
        None => None,
    };
    let mut mtp = if args.mtp || (args.save_quantized.is_some() && oxinfer::qwen_mtp::mtp_prefix(&files).is_some()) {
        let t1 = Instant::now();
        let mut m = model.load_mtp(side.as_ref().unwrap_or(&files))?;
        if let Some(side) = &side
            && m.attach_sidecar(&model.cfg, side, model.quant)?
        {
            eprintln!("[draft head from the sidecar: {} tokens]", m.draft_head().map_or(0, |d| d.vocab()));
        }
        eprintln!(
            "[MTP layer loaded: {:.2} GB read per draft step, {:.2}s]",
            m.step_bytes(&model) as f64 / 1e9,
            t1.elapsed().as_secs_f64()
        );
        Some(m)
    } else {
        None
    };
    if let Some(out) = &args.save_quantized {
        // Keep the vision tower (loading it marks its tensors for writing).
        if let Some(qc) = oxinfer::qwen_vision::QwenMmConfig::load(&args.model)? {
            oxinfer::qwen_vision::QwenVisionTower::load(qc.vision, &files)?;
            eprintln!("[vision tower kept (bf16)]");
        }
        return save_quantized(&args.model, out, &files, model.quant);
    }
    let mm = if mm_request(&args).is_empty() {
        Default::default()
    } else {
        oxinfer::mm::prepare(&mm_request(&args), &files, model.cfg.hidden_size)?
    };
    let streamer = if args.stream {
        let mut fs = vec![&files];
        fs.extend(side.as_ref());
        let mtp = mtp.as_mut().filter(|_| args.mtp);
        let dt = default_draft_tokens(&args);
        Some(start_stream(&args, |o| oxinfer::stream::attach_qwen(&mut model, mtp, &fs, dt, o))?)
    } else {
        None
    };
    *STREAM.lock().unwrap() = streamer.clone();
    TRACE.store(args.stream_trace, std::sync::atomic::Ordering::Relaxed);
    let draft_files = open_draft(&args, draft.as_ref(), true)?;
    let draft = match &draft_files {
        Some((d, f)) => {
            let c = &model.cfg;
            load_dspark(&args, d, f, c.hidden_size, c.vocab_size, c.num_hidden_layers, model.quant, &|_| {
                Ok(())
            })?
        }
        None => None,
    };
    let r = match (&mtp, &draft) {
        (Some(m), _) if args.mtp => run_qwen_mtp(&args, &model, m, &tok, &eos, fmt, streamer.as_deref(), mm),
        (_, Some(d)) => run_dspark(&args, &model, d, &tok, &eos, fmt, streamer.as_deref(), mm),
        _ => run_text(&args, &model, &tok, &eos, fmt, mm),
    };
    if args.profile
        && let Some(cold) = files.lamq().and_then(|pack| pack.cold())
    {
        report_cold_experts(cold.stats());
    }
    if let Some(s) = &streamer
        && let Some(c) = s.cached_bytes()
    {
        eprintln!("[stream: {:.2} GB of the model files in the page cache at exit]", c as f64 / 1e9);
    }
    // The streamer reads the mapped files: stop it before they are unmapped.
    *STREAM.lock().unwrap() = None;
    if let Some(m) = &mut mtp {
        m.set_stream(None);
    }
    model.set_stream(None);
    drop(streamer);
    // The process ends here: the models' device memory and buffers go with it, without being
    // freed one by one (0.1 s for Qwen4-35B-A3B on an RTX PRO 6000). The mapped files are still
    // released (`safetensors`: their page tables dropped across threads).
    std::mem::forget(mtp);
    std::mem::forget(draft);
    std::mem::forget(model);
    r
}

fn run_mistral4(mut args: Args) -> Result<()> {
    let t0 = Instant::now();
    if args.mtp {
        bail!("Mistral Large 4 has no MTP layer: speculative decoding uses a DSpark draft (--draft)");
    }
    // DSpark: the given draft, `auto` for the one beside a GGUF model; that one is also the
    // default (`dspark::BY_DEFAULT`) unless --no-draft or a mode plain decoding serves (tool
    // calls, logits dumps, prompt printing, interventions).
    let beside = oxinfer::dspark::draft_for(&args.model);
    let plain_only = plain_only(&args);
    // (The steps run on the CPU whatever the device, so a device that prefers plain decoding
    // does not take the draft away: `dspark::Steps`, the table the download reads too.)
    let on = oxinfer::dspark::Decodes::here().for_model(&args.model);
    let draft = match &args.draft {
        Some(d) if d.as_os_str() == "auto" => Some(resolve_auto_draft(&args.model, args.cache_dir.as_deref())?),
        Some(d) if !oxinfer::dspark::is_draft(d) => bail!("{}: not a DSpark (dflash) draft GGUF", d.display()),
        Some(d) => Some(d.clone()),
        None if oxinfer::dspark::BY_DEFAULT && !args.no_draft && !plain_only && on.drafts() => beside.clone(),
        None => None,
    };
    if draft.is_none()
        && !args.no_draft
        && !plain_only
        && let Some(b) = &beside
    {
        eprintln!(
            "[a DSpark draft is beside the model ({}): --draft auto uses it]",
            b.file_name().map(|n| n.to_string_lossy()).unwrap_or_default()
        );
    }
    let cfg = config::Mistral4Config::load(&args.model)?;
    let eos = config::load_eos_ids(&args.model);
    // A checkpoint larger than most of RAM cannot be read in: it is streamed with a page-cache
    // budget of 70% of RAM (the routed experts read as they are used), unless `--no-stream` (or
    // `--mmap`) asks for plain demand paging.
    let size: u64 = oxinfer::safetensors::checkpoint_bytes(&args.model);
    if let oxinfer::pixtral::Mmproj::File(p) = &args.mmproj {
        args.mmproj = oxinfer::pixtral::Mmproj::File(resolve_file(&p.to_string_lossy(), args.cache_dir.as_deref())?);
    }
    if oxinfer::mistral4::too_big(size) && args.no_stream {
        args.mmap = true;
    }
    if oxinfer::mistral4::too_big(size) && !args.stream && !args.mmap {
        let budget = oxinfer::mistral4::default_stream().cache_budget.unwrap_or(0) as f64 / 1e9;
        args.cache_budget_gb = Some(args.cache_budget_gb.unwrap_or(budget));
        eprintln!(
            "[the {:.0} GB checkpoint does not fit in memory: streaming it (--stream --cache-budget-gb {:.0})]",
            size as f64 / 1e9,
            args.cache_budget_gb.unwrap()
        );
        args.stream = true;
    }
    args.mmap |= args.stream;
    let files = safetensors::ModelFiles::open(&args.model, !args.mmap)?;
    let mut model = oxinfer::mistral4::Mistral4Model::load(cfg, &files, args.quant)?;
    let tok = load_tokenizer(&args.model)?;
    let fmt: &dyn ChatFormat = &chat::MistralChat;
    let eos = chat::with_turn_end(fmt, &tok, eos);
    eprintln!(
        "[loaded Mistral Large 4: {} layers, hidden {}, {:.1} GB checkpoint ({}), {} weights streaming {:.2} GB/token, {} threads, {:.2}s]",
        model.cfg.num_hidden_layers,
        model.cfg.hidden_size,
        files.total_bytes() as f64 / 1e9,
        if args.mmap || gpu_maps_weights() { "mmap" } else { "in RAM" },
        if files.metadata("format") == Some("gguf") {
            "GGUF".to_string()
        } else {
            format!("{:?}", model.quant)
        },
        model.streamed_bytes() as f64 / 1e9,
        pool::threads(),
        t0.elapsed().as_secs_f64()
    );
    if let Some(out) = &args.save_quantized {
        return save_quantized(&args.model, out, &files, model.quant);
    }
    let mm = if mm_request(&args).is_empty() {
        Default::default()
    } else {
        oxinfer::mm::prepare(&mm_request(&args), &files, model.cfg.hidden_size)?
    };
    let draft_files = open_draft(&args, draft.as_ref(), true)?;
    let draft = match &draft_files {
        Some((d, f)) => {
            let c = &model.cfg;
            load_dspark(&args, d, f, c.hidden_size, c.vocab_size, c.num_hidden_layers, args.quant, &|_| {
                Ok(())
            })?
        }
        None => None,
    };
    let streamer = if args.stream {
        Some(start_stream(&args, |o| oxinfer::stream::attach_mistral4(&mut model, &files, o))?)
    } else {
        None
    };
    *STREAM.lock().unwrap() = streamer.clone();
    TRACE.store(args.stream_trace, std::sync::atomic::Ordering::Relaxed);
    let r = match &draft {
        Some(d) => run_dspark(&args, &model, d, &tok, &eos, fmt, streamer.as_deref(), mm),
        None => run_text(&args, &model, &tok, &eos, fmt, mm),
    };
    if let Some(s) = &streamer
        && let Some(c) = s.cached_bytes()
    {
        eprintln!("[stream: {:.2} GB of the model files in the page cache at exit]", c as f64 / 1e9);
    }
    *STREAM.lock().unwrap() = None;
    model.set_stream(None);
    drop(streamer);
    r
}

fn run_deepseek4(mut args: Args) -> Result<()> {
    let t0 = Instant::now();
    if args.mtp {
        bail!(
            "DeepSeek V4 speculative decoding uses a DSpark draft (--draft), not the MTP layer (ERNIE 5.5's MTP drafts are in the library only: deepseek4::ErnieMtpDecoder)"
        );
    }
    // DSpark: as for Mistral Large 4, the draft beside a GGUF model by default (not with
    // interventions, which plain decoding serves).
    let beside = oxinfer::dspark::draft_for(&args.model);
    let plain_only = plain_only(&args);
    let cfg = config::DeepSeek4Config::load(&args.model)?;
    // (V4 decodes on the CPU whatever the device, V4.1 follows it: `dspark::Steps`.)
    let on = oxinfer::dspark::Decodes::here().for_model(&args.model);
    let draft = match &args.draft {
        Some(d) if d.as_os_str() == "auto" => Some(resolve_auto_draft(&args.model, args.cache_dir.as_deref())?),
        Some(d) if !oxinfer::dspark::is_draft(d) => bail!("{}: not a DSpark (dflash) draft GGUF", d.display()),
        Some(d) => Some(d.clone()),
        None if oxinfer::dspark::BY_DEFAULT && !args.no_draft && !plain_only && on.drafts() => beside.clone(),
        None => None,
    };
    if let oxinfer::pixtral::Mmproj::File(p) = &args.mmproj {
        args.mmproj = oxinfer::pixtral::Mmproj::File(resolve_file(&p.to_string_lossy(), args.cache_dir.as_deref())?);
    }
    let draft = match draft {
        Some(_) if cfg.ernie.is_some() && args.draft.is_some() => bail!("DSpark drafts are not supported for ERNIE 5.5"),
        Some(_) if cfg.ernie.is_some() => None,
        d => d,
    };
    let name = match (cfg.v41, cfg.ernie.is_some()) {
        (true, _) => "DeepSeek V4.1",
        (_, true) => "ERNIE 5.5",
        _ => "DeepSeek V4",
    };
    let eos = config::load_eos_ids(&args.model);
    // A checkpoint larger than most of RAM is streamed with a page-cache budget of 70% of RAM,
    // unless `--no-stream` (or `--mmap`) asks for plain demand paging.
    let size: u64 = oxinfer::safetensors::checkpoint_bytes(&args.model);
    if oxinfer::deepseek4::too_big(size) && args.no_stream {
        args.mmap = true;
    }
    if oxinfer::deepseek4::too_big(size) && !args.stream && !args.mmap {
        let budget = oxinfer::deepseek4::default_stream().cache_budget.unwrap_or(0) as f64 / 1e9;
        args.cache_budget_gb = Some(args.cache_budget_gb.unwrap_or(budget));
        eprintln!(
            "[the {:.0} GB checkpoint does not fit in memory: streaming it (--stream --cache-budget-gb {:.0})]",
            size as f64 / 1e9,
            args.cache_budget_gb.unwrap()
        );
        args.stream = true;
    }
    args.mmap |= args.stream;
    let files = safetensors::ModelFiles::open(&args.model, !args.mmap)?;
    let mut model = oxinfer::deepseek4::DeepSeek4Model::load(cfg, &files, args.quant)?;
    attach_loras(&args, &mut model)?;
    let tok = load_tokenizer(&args.model)?;
    let fmt: &dyn ChatFormat = if model.cfg.v41 {
        &chat::DeepSeek41Chat
    } else if model.cfg.ernie.is_some() {
        &chat::ErnieBaseChat
    } else {
        &chat::DeepSeekChat
    };
    let eos = chat::with_turn_end(fmt, &tok, eos);
    eprintln!(
        "[loaded {name}: {} layers, hidden {}, {:.1} GB checkpoint ({}), {} weights streaming {:.2} GB/token, {} threads, {:.2}s]",
        model.cfg.num_hidden_layers,
        model.cfg.hidden_size,
        files.total_bytes() as f64 / 1e9,
        if args.mmap || gpu_maps_weights() { "mmap" } else { "in RAM" },
        if files.metadata("format") == Some("gguf") {
            "GGUF".to_string()
        } else {
            format!("{:?}", model.quant)
        },
        model.streamed_bytes() as f64 / 1e9,
        pool::threads(),
        t0.elapsed().as_secs_f64()
    );
    if let Some(out) = &args.save_quantized {
        return save_quantized(&args.model, out, &files, model.quant);
    }
    let mm = if mm_request(&args).is_empty() {
        Default::default()
    } else if !model.cfg.v41 {
        bail!("{name} takes text only here");
    } else {
        oxinfer::mm::prepare(&mm_request(&args), &files, model.cfg.hidden_size)?
    };
    // The draft (11 GB, mostly experts of which a pass reads a few) is mapped when the target
    // streams, so that its unused experts take no memory.
    let draft_files = open_draft(&args, draft.as_ref(), !args.stream)?;
    let draft = match &draft_files {
        Some((d, f)) => {
            let c = &model.cfg;
            load_dspark(&args, d, f, c.hidden_size, c.vocab_size, c.num_hidden_layers, args.quant, &|_| {
                Ok(())
            })?
        }
        None => None,
    };
    let streamer = if args.stream {
        Some(start_stream(&args, |o| oxinfer::stream::attach_deepseek4(&mut model, &files, o))?)
    } else {
        None
    };
    *STREAM.lock().unwrap() = streamer.clone();
    TRACE.store(args.stream_trace, std::sync::atomic::Ordering::Relaxed);
    // A draft nobody asked for is left where most of the experts come from storage and decoding
    // runs on the GPU (a verification pass then costs a plain step per token:
    // `dspark::ds4_default_draft_pays`).
    let plan = streamer.as_ref().map(|s| s.plan());
    let draft = match draft {
        Some(_) if args.draft.is_none() && !oxinfer::dspark::ds4_default_draft_pays(plan, model.gpu_decode()) => {
            eprintln!(
                "[DSpark draft not used: the part cache holds {:.0}% of the routed experts, so on the GPU drafts read more from storage than they save (--draft auto to draft anyway)]",
                100.0 * plan.map_or(1.0, |p| p.part_cache_share())
            );
            None
        }
        d => d,
    };
    // (DeepSeek V4 / V4.1, whose encoders render a conversation as a whole.)
    let rendered = args.chat && fmt.conversation_prompt(&chat::Conversation::default()).is_some();
    let r = match &draft {
        Some(d) if rendered => run_dspark_rendered(&args, &model, d, &tok, &eos, fmt, streamer.as_deref(), mm),
        Some(d) => run_dspark(&args, &model, d, &tok, &eos, fmt, streamer.as_deref(), mm),
        None if rendered => run_chat_rendered(&args, &model, &tok, &eos, fmt, mm),
        None => run_text(&args, &model, &tok, &eos, fmt, mm),
    };
    // (`mincore` over V4.1's 231 GB of files takes seconds: only when tracing.)
    if let Some(s) = &streamer
        && args.stream_trace
        && let Some(c) = s.cached_bytes()
    {
        eprintln!("[stream: {:.2} GB of the model files in the page cache at exit]", c as f64 / 1e9);
    }
    *STREAM.lock().unwrap() = None;
    model.set_stream(None);
    drop(streamer);
    r
}

fn run_kimi(mut args: Args) -> Result<()> {
    let t0 = Instant::now();
    if args.mtp || args.draft.is_some() {
        bail!("Kimi K3 has no speculative decoding here (no MTP layer, no DSpark draft)");
    }
    let cfg = oxinfer::kimi::KimiConfig::load(&args.model)?;
    let name = if cfg.dsa_config.is_some() { "Kimi K3.1" } else { "Kimi K3" };
    let eos = config::load_eos_ids(&args.model);
    // A checkpoint larger than most of RAM is streamed with a page-cache budget of 70% of RAM,
    // unless `--no-stream` (or `--mmap`) asks for plain demand paging.
    let size: u64 = oxinfer::safetensors::checkpoint_bytes(&args.model);
    if oxinfer::kimi::too_big(size) && args.no_stream {
        args.mmap = true;
    }
    if oxinfer::kimi::too_big(size) && !args.stream && !args.mmap {
        let budget = oxinfer::kimi::default_stream().cache_budget.unwrap_or(0) as f64 / 1e9;
        args.cache_budget_gb = Some(args.cache_budget_gb.unwrap_or(budget));
        eprintln!(
            "[the {:.0} GB checkpoint does not fit in memory: streaming it (--stream --cache-budget-gb {:.0})]",
            size as f64 / 1e9,
            args.cache_budget_gb.unwrap()
        );
        args.stream = true;
    }
    args.mmap |= args.stream;
    let files = safetensors::ModelFiles::open(&args.model, !args.mmap)?;
    let mut model = oxinfer::kimi::KimiModel::load(cfg, &files, args.quant)?;
    let tok = load_tokenizer(&args.model)?;
    let fmt: &dyn ChatFormat = &chat::KimiChat;
    let eos = chat::with_turn_end(fmt, &tok, eos);
    eprintln!(
        "[loaded {name}: {} layers, hidden {}, {:.1} GB checkpoint ({}), {} weights streaming {:.2} GB/token, {} threads, {:.2}s]",
        model.cfg.num_hidden_layers,
        model.cfg.hidden_size,
        files.total_bytes() as f64 / 1e9,
        if args.mmap || gpu_maps_weights() { "mmap" } else { "in RAM" },
        if files.metadata("format") == Some("gguf") {
            "GGUF".to_string()
        } else {
            format!("{:?}", model.quant)
        },
        model.streamed_bytes() as f64 / 1e9,
        pool::threads(),
        t0.elapsed().as_secs_f64()
    );
    if let Some(out) = &args.save_quantized {
        return save_quantized(&args.model, out, &files, model.quant);
    }
    if !mm_request(&args).is_empty() {
        bail!("{name} takes text only here (its vision tower is not read)");
    }
    let streamer = if args.stream {
        Some(start_stream(&args, |o| oxinfer::stream::attach_kimi(&mut model, &files, o))?)
    } else {
        None
    };
    *STREAM.lock().unwrap() = streamer.clone();
    TRACE.store(args.stream_trace, std::sync::atomic::Ordering::Relaxed);
    let r = run_text(&args, &model, &tok, &eos, fmt, Default::default());
    if let Some(s) = &streamer
        && let Some(c) = s.cached_bytes()
    {
        eprintln!("[stream: {:.2} GB of the model files in the page cache at exit]", c as f64 / 1e9);
    }
    *STREAM.lock().unwrap() = None;
    model.set_stream(None);
    drop(streamer);
    r
}

/// Mistral 5 Nano and Flash (see `oxinfer::mistral5`).
fn run_mistral5(mut args: Args) -> Result<()> {
    let t0 = Instant::now();
    if args.draft.as_deref().is_some_and(|d| d != "none") {
        bail!("Mistral 5 has no DSpark draft (its speculative decoding is the checkpoint's MTP head, --mtp)");
    }
    if let oxinfer::pixtral::Mmproj::File(p) = &args.mmproj {
        args.mmproj = oxinfer::pixtral::Mmproj::File(resolve_file(&p.to_string_lossy(), args.cache_dir.as_deref())?);
    }
    let cfg = oxinfer::mistral5::Mistral5Config::load(&args.model)?;
    let eos = config::load_eos_ids(&args.model);
    // A checkpoint larger than most of RAM is streamed with a page-cache budget of 70% of RAM,
    // unless `--no-stream` (or `--mmap`) asks for plain demand paging.
    let size: u64 = oxinfer::safetensors::checkpoint_bytes(&args.model);
    // (A release that a Metal device reads whole in place is kept in memory where it fits what
    // is free now: `mistral5::too_big`.)
    let native = oxinfer::mistral5::is_native_dir(&args.model);
    let (too_big, kept) = oxinfer::mistral5::too_big(size, native && !args.stream);
    if let Some(why) = kept.filter(|_| !args.no_stream && !args.mmap) {
        eprintln!("[{why}]");
    }
    if too_big && args.no_stream {
        args.mmap = true;
    }
    if too_big && !args.stream && !args.mmap {
        let budget = oxinfer::mistral5::default_stream().cache_budget.unwrap_or(0) as f64 / 1e9;
        args.cache_budget_gb = Some(args.cache_budget_gb.unwrap_or(budget));
        eprintln!(
            "[the {:.0} GB checkpoint does not fit in memory: streaming it (--stream --cache-budget-gb {:.0})]",
            size as f64 / 1e9,
            args.cache_budget_gb.unwrap()
        );
        args.stream = true;
    }
    // (A release is mapped: its MXFP4 experts are read where they are stored.)
    args.mmap |= args.stream || oxinfer::mistral5::is_native_dir(&args.model);
    let files = safetensors::ModelFiles::open(&args.model, !args.mmap)?;
    // --mtp: the checkpoint's multi-token prediction head, or the `mtp-*.gguf` beside a
    // conversion (--mtp-from). (Opened before the model, which borrows it and gives the
    // device's locks of its memory back when it goes.)
    let side = match &args.mtp_from {
        Some(p) => Some(safetensors::ModelFiles::open(p, !args.mmap)?),
        None => None,
    };
    let mut model = oxinfer::mistral5::Mistral5Model::load(cfg, &files, args.quant)?;
    if args.mtp || side.is_some() {
        let from = side.as_ref().unwrap_or(&files);
        if !oxinfer::mistral5::Mistral5Model::has_mtp_weights(from) {
            bail!("no MTP head in the checkpoint (for a GGUF model: no mtp-*.gguf file beside it; see --mtp-from)");
        }
        model.load_mtp(from)?;
        eprintln!("[MTP head: drafts up to {} tokens a round]", model.mtp_depth());
    }
    let tok = load_tokenizer(&args.model)?;
    let fmt: &dyn ChatFormat = &chat::Mistral5Chat;
    let eos = chat::with_turn_end(fmt, &tok, eos);
    let c = &model.cfg;
    let attention = c
        .blocks
        .iter()
        .filter(|b| b.mixer == oxinfer::mistral5::MixerKind::Attention)
        .count();
    eprintln!(
        "[loaded Mistral 5: {} blocks ({} recurrent, {} attention), width {}, {:.1} GB checkpoint ({}), {} weights reading {:.2} GB/token, {} threads, {:.2}s]",
        c.n_blocks(),
        c.n_blocks() - attention,
        attention,
        c.dim,
        files.total_bytes() as f64 / 1e9,
        if args.mmap || gpu_maps_weights() { "mmap" } else { "in RAM" },
        if files.metadata("format") == Some("gguf") {
            "GGUF".to_string()
        } else {
            format!("{:?}", model.quant)
        },
        model.streamed_bytes() as f64 / 1e9,
        pool::threads(),
        t0.elapsed().as_secs_f64()
    );
    if let Some(out) = &args.save_quantized {
        // The whole release: its MTP head and its vision tower too.
        if oxinfer::mistral5::Mistral5Model::has_mtp_weights(&files) {
            model.load_mtp(&files)?;
        }
        if let Some(pc) = oxinfer::pixtral::PixtralConfig::load(&args.model)? {
            oxinfer::pixtral::PixtralTower::load(pc, &files, model.cfg.dim)?;
        }
        return save_quantized(&args.model, out, &files, model.quant);
    }
    let mm = if mm_request(&args).is_empty() {
        Default::default()
    } else {
        oxinfer::mm::prepare(&mm_request(&args), &files, model.cfg.dim)?
    };
    let streamer = if args.stream {
        Some(start_stream(&args, |o| oxinfer::stream::attach_mistral5(&mut model, &files, o))?)
    } else {
        None
    };
    if let Some(note) = model.metal_note() {
        eprintln!("[Mistral 5 on Metal: {note}]");
    }
    *STREAM.lock().unwrap() = streamer.clone();
    TRACE.store(args.stream_trace, std::sync::atomic::Ordering::Relaxed);
    let r = run_text(&args, &model, &tok, &eos, fmt, mm);
    if let Some(s) = &streamer
        && let Some(c) = s.cached_bytes()
    {
        eprintln!("[stream: {:.2} GB of the model files in the page cache at exit]", c as f64 / 1e9);
    }
    *STREAM.lock().unwrap() = None;
    model.set_stream(None);
    drop(streamer);
    r
}

/// Amazon Ergo (text; see `oxinfer::ergo`). Always mapped: the routed experts (575 of the
/// release's 626 GB) are read in place, a token's experts at a time.
fn run_ergo(mut args: Args) -> Result<()> {
    let t0 = Instant::now();
    if args.mtp || args.draft.is_some() {
        bail!("Amazon Ergo has no speculative decoding with a draft here (Amazon-FMR/Ergo-dspark is not read)");
    }
    if args.stream {
        bail!(
            "Amazon Ergo is not streamed with a page-cache budget (--stream): its weights are mapped and the system's page cache keeps what it can"
        );
    }
    if args.save_quantized.is_some() {
        bail!("Amazon Ergo: --save-quantized is not supported (the experts are used as released)");
    }
    if !mm_request(&args).is_empty() {
        bail!("Amazon Ergo takes text only");
    }
    let cfg = oxinfer::ergo::ErgoConfig::load(&args.model)?;
    let eos = config::load_eos_ids(&args.model);
    args.mmap = true;
    let files = safetensors::ModelFiles::open(&args.model, false)?;
    let model = oxinfer::ergo::ErgoModel::load(cfg, &files, args.quant)?;
    let tok = load_tokenizer(&args.model)?;
    let fmt: &dyn ChatFormat = &oxinfer::ergo_chat::ErgoChat;
    let eos = chat::with_turn_end(fmt, &tok, eos);
    let (dense, routed) = model.bytes_per_token();
    eprintln!(
        "[loaded Amazon Ergo: {} layers, hidden {}, {:.1} GB checkpoint (mmap), {} experts ({} per token), a token reads {:.2} GB outside the experts ({:?}) and {:.2} GB of experts, {} threads, {:.2}s]",
        model.cfg.num_hidden_layers,
        model.cfg.hidden_size,
        files.total_bytes() as f64 / 1e9,
        if model.mxfp4 { "MXFP4" } else { "bf16" },
        model.cfg.num_experts_per_tok,
        dense as f64 / 1e9,
        model.quant,
        routed as f64 / 1e9,
        pool::threads(),
        t0.elapsed().as_secs_f64()
    );
    run_text(&args, &model, &tok, &eos, fmt, Default::default())
}

/// Ripple (text; see `oxinfer::ripple`).
fn run_ripple(mut args: Args) -> Result<()> {
    let t0 = Instant::now();
    if args.mtp || args.draft.is_some() {
        bail!("Ripple has no speculative decoding with a draft here (its DFlash2 draft is not read)");
    }
    if !mm_request(&args).is_empty() {
        bail!("Ripple takes text only");
    }
    let cfg = oxinfer::ripple::RippleConfig::load(&args.model)?;
    let eos = config::load_eos_ids(&args.model);
    // A checkpoint larger than most of RAM is streamed with a page-cache budget of 70% of RAM,
    // unless `--no-stream` (or `--mmap`) asks for plain demand paging.
    let size: u64 = oxinfer::safetensors::checkpoint_bytes(&args.model);
    if oxinfer::ripple::too_big(size) && args.no_stream {
        args.mmap = true;
    }
    if oxinfer::ripple::too_big(size) && !args.stream && !args.mmap {
        let budget = oxinfer::ripple::default_stream().cache_budget.unwrap_or(0) as f64 / 1e9;
        args.cache_budget_gb = Some(args.cache_budget_gb.unwrap_or(budget));
        eprintln!(
            "[the {:.0} GB checkpoint does not fit in memory: streaming it (--stream --cache-budget-gb {:.0})]",
            size as f64 / 1e9,
            args.cache_budget_gb.unwrap()
        );
        args.stream = true;
    }
    args.mmap |= args.stream;
    let files = safetensors::ModelFiles::open(&args.model, !args.mmap)?;
    let mut model = oxinfer::ripple::RippleModel::load(cfg, &files, args.quant)?;
    let tok = load_tokenizer(&args.model)?;
    let fmt: &dyn ChatFormat = &chat::RippleChat;
    let eos = chat::with_turn_end(fmt, &tok, eos);
    eprintln!(
        "[loaded Ripple: {} layers, hidden {}, {:.1} GB checkpoint ({}), {:?} weights streaming {:.2} GB/token, {} threads, {:.2}s]",
        model.cfg.num_hidden_layers,
        model.cfg.hidden_size,
        files.total_bytes() as f64 / 1e9,
        if args.mmap || gpu_maps_weights() { "mmap" } else { "in RAM" },
        model.quant,
        model.streamed_bytes() as f64 / 1e9,
        pool::threads(),
        t0.elapsed().as_secs_f64()
    );
    if let Some(out) = &args.save_quantized {
        return save_quantized(&args.model, out, &files, model.quant);
    }
    let streamer = if args.stream {
        Some(start_stream(&args, |o| oxinfer::stream::attach_ripple(&mut model, &files, o))?)
    } else {
        None
    };
    *STREAM.lock().unwrap() = streamer.clone();
    TRACE.store(args.stream_trace, std::sync::atomic::Ordering::Relaxed);
    let r = run_text(&args, &model, &tok, &eos, fmt, Default::default());
    if let Some(s) = &streamer
        && let Some(c) = s.cached_bytes()
    {
        eprintln!("[stream: {:.2} GB of the model files in the page cache at exit]", c as f64 / 1e9);
    }
    *STREAM.lock().unwrap() = None;
    model.set_stream(None);
    drop(streamer);
    r
}

/// Raon-1 nano (text; see `oxinfer::raon`).
fn run_raon(mut args: Args) -> Result<()> {
    let t0 = Instant::now();
    if args.mtp || args.draft.is_some() {
        bail!("Raon-1 has no speculative decoding here (its MTP layer is not read, no DSpark draft)");
    }
    if !mm_request(&args).is_empty() {
        bail!("Raon-1 takes text only");
    }
    let cfg = oxinfer::raon::RaonConfig::load(&args.model)?;
    let eos = config::load_eos_ids(&args.model);
    args.mmap |= args.stream;
    let files = safetensors::ModelFiles::open(&args.model, !args.mmap)?;
    let mut model = oxinfer::raon::RaonModel::load(cfg, &files, args.quant)?;
    let tok = load_tokenizer(&args.model)?;
    let fmt: &dyn ChatFormat = &chat::RaonChat;
    let eos = chat::with_turn_end(fmt, &tok, eos);
    eprintln!(
        "[loaded Raon-1: {} layers, hidden {}, {} streams, {:.1} GB checkpoint ({}), {:?} weights, {} threads, {:.2}s]",
        model.cfg.num_hidden_layers,
        model.cfg.hidden_size,
        model.cfg.streams(),
        files.total_bytes() as f64 / 1e9,
        if args.mmap || gpu_maps_weights() { "mmap" } else { "in RAM" },
        model.quant,
        pool::threads(),
        t0.elapsed().as_secs_f64()
    );
    if let Some(out) = &args.save_quantized {
        return save_quantized(&args.model, out, &files, model.quant);
    }
    let streamer = if args.stream {
        Some(start_stream(&args, |o| oxinfer::stream::attach_raon(&mut model, &files, o))?)
    } else {
        None
    };
    *STREAM.lock().unwrap() = streamer.clone();
    TRACE.store(args.stream_trace, std::sync::atomic::Ordering::Relaxed);
    let r = run_text(&args, &model, &tok, &eos, fmt, Default::default());
    *STREAM.lock().unwrap() = None;
    model.set_stream(None);
    drop(streamer);
    r
}

/// GLM-5.3 and GLM-5.3-Flash (text; see `oxinfer::glm5`).
fn run_glm5(mut args: Args) -> Result<()> {
    let t0 = Instant::now();
    if args.mtp || args.draft.is_some() {
        bail!("GLM-5.3: speculative decoding (--mtp, --draft) is not supported");
    }
    let cfg = oxinfer::glm5::Glm5Config::load(&args.model)?;
    let eos = config::load_eos_ids(&args.model);
    // A checkpoint larger than most of RAM is streamed with a page-cache budget of 70% of RAM,
    // unless `--no-stream` (or `--mmap`) asks for plain demand paging.
    let size: u64 = oxinfer::safetensors::checkpoint_bytes(&args.model);
    if oxinfer::glm5::too_big(size) && args.no_stream {
        args.mmap = true;
    }
    if oxinfer::glm5::too_big(size) && !args.stream && !args.mmap {
        let budget = oxinfer::glm5::default_stream().cache_budget.unwrap_or(0) as f64 / 1e9;
        args.cache_budget_gb = Some(args.cache_budget_gb.unwrap_or(budget));
        eprintln!(
            "[the {:.0} GB checkpoint does not fit in memory: streaming it (--stream --cache-budget-gb {:.0})]",
            size as f64 / 1e9,
            args.cache_budget_gb.unwrap()
        );
        args.stream = true;
    }
    args.mmap |= args.stream;
    let files = safetensors::ModelFiles::open(&args.model, !args.mmap)?;
    let mut model = oxinfer::glm5::Glm5Model::load(cfg, &files, args.quant)?;
    // Prompt lookup verifies a draft in one pass and rolls back what the model refutes: the
    // recurrent (KDA) layers of GLM-5.3-Flash cannot go back to an earlier position.
    if model.cfg.kda.iter().any(|k| *k) {
        if args.lookup == Some(true) {
            eprintln!("[--lookup is not available for GLM-5.3-Flash (its linear-attention state cannot roll back): plain decoding]");
        }
        *LOOKUP.lock().unwrap() = None;
    }
    let tok = load_tokenizer(&args.model)?;
    let fmt: &dyn ChatFormat = &chat::GlmChat;
    let eos = chat::GlmChat::stop_ids(&tok, eos);
    let c = &model.cfg;
    eprintln!(
        "[loaded {}: {} layers ({} linear attention), hidden {}, {:.1} GB checkpoint ({}), {} weights streaming {:.2} GB/token, {} threads, {:.2}s]",
        if c.hc_mult > 1 {
            "GLM-5.3-Flash"
        } else if c.looped.is_some() {
            "GLM-5.4"
        } else {
            "GLM-5.3"
        },
        c.num_hidden_layers,
        c.kda.iter().filter(|k| **k).count(),
        c.hidden_size,
        files.total_bytes() as f64 / 1e9,
        if args.mmap || gpu_maps_weights() { "mmap" } else { "in RAM" },
        if files.metadata("format") == Some("gguf") {
            "GGUF".to_string()
        } else {
            format!("{:?}", model.quant)
        },
        model.streamed_bytes() as f64 / 1e9,
        pool::threads(),
        t0.elapsed().as_secs_f64()
    );
    if let Some(out) = &args.save_quantized {
        return save_quantized(&args.model, out, &files, model.quant);
    }
    if !mm_request(&args).is_empty() {
        bail!("GLM-5.3: images and video are not supported yet (the vision tower is not read; text only)");
    }
    let streamer = if args.stream {
        Some(start_stream(&args, |o| oxinfer::stream::attach_glm5(&mut model, &files, o))?)
    } else {
        None
    };
    *STREAM.lock().unwrap() = streamer.clone();
    TRACE.store(args.stream_trace, std::sync::atomic::Ordering::Relaxed);
    let r = run_text(&args, &model, &tok, &eos, fmt, Default::default());
    if let Some(s) = &streamer
        && let Some(c) = s.cached_bytes()
    {
        eprintln!("[stream: {:.2} GB of the model files in the page cache at exit]", c as f64 / 1e9);
    }
    *STREAM.lock().unwrap() = None;
    model.set_stream(None);
    drop(streamer);
    r
}

/// Inkling-2 (see `oxinfer::inkling`).
fn run_inkling(mut args: Args) -> Result<()> {
    let t0 = Instant::now();
    // The drafter (`oxinfer::inkling_draft`): the release's MTP head with `--mtp`, or a DSpark
    // draft (unsloth's conversion of it) with `--draft`.
    let mut draft = if args.mtp {
        Some(
            oxinfer::inkling_draft::mtp_file(&args.model)
                .with_context(|| format!("--mtp: no mtp.safetensors (the release's MTP head) in {}", args.model.display()))?,
        )
    } else {
        pick_dspark(&args)?
    };
    let cfg = oxinfer::inkling::Inkling2Config::load(&args.model)?;
    let eos = config::load_eos_ids(&args.model);
    // A checkpoint larger than most of RAM is streamed with a page-cache budget of 70% of RAM,
    // unless `--no-stream` (or `--mmap`) asks for plain demand paging.
    // Where the app's memory is limited (iOS, `--memory-limit-gb`), the app's budget decides,
    // with the caches and activations beside the weights (as the engine does).
    let size: u64 = oxinfer::safetensors::checkpoint_bytes(&args.model);
    let dm = device_memory(&args);
    let kv = args.kv_cache.unwrap_or_else(oxinfer::inkling::KvCache::auto);
    let runtime = oxinfer::inkling::runtime_bytes(kv, None).saturating_sub(oxinfer::stream::DeviceMemory::APP_RESERVE);
    let app_stream = dm
        .limits_app()
        .then(|| oxinfer::stream::auto_stream_on(&dm, size, runtime))
        .flatten();
    let too_big = if dm.limits_app() {
        app_stream.is_some()
    } else {
        oxinfer::inkling::too_big(size)
    };
    if too_big && args.no_stream {
        args.mmap = true;
    }
    if too_big && !args.stream && !args.mmap {
        let budget = app_stream
            .as_ref()
            .map_or_else(oxinfer::inkling::default_stream, |o| o.clone())
            .cache_budget
            .unwrap_or(0) as f64
            / 1e9;
        args.cache_budget_gb = Some(args.cache_budget_gb.unwrap_or(budget));
        eprintln!(
            "[the {:.0} GB checkpoint does not fit in memory: streaming it (--stream --cache-budget-gb {:.0})]",
            size as f64 / 1e9,
            args.cache_budget_gb.unwrap()
        );
        args.stream = true;
    }
    args.mmap |= args.stream;
    let files = safetensors::ModelFiles::open(&args.model, !args.mmap)?;
    let mut model = oxinfer::inkling::Inkling2Model::load(cfg, &files, args.quant)?;
    model.kv = kv;
    model.gpu_budget = dm.gpu_weight_budget().map(|b| b.saturating_sub(runtime));
    attach_loras(&args, &mut model)?;
    // (Prompt lookup rolls back what the model refutes: a session goes back up to
    // `inkling::ROLLBACK` positions.)
    if let Some(lk) = LOOKUP.lock().unwrap().as_mut() {
        lk.opts.max_draft = lk.opts.max_draft.min(model.max_draft());
    }
    // A device whose sessions cannot go back runs neither lookup rounds nor drafts; one that
    // sends the drafts' captured passes to the CPU (CUDA) runs no drafts.
    if !model.can_rollback() {
        if draft.take().is_some() || args.lookup == Some(true) {
            eprintln!("[speculative decoding is not available on this device (its sessions cannot go back): plain decoding]");
        }
        *LOOKUP.lock().unwrap() = None;
    } else if !model.can_draft() && draft.take().is_some() {
        eprintln!("[draft models are not available on this device (it does not capture their streams): prompt lookup only]");
    } else if !args.mtp && args.draft.is_none() && !model.drafts_by_default() {
        // (A draft found beside the model drafts unasked on the GPU only.)
        draft = None;
    }
    let tok = load_tokenizer(&args.model)?;
    let fmt: &dyn ChatFormat = &chat::InklingChat;
    let eos = chat::with_turn_end(fmt, &tok, eos);
    let c = &model.cfg;
    eprintln!(
        "[loaded Inkling-2: {} layers ({} sliding-window), hidden {}, {:.1} GB checkpoint ({}), {:?} weights streaming {:.2} GB/token, {} threads, {:.2}s]",
        c.num_hidden_layers,
        c.sliding.iter().filter(|s| **s).count(),
        c.hidden_size,
        files.total_bytes() as f64 / 1e9,
        if args.mmap || gpu_maps_weights() { "mmap" } else { "in RAM" },
        model.quant,
        model.streamed_bytes() as f64 / 1e9,
        pool::threads(),
        t0.elapsed().as_secs_f64()
    );
    let (kv_tok, kv_win) = model.kv_bytes_per_token(model.kv);
    eprintln!(
        "[KV cache {:?}: {:.1} KB per token of context ({} layer applications of full attention), plus at most {:.0} MB for the sliding windows]",
        model.kv,
        kv_tok / 1024.0,
        model.cfg.steps().iter().filter(|s| !model.cfg.sliding[s.layer]).count(),
        kv_win / 1e6
    );
    if let Some(out) = &args.save_quantized {
        return save_quantized(&args.model, out, &files, model.quant);
    }
    let mm = if mm_request(&args).is_empty() {
        Default::default()
    } else {
        oxinfer::mm::prepare(&mm_request(&args), &files, model.cfg.hidden_size)?
    };
    let streamer = if args.stream {
        Some(start_stream(&args, |o| oxinfer::stream::attach_inkling(&mut model, &files, o))?)
    } else {
        None
    };
    *STREAM.lock().unwrap() = streamer.clone();
    TRACE.store(args.stream_trace, std::sync::atomic::Ordering::Relaxed);
    let draft_files = open_draft(&args, draft.as_ref(), true)?;
    let dr = match &draft_files {
        Some((d, f)) => {
            let c = &model.cfg;
            let layers = c.steps().len() + 1;
            let check = |dr: &oxinfer::dspark::Dspark| oxinfer::inkling::check_draft(&model, dr);
            load_dspark(&args, d, f, c.hidden_size, c.vocab_size, layers, model.quant, &check)?
        }
        None => None,
    };
    let r = match &dr {
        Some(dr) => {
            dr.set_verify_cap(model.max_draft());
            run_dspark(&args, &model, dr, &tok, &eos, fmt, streamer.as_deref(), mm)
        }
        None => run_text(&args, &model, &tok, &eos, fmt, mm),
    };
    if let Some(s) = &streamer
        && let Some(c) = s.cached_bytes()
    {
        eprintln!("[stream: {:.2} GB of the model files in the page cache at exit]", c as f64 / 1e9);
    }
    *STREAM.lock().unwrap() = None;
    model.set_stream(None);
    drop(streamer);
    r
}

// Consume the source mapping for this conversion. The temporary model
// must be gone before the writer releases the pages it has finished.
fn save_planned(
    args: &Args,
    out: &std::path::Path,
    files: safetensors::ModelFiles,
    load: impl FnOnce(&safetensors::ModelFiles) -> Result<()>,
) -> Result<()> {
    files.plan_quantized(|source| {
        load(source)?;
        save_quantized(&args.model, out, source, args.quant)
    })?;
    Ok(())
}

// The save path records which tensors the loader needs. Leave
// prepacked formats and adapter-specific loads to their own handlers.
fn can_plan_save(args: &Args, files: &safetensors::ModelFiles) -> bool {
    args.quant != Quant::Bf16
        && args.loras.is_empty()
        && args.loop_adapter.is_none()
        && args.mtp_from.is_none()
        && args.draft.is_none()
        && files.lamq().is_none()
        && Quant::stored(files).is_none()
        && files.metadata("format") != Some("gguf")
        && files.names().all(|n| {
            files
                .info(n)
                .is_some_and(|i| matches!(i.dtype.as_str(), "BF16" | "F16" | "F32" | "I64" | "I32"))
        })
}

/// Nemotron-H (`nemotron_h`), and the language model of a NeMo speech LM as a text model (see
/// `oxinfer::nemotron`; `--transcribe` runs its audio side).
fn run_nemotron(mut args: Args) -> Result<()> {
    let t0 = Instant::now();
    if args.mtp || args.draft.is_some() {
        bail!("Nemotron-H: speculative decoding (--mtp, --draft) is not supported");
    }
    args.mmap |= args.stream || args.save_quantized.is_some();
    let cfg = oxinfer::nemotron::NemotronConfig::load(&args.model)?;
    let eos = config::load_eos_ids(&args.model);
    let files = safetensors::ModelFiles::open(&args.model, !args.mmap)?;
    if let Some(out) = &args.save_quantized
        && can_plan_save(&args, &files)
    {
        load_tokenizer(&args.model)?;
        return save_planned(&args, out, files, |source| {
            oxinfer::nemotron::NemotronModel::load(cfg, source, args.quant)?;
            Ok(())
        });
    }
    let (model, streamer) = if args.stream {
        let (m, s) = oxinfer::nemotron::NemotronModel::load_streamed(cfg, &files, args.quant, stream_options(&args))?;
        eprintln!("[Nemotron-H: streamed passes run on the CPU]");
        report_stream(&s);
        (m, Some(s))
    } else {
        (oxinfer::nemotron::NemotronModel::load(cfg, &files, args.quant)?, None)
    };
    // Prompt lookup verifies a draft in one pass and rolls back what the model refutes: the
    // Mamba-2 state cannot go back to an earlier position.
    if model.cfg.blocks.contains(&oxinfer::nemotron::Block::Mamba) {
        if args.lookup == Some(true) {
            eprintln!("[--lookup is not available for Nemotron-H (its Mamba-2 state cannot roll back): plain decoding]");
        }
        *LOOKUP.lock().unwrap() = None;
    }
    let tok = load_tokenizer(&args.model)?;
    let fmt: &dyn ChatFormat = chat::NemotronChat::for_model(&args.model);
    let eos = chat::with_turn_end(fmt, &tok, eos);
    let c = &model.cfg;
    eprintln!(
        "[loaded Nemotron-H: {} blocks ({}), hidden {}, {:.1} GB checkpoint ({}), {} weights reading {:.2} GB/token, {} threads, {:.2}s]",
        c.num_hidden_layers(),
        c.describe(),
        c.hidden_size,
        files.total_bytes() as f64 / 1e9,
        if args.mmap || gpu_maps_weights() { "mmap" } else { "in RAM" },
        if files.metadata("format") == Some("gguf") {
            "GGUF".to_string()
        } else {
            format!("{:?}", model.quant)
        },
        model.streamed_bytes() as f64 / 1e9,
        pool::threads(),
        t0.elapsed().as_secs_f64()
    );
    if let Some(out) = &args.save_quantized {
        return save_quantized(&args.model, out, &files, model.quant);
    }
    if !mm_request(&args).is_empty() {
        bail!("Nemotron-H: attachments are not supported in a chat (a speech model transcribes audio with --transcribe FILE)");
    }
    *STREAM.lock().unwrap() = streamer.clone();
    TRACE.store(args.stream_trace, std::sync::atomic::Ordering::Relaxed);
    let r = run_text(&args, &model, &tok, &eos, fmt, Default::default());
    if let Some(s) = streamer
        && let Some(c) = s.cached_bytes()
    {
        eprintln!("[stream: {:.2} GB of the model files in the page cache at exit]", c as f64 / 1e9);
    }
    *STREAM.lock().unwrap() = None;
    r
}

/// The DSpark draft of a Qwen or Gemma 4 model: the one given, `auto` for the one beside the
/// model, or the one beside it that is a default (`dspark::default_draft`) unless `--no-draft`
/// or a mode plain decoding serves (tool calls, logits dumps, prompt printing, interventions). A
/// `--draft` that is not a DSpark draft (a Gemma 4 assistant) gives None.
fn pick_dspark(args: &Args) -> Result<Option<PathBuf>> {
    let beside = oxinfer::dspark::draft_for(&args.model);
    let plain_only = plain_only(args);
    let draft = match &args.draft {
        Some(d) if d.as_os_str() == "auto" => Some(resolve_auto_draft(&args.model, args.cache_dir.as_deref())?),
        Some(d) if oxinfer::dspark::is_draft(d) => Some(d.clone()),
        Some(_) => None,
        // (One rule, the load's and the download's: `dspark::default_draft_on`.)
        None if oxinfer::dspark::BY_DEFAULT && !args.no_draft && !plain_only => {
            oxinfer::dspark::default_draft_for(&args.model, args.fast_verify)
        }
        None => None,
    };
    if draft.is_none() && args.draft.is_none() && !args.no_draft && !plain_only {
        if let Some(b) = &beside {
            eprintln!(
                "[a DSpark draft is available ({}; not a default for this model): --draft auto uses it]",
                b.file_name().map(|n| n.to_string_lossy()).unwrap_or_default()
            );
        } else if oxinfer::dspark::known_drafts(&args.model).iter().any(|d| d.1)
            && let Some(repo) = oxinfer::dspark::auto_repo(&args.model)
        {
            eprintln!("[a faster DSpark draft is known for this model: --draft auto fetches {repo}]");
        }
    }
    Ok(draft)
}

/// The modes a family's own runner decodes plainly (tool calls, logits dumps, prompt printing,
/// interventions): no default draft or MTP layer there.
fn plain_only(args: &Args) -> bool {
    args.tools || args.dump_logits.is_some() || args.print_prompt || iv_requested(&args.iv)
}

/// Whether the run of model `spec` uses no default draft whatever the model, so that none is
/// fetched with it: `--save-quantized`, or a [`plain_only`] mode in a family's own runner. The
/// engine's session path (`session`, or ordinary generation without `--prompt-cache off` of the
/// families that take it) drafts with tool calls and interventions too; Mistral Large 4 (told
/// by its name here, as its default draft is) keeps its own runner for these modes.
fn never_drafts(args: &Args, spec: &str, session: bool) -> bool {
    if args.save_quantized.is_some() {
        return true;
    }
    let own_runner = !session && (args.prompt_cache.is_some() || validate_session(args).is_err());
    plain_only(args) && (own_runner || spec.to_ascii_lowercase().contains("mistral-large-4"))
}

/// Whether the run's draft was asked for (`--draft`, `--mtp`): its failure to load is then the
/// run's. One found beside the model or fetched with it that does not load or fit is left with
/// a note, and the run decodes without a draft (`dspark::load_default`).
fn draft_named(args: &Args) -> bool {
    args.draft.is_some() || args.mtp
}

/// Opens the draft at `path` (`in_memory`: read, else mapped); None for a draft nobody asked
/// for whose files do not open.
fn open_draft<'p>(args: &Args, path: Option<&'p PathBuf>, in_memory: bool) -> Result<Option<(&'p PathBuf, safetensors::ModelFiles)>> {
    let Some(d) = path else { return Ok(None) };
    let open = || safetensors::ModelFiles::open(d, in_memory);
    if draft_named(args) {
        return Ok(Some((d, open().with_context(|| format!("DSpark draft {}", d.display()))?)));
    }
    Ok(oxinfer::dspark::load_default(d, open).map(|f| (d, f)))
}

/// Loads a DSpark draft for a target of hidden size `hidden`, vocabulary `vocab` and `layers`
/// layers (`check`: what else the family asks of it). None for a draft nobody asked for that
/// does not load or fit ([`draft_named`]).
#[allow(clippy::too_many_arguments)]
fn load_dspark<'a>(
    args: &Args,
    path: &std::path::Path,
    files: &'a safetensors::ModelFiles,
    hidden: usize,
    vocab: usize,
    layers: usize,
    quant: oxinfer::model::Quant,
    check: &dyn Fn(&oxinfer::dspark::Dspark<'a>) -> Result<()>,
) -> Result<Option<oxinfer::dspark::Dspark<'a>>> {
    let t = Instant::now();
    let load = || -> Result<oxinfer::dspark::Dspark<'a>> {
        let dr = oxinfer::dspark::Dspark::load(path, files, hidden, vocab, quant)?;
        dr.check_layers(layers)?;
        check(&dr)?;
        Ok(dr)
    };
    let dr = if draft_named(args) {
        load().with_context(|| format!("DSpark draft {}", path.display()))?
    } else {
        match oxinfer::dspark::load_default(path, load) {
            Some(dr) => dr,
            None => return Ok(None),
        }
    };
    eprintln!(
        "[DSpark draft {}: {} layers, block {} ({} drafts), {:.2} GB read per draft pass, {:.2}s]",
        path.file_name().map(|n| n.to_string_lossy()).unwrap_or_default(),
        dr.cfg.n_layers,
        dr.cfg.block_size,
        dr.cfg.max_draft(),
        dr.pass_bytes() as f64 / 1e9,
        t.elapsed().as_secs_f64()
    );
    Ok(Some(dr))
}

static TRACE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The run continues its prompt as it is (`--raw`): a reply is read from where the prompt ends
/// ([`TextStream::continuing`]), not from a chat template's generation prompt.
static RAW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The run declares the built-in tools (`--tools`): replies are read with them
/// ([`TextStream::with_tools`]).
static TOOLS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The tools a reply's prompt declared ([`TOOLS`]).
fn declared_tools() -> Vec<oxinfer::tools::ToolSpec> {
    if TOOLS.load(std::sync::atomic::Ordering::Relaxed) {
        oxinfer::tools::builtin_specs()
    } else {
        Vec::new()
    }
}

/// The prompt-lookup drafter of plain decoding (`--lookup`), whose context is the session's
/// tokens.
static LOOKUP: std::sync::Mutex<Option<oxinfer::lookup::Lookup>> = std::sync::Mutex::new(None);

/// `--no-repeat-ngram`: the size of the banned n-grams (0: off) and the tokens of the context so
/// far (what was fed and generated, across the turns of a chat).
static NGRAM: std::sync::Mutex<(usize, Vec<u32>)> = std::sync::Mutex::new((0, Vec::new()));

/// Before a reply: `fed` joins the context and the sampler bans the n-grams in it.
fn ngram_begin(sampler: &mut Sampler, fed: &[u32]) {
    let mut g = NGRAM.lock().unwrap();
    if g.0 > 0 {
        g.1.extend_from_slice(fed);
        let f = oxinfer::sampler::NoRepeatNgram::new(g.0, &g.1, None);
        sampler.set_guide(Some(Box::new(f)), None);
    }
}

/// After a reply: its tokens join the context.
fn ngram_end(sampler: &mut Sampler, tokens: &[u32]) {
    let mut g = NGRAM.lock().unwrap();
    if g.0 > 0 {
        g.1.extend_from_slice(tokens);
        sampler.set_guide(None, None);
    }
}

/// Whether the rounds of `drafter` verify on the fast kernels (`--exact-verify`,
/// `--fast-verify`, or the drafter's default where the run decodes).
fn fast_verify_of(args: &Args, drafter: DraftSource) -> bool {
    oxinfer::spec_cost::fast_verify_for(drafter, args.fast_verify, args.fast_verify_all)
}

/// The prompt-lookup drafter the options ask for, for rounds of its own (`DraftSource::Lookup`)
/// or inside the rounds of another drafter's decoder, which are verified as that drafter's.
fn make_lookup(args: &Args, stop: &[u32], rounds: DraftSource) -> Option<oxinfer::lookup::Lookup> {
    args.lookup.unwrap_or(oxinfer::lookup::BY_DEFAULT).then(|| {
        oxinfer::lookup::Lookup::new({
            let mut v = oxinfer::lookup::LookupOptions::default();
            v.max_draft = args.lookup_tokens.unwrap_or(oxinfer::lookup::DEFAULT_MAX_DRAFT);
            v.min_match = args.lookup_min_match.unwrap_or(2);
            v.memory = args.lookup_memory;
            v.cost_aware = !args.lookup_fixed;
            v.fast_verify = fast_verify_of(args, rounds);
            v.stop = stop.to_vec();
            v
        })
    })
}

/// The active weight streamer, for the per-token trace of plain decoding.
static STREAM: std::sync::Mutex<Option<std::sync::Arc<oxinfer::stream::Streamer>>> = std::sync::Mutex::new(None);

/// Draft tokens per round by default: more when streaming, where verifying 9 tokens costs about
/// as much as verifying 1.
fn default_draft_tokens(args: &Args) -> usize {
    args.draft_tokens.unwrap_or(if args.stream { 8 } else { 3 })
}

fn stream_options(args: &Args) -> oxinfer::stream::StreamOptions {
    use oxinfer::stream::StreamOptions;
    let mut opts = StreamOptions::default().with_env();
    opts.cache_budget = args.cache_budget_gb.map(|g| (g * 1e9) as u64);
    opts.resident_bytes = args.resident_mb.map(|m| m << 20);
    if let Some(p) = args.prefetch_mb {
        opts.prefetch_bytes = p << 20;
    }
    opts.resident_mode = args.resident_mode;
    if let Some(f) = args.flash_mbps {
        opts.flash_bytes_per_sec = Some(f * 1e6);
    }
    if let Some(io) = args.stream_io {
        opts.io = io;
    }
    if let Some(m) = args.expert_cache_mb {
        opts.part_cache_bytes = Some(m << 20);
    }
    opts.predict_experts = args.expert_predict;
    opts.cold_start = args.cold_start;
    if let Some(n) = args.stream_threads {
        opts.io_threads = n;
        opts.demand_threads = n;
    }
    opts
}

/// Starts weight streaming for `--stream` (`attach` hooks the model up with the options) and
/// prints the plan.
fn start_stream(
    args: &Args,
    attach: impl FnOnce(oxinfer::stream::StreamOptions) -> Result<std::sync::Arc<oxinfer::stream::Streamer>>,
) -> Result<std::sync::Arc<oxinfer::stream::Streamer>> {
    let s = attach(stream_options(args))?;
    report_stream(&s);
    Ok(s)
}

fn report_stream(s: &oxinfer::stream::Streamer) {
    let plan = s.plan();
    let o = s.options();
    let resident: Vec<&str> = plan.units.iter().filter(|u| u.2).map(|u| u.0.as_str()).collect();
    eprintln!(
        "[stream: {} units, {:.2} GB resident ({}), {:.2} GB streamed per pass, prefetch {} MB, {}{}, io {:?}, set-up {:.2}s]",
        plan.units.len(),
        plan.resident_bytes as f64 / 1e9,
        if resident.len() > 6 {
            format!("{}, ... {} units", resident[..4].join(", "), resident.len())
        } else {
            resident.join(", ")
        },
        plan.streamed_bytes as f64 / 1e9,
        o.prefetch_bytes >> 20,
        match (o.cache_budget, o.resident_bytes) {
            (_, Some(_)) | (Some(_), None) => format!("{:?} resident, streamed units evicted after use", o.resident_mode),
            _ => "no budget (the OS page cache decides)".into(),
        },
        match o.flash_bytes_per_sec {
            Some(r) => format!(", flash emulated at {:.0} MB/s", r / 1e6),
            None => String::new(),
        },
        o.io,
        plan.setup.as_secs_f64()
    );
    if plan.part_bytes > 0 {
        eprintln!(
            "[stream: {:.2} GB of routed experts read on demand, {:.2} GB of page cache keeps the recently used ones{}]",
            plan.part_bytes as f64 / 1e9,
            plan.part_cache_bytes as f64 / 1e9,
            if plan.warm_part_bytes > 0 {
                format!(" ({:.2} GB of them already cached)", plan.warm_part_bytes as f64 / 1e9)
            } else {
                String::new()
            }
        );
    }
    if plan.unmapped_bytes > 0 {
        eprintln!(
            "[stream: warning: {:.2} GB of weights are copies in RAM, not read from the file]",
            plan.unmapped_bytes as f64 / 1e9
        );
    }
    if plan.resident_failures > 0 {
        eprintln!("[stream: {} resident units could not be locked or copied]", plan.resident_failures);
    }
}

/// A part of a prompt fed as passes of its own: the positions in the prompt's ids, the soft
/// tokens among them (at positions in the part), and whether a cut follows it (the place of a
/// checkpoint, for the loops that take them).
struct PromptPart {
    ids: std::ops::Range<usize>,
    over: Vec<(usize, Vec<f32>)>,
    cut: bool,
}

/// The parts the prompt `ids`, whose first `skip` tokens the session holds, is fed in: what the
/// engine feeds a prompt in, so that this loop runs the engine's passes and gives its logits
/// (the kernels of a pass, and so its rounding, follow from its length). A session that keeps
/// checkpoints (`TextLm::cuts_prompts`: DeepSeek V4 / V4.1, Inkling-2, a Qwen or GLM-5 model
/// with recurrent layers), and one whose state is cut back to any position (`plain`: not an
/// MTP head's; `TextLm::reads_in_parts`: Gemma, a model on the Qwen path without recurrent
/// layers), is cut at `generate::prompt_cuts`: after the `shared` tokens
/// every conversation with this system prompt starts with ([`shared_head`]; 0 past the first
/// turn) and before the last token, where the session then holds `--prompt-cut-min` tokens or
/// more. Another session, and any with interventions (which the
/// engine also feeds a whole prompt), takes one part. `overrides` are the soft tokens at
/// positions in `ids`, of the attachments `feats`.
fn prompt_parts<M: generate::TextLm + ?Sized>(
    args: &Args,
    model: &M,
    sess: &M::Sess,
    ids: &[u32],
    (shared, skip, plain): (usize, usize, bool),
    feats: &[oxinfer::mm::MmFeature],
    overrides: &[(usize, Vec<f32>)],
) -> Result<Vec<PromptPart>> {
    let parts = model.cuts_prompts(sess) || (plain && model.reads_in_parts(sess));
    let cuts: Vec<usize> = if parts && !iv_requested(&args.iv) {
        // (Images with position tables of the session's, Qwen's: no cut past the first.)
        let spans = !feats.is_empty() && !oxinfer::mm::vision_spans(ids, feats)?.is_empty();
        let limit = overrides.first().map(|o| o.0).filter(|_| spans);
        // (No cut with fewer than `min` tokens of the session's before it: the engine's rule,
        // `generate::prompt_cuts_min`. `ids` come after the session's tokens but `skip`.)
        let chunk = model.prefill_chunk(args.prefill_chunk.unwrap_or(256));
        let min = args.prompt_cut_min.unwrap_or(0).min(chunk);
        let base = model.session_len(sess).saturating_sub(skip);
        let mut cuts = generate::prompt_cuts_min(shared, &[], skip, ids.len(), limit, 0);
        cuts.retain(|&b| base + b >= min);
        cuts
    } else {
        Vec::new()
    };
    let over = |from: usize, to: usize| -> Vec<(usize, Vec<f32>)> {
        let part = overrides.iter().filter(|o| o.0 >= from && o.0 < to);
        part.map(|(p, e)| (p - from, e.clone())).collect()
    };
    let mut parts = Vec::new();
    let mut from = skip;
    for b in cuts {
        parts.push(PromptPart {
            ids: from..b,
            over: over(from, b),
            cut: true,
        });
        from = b;
    }
    parts.push(PromptPart {
        ids: from..ids.len(),
        over: over(from, ids.len()),
        cut: false,
    });
    Ok(parts)
}

/// How many tokens of the first prompt `ids` every conversation with the command line's system
/// prompt and tools starts with (`engine::shared_prefix_len`, the engine's own count): the
/// first cut of [`prompt_parts`]. 0 for a raw prompt, which the engine feeds as a completion.
fn shared_head(args: &Args, fmt: &dyn ChatFormat, tok: &Tokenizer, tools: &[oxinfer::tools::ToolSpec], ids: &[u32]) -> usize {
    use oxinfer::engine::{ChatConfig, Message, SystemPrompt};
    if args.raw {
        return 0;
    }
    let mut cfg = ChatConfig::default();
    chat_config(args, &mut cfg);
    cfg.tools = tools.to_vec();
    cfg.system = system_prompt(args).map_or(SystemPrompt::None, SystemPrompt::Text);
    oxinfer::engine::shared_prefix_len(fmt, tok, &cfg, &[Message::user("")], &String::new, ids)
}

/// [`prefill_logged`] of a whole prompt in the parts of [`prompt_parts`] (`shared`:
/// [`shared_head`] of a conversation's first prompt, 0 for a later turn's); the hidden states
/// of the last part.
#[allow(clippy::too_many_arguments)]
fn prefill_parts<M: generate::TextLm + ?Sized>(
    args: &Args,
    model: &M,
    sess: &mut M::Sess,
    ids: &[u32],
    shared: usize,
    chunk: usize,
    feats: &[oxinfer::mm::MmFeature],
    overrides: &[(usize, Vec<f32>)],
) -> Result<Vec<f32>> {
    let mut hs = Vec::new();
    for p in prompt_parts(args, model, sess, ids, (shared, 0, true), feats, overrides)? {
        if !p.ids.is_empty() {
            hs = prefill_logged(model, sess, &ids[p.ids], chunk, &p.over);
        }
    }
    Ok(hs)
}

/// [`generate::prefill`] that, for a prompt of 16k tokens or more, prints a line after each chunk
/// (tokens done, time so far, the rate of that chunk): a long prompt on a streamed checkpoint
/// takes hours, and the rate falls as the context grows.
fn prefill_logged<M: generate::TextLm + ?Sized>(
    model: &M,
    sess: &mut M::Sess,
    ids: &[u32],
    chunk: usize,
    overrides: &[(usize, Vec<f32>)],
) -> Vec<f32> {
    if ids.len() < 16384 {
        return generate::prefill(model, sess, ids, chunk, overrides);
    }
    let t0 = Instant::now();
    let mut last = (0usize, t0);
    let mut hook = |done: usize, total: usize| {
        if done > last.0 {
            let now = Instant::now();
            let rate = (done - last.0) as f64 / now.duration_since(last.1).as_secs_f64().max(1e-9);
            eprintln!(
                "[prefill {done}/{total} tokens, {:.0}s, {rate:.1} tok/s for the last {}]",
                now.duration_since(t0).as_secs_f64(),
                done - last.0
            );
            last = (done, now);
        }
    };
    generate::with_prefill_progress(&mut hook, || generate::prefill(model, sess, ids, chunk, overrides))
}

/// The streaming statistics before a prefill, when `--stream-trace` prints them.
fn prefill_trace_start() -> Option<(std::sync::Arc<oxinfer::stream::Streamer>, oxinfer::stream::StreamStats)> {
    if !TRACE.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    let s = STREAM.lock().unwrap().clone()?;
    let st = s.stats();
    Some((s, st))
}

/// `--stream-trace`: one line of streaming statistics for a prefill of `tokens` tokens.
fn prefill_trace_end(start: Option<(std::sync::Arc<oxinfer::stream::Streamer>, oxinfer::stream::StreamStats)>, tokens: usize, secs: f64) {
    if let Some((s, s0)) = start {
        eprintln!("[prefill: {}]", stream_line(&(s.stats() - s0), tokens, secs));
    }
}

/// One line of streaming statistics for `steps` decoding steps (`--stream-trace` and summaries).
fn stream_line(d: &oxinfer::stream::StreamStats, tokens: usize, secs: f64) -> String {
    let parts = if d.parts > 0 {
        let pre = if d.parts_prefetched > 0 {
            format!(", {} guessed ahead, {} of them used", d.parts_prefetched, d.parts_prefetch_used)
        } else {
            String::new()
        };
        format!(", experts {} ({} cached{pre})", d.parts, d.parts_cached)
    } else {
        String::new()
    };
    format!(
        "{tokens} tok in {:.2}s: read {:.2} GB from storage, {:.2} GB cache hits, stalled {:.2}s ({:.0}%), reader busy {:.2}s (throttled {:.2}s), evicting {:.2}s{parts}",
        secs,
        d.bytes_read as f64 / 1e9,
        d.bytes_cached as f64 / 1e9,
        d.stall.as_secs_f64(),
        100.0 * d.stall.as_secs_f64() / secs.max(1e-9),
        d.io_busy.as_secs_f64(),
        d.throttled.as_secs_f64(),
        d.evict_time.as_secs_f64()
    )
}

/// Generation (single prompt or chat) with MTP speculative decoding.
#[allow(clippy::too_many_arguments)]
fn run_qwen_mtp(
    args: &Args,
    model: &qwen::QwenModel,
    mtp: &oxinfer::qwen_mtp::QwenMtp,
    tok: &Tokenizer,
    eos: &[u32],
    fmt: &dyn ChatFormat,
    stream: Option<&oxinfer::stream::Streamer>,
    mm: Mm,
) -> Result<()> {
    use oxinfer::qwen_mtp::{MtpDecoder, MtpOptions};
    let (mm_text, mut mm_feats) = mm;
    if args.tools || args.dump_logits.is_some() || args.print_prompt {
        bail!("--mtp does not combine with --tools, --dump-logits or --print-prompt");
    }
    let opts = {
        let mut v = MtpOptions::default();
        v.draft_tokens = default_draft_tokens(args);
        v.adaptive = !args.mtp_fixed;
        v.stop = eos.to_vec();
        v.cost_aware = !args.mtp_fixed && args.mtp_cost.unwrap_or(true);
        // Long drafts stay exact (the decode kernels are also faster than the GEMM at 8-15 tokens).
        v.exact = true;
        v.fast_verify = fast_verify_of(args, DraftSource::Mtp);
        v
    };
    eprintln!(
        "[MTP speculative decoding: {} draft tokens{}, {}{}]",
        opts.draft_tokens,
        if opts.cost_aware {
            " max (cost-aware)"
        } else if opts.adaptive {
            " max (adaptive)"
        } else {
            ""
        },
        if args.temperature > 0.0 { "sampled" } else { "greedy" },
        if opts.fast_verify {
            ", fast verification"
        } else {
            ", exact verification"
        }
    );
    let mut sampler = Sampler::new(args.temperature, args.top_k, args.top_p, args.seed)
        .with_repetition_penalty(args.repetition_penalty.unwrap_or(1.0))
        .with_min_p(args.min_p);
    device_check(args, model, tok, args.prefill_chunk.unwrap_or(256));
    let mut dec = MtpDecoder::new(model, mtp, opts);
    dec.lookup = make_lookup(args, eos, DraftSource::Mtp);
    if dec.opts.draft_tokens > oxinfer::qwen_mtp::max_exact_draft() {
        eprintln!(
            "[note: verifying more than {} drafts runs the prefill GEMM kernels, whose rounding differs from decoding: \
             the output can drift from plain decoding at near-ties]",
            oxinfer::qwen_mtp::max_exact_draft()
        );
    }
    let chunk = args.prefill_chunk.unwrap_or(256);
    // (The prompt in parts: a format that marks its control tokens is tokenized as it says.)
    let mut turn = |dec: &mut MtpDecoder, text: &chat::Prompt| -> Result<()> {
        let ids = text.encode(tok)?;
        if ids.is_empty() {
            bail!("empty prompt");
        }
        if args.show_tokens {
            eprintln!("[prompt ids ({}): {ids:?}]", ids.len());
        }
        if dec.sess.pos == 0 {
            intervene_cli::install(&args.iv, args.cache_dir.as_deref(), model, tok, &mut dec.sess.iv, &ids, chunk)?;
        }
        // (A conversation's first prompt: its shared head is the first cut of `prompt_parts`.)
        let shared = match dec.sess.pos {
            0 => shared_head(args, fmt, tok, &[], &ids),
            _ => 0,
        };
        dec.sess.iv.gen_from = dec.sess.pos + ids.len() - 1;
        // The attachments belong to the first turn.
        let feats = std::mem::take(&mut mm_feats);
        let overrides = oxinfer::mm::bind(model, &mut dec.sess, &ids, &feats)?;
        let t = Instant::now();
        let ps0 = prefill_trace_start();
        let mut logits = Vec::new();
        for p in prompt_parts(args, model, &dec.sess, &ids, (shared, 0, false), &feats, &overrides)? {
            if !p.ids.is_empty() {
                logits = dec.prefill_mm(&ids[p.ids], chunk, &p.over);
            }
        }
        let prefill_secs = t.elapsed().as_secs_f64();
        prefill_trace_end(ps0, ids.len(), prefill_secs);
        prof::reset();
        let before = dec.stats.clone();
        let s0 = stream.map(|s| s.stats());
        let mut printer = Printer::new(fmt, args.think, tok);
        let (mut s_last, mut t_last, mut n_last) = (s0, Instant::now(), 0usize);
        ngram_begin(&mut sampler, &ids);
        let d = generate::decode_mtp(dec, &logits, &mut sampler, eos, args.max_tokens, &mut |out| {
            // A round commits several tokens at once: report when its reads show up.
            if let (true, Some(s), Some(sl)) = (args.stream_trace, stream, &s_last) {
                let now = s.stats();
                if now.bytes_read != sl.bytes_read || now.stall != sl.stall {
                    let n = out.len() - n_last;
                    eprintln!("[step: +{n}: {}]", stream_line(&(now - *sl), n, t_last.elapsed().as_secs_f64()));
                    (s_last, t_last, n_last) = (Some(now), Instant::now(), out.len());
                }
            }
            printer.print(tok, out)
        });
        let out = d.tokens;
        ngram_end(&mut sampler, &out);
        let decode_secs = d.secs;
        printer.finish(tok, &out, eos);
        if args.show_tokens {
            eprintln!("[output ids: {out:?}]");
        }
        let st = &dec.stats;
        let (rounds, drafted, accepted) = (
            st.rounds - before.rounds,
            st.drafted - before.drafted,
            st.accepted - before.accepted,
        );
        report(ids.len(), prefill_secs, out.len().saturating_sub(1), decode_secs);
        eprintln!(
            "[MTP: {} main forwards for {} tokens = {:.2} tok/forward; drafts accepted {}/{} = {:.0}%; per-round histogram {:?}]",
            rounds,
            out.len().saturating_sub(1),
            out.len().saturating_sub(1) as f64 / rounds.max(1) as f64,
            accepted,
            drafted,
            100.0 * accepted as f64 / drafted.max(1) as f64,
            st.per_round
        );
        eprintln!(
            "[MTP time: drafting {:.2}s, verification {:.2}s ({:.0} ms per forward)]",
            st.draft_secs - before.draft_secs,
            st.verify_secs - before.verify_secs,
            1e3 * (st.verify_secs - before.verify_secs) / rounds.max(1) as f64
        );
        if let Some(lk) = &dec.lookup {
            let l = &lk.stats;
            eprintln!(
                "[lookup (since start): {} rounds verified lookup drafts, accepted {}/{} = {:.0}%, {} vetoed]",
                l.rounds,
                l.accepted,
                l.drafted,
                100.0 * l.accepted as f64 / l.drafted.max(1) as f64,
                l.vetoed
            );
        }
        if let (Some(s), Some(s0)) = (stream, s0) {
            let d = s.stats() - s0;
            eprintln!(
                "[stream: {}; {:.2} GB read per forward]",
                stream_line(&d, out.len().saturating_sub(1), decode_secs),
                d.bytes_read as f64 / 1e9 / rounds.max(1) as f64
            );
        }
        if args.profile {
            prof::report(decode_secs, out.len());
        }
        Ok(())
    };
    if !args.chat {
        let prompt = match &args.prompt {
            Some(p) => p.clone(),
            None => {
                let mut s = String::new();
                std::io::stdin().lock().read_to_string(&mut s)?;
                s
            }
        };
        let text = if args.raw {
            chat::Prompt::template(format!("{mm_text}{prompt}"))
        } else {
            first_turn_prompt(fmt, args, &[], &ordered_content(fmt, args, &mm_text, &prompt)?)?
        };
        return turn(&mut dec, &text);
    }
    let mut first = true;
    let stdin = std::io::stdin();
    loop {
        eprint!("> ");
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let line = line.trim_end_matches(['\n', '\r']);
        if line.trim().is_empty() {
            continue;
        }
        let text = if first {
            first = false;
            first_turn_prompt(fmt, args, &[], &fmt.user_content(&mm_text, line))?
        } else {
            next_turn_prompt(fmt, args, &[], line)
        };
        turn(&mut dec, &text)?;
    }
    Ok(())
}

/// Whether any intervention flag was given.
fn iv_requested(iv: &intervene_cli::IvArgs) -> bool {
    iv.json.is_some()
        || !iv.neurons.is_empty()
        || !iv.steer.is_empty()
        || !iv.ablate.is_empty()
        || iv.sae.is_some()
        || !iv.sae_features.is_empty()
        || iv.make_direction.is_some()
        || iv.capture.is_some()
}

/// The decoder of `--draft` with a DSpark draft, as the options set it, with its prompt-lookup
/// drafter.
fn dspark_decoder<'m, M: oxinfer::dspark::Target<Sess: Clone>>(
    args: &Args,
    model: &'m M,
    draft: &'m oxinfer::dspark::Dspark<'m>,
    eos: &[u32],
) -> oxinfer::dspark::DsparkDecoder<'m, M> {
    use oxinfer::dspark::{DsparkDecoder, DsparkOptions};
    // Qwen / Gemma 4 drafts: the whole block, cost-aware (a draft or a plain step per round, the
    // verified length) unless fixed or streaming (where the cutoff p_min decides, see the
    // README). Mistral Large 4 / DeepSeek V4: 3 drafts.
    let gqa = matches!(draft.cfg.backbone, oxinfer::dspark::Backbone::Gqa(_));
    let opts = {
        let mut v = DsparkOptions::default();
        v.draft_tokens = args.draft_tokens.unwrap_or(if gqa { usize::MAX } else { 3 });
        v.stop = eos.to_vec();
        v.cost_aware = if gqa {
            !args.mtp_fixed && args.mtp_cost.unwrap_or(!args.stream)
        } else {
            args.mtp_cost.unwrap_or(false)
        };
        v.p_min = args
            .draft_p_min
            .unwrap_or(if args.stream { oxinfer::dspark::STREAM_P_MIN } else { 0.0 });
        v.device = args.draft_device;
        v.conf_min = args.draft_conf_min.unwrap_or(0.0);
        v.fast_verify = args.fast_verify;
        v.fast_draft = args.fast_draft;
        v
    };
    let mut opts = opts;
    opts.draft_tokens = opts.draft_tokens.min(draft.verify_cap().unwrap_or(usize::MAX));
    let mut dec = DsparkDecoder::new(model, draft, opts);
    dec.lookup = make_lookup(args, eos, DraftSource::Dspark);
    if let (Some(lk), Some(cap)) = (dec.lookup.as_mut(), draft.verify_cap()) {
        lk.opts.max_draft = lk.opts.max_draft.min(cap);
    }
    dec
}

/// The line that says how a DSpark decoder decodes.
fn dspark_note<M: oxinfer::dspark::Target>(args: &Args, dec: &oxinfer::dspark::DsparkDecoder<M>) {
    eprintln!(
        "[DSpark speculative decoding: {} draft tokens{}, {}{}]",
        dec.opts.draft_tokens,
        if dec.opts.cost_aware { " max (cost-aware)" } else { "" },
        if args.temperature > 0.0 { "sampled" } else { "greedy" },
        if dec.opts.fast_verify {
            ", fast verification"
        } else {
            ", exact verification"
        }
    );
}

/// A reply decoded in DSpark rounds from the `logits` of a prompt of which `fed` was just
/// prefilled (in `prefill_secs`), printed as it comes, with the run's report lines: the
/// decoding's result and the reply as printed.
#[allow(clippy::too_many_arguments)]
fn dspark_reply<M: oxinfer::dspark::Target<Sess: Clone>>(
    args: &Args,
    dec: &mut oxinfer::dspark::DsparkDecoder<M>,
    tok: &Tokenizer,
    eos: &[u32],
    fmt: &dyn ChatFormat,
    stream: Option<&oxinfer::stream::Streamer>,
    sampler: &mut Sampler,
    logits: &[f32],
    fed: &[u32],
    prefill_secs: f64,
) -> (generate::Decoded, Said) {
    prof::reset();
    let before = dec.stats.clone();
    let s0 = stream.map(|s| s.stats());
    let mut printer = Printer::new(fmt, reply_thinks(args), tok);
    ngram_begin(sampler, fed);
    let d = generate::decode_rounds(dec, logits, sampler, eos, args.max_tokens, &mut |out| printer.print(tok, out));
    let out = &d.tokens;
    ngram_end(sampler, out);
    printer.finish(tok, out, eos);
    if args.show_tokens {
        eprintln!("[output ids: {out:?}]");
    }
    let st = &dec.stats;
    let (rounds, drafted, accepted) = (
        st.rounds - before.rounds,
        st.drafted - before.drafted,
        st.accepted - before.accepted,
    );
    let n = out.len().saturating_sub(1);
    report(fed.len(), prefill_secs, n, d.secs);
    eprintln!(
        "[DSpark: {rounds} target forwards for {n} tokens = {:.2} tok/forward; drafts accepted {accepted}/{drafted} = {:.0}%; \
         per-round histogram {:?}; drafting {:.2}s, verification {:.2}s ({:.0} ms per forward)]",
        n as f64 / rounds.max(1) as f64,
        100.0 * accepted as f64 / drafted.max(1) as f64,
        st.per_round,
        st.draft_secs - before.draft_secs,
        st.verify_secs - before.verify_secs,
        1e3 * (st.verify_secs - before.verify_secs) / rounds.max(1) as f64
    );
    if let Some(lk) = &dec.lookup {
        let l = &lk.stats;
        eprintln!(
            "[lookup (since start): {} rounds verified lookup drafts, accepted {}/{} = {:.0}%, {} vetoed]",
            l.rounds,
            l.accepted,
            l.drafted,
            100.0 * l.accepted as f64 / l.drafted.max(1) as f64,
            l.vetoed
        );
    }
    if let (Some(s), Some(s0)) = (stream, s0) {
        let sd = s.stats() - s0;
        eprintln!(
            "[stream: {}; {:.2} GB read per forward]",
            stream_line(&sd, n, d.secs),
            sd.bytes_read as f64 / 1e9 / rounds.max(1) as f64
        );
    }
    if args.profile {
        prof::report(d.secs, out.len());
    }
    (d, printer.said)
}

/// Generation with a DSpark draft (Mistral Large 4, DeepSeek V4, Qwen, Gemma 4), single prompt or
/// chat.
#[allow(clippy::too_many_arguments)]
fn run_dspark<M: oxinfer::dspark::Target<Sess: Clone>>(
    args: &Args,
    model: &M,
    draft: &oxinfer::dspark::Dspark,
    tok: &Tokenizer,
    eos: &[u32],
    fmt: &dyn ChatFormat,
    stream: Option<&oxinfer::stream::Streamer>,
    mm: Mm,
) -> Result<()> {
    use oxinfer::dspark::DsparkDecoder;
    let (mm_text, mut mm_feats) = mm;
    if args.tools || args.dump_logits.is_some() || args.print_prompt || iv_requested(&args.iv) {
        bail!("DSpark decoding does not combine with --tools, --dump-logits, --print-prompt or interventions");
    }
    let mut sampler = Sampler::new(args.temperature, args.top_k, args.top_p, args.seed)
        .with_repetition_penalty(args.repetition_penalty.unwrap_or(1.0))
        .with_min_p(args.min_p);
    let chunk = args.prefill_chunk.unwrap_or(256);
    device_check(args, model, tok, chunk);
    let mut dec = dspark_decoder(args, model, draft, eos);
    dspark_note(args, &dec);
    let mut unfed: Option<u32> = None;
    let mut turn = |dec: &mut DsparkDecoder<M>, text: &chat::Prompt| -> Result<()> {
        let mut ids = text.encode(tok)?;
        if ids.is_empty() {
            bail!("empty prompt");
        }
        // (A conversation's first prompt: its shared head is the first cut.)
        let shared = match model.session_len(&dec.sess) {
            0 => shared_head(args, fmt, tok, &[], &ids),
            _ => 0,
        };
        // A reply cut short left its last token unprocessed: it goes first.
        if let Some(t) = unfed.take() {
            ids.insert(0, t);
        }
        if args.show_tokens {
            eprintln!("[prompt ids ({}): {ids:?}]", ids.len());
        }
        // The attachments belong to the first turn.
        let feats = std::mem::take(&mut mm_feats);
        let overrides = oxinfer::mm::bind(model, &mut dec.sess, &ids, &feats)?;
        let t = Instant::now();
        let ps0 = prefill_trace_start();
        // (In the engine's parts, `prompt_parts`.)
        let mut logits = Vec::new();
        for p in prompt_parts(args, model, &dec.sess, &ids, (shared, 0, true), &feats, &overrides)? {
            if !p.ids.is_empty() {
                logits = dec.prefill_mm(&ids[p.ids], chunk, &p.over);
            }
        }
        let prefill_secs = t.elapsed().as_secs_f64();
        prefill_trace_end(ps0, ids.len(), prefill_secs);
        let (d, _) = dspark_reply(args, dec, tok, eos, fmt, stream, &mut sampler, &logits, &ids, prefill_secs);
        unfed = d.unfed;
        Ok(())
    };
    if !args.chat {
        let prompt = match &args.prompt {
            Some(p) => p.clone(),
            None => {
                let mut s = String::new();
                std::io::stdin().lock().read_to_string(&mut s)?;
                s
            }
        };
        let text = if args.raw {
            chat::Prompt::template(format!("{mm_text}{prompt}"))
        } else {
            let content = ordered_content(fmt, args, &mm_text, &prompt)?;
            first_turn_prompt(fmt, args, &[], &content)?
        };
        return turn(&mut dec, &text);
    }
    let mut first = true;
    let stdin = std::io::stdin();
    loop {
        eprint!("> ");
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let line = line.trim_end_matches(['\n', '\r']);
        if line.trim().is_empty() {
            continue;
        }
        let text = if first {
            first = false;
            let content = fmt.user_content(&mm_text, line);
            first_turn_prompt(fmt, args, &[], &content)?
        } else {
            next_turn_prompt(fmt, args, &[], line)
        };
        turn(&mut dec, &text)?;
    }
    Ok(())
}

/// `--chat` with a DSpark draft for a chat format that renders a conversation as a whole
/// (DeepSeek V4 / V4.1), as [`run_chat_rendered`] does it without a draft: each turn the
/// conversation is rendered again as the format's encoder writes it, so a past reply's
/// reasoning is where the encoder keeps it (`--keep-reasoning`) and gone where it drops it. The
/// decoder goes back to what its session shares with the new prompt, the target and the draft's
/// context together ([`oxinfer::dspark::DsparkDecoder::cut_to`]: within the session's rollback,
/// else to the checkpoint taken at the end of the previous prompt), and the rest is fed to both.
#[allow(clippy::too_many_arguments)]
fn run_dspark_rendered<M: oxinfer::dspark::CheckpointTarget<Sess: Clone>>(
    args: &Args,
    model: &M,
    draft: &oxinfer::dspark::Dspark,
    tok: &Tokenizer,
    eos: &[u32],
    fmt: &dyn ChatFormat,
    stream: Option<&oxinfer::stream::Streamer>,
    mm: Mm,
) -> Result<()> {
    use oxinfer::engine::{ChatConfig, Message, SystemPrompt};
    let (mm_text, mm_feats) = mm;
    if args.tools || args.dump_logits.is_some() || args.print_prompt || iv_requested(&args.iv) {
        bail!("DSpark decoding does not combine with --tools, --dump-logits, --print-prompt or interventions");
    }
    let mut sampler = Sampler::new(args.temperature, args.top_k, args.top_p, args.seed)
        .with_repetition_penalty(args.repetition_penalty.unwrap_or(1.0))
        .with_min_p(args.min_p);
    let chunk = args.prefill_chunk.unwrap_or(256);
    device_check(args, model, tok, chunk);
    let mut dec = dspark_decoder(args, model, draft, eos);
    dspark_note(args, &dec);
    let h = model.hidden_size();
    let mut cfg = ChatConfig::default();
    chat_config(args, &mut cfg);
    // (The default system prompt tells the date: the first turn's stays.)
    cfg.system = system_prompt(args).map_or(SystemPrompt::None, SystemPrompt::Text);
    let mut messages: Vec<Message> = Vec::new();
    // The tokens the target's session holds (the draft's context is the same positions).
    let mut held: Vec<u32> = Vec::new();
    let stdin = std::io::stdin();
    loop {
        eprint!("> ");
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let line = line.trim_end_matches(['\n', '\r']);
        if line.trim().is_empty() {
            continue;
        }
        // The attachments belong to the first turn.
        messages.push(if messages.is_empty() && !mm_feats.is_empty() {
            Message::user(line).with_media(attachments(args))
        } else {
            Message::user(line)
        });
        let ids = oxinfer::engine::conversation_ids_with(fmt, tok, &cfg, &messages, &mut |_| Ok(mm_text.clone()))?
            .context("this chat format does not render whole conversations")?;
        if args.show_tokens {
            eprintln!("[prompt ids ({}): {ids:?}]", ids.len());
        }
        // What the decoder keeps: the tokens its session shares with the prompt (one at least
        // is left to feed), as far back as the target and the draft can both go. A reply's last
        // token that was committed but never run is not in the session: the prompt brings it.
        let n = model.session_len(&dec.sess);
        let common = oxinfer::snapshot::common_tokens(&held, &ids).min(ids.len() - 1);
        let keep = if common >= n { n } else { dec.reachable(common) };
        if keep < n {
            if keep == 0 {
                // (A new decoder: nothing of the session or of the draft's context is kept.)
                dec = dspark_decoder(args, model, draft, eos);
            } else {
                dec.cut_to(keep)?;
            }
        }
        held.truncate(keep);
        ngram_cut(&held);
        if keep > 0 {
            eprintln!("[{keep} prompt tokens reused]");
        }
        let overrides = oxinfer::mm::overrides(&ids, &mm_feats, h)?;
        // The engine's parts (`prompt_parts`): the head every conversation with this system
        // prompt shares, the prompt but its last token, where the next turn comes back to when
        // the encoder writes this reply another way (a checkpoint of the target and of the
        // draft after each), then that token. (A prefill also moves the lookup drafter's
        // context to the session's.)
        let shared = oxinfer::engine::shared_prefix_len(fmt, tok, &cfg, &messages, &String::new, &ids);
        let t = Instant::now();
        let ps0 = prefill_trace_start();
        let mut logits = Vec::new();
        for p in prompt_parts(args, model, &dec.sess, &ids, (shared, keep, true), &mm_feats, &overrides)? {
            if !p.ids.is_empty() {
                logits = dec.prefill_mm(&ids[p.ids], chunk, &p.over);
            }
            if p.cut {
                dec.checkpoint(2);
            }
        }
        let prefill_secs = t.elapsed().as_secs_f64();
        prefill_trace_end(ps0, ids.len() - keep, prefill_secs);
        let (d, said) = dspark_reply(
            args,
            &mut dec,
            tok,
            eos,
            fmt,
            stream,
            &mut sampler,
            &logits,
            &ids[keep..],
            prefill_secs,
        );
        // (The reply's tokens the target has run: all but the last one, which a round commits
        // without running it.)
        let ran = model.session_len(&dec.sess).saturating_sub(ids.len()).min(d.tokens.len());
        held = ids;
        held.extend_from_slice(&d.tokens[..ran]);
        // (The reply as the engine holds one: with its reasoning in thinking mode.)
        let mut m = Message::assistant(said.text);
        if reply_thinks(args) {
            m = m.with_reasoning(said.thinking);
        }
        messages.push(m);
    }
    Ok(())
}

/// This device's memory, the app's share capped by `--memory-limit-gb`.
fn device_memory(args: &Args) -> oxinfer::stream::DeviceMemory {
    oxinfer::stream::DeviceMemory::detect().limited(args.memory_limit_gb.map(|g| (g * 1e9) as u64))
}

/// Streams a checkpoint larger than this device holds (a 27B on a 12 GB phone) with the device's
/// page-cache budget (see `stream::DeviceMemory`), unless told how to load it.
/// Whether the active GPU backend has checkpoints mapped instead of read into memory
/// (`Backend::prefers_mapped_weights`: a CUDA device that shares the system's memory).
/// Notes the matrices the loader interleaved for the CPU decode kernels (`--cpu-repack`).
fn note_interleaved(files: &safetensors::ModelFiles) {
    let (n, bytes) = files.interleaved();
    if n > 0 {
        eprintln!(
            "[{n} matrices ({:.2} GB) interleaved for the CPU decode kernels]",
            bytes as f64 / 1e9
        );
    }
}

fn gpu_maps_weights() -> bool {
    oxinfer::gpu::active().is_some_and(|b| b.prefers_mapped_weights())
}

fn auto_stream(args: &mut Args) {
    if args.stream || args.mmap || args.no_stream {
        return;
    }
    let size = oxinfer::safetensors::checkpoint_bytes(&args.model);
    if let Some(o) = oxinfer::stream::auto_stream_on(&device_memory(args), size, 0) {
        let budget = o.cache_budget.unwrap_or(0) as f64 / 1e9;
        args.cache_budget_gb = Some(args.cache_budget_gb.unwrap_or(budget));
        eprintln!(
            "[the {:.1} GB checkpoint does not fit in this device's memory: streaming it (--stream --cache-budget-gb {:.1})]",
            size as f64 / 1e9,
            args.cache_budget_gb.unwrap()
        );
        args.stream = true;
        args.mmap = true;
    }
}

fn run_gemma(mut args: Args) -> Result<()> {
    let t0 = Instant::now();
    let cfg = config::TextConfig::load(&args.model)?;
    if cfg.glimmer && oxinfer::glimmer::ora::is_checkpoint(&args.model) {
        if args.save_quantized.is_some() {
            bail!("--save-quantized does not convert Ora trellises");
        }
        oxinfer::glimmer::ora::check_load(&device_memory(&args), args.quant, args.stream)?;
        args.mmap = true;
    } else {
        args.mmap |= args.save_quantized.is_some();
        auto_stream(&mut args);
    }
    let eos = config::load_eos_ids(&args.model);
    let files = safetensors::ModelFiles::open(&args.model, !args.mmap)?;
    if cfg.glimmer
        && let Some(out) = &args.save_quantized
        && oxinfer::glimmer::is_nvfp4_release(&files)
    {
        if args.draft.is_some() || !mm_request(&args).is_empty() || !args.loras.is_empty() {
            bail!("--save-quantized: repack the NVFP4 release without a draft, attachments or LoRA adapters");
        }
        return save_planned(&args, out, files, |_| Ok(()));
    }
    if let Some(out) = &args.save_quantized
        && can_plan_save(&args, &files)
        && mm_request(&args).is_empty()
    {
        load_tokenizer(&args.model)?;
        return save_planned(&args, out, files, |source| {
            let model = Model::load(cfg, source, args.quant)?;
            if model.cfg.glimmer
                && let Some(vc) = oxinfer::glimmer_vision::GlimmerVisionConfig::load(&args.model)?
            {
                oxinfer::glimmer_vision::GlimmerVision::load(vc, source, model.cfg.hidden_size)?;
            }
            Ok(())
        });
    }
    let mut model = Model::load(cfg, &files, args.quant)?;
    if let Some(kv) = text_kv_cache(&args) {
        model.set_kv_cache(kv)?;
    }
    attach_loras(&args, &mut model)?;
    let streamer = if args.stream {
        Some(start_stream(&args, |o| oxinfer::stream::attach_gemma(&mut model, &files, o))?)
    } else {
        None
    };
    *STREAM.lock().unwrap() = streamer.clone();
    TRACE.store(args.stream_trace, std::sync::atomic::Ordering::Relaxed);
    let r = run_gemma_loaded(&args, &model, &files, eos, t0);
    // The streamer reads the mapped files: stop it before they are unmapped.
    *STREAM.lock().unwrap() = None;
    model.set_stream(None);
    drop(streamer);
    r
}

fn run_gemma_loaded(args: &Args, model: &Model, files: &safetensors::ModelFiles, eos: Vec<u32>, t0: Instant) -> Result<()> {
    let tok = load_tokenizer(&args.model)?;
    if model.cfg.gemma3 || model.cfg.glimmer {
        if args.draft.is_some() || !mm_request(args).is_empty() {
            // (With or without the prompt cache these run in the engine, `run`'s `engine_only`:
            // what comes here is a mode the engine's path does not take.)
            bail!(
                "speculative decoding (--draft) and attachments are not supported for {} together with a mode of the plain runner \
                 (--raw, --print-prompt, --dump-logits, --dump-mm, --save-quantized, --stream-trace, --output, --capture-activations, \
                 --make-direction): remove that option, or the draft and the attachments",
                if model.cfg.glimmer { "Muse Glimmer" } else { "Gemma 3" }
            );
        }
        if let Some(out) = &args.save_quantized {
            // The whole release: Muse Glimmer's vision tower too (kept as stored).
            if model.cfg.glimmer {
                if model.layers.iter().any(|l| l.act_scale.is_some()) {
                    bail!(
                        "--save-quantized: this checkpoint is NVFP4 as released (its weights are read as stored); load it directly instead"
                    );
                }
                if let Some(vc) = oxinfer::glimmer_vision::GlimmerVisionConfig::load(&args.model)? {
                    oxinfer::glimmer_vision::GlimmerVision::load(vc, files, model.cfg.hidden_size)?;
                }
            }
            return save_quantized(&args.model, out, files, model.quant);
        }
        let fmt: &(dyn chat::ChatFormat + Sync) = if model.cfg.glimmer { &chat::GlimmerChat } else { &chat::Gemma3Chat };
        let eos = chat::with_turn_end(fmt, &tok, eos);
        return run_text(args, model, &tok, &eos, fmt, Default::default());
    }
    let fmt = chat::GemmaChat::for_model(&args.model);
    // (This runner tokenizes the rendered text as one string.)
    chat::expect_text_prompts(fmt)?;
    let eos = chat::with_turn_end(fmt, &tok, eos);
    eprintln!(
        "[loaded {} layers, hidden {}, {:.1} GB checkpoint ({}), {:?} weights streaming {:.2} GB/token, {} threads, {:.2}s]",
        model.cfg.num_hidden_layers,
        model.cfg.hidden_size,
        files.total_bytes() as f64 / 1e9,
        if args.mmap || gpu_maps_weights() { "mmap" } else { "in RAM" },
        model.quant,
        model.streamed_bytes() as f64 / 1e9,
        pool::threads(),
        t0.elapsed().as_secs_f64()
    );
    note_interleaved(files);
    if let Some(out) = &args.save_quantized {
        return save_quantized(&args.model, out, files, model.quant);
    }
    if args.preload && args.mmap {
        let t = Instant::now();
        files.preload();
        eprintln!("[preloaded weights in {:.2}s]", t.elapsed().as_secs_f64());
    }

    let encode = |text: &str| -> Result<Vec<u32>> {
        let enc = tok.encode(text, false).map_err(|e| anyhow::anyhow!("encode: {e}"))?;
        Ok(enc.get_ids().to_vec())
    };

    let dspark = pick_dspark(args)?;
    let dspark_files = open_draft(args, dspark.as_ref(), true)?;
    let c = &model.cfg;
    let dspark = match &dspark_files {
        Some((d, f)) => load_dspark(args, d, f, c.hidden_size, c.vocab_size, c.num_hidden_layers, model.quant, &|_| {
            Ok(())
        })?,
        None => None,
    };
    if let Some(dr) = &dspark {
        return run_dspark(
            args,
            model,
            dr,
            &tok,
            &eos,
            fmt,
            STREAM.lock().unwrap().clone().as_deref(),
            mm_for(args, files, model.cfg.hidden_size)?,
        );
    }
    let draft_files = match &args.draft {
        Some(d) if d.as_os_str() != "auto" => Some(safetensors::ModelFiles::open(d, true)?),
        _ => None,
    };
    let drafter = match (&args.draft, &draft_files) {
        (Some(d), Some(f)) => {
            let dr = drafter::Drafter::load(d, f)?;
            if dr.backbone_hidden != model.cfg.hidden_size {
                bail!(
                    "drafter backbone size {} does not match model hidden size {}",
                    dr.backbone_hidden,
                    model.cfg.hidden_size
                );
            }
            if args.temperature > 0.0 {
                eprintln!("[note: speculative decoding is greedy; --temp ignored]");
            }
            if args.no_repeat_ngram > 0 {
                bail!("--no-repeat-ngram does not go with the Gemma 4 drafter (--draft), which decodes greedily without the sampler");
            }
            eprintln!(
                "[drafter loaded: {} layers, hidden {}, {} draft tokens/round]",
                dr.cfg.num_hidden_layers,
                dr.cfg.hidden_size,
                args.draft_tokens.unwrap_or(6)
            );
            Some(dr)
        }
        _ => None,
    };

    let mut sampler = Sampler::new(args.temperature, args.top_k, args.top_p, args.seed)
        .with_repetition_penalty(args.repetition_penalty.unwrap_or(1.0))
        .with_min_p(args.min_p);
    let mut sess = model.new_session();
    let chunk = args.prefill_chunk.unwrap_or(256);
    if intervene_cli::run_capture(
        &args.iv,
        model,
        &tok,
        fmt,
        args.raw,
        args.think,
        args.prompt.as_deref(),
        args.output.as_deref(),
        chunk,
    )? {
        return Ok(());
    }
    device_check(args, model, &tok, chunk);

    if args.chat {
        let mut first = true;
        let (mm_text, mm_feats) = if !mm_request(args).is_empty() {
            oxinfer::mm::prepare(&mm_request(args), files, model.cfg.hidden_size)?
        } else {
            (String::new(), Vec::new())
        };
        let stdin = std::io::stdin();
        loop {
            eprint!("> ");
            let mut line = String::new();
            if stdin.lock().read_line(&mut line)? == 0 {
                break;
            }
            let line = line.trim_end_matches(['\n', '\r']);
            if line.trim().is_empty() {
                continue;
            }
            let mut text = String::new();
            let mut overrides = Vec::new();
            if first {
                text.push_str(&chat::GemmaChat.conversation_start_tools(system_prompt(args).as_deref(), args.think, &tool_specs(args)));
                text.push_str(&fmt.user_turn(&format!("{mm_text}{line}"), args.think));
                first = false;
            } else {
                // The previous stop token was sampled but never fed to the model.
                text.push_str(&chat::end_of_model_turn());
                text.push_str(&fmt.user_turn(line, args.think));
            }
            let ids = encode(&text)?;
            if sess.pos == 0 {
                intervene_cli::install(&args.iv, args.cache_dir.as_deref(), model, &tok, &mut sess.iv, &ids, chunk)?;
            }
            if !mm_feats.is_empty() && ["<|image|>", "<|audio|>", "<|video|>"].iter().any(|p| text.contains(p)) {
                overrides = oxinfer::mm::overrides(&ids, &mm_feats, model.cfg.hidden_size)?;
            }
            if args.show_tokens {
                eprintln!("[prompt ids: {ids:?}]");
            }
            let t = Instant::now();
            if let Some(dr) = &drafter {
                let hs = generate::prefill(model, &mut sess, &ids, args.prefill_chunk.unwrap_or(256), &overrides);
                let h = model.cfg.hidden_size;
                let hidden_last = hs[hs.len() - h..].to_vec();
                let prefill_secs = t.elapsed().as_secs_f64();
                let (out, st, secs) = generate_speculative(
                    model,
                    dr,
                    &mut sess,
                    &tok,
                    hidden_last,
                    args.draft_tokens.unwrap_or(6),
                    args.mtp_fixed,
                    &eos,
                    args.max_tokens,
                );
                if args.show_tokens {
                    eprintln!("[output ids: {out:?}]");
                }
                report(ids.len(), prefill_secs, out.len(), secs);
                eprintln!(
                    "[speculative: {:.2} tok/forward, drafts accepted {}%]",
                    out.len() as f64 / st.forwards.max(1) as f64,
                    100 * st.accepted / st.drafted.max(1)
                );
                continue;
            }
            let hs = generate::prefill(model, &mut sess, &ids, args.prefill_chunk.unwrap_or(256), &overrides);
            let logits = model.logits(&hs[hs.len() - model.cfg.hidden_size..], 1);
            let prefill_secs = t.elapsed().as_secs_f64();
            prof::reset();
            let (out, n, decode_secs) = generate(
                model,
                &mut sess,
                &tok,
                logits,
                &mut sampler,
                &eos,
                args.max_tokens,
                fmt,
                args.think,
                &ids,
            );
            if args.show_tokens {
                eprintln!("[output ids: {out:?}]");
            }
            report(ids.len(), prefill_secs, n, decode_secs);
            if args.profile {
                prof::report(decode_secs, n);
            }
            continue_with_tools(args, model, &mut sess, &tok, &eos, fmt, &mut sampler, out, args.think, &ids)?;
        }
        return Ok(());
    }

    let prompt = match &args.prompt {
        Some(p) => p.clone(),
        None => {
            let mut s = String::new();
            std::io::stdin().lock().read_to_string(&mut s)?;
            s
        }
    };
    let (mm_text, mm_feats) = if !mm_request(args).is_empty() {
        oxinfer::mm::prepare(&mm_request(args), files, model.cfg.hidden_size)?
    } else {
        (String::new(), Vec::new())
    };
    let prompt = format!("{mm_text}{prompt}");
    let text = if args.raw {
        format!("<bos>{prompt}")
    } else {
        let mut t = chat::GemmaChat.conversation_start_tools(system_prompt(args).as_deref(), args.think, &tool_specs(args));
        t.push_str(&fmt.user_turn(&prompt, args.think));
        t
    };
    if args.print_prompt {
        print!("{text}");
        return Ok(());
    }
    let ids = encode(&text)?;
    let overrides = oxinfer::mm::overrides(&ids, &mm_feats, model.cfg.hidden_size)?;
    if args.show_tokens {
        eprintln!("[prompt ids ({}): {ids:?}]", ids.len());
    }
    if ids.is_empty() {
        bail!("empty prompt");
    }
    let sink = intervene_cli::install(&args.iv, args.cache_dir.as_deref(), model, &tok, &mut sess.iv, &ids, chunk)?;

    if let Some(dr) = &drafter {
        let t = Instant::now();
        let hs = generate::prefill(model, &mut sess, &ids, args.prefill_chunk.unwrap_or(256), &overrides);
        let h = model.cfg.hidden_size;
        let hidden_last = hs[hs.len() - h..].to_vec();
        let prefill_secs = t.elapsed().as_secs_f64();
        prof::reset();
        let (out, st, secs) = generate_speculative(
            model,
            dr,
            &mut sess,
            &tok,
            hidden_last,
            args.draft_tokens.unwrap_or(6),
            args.mtp_fixed,
            &eos,
            args.max_tokens,
        );
        if args.show_tokens {
            eprintln!("[output ids: {out:?}]");
        }
        let n = out.len();
        report(ids.len(), prefill_secs, n, secs);
        eprintln!(
            "[speculative: {} main forwards for {} tokens = {:.2} tok/forward; drafts accepted {}/{} = {:.0}%]",
            st.forwards,
            n,
            n as f64 / st.forwards.max(1) as f64,
            st.accepted,
            st.drafted,
            100.0 * st.accepted as f64 / st.drafted.max(1) as f64
        );
        eprintln!(
            "[accepted-per-round histogram: {:?}]",
            &st.per_pos[..=args.draft_tokens.unwrap_or(6).min(15)]
        );
        if args.profile {
            eprintln!("-- decode --");
            prof::report(secs, st.forwards);
        }
        return Ok(());
    }

    let t = Instant::now();
    let hs = generate::prefill(model, &mut sess, &ids, args.prefill_chunk.unwrap_or(256), &overrides);
    let logits = model.logits(&hs[hs.len() - model.cfg.hidden_size..], 1);
    let prefill_secs = t.elapsed().as_secs_f64();
    if args.profile {
        eprintln!("-- prefill --");
        prof::report(prefill_secs, ids.len());
    }

    if let Some(path) = &args.dump_logits {
        let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(path, bytes)?;
        let top = {
            let mut idx: Vec<usize> = (0..logits.len()).collect();
            idx.sort_unstable_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
            idx.truncate(10);
            idx.iter().map(|&i| format!("{i}:{:.3}", logits[i])).collect::<Vec<_>>().join(" ")
        };
        eprintln!("[wrote {} logits to {} | top10 {top}]", logits.len(), path.display());
        eprintln!("[prefill {} tok in {:.2}s]", ids.len(), prefill_secs);
        if let Some(sink) = &sink {
            intervene_cli::print_features(sink, &tok, &ids);
        }
        return Ok(());
    }

    prof::reset();
    let (out, n, decode_secs) = generate(
        model,
        &mut sess,
        &tok,
        logits,
        &mut sampler,
        &eos,
        args.max_tokens,
        fmt,
        args.think,
        &ids,
    );
    if args.show_tokens {
        eprintln!("[output ids: {out:?}]");
    }
    if let Some(sink) = &sink {
        let all: Vec<u32> = ids.iter().chain(&out).copied().collect();
        intervene_cli::print_features(sink, &tok, &all);
    }
    report(ids.len(), prefill_secs, n, decode_secs);
    if args.profile {
        eprintln!("-- decode --");
        prof::report(decode_secs, n);
    }
    continue_with_tools(args, model, &mut sess, &tok, &eos, fmt, &mut sampler, out, args.think, &ids)?;
    Ok(())
}

/// LongCat-2.5 and its siblings (text; see `oxinfer::longcat`).
fn run_longcat(mut args: Args) -> Result<()> {
    let t0 = Instant::now();
    if args.mtp || args.draft.is_some() {
        bail!("LongCat: speculative decoding (--mtp, --draft) is not supported (the MTP layers are not read)");
    }
    let cfg = oxinfer::longcat::LongcatConfig::load(&args.model)?;
    let eos = config::load_eos_ids(&args.model);
    // A checkpoint larger than most of RAM is streamed with a page-cache budget of 70% of RAM,
    // unless `--no-stream` (or `--mmap`) asks for plain demand paging.
    let size: u64 = oxinfer::safetensors::checkpoint_bytes(&args.model);
    if oxinfer::longcat::too_big(size) && args.no_stream {
        args.mmap = true;
    }
    if oxinfer::longcat::too_big(size) && !args.stream && !args.mmap {
        let budget = oxinfer::longcat::default_stream().cache_budget.unwrap_or(0) as f64 / 1e9;
        args.cache_budget_gb = Some(args.cache_budget_gb.unwrap_or(budget));
        eprintln!(
            "[the {:.0} GB checkpoint does not fit in memory: streaming it (--stream --cache-budget-gb {:.0})]",
            size as f64 / 1e9,
            args.cache_budget_gb.unwrap()
        );
        args.stream = true;
    }
    args.mmap |= args.stream;
    let files = safetensors::ModelFiles::open(&args.model, !args.mmap)?;
    let mut model = oxinfer::longcat::LongcatModel::load(cfg, &files, args.quant)?;
    let tok = load_tokenizer(&args.model)?;
    let fmt: &dyn ChatFormat = oxinfer::longcat_chat::LongcatChat::for_model(&args.model)?;
    let eos = chat::with_turn_end(fmt, &tok, eos);
    let c = &model.cfg;
    eprintln!(
        "[loaded LongCat: {} layers of two attentions{}, hidden {}, {} experts{}, {:.1} GB checkpoint ({}), {:?} weights streaming {:.2} GB/token, {} threads, {:.2}s]",
        c.num_layers,
        c.index.as_ref().map_or(String::new(), |ix| format!(" (sparse: top {})", ix.topk)),
        c.hidden_size,
        c.n_routed_experts,
        c.oe.as_ref().map_or(String::new(), |oe| format!(", {} n-gram tables", oe.tables())),
        files.total_bytes() as f64 / 1e9,
        if args.mmap || gpu_maps_weights() { "mmap" } else { "in RAM" },
        model.quant,
        model.streamed_bytes() as f64 / 1e9,
        pool::threads(),
        t0.elapsed().as_secs_f64()
    );
    if let Some(out) = &args.save_quantized {
        return save_quantized(&args.model, out, &files, model.quant);
    }
    if !mm_request(&args).is_empty() {
        bail!("LongCat takes text only here (its vision tower and visual quantizer are not read)");
    }
    let streamer = if args.stream {
        Some(start_stream(&args, |o| oxinfer::longcat::attach_stream(&mut model, &files, o))?)
    } else {
        None
    };
    *STREAM.lock().unwrap() = streamer.clone();
    TRACE.store(args.stream_trace, std::sync::atomic::Ordering::Relaxed);
    let r = run_text(&args, &model, &tok, &eos, fmt, Default::default());
    if let Some(s) = &streamer
        && let Some(c) = s.cached_bytes()
    {
        eprintln!("[stream: {:.2} GB of the model files in the page cache at exit]", c as f64 / 1e9);
    }
    *STREAM.lock().unwrap() = None;
    model.set_stream(None);
    drop(streamer);
    r
}
