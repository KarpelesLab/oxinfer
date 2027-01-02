/*
 * oxinfer C API (cargo feature `capi`): a thin layer over the Rust `oxinfer::engine` module, for
 * Swift and other non-Rust hosts. Rust programs should use the crate directly.
 *
 * Build a static library:  cargo build-capi --target aarch64-apple-ios   (or -ios-sim, -darwin)
 *                          -> target/<target>/release/liboxinfer.a
 *
 * Conventions
 *   - Strings are NUL-terminated UTF-8.
 *   - Functions returning int use < 0 for errors; functions returning pointers return NULL.
 *     The error message is available from oxi_last_error() on the same thread.
 *   - `char *` results are owned by the caller: free them with oxi_string_free().
 *   - No Rust panic crosses this boundary (a panic becomes an error return).
 *
 * Threads
 *   An engine may be used from any thread, one call at a time (calls on one engine are
 *   serialized by an internal lock). oxi_engine_cancel() may be called from any thread at any
 *   time. The CPU thread pool and the GPU backend are process-wide; generations of different
 *   engines run one at a time.
 */
#ifndef OXINFER_H
#define OXINFER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OxiEngine OxiEngine;
typedef struct OxiSnapshot OxiSnapshot;

/* Streamed reply text: `len` bytes at `text` (not NUL-terminated), `thinking` non-zero inside a
 * thinking block. Return non-zero to stop generation. */
typedef int (*oxi_token_fn)(void *user, const char *text, size_t len, int thinking);

/* Download progress for `file` (index of count; index 0 for metadata files): `done` of `total`
 * bytes (`total` 0 when unknown). Return non-zero to cancel; a later call resumes the file. */
typedef int (*oxi_progress_fn)(void *user, const char *file, uint64_t done, uint64_t total, int index, int count);

/* Library version (static string). */
const char *oxi_version(void);

/* Last error message on this thread (never NULL; valid until the next failing call). */
const char *oxi_last_error(void);

/* Frees a string returned by this library (NULL is ignored). */
void oxi_string_free(char *s);

/* Detected CPU features and GPUs, as text. */
char *oxi_devices(void);

/* The degraded-mode warnings recorded so far, as a JSON array of strings ("[]" when none): the
 * GPU's matrix-unit kernels failed to compile (everything then runs on slower kernels), a kernel's
 * pipeline failed, the GPU backend failed to start and the CPU took over. Each is also printed to
 * stderr as a "[WARNING: ...]" line when it happens. Free with oxi_string_free. */
char *oxi_warnings(void);

/* Downloads a model into the cache (or finds it there) and returns its local path:
 * "org/name" (safetensors repo) or "org/name:QUANT" (one GGUF file of a repo, e.g. Q4_K_M, with
 * its split parts, and the repo's top-level mmproj*.gguf vision projector beside it when it has
 * one and none is there yet: BF16, else F16, else F32; oxi_load with mmproj=none or mmproj=FILE
 * fetches the model alone).
 * `cache_dir` NULL: $OXINFER_CACHE, else ~/.cache/oxinfer/hub (iOS: Library/Application
 * Support/oxinfer/hub in the app container). `progress` may be NULL. */
char *oxi_download(const char *spec, const char *cache_dir, oxi_progress_fn progress, void *user);

/* What oxi_download(spec) would fetch, as JSON, without downloading it:
 * {"repo", "dir", "total", "missing", "files": [{"name", "size", "have"}]} (bytes; "have" is what
 * the cache holds already). NULL on error (a local path, no such repo, no network). */
char *oxi_download_plan(const char *spec, const char *cache_dir);

/* The model cache (`cache_dir` NULL for the default) as JSON: {"path", "free", "total", "bytes",
 * "entries": [{"name", "repo", "path", "bytes", "files", "modified", "last_used", "ggufs",
 * "usable", "specs"}]}; "free" / "total" are the disk's, "specs" what loads each entry. */
char *oxi_cache_list(const char *cache_dir);

/* Deletes one cache entry, named by its folder ("org--name") or repo id ("org/name"), with its
 * files; only folders directly inside the cache directory are removed (no "..", no paths, a
 * symbolic link as a link). Returns the bytes freed, or -1. The caller makes sure no model of
 * it is loaded. */
int64_t oxi_cache_remove(const char *cache_dir, const char *name);

/* Loads a model: a directory, a .gguf file or a repo id (downloaded first, see oxi_download).
 * `options`: NULL or "key=value" pairs separated by newlines or ';':
 *   threads=N            CPU threads (default: one per physical core; process-wide)
 *   quant=bf16|q8|q4     precision for checkpoints that are not already quantized (default bf16)
 *   mmap=0|1             map weights instead of reading them into memory (default 1 on iOS)
 *   preload=0|1          with mmap, touch all weight pages while loading
 *   device=auto|cpu|metal  compute device for prefill matmuls (process-wide, first engine wins)
 *   prefill_chunk=N      tokens per prefill chunk (default 256 on CPU, 1024 on GPU)
 *   max_context=N        conversation token limit (default: none)
 *   mtp=0|1              Qwen3.5/3.8 multi-token prediction speculative decoding
 *   mtp_from=PATH|REPO   MTP weights from another checkpoint (implies mtp=1)
 *   mtp_fixed=0|1        always draft draft_tokens (MTP, DSpark, Gemma 4 assistant; default 0:
 *                        each round's length from measured costs and acceptance)
 *   mtp_cost=0|1         MTP: each round's draft length (0 to draft_tokens) with the most
 *                        expected tokens per second (default 1; 0: grow / shrink by one)
 *   draft=PATH|REPO      a DSpark draft (Qwen, Gemma 4, Mistral Large 4: Hugging Face folder /
 *                        repo id or dflash GGUF; greedy and sampled, same output distribution)
 *                        or a Gemma 4 assistant (drafter) model (greedy); draft=auto: the
 *                        DSpark draft beside the model, draft=none: none (default: the one
 *                        beside the model where it measured faster, see the README)
 *   draft_tokens=N       max draft tokens per round (default 3 with MTP, 6 with a drafter,
 *                        DSpark its whole block)
 *   draft_p_min=P        DSpark: cut a block before the first draft the draft model gives less
 *                        than probability P (default 0.85 when the model streams, else 0)
 *   draft_device=auto|gpu|cpu  DSpark: where the draft's matmuls run (default auto: the GPU
 *                        when there is one)
 *   draft_conf_min=C     DSpark: cut a block before the first draft whose confidence-head
 *                        estimate of being accepted is below C (default 0: off)
 *   draft_fixed=0|1      DSpark: always draft draft_tokens (default 0: the length, no draft
 *                        included, that measures fastest; fixed when the model streams)
 *   fast_verify=auto|0|1 drafters on the GPU: verify drafts with batched matrix kernels (faster;
 *                        logits then differ from plain decoding in rounding, so greedy output
 *                        can drift from plain greedy at near-ties, and on Metal a reply follows
 *                        the lengths of its rounds). Default auto: a DSpark draft's rounds; on
 *                        Metal an MTP layer's rounds and prompt lookup's own are exact, which
 *                        costs them nothing to 3%. 1: every drafter's rounds; 0: none (exact,
 *                        the plain greedy output token for token)
 *   fast_draft=0|1       DSpark on the GPU: run the draft's passes on the fast batched kernels
 *                        also with fast_verify=0 (default 1: drafts change in rounding only,
 *                        the output not at all; 0: the draft on the exact kernels too)
 *   lookup=auto|0|1      prompt-lookup drafting (default auto = on): drafts copied from the
 *                        conversation where its last tokens occurred before, verified in one
 *                        pass (exact like other drafts; rounds without a match are plain steps);
 *                        with DSpark / MTP a long match replaces the draft model's round
 *   lookup_tokens=N      prompt lookup: most draft tokens per round (default 10, at most 14)
 *   lookup_min_match=N   prompt lookup: shortest context match giving a draft (default 2)
 *   lookup_memory=0|1    prompt lookup: veto drafts the model refuted in the same context
 *                        (default 1)
 *   lookup_fixed=0|1     prompt lookup: verify every match in full (default 0: cost-aware)
 *   prompt_cache=DIR|auto|none  keep session snapshots (KV caches, recurrent states, tokens) in
 *                        DIR (default auto, ~/.cache/oxinfer/prompt-cache), created private
 *                        (0700). Use none to disable disk caching.
 *                        oxi_engine_chat restores the one that saves the most of a prompt and
 *                        stores conversations (oxi_engine_flush_prompt_cache). Gemma 4 / 3,
 *                        Qwen, Llama 3 (and their DSpark / MTP drafts), Inkling-2 (and its
 *                        DSpark / MTP drafter) and DeepSeek V4 / V4.1 (and V4's DSpark draft;
 *                        CPU and Metal)
 *   prompt_cache_gb=F    prompt cache size cap (default 20; least recently used removed)
 *   prompt_cache_min_tokens=N  shortest conversation stored (default 64)
 *   prompt_checkpoints=N Inkling-2, DeepSeek V4 / V4.1, Qwen3.5 / 3.6 / 3.8: in-memory
 *                        checkpoints oxi_engine_chat keeps of a prompt (the shared system
 *                        prefix, the prompt but its last token) so that the next conversation
 *                        reuses the cache up to one after a mismatch (a past reply without its
 *                        thinking, an edited message); each holds the sliding layers' last window
 *                        (Inkling-2-Mini: ~650 MB with f32 caches, ~180 MB q8; DeepSeek-V4.1-Flash:
 *                        ~22 MB) or the recurrent states (Qwen3.5-4B: ~50 MB). Default 2, 0 off
 *   prompt_reuse=exact|any  what a prompt keeps of its session (default exact: only what a
 *                        session that held nothing computes, read in the prompt's own passes;
 *                        any: the longest shared prefix)
 *   prompt_cut_min=N     tokens a prompt has before its first cut (default 0: every cut; a
 *                        prefill chunk at most): a shorter system prompt is read with the
 *                        first message in one pass and a shorter prompt whole, and they are
 *                        read again by the next request
 *   cache_dir=PATH       where repo ids are downloaded
 *   gpu_exact=0|1        GPU matmuls bit-identical to the CPU (default 0: M5/A19 matrix
 *                        units, half-precision inputs; CUDA prompts of GGUF models in f16
 *                        operands and their decode matvecs over int8 activations as the
 *                        CPU's, 1: split halves within ~1e-6 of f32 and f32 activations;
 *                        process-wide)
 *   gpu_moe=0|1          MoE experts on the GPU in prefill (default 1; process-wide)
 *   cpu_repack=0|1       CPU decoding on aarch64: interleave a GGUF model's Q8_0, Q4_0, Q4_K and
 *                        Q6_K matrices four rows at a time in place at load, for faster decode
 *                        kernels with the same results (default 1
 *                        when no GPU backend is active and the weights are read into memory;
 *                        process-wide)
 *   cpu_q8k=0|1          CPU decoding on aarch64 of Q2_K, Q4_K and Q5_K matrices: activations
 *                        in super-blocks of 256 as llama.cpp's Q8_K, with integer scales per 32
 *                        (default 1: faster) or with f32 scales per 32 (0: the earlier kernels;
 *                        results differ by the activations' rounding; env OXINFER_Q8K=0;
 *                        process-wide)
 *   stream=auto|on|off   stream weights from storage for models larger than RAM (1 / 0 work
 *                        too). auto (default): when a tuning key below is set, for a Qwen /
 *                        Gemma checkpoint larger than the device holds (on iOS: what
 *                        os_proc_available_memory leaves, minus 1 GB; elsewhere 60% of RAM;
 *                        budget picked the same way, at most 85% of the GPU working set), or for
 *                        a Mistral Large 4 checkpoint over 60% of RAM; off: never (an oversized checkpoint
 *                        is then memory-mapped and demand-paged); cache_budget_gb=F, resident_mb,
 *                        prefetch_mb, expert_cache_mb, expert_predict=0|1, cold_start=0|1 (drop
 *                        the model's pages from the page cache first; default 0: use what an
 *                        earlier run left cached, within the budget) tune it. Inkling-2
 *                        and the other MoE families decide on the app's budget too on iOS,
 *                        counting their caches and activations beside the weights
 *   cold_cache_mb=N      host cache for LookAtMyQuant cold experts in MiB
 *   gpu_cache_mb=N|auto|all
 *                        Metal or CUDA cold expert cache in MiB, automatic sizing or preload if all fit
 *   memory_limit_gb=F    the memory the model may use, as an iOS app's limit (caps
 *                        os_proc_available_memory; on a desktop, a phone's 6-8 GB): decides
 *                        streaming, its budget, and whether Inkling-2's GPU engine maps the
 *                        weights (above the budget its passes stay on the CPU)
 *   mmproj=auto|none|FILE  vision tower of Mistral Large 4 (pixtral) and Qwen3.5-family models
 *                        such as Qwen3.8-Flash-Next (qwen3vl_merger): a llama.cpp mmproj GGUF
 *                        (path or org/repo/file); auto (default): the checkpoint's tower, or the
 *                        mmproj*.gguf beside a GGUF model (org/name:QUANT fetches the repo's
 *                        top-level one with the model); none: no image input, nothing fetched
 *   gpu_decode=0|1       generate a whole token per GPU submission where supported (Metal:
 *                        Llama 3, Qwen3, Qwen3.5/3.8 dense; default 1; process-wide)
 *   gpu_chain=0|1        greedy decoding chained on the device where tokens decode whole on
 *                        the GPU: the argmax and the next token's embedding computed there, the
 *                        next pass queued before the host reads a token (the same tokens;
 *                        default 1; process-wide)
 *   gpu_kv=f16|f32|auto  the device's copies of the attention caches where whole-pass GPU plans
 *                        run (Metal with matrix units): half-precision rows (default: half the
 *                        attention's memory traffic at long contexts) or f32; process-wide
 *   gpu_expert_tiles=0|1|auto  tiled copies of a GGUF checkpoint's routed experts for the GPU
 *                        (Metal; the same results, faster MoE prefill; decoding reads them too
 *                        and the checkpoint's experts are let go, so no extra memory; default
 *                        auto: GPUs with matrix units; process-wide)
 *   gpu_defer_expert_release=0|1|auto  when a plan build making those copies gives the
 *                        checkpoint's experts back: 1 once the plan is built (faster first
 *                        prompt, a peak up to an eighth of RAM higher meanwhile), 0 layer by
 *                        layer (lower peak); default auto: deferred while a quarter of RAM stays
 *                        free; process-wide
 *   stream_gpu=0|1|auto  streamed models decode on the GPU too (process-wide; default: dense
 *                        models on the GPU, MoE models measure both on their first tokens and
 *                        keep the faster): resident layers stay wrapped, the others are wrapped
 *                        per pass as they arrive; Qwen3.5/3.8 dense and MoE, Gemma 4 / 3
 *                        dense and 26B-A4B (Metal). A streamed dense Qwen with an MTP layer decodes with it by default (draft=none for plain decoding).
 *                        DeepSeek V4.1 decodes a whole token on the GPU unless stream_gpu=0
 *                        (its routed experts addressed from the page cache, Metal)
 *   stream_predict=N|auto  DeepSeek V4.1 GPU decoding: while experts miss (a cold page cache),
 *                        each layer predicts the experts of the next N layers (their routers on
 *                        its input) and they are read with the misses (0 = off, at most 4;
 *                        default 2; process-wide; OXINFER_DS41_PREDICT overrides)
 *   coreml_units=auto|ane|all|gpu|cpu   Core ML models (ANEMLL format, Apple only): compute
 *                        units (default auto: the Neural Engine, or cpu/gpu following device)
 *   coreml_prefill=auto|batch|pad|single  Core ML models: how prompts are fed (default auto)
 *   decision_from=PATH|REPO  typed decisions (oxi_decide) with the decision assets of this Jev
 *                        bundle (LoRA adapter, head, configs; only those small files are
 *                        downloaded) on top of the loaded base model, which must match it. A Jev
 *                        bundle loaded as the model brings its own. ORG/NAME/SUBDIR takes the
 *                        bundle in a subfolder of a repo (autotrust/JEV-9B/vl: JEV-9B's image
 *                        decision assets, on the multimodal Qwen/Qwen3.5-9B).
 *   interventions=JSON|@FILE  runtime interventions from the first message on (the JSON of
 *                        oxi_engine_set_interventions, on one line, or @ and a file holding it)
 *   lora=FILE[:SCALE]    Qwen, Llama, Gemma, Inkling-2: a LoRA adapter applied at run time
 *                        (repeatable, one per line; scale 1): a PEFT folder (adapter_config.json +
 *                        adapter_model.safetensors, or ORG/NAME holding one) or a llama.cpp GGUF
 *                        adapter for a GGUF base of its architecture (ORG/NAME/FILE.gguf works).
 *                        lora=none clears the list; a JSON array of specs adds them all.
 *   lora_merge=1         merge the LoRA updates into the weights instead (float weights: exact;
 *                        quantized ones re-quantized, GGUF blocks as Q8; strengths become fixed)
 * Returns NULL on error. */
OxiEngine *oxi_engine_load(const char *model, const char *options, oxi_progress_fn progress, void *user);

/* Frees an engine (NULL is ignored); no other call on it may be running. */
void oxi_engine_free(OxiEngine *engine);

/* Conversation and sampling settings:
 *   system       system prompt; NULL value = default prompt (runs locally, the local date,
 *                weekday and time zone, not the time of day; a conversation keeps the one of
 *                its first turn), "" = none
 *   think        0|1 thinking mode
 *   reasoning_effort  with think, for the models whose prompt says it: DeepSeek V4.1 a number
 *                from 1 to 100, "low" (50), "high" (75, the default) or "max" (100); DeepSeek V4
 *                "max"; "none" also turns think off; NULL or "" = the model's default
 *   max_tokens   max tokens per reply (default 1024)
 *   response_format  constrained decoding of the answer (thinking stays free): "json_object"
 *                (any JSON object), or OpenAI's response_format object as JSON,
 *                {"type":"json_schema","json_schema":{"schema":{...}}} (objects with properties /
 *                required / additionalProperties:false, arrays with items / minItems / maxItems,
 *                string, number, integer, boolean, null, enum, const, anyOf, $defs / $ref; any
 *                other keyword is an error); NULL, "" or "text" = unconstrained (default)
 *   temperature  0 = greedy (default)
 *   top_k, top_p, seed
 *   min_p        0 = off (default); cuts tokens less likely than min_p times the most likely
 *   repetition_penalty  1 = off (default); > 1 penalizes tokens already generated
 *   no_repeat_ngram  0 = off (default); N: no N tokens twice in the context, the prompt
 *                included (transformers' no_repeat_ngram_size; also "no_repeat_ngram_size")
 * system, think and reasoning_effort shape the start of a conversation: set them before the
 * first message or call oxi_engine_reset(). Returns 0 or -1. */
int oxi_engine_set(OxiEngine *engine, const char *key, const char *value);

/* Sends a user message and streams the reply to `cb` (may be NULL). Blocks until the reply ends.
 * Returns 0 (the model ended its turn), 1 (max_tokens / max_context reached), 2 (cancelled by
 * the callback or oxi_engine_cancel) or -1 (error). */
int oxi_engine_send(OxiEngine *engine, const char *text, oxi_token_fn cb, void *user);

/* oxi_engine_send with attachments placed before the text (builds with the `media` feature).
 * `media_json` (NULL = none) is a JSON object, every key optional:
 *   {"images": ["a.png", ...],     PNG / JPEG / WebP / GIF / BMP
 *    "videos": ["clip.mp4", ...],  MP4 / MOV / MKV / WebM / AVI with H.264, H.265, AV1, VP8, VP9,
 *                                  MPEG-4 Part 2 or MJPEG, or a directory of frame images
 *    "audios": ["a.wav", ...],     WAV / MP3 / FLAC / AAC / Ogg (Gemma 4 only)
 *    "video_fps": 2.0,             frames sampled per second (default: the model's processor;
 *                                  Qwen 2, Gemma 4 samples 32 frames uniformly)
 *    "video_max_frames": 32,       most frames sampled (Gemma 4: the frame count)
 *    "frames_fps": 24.0,           frame rate of a directory of frames (default 24)
 *    "max_soft_tokens": 280}       image token budget (Gemma 4: 70/140/280/560/1120 soft tokens;
 *                                  Qwen: tokens of 32x32 pixels; default: the model's)
 * Gemma 4 takes images, videos and audio; Qwen3.5 / 3.6 / 3.8 checkpoints that include the
 * vision tower take images and videos; Mistral Large 4 takes images (from its checkpoint, or for
 * a GGUF model the mmproj file beside it or the `mmproj` load option's). Attachments belong to this message only. Returns as
 * oxi_engine_send. */
int oxi_engine_send_media(OxiEngine *engine, const char *text, const char *media_json, oxi_token_fn cb, void *user);

/* Feeds raw text (no chat template; appended to the current context) and streams the
 * continuation. Returns as oxi_engine_send. */
int oxi_engine_complete(OxiEngine *engine, const char *text, oxi_token_fn cb, void *user);

/* Runs a whole conversation and streams the next reply (stateless chat APIs): `messages_json`
 * is a JSON array of
 *   {"role": "system" | "user" | "assistant" | "tool", "content": "...",
 *    "media": {...},                          (user messages: attachments, the format of
 *                                              oxi_engine_send_media)
 *    "tool_calls": [{"name": "...", "arguments": {...}}],   (assistant: the calls it made)
 *    "name": "...",                           (tool: the tool whose result this is)
 *    "call": 0,                               (tool: the index of the call it answers)
 *    "reasoning_content": "..."}              (assistant: the reply's reasoning; DeepSeek V4 /
 *                                              V4.1 write it for the turns that keep theirs)
 * System messages are the system prompt (else the `system` setting; DeepSeek V4.1 writes one
 * that stands among the other messages where it stands); the conversation replaces
 * the engine's, and when it extends the previous call's (that conversation, its reply and new
 * messages) only the new tokens are fed. For tool definitions and the calls of the reply, use
 * the server's chat completions (oxi_server_handle). Returns as oxi_engine_send. */
int oxi_engine_chat(OxiEngine *engine, const char *messages_json, oxi_token_fn cb, void *user);

/* Starts a new conversation. Returns 0 or -1. */
int oxi_engine_reset(OxiEngine *engine);

/* Stops the running reply after the current token (any thread). */
void oxi_engine_cancel(const OxiEngine *engine);

/* Model information as a JSON object (path, model_type, family, layers, quant, format, device,
 * threads, speculative, load_secs, coreml (null, or units, prefill, context_length, ...),
 * decision (null, or as oxi_decide_info_json), capabilities ({vision, thinking, tools, context}),
 * stream (null, or cache_budget, resident_bytes,
 * streamed_bytes_per_pass, expert_bytes, expert_cache_bytes, flash_bytes_per_sec, gpu_decode),
 * device_memory (total, app_available, gpu_working_set, stream_budget: what the streaming
 * defaults were picked from), ...). */
char *oxi_engine_info_json(OxiEngine *engine);

/* opencode integration (over oxinfer::opencode): the model's entry under the "oxinfer" provider
 * (@ai-sdk/openai-compatible) of opencode's global configuration ($XDG_CONFIG_HOME/opencode, else
 * ~/.config/opencode; opencode.jsonc, else opencode.json). Edits keep the rest of the file (other
 * keys and providers, comments, indentation); each write backs the file up first
 * (opencode.json.oxinfer-<unix time>.bak, the last five kept) and replaces it atomically. `dir`
 * NULL: the detected directory. The results are JSON, freed with oxi_string_free(), or NULL on
 * error. */

/* {"dir", "path", "models": [ids of the oxinfer provider]}; NULL when opencode is not set up. */
char *oxi_opencode_detect(void);

/* Adds (or brings up to date) the loaded model as model `id`: reasoning, tool_call, attachment,
 * modalities and limit from what the engine can do ("capabilities" of oxi_engine_info_json); the
 * provider's baseURL is `base_url` ("http://127.0.0.1:8080/v1") and its apiKey `api_key` (may be
 * NULL). Returns {"path", "changed", "created", "backup", ...}. */
char *oxi_opencode_add(OxiEngine *engine, const char *id, const char *base_url, const char *api_key,
                       const char *dir);

/* Removes model `id` (and the provider when it has no model left). Returns {"path", "changed",
 * "provider_removed", "default_model": ["model", ...] when opencode's default named it (left as it
 * is), ...}. */
char *oxi_opencode_remove(const char *id, const char *dir);

/* Statistics of the last turn as a JSON object: prompt_tokens, prefill_secs, prefill_tok_s,
 * generated_tokens, decode_secs, decode_tok_s, forwards, drafted, accepted, acceptance,
 * context_tokens, cached_tokens (oxi_engine_chat: prompt tokens not fed), restored_tokens (of
 * those, restored from the prompt cache), restore_secs. */
char *oxi_engine_stats_json(OxiEngine *engine);

/* Saves the session (KV caches, recurrent states, positions, draft caches and the tokens) to
 * `path` (mode 0600, replaced atomically). Returns the file size or -1. See docs/sessions.md
 * for supported model families. Explicit file and memory snapshots of text chats can
 * include the messages, reasoning, tool arguments and tool results. */
int64_t oxi_engine_save_session(OxiEngine *engine, const char *path);

/* Restores a session saved by oxi_engine_save_session from the same model with the same
 * options: the conversation continues from it as if computed here (oxi_engine_send continues
 * it; oxi_engine_chat reuses it when the conversation starts with its tokens). Returns the
 * tokens restored or -1. */
int64_t oxi_engine_load_session(OxiEngine *engine, const char *path);

/* Save an immutable snapshot in memory. It can outlive the engine and
 * contains the conversation. Free it with oxi_snapshot_free(). */
OxiSnapshot *oxi_engine_snapshot(OxiEngine *engine);

/* Resume a snapshot without consuming it. The same snapshot can be used
 * repeatedly on compatible engines. Returns the tokens restored or -1. */
int64_t oxi_engine_restore(OxiEngine *engine, const OxiSnapshot *snapshot);

/* Borrow the snapshot data until oxi_snapshot_free(). len must point to a
 * size_t and receives the byte count. Do not modify or free the bytes. */
const uint8_t *oxi_snapshot_data(const OxiSnapshot *snapshot, size_t *len);

/* Copies len bytes (an exported snapshot or .oxsnap file). Keep data readable
 * until the call returns. oxi_engine_restore() checks the contents. */
OxiSnapshot *oxi_snapshot_from_bytes(const uint8_t *data, size_t len);

/* Frees the snapshot. All uses of it and its data must have ended. NULL is OK. */
void oxi_snapshot_free(OxiSnapshot *snapshot);

/* With prompt_cache set: writes the conversation oxi_engine_chat left waiting (it does not delay
 * the reply; the next chat or oxi_engine_free also writes it). Returns 1 (written), 0 (nothing
 * to write) or -1. */
int oxi_engine_flush_prompt_cache(OxiEngine *engine);

/* With prompt_cache set: removes this model's snapshots from the prompt cache (those of other
 * models and options stay) and drops the conversation waiting to be stored. Returns the
 * snapshots removed, or -1. */
int64_t oxi_engine_clear_prompt_cache(OxiEngine *engine);

/* A typed decision ("System 1" of the Jev models): one prefill pass, a calibrated probability per
 * option, no generation. The conversation is not disturbed. `request_json` is a /v1/decide body:
 *   {"kind": "noul" | "score" | "choice",
 *    "state": "text" or a JSON value (serialized as Python's json.dumps),
 *    "question": "...",
 *    "options": ["...", ...],            (choice only: 2-256 options; 16 trained, more read
 *                                         through extra single-token labels)
 *    "attachments": {"images": ["a.png", ...], "max_soft_tokens": N}}   (optional, oxinfer only:
 *                                         image files placed before the state text, and the
 *                                         image token budget; format of oxi_engine_send_media)
 * Images (Qwen3.5-family bases that include the vision tower, e.g. Qwen/Qwen3.5-9B with
 * decision_from=autotrust/JEV-9B/vl, or autotrust/JEV-27B-VL): make "state" a list mixing text
 * and images, each placed where it appears:
 *   "state": ["Photo: ", {"image": "data:image/png;base64,..."}, "\nTask: ..."]
 * An image is {"image": REF} or {"type": "image_url", "image_url": {"url": REF}}, REF a base64
 * data URL, an http(s):// URL (fetched; builds with HTTP support), a file:// URL or a local
 * path; other non-string parts are serialized as JSON. Video and audio are not part of the
 * protocol and are refused.
 * Returns the response as a JSON object (free with oxi_string_free), or NULL on error:
 *   {"kind", "effective_kind", "options", "probabilities", "choice_index", "choice",
 *    "adaptation": "native" | "wide-labels", "protocol", "model",
 *    "usage": {"prompt_tokens", "completion_tokens", "total_tokens"}, "num_model_requests",
 *    "elapsed_seconds"}
 * noul options are ["false", "true"], score options "0".."5".
 *
 * For pewdsiepie/Ajax-Router (Jeff v1.3) use kind=choice and text or JSON state.
 * Put the latest field last in a JSON object. The default adapter takes 1-93 options,
 * decision_from=ajax-think-router takes 1-5. The response includes confidence.
 * Jeff accepts no media attachments or tournament strategy. */
char *oxi_decide(OxiEngine *engine, const char *request_json);

/* The loaded decision assets as JSON (protocol, model, readout, adapter, max_options,
 * native_choice_options, temperatures, source), or NULL when the model has none. */
char *oxi_decide_info_json(OxiEngine *engine);

/* CellGemma (google/cellgemma-e4b): the predicted expression response of a control cell to a
 * perturbation. Generates the ranked +GENE / -GENE list with the model card's prompt, then runs
 * the dataset's expression decoder over it. The conversation is reset; sampling and chat
 * settings are kept. `request_json` is a /v1/perturbations body:
 *   {"decoder": "k562",                   (the dataset: decoders/<name>/ of the checkpoint)
 *    "perturbation": "text",              ({kg:GENE}: the gene's knowledge-graph sentence)
 *    "drug": {"name", "smiles", "concentration"},   "knockdown": ["MYC", ...],
 *    "control": {"sample": N, "dataset": "..."} | {"genes": [...], "expression": [...]},
 *    "temperature": 0.7, "top_k": 64, "top_p": 0.95, "seed": N, "max_tokens": 8192,
 *    "text": "+GENE -GENE ...",           (decode this instead of generating)
 *    "top": 20, "vectors": true}
 * A perturbation (text, drug or knockdown) is required; the rest is optional.
 * Returns the response as a JSON object (free with oxi_string_free), or NULL on error:
 *   {"object": "perturbation", "model", "decoder", "perturbation", "prompt", "control_id",
 *    "text", "up", "down", "top": [{"gene", "lfc", "expression", "control"}], "finish_reason",
 *    "seed", "usage", "elapsed_seconds",
 *    and with vectors: "genes", "control", "baseline", "expression", "lfc"} */
char *oxi_perturb(OxiEngine *engine, const char *request_json);

/* The CellGemma assets of the loaded checkpoint as JSON ({"decoders": [...], "samples":
 * [{"dataset", "cell_line", "cells"}], "kg_sentences": bool}), or NULL when it has none. */
char *oxi_perturb_info_json(OxiEngine *engine);

/* ---- Runtime interventions (Qwen3.5 / 3.8, Qwen3, Llama 3, Gemma 4 / 3) --------------------------
 *
 * Applied while the model runs; the weights are not changed and nothing is reloaded, so they can
 * change between messages (only the small hook set is rebuilt; GPU decoding keeps its plan when
 * only strengths change). Layers are 0-based as in the checkpoint's module names. `spec_json`:
 *   {"neurons": [{"layer": 14, "neuron": 8949,          MLP neuron = index into down_proj's input
 *                 "expert": 3 | "shared",               MoE layers only
 *                 "op": "scale"|"zero"|"add"|"set"|"clamp", "value": F, "min": F, "max": F,
 *                 "dose": F,                            = value, op add
 *                 "unit": "raw" | "resid_median",       resid_median: value * median |h_L| /
 *                                                       |W_down[:, n]| (measured on the next
 *                                                       prompt unedited, or "resid_median": F)
 *                 "positions": "all"|"prompt"|"generated"}],
 *    "steer":   [{"file": "v.safetensors" | "v.gguf", "layers": [..] | "layer": L,
 *                 "vector": [...],                      inline instead of a file (with "layer")
 *                 "alpha": F, "point": "post"|"mid"|"pre", "normalize": false, "positions": ...}],
 *    "ablate":  [{"file": ..., "direction_layer": L, "vector": [...], "layers": [..], "positions"}],
 *    "sae":     [{"sae": "Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50/layer12.sae.pt", "layer": L,
 *                 "features": [{"id": F, "op": "clamp"|"scale"|"add"|"zero", "value": V}],
 *                 "positions": ...}],
 *    "sae_inspect": [{"sae": ..., "layer": L, "top_k": K}],
 *    "heretic": [{"file": "directions.safetensors" | "directions": [[...], ...],
 *                 "direction_index": F | null,          one interpolated direction, or per layer
 *                 "weight_distributions": {"attn.o_proj": {"max_weight": F, "max_weight_position": F,
 *                   "min_weight": F, "min_weight_distance": F}, "mlp.down_proj": {...}},
 *                 "positions": ...}],                   Heretic's weighted ablation (docs/heretic.md)
 *    "glp":     [{"file": "vector.gguf", "alpha": F,     a GLP vector (weightless): projected out or
 *                 "layers": [..], "positions": ...}]}   added as its glp.* metadata says; alpha
 *                                                       default glp.alpha_default
 * Vector files: safetensors with `layers.N` (the output of layer N), llama.cpp / repeng GGUF
 * control vectors (`direction.N`, same meaning) or torch .pt; a GLP file whose glp.mode is not
 * add is refused there (a "glp" entry takes it). Returns 0 or -1. */
int oxi_engine_set_interventions(OxiEngine *engine, const char *spec_json);

/* Token hook: called with the reply's `n` tokens so far each time one is committed (the new one
 * last; once with n = 0 when a reply starts). Write up to `cap` (4096) token ids into `out` for
 * the model to read next and return their count (0: none); sampling resumes after them. Forced
 * tokens go through the model like sampled ones (cache, conversation, streamed text, the
 * reply), count in max_tokens and take precedence over response_format / forced tool calls; a
 * forced stop token ends the reply. Drafts of speculative decoding never reach the hook. Runs
 * on the generating thread. */
typedef size_t (*oxi_token_hook_fn)(void *user, const uint32_t *reply, size_t n, uint32_t *out, size_t cap);

/* Sets the token hook of the following replies (NULL removes it). Returns 0 or -1. */
int oxi_engine_set_token_hook(OxiEngine *engine, oxi_token_hook_fn hook, void *user);

/* The LoRA adapters attached at load (lora= options) as a JSON array of {"index", "path",
 * "format" ("peft" or "gguf"), "rank", "alpha", "strength", "modules", "merged", "bytes",
 * "skipped"}. Free with oxi_string_free. */
char *oxi_engine_loras_json(OxiEngine *engine);

/* Sets the strength of LoRA adapter `index` (0 switches it off: exactly the base model) for the
 * following messages; the conversation starts again. Returns 0, or -1 for no such adapter or one
 * merged into the weights (lora_merge=1). */
int oxi_engine_set_lora_strength(OxiEngine *engine, size_t index, float strength);

/* The interventions in effect as JSON ("null" when none). Free with oxi_string_free. */
char *oxi_engine_interventions_json(OxiEngine *engine);

/* Measures the median norm of every layer's output (positions 1..) on `text`, fed as is, with the
 * unedited model, for "resid_median" edits (kept for later oxi_engine_set_interventions calls).
 * Returns {"resid_median": [per layer]} or NULL on error. */
char *oxi_engine_calibrate(OxiEngine *engine, const char *text);

/* The SAE features recorded by "sae_inspect" during the last message: a JSON array of
 * {"pos", "layer", "top": [[feature, activation], ...]}. */
char *oxi_engine_sae_features_json(OxiEngine *engine);

/* Captures the layer outputs of two prompt sets and writes their difference of means per layer
 * (safetensors `layers.N`, usable in "steer" and "ablate"). `request_json`:
 *   {"positive": ["...", ...] | "file.txt", "negative": [...] | "file.txt",
 *    "pool": "last" | "mean", "chat": true, "output": "direction.safetensors"}
 * Returns {"output", "layers", "norms": {"N": |direction|}} or NULL on error. */
char *oxi_engine_make_direction(OxiEngine *engine, const char *request_json);

/* ---- Speech to text (Whisper) ------------------------------------------------------------------
 *
 * openai/whisper-{tiny,base,small,medium,large-v3,large-v3-turbo} (and .en) and the distil-whisper models:
 * Hugging Face safetensors checkpoints with model_type "whisper". Audio of any length (30 s
 * windows, moved along by the predicted timestamps past 30 s). The encoder runs on the GPU
 * when one is active; decoding runs on the CPU. A transcriber follows the engine's threading
 * rules: one call at a time, oxi_transcriber_cancel() from any thread. */

typedef struct OxiTranscriber OxiTranscriber;

/* One finished segment as a JSON object (`len` bytes at `segment_json`, not NUL-terminated), the
 * same as the entries of the result's "segments". Called after each 30 s window is decoded.
 * Return non-zero to stop the transcription (the result then has "stopped": true). */
typedef int (*oxi_segment_fn)(void *user, const char *segment_json, size_t len);

/* Loads a Whisper model: a directory or a repo id (downloaded first, see oxi_download).
 * `options`: NULL or "key=value" pairs separated by newlines or ';':
 *   threads=N                  CPU threads (process-wide)
 *   device=auto|cpu|metal      where the encoder runs (process-wide, first model wins)
 *   precision=f32|f16|bf16|q8|q4  weights of both encoder and decoder (default bf16; f32 gives
 *                              transformers' float32 transcripts token for token; f32 and f16 run
 *                              on the CPU only)
 *   encoder=..., decoder=...   the same for one part; quant=q8|q4 is decoder=
 *   mmap=0|1                   map the checkpoint while converting it (default 1)
 *   cache_dir=PATH             where repo ids are downloaded
 *   gpu_exact=0|1              GPU matmuls bit-identical to the CPU (process-wide)
 * Returns NULL on error. */
OxiTranscriber *oxi_transcriber_load(const char *model, const char *options, oxi_progress_fn progress, void *user);

/* Frees a transcriber (NULL is ignored); no other call on it may be running. */
void oxi_transcriber_free(OxiTranscriber *t);

/* Stops the running transcription at the next token (any thread). The call returns the
 * segments finished so far, with "stopped": true. */
void oxi_transcriber_cancel(const OxiTranscriber *t);

/* Model information as JSON: path, d_model, encoder_layers, decoder_layers, n_mels, vocab_size,
 * multilingual, encoder, decoder (precisions), device, threads, load_secs. */
char *oxi_transcriber_info_json(OxiTranscriber *t);

/* Transcription options (`options_json`, NULL or "" for the defaults), a JSON object with any of:
 *   "language": "fr" | "french" | "<|fr|>" | null   spoken language (null: detected from the
 *                                                   first 30 s, or the model's default)
 *   "task": "transcribe" | "translate"             translate = speech to English text
 *   "timestamps": false          segment-level timestamps (always on past 30 s of audio)
 *   "word_timestamps": false     word-level times (implies timestamps)
 *   "temperatures": [0.0]        decoding temperatures tried in order (0 = greedy); the next is
 *                                used when a window fails the thresholds below
 *   "compression_ratio_threshold": null   e.g. 2.4: retry repetitive windows
 *   "logprob_threshold": null             e.g. -1.0: retry unlikely windows
 *   "no_speech_threshold": null           e.g. 0.6: skip silent windows (needs logprob_threshold)
 *   "condition_on_prev_tokens": false     feed each window the previous text
 *   "initial_prompt": null       context text (names, spelling, style)
 *   "prefix": null               text the transcript starts with
 *   "suppress_tokens": null      token ids never generated (null: the model's list)
 *   "suppress_blank": true       no blank / end of text as the first token
 *   "max_new_tokens": null       per window
 *   "seed": 0                    sampling seed (temperatures above 0)
 *   "beam_size": null            beam search with this many beams at temperature 0, as
 *                                openai-whisper does it (null: greedy)
 *   "patience": null             beam search ends after round(beam_size * patience) finished
 *                                hypotheses (null: 1.0)
 *   "length_penalty": null       rank the finished hypotheses by logprob / ((5 + length) / 6)^a,
 *                                a in 0..1 (null: logprob / length)
 *   "best_of": null              sequences sampled at each temperature above 0, the best kept
 *   "transcript_mode": null      Cohere Transcribe 2: "verbatim" (fillers and repetitions kept,
 *                                the default) or "clean"; an error for the other models
 * Cohere Transcribe 2 (CohereLabs/cohere-transcribe-2.0) takes "language" (one of its 14, or
 * null: detected, not reported), "transcript_mode", "word_timestamps", "temperatures" (the
 * first), "seed", "max_new_tokens", "suppress_tokens"; one segment per 35 s chunk.
 * openai-whisper's robust defaults: {"temperatures": [0, 0.2, 0.4, 0.6, 0.8, 1],
 *   "compression_ratio_threshold": 2.4, "logprob_threshold": -1, "no_speech_threshold": 0.6}.
 *
 * The result is a JSON object (free with oxi_string_free), or NULL on error:
 *   {"text", "language" (code, "en" for English-only models), "language_probability" (null when
 *    given), "stopped",
 *    "segments": [{"id", "start", "end" (seconds), "text", "tokens", "temperature",
 *                  "avg_logprob", "compression_ratio", "no_speech_prob",
 *                  "words": [{"word", "start", "end", "probability"}] (word timestamps only)}],
 *    "stats": {"audio_secs", "mel_secs", "encode_secs", "decode_secs", "total_secs", "windows",
 *              "tokens", "rtf"}} */

/* Transcribes `n` mono float samples in [-1, 1] at `sample_rate` Hz (resampled to 16 kHz).
 * `cb` may be NULL. */
char *oxi_transcribe_pcm(OxiTranscriber *t, const float *samples, size_t n, int sample_rate, const char *options_json,
                         oxi_segment_fn cb, void *user);

/* Transcribes an audio file (WAV, MP3, FLAC, AAC/M4A, Ogg Vorbis/Opus, ...; needs the `media`
 * feature, which `cargo build-capi` enables). `cb` may be NULL. */
char *oxi_transcribe_file(OxiTranscriber *t, const char *path, const char *options_json, oxi_segment_fn cb, void *user);

/* ---- Janus-Pro and JanusFlow: text to image and image understanding -------------------------
 *
 * deepseek-ai/Janus-Pro-1B and -7B, deepseek-ai/JanusFlow-1.3B (over oxinfer::janus; the variant
 * is read from the checkpoint). One language model writes 384x384 images (Janus-Pro: 576 image
 * tokens; JanusFlow: rectified flow in the SDXL VAE's latent space; both with classifier-free
 * guidance, the conditional and unconditional sequences batched) and answers questions about
 * images. Same threading rules as engines: one call at a time, oxi_janus_cancel() from any
 * thread. */

typedef struct OxiJanus OxiJanus;

/* A generated image: `index` in the batch, tightly packed RGB8 (`len` = width * height * 3
 * bytes), valid during the call only. */
typedef void (*oxi_image_fn)(void *user, int index, int width, int height, const uint8_t *rgb, size_t len);

/* Image-generation progress: `step` of `steps` image tokens sampled (JanusFlow: flow steps
 * done). Return non-zero to cancel. */
typedef int (*oxi_step_fn)(void *user, int step, int steps);

/* Loads a Janus-Pro or JanusFlow model (directory or repo id). `options`: `key=value` lines or `;`-separated
 * pairs, NULL for the defaults:
 *   quant=bf16|q8|q4      language model and image head precision (default bf16)
 *   mmap=0|1              map the weights instead of reading them into memory
 *   device=auto|cpu|metal|cuda|vulkan
 *   cache_dir=PATH        where repo ids are downloaded
 *   generation=0|1        load the text-to-image parts (default 1)
 *   understanding=0|1     load the image encoder (default 1)
 *   vae=PATH|REPO         JanusFlow: the VAE decoding the latents (default the checkpoint's
 *                         vae/ folder if any, else stabilityai/sdxl-vae) */
OxiJanus *oxi_janus_load(const char *model, const char *options, oxi_progress_fn progress, void *user);

/* Frees a Janus model (NULL is ignored); no other call on it may be running. */
void oxi_janus_free(OxiJanus *j);

/* Stops the running generation or answer (any thread); it then fails with "cancelled". */
void oxi_janus_cancel(const OxiJanus *j);

/* Text to image. `options_json` (NULL or {} for the defaults, every key optional):
 *   {"cfg_weight": null (the model's: 5, JanusFlow 2), "seed": 42,
 *    "parallel_size": 1 (images generated together in one batch),
 *    "temperature": 1 (0 = greedy), "top_k": 0 (off), "top_p": 1 (off)     Janus-Pro's sampling
 *    "steps": 30                                                           JanusFlow's Euler steps
 *    "width": 0, "height": 0 (the models' own and only size, 384x384; other values resample
 *                             that image with a Lanczos filter)}
 * Each image is passed to `on_image`; `on_step` (may be NULL) is called after every image-token
 * (JanusFlow: flow) step. Returns the number of images, or -1 (error, or cancelled). */
int oxi_janus_generate(OxiJanus *j, const char *prompt, const char *options_json, oxi_image_fn on_image, oxi_step_fn on_step,
                       void *user);

/* Answers `question` about images: `images_json` is a JSON array of image file paths (needs the
 * `media` feature) or NULL. Each image goes at an "<image_placeholder>" of the question, or
 * before it. `options_json` (NULL for the defaults): {"max_tokens": 512, "temperature": 0
 * (greedy), "top_k": 0, "top_p": 1, "seed": 42, "system_prompt": null (the model's; "" for
 * none)}. The text streams to `cb` (may be NULL; `thinking` is always 0). Returns the answer. */
char *oxi_janus_understand(OxiJanus *j, const char *question, const char *images_json, const char *options_json, oxi_token_fn cb,
                           void *user);

/* oxi_janus_understand() with one image given as tightly packed RGB8 pixels. */
char *oxi_janus_understand_rgb(OxiJanus *j, const char *question, const uint8_t *rgb, int width, int height,
                               const char *options_json, oxi_token_fn cb, void *user);

/* The next turn of the handle's conversation: as oxi_janus_understand(), but the model knows the
 * earlier questions, their images and its answers (`images_json`: the images this question adds,
 * NULL for none; "system_prompt" counts on the first turn only). An error ends the conversation;
 * oxi_janus_chat_reset() starts a new one. */
char *oxi_janus_chat(OxiJanus *j, const char *question, const char *images_json, const char *options_json, oxi_token_fn cb,
                     void *user);
void oxi_janus_chat_reset(OxiJanus *j);

/* ---- Nemotron-Labs-Image: autoregressive text to image (nvidia/Nemotron-Labs-Image-30B-A3B) ------
 *
 * The Nemotron-H 30B-A3B language model writes the image as visual tokens (16x16 pixels each),
 * which the bundled L24SQ ViT tokenizer renders (over oxinfer::nemotron_image). Same threading
 * rules as engines: one call at a time, oxi_nemotron_image_cancel() from any thread. */

typedef struct OxiNemotronImage OxiNemotronImage;

/* Loads a checkpoint: a directory, a GGUF file, or a repo id (nvidia/Nemotron-Labs-Image-30B-A3B,
 * or org/name:QUANT for a GGUF repository). `options`: `key=value` lines or `;`-separated pairs,
 * NULL for the defaults:
 *   quant=bf16|q8|q4       language model precision for the float32 release (GGUF files keep theirs)
 *   mmap=0|1               map the weights instead of reading them into memory
 *   device=auto|cpu|metal|cuda|vulkan
 *   cache_dir=PATH         where repo ids are downloaded
 *   tokenizer=PATH|REPO    the image tokenizer folder (default: the checkpoint's own
 *                          Nemotron-Labs-Image-Tokenizer/, else NVIDIA's, fetched)
 *   vit_precision=bf16|f32 the tokenizer's weights (default bf16)
 *   encoder=0|1            load the tokenizer's encoder, for source images (default 1) */
OxiNemotronImage *oxi_nemotron_image_load(const char *model, const char *options, oxi_progress_fn progress, void *user);

/* Frees a model (NULL is ignored); no other call on it may be running. */
void oxi_nemotron_image_free(OxiNemotronImage *m);

/* Stops the running generation (any thread); it then fails with "generation stopped". */
void oxi_nemotron_image_cancel(const OxiNemotronImage *m);

/* Text to image. `images_json`: a JSON array of source image paths the instruction refers to
 * (editing; NULL or [] for none). `options_json` (NULL or {} for the model card's defaults, every
 * key optional):
 *   {"width": 1024, "height": 1024 (multiples of 16; recommended 1024x1024, 1184x880, 1248x832,
 *    880x1184; 0 and 0: the first source image's size), "temperature": 0.9, "top_p": 1,
 *    "top_k": 0, "seed": 42, "num_images": 1 (seeds seed, seed + 1, ...),
 *    "system_prompt": null (the card's), "structure": "grid" (header and rows written for the
 *    size asked for) | "free" (every token sampled, the size the model writes),
 *    "max_tokens": 0 ("free": the grid plus slack), "guidance": null (classifier-free guidance
 *    against the prompt without its instruction; null: 1 = off for text to image, 2 with source
 *    images), "image_guidance": 1 (guidance on the source images; a third sequence when not 1),
 *    "source_layout": "turn" (sources as earlier replies of the conversation) | "inline" (in the
 *    user turn before the instruction), "source_prompt": "" (the request the sources answer)}
 * Each image is passed to `on_image`; `on_step` (may be NULL) is called after every visual token
 * (step counts over all the images), non-zero cancels. Returns the number of images, or -1. */
int oxi_nemotron_image_generate(OxiNemotronImage *m, const char *prompt, const char *images_json, const char *options_json,
                                oxi_image_fn on_image, oxi_step_fn on_step, void *user);

/* ---- Qwen-Image: instruction-based image editing and text to image --------------------------
 *
 * Qwen/Qwen-Image-Edit-2511, -Edit-2509, -Edit and Qwen/Qwen-Image diffusers folders (over
 * oxinfer::qwen_image): Qwen2.5-VL-7B encodes the instruction with the input images, the 20B
 * MMDiT denoises with the images' latents as extra tokens, the VAE decodes. Qwen/Qwen-Image-2.1
 * and -2.1-Turbo folders load the same way (Qwen3-VL-8B, a 7B transformer; text to image and
 * edits, the RGB channels of their RGBA output; no strength, mask or ControlNet). Same threading
 * rules as engines: one call at a time, oxi_qwen_image_cancel() from any thread. */

typedef struct OxiQwenImage OxiQwenImage;

/* Loads a Qwen-Image pipeline (directory or repo id): configs and VAE now, the text encoder and
 * the transformer on first use. `options`: `key=value` lines or `;`-separated pairs, NULL for
 * the defaults:
 *   quant=bf16|q8|q4       transformer precision (a GGUF transformer keeps its own)
 *   text_quant=bf16|q8|q4  text encoder precision
 *   mmap=0|1               map the weights instead of reading them into memory
 *   transformer=PATH       the transformer from a GGUF file (e.g. qwen-image-edit-2511-Q4_0.gguf)
 *                          or a single safetensors file (FP8 scaled checkpoints)
 *   controlnet=PATH        a ControlNet folder or repo id (InstantX/Qwen-Image-ControlNet-Union,
 *                          -Inpainting), used by requests with "control_images"
 *   lora=FILE[:SCALE]      a LoRA merged into the transformer (repeatable); a Lightning LoRA
 *                          (file name with "lightning" and "4steps" / "8steps") switches the
 *                          defaults to its settings
 *   keep_text_encoder=0|1  keep the 16 GB text encoder loaded between calls (default 0)
 *   stream=0|1             stream the transformer's blocks from storage
 *   device=auto|cpu|metal|cuda|vulkan
 *   device_passes=0|1      whole transformer passes on the GPU (default 1); 0: op by op
 *   split_attention=0|1    in those passes, attention with split half-precision queries / keys
 *                          (default 1, as exact as f32 ones); 0: f32 operands */
OxiQwenImage *oxi_qwen_image_load(const char *model, const char *options, oxi_progress_fn progress, void *user);

/* Frees a pipeline (NULL is ignored); no other call on it may be running. */
void oxi_qwen_image_free(OxiQwenImage *q);

/* Stops the running edit between denoising steps (any thread); it then fails with "cancelled". */
void oxi_qwen_image_cancel(const OxiQwenImage *q);

/* Edits images following an instruction, or generates from the prompt alone without images.
 * `request_json`: {"prompt": "make it winter", every other key optional:
 *   "images": ["in.png", ...] (files, decoded with the `media` feature; Edit-2509 / 2511 take
 *   several), "negative": " ", "true_cfg": 4 (guidance when > 1 with a negative prompt),
 *   "steps": 40, "seed": 42, "width" / "height" (default: the last image's aspect ratio at about
 *   1024x1024, multiples of 16), "lightning": true|false (default: whether a Lightning LoRA is
 *   loaded: its steps, no guidance, shift 3),
 *   "strength": 0..1 (start from the first image noised to that part of the schedule: image to
 *   image with Qwen-Image / -2512, default 0.6), "mask": "mask.png" (inpaint the white region of
 *   that image; with an inpainting ControlNet, of the control image),
 *   "control_images": ["canny.png", ...] with "control_scale": [1.0] (one for all, or one each),
 *   "control_start" / "control_end" (the part of the steps the ControlNet acts on, 0 and 1),
 *   "cfg_normalize": true}
 * Qwen-Image-Layered (RGBA layers) is not served by this call: Pipeline::decompose or the CLI.
 * The image is passed to `on_image` (index 0); `on_step` (may be NULL) is called after every
 * denoising step, non-zero cancels. Returns 1, or -1 (error, or cancelled). */
int oxi_qwen_image_edit(OxiQwenImage *q, const char *request_json, oxi_image_fn on_image, oxi_step_fn on_step, void *user);

/* oxi_qwen_image_edit() with `n` more input images as tightly packed RGB8 pixels (`rgb[i]`,
 * `widths[i]` x `heights[i]`), after those of the request's "images". */
int oxi_qwen_image_edit_rgb(OxiQwenImage *q, const char *request_json, const uint8_t *const *rgb, const int *widths,
                            const int *heights, int n, oxi_image_fn on_image, oxi_step_fn on_step, void *user);

/* ---- OmniGen2: instruction-based image editing, in-context generation, text to image -----------
 *
 * OmniGen2/OmniGen2 diffusers folders (over oxinfer::omnigen2): Qwen2.5-VL-3B encodes the
 * instruction, the 4B transformer denoises with the input images' latents as their own token
 * streams (dual text / image guidance), the FLUX VAE decodes. For questions about images, load
 * the folder's mllm/ as an engine (oxi_engine_load). Same threading rules as engines: one call at
 * a time, oxi_omnigen2_cancel() from any thread. */

typedef struct OxiOmniGen2 OxiOmniGen2;

/* Loads an OmniGen2 pipeline (directory or repo id): configs and VAE now, the text encoder and
 * the transformer on first use. `options`: `key=value` lines or `;`-separated pairs, NULL for
 * the defaults:
 *   quant=bf16|q8|q4       transformer precision (q4: about 2.3 GB of weights)
 *   text_quant=bf16|q8|q4  text encoder precision
 *   text_encoder=PATH      the Qwen2.5-VL-3B weights from another folder (OmniGen2's mllm/ is
 *                          Qwen/Qwen2.5-VL-3B-Instruct stored as float32; the bf16 original
 *                          is half the download)
 *   mmap=0|1               map the weights instead of reading them into memory
 *   transformer=PATH       the transformer from a GGUF file or another folder
 *   keep_text_encoder=0|1  keep the text encoder loaded between calls (default 0)
 *   device=auto|cpu|metal|cuda|vulkan */
OxiOmniGen2 *oxi_omnigen2_load(const char *model, const char *options, oxi_progress_fn progress, void *user);

/* Frees a pipeline (NULL is ignored); no other call on it may be running. */
void oxi_omnigen2_free(OxiOmniGen2 *q);

/* Stops the running edit between denoising steps (any thread); it then fails with "cancelled". */
void oxi_omnigen2_cancel(const OxiOmniGen2 *q);

/* Edits images following an instruction ("add a hat to the cat"), composes several ("the cat
 * of the first image on the sofa of the second"), or generates from the prompt alone without
 * images. `request_json`: {"prompt": "...", every other key optional:
 *   "images": ["in.png", ...] (files, decoded with the `media` feature; up to 5 in all),
 *   "negative": "..." (default: the official negative prompt), "steps": 50,
 *   "text_guidance": 5, "image_guidance": 2, "cfg_range": [0, 1], "seed": 0,
 *   "width" / "height" (default: one input image's size, else 1024x1024; a single input image
 *   is resized to an explicit size), "max_pixels": 1048576, "max_side": 1024 (input images),
 *   and, changing the result (all off by default): "scheduler": "euler" | "dpmsolver++",
 *   "teacache": 0.05 (TeaCache with this threshold), "taylorseer": true,
 *   "sample_posterior": true (sample the VAE posterior of input images instead of its mean)}
 * `n` more input images come as tightly packed RGB8 pixels (`rgb[i]`, `widths[i]` x
 * `heights[i]`; NULLs when `n` is 0), after those of "images". The image is passed to
 * `on_image` (index 0); `on_step` (may be NULL) is called after every denoising step, non-zero
 * cancels. Returns 1, or -1 (error, or cancelled). */
int oxi_omnigen2_edit(OxiOmniGen2 *q, const char *request_json, const uint8_t *const *rgb, const int *widths,
                      const int *heights, int n, oxi_image_fn on_image, oxi_step_fn on_step, void *user);

/* ---- MOSS-Image: text to image (lodestones/Kromoss, OpenMOSS-Team/MOSS-Image-*) ---------------
 *
 * MOSS-Image diffusers folders (over oxinfer::moss_image): Qwen3.5-9B encodes the prompt, the 5B
 * single-stream DiT denoises (CFG with block 22 left out of the negative branch by default), the
 * FLUX.2 VAE decodes. Same threading rules as engines: one call at a time, oxi_moss_image_cancel()
 * from any thread. */

typedef struct OxiMossImage OxiMossImage;

/* Loads a pipeline: a directory, a repo id, or a preset id ("kromoss", "kromoss-dmd2",
 * "kromoss-dmd", "kromoss-famegrid"; see oxi_presets_json()). The transformer and VAE load now,
 * the text encoder on first use. `options`: `key=value` lines or `;`-separated pairs, NULL for
 * the defaults:
 *   preset=ID              a preset's LoRAs and generation defaults
 *   quant=bf16|q8|q4       transformer precision
 *   text_quant=bf16|q8|q4  text encoder precision
 *   transformer=PATH       another transformer: diffusers folder, ComfyUI single file, or GGUF
 *                          (molbal/Kromoss-GGUF/kromoss-Q8_0.gguf)
 *   text_encoder=PATH      the Qwen3.5-9B weights from elsewhere (default: text_encoder/, or the
 *                          cached Qwen/Qwen3.5-9B, which is the same model)
 *   vae=PATH               another FLUX.2 VAE folder
 *   lora=FILE[:STRENGTH]   a LoRA (kohya / PEFT low-rank, LyCORIS LoKr / LoHa; repeatable)
 *   lora_merge=0|1         merge low-rank LoRAs into the weights too (faster on a GPU)
 *   keep_text_encoder=0|1  keep the text encoder loaded between calls (default 0)
 *   in_memory=0|1          read the transformer into memory instead of mapping it
 *   cache_dir=DIR, device=auto|cpu|metal|cuda|vulkan */
OxiMossImage *oxi_moss_image_load(const char *model, const char *options, oxi_progress_fn progress, void *user);

/* Frees a pipeline (NULL is ignored); no other call on it may be running. */
void oxi_moss_image_free(OxiMossImage *q);

/* Stops the running generation between denoising steps (any thread); it then fails. */
void oxi_moss_image_cancel(const OxiMossImage *q);

/* Generates an image. `request_json`: {"prompt": "...", every other key optional, defaults
 * from the preset, else the release's: "negative": "", "steps": 50, "guidance": 3, "seed": 42,
 * "width" / "height": 1024 (multiples of 16), "uncond_skip_layers": [22], "slg_layers": [],
 * "slg_scale": 0, "slg_start": 0, "slg_stop": 1, "shift": 5,
 * "schedule": "moss" | "simple" | "beta" | "beta57", "sampler": "euler" | "er_sde",
 * "trigger": "famegrid" (put first in prompts lacking it)}. The image is passed to `on_image`
 * (index 0); `on_step` (may be NULL) after every step, non-zero cancels. Returns 1, or -1. */
int oxi_moss_image_generate(OxiMossImage *q, const char *request_json, oxi_image_fn on_image, oxi_step_fn on_step,
                            void *user);

/* The curated presets (base model, LoRAs and strengths, trigger word, generation defaults) as a
 * JSON array; free with oxi_string_free(). */
char *oxi_presets_json(void);

/* ---- Step1X-Edit: instruction-based image editing ---------------------------------------------
 *
 * stepfun-ai/Step1X-Edit-v1p2 (and -v1p2-preview, -v1p1-diffusers) diffusers folders (over
 * oxinfer::step1x): Qwen2.5-VL-7B reads the instruction and the image, a connector feeds a
 * FLUX-style 12B MMDiT that denoises with the image's latents as extra tokens, the FLUX VAE
 * decodes. Same threading rules as engines: one call at a time, oxi_step1x_cancel() from any
 * thread. */

typedef struct OxiStep1x OxiStep1x;

/* Loads a pipeline (directory or repo id): configs and VAE now, the text encoder and the
 * transformer on first use. `options`: `key=value` lines or `;`-separated pairs, NULL for the
 * defaults:
 *   quant=bf16|q8|q4       transformer precision
 *   text_quant=bf16|q8|q4  text encoder precision
 *   mmap=0|1               map the weights instead of reading them into memory
 *   transformer=PATH       the transformer from another folder or file (same tensor names)
 *   keep_text_encoder=0|1  keep the 16 GB text encoder loaded between calls (default 0)
 *   stream=0|1             stream the transformer's blocks from storage
 *   exact_attention=0|1    f32 attention on the GPU (default 0: the half-precision kernels)
 *   device=auto|cpu|metal|cuda|vulkan */
OxiStep1x *oxi_step1x_load(const char *model, const char *options, oxi_progress_fn progress, void *user);

/* Frees a pipeline (NULL is ignored); no other call on it may be running. */
void oxi_step1x_free(OxiStep1x *s);

/* Stops the running edit between denoising steps (any thread); it then fails with "cancelled". */
void oxi_step1x_cancel(const OxiStep1x *s);

/* Edits an image following an instruction: `rgb` (tightly packed RGB8, `width` x `height`) when
 * not NULL, else the request's "images"[0]; without either, text to image.
 * `request_json`: {"prompt": "make it winter", every other key optional:
 *   "images": ["in.png"] (decoded with the `media` feature), "negative": "" (default; text to
 *   image: a list of defects), "true_cfg": 6, "steps": 28, "seed": 42, "size_level": 1024 (the
 *   working resolution: about size_level^2 pixels at the image's aspect ratio), "width" /
 *   "height" (the returned size; default the input's), "think": false (v1.2: the VL model
 *   rewrites the instruction first), "sample_posterior": false (sample the VAE posterior of
 *   the input image instead of its mean)}
 * The image is passed to `on_image` (index 0); `on_step` (may be NULL) is called after every
 * denoising step, non-zero cancels. Returns 1, or -1 (error, or cancelled). */
int oxi_step1x_edit(OxiStep1x *s, const char *request_json, const uint8_t *rgb, int width, int height,
                    oxi_image_fn on_image, oxi_step_fn on_step, void *user);

/* ---- Text to speech (Orpheus TTS) --------------------------------------------------------------
 *
 * canopylabs/orpheus-3b-0.1-ft (gated; unsloth/orpheus-3b-0.1-ft is an ungated copy) and other
 * Orpheus checkpoints (Llama 3 with SNAC audio tokens): the pretrained base
 * (unsloth/orpheus-3b-0.1-pretrained, for voice cloning) and the multilingual research models
 * (ungated copies: Our-Org-2/3b-{fr,de,ko,hi,zh,es_it}-ft-research_release), decoded to 24 kHz
 * mono audio by the SNAC codec (hubertsiuzdak/snac_24khz). A speaker follows the engine's threading rules: one call at a
 * time, oxi_speaker_cancel() from any thread. */

typedef struct OxiSpeaker OxiSpeaker;

/* Streamed audio: `n` mono float samples in [-1, 1] at `sample_rate` Hz, the first being sample
 * `start` of the utterance (chunks follow each other without gaps). Return non-zero to stop. */
typedef int (*oxi_audio_fn)(void *user, const float *samples, size_t n, uint64_t start, int sample_rate);

/* Loads an Orpheus model (directory or repo id) and the SNAC decoder.
 * `options`: NULL or "key=value" pairs separated by newlines or ';':
 *   threads=N                  CPU threads (process-wide)
 *   device=auto|cpu|metal      where the prompt's matmuls run (process-wide, first model wins)
 *   quant=bf16|q8|q4           language-model weights (default bf16; q4 is fastest)
 *   mmap=0|1                   map the weights instead of reading them into memory
 *   snac=DIR|org/name          the SNAC decoder (default hubertsiuzdak/snac_24khz)
 *   snac_f32=0|1               SNAC weights in f32 (default 1, exact) or bf16
 *   cache_dir=PATH             where repo ids are downloaded
 *   gpu_decode=0|1             generate a whole token per GPU submission (default 1; process-wide)
 * Returns NULL on error. */
OxiSpeaker *oxi_speaker_load(const char *model, const char *options, oxi_progress_fn progress, void *user);

/* Frees a speaker (NULL is ignored); no other call on it may be running. */
void oxi_speaker_free(OxiSpeaker *s);

/* Stops the running utterance after the current token (any thread); the call returns the audio
 * generated so far, with code 2. */
void oxi_speaker_cancel(const OxiSpeaker *s);

/* Model information as JSON: path, snac_path, layers, hidden_size, quant, device, threads,
 * sample_rate, load_secs, voices (the known voices of the checkpoint's languages), languages
 * (ISO 639-1 codes from the model card, e.g. ["fr"]), pretrained (a base model: no voices,
 * clone one with references), snac_encoder (references can be encoded). */
char *oxi_speaker_info_json(OxiSpeaker *s);

/* Voice cloning: encodes a reference clip, `n` mono samples in [-1, 1] at `sample_rate` Hz
 * (resampled to 24 kHz), that says `text`. Returns the reference as JSON ({"text", "frames"}),
 * to put in the speak options' "references" array; NULL on error. Free with oxi_string_free. */
char *oxi_speaker_encode_reference(OxiSpeaker *s, const float *samples, size_t n, int sample_rate, const char *text);

/* oxi_speaker_encode_reference() of an audio file (WAV; any format oxideav decodes when built
 * with the `media` feature). */
char *oxi_speaker_encode_reference_file(OxiSpeaker *s, const char *path, const char *text);

/* Speak options (`options_json`, NULL or "" for the defaults), a JSON object with any of:
 *   "voice": "tara"              tara, leah, jess, leo, dan, mia, zac, zoe (English model); null
 *                                or "" for no voice prefix; any name is passed through
 *   "temperature": 0.6           0 = greedy
 *   "top_p": 0.8, "top_k": 0     (0 = no top-k cut)
 *   "repetition_penalty": 1.1    over the prompt and the generated tokens; >= 1.1 is needed for
 *                                stable speech, higher speaks faster
 *   "max_tokens": 1200           7 tokens per 85 ms frame: 1200 is about 14 s of audio
 *   "seed": 42
 *   "constrained": true          sample only tokens valid at each position (and skip most of the
 *                                output layer); false samples the whole vocabulary
 *   "noise": true                SNAC's noise blocks (false: deterministic waveform)
 *   "context_left": 2, "context_right": 2, "chunk_frames": 1   streaming windows, in frames
 *                                (3 / 3: the stream equals a full decode; 1 / 2: the official one)
 *   "loop_guard": 3              after a frame repeats this many times in a row (how greedy decoding
 *                                fails with q4 weights), sample the rest at temperature >= 0.6,
 *                                top-p <= 0.8; 0 = off
 *   "max_secs_per_byte": 0.25    at most 3 s + this many seconds of audio per byte of text; 0 = off
 *   "references": [...]          voice cloning: reference utterances placed before the text, each
 *                                {"text": "what it says", "audio": "ref.wav"} or an object from
 *                                oxi_speaker_encode_reference(); "voice" is then ignored. Best with
 *                                a pretrained model (unsloth/orpheus-3b-0.1-pretrained)
 * Emotion tags such as <laugh>, <sigh>, <chuckle>, <cough>, <sniffle>, <groan>, <yawn>, <gasp>
 * go in the text. */

/* Speaks `text`. With `cb`, audio is streamed while it is generated (decoded in overlapping
 * windows); otherwise it is decoded once at the end. The whole utterance goes to
 * `*samples_out` (free with oxi_audio_free), `*n_out` and `*sample_rate_out` (24000); any of the
 * three may be NULL. Returns 0 (end of speech), 1 (max_tokens reached), 2 (cancelled) or -1. */
int oxi_speak(OxiSpeaker *s, const char *text, const char *options_json, oxi_audio_fn cb, void *user, float **samples_out,
              size_t *n_out, int *sample_rate_out);

/* Frees samples returned by oxi_speak (`n` as returned; NULL is ignored). */
void oxi_audio_free(float *samples, size_t n);

/* Speaks `text` into a 16-bit PCM mono WAV file at `path`. `cb` may be NULL. Returns as
 * oxi_speak. */
int oxi_speak_wav(OxiSpeaker *s, const char *text, const char *options_json, const char *path, oxi_audio_fn cb, void *user);

/* Statistics of the last utterance as JSON (null before the first): prompt_tokens, tokens,
 * frames, dropped_tokens, loops (loop-guard catches), audio_secs, prefill_secs, generate_secs, snac_secs, total_secs,
 * first_chunk_secs (streaming), tok_s, rtf (total time / audio duration). */
char *oxi_speaker_stats_json(OxiSpeaker *s);

/* ---- Stable Diffusion: text to image and image editing ---------------------------------------
 *
 * A diffusers folder or repo id: Stable Diffusion 1.x / 2.x / XL, SD-Turbo, the inpainting models
 * (stable-diffusion-v1-5/stable-diffusion-inpainting) and InstructPix2Pix
 * (timbrooks/instruct-pix2pix). With an input image the kind of edit follows from the model:
 * InstructPix2Pix follows the prompt as an instruction ("make it snowy"); an inpainting model
 * repaints the white part of the mask; any other model does image-to-image (or, with a mask,
 * inpainting by blending). One call at a time per pipeline; oxi_sd_cancel() from any thread.
 * Images go to `on_image` (oxi_image_fn, zero-based index) after the batch succeeds.
 * `on_step` (oxi_step_fn, may be NULL) runs after each denoising step and starts over
 * at 1 for each image. Return non-zero to cancel the whole batch. */

typedef struct OxiSd OxiSd;

/* Loads a pipeline. `options`: NULL or "key=value" pairs separated by newlines or ';':
 *   device=auto|cpu|metal|cuda|vulkan
 *   cache_dir=PATH        where repo ids are downloaded
 *   lora=FILE[:SCALE]     permanently merge a local LoRA (repeatable)
 *   lora.ID=FILE          register a local LoRA for use by ID on individual calls
 *                         (1 to 64 ASCII letters, digits, dots, dashes or underscores,
 *                         starting with a letter or digit). Keep files stable until free.
 *   lora_warm=ID[:SCALE]+ID[:SCALE]  optionally merge a stack into the host cache
 *                         at load. Use one or more IDs, e.g. ink:0.8 or ink+flat:0.2.
 *                         Repeat or use | between stacks. Each must fit both limits.
 *   lora_cache=N          keep N extra blends warm (0 to 16, default 1). Each holds
 *                         its own changed layers. Zero frees them after each call.
 *   lora_cache_mb=N       optional additional limit in MiB for cached bf16 matrices.
 *                         Excludes the active request, device copies and workspaces.
 *   clip_cache=N          CLIP token sequences and embeddings retained per encoder
 *                         across calls (0 to 16, zero disables, default empty prompt only).
 *   gpu_pass=0|1          use whole GPU passes where available (CUDA and Metal,
 *                         default 1). Covers UNet, CLIP and VAE decoding.
 *                         Set 0 to run these operations individually. */
OxiSd *oxi_sd_load(const char *model, const char *options, oxi_progress_fn progress, void *user);

/* Frees a pipeline (NULL is ignored); no other call on it may be running. */
void oxi_sd_free(OxiSd *s);

/* Stops the running generation (any thread); it then fails with "cancelled". */
void oxi_sd_cancel(const OxiSd *s);

/* Text to image, or an edit of an image file. `options_json` (NULL or {} for the defaults):
 *   {"negative": "", "steps": 25 (turbo 1; edits: InstructPix2Pix 20, turbo enough for one step),
 *    "guidance": 7.5 (turbo 0, SDXL 5), "seed": 42, "width": W, "height": H (multiples of 64; default
 *    the model's size, or for an edit the model's area at the image's aspect ratio),
 *    "sampler": "euler_a" | "euler" | "euler_trailing" | "euler_a_trailing" | "lcm" |
 *    "dpmpp_2m" | "dpmpp_2m_karras" | "dpmpp_2m_sde_karras" | "unipc" | "ddim" | "kdpm2" (default euler_a,
 *    SDXL uses its scheduler. For LCM-LoRA use "lcm", default 4 steps and guidance 1),
 *    "clip_skip": 1 (SD 1.x, 2 for the normalized penultimate CLIP layer),
 *    "hires_fix": true (optional SD 1.x text-to-image upscale then img2img with the same seed),
 *    "hires_scale": 1.5 (over 1 to 4), "hires_steps": 36 (1 to 200), "hires_strength": 0.5
 *    (over 0 to 1). Each option enables refinement. Progress includes both passes.
 *    "n": 1 (1 to 10, each image uses seed + index, wrapping at 64 bits),
 *    "loras": [{"id":"ink","scale":0.8}] (up to 8 distinct registered IDs in order,
 *    scale -4 to 4, default 1. Omit for the base with just its permanent merges),
 *    "init_image": "in.png" (PNG / JPEG / WebP / ...; needs the `media` feature),
 *    "mask": "mask.png" (white = repaint), "strength": 0.8 (image-to-image; inpainting 1),
 *    "image_guidance": 1.5 (InstructPix2Pix),
 *    "original_size": [1536,2048], "target_size": [768,1024] (SDXL framing hints, height then width,
 *    both default to output size), "crops_coords_top_left": [0,64] (top then left, default [0,0]),
 *    "negative_original_size", "negative_target_size", "negative_crops_coords_top_left"
 *    (same pairs for SDXL guidance above 1, each defaults to its positive counterpart),
 *    "prompt_syntax": "plain" (default) | "compel" (compel 2.5's weighting syntax for the prompt and
 *    the negative prompt: word++, (phrase)1.3, ("a", "b").blend(0.7, 0.3), .and(); long prompts in
 *    77-token chunks, as CompelForSD / CompelForSDXL) | "compel-truncate" (the same, 77 tokens)}
 * Returns the number of images (default 1), or -1 (error or cancelled, see oxi_last_error). */
int oxi_sd_generate(OxiSd *s, const char *prompt, const char *options_json, oxi_image_fn on_image, oxi_step_fn on_step,
                    void *user);

/* An edit of tightly packed RGB8 pixels (`width` * `height` * 3 bytes); `mask_rgb` (same size,
 * may be NULL) marks what to repaint in white. Options and return as oxi_sd_generate (without
 * "init_image" / "mask"). */
int oxi_sd_edit_rgb(OxiSd *s, const char *prompt, const uint8_t *rgb, int width, int height, const uint8_t *mask_rgb,
                    const char *options_json, oxi_image_fn on_image, oxi_step_fn on_step, void *user);

/* ---- FLUX.1 / FLUX.1 Kontext: text to image and instruction-based image editing -------------
 *
 * FLUX.1 Kontext [dev] (diffusers layout, e.g. unsloth/FLUX.1-Kontext-dev, an ungated copy of
 * black-forest-labs/FLUX.1-Kontext-dev; FLUX.1 [dev] Non-Commercial License) edits an image
 * following an instruction; FLUX.1 [schnell] / [dev] generate from text. The transformer may be
 * a GGUF file in the original layout (QuantStack/FLUX.1-Kontext-dev-GGUF, city96/FLUX.1-*-gguf).
 * Chroma (lodestones/Chroma1-HD, Apache 2.0; or a Chroma GGUF transformer such as
 * silveroxides/Chroma1-HD-GGUF:Q4_0, with `base` then defaulting to lodestones/Chroma1-HD) loads
 * the same way and generates from text: "guidance" is then the classifier-free guidance scale
 * (default 3, an unconditional pass per step above 1) against "negative_prompt", "steps"
 * defaults to 40, and "true_cfg_scale" is not read.
 * Same threading rules as engines: one call at a time, oxi_flux_cancel() from any thread.
 * Images are passed to `on_image` (oxi_image_fn, index 0); `on_step` gets (step, steps). */

typedef struct OxiFlux OxiFlux;

/* Loads a pipeline: `model` is a diffusers FLUX folder or repo id, or a FLUX GGUF transformer
 * (file or org/name:QUANT, the other parts from `base`). `options`: `key=value` lines or
 * `;`-separated pairs, NULL for the defaults:
 *   quant=bf16|q8|q4      transformer precision when stored as float (default bf16)
 *   text_quant=bf16|q8|q4 T5 encoder precision (default: quant)
 *   transformer=SPEC      a transformer replacing the folder's (GGUF file, org/name:QUANT)
 *   text_encoder=SPEC     a T5 encoder replacing the folder's (llama.cpp t5encoder GGUF, e.g.
 *                         city96/t5-v1_1-xxl-encoder-gguf:Q8_0)
 *   base=SPEC             text encoders / VAE / tokenizers for a GGUF model
 *                         (default unsloth/FLUX.1-Kontext-dev)
 *   device=auto|cpu|metal|cuda|vulkan
 *   cache_dir=PATH        where repo ids are downloaded
 *   vae_encoder=0|1       load the VAE encoder (default 1; needed for editing)
 *   lora=FILE[:SCALE]     a LoRA applied to the transformer (diffusers / kohya / BFL / XLabs
 *                         keys); give it again for more
 *   vae=SPEC              the autoencoder: BFL's ae.safetensors or a diffusers vae folder
 *   device_passes=0|1     whole transformer passes on the GPU (default 1); 0: op by op
 *                         (T5 too)
 *   text_device_passes=0|1  whole T5 encoder passes on the GPU (default 1); 0: block by block
 * `model` may also be a BFL single-file checkpoint (flux1-dev.safetensors). */
OxiFlux *oxi_flux_load(const char *model, const char *options, oxi_progress_fn progress, void *user);

/* Frees a pipeline (NULL is ignored); no other call on it may be running. */
void oxi_flux_free(OxiFlux *f);

/* Stops the running generation (any thread); it then fails with "cancelled". */
void oxi_flux_cancel(const OxiFlux *f);

/* `options_json` (NULL or {} for the defaults, every key optional; diffusers' arguments):
 *   {"steps": 28 (4 for schnell), "guidance": 3.5 (distilled guidance; 2.5 suits edits),
 *    "width": 1024, "height": 1024, "max_area": 1048576 (editing: the output is rescaled to
 *    this many pixels at width/height's aspect ratio), "auto_resize": true (editing: the input
 *    goes to the closest preferred Kontext resolution), "max_sequence_length": 512 (T5 tokens;
 *    256 for schnell), "seed": 42, "true_cfg_scale": 1, "negative_prompt": null,
 *    "strength": null (editing: 0..1 makes it an image-to-image run from the noised input
 *    instead of a Kontext edit, for FLUX.1 [dev] / [schnell])}
 * Each returns 1, or -1 (error, or cancelled). */
int oxi_flux_generate(OxiFlux *f, const char *prompt, const char *options_json, oxi_image_fn on_image, oxi_step_fn on_step,
                      void *user);

/* Edits a tightly packed RGB8 image following the instruction `prompt` (Kontext), or with
 * "strength" redraws it under the prompt (image to image). */
int oxi_flux_edit_rgb(OxiFlux *f, const char *prompt, const uint8_t *rgb, int width, int height, const char *options_json,
                      oxi_image_fn on_image, oxi_step_fn on_step, void *user);

/* oxi_flux_edit_rgb() with an image file (PNG / JPEG / WebP / GIF / BMP; needs the `media`
 * feature). */
int oxi_flux_edit_file(OxiFlux *f, const char *prompt, const char *path, const char *options_json, oxi_image_fn on_image,
                       oxi_step_fn on_step, void *user);

/* ---- BAGEL ------------------------------------------------------------------------------- *
 * ByteDance-Seed/BAGEL-7B-MoT (over oxinfer::bagel): one unified model for instruction-based
 * image editing, text to image and image understanding. Same threading rules as engines: one
 * call at a time, oxi_bagel_cancel() from any thread. */

typedef struct OxiBagel OxiBagel;

/* Loads a checkpoint (folder or repo id). `options`: `key=value` lines or `;`-separated pairs,
 * NULL for the defaults:
 *   quant=bf16|q8|q4   language model / SigLIP precision (default bf16)
 *   mmap=0|1           map the weights instead of reading them
 *   device=auto|cpu|metal|cuda|vulkan
 *   cache_dir=PATH
 *   generation=0|1     load the generation expert and VAE (default 1; needed for images)
 *   understanding=0|1  load SigLIP (default 1; needed for image inputs)
 *   text=0|1           load the LM head (default 1; needed for answers and thinking) */
OxiBagel *oxi_bagel_load(const char *model, const char *options, oxi_progress_fn progress, void *user);

/* Frees a model (NULL is ignored); no other call on it may be running. */
void oxi_bagel_free(OxiBagel *b);

/* Stops the running call (any thread); it then fails with "cancelled". */
void oxi_bagel_cancel(const OxiBagel *b);

/* Image `options_json` (NULL or {} for the defaults, every key optional):
 *   {"steps": 50, "timestep_shift": 3, "cfg_text_scale": 4, "cfg_img_scale": 2 (editing) / 1,
 *    "cfg_interval": [0, 1] (editing) / [0.4, 1], "cfg_renorm_min": 0,
 *    "cfg_renorm_type": "text_channel" (editing) / "global" | "channel",
 *    "width": 1024, "height": 1024 (text to image), "max_image_size": 1024,
 *    "min_image_size": 512 (input resize), "seed": 42, "think": false,
 *    "max_think_tokens": 1000, "temperature": 0, "taylorseer": false (TaylorSeer step
 *    cache: a different image), "sample_posterior": false (sample the VAE posterior of input
 *    images instead of its mean)}
 * Each returns 1, or -1 (error, or cancelled). The image goes to `on_image` (index 0). */
int oxi_bagel_generate(OxiBagel *b, const char *prompt, const char *options_json, oxi_image_fn on_image, oxi_step_fn on_step,
                       void *user);

/* Edits a tightly packed RGB8 image following the instruction `prompt`. */
int oxi_bagel_edit_rgb(OxiBagel *b, const char *prompt, const uint8_t *rgb, int width, int height, const char *options_json,
                       oxi_image_fn on_image, oxi_step_fn on_step, void *user);

/* oxi_bagel_edit_rgb() with an image file (needs the `media` feature). */
int oxi_bagel_edit_file(OxiBagel *b, const char *prompt, const char *path, const char *options_json, oxi_image_fn on_image,
                        oxi_step_fn on_step, void *user);

/* The plan written by the last image call with "think": true (free with oxi_string_free), or
 * NULL. */
char *oxi_bagel_last_thinking(const OxiBagel *b);

/* Answers `question` about an RGB8 image (NULL `rgb`: text only), streaming to `cb`.
 * `options_json`: {"max_tokens": 1000, "temperature": 0 (greedy), "top_k": 0, "top_p": 1,
 * "seed": 42, "think": false, "max_image_size": 1024, "min_image_size": 512}. Returns the
 * answer (free with oxi_string_free), or NULL on error. */
char *oxi_bagel_understand_rgb(OxiBagel *b, const char *question, const uint8_t *rgb, int width, int height,
                               const char *options_json, oxi_token_fn cb, void *user);

/* oxi_bagel_understand_rgb() with an image file (NULL `path`: text only). */
char *oxi_bagel_understand_file(OxiBagel *b, const char *question, const char *path, const char *options_json, oxi_token_fn cb,
                                void *user);

/* ---- Spoken replies (LFM3-Omni, Haru) ------------------------------------------------------ */

/* A spoken reply of LFM3-Omni on an engine of it: `text` with `media_json` (attachments, as
 * oxi_engine_send_media; NULL: none). `options_json` (NULL: defaults):
 *   {"mode": "interleaved" | "audio",   a voice chat (the answer as text and speech; default), or
 *                                        text to speech (`text` is what to say)
 *    "system": "...",                    the system prompt (default: the mode's)
 *    "voice": "female" | "male",         text to speech without a system prompt
 *    "temperature": 0.4, "top_k": 0, "repetition_penalty": 1.2, "seed": 0, "max_tokens": 1024}
 * The text goes to `cb` as it grows (`thinking` 0), the audio to `on_audio` once decoded (one
 * call: 24 kHz mono, `start` 0). The engine's conversation is left as it was. Returns 0, or -1. */
int oxi_engine_speak_omni(OxiEngine *engine, const char *text, const char *media_json, const char *options_json, oxi_token_fn cb,
                          oxi_audio_fn on_audio, void *user);

typedef struct OxiHaru OxiHaru;

/* Loads Haru (speech to speech: a folder or "higurashi-ai/Haru-4B"); `options`: key=value lines
 * or ';'-separated: quant (bf16, q8, q4), mmap, threads, cache_dir. NULL on error. */
OxiHaru *oxi_haru_load(const char *model, const char *options, oxi_progress_fn progress, void *user);

/* One turn: `n` mono samples of the user at `sample_rate` are played to the model as live, then
 * silence until it has answered and gone quiet. Its text goes to `cb` and its audio (24 kHz) to
 * `on_audio`, frame by frame (either returning non-zero stops). `options_json` (NULL: defaults):
 *   {"system": "...", "reference": "voice.wav", "temperature": 0.7, "top_k": 25, "top_p": 1.0,
 *    "guidance": 1.5, "seed": 0, "max_reply_seconds": 12, "end_silence_seconds": 2.0,
 *    "include_overlap": false}
 * Returns 0, or -1. */
int oxi_haru_respond(OxiHaru *h, const float *samples, size_t n, int sample_rate, const char *options_json, oxi_token_fn cb,
                     oxi_audio_fn on_audio, void *user);

/* Frees a Haru handle (NULL is ignored). */
void oxi_haru_free(OxiHaru *h);

/* ---- Video generation (MiniMax-H3, LTX-2.5, LTX-2.3) --------------------------------------- */

typedef struct OxiVideo OxiVideo;

/* Loads a video model. MiniMax-H3 (a release folder, a single-file transformer or a repo id);
 * `options`: key=value (text_encoder, transformer, vae, audio_vae, quant, lora, shift,
 * audio_shift, corrector, device=cpu, attention=split|half|f32, inputs=half|split: the Metal
 * transformer's attention operands and projection inputs, by default split / half, f32 / split
 * with a LoRA; cache_dir). LTX-2.5 ("Lightricks/LTX-2.5": the parts a run reads are fetched from
 * the public mirror comfyicu/LTX-2.5; a release folder or a transformer file); options:
 * transformer (int8, bf16, nvfp4, dev, dev-bf16 or a file), text_encoder, vae (conv, diff: the
 * diffusion decoder, or a file), audio_vae,
 * upsampler, temporal_upsampler, duration_head, text_bf16=1, temporal=1, distilled_lora=1,
 * lora=FILE[:SCALE], device=cpu, exact_attention=1, cache_dir. LTX-2.3 ("Lightricks/LTX-2.3",
 * "Lightricks/LTX-2.3-fp8", "Lightricks/LTX-2.3-nvfp4": the checkpoint, upsamplers and LoRA a run
 * reads, and the Gemma 3 text encoder from Lightricks/gemma-3-12b-it-qat-q4_0-unquantized; a
 * release folder or a checkpoint file): the same options, transformer one of distilled (1.1,
 * bf16: the default), distilled-1.0, fp8, dev, dev-fp8, dev-nvfp4 or a file, upsampler x2 | x1.5
 * (or a file), distilled_lora=1 | 1.0 | 1.1, text_encoder a Gemma 3 folder. NULL on error. */
OxiVideo *oxi_video_load(const char *model, const char *options, oxi_progress_fn progress, void *user);

/* Generates a video. `params_json`:
 *   {"prompt": "...", "frames": 124 | "seconds": 5, "size": "1344x768", "steps": 50, "seed": 0,
 *    "first_frame": "first.png", "last_frame": "last.png",      (fl2va)
 *    "references": ["a.png", "voice.wav", "motion.mp4"], "ref_image_edge": 2048}   (ref2va)
 * LTX: "size" in multiples of 64 (96 with LTX-2.3's x1.5 upsampler, 32 with "one_stage": true),
 * "frames" rounded down to 8 k + 1 (none: the duration head's prediction, else 121), "fps": 24,
 * "temporal_upscale": false (LTX-2.5),
 * "audio": true, "eta": 1, "sigmas" / "stage2_sigmas" (arrays ending at 0), "noise": "torch"
 * (or "files:DIR"), "first_frame" with "strength", "last_frame", "images": [{"path": "a.png",
 * "frame": 40, "strength": 1}] (or "a.png@40:1"), "image_crf": 18 (0: images as they are);
 * guidance (the dev transformer's, by default): "guidance": "auto" | "on" | "off", "steps": 30,
 * "negative_prompt", "cfg" / "audio_cfg", "stg" / "audio_stg", "stg_blocks" / "audio_stg_blocks"
 * ([28], "all"), "rescale" / "audio_rescale", "modality" / "audio_modality", "skip_step" /
 * "audio_skip_step", "refine_audio": false; "enhance_prompt": true (the release's enhancer:
 * Gemma 4 E2B-it for LTX-2.5, the Gemma 3 text encoder for LTX-2.3; or an instruct model).
 * `progress` gets each denoising step (non-zero cancels). Writes the video (needs the `media`
 * feature) to `out_video` in the format of its extension: .mp4 (H.264 + AAC; also for other
 * names), .webm (VP9 + Opus), .avi (Motion JPEG + 16-bit PCM); and the soundtrack to `out_wav`,
 * when they are not NULL. Returns 0, 2 when cancelled, or -1. */
int oxi_video_generate(OxiVideo *v, const char *params_json, oxi_step_fn progress, void *user, const char *out_video,
                       const char *out_wav);

/* Stops a running oxi_video_generate between two steps (any thread). */
void oxi_video_cancel(const OxiVideo *v);

/* Frees a video handle (NULL is ignored). */
void oxi_video_free(OxiVideo *v);

/* ---- Voice isolation (Inworld Voice Isolator, inworld/voice-isolator) ---------------------- */

typedef struct OxiIsolator OxiIsolator;
typedef struct OxiIsolatorStream OxiIsolatorStream;

/* Loads a voice isolator: the repo id inworld/voice-isolator, a folder holding its files or a
 * .safetensors checkpoint. `options`: key=value lines or ;-separated pairs: mode (offline, the
 * default: voice-isolator-v1; streaming: voice-isolator-v1-realtime), precision (f32 default,
 * bf16), device, threads, cache_dir. NULL on error. */
OxiIsolator *oxi_isolator_load(const char *model, const char *options, oxi_progress_fn progress, void *user);
void oxi_isolator_free(OxiIsolator *i);
void oxi_isolator_cancel(const OxiIsolator *i);
/* {"path", "name", "mode", "params", "width", "blocks", "bands", "sample_rate",
 *  "lookahead_choices", "default_lookahead", "attention_window_frames", "f32_weights",
 *  "device", "load_secs"}; free with oxi_string_free. */
char *oxi_isolator_info_json(const OxiIsolator *i);

/* Isolates the voice of `n` mono samples at `sample_rate` Hz (resampled to 48 kHz with
 * torchaudio's kaiser_best). The voice, at 48 kHz and aligned with the resampled input, goes to
 * *out (free with oxi_audio_free), its length to *n_out and its rate to *out_rate. `options_json`
 * (NULL for defaults): {"chunk_seconds", "overlap_seconds", "offline_passes" (offline);
 * "lookahead_frames" (0, 2 or 4), "block_frames", "cache_frames", "window_frames" (0: off),
 * "crossfade_frames" (realtime, run as a stream)}. Returns 0 or -1. */
int oxi_isolate_pcm(const OxiIsolator *i, const float *samples, size_t n, int sample_rate, const char *options_json,
                    float **out, size_t *n_out, int *out_rate);
/* The same for an audio file: the voice to `out_path` (48 kHz float32 WAV), the removed
 * background to `bg_path` unless NULL. Returns 0 or -1. */
int oxi_isolate_file(const OxiIsolator *i, const char *path, const char *options_json, const char *out_path,
                     const char *bg_path);

/* A live session of the realtime checkpoint: push 48 kHz mono samples in pieces of any size,
 * receive the samples that became final (the latency is oxi_isolator_stream_latency samples:
 * 2048 + 480 x look-ahead); flush returns the rest. Free the stream before the isolator. */
OxiIsolatorStream *oxi_isolator_stream_new(const OxiIsolator *i, const char *options_json);
int oxi_isolator_stream_push(OxiIsolatorStream *s, const float *samples, size_t n, float **out, size_t *n_out);
int oxi_isolator_stream_flush(OxiIsolatorStream *s, float **out, size_t *n_out);
int64_t oxi_isolator_stream_latency(const OxiIsolatorStream *s);
void oxi_isolator_stream_free(OxiIsolatorStream *s);

/* ---- Music source separation (Demucs v4: htdemucs, htdemucs_ft, htdemucs_6s) ----------------- */

typedef struct OxiSeparator OxiSeparator;

/* Loads a Demucs model: htdemucs (drums, bass, other, vocals), htdemucs_ft (four fine-tuned
 * models, one per stem) or htdemucs_6s (guitar and piano too), downloaded into the cache from
 * dl.fbaipublicfiles.com and checked against the hash in the file's name; or a .th checkpoint, or
 * a .yaml bag with its checkpoints beside it. `options`: key=value lines or ;-separated pairs:
 * device, threads, cache_dir. NULL on error. */
OxiSeparator *oxi_separator_load(const char *model, const char *options, oxi_progress_fn progress, void *user);
void oxi_separator_free(OxiSeparator *s);
void oxi_separator_cancel(const OxiSeparator *s);
/* {"name", "files", "sources" (the stems, in output order), "sample_rate", "channels",
 *  "segment", "models", "weights", "params", "device", "load_secs"}; free with oxi_string_free. */
char *oxi_separator_info_json(const OxiSeparator *s);

/* Separates `frames` frames of `channels` interleaved channels at `sample_rate` Hz (a mono
 * track goes on both channels, the first two of a wider one are kept; another rate is resampled
 * to the model's 44.1 kHz). The stems go to *out (free with oxi_audio_free and *n_out): for each
 * stem in the order of "sources", *out_frames frames of *out_channels interleaved channels at
 * *out_rate Hz, one stem after the other. `options_json` (NULL for defaults): {"shifts" (0),
 * "shift_offsets", "split" (true), "overlap" (0.25), "segment" (seconds, at most the
 * model's)}. Returns 0 or -1. */
int oxi_separate_pcm(const OxiSeparator *s, const float *samples, size_t frames, int channels, int sample_rate,
                     const char *options_json, float **out, size_t *n_out, size_t *out_frames, int *out_channels,
                     int *out_rate);
/* The same for an audio file: `out_dir`/STEM.wav (float32) for each stem. Returns 0 or -1. */
int oxi_separate_file(const OxiSeparator *s, const char *path, const char *options_json, const char *out_dir);

/* ---- Depth estimation (Depth Pro 2, apple/DepthPro2-S / -B / -L / -H) ----------------------- */

typedef struct OxiDepth OxiDepth;

/* Loads Depth Pro 2: a repo id (apple/DepthPro2-S, -B, -L, -H) or a folder with config.json and
 * model.safetensors. `options` (key=value lines or ;-separated pairs): focal (the focal length
 * estimator: default apple/DepthPro2-focal, none for none), device, threads, cache_dir. */
OxiDepth *oxi_depth_load(const char *model, const char *options, oxi_progress_fn progress, void *user);
void oxi_depth_free(OxiDepth *d);
/* {"path", "backbone", "params", "focal_estimator", "device", "load_secs"}. */
char *oxi_depth_info_json(const OxiDepth *d);

/* Depth of an RGB8 image (width * height * 3 bytes, row-major) at its full resolution. `f_px` > 0
 * is the focal length in pixels, else the estimator's is used. `depth_out` (meters, INFINITY where
 * infinitely far) and `inverse_out` (focal-normalized inverse depth) receive width * height floats
 * when not NULL (free each with oxi_audio_free(p, width * height)). Returns JSON {"width",
 * "height", "focal_px", "focal_estimated", "fov_deg", "depth_p05", "depth_p95", "far_fraction"}
 * (free with oxi_string_free), or NULL on error. */
char *oxi_depth_rgb(const OxiDepth *d, const uint8_t *rgb, int width, int height, float f_px, float **depth_out,
                    float **inverse_out);
/* Depth of an image file (EXIF orientation and 35 mm focal length applied), written as
 * `out_prefix`-depth.png (turbo color preview of inverse depth), -depth16.png (16-bit inverse
 * depth: meters = png16_meters_numerator / value) and -depth.f32 (meters, float32). `options_json`:
 * {"focal_px", "exif"}. Returns the figures with "files" as JSON, or NULL on error. */
char *oxi_depth_file(const OxiDepth *d, const char *path, const char *options_json, const char *out_prefix);

/* Video (Depth Pro 2's buffered / unbuffered modes). options_json: {"mode": "buffered" |
 * "unbuffered", "window" (default 16), "overlap" (default 4, buffered), "focal_px" (default:
 * estimated), "frames_fps" (oxi_depth_video_file, a folder of frames)}. */
typedef struct OxiDepthStream OxiDepthStream;
/* A session over one video; the model must outlive it. */
OxiDepthStream *oxi_depth_stream_new(const OxiDepth *d, const char *options_json);
/* Adds the next RGB8 frame; returns the number of finished predictions waiting, or -1. */
int oxi_depth_stream_push(OxiDepthStream *s, const uint8_t *rgb, int width, int height);
/* Ends the video; returns the number of finished predictions waiting, or -1. */
int oxi_depth_stream_flush(OxiDepthStream *s);
/* The next finished prediction in frame order: figures as JSON (as oxi_depth_rgb's), buffers
 * when not NULL (free with oxi_audio_free(p, width * height)); NULL when none is waiting. */
char *oxi_depth_stream_next(OxiDepthStream *s, float **depth_out, float **inverse_out);
void oxi_depth_stream_free(OxiDepthStream *s);
/* Every frame of a video file or folder of frames: writes out_prefix + "-depth.mp4",
 * "-depth16/" and "-depth/" (meters, float32 per frame); returns JSON or NULL. */
char *oxi_depth_video_file(const OxiDepth *d, const char *path, const char *options_json, const char *out_prefix);
/* ---- OCR (OCRia-nano-1, llamaindex/OCRia-nano-1) ---------------------------------------------- */

typedef struct OxiOcria OxiOcria;

/* Loads OCRia-nano-1 (line detector, script router, Latin / CJK / right-to-left / world line
 * recognizers): the repo id llamaindex/OCRia-nano-1 or a folder of its files. `options`: key=value
 * lines or ;-separated pairs: scripts (latin,cjk,rtl,world or all; default all), layoutnet (1: also
 * LayoutNet, tablenet.bin: tables and layout blocks in each page's "layout"), det_long_side
 * (default 1600), threads, cache_dir, device (auto: the GPU for large pages and batches of lines,
 * cpu, metal: always the GPU). NULL on error. */
OxiOcria *oxi_ocria_load(const char *model, const char *options, oxi_progress_fn progress, void *user);
void oxi_ocria_free(OxiOcria *o);
/* {"name", "path", "scripts", "det_thresh", "det_merge", "det_long_side", "params", "device",
 *  "layoutnet", "load_secs"}; free with oxi_string_free. */
char *oxi_ocria_info_json(const OxiOcria *o);

/* OCR of one image: `channels` 3 (RGB) or 1 (grey) bytes per pixel, rows `stride` bytes apart (0:
 * width x channels). Returns the page as JSON: {"width", "height", "lines": [{"text", "confidence",
 * "box" (4 corners in reading order), "bbox" [x0, y0, x1, y1], "script", "words": [{"text", "bbox"}],
 * "faint"}], "text" (the lines in reading order), "script", "upside_down", "sideways", "exif_orientation"
 * (oxi_ocria_file: the EXIF orientation the photo was turned upright by, or null), "seconds", and
 * with LayoutNet loaded "layout": {"dpi", "blocks": [{"kind" (heading, paragraph, list_item,
 * page_header, page_footer, code, table, table_text, figure_text), "level" (headings: 1 title, 2),
 * "bbox", "text", "table" (index into tables)}] in reading order, "tables": [{"bbox", "rows",
 * "cols", "header_rows", "cells": [{"row", "col", "row_span", "col_span", "text", "bbox"}]}],
 * "markdown", "grid_text"} (boxes in image pixels)};
 * free with oxi_string_free; NULL on error. `options_json` (NULL for defaults): {"det_long_side",
 * "det_thresh", "det_merge", "dpi" (the image's resolution for the layout: default 150, its own
 * for oxi_ocria_file), and the switches "adaptive", "gutter", "orient", "rescue", "junk",
 * "faint", "clean", "bidi", "layout", "exif" (oxi_ocria_file: photos upright per their EXIF
 * orientation), "structure" (LayoutNet's pass when loaded) (all true by default)}. */
char *oxi_ocria_rgb(const OxiOcria *o, const uint8_t *pixels, size_t width, size_t height, int channels, size_t stride,
                    const char *options_json);
/* The same for an image file (PNG, JPEG, WebP, GIF, BMP). */
char *oxi_ocria_file(const OxiOcria *o, const char *path, const char *options_json);

/* ---- OpenAI-compatible server (cargo features `capi` + `server`) -----------------------------
 * The OpenAI API (GET /v1/models; POST /v1/chat/completions, /v1/completions, /v1/embeddings,
 * /v1/images/generations, /v1/images/edits, /v1/audio/transcriptions, /v1/audio/translations,
 * /v1/audio/speech; GET /v1/audio/voices; the /v1/videos jobs) over a whitelist of models, served over HTTP(S) or called directly. Models
 * load on first use, run one request at a time each, and the least recently used idle ones are
 * unloaded when a model to load would not fit in the memory budget. Calls may come from any
 * thread. */

typedef struct OxiServer OxiServer;

/* Response body bytes (`len` at `data`); return non-zero to stop a streamed body. */
typedef int (*oxi_bytes_fn)(void *user, const char *data, size_t len);

/* Creates the server from `options`: "key=value" lines or ';'-separated pairs, or a JSON object
 * with the same keys ("models": an array):
 *   model=[ID=]SOURCE[,KEY=VALUE...]   a model clients may use (repeatable). SOURCE: a directory,
 *                        a file, org/name (fetched on first use) or org/name:QUANT (GGUF); ID:
 *                        the name in requests (default SOURCE). KEYs: the engine options above
 *                        (quant, device, mmap, stream, mmproj, draft, mtp, max_context, ...) or
 *                        the loader's for other kinds, and kind=chat|embedding|image|
 *                        transcription|speech, system=TEXT, think=0|1, max_tokens=N,
 *                        temperature=F, top_p=F, top_k=N, min_p=F, repetition_penalty=F,
 *                        no_repeat_ngram=N, prompt_name=NAME (embeddings), memory_gb=F
 *   api_key=KEY          requests need "Authorization: Bearer KEY"
 *   cors=ORIGIN          CORS headers for browsers (* for any origin)
 *   max_body_mb=N        largest request body (default 16)
 *   preload=0|1          load every model now (default: on first use)
 *   download=0|1         fetch every model now
 *   memory_gb=F          memory for the loaded models together (default 80% of RAM)
 *   cache_dir=PATH       where repo ids are fetched to
 *   threads=N            CPU threads (process-wide)
 *   remote_media=0|1     fetch http(s) media URLs in requests (default 1; data: URLs always work)
 *   local_media=0|1      accept local paths and file:// URLs as media (default 0)
 *   listen=ADDR[,public=N]  the listener (default 127.0.0.1:8080; port 0 picks a free one): HTTP
 *                        and HTTPS on the same port. public=N: it is what answers on port N of
 *                        the machine's public address. listen_more=ADDR[,public=N]: one more
 *                        listener (repeatable)
 *   tls=0|1              serve TLS on the listeners (default 1)
 *   tls_cert=PATH, tls_key=PATH   a certificate of your own (PEM); default: a self-signed one
 *                        kept in tls_dir (self_signed=0|1 is accepted and changes nothing)
 *   tls_dir=PATH|auto|none   where it is kept (default ~/.cache/oxinfer/tls; none: in memory)
 *   allow_plain_http=0|1 serve plain HTTP to clients that are not local too (default 0: they
 *                        are redirected to https://, or refused)
 *   local_admin=0|1      a request whose connection comes from a loopback address needs no
 *                        key and is an admin's (default 1, on any listener, with or without
 *                        api_key); 0 for a server behind a reverse proxy on the same machine
 *   tls_name=NAME, public_ip=ADDR   the name and the public address clients reach it by
 *   acme=0|1             ask a certificate authority for a certificate when a listener serves
 *                        public port 443 or 80 (default 1); acme_directory=URL: which one
 *                        (default Let's Encrypt)
 *   workers=N            connections served at once (default 32)
 *   parallel=N           conversations each chat model runs at once, each with its own caches
 *                        (default 4; model options parallel=N, max_batch=N, batch_fast=1,
 *                        decode_chunk=N, decode_share=PERCENT; see
 *                        docs/server.md#concurrent-requests)
 *   session_cache_gb=F   memory the chat sessions' caches may hold together (default auto: a
 *                        quarter of RAM, at least 2 GB; none: no limit): beyond it the least
 *                        recently used idle sessions let go of theirs (stored in the prompt cache
 *                        first when one is set), as do idle sessions under memory pressure
 *   log=0|1             one stderr line per request (default 1)
 *   web=0|1              also serve the web GUI at / and its management API under /api/web/
 *                        (catalog, downloads, cache, loading models; see docs/web.md)
 *   thinking_key=KEY     key of the HMAC signatures of /v1/messages thinking blocks, checked
 *                        when clients send them back (default: random per server)
 *   update_check=0|1     with web=1: the GUI tells when a newer oxinfer release is out (default
 *                        1: one anonymous GitHub request an hour at most, when the GUI
 *                        asks; 0: none). An embedding application is never updated by it.
 *   auto_update=0|1      oxinfer serve / web only: install a newer release unasked once idle
 *                        (default 1); no effect on a server made through this API.
 *   update_feed=PATH|URL with web=1: read the latest release from there instead of GitHub
 *   auto_models=0|1      requests may name models not listed: a repo id (org/name,
 *                        org/name:QUANT) or a catalog preset is fetched if it fits on the disk
 *                        and in memory_gb (else a 507), then loaded (default 0; oxinfer serve
 *                        and web: 1). Loopback listeners or with api_key only; never for
 *                        cross-site browser requests
 *   idle_unload_min=F    unload models unused for F minutes (default 30; 0: never); idle models
 *                        also go when a load needs their RAM or GPU memory, and while the
 *                        system is short of memory
 *   idle_shutdown_min=F  stop the server after F minutes idle (default 0: never): no model
 *                        loaded or loading, no model request, download or video job, since the
 *                        start or since the last of these ended; oxi_server_wait then returns
 *   learn_dir=DIR        where the profiles of chat models live (requests for MODEL@PROFILE are
 *                        logged as episodes and run with the profile's adapter, see
 *                        docs/learning.md; default ~/.cache/oxinfer/learn; none: off)
 *   opencode_context=N   the most context written to opencode's configuration for a model
 *                        without max_context (default 131072; none: its trained context)
 *   config=PATH         read a JSON file of these options
 * `progress` (may be NULL) reports downloads made by preload / download. Returns NULL on error. */
OxiServer *oxi_server_new(const char *options, oxi_progress_fn progress, void *user);

/* Starts the HTTP(S) listener in the background; returns its base URL ("http://127.0.0.1:8080";
 * free with oxi_string_free), or NULL. */
char *oxi_server_start(OxiServer *s);

/* Stops the listener (requests in flight finish first). Returns 0 or -1. */
int oxi_server_stop(OxiServer *s);

/* Blocks until the listener stops (oxi_server_stop from another thread, or idle_shutdown_min).
 * Returns 0 (at once when it is not running), or -1 when a server thread panicked. */
int oxi_server_wait(OxiServer *s);

/* Handles one request without HTTP: `method` ("GET", "POST"), `path` ("/v1/chat/completions"),
 * `content_type` ("application/json" or "multipart/form-data; boundary=..."; may be NULL),
 * `authorization` ("Bearer KEY"; may be NULL), and the body (`len` bytes). The response body goes
 * to `on_body`: in one call, or in chunks as it is generated for streamed responses (server-sent
 * events for "stream": true, raw PCM for speech in pcm format). `*content_type_out` (when not
 * NULL) receives the content type (free with oxi_string_free). Returns the HTTP status (200, or
 * 4xx / 5xx with an OpenAI error object as the body), or -1. */
int oxi_server_handle(OxiServer *s, const char *method, const char *path, const char *content_type, const char *authorization,
                      const char *body, size_t len, oxi_bytes_fn on_body, void *user, char **content_type_out);

/* Unloads every idle model (each loads again on its next request). Returns 0 or -1. */
int oxi_server_unload(OxiServer *s);

/* Unloads model `id` now (it stays listed and loads again on its next request). Returns 1 (it
 * was loaded), 0 (it was not) or -1 (not listed, or a request is using it). */
int oxi_server_unload_model(OxiServer *s, const char *id);

/* What the server is doing, as JSON (what the web GUI's status page shows, GET
 * /api/web/activity): "version", "uptime", "requests" (in flight: "id" req-N, "kind", "model",
 * "stage" starting/queued/downloading/loading/prompt/generating, "elapsed", "tokens",
 * "tokens_per_sec", "step", "client"), "videos", "recent", "models" ("memory", "vram", "device",
 * "state", "stream"), "process" ("cpu_percent", "resident", "footprint"), "machine", "gpu",
 * "prompt_cache" (per directory, snapshots by model). Free with oxi_string_free; NULL on error. */
char *oxi_server_status(OxiServer *s);

/* Cancels request `id` ("req-N" from oxi_server_status, or a "video_..." job): one waiting for
 * its model gives up at once, a generation stops at its next token or denoising step and frees
 * its model; its client gets status 499 with code "cancelled" (a stream ends with an error
 * event). Returns 1, 0 (no such request in flight) or -1. */
int oxi_server_cancel(OxiServer *s, const char *id);

/* Removes prompt-cache snapshots (the prompt_cache directory and the models' own): of model
 * `model` (an id loaded since the server started), or all of them when NULL. Loaded idle models
 * forget them too. Returns the snapshots removed, or -1. */
int64_t oxi_server_clear_prompt_cache(OxiServer *s, const char *model);

/* Lets go of the experts the models streamed from disk keep cached (model `model`, or all when
 * NULL); they are read from storage again when next needed. Returns the bytes, or -1. */
int64_t oxi_server_free_caches(OxiServer *s, const char *model);

/* Stops the listener if it runs and frees the server (NULL is ignored). */
void oxi_server_free(OxiServer *s);

#ifdef __cplusplus
}
#endif

#endif /* OXINFER_H */
