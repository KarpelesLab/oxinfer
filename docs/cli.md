# Build and run

```sh
cargo build --release
./target/release/oxinfer --model models/gemma-4-E4B-it --prompt "Explain RMSNorm in two sentences."
./target/release/oxinfer --model models/gemma-4-E4B-it --chat          # interactive, multi-turn
./target/release/oxinfer --model models/gemma-4-E4B-it --think -p "..."  # enable thinking mode
```

Useful flags:

| Flag | Meaning |
|---|---|
| `--temp F --top-k N --top-p F --min-p F --seed N` | sampling (default is greedy, `--temp 0`); `--min-p` cuts tokens less likely than F times the most likely one, after top-k and top-p |
| `--no-repeat-ngram N` | no `N` tokens twice in the context, the prompt and earlier turns included (transformers' `no_repeat_ngram_size`; default 0: off; not with the Gemma 4 `--draft`) |
| `--system TEXT` | system prompt (default: a short one saying the model runs locally, with the local date, weekday and time zone; not the time of day, which the model gets from `get_current_datetime` with `--tools`) |
| `--no-system` | no system prompt (also implied by `--raw` and `--dump-logits`) |
| `--reasoning-effort V` | with `--think`, how thoroughly to reason, for the models whose prompt says it: DeepSeek V4.1 a number from 1 to 100, `low` (50), `high` (75, the default) or `max` (100); DeepSeek V4 `max` (see [DeepSeek V4](deepseek-v4.md)); `none` turns thinking off; other models ignore it |
| `--latest-reminder TEXT` | DeepSeek V4 / V4.1: a `latest_reminder` message (the date, the place, the language...) after the system prompt, as their encoder writes it (see [DeepSeek V4.1](deepseek-v4.md#reminders-tasks-response-format-and-kept-reasoning)); the tokenizer must have the `<｜latest_reminder｜>` token. An error for a model of another chat format. After `--load-session` it stands before the first message appended to the restored conversation |
| `--task NAME` | DeepSeek V4 / V4.1: the task the reply is for, `action`, `query`, `authority`, `domain`, `title` or `read_url`: its token ends the prompt in place of the generation prompt (`action` after it), and the reply is not split into reasoning and text. In `--chat` it is the task of every message. An error for a model of another chat format |
| `--keep-reasoning` | DeepSeek V4 / V4.1 with `--think --chat`: keep the reasoning of past replies in the prompt (the encoder's `drop_thinking` off). Without it `--chat` does as their encoder: the reasoning is kept when tools are declared (`--tools`) and dropped otherwise. So does the plain decoding loop of `--prompt-cache none`, with or without a DSpark draft (`--draft`): it renders the conversation again each turn and goes back to what its session shares with it |
| `--drop-reasoning` | Nemotron-Labs Cascade 3: drop the reasoning of the replies before the last user message from the prompt (its template's `truncate_history_thinking`; the template keeps it by default, the earlier Nemotron-H templates drop it by default and `--keep-reasoning` keeps it for them). See [Nemotron-H's chat formats](nemotron.md#chat-format) |
| `--tools` | let the model call built-in tools: `get_current_datetime` and `calculate` (see [Tool calling](tool-calling.md)) |
| `--print-prompt` | print the fully formatted prompt and exit |
| `--raw` | Feed the prompt as-is, without a chat template. Gemma starts with `<bos>`, Nemotron-H with `<s>` (what its tokenizer puts before plain text). Use this for base models such as `Qwen/Qwen3.5-4B-Base`. Without `--raw`, a Qwen-family folder with no template in `chat_template.jinja` or `tokenizer_config.json` uses ChatML. |
| `--prompt-cache DIR` | Supported chat and raw prompts reuse the [disk cache](sessions.md) by default (`auto`, `~/.cache/oxinfer/prompt-cache`). Give a directory to move it or `none` to disable it. `--prompt-cache-gb F` sets its size budget (20 GB by default). |
| `--save-session FILE`, `--load-session FILE` | Save after generation or resume an explicit [session snapshot](sessions.md). To continue raw text, specify `--raw` on both commands. |
| `--systemone FILE` | Run [Clef-2](clef.md) on a SystemOne request, a JSON array or one request per line. Use `-` for stdin. |
| `--max-tokens N` | cap on generated tokens |
| `--threads N` | worker threads (default: one per physical core; every logical CPU where SMT siblings cannot be told apart) |
| `--download-only` | Fetch the model and any selected drafter, then exit. This includes preset dependencies such as Kromoss LoRAs, the Drama codec and the selected ZONOS3-Mini decoder (`--snac`) and the four files of a [ZONOS3-Small variant](zonos.md#run-small-locally). Use `--offline --cache-dir DIR` to check a prepared cache without contacting a hub. Safe to run beside another `oxinfer` that fetches the same files: [one downloads, the other waits](weights.md#downloads-that-run-together-and-what-a-finished-file-is). |
| `--verify` | Check the files in the cache that a load of `--model` (`org/repo`, `org/repo:QUANT` or `org/repo/FILE`) would use against the hub's hashes, then exit: `ok`, `WRONG`, `no hash` or `missing` for each. Files verified when they were downloaded are not read again. Fails when a file is wrong; downloads and removes nothing. See [what a finished file is](weights.md#downloads-that-run-together-and-what-a-finished-file-is). |
| `--refetch` | `--verify`, and each wrong file is removed and fetched again. |
| `--quant q8` | quantize streamed weights to int8 at load (blocks of 32, f32 scales); ~1.8x less memory traffic |
| `--quant q4` | GGUF-style Q4_0 (blocks of 32, 4-bit, f16 scale) for all streamed weights; ~3.5x less traffic |
| `--draft DIR` | speculative decoding with Google's `gemma-4-E4B-it-assistant` drafter (greedy only; output identical to plain greedy), or a DSpark draft (greedy and sampled): Mistral Large 4 / DeepSeek V4 / V4.1 a draft GGUF (default: the `dspark*.gguf` or `*-DSpark.gguf` beside the model, which `auto` requires; `--model org/repo:QUANT` fetches the repository's one with the model), Qwen / Gemma 4 a Hugging Face draft or dflash GGUF, see [DSpark](mistral-large-4.md#dspark-speculative-decoding) and [Qwen and Gemma 4 drafts](qwen.md#dspark-drafts-for-qwen-and-gemma-4) |
| `--no-draft` | no DSpark draft (plain decoding); `--model org/repo:QUANT` then does not fetch the repository's draft either (nor does it on a device that would not use the draft unasked: a discrete CUDA card, and for Inkling-2 the CPU, Vulkan or an M1 to M3 class Apple GPU; `--draft auto` fetches and uses it there) |
| `--draft-tokens N`, `--spec-draft-n-max N` | max draft tokens per round (default 6 with `--draft`, 3 with `--mtp`, 8 with `--mtp --stream`; the length adapts; DSpark: Mistral Large 4 / DeepSeek V4 / V4.1 3, Qwen / Gemma 4 the whole block) |
| `--spec-draft-fixed` | DSpark (Qwen, Gemma 4): always draft `--draft-tokens` instead of choosing each round's length by measured cost |
| `--spec-draft-conf-min C` | DSpark: cut a block before the first draft whose confidence-head estimate is below C (default 0: off) |
| `--spec-draft-p-min P` | DSpark: cut a block before the first draft the draft model gives less than probability P (default 0.85 when the model streams, else 0) |
| `--exact-verify` | DSpark / MTP / prompt lookup: verify with the one-token kernels, so greedy output is the plain greedy output token for token (default: a DSpark draft's rounds on the GPU's fast batched matrix kernels, whose logits differ from plain decoding in rounding; on Metal an MTP layer's rounds and prompt lookup's own are exact by default; `--fast-verify` asks for the fast kernels for every drafter), see [fast verification](qwen.md#fast-verification) |
| `--mtp` | Qwen3.5/3.8, Qwen4, Mistral 5: speculative decoding with the checkpoint's multi-token-prediction layer (greedy and sampled); for a GGUF file without one, the release's `mtp-*.gguf` sidecar beside it or, for `org/name:QUANT`, in the repository (fetched) |
| `--mtp-fixed` | with `--mtp`, always draft `--draft-tokens` instead of adapting between 1 and N |
| `--mtp-from DIR` | `--mtp` with the MTP weights taken from another checkpoint (e.g. the original of a converted copy) |
| `--lora FILE[:SCALE]` | Qwen, Llama, Gemma, Inkling-2, DeepSeek V4 / V4.1: a LoRA adapter applied at run time (repeatable; scale 1, as llama.cpp's `--lora-scaled`): a PEFT folder or a llama.cpp GGUF adapter; image models: a LoRA merged into the pipeline, as before (see [LoRA adapters](lora.md)) |
| `--lora-merge` | merge the language-model LoRAs into the weights at load (float weights exact, quantized ones re-quantized) |
| `--mmproj FILE\|none` | the vision projector of a GGUF model (Qwen3.5-family, Mistral Large 4, Mistral 5, MiniMax M3, Inkling-2, DeepSeek V4.1, Gemma 3): a llama.cpp `mmproj` GGUF, a path or `org/repo/file`; default: the `mmproj*.gguf` beside the model. `--model org/repo:QUANT` fetches the repository's top-level `mmproj*.gguf` with the model, with a note (BF16, else F16, else F32, else another; never files in subfolders such as `Old_Support/`), unless one is beside the model already; `none` turns images off and fetches none, and a given file is used instead (see [Getting weights](weights.md)) |
| `--offline` | with any command (`serve` included): ask no hub; a repo id loads from the cache or fails at once. The same as `HF_HUB_OFFLINE=1` or `OXINFER_OFFLINE=1`. Without it a load whose files are cached waits at most 5 s for the hub (`HF_HUB_ETAG_TIMEOUT`) and then uses the cache (see [Offline, and hubs that do not answer](weights.md#offline-and-hubs-that-do-not-answer)) |
| `--mmap` | map weights from disk instead of copying them into RAM |
| `dfloat11 pack\|verify\|unpack` | [Compress, verify or restore BF16 checkpoints](dfloat11.md). On discrete CUDA GPUs, `OXINFER_CUDA_DFLOAT11=auto` (default) can keep a dense model on the GPU by compressing selected weights. Set `0` to disable or `1` to compress all eligible weights. |
| `--save-quantized DIR` | write a pre-quantized, text-only checkpoint at `--quant` precision (see [Pre-quantized checkpoints](performance.md#pre-quantized-checkpoints)) and exit |
| `--devices` | list detected CPU features and GPUs (Metal, CUDA, Vulkan) and exit |
| `--doctor` (also `oxinfer doctor --model M`) | load the model and compare the GPU with the CPU on it, position by position: a report to send when a model's text is wrong on a GPU (see [`oxinfer doctor`](platforms.md#oxinfer-doctor)); exits with an error when they disagree |
| `--models` | list the tested models with what this machine can run and an estimated decoding speed (see [What runs on this machine](#what-runs-on-this-machine)) and exit |
| `--device D` | `auto` (default: the first GPU backend that starts, Metal or CUDA before Vulkan, else the CPU), `cpu`, `metal`, `cuda`, `vulkan`; a device asked for by name that is missing or cannot start is an error, not a fallback |
| `--gpu-decode on\|off` | enable whole-token submissions on Metal, CUDA and [Vulkan](platforms.md#vulkan) or large individual Vulkan matrix products during generation (default `on` where supported). See [Decoding on the GPU](performance.md#decoding-on-the-gpu) and engine / speaker option `gpu_decode` |
| `--gpu-chain on\|off` | greedy decoding chained on the device where tokens decode whole on the GPU: the argmax and the next token's embedding on the GPU, the next pass queued before the host reads a token (default `on`; the same tokens; see [Greedy decoding chained on the device](performance.md#greedy-decoding-chained-on-the-device-november-2026)); engine option `gpu_chain`, `OXINFER_GPU_CHAIN=0` |
| `--gpu-kv f16\|f32\|q8` | how the device holds its copies of the attention caches where whole-pass GPU plans run (Metal with matrix units, CUDA): half-precision rows (default; half the device memory and the attention's memory traffic at long contexts, as llama.cpp's f16 cache), f32 ones, or (opt-in) q8 rows: int8 codes with a half scale per 32 values, as llama.cpp's `q8_0` cache, 53% of the half rows' bytes (27% of f32 rows'), faster decoding at long contexts (Qwen3-8B at 32k: RTX 5080 74.7 -> 99.5 tok/s, DGX Spark 24.5 -> 32.0) for a KL of about 1e-3 against half rows (head sizes that are not a multiple of 32 keep half rows; on Metal every GPU takes q8 copies, also those without matrix units, whose default is f32 rows: see [8-bit KV caches on Metal](performance.md#metal-m3-ultra)); the host's caches follow (q8 unless `--kv-cache` says otherwise); QSA caches stay f32, and CUDA keeps f32 rows with the engine option `gpu_exact` (see [Long contexts](performance.md#long-contexts-november-2026), [Half KV copies on CUDA](performance.md#half-kv-copies-on-cuda-december-22), [8-bit KV caches](performance.md#8-bit-kv-caches-december-23)); engine / server / C API option `gpu_kv`, `OXINFER_GPU_KV=f32\|q8` |
| `--kv-cache f32\|f16\|q8\|auto` | how the host's attention caches store keys and values: Inkling-2 its own (default f16 on Metal, else f32; see [Inkling-2](inkling.md)); Qwen / Llama / Gemma / Nemotron-H: f32, f16 or q8 (int8 with a half scale per 32 values; the CPU attention reads them widened, each row the bits of its one-token step); default `auto`: the device copies' format where the model decodes on a GPU, else f32; `q8` also asks the device for q8 copies unless `--gpu-kv` is given; snapshots record the precision and refuse caches of another one (see [8-bit KV caches](performance.md#8-bit-kv-caches-december-23)); engine / server option `kv_cache` |
| `--gpu-expert-tiles auto\|on\|off` | tiled copies of a GGUF checkpoint's routed experts for the GPU (Metal): each band of 64 rows stored block column by block column, so that each K step of a grouped GEMM tile reads one run of memory; the same results, faster MoE prefill (see [Metal prefill round 9](performance.md#metal-prefill-round-9-expert-tiles-november-2026)); decoding reads the copies too and the checkpoint's experts are let go, so they take no extra memory ([round 10](performance.md#metal-expert-tiles-round-10-one-copy-november-2026)); auto (default): on GPUs with matrix units; engine / server / C API option `gpu_expert_tiles`, `OXINFER_GPU_EXPERT_TILES=0\|1` |
| `--gpu-defer-expert-release auto\|on\|off` | when a plan build making those tiled copies gives the checkpoint's experts back: auto (default) as on while the system's free memory stays above a quarter of RAM after each layer's copies, else as off (and off where the free memory is not known); on: once the plan is built, so the first prompt's first token comes 0.15-1.3 s sooner on MoE GGUFs, at a peak footprint up to an eighth of RAM higher while it builds; off: layer by layer, the lower peak ([the first prompt's cost](performance.md#metal-expert-tiles-round-10-one-copy-november-2026)); engine / server / C API option `gpu_defer_expert_release` |
| `--prefill-gemm G` | prompt matmuls on the CPU: `auto` (default), `exact`, `f32`, `sme`, `hybrid`, `fast`, `int8`, `int8x2`, `int8x3` (see [platforms](platforms.md#the-int8-prefill-gemm)); on CUDA, `exact` / `f32` / `int8x3` / `int8x2` also select the precise prompt of routed Qwen4 and Gemma 4 models, whose default prompt is the fast one (see [Qwen4](qwen4.md)); engine / server option `prefill_gemm`, `OXINFER_PREFILL_GEMM` |
| `--prefill-chunk N` | tokens per prefill chunk (default 512 on the CPU, 1024 when a GPU backend is active) |
| `--prompt-cut-min N` | tokens a prompt has before its first cut (default 0: every cut): a shorter system prompt is read with the first message in one pass, and read again by the next conversation ([sessions.md](sessions.md)) |
| `--profile` | per-operation timing and bandwidth breakdown |
| `--dump-logits FILE` | write the logits for the last prompt token (for reference checks) |
| `--show-tokens` | print token ids |

By default the whole safetensors file is read into RAM at startup (a few seconds), which
gives steady decode speed from the first token. `--mmap` starts faster but pays page
faults on the first pass.

### Combining session options

In chat mode the first user message receives all `--image`, `--video` and `--audio` attachments.
`--tools` declares and runs the built-ins. To continue a saved conversation that used them,
pass `--tools` again. An explicit `--load-session` keeps the saved system prompt and cannot be
combined with `--prompt-cache`, `--system` or `--no-system`.

A raw session accepts one text prompt per invocation, without chat mode, attachments, tool
declarations, a system prompt or thinking mode. For example, these commands continue a text
without adding a chat template.

```sh
oxinfer --model Qwen/Qwen3-0.6B --raw -p "Chapter one" --save-session story.oxsnap
oxinfer --model Qwen/Qwen3-0.6B --raw -p "The next day" --load-session story.oxsnap
```

[Interventions](interventions.md) bypass prompt-cache reads and writes. Explicit snapshot
save and load are unavailable with interventions. Session options apply to text generation
and cannot be combined with diagnostic modes such as `--print-prompt`, `--dump-logits`,
`--dump-mm`, `--stream-trace` or activation capture.

## Release binaries and self-update

The installers download the latest release's binary for this machine:

On macOS and Linux:

```sh
curl -fsSL https://karpeleslab.github.io/oxinfer/install.sh | sh
```

On Windows (PowerShell):

```powershell
irm https://karpeleslab.github.io/oxinfer/install.ps1 | iex
```

- **`install.sh`** puts `oxinfer` in `~/.local/bin`, or `$OXINFER_INSTALL_DIR`, and says how to add that folder to `PATH` when it isn't there. It takes options after `sh -s --`:
  - `--dir DIR`: install into DIR.
  - `--version vX.Y.Z` (or `$OXINFER_VERSION`): install that release instead of the latest.
  - `--web`: start `oxinfer web` once installed.
- **`install.ps1`** puts `oxinfer.exe` in `%LOCALAPPDATA%\oxinfer\bin`, or `$env:OXINFER_INSTALL_DIR`, and adds that folder to the user's `PATH`. `$env:OXINFER_VERSION` picks a release instead of the latest.

A release is published before its binaries are attached (they take about 20 minutes to build). When the latest release has no binary for the platform yet, both scripts install the newest release that has one, and so does `oxinfer --update` (below).

Both scripts live in `web/public/` and are published with the browser demo on GitHub Pages. Later updates use `oxinfer --update` (below).

Each GitHub release carries the `oxinfer` binary (`.github/workflows/release-binaries.yml`,
dispatched by release-plz on the new tag):

| archive | built with | notes |
|---|---|---|
| `oxinfer-<tag>-linux-x86_64-static.tar.gz`, `-linux-aarch64-static.tar.gz` | the [fullrust](https://github.com/KarpelesLab/fullrust) toolchain | a static executable with no libc and no interpreter: it needs only a Linux kernel. It still uses the GPU where a driver is installed: dlsym boots the system's own `ld.so` (dldota) to load libcuda / libvulkan |
| `oxinfer-<tag>-windows-x86_64.zip`, `-windows-aarch64.zip` | stable Rust, MSVC | |
| `oxinfer-<tag>-macos-universal.tar.gz` | stable Rust, both Apple architectures in one binary | |

```sh
oxinfer --check-update    # compares this binary with the latest release
oxinfer --update          # downloads this platform's archive and replaces the executable
oxinfer --auto-update --model google/gemma-4-E4B-it -p "Hi"   # the same check before a normal run
```

`--auto-update` goes with any other command (`serve` included). Before the command runs it asks
GitHub for the latest release, at most once an hour (a stamp file in the cache directory). A
newer release is installed over the executable when that is possible, and the run in progress
continues as the old version: the next one is the new. When it is not possible (the directory
of the executable is not writable, no binary is published for the platform, the download
fails) it prints one line saying which version is available and why it was not installed. A
check that fails (no network, GitHub's rate limit) is reported the same way and never stops the
command.

A running server does not need it: `oxinfer serve` and `oxinfer web` look for a newer release
by themselves, at most once an hour, install it once idle and restart into it
(`--no-auto-update`: not; `--no-update-check`: no check either). See
[Updates](web.md#updates).

`--update` (`src/update.rs`, the `update` feature, on by default) reads the latest release from
the GitHub API, downloads the archive named for the platform the binary was built for, unpacks
it in memory (gzip with [compcol](https://crates.io/crates/compcol), the tar or zip container
with [fstool](https://crates.io/crates/fstool)), writes the new executable beside the running
one and swaps them by renames. Windows cannot delete a program that is running: there the
previous one is renamed to `oxinfer.exe.old` and marked hidden, and the next start of oxinfer
deletes it. `--force` reinstalls the latest release. When the latest release has no archive for
the platform yet, the newest earlier release that has one is taken in its place (from the list
of the last 15 releases; never one older than the running binary), and `--check-update` says
which release is waiting for its binary. What vouches for the download is GitHub over TLS
and the size the API lists: the releases are not signed and no digest is checked. A binary built
from source for a platform without an archive (Android, the BSDs, musl) reports that instead.

## What runs on this machine

```sh
./target/release/oxinfer --models                 # the tested models, one line each
./target/release/oxinfer --models --all --kind chat   # every precision of the chat models
./target/release/oxinfer --models --model gemma --json  # filtered by name, as JSON
./target/release/oxinfer --models --device cpu     # as if there were no GPU
./target/release/oxinfer --models --can image-input,tools   # by capability
./target/release/oxinfer --models --kind image --can inpainting
```

The ids it prints are what `--model` and the server take as they stand ([Model ids](models.md#model-ids):
`org/name`, `org/name:QUANT` for a file of a GGUF repository).

`--models` checks the models of the [model table](models.md) against the machine and exits: the download
against the free space of the cache directory (`on disk` when the repo is already there, `N GB
short` when it does not fit), the memory each precision needs against the RAM and the GPU's
memory, where it would decode, an estimated decoding speed, and what the model can do. On a
Threadripper 9970X with an RTX 5080 (16 GB), 134 GB of RAM (the `CAN` column cut here):

```
CHAT                                                    DISK     MEMORY  RUNS ON                       DECODE
Qwen/Qwen3.5-0.8B                          bf16         on disk  1.7 GB  GPU                           ~312 tok/s
bartowski/Llama-3.2-1B-Instruct-GGUF:Q8_0  GGUF Q8_0    on disk  1.3 GB  CPU                           ~39 tok/s
google/gemma-4-E4B-it                      --quant q8   16 GB    12 GB   GPU                           ~104 tok/s
Qwen/Qwen3.5-9B                            --quant q8   on disk  12 GB   GPU                           ~71 tok/s
mlx-community/gemma-4-26b-a4b-it-4bit      MLX 4-bit    on disk  15 GB   CPU                           ~16 tok/s
Qwen/Qwen3.8-27B                           --quant q4   56 GB    19 GB   CPU                           ~4.6 tok/s
unsloth/DeepSeek-V4-Flash-GGUF:UD-Q2_K_XL  GGUF ...     97 GB    97 GB   storage (over 60% of memory)  storage-bound
```

One line per model shows the precision to pick: the most precise one that decodes in memory at
10 tokens/s or more, else the fastest in memory, else the smallest; `--all` lists `bf16`,
`--quant q8` and `--quant q4` of every safetensors checkpoint. The rules are the engine's: weights
over 60% of the RAM are streamed from storage (they run, at a speed set by the storage, which is
not estimated), and whole decode steps run on the GPU when the backend has decode plans for the
weight format and the weights fit in 92% of its memory with 1 GB to spare. Embedding, image,
Whisper and TTS models get the disk and memory verdicts only, and so do the chat models whose
bytes per token were not measured (the MiniMax family, Qwen2.5-VL, the Jev decision models, the
untested Gemma 4 12B / 31B, ...).

`RUNS ON` (`"accelerator"` per variant in the JSON, with `"accel": {"prefill", "decode",
"decode_measured", "streamed"}` naming the unit of each stage: `cpu`, `metal`, `cuda`, `vulkan`
or `neural-engine`) says which accelerator the engine uses with the defaults: `GPU (Metal) prefill
+ decode` for the families with a whole-token decode graph (Llama 3 and Orpheus, Qwen3 / 3.5 / 3.6
/ 3.8 dense and MoE, Granite 4, Gemma 3 / 4; Qwen3.8-Flash-Next and the folded ternary GGUFs
of Ternary-Bonsai on Metal only), `GPU (CUDA)
prefill, CPU decode` where the GPU takes only the prompt's matmuls (every other family, Qwen2.5,
LFM3 and MiniMax included, and a graph model whose weights do not fit a discrete GPU),
`GPU (Vulkan) prefill + decode` for eligible resident dense models on discrete GPUs
and NVIDIA GB10, `GPU (Vulkan) prefill and decode matmuls, CPU generation` for
other eligible resident weights
(including [common GGUF formats](platforms.md#vulkan)), `CPU` where the backend cannot
read the format or the pipeline is CPU-only (ZONOS, Fish, Audio8, Haru), `GPU
(Metal) encoder, CPU decode` for Whisper, plain `GPU (Metal)` for image and embedding pipelines,
`Neural Engine (Core ML)` for ANEMLL packages, and `, streamed from disk` when the weights are
over 60% of the RAM (on unified memory a streamed mixture of experts times GPU and CPU decoding
on its first tokens: `GPU or CPU decode (the faster)`). The header lists each accelerator of the
machine on its own line (also `"hardware": {"accelerators": [...]}` in the JSON): the CPU's SIMD
features and how much of the RAM models keep in memory, each GPU with what it runs and its
memory (a unified GPU shares the RAM), or `No GPU detected: models run on the CPU`, and on Apple
systems whether the Neural Engine is available.

The `CAN` column (`"capabilities"` in the JSON) lists what the README states for each model, and
`--can A,B` keeps the models that have all of them: `text`, `image-input`, `video-input`,
`audio-input`, `text-to-music`, `thinking`, `tools`, `decisions`, `embeddings`, `text-to-image`, `image-to-image`,
`image-edit`, `inpainting`, `control`, `speech-to-text`, `translation`, `text-to-speech`,
`voice-cloning`, `upscaling`. The catalog is the [model table](models.md) with one entry per repository or file (79 entries),
the MiniMax models included; it is a list kept by hand in `src/advisor.rs`, not read from the
checkpoints, so a fine-tune or another quantization of a listed model is not in it.

The speed is the cost model the measurements follow (`src/advisor.rs`, `oxinfer::advisor`): a
decoded token reads every dense weight once, so

```
seconds per token = bytes per token / rate(weight format) + layers x cost per layer
```

- **CPU.** The rates are measured when the command runs: the single-token kernel of each format
  on a random matrix of 268M weights (larger than the caches), about 0.1 s each, 2 to 3 s and up
  to 0.9 GB in all; they are printed (`CPU kernels, GB/s: ...`). Two constants are fitted on
  runs of 512 greedy tokens on a DGX Spark's Grace CPU and on the 9970X (shared with other
  jobs then): 0.15 ms per layer (1.1 ms for a mixture-of-experts layer, from the first fit),
  and the ratio between a kernel's rate inside a model and on the synthetic matrix (0.94 for
  bf16, 0.92 for q8, 0.8 for q4, 0.86 for GGUF). Every one of 19 runs (Qwen3.5-0.8B, 4B and 9B
  in bf16, q8 and q4, Llama 3.2 1B GGUF Q4_K_M and Q8_0) is within 20% of its estimate; the
  runs and the estimates are in [cluster.md](cluster.md#the-estimates-against-runs). The first
  fit (0.35 ms and 1.2 / 1.1 / 0.8 / 0.78, on the 9970X alone, 200 tokens of ten checkpoints)
  was 51% under to 33% over on the same runs. An Apple CPU and a two-channel desktop CPU were
  not run.
- **GPU.** A GPU cannot be timed without loading a model, so the rates are those of one device
  per backend. CUDA, on the RTX 5080: 820 / 740 / 540 GB/s for bf16 / q8 / q4, 850 for GGUF and
  0.04 ms per layer; Metal, on the M3 Ultra: 780 GB/s (bf16; q8 and q4 not measured, the same
  figure), 590 for GGUF and 0.055 ms per layer. Both are fitted on runs of Qwen3.5-0.8B, 4B and
  9B and of two GGUF models on an RTX 5080, an RTX PRO 6000, a DGX Spark and the M3 Ultra,
  each brought to the reference by its measured bandwidth: every run is within 12%
  ([cluster.md](cluster.md#the-estimates-against-runs)). (The first fit was 850 / 740 / 540
  and 0.06 ms on the 5080, and for Metal an M5 Max's 400 GB/s and 0.03 ms.) On another device of the
  backend the same rates are used and the estimate is marked `?` (`"basis":
  "gpu-reference-other-device"` in the JSON): it is the reference device's speed, not this
  one's. Vulkan speed estimates still use the CPU rates even where the accelerator
  column reports whole-token decoding. See [Vulkan timings](performance-vulkan.md)
  for measurements on two devices.
- **What is not modelled:** speculative decoding (MTP, DSpark, prompt lookup; the cluster's
  placement counts the MTP draft of Qwen3.5-4B / 9B, [cluster.md](cluster.md#where-a-model-goes)), long contexts
  (attention grows with the context), prefill speed, thermal limits, and a GPU shared with other
  programs. Qwen3.5-9B in bf16 (15.9 GB per token) with `--device cuda` on the 16 GB card ran at
  3.7 tokens/s, slower than the CPU's 5.9: the table sends it to the CPU, the engine's `auto`
  does not yet.

The bytes per token, layers and sizes of the catalog come from the loader's own report for the
checkpoints loaded here (Qwen3.5-0.8B and 9B, Qwen3-4B 4-bit, Gemma 4 26B-A4B 4-bit, Llama 3.2
1B), from the tables of this README for Gemma 4 and Qwen3.8-27B, and from the parameter counts
for Qwen3.6-35B-A3B, Qwen3.8-Flash-Next, DeepSeek V4 Flash and Mistral Large 4 (noted in the
JSON). In the library: `advisor::Hardware::detect`, `advisor::survey`, `advisor::render`,
`advisor::to_json`; free disk space is read with `statvfs` (Linux, macOS, iOS, Android; unknown
elsewhere).

The [web GUI](web.md) (`oxinfer web`, Models view) shows the same catalog, grouped by kind, with
the same verdicts, and sets a model up from it: size and disk check, download with progress, load.

## Subcommands

| Command | |
|---|---|
| `oxinfer serve [--host ADDR] [--port N] [--model ...] [--api-key KEY]` | the server: the [browser GUI](web.md) with this machine as its backend, the [OpenAI-compatible API](server.md) under `/v1` and Anthropic's `/v1/messages`, all on one port (default `http://127.0.0.1:8080/`, or the next free port), which also takes `https://` ([HTTPS](server.md#https)) |
| `oxinfer web ...` | the same server, and it opens the GUI in the browser (`serve --open` does the same, `web --no-open` does not) |
| `oxinfer keys add [--name NAME] [--role user\|admin]`, `keys list`, `keys revoke NAME\|ID` | the [API keys](server.md#api-keys) of the running server (`--server HOST:PORT`, default `127.0.0.1:8080`; `--api-key KEY` or `$OXINFER_API_KEY` for an admin key where one is needed: not on the server's own machine, unless it was started with `--no-local-admin`; `--json`), or of this machine's store file when the server cannot be asked (nothing answers, it refuses changes over HTTP, or it wants an admin key that was not given: a line on standard error says so; `--local` to go straight to the file, `--keys-dir DIR` for a store elsewhere than `~/.cache/oxinfer/keys`), which a running server takes in within 5 seconds and tells its cluster: `add` prints the new key on standard output, once (the server keeps its SHA-256), and what it is on standard error; a user key (the default) runs inference on the models that are already downloaded and nothing else, an admin key does everything; in a [cluster](cluster.md#api-keys-in-a-cluster) a key and its revocation are every member's. The first key closes a non-loopback listener to requests without one, and `add` says so |
| `oxinfer fhe info`, `fhe run -p PROMPT [--model mlp-v0\|tiny-attn-v0] [--check]`, `fhe keygen`, `fhe keys`, `fhe delete-keys ID` | experimental, only in a build with the `fhe` cargo feature (not in the release binaries): the client of [inference over homomorphic encryption](fhe.md) with a server started with `--fhe` (`--server HOST:PORT`, `--api-key KEY` or `$OXINFER_API_KEY`: an admin key, not needed on the server's own machine). `run` makes a secret key on first use (kept under `--key-dir`, default `~/.config/oxinfer/fhe`, never sent), uploads the evaluation keys, encrypts the prompt, has the server run the model on the ciphertexts and decrypts the scores; `--check` compares with the model run in the clear. Research code, not audited: not for data that needs protection |
| `oxinfer cluster status`, `secret`, `join HOST:PORT`, `connect HOST:PORT`, `leave`, `enable`, `forget ID`, `place MODEL [--request]` | the [cluster](cluster.md#a-cluster) of the running server (`--server HOST:PORT`, default `127.0.0.1:8080`; `--api-key KEY` or `$OXINFER_API_KEY`, which the server's own machine does not need unless the server was started with `--no-local-admin`; `--json`). An error the server answers ends the command with status 1 and says when a key is what is missing. A server started beside the machine's member on the same state directory takes no part in the cluster ([One member per state directory](cluster.md#a-cluster)): `status` says so, and `enable`, `join` and `secret` asked of it are errors while the member runs. `place MODEL` prints where a model (an id of the cluster's list, a repo id or a path) would be loaded now and why: every placement, one member or a pair that splits it, with the speed and the time to be ready expected of each, best first ([Where a model goes](cluster.md#where-a-model-goes)); `--request` ranks as for a request, which weighs a download more |
| `oxinfer split-worker MODEL --listen ADDR:PORT --key KEY` | Run the last layers of a [model split across two machines](cluster.md#a-split-model-by-hand-one-model-two-machines). |
| `oxinfer depth IMAGE\|VIDEO\|FRAMES_DIR...` | Estimate metric depth from images, videos or directories of frames with [Depth Pro 2](depth.md). |
| `oxinfer ocr IMAGE... [--json] [--markdown]` | Extract text and document layout with [OCRia-nano-1](ocr-nano.md). |
| `oxinfer music --input request.json -o song.wav` | Run [GroovaMusic Producer](groovamusic.md) locally with its CUDA runtime. Noncommercial academic research only. |
| `oxinfer isolate IN [OUT] [--mode streaming]` | Separate voice and background with [Inworld Voice Isolator](voice-isolation.md). |
| `oxinfer separate IN [OUT_DIR] [--model htdemucs\|htdemucs_ft\|htdemucs_6s\|FILE] [--stems A,B] [--two-stems STEM] [--shifts N]` | [music source separation](demucs.md) with Demucs: one WAV per stem (drums, bass, other, vocals) in `OUT_DIR` (default `IN_stems`) |
| `oxinfer models list [--json]` | the folders of the model cache (`$OXINFER_CACHE`, default `~/.cache/oxinfer/hub`) with their size, when oxinfer last loaded them and the specs that load them (`org/name`, `org/name:QUANT` for each GGUF file), and the free space of its disk |
| `oxinfer models rm NAME... [--yes]` | deletes cache folders, named by folder (`org--name`) or repo id (`org/name`), after a confirmation (`--yes` to skip it; required when stdin is not a terminal); only folders directly inside the cache directory are removed, never a path outside it |
| `oxinfer lora-train --model M --profile DIR [--device cpu\|cuda] [--rank N] [--targets LIST] [--lr F] [--steps N] [--kind-weight K=W,...] [--holdout F] [--force]` | [Train a LoRA from episodes](learning.md#training-a-lora-from-episodes) and write `DIR/adapter` when held-out loss falls. The CPU supports dense Qwen3, Llama 3, dense Qwen3.5 / 3.6 / 3.8 and Inkling-2 with `--grad-window N` for long episodes. [CUDA](learning.md#on-cuda) supports dense Qwen3, Llama 3 and dense Qwen3.5 / 3.6 / 3.8, excluding Qwen3.5 GGUF. Use `--episodes DIR --out DIR` for other layouts and `--help` for all options. |
| `oxinfer heretic --model M (--out DIR \| --profile DIR) [--good SRC] [--bad SRC] [--markers FILE] [--trials N] [--startup-trials N] [--seed N] [--kl-budget F] [--params FILE] [--force]` | Heretic's method (by Philipp Emanuel Weidmann): searches an ablation of the attention and MLP outputs that removes a behaviour (by default refusals) measured by markers in the replies to the "bad" prompts, while keeping the first-token distribution on the "good" prompts; writes the result, when it does better on held-out prompts within the KL budget, as an interventions file and as a LoRA adapter folder (Qwen-path models; prompt sets are files or hub datasets; the search continues from its journal; `--help` lists every option; see [Heretic](heretic.md)) |

`--cache-dir DIR` works with both `models` commands. The same operations are
`oxinfer::model_cache::{list, remove, disk_space}` in Rust and `oxi_cache_list`,
`oxi_cache_remove` in C.
