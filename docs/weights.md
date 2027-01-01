# Getting weights

`--model` accepts a HuggingFace repo id and fetches it on first use (resumable, pure-Rust HTTP via
[rsurl](https://crates.io/crates/rsurl)) into `~/.cache/oxinfer/hub` (or `$OXINFER_CACHE`,
or `--cache-dir`):

```sh
./target/release/oxinfer --model google/gemma-4-E4B-it --quant q4 -p "Hello"
./target/release/oxinfer --model Qwen/Qwen3.8-27B --download-only     # just fetch
```

Set `HF_TOKEN` for gated repos (on a server, an admin can set [the token](server.md#the-hugging-face-token) while it runs). The Gemma 4 checkpoints are Apache 2.0 and not gated; manual
downloads with plain `curl` work too:

```sh
M=gemma-4-E4B-it
mkdir -p models/$M
for f in config.json generation_config.json tokenizer.json tokenizer_config.json model.safetensors; do
  curl -L -o models/$M/$f https://huggingface.co/google/$M/resolve/main/$f
done
```

For 31B, fetch `model.safetensors.index.json` and the `model-0000N-of-0000M.safetensors` shards instead of `model.safetensors`.
For speculative decoding also fetch `google/gemma-4-E4B-it-assistant` (160 MB) the same way.

A diffusers pipeline repository (`model_index.json`: Stable Diffusion, FLUX.1, Chroma,
Qwen-Image, ...) is fetched by component: the folders the pipeline names, with their configs,
tokenizer files and weights, not the single-file checkpoints at the top level
(`lodestones/Chroma1-HD`: 27.5 GB of `transformer/`, `text_encoder/`, `vae/`, `tokenizer/` and
`scheduler/`, without the 17.8 GB `Chroma1-HD.safetensors`). Files already in the repository's
cache folder with the listed size are kept, so components that are byte-identical to another
repository's can be copied (or reflinked) into place before the first load: Chroma1-HD's T5-XXL
shards, VAE and `spiece.model` have the sha256 of `unsloth/FLUX.1-Kontext-dev`'s
`text_encoder_2/`, `vae/` and `tokenizer_2/` files (see [Chroma](chroma.md)).

The [Demucs](demucs.md) checkpoints are on no hub: `oxinfer separate` fetches them from Meta's
server (`dl.fbaipublicfiles.com/demucs/hybrid_transformer/`), the same way (resumable, with the
progress line), into the cache folder `facebookresearch--demucs`, and checks each against the
sha256 digits in its name. Offline, they load from that folder.

## The ATOnline mirror

Repo ids are looked up on the [ATOnline](https://www.atonline.com/) mirror first: its
`AI/Model:get` method (`https://ws.atonline.com/_special/rest/AI/Model:get?key=org/name`) lists a
repo's files with download URLs, small ones inlined. Repos it does not carry come from
huggingface.co. `OXINFER_HUB=mirror` or `OXINFER_HUB=hf` (`oxinfer::hf::set_hub` in the library) pins one source; the HuggingFace token is
only ever sent to huggingface.co. The browser build uses the same lookup (the mirror allows
cross-origin requests).

## Offline, and hubs that do not answer

A load by repo id asks the hub for the repository's file list every time, as `huggingface_hub`
does, so that a file whose size changed upstream is fetched again. How long it may wait depends
on whether the cache can do without the answer:

- **The cache holds what the load needs.** The whole question (the mirror and huggingface.co
  together: name lookup, connection, TLS, answer) has 5 seconds, of which the mirror gets at
  most half (`HF_HUB_ETAG_TIMEOUT=SECONDS` changes the 5). If no hub answers in that time, or
  what answers is not the hub (an HTTP 408, 429 or 5xx, or a page that is not the listing, as a
  captive portal sends), the cached files are used and one line on stderr says so:
  `[the hub did not answer (...); using the cached files of org/name, and not asking again for 60 s]`.
  For those 60 seconds, loads that the cache can serve do not ask at all.
- **The cache does not hold it** (nothing cached, or a file missing). The listing has 30
  seconds, and the load fails if it does not come, with what the hub said and what the cache
  lacks.
- **Offline**: `--offline` with any command, `HF_HUB_OFFLINE=1` or `OXINFER_OFFLINE=1` (`1`,
  `true`, `yes`, `on`), or `oxinfer::hf::set_offline(true)` in the library. No hub is asked; a
  repo id loads from the cache or fails at once, naming what is missing.

A hub that answers "no" is not passed over: a repository that huggingface.co reports as not found
or as denied (HTTP 401, 403, 404) fails the load even when it is in the cache, as before;
`--offline` loads it.

Without a listing, the cache's own files stand for it: every file of the repository's folder
under its final name, at the size it has on disk. A download in progress lives in a
`NAME.rsurlpart` file until it is whole, so a file under its final name is taken as complete. That
also holds for a file put there by hand (`curl -o ~/.cache/oxinfer/hub/org--name/model.safetensors ...`):
a truncated one is found by the loader, not by this check. The file sizes are compared with the
hub's only when the hub answers.

Nothing in a request waits without a bound:

| step | bound |
|---|---|
| name lookup | 5 s |
| each connection attempt | 5 s; a host with several addresses has them raced (below) |
| a silent connection: TLS handshake, response headers, a body that stops | 20 s without a byte (`HF_HUB_DOWNLOAD_TIMEOUT=SECONDS`) |
| a listing, or a small file read to choose the weights (`plan`) | 5 s or 30 s in all, as above |
| a download that stops | dropped after the 20 s, resumed from the bytes on disk on a new connection; it gives up after 3 resumptions in a row that add nothing |

When a name has several addresses (IPv6 and IPv4), they are tried the way Happy Eyeballs
(RFC 8305) does: the families alternate, starting with the one the system resolver puts first,
a new attempt starts 250 ms after the one before (at once if that one failed), and the address
that connects first is used and remembered for a minute (its family's other addresses come
next, three addresses in all). A first address that does not answer therefore costs that
stagger on the first request to the host, not a connect timeout. The race runs on
connections of its own that are closed at once (rsurl dials the addresses it is given in order),
so the first request to a host with several addresses opens one connection more.

`HF_ENDPOINT=URL` replaces `https://huggingface.co` (a mirror with the same API: `/api/models/org/name`
and `/org/name/resolve/main/FILE`); the HuggingFace token is sent there and nowhere else.

These were checked with local servers standing in for the hubs (`src/hf/offline_tests.rs`,
`src/hf/net.rs`, with shorter timeouts than the defaults above): a server that accepts and
never answers, one that sends part of a file and stops, a name whose first address drops every
packet (simulated: the attempt waits out its timeout). With the defaults, `oxinfer --model
Qwen/Qwen3.5-0.8B --download-only` on a cached model took 5.0 s against a local server that
never answers (plain HTTP, a stalled TLS handshake, and a port that drops connection attempts
alike), and 3 ms with `--offline`. The address race was not run against a real dead IPv6 route,
and `HF_ENDPOINT` was run against a local server only.

## Downloads that run together, and what a finished file is

A file goes from nothing to complete in these steps:

1. The download is a single stream written to `NAME.rsurlpart` beside the final name. The
   resume state (how many bytes are there, the URL, the server's `ETag` and `Last-Modified`)
   is kept at the end of that same file, rewritten about once a second.
2. An interrupted download carries on from that state with a `Range` request and `If-Range`:
   a file that changed on the server is fetched from the start instead of spliced.
3. When the last byte is in, the size is checked and, for a file a hub lists a hash of, the
   content (see the table below). A large file is read back and hashed (about 2 GB/s on a CPU
   with SHA instructions, so a few seconds per 10 GB; the line that ends a download says
   `sha256 checked` or `git sha1 checked`). Content that does not match is removed and fetched
   once more from the first byte; if it is wrong again the load fails and says so, and nothing
   of it stays in the cache.
4. Only then is the file given its final name, in one step. Small files that the mirror sends
   inside its listing are written to a temporary file and renamed the same way.
5. A file whose content was checked is written down in `.oxinfer-verified`, a small JSON file
   in the repository's cache folder: its name, size, modification time and hash.

When checking existing files, oxinfer saves matching records together at
the end of the pass and periodically during longer checks. It keeps completed
checks if a later file fails. If a file changes during a read, retry the
check after the writer finishes. Files replaced before a batch is saved
are skipped when their size, modification time or Unix file identity changes.

A file the hub lists a SHA-256 of is not downloaded when the repository's cache folder already
holds that content under another name: a file with a record of the same SHA-256 and size,
whose size and modification time still are the recorded ones. The new name becomes a hard link
to it and gets its own record, and the line says `the content of OTHER (SIZE, the same sha256),
linked to it`. A file without a record (copied in by hand, or never checked) is not linked to,
and a file system that refuses the link leaves the download. Repositories that list one file
several times are the case: the six DeepSeek V4.1 GSQ-RCO builds of AtomicChat share a 110.6 GB
engram part and, in pairs, 138 to 181 GB of layers. The sizes `--download-only` and the
server's download plan report count such a file as there, when the listing they read has the hash.

The download plan in the web UI and MCP compares the listing with these records.
It reads no weight data. Each file has a `cache` state.

| State | Meaning |
|---|---|
| `matches` | The file's size and modification time still match its record, and the listing gives the same checksum. |
| `changed` | The recorded checksum differs from the listing even though the file size agrees. A normal load keeps this copy. |
| `recorded` | A record exists, but the listing has no comparable checksum. This can happen offline or on a mirror. |
| `unverified` | The file is present without a valid verification record. |
| `reusable` | A verified copy under another name can be linked into place. |
| `partial` | An interrupted download left a part file. The planner counts the full file size until the downloader determines how much it can resume. |
| `wrong_size` | The file under its final name has the wrong size. A load fetches it again. |
| `missing` | A load needs to fetch the file. |

The planner's `changed_files` count covers same-size checksum differences.
Use **Check cached files** in the web UI or `oxinfer_cache_verify` over MCP to
run the same checks as `--verify` on that server. Both leave existing weights
in place. A check can record a match even when other files have issues.

What a download is checked against depends on where the file is listed:

| The file | Checked against | |
|---|---|---|
| on huggingface.co, kept in LFS (the weights) | the SHA-256 in the listing (`lfs.sha256`) | before it gets its final name |
| on huggingface.co, kept in git (configurations, tokenizers, templates) | its git blob id in the listing (`blobId`: the SHA-1 of `blob <length>\0` and the content) | before it gets its final name |
| from the mirror (the default first source) | huggingface.co's listing of the same repository, for a file of the same name and size: one small request per repository, kept for a minute, 5 s at most | before it gets its final name; a file the mirror has in another state is fetched from huggingface.co instead |
| from the mirror, when huggingface.co does not answer or refuses the repository without a token | the size only | one `note:` says so |
| from the mirror, when huggingface.co lists another size for it, or no such file | the size only | the line that ends the download lacks `checked` |
| with `OXINFER_HUB=mirror` | the size only | huggingface.co is not asked |
| a URL of no hub (`oxinfer separate`'s Demucs checkpoints) | the size; Demucs also the sha256 digits in the file's name | |

The mirror's own listing (`AI/Model:get`) has no hashes: its entries are a name, a size and a
URL. A hub at `HF_ENDPOINT` is checked as huggingface.co is, when its listing has the same
fields.

So a file under its final name is one that a download finished. Later loads do not hash it
again; what they do depends on the record:

- A file with a record that still has the recorded size and modification time is known to be
  verified, and is used as it is.
- A file without one (a cache made by an older `oxinfer`, a file copied in by hand, a file no
  hub lists a hash of) is used when it has the listed size, after a look at it if it is a GGUF or
  safetensors file: its first 4096 bytes and 32 blocks of 4096 bytes spread over the rest, the
  end of the file among them (about 130 KB read, once per process). A file whose start is zeros,
  or whose every block looked at is zeros, is refused, with the command that checks it; a file
  that ends in zeros gets a `note:` and loads. This catches what the downloads that ran together
  left (a file of the right size filled with zeros) and what a file system leaves of blocks it
  never wrote; it does not catch other damage, which is what `--verify` is for.
- When a load then fails on such a file (a header that does not parse), a `note:` after the
  error names the file, says that its content was never checked, and gives the command.

`oxinfer --model org/repo:QUANT --verify` (also `org/repo`, or one file as `org/repo/FILE`)
checks the files a load of that model would use against the hub's hashes and exits:

```
[verifying 3 files of org/repo in /home/me/.cache/oxinfer/hub/org--repo]
  ok        model-00001-of-00002.gguf: 4.21 GB, sha256 verified earlier
  ok        model-00002-of-00002.gguf: 3.87 GB, sha256 checked in …
  WRONG     dspark-Q8_0.gguf: its sha256 is 5f70…, the hub lists 9a3c…
[org/repo:QUANT: 3 files, 2 verified, 1 WRONG]
```

A file with a valid record is not read again; the others are read and hashed, with a progress
line, and written down when they are right. The other lines are `no hash` (no hub lists one,
or none was asked: with `--offline` the records are all there is to go by) and `missing` (not
in the cache: a load fetches it). It exits with an error when a file is wrong, which includes a
file of another size than the hub lists, and downloads and removes nothing. `--refetch` in
place of `--verify` also removes each wrong file and fetches it again, checked like any
download. A mismatch can be an older, working revision. Keep a separate copy
before using `--refetch` if you want to retain that revision. A normal load
also fetches files again when the size has changed. To hash everything again whatever
the records say (after disk trouble, which leaves sizes and times alone), delete
`.oxinfer-verified` from the repository's folder first. The files that a model's loader fetches
on its own beyond its repository's layout (another repository's codec, say) are not in the
list; verify that repository by its own name.

One process, and one thread of it, downloads a given file of a cache folder at a time. Whoever
comes second (`oxinfer` started twice with the same model, two requests of a server that load
it, a benchmark beside a chat) prints

```
[waiting for another download of org/name/model.safetensors]
```

once, waits, and then finds the file complete without asking the hub for it; if the first
download failed or was killed, the second carries on from its part file. What keeps them apart
is an advisory lock of the operating system (`flock`, `LockFileEx` on Windows) on an empty file
in the repository's `.oxinfer-locks/` folder, one per file: the system drops the lock when the
process that holds it ends, however it ends, so a lock file that stays behind blocks nobody
(they are never removed, and are not counted as files of the repository). Different files, and
the same file in different cache folders, download at the same time as before.

What this does not cover:

- A file system without locks (some network mounts): one `note:` says so, and only the threads
  of one process are then kept apart.
- An `oxinfer` older than the lock (0.0.39 or earlier) running beside a newer one: it takes no
  lock. The newer one looks for it: before it writes to a part file that was last written less
  than a minute ago, it looks at the file's size and modification time twice, 1.5 s apart, and
  while they keep changing it waits, with one line (`[waiting for another program that
  downloads … without the lock …]`). A part file left by an interrupted download does not change
  and is carried on from, after that one look if it is recent, at once if it is older. This does
  not help when the older program starts second (it does not look), or when its download is
  stalled at that moment; what such a pair leaves is caught by the hash of the download that
  finishes last, or later by the look at the file and by `--verify`.
- The lock and its tests ran on Linux, macOS and Windows runners (the lock of another handle,
  as another process holds it, in one test process; two real processes in `tests/cli.rs`).

## Opening safetensors checkpoints

`ModelFiles::open` reads shard names directly from the weight index and
builds checked tensor descriptors from each mapped header. For a native
Mistral 5 checkpoint, a byte matrix and its scale can live in different
shards. The loader collects scale names across the checkpoint first, so
it can index packed weights directly under their final names.

These medians cover opening local files and indexing tensors. Weight
conversion, tokenizer loading and inference come later. Each build ran
in 12 fresh processes in alternating order on a shared Threadripper 9970X
on Linux, with the `ci` profile, default features and warm files. The
tensor names, shapes, types and offsets matched between builds.

| Checkpoint | Tensors | Before | Direct parser and index | Plus native Mistral indexing |
|---|---:|---:|---:|---:|
| NemoChonk Nano 95B MXFP4 | 60,861 | 459 ms | 280 ms | 193 ms |
| Nemotron-Labs-Cascade-3-30B-A3B BF16 | 6,243 | 12.3 ms | 7.0 ms | 6.4 ms |
| Muse-Glimmer-1.5-30B NVFP4 | 2,778 | 5.5 ms | 3.0 ms | 2.7 ms |

The final build also reserves the name index to the known tensor count
for other models. On Nano the process used 44 MiB of resident memory
after opening the checkpoint, down from 53 MiB.

## Compressed-tensors GPTQ

Load [Ajax-9B GPTQ Int4](qwen.md#ajax-9b) directly from its repository
or an intact local folder. Keep `config.json`, the weight index, both
safetensors shards, the tokenizer and the `ajax-adapter/` folder together.

```sh
oxinfer --model pewdsiepie/Ajax-9B-GPTQ-Int4 --mmap --prompt 'Describe a lunar eclipse.'
```

The reader uses the checkpoint's `quantization_config`. It supports
`compressed-tensors` with `pack-quantized` storage and static, symmetric
four-bit integer weights. All quantized layers must use a common group
size divisible by 32. It checks each I32 packed matrix against its I64
shape and BF16 or FP16 scales. Explicit zero points, reordered columns,
quantized activations and sparse recipes are unsupported.

On Ajax, oxinfer repacks the compressed projections into native Q4 blocks
in memory and keeps the other layers in BF16. There is no separate
conversion step or `--save-quantized` export. See [load and prompt
measurements on GB10](cuda-plans.md#runtime-lora-and-native-q4-on-gb10).

## GGUF files

`--model` also takes llama.cpp GGUF files, as a path or as `org/repo:QUANT` (the one file of a
GGUF repository whose name ends in `QUANT.gguf`, e.g.
`HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF:Q4_K_P`). Models split into parts
(`name-00001-of-00009.gguf`, ...) load from any part or from their folder, and `org/repo:QUANT`
fetches every part. When the repository has a vision projector at its top level
(`mmproj*.gguf`, as unsloth's and ggml-org's repositories of vision models do), `org/repo:QUANT`
fetches one beside the model too, with a note (BF16, else F16, else F32, else another; files in
subfolders such as `Old_Support/` are left alone), so that images work without naming it.
Nothing more is fetched when an `mmproj*.gguf` is beside the model already (whatever its name),
or when the `mmproj` option (`--mmproj`, engine / C / server `mmproj=`) is `none` or names a
file. The projector is an extra: when it cannot be fetched (the download fails or stops for
good) a note says so and the model loads without image input; the part that arrived stays, and
a later load completes it. Offline, or when the hub does not answer, a projector that is not in
the cache is not asked for. A load does not know whether images will be sent, so a text-only use
of such a repository still fetches the projector the first time; `--mmproj none` avoids that.
Architectures: `qwen35`
(Qwen3.5 / 3.6 / 3.8), `qwen35moe`, `qwen3`, `qwen3moe` (Qwen3 MoE, see
[Qwen3 MoE](qwen.md#qwen3-moe-qwen3-30b-a3b-qwen3-235b-a22b-qwen3-coder-30b-a3b)), `llama` (Llama 3.x, and Orpheus TTS, see
[below](#llama-3-gguf)), `gemma3` (Gemma 3 text models; see [below](#gemma-3-gguf)), `gemma4` (Gemma 4 text models, dense and 26B-A4B; see
[Gemma 4 26B-A4B](gemma-4-26b.md#gemma-4-26b-a4b-moe)), `mistral-large4` (see
[Mistral Large 4](mistral-large-4.md#mistral-large-4-1t-a52b), whose Pixtral `mmproj` file is read too), `deepseek4` and `deepseek41`
(see [DeepSeek V4](deepseek-v4.md#deepseek-v4-flash)), `glm5-next` and `glm-dsa` (see
[GLM-5.3](glm.md#glm-53-and-glm-53-flash); text only), `kimi-k3` and `kimi-k31` (see
[Kimi K3.1](kimi.md)), and `nemotron_h` and `nemotron_h_moe` (see
[Nemotron 3.5](nemotron.md#the-language-model-nemotron-h)). The tokenizer and chat template come from the
GGUF metadata (the rebuilt tokenizer matches Qwen3.8's `tokenizer.json` on 305 test texts, and
Gemma 4's, a SentencePiece-style BPE with byte fallback, on this README and multilingual text;
Gemma 3's is rebuilt from the SentencePiece scores, see [below](#gemma-3-gguf)), and
llama.cpp's conversions are undone at load (`gguf.rs`): norms with the 1 folded in, `ssm_a`, the
tiled Gated DeltaNet value-head order, separate 3D expert tensors, Llama's permuted query / key
rows, Gemma 4's proportional RoPE stored as per-frequency divisors (`rope_freqs`). The `mmproj`
vision files are read for Mistral Large 4 (`pixtral`) and Qwen3.5-family towers
(`qwen3vl_merger`, see [Qwen3.8-Flash-Next](qwen-flash-next.md#qwen38-flash-next)); other models' image input needs
the safetensors or MLX checkpoint. Weights stay in their GGUF
format: F32, F16, BF16, Q4_0/Q4_1/Q5_0/Q5_1/Q8_0, Q2_K-Q6_K, IQ1_S/IQ1_M, IQ2_XXS/XS/S,
IQ3_XXS/S, IQ4_NL/XS, MXFP4 and the 1-bit and ternary types Q1_0, Q2_0, TQ1_0, TQ2_0 and
PrismML's PQ2_0 / PTQ1_0 (`ggml.rs`, dequantization bit-exact with gguf-py or, for the 1-bit and
ternary types, ggml's C code; see [below](#mixed-low-bit-and-ternary-ggufs)), with NEON decode
kernels for every type but Q1_0, TQ1_0 and TQ2_0 (which take the portable decoder on ARM), Metal
prefill kernels (and Metal decode kernels for every type but those three), and CUDA decode and
prefill kernels for every type but the six 1-bit / ternary ones
([CUDA](platforms.md#cuda)). On x86-64 with AVX2 every type's int8 dot
products run on `maddubs` / `madd`, and the block-of-32 formats, the K-quants and IQ4_XS are
unpacked in registers (`kernels_ggml_x86.rs`; the grid-table i-quants IQ1-IQ3 still unpack through
the portable decoder); every row is bit-identical to the portable kernel's. The i-quants (IQ1-IQ3) decode several times
slower than Q4_K on the CPU (table lookups); Q4_K, Q5_K, Q6_K, IQ4_XS and Q8_0 are close to
oxinfer's own Q4/Q8. Embedded MTP layers (`blk.N.nextn.*`) work with `--mtp`.

On HauhauCS's Qwen3.8-27B Q4_K_P the next-token distribution matches llama.cpp on the same file
(same top 10, log-probabilities within 0.03, mean 0.013). F32/BF16 GGUFs from llama.cpp's
converter match transformers to 5e-5. `--save-quantized` does not take GGUF input.

### Building the tokenizer from GGUF metadata

The loader now builds the BPE vocabulary and merge table directly from the
header. It only creates a full `tokenizer.json` when asked for an export.
The test `gguf::tests::direct_tokenizer_matches_export` checks the direct
path against the exported JSON, including merge order, special tokens,
byte fallback and invalid merges.

These are median times over eight runs per build in fresh processes on a shared
Threadripper 9970X, alternating build order (`ci` profile, no default features).
The Qwen4 measurement starts after reading the header. The two model loads
use `Engine::load` with memory mapping on the CPU, with the files already in
the OS cache and drafting and prompt caching off. They exclude generation.

| Measurement | Before | Direct |
|---|---:|---:|
| Qwen4-35B-A3B UD-Q4_K_M tokenizer | 239 ms | 130 ms |
| OmniCoder-9B Q4_K_M load | 316 ms | 224 ms |
| Qwopus-GLM-18B-Healed Q4_K_M load | 338 ms | 232 ms |

For the Qwen4 tokenizer the median peak resident size fell from 146 to 106 MiB.
The input was the first GGUF part's header, including its real vocabulary.

### Native Mistral, Qwen4 and Kimi tokenizers

The Mistral 5 loader takes merge ranks from `tekken.json`.
Qwen4 and Kimi share a reader for `tiktoken.model` and retain their own
split patterns, reserved tokens and whole-word lookup rules.

These are medians of eight fresh processes per build on a DGX Spark,
alternating build order (`ci` profile, no default features). Times include
reading the tokenizer from warm files. Peak RSS covers the process through
verification. The first three rows use **generated** vocabularies with
130,072 ordinary tokens, starting with all single bytes and byte pairs.
The last row uses the actual Qwen3.8-27B UD-Q4_K_M GGUF.

| Tokenizer | Before | Direct | Peak RSS before | Peak RSS direct |
|---|---:|---:|---:|---:|
| Mistral 5 Tekken | 225 ms | 139 ms | 234 MiB | 114 MiB |
| Qwen4 tiktoken | 177 ms | 74 ms | 165 MiB | 47 MiB |
| Kimi tiktoken | 179 ms | 78 ms | 165 MiB | 47 MiB |
| Qwen3.8 GGUF | 267 ms | 158 ms | 144 MiB | 103 MiB |

The two builds produced identical IDs on the benchmark corpus with added
multilingual and special-token text. Every ID also matched on reverse lookup
and on decoding with and without special tokens.

### Tokenizer load and decode on the host (December 30)

Native Tekken loading reads ranks and token bytes directly from the JSON.
The first direct readers resolved each pair of IDs while finding the splits.
Dense vocabularies keep all reverse-lookup text in one string, and ByteLevel
decoding writes a single byte buffer across token boundaries.

On a shared Threadripper 9970X on Linux, these are medians of eight fresh
processes per build, alternating build order (`ci` profile, default features,
warm files). Load covers `engine::load_tokenizer`, including reading the
GGUF header where applicable. RSS is the process's resident memory after
load. Decode converts the IDs of 1,157,520 bytes of Rust source back to
text with `Tokenizer::decode`. No weight loading or generation is included.

| Tokenizer | Load before | Load after | RSS before | RSS after | Decode before | Decode after |
|---|---:|---:|---:|---:|---:|---:|
| NemoChonk Nano 95B Tekken | 1,045 ms | 640 ms | 245 MiB | 68 MiB | 33.3 ms | 10.8 ms |
| Qwen4-35B-A3B GSQ-RCO IQ2_S GGUF | 384 ms | 337 ms | 104 MiB | 85 MiB | 40.7 ms | 9.9 ms |
| Nemotron-Labs-Cascade-3-30B-A3B | 369 ms | 284 ms | 58 MiB | 48 MiB | 33.4 ms | 9.7 ms |
| Muse-Glimmer-1.5-30B NVFP4 | 576 ms | 545 ms | 72 MiB | 62 MiB | 31.1 ms | 10.2 ms |

On these four models, Qwen3-4B, Qwen3.8-27B and OmniCoder-9B both builds
agreed on the entire vocabulary, decoding every ID with and without special
tokens, and encoding `src/gguf.rs` and `tools/bench/corpus.txt`.

Tekken splits numbers into groups of three from the right. Its regex now
scans a run once and reuses the endpoint for each following group. In an
isolated regex benchmark on the same host, splitting 20,000 consecutive
digits took 0.38 ms instead of 333 ms (median of eight pairs).

### Repeated pieces in long prompts

For deterministic BPE the encoder reuses output ranges for up to 4,096
different pieces within one call. The table borrows the pieces and
disappears when encoding finishes.
The encoder skips it for merge dropout, early truncation and short inputs.
An isolated regex split followed by ByteLevel conversion can use ranges of
the normalized text directly. This saves a string allocation per piece, and
a repeated piece can skip the conversion too. Models with whole-word
lookup use the table only where it also saves this conversion.

On the same Threadripper, OmniCoder-9B encoded `src/gguf.rs` (36,368 tokens)
in 9.2 ms, down from 16.6 ms. Sixteen copies of `tools/bench/corpus.txt`
(77,488 tokens) took 16.7 ms, down from 33.8 ms. These are eight paired
runs with the tokenizer already loaded. The IDs matched byte for byte.
The 11-token input and Qwen4 timings showed no consistent gain.

### ASCII splits and implicit ranks

For common ByteLevel split patterns the encoder scans ASCII runs directly.
It passes uncertain matches at Unicode boundaries to the regex engine.
These medians isolate that change on the same Threadripper, with eight
fresh processes per build. The two inputs are eight copies of
`src/gguf.rs` (1,179,088 bytes) and eight copies of `tools/bench/corpus.txt`
(122,504 bytes). Times cover `Tokenizer::encode` after loading.

| Tokenizer | Code before | Code after | Corpus before | Corpus after |
|---|---:|---:|---:|---:|
| NemoChonk Nano 95B Tekken | 54.6 ms | 26.6 ms | 5.6 ms | 3.5 ms |
| Qwen4-35B-A3B GSQ-RCO IQ2_S GGUF | 65.8 ms | 23.7 ms | 6.7 ms | 3.1 ms |
| Nemotron-Labs-Cascade-3-30B-A3B | 50.3 ms | 24.3 ms | 5.4 ms | 2.8 ms |
| Muse-Glimmer-1.5-30B NVFP4 | 57.1 ms | 26.6 ms | 5.9 ms | 2.8 ms |

A further change lets the Tekken and tiktoken readers keep the ordinary
tokens in rank order and consult the vocabulary for each merge. Only
export to `tokenizer.json` needs to list every valid split. In a second
run of eight pairs on NemoChonk Nano 95B, median tokenizer load fell from
652 to 236 ms and process RSS after loading from 67 to 52 MiB. Every ID
and the encodings and decodings of 850 randomized prompts matched,
including combinations of special tokens, Unicode and ASCII.

### Tensors the loader does not read

A GGUF tensor is read under the name its family's loader gives it. One without such a name used
to be dropped without a word, so a file with a layout this version does not know loaded and ran
with a weight missing. Since December 17:

- a load prints one line per file with how many tensors it does not read and the first four
  names (`[model.gguf: 2 tensors not read by the qwen3 loader (aux.probe.weight,
  aux.note.weight)]`); `oxinfer doctor --model M` lists every one, also when the load refused
  the file;
- a tensor without a name inside a layer the loader builds (`blk.<l>.` for a layer under the
  model's count; not the `nextn.` MTP head's) is an error that names it: that is a weight the
  model's own layers have and this version would ignore. `OXINFER_GGUF_UNKNOWN=warn` loads the
  file anyway, with the line above;
- files whose tensors keep their own names (FLUX, SD3, CLIP, T5, the DFlash and DSpark drafts)
  are not looked at: their loaders ask for what they need by name.

Twelve published models of seven architectures on a DGX Spark have no such tensor (Qwen3.8-27B
UD-Q4_K_M and UD-Q3_K_XL, Llama-3.2-1B Q4_K_M and Q8_0, Orpheus 3B, MiniCPM5 Q4_K_M,
GLM-5.3-Flash Q4_K, DeepSeek-V4.1 UD-IQ1_S, Inkling-2-Mini AD-Q4_K and UD-IQ3_XXS,
Qwen4-35B-A3B UD-Q4_K_M and GSQ-RCO IQ2_S with its n-gram file: 20 files), so nothing changes
for them. Test: `gguf::tests::unknown_tensors_are_said_and_refused_inside_a_layer`, a tiny qwen3
file with a tensor outside the layers (a note), then one inside a layer (refused, loaded under
`warn`).

### Mixed, low-bit and ternary GGUFs

Files checked in November 2026 (raw prompt of 21 tokens, greedy, CPU; "llama.cpp" is mainline
at 9daa0aa, 13 November 2026, built for the CPU, run on the same file through
`tools/llama_logits_dump.cpp`, oxinfer through `examples/qwen_greedy_dump.rs`, whose `--compare`
gives the numbers below: greedy tokens identical until the first difference, and the largest
log-probability difference over the top 10 of those steps):

| File | What it is | Result |
|---|---|---|
| `ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF:IQ2_XS-mtp` (8.8 GB) | GSQ-RCO: every tensor quantized at each standard ggml type with GSQ (grid assignments and scales learned per tensor), then one type chosen per tensor under a size budget (RCO). The file is ordinary GGUF with thirteen types side by side (F32, BF16, Q2_K, Q4_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS); nothing new to decode | 32/32 tokens as llama.cpp, within 0.31; `--mtp` from the embedded layer: 3.58 tokens per forward, 88% of drafts accepted |
| `AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF` (six builds, 223-304 GB) and its base `AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` | GSQ-RCO on DeepSeek V4.1 (`deepseek41`, seven parts): a type per tensor from IQ1_S to Q8_0, GSQ on the Q5_K head only, the engram table as IQ4_NL, Q3_K or Q2_K; the Uncensored builds with a rank-1 LoRA merged into 82 Q5_K tensors | the Uncensored `:IQ2_XXS` runs on the weights (M3 Ultra, Metal and CPU: the same tokens, perplexity 2.594 on 16 chunks, 16-17 tok/s on Metal); all six builds' headers load, and 63 samples of the files' own bytes (176 million weights, ten types) decode bit for bit as ggml's `dequantize_row_*` ([DeepSeek V4.1](deepseek-v4.md#atomicchats-gsq-rco-builds-of-1214-and-the-uncensored-ones)) |
| `DavidAU/Qwen3.5-9B-The-Defiant-Fable-Uncensored-Heretic-NEO-IMATRIX-MAX-MTP-GGUF:MTP-IQ3_M` (5.7 GB) | Qwen3.5-9B fine-tune with the MTP layer (`blk.32.nextn.*`), IQ3_S / Q4_K | 26 tokens as llama.cpp (within 0.65), then a near tie (0.334 against 0.316); `--mtp`: 2.33 tokens per forward. The repository's `MTP-IQ2_M` file is damaged on the Hub (its first 10.97 MB, the whole header, are zeros) |
| `HauhauCS/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive` `Q4_K_M`, `ccore/Qwen3.5-4B-3D-Coder` `Q4_K_M` (2.7 GB each) | Qwen3.5-4B fine-tunes in the usual layout (the second with the newer `nextn_predict_layers = 0` and `attention.recurrent_layers` keys) | 16 tokens as llama.cpp (within 0.28) then a near tie (0.202 against 0.199); 32/32 (within 0.25) |
| `prism-ml/Ternary-Bonsai-2-2B-gguf` `Q2_0` / `PQ2_0` / `PTQ1_0` (0.4-0.5 GB) | ternary weights, Hadamard-folded, tied output head (below) | `Q2_0`: 48/48 tokens as llama.cpp, within 0.22; the other two packings give the same 48 tokens |
| `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` `Q2_0` / `PQ2_0` / `PTQ1_0`, each plain and `-mtp` (5.6-7.9 GB), `mmproj-Q8_0` (0.63 GB) | Bonsai 2.5: the same format and model shape as the 27B below (version 1 folding, block 1024), retrained for agents; the `-mtp` files add the Q4_0 MTP layer (`blk.64`, not folded) | `Q2_0` on mainline llama.cpp (`de30697`, Metal and CPU) and oxinfer (Metal and CPU): 49/49 greedy steps identical, top-10 log-probabilities within 0.031 (Metal against Metal) / 0.103 (CPU against CPU); `PQ2_0` and `PTQ1_0` (which mainline cannot read) give the same 49 tokens, within 0.031 of llama.cpp's `Q2_0`; images through the `mmproj` file (Metal and CPU) |
| `prism-ml/Ternary-Bonsai-2-27B-gguf` `Q2_0` (7.6 GB) / `PTQ1_0` (5.9 GB) | the same for Qwen3.8-27B, with its own output head and the Gated DeltaNet permutation | `Q2_0`: 20 tokens as llama.cpp (within 0.07), then a near tie (0.328 against 0.323); `PTQ1_0`: the 32 tokens of `Q2_0`, within 0.06 |

`maritaca-ai/S5-nano` (`qwen3_5` safetensors of Qwen3.5-4B's shape, 9.3 GB) ran as stored and
with `--quant q4`; `mradermacher/gemma-4-31B-it-ARA-heretic-GGUF:Q2_K` was only loaded from its
header and tensor table (a file of the real size with zero weights: the 60 layers load and a
forward pass runs). `darrellbest/Qwen3.8-27B-Heretic-GGUF:Q4_K_M` (16.8 GB, with its embedded
MTP layer and the repository's `mmproj` file) ran on text and an image, against oxinfer's bf16
run of the safetensors release and not against llama.cpp; the release's compressed-tensors NVFP4
and FP8 repositories load from their safetensors (see
[Qwen3.8-27B-Heretic](qwen.md#qwen38-27b-heretic-and-its-packagings)).

**Ternary-Bonsai 2** (PrismML) stores every matrix of the language model as ternary values with
one f16 scale per group, in one of three packings: `Q2_0` (mainline llama.cpp's type 42: 2-bit
codes, a scale per 64 weights, 2.25 bits per weight), `PQ2_0` (type 142 of PrismML's llama.cpp
fork: the same codes, a scale per 128, 2.125 bits) and `PTQ1_0` (type 143: five trits per byte, a
scale per 128, 1.75 bits). Mainline llama.cpp reads only the first; oxinfer reads the three (and
mainline's Q1_0, TQ1_0 and TQ2_0, which share the decoder).

Those weights are also *Hadamard-folded* (`prism.hadamard.*` metadata): each folded matrix is
`W D H`, the original times a diagonal of signs and a block Walsh-Hadamard rotation, so the
runtime has to flip and rotate the input of every such matmul (`H (D x)`, `hadamard.rs`), read
the token embedding back through the inverse (`D (H z)`), and feed the Gated DeltaNet output
projection its value heads in the checkpoint's order (`gdn_v_grouped`). A runtime that ignores the
metadata loads the file and prints noise (llama.cpp before b11556 did; oxinfer before this
support refused the files for their tensor type). Version 1 (27B: a separate output head) and
version 2 (2B: the folded token embedding is also the output head) are read; anything else in
that metadata is an error rather than a guess. On Metal the whole-token decode plans and the
prefill plans take the folded matmuls: a graph op (`Op::Fold`, kernel `dec_fold`, one
threadgroup per rotation block and token) applies `H (D P x)` to the input with the CPU's
butterflies in the CPU's order (the same values), once per input shared by the matmuls that read
it, and `Q2_0` / `PQ2_0` / `PTQ1_0` have matvec dots of their own (`MQ2_0`, `MPQ2_0`,
`MPTQ1_0`; the trits of a `PTQ1_0` chunk picked by selects, not branches, so the lanes of a
SIMD-group, which read different chunks of a block, stay on the same instructions: 9.5 -> 16.6
tok/s) and GEMM loaders (`load` / `loadh` in `GGUF_SHADER_SRC`, the matrix-unit GEMMs too;
`PTQ1_0`'s reads a 32-value quarter of a block as eight runs of one base-3 digit of the four
bytes of a word, two bytes at a time in the 16-bit halves of 32-bit words, `q 3^n mod 256` then
`3 x` giving the digit in its high byte and the next digit's `x` in its low one, the digits made
halves from their bits (`1024 + t`, minus 1025), and the matrix-unit tiles read a block's 7 words
once for its two K steps; the same values as before: pp512 ~270 -> 480-640 -> 740-826 tok/s,
as fast as `PQ2_0`, see below). CUDA keeps
these models on the CPU (`Op::Fold` is declined). The folded token embedding is still read on
the host (the greedy chain is off for these models). On ARM `Q2_0`, `PQ2_0` and `PTQ1_0` have
NEON dots (`q2_0`, `pq2_0`, `ptq1_0` in `kernels_ggml.rs`, the trits unpacked with byte
multiplies, `TRITS`' formula) and int8 GEMM rows: Bonsai 2.5 `PTQ1_0` on the CPU 1.2 -> 11.0
tok/s decoding, 12.6 -> 24.2 prefilling a 23-token prompt.

Ternary-Bonsai 2.5 27B on the M5 Max (`with-lock`, two alternated rounds while other agents'
jobs loaded the machine, so ranges; tok/s; the prompts as `tools/bench`'s: pp512 / pp2048 of
the corpus raw, 128 tokens of the prose and code prompts; llama.cpp mainline `de30697`
`llama-bench -fa 1`, `Q2_0` only, as it cannot read the other two):

| file | Metal pp512 | pp2048 | decode | CPU pp512 | decode |
|---|---|---|---|---|---|
| `PQ2_0` / `PQ2_0-mtp` | 508-728 | 442-637 | 29-37 | 51-61 | 9-12 |
| `Q2_0` / `Q2_0-mtp` | 616-710 | 544-605 | 32-35 | 49-62 | 11 (4 in one round under load) |
| `PTQ1_0` / `PTQ1_0-mtp` | 736-826 (544 in one round under load; was 480-642, before that 245-334) | 631-688 (was 487-615, 255-304) | 22-26 | 55-61 | 9-11 |
| llama.cpp `Q2_0` | 417 | 523 | 36.8 | 23 (12 threads) | 8.4 |

The `PTQ1_0` decode is ALU-bound (five trits a byte unpacked with multiplies) where the 2-bit
files are bandwidth-bound. Its prompts ran at half the 2-bit files' speed while the GEMM loader
decoded trit by trit (a division and a branch per value), then at ~0.9x with the runs of four
bytes digit by digit; the prompt GEMMs are bound by the dequantization's instructions as much as
by the matrix units (on random weights, 17408 x 5120 x 2048 tokens: no dequantization at all 6.45
ms, `PQ2_0` 6.79, `PTQ1_0` 7.32 with the run loader, 7.00 with the digits in f32 by
`floor(3 fract(q 3^n / 256))`, ~7.0 with every per-byte variant tried, 6.78 with the digits of
two bytes per 32-bit operation). `PTQ1_0` now prefills as fast as `PQ2_0` (alternated rounds,
best per round, the run loader / this one / `PQ2_0`: 2,047 tokens 615-629 / 666-682 / 661-671
tok/s and 512 tokens 740-776 / 823-826 / 786-799 on a quiet GPU; under other jobs' load 2,047
tokens 577-657 / 631-688 / 676-704; GPU time per 2,047-token pass, best of three: GEMMs 2,251 ms
against `PQ2_0`'s 2,219, the rest the same), logits identical to the old loader's (2,590-token
prompt: all 248,320 logits to the bit; against the CPU KL 2.0e-4, the same top 10, as before). What did not pay:
the next block's words loaded ahead (+1%: registers), two weight buffers with one barrier a K
step (+2%), the trits through a threadgroup-memory table of digit pairs (no faster), 256-token
tiles of 32 outputs or of 8 SIMD-groups (the matrix units run those 1-9% slower), the gate / up
pair GEMM for the ternary types (within noise).

The 2-bit files' GEMM loaders then got the same treatment: `Q2_0` / `PQ2_0` codes are made halves
two bytes at a time in the 16-bit halves of a 32-bit word (`(w >> 2k) & 0x00030003` ORed into
`1024 + c`, minus 1025, times the scale in half: the f32 path's `(c - 1) d`, exact in half),
where the generic path shifted, converted and scaled each value in f32 and rounded it to half,
and the matrix-unit tile of `PQ2_0` reads a block's scale once and its row's two quarters for its
two K steps together. On random weights (17408 x 5120 x 2048 tokens, a Swift harness on the
library's source): `PQ2_0` 6.81 -> 6.61 ms against 6.45 with no dequantization at all (the
loader alone 6.69; bytes as `uchar4` lanes converted to half 6.78). In the 27B's 2,047-token
pass (`OXINFER_PF_PROFILE`, two runs each, the same in both): `PQ2_0` GEMMs 1,359 -> 1,317 ms
(-3.1%), `Q2_0` (whose 64-value blocks give a K step one block, so only the loader) 1,417 / 1,469 ->
1,414 / 1,448 ms (-0.2 / -1.4%); whole passes under other jobs' load +2-5% at 511 tokens (`PQ2_0` 660-820 ->
696-839 tok/s, alternated rounds) and within the load's noise at 2,047. Logits on the
2,590-token prompt identical to the old loaders' for both files (all 248,320, matrix units and
SIMD-group path). With
`--mtp` (the files' Q4_0 MTP layer; PrismML's Metal preset drafts one token at p >= 0.6) the
drafts were accepted 42-57% of the time on Metal, and `--mtp-cost` then drafts in few rounds: 30-33 tok/s,
no faster than plain decoding (a verification pass costs about a plain step plus the drafts'
share here), so MTP stays opt-in for these files. Images: the `mmproj-Q8_0` tower (Q8_0
weights of the padded MLP layers read through a bf16 copy) described a 512x384 photo (mountains
at sunset above an inset of a Japanese room) correctly on Metal and the CPU, 192 image tokens,
prefill of the 213-token prompt 404 tok/s on Metal. Before this, the repository's
`Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf` was not found beside the model (only `mmproj*` names
were: `gguf::is_mmproj_name` also takes a name with an `-mmproj` part) and its Q8_0 weights were
refused by the bf16 loaders of the tower. The six 1-bit / ternary types are unpacked in registers on x86-64 (AVX2, rows
bit-identical to the portable decoder's: 19-42 ns per 256 weights and token on one thread, as
Q2_K's 21 and Q4_K's 32, against 140-185 through the portable decoder). On the test machine, shared and under load, so indicative only: the 2B on 8
threads at 41 tok/s (`Q2_0`), 33 (`PQ2_0`) and 23 (`PTQ1_0`) where llama.cpp's CPU build gave 46
on `Q2_0`; the 27B `PTQ1_0` at 6.9 tok/s on a chat prompt (2.1 before the AVX2 unpackers; a
GSQ-RCO IQ2_XS file of the same model, whose i-quants unpack through the portable decoder: 2.3).

### Llama 3 GGUF

```sh
./target/release/oxinfer --model bartowski/Llama-3.2-1B-Instruct-GGUF:Q4_K_M -p "Why is the sky blue?"
```

llama.cpp's converter permutes the rows of `q_proj` / `k_proj` within each head for ggml's
adjacent-pair RoPE (`LlamaModel.permute` in `convert_hf_to_gguf.py`: stored row `2i + j` of a head
of `d` rows is Hugging Face row `j * d/2 + i`). Rotating adjacent pairs of the stored rows is the
same arithmetic as rotate-half RoPE on the original rows, and attention scores do not depend on
the order within a head, so the weights stay mapped as they are (no copy) and the Llama GGUF path
uses the interleaved RoPE instead; LoRA adapters on `q_proj` / `k_proj` get their rows reordered
to match. The llama3 RoPE scaling (factor, low / high frequency factors, original context) is not
in the GGUF metadata: the converter stores the resulting divisor of each frequency as the
`rope_freqs.weight` tensor, which divides the inverse frequencies. Base, heads, KV heads, head
size and eps come from the `llama.*` keys. The tokenizer is Llama 3's byte-level BPE with the
`llama-bpe` pre-tokenizer regex, no normalizer and `ignore_merges`, plus the special and
user-defined tokens (Orpheus's 28683 audio tokens): token for token identical to the checkpoints'
own `tokenizer.json` (Llama 3.2 1B and Orpheus 3B) on 2953 texts (this README, source code,
ten languages, emoji, whitespace runs, special tokens; 117k tokens). Chat uses the Llama 3
format when `tokenizer.chat_template` is Llama 3's (header tokens); other Llama-architecture
GGUFs (SmolLM, Mistral, ...) load as text models with `--raw` but their chat formats are refused.

Agreement on Llama-3.2-1B-Instruct (bartowski's GGUFs; seven raw prompts of 5-24 tokens in
English, German, French and Python, each starting with `<|begin_of_text|>`; the last-token
distribution and 64 greedy tokens; CPU):

| Check | Result |
|---|---|
| F16 GGUF vs the bf16 safetensors (unsloth/Llama-3.2-1B-Instruct), oxinfer both | logits bit-identical (max abs diff 0), same greedy text |
| Q8_0 GGUF vs bf16 safetensors | same top 1 in 7/7, top 10 overlap 9-10/10, KL 1e-5..3.5e-3 |
| Q4_K_M GGUF vs bf16 safetensors | same top 1 in 6/7, top 10 overlap 8-10/10, KL 3e-3..0.17 |
| F16 GGUF, oxinfer vs llama.cpp (same file, top 20 log-probabilities) | same top 1 7/7, within 0.027; 64/64 greedy tokens identical in 7/7 |
| Q8_0 GGUF, oxinfer vs llama.cpp | same top 1 7/7, within 0.10-0.20; 64/64 greedy tokens in 6/7, the 7th splits at a near tie after 8 |
| Q4_K_M GGUF, oxinfer vs llama.cpp | same top 1 7/7, within 0.15-0.34; 64/64 greedy tokens in 2/7, the others split at near ties after 1, 8, 19, 32 and 55 |
| Q8_0 / Q4_K_M, transformers float32 on the GGUF's dequantized weights (Q/K rows un-permuted) vs oxinfer | within 0.02-0.12 / 0.02-0.16 (vs llama.cpp: 0.11-0.21 / 0.13-0.36) |

On the F16 file that float32 reference matches oxinfer to 1e-4. The quantized files differ from
llama.cpp by more than the F16 file, but against the exact float32 forward pass on the same
dequantized weights oxinfer is the closer of the two, so the gap comes from how the engines round
intermediate values (both quantize activations to int8 for the integer dot products), not from a
different reading of the weights.

### Gemma 3 GGUF

```sh
./target/release/oxinfer --model ggml-org/gemma-3-4b-it-GGUF:Q4_K_M -p "Why is the sky blue?" --mmproj none
```

llama.cpp's `gemma3` files run on the Gemma 3 code path of the safetensors checkpoints
(`Gemma3Model` in llama.cpp's `conversion/gemma.py` and `src/models/gemma3.cpp` read side by side
with `gguf.rs`): the tensors are Gemma 4's dense names; every norm weight (the four per layer, the
query and key norms, the final one) is stored with Gemma's `1 +` already added in float32 (read as
stored, `gemma3_gguf`); the embedding is cut to the tokenizer's 262,144 rows (the 4B release has
262,208) and tied to the head. From the metadata: sliding layers only where
`attention.sliding_window` is there and positive, in the pattern of
`attention.sliding_window_pattern` (default 6: five local layers, then a global one); the local
layers' RoPE base `rope.freq_base_swa` (default 10,000) unscaled, the global layers'
`rope.freq_base` (1,000,000) with the linear `rope.scaling.factor` (8 on 4B and up, none on 1B);
queries scaled by `1 / sqrt(head_dim)`, by `1 / sqrt(hidden / heads)` on the 62-layer 27B (llama.cpp's
rule, the release's `query_pre_attn_scalar` of 168); no final logit soft cap unless the file has
one. The end tokens are `<eos>` and `<end_of_turn>` whichever the file names (ggml-org's files name
`<eos>`, unsloth's `<end_of_turn>`).

The tokenizer is stored as llama.cpp keeps SentencePiece models (`tokenizer.ggml.model` "llama":
pieces, scores and types, no merges) and is rebuilt as transformers converts the release's model:
the user-defined tokens with `▁` for the spaces the converter wrote, the added tokens' scores back
to SentencePiece's 0 (the converter writes -1000), the merges every split of a piece into two
pieces ordered by score, then longer left and right parts (transformers' `generate_merges`), and
special tokens as the release marks them (control tokens but `<mask>` and `<unusedN>`). On the
release's vocabulary this is its `tokenizer.json`: the same 262,144 pieces and the same 514,906
merges in the same order, and the same ids as the safetensors checkpoint's tokenizer on a
1,504-token text of whitespace runs, tabs, newlines, CJK, emoji, HTML tags and the turn tokens.
The files' `tokenizer.chat_template` is the release's `chat_template.jinja` byte for byte (16/16
conversations of `tools/chat_template_diff.py` rendered by it as oxinfer renders them), and the
chat prompts (with and without a system prompt) are the safetensors checkpoint's, token for token.

The vision tower is a separate `mmproj` file (SigLIP, projector `gemma3`), fetched with the model
and read for images ([Gemma 3 images](multimodal-input.md#gemma-3-images); `--mmproj none` skips
it and turns images off). Its tensors are read as stored (the patch and position embeddings
float32, the projection float16, the rest as converted), the soft-token norm with the `1 +` the
converter added; ggml-org's file, of llama.cpp's first converter of these files, names the MLP's
two matrices the other way round (`ffn_down` the first), which is told by their shapes. The
converter keeps the 262,144 pieces of `tokenizer.model`, not the release's added
`<image_soft_token>` (and the embedding's rows past them): the last `<unusedN>` piece stands in
for it as the soft tokens' placeholder, whose embedding is replaced as the release's is, so the
prompt's other ids are the release's.

Agreement, December 2026 (google/gemma-3-1b-it and -4b-it: ggml-org's Q4_K_M files, unsloth's
1B BF16 file, unsloth's bf16 safetensors copies of the releases; raw prompts of the first 300,
1,500, 3,000 and 6,000 bytes of `docs/sessions.md`, 71 to 1,467 tokens after `<bos>`, past the
1B's 512-token and the 4B's 1,024-token window; the last prompt token's distribution and 32 greedy
tokens; Threadripper 9970X CPU and RTX 5080; llama.cpp built from master with float32 KV caches,
`tools/llama_logits_dump.cpp`):

| Check | Result |
|---|---|
| 1B BF16 GGUF vs the bf16 safetensors, oxinfer both, CPU | logits bit-identical (4/4), 32/32 greedy tokens |
| 1B BF16 GGUF, oxinfer vs llama.cpp | KL 3e-5 to 7e-4, same top 10, top-10 log-probabilities within 0.054; 32/32 greedy tokens in 4/4 |
| 1B Q4_K_M vs bf16 safetensors | KL 0.057 to 0.13 on the CPU, 0.026 to 0.15 with CUDA (llama.cpp on the same file: 0.044 to 0.23); same top 1 in 4/4 (llama.cpp 3/4) |
| 1B Q4_K_M, oxinfer vs llama.cpp (same file) | top-10 log-probabilities 0.06 to 0.36 apart on average (0.19 to 0.95 at most; each is 0.32 to 0.52 from bf16 on average), same top 1 in 3/4 (the 4th the one where llama.cpp alone leaves bf16's top 1), CPU and CUDA alike |
| 4B Q4_K_M vs bf16 safetensors | KL 0.006 to 0.17 on the CPU, 0.005 to 0.15 with CUDA (llama.cpp: 0.005 to 0.23); greedy tokens split from the bf16 ones where llama.cpp's split, in 4/4 |
| 4B Q4_K_M, oxinfer vs llama.cpp | KL 3e-4 to 0.022 on the CPU, 2e-4 to 0.03 with CUDA; 32/32, 32/32, 19/32 and 7/32 greedy tokens the same on the CPU, with CUDA the same but 0/32 on the longest prompt (the near tie below) |
| bf16 safetensors, CUDA vs CPU | 1B: KL below 5e-11; 4B: KL 1e-7 to 2.4e-6 (1,467 tokens, across the window); 32/32 greedy tokens in 8/8 |
| Q4_K_M, CUDA vs CPU | 4B: the same 32 greedy tokens in 3/4 (the 4th a near tie, 0.26 / 0.25 against 0.27 / 0.24) |
| M3 Ultra, Metal vs CPU | 1B bf16: KL 3e-7 to 2.3e-6, 32/32 greedy tokens in 4/4; Q4_K_M (1B, 4B): same top 1 in 7/8, top-10 log-probabilities within 0.02 to 0.4 on average |
| M3 Ultra, Metal: multi-token passes vs one-token steps | bit-identical past 256 keys too (December 23). The gap was not a reduction order: the one-token step's attention fused with the RoPE (`dec_attvr_*`) clamped the keys past its chunk to the token's own position and read that row from the cache, where a pooled buffer could still hold NaNs (masked scores, but 0 x NaN reached the sums); it now takes the row it made, as `dec_attv_*` after `dec_qk_rope` reads it (`dec_attn_rope_matches_unfused`: the fused kernels against the unfused ones bit for bit, 1 to 3000 keys). `tests/gpu_gemma_ring.rs` runs the tiny Gemma 3 (GGUF, Q4_K_M's formats) on Metal again, f32 and half KV copies; gemma-3-4b-it Q4_K_M, `draft_exact --max-tokens 400 --bits`: prompt lookup's verified replies (294 and 270 verification passes) give plain decoding's 2,868 tokens and the bits of their top-4 log-probabilities. Decode after a 1,778-token prompt, 256 tokens, 4 alternated runs: 140.7-142.1 tok/s (141.6 median), 139.6-141.9 (140.5) before the fix, 140.6-141.1 (141.0) with `OXINFER_DEC_ATTN_ROPE=0` |

A tiny random checkpoint (`gemma3_tiny.rs`: the 5:1 pattern with a window of 16, linear scaling 8)
and the GGUF file llama.cpp's converter would write of it give the same logits bit for bit with
BF16 weights and within 5% with Q8_0 (`gemma3_tiny::tests`); in Q4_K_M's formats on CUDA and on
Metal its sliding-window rings, greedy chains on the device, verification passes and batched rows
give the one-token steps' logits bit for bit (`tests/gpu_gemma_ring.rs`).

### GGUF LoRA adapters

llama.cpp's adapter files (`general.type = adapter`, `adapter.type = lora`, from
`convert_lora_to_gguf.py`) load with `--lora FILE[:SCALE]` on a GGUF base of the same
architecture, as in `llama-cli --lora` / `--lora-scaled`. They are applied at run time, unmerged,
or merged with `--lora-merge`:

```sh
./target/release/oxinfer --model AtomicChat/Inkling-2-Mini-GGUF:AD-IQ2_M \
  --lora AtomicChat/Inkling-2-Mini-Uncensored-GGUF/Inkling-2-Mini-Uncensored-LoRA.gguf -p "Hello"
```

Their tensors (`blk.N.attn_output.weight.lora_a` / `.lora_b`, expert stacks `ffn_*_exps` with one
pair per expert, `token_embd`) are named and laid out as the base file's, the Llama query / key
permutation and Qwen3.5's tiled value heads included. So they go on a GGUF base as they are, and
a safetensors base takes the PEFT form of the adapter instead. The layouts, the scale
(`adapter.lora.alpha / r * SCALE`), the families, merging and the checks against PEFT, llama.cpp
and AtomicChat's baked files are in [LoRA adapters](lora.md).

## MLX checkpoints

MLX affine checkpoints store packed codes in `.weight` and one scale
and bias per group. Each value is `scale * code + bias`. The scale and
bias tensors can each use BF16 or FP16. The loader reads their dtypes
independently, including for the two halves of a fused expert projection.

A common layout uses four bits per code, eight codes per uint32 and 64
weights per group. For 4-bit groups divisible by 32, oxinfer carries the
nibbles over to its Q4 kernels. It stores the group's extra term as a
BF16 offset using the identity
`scale * code + bias = scale * (code - 8) + (bias + 8 * scale)`.
Decoding adds `offset * sum(x over the group)` after the int8 dot
products. Float prompt products include the offset during expansion.
For [Qwen4 MLX](qwen4.md#mlx-4bit), the 5-bit down projections keep
their codes in `Q5_1`.

The dense loader can expand affine groups with one through eight bits
per code to BF16, including values split across two uint32 words.
Embedding tables stay packed for row lookups. The Metal table kernels
require BF16 affine parameters. The CPU row decoder handles both
formats. The MLX names (`language_model.model.*`,
`vision_tower.*`) map to the transformers ones, and channels-last
convolution weights are permuted back.

Dense Qwen3.5 models on Metal can retain MLX's 8-bit codes for the
linear layers and output head. Each group of 64 values takes 68 bytes
including the original BF16 scale and bias. Metal rounds each expanded
weight to BF16 as it reads the group. Mixed-width checkpoints retain
their 4-bit matrices in affine Q4. The CLI reports `packed 8-bit` when
the model uses these groups.

This is automatic with GPU decoding on the M1–M3 and A14–A17 Metal
kernel class. Use `OXINFER_METAL_MLX8=0` to expand the groups at load,
or `OXINFER_METAL_MLX8=1` to try the packed path on newer Metal GPUs.
Other devices, group sizes and FP16 scale or bias tensors use the
expanded form, at two bytes per weight. A merged LoRA update also
expands each 8-bit layer it modifies. A runtime adapter leaves it packed.

The Qwen3.5 loader uses MLX's already shifted RMSNorm weights on the
backbone and applies the shift to zero-centered weights in a separate
Hugging Face MTP file. [MLX LoRA adapters](lora.md#mlx-adapters) can be
loaded directly on the same models.

On an M3 Ultra with Metal, both Ajax-9B MLX releases with the bundled
rank-32 adapter returned the same top ten token IDs as `mlx-vlm==0.8.6`
for the raw prompt `The capital of France is`. Across the 248,320
last-token logits the mean absolute differences were 0.0188 (4-bit)
and 0.0152 (8-bit). The corresponding KL divergences from the MLX
distributions were 0.000260 and 0.000128.

For that prompt the packed and expanded paths gave byte-identical
logits. They also matched for 1, 5, 64 and 512 repetitions of ` a` on
both releases, and 128, 2048 and 4096 on the 8-bit release. A 4096-token
prefill took 3.68 s expanded and 3.61 s packed.

Each pair below goes from expanded to packed 8-bit projections. The
figures are medians of three interleaved runs per configuration with warm
file caches and the runtime adapter. Given the same 38-token prompt,
every run produced the same 128 tokens for each model. Wall time includes
the device self-check. On the 8-bit model that check took longer with
packed weights (0.93 → 1.17 s, including 0.55 → 0.86 s on the CPU).
Peak footprint is the macOS `/usr/bin/time -l` figure in decimal GB.

| Checkpoint | Load (s) | Decode (tok/s) | Peak footprint (GB) | Wall time (s) |
| --- | ---: | ---: | ---: | ---: |
| `pewdsiepie/Ajax-9B-MLX-8bit` | 1.72 → 1.05 | 42.0 → 67.8 | 19.77 → 12.36 | 6.03 → 4.40 |
| `pewdsiepie/Ajax-9B-MLX-4bit` | 1.18 → 0.88 | 62.0 → 82.3 | 14.07 → 10.06 | 4.59 → 3.51 |

Use a local 8-bit checkpoint to repeat the comparison.

```sh
model=Ajax-9B-MLX-8bit
prompt='List the first forty elements in order of atomic number, then their symbols and atomic numbers. Write the result as a Markdown table.'
for packed in 0 1; do
  OXINFER_METAL_MLX8=$packed /usr/bin/time -l ./target/release/oxinfer \
    --model "$model" --lora "$model/ajax-adapter" --device metal --threads 8 \
    --mmap --prompt-cache none --no-system -p "$prompt" --max-tokens 128 \
    --no-draft --no-lookup
done
```

Other MLX examples

```sh
./target/release/oxinfer --model mlx-community/gemma-4-e2b-it-4bit -p "Hello"
./target/release/oxinfer --model mlx-community/gemma-4-e2b-it-4bit --audio clip.wav -p "Transcribe this."
```

Against transformers float32 on the dequantized MLX weights, last-token logits agree to a mean
absolute difference of 0.016 (Gemma 4 E4B), 0.026 (Qwen3-4B) and 0.055 (Gemma 3 4B), with the
same top 10; the difference to the original bf16 models is MLX's own quantization.

M5 Max, 200-token replies: Gemma 4 E2B 110 tok/s (120 for oxinfer's own Q4 file, which has no
offsets), Gemma 4 E4B 71 tok/s, Gemma 3 4B 77 tok/s, Qwen3-4B 70 tok/s. Prefill of 2153 tokens on
Gemma 3 4B takes 4.0 s with Metal (12.9 s on the CPU).

`tools/mlx_to_hf.py` dequantizes an MLX checkpoint into a float32 transformers folder, which is
the exact reference for those weights; `tools/ref_logits.py` then compares logits. LiteRT-LM
files (`.litertlm`, TFLite graphs) are not supported.
