# OpenAI-compatible server

`oxinfer serve` and `oxinfer web` are the same server: the OpenAI API under `/v1`, Anthropic's
`/v1/messages`, and the [web GUI](web.md) with its management API, on one port (default
`127.0.0.1:8080`, or the next free one when no port is given). `oxinfer web` also opens the GUI in
the browser. The models clients can request are the ones given with `--model`, the ones set up
in the GUI, by their id, and any other repo id a request names ([Models on request](#models-on-request)). Each `--model` is `[ID=]SOURCE[,KEY=VALUE...]`: a local folder or
file, a repo id (fetched on first use, or at start with `--download`) or `org/name:QUANT` for a
GGUF repo (with the repository's top-level `mmproj*.gguf` vision projector beside the model,
unless the `mmproj` option is `none` or a file), an optional id (default: the source) and the model's options. HTTP and HTTPS are
served on the same port ([HTTPS](#https)) with [httpsd](https://crates.io/crates/httpsd)'s protocol engine (blocking sockets and a pool of worker threads, no async runtime).

```sh
./target/release/oxinfer serve --listen 127.0.0.1:8080 \
  --model qwen=Qwen/Qwen3.5-0.8B,quant=q8 \
  --model gemma=mlx-community/gemma-4-e2b-it-4bit,think=1 \
  --model bge=BAAI/bge-small-en-v1.5 \
  --model sd=stabilityai/sd-turbo \
  --model whisper=openai/whisper-small \
  --model tts=unsloth/orpheus-3b-0.1-ft,quant=q8
# [models: qwen (chat), gemma (chat), bge (embedding), sd (image), whisper (transcription), tts (speech)]
# [API: http://127.0.0.1:8080/v1 (OpenAI-compatible)]
# (a model's kind is shown at start once its files are in the cache; `GET /v1/models` has it too)

curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen", "messages": [{"role": "user", "content": "Why is the sky blue?"}], "stream": true}'
curl -s localhost:8080/v1/audio/transcriptions -F model=whisper -F file=@speech.mp3
curl -s localhost:8080/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model": "tts", "input": "Hello there!", "voice": "leah"}' -o hello.wav
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.chat.completions.create(model="qwen", messages=[
    {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
        {"type": "text", "text": "What is in this picture?"}]}])
print(r.choices[0].message.content)
img = client.images.generate(model="sd", prompt="a lighthouse at dusk", size="512x512",
                             response_format="b64_json", extra_body={"seed": 7})
```

| Endpoint | Models | Notes |
|---|---|---|
| `POST /mcp` (also `/v1/mcp`) | all | [Model Context Protocol](mcp.md) over Streamable HTTP, with model discovery, inference tools and administrator controls |
| `POST /v1/files`, `GET` or `DELETE /v1/files/{id}`, `PUT` or `GET /v1/files/{id}/content` | all | [Temporary files](files.md) with signed transfers and reusable file IDs across cluster members |
| `GET /v1/jobs`, `GET` or `DELETE /v1/jobs/{id}`, `POST /v1/jobs/{id}/cancel` | media | List, poll, delete or cancel [background media jobs](#background-media-jobs). [HTTPS callbacks](#https-job-callbacks) also work for video generation and background Responses. |
| `GET /v1/caches` | admin | [Local prompt, session and expert cache statistics](#local-cache-management) |
| `POST /v1/caches/prompts/clear` | admin | Delete saved prompt snapshots by model or for the whole server |
| `POST /v1/caches/experts/free` | admin | Release cached experts from host memory |
| `GET /metrics` | admin | [Prometheus metrics](#prometheus-metrics) from this server, including batching and expert caches |
| `GET /health` (also `/v1/health`, no key needed) | | `{"status": "ok", "degraded", "warnings"}`: `degraded` is true when the process runs slower than its hardware allows, and `warnings` says why (the GPU's matrix-unit kernels failed to compile, so everything runs on the slower kernels; a kernel's pipeline failed; the GPU backend failed to start and the CPU took over). The same pair is in `GET /api/web/activity`, each warning is printed to the server log as a `[WARNING: ...]` line when it happens, `gpu::warnings()` returns them in the library and `oxi_warnings()` in C |
| `GET /v1/models`, `/v1/models/{id}` | all | The whitelist with `kind` and `loaded`. Detected image, video and audio pipelines and specialized models report [supported operations](mcp.md#discover-models-and-permissions) in `capabilities` even under a public alias. After a chat model first loads, `capabilities` includes `text` and, where supported, `image-input`, `tools` and `thinking`. See `modalities` for text and image input and `context_length` for the effective token limit when known |
| `POST /v1/chat/completions` | chat (Gemma 4 / 3, Qwen 3.5 / 3.8 / 3, Llama 3, Mistral Large 4, DeepSeek V4, Core ML) | system / developer, multi-turn, `image_url` (data: or http(s) URLs) and `video_url` parts (vision checkpoints; [other clients' image parts and what a text model answers](#images-from-clients)), `input_audio` (Gemma 4), `tools` / `tool_choice` (`auto`, `none`, `required` or a function: forced calls) with `tool_calls` out, `response_format` (`json_object`, `json_schema`: constrained decoding), `logprobs` / `top_logprobs`, `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `no_repeat_ngram_size` (an extension, as transformers' `generate`: no n-gram of that many tokens twice in the context, the prompt included), `max_tokens` / `max_completion_tokens`, `stop`, `seed`, `n`, `stream` (SSE, `stream_options.include_usage`), thinking with `reasoning_effort` (`none` off, anything else on; DeepSeek V4.1 also takes it as its reasoning budget: a number from 1 to 100, `low` / `minimal` 50, `medium` / `high` / `xhigh` 75, `max` 100, and DeepSeek V4 `max`), `enable_thinking` or `chat_template_kwargs.enable_thinking`, returned as `reasoning_content`; an assistant message's `reasoning_content` sent back (written where the model's template keeps it: DeepSeek V4 / V4.1 for the turns their encoder keeps the reasoning of, after the last user message and all of them with tools; most others in the current tool loop or in every past reply, see [the formats against their templates](tool-calling.md#the-chat-formats-against-the-models-templates)); tools with a `namespace` (declared and called as `NAMESPACE::NAME`, DeepSeek V4.1's naming; such calls come back with their `namespace`); for DeepSeek V4 / V4.1, their encoder's other inputs under its own names ([details](deepseek-v4.md#reminders-tasks-response-format-and-kept-reasoning)): messages of role `latest_reminder`, `task` on a user or assistant message (`action`, `query`, `authority`, `domain`, `title`, `read_url`), `drop_thinking` (`false` keeps the reasoning of past replies in the prompt; also read from `chat_template_kwargs`; `truncate_history_thinking`, the Nemotron-H templates' name, is read the same way, and `true` makes [Nemotron-Labs Cascade 3](nemotron.md#chat-format) drop the reasoning of the replies before the last user message, which its template keeps by default), `response_format` also written in the system message, and for V4.1 `image_url` parts in a `tool` message's content (other models refuse images in a tool result, a reminder or a task); `modalities: ["text", "audio"]` with `audio` (LFM3-Omni, Haru: a spoken reply, [below](#spoken-replies-lfm3-omni-haru)) |
| `POST /v1/responses`, `/v1/responses/input_tokens` | chat | [Responses API](#responses-api), including [background jobs](#background-responses), streamed events, structured output, function tools and input token counts |
| `POST /v1/messages`, `/v1/messages/count_tokens` | chat | Anthropic's Messages API (Claude Code, the `anthropic` SDKs): see [below](#anthropic-messages-api) |
| `POST /v1/tokenize`, `POST /v1/detokenize` | chat | [Inspect the tokenizer](#tokenization) for raw text, a chat prompt or token IDs |
| `POST /v1/completions` | chat | raw continuations and fill-in-the-middle with `suffix`, `prompt` as text, texts or token ids, `echo`, `stop`, `stream` |
| `GET /v1/catalog` | all | [Search the model catalog](mcp.md#discover-models-and-permissions). Filter by `query`, `action`, `family`, `capabilities` or `max_download_gb` and page with `offset` and `limit` |
| `POST /v1/rerank` | rerank, embedding | [Rank documents](#document-reranking) with Qwen3-Reranker or [score embedding similarity](embeddings.md#ranking-documents) |
| `POST /v1/embeddings` | embedding | `encoding_format` float / base64, `dimensions` (Matryoshka), `prompt_name` and [`include` for BGE-M3](embeddings.md#optional-embedding-outputs) |
| `POST /v1/perturbations` | chat (CellGemma) | CellGemma's predicted expression response of a control cell to a perturbation: `decoder`, `perturbation` / `drug` / `knockdown`, `control` (a sample cell or a cell given in full), `temperature`, `top_k`, `top_p`, `seed`, `max_tokens`, `text` (decode a given output), `top`, `vectors`: see [CellGemma](cellgemma.md#server-library-c-api) |
| `POST /v1/decide` | JEV, GEV or [Ajax Router](decisions.md#ajax-router) | [One typed question](decisions.md#http-api) with probabilities and token usage |
| `POST /v1/systemone` | chat (Clef-2) | the Jev / SystemOne decision request: `state`, `questions` (`choice`, `score`, `noul`), `images` / `videos` as URLs; the response's `answers` per question and `usage`: see [Clef-2](clef.md) |
| `POST /v1/images/generations` | image (Stable Diffusion, MOSS-Image, SD 3 / 3.5, FLUX.1, FLUX.2, [HunyuanWorld](hunyuan-world.md#image-api), Chroma, Qwen-Image, OmniGen2, Step1X-Edit, BAGEL, Janus-Pro, MiniMax-H3-Image, Nemotron-Labs-Image) | `size`, `n`, `response_format` (`b64_json`, or `url` as a PNG data URL), `stream` (server-sent events with a progress event per step, [below](#image-progress)); extensions `seed`, `steps`, `guidance`, `negative_prompt` (Stable Diffusion 1.x / 2.x / XL: `prompt_syntax` `plain`, `compel` or `compel-truncate`, compel's prompt weighting, [stable-diffusion.md](stable-diffusion.md#prompt-weighting-compel-syntax); Nemotron-Labs-Image: `temperature`, `top_p`, `top_k`, `structure`, `system_prompt`, `max_tokens`, `guidance`, and for edits `image_guidance`, `source_layout`, `source_prompt`) |
| `POST /v1/images/edits` | image | multipart or [JSON](#inline-image-edits), `image` (or `image[]`, several for Qwen-Image-Edit-2509+, OmniGen2 and FLUX.2), `mask` (Stable Diffusion, Qwen-Image and [HunyuanWorld](hunyuan-world.md#image-api)), `prompt`, the same fields, `strength` (SD 3: image to image). Kandinsky ImageSR answers on this route only: the image comes back at `scale` (1, 2 or 4; default 4) times its size, with `creativity`, `one_step_t` and `overlap` as [its settings](kandinsky-sr.md#library-server); `prompt` must be there and is not read |
| `POST /v1/audio/transcriptions`, `/v1/audio/translations` | Whisper, [ZONOS3-Small](zonos.md#http-mcp-and-the-web-ui) (automatic language detection, optional translation target, no timestamps), Nemotron 3.5 Transcribe ([its differences](nemotron.md#speech-to-text-nemotron-35-transcribe): `prompt` is the instruction, one segment, no word timestamps or beam search), Cohere Transcribe 2 ([its differences](cohere-transcribe.md#the-commands-and-endpoints): transcription only, a segment per 35 s chunk, no prompt or beam search), GigaAM ([its differences](gigaam.md#the-commands-and-endpoints): greedy CTC / RNN-T, one segment up to 30 s, else one per VAD segment) | multipart: `file` (any format oxideav decodes), `language`, `prompt`, `temperature`, `response_format` json / text / verbose_json / srt / vtt, `timestamp_granularities[]` word / segment, `beam_size`, `patience`, `length_penalty`, `best_of`, `transcript_mode` (Cohere Transcribe: `verbatim` or `clean`; GigaAM v4 / multilingual v2: `e2e` or `raw`); several `file` parts are transcribed as a batch and answered as a JSON array (json / verbose_json) |
| `POST /v1/audio/speech` | Orpheus, LFM3-Omni (its text to speech, [below](#spoken-replies-lfm3-omni-haru)), [ZONOS3-Small](zonos.md#http-mcp-and-the-web-ui) (voice instructions, reference clips or a sound description), ZONOS3-Mini (44.1 kHz, the audio sent once generated; its fields in [ZONOS3-Mini](zonos.md)), Fish Audio Drama 3 (44.1 kHz, the audio sent per chunk of text; `voice` a speaker tag 0 to 15, its fields in [Drama 3](fish-drama.md)), Audio8 TTS (44.1 kHz, streamed as it is generated; `voice` a clip of its voices folder; its fields in [Audio8 TTS](audio8-tts.md)) | `input`, `voice` (the model's voices; OpenAI's names take the default one), `response_format` wav or pcm (16-bit mono at the model’s output rate, 44.1 kHz for ZONOS3), `stream_format` sse (base64 mono PCM16 little-endian in `speech.audio.delta` events, `sample_rate` in Hz on each delta and `speech.audio.done`), extensions `seed`, `temperature`, `top_p`, `repetition_penalty`; an array as `input` (1 to 64 texts, `voice` one name or an array) is generated as one batch and answered as JSON, `data[i].audio` the base64 WAV (or PCM) of `input[i]` |
| `POST /v1/audio/languages` | [Multilingual Whisper](whisper.md#language-detection-and-transcription-controls) | Identify the language of the first 30 seconds of each `file`. Set `top_k` for the number of candidates |
| `POST /v1/audio/answers` | [Nemotron 3.5 Transcribe](nemotron.md#questions-about-recordings) | Ask a free-form `prompt` about each `file`. Optional `system`, `think`, `temperature`, `seed`, `max_new_tokens` and `prefill_chunk` |
| `POST /v1/audio/segments` | vad (GigaAM) | Find [speech regions](gigaam.md#speech-regions-and-clips) in `file`. Optional frame probabilities, WAV clips and chunking for transcription |
| `POST /v1/audio/separations` | separation (Demucs) | `file`, optional `stems` or `two_stems`, `pcm16`, `clip_mode`, `split`, `segment`, `overlap` and `shifts`. One WAV per stem. See [Demucs](demucs.md#web-http-and-mcp) |
| `POST /v1/audio/isolations` | isolation (Inworld Voice Isolator) | `file` (multipart, or base64 in a JSON body), `response_format` wav (float32, the default) / wav16 / pcm / json (base64 voice and background), `output` voice / background, `output_sample_rate` (default 48000, 0 the input's), `lookahead_frames`, `window_frames`, `crossfade_frames`, `block_frames`, `cache_frames`, `chunk_seconds`, `overlap_seconds`, `offline_passes`: see [Voice isolation](voice-isolation.md) |
| `POST /v1/images/segment` | segmentation | [SAM 3](sam3.md) accepts `image` and a short `prompt`. Returns per-object masks and boxes, a combined PNG or a transparent cutout |
| `POST /v1/images/world` | Depth Pro or a supplied radial map (requires `media`) | [Export a panorama](hunyuan-world.md#export-a-3d-scene-over-http) as GLB, PLY, an offline viewer or a float32 radial map |
| `POST /v1/images/depth` | depth (Depth Pro 2) | `file` or `image` (multipart, or base64 in a JSON body), `focal_px`, `exif`, `response_format` json (focal length, fields of view, depth range, base64 `png` / `png16`, `depth` with `include_depth`) / png / png16 / f32: see [Depth estimation](depth.md) |
| `POST /v1/videos/depth` | depth (Depth Pro 2) | `file` or `video` (MP4, MOV, Matroska / WebM, AVI), `mode` (buffered / unbuffered), `window`, `overlap`, `focal_px`, `response_format` json (each frame's depth range, `depth` with `include_depth`) / mp4 (the color preview) / f32: see [Depth estimation](depth.md#video) |
| `POST /v1/cua/act` | computer-use ([SkyCUA-27B](skycua.md)) | A JSON `model`, `task` and PNG or JPEG `image` return proposed actions with normalized coordinates, terminal state, route and timing. No actions are executed. |
| `POST /v1/ocr` | ocr (OCRia-nano-1) | the image as `file` or `image` (multipart, or base64 in a JSON body), `response_format` json (the page: `lines` with `text`, `confidence`, `box`, `bbox`, `script`, `words`; `text`, `script`, `upside_down`, `sideways`; with LayoutNet loaded (`layoutnet=1` in the model's options) `layout`: blocks, tables with their cells, Markdown; the default) / text / markdown (LayoutNet's), `structure`, `dpi`, `plain`, `det_long_side`, `det_thresh`, `det_merge`, `adaptive`, `gutter`, `orient`, `rescue`, `junk`, `faint`, `clean`, `bidi`, `layout`, `exif` (photos upright per their EXIF orientation, default on; the page's `exif_orientation`): see [OCR with OCRia-nano-1](ocr-nano.md) |
| `GET /v1/audio/voices?model=ID` | speech models, LFM3-Omni | the model's voices up front (it is loaded first when needed): `data` (`id`, `name`, and `label` / `language` for ZONOS3), `default`, `aliases` (OpenAI's names, which take the default), `accepts_any`; `/v1/models/{id}` also has `voices` once the model is loaded |
| `POST /v1/videos` (also `/v1/videos/generations`), `GET /v1/videos`, `GET /v1/videos/{id}`, `GET /v1/videos/{id}/content`, `POST /v1/videos/{id}/cancel`, `DELETE /v1/videos/{id}` | video (MiniMax-H3, LTX, LongCat, Joi, [MAGI-2-preview](magi2.md#serving-the-preview)) | asynchronous jobs in the shape of OpenAI's videos API: see [below](#video-generation) |

`prompt` on `/v1/completions` and `input` on `/v1/embeddings` accept text, a nonempty array of
token IDs, or a batch of either. Each ID must be an unsigned 32-bit integer in the model's
vocabulary. Completions feed IDs exactly as supplied, so include any desired start token.
`echo` decodes them for display only. Both text and token-ID completions reuse matching
prefixes in memory and on disk. `usage.prompt_tokens_details.cached_tokens` counts reused
tokens once per prompt, even with multiple choices. For streaming, request
`stream_options.include_usage` to see this count in the final usage chunk.

A nonempty `suffix` on `/v1/completions` asks for text between the prompt
and that suffix. For example, with a model trained for infilling, send

```json
{"model":"coder","prompt":"def twice(x):\n    return ","suffix":"\n\nassert twice(3) == 6\n","max_tokens":16,"stop":"\n","temperature":0}
```

The tokenizer must have the Qwen (`<|fim_prefix|>`, `<|fim_suffix|>`,
`<|fim_middle|>`) or StarCoder (`<fim_prefix>`, `<fim_suffix>`, `<fim_middle>`)
added tokens. The server inserts them in that order around literal text.
Supplied prefix IDs pass through unchanged. Each prompt in a batch uses
the same suffix. `echo` includes just the original prefix before the generated
text. Usage includes both inputs and all three markers. An empty suffix
keeps ordinary continuation behavior. Marker support alone does not tell
you how well a model will fill a gap.

To inspect the exact input, send the same text prefix and suffix to
`/v1/tokenize` without chat messages or extra special tokens. Rust callers
can use `Tokenizer::encode_infill` or `Tokenizer::encode_infill_ids`.

Embeddings preserve the input IDs while applying
the model's named prompt, special-token template and truncation. Their `usage.prompt_tokens`
counts the tokens evaluated after those steps, summed across the batch.

Chat and completion requests take integer values for counts and `seed`. With `n` greater than
one, each choice gets a distinct sampler state, including when `seed` is zero.

Spoken replies, image progress and video jobs are described below; in the library they are
`Api::handle` on their paths, in C `oxi_server_handle` (and the direct entry points named in each
section).

### Reusing media

Pass a [temporary file ID](files.md) in a media field. Set `file_mode` to
`reference` for a signed download URL and file ID in place of output
bytes. The [MCP transfer guide](mcp.md#transfer-media-without-putting-bytes-in-the-conversation)
shows the same workflow for a harness.

Janus models that advertise `text` and `image-input` also accept multi-turn
`POST /v1/chat/completions` with user text and images. A single load can
also generate images through `/v1/images/generations`. Janus uses up to
4,096 positions, including 578 per input image. BAGEL can interleave text
and up to eight images within 8,192 positions, and supports thinking.
Both models support streaming. Use plain text responses without tools,
profiles or JSON schemas for these two chat routes.

A model with `speech-to-text` may report a `transcription` object in
`/v1/models` and `/v1/cluster/models`. Its `family` identifies the decoder
even for a public alias. Check `word_timestamps` before requesting words,
`modes` for accepted `transcript_mode` values and `future_context_ms` for
GigaAM streaming lookahead choices. A loaded checkpoint can refine the
catalog information. For example, a GigaAM conversion may contain only the
punctuated head, or a Cohere installation may lack the word aligner.

A speech model advertising `voice-cloning` can take an uploaded
`voice_reference` in `POST /v1/audio/speech`. When `voice_reference_text`
is true in the model listing, supply the matching transcript. For Haru
use `audio.voice_reference` on the chat route.

### Document reranking

This endpoint also supports text embedding models. They compare vectors and can
combine BGE-M3's dense, sparse and token scores. See [Ranking documents](embeddings.md#ranking-documents)
for examples and scoring details.

For a short list of search results, Qwen3-Reranker reads each document together with
the query. The CLI takes one document per line on stdin or a single document with `-p`.

```sh
printf '%s\n' 'Paris is in France.' 'Tokyo is the capital of Japan.' |
  oxinfer --model Qwen/Qwen3-Reranker-0.6B --rerank 'What is the capital of Japan?' --top-n 1

oxinfer serve --model rank=Qwen/Qwen3-Reranker-0.6B
```

Send `POST /v1/rerank` (also `/rerank` or `/v2/rerank`) with a body like this one.

```json
{
  "model": "rank",
  "query": "What is the capital of Japan?",
  "documents": ["Paris is in France.", {"text": "Tokyo is the capital of Japan.", "id": 42}],
  "top_n": 1,
  "return_documents": true
}
```

The first result has `index` 1, the original zero-based position. Each `relevance_score`
is the probability of “yes” among the model's “yes” and “no” answers. Each pair is scored separately. Results are sorted highest first, preserving input order on ties.
`return_documents` adds a `document` object to each result, keeping any metadata.
Only its `text` is scored. `usage.prompt_tokens` counts all pairs, including the template
and documents outside `top_n`. By default all results are returned without documents.

The server accepts 1 to 128 documents. Each full pair must fit `max_length` (default
8192 tokens or the model's context if smaller). An overlong pair fails the request.
Set `instruction` (CLI `--rank-instruction`) to describe a retrieval task other than web
search. For Rust callers, see `Engine::rerank` and `oxinfer::rerank::RerankOptions`.
Use the original model folder with its `modules.json` and tokenizer. The server
identifies a Qwen3 checkpoint with a LogitScore module as `kind=rerank`. Its
`/v1/models` entry advertises `["rerank"]` even before loading. Objects are
scored on their `text` field. If supplied, `rank_fields` must be `["text"]`.

In the local web interface, open **Tools → Rerank**. Pick the model, enter a query
and paste one passage per line. **Top results** limits how many scores are shown.
**Tools → Embed** compares embeddings by cosine similarity and takes an embedding model.

The engine reuses a common token prefix within a request and scores identical pairs
once. It preserves prompt chunk boundaries so that sharing a prefix cannot turn a
prompt pass into a short decode pass with different activation quantization.
Changing the batch shape can still slightly change rounding.

For a plain BF16 output head the engine reads only the “yes” and “no” rows.
For Q8 and symmetric Q4 output heads on the CPU it copies those two rows once per
request, preserving their quantized values and scales. On the 0.6B checkpoint,
the JSON results for 1, 8 and 24 documents matched the full projection byte for
byte in both quantizations.

With BF16 weights, 14 English and Japanese pairs across four queries ranked in the same order
as Transformers in float32. The maximum absolute score difference was under 0.000002
on CPU, 0.0005 on an RTX 5080 and a DGX Spark, and 0.00064 on an M3 Ultra.

To check the scores, ordering and token counts with the same local weights, run
the following after a release build. The first command uses PyTorch and
Transformers 5 on CPU. The second needs only Python and the saved scores.

```sh
python3 tools/rerank_check.py ./Qwen3-Reranker-0.6B --save reference.json
python3 tools/rerank_check.py ./Qwen3-Reranker-0.6B --reference reference.json --device cuda
```

For eight distinct short documents (702 tokens total), the following are median
request times in milliseconds in two runs per version, in alternating order. The
local HTTP server and weights were warm. CPU and RTX shared a busy workstation.

| Device | Separate passes | Shared prefix and two output rows |
|---|---:|---:|
| Threadripper 9970X, 10 threads | 1452, 1657 | 838, 990 |
| RTX 5080 | 147, 145 | 74, 60 |
| DGX Spark | 152, 149 | 115, 113 |

### ZONOS3-Small audio chat

[ZONOS3-Small](zonos.md#http-mcp-and-the-web-ui) shares one checkpoint across chat,
speech, transcription and translation. Use `/v1/chat/completions` for questions about
a recording or for captions. A reply can be spoken with `/v1/audio/speech`.

### Spoken replies (LFM3-Omni, Haru)

`POST /v1/chat/completions` with `"modalities": ["text", "audio"]` answers in speech, in OpenAI's
shape (`audio: {"voice", "format"}`, the reply in `choices[0].message.audio`: `data` the base64
audio, `transcript` its text, `id`, `expires_at`; `content` is null), from two kinds of model:

- **LFM3-Omni** (`LiquidAI/LFM3-Omni-2B`, a chat model): the last user message (text, images,
  `input_audio`) and the system prompt (default "Respond with interleaved text and audio.") get an
  answer in text and speech (`lfm3_omni::Mode::Interleaved`). Earlier turns are not replayed: a
  spoken reply runs on a session of its own and leaves the model's text conversation as it was.
  `temperature`, `top_k`, `seed` and `max_tokens` (slots: text tokens and 80 ms speech frames)
  sample the speech; the voice is the model's own (`audio.voice` takes `female`, `male` or
  OpenAI's names). In the library `Engine::speak_omni`, in C `oxi_engine_speak_omni`.
- **Haru** (`higurashi-ai/Haru-4B`, a speech model): the user's recording (an `input_audio` part
  of the last user message) is played to the model frame by frame, as in a live conversation,
  then silence until it has answered and gone quiet for 2 s (no text and no sound;
  `end_silence_seconds`), at most `max_reply_seconds` (default 12; both extensions); the reply is what it said after the recording. The system prompt is
  its character card, `audio.voice_reference` (an extension: a `data:` or `http(s)://` URL of a
  clip) the voice it speaks with; `temperature`, `top_k`, `top_p` and `seed` sample its text
  stream. In the library `Haru::respond` (`haru::turn`), in C `oxi_haru_respond`.

`audio.format` is `wav` (default) or `pcm16` (16-bit little-endian mono at 24 kHz). With
`"stream": true` (`pcm16` only, as OpenAI) the chunks carry `delta.audio.transcript` as the text
grows and `delta.audio.data` (base64 PCM16, at most a second each). Haru sends audio
as it generates it. LFM3-Omni sends audio once its codec has decoded the reply. Each
audio data chunk and the final chunk carry `delta.audio.sample_rate` in Hz. The final
chunk includes `finish_reason` and, with `stream_options.include_usage`, `usage`.
The stream ends with `data: [DONE]`.

`POST /v1/audio/speech` on LFM3-Omni is its text to speech (`voice` `female`, the default, or
`male`; `instructions` replaces the system prompt "Perform TTS in American English using a
female voice."; `seed`, `temperature`, `top_k`, `repetition_penalty`, `max_tokens`), answered as
WAV or `pcm` once generated. On Haru it is refused (Haru speaks only in answer to a recording).

### Reproducing Stable Diffusion images

For SD 1.x, 2.x and XL, both image endpoints accept `sampler` and
`prompt_syntax`. Set `sampler` to `euler`, `euler_a`, `euler_trailing`,
`euler_a_trailing`, `lcm`, `dpmpp_2m`, `dpmpp_2m_karras`,
`dpmpp_2m_sde_karras`, `unipc`, `ddim` or `kdpm2`. See the
[sampler guide](sd-samplers.md) for aliases and cost. For a base with an LCM-LoRA, use `lcm`
(default four steps and guidance 1). Euler ancestral (`euler_a`) adds noise between steps.
The trailing variants override the model's timestep spacing for adapters
such as SDXL-Lightning. Omitting the field uses the pipeline default.
Choose `plain` (default), `compel` or `compel-truncate` for
[prompt weighting](stable-diffusion.md#prompt-weighting-compel-syntax).

Each result, including each completed streaming event, reports the resolved
`sampler`, `guidance`, `prompt_syntax` and `requested_steps`. For an edit
it also reports `strength` or, on InstructPix2Pix, `image_guidance`.
The latter defaults to 1.5. Values below 1 or text guidance of 1 or lower
disable guidance for instruction edits. Use `requested_steps` for replay
because `steps` counts only the denoising steps that actually ran.

Look for `hires-fix` and `clip-skip` in model capabilities. The `sd` object
gives the sampler list, default side, required size multiple and any CLIP
skip limit. For [two-pass generation](stable-diffusion.md#high-resolution-refinement-on-sd-1x),
send the base dimensions as `size`.

```json
{
  "model": "sd15", "prompt": "a watercolor lighthouse",
  "size": "512x512", "seed": 7, "sampler": "dpmpp_2m_sde_karras",
  "steps": 25, "clip_skip": 2, "hires_fix": true,
  "hires_scale": 1.5, "hires_steps": 36, "hires_strength": 0.5
}
```

The returned `size` is the **final** size. To replay, use `base_width` ×
`base_height` as input `size`, copy `seed_str` into `seed`, and retain
`clip_skip` and all four hires options. Here `requested_steps` is 25,
`hires_denoise_steps` is 18 and `steps` is 43.

SDXL models list `size-conditioning` in `capabilities` on `GET /v1/models`.
For [SDXL framing](stable-diffusion.md#stable-diffusion-xl), send
`"original_size":[1536,2048]`, `"crops_coords_top_left":[0,64]` or
`"target_size":[768,1024]`. Size hints take positive integer pixels in
**height, width** order and default to the output size. Crop offsets use
**top, left** order and default to zero. Use `size` (for example
`"1024x768"`) for actual output dimensions. Multipart edits accept each
pair in a single field such as `-F 'original_size=1536,2048'` or
`-F 'original_size=[1536,2048]'`.

With guidance above 1, `negative_original_size`, `negative_crops_coords_top_left`
and `negative_target_size` each default to the corresponding positive pair.
Each SDXL result reports the effective pairs, including the negative ones
when guidance uses them. Copy those arrays unchanged for replay.

### Per-request Stable Diffusion LoRAs

Register a name for each local adapter on the same model. For example, on
the machine with the files, start the server with

```sh
oxinfer serve --model 'studio=/models/sdxl,lora.ink=/styles/ink.safetensors,lora.light=/styles/light.safetensors,lora_cache=2'
```

`GET /v1/models` lists the registered names in `lora_ids`. A client with
access to the model can use those IDs in `POST /v1/images/generations`
and `POST /v1/images/edits`. For example, send this JSON to generate an image.

```json
{
  "model": "studio",
  "prompt": "A mountain village at dawn",
  "seed": 51,
  "loras": [{"id": "ink", "scale": 0.8}, {"id": "light", "scale": 0.4}]
}
```

For a multipart edit, use one text field such as
`-F 'loras=[{"id":"ink","scale":0.6}]'`. The same mix applies to every
image in a batch. Each result and completed streaming event echoes the
ordered mix with its strengths. Save it with the seed to repeat an image.

* Choose up to eight distinct IDs. Each starts with an ASCII letter or digit
  and can contain letters, digits, dots, dashes and underscores, up to 64
  characters in total. Callers cannot supply adapter paths or URLs.
* A missing scale means 1. Scales from −4 to 4 are accepted. Zero skips
  the adapter. Omit `loras` or send `[]` for the configured base.
* To always apply a style, keep using `lora=/styles/fixed.safetensors:0.8`
  on the model. Fixed adapters apply first and stay active across requests.
* The server keeps one recent mix per loaded model by default. Set
  `lora_cache=0` to release it after each request, or choose a count up to
  16 for frequent switching. Add `lora_cache_mb=512` to also limit the cached
  changed weight matrices to 512 MiB. A larger mix can run once and is then
  released. Budget separately for device copies, scratch memory and the
  active request. The server counts cached matrices in the model’s
  memory estimate at load and after each request. When another load needs space, idle adapter
  caches can be released before unloading a base model.
  See [memory and performance](stable-diffusion.md#switching-loras).
  Reload the model after replacing a registered file.
* To prepare the example mix above when the model loads, append
  `,lora_warm=ink:0.8+light:0.4` to the quoted model specification.
  The first request for that exact ordered mix skips the CPU merge.
  The base stays unchanged and GPU uploads still happen on demand.
  Separate several mixes with `|`, as in `lora_warm=ink:0.8+light:0.4|ink`,
  or repeat the option. All mixes must fit both cache limits. Unregistered
  IDs, zero strengths, duplicate mixes or an incompatible file fail the
  load. Warming follows normal cache eviction. It does not pin the weights.
  Use `--preload` to move the work to server startup.
* By default only the empty prompt can reuse CLIP embeddings across requests.
  Set `clip_cache=0` to disable this or `clip_cache=1` through `16` to retain
  token IDs and embeddings in RAM across callers of this model. The limit
  applies [per text encoder](stable-diffusion.md#repeating-prompts).
* This works with SD 1.x, 2.x, SD-Turbo and SDXL. Other pipelines have
  their own adapter formats. In a cluster, one node must offer the whole
  mix under that model ID. Configure the same IDs consistently across nodes.

### Inline image edits

`POST /v1/images/edits` accepts JSON as well as multipart uploads. In
JSON, supply `image` or `images` with one image or an array. Each entry
can be base64, a base64 data URL, an object with `image_url` containing
a data URL, or a result from `/v1/images/generations` with `b64_json` or
`url`. The optional `mask` accepts one image in the same formats. The
endpoint also accepts a [temporary file ID](files.md). Use multipart for
large files to avoid the base64 overhead. Configured Qwen ControlNet and
FLUX pipelines can take `control_image`, with a mask where required.
See the [control options](mcp.md#transfer-media-without-putting-bytes-in-the-conversation).

```python
# generated is the JSON response from /v1/images/generations.
edited = client.post("/v1/images/edits", json={
    "model": "paint", "image": generated["data"][0],
    "prompt": "Turn the red lighthouse gold. Keep the sea blue.",
    "seed": 87, "n": 2,
})
edited.raise_for_status()
```

### Qwen-Image-2.1 variations

For several variations of a prompt or edit, send one request with `n` between
1 and 10. Qwen-Image-2.1, Turbo and [Omni](qwen-image.md#chatrlabs-omni-v02)
encode the prompt and input images once. Each variation uses the next seed
and its own denoising run. The server releases the shared prefix when the
request ends.

The default `background` is `auto`. As in the CLI, a transparent region
(at least one pixel in a thousand below half opacity) keeps the PNG alpha
channel. Use `transparent` to keep every alpha value or `opaque` for RGB.
The model determines which pixels are transparent.

### Image layers

For a model with `layer-decomposition`, send a single image to
`/v1/images/edits` with `layers` between 1 and 8. Omit the prompt for
automatic captioning. Each entry in `data` holds one transparent PNG,
ordered from back to front. See the
[Qwen-Image-Layered example](qwen-image.md#serve-qwen-image-layered).

### Image result metadata

Each image in `data` and each completed streaming event includes the
actual `size`, `seed`, `steps`, `step_unit`, `model`, `image_index`, batch
size `n` and executing worker's `node` and `node_id`. `elapsed_seconds`
includes model acquisition. `generation_seconds` counts generation on
that worker. Both measure the batch through completion before PNG encoding.

To replay an output, keep the same inputs and options. Use `seed_str`
as the request's `seed` to preserve values larger than JavaScript's safe
integer range. Use `requested_steps` when present, since an edit may run
only part of the schedule. A seedless upscaler reports null. For a
shared batch seed (`batch_seed:true`), replay the entire batch to obtain
the same item. [MCP image IDs](mcp.md#reuse-a-generated-image) let an
agent reuse the PNG without resending the bytes.

### Image progress

`/v1/images/generations` and `/v1/images/edits` (also a `stream` form field) take `"stream": true`
(as OpenAI's `gpt-image` streaming): the answer is then server-sent events, each with `event:`
and a JSON `data` of the same `type`:

- `image_generation.progress` (edits: `image_edit.progress`, an extension) while the request
  waits: `stage` `waiting` (another request uses the model), `downloading` (`file`, `index`,
  `count`, `done`, `total`), `loading`; then one per denoising step: `stage: "generating"`,
  `image_index` of `n`, `step` of `steps` (Janus: one per image token row, `steps` 0), `elapsed`;
- `image_generation.completed` per image, as OpenAI's: `b64_json` (or `url`), `size`,
  `output_format`, `created_at`, `image_index`;
- `error` with OpenAI's error object if it fails after the stream started.

No preview images are made (`partial_images` is accepted and none is sent: a preview would cost
a VAE decode per step). Without `stream` the request and response are unchanged. The client going
away stops SD 1.x, 2.x, XL, FLUX.1, FLUX.2, HunyuanWorld, BAGEL, SD 3, Qwen-Image-2.1 and Janus between steps. The others finish the image first.

Stable Diffusion 3 / 3.5 (a diffusers folder whose `model_index.json` names a
`StableDiffusion3*` class, or an SD 3 GGUF transformer with the `base` option) and
MiniMax-H3-Image are image models of the server: SD 3 generates and edits (image to image,
`strength`, default 0.6; its load options are [SD 3's](sd3.md): `quant`, `text_quant`,
`transformer`, `text_encoder`, `base`, `t5`, `device`, `vae_encoder`); MiniMax-H3-Image generates
from text only, with its own six steps (`steps` and `guidance` are refused) and the text encoder
found as the command line finds it (`OXINFER_H3_TEXT_ENCODER`, the release folder, the caches) or
named with the `text_encoder` option (a folder, a Qwen3-VL-32B GGUF or ComfyUI's single file). Its
model may also be ComfyUI's single-file transformer with the `vae` option (its image VAE file);
`device` (`cpu`: the transformer and VAE decoder stay on the CPU with a GPU there) and
`attention` (`f32`, `split`, `half`) and `inputs` (`half`, `split`) are as for the video model ([video.md](video.md#minimax-h3-image-on-metal)).

### Background media jobs

Set `async` to `true` for any of these operations. The input formats,
model options and permissions are the same as for a synchronous request.

| Endpoint under `/v1/` | Where to find the output in a completed job |
|---|---|
| `images/generations`, `images/edits` | `result.data[]` with seeds and image files |
| `images/segment` | `result.instances[]` for detections, including mask files when requested, or a PNG file in `result` |
| `images/depth`, `videos/depth` | A file in `result`, or measurements with file references for JSON output |
| `images/world` | A GLB, PLY, HTML viewer or radial depth file in `result` |
| `audio/speech` | A file in `result` for one utterance, or `result.data[]` for a batch |
| `audio/languages`, `audio/answers` | Language probabilities or an answer with token usage for each recording |
| `audio/segments` | Speech timestamps in `result.segments`, optional WAVs per region and a file for long probability traces |
| `audio/separations` | Named WAV files in `result.data[]`, each with `stem`, `file_id` and `download_url` |
| `audio/isolations` | A file in `result`, or `result.voice` and `result.background` for JSON output |
| `audio/transcriptions`, `audio/translations`, `ocr` | The transcript, translation or page in `result`, or a file for large documents |

#### Background transcription, translation and OCR

Send the same multipart fields as for a synchronous request, or use a
[temporary file ID](files.md). For example, to receive subtitles and a
completion notification, submit a recording with

```sh
curl -sS "$OXINFER/v1/audio/transcriptions" -H "Authorization: Bearer $OXINFER_KEY" \
  -F model=whisper -F file=@recording.wav -F response_format=srt \
  -F callback_url=https://hooks.example.org/oxinfer/ready
```

GET the returned `status_url` with the same API key. JSON is available
directly in `result`, including arrays for batches. Plain text, Markdown,
SRT and WebVTT appear in `result.text` with `result.response_format`.
If the encoded result exceeds 512 KiB, `result` contains a `file_id`
and a signed `download_url` for the original response bytes instead.

#### Background image generation and editing

Add `"async": true` to `POST /v1/images/generations` or
`POST /v1/images/edits` (or `async=true` in a multipart form). The
server returns HTTP 202 with a job ID, the original `endpoint` and a
relative `status_url`. You
can disconnect immediately. Use the same server and API key to poll
the URL or ask for a [callback](#https-job-callbacks).

```sh
curl -sS "$OXINFER/v1/images/generations" -H "Authorization: Bearer $OXINFER_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"paint","prompt":"A snowy forest","n":2,"async":true}'
```

* `GET /v1/jobs` returns your most recent media jobs on this server, newest
  first. Filter with `endpoint` (e.g. `/v1/images/world`), `model` (exact
  submitted ID), `status` or `callback_status`. For example,
  `/v1/jobs?status=completed&callback_status=failed` finds results ready
  to collect after a missed notification. Set `limit` to 1–64 (default 64).
  If `has_more` is true, pass `last_id` as `after` for the next page of
  `data`. Restart from the newest page if the cursor expires (HTTP 404).
  Entries omit outputs, signed URLs and error details. Use the returned
  job ID to reconnect after a reload.
* `GET /v1/jobs/{id}` reports `queued`, `in_progress`, `completed`,
  `failed` or `cancelled`, with `stage`, `step` and `steps` when available.
  `elapsed_ms` includes time in the queue and stops at the terminal state.
  `completed_at` is its Unix timestamp in seconds, including for failed
  and cancelled jobs. Callback delivery time is separate.
  Completed jobs return the usual reference response under `result`.
  Each output file has a [temporary file ID](files.md) and a signed
  `download_url`. Poll again for fresh URLs while the
  files exist. Keep signed URLs private. A failure has an `error`.
* `POST /v1/jobs/{id}/cancel` requests cancellation. Check the terminal
  status since a job can finish while cancellation is in flight. A pending
  stop is marked with `cancel_requested: true`.
* `DELETE /v1/jobs/{id}` forgets the finished job. Delete individual
  files through `/v1/files/{file_id}` to free their space early.

Jobs require access to temporary files and use `file_mode: reference`
automatically. Omit `stream` and `stream_format: sse`. Leave `background` for the image's
transparency setting. The gateway accepts up to eight active media
jobs, four per owner. It keeps up to 64 records in memory, expiring
finished jobs after 30 minutes or on restart. The Responses store
is independent. Even if another node runs the model, poll the gateway
where you submitted the job.

### HTTPS job callbacks

Add `callback_url` to a [background media job](#background-media-jobs)
(this also implies `async: true`), a video job (`POST /v1/videos` or
`/v1/videos/generations`, JSON or multipart) or to a [background
Response](#background-responses) (`POST /v1/responses` with
`"background": true`). The normal job ID comes back immediately. The
worker sends one HTTPS POST when the job reaches a terminal state. Keep
the ID so you can also check the result if your receiver is offline.

```sh
curl -sS "$OXINFER/v1/videos" -H "Authorization: Bearer $OXINFER_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"h3","prompt":"Snow falling on a forest","seconds":5,
       "callback_url":"https://hooks.example.org/oxinfer/ready"}'
```

The receiver gets `Content-Type: application/json`. A successful video
includes a path for downloading the clip.

```json
{
  "event": "video.completed",
  "id": "video_...",
  "object": "video",
  "status": "completed",
  "created_at": 1798848000,
  "status_url": "/v1/videos/video_...",
  "content_url": "/v1/videos/video_.../content"
}
```

`object` is `job` for background media jobs, `video` for video jobs or `response` for
Responses. Terminal states are `completed`,
`failed` and `cancelled`. A Response can also be `incomplete`, for
example at its token limit. `created_at` is the event time in Unix seconds.
The event contains no prompt, generated content, error details or API
credentials. Resolve paths against your original oxinfer server and use
the submitting key to GET the job or its content. A deleted job may
already be gone. In a cluster the video worker sends the video event. The
accepting gateway sends background media events even for a remote worker. Enable
the receiver on each eligible worker and use the gateway for retrieval.

When a callback was requested, the job's HTTP response includes
`callback_status`. It starts as `pending`. Check the job again after
completion to see `delivered` for an HTTP 2xx acknowledgement or
`failed` for a delivery error. Neither outcome changes the job's own
status. The receiver URL and its reply stay out of job history.

For authenticated events, supply a separate random `callback_secret` of
16–256 UTF-8 bytes in the same submission over a secure connection.
Use a dedicated secret for this purpose. The header
`X-Oxinfer-Signature: sha256=…` contains the hexadecimal HMAC-SHA256
of the **exact request body bytes** with that secret. Compare it in
constant time, check the timestamp and deduplicate by job ID. For an
unsigned callback, verify the status on oxinfer before acting.

This Python example checks a signed notification at a receiver. Pass the
raw POST body as bytes and load the shared secret from the receiver's
environment. Acknowledge accepted events promptly, including duplicates.

```python
import hmac
import json
import os
import time

def verify_event(body, headers):
    secret = os.environ["OXINFER_WEBHOOK_SECRET"].encode("utf-8")
    expected = "sha256=" + hmac.digest(secret, body, "sha256").hex()
    if not hmac.compare_digest(headers.get("X-Oxinfer-Signature", ""), expected):
        raise ValueError("Invalid signature")
    event = json.loads(body)
    if abs(time.time() - event["created_at"]) > 300:
        raise ValueError("Event outside the five-minute window")
    return event
```

The five-minute window is an example. Adjust it for clock skew and
delivery delays. Match the event ID to a job you submitted and fetch
the result from your configured server. If you missed a callback,
poll that job directly. For media jobs you can also check

```sh
curl -sS "$OXINFER/v1/jobs?status=completed&callback_status=failed" \
  -H "Authorization: Bearer $OXINFER_KEY"
```

Use an ASCII HTTPS URL up to 2,048 bytes with no credentials or fragment.
By default only public destinations are eligible. The worker checks
the actual address at delivery, verifies the TLS certificate against
public roots, and never follows redirects. Operators can restrict the
server to exact origins with, for example,
`OXINFER_CALLBACK_ORIGINS=https://hooks.example.org,https://jobs.lan:8443`.
An explicit origin can resolve to a private address and still needs a
trusted certificate. An empty list disables callbacks. Any caller
permitted to submit a job can request callbacks to those origins.

Return a 2xx status promptly. An informational status such as 103 does
not acknowledge delivery. If the first TCP connection fails, the sender
can try a second permitted address for the same host, preferring the
other IP family. Delivery is best effort with a single HTTPS POST, no
persistent queue and no retries after connection. It never changes the
job outcome. Each server accepts up to 128 pending callbacks, including
jobs still running. When full, a submission requesting a callback returns
HTTP 429 before starting the job. Jobs without callbacks remain available.

### Video generation

The [cluster](cluster.md#temporary-files-between-members) can send a
video request to a member with the model. Use the returned job ID and
the same key to follow events, cancel, fetch a variant or delete the
job through any reachable member. The listing on the submitting gateway
includes up to 32 recently forwarded jobs from workers it can reach.
To get a reusable file, add `file_mode=reference` to the content query.

[MAGI-2-preview](magi2.md#serving-the-preview) takes a prompt and optionally
a single `first_frame` or multiple image `references`. Its defaults are
896×512, 10 seconds, 100 steps and seed 42. Set `refine` to a target
size such as `1920x1088` and use `refiner_steps` for the second pass.

The same jobs support [LongCat avatars](longcat-avatar.md#serving-a-talking-avatar)
with a required prompt and speech recording, and [Joi](joi.md) with a required portrait
and optional speech or motion instructions. See their guides for model-specific fields.

MiniMax-H3 (a release folder, or a single-file transformer with the `vae` option) is a `video`
model: `/v1/videos` follows OpenAI's videos API (Sora's) with asynchronous jobs, as a generation
takes minutes to hours.

H3, H3-Image and LTX initialize the accelerator on first load, including on a
video-only server. The default `device=auto` uses the process backend. A named
backend (`cuda`, `metal` or `vulkan`) must be available and agree with any
accelerator already selected by the process. Individual operations can still
run on the CPU when a backend lacks a kernel. Use `device=cpu` to keep the
pipeline on the host while other aliases use the accelerator.

To offer a faster H3 preview, list another alias with
`vae=/path/to/taeh3.safetensors`. See [saved clips and TAEH3](video.md#preview-or-re-render-a-saved-clip)
for the quality tradeoff and the weights needed for visual references.

For repeated jobs, each loaded H3, H3-Image or LTX alias keeps the last prompt
encoding in memory (up to 32 MiB). H3 video also keeps up to 32 MiB of encoded
keyframes or references independently. Reusing the same inputs with a different
seed or sampling schedule skips the corresponding encoders. A different prompt,
negative or still caption, or changed input pixels or audio causes a fresh
encoding as needed. Sampling and rendering always run again.

These entries are shared across requests to the alias, including requests using
different API keys. They contain derived tensors and input digests and are never
written to disk. Unload the model to clear them or set `conditioning_cache=off`
on the alias to disable reuse. For example, `--model 'h3=./MiniMax-H3,conditioning_cache=off'`.
LongCat Avatar has its own [`avatar_cache` option](longcat-avatar.md).

```sh
curl -s localhost:8080/v1/videos -H 'Content-Type: application/json' \
  -d '{"model": "h3", "prompt": "A red fox trots across a snowy clearing ...", "seconds": "5", "size": "448x256"}'
# {"id": "video_...", "object": "video", "status": "queued", "progress": 0, ...}
curl -s localhost:8080/v1/videos/video_...                     # status, progress, stage, step / steps
curl -s localhost:8080/v1/videos/video_.../events              # the same as server-sent events until it ends
curl -s localhost:8080/v1/videos/video_.../content -o fox.mp4  # once "completed"
curl -s 'localhost:8080/v1/videos/video_.../content?variant=audio' -o fox.wav
curl -s -X POST localhost:8080/v1/videos/video_.../cancel
curl -s -X DELETE localhost:8080/v1/videos/video_...
# first / last frame (multipart, OpenAI's input_reference is the first frame)
curl -s localhost:8080/v1/videos -F model=h3 -F prompt="..." -F input_reference=@first.png -F last_frame=@last.png
```

| Field | |
|---|---|
| `model`, `prompt` | required |
| `seconds` | a number or a string (OpenAI's); frames at 24 fps, rounded up to `17 n + 5` (default 124: 5.2 s). `frames` sets the count directly |
| `size` | `WxH`, multiples of 32 (default: 16:9 at a 768 short edge, or the first frame's aspect ratio) |
| `steps`, `seed` | points of the sigma grid (default 50, or a turbo LoRA's); the noise seed (default random) |
| `input_reference` / `first_frame`, `last_frame` | images: first / last frame to video (`fl2va`) |
| `references` | images, audio clips and videos, in the order the prompt names them (ref2va: a model whose folder is the release's `Ref2VA/`); `ref_image_edge` the short edge image references are encoded at |
| `response_format` | the video file: `mp4` (H.264 + AAC, the default), `webm` (VP9 + Opus) or `avi` (Motion JPEG + PCM) |

The worker resolves the seed when it accepts a job. The creation response, status,
events and job list include `node`, `node_id`, `seed` and its exact decimal spelling
`seed_str`. Pass `seed_str` back as the `seed` string to preserve all 64 bits, even
in clients using JavaScript numbers. Joi chooses settings externally and reports
a null seed. Keep the same model, inputs and settings for replay. `requested_steps`
is the caller’s optional value. The progress counter `steps` can differ, for
example when a grid of 50 points gives 49 denoising steps.

In JSON the media can be [file IDs](files.md), `data:` or `http(s)://` URLs (`input_reference` may be OpenAI's
`{"image_url": ...}`); in a multipart body files (`references[]` repeated) or URL fields. The
`video` object has OpenAI's fields (`id`, `object`, `model`, `status` `queued` / `in_progress` /
`completed` / `failed`, and `cancelled` here, `progress` 0 to 100, `created_at`, `completed_at`,
`expires_at`, `size`, `seconds`, `prompt`, `error`) and some of its own: `stage` (`queued`,
`waiting`, `downloading` with `download`, `loading`, `generating`, `decoding`, `encoding`),
`step` / `steps`, `frames`, `fps`, `has_audio`, `elapsed`, `variants` (the byte size of each
file). Jobs run one at a time per model (others wait, `stage: "waiting"`); cancelling stops
the job between two denoising steps, or before the model loads. `content?variant=` is `video`
(by default MP4, as OpenAI's: H.264 and the stereo 32 kHz soundtrack as AAC-LC, encoded by
oxideav; the request's `response_format` picks `webm`, VP9 and Opus at 48 kHz in WebM, or `avi`,
Motion JPEG and 16-bit PCM; built without `media` there is no video file), `audio` (WAV) or
`thumbnail` (the first frame as PNG). Finished
jobs keep their files in memory for an hour (`expires_at`); the server keeps the last 32 jobs.

The model's options: `text_encoder`, `transformer`, `vae`, `audio_vae` (parts replacing the
folder's: paths, `org/name/file.safetensors` or repo ids), `quant` (the text encoder's: `bf16` or
`q8`), `lora` (`FILE[:SCALE]`, repeatable; a turbo LoRA sets the step count and the shifts),
`shift`, `audio_shift`, `corrector` (Sulphur-3's) and its `corrector_*` settings, `device`
(`cpu`: the transformer, its VAE decoder and the corrector stay on the CPU with a GPU there) and
`attention` (the Metal transformer's attention operands: `f32`, the default, `split` or `half`)
and `inputs` (its projections' inputs: `half`, the default, or `split`: hi + lo half pairs, the
default with a LoRA, [video.md](video.md#on-metal)). In the library the pipeline is `minimax_h3::video::VideoPipeline`
(`VideoParams::cancel` stops it), the files `minimax_h3::encode`; in C `oxi_video_load`,
`oxi_video_generate` and `oxi_video_free`.

### Tokenization

`POST /tokenize` (also `/v1/tokenize`) returns token IDs for the requested
chat model. It can load that model. It uses the tokenizer shared by its
sessions, without checking out a generation session or starting a turn.

```sh
curl http://127.0.0.1:8080/tokenize -H 'Content-Type: application/json' \
  -d '{"model":"chat","prompt":"hello","return_token_strs":true}'
curl http://127.0.0.1:8080/v1/tokenize -H 'Content-Type: application/json' \
  -d '{"model":"chat","messages":[{"role":"user","content":"hello"}],"enable_thinking":false}'
```

The fields `tokens`, `count` and `max_model_len` give the IDs, their count
and the model's context length (`null` when unknown). The optional
`token_strs` are vocabulary spellings. A single ID may hold only part
of a UTF-8 character.

Set `count_only: true` to return just `count` and `max_model_len` for
a context check. This works for raw prompts and chat messages. Omit
`return_token_strs` when using this option. MCP clients can do the same
with `oxinfer_tokenize`.

- For raw text use `prompt` or `content`. By default the tokenizer
  recognizes added tokens in the input and adds no special tokens.
  Set `add_special_tokens` (also `add_special`) to true to enable its
  post-processor's special tokens. Set `parse_special` to false for
  literal text without added-token matching. These modes are exclusive.
- For a chat prompt pass the same text `messages`, tools, thinking and
  formatting options as for `/v1/chat/completions`. The model's chat
  template supplies the generation prompt. Media and custom templates
  are unsupported. Tokenization can use a conversation's existing date
  and leaves the cluster's routing decision unchanged.

`POST /detokenize` (also `/v1/detokenize`) accepts a model and a flat
integer array in `tokens`. It decodes the sequence as a whole and
returns the string as both `prompt` and `content`. Unknown IDs give a
400 error. Set `skip_special_tokens` to true to omit special tokens.

```sh
curl http://127.0.0.1:8080/detokenize -H 'Content-Type: application/json' \
  -d '{"model":"chat","tokens":[42,123]}'
```

Both directions accept up to 1,048,576 IDs. Returned vocabulary
spellings, spellings submitted for decoding and decoded text each
have an 8 MiB limit.

### Responses API

Send `POST /v1/responses` to a chat model. The input can be a string or an
ordered list of messages, reasoning, function calls and their results.
Messages accept plain text or content parts such as `input_text` and
`input_image` on vision models. Use `instructions` for a system message.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
history = [{"role": "user", "content": "What is the capital of France?"}]
request = dict(model="qwen", input=history, instructions="Answer briefly.")
print(client.responses.input_tokens.count(**request).input_tokens)
reply = client.responses.create(**request, store=False, max_output_tokens=80)
print(reply.output_text)

history.extend(reply.output)
history.append({"role": "user", "content": "And of Spain?"})
with client.responses.stream(**request, store=False) as stream:
    for event in stream:
        if event.type == "response.output_text.delta":
            print(event.delta, end="", flush=True)
```

The endpoint is stateless by default. Keep the input and append the
previous output items to continue a conversation. Repeating `instructions`
keeps the same system prompt. The usual prompt cache, conversation dates
and cluster routing apply. An optional [in-memory store](#stored-responses)
lets a client send a response ID or run a [background job](#background-responses).
Stored prompt templates, item references and server-managed conversation objects
are unavailable.

- For tools, use `{"type":"function","name":"lookup","parameters":{...}}`.
  Append the returned `function_call` items, then a `function_call_output`
  for each with its original `call_id` and the tool's `output`. The client
  executes the functions. Hosted tools are unavailable. Set
  `parallel_tool_calls=false` to return at most one call.
- `text.format` accepts `text`, `json_object` and `json_schema` with the
  [same schema limits](#structured-outputs-forced-tool-calls-and-log-probabilities)
  as chat completions. `reasoning.effort` uses the model's chat settings.
  Reasoning text, when present, is a separate output item. Use
  `include=["message.output_text.logprobs"]` or `top_logprobs` for token scores.
- With `stream=true`, [server-sent events](https://developers.openai.com/api/docs/guides/streaming-responses)
  carry increasing sequence numbers and stable item IDs. Text arrives in
  deltas. Once the model has finished a function call, its arguments arrive
  in one delta. The last event carries the response and usage. Check for
  `response.incomplete` when generation reached `max_output_tokens`, or
  `response.failed` if generation failed.
- `POST /v1/responses/input_tokens` renders the same prompt as generation
  and returns `{"object":"response.input_tokens","input_tokens":N}`.
  It does not take a generation session. [MiniCPM-o](minicpmo.md) can
  count its images, sampled video frames and audio without running either
  tower. When the exact number of soft
  tokens requires a media encoder, this endpoint returns HTTP 400.

#### Stored responses

Start the server with `--response-store-mb 64` to allow up to 64 MiB of
serialized Responses inputs and replies in memory. The default is zero.
On an enabled server each request still defaults to `store=False`. Set
`store=True` for each response you want to retrieve or continue by ID.

```python
first = client.responses.create(model="qwen", input="Name a planet.", store=True)
followup = dict(model="qwen", previous_response_id=first.id, input="How many moons does it have?")
print(client.responses.input_tokens.count(**followup).input_tokens)
with client.responses.stream(**followup, store=True) as stream:
    reply = stream.get_final_response()
print(client.responses.retrieve(reply.id).output_text)
for item in client.responses.input_items.list(reply.id, order="asc"):
    print(item.id, item.type)
client.responses.delete(first.id)
client.responses.delete(reply.id)
```

- The new input follows the stored input and all output items, including
  reasoning and function calls. Supply the matching `function_call_output`
  items to continue a tool turn. Repeat any `instructions` or tools you want
  to use. Only the new request supplies those settings. Counting never stores
  a response. The expanded request must fit `--max-body-mb`.
- `GET /v1/responses/ID` returns the response. `DELETE /v1/responses/ID`
  removes it. Each stored reply owns its full history, so deleting a parent
  leaves its children intact. The oldest finished replies go first when the byte
  limit or 4,096 entries would be exceeded. If one entry exceeds the limit,
  generation returns HTTP 413 or a streamed `response.failed`. A restart
  clears the store. The [prompt cache](sessions.md) is independent.
- `GET /v1/responses/ID/input_items` lists the input in reverse chronological
  order. It includes the earlier turns used for continuation, without
  `instructions` or the current reply. Use `order=asc` for chronological
  order, `limit=1` through `100` (default 20), and `after=ITEM_ID` to start
  after an item in that order. The SDK iterator follows pages automatically.
- Use the same server and bearer key throughout. Clients sharing a key
  share access to its IDs. Keyless access requires a direct local client.
  Unknown, deleted and other callers' IDs return HTTP 404. Requests with
  `store=true` or `previous_response_id` run on the addressed server.
  For a peer-only model, connect directly to its server or use explicit
  history. Forwarded requests cannot use the store.

#### Background responses

Use an optional [HTTPS callback](#https-job-callbacks) to get a notification
when a job finishes.

With [response storage](#stored-responses) enabled, send
`"background": true` to `POST /v1/responses`. This implies `store: true`.
Keep the returned ID and poll `GET /v1/responses/ID` on the same server
with the same key. The initial response has status `queued`. The server
reports `in_progress` during generation. Both `completed` and `incomplete`
results can be continued with `previous_response_id`.

```python
import time

job = client.responses.create(
    model="qwen", input="Explain how tides work.", background=True,
)
while job.status in ("queued", "in_progress"):
    time.sleep(1)
    job = client.responses.retrieve(job.id)
if job.status in ("completed", "incomplete"):
    print(job.output_text)
else:
    print(job.status, job.error)
```

- `client.responses.cancel(job.id)` sends `POST /v1/responses/ID/cancel`.
  Repeating it returns the terminal response, including its result if
  generation finished first. Deleting an active job also stops it.
- Disconnecting after submission leaves the job running. Background
  mode rejects `stream: true` and `store: false`. The normal local
  model queue, session limits and user key download restrictions apply.
- A server admits at most 16 background workers. Active jobs reserve
  their input, the response envelope and 1 KiB for a failure report.
  If active jobs exhaust the budget, new writes return HTTP 429.
  A result that outgrows the budget leaves a `failed` job with an
  error. Cancelled, failed and running jobs cannot serve as parents.

### Anthropic Messages API

`POST /v1/messages` answers Anthropic's Messages API over the same chat models, so that clients
written for it work against a local model, Claude Code among them:

```sh
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080     # the server, without /v1
export ANTHROPIC_AUTH_TOKEN=oxinfer                  # the API key, or anything without one
export ANTHROPIC_MODEL=qwen ANTHROPIC_SMALL_FAST_MODEL=qwen ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen
claude
curl -s localhost:8080/v1/messages -H 'Content-Type: application/json' -H 'anthropic-version: 2023-06-01' \
  -d '{"model": "qwen", "max_tokens": 256, "messages": [{"role": "user", "content": "Hi"}]}'
```

The request is the chat request it means (`anthropic_to_openai` in `src/server/openai.rs`):
`system` (a string or text blocks) as the system prompt; `text`, `image` (base64 or URL sources)
and plain-text `document` blocks; `tool_use` blocks of assistant turns as tool calls and
`tool_result` blocks (`is_error` prefixes the text with `Error:`) as tool results, with their
`image` blocks (DeepSeek V4.1: the blocks in their order; other vision models: in a user
message after the results, see [Images from clients](#images-from-clients)); `tools`
(`name`, `description`, `input_schema`; Anthropic's server tools such as web search are left
out) and `tool_choice` (`auto`, `any`, `tool`, `none`); `thinking` (`enabled` or `adaptive`:
thinking on, `disabled`: off, absent: the model's default); `max_tokens` (required, as with
Anthropic), `temperature`, `top_p`, `top_k`, `stop_sequences`.

For structured replies, supply `output_config.format` with
`type: "json_schema"` and a `schema` object. The same schema applies to
streamed and ordinary replies and appears in the token count for models
that include it in the prompt. The beta spelling `output_format` is also
accepted. Supply only one format per request, including the
`response_format` extension. The [supported keywords](#structured-outputs-forced-tool-calls-and-log-probabilities)
are the same as for Chat Completions.

```python
from anthropic import Anthropic
from pydantic import BaseModel

class Book(BaseModel):
    title: str
    year: int

client = Anthropic(base_url="http://127.0.0.1:8080", api_key="local")
reply = client.messages.parse(
    model="qwen", max_tokens=128, output_format=Book,
    messages=[{"role": "user", "content": "Extract the book from 'Emma was published in 1815.'"}],
)
print(reply.parsed_output)
```

`output_config.effort` accepts `low`, `medium`, `high`, `xhigh` and
`max` and uses the chat model's `reasoning_effort` mapping. An explicit
`thinking` setting takes precedence for enabling or disabling reasoning.

Consecutive messages of one role
are one turn, as with Anthropic. Extensions for DeepSeek V4 / V4.1, passed on to the chat
request as they are: messages of role `latest_reminder`, a message's `task`, `drop_thinking`
(and the Nemotron-H templates' name for it, `truncate_history_thinking`)
and `response_format` (see the chat endpoint above), and `return_token_ids` (below). `cache_control` marks (on any block, the system prompt or the
tools), `metadata`, the `anthropic-beta` and `anthropic-version` headers and the `?beta=true`
query are accepted and ignored (the server's own cache reuse applies). The reply has
`thinking`, `text` and `tool_use` content blocks, `stop_reason` `end_turn`, `max_tokens`,
`stop_sequence` (with `stop_sequence` set) or `tool_use`, and `usage` (`input_tokens`,
`cache_read_input_tokens`, `output_tokens`). With `"stream": true` it is Anthropic's event
stream: `message_start`, `content_block_start` / `content_block_delta` (`thinking_delta` and a
closing `signature_delta`, `text_delta`, and `input_json_delta` with a tool call's whole input) /
`content_block_stop`, `message_delta`, `message_stop`, and `ping` events while the model loads or
reads the prompt. `message_start` carries the prompt's `input_tokens` and
`cache_read_input_tokens`, as Anthropic's does (clients read the prompt's size there): it goes
out once the prompt is rendered and matched against the cache, before it is read (the pings of a
model that loads come before it); until December 2026 it said 0 and only `message_delta` had the
counts. Errors have Anthropic's shape (`{"type": "error", "error": {"type",
"message"}}`), a missing key or a malformed body included. The key may come as `x-api-key` as
well as `Authorization: Bearer`.

`"return_token_ids": true` (an extension of both chat APIs, vLLM's name) adds to a response
that is not streamed the tokens the model was fed and wrote: `prompt_token_ids`, the rendered
conversation as the model read it (the part the cache held included, so as many as
`prompt_tokens`; an image's positions hold its placeholder token), and the reply's `token_ids`
(in each choice of `/v1/chat/completions`, at the top level of `/v1/messages`). It shows what a
request became: `tests/server.rs` (`deepseek41_tool_results_with_images`) reads there that a
tool result's text and image stand in the order they were sent, through both APIs.

### Images from clients

What coding agents and SDKs send for a pasted or attached picture, on both chat APIs
(`tests/server.rs`, `client_image_shapes`: each of these gives the same prompt and reply as
`image_url` on a tiny vision model):

| Part | From |
|------|------|
| `{"type": "image_url", "image_url": {"url": ..., "detail": ...}}`, or `"image_url": "URL"` | OpenAI's Chat Completions; opencode and every `@ai-sdk/openai-compatible` client (`detail` is read and ignored) |
| `{"type": "input_image", "image_url": "URL"}` | OpenAI's Responses API parts |
| `{"type": "image", "source": {"type": "base64" \| "url", ...}}` | Anthropic's block, also inside a chat completions message |
| `{"type": "image", "image": "URL"}` | the AI SDK's own part |
| `{"type": "file", "file": {"filename", "file_data": "data:image/png;base64,..."}}`, `{"type": "input_file", "file_data" \| "file_url", "filename"}`, `{"type": "file", "mediaType", "data" \| "url"}` | file parts: an image, audio or video file is that attachment, a `text/*` file is its text; a PDF or another document is refused with its name and type (400), a `file_id` can refer to a [temporary upload](files.md) |

- **An image in a tool result** (an agent's file reader on a picture: Claude Code's
  `tool_result` block with an `image`, an OpenAI `tool` message whose content has an image
  part): DeepSeek V4.1 reads it inside the result. For every other vision model the server moves it into a user
  message after the round's results (`Attached media from the result of tool NAME:` and the
  picture; the result keeps its text, or says `(the result is attached below)` when the
  picture was all of it), which is what opencode does on its side for OpenAI-compatible
  servers. Before, this request was refused (`attachments go in user messages`): Claude Code
  reading an image file failed.
- **A model without image input** answers a request that holds an image with 400,
  `image_input_unsupported`, naming the model and the reason: `model "llama" takes no image
  input: this model is text only (its family has no image, audio or video input here). Send
  the request without images, or to a vision model`; for a GGUF model without its projector:
  `... no Qwen mmproj file beside it; set the mmproj option`. A streamed request gets the 400
  too once the model has been loaded; when the request itself loads the model, the stream has
  started and the error is its `error` event.
- **Size.** Clients send a conversation's images again with every request (opencode scales a
  picture down to 2000 x 2000 pixels and 5 MB of base64 first; a 1500 x 1400 screenshot of
  noise came as a 3.9 MB JPEG, 2068 tokens for Qwen4). A body over `--max-body-mb` (default
  64, it was 16: three or four large screenshots) is answered 413, `request_too_large`, with
  both sizes; before, the connection was closed while the client was still sending, which
  clients report as a network error. The listener still closes the connection for a body more
  than 32 MB over the limit.
- **opencode sends images only to a model declared with them**: `"image"` in the entry's
  `modalities.input` (`attachment` alone is not enough, opencode 1.19.6). To any other model
  it sends, in place of the picture, the text `ERROR: Cannot read "shot.png" (this model does
  not support image input). Inform the user.`, and the model answers that it cannot see
  images: nothing of this reaches the server as an error. See [opencode](#opencode).

Thinking blocks carry a `signature`: an HMAC-SHA256 of the thinking text under the server's key
(`--thinking-key KEY`, key `thinking_key`; by default a random key per start). Clients such as
Claude Code send the blocks back in later turns, interleaved with `tool_use` and `tool_result`
turns; a block whose signature verifies is accepted, and its reasoning counts in
`count_tokens` within the current tool loop (the model's own record of the conversation holds
it, so it is not fed again; DeepSeek V4 / V4.1 write it in the prompt where their encoder
keeps a past reply's reasoning: after the last user message, and everywhere with tools). A
block that does not verify (edited, from another server, or from
before a restart with a random key) and `redacted_thinking` blocks are dropped without an error:
nothing a client sends as thinking reaches the model. Servers that share a key accept each
other's blocks, and a set key keeps them valid across restarts.
`/v1/messages/count_tokens` counts the rendered text prompt, including the
system prompt, tool definitions, role markers and the [conversation date](sessions.md)
known to the model's pool. It can load a model but does not wait for a
generation session. DeepSeek V4.1 counts image positions from the image
size and tower geometry. MiniCPM-o counts its overview, detail crops,
sampled video frames and audio placeholders. Both skip the media encoders.
Other attachments use an estimate. The API does not support server tools, PDF
documents, Batches or persistent Files storage. In the library it is `Api::handle`
on that path, in C `oxi_server_handle`.

### Progress before the first token

A streamed chat or completion (`"stream": true`) says what it is waiting for, so that a client is
not left without a byte while a model downloads or a long prompt is read on a slow device:

```
: loading qwen
: downloading qwen: model.safetensors 42% (735.0 MB of 1.75 GB)
: waiting: qwen is busy with another request
: reading the prompt: 512 of 1219 tokens
data: {"id":"chatcmpl-...","object":"chat.completion.chunk", ...}
```

These are SSE comment lines: every SSE client skips them (the `openai` clients included), and
they keep the connection from timing out. At most one a second per stage, plus the one that
completes a download or a prompt; small files (configuration, tokenizer) are not reported. With
`"stream_options": {"progress": true}` (an extension) they are events with a JSON body instead,
for clients that want to show them:

```
event: progress
data: {"object":"progress","model":"qwen","stage":"downloading","file":"model.safetensors","index":1,"count":1,"done":735000000,"total":1750000000}
```

`stage` is `waiting`, `downloading` (`file`, `index` of `count` files, `done` of `total` bytes),
`loading` or `prompt` (`done` of `total` tokens, per prefill chunk). A client that closes the
connection during a download cancels it (the partial file is kept and resumed by the next
request). Requests that are not streamed, and the other endpoints, are unchanged.

Errors have OpenAI's shape (`{"error": {"message", "type", "param", "code"}}`) and status codes:
400 for a bad request (also a model of the wrong kind for the endpoint), 401 without a valid API key
(`invalid_api_key`), 403 for what a [user key](#api-keys) may not do (`forbidden_for_user_key`),
404 for an unknown model (`model_not_found`), a model a user key cannot use
(`model_not_available`) or an unknown endpoint, 405, 413 over the body limit, 500 when
loading or running fails, 507 when a model named on request does not fit on the disk or in memory. The paths also work without `/v1`.

The kind of each model (chat, rerank, embedding, image, transcription, speech, video, isolation, separation, vad, depth, segmentation, ocr) comes from its files
(fetching only the small configuration files of a repo id that is not in the cache yet), or the
`kind` option. Models load on their first request, or all at start with `--preload`. A chat
model runs up to `--parallel` requests at once (default 4, see [Concurrent
requests](#concurrent-requests)); other models run one request at a time, the others waiting for
it. When a model to load would not fit in the
memory budget (`--memory-gb`, default 80% of RAM; each model counts the size of its weight files,
scaled for `quant`, or its `memory_gb` option; a streamed GGUF in parts what it keeps in
memory) next to the loaded ones, the least recently used
idle models are unloaded first; so are those that took GPU memory when a chat model to load
would not fit in the GPU's free memory, and any idle model while the system has less memory
available than its reserve (20% of RAM, at most 2 GB; other programs' demand counts). Models
unused for `--idle-unload` minutes (default 30, `0` never; `idle_unload_min`) are unloaded too.
With `--idle-shutdown MIN` (`idle_shutdown_min`, default never) the server exits once it has
been idle that long: no model loaded or loading, no model request in flight, no download, load
or video job, counted from the start or from the moment the last of these ended (usually the last
model's unload, so `--idle-unload 10 --idle-shutdown 5` exits 15 minutes after the last request).
Requests that use no model (`/v1/models`, the status page the GUI polls) do not keep it up.
Through the C API, `oxi_server_wait` returns when it stops.
A model that a request is using is never unloaded for another, and a model is not loaded
beside models in use beyond a limit: `--memory-gb` when it was given, else the machine's memory
less its reserve. The load is then refused with a 507 (`insufficient_memory`) that names the
models in use; in a [cluster](cluster.md#where-a-model-goes) the request goes to another
machine. (Until 0.0.28 it was loaded all the same, whatever the machine had left. A model
that is alone larger than the limit still loads, as before.)
A request that makes no progress for long (no prompt token read, no token, no step: 180 s
before the first token, 120 s between two, by default) is marked `stalled` in the status and
logged once with what it waits on; it is not ended, and `GET /v1/debug/threads` (an admin's)
lists what each request and each thread of the server is doing
([cluster.md](cluster.md#a-member-that-takes-a-request-and-produces-nothing)).
A chat request that extends the previous conversation of a model
(the same messages, the reply as it was returned and new messages, as chat clients send them)
reuses its cache: only the new tokens are fed (`usage.prompt_tokens_details.cached_tokens`); this
works for Qwen3.5's recurrent layers too, and a conversation whose earlier messages carry media is
fed again. Models without recurrent state also keep the prefix a new conversation shares with the
previous one.

Both `oxinfer serve` and `oxinfer web` keep [snapshots](sessions.md) on disk by default
so that matching prompts can reuse work after a restart. Snapshots include conversation
tokens. Use `--prompt-cache none` to disable disk caching, or set `prompt_cache=none` on
a single model. Use `--prompt-cache DIR` to choose a directory and `--prompt-cache-gb F`
to adjust its 20 GB budget.

Sessions initially share the prompt cache's directory index, including the token lists.
Each session keeps its own decoding state. A session that changes or refreshes the index
takes a private copy, so other sessions can keep reading during disk I/O. On a DGX Spark
with 64 synthetic snapshots of 65,536 tokens each and a tiny model, creating 15 additional
sessions added 17 MiB of resident memory, down from 257 MiB. An empty index also took
17 MiB for the same sessions. The index is separate from the model's KV cache.

### Concurrent requests

Several clients on one chat model (opencode sessions, agents, API clients) run at the same time:
each model has `--parallel N` sessions (default 4; per model `parallel=N`; `1` for one request
at a time), each with its own caches over the same weights (`EnginePool`, `src/engine_pool.rs`).
A request takes the idle session whose last conversation shares the most of its beginning (the
same leading messages, then the common start of the first that differs if at least 256 bytes:
conversations sharing only their first words keep their sessions; attached images, audio and
video are compared by their content, not by the temporary files a request's attachments are
written to), else an empty one, else the
least recently used one, so each client's conversation keeps its cache from one turn to the next, and a new
conversation with the same system prompt reuses that prefix of a session's cache (models without
recurrent state; with a prompt cache, `--prompt-cache`, sessions also restore each other's
snapshots from disk). With every session busy, a request waits (`: waiting: ... is busy` while
streamed).

The requests of a model share its device in turns (`src/batch.rs`):

- **Prompts are read in chunks** (the prefill chunk, 1024 tokens on the GPU) and between two
  chunks the other requests run, so a long prompt does not stall the replies being decoded; when
  several prompts wait they take chunks in turn, first come first served.
- **Requests that come together share what they can**: the prompts' last tokens are rows
  of one step, and what several waiting requests start with (a system prompt, a whole
  prompt) is read once and restored by the others, each reply still the one its request
  gets alone: [requests that come together](#requests-that-come-together) (24 requests
  with one system prompt of 1,940 tokens on a DGX Spark: the last first token after 12 s
  for 170, 49.7 tok/s in all for 8.8).
- **Plain decode steps are batched**: the next tokens of every request decoding at that moment run
  as one pass (`TextLm::forward_batch`; on Metal and CUDA one multi-token plan step whose rows
  are the sessions' tokens, each attending over its own caches at its own position; on the CPU
  `QwenModel::forward_hidden_batch`), the weights read once for all of them. A step waits for
  every decoding request's token (each samples and streams its own outside the turn), at most 3
  ms. Up to `max_batch=N` rows a step (default 8).
- **Replies go before a long prompt, which keeps a share of the model's time** (every model,
  every device). While requests are decoding, a prompt with more than 256 tokens left to read
  waits for them: after each of its chunks the decoding requests have the model for
  `decode_share / (100 - decode_share)` of the time the chunk took (`decode_share=PERCENT`,
  model option, default 90: nine times the chunk's time), then its next chunk goes. So a reply
  beside a long prompt keeps about nine tenths of its speed, and the prompt is read at a tenth
  of its speed or better however many replies follow each other. It used to be one batched
  step between two chunks, so a reply beside a long prompt got one token per chunk: a chunk
  of 2048 tokens of a mixture of experts far into a long context takes seconds, and the reply
  fell to a fraction of a token a second until the prompt ended (0.19 tok/s measured, 30 with
  the share; the prompt was done at the same time, since the reply ends first:
  [the measurements](performance.md#a-long-prompt-beside-replies-december-2026)).
  `decode_share=0` is that old rule, `50` splits the time evenly, and `parallel=1` runs one
  request at a time in arrival order. The share is wall time, so a reply whose client reads
  slowly does not hold a prompt back, and with nobody decoding the chunks follow each other.
  Short jobs do not wait for the share: a request with 256 prompt tokens or fewer left gets
  its first token as before, between two batched steps, and the rounds of a reply decoded
  speculatively beside others (the DSpark drafts of Mistral Large 4 and DeepSeek V4 / V4.1,
  which keep their rounds: [why](speculative-decoding.md#drafts-beside-other-requests)) take
  the share as batched steps do. Short jobs go in the order they came:
  replies in rounds take the rounds in turn. (The order used to be the fewest prompt tokens
  left first for every job, with a count that stayed at the prompt's length through the
  reply: of two such replies the one with the shorter prompt took every round, and the other
  stood still, shown as generating, until it ended. Qwen3.8-27B UD-Q4_K_M with its DSpark
  draft on a DGX Spark, whose rounds did not hand over then, four requests at once: first
  tokens after 0.5, 22.7 and 45.3 s, and one reply with its first token at 0.2 s and its last
  87 s later.) Several long prompts
  still take the chunks in turn, the shortest left first. A request waiting for its turn says so: its entry
  in `GET /api/web/requests` and `/api/web/activity` has `turn`,
  `{"waiting_for": "decoding", "requests": N}` behind the N requests generating or
  `{"waiting_for": "job"}` behind another request's job (a prompt's chunk, a round), or
  `{"waiting_for": "room", "requests": N}` while it waits for memory on a discrete card
  that the sessions of N other running requests of its model hold (0: another model's;
  [the fourth round](#a-fourth-round-what-the-third-left)), the
  Status view's "Doing" column
  reads "Waiting: N requests generating (prompt: X of Y tokens)" or "Waiting for room on
  the device: N other requests of this model hold it", and it is not taken as
  stuck while it waits (the requests it is behind are the ones watched).
- **Alone on its model a request runs as before**: speculative decoding (DSpark, MTP, prompt
  lookup), greedy passes chained on the device. A chain stops queuing passes when another
  request arrives; a turn that starts while others are decoding decodes plainly (DSpark: the
  draft catches up on those tokens at the next turn's prompt), and so do the rounds of a
  DSpark draft (Qwen, Gemma 4, Inkling-2) or an MTP head (`mtp=1`) once another request
  decodes: plain steps from the next round on, batched with the others'. A draft and an MTP
  head need the main model's states of every position, which plain steps do not keep, so
  the next prompt of that conversation first runs the plain reply's tokens again from where
  it started: the cache cut back there, or, for the sessions that cannot be cut back
  (Inkling-2; the Gated DeltaNet layers of Qwen3.5 / 3.6 / 3.8; Qwen4), from a checkpoint
  taken there (the recurrent states: about 150 MB for Qwen3.8-27B, kept until the
  conversation's cache goes back further). With a reply of 300 tokens to read again, the
  next turn's first token came after 0.6 to 0.9 s on Qwen3.8-27B (0.2 to 0.3 s after a reply
  decoded in rounds). (The rounds of a DSpark draft on
  Qwen3.5 / 3.6 / 3.8 used to go on beside other requests, one request's round after the
  other's, at one request's speed in all: Qwen3.8-27B UD-Q4_K_M with its draft on a DGX
  Spark, 14.3 -> 21.3 tok/s in all at two requests, 14.9 -> 38.1 at four, 14.8 -> 61.6 at
  eight, [the numbers](performance.md#a-long-prompt-beside-replies-december-2026). A Qwen4
  conversation with `mtp=1` used to be decoded with plain steps from its first plain reply
  on, until its cache started over.) The DSpark rounds of Mistral Large 4 and DeepSeek V4 /
  V4.1 are kept beside other requests, in turns: their plain steps are not batched, and a
  round gives more tokens than a step in the same turn
  ([speculative decoding](speculative-decoding.md#drafts-beside-other-requests)). (MTP rounds used to go on beside other requests, one request's round
  after the other's: Qwen4-35B-A3B with `mtp=1` on a DGX Spark, 62 to 70 tok/s in all at 2, 4
  and 8 requests, with first tokens 8 to 19 s late; Qwen3.5-9B with `mtp=1` there, four
  requests: 23.0 -> 51.8 tok/s in all, [the numbers](performance.md#a-long-prompt-beside-replies-december-2026).)

**Each reply equals the reply its request would get alone** (greedy, or with its own seed): a
batched row computes exactly what a one-token step of its session would, and what a request
keeps of the session it lands on is what a session that held nothing computes (below). On the CPU and with the
exact multi-token Metal kernels (the default) the logits are bit for bit those of one-token steps
(`qwen_batch::tests::forward_batch_logits_match_one_token_steps`, `tests/gpu_chain.rs`). Gemma 4
26B-A4B Q4_0 once gave 3 of 4 replies equal to their chained ones alone (4 of 4 with
`OXINFER_GPU_CHAIN=0`); on master after the
[Metal decode round 3](performance.md#metal-decode-round-3-november-2026) its chained passes
gave the tokens of its one-token steps on the four prompts of `concurrent_chats_match_alone`
(`examples/dec_ab ... chain steps:chain=0`, with and without prompt lookup), and the test passed
5 times out of 5 on it (also with the MoE layers in the order of before,
`OXINFER_DEC_MOE_ORDER=0 OXINFER_DEC_TOPK=0`), so the cause was not found (with its MoE rows batched, 4 of 4 and 8 of 8 concurrent requests, once 7 of 8: the same request also with `max_batch=1`, 8 of 8 with `OXINFER_GPU_CHAIN=0 lookup=0`). Not covered: after
a plain turn of a model with a DSpark draft or an MTP head, the next turn reads that reply as
prompt (prefill kernels) where alone it would have been verified tokens, so later turns may
round differently, as a restored snapshot does (Qwen4-35B-A3B UD-Q4_K_M with `mtp=1` on CUDA:
the next turn of 6 conversations of 6 differed from the one alone, from the 30th to the 362nd
character on; Qwen3.5-9B bf16 with `mtp=1`: 6 of 6 the same). Nor a device whose batched rows
or verification passes round differently from its chained one-token steps. CUDA on a
unified-memory device (a DGX Spark) was one until December 17, with the GGUF formats beyond
Q4_K, Q6_K and Q8_0: its rows and verification passes were the prompt's GEMMs, and
Qwen3.8-27B UD-Q4_K_M without a draft gave 0 to 1 reply of 2, 4 and 8 at once equal to the one
alone over 300 tokens. They are the exact sweeps now, at a higher rate than the GEMMs
([below](#concurrent-requests-on-cuda-the-families-on-a-dgx-spark)): 2 of 2, 4 of 4 and 8 of
8, also with its DSpark draft (2 of 2 and 8 of 8, where the draft's replies were 0 of 2 and
1 of 8). `batch_fast=1` runs batched steps of 5 rows or more on the
fast-verification kernels (as `fast_verify` does for speculative rounds: logits within ~1e-4 of
one-token steps, so a reply may then depend on the requests decoded with it): Qwen3-8B Q8_0 at 8
rows 21 ms a step against 34 ms exact (Q4_K_M 39) (see [performance](performance.md#concurrent-requests-the-server)
for why exact steps stop scaling there).

**Whatever its session held** (`prompt_reuse=exact`, the default since December 17). A
session keeps the cache of the request it served, and the next request on it reads only what
the cache lacks. Until then it kept the longest prefix the two prompts shared, whatever had
computed it, and the reply depended on the session: a prompt pass's kernels follow from its
length (on the CPU a pass of fewer than 8 tokens runs on the decoding kernels; CUDA's int8
prompt GEMM picks its tiles and their shares by the rows of the step), a prompt found whole in
the cache had its last token read again by a one-token step where the prompt's pass had
computed it, and a reply's tokens are the decoding kernels' where a session that reads the
conversation computes them as a prompt. Llama-3.2-1B Q4_K_M on a DGX Spark gave 8 other
replies of 8 when every session had served a request (each kept the 46 tokens of the chat
template's start and the system prompt), and 8 other replies of 8 for the same requests sent
again; on the CPU a request sent again had other bits at every step (another text with
`--prefill-gemm exact`), and one two tokens short of its session's cache another text.
Now a prompt is read in the passes its own messages give: after the head its conversations
share, after each earlier turn's prompt less its last token, and before its last token, which
is a one-token step, and between two of those places every prefill chunk (`prefill_chunk`: 512 tokens on the
CPU, the model's on a GPU, 2048 for Llama-3.2-1B on CUDA); a session (or a snapshot of
the prompt cache) is kept up to the last place it was read to in those same passes, every
pass before it compared, and no further. The reply is then the reply of a session
that held nothing, by construction and on every device, for the families the engine feeds in
parts (Gemma, Llama and the other models on the Qwen path, Inkling-2, DeepSeek V4 / V4.1,
GLM-5): Llama's 0 of 8 are 8 of 8 on that device, at once on used sessions and sent again one
by one, at the same rate in all (1178 tok/s against 1180), and its next turns 2 of 2 the
replies of a server that reads the conversation first (1 of 2 before). What it costs: a prompt's last token is a
step of its own (4 ms on that model: 12.7 ms against 9.2 to the first token of a new
conversation on a used session), a new conversation is read from the head it shares (not from the middle of a
message it happens to share with the session's), and a next turn reads the last reply again
(a reply's entries are never kept; reading it takes a fortieth to a sixtieth of the time it
took to write: 26 to 28 ms to the first token against 9 to 10 after a reply of 300 tokens on
that model). The sessions with checkpoints (Qwen3.5 / 3.6 /
3.8, Inkling-2, DeepSeek) read their prompts in these passes already; they too read a reply
again now where they kept it when it came back as the model wrote it. Qwen4's sessions
(Qwen4-35B-A3B: recurrent layers, n-gram and indexer state) went back to no earlier position
and kept nothing of another request; they take checkpoints of their prompts now (66 MB each,
two a session: 0.95 GB more for 8 sessions) and are covered: Qwen4-35B-A3B UD-Q4_K_M on the
Spark, 8 of 8 at once on used sessions and 8 of 8 sent again as before (the 8 again after 24
to 36 ms each, 142 to 156 before; 131 tok/s in all at once, 130 before), next turns 2 of 2
the replies alone (1 of 2 before) and 6 of 6 with `mtp=1` (1 of 6), their first token after
184 ms (392 ms and 1.28 s before, when the few new tokens of a next turn were read on the
host), a question after a system prompt of 3663 tokens another conversation read after
134 ms (1.62 s). The first prompt of a conversation whose system prompt the session does
not hold takes two prompt passes and a step for one pass: 211 to 237 ms to the first token
against 135 to 147 for 82 to 85 tokens. `prompt_cut_min=128` (per-model key, 0 by default)
leaves a system prompt under 128 tokens with the first message, one pass, and reads a prompt
under 128 tokens whole: 141 to 145 ms for 217 to 237 on that model, 13 to 15 for 25 to 27 on
Llama-3.2-1B and 23 to 32 for 52 to 65 on Qwen3.5-0.8B, the replies still those of a session
that held nothing (8 of 8 at once on used sessions, 8 of 8 again, 2 of 2 next turns on each).
It is off by default because nothing is then kept of such a system prompt or such a prompt:
another question after the same system prompt takes 125 to 141 ms for 82 to 104 on Qwen4
(1 to 3 ms more on the two small models), the second turn of a short conversation 186 ms
for 126 (7 ms more), a request sent again 143 for 27 (8 to 22 ms more). A server reads a
system prompt for the first time once per session and every request after it is the common
case; the key is for requests that each bring a short system prompt of their own
([the measurements](performance.md#a-minimum-before-a-prompts-first-cut-december-17)).
With a drafter a reply also has rounds, and a session keeps its draft policy from one reply
to the next (`mtp=1`: the length it drafts next; every drafter: the times and acceptances it
measured, which choose a round's length), so two replies to one request do not run the same
rounds. On kernels that give a row the same bits at any length the rounds do not show. Fast
verification (`fast_verify`) runs a round on batched kernels
that are not the one-token kernels in rounding on Metal, where a round without drafts is a
one-token step and a round with drafts runs on the fast matmuls (on the GPUs of M1 to M3 and
A14 to A17 only from some number of tokens on, by the matrix), and a reply then follows its
rounds in rounding: the tiny Qwen4 of `tests/gpu_qwen4_reuse.rs` with its MTP layer gave other
bits for a request after another question (rounds of 3, 3 and 0 drafts alone, of 1 and 0 on
the used session; `OXINFER_METAL_TUNE=m5` on an M3 Ultra, and CI's macOS runner, whose
paravirtual GPU is of the later class), with every state restored. Since December 17 the
default goes by what exactness costs each drafter
([measured on an M3 Ultra](performance.md#what-exact-verification-costs-on-metal-december-17),
8 prompts of 300 tokens on used sessions, with the machine's kernels and with the later
GPUs'): an MTP layer's rounds and prompt lookup's own are verified exactly on Metal
(Qwen3.5-4B with its layer 101.1 to 102.1 tok/s exact against 93.6 to 94.9 fast; lookup alone
0% to 3% under fast), so a reply with them does not depend on what its session held (8 of 8
replies of a used session the bits of sessions that held nothing, 0 to 3 of 8 on the fast
kernels), which the test holds the defaults to on both classes of GPU; a DSpark draft's rounds keep the fast
kernels (Qwen3-8B Q4_K_M with its draft: 115.8 to 122.4 tok/s fast, 99.3 to 101.9 exact,
14% to 17% less and under plain decoding's 106 to 107; 22% to 44% less on an M5 Max) and are
the exception left, in rounding (0 of 8 the same bits): all 16 replies of each of those runs,
on sessions that held nothing and on used ones, were plain decoding's token for token on the
fast kernels too.
`fast_verify=0` (per-model key; `--exact-verify`) verifies every drafter's rounds exactly,
`fast_verify=1` none, and rounds of one length (`mtp_fixed=1`) do not show either. On CUDA a
model's multi-token steps are its one-token steps bit for bit by default
(`OXINFER_CUDA_MULTI_FAST=1` asks for the prompt's GEMMs instead), so a drafter's rounds do
not show there with either setting (`tests/gpu_qwen4_reuse.rs` with `fast_verify=1` on a DGX
Spark and on an RTX 5080). What does show on a discrete card is another process filling it:
a session whose decode plan the card has no room for decodes on the host, in other bits
than one whose plan was built, with or without a drafter (the same test beside a job
holding 12 to 15 of the card's 16 GB: 2 of 6 runs fail on the build before this change, in
plain decoding too, 8 of 8 pass with the card free). That is now told, and ends when the
card has room ([the fifth round](#a-fifth-round-what-the-fourth-left)).
`prompt_reuse=any` (per-model key)
keeps the longest prefix as before. A raw completion (`/v1/completions`) has no message to cut
it: its passes end every prefill chunk and before its last token, so a text sent again with
more at its end keeps the chunks the two share (Llama-3.2-1B on CUDA: a prompt of 2783 tokens that grew from 2284
keeps 2048 and takes 0.14 s where a fresh server takes 0.25 s; one under a chunk keeps nothing), and a conversation
that parts from its session inside a long message keeps the chunks before. Mistral, LongCat,
Ripple and Amazon Ergo sessions go back to any position and follow the same rule since (they
kept nothing of another request and the whole cache of their own conversation). Kimi, Raon
and Nemotron sessions follow it through checkpoints of their recurrent and Mamba states at
the head's end and at each prompt's last cut, as Qwen3.5's do (`prompt_checkpoints`, 2 by
default; a Kimi K3 checkpoint is about 430 MB, a Raon-1 Nano one 19 MB, a Nemotron-H
Lightning one 48 MB): they kept nothing of another request before, and now keep the head
their conversations share and their earlier turns. `Engine::send` (the command line's chat)
follows it on every format: where the format renders a conversation whole (DeepSeek V4 /
V4.1) the conversation is a prompt as any other, and where it appends a turn to the context
the cache is kept up to the previous prompt's last cut and the reply before the turn is read
again as a prompt, so second and third replies have the bits of an engine that held nothing
([sessions.md](sessions.md)). The passes do not depend on
the model's other requests either: `decode_chunk=N`, which caps the prompt chunks, now caps
them whether or not another request is decoding (it did only then, and a prompt read beside
a reply ran other passes than alone: with `decode_chunk=512` on a DGX Spark, 0 of 6 replies
had the first step's log-probabilities of the reply alone, 3 of 6 the text; without it, the
default, 6 of 6 before and after). A session with checkpoints (Qwen3.5 / 3.6 / 3.8,
Inkling-2, DeepSeek, GLM-5, Kimi, Raon, Nemotron) went back to its prompts' cuts and not to a
chunk's end, so a raw prompt that grew kept nothing there; it now keeps one more checkpoint,
at the last chunk end before a prompt's last cut when its last part is longer than a chunk
(`prompt_checkpoints` + 1 at most, 3 by default), and a raw prompt that grows keeps up to
it. Not covered: a Qwen model with an MTP head and no recurrent layers, which keeps
nothing of another request and the whole cache of its own conversation, as before.
[The measurements](performance.md#what-a-prompt-keeps-of-its-session-december-17);
tests `engine::tests::a_reply_does_not_depend_on_what_its_session_held`,
`a_reply_does_not_depend_on_the_snapshot_it_starts_from`,
`a_raw_prompt_that_grows_keeps_its_chunks`, `a_snapshot_read_in_other_passes_is_not_kept`,
`a_next_turn_does_not_render_the_turns_before`, `deepseek_sessions_follow_the_encoder`,
`sessions_that_go_on_match_the_conversation_alone`,
`a_prompt_is_not_cut_below_the_minimum`, `sessions_that_go_on_match_alone_under_a_cut_minimum`,
`engine::pool_slots::tests::a_reply_does_not_depend_on_the_other_requests` and `tests/server.rs`
`chats_on_used_sessions_match_alone` and `qwen4_chats_on_used_sessions_match_alone`, and
`tests/gpu_qwen4_reuse.rs` on CUDA and on Metal.

Batched on the GPU: dense models (Qwen3, Llama, Gemma 3 / 4 dense, and Qwen3.5 / 3.6 / 3.8,
whose Gated DeltaNet layers run each row's one-token conv and delta-rule kernels on that
session's own recurrent states) and mixtures of experts (Gemma 4 26B-A4B, Qwen3 / Qwen3.5 MoE).
A batched step runs each row's routed experts with the one-token expert kernels' arithmetic: the
rows' gate / up pairs side by side, every row's weighted down sums in one dispatch
(`mvx*_bsum`; `OXINFER_XB=0`: a dispatch per row, the same bits), so that the experts the rows
share come from memory once (Gemma 4 26B-A4B Q4_0, 8 rows: 26 ms a step, one row 6.3 ms; see
[docs/performance.md](performance.md#concurrent-requests-the-server)).
Inkling-2 on Metal and on CUDA batches its decode steps exactly: one pass of up to 16 rows whose matvecs,
expert groups (tokens choosing the same expert read it once) and mixes run over all the rows,
and whose ops on a session's state (queries, keys and values into its caches, attention, the
convolutions after the attention and the experts) run for each row on its own caches and rings
at its own position, encoded as its one-token pass encodes them
(`tests/gpu_chain.rs::inkling_batched_rows_match_one_token_passes`, on CUDA
`tests/cuda_inkling_rows.rs`: the logits bit for bit; CUDA on a DGX Spark, the release at 8
requests 33 -> 45 tok/s in all, UD-IQ3_XXS 44 -> 72, and 79 and 75 since a pass of rows reads
each matrix once, runs the rows' state ops in one launch and reads an expert once for the
rows that chose it: [inkling.md](inkling.md#several-conversations-in-one-pass-on-cuda)). A
request with the DSpark drafter (the default) decodes plainly beside others, from a checkpoint
of its reply's start (one more than `prompt_checkpoints`), which its next turn goes back to
for the draft to read the reply. Checked on Inkling-2-Mini UD-IQ3_XXS: 4 and 8 concurrent
greedy requests give the replies each gets alone on a fresh server (the drafter on), and 4
seeded ones at temperature 0.8 too with `OXINFER_DEVICE_SAMPLING=0`, `draft=none,lookup=0`.
(With the defaults a sampled request alone draws its tokens on the device, whose rounding
differs from the host sampler's that batched rows take: the same distribution, not always the
same tokens from a seed.)

Qwen4 (Qwen4-35B-A3B and its GSQ-RCO builds, the [looped](looped-qwen4.md) model, anything
on the `qwen4exp` graph) batches its decode steps on CUDA: up to 8 rows of one step of the
multi-token plan (`QwenModel::exp_gpu_step_rows`, `DecodePlan::step_rows_capture`). Until
December 16 `forward_batch` declined every model with Qwen4's session state, on every backend,
and its concurrent requests ran one step per session in turns: N requests shared one request's
rate, less from 4 on. A row brings its own n-gram rows (looked up on the host from its
session's tokens) and the RoPE rows of its position and of the block it ends; the matvecs (in
the routed model's three int8 planes) and each row's routed experts run over all the rows with
the one-token kernels' arithmetic; and everything on a session's state runs for each row on
that session's device copies at its own position with the one-token kernels: the n-gram
block's convolution, the Gated DeltaNet convolutions and delta rules, QSA's keys, block scores
and selection, the sparse attention over the blocks selected. Each row's residual streams
come back with it: the session is left as its own step leaves it. A row is
its session's one-token step bit for bit: `tests/cuda_qwen4.rs`
(`qwen4_batched_rows_match_one_token_steps`: a tiny Qwen4 and its looped form, six sessions at
different positions, two to six of them a step, bf16, Q8 and Q4, the logits and the residual
streams), and on the real weights `ROWS_CHECK=1 rows_bench` (UD-Q4_K_M and GSQ-RCO `:IQ2_S`,
26 steps at 2, 4 and 8 rows: 0 of 364 tokens differ, the largest logit difference 0). On a
DGX Spark, 1 / 2 / 4 / 8 streaming greedy requests of 160 tokens at once, tok/s of all
together: UD-Q4_K_M 54 / 55 / 47 / 45 before, 57 / 67 / 93 / 112 after; `:IQ2_S` 66 / 68 / 57 /
54 before, 71 / 80 / 109 / 129 after; the looped model at depth 3, 33 / 31 / 27 / 26 before,
32 / 39 / 53 / 64 after; every reply the one its request gets alone, before and
after ([the measurements](qwen4.md#concurrent-requests-on-cuda-december-16)). On Metal
(since December 17: `MetalPlan::step_rows` takes the plan with QSA's ops) an M3 Ultra gives
UD-Q4_K_M 105 / 104 / 104 / 104 tok/s in all at 1 / 2 / 4 / 8 requests before and 105 / 160
to 163 / 197 to 198 / 228 after, every reply the one its request gets alone; on the CPU
(`exp_forward_rows`) the same machine gives 25 / 40 / 38 to 40 / 36
before and 25 / 43 to 44 / 46 to 47 / 47 to 48 after
([the measurements](qwen4.md#concurrent-requests-on-metal-and-on-the-cpu-december-17)).
Those 8 ran as two passes of 4; they are one pass of 8 since the experts keep the decode
kernels to 15 rows (a DGX Spark's CPU: 26.6 tok/s in all before, 28.0 after:
[qwen4.md](qwen4.md#eight-cpu-rows-in-one-pass-december-17-later)).
Inkling-2's sessions on the CPU run as rows of CPU passes too (AD-Q4_K: 31 / 32 / 28 to 31
tok/s in all at 2 / 4 / 8 requests before, 34 / 37 / 37 after:
[inkling.md](inkling.md#several-conversations-in-one-pass-on-metal-and-on-the-cpu-december-17)).
[LookAtMyQuant packs](lookatmyquant.md#concurrent-cpu-sessions) share up to eight
rows per CPU pass. Their GPU plans still take one session at a time.
Sessions past 262144 positions run individually. With `mtp=1` (not the
default for Qwen4) the requests of its MTP decoder took turns (no batched step in
`OXINFER_BATCH_TRACE`; 62 to 70 tok/s in all at 2, 4 and 8 requests, a late request's first
token after 8 to 19 s); since its rounds hand over to plain batched steps beside other
requests, 8 requests get 128 to 130 tok/s in all
([the measurements](performance.md#qwen4-sessions-go-back-to-checkpoints-december-17)).

#### Qwen CPU batches with BF16 weights

Qwen uses the same dot products for up to 15 simultaneous CPU steps
as for one, including the BF16 projections in mixed GGUF models. On
Qwen4-35B-A3B GSQ-RCO IQ2_S this fixes a logit difference of up to
0.00022 at eight sessions. The eight- and fifteen-session checks now
match solo logits exactly.

Aggregate tokens per second on a Threadripper 9970X with eight CPU cores,
from three alternating runs of `rows_bench` at each width. The prompts
have 12 tokens, followed by two warmup steps and ten timed steps. The
table shows medians with a limit of seven rows per pass and with the
new limit. Separate `ROWS_CHECK=1` runs matched solo logits at 8, 9,
12, 15 and 16 sessions.

| Model | 8 sessions | 12 sessions | 15 sessions | 16 sessions |
|---|---:|---:|---:|---:|
| Qwen3-0.6B BF16 | 107.4 → 175.4 | 133.3 → 239.8 | 119.4 → 277.6 | 133.2 → 184.5 |
| Qwen3.5-0.8B BF16 | 60.7 → 93.0 | 70.8 → 106.3 | 67.9 → 119.1 | 75.8 → 89.5 |

#### Gemma CPU batches

Gemma 3 and 4 can share projections across up to 15 independent decode
steps at a time. Each session keeps its own position and attention cache.
With streamed weights a layer stays available until all groups have
used it. Gemma 4 also batches its per-layer inputs and routed experts.

The table gives aggregate tokens per second for serial and batched
decoding on eight cores of a Threadripper 9970X. Each entry is the
median of three runs on a shared machine. The prompts had 19 tokens.
After two warmup steps we timed nine steps per session for the smaller
models and five for the 26B model.

| GGUF | 2 sessions | 4 sessions | 8 sessions |
|---|---:|---:|---:|
| Gemma 3 1B IT Q4_K_M | 36.3 → 55.2 | 34.1 → 58.2 | 33.4 → 78.6 |
| Gemma 4 E2B IT Q4_K_M | 18.8 → 36.3 | 21.1 → 60.7 | 18.3 → 64.0 |
| Gemma 4 26B-A4B IT Q4_0 | 9.8 → 20.4 | 9.8 → 14.7 | 10.5 → 15.9 |

Run `glimmer_check` with a Gemma GGUF to repeat the comparison.
In a separate check all logits matched independent sessions for
four steps at each width on each model.

```sh
cargo build --profile ci --all-features --example glimmer_check
taskset -c 0-7 target/ci/examples/glimmer_check --rows "$MODEL" 9 2,4,8 19 --cpu --serial
taskset -c 0-7 target/ci/examples/glimmer_check --rows "$MODEL" 9 2,4,8 19 --cpu
taskset -c 0-7 target/ci/examples/glimmer_check --rows "$MODEL" 2 2,4,8 19 --cpu --check-rows
```

#### Concurrent requests on CUDA: the families on a DGX Spark

Every family below through `oxinfer serve` on one DGX Spark (GB10, December 16; `serve
--parallel 8 --prompt-cache none --learn-dir none --preload --model m=FILE,device=cuda`, a
fresh server per count; eight chat prompts, greedy, 200 tokens each, streamed, started
together; before a count is timed the server reads the count's worth of requests at once and
ten other prompts). "Each" is a stream's rate from its first token to its last (the mean),
"all" the tokens after the first ones over the time from the first of them to the last
token; the one-request column is the eight prompts one after the other; "alone" is how many
replies are the text the request gets alone. `OXINFER_BATCH_TRACE=1` on every server: every
family ran its decode steps as rows (about 200 steps of N rows for N requests of 200 tokens),
none took turns and no step was declined.

| | 1 | 2: each / all | 4 | 8 | first tokens at 8 | alone |
|---|---:|---:|---:|---:|---|---|
| Gemma 3 1B (bf16 safetensors) | 102.6 | 94.2 / 186.7 | 83.5 / 324.3 | 68.2 / 526.7 | 0.02 to 0.19 s | 2/2, 4/4, 8/8 |
| Qwen3.5-0.8B (bf16) | 137.1 | 121.9 / 240.0 | 92.0 / 358.1 | 75.1 / 570.3 | 0.03 to 0.28 s | 2/2, 4/4, 8/8 |
| Gemma 4 26B-A4B Q4_0 | 64.0 | 45.7 / 90.2 | 26.5 / 103.4 | 16.0 / 124.6 | 0.07 to 0.67 s | 2/2, 4/4, 8/8 |
| Qwen3.6-35B-A3B (`quant=q4` of the bf16 release) | 82.2 | 58.3 / 107.6 | 34.9 / 121.5 | 19.0 / 140.9 | 0.51 to 2.10 s | 2/2, 4/4, 8/8 |
| Qwen4-35B-A3B UD-Q4_K_M | 55.2 | 40.6 / 80.0 | 28.1 / 108.9 | 16.2 / 123.4 | 0.12 to 1.14 s | 2/2, 4/4, 8/8 |
| the same, [looped](looped-qwen4.md) at depth 3 | 31.1 | 24.2 / 47.6 | 16.6 / 64.5 | 9.7 / 74.4 | 0.18 to 1.73 s | 2/2, 4/4, 8/8 |
| Inkling-2-Mini, the release | 33.7 | 25.8 / 51.0 | 17.5 / 67.0 | 10.9 / 78.7 | 0.97 to 3.62 s | 2/2, 4/4, 8/8 |
| Inkling-2-Mini UD-IQ3_XXS | 44.2 | 30.6 / 60.9 | 19.0 / 73.0 | 10.3 / 75.1 | 0.63 to 3.26 s | 2/2, 4/4, 8/8 |
| Qwen3.8-27B UD-Q4_K_M, `draft=none` (December 17, 300 tokens) | 13.8 | 12.9 / 25.4 | 11.8 / 45.4 | 10.3 / 78.7 | 0.26 to 2.38 s | 2/2, 4/4, 8/8 |
| the same the day before (fast rows) | 13.6 | 10.6 / 21.0 | 9.7 / 37.7 | 8.2 / 63.9 | 0.27 to 2.20 s | 0/2, 0/4, 0/8 |
| the same the day before with `batch_fast=0` (100 tokens) | 14.0 | 8.6 / 16.9 | 4.9 / 18.9 | 2.6 / 19.7 | 0.20 to 2.83 s | 1/2, 2/4, 5/8 |
| Qwen3.8-27B UD-Q3_K_XL, `draft=none` (December 17, 300 tokens) | 16.0 | 15.1 / 29.8 | 13.5 / 51.8 | 11.5 / 88.1 | 0.25 to 2.12 s | 2/2, 4/4, 8/8 |

What a request added to a step costs differs by family. The small dense models keep 50 to
70% of a request's rate at 8 (a step of 8 rows costs 1.5 to 1.8 steps of one). The mixtures
of experts keep a quarter to a third: Gemma 4 26B-A4B 62 ms for a step of 8 against 15.6
alone, Qwen3.6-35B-A3B 53 against 12.2, Qwen4 59 against 18, Inkling-2 92 against 30. On this
device the rows' exact kernels run at the rate of their arithmetic (Qwen4: 0.6 to 0.7 G weight
products a millisecond at 8 rows, in the dense sweeps as in the experts; one row alone is
bound by reading the weights), so each added row costs its own products
([qwen4.md](qwen4.md#a-batched-step-per-op-and-as-a-graph-december-16-later),
[inkling.md](inkling.md#where-a-pass-of-rows-spent-its-time-and-what-changed-december-16)).
Qwen3.8-27B is the exception: its rows read each weight once for the step and cost little
more than the read (a step of 8 rows 93 ms against 72 alone), so 8 requests keep three
quarters of a request's rate.

**Qwen3.8-27B's replies beside others were not the ones it gives alone** until December 17,
with the fast rows that were the default on such a device and with `batch_fast=0`. A fast
row differed from its one-token step by the GEMMs' rounding (`ROWS_CHECK=1 rows_bench`,
UD-Q4_K_M: the largest logit difference 2.0 at 2 rows and 2.4 to 9.8 at 8, the mean KL 1e-4
to 4e-4, another top token on 2 of 336 tokens), and the request alone was the other half:
with `draft=none` it still runs prompt-lookup rounds, whose multi-token verification was the
fast plan's too. The exact rows of then read two thirds of the file's weights once per row
(8 requests at 19.7 tok/s in all). Now every GGUF format of a dense model has a multi-token
step that reads its weights once and gives each token its one-token step's bits
([performance](performance.md#dgx-spark-cuda-exact-rows-december-17)), the rows and the
verification passes take it, and it is faster than the GEMMs were: UD-Q4_K_M 25.4 / 45.4 /
78.7 tok/s in all at 2 / 4 / 8 requests against 21.0 / 37.7 / 63.9, every reply the request's
alone with the default options (prompt lookup on), UD-Q3_K_XL 29.8 / 51.8 / 88.1 likewise
(19.0 / 34.3 / 59.3 the day before).
`OXINFER_CUDA_MULTI_FAST=1` gives the GEMM plans back. A routed model's experts in Q2_K,
Q3_K, IQ4_NL or Q4_0, the four formats whose experts still ran in floats, are on the int8
kernels of the other formats since: the rows were their one-token steps' bits before and
are after, and a step of 8 rows takes 1 to 12% less (Qwen4-35B-A3B with its experts
requantized, 57.6 -> 50.7 ms in Q3_K; Gemma 4 26B-A4B Q4_0 decodes at 72.5 tok/s for 68;
[performance](performance.md#routed-experts-in-q2_k-q3_k-iq4_nl-and-q4_0-december-17)).
Not measured on a discrete card.

Qwen3 MoE has loaded since December 22 (Qwen3-30B-A3B Q4_K_M, an RTX PRO 6000, not this
machine: `rows_bench`, its steps as rows, every row its one-token step's bits, 308 / 466 /
709 / 1003 tok/s at 1 / 2 / 4 / 8; four requests through a test server, each reply the
request's alone; see [Qwen3 MoE](qwen.md#qwen3-moe-qwen3-30b-a3b-qwen3-235b-a22b-qwen3-coder-30b-a3b)).
Not run: a dense Gemma 4 (E4B was not fetched in time); GLM-5.3-Flash (its Q4_K file is 181 GB, more than the
machine's 121 GB); more than 8 requests. A discrete card: the next section, with the models
that fit 16 GB.

#### Concurrent requests on CUDA: a discrete card (RTX 5080, 16 GB)

The same runs on an RTX 5080 (16 GB, 2 to 2.8 GB of them held by other processes; Threadripper
9970X, December 17; the same `serve` line and clients as on the Spark, a fresh server per
count). The machine was shared and loaded (load averages 100 to 150), so the host's side of
every number is noisy: ranges are several runs. Qwen4 was not run: no file of it fits (the
smallest, GSQ-RCO `:IQ2_S`, is 13.4 GB of weights for 13.5 GB free), nor Gemma 4 26B-A4B,
Qwen3.6-35B-A3B or Qwen3.8-27B.

| | 1 | 2: each / all | 4 | 8 | first tokens at 8 | alone |
|---|---:|---:|---:|---:|---|---|
| Llama-3.2-1B Q4_K_M | 635.9 | 514.1 / 1014.8 | 378.0 / 1471.8 | 261.3 / 2015.6 | 0.01 to 0.05 s | 2/2, 4/4, 8/8 |
| Qwen3.5-0.8B (bf16) | 340.9 | 255.0 / 503.8 | 185.0 / 718.5 | 103.0 / 790.2 | 0.02 to 0.16 s | 2/2, 4/4, 8/8 |
| the same before the states' copies moved (`OXINFER_CUDA_ROWS_STATES=0`), in all | 300 | 366 | 477 | 552 to 588 | | 2/2, 4/4, 8/8 |
| Qwen3.5-4B (bf16), `mtp=1` | 109.2 | 70.8 / 135.2 | 57.4 / 205.5 | 39.8 / 268.3 | 0.24 to 1.94 s | 2/2, 4/4, 8/8 |
| the same with `OXINFER_CUDA_ROWS_STATES=0` | | 55.9 / 107.7 | 40.3 / 148.4 | 22.5 / 162.0 | 0.25 to 1.99 s | 2/2, 4/4, 8/8 |
| the same with `mtp=0` | 109.1 | 69.0 / 131.9 | 57.0 / 203.4 | 28.9 / 201.7 | 0.27 to 2.13 s | 2/2, 4/4, 8/8 |
| Inkling-2-Mini UD-IQ2_XXS | 101.6 | 72.4 / 143.9 | 43.1 / 164.3 | 42.4 / 159.3 (four at a time) | 0.16 to 5.6 s | 2/2, 4/4, 8/8 |
| the same before requests shared the card's places | 11.8 to 104.6 | 5.9 / 11.7 | 9.0 / 35.4 | 2.5 / 19.7 | 3.2 to 12 s | 2/2, 4/4, 8/8 |

Every family ran its decode steps as rows and no step was declined. A token alone and a step
of 2 / 4 / 8 rows: Llama 1.6 and 1.9 / 2.5 / 3.6 ms, Qwen3.5-0.8B 2.9 and 3.8 / 4.9 / 9.0,
Qwen3.5-4B 9.2 and 13.6 / 15.7 / 20.9 (the median of its 8-row steps is 20.3 ms with `mtp=1`
and 20.6 with `mtp=0`, the slowest tenth from 24 and from 31 ms: the two lines differ at 8 by
the host's load, not by the head), Inkling-2 9.9 and 14.0 / 21 to 23. With `mtp=1` Qwen3.5-4B's requests
hand over to batched steps when a second one comes, as on the Spark, and every reply is the
one alone.

What differs from the Spark:

- **Recurrent states cross PCIe.** A Qwen3.5 / Qwen4 decode step leaves each Gated DeltaNet
  layer's state on the host (19 MB a row for Qwen3.5-0.8B, 152 MB for a step of 8 rows). On
  unified memory that is in place. On a card a batched step copied every row's states down
  after its kernels, one row after the other, with the device idle: 6.8 of the 13.4 ms of
  Qwen3.5-0.8B's 8-row step. The copies are now queued behind the layer that wrote each
  state and run under the layers after it (in the step's graph, as a step alone already did;
  `OXINFER_CUDA_ROWS_STATES=0`: after the kernels, as before): 13.4 -> 9.0 ms at 8 rows for
  Qwen3.5-0.8B, 39.7 -> 20.9 ms for Qwen3.5-4B. What is left of the cost is the link (about
  22 GB/s): the 0.8B model's step of 8 rows is still 3 steps of one, where the Spark's is
  1.8 and Llama's, which has no such state, 2.3.
- **A session's device memory is a place.** An Inkling-2 session on CUDA holds about 1 GB of
  the card for Mini with f32 caches, whatever its conversation's length, and an idle session
  kept it. With 8.2 GB of weights three or four sessions fit beside what else used the card;
  the next one ran on the CPU for good, and every batched step with it went one row after
  the other at the CPU's pace (the "before" line). Now a request takes its session's place
  on the device when it takes the session: idle sessions' states move to the host to make
  room, the least recently used first (25 to 91 MB in 0.01 to 0.06 s for these short
  conversations; they come back at their next turn), and when running requests hold every
  place the request waits for one, as it does when every session is busy. So at 8 requests
  four run and four wait: 159 to 174 tok/s in all, the late four's first tokens after 3 to 6 s. A
  pass that grows a session's caches (a long prompt) makes room the same way, and the caches
  grow one layer at a time (they needed the whole cache twice on the device before).
  `kv_cache=f16` halves a session's attention caches. A dense model's sessions are on the
  host and are not counted.
- **The steps' CUDA graph** (`OXINFER_CUDA_ROWS_GRAPH=0`: launches) gains nothing on the
  small models: Llama 1.9 and 3.5 ms a step at 2 and 8 rows either way, Qwen3.5-0.8B 8.7 to
  8.8 ms without against 9.0 to 10.3 with at 8 rows (its state copies are graph nodes),
  Qwen3.5-4B 24.9 ms without against 20.9 with at 8 rows and 13.8 against 13.6 at 2.
- **`batch_fast=1`** (off by default on a discrete card) changes nothing for these models:
  Llama 2020.8 tok/s in all at 8 (3.6 ms a step), Qwen3.5-0.8B 534 against 552 before the
  states' change. `max_batch=1` (the requests in turns) is Llama's 605.6 tok/s at 8 against
  2015.6. `OXINFER_HUGE_PAGES=0` changed nothing in these totals (the weights are on the
  card): Llama 641.4 alone and 2051.7 at 8, Qwen3.5-4B 108.7 and 263.4. (Llama's buffers are
  under the hint's 4 MB; Qwen3.5's logits at 8 rows are not, and the hint was what made
  some of its steps take tens of milliseconds:
  [the third round](#a-third-round-what-the-second-left).)
- Inkling-2's row mechanisms, two and four requests in all: one pass of rows
  (`OXINFER_INKLING_ROWS=0`: 100.5 and 96.1 tok/s, 19.9 and 40.0 ms a step) and the rows'
  state ops as one launch (`OXINFER_INKLING_ROW_TABLES=0`: 118.4 and 145.1, 16.7 and 26.2 ms)
  gain as on the Spark. The expert groups did not at 2 and 3 rows and now start at 4 on a
  discrete card ([inkling.md](inkling.md#several-conversations-in-one-pass-on-cuda)).

**A second round the same day** closed what the first left (the machine at load averages of
13 to 30 now, so its lines are a little above the table's; "before" is the same build with
the switch named, run in the same hour):

| | 1 | 2: each / all | 4 | 8 | first tokens at 8 | alone |
|---|---:|---:|---:|---:|---|---|
| Qwen3.5-0.8B (bf16), the states kept on the card | 333 to 360 | 250 to 279 / 495 to 549 | 184 to 211 / 706 to 814 | 112.2 to 116.5 / 864.0 to 877.5 | 0.02 to 0.20 s | 2/2, 4/4, 8/8 |
| the same with `OXINFER_CUDA_STATES_KEPT=0` | 331 to 375 | 255 to 286 / 501 to 566 | 182 to 184 / 704 to 712 | 104.6 to 107.5 / 803.8 to 823.6 | 0.02 to 0.16 s | 2/2, 4/4, 8/8 |
| Qwen3.5-4B (bf16), `mtp=1`, the states kept | 110.7 to 126.0 | 67.0 to 77.0 / 127.9 to 145.8 | 62.5 to 63.1 / 219.2 to 222.8 | 33.9 to 39.0 / 226.7 to 260.5 | 0.24 to 2.46 s | 2/2, 4/4, 8/8 |
| the same with `OXINFER_CUDA_STATES_KEPT=0` | | 66.4 to 74.9 / 126.5 to 142.2 | 53.8 to 59.7 / 193.1 to 211.1 | 34.5 to 37.0 / 234.1 to 245.9 | 0.26 to 2.15 s | 2/2, 4/4, 8/8 |
| Inkling-2-Mini UD-IQ2_XXS, sessions that start small | 96.5 to 97.1 | 67.6 to 68.0 / 134.5 to 135.2 | 40.0 to 42.4 / 155.2 to 163.8 | 24.7 to 25.4 / 185.2 to 197.3 (all eight together) | 0.17 to 0.84 s | 2/2, 4/4, 8/8 |
| the same with `OXINFER_INKLING_SESS_MIN=4096` (as before) | | 67.7 / 134.9 | 38.6 / 146.5 | 39.1 / 146.3 (four at a time) | 0.27 to 6.23 s | 2/2, 4/4, 8/8 |
| the same with `kv_cache=f16` | 99.9 | 71.1 / 141.3 | 41.6 / 163.1 | 28.8 / 215.5 | 0.16 to 0.74 s | 2/2, 4/4, 8/8 (of its own replies alone) |
| Qwen3.5-4B Q3_K_M (GGUF), the int8 matvecs and sweeps | 232.7 | 188.2 / 369.0 | 142.7 / 542.3 | 53.7 to 58.2 / 401.5 to 443.3 | 0.04 to 0.80 s | 2/2, 4/4, 8/8 |
| the same with `OXINFER_CUDA_MVQ_REST=0 OXINFER_CUDA_MVQ_MORE=0` (as before) | 164.2 | 103.6 / 204.8 | 62.0 / 240.8 | 24.6 to 31.0 / 192.4 to 240.8 | 0.03 to 0.67 s | 2/2, 4/4, 8/8 |

The rows at 8 requests are the least steady: in most of these runs a few of the 200 steps
took 50 to 650 ms, with either setting of every switch and for every model, so their
totals move by a tenth from run to run and the medians of a step, below, say more. (Put
down then to another process on the card and the cores; it was the server's own allocator
asking for huge pages for each step's logits, found and fixed in
[the third round](#a-third-round-what-the-second-left).)

- **The recurrent states stay on the card.** A batched step no longer sends its rows' states
  down at all: they stay in each session's device buffers, where the next step's kernels
  read them, and come down when the host reads or writes them, which a session's page-locked
  state buffers do by themselves (`PageVec`: every access but the one a batched step makes
  first takes back what the device kept of that session; so does a clone, and a buffer
  being freed drops it). So a checkpoint, a snapshot, a step on the CPU, a one-token step
  (another plan's) and a session leaving the device all see the states of one-token steps;
  `tests/cuda_states_kept.rs` runs those between batched steps on the tiny Qwen3.5 and Qwen4
  and compares logits bit for bit, and the `cuda::` plan test does the same on the plan.
  `OXINFER_CUDA_STATES_KEPT=0`: down under the later layers every step, as in the first
  round. Qwen3.5-0.8B's step of 8 rows: 8.4 to 8.7 -> 7.1 to 8.0 ms through the server
  (the median of its 200 steps; the fastest tenth from 8.0 -> 6.8), `rows_bench` 8.49 -> 6.84
  to 7.55 ms (2.7 to 3.0 a token alone), that is 2.5 lone steps where it was 3; steps of 2 and
  4 rows did not change (3.3 to 3.5 and 4.4 to 4.9 ms either way: their copies fitted under
  the kernels). Qwen3.5-4B, whose step is its kernels: 18.4 to 20.6 ms for 8 rows against 18.8 to 21.5, 12.1 to 13.6 for 2 against 12.6 to 13.8, inside what its runs differ by (`rows_bench`: 12.2 / 13.7 / 15.7 / 20.0 ms either way). What is left of a step of 8 rows is its kernels (4.7 ms of
  the 0.8B's 7) and the logits' way down (8 rows of 248k: 0.8 ms), not the states. A step
  alone still sends its states down under its later layers, where they cost nothing that
  shows (the trace's "states down" after the kernels: 0 to 2 us).
- **An Inkling-2 session starts small.** A session's buffers were 1025 MB of the card for
  Mini with f32 caches, whatever the conversation's length: 671 MB of the 40 sliding slots'
  rings (2048 rows each: the window and 1024 more), 268 MB of the 8 full slots' first 4096
  positions and 86 MB of the convolutions' rings. They now start with room for 512 positions
  in every slot (288 MB: 168 + 34 + 86) and grow with the conversation, by a quarter at
  least and a slot at a time, a sliding slot up to its ring (a ring that has not wrapped
  holds position p in row p, as the whole one does, so growing it is a copy of what it
  holds): 389 MB with 768 rows, 490 MB with 1024, 591 MB with 1280. A reply of 1500 tokens decodes at 111.3
  tok/s through its growths against 111.1 on the buffers of before, and every reply of the
  runs above is the one its request gets alone. Eight requests now run together (185 to 197
  tok/s in all against 146 four at a time; the last first token after 0.8 s against 6.2),
  and with `--parallel 16`, sixteen requests of 150 tokens: 180.1 tok/s in all against
  150.1, the median first token after 1.6 s against 7.8 (fourteen sessions on the card, the
  process at 13.0 GB; before, four). A request gets a place on the card only while the card
  could still hold a session of 4096 positions (1 GB at most), so that the running sessions
  keep room to grow; past that it has an idle session make room or waits, as before. (Since
  [the third round](#a-third-round-what-the-second-left) the place is counted for the
  reply the request may write, beside the running ones' promises.) What
  this gives up: more requests than before run at once, so long conversations can meet a
  full card while they grow, which then moves idle sessions to the host and, when none is
  idle, leaves the growing session on the CPU for the rest of its reply (before, the fifth
  request waited instead). `OXINFER_INKLING_SESS_MIN=N` sets the positions a session starts
  with (4096: the buffers of before, rings whole).
- **`kv_cache=f16` is not the same replies.** It halves the caches (a fresh session 187 MB
  for 288; the process with eight sessions 10.65 GB for 11.32) and its steps are not slower
  (34.3 ms for 8 rows against 39.1; 215.5 tok/s in all at 8 against 185 to 197), but only 3
  of the 8 replies of 200 tokens are the f32 ones (the others part ways after 37 to 653
  characters), so f32 stays the default on CUDA.
- **A session on the host no longer undoes the pass of the others.** When the device takes
  some of a step's sessions and not others (one kept on the host for want of memory, or one
  with interventions), the ones it takes are still one pass of rows and each other one runs
  its own pass (`Inkling2Model::forward_each_or_rows`; `OXINFER_INKLING_HOST_SPLIT=0`: every
  session its own pass, as before). `tests/cuda_inkling_host_row.rs`: three sessions on the
  device and one on the host, every row its one-token pass bit for bit.
  Through the server, a card made to hold three sessions (`OXINFER_INKLING_SESS_LIMIT`), a
  request with a prompt of 814 tokens that finds no room beside three short ones that
  decode: a step of the four takes 107 to 109 ms where it took 121 to 125 (the three on
  the card 9.0 to 9.5 tok/s each for 8.0 to 8.4, the one on the CPU 10.0 to 10.3 for 9.4 to
  9.8), the four replies the same either way. The step is still the CPU row's: the device
  rows wait for it, they do not run ahead.
- **The int8 matvecs and their sweeps for every format that has them**, as on unified
  memory since earlier that day (`cuda::mvq_more`, `cuda::mvq_rest`; they were for the Spark
  only, not having been measured here): Q5_K, IQ4_XS, IQ4_NL, Q4_0, Q3_K, Q2_K and the
  IQ3, IQ2 and IQ1 formats join Q4_K, Q6_K and Q8_0. On their f32 matvecs a step of several
  rows read the weights once a row, so a row cost most of a lone step; and one token is
  faster on the int8 products too. `rows_bench`, ms a step at 1 / 2 / 4 / 8 rows, each row
  the bits of its one-token steps before and after (`ROWS_CHECK`: 0 tokens differ):

  | | f32 matvecs (before) | int8 matvecs and sweeps |
  |---|---|---|
  | Qwen3.5-4B Q3_K_M | 5.7 / 8.6 / 14.4 / 26.2 to 27.1 | 4.0 / 4.5 to 4.7 / 5.7 to 6.0 / 8.7 to 9.0 |
  | Llama-3.2-1B Q3_K_L | 2.15 / 3.50 / 6.1 to 6.3 / 11.1 to 11.3 | 1.36 / 1.6 / 2.0 to 2.1 / 3.05 to 3.14 |
  | Llama-3.2-1B IQ3_M | 1.88 / 3.0 / 5.0 / 9.1 | 1.31 / 1.58 / 1.95 to 2.06 / 2.9 to 3.0 |
  | Llama-3.2-1B Q4_0 | 1.90 / 3.1 / 5.1 to 5.3 / 9.3 to 9.4 | 1.45 to 1.50 / 1.71 to 1.76 / 2.1 to 2.2 / 3.15 to 3.29 |
  | Llama-3.2-1B Q5_K_M | 1.85 to 1.90 / 2.9 to 3.8 / 4.8 to 5.3 / 8.8 to 9.8 | 1.52 to 1.71 / 1.74 to 2.07 / 2.1 to 2.35 / 3.14 to 3.46 |
  | Llama-3.2-1B IQ4_XS | 2.09 to 2.13 / 3.5 to 3.6 / 6.0 to 6.1 / 10.3 to 10.8 | 1.32 to 1.48 / 1.55 to 1.78 / 1.9 to 2.1 / 2.8 to 2.9 |
  | Llama-3.2-1B Q4_K_M (its formats had theirs) | 1.41 / 1.65 / 2.0 to 2.2 / 2.95 to 3.14 | the same |

  Through the server Qwen3.5-4B Q3_K_M decodes one request at 232.7 tok/s for 164.2 and
  four at 542.3 in all for 240.8 (steps of 4 rows 6.2 ms for 15.7, of 8 rows 9.9 for 27.0).
  This changes those formats' one-token step on a discrete card from float products to the
  int8 products the CPU's kernels take, as it did on unified memory
  ([performance.md](performance.md)): replies can differ from the ones of before, and are
  again the same alone and beside others. The sweep of the f32 matvecs (`mvft`, for the
  float formats and the few without an int8 matvec) stays for unified memory: here it
  changed nothing for Qwen3.5-0.8B and 4B in bf16 (6.9 to 7.2 ms a step of 8 rows against
  6.8 to 7.3; 19.5 to 19.8 against 19.9 to 20.2) and was slower where a format was on it
  (IQ3_M 9.1 -> 11.1 ms). `OXINFER_CUDA_MVQ_REST=0`, `OXINFER_CUDA_MVQ_MORE=0`: the f32
  matvecs of before.

##### A third round: what the second left

The same card and day, the machine at load averages of 14 to 33 and 8 to 22 of its 125 GB
free.

- **The formats the second round did not measure** take the int8 matvecs and sweeps too,
  each faster at every count and each row the bits of its one-token step. `rows_bench` on
  Llama-3.2-1B files of mostly that format, the best step of 64 in ms at 1 / 2 / 4 / 8 rows
  (the faster of two runs), and `ROWS_CHECK` over 12 steps at 2, 4 and 8 rows with either
  setting (0 of 196 tokens differ, the largest difference of a logit 0, in all 22 runs):

  | file (its formats beside Q4_K / Q5_K / Q6_K) | f32 matvecs (`OXINFER_CUDA_MVQ_REST=0 OXINFER_CUDA_MVQ_MORE=0`) | int8 matvecs and sweeps (default) |
  |---|---|---|
  | IQ4_NL | 1.87 / 3.11 / 5.27 / 9.72 | 1.32 / 1.53 / 1.83 / 2.65 |
  | Q2_K (Q2_K, Q3_K) | 1.82 / 2.89 / 4.96 / 8.92 | 1.14 / 1.39 / 1.75 / 2.63 |
  | i1-IQ3_S | 1.90 / 3.08 / 5.19 / 9.42 | 1.25 / 1.52 / 1.89 / 2.76 |
  | i1-IQ3_XS (IQ3_S, IQ3_XXS) | 1.81 / 3.01 / 5.03 / 9.27 | 1.21 / 1.49 / 1.94 / 2.78 |
  | i1-IQ3_XXS (IQ3_XXS, IQ2_S, IQ3_S) | 1.88 / 3.43 / 6.06 / 11.55 | 1.14 / 1.40 / 1.73 / 2.66 |
  | i1-IQ2_M (IQ2_S, IQ3_S) | 1.87 / 3.40 / 6.04 / 11.44 | 1.10 / 1.35 / 1.69 / 2.56 |
  | i1-IQ2_S (IQ2_XS, IQ3_S) | 1.83 / 3.31 / 5.90 / 11.07 | 1.06 / 1.33 / 1.77 / 2.64 |
  | i1-IQ2_XS (IQ2_XS, Q2_K) | 1.81 / 3.28 / 5.77 / 10.97 | 1.04 / 1.31 / 1.77 / 2.55 |
  | i1-IQ2_XXS (IQ2_XXS, Q2_K) | 1.76 / 3.24 / 5.70 / 10.85 | 1.00 / 1.26 / 1.60 / 2.47 |
  | i1-IQ1_M (IQ1_M, IQ2_XXS, Q2_K) | 1.90 / 3.37 / 6.10 / 11.42 | 1.05 / 1.35 / 1.71 / 2.76 |
  | i1-IQ1_S (IQ1_S, IQ2_XXS, Q2_K) | 1.85 / 3.38 / 5.90 / 11.04 | 1.01 / 1.33 / 1.77 / 2.63 |

  No format is slower or other than its one-token steps with the default, so it stays on
  for all of them.
- **The verification prior of speculative decoding** on a discrete card
  (`spec_cost::CUDA`), measured as the unified-memory one was: Qwen3-8B with its DSpark
  draft (`--draft DIR --spec-draft-fixed --draft-tokens k --no-lookup --prompt-cache none`,
  120 tokens of a prose reply, `OXINFER_DEBUG_DRAFT=1`, the median verification of each
  length, two runs each; the model has no recurrent state, so a round rewinds nothing).
  Q4_K_M: 7.5 to 7.6, 7.9 to 8.4, 8.6, 9.3 to 9.7, 10.4 to 10.8, 11.7 to 12.3 and 13.3 ms at
  k = 1 to 7 against 7.2 for a plain step (137.1 to 139.4 tok/s plain; 126.7 to 130.6,
  140.9 to 147.9, 148.8 to 159.9, 145.7 to 149.8, 135.9 to 147.0, 136.9 to 138.4 and 132.9
  to 133.0 with k drafts). Q5_K_M, on the int8 sweeps since the second round: 8.3 to 8.4,
  8.8 to 9.7, 9.4 to 10.3, 10.2, 10.7 to 11.8, 11.8 to 12.0 and 12.8 to 13.5 ms against 7.8
  (124.8 to 130.4 tok/s plain; 153.5 to 163.5 with three drafts); on its f32 matvecs of
  before 15.7 to 16.8, 21.6 to 22.7, 27.6 to 27.7, 33.7 to 33.8, 40.1, 46.3 to 46.5 and
  52.4 to 54.6 ms against 9.6 to 10.1 (99.0 to 104.6 tok/s plain, 74.8 to 76.8 with three
  drafts: drafting lost there). The table is now the mean of the two files' ratios, 1.06,
  1.15, 1.22, 1.31, 1.45, 1.59 and 1.76 of a plain step at 2 to 8 tokens; it said 1.39 to
  2.38, measured on Qwen4-35B-A3B on an RTX PRO 6000 (routed experts, which every token of
  a pass pays for itself), 24% to 30% over what a dense model's passes cost here. A policy's
  own measurements replace the prior within a few rounds of each length either way.
- **The steps of 50 to 650 ms were the server's own.** `oxinfer`'s allocator asks for
  transparent huge pages for every allocation of 4 MB or more
  (`huge_alloc`, [for a prompt's buffers](deepseek-v4.md#the-prompts-page-faults-huge-pages-december-16)),
  and a batched step's logits are one: 8 rows over Qwen3.5's vocabulary of 248,320 are 7.9
  MB, made anew every step (Llama's 128,256 make 4.1 MB at 8 rows, under the 4 MiB; 4 rows
  of Qwen3.5 too, which is why it was the rows at 8 that were unsteady). Where the system
  has no huge page free, the first write to such a buffer waits for memory to be compacted
  (`transparent_hugepage/defrag` at `madvise`). Qwen3.5-0.8B (bf16), 8 requests of 1000
  tokens, three runs a server, `OXINFER_BATCH_TRACE=1`:

  | | steps of 20 ms or more (the slowest) | `compact_stall` of `/proc/vmstat` over the runs | tok/s in all |
  |---|---|---|---|
  | before (two servers) | 38 of 4,012 and 49 of 3,214 (348 and 249 ms) | +2,772 (the second) | 708 to 993, 780 to 959 |
  | `OXINFER_HUGE_PAGES=0` | 0 of 3,212 (18.0 ms) | +0 | 927 to 977 |
  | now (two servers) | 0 of 3,209 and 0 of 3,212 (18.2 and 18.6 ms) | +0 | 995 to 1032, 951 to 980 |
  | Llama-3.2-1B IQ4_NL, before | 1 of 9,016 (24.8 ms; 3.4 ms the median) | | 1903 to 1986 |

  In a slow step the device's work took what it always takes (4.7 ms of ops and 0.7 of
  results in a step of 92.6 ms); the time went where the step's buffers are made and first
  written (10 to 197 ms zeroing the logits' buffer, 20 to 150 ms before the launches). The
  hint is no longer given inside a decode step (`huge_alloc::hinted`: not in a
  `pool::decode_scope`, which the steps of a decoding loop run in, a batched step on the
  thread of one of its rows). A prompt's buffers keep it. Not covered: the rounds of a
  speculative reply, which are not in that scope (a verification of 8 tokens over that
  vocabulary is as large; since covered, [the fourth round](#a-fourth-round-what-the-third-left)). `rows_bench` now says how many of its steps took four times the
  median or more, and the slowest; it never had these (an example does not install the
  allocator: 2 of 3,000 steps of Qwen3.5-0.8B, the slowest 63 ms).
- **The lone step's states**: with the slow steps explained, nothing measured says the
  states a lone step still sends down under its later layers matter (one request alone is
  333 to 360 tok/s on Qwen3.5-0.8B either way); left as it is.
- **Conversations that fill the card while they grow** (Inkling-2 Mini UD-IQ2_XXS, replies
  of 1500 tokens, each turn sent when the one before ended; `--parallel` at the count). No
  crash and no wrong text with either rule: every reply compared is the one the same
  conversation gets alone (8 conversations in turn on a fresh server, 100 to 144 tok/s
  each: 24 of 24 replies of the runs of 8, and the 16 replies of the eight conversations
  the runs of 16 share with it). But a place was given by what the card had free when the
  request came, sessions start at 288 MB and reach 0.8 GB by 1500 tokens, and the ones
  that found no memory mid-reply went on on the CPU, every step batched with them at their
  pace:

  | | replies that left the card mid-way | tok/s each | tok/s in all | all done after | first token, median / longest |
  |---|---|---|---|---|---|
  | 8 conversations of 3 turns, before | 7 | 9.1 to 9.2 in the first turn (167 s), 9.1 to 86.1 over the run | 99.7 | 353 s | 6.3 / 145.9 s |
  | now | 0 | 34.8 to 64.7 | 151.3 | 233 s | 12.6 / 118.1 s |
  | 16 conversations of 2 turns, before (`OXINFER_INKLING_ROOM=0`) | 22 | 1.9 in the first turn (812 s, a token every 0.56 s), 30.3 to 48.9 in the second | 48.5 | 975 s | 5.1 / 145.1 s |
  | now | 0 | 32.2 to 59.6 | 157.5 | 300 s | 61.1 / 188.6 s |
  | 8 requests of 200 tokens, before / now | 0 / 0 | 23.9 to 29.7 / 23.8 to 29.7 | 166.2 / 166.7 | 9.6 / 9.6 s | 2.1 / 2.0 s |

  So a request now takes a place it can finish its reply in: the device must hold its
  session grown to the prompt and the reply it may write (`max_tokens`; 4096 tokens when
  the request names none, 256 for a prompt not seen yet), beside what the sessions of the
  running requests were promised and have not grown into. One that does not fit has idle
  sessions make room, then waits, as when every place is taken (five of these replies run
  at a time on this card, 8 of the short ones; the others' first token waits for a place,
  which is what the last column shows). A session that grows past its promise (a prompt
  longer than was known) takes only what the others' promises leave, and goes to the CPU
  otherwise as before. The sessions that returned to the host in the runs of now (13 and
  24, each at the 1548 to 1550 positions of a finished turn) were idle ones making room. What this gives up: a client that names no `max_tokens`
  is counted for 4096 tokens (1.0 GB here), so fewer of those run at once than before
  (about four on this card, which had some 5 GB for sessions) even when their replies turn out
  short (since changed: a place is promised a step at a time,
  [the fourth round](#a-fourth-round-what-the-third-left)); `OXINFER_INKLING_ROOM=0` is the rule of before.
  `tests/cuda_inkling_room.rs` holds it on a card of eight fresh sessions
  (`OXINFER_INKLING_SESS_BUDGET=8x`): a second long reply waits for the first, a short one
  runs beside it, a session already on the card waits too, each reply is the one alone;
  it fails with `OXINFER_INKLING_ROOM=0`.

Not run in this round: the MoE prior again on this card (Qwen4 does not fit beside the
other jobs), the release of Inkling-2 (18.3 GB), more than 16 conversations, and a prompt
far longer than 256 tokens arriving beside a full set of promises.

##### A fourth round: what the third left

December 17, the same card (an RTX 5080, 16 GB, 1.9 GB of it another process's), the
machine at load averages of 6 to 16.

- **Speculative rounds leave the huge-page hint out too, and the hint now measures
  itself.** Qwen3-8B Q4_K_M with its DSpark draft (`--spec-draft-fixed --draft-tokens 8
  --no-lookup`, 2000 tokens of a reply in 452 rounds of 21 to 22 ms, 193 to 207 tok/s; the
  conversation's snapshot of 0.67 GB restored from the prompt cache from the second run
  on), `compact_stall` of `/proc/vmstat` over each run:

  | free memory | the hint | rounds 20 ms over the median (the slowest) | `compact_stall` a run | restoring the snapshot |
  |---|---|---|---|---|
  | 22 of 125 GB, 140 MB of it in blocks of 2 MB or more | as before, the first run | 5 of 452 (202 ms; its verification 194), 3 of them a first run's own | +161 | (none to restore) |
  | | as before, three more | 0 of 1,356 (26.3 ms) | +5,240 to +6,372 | 165.8, 48.8 and 9.6 s |
  | | `OXINFER_HUGE_PAGES=0`, three | 0 of 1,356 (24.1 ms) | +0 | 0.27 to 0.30 s |
  | 45 GB | as before, three | 0 of 1,356 (27.5 ms) | +951 to +1,181 | 1.04 to 1.73 s |
  | | rounds without it, a slow first write of 2 ms or more takes it back; three | 0 of 1,356 (28.2 ms) | +417 to +638 | 0.39 to 1.54 s |
  | 49 GB, 1.5 GB of it in blocks of 2 MB or more | as before: a first run, then three | 3 of 452 (100 ms), then 0 of 1,356 (26.1 ms) | +0 | 0.29 to 0.30 s |
  | | now (0.5 ms), three, in turn with those | 0 of 1,356 (25.3 ms) | +0 | 0.27 to 0.29 s |

  Three rounds of a first run are slow whatever the hint (rounds 98, 216 and 438: 41 to
  43, 61 to 63 and 100 to 103 ms in both first runs, none in a later run). The other two of the hinted
  first run on fragmented memory, 79 and 202 ms, are what a batched step showed: the
  logits of a verification of 9 tokens over Qwen3's 152k entries are 5.5 MB, made every
  round and hinted. That is two rounds in one hinted run of five, and none in the four
  runs whose stalls went to the restore, so the evidence in rounds is thin; a round now
  runs in a `pool::round_scope`, which `huge_alloc::hinted` leaves out as it does a decode
  step, since nothing is gained by hinting a buffer that lives 21 ms. The larger cost was
  elsewhere: with no huge page free, every 2 MB of
  a hinted buffer waited for a compaction that failed, and restoring a conversation took
  up to 166 s for 0.3. The allocator now writes the first huge page of a hinted range
  itself and times it (zeroing a free one's 2 MB takes about 0.1 ms; the restores above
  waited 29 to 495 ms a huge page, 335 of them): at 0.5 ms or more the hint is taken back for that range and not given for 1 s,
  doubled up to 64 s while the tries still wait. `OXINFER_HUGE_PAGES=always` is the hint
  of before, `0` none.
- **A long prompt beside a full set of promises, and requests that name no
  `max_tokens`** (Inkling-2 Mini UD-IQ2_XXS, 8.2 GB of weights, some 5 GB of the card left
  for sessions; a session is 0.29 GB fresh, 0.5 GB at 1024 positions, 0.82 GB at 1800 and
  0.96 GB at 3300). With the rule of the third round, four requests without `max_tokens`
  (4096 tokens each, all the card's room promised) and, 6 s later, four prompts of 1,645,
  3,220, 4,795 and 6,371 tokens with replies of 300: no crash, but the prompts, counted
  for 256 tokens, were given places they outgrew, three of them found `no room left` and
  were read on the CPU, and the four running replies stood still behind those passes
  (17.7 to 17.9 tok/s each for the 40 of four such replies alone, one gap of 32.9 s). And only four requests without
  `max_tokens` ran at a time, whatever the length their replies turned out to have.

  A place is now promised **a step at a time**: 256 prompt tokens and 512 of the reply
  when the request comes (`OXINFER_INKLING_ROOM_STEP=N`; fewer with a smaller
  `max_tokens`), the whole prompt once it is tokens and before any of it is read
  (`Inkling2Model::expect_device`), and 512 more whenever a reply reaches what it was
  promised. A request that finds no room for its next step **waits between two passes**,
  out of its model's turn and of the batched steps, and is shown as waiting
  (`"turn": {"waiting_for": "room"}` in `GET /api/web/requests`); it never goes on on
  the CPU while another request runs. The waiters go on in the order they came, before
  any new request is given a place, and while an older one waits the youngest waiter that
  holds buffers moves its session to the host (0.2 to 0.3 s) and returns in its turn, so
  the card's room is with the requests that run. (Holding the buffers while waiting was
  measured first and is wrong: 16 replies of 4096 tokens had two running and seven
  waiting with 0.8 GB each, the first nine done after 564 s.)

  | | tok/s in all | all done after | first token, median / longest | longest pause in a reply | tok/s each | on the CPU |
  |---|---|---|---|---|---|---|
  | 4 without `max_tokens` + 4 long prompts, before | 68.5 | 256.6 s | 226.4 to 247.6 s (the long ones) | 32.9 s | 17.7 to 17.9, 95.3 to 98.0 | 3 prompts |
  | now | 138.2 | 127.2 s | 20.6 to 76.8 s (the long ones) | 21.2 s | 32.5 to 35.4, 39.8 to 95.6 | none |
  | 8 without `max_tokens`, essays that reach 4096 tokens, before | 158.8 | 206.3 s | 102.6 / 105.2 s | 1.2 s | 39.5 to 40.5 (four at a time) | none |
  | now | 166.3 | 197.0 s | 1.6 / 2.5 s | 28.2 s | 21.0 to 24.6 (eight started, 5.0 running on average) | none |
  | 16 of those, before | 148.5 | 441.3 s | 208.0 / 398.3 s | 1.5 s | 38.4 to 95.4 (four at a time) | none |
  | now | 167.6 | 391.0 s | 2.8 / 225.7 s | 39.8 s | 18.0 to 27.4 (nine, then seven; 5.2 running) | none |
  | 8 without `max_tokens`, replies of 338 to 1859 tokens ("in about 150 words"), before | 147.2 | 54.3 s | 23.0 / 32.0 s | 0.3 s | 38.8 to 64.7 | none |
  | now | 168.4 | 37.8 s | 1.4 / 2.3 s | 0.3 s | 25.9 to 47.8 (all eight at once) | none |
  | 16 of those, before | 152.9 | 118.1 s | 40.0 / 95.7 s | 0.9 s | 37.6 to 61.3 | none |
  | now | 179.2 | 85.8 s | 2.7 / 52.0 s | 3.1 s | 20.6 to 53.8 | none |

  (The short replies are sampled, so the two runs of a pair do not write the same
  tokens: 6,359 to 18,066 in all.) What this gives up: replies that all grow past what
  the card holds together pause in turn (31 waits of 16 s on average in the run of 8
  essays, 67 in the run of 16, the longest 39.6 s) where they waited once before their
  first token; the totals are 5% to 13% better and the last reply ends 4% to 11% sooner.
  `OXINFER_INKLING_ROOM_STEP=1000000` promises the whole reply as the third round did.
  `tests/cuda_inkling_wait.rs`: four replies of more than 520 tokens on a card of seven
  fresh sessions (they wait, a session leaves the card and comes back, each reply is the
  one the conversation gets alone and none ran on the CPU), and a prompt of 1000 tokens
  beside three held places (it waits before its first pass).
- **The other families: a full card sent steps to the CPU.** Qwen3.5-4B Q4_K_M,
  `--parallel 8`. Long replies alone do not fill the card: 8 essays of up to 6000 tokens,
  41,294 tokens at 479.5 tok/s in all (65.8 to 72.9 each), 10.2 GB used; one reply of
  20,000 tokens at 126.6 tok/s, 12.3 GB. Long prompts do, since each idle session keeps
  the device's copy of its KV caches (2 GB at 16k positions): 8 prompts of 14,970 tokens
  with replies of 1500 after those runs, no crash and no refusal, but three of the eight
  found no memory for their copy and ran on the CPU from then on:

  | | on the CPU | prompts read at | replies, tok/s each | first token | all done after |
  |---|---|---|---|---|---|
  | before | 3 of 8 | 64 tok/s (those three) | 14.5 to 15.4 (those three), 69 to 116 | 8 to 116 s, and 250, 464 and 708 s | 810.7 s |
  | now | 0 | on the device | 119.3 to 130.1 | 3.8 to 100.9 s | 112.4 s |
  | now, replies of up to 4000 tokens (up to five generating at once) | 0 | on the device | 59.1 to 108.2 | 4.9 to 108.8 s | 161.9 s |

  A session that finds no memory for its copy now has the idle sessions of every pool
  free theirs first, the least recently used first (the host holds the caches, and a
  later turn copies them up again: 4 copies of 2 GB freed in the first run of now, 11 of
  0.1 to 2 GB in the second), and
  with none to free while other requests run, its request lets go of its own copy and
  waits for memory between two steps, out of the model's turn, shown as waiting for room
  (8 waits in the last run, one reply paused for 8.1 s); alone it goes on as before. The
  8 essays again afterwards: 492.6 tok/s in all (67.4 to 74.0 each).
  `tests/cuda_kv_room.rs` holds it on a card of two copies (`OXINFER_CUDA_KV_BUDGET=2x`,
  a test's stand-in for the card's memory).

  **Unified memory has the same rule (December 18).** On a DGX Spark the copy is an
  allocation of its own too: `cuMemAlloc` takes system memory there, so a conversation is
  held twice, once in the host's caches and once in the copy its steps read. The rule
  above left such devices out on the belief that the copies were the host's pages
  (`cuda::slot_release_kv` returned 0, `slot_kv_grows` false, `CudaPlan::await_kv_room`
  returned at once): a step whose copy found no memory had no idle session's freed, and it
  and every later step of the reply ran on the CPU. The three tests of the rule
  (`tests/cuda_kv_room.rs`, `cuda_kv_room_draft.rs`, `cuda_kv_room_models.rs`) said so on
  the Spark and nowhere else: "one idle session's copy made room: left 0, right 1". The
  three gates are gone; what is short on such a device is the system's memory (what it
  can give without swapping, less the reserve every load leaves: `cuda::usable_free`),
  and the rule is otherwise the card's: idle sessions' copies first, the least recently
  used of every pool, then the request lets go of its own and waits while other requests
  run. The three tests pass on the Spark (0.7 to 1.1 s each) and on the RTX 5080, and no
  longer skip on a CUDA device whose sessions hold no copy: that is a failure now.
  Not run: a Spark really out of memory (the tests' budget stands for it; filling 121 GB
  beside the cluster's server was not tried), so whether `cuMemAlloc` fails or the system
  swaps first there is not known. The wait asks the system's figure before the allocation,
  so a request waits rather than allocate into the reserve while others run.

  `tests/cuda_kv_room_models.rs` was checked against the code before its fix (it had only
  been run after): at c4fe1116's parent it fails on the RTX 5080 at its first claim ("a
  session used last lost its copy while another model's older one kept its own": 2 copies
  freed where 1 was right), and on today's code with the card-wide wait taken out
  (`others_hold_room` asking its own model's requests only) at its second ("a request
  alone on its model did not wait for the copies another model's requests held"). Both
  claims are guarded.
- **The verification prior on a model of routed experts that fits this card**: Inkling-2
  Mini UD-IQ2_XXS with its DSpark draft (`dspark-Inkling-2-Mini-Q8_0.gguf`), measured as
  in the third round (`--spec-draft-fixed --draft-tokens k --no-lookup`, 120 tokens, the
  median verification, two runs each): 12.4 to 12.6, 15.4 to 15.5, 19.3 to 19.8, 22.3 to
  22.6, 24.8 to 25.5, 27.8 and 29.8 to 30.5 ms at k = 1 to 7 against 9.0 for a plain step
  (111.1 to 111.5 tok/s plain; 82.9 to 84.2, 81.0, 72.4 to 74.7, 65.3 to 65.5, 59.7 to
  60.8, 53.6 to 54.4 and 48.8 to 50.0 with k drafts, 41% of them accepted at k = 3:
  drafting loses at every length here). That is 1.39, 1.72, 2.18, 2.50, 2.80, 3.10 and
  3.36 plain steps at 2 to 8 tokens, where the table (`spec_cost::CUDA`, a dense model's)
  says 1.06 to 1.76 and Qwen4-35B-A3B on an RTX PRO 6000 measured 1.39 to 2.38. The table
  stays: the policy measures each length in its first rounds and then drafts in 14 of 370
  rounds, 106.5 to 106.6 tok/s for 110.2 to 110.4 plain over 400 tokens (two runs each),
  which is what trying costs, whatever the prior. No Qwen model of routed experts with a
  draft fits beside the card's other process (the smallest files of Qwen3.5 / 3.6-35B-A3B
  are 10.1 to 10.7 GB).

Not run in this round: the release of Inkling-2 (18.3 GB) and UD-IQ3_XXS, the
self-measuring hint on aarch64 and under the fragmentation of the first rows of the table
above. More than 16 requests, Gemma and drafted sessions on a full card are the
[fifth round](#a-fifth-round-what-the-fourth-left)'s.

##### A fifth round: what the fourth left

December 17, the same card (an RTX 5080, 16 GB, 1.9 GB of it another process's), load
averages of 9 to 13.

- **Sessions that decode with a draft.** A session with a DSpark draft holds three device
  copies of KV caches, the target's and one for each of the draft's two plans (context and
  block), one with an MTP layer two; only the target's took part in the room rule. An idle
  session now gives all of them at once (`DsparkDecoder::release_kv_copies`), and a request
  that waits for one copy's memory holds none of the others (`gpu::decode::beside`) and
  waits for the room of all it let go. `tests/cuda_kv_room_draft.rs`, the tiny Qwen3.5 with
  a DSpark draft and with its MTP layer: on a card of two sessions' copies a third
  conversation took the target's copy of both idle sessions (2 copies freed, and the session
  used last had to make its own again) where one session's 3 are the room it needs; and a
  third request with room for its target copy alone waited for its draft's with that copy
  held (1,048,576 bytes on the card for the 786,432 of the two that ran), so that requests
  which each held one copy and waited for the other went on on the CPU once they all waited.
- **A copy that grows with no other request running** is made beside the old one, and the
  step did not let go of the old one first: nothing but a wait behind other requests did.
  Qwen3-8B Q4_K_M with its DSpark draft (`deepseek-ai/dspark_qwen3_8b_block7`; 9.4 GB of
  weights, 5 GB of the card left; a target copy is 1.2 GB at 4096 positions, 2.3 at 8192
  and 4.6 at 16384, the draft's two 0.16 each at 4096), `--parallel 8`, 8 requests at
  once, as many steps left to the CPU as `[cuda decode: no VRAM for the KV caches]` of
  `OXINFER_GPU_PLAN_DEBUG` counts:

  | | | on the CPU | all done after | tok/s in all | waits for room | longest pause |
  |---|---|---|---|---|---|---|
  | prompts of 3.4k tokens, replies of 400, three runs | before | none | 45.1, 34.6 and 34.8 s | 70.9 to 92.5 | 0, 2 and 2 | 1.3 s |
  | | now | none | 46.6, 35.3 and 35.2 s | 68.7 to 90.8 | 0, 1 and 1 | 0.7 s |
  | the same prompts, sampled replies of up to 1500 | before | none | 109.1 s | 93.6 | 20 | 60.8 s |
  | | now | none | 103.0 s | 106.5 | 17 | 74.2 s |
  | prompts of 7k tokens, greedy replies of up to 1400, a server just started | before | 5 of 8 replies, 741 steps | 286.7 s | 34.5 | 8 | 206.8 s |
  | | now | none | 230.3 s | 43.0 | 8 | 201.4 s |

  In the last run the five replies that passed 8192 positions each ended alone on the
  model, found no memory for 4.6 GB beside their 2.3, and decoded their last 25 to 210
  tokens on the CPU (those replies at 5.5 to 34.6 tok/s from their first token on, pauses
  included; the three others at 70.9 to 83.2). A
  request now lets go of its own copies before it asks whether another request runs
  (`CudaPlan::await_kv_room`): the larger copy alone fits and the host's caches are copied
  up again (`grows_alone` of the test: 50 failed copies before, none now). What stays: a
  card that holds two such sessions serves eight in turn, so a reply pauses for as long as
  the replies before it take (up to 201 s here), on the device.
- **Gemma on a full card** behaves as Qwen (the same `Slot::release_kv`): Gemma 4 E2B
  Q4_K_M (`unsloth/gemma-4-E2B-it-GGUF`, 2 GB of the card; a session of 14,656 tokens is
  0.58 GB there, so 8 prompts of 15k tokens do not fill it), `--parallel 8`, 8 prompts of
  49,860 tokens (2.3 GB a copy) with greedy replies of 534 to 689 tokens: no step on the
  CPU, no wait, 3 idle sessions' copies freed, the card at 15.4 GB, all done after 554.7 s
  (the prompts read one after the other, 69 s each at 720 tok/s; the replies at 89.1 to
  93.1 tok/s, first tokens after 62.0 to 548.0 s).
- **More than 16 requests** (Inkling-2 Mini UD-IQ2_XXS, 9.2 GB of the card with its
  first session, `--parallel 32`, 32 requests at once without `max_tokens`): no crash, no
  refusal, no pass on the CPU, and every request finishes. Nine start within 2.1 s, the
  card's room; the others are given a place in the order they came as replies end.

  | 32 requests | tokens | all done after | tok/s in all | first token, median / longest | longest pause in a reply | tok/s each | waits for room |
  |---|---|---|---|---|---|---|---|
  | "in about 150 words", sampled (replies of 787 to 2,760 tokens) | 47,543 | 253.9 s | 187.3 | 105.5 / 211.7 s | 6.7 s | 20.3 to 37.1 | 25 |
  | essays that reach 4096 tokens, lints compiling beside them | 108,951 | 819.9 s | 132.9 | 358.1 / 749.5 s | 36.9 s | 14.3 to 58.2 (six started at once, the seventh after 201.2 s) | 56 |

  What it costs is the first token of the requests past the card's nine places: they wait
  for a reply to end (33.6 s for the tenth of the short replies, 211.7 s for the last),
  shown as `queued`, then as waiting for room.
- **A card another process fills** sent a model to the host for good, silently: a weight
  is sent to the device only while the card keeps 512 MB free beside it, a weight that was
  not sent was remembered as one the device cannot take, the decode plan built over the
  weights was then None, and that was remembered too. The engine decoded on the host for
  its life (the host's speed and the host's bits), and only `OXINFER_GPU_PLAN_DEBUG` said
  so. A plan itself is small beside that reserve: 2 MB for a one-token step and 17 MB for
  8 tokens of Qwen3-8B, 348 MB for its prompt plan of 512 tokens (123 MB for its draft's),
  2 and 194 MB for Gemma 4 E2B, under 1 MB and 27 MB for the tiny Qwen3.5 of the tests.
  Now (`gpu::decode::with_room`):
  - a weight or a plan that finds no memory is not kept as impossible. The idle sessions'
    device copies are freed first and the build tried again at once; with no room still
    the plan is None for 2 s (`PlanCache::RETRY`; the weights are not sent again meanwhile,
    since sending one prepares it on the host first), and a session that decoded on the
    host goes to the device at its next request once there is room;
  - it is said: `[device: no room for the decode plan (N MB free): decoding on the host
    until there is]` on stderr when it begins and a line when a plan is built again, and
    `decode` beside `device` in a model's entry of `GET /api/web/activity`
    (`"host: no room on the device for the decode plan (N MB free)"`, the process's last
    such plan);
  - `OXINFER_REQUIRE_PLAN_ROOM=SECONDS` has a plan without room wait that long and then
    panic with that message. The integration tests set it to 30 (`tests/isolate`), so that
    one comparing a device's replies fails for the card and not for a reply's bits.

  `tests/gpu_qwen4_reuse.rs` beside the server above while it ran the 32 requests (the
  card at 14.9 to 15.3 GB, 508 to 512 MB free): 8 of 8 runs found no room for the tiny
  model's weights (`OXINFER_REQUIRE_PLAN_ROOM=0`: each fails at once with the message),
  which is 8 runs decoding on the host before, 2 of 6 of them failing on a reply's bits as
  measured beside another job; with the 30 s it sets itself, one run beside the essays
  waited for the room the server left now and then and passed in 76.0 s for 7.3 with the
  card free. `tests/cuda_plan_room.rs` holds it with `cuda::set_plan_room(false)` standing for
  the full card: the host decodes and it is told, a second request at once builds nothing,
  the request after 2.2 s with room decodes on the device, and a room hook that gives room
  has the plan built at the first request. Not covered: the plans a DSpark draft and
  Inkling-2 keep for themselves (built once, not through `PlanCache`), a request waiting
  for the plan's room instead of decoding on the host meanwhile (nothing of this process
  frees a card another process holds, so the wait would have no end to count on), and
  `decode` is the process's state, not each model's.
- **The Status view** showed a request waiting for memory as "Waiting for another
  request's turn". Its `turn` is now `{"waiting_for": "room", "requests": N}`, N the other
  requests of its model that run and do not wait for room themselves, and the view reads
  "Waiting for room on the device: N other requests of this model hold it" (without the
  count when none runs: the room is another model's).

Not run in this round: the release of Inkling-2 (18.3 GB) and UD-IQ3_XXS, DSpark and MTP
sessions of a real model with every request waiting at once (the tiny models' test holds
that case), two models' requests sharing a card (a request alone on its model does not
wait for another model's), `decode` of `GET /api/web/activity` on a live server, the web
page's own smoke tests (they exercise the WebAssembly build, which this did not change).

##### A sixth round: what the fifth left

December 17, the same card (an RTX 5080, 16 GB, 1.9 GB of it another process's), load
averages of 5 to 9; the binaries built with `--profile ci`.

- **A request waits for its plan's room.** A decode plan, or a weight it reads, that found
  no memory on the card left its request decoding on the host until a later request built
  the plan. A server now has the request wait (`gpu::decode::build_waiting`): out of its
  model's turn, shown as `"turn": {"waiting_for": "room", ...}` with the request and as
  `decode: "waiting: no room on the device for the decode plan"` with its model, the plan
  tried again every half second and whenever an idle session gave its copy. The wait is
  bounded by `plan_room_wait` (`--plan-room-wait SECONDS`, 120 by default; 0: no wait, as
  the library and `oxinfer run` do):
  - while other requests of the server run, of any model, the room is theirs as a rule and
    comes back when they end: up to the whole bound;
  - with no other request running the room is another process's, and nothing here gives it
    back: **15 s at most** (a job that is ending), then the steps run on the host with the
    stderr line and `decode: "host: ..."`. That is the choice made between waiting and
    refusing: a request is not refused for what another program does, it waits a short
    while and then runs slowly, and it is said. The model's next requests do not wait again
    (the plans are tried every 2 s as before) until one of its plans was built.

  Measured with a second server holding the card (Inkling-2 Mini and five sessions: 14.6
  GB used, 0.5 GB free) beside a test server with Llama-3.2-1B and Qwen3.5-4B Q4_K_M
  (`--plan-room-wait 30`): the first request of Qwen3.5-4B waited 15 s (`turn` and `decode`
  as above, read every 2.5 s) and wrote its 60 tokens on the host, 19.7 s in all; the next
  one did not wait (2.7 s, 22.3 tok/s, the host's speed); the one after the other server
  was stopped decoded on the device (0.5 s, 125.5 tok/s; `decode: null`, `[device: room
  for the decode plan again: decoding on the device]`). `tests/cuda_plan_room_wait.rs`.
- **What a model builds once for itself** is under the same rule (`gpu::decode::RoomCell`):
  a DSpark draft's block, context and prompt plans, and Inkling-2's device engine (its
  weights on the card). Beside a full card they were none for the model's life. Inkling-2
  goes to the device at its next request once there is room; a DSpark draft's plans are
  built by the next conversation's decoder (a draft session is shaped for the device or
  for the host when it is made, so a conversation that started on the host ends there).
  A model that does not fit the card at all (Inkling-2's weights against the card's whole
  memory) is not tried again.
- **`decode` is each model's.** `GET /api/web/activity` told the process's last plan
  without room with every loaded model. Each model now tells its own (the plan it asked
  for last: `gpu::decode::room_note`), and the Status view shows it under the model's
  device: "Decoding on the host: no room on the device (N MB free)" or "Requests wait for
  room on the device". On the test server above, read while it ran: Llama-3.2-1B
  `host: ... (511 MB free)` with Qwen3.5-4B not loaded, then Qwen3.5-4B `waiting: ...` and
  `host: ... (476 MB free)`; both `null` once the other server was gone; and, the card
  filled again while Llama wrote a reply of 4,000 tokens on the device (`null`), Llama
  `host: ... (438 MB free)` beside Qwen3.5-4B `host: ... (476 MB free)`. (The page itself
  was served from the rebuilt bundle; its line was not looked at in a browser.)
- **The card is every model's.** The idle session that gives its copy is the least
  recently used of all the models' (`gpu::decode::add_idle_hook`; each pool gave its own
  in the order the pools were made, so the model loaded first lost copies it had just
  used), a request alone on its model waits while another model's requests hold the card
  (`batch::others_running_anywhere`; it went on on the CPU at once), and Inkling-2 asks the
  other models' idle sessions too. Qwen3.5-4B Q4_K_M (`--parallel 8`) and Llama-3.2-1B
  Q4_K_M on one server, three waves of 8 requests of Qwen and 1 of Llama at once, each
  with a prompt of 900 numbered notes (a copy of 2 GB for Qwen's session, 1.0 GB for
  Llama's at 16,384 positions) and a reply of 19 to 300 tokens:

  | | steps on the CPU | wave 3 done after | Llama: first token, tok/s | Qwen: first tokens, tok/s each | copies freed, waits |
  |---|---|---|---|---|---|
  | before | 57 (Llama's, in wave 3) | 115.4 s | 79.9 s, 27.3 | 84.4 to 114.7 s, 112.6 to 121.8 | 22, 2 |
  | now | 0 | 35.2 s | 22.8 s, 263.7 | 8.4 to 34.1 s, 116.6 to 122.2 | 32, 9 |

  (Waves 1 and 2 fit in both: done after 65.5 and 38.3 s before, 59.3 and 37.5 s now,
  Llama's reply at 262 to 275 tok/s.) In wave 3 before, Llama's request found no memory
  for its copy with all of Qwen's held, read its prompt on the CPU for 78 s, and the
  eight requests of Qwen stood behind that pass: all nine were late.
  `tests/cuda_kv_room_models.rs`, two pools of the tiny Qwen3.5.
- **Drafted sessions of a real model with every request waiting.** Qwen3-8B Q4_K_M with
  its DSpark draft (9.6 GB of the card with a first session), `--parallel 16`, to see
  whether requests that each hold one copy and wait for another's still end on the CPU
  (the tiny models' test holds that case):

  | | on the CPU | all done after | tok/s in all | first token, median / longest | waits for room | copies freed | longest pause in a reply |
  |---|---|---|---|---|---|---|---|
  | 8 prompts of 420 notes, greedy replies of 1400 tokens (past 8192 positions: a copy of 4.6 GB, one session at a time) | none | 218.5 s | 51.3 | 106.4 / 197.9 s | 6 | 43 | 1.4 s |
  | 16 prompts of 200 notes, sampled replies of 1320 to 1500 tokens | none | 292.7 s | 81.1 | 135.0 / 275.0 s | 17 | 61 | 2.0 s |

  No step on the CPU, no request stuck, no reply paused for more than 2 s once it had
  begun (66.5 to 75.4 and 58.7 to 90.1 tok/s each): the case did not show, and nothing was
  changed for it. What shows is the card's size: its 5 GB serve one or two such sessions
  at a time, so the requests are answered one after the other (a first token every 15 to
  30 s) and the last waits 198 and 275 s for its first token, shown as waiting.
- **Places taken in turns** (`place_rotate=N`, `--place-rotate N`; Inkling-2, whose
  sessions live on the card). A place is held to the end of its reply, so with more
  requests than places the first token of a request past them comes when a reply ends.
  With turns, a reply that has had its place for N tokens while a request waits for one
  gives it up between two passes (its session goes to the host, 0.2 to 0.3 s, and comes
  back the same way) and waits in the line for its next turn; the requests waiting for a
  session stand in that line with the ticket of their first refusal, and ask again at once
  when a place is free. Inkling-2 Mini UD-IQ2_XXS, `--parallel 32`, 32 requests at once
  without `max_tokens`, the same seeds in every run (so the same tokens):

  | 32 requests | turns | tokens | all done after | tok/s in all | first token, median / longest | longest pause in a reply | tok/s each | places given up |
  |---|---|---|---|---|---|---|---|---|
  | "in about 150 words", sampled (replies of 403 to 2,813 tokens) | none | 35,751 | 189.1 s | 189.0 | 50.9 / 155.9 s | 7.6 s | 22.6 to 45.0 | 0 |
  | | of 1024 tokens | | 191.9 s | 186.3 | 44.3 / 117.6 s | 85.1 s | 8.8 to 29.4 | 0 |
  | | of 512 tokens | | 206.3 s | 173.3 | 41.0 / 80.9 s | 81.0 s | 6.3 to 38.6 | 43 |
  | essays that reach 4,090 tokens | none | 130,910 | 783.4 s | 167.1 | 225.5 / 659.3 s | 45.0 s | 18.1 to 34.9 | 0 |
  | | of 1024 tokens | | 1,105.9 s | 118.4 | 220.9 / 953.5 s | 261.3 s | 4.3 to 26.8 | 57 |

  With replies that end within a turn or two, turns of 512 tokens halve the longest wait
  for a first token (155.9 to 80.9 s) and take a fifth off the median, for 8% of the
  total (each place given up stops the model for about 0.4 s, the session's way down and
  up), and every reply that gives its place stands still for a whole round of the others
  (81 s where the longest pause was 7.6 s). Turns of 1024 gave no place up in that run: on
  a full card a reply already stops every 512 tokens for the room of its next step, and
  its turn is counted from where it went on. What they changed is the line: the new
  requests stand in it ahead of the replies that came to wait after them, where a new
  request was given a place only when no reply waited (the longest first token 117.6 s
  for 155.9, pauses of up to 85 s). With replies that all grow past what the card holds
  together, that does harm: more sessions are alive at once than the card holds grown,
  the first tokens come no sooner in the middle (220.9 s for 225.5; six requests start,
  the seventh after 72 s for 212 s without turns, the last after 953 s for 659 s), each
  reply stands still for up to 261 s, and the whole takes 41% longer (29% fewer tokens a
  second; 57 places given up, 83 sessions moved to the host for an older request, 121
  without turns). So **the default stays 0**: a place is held to the end of its reply,
  and a new request is given one when no reply waits. `place_rotate=512` is for a server
  whose requests are many and short, where a first token matters more than a steady
  stream. Turns of 512 tokens were not measured on the essays.
  `tests/cuda_inkling_rotate.rs` (the tiny Inkling-2 on a card of two places: the third
  request's first token comes when a reply has ended without turns, and while both are
  still being written with turns of 48 tokens; every reply is its conversation's alone).

##### A request left to the host

December 18, the same card (an RTX 5080, 16 GB, 1.9 to 2.2 GB of it another process's).
Three ways a request still ended on the host without a word, or after a wait that an idle
model of the same server made pointless:

- **Idle models give the card too.** Room for a decode plan, for the weights it reads or for
  a session's copy of its caches was asked of the idle sessions (their copies), then
  waited for. What is asked last now is the server's least recently used idle model on the
  device (`gpu::decode::add_model_hook`, `Registry::free_device_model`; "unloaded m1 (2.7
  GB) to make room on the device for a request of another model"): the models a request
  used first, since a model that was only loaded may hold next to nothing there. It comes
  back at its next request, a load. Six Qwen3.5-4B Q4_K_M preloaded with the load's check
  off, requests of 96 tokens to four of them (the card at 14,659 MiB), then to the fifth:
  **0.86 s on the card, where it waited 15 s and wrote its reply on the host (19.2 s)**;
  the sixth 0.87 s, and the first, unloaded for them, 1.8 s with its load. A model in use
  is never unloaded, and a batched step does not unload one for a row.
- **A request left to the host says so.** Where the room cannot be made (nothing idle, or
  the weights and the copy together are more than the card) the request runs on the host,
  as before, and now tells it in four places, once a request (`batch::on_host`):
  - stderr: `[device: no memory for the copy of the session's KV caches (3520 MB for 8192
    positions): this request runs on the host where the device had no room]`, or `no room
    for the decode plan (N MB free)`;
  - the request's entry in `GET /api/web/requests` and `/api/web/activity`: `"host": "no
    memory for ..."` beside `turn`, kept in the finished requests (`recent`);
  - `GET /health` and `GET /api/web/activity`: `"host_fallbacks": {"count": N, "last":
    "...", "seconds_ago": S}`, the requests of this process that ran on the host for want
    of room (`/health` stays `ok`: nothing is wrong with the device);
  - the response: `usage.host_fallback` with the reason (absent otherwise), and
    `Stats::host` for the library's caller.

  Gemma 4 26B-A4B UD-IQ2_XXS with a prompt of 8,000 tokens on that card (3.5 GB of copies
  beside 9.9 GB of weights) is such a request: read on the host at 386 tok/s, with the
  line above where nothing was printed.
- **A long prompt's time on the host was page faults**, not the card and not the transfer:
  [Gemma 4 26B-A4B](gemma-4-26b.md) at 4,000 tokens, 1,228 to 1,414 tok/s in a new session
  and 7,888 to 7,897 in a session that starts over in its own caches, which is what a
  server's request that shares nothing with its session's now does for the Gemma family
  too (`Model::renew_session`).

`tests/cuda_host_fallback.rs` (the tiny Qwen3.5 with `cuda::set_kv_budget` and
`cuda::set_plan_room` for the card's memory: a request without memory for its copies says
so once, in its statistics, to the hook and in the count, and not when it runs on the
device; an idle model is unloaded for a plan without room and the request is the device's;
through a server, the second model's request has the first unloaded and neither `usage`
nor `/health` tells of a fallback, and with a card that stays full all of them do).
Not done: the copy of a session's caches is still sized for the whole context at once
(powers of two), so a prompt whose copy does not fit runs on the host as a whole rather
than up to where the card ends.

##### Requests that come together

December 18, a DGX Spark (GB10), Qwen3.8-27B UD-Q4_K_M, `serve --parallel 24 --prompt-cache
none --model m=FILE,device=cuda,draft=none,lookup=0,mtp=0`: 8, 16 and 24 streamed greedy
requests of 64 tokens sent at once to a server just started (`tools/bench/serve_burst.py`),
with prompts of about 130 and about 1,940 tokens that are all different, that share
everything but the user's last line (a system prompt), or that are one prompt.

Their prompts were read one after the other, and a pass of this model costs a read of its
weights whatever it holds: 113 ms for the 3 tokens every conversation starts with, 225 ms
for 125 tokens, 72 ms for the last token (a pass of its own by the rule of the cuts), and
72 to 110 ms for a decode step of up to 8 rows. A new prompt of 130 tokens is those three
passes, 0.41 s, a batched step of the running replies went between two prompts, and the
last of 24 requests had its first token after 12.3 s, whether the 24 prompts were
different or the same one. What a server does about it now:

- **A prompt's last token is a row.** It is read as a decode step
  (`generate::prompt_row`): a row of the next batched step of the requests that decode,
  so 8 requests' last tokens cost one read of the weights and not 8, and the reply goes
  on in the same steps without taking the turn again. Among the rows that wait, those of
  first tokens go before the rows of replies that have theirs (`batch::first_step`: with
  more than 8 requests decoding a first token stood behind every older row, 0.57 s for
  0.1). The row gives the logits of the head a prompt's own pass ends with, over the
  step's hidden state (`batch::prompt_head`): the head inside a step is another kernel on a
  device, and its last bits differ (1 of 24 requests began "Tacking" as a row where it
  began "The" alone). A request alone on the server reads the token the same way. Not
  Inkling-2 on a device, whose rows give no hidden states: its prompts keep the pass.
- **What several waiting requests start with is read once** (`prompt_share=GiB`, default 4
  and an eighth of the free memory at most; `src/prompt_share.rs`). The request that has
  the model looks at the prompts of the requests waiting for it; where others start as it
  does (16 tokens or more, at one of its own cuts: the system prompt, the whole prompt
  but its last token) it keeps the session's state there in memory, and each of the others
  restores it in place of reading: 166 MB at 134 tokens, kept in 0.10 to 0.12 s and
  restored in 0.07 s where the pass took 0.23 to 0.34; 389 MB at 1,920 tokens, kept in 0.24
  s and restored in 0.10 s where the pass took 2.5 s. A state is freed when the last
  request waiting for it has taken it. A restored state is the bytes the reader's session
  held, as a session restored from the prompt cache is, so the reply is the one the
  request gets alone. Qwen4 can share these snapshots too. Sessions without snapshot
  support, including Inkling-2 on CUDA, read each prompt themselves.
- **Short prompts go before a step that waits** (`prompt_burst=MS`, default 250): a batched
  step that is ready lets the short jobs that wait (256 prompt tokens or fewer left, a
  restore) go first while its rows have waited less than twice what the last step took,
  250 ms at most, so that the requests that come together join the steps together. One
  step went between two prompts before (`prompt_burst=0`).

First token after (min / median / max, seconds) and tokens a second in all, before (master
of December 17) and after; every reply of every run is the text its request gets alone on
the build before (288 replies against 96 references made by master's binary):

| prompts | requests | before: first token | tok/s | after: first token | tok/s |
|---|---|---|---|---|---|
| all different, 125 to 140 tokens | 8 | 0.43 / 2.37 / 3.89 | 49.7 | 0.44 / 2.32 / 3.73 | 51.2 |
| | 16 | 0.43 / 4.15 / 7.93 | 52.1 | 0.43 / 4.16 / 7.46 | 53.8 |
| | 24 | 0.43 / 6.52 / 12.31 | 52.0 | 0.46 / 6.10 / 11.11 | 54.5 |
| one system prompt, 133 to 135 tokens | 8 | 0.44 / 2.57 / 4.09 | 49.5 | 0.57 / 2.03 / 2.57 | 57.0 |
| | 16 | 0.45 / 4.37 / 8.18 | 51.1 | 0.56 / 2.99 / 4.52 | 61.1 |
| | 24 | 0.45 / 6.39 / 12.47 | 51.6 | 0.58 / 4.14 / 6.78 | 61.5 |
| one prompt, 135 tokens | 8 | 0.43 / 2.56 / 4.03 | 50.7 | 0.60 / 1.61 / 1.61 | 64.6 |
| | 16 | 0.44 / 4.68 / 8.57 | 51.2 | 0.57 / 2.09 / 2.60 | 68.7 |
| | 24 | 0.45 / 6.49 / 12.57 | 51.8 | 0.59 / 2.60 / 3.60 | 69.5 |
| all different, 1,915 to 1,943 tokens | 8 | 2.54 / 31.61 / 53.46 | 8.8 | 2.56 / 31.68 / 53.54 | 8.8 |
| | 16 | 2.56 / 60.08 / 111.41 | 8.6 | 2.59 / 59.40 / 110.62 | 8.7 |
| | 24 | 2.54 / 88.03 / 167.80 | 8.8 | 2.55 / 88.05 / 168.26 | 8.7 |
| one system prompt, 1,941 to 1,943 tokens | 8 | 2.56 / 31.34 / 53.16 | 8.8 | 2.88 / 4.53 / 5.77 | 40.2 |
| | 16 | 2.56 / 60.72 / 111.35 | 8.8 | 2.90 / 6.14 / 8.97 | 46.9 |
| | 24 | 2.58 / 89.65 / 169.79 | 8.8 | 2.95 / 7.71 / 12.11 | 49.7 |
| one prompt, 1,943 tokens | 8 | 2.54 / 31.61 / 53.41 | 8.8 | 2.84 / 4.08 / 4.58 | 45.0 |
| | 16 | 2.56 / 60.61 / 111.45 | 8.8 | 2.83 / 4.61 / 6.13 | 52.6 |
| | 24 | 2.55 / 89.74 / 169.67 | 8.8 | 2.87 / 6.15 / 8.20 | 54.1 |

- A request alone, before and after: 0.33 to 0.45 s and 0.32 to 0.46 s to the first token
  with the short prompts (12.5 and 12.6 tok/s with the prompt's time), 2.5 to 2.6 s with
  the long ones (8.7 and 8.6 tok/s). The 72 lone replies of the build after are the files
  of the build before.
- The request that reads for the others pays for keeping the state: its first token comes
  0.12 to 0.15 s later with the short prompts and 0.3 to 0.4 s later with the long ones
  (the min column). No total is lower than before.
- Without the share (`prompt_share=0`) the shared and identical short prompts are the
  different ones again (24 requests: 0.44 / 6.13 / 11.30 s, 54.3 tok/s) and the long shared
  ones the table's left side (8 requests: 2.59 / 31.58 / 53.55 s, 8.7 tok/s).
- With `prompt_burst=0`, 24 requests: 0.44 / 6.05 / 11.12 s different (the same: a step
  takes 0.1 s, so the wait ends before a prompt of 0.34 s does), 0.55 / 4.26 / 7.62 s with
  one system prompt and 0.60 / 3.07 / 5.32 s with one prompt (the last first token 0.8 and
  1.7 s later than with the default).
- **Long prompts that are all different gain nothing**, and are the case left. A prompt
  with more than 256 tokens to read waits while a reply decodes (`decode_share`, above), so
  24 such requests run one after the other: each reply is written at its lone speed (13.3
  to 13.5 tok/s each) while the others wait, 8.7 tok/s in all, the last first token after
  168 s. `decode_share=0` on the same requests: 2.56 / 33.61 / 62.28 s to the first token
  and 18.7 tok/s in all at 24 (2.57 / 12.99 / 20.78 s and 18.6 at 8), with replies that
  crawl beside the prompts being read (0.8 to 3.4 tok/s each at 24, 2.6 to 9.5 at 8). The
  default was left at 90, the rule that a reply waits rather than crawls; a server whose
  requests come in bursts of long prompts and whose clients want the whole sooner sets
  `decode_share=0` on the model.

On an M3 Ultra the same holds on Metal and on the CPU (Qwen3-8B Q4_K_M, `--parallel 8`, 8
requests of 64 tokens at once, release builds of master and of the branch; first token min
/ median / max, tok/s in all; every reply its request's alone on master):

| device, prompts | master | after | steps of 8 rows, master and after |
|---|---|---|---|
| Metal, one system prompt, 132 to 134 tokens | 0.20 / 1.07 / 1.78 s, 102.1 | 0.21 / 0.59 / 0.89 s, 126.9 | 38 of 68, 40 of 67 |
| Metal, one system prompt, 1,940 to 1,942 tokens | 1.47 / 9.49 / 15.98 s, 27.2 | 1.56 / 2.67 / 3.56 s, 68.7 | 0 of 391 (one row each), 46 of 67 |
| Metal, all different, 127 to 132 tokens | 0.19 / 1.04 / 1.69 s, 110.2 | 0.20 / 1.04 / 1.67 s, 110.9 | 57 of 71, 58 of 71 |
| CPU, one system prompt, 132 to 134 tokens | 0.58 / 2.96 / 4.81 s, 57.9 | 0.59 / 1.32 / 1.90 s, 94.8 | 37 of 67, 39 of 70 |
| CPU, one system prompt, 1,940 to 1,942 tokens | 7.10 / 40.35 / 65.99 s, 6.5 | 7.16 / 9.35 / 11.15 s, 25.2 | 0 of 379 (one row each), 41 of 66 |
| CPU, all different, 127 to 132 tokens | 0.51 / 2.55 / 4.16 s, 70.6 | 0.50 / 2.49 / 3.99 s, 72.8 | 58 of 70, 58 of 71 |

(A request alone: 0.07 to 0.20 s to the first token and 106 to 109 tok/s on Metal, 0.16 to
0.57 s and 44 to 45 tok/s on the CPU.) A tiny model does not show any of this by itself: its
reply of 8 tokens takes 1 ms on that machine, inside the 23 ms the replies have after a
prompt of 483 tokens (`decode_share`), so every reply is over before the next prompt is
read and no step has two rows. The tests therefore hold the steps until every request's
first row waits (`Group::hold_steps`, `Group::rows_waiting`) and assert that the first
step has them all (`GroupStats::widest`).

`tests/cuda_prompt_burst.rs` (the tiny Qwen3.5, Gemma and Inkling-2 on a CUDA device: 8
requests held until all wait, then let go together; each reply's tokens and the bits of
its log-probabilities are its request's alone on a server and on an engine of its own;
with the share on, the system prompt is kept once and 6 requests restore; nothing kept
outlives its waiters; the first step has the 8 rows), `prompt_share::tests` and
`batch::tests::a_first_token_goes_before_older_rows` and
`a_row_given_with_the_turn_runs_before_the_next_prompt` (the scheduler on a toy model),
`engine_pool::tests::a_burst_shares_its_prompts_and_matches_alone_qwen` and `_inkling` (the
same burst on the CPU). `OXINFER_PROMPT_ROW=0` reads every last token as a pass again.

**Prompts of different sessions as rows of one pass** (`prompt_rows=N`, default 512 tokens
a pass, `0` off; `batch::prompt_run`, `TextLm::forward_runs`): a request with 256 tokens or
fewer left to read registers its pass instead of running it, the scheduler grants one pass
for all that wait of the same model and class (`Grant::Runs`), and one batched step goes
between two such passes so that the requests just read give their first token
(`batch::tests::prompts_that_wait_together_are_one_pass`,
`a_step_goes_between_two_prompt_passes`). A family takes part by giving a pass over several
sessions whose rows are each session's own bits; the default reads them one after the
other. Mistral 5 on CUDA is the one that has it so far, with figures and what it does not
buy (the median first token of prompts that share nothing) under
[Mistral 5](mistral-5.md#speed); `tests/cuda_mistral5.rs` holds 8 requests through a pool
to their replies alone at `prompt_rows` 512, 100 and 0. For the other families 24 different
prompts of 130 tokens are still 48 passes one after the other (the 3 tokens every
conversation starts with, 0.11 s each time, and the rest, 0.23 s), which is the 11 s of the
table's third row. The decoders with a
drafter (`mtp=1`, a DSpark draft) read their prompt's last token as a pass of their own (they
take the shared states as the others do; not measured with shared prompts). The state kept for the others is a copy in memory, taken
and restored through the host (0.1 to 0.24 s to keep, 0.07 to 0.1 s to restore): a copy on
the device was not tried.

DeepSeek V4.1 on Metal batches its decode steps the same way (`Plan::pass_each` of
`src/metal_ds41.rs`, up to 16 rows): the matvecs over all the rows on the exact multi-token
kernels, everything that touches a session's state (its window, its compressed entries, its
indexer's scores, its engram rows) for each row on that session's own device caches at its own
position, and the experts the rows miss read together. A row is its session's one-token step
bit for bit (`deepseek4::v41::gpu::tests::gpu_batch_matches_steps`: four sessions at different
positions, a changing set of them, a rollback and a CPU step in between;
`tests/deepseek41_dspark_metal.rs`: four conversations at once through `oxinfer::batch`). On the
CPU (and on CUDA, where V4.1 has no decode plan) the sessions' steps still run one after the
other. `OXINFER_DS41_BATCH=0` runs them one after the other on Metal too. On the 433 GB 1214
checkpoint, streamed, the gain is small, because a step there waits for the experts it reads
from storage and each conversation routes to its own:
[the measurements](deepseek-v4.md#image-input) ("Requests in parallel").

**A seed gives the same tokens with any drafter.** Every speculative round (prompt lookup, a
DSpark draft, an MTP head) commits at each position the token the sampler draws from the
target's logits there, with the generator's next uniform, and accepts a draft when it is that
token (`lookup::accept`): one draw per token, as plain decoding, whatever was drafted and
however many drafts a round verified (cost-aware rounds choose their lengths from measured
times). So for a seed and a prompt the reply is the one of `draft=none,lookup=off`, request
after request and turn after turn: `lookup::tests::sampled_lookup_matches_plain_decoding`,
`dspark::tests::sampled_dspark_matches_plain_decoding`,
`qwen::tiny::tests::sampled_mtp_matches_plain_decoding`,
`engine::tests::drafts_keep_a_seeds_tokens` (the tiny Inkling-2 with its drafter, DeepSeek V4
and V4.1 and Qwen3.5 with DSpark drafts, Qwen3.5 with MTP; fixed and cost-aware rounds), and
through the server `deepseek41_seeded_replies_repeat` and
`deepseek41_seeded_replies_repeat_with_a_draft` (`tests/server.rs`). A draft model draws its
drafts with the uniforms the target's draws will take (peeked, not taken), so a draft is the
target's token wherever the two distributions agree. This holds where the verification pass
gives the logits of one-token steps bit for bit (the CPU, the exact Metal kernels); fast
verification on a GPU and tokens drawn on the device round differently, as above. The Gemma 4
assistant drafter's loop is greedy: a request that samples or has a repetition penalty decodes
plainly instead (it used to get the greedy reply).
DeepSeek V4, streamed models and sessions with
interventions run their decode steps one after the other, in turns (still interleaved with the
other requests' prompts). `OXINFER_BATCH_TRACE=1` says why a Qwen model's rows were not taken
(`batch: N rows one after the other (...)`).

**The sessions' memory.** Each session's caches grow with its conversation (Inkling-2-Mini at 128k
tokens: about 4 GB each), and an idle session keeps them for the next turn of its client. The
sessions of all chat models together may hold `--session-cache-gb` (default `auto`: a quarter of
the machine's memory, at least 2 GB; `none`: no limit): after a request, while they hold more,
the least recently used idle session lets go of its caches, the most recently used one kept.
With a prompt cache (`--prompt-cache`) the conversation is stored there first (unless it already
is), so that when its client comes back it is restored from the disk instead of read again; it
is read again otherwise. While the system is short of memory (other programs' demand included)
idle sessions let go of their caches whatever the budget, the least recently used first, before
idle models are unloaded. The caches counted are the KV caches on the host and their device
copies, recurrent states and checkpoints (Gemma / Llama, Qwen3 / 3.5, Inkling-2, DeepSeek V4;
other families' sessions are let go of only under memory pressure). The Status view's
`session_cache` (`GET /api/web/activity`) has the bytes held and the budget.

| key | where | |
|---|---|---|
| `parallel` | `--parallel`, server option, model option | sessions of each chat model (default 4) |
| `max_batch` | model option | most rows of a batched step (default 8) |
| `batch_fast` | model option | batched steps of 5+ rows on the fast kernels (default off; Metal has such kernels; CUDA's rows are exact, each weight read once for the step, unless `OXINFER_CUDA_MULTI_FAST=1`, then from 2 rows: [performance](performance.md#dgx-spark-cuda-exact-rows-december-17)) |
| `decode_chunk` | model option | most prompt tokens a chunk reads, alone or beside other requests (default 0: the model's chunk). A prompt read alone takes the smaller chunks too: with 512, Llama-3.2-1B Q4_K_M on a DGX Spark reads a new prompt of 544 to 10731 tokens 4% to 11% slower on CUDA (chunks of 2048 without it: 347 ms against 329 for 5359 tokens) and as fast on the CPU, whose chunk is 512 already ([the measurements](performance.md#the-third-round-sessions-that-could-not-go-back-send-chunk-ends-december-17)) |
| `decode_share` | model option | percent of the model's time the decoding requests have while a long prompt is read (default 90; 0: one step between two chunks; at most 95) |
| `prompt_burst` | model option | the longest, in milliseconds, a batched step that is ready waits for short prompts (256 tokens or fewer left to read) to be read first: twice what the last step took, this at most (default 250; 0: one step between two prompts whatever they take): [requests that come together](#requests-that-come-together) |
| `prompt_rows` | model option | the most prompt tokens one pass reads for several requests that wait together with short prompts (256 tokens or fewer left), for the families with such a pass (Mistral 5 on CUDA); default 512, `0`: every request reads its own |
| `prompt_share` | model option | GiB of memory for what the requests of a model that wait together read once (the system prompt, a whole prompt) and restore from each other, an eighth of the free memory at most (default 4; 0: each request reads its own): [requests that come together](#requests-that-come-together) |
| `session_cache_gb` | `--session-cache-gb`, server option | memory of all sessions' caches (default `auto`) |
| `plan_room_wait` | `--plan-room-wait`, server option | seconds a request waits for room on a discrete card for its model's decode plan, or the weights it reads, before its steps run on the host (default 120; 15 at most while no other request of the server runs; 0: no wait): [the sixth round](#a-sixth-round-what-the-fifth-left) |
| `place_rotate` | `--place-rotate`, server option | tokens of its reply after which a request gives its place on a discrete card to the request that has waited longest for one (Inkling-2; default 0: a place is held to the end of the reply): [the sixth round](#a-sixth-round-what-the-fifth-left) |

The library has them as `ServerOptions::parallel` / `ServerOptions::session_cache` and
`EnginePool::new(engine, slots, BatchOptions)` (`Engine::fork` for one more session of a loaded
engine; `EnginePool::set_cache_budget` bounds a pool's sessions the same way, `trim`, `evict` and
`idle_caches` act on them directly, `Engine::cache_bytes` / `Engine::evict_cache` on one); the C
API through `oxi_server_new`'s options (`parallel=N`, `session_cache_gb=F`, model options
`parallel=`, `max_batch=`, `batch_fast=`, `decode_chunk=`, `decode_share=`, `prompt_burst=`, `prompt_share=`, `prompt_rows=`;
`BatchOptions::prompt_burst` in milliseconds and `BatchOptions::prompt_share` in bytes). `OXINFER_BATCH_TRACE=1` prints a line per batched step
(rows, gather and run times), per prompt chunk (tokens, position, the wait for the turn, run
time), per prompt's last token (a row or a step of its own) and per state kept or restored
for the requests that wait together.

### Status, cancelling and the caches

With `web=1` (`oxinfer web`) the GUI's **Status** view shows what the server is doing and acts on
it; its API is the management API's (see [docs/web.md](web.md#management-api) for the fields):

```sh
curl -s localhost:8080/api/web/activity | jq '.requests'      # running and queued requests
curl -s -X POST -H 'Content-Type: application/json' localhost:8080/api/web/requests/req-12/cancel
curl -s -X POST -H 'Content-Type: application/json' -d '{"model": "qwen"}' localhost:8080/api/web/models/load
curl -s localhost:8080/api/web/models | jq '.data[] | {id, state, load}'
curl -s -X POST -H 'Content-Type: application/json' -d '{"id": "qwen", "cancel": true}' localhost:8080/api/web/models/unload
curl -s -X POST -H 'Content-Type: application/json' -d '{"model": "qwen"}' localhost:8080/api/web/prompt-cache/clear
curl -s -X POST -H 'Content-Type: application/json' -d '{}' localhost:8080/api/web/caches/free
```

| Endpoint | |
|---|---|
| `GET /api/web/activity` | uptime and version, the requests in flight and the last 20 finished, the models with their memory, GPU memory, device and streaming caches, the process (CPU use, memory), the machine (memory, pressure), the GPU, the prompt caches |
| `GET /api/web/requests` | the requests in flight: `id`, `kind`, `model`, `stage` (`queued` while another request uses the model), `elapsed`, `tokens`, `tokens_per_sec`, `step`, `client` |
| `POST /api/web/requests/{id}/cancel` | cancels one (also a `video_...` job) |
| `POST /api/web/models/load` | `{"model"}` with a listed model's id loads that model as it is listed (with `"options"`, under those instead). `{"model": SOURCE, "id": NAME, "options"}` lists a model (a repository, `org/name:QUANT`, a path) under `NAME` and loads it; a listed `NAME` with another source or other options is replaced. The answer is `{"id", "load": {"state"}}` at once, the load runs in the background: `queued` until its thread starts, `loading` while the files are looked for and read, `waiting` while a request holds the model, `downloading` (with `file`, `done`, `total`), then `ready` (with `kind`, `seconds`) or `error` (with `error`). `GET /api/web/models` gives the same `state` and `load` per model |
| `POST /api/web/models/unload` | `{"id"}`; `"cancel": true` cancels its requests first |
| `GET /api/web/prompt-cache`, `POST /api/web/prompt-cache/clear` | the snapshots per directory and model; `{"model"}`, `{"fingerprint"}` or `{}` removes them |
| `POST /api/web/caches/free` | releases host expert caches for streamed models and split LookAtMyQuant packs |

Each loaded chat model in `GET /api/web/activity` has a `batching` object. Divide
`decode_rows` by `decode_batches` (when nonzero) for the average batch size.
`decode_widest` gives its peak. For prompts processed together, `prompt_batches`,
`prompt_rows` and `prompt_widest` count passes, requests and the most requests in
one pass. `shared_bytes` and `share_limit` give the current memory use and budget
for shared prompt states in bytes. `published` and `restored` count states made
available and times another request reused one.

For streamed weights, `stream` includes `bytes_read`, `bytes_cached` (found in
the page cache) and `bytes_evicted`. `stalls` and `stall_secs` track waits in
forward passes. `reader_secs` includes throttling in the background reader.
`throttle_secs` sums bandwidth throttling across threads. `eviction_secs`
tracks page-cache drops. These times can overlap. `parts_prefetched` and
`parts_prefetch_used` count experts read on a prediction and how many a pass
used. The counters start over when the model is reloaded.

For a split [LookAtMyQuant](lookatmyquant.md) model, the status page shows cold expert
traffic since load under **Streaming and experts**. The model's `cold_experts` object in
`GET /api/web/activity` includes `hits`, `misses`, `bytes_read` and `hit_ratio` (0 to 1,
null until the first cold lookup), summed across sessions and CPU and GPU lookups.
The `prompt`, `decode`, `preload` and `prefetch` objects each report their share
of `hits`, `misses` and `bytes_read`. For example, compare `decode.bytes_read`
before and after a request to see how much generation read from cold expert
files. Other requests on the same model also contribute to the delta.
The [split pack guide](lookatmyquant.md#options) explains the four phases.
`host_cached_bytes`, `host_budget` and `host_spare_bytes` describe the CPU cache and
its reusable read buffers. `device_bytes`, `device_slots` and `device_preloaded`
show the bytes allocated for cold experts by live CUDA or Metal plans, the capacity
in expert slots and how many of them are permanently preloaded. The allocation
includes slot padding and excludes transfer buffers.
**Free cache** releases the host entries and buffers. Device
slots and active requests keep their references. The counters reset on model reload.

A cancelled request stops at its next stopping point and frees its model for the next one: a
request waiting for its model gives up at once, a generation stops at its next token (or
denoising step, or streamed write); the prompt pass itself is not interrupted. Its client gets
status 499 with `"code": "cancelled"`, or, streamed, an error event (`data: {"error": ...}` and
`data: [DONE]` for chat and completions, `event: error` for images and `/v1/messages`).

Clearing the prompt cache waits for background writes on this server and discards matching
snapshots waiting to be written by idle sessions. Active requests and other processes sharing
the directory can still create new snapshots.

These endpoints follow the management API's rules: the API key when one is set, JSON bodies and
the page's own origin for changes, a loopback `Host` on a loopback listener, and read-only (403)
on a non-loopback listener without a key, except [from the machine itself](#from-the-machine-itself). Without `web=1` they are not served; the library has
them as `Api::status` (the same JSON), `Api::requests`, `Api::cancel`, `Api::unload`,
`Api::clear_prompt_cache` and `Api::free_caches`, and `Engine::clear_prompt_cache` for one
engine; the C API as `oxi_server_status`, `oxi_server_cancel`, `oxi_server_unload_model`,
`oxi_server_clear_prompt_cache`, `oxi_server_free_caches` and `oxi_engine_clear_prompt_cache`.

### Local cache management

`GET /v1/caches` returns the receiving server's `models`, `session_cache`
and `disk` totals. See [cache counters](mcp.md#inspect-local-caches) for
field meanings. The response omits prompt contents and filesystem paths.

Send a JSON object with exactly one field to either POST endpoint.
Use `{"model":"my-local-model"}` for a local ID or `{"all":true}` for
every local model. All three endpoints require administrator access,
work with the web UI disabled and act on the receiving server only.

- `/v1/caches/prompts/clear` removes saved snapshots and clears idle
  engines' prompt caches. It returns `entries` and `bytes` removed.
  A model must have loaded here since startup to select its snapshots.
  Other aliases of the same model can share those snapshots.
  Busy sessions can save new snapshots later.
- `/v1/caches/experts/free` releases host memory used by streamed and
  LookAtMyQuant expert caches. It returns `bytes` freed. Models stay
  loaded and subsequent requests can refill the caches.

### Prometheus metrics

`GET /metrics` and `GET /v1/metrics` return Prometheus text format 0.0.4.
The same administrator access as for `/v1/debug/threads` is required.
On a default loopback listener, run `curl -s http://127.0.0.1:8080/metrics`.
For a remote scraper, configure a bearer token for an admin key over TLS.
Scrape each cluster member separately. Reading these counters does not
load a model, reserve a session or scan snapshots on disk.

All names begin with `oxinfer_`. The `model` label is the configured
model ID, so use a short alias if the ID would otherwise be a file path.
The report excludes prompts, request identifiers, API keys and the
separate model source field.

- Process counters include `requests_total` (finished tracked requests,
  including cancellations), `cancelled_requests_total` and
  `generated_tokens_total`. `requests_in_flight` is a gauge.
- `model_loaded`, `model_busy`, `model_memory_bytes` and
  `model_vram_bytes` describe each listed model on this server.
  Additional model counters, such as `decode_batches_total`,
  `decode_rows_total`, `stream_read_bytes_total` and
  `stream_stalls_total`, appear for the corresponding loaded models.
  Model counters reset on reload.
- For language models, `model_checkpoint_bytes` is the size reported by
  the engine, including every GGUF shard or the resident files in a
  LookAtMyQuant pack. `model_memory_bytes` is the amount charged against
  the budget, which can be overridden with `memory_gb`.
- Chat models count local inputs in `prompt_inputs_total` and those with
  any reuse in `reused_prompt_inputs_total`. The counters include each
  prompt in a batch once, using the first choice when `n` is greater than
  one. Use the following query for the fraction of input tokens reused
  per model over five minutes with traffic. This includes reuse from a
  live session, a shared prompt or a disk snapshot.
  `restored_prompt_tokens_total` counts the subset restored from shared
  prompts or disk. `prompt_restore_seconds_total` measures that work.

  ```promql
  rate(oxinfer_cached_prompt_tokens_total[5m]) / rate(oxinfer_prompt_tokens_total[5m])
  ```

- Split LookAtMyQuant packs expose host and device cache bytes, slot
  counts and expert traffic by `phase` (`prompt`, `decode`, `prefetch`,
  `preload`). For example, this query gives bytes per second read for
  generation, including reads satisfied by the OS file cache.

  ```promql
  sum by (model) (rate(oxinfer_expert_read_bytes_total{phase="decode"}[5m]))
  ```

- The optional Responses store reports `response_store_entries`,
  `response_store_bytes` and `response_store_limit_bytes`. Byte counts
  cover serialized history and replies.

### Profiles, episodes and outcomes

A chat request for `MODEL@PROFILE` runs `MODEL` with the profile's LoRA adapter when it has one
and is logged as an episode (the prompt's and the reply's tokens) under the response's `id`; the
outcome of a response is reported later. A request for `MODEL` is neither adapted nor logged.
[Learning from outcomes](learning.md) has the file formats, the adapter's life cycle and the
notes for agent harnesses.

```sh
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen@myrepo", "messages": [{"role": "user", "content": "Fix the test."}]}' | jq -r .id
curl -s localhost:8080/v1/episodes/chatcmpl-1a21c98f7fe0001/outcome -H 'Content-Type: application/json' \
  -d '{"result": "bad", "kind": "tests", "note": "2 of 14 failed"}'
```

| Endpoint | |
|---|---|
| `POST /v1/episodes/{id}/outcome` | `{"reward": -1..1}` or `{"result": "good" \| "bad"}`, with optional `kind` and `note` |
| `POST /v1/outcomes` | the same with `id` / `ids` or `session` (the replies of that conversation since its last outcome), or `{"outcomes": [...]}` |
| `GET /v1/episodes`, `GET /v1/episodes/{id}` | the logged episodes with their last outcome (`limit`, `after`, `order`, `model`, `profile`, `session`) |
| `GET /v1/models/{id}/profiles` | a model's profiles; `GET /v1/models` lists their names as `profiles` |
| `DELETE /v1/models/{id}/profiles/{profile}/adapter` | removes a profile's adapter, keeps its logs |

Profiles need a loopback listener or `--api-key`, and these endpoints follow the management
API's rules (the key, a loopback `Host` on a loopback listener, JSON bodies and no cross-site
requests for changes, read-only without a key on a non-loopback listener except
[from the machine itself](#from-the-machine-itself)). `--learn-dir DIR`
sets the directory (default `~/.cache/oxinfer/learn`), `--learn-dir none` turns profiles off.

### opencode

When the server finds opencode's global configuration directory (`$XDG_CONFIG_HOME/opencode`, else
`~/.config/opencode`, of the user running the server), the GUI's **Models** and **Status** views
offer **Add to opencode** on each chat model; an added model shows **In opencode** with **Remove
from opencode**, or **Update** when its entry no longer matches what oxinfer knows of the model.
The buttons are hidden when opencode is not set up.

```sh
curl -s localhost:8080/api/web/opencode | jq '.models[] | {id, state}'
curl -s -X POST -H 'Content-Type: application/json' -d '{"model": "qwen"}' localhost:8080/api/web/opencode/add
curl -s -X POST -H 'Content-Type: application/json' -d '{"model": "qwen"}' localhost:8080/api/web/opencode/remove
```

Adding writes the model under an `oxinfer` provider, created when missing:

```json
"provider": { "oxinfer": { "npm": "@ai-sdk/openai-compatible", "name": "oxinfer (local)",
  "options": { "baseURL": "http://127.0.0.1:8080/v1" },
  "models": { "qwen": { "name": "qwen (oxinfer)", "reasoning": true, "tool_call": true,
    "attachment": false, "temperature": true, "modalities": { "input": ["text"], "output": ["text"] },
    "limit": { "context": 40960, "output": 10240 } } } } }
```

- `attachment` and `image` in `modalities.input`: the model takes images. opencode reads
  `modalities.input`: a pasted or attached picture goes to the server only when `image` is
  there, and an entry without `modalities` (a configuration written by hand with a name only,
  as the Connect page's snippet was until this was found) gets opencode's own `this model
  does not support image input` text instead. Fix for such a configuration: **Add to
  opencode** / **Update** in the GUI, or add `"attachment": true, "modalities": {"input":
  ["text", "image"], "output": ["text"]}` to the model's entry, then restart opencode. Once the model has been
  loaded this is what the engine says (`Engine::accepts_images`: its vision tower, or for a GGUF
  model the mmproj file beside it, is there); before that, its files say it (an mmproj beside it,
  a `vision_config`), or the catalog does for a vision model whose GGUF projector its load fetches.
- `reasoning`: its chat format has a thinking block; `tool_call`: it has tool calls (before the
  first load: the catalog, or the chat template).
- `limit.context`: the model's `max_context` option when it has one; else its trained context
  (1,048,576 tokens for Inkling-2 and Qwen4; 32768 when the context is not known);
  `limit.output` a quarter of it, from 1024 to 32768 tokens. Before the model's first load
  the context is read from its file on disk (a GGUF's `<architecture>.context_length`, a
  checkpoint's `config.json`), no weights; a model not downloaded yet, and one whose files
  do not state a context, get 32768 until then. Until December 17 a GGUF in parts or in a
  folder of its repository (`unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M`:
  `UD-Q4_K_M/...-00001-of-00002.gguf`) was not found on disk by the model list, which looked
  for one file at the top of the folder: its entry said 32768 and 8192 before the first load
  and 1,048,576 and 32768 after it (so an entry written before a load showed **Update**
  after it), and the model was listed as not downloaded. The list now asks for the file a
  load would open (`hf::cached_gguf`). Checked on a DGX Spark before any load: Qwen4-35B-A3B
  UD-Q4_K_M 32768 / 8192 before the fix and 1,048,576 / 32768 after, the GSQ-RCO pack
  (`:IQ2_S`) and Inkling-2 Mini (one file, right before too) 1,048,576 / 32768; in
  `tests/opencode_server.rs` twelve GGUF headers without weights (`qwen4exp`, `qwen35moe`,
  `qwen3`, `llama`, `gemma4`, `mistral-large4`, `deepseek41`, `glm5-next`, `kimi-k31`,
  `nemotron_h_moe`, `inkling2`, `minicpm5_moe`; in turn in parts in a folder, in parts at
  the top, one file) carry their header's context before a load; and for twelve tiny
  checkpoints (Qwen3, Llama, Qwen3.5, Ripple, Mistral, Kimi, Raon, Nemotron-H, Qwen4,
  DeepSeek V4 and V4.1, Inkling-2) what is read before a load is what the loaded engine
  reports, as written (most state no context: none before, none after) and with a
  `max_position_embeddings` written into their `config.json`
  (`engine::tests::the_context_is_the_same_before_and_after_a_load`). `limit.context` is the size
  opencode takes the model's context to be (what it compacts a conversation against; opencode's
  side of this was not tested here). `--opencode-context N` (`opencode_context`) caps what is
  written for a model without `max_context`, for a machine that cannot hold the trained
  context; the default is no cap. An entry written with another figure shows **Update**.
- `options.baseURL` is this server as a program on this machine reaches it (`http://`: a client on
  this machine is a local one, served plain HTTP whatever the certificate),
  and `options.apiKey` its API key when it has one. An existing provider keeps its name and
  other options; an existing entry keeps its `name` (rename it freely) and any other key.

**Profiles.** `{"model": "qwen", "profile": "myrepo"}` (the GUI's **with a profile…** beside
the buttons, which asks for the name) writes the same entry under the id `qwen@myrepo`: in
opencode, `oxinfer/qwen@myrepo` is the model whose requests the server logs as episodes of the
profile and runs with the profile's adapter ([docs/learning.md](learning.md)). It is another
entry beside the model's own (listed under the model as `profiles`, with its own `state`), and
is removed with the same `{"model", "profile"}`. A server that does not serve profiles
(`--learn-dir none`, or a non-loopback listener without a key) refuses it (409, `profiles_off`).
Adding one also writes the plugin that reports the session's test, build and lint results to
the server, `plugins/oxinfer-outcomes.js` in opencode's configuration directory, unless the
request says `"plugin": false`; `POST /api/web/opencode/plugin` writes it (`{"install": true}`,
the default) or deletes it (`{"install": false}`) on its own. opencode loads plugins when it
starts. What the plugin does, its settings and what was checked of it with opencode are in
[docs/learning.md](learning.md#opencode).

The file is `opencode.jsonc` when there is one (opencode reads it last), else `opencode.json`
(created when missing, readable by its owner only). It is read as JSONC (comments, trailing
commas) and changed with minimal text edits: every other key and provider, the comments and the
indentation stay as they were (comments inside a replaced or removed entry go with it, and the
answer says so). Each write first copies the file to `opencode.json.oxinfer-<unix time>.bak`
(the last five are kept) and replaces it atomically (a temporary file renamed over it, with the
same permissions; through a symbolic link, the file it points at). A file that cannot be parsed
is not touched (409, `opencode_config`).

Removing deletes the model's entry, and the `oxinfer` provider when it has no model left. When
opencode's `model` (or `small_model`) names the removed model, the answer's `default_model` and
`message` say so; the setting is left for you to change.

| Endpoint | |
|---|---|
| `GET /api/web/opencode` | `{available, detected, writable, dir, path, exists, error, provider, base_url, default_model, context_cap, profiles, plugin, models, other, entries}`: `entries` each chat model's entry by id, for a configuration written by hand (the Connect page's snippet; also in the answer to another machine and when opencode is not set up); `models` the server's chat models with `state` (`absent`, `current`, `outdated`), `present`, `up_to_date`, `capabilities` (`vision`, `thinking`, `tools`, `context`: the model's, before the cap), `source` (`loaded`: the engine's; `files`: not loaded yet), the `entry` it would write, and `profiles`: its entries under a profile (`id`, `profile`, `state`, `up_to_date`, `entry`); `other` the provider's models the server does not list; `context_cap` the cap (null: none); `profiles` whether the server serves profiles; `plugin` the outcome plugin's `path`, `state`, `installed`, `up_to_date`. `available` is false (and only `entries` is given besides) for a request from another machine |
| `POST /api/web/opencode/add` | `{"model"}`, optionally `"profile"` and `"plugin": false`: writes or updates the entry; answers `{model, changed, created, path, backup, comments_removed, message, entry, source}` (nothing is written when the file already says it), with a profile also `profile` and `plugin` (`path`, `changed`) |
| `POST /api/web/opencode/remove` | `{"model"}`, optionally `"profile"`: answers `{model, changed, path, backup, provider_removed, default_model, comments_removed, message}` |
| `POST /api/web/opencode/plugin` | `{"install": true \| false}`: writes or deletes the outcome plugin; answers `{path, changed, installed, message}` |

They follow the management API's rules (the API key, JSON bodies from the page's own origin, a
loopback `Host` on a loopback listener, read-only without a key on a non-loopback listener
except [from the machine itself](#from-the-machine-itself)), and
since they write to the home directory of the user running the server, they also need a request
from this machine: a loopback listener, or a client connecting from a loopback address (403,
`opencode_local_only`). The library has them as `oxinfer::opencode` (`detect`, `Config::add`,
`Config::remove`, `Config::state`, `Config::install_plugin`, `Model::new` from
`Engine::capabilities`, `Model::capped` for the cap), the C API as `oxi_opencode_detect`,
`oxi_opencode_add` and `oxi_opencode_remove`. `Model::new` and `oxi_opencode_add` write the
engine's context without a cap (set the engine's `max_context` to bound it): only the server
knows whether `max_context` was the user's choice.

### API keys

`--api-key KEY` is one key that does everything. Keys can also be made while the server runs,
each with a role:

- an **admin** key does everything `--api-key` does: inference, loading, unloading, downloading
  and deleting models, the cluster, the keys;
- a **user** key runs inference, on the models that are already downloaded, and nothing else.

```sh
oxinfer keys add --name alice                  # a user key; printed once
# user key alice (5ae5b53f1f6d). It is shown this once: only its SHA-256 is stored.
# oxk-IT4T...                                  (47 characters, on standard output)
oxinfer keys add --name ops --role admin
oxinfer keys list
# ID            ROLE   NAME   MADE          LAST USED     STATE
# 5ae5b53f1f6d  user   alice  just now      never         active
# ec2c934c5022  admin  ops    just now      never         active
oxinfer keys revoke alice                      # by name, by id, or by the beginning of an id
```

`oxinfer keys` asks the running server first (`--server HOST:PORT`, default `127.0.0.1:8080`,
plain HTTP) as `oxinfer cluster` does, with an admin's rights there: from the server's own
machine no key is needed ([From the machine itself](#from-the-machine-itself)), from anywhere
else `--api-key KEY` / `$OXINFER_API_KEY` with the server's own key or a stored admin key. The
web GUI has the same on its [Keys page](web.md#the-keys-page).

```sh
# the server: oxinfer serve --listen 0.0.0.0:18520      (no --api-key; the command on its machine)
oxinfer keys add --name ops --role admin --server 127.0.0.1:18520
# admin key ops (725a2bae33b1). It is shown this once: only its SHA-256 is stored.
#
# This is the server's first key: from now on it takes no request from the network without a
# key. Before, anyone who could reach it could run inference on its models.
# oxk-...
oxinfer keys list --server 127.0.0.1:18520     # this machine goes on without a key
```

**On the machine itself, without asking the server.** When the server cannot be asked, the
command reads and writes the store file of this machine directly. Whoever may write that file
has the right to, by the reasoning that lets `oxinfer cluster secret` read the cluster's state
directory. This is how keys are made while no server runs, and for a server started with
`--no-local-admin` (behind a proxy on its machine), which takes no request of its machine
without a key and so cannot be asked for its first one:

```sh
# the server: oxinfer serve --listen 0.0.0.0:18530 --no-local-admin
oxinfer keys add --name ops --role admin --server 127.0.0.1:18530
# [the store ~/.cache/oxinfer/keys/keys.json on this machine, directly (the server at
#  127.0.0.1:18530 refuses changes over HTTP: it listens on a non-loopback address and has no key yet)]
# admin key ops (6b3c7547daf2). It is shown this once: only its SHA-256 is stored.
# The server at 127.0.0.1:18530 has taken the key in, and tells its cluster.
#
# This is the store's first key: the server takes no request from the network without a key
# from the moment it has taken this one in (5 seconds at most). ...
```

The direct way is the fallback, not the default: a running server that can do the thing does
it, and its answer is the truth of what it enforces. It is taken when nothing answers at the
server's address, when the server answers that changes are refused (403 `read_only`), and
when it wants an admin key (401) and none was given on the command line; only for a server
address of this machine (a loopback name or address), since another machine's store is not
this one. `--local` takes it without asking any server, `--keys-dir DIR` names the store's
directory (default `~/.cache/oxinfer/keys`) and implies `--local`. A line on standard error
always says that the store was acted on directly, which file, and why. With `--api-key` on
the command line, or a `--server` on another machine, a refusal is an error instead. The store
must be the one the server reads, as the user the server runs as: after `add` the command
shows the server the new key and says whether it was taken in (it warns after 8 seconds
without). In the library: `oxinfer::server::keys::{local_add, local_list, local_revoke}`.

A running server takes in what was written to its store without a restart. It looks at the
file's time and size every five seconds, and also when a request presents an `oxk-` key it
does not know (at most once a second). A file that changed is read and merged into the keys
in memory by the rule the members of a cluster merge by (a union, in which a revocation is
only ever set): nothing in memory is replaced or dropped. From then on the server enforces the
new key or the revocation and polls the members of its cluster at once, which carries it to
them. So a key written this way works on that server the first time it is used (the command
uses it once itself), and at worst five seconds after it was written; a revocation is
enforced five seconds after it was written at worst, and usually at once, because the command
then shows the server a key it does not know, which makes it look. On two servers of one
machine, both on `0.0.0.0` in a cluster, the first key closed both to requests without a key
15 to 24 ms after the command returned, and a revoked key was refused by both 319 to 399 ms
after the command was started (three runs).

| Endpoint | |
|---|---|
| `GET /v1/keys` | `{"object": "list", "data": [{"id", "name", "role", "created", "last_used", "revoked"}], "stored": FILE, "network_needs_key"}`: times in seconds since 1970, `last_used` and `revoked` null when never. Never a key, nor its hash |
| `POST /v1/keys` | `{"name": "alice", "role": "user"}` (both optional: the name defaults to `key-` and the id, the role to `user`). Answers the record with `"key": "oxk-..."`, the one time the key is known, `"first"` (the store was empty and the server has no `--api-key`) and `"loopback"`. 409 `key_exists` when a key that is not revoked has the name |
| `POST /v1/keys/revoke` | `{"key": NAME_OR_ID}`: the record, with `"already": true` when it was revoked before. 404 `key_not_found`, 409 `key_ambiguous` when a name or the beginning of an id names several (give the id). `DELETE /v1/keys/ID` does the same |

```sh
curl -s localhost:8080/v1/keys -H 'Content-Type: application/json' -d '{"name": "alice"}'
# {"id":"5ae5b53f1f6d","name":"alice","role":"user","created":1796053986,"last_used":null,
#  "revoked":null,"first":true,"loopback":true,"key":"oxk-IT4T..."}
```

These three follow the management API's rules (JSON bodies, the page's own origin, a loopback
`Host` on a loopback listener) and are an admin's only; they are not served over a cluster
link. `"loopback"` in the answer says whether the server listens on loopback addresses only,
not where the request came from. In the library: `Api::add_key`, `Api::revoke_key`, `Api::keys`, `Api::key_needed`.

**A key** is `oxk-` and 43 characters: 32 bytes from the operating system's generator, in
base64url. The server keeps its SHA-256 and nothing else of it, so a key can be shown once and
a lost one is revoked and replaced. A request's key is hashed and compared with every record,
each comparison in constant time. The id is the first 12 hexadecimal digits of the hash.

**The store** is `keys.json` in `--keys-dir DIR` (default `~/.cache/oxinfer/keys`; `none` keeps
the keys in memory only, gone with the process). The directory is made private to the user
(mode 0700) and the file is written with mode 0600 through a temporary file renamed into place,
at every change. `last_used` is noted to the minute and written at most every five minutes and
when the server is dropped; a server that is killed loses the last uses it had not written.
The file is read at start, and one that cannot be read or parsed stops the server from
starting rather than letting it run without its keys; one that becomes unreadable while the
server runs is reported and left alone, the keys in memory staying as they are. Every writer
(the server, `oxinfer keys` acting directly) first creates `keys.lock` beside the file, which
fails while another writer has it, then reads the file and merges it into what it writes, and
removes the lock: a write never undoes another's, and the server's write of a last use cannot
lose a key or a revocation written at the same moment. Nothing is written without the lock: a
writer that cannot take it (the file cannot be created, or is held for half a minute), or
cannot replace the store, says so and leaves the store as it was; the server keeps what it had
to write and writes it with its next change. A lock file more than ten seconds old is one a
killed writer left, and is removed; a writer whose lock was removed that way while it was only
slow notices before it replaces the store, and starts again. Revoked keys stay in the file (see
[API keys in a cluster](cluster.md#api-keys-in-a-cluster) for why); nothing removes them.

```json
{"version": 1, "keys": [
  {"id": "5ae5b53f1f6d", "hash": "5ae5b53f1f6d... (64 hexadecimal digits)", "name": "alice",
   "role": "user", "created": 1796053986, "last_used": 1796054006, "revoked": null}]}
```

**Who a request is.**

| The request | Without a key | With a key |
|---|---|---|
| from the machine itself (a connection from a loopback address), on any listener, with or without `--api-key`, with or without stored keys | an admin's | `--api-key`'s: an admin. A stored key: its role. A revoked or unknown `oxk-...` key: 401 once the store holds a key. Any other value (the placeholder an OpenAI client sends): passed over, so an admin's |
| from the network, the server started with `--api-key` | refused (401) | `--api-key`'s: an admin. A stored key: its role. Anything else: 401 |
| from the network, no `--api-key`, no stored key | inference and reads for anyone, every change refused (403 `read_only`), as before | passed over, as before |
| from the network, no `--api-key`, a stored key | refused (401: "this server has API keys") | a stored key: its role. Anything else: 401 |

"From the network" is every request that is not from the machine itself, and, with
`--no-local-admin`, every request (below). A server whose listeners are all on loopback
addresses has no network to speak of: its requests are the first row, as before.

So **the first stored key closes a server to requests from the network without a key**; before
it, anyone who could reach the server could run inference on its models. `oxinfer keys add`
and the GUI say so when they make that key. The machine itself stays let in.
Revoking every key does not open the server again: a store that has held a key keeps the
door closed. A server without `--api-key` on a non-loopback address is given its first key
from its own machine (`oxinfer keys add` there, or the GUI at `http://localhost:PORT`), or the
key is made on a member of its cluster; from the network every change is refused. `--api-key`
itself is not in the store, not in the list, not sent to a cluster, and changes only with a
restart.

#### From the machine itself

A server is managed from the machine it runs on without a key: a request whose connection
comes from a loopback address (`127.0.0.0/8`, `::1`) is an admin's, whatever address the
server listens on, with or without `--api-key`, with or without stored keys. That is `oxinfer
cluster` and `oxinfer keys` with their default `--server 127.0.0.1:8080`, the GUI opened at
`http://localhost:8080`, `curl localhost:8080/...`. Until 0.0.28 only a server whose every
listener was on loopback, started without `--api-key`, was open to its machine: one on
`0.0.0.0` refused every change from it (and, from its first stored key on, every request:
401 "this server has API keys: a request from the network needs one" to `curl
http://127.0.0.1:8080/...` on the machine), and one with `--api-key` wanted the key from it.

What counts is the address of the TCP connection as the listener accepted it, over plain HTTP
and over TLS alike. No header can make a request local, and several make it not local. A
request is taken for a client of the network when:

- its connection comes from any other address, an address of this machine's own interfaces
  included (`curl http://192.168.0.5:8080/` on the machine `192.168.0.5` is not local);
- it carries a header by which a proxy names the client it speaks for: `X-Forwarded-For`,
  `Forwarded`, `X-Real-IP`, `Via`, `X-Forwarded-Host`, `X-Forwarded-Proto`,
  `X-Forwarded-Server`, `CF-Connecting-IP`, `True-Client-IP`. Only their presence is looked
  at; no address is read from them, here or anywhere else in the server;
- its `Host` is not a loopback name (`localhost`, `*.localhost`, a loopback address): what a
  proxy that keeps the client's `Host` sends, and what a page of another site sends when its
  name resolves to 127.0.0.1 (DNS rebinding);
- a browser sent it for a page of another site (an `Origin` that is not the server's own);
- another oxinfer server passed it on (`X-Oxinfer-Forwarded`: a `--peer` front on the same
  machine sends on the requests of its own clients), or it came over a cluster link (a
  member's requests have the rights of a member, and the keys and the membership are not
  served to one).

A key that a request from the machine does give is still what it is: a user key's request is
a user's, and an `oxk-` key that is unknown or revoked is refused.

**`--no-local-admin`** (`local_admin=0`) turns all of this off, for a server behind a reverse
proxy on the same machine: every client of the proxy then comes from a loopback address, and
a proxy that adds none of the headers above and sends a loopback `Host` (nginx's `proxy_pass
http://127.0.0.1:8080` with nothing else set does both) cannot be told from the operator's own
shell. With the option, precisely:

- no request is the machine's own: a connection from a loopback address is a client like any
  other, and the rows "from the network" of the table apply to it;
- so with `--api-key` or a stored key it needs a key (401, and the message adds "this server
  was started with --no-local-admin, so requests from its own machine need a key too"), and
  without any key it may read and run inference and change nothing (403 `read_only`, the
  message naming the option);
- a server whose listeners are all on loopback addresses is treated the same way, as a
  listener beyond the machine: it is the proxy's clients that reach it. It also stops
  refusing a `Host` that is not a loopback name, which is what those clients send;
- its first key comes from `--api-key`, from `oxinfer keys add` on its machine, which writes
  the store when the server refuses (above), or from a member of its cluster. `oxinfer
  cluster` takes `--api-key`, and says so when it is refused.

**What this does not cover.** Without `--no-local-admin`, the clients of such a proxy on the
same machine are admins. No real proxy was tried: the option's effect is checked with requests
from loopback addresses. Every user of the machine is local too.

**What a user key may do.**

- Search the public [model catalog](mcp.md#discover-models-and-permissions) through
  `GET /v1/catalog` or `oxinfer_catalog` without host or download details.
  `GET /v1/models` lists models the key can actually use.

- Every inference endpoint: `POST /v1/chat/completions`, `/v1/responses`,
  `/v1/responses/input_tokens`, `/v1/messages`,
  `/v1/messages/count_tokens`, `/v1/completions`, `/v1/embeddings`, `/v1/rerank`, `/v1/perturbations`, `/v1/systemone`, `/v1/decide`,
  `/v1/images/generations`, `/v1/images/edits`, `/v1/images/depth`, `/v1/images/world`, `/v1/images/segment`, `/v1/audio/transcriptions`,
  `/v1/audio/languages`, `/v1/audio/answers`, `/v1/audio/translations`, `/v1/audio/speech`, `/v1/audio/isolations`, `/v1/audio/separations`, `/v1/audio/segments`, `/v1/ocr`, `/v1/cua/act`, `/v1/videos`,
  `/v1/videos/generations`, `/v1/videos/depth`; `GET /v1/audio/voices`; the video jobs (`GET /v1/videos`, and `GET`,
  `POST`, `DELETE` under `/v1/videos/ID`).
- Creation, retrieval and deletion of the key’s own [temporary files](files.md).
- Retrieval, deletion and cancellation of the key's own [stored responses](#stored-responses).
- `GET /v1/models` and `/v1/models/ID`: the models it can use, and only those, without the
  profiles. `GET /v1/cluster/models`: the same models with where they are (loaded, on which
  member's disk) and the members' names; no source, options, sizes, placement, memory, disks or
  downloads. `GET /api/web/status` and `/api/web/models` with the web GUI: the version, the
  models it can use and their load state, which is what the page's views need.
- Everything else is refused with 403 and `"code": "forbidden_for_user_key"`, before the request
  is looked at: `/v1/keys`, `GET /v1/cluster` and every other `/v1/cluster/...` endpoint (the
  secret, joining, leaving, loads, unloads, downloads, the members' own), the profiles'
  endpoints, the rest of `/api/web/` (the catalog, the cache and its deletion, plans,
  downloads, loads, unloads, the status page, cancelling requests, the prompt caches, updates,
  opencode), and any path that is not in the list above. A request for `MODEL@PROFILE` is
  refused the same way (a profile is logged and trained from).

**Which models.** A user key may use operator-configured local services for [Neutrino-2 chat](neutrino.md), [Joi video](joi.md) and [SkyCUA proposals](skycua.md). Native models must be downloaded where the request can run.

- a listed model that is loaded, or whose files are on this machine's disk (a path, or a
  repository in the cache);
- a model another member of the cluster, or a `--peer`, lists and has loaded or on its disk;
- where requests may name models that are not listed ([Models on request](#models-on-request)),
  a repository that is in this machine's cache, or in the cache of a member that takes such
  requests. It is then listed and loaded as for anyone, since nothing needs fetching.

Such a model is loaded for the request if it is not, and other models are unloaded to make room
by the usual rules. Any other model is a 404 with `"code": "model_not_available"` ("the model
... is not available to this key"), and nothing is started for it: no plan, no listing asked of
the hub, no file fetched, no folder made.

**Never a download.** Besides the refusals above, the whole of a user key's request runs with
the hub client of its thread held to the cache (`oxinfer::hf::cache_only`): no hub is asked
for a repository's listing and no file is fetched, whichever loader runs. A model whose folder
is in the cache but lacks a file, a GGUF model whose vision projector was never fetched, a
`draft=` model, a LoRA or a preset's files that are not on disk are therefore not fetched
either: the load fails and the request is answered 404 `model_not_available` with the load's
message (a streamed request, which loads its model once the stream is open, gets it as the
stream's error event, as any failed load there). A video job's own thread is held the same way.
The check that every load of a cached repository makes with the hub (a listing, within a few
seconds) is not made for a user key. What a user key can still make the server fetch is the
media a request names by URL (an image, an audio or a video `http(s)://` URL), as for any
client; `--no-remote-media` turns that off for everyone.

Not implemented: rate limits and quotas per key, a list of the models a key may use, accounting
of a key's use beyond `last_used`, an expiry date, renaming a key or changing its role (revoke
it and make another). Video jobs and temporary files belong to their creating key.

Checked, in the tests (`src/server/keys.rs`, `src/server/keys_tests.rs`, tiny random checkpoints
on the CPU): the store's file and directory modes, that neither the file, the list nor the
gossip holds a key, the last use and its delayed write, a store that cannot be read; a user key
refused with `forbidden_for_user_key` on 59 management endpoints (each with three bodies) and
let through on 21 inference and list endpoints, an admin key and `--api-key` let through on
both; a user key loading a model that was on disk, and loading it again after an admin unloaded
it; no key, a wrong key, a truncated key, a revoked key; a server without keys on a loopback
and on a non-loopback listener, and with `--api-key`, answering as before; the first key
closing a non-loopback listener and all keys revoked leaving it closed, the same store behind a
loopback listener staying open; cross-site and DNS-rebinding requests refused on `POST
/v1/keys`. For downloads, the hubs of the test are local servers that count their connections:
a user key's requests for a repository that is not in the cache, a listed model that is not
downloaded, a folder without its weights and a model with a `draft=` that is not downloaded
are answered `model_not_available` with no connection made and nothing written, a repository
that is in the cache is listed, loaded and answered with no connection made, and the same
requests with an admin key do reach the test's hub. For the store acted on directly: a
list of a store that does not exist (nothing is made), a key added (the first, then not the
first, a name taken), the modes of the directory and the file and that neither a temporary nor
a lock file is left, a server on the store taking a key in the first time it is presented and
not looking again within the second, its tick taking in a key and a revocation, a server's
own key landing beside the direct ones, a writer waiting for a held lock and removing a dead
one, a file that is not a store left untouched by the commands and by the server; a command
making 40 keys and revoking 20 while a server writes a last use over 400 times: all 40 keys,
the 20 revocations and the last value of the last use are in the file and in the server (with
the lock taken out, the same test loses keys in 10 runs of 10); a server on a non-loopback
address refusing `POST /v1/keys`, then accepting an admin key written to its store, asking
for a key from then on, and refusing a key revoked in its store; a server that is shown no
key closing the network by its tick alone. For requests from the machine itself
(`this_machine_manages_a_server_open_to_the_network`, requests handed to the server with a
connection's address; `a_connection_from_this_machine_manages`, real connections in plain HTTP
and under TLS): on a server on `0.0.0.0` without a key, six management endpoints let in from
four loopback addresses (IPv4, IPv6, IPv4 mapped into IPv6) and refused `read_only` from five
others and without an address; refused with each of nine proxy headers, with the forwarded
mark, with three other `Host` values, from another site's page, over a cluster link, and from
the machine's own non-loopback addresses (where the system lists them: Linux); the first key
made over HTTP from the machine, then 401 from the network and the machine still let in
without one (the case of a member that got its first key by replication), a user key and an
unknown `oxk-` key being what they are from there too; a server with `--api-key`, on `0.0.0.0`
and on loopback, letting its machine in without the key, with a placeholder and with the key,
and nobody else without; with `local_admin=0`, on `0.0.0.0` and on loopback, with a stored
key, with `--api-key`, with both and with neither: a loopback connection read-only or 401 like
any other, the 401 naming the option, the admin key let in, a foreign `Host` accepted on the
loopback listener. The `oxinfer keys` command itself has no automated
test: its fallback, messages and timings were checked by hand, on two servers of one machine
as above (`add` as the first key, `add`, `list` and `revoke` without a key, `add` and `list`
with the admin key through the server, a wrong `--api-key` and a `--server` elsewhere being
errors), and again with requests from the machine let in, on four `oxinfer serve` processes
of one machine (x86-64 Linux, one run; three on `0.0.0.0`, one on `127.0.0.1`): without a key,
and with `--api-key` and none given, `add` made the first key through the server and `list`
went on without one, `curl http://127.0.0.1:PORT/v1/cluster` answered 200 once the store held
a key and the same request to the machine's LAN address 401; with `--no-local-admin`, `oxinfer
cluster enable` was refused (403, then 401 once a key existed, each naming the option and
asking for `--api-key`), `add` wrote the store and the server took the key in; on the loopback
listener with `--no-local-admin` and no key, `cluster enable` was refused and `/v1/models`
answered. The GUI was
not opened from the machine of a server on `0.0.0.0` to see its controls enabled: what the
page reads (`admin` of `/api/web/info`) is in the tests. By hand, with the release-profile binary
and Qwen3.5-0.8B on the CPU: the three commands above, the file's mode, a user key's chat
request loading the model, and its 404 and 403 answers. Not checked: any model kind other than
chat under a user key beyond the refusal or acceptance of its endpoint (no image, speech,
transcription or video model was run with one), the direct path on the static (fullrust)
binary, on Windows and on a network file system (it needs a file creation that fails when the
file exists, and a rename that replaces), a store shared by two servers, GGUF models and their projectors (the
mechanism is the hub client's, tested there with `cache_only`, not through the server), and a
load that fetches from a thread of its own: none was found in the loaders, and such a thread
would not be held to the cache.

### The Hugging Face token

Gated and private repositories on Hugging Face are downloaded with an access token. A server
takes it from an admin while it runs, in the web GUI (Server, API keys, *Hugging Face token*)
or over HTTP, keeps it, and uses it for its downloads; in a [cluster](cluster.md#the-hugging-face-token-in-a-cluster)
every member gets it, since each member downloads its models itself. The license of a gated
model is still accepted on huggingface.co, with the account of the token.

| Endpoint | |
|---|---|
| `GET /v1/settings/hf-token` | the state, never the token: `{"set", "hint", "source", "updated", "account", "env", "stored": {"set", "hint", "source", "updated", "account"}, "file", "downloads"}` |
| `PUT /v1/settings/hf-token` | `{"token": "hf_...", "validate": true}`: asks the hub whose the token is, stores it, tells the cluster. Answers the state, with `"validated"` and `"note"`. `POST` does the same |
| `DELETE /v1/settings/hf-token` | clears it, on every member. Answers the state |

```sh
curl -s -X PUT localhost:8080/v1/settings/hf-token -H 'Content-Type: application/json' \
  -d '{"token": "hf_..."}'
# {"set":true,"hint":"0005","source":"local","updated":1796222153,"account":"e2e-account",
#  "env":false,"stored":{...the same five...},"file":"/home/me/.cache/oxinfer/keys/hf-token.json",
#  "downloads":true,"validated":true,"note":null}
```

- `set`, `hint`, `source`, `updated`, `account` describe the token this server's downloads are
  made with. `hint` is its last four characters (empty for a token shorter than 16), `updated`
  the time of the write in seconds since 1970, `account` the name the hub gave for it when it
  was asked (else null). `source` is `local` (set on this server), `cluster` (heard from
  another member) or `env`.
- **The environment goes first.** A server started with `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`)
  in its environment uses that one for its own downloads, whatever is stored: `source` is then
  `env`, `env` is true, `updated` and `account` are null, and `stored` has the stored token's
  state, which is what the other members of a cluster use. The environment's token is not
  stored and not told to anyone. Nothing writes the environment: the server hands the stored
  token to its hub client in memory.
- `validate` (default true): the server sends `GET /api/whoami-v2` to the hub (huggingface.co,
  or `HF_ENDPOINT`) with the token, within ten seconds, and nothing else about the server or
  its cluster. An answer with an account stores the token with `"validated": true` and the
  account. A 401 or 403 is a `400` with the code `hf_token_refused`, and nothing is stored. No
  answer, or another one (a mirror without that endpoint, an offline server), stores the token
  with `"validated": false` and a `note` that says why it was not checked. `"validate": false`
  stores it without asking.
- A token is a string of at most 512 printable ASCII characters without spaces; anything else
  is a `400`. No error repeats what was sent.
- `downloads` is false in a build without the hub client (no `hf` feature): the token is kept
  and passed on to the cluster, and that server downloads nothing.

**Who.** The three endpoints are an admin's, by the rules of [`/v1/keys`](#api-keys): the
server's own machine (unless `--no-local-admin`), the server's `--api-key`, a stored admin key.
A user key gets a `403` (`forbidden_for_user_key`), a request from the network without a valid
key a `401` where the server has a key and a `403` (`read_only`) where it has none, reading
included; none is served over a cluster link. A `PUT` or `DELETE` in plain HTTP from an
address that is not local is refused before it is looked at, like every other one
([HTTPS](#https): `403`, `https_required`); from a private network plain HTTP is served, as
for the rest of the API, and the token then crosses that network in the clear: use `https://`
there (the GUI says so when its page is not on HTTPS).

**The store** is `hf-token.json` in `--keys-dir DIR` (default `~/.cache/oxinfer/keys`, beside
`keys.json`; with `none` the token is kept in memory only and gone with the process). The
directory is private to the user (mode 0700), the file is written with mode 0600 through a
temporary file renamed into place. It holds the token itself, which the hub must be sent,
with the time of the write, a random word of that write and the account. Whoever can read the
file has the token. Clearing writes a record without a token; the file stays. A file that
cannot be parsed is reported at start without its content and the server starts without a
stored token; the next `PUT` replaces it. The server looks at the file every five seconds and
takes a newer record another process wrote there.

**Nowhere else.** The token is sent to the hub's endpoint only (not to the mirror, not to the
hosts of a release or an image URL), and to the members of the cluster over their links. It
is in no answer of the server, in no log line (the log has `[hf token: set (ends in 0005),
by 127.0.0.1:53210]` or `cleared`) and in no error.

**When a download is refused.** The hub answers 401 or 403 for a repository or a file the
token may not read (and 401 without a token). The error of the download then says so, whether
a token was sent, that the license is to be accepted on huggingface.co with the token's
account, and where a token is set (this page of the GUI, this endpoint, or `HF_TOKEN`).

The command line without a server (a command that loads a model itself) reads the environment
only, as before.

Tested (`server::hf_token`, `hf::token`, and `server::cluster::tests::hf_token` for the
cluster): the store's round trip, its modes (0700, 0600; Unix) and a file that is not a
store; the newest write winning whichever way it travels, a clearing included, and a record
from a clock that runs ahead; the three methods refused to a user key, to a request of the
network without a valid key, over a cluster link and from another site's page, and accepted
from an admin key, the server's own key and the machine itself; ten bodies that are not a
token refused without repeating it; the hub's three answers, against a local server; the
token absent from the answers of 19 `GET` routes of a server that has one; the hub client sending the
stored token to its endpoint and none after it was cleared; `PUT`, `POST` and `DELETE` in
plain HTTP from an address that is not local refused (`https_required`). By hand, on three
`oxinfer web` processes of one machine in a cluster (x86-64 Linux, one run) and a local
server in the hub's place: a token the hub refused not stored; a token set on one member
on the second 34 ms after the `PUT` was sent, and sent by the second to the hub for a
download that had failed with the message above without it; cleared on one member while
another was stopped, the stopped one starting with the token in its store and cleared 1.3 s
after its start; a member with `HF_TOKEN` in its environment sending that one; the section
of the GUI in headless Chrome at 1500 and 420 pixels wide (*Clear* after its confirmation,
a token typed into the field and saved, the page not holding the token afterwards). Not
checked: huggingface.co itself and a real gated repository (no real token was used), a
redirect to another host (the HTTP client drops `Authorization` there: read from its
source), Windows and macOS, two servers on one keys directory, a build without the `hf`
feature beyond compiling.

### The CivitAI API key

LoRA files can be named by their CivitAI model and version
([`--lora civitai:MODEL@VERSION`](stable-diffusion.md#loras-from-civitai)), and CivitAI gives
many of them to a logged-in account only. The account's API key (civitai.com/user/account,
*API Keys*) is a second setting of the same kind as the [Hugging Face token](#the-hugging-face-token),
with the same rules throughout: an admin sets it while the server runs, in the web GUI
(Server, API keys, *CivitAI API key*) or over HTTP, and every member of a
[cluster](cluster.md#the-hugging-face-token-in-a-cluster) gets it.

| Endpoint | |
|---|---|
| `GET /v1/settings/civitai-key` | the state, never the key: the same fields as `/v1/settings/hf-token` |
| `PUT /v1/settings/civitai-key` | `{"token": "...", "validate": true}`: asks CivitAI whose the key is, stores it, tells the cluster. `POST` does the same |
| `DELETE /v1/settings/civitai-key` | clears it, on every member |

```sh
curl -s -X PUT localhost:8080/v1/settings/civitai-key -H 'Content-Type: application/json' \
  -d '{"token": "..."}'
```

What differs from the Hugging Face token:

- The environment's key, which goes first on the member that has it, is `CIVITAI_TOKEN` (else
  `CIVITAI_API_TOKEN`, else `CIVITAI_API_KEY`). A command line without a server has that one
  only.
- `validate` sends `GET /api/v1/me` to civitai.com with the key. A 401 or 403 is a `400` with
  the code `civitai_key_refused`, and nothing is stored.
- The store is `civitai-key.json`, beside `hf-token.json`; the log says `[civitai key: set
  (ends in ...), by ...]`.
- The key is sent to civitai.com only: a download there is a redirect to a signed URL of a
  storage host, which gets no header of the server's.
- A refused download (401, 403) says whether a key was sent and where one is set.

Tested against local servers standing in for CivitAI (`server::hf_token::tests`,
`server::cluster::tests::hf_token`, `hf::offline_tests`): no test and no run here had a real
CivitAI key, so a `PUT` with `validate` and a download that needs a login were not made against
civitai.com itself.

### Inference over homomorphic encryption (experimental)

A server built with the `fhe` cargo feature and started with `--fhe` also serves `/v1/fhe`: a
client encrypts its request, the server computes on the ciphertexts and the client decrypts the
answer. It is research code for two tiny prototype models, off by default, admin keys only and
not in the release binaries. The protocol, its endpoints, the threat model and the measurements
are in [docs/fhe.md](fhe.md); `--fhe-dir DIR` is where uploaded evaluation keys are kept
(default `~/.cache/oxinfer/fhe`).

### HTTPS

Every listener takes HTTPS and plain HTTP **on the same port**: the first byte of a connection
tells which (a TLS handshake record starts with `0x16`, which no HTTP request does), so
`https://HOST:8080/` and `http://HOST:8080/` are the same server. A connection that sends
nothing is closed after 30 s, the bound an idle keep-alive connection has too. `--no-tls`
(`tls=0`) serves plain HTTP only.

**The certificate.** `--tls-cert FILE --tls-key FILE` (PEM: the chain, leaf first, and its key)
serves a certificate of your own to every client. Without them the server makes a
**self-signed** one the first time it is needed and keeps it: an ECDSA P-256 key
(`self.key`) and the certificate (`self.crt`) in `--tls-dir DIR` (`tls_dir`; default
`~/.cache/oxinfer/tls`, the directory at mode 0700 and the files at 0600; `none` keeps it in
memory, a new one at each start). It is valid 397 days (browsers refuse more than 398) and
names what clients may know the machine by: `localhost`, the machine's name, `--tls-name`, the
loopback addresses, the addresses of its interfaces (IPv4, on Linux: what the cluster lists
too), the addresses its listeners are bound to, `--public-ip`, the addresses other members of a
cluster see it at, and the [g-dns.net](#the-g-dnsnet-names) name of each of those that is not
loopback. When that set grows, or 30 days before the certificate ends, a new certificate is
made for the same key (looked at every five minutes), with the old names kept. `oxinfer serve`
prints one line at start:

```text
[HTTPS: https://127.0.0.1:8080/ on the same port (a self-signed certificate, SHA-256 66:B3:3F:...:5E:E0); plain HTTP is for this machine and its local networks, other clients are sent to https://]
```

The fingerprint is the SHA-256 of the certificate, as a browser shows it and as
`openssl x509 -noout -fingerprint -sha256` prints it. `GET /api/web/activity` and
`GET /api/web/status` have it under `tls` (`fingerprint`, `key_fingerprint`: the SHA-256 of the
public key, which stays when the certificate is made again; `self_signed`, `names`,
`not_after`, `plain_http`), and a cluster member tells it to the others (`tls` in what
`GET /v1/cluster` shows of each member), over the cluster's own authenticated link. A browser
warns about a self-signed certificate: compare the fingerprint it shows with the server's
line, or give the browser `self.crt` to trust. `Strict-Transport-Security` is never sent with
a self-signed certificate.

**Plain HTTP is for local clients.** A plain-HTTP request is served when its client is local:
a loopback address, a private network (10/8, 172.16/12, 192.168/16), link-local (169.254/16,
fe80::/10), carrier-grade NAT (100.64/10), an IPv6 unique local address (fc00::/7), or one of
this machine's own addresses. From any other address:

- `GET` and `HEAD` get a `308` to `https://` the same host (the `Host` header, when it is a
  host; else the address the client connected to), the same port, the same path and query;
- any other method gets a `403` in the API's error shape (Anthropic's for `/v1/messages`),
  code `https_required`, whose message names the `https://` URL. It is not redirected: the
  client would send its key and its body again, after having sent them in the clear once.

Two things stay open to everyone over plain HTTP: `GET /v1/cluster/hello`, which a node asks
the address it was given before it has a link (it tells the cluster port and whether the
server takes TLS, nothing else), and the certificate authority's challenge file (below).
`--allow-plain-http` (`allow_plain_http=1`) serves everyone in plain HTTP, for a server behind
a reverse proxy that does the TLS. The client's address is the connection's: no address is
read from an `X-Forwarded-For` or `Forwarded` header, here or anywhere else in the server, so
for plain HTTP a proxy on another machine is a client that is not local unless that option is
set, and one on the same machine is local. (Whether a request needs a key is another question:
[From the machine itself](#from-the-machine-itself), and `--no-local-admin` for a server behind
a proxy on its machine.)

**Several listeners.** `--listen ADDR:PORT` is repeatable (`listen_more` after the first, or
`"listen": [...]` in a configuration file): every listener serves the same API, GUI and
certificate. The server is "on loopback" (open without a key, [API keys](#api-keys)) only when
all of them are. `,public=N` after a listener's address says that it is what answers on port
`N` of the machine's public address, for a port forward or a server that cannot bind a low
port: `--listen 0.0.0.0:8443,public=443`.

**The GUI and the key.** The GUI's requests are relative to the page's address, and its key is
sent in the `Authorization` header (kept by the browser per origin: `http://HOST:8080` and
`https://HOST:8080` are two, so the key is entered once for each). No cookie is used. The CORS
headers of `--cors` are the same on both.

**Clients of another oxinfer.** `--peer`, `oxinfer keys --server` and `oxinfer cluster --server`
take `[http://|https://]HOST:PORT[,fingerprint=SHA256]`:

- `http://`: plain HTTP. `https://`: TLS, and the certificate must be one of: the one whose
  SHA-256 (of the certificate, or of its public key) is given with `fingerprint=`; a
  certificate a public authority vouches for, for that name (the roots built into the binary,
  not the system's); or, for a server met for the first time, the one it shows, which is then
  recorded (`known_peers.json` in `--tls-dir`, the public key's SHA-256 by address) and said
  on standard error with its fingerprint. A recorded server that later shows another key is
  refused, with both fingerprints and how to accept the change. Nothing is sent before the
  certificate is accepted, and verification is never turned off.
- Without a scheme: plain HTTP to a loopback or local address (as above); for any other, the
  server is first asked `GET /v1/cluster/hello` in plain HTTP, and spoken to over TLS when it
  says it takes it. One that does not say so (an oxinfer from before this, or `--no-tls`) is
  spoken to in plain HTTP, with a line that says so once; that question can be answered by
  whoever sits on the way, so name a server on a network you do not trust `https://`.

Checked here, all on one machine: `curl http://127.0.0.1:PORT/v1/models` and
`curl -k https://127.0.0.1:PORT/v1/models` against one server (the same answer); `curl
--cacert ~/.cache/oxinfer/tls/self.crt https://localhost:PORT/` verifies; a streamed chat
completion over `https://` (Qwen3.5-0.8B); `openssl s_client` shows the certificate with the
fingerprint the server printed, the names above, `CA:FALSE`, `Digital Signature` and `TLS Web
Server Authentication`; `oxinfer keys list --server https://127.0.0.1:PORT,fingerprint=...`.
The tests (`src/server/tls_tests.rs`) cover the two protocols on one port and on several
listeners, keep-alive, a streamed response and a 3 MB upload over TLS, connections that go
silent, the table of local addresses, the redirect, the refusal and the exemptions (with the
client's address given to the policy, since every test client is a local one), the
certificate's files, modes, reuse and renewal, and pinning. **Not checked**: a browser (which
certificates Chrome, Firefox and Safari accept, and what they show); a client at an address
that is not local, over a real network; Windows and macOS (the code builds for the static
Linux target's rules, `cfg(unix)` aside, and was only run on Linux); the interfaces' addresses
on anything but Linux, where only the loopback, listener, `--public-ip` and cluster-observed
addresses are in the certificate.

#### The g-dns.net names

`<label>.g-dns.net` resolves to the address its label encodes: the address's bytes (4 for
IPv4, 16 for IPv6) in lowercase base32 (RFC 4648) without padding, 7 characters for IPv4 and
26 for IPv6. `168.100.244.251` is `vbspj6y.g-dns.net`, `2001:db8::1` is
`eaaq3oaaaaaaaaaaaaaaaaaaae.g-dns.net`. A machine with an address and no name of its own has
one this way, which a certificate can carry.

#### A trusted certificate

When a listener serves the machine's **public port 443 or 80** (bound to it, or declared with
`,public=443` / `,public=80`), the server asks a certificate authority for a certificate that
browsers accept, by itself: ACME (RFC 8555), [Let's Encrypt](https://letsencrypt.org/) by
default. Nothing is asked otherwise: the authority can only check a name on those two ports.

```sh
# public 443 forwarded to this machine's 8443; the address is the machine's own, or given
oxinfer serve --listen 0.0.0.0:8080 --listen 0.0.0.0:8443,public=443 --public-ip 203.0.113.7
```

- **The name** is `--tls-name NAME` (`tls_name`) when you have a DNS name of your own that
  points at the machine; else the g-dns.net name of the machine's public address. That address
  is, in this order: `--public-ip ADDR` (`public_ip`); the address a listener is bound to, when
  it is a public one; the one public address the other members of a cluster see this machine at
  (none when they see two different ones). No outside service is asked what the address is.
  When it cannot be told, one line says how to give it, and the self-signed certificate is
  served.
- **Before the authority is asked**, the name is resolved and must give an address the server
  knows as its own (and, for an authority that is not on this machine, a public one); else
  nothing is asked, and it is looked at again five minutes later.
- **The check**: with public port 443, TLS-ALPN-01 (RFC 8737): the authority connects with the
  protocol `acme-tls/1` and is shown a certificate made for the challenge. With public port 80
  only, HTTP-01: it fetches `/.well-known/acme-challenge/TOKEN` over plain HTTP, which is
  served to it (not redirected) while the challenge lasts. With both, TLS-ALPN-01 first.
- **The terms of service.** Asking for a certificate is agreeing to the authority's terms on
  your behalf. It is done without a flag when a listener serves public 443 or 80 (which is
  itself something you declare); before the first request the server prints the authority's
  address, the name, the check and the address of the terms, and `--no-acme` (`acme=0`) turns
  it all off. `--acme-directory URL` (`acme_directory`) names another authority; Let's
  Encrypt's staging one is `https://acme-staging-v02.api.letsencrypt.org/directory` (the same
  protocol and checks, certificates no browser accepts, generous limits).
- **What is kept**, in `acme/<8 hex digits per authority>/` under `--tls-dir`, files at mode
  0600: the account key (ECDSA P-256, `account.key`), the certificate chain and its key
  (`NAME.crt`, `NAME.key`), and `state.json` (the account's address, and per name when a
  certificate was last asked for, the failures since, the authority's `Retry-After`). A
  restart serves the certificate kept and asks nothing.
- **How often.** The authority's limits are per registered domain, and `g-dns.net` is one
  domain for everyone who uses these names, so the server holds back: a certificate is renewed
  at two thirds of its life (day 60 of 90); a name's certificate is asked for (the signing
  request sent, which is what the authority counts) at most once a day whatever came of it;
  a failure waits five minutes before the next try, doubled by each further failure up to a
  day; an authority's `Retry-After` is kept when it is later. All of it is remembered across
  restarts. While no certificate is held the self-signed one is served, and why is said once.
- **Once a certificate is held**, a client that asks for that name (SNI) gets it, on every
  listener; a client that asks for another name, or none (an address), gets the self-signed
  one. Clients that are not local are redirected to `https://NAME:PORT/` (to the listener of
  public port 443 when the request came to the one of public port 80).
  `Strict-Transport-Security: max-age=86400` is sent with the trusted certificate only. `tls`
  in the status has `trusted` (the name, the fingerprint, `not_after`) and `acme` (the state,
  the last error, the next attempt).
- **In a cluster** each member asks for its own certificate, for its own address, with its
  own account. No private key is copied between members.

`--tls-cert` turns this off (the certificate is yours), and so does `--tls-dir none` (there
would be nowhere to keep a certificate, and one would be asked for at each start).

**No certificate was obtained from Let's Encrypt, or from any real authority**: this was
written on a machine that serves no public port 443 or 80. What was checked is the client
against an ACME authority that runs inside the tests (`src/server/acme_tests.rs`): it
implements the directory, nonce, account, order, authorization, challenge, finalize and
certificate endpoints, verifies each request's ES256 signature, nonce and URL, performs the
HTTP-01 fetch and the TLS-ALPN-01 handshake against the server under test (the `acme-tls/1`
protocol, the certificate's name and its critical `acmeIdentifier` extension), checks the
signing request, and issues from a CA of its own; then that the issued certificate is served
for its name and verifies against that CA, that a restart reuses it without a request, that a
failed check and a `429` with `Retry-After` are waited out, and that nothing is asked without
a public port. The renewal times and the waits are tested as pure functions. That authority
is spoken to in plain HTTP on a loopback address, which the client accepts for an authority on
this machine only: the HTTPS to a real one (rsurl, the hub's client) is the hub's path, not
exercised by these tests. To check it for real, on a machine whose public port 443 or 80
reaches the server, with the staging authority first:

```sh
oxinfer serve --listen 0.0.0.0:443 --public-ip ADDR --tls-dir /tmp/oxinfer-tls-staging \
    --acme-directory https://acme-staging-v02.api.letsencrypt.org/directory
# [ACME: asking ... for a certificate for NAME ...] then [ACME: a certificate for NAME was issued ...]
curl -vk https://NAME/v1/models          # issuer: (STAGING) Let's Encrypt
```

(`ADDR` is the machine's public address, `NAME` the name the server prints: `--tls-name`, or
ADDR's g-dns.net name; an unprivileged server takes `--listen 0.0.0.0:8443,public=443` behind
a forward of port 443.) Then without `--acme-directory` and `--tls-dir`, for the real one:
`curl https://NAME/v1/models` without `-k`. Both runs are from a client outside the machine's
network: a local one may also use plain HTTP.

### Connections and open files

Every connection is an open descriptor of the process: a client's, a cluster link, a request sent
on to another machine. So is every mapped weight file. A shell's usual limit is 1024
(`ulimit -n`), and a server that reaches it can take no connection any more.

**The limit.** When a server starts (`oxinfer serve`, `oxinfer web`, a server made through the
library or the C API) it raises its own soft limit to the hard limit, which needs no privilege:
nobody has to run `ulimit -n` first. On Linux that is `setrlimit`; in the static Linux binary,
which has no libc, the `prlimit64` system call; on macOS the hard limit, else
`kern.maxfilesperproc`, else 10240 (the kernel refuses more than it allows per process);
nothing on Windows, where sockets are not counted this way. It says nothing, unless the limit
is still under 4096 afterwards (the hard limit is that low: `ulimit -Hn`): one warning line.
`GET /api/web/activity` has the count and the limit under `process`: `open_files` (Linux: the
entries of `/proc/self/fd`) and `open_files_limit`. A count that keeps growing is a leak.

**Workers and waiting connections.** `--workers N` (default 32) connections are served at
once, each by one worker from its first byte to its end. The others wait their turn, at most
64 per worker (256 at least, 4096 at most, and never more than a quarter of the limit above,
since each waiting connection is a descriptor too); beyond that they wait in the kernel's
queue. While connections wait:

- a connection is closed as soon as its request is answered, instead of being kept for the
  client's next one, and a connection that is between two requests, or has not sent its
  first, is closed after one second of silence. The client opens another and takes its turn,
  as it does when any server closes an idle connection;
- a connection that falls silent in the middle of a request is closed after 5 s (30 s
  otherwise).

Without that, as many clients that keep their connection as there are workers hold the whole
server: a GUI tab that polls every two seconds never leaves its connection idle for the 30 s
after which it would be closed, and an SDK keeps a pool of them. Everyone else then waits in the
queue, is never answered, and stays there after giving up, since nobody reads the connection
to find it closed: one descriptor each, until none is left. A response that streams, and a
request that is being answered, are never cut short by this.

The same holds when the server stops (`Running::stop`, `oxi_server_stop`, the idle shutdown):
the requests under way are answered, and a connection that asks nothing is closed after that
second instead of being read for the rest of its 30 s. A server with one connection kept open
by its client took 30.0 s to stop before that, and takes about one now (`http::tls_tests`).

**When no descriptor is left** all the same: the listener waits before it tries again (50 ms,
doubling to one second; one line in the log every 5 s at most), and closes the connections it
cannot take instead of leaving their clients to wait (it keeps one descriptor in reserve for
that). The cluster port stays open. A connection to a member that fails for want of a
descriptor is not held against that member's address (it would be asked for reverse links:
more connections). The plain GETs the server makes itself (the release check, an image a
request names by URL) close their connection with the answer.

What it does not do: a request that is not streamed runs to its end when its client has gone
(the worker is in the handler, not reading the connection), and holds its worker and its
connections until then.

**What was checked**, on Linux x86-64, with the released static binaries of 0.0.27 and 0.0.28
and builds of this tree (the usual one and the static one):

- A server started under `ulimit -Sn 1024` has 1048576 (the hard limit there) afterwards, in
  both builds, as `/proc/PID/limits` and `open_files_limit` say; 0.0.27 stays at 1024.
  `open_files` was 19 where `ls /proc/PID/fd` listed 18 (the request's own connection).
- 32 clients that keep their connection and ask every 2 s, 32 workers, a limit of 1024, and 30
  clients a second that connect, ask, and give up after a second. Before (0.0.27, 0.0.28 and
  this tree before the change): none of 900 was answered and the server held 949 descriptors
  when they had all left (49 before them); 0.0.27 reached 1024 after 35 s and wrote
  `accept error: Too many open files (os error 24) (+99 suppressed)` between the lines of the
  polls it still answered. After: 898 of 900 answered within their second, 39 to 50
  descriptors throughout.
- A limit of 64, 150 silent connections to the cluster port and 150 to the HTTP port. Before,
  the cluster port refused connections from then on (its thread ended at the first accept that
  failed), in all three versions. After: a client that cannot be taken gets a reset instead of
  a timeout, and both ports answer again once the connections are gone, with the 19
  descriptors of the start.
- `GET /health` with a member of the cluster down never answered, in all three versions (it
  locked the member's state twice), and nothing that needed that state answered after it:
  requests with a key, polls, cluster connections. Requests without a key were still refused
  at once. 60 clients later the server held 63 connections their clients had closed, 81
  descriptors for 18. It answers now ([cluster.md](cluster.md#failures)).
- The release check left a connection to GitHub open for as long as 0.0.28 ran (closed by
  GitHub after a minute, never by the server); it is closed within the same 30 s now.
- `tests/descriptors.rs` (a process of its own) counts `/proc/self/fd` around the clients
  that stay, the limit reached on both ports and the fetch, and
  `src/server/cluster/fd_tests.rs` asks `/health` with a member down: each of the four
  changes taken out makes its test fail.

macOS and Windows: compiled (`cargo clippy --target aarch64-apple-darwin` and
`x86_64-pc-windows-msvc`), not run. The static binary for aarch64: compiled only.

### Several machines

`--cluster` makes the server a member of a cluster, `--join HOST:PORT` (with the cluster's secret
in `$OXINFER_CLUSTER_SECRET` or `--cluster-secret @FILE`) joins the cluster of another member;
`oxinfer cluster status | secret | join | leave | enable | forget` does the same on a running
server. The membership is kept in a state directory, so later starts need no flag, and a server
started beside a running member on the same state directory (another `oxinfer serve` on the
machine, for a test) takes no part, writes nothing there and says so; with `--cluster` or
`--join` it does not start. `--no-cluster` skips the look, `--cluster-dir DIR` makes it a
member of its own ([One member per state directory](cluster.md#a-cluster)). Members authenticate each other from the secret (which is never sent), talk over
mutual TLS on a port of their own (the HTTP port plus one), find each other's addresses,
measure them, list each other's models, and send each request to the member that should run it:
where the model is loaded, else where it fits and its files are, the newest version first. A
chat model that fits no member is split between two by itself. `GET /v1/cluster` is the member's
state and its view of the cluster. `GET /v1/cluster/models` is every model the cluster has
(listed, loaded, or only in a member's cache) with where it is; `POST /v1/cluster/models/load`,
`/models/unload` and `/v1/cluster/downloads` act on the member the model belongs on (the one
that has the files, the memory, a GPU; or the one named), whichever member is asked, by the
management API's rules on the member that is asked. The [API keys](#api-keys) a member stores
work on every member ([API keys in a cluster](cluster.md#api-keys-in-a-cluster)). The `/api/web/` endpoints stay about the
server they are sent to. A server that is given none of this opens no other port and
behaves as before. The design, the security of it, the rules and what was checked:
[Several machines](cluster.md).

`--peer [https://]HOST:PORT[,key=KEY][,fingerprint=SHA256]` (repeatable) is the older, static way: it names another `oxinfer
serve` whose models are listed with this server's and take requests through it, with the peer's
API key, over plain HTTP on a local network and [HTTPS](#https) beyond it. A chat model too large for one machine can also be split by hand with
the model option `split=HOST:PORT` and an `oxinfer split-worker` on the other one. Both are
described on the same page.

A request whose model code panics (the other half of a split model gone, say) is answered with
an error (a 502 `split_unavailable`, a 500 `gpu_pass_failed` when a pass failed on the GPU
part of the way and the conversation's state on the device could not be put back
([Metal failures](platforms.md#metal-failures): the next request starts the conversation
from its prompt), else a 500 `internal_error` with the panic's message; an error event on a
stream) instead of a connection that closes.

### Models on request

A request may name a model that is not listed: a repo id (`org/name`, or `org/name:QUANT` for a
GGUF repo; see [Model ids](models.md#model-ids) for the forms and for what a GGUF repository
named without its quant is answered) or a preset of the catalog. It joins the list (`/v1/models`), its files are fetched
when the cache does not have them all, and it is loaded and run, all within that request (a
streamed chat request reports the download and the load as progress events). Before fetching,
the server checks that the missing files fit on the cache's disk, keeping 1% of it (at least
1 GB) free, and that the model fits in `--memory-gb`; otherwise the request fails with a 507
(`insufficient_storage` or `insufficient_memory`) and nothing is fetched. A name the hub does not
have is a 404 (`model_not_found`); when no hub answers and the model is not in the cache, a 503
(`hub_unreachable`). Local paths are never taken this way (give them with
`--model`). [LongCat-Video-Avatar](longcat-avatar.md) is refused by name (its repository id and
its presets): no route serves it.

```sh
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "ggml-org/Inkling-2-Mini-GGUF:Q8_0", "messages": [{"role": "user", "content": "Hi"}]}'
```

This is on for `oxinfer serve` and `oxinfer web` (`--no-auto-models` turns it off; in the library
and the C API, `auto_models=1` turns it on). It only works where models may be managed: a
loopback listener, or one with `--api-key` or stored [API keys](#api-keys). Requests from
another site's page (an `Origin` that is not the server's, or on a loopback listener a `Host`
that is not a loopback name) never add models. A request with a user key adds a model only when
its files are already in the cache, and never fetches.

Model options: those of the engine for chat models (`quant`, `device`, `mmap`, `stream`, `mmproj`,
`draft`, `mtp`, `lookup`, `prompt_cache`, `max_context`, `prefill_chunk`, `prompt_reuse`, `prompt_cut_min`, `gpu_decode`, `gpu_chain`, ...; see
[As a library](library.md#as-a-library)),
of the loader for the other kinds (Whisper `encoder` / `decoder` precision, Orpheus `snac` and
`quant`, FLUX `transformer` / `base`, Stable Diffusion [`lora`, `lora.ID`, `lora_warm`, `lora_cache`, `lora_cache_mb`, `clip_cache`](#per-request-stable-diffusion-loras) and `gpu_pass`, ...), and:

| Key | Meaning |
|---|---|
| `kind` | `chat`, `rerank`, `embedding`, `image`, `transcription`, `speech`, `video`, `isolation`, `separation`, `vad`, `depth`, `segmentation` or `ocr` (default: detected). An Orpheus checkpoint is detected as `speech` (a GGUF file by the `orpheus` in its name) and answers chat requests with a 400 that says so; `kind=chat` serves its Llama as a text model on the chat endpoints instead (checked with the Q4_K_M GGUF). A GGUF repository is named with its file, `org/name:QUANT`: without it the model's requests fail with the list of the repository's GGUF files |
| `system` | system prompt when a request has none (default none; `default` for the CLI's prompt with the local date, weekday and time zone, the same all day; a conversation keeps the one of its first turn) |
| `think` | thinking by default (`1`); requests override it |
| `reasoning_effort` | the reasoning budget when a request sets none, for the models whose prompt says it: DeepSeek V4.1 a number from 1 to 100, `low`, `high` or `max`; DeepSeek V4 `max` |
| `max_tokens` | reply length when a request sets none (default 4096) |
| `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty` | sampling defaults (default OpenAI's: temperature 1, top-p 1; no top-k, min-p or penalty) |
| `no_repeat_ngram` | the n-gram ban when a request sets no `no_repeat_ngram_size` (default 0: off) |
| `prompt_name` | embeddings: the named prompt used by default (`query`, ...) |
| `memory_gb` | the memory the model is counted for |

Server options: `--listen ADDR` (port 0 picks one), `--api-key KEY` (or `$OXINFER_API_KEY`;
requests need `Authorization: Bearer KEY`), `--keys-dir DIR|none` (where the [API keys](#api-keys)
made with `oxinfer keys` are stored; a server that uses the library's or the C API's defaults
reads `~/.cache/oxinfer/keys` too, `keys_dir=none` for none), `--cors ORIGIN`, `--max-body-mb N` (default 64; see [Images from clients](#images-from-clients)),
`--preload`, `--download`, `--memory-gb F`, `--idle-unload MIN`, `--idle-shutdown MIN`, `--no-auto-models`,
`--cache-dir DIR`, `--threads N`,
`--stall-accept S`, `--stall-first S`, `--stall-token S`, `--stall-load S`, `--failover N`, `--suspect S`
([a request that makes no progress](cluster.md#a-member-that-takes-a-request-and-produces-nothing): defaults 30, 180, 120, 1800, 2, 60; `0` turns a limit off),
`--prompt-cache DIR|auto|none` and `--prompt-cache-gb F` (the chat models' prompt cache),
`--learn-dir DIR|none` (the [profiles](#profiles-episodes-and-outcomes)' logs and adapters),
`--opencode-context N|none` (the cap on the context written to [opencode](#opencode)'s entries),
`--skycua-port PORT` ([SkyCUA on loopback](skycua.md), disabled by default),
`--fermion-port PORT` ([Neutrino-2 on loopback](neutrino.md), disabled by default),
`--response-store-mb N` ([stored responses](#stored-responses), default 0),
`--thinking-key KEY` (the key of [thinking signatures](#anthropic-messages-api)),
`--listen ADDR:PORT[,public=N]` (repeatable), `--tls-cert FILE --tls-key FILE`, `--tls-dir DIR|none`, `--no-tls`,
`--allow-plain-http`, `--no-local-admin` ([From the machine itself](#from-the-machine-itself)), `--tls-name NAME`, `--public-ip ADDR`, `--no-acme`, `--acme-directory URL` ([HTTPS](#https); `--self-signed` is
accepted and changes nothing: it is what a server without `--tls-cert` has), `--workers N` (connections served
at once, default 32), `--quiet`; `web=1` (the key of `ServerOptions` and `oxi_server_new`; what `oxinfer web` sets) also serves the [web GUI](web.md) and its `/api/web/` management API, whose release check (at most one anonymous request to GitHub an hour, made when the GUI asks and, in `oxinfer serve` / `oxinfer web`, by the server itself, which then installs a newer release once idle and restarts into it; [Updates](web.md#updates)) `--no-update-check` / `update_check=0` turns off, and `--no-auto-update` / `auto_update=0` keeps without the unasked install (`update_feed=FILE_OR_URL` reads the release from elsewhere; a server made through the library or the C API is never replaced). Media URLs in requests may be `data:` URLs or `http(s)://` URLs,
which the server fetches (`--no-remote-media` turns that off); local paths and `file://` URLs
only with `--local-media`, for trusted clients. `--config FILE` reads the same options as JSON:

```json
{"listen": "0.0.0.0:8080", "api_key": "...", "memory_gb": 64,
 "models": ["qwen=Qwen/Qwen3.8-27B,quant=q4,mtp=1",
            {"id": "embed", "model": "Qwen/Qwen3-Embedding-0.6B", "options": {"prompt_name": "query"}}]}
```

On Linux and macOS, `kill -HUP PID` restarts a running `oxinfer serve` or `oxinfer web` into the
executable now at the path it was started from (after the binary was replaced), with the same
arguments on the same address and in the same process; a new executable that does not answer
`--version` leaves the server running as it was. The requests running get up to 60 s to end (a
second SIGHUP: at once), no model is loaded meanwhile, and SIGTERM and SIGINT still end the
server: [On SIGHUP](web.md#updates).

In the library, `oxinfer::server::Api` handles a request without any transport (method, path,
content type, body in; a complete body or a streamed one out), and `oxinfer::server::http::start`
serves it; `Engine::chat` runs a whole conversation (a list of `Message`s) with the cache reuse
above. The C API has `oxi_server_new` (the options as `key=value` pairs or JSON),
`oxi_server_start` / `oxi_server_stop`, `oxi_server_handle` (one request, streamed bodies through a
callback) and `oxi_engine_chat`.

### Checking client compatibility

Run `cargo test --profile ci --features server --test server` for the local fixtures. These
include parallel and cancelled requests, cache reuse across restarts, streamed log probabilities
and idle unload. Set `OXINFER_E2E_CHAT` to repeat those checks with a full chat model.

To exercise both official Python clients, install `openai` and `anthropic` in a virtual
environment and start `oxinfer serve --model chat=Qwen/Qwen3-0.6B --model bge=BAAI/bge-small-en-v1.5`.
Run the following against its address, adding `--api-key KEY` if required. The OpenAI client
uses the URL ending in `/v1` and the Anthropic client adds that path itself.

```sh
python3 tools/openai_check.py http://127.0.0.1:8080/v1 --chat chat --embed bge
python3 tools/anthropic_check.py http://127.0.0.1:8080 --chat chat
```

The Anthropic check exercises token counting, plain and streamed tool calls, a tool result,
stop sequences, usage and invalid request errors. `tools/openai_check.py` uses the official
`openai` Python client (chat, multi-turn with cache reuse, streaming, stop sequences, tool calls
and their results, streamed tool calls, thinking, structured outputs, forced tool calls, log
probabilities, completions, errors, vision, embeddings, image
generation and editing, speech as WAV and streamed PCM, transcriptions as JSON, verbose JSON and
SRT): all pass with Qwen/Qwen3-0.6B (chat), Qwen/Qwen3.5-0.8B (vision), BAAI/bge-small-en-v1.5,
stabilityai/sd-turbo, openai/whisper-tiny and the Orpheus Q4_K_M GGUF, and the chat and vision
checks with mlx-community/gemma-4-e2b-it-4bit, which also transcribes `input_audio` parts. The chat
checks with structured outputs, forced tool calls and log probabilities were run with
mlx-community/Qwen3-4B-4bit on the CPU: all pass.

## Structured outputs, forced tool calls and log probabilities

`response_format: {"type": "json_object"}` and `{"type": "json_schema", "json_schema": {"schema":
{...}}}` constrain the reply while it is decoded (`src/constrain/`, no dependency): the schema is
compiled to a grammar over bytes, and at every step the logits of the tokens that would leave the
grammar are masked before sampling, so the answer is always a prefix of a valid document, and a
valid document when the reply ends by itself. A token that spans several grammar symbols (`","`,
`"}]`) is followed through all of them; a multi-byte character split across tokens is tracked byte
by byte (only bytes that keep the text valid UTF-8 pass); special tokens never pass as text; the
end-of-turn token passes only once the document is complete. A thinking block is not constrained
(`reasoning_content` stays free text, but the reply cannot end in it); the grammar starts when it
closes. A reply cut by `max_tokens` has `finish_reason: "length"` and holds the start of a
document, as with OpenAI. The schema is always enforced, with or without `strict`.

The supported schema subset is the one of OpenAI's strict structured outputs:

| Keyword | Notes |
|---|---|
| `type` | `object`, `array`, `string`, `number`, `integer`, `boolean`, `null`, or a list of them |
| `properties`, `required`, `additionalProperties` | keys are written in the schema's order; properties that are not required may be left out; `additionalProperties: false` (also assumed next to `properties`); an object without `properties` takes any keys, with values of `additionalProperties` when that is a schema |
| `prefixItems`, `items`, `minItems`, `maxItems` | positional schemas followed by a shared item schema. Bounds and prefix length up to 10 000. |
| `minLength`, `maxLength` | string length in decoded Unicode code points, with bounds from 0 to 10 000 |
| `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum` | integer bounds of up to 15 digits on an explicit `integer` type, including unions with nonnumeric types |
| `enum`, `const` | any JSON values satisfying the other constraints on the same schema node. If none qualify the request returns 400. |
| `anyOf` | |
| `$ref`, `$defs` / `definitions` | references inside the schema (`#`, `#/$defs/...`), recursion included |
| `title`, `description`, `default`, `examples`, `format`, `$schema`, `$id`, `$comment`, `deprecated`, `readOnly`, `writeOnly` | constrain nothing (string formats are not enforced) |

Anything else (`pattern`, `multipleOf`, `oneOf`, `allOf`, `not`,
`patternProperties`, `additionalProperties` next to `properties`, remote `$ref`,
a reference cycle that never reaches a value, ...) is a 400 naming the keyword and where it is
(`#/properties/n: schema keyword "multipleOf" is not supported`): a schema is never partly applied.
The root may be any type. Whitespace between JSON tokens is none, one space, or a newline and
up to 16 spaces or tabs (compact or indented output, never an endless run); numbers have at most
15 integer digits, 16 fraction digits and 2 exponent digits; `\u` escapes are whole code points
(no lone surrogates), so every reply parses with a strict parser.

String bounds are inclusive. With no explicit type they imply `string`, as
array bounds imply `array`. An emoji and its JSON surrogate pair escape
each count as one character. Combining marks count separately. For
example, `{"type":"string","minLength":1,"maxLength":1}` accepts `"🚀"`
and `"\uD83D\uDE80"` and rejects `"e\u0301"`. The same checks apply to
strings in tool arguments and to `enum` and `const` values.

Use `prefixItems` for tuples. For example,
`{"type":"array","prefixItems":[{"type":"string"},{"type":"integer"}],"minItems":2,"items":false}`
accepts `["Paris",42]`. Without `minItems`, shorter arrays including
`[]` also qualify. Each entry of `prefixItems` describes one position.
An `items` schema applies to all remaining positions. Set it to `false`
to end the array at or before the last listed position.

For example, `{"type":"integer","minimum":1,"exclusiveMaximum":101}`
accepts integers from 1 through 100. Bounds constrain generated digits
and apply to literals inside `enum` and `const` too. Fractional bounds,
bounds on the general `number` type and empty integer ranges are errors.

`tool_choice: "required"` and `tool_choice: {"type": "function", "function": {"name": ...}}` force
the reply (after any thinking) to be one tool call, with the same machinery: the grammar is the
model family's call syntax (Qwen3's JSON in `<tool_call>`, Qwen 3.5 / 3.8's `<function=...>` with
`<parameter=...>` elements, Gemma 4's `<|tool_call>call:NAME{...}` with `<|"|>` strings, Mistral's
`[TOOL_CALLS]NAME[ARGS]{...}`, DeepSeek V4's DSML block; the markers as their special tokens) with
the arguments of the tool's `parameters` schema (the subset above; a schema outside it is a 400).
In the formats that write string arguments bare (Qwen 3.5 / 3.8, DeepSeek V4) a string cannot hold
`</`, and a parameter declared as a string now stays one when its text reads as JSON (`"42"`).
A forced call cut by `max_tokens` is not reported as a call. With `response_format` and tools but
no forced call, the model chooses between the document and a call.

`logprobs: true` with `top_logprobs: N` (0 to 20) returns `{token, logprob, bytes, top_logprobs}`
in `choices[].logprobs.content` for each whole token in the visible answer. Thinking, delimiters,
tool calls and stop sequences have no entries. A stream holds back a token's entry until its
whole text is visible. If a stop sequence begins inside that token, the visible prefix remains
in the text and the server omits the token's entry. `usage.completion_tokens` still counts
the generated tokens. `/v1/completions` takes `logprobs: N` and returns the legacy `tokens` / `token_logprobs` /
`top_logprobs` / `text_offset`. The log probabilities are of the distribution the model produced:
the softmax of its logits at temperature 1, before the repetition penalty, `temperature`, `top_p`,
`top_k` and before any constraint (as OpenAI's, which do not move with the sampling settings; a
token that a constraint forced can therefore be unlikely, and a probability of zero is shown as
-9999). `bytes` are the token's own bytes, so a character split across tokens can be put together.

The mask and the log probabilities are applied in the sampler, which every decoding loop goes
through with the model's logits, on the CPU and with GPU decoding alike. Speculative decoding
keeps them exact: verification masks the target's distribution at each position (a draft token
outside the grammar is rejected and replaced from the masked distribution), and DSpark / MTP
drafts are themselves drawn under the mask of a forked grammar state, so they stay acceptable;
prompt-lookup drafts are checked the same way. Gemma 4's greedy drafter loop, which does not
sample, is bypassed for such requests (plain decoding), and a Core ML model that returns only its
argmax refuses them. In the library these are `ChatConfig::response_format`, `tool_choice` and
`logprobs` (`Reply::logprobs`, `Delta::logprob`); in the C API `oxi_engine_set(e,
"response_format", ...)`.

Checked on real weights with `cargo test --release --test server -- --include-ignored structured
logprobs` (`OXINFER_E2E_CHAT` picks the model, `OXINFER_E2E_OPTS` adds model options): a nested
schema (enum, `anyOf`, array of objects) on four prompts that never describe it, greedy and at
temperature 1, and forced calls (`required` and a named function) on three prompts, of which two
ask for no tool. Every reply that ended by itself parsed and validated, and every forced call was
one call with arguments of its schema: with Qwen/Qwen3.5-0.8B on the CPU (6 of 8 schema replies
complete in 300 tokens, the others cut by the limit; 12 of 12 calls), the same with `lookup=1`
and with `mtp=1`, and with GPU decoding (CUDA; 4 and 5 of 8 complete in two runs, 12 of 12 calls); with
mlx-community/Qwen3-4B-4bit on the CPU, alone and with the DSpark draft
`deepseek-ai/dspark_qwen3_4b_block7` (8 of 8 and 12 of 12 each). Unit tests cover the rest:
accept / reject sets of the grammar and of every schema keyword, masks compared with a direct
check of every token along whole documents on a vocabulary with tokens that span symbols and
split characters, replies sampled from random logits (all valid documents), each family's call
syntax against its own renderer and parser, and prompt-lookup and DSpark rounds under a filter
giving exactly the tokens and log probabilities of plain filtered decoding.

Log probabilities do not depend on streaming: on a newly loaded model the entries of a streamed
and of a plain request are identical (difference 0 on both models). They do follow the cache: a
request that repeats the previous conversation feeds only the tokens the cache lacks, so on
models that keep a prefix (Qwen3, Gemma, Llama) the last prompt token then runs alone on the
decode kernels instead of inside the prompt's pass on the prefill kernels, which is a slightly
different computation (as it always was for the text). With 4-bit weights that is visible: on
Qwen3-4B-4bit the same request repeated (15 of 16 prompt tokens cached) gave the same tokens with
log probabilities up to 0.42 apart, where the logits of the two pass shapes themselves differ by
up to 0.63 (KL 1.3e-4, `examples/prefill_kl` with `--chunk 15` against one pass; 2.4e-5 and KL
2.6e-12 on the bf16 Qwen3.5-0.8B). Qwen3.5's recurrent layers cannot keep a prefix of a repeated
prompt, so there a repeat recomputes it and gives identical values.

The same holds for a conversation continued from the cache against the same conversation fed
whole to a newly loaded model: the passes over the prompt are cut elsewhere (the cache's end
instead of the shared prefix), and passes of 32 tokens or more run on the block kernels where
shorter ones take the decode kernels' arithmetic (`GEMM_MIN` in `src/deepseek4.rs`; the prefill
kernels of [internals.md](internals.md)). On the tests' tiny random models, bf16, CPU (AVX-512),
a second turn's top-5 log probabilities over 12 tokens: DeepSeek V4.1 with tools (1409 prompt
tokens, 1201 cached) up to 1.4e-6 apart, without tools (394 tokens, 184 cached) identical;
Qwen3 up to 9.5e-7 (422 tokens, 215 cached) and 7.2e-7 (1450 tokens, 1243 cached); the same
tokens in the four cases. What does not move is a request sent again to a model that goes
back to checkpoints (DeepSeek V4 / V4.1, Inkling-2, Qwen3.5 / 3.6 / 3.8): its first prompt is
fed up to its last token, then that token, and the repeat comes back to the checkpoint there,
so the same passes give the same bits (`deepseek41_seeded_replies_repeat` compares the tokens
of three such requests and of a model without prompt lookup). Where two prompts must give two
replies the tests compare the log probabilities of the first steps, which differ when
anything the model read does, and not the tokens, which a random model may well repeat.

On a quantized model the two shapes differ by more than float rounding, because the CPU
kernels round activations to int8: one plane of 7 bits in a prompt pass, the decode kernels'
in a step. DeepSeek-V4.1-Flash-1214 AD-MXFP4 (streamed, Metal, temperature 0, a 15-token
prompt): the server wrote "from the sun" where the command line, which feeds one message as
one pass, wrote "from the Sun", the two tokens 0.14 apart in logit; a new server process with
`prompt_checkpoints=0` and `--prompt-cache none` (the prompt in one pass) gave the command
line's token, and its repeat of the request (14 tokens cached, the last one a step) the
server's. That family now rounds its passes and steps to two int8 planes, which are the float
products to 1e-4, and gives "Sun" in every one of those cases
([the measurements](deepseek-v4.md#deepseek-v41-flash-1214-ad-mxfp4-on-the-real-weights));
Inkling-2 does the same for its steps. Other quantized models keep one plane
(`OXINFER_ACT_PLANES`, `--prefill-gemm int8x2` or `exact` for a prompt's passes).

Not supported: schema keywords outside the table above, several forced calls in one reply
(`tool_choice: "required"` gives exactly one), audio
output from chat models, the Assistants API, image `url` responses other than data
URLs, and speech formats other than WAV and PCM. Requests that take over 20 s are answered as 200
before they finish (a connection whose client sends nothing for 30 s is dropped),
so an error after that point arrives in a 200 body.
