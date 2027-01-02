# Connect an agent to oxinfer over MCP

`oxinfer serve` and `oxinfer web` expose a Model Context Protocol server at
`/mcp` on the [usual HTTP or HTTPS listener](server.md). An agent can find
a model, run inference and return the result to its client. An administrator
can also compare the hardware across a cluster, download weights and load
models. The agent's own model can stay with its current provider.

## Try it on this machine

Start a server with a small chat model. This downloads the weights on startup
so a user key can run the model immediately.

```sh
oxinfer serve --listen 127.0.0.1:8080 --download \
  --model qwen=Qwen/Qwen3.5-0.8B,quant=q8
```

In a second terminal, create a [user key](server.md#api-keys) once. The command
prints the key on standard output. Keep it in a secret store for future sessions.
The first stored key also makes keys mandatory for network clients.

```sh
OXINFER_API_KEY="$(oxinfer keys add --name mcp-agent --role user --server 127.0.0.1:8080)"
export OXINFER_API_KEY
export OXINFER_MCP_URL=http://127.0.0.1:8080/mcp
```

Use a key even on loopback to limit the agent's permissions. A direct local
connection without a key normally has **administrator access**. For a remote
server, use its reachable [HTTPS address](server.md#https) ending in `/mcp`
and a key issued there. Check the listener's actual port when using automatic
port selection.

### Add the server to your client

An administrator connected directly over loopback can use **Connect apps**
in the web GUI to install or remove an MCP entry for OpenCode, Claude Code,
Cursor or Gemini CLI on the server machine. **This shortcut gives the client
local administrator access.** It writes a keyless loopback URL in the
server user's client settings. A conflicting entry is left alone.

For a client on another machine, **Connect apps** offers separate commands
for model providers and MCP tools. Copy the command and run it where the
client runs.

To configure manually, choose one command below. Keep the single quotes
around the header so the client saves the variable reference. Start the
client with `OXINFER_API_KEY` exported each time.

```sh
opencode mcp add oxinfer --url "$OXINFER_MCP_URL" \
  --header 'Authorization=Bearer {env:OXINFER_API_KEY}'

claude mcp add --scope user --transport http oxinfer "$OXINFER_MCP_URL" \
  --header 'Authorization: Bearer ${OXINFER_API_KEY}'

codex mcp add oxinfer --url "$OXINFER_MCP_URL" \
  --bearer-token-env-var OXINFER_API_KEY
```

Check the registration with `opencode mcp list`, `claude mcp list` or
`codex mcp list`. For client-specific settings see the
[OpenCode](https://opencode.ai/docs/mcp-servers/),
[Claude Code](https://code.claude.com/docs/en/mcp) and
[Codex](https://developers.openai.com/codex/cli/reference/) guides.
A useful first request is “Use oxinfer to check your permissions, list the
available chat models and ask qwen to explain why the sky is blue.”

### Check the endpoint with curl

The following shell function sends one JSON-RPC request at a time. Run it
in the terminal containing both variables. The first two calls list the
available tools and read the built-in instructions for the current role.

```sh
oxinfer_mcp_request() {
  test -n "$OXINFER_API_KEY" || return 1
  printf 'Authorization: Bearer %s\n' "$OXINFER_API_KEY" |
    curl --silent --show-error --fail-with-body "$OXINFER_MCP_URL" \
      -H @- -H 'Content-Type: application/json' \
      -H 'Accept: application/json, text/event-stream' \
      -H 'MCP-Protocol-Version: 2025-11-25' \
      --data-binary "$1" --write-out '\n'
}

oxinfer_mcp_request '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
oxinfer_mcp_request '{"jsonrpc":"2.0","id":2,"method":"resources/read",
  "params":{"uri":"oxinfer://guide"}}'
oxinfer_mcp_request '{"jsonrpc":"2.0","id":3,"method":"tools/call",
  "params":{"name":"oxinfer_system","arguments":{}}}'
oxinfer_mcp_request '{"jsonrpc":"2.0","id":4,"method":"tools/call",
  "params":{"name":"oxinfer_models","arguments":{"kind":"chat","usable":true}}}'
oxinfer_mcp_request '{"jsonrpc":"2.0","id":5,"method":"tools/call",
  "params":{"name":"oxinfer_chat","arguments":{"model":"qwen",
    "prompt":"Why is the sky blue?","max_tokens":128}}}'
```

For the last call, read `result.structuredContent.choices[0].message.content`.
Check both the JSON-RPC `error` and `result.isError` before using a result.

## Discover models and permissions

Read `oxinfer://guide` with `resources/read` for a short workflow. Use
`tools/list` for the exact input schemas visible with your credentials.
`oxinfer_system` takes no arguments and returns `role`, `admin`, `catalog`
and `downloaded_only`. The server checks access on every request.

| Access | What the agent sees |
|---|---|
| User key | Inference on models already downloaded where the request can run. The model and member lists use the same restrictions as `/v1/models` and `/v1/cluster/models`. Static catalog descriptions. No profiles, hardware details, cache inventory beyond available models or management tools. |
| Administrator | Full discovery, inference and model management. `oxinfer_system` includes the local machine, memory budget, disk space, accelerators and cluster member resources. |
| Anonymous, when enabled | Publicly served models and inference, plus static catalog descriptions. Hardware, cache state and management tools are hidden. |

Use **`oxinfer_models`** for inference IDs. Pass an exact `model`, a
case-insensitive `query`, a `kind`, an `action` or a `loaded` flag. Administrators and
users can also filter by `usable`, `downloaded`, `cached` and `member`.

For smaller responses, pass `"compact":true`. The page omits cluster and
local resource details. Read each row's tools as
`result.action_sets[model.action_set]`. This index is local to the page.
Nonempty `cached_on`, `loaded_on` and `loading_on` lists use unique node
names and fall back to IDs for ambiguous or missing names. Either form
works in the `member` filter. Full responses always use stable IDs.

To find a chat model for a tool-using agent, call `oxinfer_models` with

```json
{"kind":"chat","capabilities":["text","tools"],"min_context":32768,"sort":"availability","limit":5}
```

- `capability` and `capabilities` use the same names as the curated catalog.
  All requested features must be advertised by the same ID. Pass a returned
  list straight back as `capabilities`. For chat use `text`, `image-input`,
  `video-input` and `audio-input` as needed. Check the loaded alias, since
  these depend on the checkpoint and its projector. Gemma 4 can include
  both vision and audio towers. Qwen3-VL can take video, while Qwen2.5-VL
  accepts still images. Chat features come from the last load. Tool support
  describes the chat format. It cannot guarantee a correct call for any
  given prompt.
- `min_context` requires a known `context_length` in tokens, including
  room for the reply. A model that has never loaded can be absent from a
  filtered result. Remove the capability and context filters to see it.
- `sort` defaults to `id`. With `availability`, usable models come first,
  then residency and download status break ties, followed by ID. With
  `member`, residency refers to that member. Sorting happens before paging.
- `video_pipeline` accepts `h3`, `ltx`, `magi2-preview`, `joi` and `longcat-avatar`. For
  example, `{"video_pipeline":"joi","loaded":true}` finds loaded Joi
  aliases without relying on their names.
- `has_loras:true` finds [Stable Diffusion adapters](#choose-stable-diffusion-adapters)
  available per request. Use `lora_id` for an exact match in `lora_ids`.
  Both full and compact model rows include the registered IDs.
- `listed` means configured. `usable` includes routable models that the
  server can admit [on request](server.md#models-on-request). A configured
  model can still need a download.
- `cached` refers to files on this machine. `downloaded` includes files on
  a peer or cluster member. The loader checks completeness. `loaded` means
  resident, so prefer a suitable loaded model when latency matters.
- Match `loaded_on`, `loading_on` and `cached_on` IDs to `cluster.members`.
  Use `member` with an ID or unique member name to find cached, loading or loaded copies
  there. With this filter, `loaded` tests residency on that member. The
  returned `loaded` field still describes the cluster as a whole. The
  filter leaves request routing unchanged. For
  local chat models, administrators can check `local.capabilities` after a
  load for `image-input`, thinking, tools and context length.

For specialized models, choose the tool from the served ID's actions.
Aliases can hide the checkpoint name. For example, to find an audio
encoder, pass this to `oxinfer_models`.

```json
{"compact":true,"capabilities":["audio-input","embeddings"],"action":"oxinfer_embeddings"}
```

[GigaAM](gigaam.md) checkpoints can share a kind while serving different
tasks. An SSL encoder such as `gigaam:v3_ssl` takes an array of
`input_audio` parts in `oxinfer_embeddings`. An `emotion-recognition`
checkpoint returns probabilities through `oxinfer_transcribe`. Require
`speech-to-text` for a transcript or `translation` for translation.
When `oxinfer_models` reports `transcription.modes`, pass one value as
`transcript_mode` to `oxinfer_transcribe`. For example, Cohere accepts
`clean` or `verbatim`. Request word timings only when supported. Whisper
also accepts `beam_size`, `patience`, `best_of` and `length_penalty`.

Filter for `language-detection` and call `oxinfer_detect_language` with
a multilingual Whisper model and `file`. Use `top_k` to compare alternatives.
A [Whisper transcription](whisper.md#language-detection-and-transcription-controls)
can include a temperature retry schedule, a prefix and silence thresholds.
For a question about recorded speech, filter for `audio-question-answering`
and send `file` and `prompt` to `oxinfer_answer_audio`. Both tools accept
an uploaded file ID, several files in order, or a clip from `oxinfer_detect_speech`.

For spoken replies, find `speech-to-speech` with `oxinfer_chat` and
request [audio output](server.md#spoken-replies-lfm3-omni-haru).
Find `decisions` with `oxinfer_systemone` for Clef-2 or `oxinfer_decide`
for [JEV and GEV](decisions.md). Use the `choice` capability to find
[Ajax Router](decisions.md#ajax-router). Supply tool names and short descriptions
to `oxinfer_decide` to get probabilities in the same order. The caller decides
which tools to run. Janus and BAGEL image models with `text` and
`image-input` can also answer a question with `oxinfer_chat`. Use plain
text and user image parts for these models. BAGEL also supports thinking.
On servers built with `media`, use `oxinfer_world` to export a 2:1 panorama
with a Depth Pro model or a previously computed radial depth map.

Administrators can also call `oxinfer_cache_list` with `component:true`
to see dependencies such as SNAC, Depth Pro's focal estimator and
LongCat's video base. Each component explains its role, an example
parent model and how to use it. Load the parent for inference.

Use **`oxinfer_catalog`** with any valid API key to search curated checkpoints.
Combine `model`, `query`, `kind`, `action`, `family`, `moe`, `servable`, `capability` and
`max_download_gb`. Use `capabilities` to require several features on the same
checkpoint. The following example finds Qwen4 variants with both tool calling
and image input.

```json
{"family":"Qwen4-35B-A3B","capabilities":["tools","image-input"],"servable":true}
```

For the same results over HTTP, use
`GET /v1/catalog?family=Qwen4-35B-A3B&capabilities=tools,image-input&servable=true`.
Use `true` or `false` for boolean filters. Family IDs and names ignore case.
`servable` means the server has a route for that model type. Check
`oxinfer_models` for availability.

Both searches accept an `action` from `tools/list`. For example, call
`oxinfer_catalog` with `{"action":"oxinfer_segment"}` to find SAM 3. Then
call `oxinfer_models` with `{"action":"oxinfer_segment","downloaded":true}`
to find copies you can use. Use the returned `id` for inference. A served
alias can differ from the repository name.

The `actions` array suggests tools based on the advertised model kind,
known checkpoint and mode. It can be empty for an unknown pipeline or
a checkpoint requiring an external runtime. Inspect the capabilities and
notes for optional inputs. Check the schema for accepted arguments.

For local image directories, `/v1/models` and `oxinfer_models` use the
detected pipeline even before the weights load. Look for `text-to-image`
for generation, `image-edit` for instruction-based edits, `image-to-image`
for an initial image, `inpainting` for masks and `upscaling` for higher
resolution. Qwen-Image-2.1 supports generation and edits without masks.
For `layer-decomposition` models such as Qwen-Image-Layered, call
`oxinfer_edit_image` with one `image` (an image ID works), `layers` from 1 to
8 and an optional caption in `prompt`. The output contains transparent
PNGs in back-to-front order. Omit `n` when replaying this operation.

`oxinfer_system.catalog_hardware` reports whether hardware estimates are
available. Only administrators see cache state, disk space, memory budget
and execution estimates in this catalog. Administrators can filter by `cached`,
`fits`, `family_pick`, `runs_on`, `max_memory_gb` and `min_decode_tok_s`.
Use `family_pick` to find the advisor's recommendation within a family.
The last three filters must match a single variant with known estimates.
The response retains the other variants for comparison. For example, the
following arguments require a GPU variant estimated to fit within 32 GB
and decode at least 20 tokens per second.

```json
{"query":"qwen","runs_on":"gpu","max_memory_gb":32,"min_decode_tok_s":20,"limit":5}
```

Inspect `note`, `servable`, `download_gb` and `variants`. A variant's
`runs_on` is `gpu`, `cpu`, `memory`, `streamed`, `over-budget` or
`catalog-only`. `fits` means the advisor estimates that at least one variant
fits in memory. Allow for context, working buffers and concurrent workloads.
A GGUF suffix such as `:Q4_K_M` selects specific files. Quantizing a
safetensors checkpoint at load time can reduce RAM while leaving the download
size unchanged. For administrators, `checkpoint_bytes` counts the local
files of a complete GGUF selection, including shards. The catalog also gives
this figure for a cached single-file model. `repository_bytes` includes other
files in the same repository. A shared table may belong to several variants,
so use the repository total to estimate the space deleting a folder would free.
The `oxinfer_models` inventory rechecks local GGUFs on each call and can
report `checkpoint_bytes` even for a checkpoint outside the curated catalog.

Both lists return `models`, `total`, `offset` and `next_offset`. Pass the
same filters and set `offset` to `next_offset` until it is null. The default
limit is 10 and the maximum is 50. A catalog match alone says nothing about
availability. Pass the exact `id` from `oxinfer_models` to the inference tool.

For [SkyCUA-27B](skycua.md), filter `oxinfer_models` by `{"action":"oxinfer_cua_act"}`.
The operator starts the policy and registers its local port. The resulting
ID is usable even when `loaded` and `downloaded` are false. The catalog alone
cannot tell you whether a service is configured.

For [Neutrino-2](neutrino.md), the catalog describes the external weights.
A server started with `--fermion-port` also lists a `runtime: "fermion"` chat
ID in `oxinfer_models`. Use that ID with `oxinfer_chat`. The separate local
runtime manages the weights, so a user key can use this route even with
`downloaded: false`.

[GroovaMusic Producer](groovamusic.md) is discoverable in the catalog
with `text-to-music` and remains CLI only. Its license limits use to
noncommercial academic research and prohibits production deployment and
generation services for others.

## Run inference

For video aliases, check `video_pipeline` in `oxinfer_models`. It identifies
`joi`, `longcat-avatar`, `magi2-preview`, `ltx` or `h3` even when a user key cannot see the source.
For LTX retakes, set `video_input` to a source clip and supply `retake_end`
in seconds. Optional fields are `retake_start` (default zero),
`regenerate_video` and `regenerate_audio` (both default true). An H3
Ref2VA release takes `references` with a prompt, including image, audio
and video clips. Use an FL2VA release for text or first and last frames.
After generation check `variants` for separate downloads. A video with an
embedded soundtrack can have `has_audio: true` and no WAV.

These tools require `model` and use the corresponding [server API](server.md).
Pass extra native request fields in `params`, each field only once. Omit
streaming options. Each call returns a complete result. Function calls
emitted by a chat model are for the caller to handle.

| Tool | Main arguments |
|---|---|
| `oxinfer_chat` | `prompt` or OpenAI `messages`, optional `system`, `tools`, `tool_choice`, `response_format` |
| `oxinfer_complete` | `prompt`, optional infill `suffix` |
| `oxinfer_responses`, `oxinfer_messages` | OpenAI `input` or Anthropic `messages`, respectively |
| `oxinfer_count_tokens` | `input` for Responses, optionally with `previous_response_id` to include saved history, or `messages` for Anthropic |
| `oxinfer_tokenize`, `oxinfer_detokenize` | Encode `prompt` or `messages`, decode `tokens` |
| `oxinfer_embeddings`, `oxinfer_rerank` | Embed `input` or rank `documents` against a `query` with a cross-encoder or text embedding model. Use `include` for [extra vectors](embeddings.md#optional-embedding-outputs) or `weights` for [hybrid retrieval](embeddings.md#ranking-documents) with BGE-M3 |
| `oxinfer_decide` | JEV or GEV `state`, `question` and `kind` (`noul`, `score` or `choice`). For `choice`, include `options`. Ajax Router takes `choice` only, up to the model's `max_options` |
| `oxinfer_systemone`, `oxinfer_perturbations` | Clef-2 `state` and `questions`, or CellGemma `decoder` and perturbation fields |
| `oxinfer_generate_image`, `oxinfer_edit_image` | `prompt`, optional `size`, `steps`, `seed`. Edits require `image` and can take a `mask`. Pass `loras` for models that advertise `lora_ids` |
| `oxinfer_transcribe`, `oxinfer_translate` | `file` or array of files, optional `language` and `response_format` |
| `oxinfer_voices`, `oxinfer_speech` | List voices with `model` alone. Synthesize `input` with an optional `voice` as WAV |
| `oxinfer_world` | [Export a 3D scene](hunyuan-world.md#export-a-3d-scene-over-http) from a panorama in `image`. Supply a Depth Pro `model` or a `depth_map`, optionally `sky_mask` and `foreground_masks` |
| `oxinfer_segment` | [Find matching objects](sam3.md) with an `image` and `prompt`. Choose `response_format` of `json`, `boxes`, `png` or `cutout` |
| `oxinfer_detect_speech` | Find [speech regions](gigaam.md#speech-regions-and-clips) in `file`. For transcription use `mode:"chunks"`, `clips:true` and `file_mode:"reference"`, then pass each returned `file_id` to `oxinfer_transcribe` as `file` |
| `oxinfer_separate_audio` | `file` and optional `stems` or `two_stems`. Returns individual [Demucs](demucs.md#web-http-and-mcp) WAV tracks. Prefer `file_mode:"reference"` for long recordings |
| `oxinfer_isolate_audio`, `oxinfer_depth`, `oxinfer_ocr` | `file`. For video depth set `kind` to `video` |
| `oxinfer_cua_act` | A `task` and PNG or JPEG `image` for a [SkyCUA](skycua.md) proposal. Check `status`, `plan.terminal` and `plan.actions`. Review actions before proceeding. Only include confirmed steps in `history`. |
| `oxinfer_generate_video` | For [Joi](joi.md) supply `first_frame`, optional `audio_input` and an optional motion prompt. [LongCat avatar](longcat-avatar.md#serving-a-talking-avatar) needs `audio_input` plus `prompt`, with optional `first_frame`, `frames` and `segments`. [MAGI-2-preview](magi2.md#serving-the-preview) takes `prompt`, optional `first_frame` or image `references`, `seconds`, `size`, `negative_prompt` and optional `refine` size with `refiner_steps`. Other pipelines require `prompt` and may take `first_frame`, `last_frame`, `references` or LTX `audio_input`. Keep the returned job ID |

### Transfer media without putting bytes in the conversation

Read `oxinfer_system.temporary_files` for availability and limits.
When `enabled` is false, discovery omits the file tools and reference
options. Use inline media in that session.
The host application can transfer the bytes directly over HTTP. The MCP
client only needs the file IDs and metadata. Use a direct API key or
trusted local connection. Keep the same credentials for later tool calls.

1. Call `oxinfer_create_file` with the filename, media type and optionally
   the exact byte length. For example, use
   `{"filename":"teapot.png","content_type":"image/png"}`.
2. Read `result.structuredContent`. It contains a pending `file_id`, a
   signed `upload_url` and `max_bytes`. Have the host send a single HTTP
   `PUT` of the **raw bytes** with the matching content type. The server
   returns `status: "ready"` and a signed `download_url`.
3. Pass the ready `file_id` as a string in a media argument. For example,
   replace the sample ID here with the actual one.

   ```json
   {"model":"editor","image":"file-…","prompt":"Change the teapot to blue","file_mode":"reference"}
   ```

4. Read the output file ID and link from `structuredContent.data[0]` for
   an image or directly from `structuredContent` for a binary result such
   as a single WAV. The host can `GET` the signed link to display or save
   the result. A follow-up call can reuse the ID without a download.
5. Call `oxinfer_get_file` with `{"file_id":"file-…"}` to check status or
   obtain a fresh link. Use `oxinfer_delete_file` with the same argument
   to release the file and invalidate its links. This also works while an
   upload is pending.

Resolve root-relative links against the configured server origin. For
example, an MCP URL ending in `/mcp` and a returned path beginning with
`/v1/files/` share the scheme, host and port. The link authorizes the
specified transfer. **Keep it private**, omit the API key on the signed
request and avoid logging the URL. Check `url_expires_at` for the link
and `expires_at` for the file. Refreshing the link leaves the file's
lifetime unchanged. File IDs are temporary and can expire on restart.

| Tool | Where to put a ready file ID |
|---|---|
| `oxinfer_chat` | `image_url.url`, `video_url.url` or `input_audio.data` on a user part |
| `oxinfer_responses`, `oxinfer_messages`, `oxinfer_count_tokens` | The corresponding image part, for example `{"type":"input_image","file_id":"file-…"}` in Responses |
| `oxinfer_embeddings` | `input_audio.data` for an audio encoder |
| `oxinfer_systemone`, `oxinfer_decide` | Entries in `images` and `videos` for Clef-2, or `attachments.images` for a vision-capable JEV or GEV |
| `oxinfer_edit_image`, `oxinfer_generate_image`, `oxinfer_segment` | `image`, `mask` or `control_image` as supported |
| `oxinfer_transcribe`, `oxinfer_translate`, `oxinfer_isolate_audio`, `oxinfer_separate_audio`, `oxinfer_detect_speech`, `oxinfer_depth`, `oxinfer_ocr` | `file`. Batches of audio can mix IDs and inline clips |
| `oxinfer_speech` | `voice_reference` |
| `oxinfer_world` | `image`, `depth_map`, `foreground_masks` and `sky_mask` |
| `oxinfer_generate_video` | `first_frame`, `last_frame`, `references`, `audio_input` and LTX inputs such as `video_input`, `video_conditioning`, `conditioning_attention_mask` or `dubit` |

Use `"file_mode":"reference"` for image generation and edits, speech,
spoken chat, voice isolation, segmentation, depth, 3D exports and
base64 embeddings. For video, set
it when retrieving the completed content with `oxinfer_video_jobs`.
For example, use `{"action":"content","id":"video_…","variant":"video","file_mode":"reference"}`.

**Inline delivery remains the default.** You can still send base64 bytes
or a `data:` URL in supported fields. JSON objects appear in
`structuredContent` and text in `content`. Images and audio use native
MCP content blocks. A `content_index` in metadata points to the
corresponding block. Video and other binary results use an embedded
resource with a base64 `blob`.

### Choose Stable Diffusion adapters

Call `oxinfer_models` with `{"action":"oxinfer_generate_image","has_loras":true}`
to find an alias that accepts LoRAs. Use the exact IDs in its `lora_ids`.
For example, if `sdxl` lists `ink` and `lighting`, call `oxinfer_generate_image`
with

```json
{"model":"sdxl","prompt":"A mountain village at dusk","seed":42,
 "loras":[{"id":"ink","scale":0.8},{"id":"lighting","scale":0.4}]}
```

The same `loras` array works with `oxinfer_edit_image` on aliases that
offer editing. Supply up to eight unique IDs in order. Each `scale`
defaults to 1 and accepts values from −4 through 4. The operator registers
adapters on the model using `lora.ID=FILE`. Only registered IDs work in
tool calls. A fixed `lora=FILE` stays active for every request.

For replay, save `structuredContent.data[i].loras` with `seed_str`,
`sampler`, `prompt_syntax`, `guidance`, `size` and `requested_steps`.
Use `requested_steps` as the next request's `steps`. Keep the same
prompt, negative prompt and model. Edits also need the original input,
any mask and the returned `strength` or InstructPix2Pix `image_guidance`.
Pass the adapter array again for an edit to reuse the
selection. Omitting it uses the model's configured defaults, even when
the input is an earlier `image_id` or `file_id`.

For [high-resolution refinement](stable-diffusion.md#high-resolution-refinement-on-sd-1x),
filter `oxinfer_models` by `hires-fix`. Choose from `sd.samplers` and pass
`hires_fix: true` to `oxinfer_generate_image`. The defaults upscale by 1.5×
and run the last 18 steps of a 36-step schedule. For replay, rebuild the input
`size` from `base_width` and `base_height` and copy `hires_scale`, `hires_steps`,
`hires_strength` and `clip_skip`. The returned `size` describes the final PNG.
Filter by `clip-skip` to select an earlier CLIP layer for generation or editing.

Call `oxinfer_models` with `{"capability":"size-conditioning"}` to find
SDXL models that accept [framing hints](stable-diffusion.md#stable-diffusion-xl)
in generation and editing requests.
Use `"size":"1024x768"` for the output, `"original_size":[1536,2048]` for a
larger source, `"crops_coords_top_left":[0,64]` for top and left offsets,
and `"target_size":[768,1024]` for the target hint. The two size arrays
are height first. With guidance above 1 you can override any pair on the
negative branch by adding `negative_` to its name. Each result reports
the pairs used. Retain them for replay.

### Use a control image or reference voice

Filter `oxinfer_models` by `capability: "control"` and inspect `control_type`.
For `controlnet`, use `oxinfer_generate_image` with `control_image` and
a prompt. Qwen accepts one map or a list, a common `control_scale` or
one per map, and optional `control_start` and `control_end` fractions of
the schedule. Include a `mask` for the inpainting ControlNet. For `flux`,
use a single edge or depth map. To start from another image, pass that
image as `image` to `oxinfer_edit_image` along with `control_image`.
The server operator configures the control weights. A FLUX control
adapter may only be detected after load.

For a model with `voice-cloning` and `oxinfer_speech`, supply
`voice_reference` and omit `voice`. Include the exact transcript in
`voice_reference_text` when the model reports `voice_reference_text: true`.
Orpheus with a SNAC encoder and Drama 3 also take parallel arrays of
clips and transcripts. Audio8 takes a single pair. ZONOS3-Mini takes a
single clip without a transcript and needs its speaker encoder.
[ZONOS3-Small](zonos.md#http-mcp-and-the-web-ui) takes up to 16 clips with optional
transcripts, or `instructions` describing the voice. Use `generate: true` to turn
a sound description into audio. The same model supports `oxinfer_transcribe`,
`oxinfer_translate` with `target_language`, and `oxinfer_chat` with one recording
on the final user turn. Set `caption: true` to describe that recording.
A batch of input texts shares the same reference. For Haru use
`oxinfer_chat` with a user recording, `"modalities":["text","audio"]`
and the reference clip in `audio.voice_reference`.

### Reuse a generated image

For each generated or edited PNG, read `structuredContent.data[i]`.
Save `seed_str` with the model, prompt, requested steps, size and any
other inputs for replay. It preserves all 64 bits in JavaScript. `steps`
counts work actually performed and `step_unit` distinguishes denoising
steps, tokens and tiles. A deterministic upscaler has no seed. For
`batch_seed:true` keep the batch settings and `image_index` too. The
executing worker reports `node`, `node_id`, `elapsed_seconds` and
`generation_seconds` for the batch.

In inline mode pass the returned `image_id` directly to `oxinfer_edit_image` as `image`.
For example, replace the sample ID below with the value from the first call.

```json
{"model":"heretic","image":"img_…","prompt":"Change the teapot to blue","seed":42}
```

To ask a vision model about the same image, pass the ID as the URL of
an image part in `oxinfer_chat`. Replace `omni` with a served model ID
that advertises `image-input`, such as [MiniCPM-o](minicpmo.md).

```json
{"model":"omni","messages":[{"role":"user","content":[
  {"type":"image_url","image_url":{"url":"img_…"}},
  {"type":"text","text":"What color is the teapot?"}
]}]}
```

You can mix IDs and inline images. Keep using the same MCP server and
API key. The following inputs also accept an ID.

| Tool | Where to put the ID |
|---|---|
| `oxinfer_responses` | `image_url` of a user `input_image` part |
| `oxinfer_messages` | `source.url` of a user image block with `source.type` set to `url` |
| `oxinfer_count_tokens` | The corresponding Responses or Messages field |
| `oxinfer_generate_video` | `first_frame`, `last_frame` or an image in `references`, where the pipeline accepts it |
| `oxinfer_edit_image`, `oxinfer_segment` | `image`, or `mask` when editing |
| `oxinfer_ocr`, `oxinfer_depth` | `file` for a still image |

The server resolves the pixels before routing, so a follow-up can run on a different worker.
This requires no filesystem access, URL fetch or transfer through the model's context.
The expanded request counts against the server's normal body limit.
Any storage enabled for the destination API, such as saved Responses,
applies to that request independently of the ID's lifetime.

The server keeps up to 128 images and 64 MiB of encoded PNGs in memory
across callers. IDs expire after 30 minutes, on eviction or on restart.
Use `keep_image:false` to skip storage. Only direct authenticated calls
or trusted local clients can receive IDs. Native image content blocks
are returned even if the server cannot retain the image.

### Background jobs

With temporary files enabled, set `async` to true to get a job ID immediately.
Supported tools include `oxinfer_generate_image`, `oxinfer_edit_image`,
`oxinfer_segment`, `oxinfer_depth`, `oxinfer_world`, `oxinfer_speech`,
`oxinfer_isolate_audio`, `oxinfer_separate_audio`, `oxinfer_detect_speech`, `oxinfer_transcribe`, `oxinfer_translate` and
`oxinfer_ocr`.
Call `oxinfer_media_job` with that `id` on the same server to see progress.
To find a lost ID, use `oxinfer_media_jobs`. Filter your recent jobs by
`endpoint`, exact `model`, `status` or `callback_status`. Set `limit` to
keep the list short. While `has_more` is true, pass `last_id` as `after`.
The `media_jobs` field in `oxinfer_system` reports the active job limits,
history capacity, lifetime and maximum inline result size.
Transcripts and OCR pages are returned directly in `result` (including
`result.text` for subtitles and Markdown). Encoded results larger than
512 KiB use a signed file instead.
On completion, reuse the [file IDs in the result](server.md#background-media-jobs)
in the next call. Keep signed
download URLs private. Use `oxinfer_cancel_media_job` to stop generation
and `oxinfer_delete_media_job` to remove a finished record. Both take `id`.
Output files expire separately.

Check `job_callbacks.policy` in `oxinfer_system` for `public_https`,
`restricted` (operator-approved origins only) or `disabled`. This policy
describes the current server. A remote video worker applies its own policy.
When the user supplies a receiver, pass its HTTPS address as `callback_url`
to any of these tools, to `oxinfer_generate_video` or to `oxinfer_responses`
with `background: true`.
The [callback](server.md#https-job-callbacks) sends the terminal status,
job ID and relative result paths. Keep credentials out of tool arguments.
Keep the ID in case a notification is missed. Poll the job to see
`callback_status` (`pending`, `delivered` or `failed`) separately from
the generation status.

For video, call `oxinfer_video_jobs` with `action` set to `list`, `get` or
`content`. The latter two take `id`. Retrieve completed content with
`variant` set to `video`, `audio` or `thumbnail` where available.
`oxinfer_cancel_video` and `oxinfer_delete_video` each take `id`.

Check `response_storage` in `oxinfer_system` before using stored Responses.
When enabled, `oxinfer_responses` with `background: true` returns a job ID.
Poll `oxinfer_stored_response` with that `id` and `action: "get"`, or use
`action: "input_items"` to inspect its input. `oxinfer_cancel_response`
stops a running job and `oxinfer_delete_response` removes a response.
Use the same API key and server throughout.
See [background responses](server.md#background-responses) for status values
and storage limits.

## Manage models as an administrator

Confirm permission before starting downloads, loading models or interrupting
work. Use a member ID, name or `"self"` for the receiving server.

For a repository of GGUF files, call `oxinfer_gguf_variants` with
`model` set to `org/name` or `org/name:QUANT`. This reads a single hub
listing. Offline, it sees only the server's cache. Filter by `query`
(part of a filename), `curated`, `cached` or `max_bytes`. Pages contain
10 results by default. Set `limit` up to 50 and pass `next_offset` as
`offset` for the next page.

Results are sorted by weight size and combine the parts of a split model.
`bytes` and `missing` are null when the size is unknown. A size limit excludes
those results. `cached` means all weight files are present on this server.
Check `changed_files` for revisions. `curated` marks catalog entries.
Other files may require an unsupported loader. Copy the selected `model`
into the planner to include projectors, draft models and other sidecars.

1. Call `oxinfer_download_plan` with `model` to check local disk needs. This
   can read hub metadata. `total`, `cached_bytes`, `missing` and `free` are
   bytes. If `unknown_sizes` is nonzero, totals are lower bounds.
   Check `changed_files` even when `missing` is zero. A file with `cache` set
   to `changed` has a recorded checksum different from the current listing.
   A normal load keeps the cached copy. See [weight verification](weights.md)
   before changing revisions. The planner reads existing records without
   hashing weights or fetching extra checksums from another hub.
   To check existing files on this server, call `oxinfer_cache_verify` with
   `model`. This can read large files and saves verification records. It
   leaves the weights in place. Follow `job.id` with
   `oxinfer_download_status` using `member: "self"`, or stop it with
   `oxinfer_download_cancel`. A status of `done` means the check finished.
   Inspect `verification` for counts of `checked`, `recorded`, `wrong`,
   `missing` and `no_hash`. The first eight issues are in `problems`.
2. Call `oxinfer_model_place` with the same `model` to compare [cluster
   placement](cluster.md). Optional fields include `id`, `options`, `total`
   and `purpose` (`load` or `request`).
3. Start with `oxinfer_download_start` and `model`. Omit `member` for
   automatic placement. Pass the returned `job.id` as `id` and `member.id`
   as `member` to `oxinfer_download_status` or `oxinfer_download_cancel`.
4. Call `oxinfer_model_load` to register and load in the background. It may
   fetch files or evict idle models. For example, use
   `{"model":"Qwen/Qwen3.5-0.8B","id":"qwen","options":{"quant":"q8"},"member":"self"}`.
   To register a Stable Diffusion adapter on the machine that holds both
   files, use `{"model":"/models/sdxl","id":"paint","options":{"lora.ink":"/models/ink.safetensors"},"member":"self"}`.
   Both placement and loading also take an ordered list of `KEY=VALUE` strings.
   Use it for repeated keys, for example
   `"options":["lora.ink=/models/ink.safetensors","lora.wash=/models/wash.safetensors","lora_cache=2","lora_warm=ink","lora_warm=ink+wash"]`.
   Each string is a single option even if its value contains a comma or equals sign.
   Recheck `oxinfer_models` for the alias, load state and `lora_ids`.
5. To free memory, call `oxinfer_model_unload` with `id` and `member`.
   **Omitting the member targets the whole cluster.** The listing and
   downloaded weights remain available.

### Learn from chat outcomes

Check `profiles_enabled` in `oxinfer_system`. These tools require administrator
access and a server with [profile logging](learning.md) enabled. Logging stores
the prompt and reply tokens on disk. Only opt in when the user wants this.

1. Use `oxinfer_profiles` with a locally listed base `model`. It returns
   profile names, episode counts, outcome counts and adapter versions.
2. Send `oxinfer_chat` with that base `model`, a `profile` name and your
   messages. The first logged reply creates the profile. An optional
   `profile_session` groups related choices under a conversation name.
3. Find logged choices with `oxinfer_episodes`. Filter by `model`, `profile`
   or `session`. Continue with `after` set to `last_id`. Use `id` alone
   to read one entry. The tools omit token arrays and local directories.
4. After observing the outcome, call `oxinfer_record_outcome` with the
   choice's `id` and either `result` (`good` or `bad`) or `reward`
   (−1 to 1). You can also pass `ids`, or use `outcomes` for a batch.
   A `session` selects all its unjudged choices across models and profiles,
   so pick a unique conversation name. Recording feedback does not train
   an adapter.

Use `oxinfer_delete_profile_adapter` only when asked to remove an adapter
from a particular `model` and `profile`. The server keeps the episode
and outcome logs. Omit `profile` and use the base ID for ordinary chat.

### Preview a cluster route

As an administrator, pass the exact served ID from `oxinfer_models` to
`oxinfer_model_route`, for example `{"model":"my-chat"}`. The first candidate
is the predicted destination of a fresh request. Compare free sessions,
queue and load states, and the estimated seconds to finish the same answer
on each machine. The preview reserves no capacity and starts no downloads.
See [routing details](cluster.md#previewing-a-new-request) for assumptions.

### Inspect local caches

Administrators can call `oxinfer_cache_status` even with the web UI disabled.
It reads the receiving server only. It does not load models or change cache
contents. Filter by exact local `model` ID or `loaded`, and use `offset` and
`limit` to page through IDs in order.

After confirming the scope with the operator, call `oxinfer_clear_prompt_cache`
to remove prompt snapshots or `oxinfer_free_expert_cache` to release
host memory used by cached experts. Both take exactly `{"model":"local-id"}`
or `{"all":true}`. Aliases can share snapshots. See
[local cache management](server.md#local-cache-management) for details.

For live monitoring, pass `{"loaded":true,"include_disk":false}` to skip
file scans. Compare two readings during the same model load. Counters can
reset on unload, and a null section means the counters are unavailable.

- `session_cache` reports server-wide usage and budget in bytes.
- Each chat model has a `device` and `loaded_at` time in Unix seconds.
  `memory` is the amount charged against the server budget. It can differ
  from the engine's `checkpoint_bytes`, which includes all GGUF shards.
  For LookAtMyQuant the engine counts the resident files.
- `prompt_usage` counts local chat and completion inputs since load.
  `reused_inputs` includes partial matches. Divide the change in
  `cached_tokens` by the change in `tokens` to measure the fraction of
  input tokens reused over an interval with traffic. The server counts
  each input once, even when the caller asks for several choices.
  Of those cached tokens, `restored_tokens` counts the ones read from
  shared prompts or disk snapshots. `restore_secs` measures the time
  spent restoring them.
- `batching` includes prompt and decode batches, shared prompt bytes and
  published and restored prompts.
- `stream` includes expert cache capacity and use, reads, evictions, prefetch
  use and stall time. `cold_experts` separates LookAtMyQuant host and device
  capacity and breaks down hits, misses and bytes read by phase.

By default `disk` counts prompt snapshots across all configured local
directories, even when you filter models. `matching_snapshots` counts files
matching a model's last known fingerprint across those directories. It is
null until the fingerprint is known. Aliases can share files, so use the
server total when estimating disk use. The response omits prompts,
fingerprints, source paths and cache directories' names.

## HTTP protocol

Send one JSON-RPC 2.0 object per `POST /mcp` or `POST /v1/mcp`, with
`Content-Type: application/json` and a string or integer request ID. The
Streamable HTTP endpoint is stateless. It supports JSON replies, `ping`,
tools and resources. An accepted notification returns HTTP 202. A GET
returns 405. The API works with the web UI disabled.

- For `2025-11-25`, `2025-06-18` or `2025-03-26`, clients can negotiate
  with `initialize` followed by `notifications/initialized`. The curl
  examples above send the version directly.
- For `2026-07-28`, use `server/discover`. Set both `MCP-Protocol-Version`
  and `params._meta["io.modelcontextprotocol/protocolVersion"]` to
  `2026-07-28`. Send `Mcp-Method` matching the JSON-RPC method and
  `Mcp-Name` matching the tool name for `tools/call` or the resource URI
  for `resources/read`. Include the client identity and an object for
  `params._meta["io.modelcontextprotocol/clientCapabilities"]` (use `{}`
  for a client with no additional capabilities).

Send `Authorization: Bearer KEY` with each authenticated request. HTTP 401
indicates a missing or rejected credential. For 403 check the listener's
Host and Origin rules. A browser Origin must match the host or the explicit
allowed origin. When proxying locally, review
[local administrator access](server.md#from-the-machine-itself) and
`--no-local-admin`.
