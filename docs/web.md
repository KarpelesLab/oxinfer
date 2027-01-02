# The web GUI on this machine: `oxinfer web`

`oxinfer web` (and `oxinfer serve`, the same server without opening the browser) serves the browser GUI of [the WebAssembly build](wasm.md) with this computer as
its backend: the models run natively (every CPU core, Metal, CUDA), the page drives them over
HTTP. The same port also serves the unchanged [OpenAI-compatible API](server.md) under `/v1`, so
other programs (opencode, the `openai` clients, curl) can use the models the GUI loads while it
is open.

```sh
oxinfer web                          # http://127.0.0.1:8080/, opened in the browser
oxinfer web --port 9000 --no-open
oxinfer web --host 0.0.0.0 --api-key "$(openssl rand -hex 16)"   # reachable from the network
oxinfer web --model qwen=Qwen/Qwen3.5-0.8B,quant=q8 --memory-gb 24
# [GUI: http://127.0.0.1:8080/]
# [API: http://127.0.0.1:8080/v1 (OpenAI-compatible)]
```

| Option | |
|---|---|
| `--host ADDR` | address to listen on (default `127.0.0.1`) |
| `--port N` | port (default 8080, or the next free one up to 8099 when it is taken; a port given is used as given; 0 picks one) |
| `--listen ADDR:PORT` | both at once |
| `--no-open` | do not open the GUI in the default browser |
| `--api-key KEY` | requests need `Authorization: Bearer KEY`, the GUI's too (default `$OXINFER_API_KEY`); the browser opened at start gets the key in the address fragment, keeps it in its local storage and removes it from the address bar; another browser asks for it |
| `--model [ID=]SOURCE[,KEY=VALUE...]` | models listed from the start, as with `serve` |
| `--no-update-check` | do not look for newer oxinfer releases, and install none (see [Updates](#updates)) |
| `--no-auto-update` | keep the check and the *Update and restart* button, but install nothing unasked (see [Updates](#updates)) |
| `--allow-sleep` | macOS: let the machine sleep while the server runs. By default `serve` and `web` start `/usr/bin/caffeinate -i -s -w PID` with their own process id at start, which holds off idle sleep (and system sleep on AC power) and ends by itself when the server is gone; a server that restarts in place after an update keeps its process id and the same `caffeinate`. When it cannot be started a line says so and the server runs all the same. No effect on other systems. Not run on a Mac yet: the code was type-checked for macOS on Linux and follows `caffeinate(8)`; whether the machine then stays awake was not observed |
| `--prompt-cache DIR` | where chat models' conversations are kept on disk across requests and restarts ([the prompt cache](sessions.md#session-snapshots-and-the-prompt-cache)); default `auto` (`~/.cache/oxinfer/prompt-cache`, capped by `--prompt-cache-gb`, 20 GB), `none` turns it off. The same default applies to `oxinfer serve`. |

and the other options of [`oxinfer serve`](server.md) (`--memory-gb`, `--idle-unload`,
`--no-auto-models`, `--cache-dir`, `--threads`,
`--cors`, `--tls-cert` / `--tls-key`, `--no-tls`, `--allow-plain-http`, `--no-local-admin`, `--preload`, `--quiet`,
...). The GUI is served over `https://` on the same port as `http://` ([HTTPS](server.md#https)): a
browser that is not on the machine or its local network is redirected to `https://`, where the
certificate is self-signed unless the server has another (the browser warns once: compare the
fingerprint it shows with the one the server printed at start). The key the page keeps is the
browser's per origin, so it is entered again at the `https://` address. Recording from the
microphone needs a secure page, which `https://` is and `http://` on another machine's address is
not. None of this was looked at in a browser.
The GUI's files are built into the binary (`src/server/webui/`, see [Building](#building)),
so nothing else is needed at run time. API clients do not need the GUI to fetch or load anything: a
request naming a repo id that is not listed fetches and loads it
([Models on request](server.md#models-on-request)), and idle models are unloaded after 30 minutes
or when their memory is needed.

## The GUI

When a server hosts the page, the title shows its name or address.
The server receives messages and attachments. In a cluster it can
route them to another member. On plain HTTP a network observer can
read prompts and API keys, so use HTTPS on remote networks.

The sign-in form remembers an accepted key by default. On a shared device,
turn off *Remember key in this browser* to use it for this page only.
To remove a saved key, open *Tools → Connect apps* and choose *Forget
API key and reload*. The page clears its drafts and conversation. This
leaves the key valid on the server and in other open tabs.

The page asks `/api/web/info` at start. When that answers it runs in native mode; hosted on its
own (GitHub Pages, `npm run dev`) the request fails and the page runs the wasm engine in the tab
as before. Both modes are the same Vue app: `web/src/lib/chat.js` and `web/src/lib/image.js` hold
one session interface each, with a wasm implementation (the engine in the tab) and an HTTP one
(`/v1/chat/completions`, `/v1/images/*`), and the views (`ChatView.vue`, `ImageStudio.vue`) drive
whichever they are given. `web/src/lib/api.js` is the client of the server (the management API,
streamed chat, server-sent events). In native mode the page is titled `oxinfer on HOSTNAME` (the
machine's name, from `/api/web/info`'s `hostname`).

Choose **Find** in the native app or press **Ctrl K** (**⌘ K** on a Mac).
Type a task, a model ID, a source repository or a node name. For example, try
`ZONOS3 clone` or `worker upscale`. Use the arrow keys and Enter to open a tool
with the model selected. Escape closes the search. The search runs in this tab,
uses the models available to the current key and never starts a download.
A model with several uses has shortcuts beside its picker and under **Models in use**.
For a known checkpoint, the picker can show an estimate of its capabilities before
loading. The running model takes precedence. The appearance button cycles between the
system setting, light and dark and saves the preference in this browser.

Choose **Compare models** above the catalog, or expand a row and choose
**Compare this version**. Search both lists by name, format or ability.
The comparison shows capabilities in common and what only one side can do.
For a checkpoint with several load precisions, **Compare another precision**
puts the same checkpoint on both sides. Check how much memory each needs,
where it runs and how its estimated decode speed changes. These estimates
apply to the server hosting the page. **Set up A** or **Set up B** opens the
normal setup dialog with that precision selected. Comparing models does
not download or load them.

The pages are in two levels (`web/src/components/NavBar.vue`). The top row has six entries:
**Models**, **Chat**, **Create** (Image, Video), **Audio** (Transcribe, Speak, Voice chat, Isolate, Separate, Speech regions),
**Tools** (Files, Media jobs, Embed, Rerank, Segment, Depth, OCR, Computer use, Text tools, Compare replies, Background replies, Decisions, Reports, Connect apps) and **Server** (Status, Cluster, Learning, API keys). Models and Chat are
pages; the four others are groups, and the pages of the group shown are a second row under the
first, with the group and the page both marked. A group opens on the page last used in it (kept
in the browser's session storage, so it holds across a reload of the tab), on its first page
before that.

- In the native app, use Back and Forward to move between tools. Returning
  to a page never repeats an upload or submits a prompt. The catalog
  remembers filters, sorting, expanded families and version choices in
  this tab until you reload or change access. It refreshes availability
  when you return. Search text and selections stay out of the URL.
- A group with a single page for this backend and this key shows as that page: the wasm site has
  Chat and Image and no second row, and a user key has Chat, Create, Audio and Tools.
- Every page has its address, `?mode=NAME`, with the names the flat row of tabs had (`models`,
  `chat`, `image`, `video`, `transcribe`, `speak`, `voice`, `isolate`, `separate`, `vad`, `files`, `jobs`, `compare`, `responses`, `embed`, `rerank`, `segment`, `depth`, `ocr`, `computer-use`, `text`, `decide`, `perturb`, `connect`, `status`,
  `cluster`, `learning`, `keys`): the entries are links to them, and the address follows the page shown.
  Without `mode`, an admin lands on Chat when a chat model is loaded and on Models otherwise; a
  name that is not a page of this backend and key gives the same page.
- Cluster is listed whether or not the server is in a cluster: it is also the page where it
  takes part in one or joins one.
- A dot beside Models says that a download or a load is under way, one beside Cluster (and
  beside Server while another group is shown) that a member of the cluster does not answer
  (down, unreachable or incompatible). Both come from what the page already polls.
- On narrow screens the pages of a group stay on one line. Swipe the list or use the
  arrows to see more pages. The current page comes into view when you follow a link,
  use Back or Forward, or rotate the device.

| View | |
|---|---|
| **Models** | this computer (memory, the memory budget, one line per accelerator: the CPU with its SIMD features, each GPU with its memory, unified or not, and whether it runs prefill and decode, or that there is none, and the Neural Engine on Apple systems), the cache's disk (free and total), the models in use with their load state, the downloads, the [catalog](cli.md#what-runs-on-this-machine) grouped by kind (chat, vision-language, images, speech to text, text to speech, embeddings, video) with the download size, the memory of the recommended precision, whether it fits this machine, the accelerator it uses here (`GPU (Metal) prefill + decode`, `GPU (CUDA) prefill, CPU decode`, `CPU`, ...) and its estimated speed, whether it is downloaded and the notes; any other model by its spec; the downloaded models with size, kind, last use, `catalog` / `in use` / `downloading` / `incomplete` marks, *Load…* and *Delete* (after a confirmation; refused while the model is loaded or downloading) |
| **Chat** | Stream replies, attach [text files](#attaching-text-files), images, audio and video, set a system prompt, and enable the browser’s date or sandboxed JavaScript tools. Open *Sampling and output* for top-k, min-p, repetition penalty, seed, stop sequences, reasoning history and structured JSON replies. Select *Inspect token probabilities* for [candidate scores](#token-probabilities). Janus and BAGEL accept text and pictures here and also appear in the Image picker. |
| **Image** | Generate, edit, inpaint, upscale or make a panorama, depending on the selected model. Follow [progress](server.md#image-progress) through download, load and generation or [run in the background](#background-image-jobs). The result shows dimensions, worker, steps, timing and seed when available. For Stable Diffusion, [choose a sampler, CLIP skip or Hires fix](#stable-diffusion-settings) and [mix LoRAs](#stable-diffusion-loras) per request. Choose *Reuse seed* to keep the exact seed for the next run. With [Qwen-Image-Layered](qwen-image.md#serve-qwen-image-layered), separate an input into transparent layers, toggle their visibility, save individual PNGs or use a layer as input. Request up to ten images in a batch. Choose additional references on multi-image editors. Configured Qwen ControlNet and FLUX control pipelines accept control images. *Pipeline settings* includes Stable Diffusion prompt syntax, Qwen transparency, MOSS-Image sampling and Nemotron generation options. |
| **Transcribe** | Choose [one or more audio or video files](#reviewing-a-recording) or record a 16 kHz WAV in the page. Work here or [run in the background](#media-jobs). Transcribe or, when supported, translate into English. View timed segments. Copy or download plain text, SRT or WebVTT. Options include language, word timings, temperature, beam size and an initial prompt. For [GigaAM Emo](gigaam.md), view the predicted label and probabilities for the whole recording, copy the label or download the scores as JSON. |
| **Speak** | For [ZONOS3-Small](zonos.md#http-mcp-and-the-web-ui), describe a voice, add reference clips or generate a sound. The model also appears in **Chat** for questions and captions and in **Transcribe** with a translation target. Select a [named voice](server.md#spoken-replies-lfm3-omni-haru) or give a voice reference on supported models. Supply the reference transcript when prompted. Drama and compatible Orpheus checkpoints take up to 16 reference clips. Speech models can generate up to 64 clips at once with one line per clip and a shared reference or individual voice IDs. ZONOS3 also exposes speaker conditioning and speaking rate. LFM3-Omni produces one clip per request. |
| **Voice chat** | Ask for a spoken reply from [LFM3-Omni or Haru](server.md#spoken-replies-lfm3-omni-haru). Start with a recording. LFM3-Omni also accepts typed questions, images and a visual token budget. For Haru, set a character card, optional voice reference, longest answer and silence cutoff. Both offer sampling controls and [live playback](#listening-while-a-model-generates-speech). Copy the transcript, download a WAV or open the recording in another tool. |
| **Isolate** | [Separate voice and background](voice-isolation.md) from a recording. Download both tracks as mono float32 WAVs or request just the voice or background. A single track can use 16-bit PCM WAV, float32 WAV or raw little-endian float32. Choose an output sample rate or keep the original. |
| **Separate** | Split a recording into [music stems](#separating-music), switch between tracks at the same playback position and download each WAV. |
| **Speech regions** | [Locate speech](#finding-speech) in a recording. Inspect probabilities, play individual intervals, export timestamps and send clips to Transcribe. |
| **Video** | Start, follow, cancel or delete jobs and download the available video and audio tracks. The draft and active uploads stay in the tab while you use other tools. Check which worker ran a job, reuse its seed or choose *Run again* to submit the same inputs and settings without overwriting your draft. Replay keeps up to eight seeded requests within a 32 MiB budget. It needs the original model and unexpired inputs. The selected pipeline determines the settings. MiniMax-H3 offers motion guidance and Ref2VA inputs. LTX offers audio, retakes, guidance, conditioning videos and adapter options. MAGI-2 preview accepts an optional refinement size and, with an image encoder, a first frame or reference images. LongCat and Joi offer portrait and speech inputs. |
| **Files** | Upload, retrieve, download, reuse and delete [temporary files](#temporary-files). Available when the server advertises file support for the current key. |
| **Media jobs** | [Find recent jobs](#media-jobs), follow progress, cancel work or open a result by ID. Requires temporary files. |
| **Connect apps** | [Model and MCP setup commands](#connecting-other-programs), local MCP installation and removal, and copy-paste configuration for other programs, with this server's address, API key (hidden until shown) and chat model ids: an `opencode.json` provider block (`@ai-sdk/openai-compatible`), Claude Code's environment (it speaks Anthropic's API, which the server answers at [`/v1/messages`](server.md#anthropic-messages-api)), curl for both APIs, `OPENAI_BASE_URL` / `OPENAI_API_KEY`, the `openai` Python and JavaScript SDKs, Aider, and notes for Continue, Open WebUI and other OpenAI-compatible clients; a copy button on each; a warning when the server listens on loopback only (other machines cannot reach it) |
| **Embed** | Compare a query with up to 2,047 texts by cosine similarity and download [vectors](embeddings.md), including optional BGE-M3 sparse weights and ColBERT vectors. Select *Audio* and a [GigaAM](gigaam.md) transcription model to compare recordings or inspect one vector per frame. Download the float32 values for each recording. |
| **Rerank** | Score up to 128 passages with [Qwen3-Reranker](server.md#document-reranking) or a [text embedding model](embeddings.md#ranking-documents). Set the task instruction and token limit for cross-encoders or the prompt names, dimensions and score weights for embeddings. Limit the results and save the ranking as JSON. |
| **Segment** | Find objects from a text description and save a combined mask, cutout or JSON with the selected bounding boxes, areas and scores. Select an inpainting model and choose *Edit selection* or *Edit background* to open the picture and corresponding mask in Image. Enter a description there to repaint the white areas. The page combines multiple objects or inverts a selection locally. A single temporary mask and its source can both travel by ID. |
| **Depth** | Estimate [depth](depth.md) from a photo and save the color preview or 16-bit inverse depth PNG. Select *Include per-pixel distances* to measure distances on the preview and download float32 meters. Servers with `media` also accept video and return an MP4 preview, per-frame statistics or raw float32 depth. With `media`, choose *3D panorama* to export a 2:1 image as GLB, PLY, an offline HTML viewer or a radial float32 depth map. Supply masks to separate foreground and sky layers. An existing radial map lets you skip depth estimation. |
| **Background replies** | [Run a prompt with attachments in the background](#background-replies), track it by ID and continue a stored conversation. Requires response storage on this server. |
| **Compare replies** | [Ask two chat models](#comparing-replies) the same question. Compare their answers, timings and cache reuse. |
| **Text tools** | Inspect token IDs and their vocabulary spellings, apply a chat template, decode IDs or complete raw prompts. Set a suffix for fill-in-the-middle models. Completions support multiple inputs, multiple choices and token log probabilities. |
| **Decisions** | Submit several typed questions with optional images and videos to [Clef-2](clef.md), or ask one choice, score or yes/no question with [JEV or GEV](decisions.md). Choose a strategy for more than 16 options. Image decisions require a compatible vision checkpoint. |
| **Reports** | Inspect a saved JSON perturbation report in the browser. The file stays on this device. |
| **Computer use** | Choose a [SkyCUA](skycua.md) model, upload a screenshot and describe a task. Review numbered markers and the proposed actions. Record steps manually to continue with a new screenshot. |
| **OCR** | Extract [text from images](ocr-nano.md), inspect each detected line and its confidence, and save text or JSON with boxes. You can also [run in the background](#media-jobs). Load OCRia with `layoutnet=1` for Markdown, tables and text with columns. Use [Unlimited-OCR-2 for multi-page documents or Unlimited-SVG to redraw a picture](#reading-documents-and-drawing-svg). |
| **Status** | what the server is doing, refreshed every second while shown (`GET /api/web/activity`): the requests running (id, kind, model, what it does: waiting for the model, loading, reading the prompt with its progress, generating, *Step N of M*; time, tokens, tokens per second, the client) and those waiting for their model, each with *Cancel*; the running video jobs; the loaded models (state, device, memory and GPU memory, how they stream from disk: resident weights, the experts cached and their hit rate, predicted experts used, storage reads and waits, the page-cache budget, decode batch sizes and shared prompt restores; when they were loaded) with *Unload* (*Stop and unload* when a request uses one: its requests are cancelled first, after a confirmation) and *Free cache* for a streamed model's cached experts; the server (version, uptime, address, requests served and cancelled), this process (CPU use, memory, peak, GPU memory allocated) and the machine (memory, free memory, memory pressure), the models' memory against the budget; the prompt cache per directory and model (snapshots, tokens, size, last use) with *Clear* per model and *Clear all*; the last 20 requests finished with how they ended |
| **Cluster** | this server's part in a [cluster](cluster.md): see [The Cluster page](#the-cluster-page) |
| **Learning** | Review [profiled replies](#learning-profiles), filter by model, profile or session, record outcomes and inspect or remove an adapter. Requires profile access. |
| **API keys** | the [API keys](server.md#api-keys): making one (shown once), the list, revoking; and the [Hugging Face token](server.md#the-hugging-face-token) the server and its cluster download gated repositories with; for an admin (see [The Keys page](#the-keys-page)) |

The navigation was checked in headless Chrome (151) against servers started from this build
on one machine, none of them in a cluster and with no model downloaded: as an admin, each of the
twelve addresses opened on its page with the group and the page marked, at 1280 pixels wide;
the masthead in light and dark at 1800, 1280, 768, 375 and 320 pixels, without sideways scroll;
the groups clicked (Audio returned to Voice chat after a visit to Chat, and after a reload);
the entries reached with Tab and followed with Enter; a server that wants a key (the form under
the navigation); a user key (the four entries, its seven addresses, and `?mode=keys` giving
Chat); the wasm site as `vite preview` serves it (Chat and Image, `?mode=video` giving Chat).
The two dots were seen with the page's status answers rewritten in the browser to hold a
download and a member that is down, not with a real download or a real cluster. Not looked at:
another browser, a touch screen, a screen reader.

Under **Models → Downloaded**, a folder with several checkpoints has a
selector. Choose a file before pressing **Load…**. For GGUF the size next
to the choice includes its shards. **Folder size** includes all variants,
sidecars and partial downloads. **Delete** still removes the entire folder
after confirmation. Files that lack a numbered shard do not appear as choices.

Each view has a model picker: the server's models of that kind, their state (loaded, loading
with its progress, an error), *Load now* / *Unload*, and the downloaded models of that kind not
loaded yet (with a precision for chat checkpoints). A kind is told from the files as the server
does (`kind` option to override it).

### Learning profiles

For [offline learning](learning.md), use an admin key or a local server with profiles
enabled. In **Chat**, select a local chat model. Before the first message, expand
**Learning profile**, enter a new name or choose an existing one, then select
**Use profile and log replies**. A label above the message box shows which profile is active.
The model uses the profile’s adapter if it can load it. Training happens separately.

**The server saves prompt and reply tokens on disk.** They can reveal system instructions,
earlier turns, thinking and tool calls. Stopped replies, retries and discarded revisions can
also be logged. Leave profiles off for private conversations. Starting a new conversation
or changing the chat model turns logging off and leaves existing logs in place.

Choose **Rate this turn** under a reply to record a reward between −1 and 1, optionally
with a kind and a note. This rates every completed tool round in that turn. To rate
individual rounds, select **Review conversation**. For other sessions, visit
**Server → Learning**. The page shows token counts, adapter use and the latest outcome
for each episode. Select specific episodes or all unrated episodes on the current page.
Each new rating appends an outcome. The most recent one counts for training.

In a cluster, open the member that ran the profile to review its episodes. Apply a model
ID filter to list its profiles and inspect an adapter version. **Delete adapter** removes
the adapter after confirmation. The next request uses the base model, and both logs remain.

### Background replies

Start the server with `--response-store-mb 64` to keep up to 64 MiB of
[responses](server.md#stored-responses) in memory. Storage is off by
default. Connect directly with a key or use a local client. For a
cluster model, connect to the server that will run it.

Open **Tools → Background replies** or choose **Draft background reply**
beside an unsent message in Chat. Chat copies the draft and its attachments
to this page. Conversation history and settings stay in Chat. You can
also draft a reply directly from an OCR result or a transcript. If a
draft already exists, choose whether to append, replace or keep it.
Review the local model, attachments, instructions and settings before
submitting. Transferring a draft alone never uploads files.

Under **Attachments**, choose UTF-8 text files or add images, audio
and video on models that accept them. To reuse a temporary file, choose
it here or use **Open with…** in Files. The server reads attachments in
the listed order followed by your prompt. It stores a copy with the
reply and each follow-up, even if you delete the temporary file. Large
attachments can fill the store quickly. **Count tokens** includes
attachments and earlier turns when the model can count them. You can
request a one-time [HTTPS callback](server.md#https-job-callbacks).

Open **Sampling and output** to set top-p, top-k, min-p, a repetition
penalty, a ban on repeated token sequences or up to 16 stop sequences.
Leave settings blank for model defaults. Choose **JSON object** or
**JSON schema** under **Reply format** to constrain the answer. **Save
JSON** preserves the original text, including large numbers. If the
reply ends partway through a value, use **Save text**. When inspecting
token probabilities, choose from 0 to 20 candidates per token. Use 0 to
get only the score of the chosen token.

Choose **Run in background** and copy the response ID. The server keeps
working after you close the tab. Return to the same server with the same
key and choose **Open by ID** to check it later. Anyone sharing your key
and the ID can access that response. The page tracks up to 32 jobs in
memory until reload. It checks active jobs while the tab is visible.

**View saved inputs** shows the messages the server used, ten items at a
time with the newest first. It includes earlier turns on follow-ups.
Attachments and tool arguments stay out of the preview. **Use text as
new prompt** copies a user message into a fresh draft. Check the model
and instructions before submitting.

**Follow up** continues a finished reply, including one that reached
its token limit. Check the settings again. Only the conversation carries
over on the server. **Cancel job** asks the server to stop work.
**Forget from tab** removes the local entry. **Delete from server**
removes the stored reply, while follow-ups keep their own copies of the
history. Older finished replies expire as the store fills. Restarting
the server clears the store.

### DeepSeek tasks in Chat

When the model name or source identifies [DeepSeek V4 or
V4.1](deepseek-v4.md#reminders-tasks-response-format-and-kept-reasoning),
open **DeepSeek tasks and reminder** in Chat. Choose a task for the next
message to ask whether a search is needed, suggest queries, assess
source requirements, identify the topic or choose URLs. These are model
predictions. The page does no web searches and opens no links.

The task applies to one message and takes precedence over a required
first tool call. **Retry** keeps the task. **Edit** lets you change it.
**Latest reminder** adds a message after the system prompt on every
turn. **Count tokens** includes it and the chosen task. Starting a new
conversation or changing the model clears the reminder.

Choose **Suggest title** below the latest reply to send a copy of the
conversation to the same model with the title task on that reply. This
request uses up to 48 output tokens. The title stays outside your chat
history.

### Attaching text files

Use **Attach text…** on a text model or **Attach…** on a multimodal
model. You can also drop UTF-8 text files into Chat or choose a text
file from **Tools → Files → Open with…**. Standard language models
receive each file as text in the order you added it, followed by your
message. You can summarize a document, review a draft or ask a question
about a CSV. The page shows filenames in the conversation. The server
receives the full contents. A temporary file must still be available
when continuing a chat that references it.

**Compare replies** can use the same text file for both models.
**Background replies** can count a prompt with files and store it for
later. Dedicated speech, image and Fermion chat modes have their own
input requirements.

### Comparing replies

Open **Tools → Compare replies** or choose *Compare* beside a text message
in Chat. Choose two different models. A model can be on a cluster member.
Edit your prompt, add an attachment of a type both models take, and adjust
the shared temperature, reply length, system prompt and seed if needed.
Both conversations start fresh. Sending an existing message for comparison
leaves its chat history and tools behind.

By default A runs first, then B. Choose *Run both at once* to issue two
requests together. They can share a device, compete for its memory or run
on different machines. Either can be stopped on its own. The page stays
active as you use other tools. Times start after preparing a shared file
and include queueing, model loading and the network. Different tokenizers
can give the same answer different token counts.

*Save comparison JSON* records the models, submitted prompt, settings,
replies, reasoning and timing, omitting the attachment and its file
reference. Check the contents before sharing. Copy an answer or open it
as a draft in Chat or Speak without resubmitting it.

### Listening while a model generates speech

In **Audio → Speak**, turn on **Play while generating** for a single clip.
The page plays incoming speech at the sample rate the model reports and
assembles a WAV from the same samples. It shows the time until the first
audio reached your browser, the finished duration and sample rate. Some
models send the whole clip at once. Batches and LFM3-Omni use the standard
WAV response.

In **Audio → Voice chat**, the same switch shows the transcript as it
arrives. Haru sends the audio during generation. LFM3-Omni sends its audio
after decoding the full answer. Each spoken request stands alone. The
previous turns are for playback.

For LFM3-Omni, set **Max reply slots** to limit the combined length of the
answer and its speech. Each slot holds one text token or an 80 ms speech
frame. For Haru, **End after silence** stops after the specified time with
no new speech or text, subject to **Longest answer**. These settings are
optional. **Open with…** can take the WAV straight to Transcribe or another
compatible tool.

**Stop playback** silences the preview while generation continues.
**Cancel** stops the request and discards the incomplete clip. Opening
another tool stops playback. Speak continues generating in the background.
Leaving Voice chat ends the current request and clears its results.
Live playback receives the audio directly and keeps the result in the
tab, even in temporary file mode. Leave the option off to get a server
file or to use an older server that omits the streaming sample rate.

### Embeddings and document ranking

Under **Tools → Embed** or **Rerank**, type one passage per line or select a
text, JSON or JSON Lines file up to 8 MiB. Loading a file fills the form.
The browser waits for you to submit. In JSON, supply strings or objects with
a `text` field. By default only the text is sent. **Include documents in
ranking JSON** in Rerank sends full records and returns the matching originals,
including metadata. The server scores the text.

**Embed** reuses a dense document set of up to 32 MiB in the same tab.
When you edit only the query, the next request sends that query alone.
Similarity is computed in the browser. The JSON download still includes
the document vectors. Its `oxinfer.reused_document_vectors` field records
the reuse count and usage covers only the new query. Changing the model,
documents or embedding settings clears this cache. Use **Forget vectors**
if a server replaces weights under the same model ID. Extra BGE-M3 outputs
and **Embeddings only** bypass reuse.

In **Embed**, JSON inputs also accept arrays of unsigned token IDs.
**Embeddings only** accepts up to 2,048 inputs without adding a query.
**Pack vectors as float32** requests base64 dense vectors and, if selected,
ColBERT vectors in the JSON response. **Save dense float32** writes a binary
matrix of little-endian float32 values, one vector per row in input order.
Similarity searches put the query first. The filename includes the row count
and dimensions.

### Token IDs and raw prompts

Open **Tools → Text tools** and pick a language model. **Count only** checks how
much room is left in its context without transferring a list of tokens. Turn it
off to inspect IDs alongside their vocabulary spellings. Each page shows up to
24 tokens. **Save all tokens JSON** exports the entire result.

**Choose a token range** uses positions starting at 1, including both endpoints.
Select **Decode these IDs** to recover the text or **Complete these IDs** to
continue from those exact tokens. This preserves control tokens and partial
characters. If you supplied a suffix at tokenization, its control tokens are
already included. The suffix field starts empty when continuing from these IDs.

You can also enter IDs directly under **Complete raw prompts → Use token IDs**.
Separate them with commas or spaces. For several prompts, choose **One prompt
per line** and enter up to 32 groups of IDs or 32 lines of text.

For one prompt and one choice, turn on **Show text while generating**.
This also works with token IDs, a suffix and token probabilities. **Stop**
keeps the partial text. The server sends usage and final scores when
generation finishes. Batches and multiple choices return all at once.

### Prompt and reply token IDs

In native **Chat**, open **Sampling and output** and select **Show prompt
and reply token IDs**. The answer arrives all at once. The browser shows
total time without an estimated first-token time or decode speed. Each
tool round has its own prompt and reply. The prompt includes cached tokens
and placeholders for media. The IDs may reveal system text and reasoning.
Keep exported files private. The page releases older snapshots as the
conversation passes two million stored IDs. It always keeps the latest
complete turn.

Choose a range and select **Decode these IDs** or **Complete these IDs**
to open Text tools with that model. Review the IDs before submitting.
Turn off the option to resume streaming.

### Token probabilities

In **Chat**, open *Sampling and output* and enable *Inspect token probabilities*
on a native chat model. Use *Top candidates per token* for up to 20 scores
at each position, or 0 for just the chosen token. **Text tools** offers the
same inspector for raw completions with *Top log probabilities* set. Leave
these options off for normal generation, since collecting scores can slow it
down. Dedicated image, audio and Fermion chat endpoints do not offer this
option.

Expand *Token probabilities* below a reply. The line under each token shows
its probability. Select one for the exact spelling, score and candidate list.
The server scores whole visible tokens before sampling and constraints.
Hidden reasoning and tool calls have no entries. Chat returns bytes too,
so parts of a split UTF-8 character can be identified. *Save probabilities
JSON* keeps the server's scores for this answer. Scores stay out of later
requests, including edits and retries.

### Checking device performance

Open **Server → Status** to see the memory used by session caches and
the share of prompt tokens reused since each model was loaded. An input
counts as reused even if the server could reuse only part of it. Tokens
restored from shared prompts or disk snapshots are included in that total.

When the device runs short of memory, **Device warnings** shows the
number of CPU fallbacks since startup and the most recent reason. Look
under **Running** and **Recently finished** for individual requests.
Some fallback events in a batch can only be attributed to the process.
The model's device column also shows when a self-check was skipped.

### Video job notifications

In **Create → Video**, select **Notify a service when this job ends**.
Enter an HTTPS callback URL of up to 2,048 ASCII characters, then select
**Generate video**. By default the destination must be public. The server
sends one JSON POST with the job ID, event, creation time, status and
`status_url`. Successful jobs also include `content_url`. These paths are
relative to the server. Prompts and API credentials stay out of that
notification. The service needs its own access to retrieve the video.
Leave the field blank to skip the notification.

The page clears this address on submission, when you change models and when
you leave Video. **Run again** always skips notifications.

**Notification pending**, **Notification delivered** and **Notification
failed** describe the [callback](server.md#https-job-callbacks) separately
from the job outcome. Delivered means the receiver acknowledged the
request. Video, Image, Media jobs and Background replies show this status
when the server supplies it. If delivery is still pending after completion,
use **Refresh job**. Video updates its list automatically.

The form shows whether this server allows public HTTPS destinations,
only approved destinations or no notifications. In a cluster the video
worker uses its own settings. The submitting server sends callbacks for
all other jobs.

### Working across tools

Chat, Image, Speak, OCR, Transcribe, Isolate, Separate and Speech regions keep working while you visit
another page in the native app. A dot marks a tool with a request in progress.
The conversation, drafts, recent image results, speech clips, latest OCR page
and latest transcript stay in this tab. Leaving a recording page releases the
microphone, even if the browser still has a permission prompt open. Leaving
any of the audio tools pauses playback. Audio completed in the background waits
for you to play it. Dismissing a result here keeps its server file available
in Files until it expires. Changing the chat model starts a new conversation.
Reloading the page or signing in again clears the tab's state.

For a chat without attachments, **Count tokens** sends your draft, history and settings
to the selected model's tokenizer. It can load the model. It shows the prompt
length and, when the context limit is known, the remaining reply budget.
You can apply that limit before sending. Editing the draft clears the count.

For models with tools, **Let the model use tools** offers the current local
date and time and the page's JavaScript worker. **First tool per turn** lets
the model decide by default. Require either tool or choose one to call first
on each message, edit or retry. The model can then answer or call another
tool. Turning tools off or switching models resets that choice.

For an attached image in Chat, Compare replies, Background replies or Decisions, **Tokens per
image** requests a visual token budget where the model supports one. Fewer
tokens can speed up prompt processing at the cost of fine detail. Leave it
blank or use 0 for the model default. Gemma 4 accepts 70, 140, 280, 560 or
1120. In Chat the limit belongs to the message and stays with it across edits
and retries. In Decisions, **Record limits** also lets you bound the number
of state tokens and total record length for Clef.

Use **Retry** to rerun the latest prompt or **Edit** to resend an earlier message
with its original media. After a successful change, **Show original** and
**Show revision** switch between versions locally, including any later turns
and tool results. The tab keeps one alternative until you continue the
conversation or make another change. Your draft stays in the composer.
Each streamed reply shows the time to the first token and total elapsed time as seen
by the browser, including network and upload time. **Last reply** counts
only new prompt tokens toward the prefill rate when the server reports
cache reuse. It shows a decode rate from the second token onward. A reply
also indicates if it hit the token limit or the server reported running
part of it on the CPU because the device ran short of memory.
On narrow screens, tap the model name to see settings, or **Hardware and models**
to check disk space, accelerators and loaded models.

Use **Use in chat** on recognized text or a transcript to start a message.
**Use in speech** also works on chat replies. Review the text at its
destination before sending it. If there is already a draft, choose to append
the incoming text, replace the draft, or keep it. These actions pass text
in memory and never put it in a link.

### Isolating a voice

Open **Models** and set up `inworld/voice-isolator`. Under **Voice isolation
checkpoint**, choose Offline or Realtime. The loader defaults to float32
weights. Bfloat16 reduces weight memory and can change the output.

In **Audio → Isolate**, choose a recording. The default returns both tracks
in one pass. For just the voice, **Voice only** and **16-bit PCM WAV** use
about a quarter of the output space at the same sample rate. For a raw
float32 download, note the rate before opening it in an audio editor.
Use **Processing options** to adjust offline window length, overlap and
passes, or realtime look-ahead, block size, cache and crossfade. Both
checkpoints take a complete recording.

### Separating music

Open **Audio → Separate** and choose a [Demucs](demucs.md) model. The standard
model separates drums, bass, vocals and everything else. The six-stem model
adds guitar and piano. Choose all tracks, individual stems, or one stem
plus the rest of the mix. For example, select **One stem and the rest of the
mix** and **Vocals** for a vocal track and an instrumental.

Use a local recording or a temporary file. The server accepts WAV and,
with media support, other audio formats such as FLAC. For a local PCM or
floating-point WAV, **Use part of the WAV** sets a start and end in seconds.
The browser sends only the selected samples, preserving their channels,
rate and bit depth. Leave the end empty to use the rest of the recording.

Each request can process up to ten minutes and return up to 256 MiB of WAV
data. Choose fewer stems or a shorter range if necessary. A minute of four
stereo float32 tracks at 44.1 kHz takes about 85 MB. Choose 16-bit PCM to halve
that size. With temporary files in automatic mode the browser uploads large
inputs once and requests file IDs for outputs. Only the stem you play or
download needs to travel back.

Select **Separate stems**. You can also [run in the background](#media-jobs).
Switch between **Original** and the individual tracks to hear the same passage.
Use **Download WAV** or **Open with…** beside any stem to save it or send it
to another tool, such as Transcribe.

### Finding speech

Choose **Audio → Speech regions** and a voice activity detector such as
[`gigaam:vad`](gigaam.md). Record audio, open a temporary file or select
up to an hour of audio. **Use part of the WAV** limits a local upload to
the selected range. All times start at the beginning of that selection.

**Speech intervals** locates stretches of speech. Raise the speech threshold
to reject more noise, or lower it to catch quiet speech. The end threshold
controls when a stretch ends. You can also set minimum durations for speech
and silence. **Chunks for transcription** joins nearby intervals, pads the ends
and breaks up long passages. Select **Find speech** to run with these settings.

Use the timeline to seek, or choose **Play** on a region to hear just that
passage. **Include frame probabilities** adds a graph above the intervals.
For large sets of probabilities the server can return a temporary file.
Select **Show probabilities** to load it. Save the intervals as CSV or save
JSON to include loaded probabilities. Neither export includes download links.
Each analysis page covers up to 4,096 regions.

With a local PCM or float WAV you can save clips directly from the original.
For other formats or [background jobs](#media-jobs), select **Return 16 kHz
mono WAV clips** to have the server cut up to 32 clips per request. Choose
the starting clip by number. Requesting another group or analysis page
reruns detection with the original settings. To work with several clips at
once, open the visible clips in **Transcribe**. Check the model and settings
there before starting transcription.

### Reviewing a recording

For a single local PCM or float WAV in Transcribe, Isolate, Separate or
Speech regions, choose **Use part of the WAV** to send just a passage.
Specify start and end times in seconds. Leaving the end blank includes
the rest of the recording. Preview and transcript times refer to the
selected range. Turn the option off to restore the whole recording.

With a multilingual Whisper model, choose **Identify language** to see
ranked language scores. You can request up to 100 matches. Save the scores
as JSON or select **Use** beside a result to set the transcription language.
This choice applies to the entire batch. For a mix of languages, leave the
language blank so Whisper can identify each recording independently.

For Nemotron Transcribe models with audio question answering, choose **Ask
about the recording** and enter a question. A batch uses the same question
for each recording. You can enable reasoning, supply a system prompt or
adjust the prefill chunk size. The page preserves markup as plain text.
Expand **Tokens and processing time** to inspect prompt, audio and generated
token counts and the time spent on each stage. Save a single answer with its
usage, or download a whole batch. Identification and questions also support
[background jobs](#media-jobs).

Select several recordings together in the file picker to process them
in one request with the same settings. **Recording in batch** switches
both the player and the result. You can save a transcript or emotion
scores for one recording, or download the whole batch as JSON in the
order you sent the files.

For an early read of a single recording, choose **Show text as it arrives**. The server streams
text as it processes your uploaded recording. GigaAM models with adjustable
lookahead offer 160, 320 and 640 ms. For a searchable transcript, choose
**Text with timings** and optionally **Word timings**. Select a timestamp or a
word to play the recording from there. Save SRT, WebVTT or JSON with timings
directly from that result. Exports include the entire transcript even if you
are viewing one page or filtering matches.

Whisper supports beam search at zero temperature and sample ranking at
higher temperatures. Under **Decoding options**, **Use Whisper fallback**
sets up retries at progressively higher temperatures from 0 to 1, a
compression ratio threshold of 2.4, a log probability threshold of −1
and a silence threshold of 0.6. You can adjust all four or clear them.
For long recordings, choose whether to carry text between windows.
An initial prompt suggests spelling and style. A forced prefix specifies
the first words. You can also change token suppression and the number
of tokens per window.

With several recordings, **Decode at once** limits how many Whisper
processes together. Lower it to reduce peak memory. **Skip timings**
keeps batch results smaller when all you need is text. Whisper, Cohere,
Nemotron and ZONOS3-Small expose the sampling seed. ZONOS3-Small also
offers Top P, Top K and a token limit for transcription and translation.
Cohere Transcribe offers verbatim or clean text and token suppression.
Cohere and Nemotron accept a limit of up to 4,096 new tokens. GigaAM models with both
heads let you choose punctuated (`e2e`) or `raw` text. These choices depend
on the selected model, including when its public name is an alias.

**Finding a model**. The catalog starts with all families, including entries that
require the CLI or a separate local service. **Chat** includes models that
also take images, video or audio. Select **Text input only** to exclude
those versions. **Vision** shows chat models that take images or video.
For example, look for **Ajax-9B** in either Chat or Vision, expand the row
and choose a version, or search for `Ajax GPTQ` to go straight to that release.
**Fits this computer** limits the list
to versions that the server expects to fit in memory and on disk. Open **Filters**
to narrow the list to a location, the recommended execution device or a combination
of abilities. Each version must match every active filter, including your search terms.
Device and speed estimates refer to the recommended precision on this server.
**Open** goes straight to a model already in use. Expand the row to choose another
task, compare matching versions or set up a different precision.

For [Neutrino-2](neutrino.md), [Joi](joi.md) and [SkyCUA](skycua.md),
expand the catalog row for installation instructions and a local service
port. Copy the startup command to a terminal on the oxinfer host. The
service manages its own weights. Once the route is configured, **Open**
goes to Chat, Video or Computer use even when oxinfer has no weights
loaded for that model. Neutrino chat offers three reasoning levels and
an optional thinking-token limit. The full MAGI-2 checkpoints have a
**Details** view with a shortcut to the separate runnable preview.

**Setting a model up** (*Set up…* in the catalog, a spec typed by hand, or *Load…* on a
downloaded model) is one dialog in three steps. A spec is a [model id](models.md#model-ids):
`org/name`, `org/name:QUANT` for a file of a GGUF repository (named without its quant, the
dialog says which quants the repository has), one file of a repository, a path or a preset.

1. *What it needs*: the files a download takes and their size, what the cache already has and
   the free space on its disk (`POST /api/web/plan`, which lists the repository and reads its
   small index files into memory, writing nothing). The download is refused when it does not fit.
   Enter a GGUF repository without a suffix to see the available files,
   or use **Compare GGUF files** on a selected quant. The list shows weight
   sizes including all parts, catalog membership and local cache status.
   Filter a long list by filename or quant. Choosing a file updates the
   plan, including any projector or draft model. Downloads start separately.
2. *Download and verify* runs a background job with progress streamed as server-sent events. The dialog shows bytes done of
   the total, speed, time left, the file being fetched and each file's progress. *Cancel* stops
   it (the partial file is kept and the next download resumes it). The job runs in the server, so
   closing or reloading the page does not stop it: the dialog and the Models view find it again
   and follow it. **Check cached files** runs on this server. It checks the
   selected files against available checksums and saves matching verification
   records. It reports differences and leaves the weights in place. The
   [file states](weights.md#downloads-that-run-together-and-what-a-finished-file-is)
   distinguish changes from missing files and previously verified copies.
3. *Load*: the precision (for a catalog checkpoint, each variant with its memory, the accelerator it runs on
   and the estimated speed, the recommended one selected), an optional name and model options
   (`think=1`, `max_context=8192`, `device=cpu`, ...: those of `serve --model`). The load runs in
   the background and its state (downloading what is still missing, reading the weights, ready,
   the error) shows in the dialog and the views. *Use it* opens the view for its kind.

Open **Performance and memory** during chat model setup to adjust the device,
context limit, KV cache precision, prompt chunk size, concurrency, batching
and streaming. Empty fields leave the decision to the selected server.
The first engine in a process sets its device. Streaming and KV cache
formats depend on the model. Memory and speed estimates in the catalog
refer to its defaults.

For example, with 16 concurrent sessions and a decode batch limit of 8,
at most 8 requests share a decode step. Set both to 16 to allow a wider
batch on a device with enough memory for the individual contexts. Check
**Server → Status** for actual batch sizes and prompt sharing. See
[session management](sessions.md) for the tradeoffs. If you already set
a field here, leave that key out of the comma-separated options.

**Drafts and verification** controls [speculative decoding](speculative-decoding.md).
The engine default leaves model and device choices intact. To benchmark a
workload, give the model two names under **Name and options**. Load one with
**Plain decoding**, the other with **Prompt lookup only**, **Multi-token
prediction (MTP)** or a compatible draft. Use **Compare replies** to check
speed and text for the same prompt. Separate loads can require two copies of
the weights. Compare sequentially in Chat if memory is limited.

Use **Require a matching DSpark draft** only when a draft exists or the server
may download one. **Choose a draft checkpoint** accepts a repository or a path
on the selected member. Choose **Exact** verification to avoid changes from
rounding in batched kernels. Prompt lookup can run by itself or alongside
supported drafts. It proposes continuations from earlier in the conversation.

**Prompt reuse** controls in-memory checkpoints and disk snapshots. The
longest matching prefix can save work on later turns with some variation in
output. A private disk directory can hold sensitive prompt data. On Unix the
server can change its permissions to 0700. Its size limit applies to the whole
directory. Use **Off** to disable disk snapshots for this model.

For a streamed model, adjust the resident weights, read-ahead and expert
cache, or try predicting experts. Compare the effect on throughput, storage
reads and hits under **Server → Status**. The planning budget guides streaming
decisions and leaves other allocations such as per-session context outside
that budget. **Weight mapping and vision** can read mapped pages during load
and select or disable the vision projector on compatible GGUF models.

Under **Language LoRAs**, select **Add fixed adapter** for each compatible
[PEFT directory or GGUF adapter](lora.md) on the server. Choose scales and
reorder adapters before loading. By default the model applies them at
runtime for every request. **Merge into the weights at load** reduces work
during inference. Merging into quantized weights can change their precision.
For a profile-specific adapter, see [Learning profiles](#learning-profiles).

A loaded model joins the API's model list (`GET /v1/models`) under its name: what the GUI loads,
other clients can use, and the memory budget unloads the least recently used idle models as
`serve` does. A model loaded again with other options replaces the earlier one of that name.

On **Models**, downloaded dependencies such as the SNAC audio codec,
Depth Pro’s focal estimator and the LongCat video base carry a *component*
badge. The row explains what uses the files. Choose *Set up* to open
the parent model that runs inference.

### Attaching media in Chat

The selected model determines which files you can use. Drop files on the
conversation, paste into the message box, or choose **Attach…**. Images
have a thumbnail. The page reads local attachments for sending only when
you submit the message. Choose **Attach temporary file** to reuse a server
file by ID. When you change models, remove incompatible attachments before
sending the draft. The suggestions on an empty conversation fill in the
message box so you can edit the prompt before sending.

### Reading chat replies

Replies stream as text. Completed replies up to 131,072 characters show
Markdown headings, lists, tables and code blocks. **Plain text** shows
the original response. Links, image references and raw HTML remain text.
**Copy reply** copies the original response in either view. **Copy code**
copies a single block without its fences.

### Reading documents and drawing SVG

In **Tools → OCR**, choose [Unlimited-OCR-2](ocr.md) to read a document.
Use **Add page images** for local files or **Use temporary file** for a
server file. Put pages in reading order with **Move up** and **Move down**.
**Read document** sends all pages in one chat completion. It keeps the
conversation in Chat separate. The initial settings use the model's
`Multi page parsing.` instruction and a shared budget of 8,000 reply
tokens per page.

For small print, send one page at a time so the model can examine tiles.
**Single page overview only** skips the extra tiles to save time. The
model uses overviews automatically when you send multiple pages.

Choose a page and click a box or use **Inspect block**. **Output** can
show just that block, the page, the full document or the original reply.
HTML tables stay visible as text. **Save blocks as JSON** includes page
text and any parsed boxes, in the model's coordinates from 0 to 1,000
on each axis. Check the original reply when a page is missing or the
model stopped early.

Choose [Unlimited-SVG](unlimited-svg.md) in the same picker to redraw
one image. Start with temperature 0 for diagrams or 0.5 to 0.8 for photos.
**Redraw as SVG** shows the original beside a preview. The browser only
previews and saves complete drawings with static shapes, paths and text.
If the model returns other markup or reaches the token limit before
finishing, **Save text** keeps the original reply for review.

Both tools stream results while you visit other tabs in this web app.
**Stop** preserves the partial reply. Reloading the site clears it.

### Media jobs

In **Depth** (including video and 3D panoramas), **Segment**, **OCR** with OCRia,
**Transcribe**, **Speak**, **Isolate**, **Separate** or **Speech regions**, choose **Run in background** to
keep processing after leaving the tool. Speak and Transcribe support
individual clips and batches. Turn off live playback or streaming text
first. Finished clips wait for you to press Play. You can also request a one-time [HTTPS callback](server.md#https-job-callbacks).
Stay on the page to work with the result there or go to **Tools → Media
jobs**. This tab tracks up to 32 jobs until reload. It checks progress
while visible.

Use **Find recent jobs on this server** to filter by task, job status,
exact model ID or notification status. For example, choose **Complete**
and **Failed** under **Notification** to find results whose completion
message did not arrive. Model IDs are case-sensitive. The list shows 16
matches at a time, newest first. **Refresh list** returns to the newest
page. If a page expires, the list restarts with the same filters.
Elapsed time includes time in the queue and stops when the job ends.
The completion date uses your browser’s time zone.

Use **Open by ID** to retrieve one known result. This works across clients
using the same API key on the same server. It also covers [image
jobs](#background-image-jobs) and jobs submitted through the
[media API](server.md#background-media-jobs). Keep job IDs and signed
links private. You can cancel an active job, save results or open a
file in another tool. **Refresh job** renews download links while the
files still exist.

Reopened jobs show OCR text, line confidence and coordinates, speech
transcripts, translations, emotion scores, detected languages or answers
to questions about a recording. You can still search
timings and save subtitles when available. The original recording or
image stays in the tool that submitted the job, so playback and line
overlays are available there. For text and JSON results over 512 KiB,
the server returns a temporary file. Download it or choose **Open
result here** to preview up to 8 MiB. Markdown and subtitles stay
plain text.

The server keeps up to 64 job records. Finished jobs expire after 30
minutes or on restart. **Forget from tab** clears a local entry.
**Delete job record** removes the server record. Outputs have separate
expiry times. Delete them early in **Files**.

### Background image jobs

In **Create → Image**, choose **Run in background** for a long generation
or edit. This option needs [temporary files](#temporary-files) on the
server. The server saves outputs as temporary files regardless of the
transport selected in Files. You can request a one-time
[HTTPS callback](server.md#https-job-callbacks). **Run again** skips
notifications.

After submitting, copy the job ID before you leave. The server continues
when you close this tab. To check progress, cancel the job or retrieve
a result later, open the same server with the same key, choose **Run in
background** and use **Open by ID**. Keep the ID private. Save your images
before the files expire. **Delete job record** leaves the files available.
Use **Files** to delete them.

The tab tracks up to 32 jobs until reload. A completed image, batch or
set of layers opens in the regular results view. Choose **Show result**
to switch back to an older job. Pending jobs share 8 MiB for replay
inputs. Opening a job by ID after a reload restores its result without
the local draft or replay inputs.

### Comparing images

In the native web app, **Recent results** keeps up to twelve runs in the
current tab. A batch or set of layers counts as one run. Older runs are
dropped when the encoded images, prompts and replay inputs exceed 32 MiB. The
latest result is always retained. Reloading or signing in again clears
the history. **Dismiss result** and **Keep only this result** leave
temporary server files in Files until deletion or expiry.

Select a result and choose another of the same dimensions in **Compare
with**. Move the slider to reveal the comparison on the left and the
selected result on the right. Select a thumbnail to see an image in a batch.
You can compare two images from that batch too. For example, #3.2 means the
second image of run 3. The active model and draft stay unchanged.
**Original prompt** lets you copy the prompt or reuse it. You can also
reuse the selected seed, apply the LoRA mix when those adapters are
available, or start a new edit with **Use as input**. A server file keeps
its ID when its download link is renewed.

**Run again** submits the same prompt, input images, mask, options and seed to
the same model without changing the draft. **Run batch again** repeats the
whole batch, even when one image is selected. Some pipelines use one seed for
the entire batch. Replay is available while the inputs fit in the history
budget and the same model is selected. Temporary files must still be valid.
An updated model, a different device or a different server version can change
the result even with the same settings.

### Combining image layers

With [Qwen-Image-Layered](qwen-image.md#serve-qwen-image-layered), choose an
image and press **Separate layers**. The preview stacks the results from back
to front. Hide a layer, change its opacity or move it in the stack. **Save
visible layers as PNG** exports the combination at its original resolution
with transparency. **Use visible layers as input** opens it for another edit.
The browser combines the layers locally. The individual PNGs stay unchanged.
**Reset layers** restores their original order, visibility and opacity.

### Painting an inpainting mask

Choose an inpainting model and an input image under **Create → Image**.
**Draw mask** opens the picture at its input resolution up to 4,096 pixels
per side. **Refine mask** starts from an existing mask, including a selection
from **Segment**. Paint over the parts you want the model to replace with a
mouse, pen or finger. To use the keyboard, focus the canvas, move the brush
with the arrow keys and press Space. Hold Shift for one-pixel movements.

The orange overlay marks the selection. Use **Erase**, **Undo**, **Redo** or
**Invert** to adjust it. **Mask only** shows the version sent to the model.
White means repaint and black means keep. **Save mask PNG** exports the mask.
**Apply mask** updates the input in the browser. Press **Edit** to run the
model. **Cancel** or Escape discards changes since opening the editor.

### Stable Diffusion settings

Under **Create → Image**, select a [Stable Diffusion](stable-diffusion.md)
model. **Sampler** lists the choices it supports for generation and editing.
For example, try **DPM++ 2M (DPMS)** or **DPM++ 2M Karras**. Karras changes
the spacing between noise levels. Hold the seed fixed and use
[Compare with](#comparing-images) to see how a change affects the result.

On SD 1.x, **CLIP skip** selects the text encoder layer for both prompts.
Use 1 for the final layer or 2 for the previous layer. The upper limit
depends on the model. The catalog filters **CLIP skip** and **Hires fix**
help find compatible models.

For larger images, start with a text prompt on SD 1.x. Turn on **Hires fix**
to enlarge the first result and refine it with the same prompts, seed,
sampler, guidance, CLIP skip and LoRAs. Adding an input image disables the
second pass until you remove it.

For an edit, **Edit size** shows the automatic output dimensions. **Match
input** keeps the source size when the model accepts it. Otherwise **Nearest
to input** rounds each side to a valid size. Choose **Custom** for a different
crop. The model scales the input and mask together and crops at the center.
The page shows how many denoising steps the edit strength leaves.

- **Hires scale** defaults to 1.5. The preview shows the rounded output
  dimensions. For example, a 512 × 512 image becomes 768 × 768. The scale
  must be greater than 1 and at most 4. Each side must fit in 4,096 pixels.
- **Hires steps** sets the length of the second schedule, from 1 to 200.
  **Hires strength** sets the fraction to run. The defaults run 18 of 36
  steps. Lower the strength to stay closer to the first image. Leave enough
  for at least one step.

Larger images require more memory. **Reset hires settings** restores the
three defaults without changing the first pass. The result shows the
base and final dimensions, the second pass and the seed. **Run again**
reuses both passes, including for a [background job](#background-image-jobs)
whose inputs are still in this tab.

### Stable Diffusion LoRAs

For [Stable Diffusion](stable-diffusion.md) 1.x, 2.x or XL, open **Stable
Diffusion LoRAs and caches** in the model setup dialog. For a custom path
under **Any other model**, open **LoRA adapters** and select the Stable
Diffusion target. Paths refer to files on the machine running inference.

- **Add fixed adapter** merges an adapter for all requests. Set each scale
  and use **Move up** to change the order.
- **Register adapter** gives callers an ID such as `ink` for a file such as
  `/models/ink.safetensors`. A request can then select it at any scale
  between −4 and 4. The equivalent **Model options** entry is
  `lora.ink=/models/ink.safetensors`.
- **Prepare a mix** does the CPU merge at load for a specific sequence of
  IDs and scales. Choose **Add to mix** to combine adapters. Each mix counts
  toward the cache limits and can be evicted.

The server keeps one recent mix by default. Choose a mix cache count from 0
to 16 and optionally set a size limit in MiB for changed matrices. Use zero
to release mixes after each request. Device copies and active requests use
extra memory. A separate CLIP cache can retain token IDs and embeddings in
memory across callers. By default only the empty prompt is eligible.

Under **Create → Image**, select that model and use **Add LoRA** to choose up to eight
adapters. The server applies them in the order shown. Set each scale from −4 to 4
(default 1, zero disables its effect). The same mix applies to every image in the
batch and stays selected for edits. Each result shows the requested adapters and
scales. Use **Reuse seed** and vary one scale to compare results.

**Remove** drops one adapter. **Clear LoRAs** clears a mix, as does switching models.
An adapter merged at load time with `lora=/models/ink.safetensors:0.8` stays active
even when the list is empty. In a cluster, the picker includes adapters on other
members. A single member must have every adapter in the mix. The standalone
WebAssembly site still takes LoRA files when loading the model.

### Temporary files

Open **Tools → Files** on a native server to choose how this tab sends media.

- **Automatic** sends inputs of 1 MiB or more through temporary uploads. It requests file references for video downloads, 3D exports and music stems. Smaller inputs travel with the request.
- **Temporary files** also uploads small media and requests signed results where supported. This includes generated images, speech, audio vectors, separated tracks, segmentation masks and depth maps.
- **Inline** sends new media with each request. You can still choose an existing file by ID.

Choose or drop one or more files and press **Upload files**. The page reserves each ID with
`POST /v1/files`, then sends the bytes directly to the signed upload URL with
`PUT`. On an uploaded file or a saved result, choose **Open with…**, pick a
tool and model, then press **Open**. Only compatible inputs are offered.
You can also choose **Open with…** directly on a generated image, video,
speech clip, isolated track or stem. For example, open a generated image as a first
video frame or send a finished clip to Transcribe. Review the settings before
running the model. An inline result stays in this tab until submission.
A temporary file travels by ID through the current server even when another
cluster member holds the file or runs the model.

The list and mode last until this tab reloads or the API key changes. Copy an ID
to reuse it later with **Find by file ID**, including a file created through the
API or MCP with the same access. Deleting a file removes it on the server.
Reloading the page leaves the server copy available until expiry.

Anyone with a signed link can use it until the link expires. The page keeps links
in memory and omits the API key from signed transfers. Use **Refresh link** for a
fresh download link while the file is still available. Selecting a file with an
expired link refreshes it automatically. The standalone WebAssembly site keeps
its browser-only workflow.

### Connecting other programs

Open **Tools → Connect apps** or use **Connect apps** beside a chat model in
**Models**. Choose an app, then choose **MCP tools** to give the app access to
[oxinfer's tools](mcp.md) or **Chat model** to use a particular model for chat.

**Copy command** puts a POSIX shell command on the clipboard. Run it on the
computer where you use the app. Check that the address you opened in your
browser works from that computer. When the server requires authentication,
export `OXINFER_API_KEY` in the client's shell. The command uses a reference
to that variable even if you reveal the key in the configuration examples.

- OpenCode, Claude Code and Codex use their own CLI to register the MCP URL.
- For a chat model, Claude Code and Codex start one session. OpenCode can
  also save the provider for future sessions. This uses Python 3 to back up
  and merge JSON, preserving your other providers, models and default.
  Conflicting entries and JSONC files containing comments or trailing commas
  are left untouched. Clear **Save in OpenCode** for a single session.
- Direct local administrators can also add or remove MCP for OpenCode,
  Claude Code, Cursor and Gemini CLI on the server machine. This writes
  the loopback URL to the server user's settings and gives the app **local
  administrator access**. To limit the app to a user key, follow the
  [keyed setup instructions](mcp.md#add-the-server-to-your-client).

The other examples use the same server address and selected chat model ID.
The first request can take longer if the model needs to load.

- **opencode**: `opencode.json` at a project's root, or merged into
  `~/.config/opencode/opencode.json`:

  ```json
  {
    "$schema": "https://opencode.ai/config.json",
    "provider": {
      "oxinfer": {
        "npm": "@ai-sdk/openai-compatible",
        "name": "oxinfer (local)",
        "options": { "baseURL": "http://127.0.0.1:8080/v1" },
        "models": { "Qwen/Qwen3.5-0.8B": { "name": "Qwen/Qwen3.5-0.8B (oxinfer)",
          "reasoning": true, "tool_call": true, "attachment": true, "temperature": true,
          "modalities": { "input": ["text", "image"], "output": ["text"] },
          "limit": { "context": 262144, "output": 32768 } } }
      }
    },
    "model": "oxinfer/Qwen/Qwen3.5-0.8B"
  }
  ```

  (`"apiKey"` in `options` with `--api-key`.) With opencode 1.19.6,
  `opencode run -m oxinfer/Qwen/Qwen3.5-0.8B "Reply with just the word: pong"` answered `pong`.
  Each model's entry is the one **Add to opencode** writes (what the model takes, its
  context). It matters for pictures: opencode sends a pasted or attached image only to a model
  whose entry has `"image"` in `modalities.input`; to an entry with a name only (what this
  snippet was before) it sends the text `ERROR: Cannot read "x.png" (this model does not
  support image input)` and the model says it cannot see images. A configuration copied from
  the older snippet needs the `attachment` and `modalities` lines added (or the block copied
  again), and opencode restarted. A model that has not been loaded yet and is not in the
  catalog shows as text only until its first load: copy the block after loading it.
  opencode's newer schema also has a `providers` key (with `package` and `settings`); `provider`
  is still read. The **Models** and **Status** views write this for you when the server finds
  opencode's configuration: **Add to opencode** on each chat model (see
  [docs/server.md](server.md#opencode)).
- **Claude Code**: `ANTHROPIC_BASE_URL=http://127.0.0.1:8080` (no `/v1`),
  `ANTHROPIC_AUTH_TOKEN` (the key, or any value without one), `ANTHROPIC_MODEL` and
  `ANTHROPIC_SMALL_FAST_MODEL` / `ANTHROPIC_DEFAULT_HAIKU_MODEL` set to a model id, then `claude`.
  Its system prompt and tool definitions are long, so the first request reads a long prompt, and
  a small model is a weak agent: use the largest chat model the machine runs well.

### The Keys page

The API keys page (under Server) is the server's [API keys](server.md#api-keys), a view of `GET /v1/keys` for an
admin: a form to make a key (a name, and the role with what each may do), the keys in use (name,
role, id, when it was made and last used, *Revoke* after a confirmation) and the revoked ones.
A new key is shown once, in a panel with *Copy*, with the notes that apply: that it cannot be
shown again, that it crossed the network unencrypted when the page is not on HTTPS and not on
this computer, and, for a server's first key, that requests from the network now need a key. In
a cluster the page says that the keys are every member's.

Under the keys, *Hugging Face token* is the server's
[Hugging Face token](server.md#the-hugging-face-token), a view of `/v1/settings/hf-token`:
whether one is set, its last four characters, the account the hub named for it, when it was
set and whether it came from another member; a password field with *Save* (the server asks
the hub whose the token is, and the page says what it answered) and *Clear* (after a
confirmation, which says that every member loses it). The token is never shown: the server
does not answer it. On a member started with `HF_TOKEN` in its environment the page says that
this member uses its own. The page warns when it is not on HTTPS and not on this computer,
since the token typed there crosses the network unencrypted. The fields are disabled on a
read-only server, and the section is absent on a server of a release without the setting.

*CivitAI API key*, under it, is the same panel for the server's
[CivitAI API key](server.md#the-civitai-api-key) (`/v1/settings/civitai-key`): the key LoRA
files named `civitai:MODEL@VERSION` are downloaded with when CivitAI wants a login.

User keys can access Connect apps and the inference views for available
models. The server restricts model and client configuration changes to
administrators. The user interface hides the catalog, load and unload
controls, server status, cluster management and API key management.

Checked in headless Chrome against a server on this machine (in a cluster of two): the Keys
view as an admin at 1500 and at 420 pixels wide; through the page's own controls (driven over
the DevTools protocol), a key made with the form, shown in its panel, accepted by the server
as a user key, listed, revoked with its button, moved under Revoked and then refused by the
server; the page opened with a user key (the seven views, the chat view with its model); the
page of a non-loopback member without a key (the form that asks for one). Not looked at: the
page in another browser, the first-key and plain-HTTP notes, a server with many keys.

### The Cluster page

The Cluster page (under Server) is the server's part in a [cluster](cluster.md), a view of `GET /v1/cluster`
read every two seconds (while a page reads it, the server polls the other members every two
seconds, as it does when something is in motion; an idle cluster nobody looks at polls every
fifteen):

- **Alone**: a button to take part (it opens the cluster port), this machine's secret on
  request (to give to a machine that joins), and a form to join another cluster with a member's
  address and that cluster's secret. On a page that is not on HTTPS and not on this computer, a
  warning: the secret then crosses the network unencrypted (`oxinfer cluster secret` on the
  machine prints it without that).
  A server that takes part also has "Connect to an address": one field, for a member of its
  cluster that the others do not lead to
  ([`oxinfer cluster connect`](cluster.md#a-cluster)); the secret the server holds is used, and
  the page says which member answered, or the error.
- **With two members or more**, beside those controls: the totals (members up, down, draining;
  memory free and total, said to be unified with the GPU where it is, discrete GPUs' own memory
  apart; the compute by backend and device name with its count; tokens per second now and the
  best seen; requests running), the loaded models with the members they are on (a split model
  once, with both), a row per member (state, version, backend and device, memory, loaded models
  and last layers held for others, requests, tokens per second now and best seen, a note when it
  waits to update or may not), and the links from this machine: every address of every member
  with its round trip, throughput, MTU, link speed, interface, and which one is in use. A
  member that is down can be forgotten.

Under **Loaded models**, each copy shows how many sessions it can run, how many requests
are waiting, and its GPU memory use when reported. Compare **tok/s per reply** (the median of
recent replies after the first token) with the combined speed of all sessions. **Auto copy**
marks a replica the scheduler started. An admin can choose **Load copy** on another member
that already has the files. This keeps the same model ID, variant and load options. **Unload
copy** removes an idle copy from memory after confirmation when another member has a live
copy. It keeps the files. Split models have no copy controls.

For a loaded chat model, choose **Preview routing** to see which host would
take a new conversation now. The server ranks the candidates for that model
ID. The preview assumes no conversation history, prompt reuse or adapter.
It sends no prompt and reserves no session. A member with a free session can
win when estimated finish times are close. The times account for loading,
waiting and generating the indicated number of tokens. A member may have no
reliable estimate, especially for a split model. The preview stays at its
displayed time until you choose **Refresh** or close it. This action requires
admin access.

"Best seen" is each member's highest rate over ten seconds since it started, summed for the
cluster: what was observed, not what the machines could do. Nothing runs a benchmark to fill it.
The page's controls are disabled when the management API is read-only.

Checked: the page was rendered in headless Chrome against two servers of one machine (the
totals, a loaded model, both members, the link), and looked at on the two Sparks (see
[the cluster's measurements](cluster.md#on-two-sparks)). The join form, the secret button,
"Connect to an address" and Forget were not clicked in a browser; their endpoints are what the
tests and `oxinfer cluster` call.

### Models in a cluster

While the server is in a cluster with at least one other member (`cluster` in `GET
/api/web/status`: the number of other members it knows), the pages that deal with models are
about the cluster, from `GET /v1/cluster/models` read with the status
([the models of a cluster](cluster.md#the-models-of-a-cluster)). With no other member, none of
this shows and nothing is asked: the pages are as described above.

- **The pickers** (chat, image, transcribe, speak, voice, video, embed, rerank) list this server's
  models and those of the other members that a request can name: listed there, or only in a
  cache. Each says where it is: `(loaded here)`, `(loaded on NAME)`, `(on NAME's disk)`,
  `(split between A and B)`, `(on the disks of A and B, would be split)`. Picking one is all
  there is to do: the request goes to the member that has it. "Load now" and "Unload" act on
  the cluster (the load says where it went and why, in a line under the model). Models in
  another member's cache that a request cannot name (a file's path there) are in "Load a
  downloaded model", with the member's name.
- **Models, "Models in use"**: the models every member lists, each with where it is loaded or
  would load; Unload acts where the model is.
- **Models, "Downloads"**: the other members' downloads too, marked `on NAME`, with their
  progress as that member reported it up to two seconds ago, and a Cancel that reaches it.
- **Models, "On other members"**: the models in the other members' caches that are not on
  this disk, with kind, size and where; Load… opens the setup dialog.
- **The catalog's cards** say `On NAME` for a model another member has, and offer Load… for it.
- **The setup dialog** says which members have the files ("In the cluster already: …"), and
  has one more step, **Where**: the member proposed (the first of the server's order for a
  load when the files are in the cluster, for a download when they are nowhere) with the
  reason in a few words, and the other members to pick instead. The reason is the server's
  (`why` of [the placement](cluster.md#where-a-model-goes)), which since the placement's cost
  model also says the speed and the time to be ready that are expected there; the page was
  not changed for it, and not looked at again in a browser. A catalog model that no member
  has is estimated with the catalog's figures: the loader's bytes per token in the release's
  own format and its layer slots (GLM-5.4: 106 of 78 layers, its loop's layer work), and its
  download and the memory of the variant asked where the request does not give a size
  ([Where a model goes](cluster.md#where-a-model-goes)). Until December 24 an FP8, MXFP8 or
  NVFP4 release was guessed from its size as bf16, and a load of a model no member had was
  taken to need no memory. The download and the load
  then run on that member ("Download to NAME", "Load on NAME"), with the download's progress
  from the cluster's list. The free disk space shown is this computer's only when the target
  is this computer; a member without the room or the memory disables the button.

The changes need what the management API needs (a loopback page or the API key); on a
read-only server the list is shown and the buttons are refused by the server.

Checked in headless Chrome 151 against two servers of one machine on loopback ports, driven
over the DevTools protocol: the Models page of the first (the note under "Models in use", the
other member's cached models under "On other members"), a model typed under "Any other model"
and set up through the dialog on the other member (the Where step with its reason, "Download
to NAME", the progress and its end, "Load on NAME", "Loaded"), then the lists ("Loaded on
NAME", the download marked `on NAME`), the embedding picker (`(loaded on NAME)`) and the chat
picker (`(loaded here)`, `(on NAME's disk)`). And a server in no cluster: none of these
elements in its page, the picker's `(loaded)` as before. Not clicked: Cancel on another
member's download, Unload from a picker, picking a member other than the proposed one for a
load, the catalog cards' badge, a split model's labels. Both members had the same host name
(one machine), so the names were not told apart in that run. Not looked at on the real
cluster, nor in another browser.

## Updates

When a newer oxinfer release is out, a line under the header says so (*oxinfer 0.2.0 is
available*), with a link to its release notes. The Models view shows the running version under
*This computer*.

- **The check.** The server asks GitHub for the latest release in the background, by itself
  from half a minute to a minute after it started (`oxinfer serve` and `oxinfer web`) and
  whenever the page asks (`GET /api/web/update`: the page gets `"state": "checking"` and asks
  again a few seconds later), then answers from memory: at most one request an hour (30
  minutes after a failure), each put off by a random time of up to 10 minutes more so that
  the servers of one site do not all ask at the same moment. The request is the anonymous `GET
  https://api.github.com/repos/KarpelesLab/oxinfer/releases/latest` that `oxinfer --check-update`
  makes: no token, no cookie, no identifier, nothing about this machine or its models. The answer
  is kept in the cache directory (`update-release.json`) and its age counts, so restarting
  oxinfer does not ask again before the hour is over (the random part is drawn again at each
  start). `--no-update-check` (`update_check=0`) turns it off: no request is made, nothing is
  shown, the GUI cannot update, and the server does not update by itself.
- **By itself.** `oxinfer serve` and `oxinfer web` install a newer release without being asked,
  once idle, and restart into it as the button does (same arguments, same address). Idle is:
  no request, no download and no model load running, and none of them for the last 5 minutes
  (counted from the start too), so that the restart, which drops the loaded models, does not
  fall between two turns of a conversation. A member of a [cluster](cluster.md#versions-and-updates)
  leaves it to the cluster, where the members update one at a time. One line is logged when
  the release is found and one when the update starts. An update that does not end in a
  restart (the download failed, the feed has nothing newer after all) is logged in one line
  and tried again an hour later; a release that cannot be installed here (see *When it
  cannot* below) is reported once and not installed; one that is installed but could not be
  restarted into waits for a restart by hand. `--no-auto-update` (`auto_update=0`) turns this
  off and keeps the check and the button. Not with `--offline`, not in a build without the
  `update` feature, and not in a server that runs inside another program. A build newer than
  the latest release (or the same) installs nothing. `GET /api/web/update` says where this is
  in `auto` (`enabled`, `state`: `off`, `current`, `waiting`, `blocked`, `cluster`,
  `updating`, `failed`; `note`); the page does not show it yet, apart from the line that says
  a release is available.
- **Update and restart.** When the server may change things (the management API's rule:
  loopback, or an API key) and the release has a binary for this platform, the line has an
  *Update and restart* button. The server downloads the release's archive, replaces its own
  executable (as `oxinfer --update` does: the new file is written beside it and swapped in by a
  rename, so a failed update leaves the old one), then starts the new one with the same arguments
  on the same address and port, without opening another browser tab. On Linux and macOS it
  `exec`s it (the same process, in the same terminal; the listening socket closes with the exec
  and the new process binds it again); on Windows it starts the new process and exits (the old
  executable stays as a hidden `oxinfer.exe.old` until the next start deletes it). The page shows
  the progress, waits for the server to answer with the new version and reloads itself. The
  update is refused (409) while a download, a model load or a request is running; a request that
  starts during the download delays the restart until it ends (two minutes at most). Loaded models
  are not kept: those given with `--model` are listed again and load on use, those loaded from the
  GUI must be loaded again.
- **On SIGHUP.** On Linux and macOS (Windows has no such signal), `kill -HUP PID` makes a
  running `oxinfer serve` or `oxinfer web` restart into the executable now at the path it was
  started from, with the same arguments on the same address and in the same process (its pid
  stays), as the button's restart does: after the binary was replaced by hand, by a package or
  by `oxinfer --update`. A file replaced by a rename is found at its path (not the old,
  deleted one). One line is logged when the signal comes, then the old and the new version: the
  new executable must first answer `--version` within 10 s, and when it is missing, cannot be
  run or answers something else, one line says why and the server runs on unchanged. From the
  signal on no model is loaded (a request that needs one is answered 503) and a cluster member
  says it is draining, so that the others stop sending it work; the requests running and the
  model loads under way then have up to 60 s to end, and are cut by the restart after that. There
  is no wait for 5 idle minutes as above: the signal is an explicit request, and a second SIGHUP
  during the 60 s restarts at once. Downloads are not waited for: they stop with the restart and
  are not started again by themselves, and a file resumes where it stopped when the model is
  downloaded or loaded again. Loaded models are not kept. A cluster member restarts alone and
  rejoins on its way back, as after an update. SIGTERM and SIGINT end the server as before; so
  does a SIGHUP that comes because the terminal the server runs in closed, and under `nohup`
  (SIGHUP ignored) the signal does nothing. A server made through the library or the C API takes
  no SIGHUP of its own. Checked by `tests/sighup.rs` (a binary replaced by a rename, then
  SIGHUP: the same pid answers on the same port with a new start time; then a script that fails,
  then no file at that path: the old server runs on) and `a_restart_asked_for` in
  `src/server/web/update.rs` (the 503 for loads, the draining member, the wait's bound, a second
  signal); by hand on Linux, a member of a two-member loopback cluster rejoined under its node id
  after a SIGHUP, and a server under `script` ended when its terminal was closed.
- **When it cannot.** With a read-only management API, without a binary for this platform, when
  the executable's directory is not writable (a package manager's install), or when the server
  runs inside another program (the Rust library, the C API's `oxi_server_new` with `web=1`: that
  program's executable is not oxinfer's and is never replaced), the line shows the command to run
  instead: `oxinfer --update`. If the restart itself fails, the status says the new version is
  installed and oxinfer must be restarted by hand.

`update_feed=FILE_OR_URL` (or `$OXINFER_UPDATE_FEED`, also read by `--check-update` and
`--update`) replaces GitHub's API with a JSON file or URL of the same shape (`tag_name`,
`html_url`, `assets` with `name`, `browser_download_url`, `size`): for tests and mirrors. The
answer of such a feed is not kept in the cache directory.

What was checked of the update a server makes by itself: tests with a feed file and the
updater replaced by a counter (`by_itself` in `src/server/web/update.rs`,
`a_published_release_*` in `src/server/cluster/tests.rs`), with intervals of fractions of a
second. They stop where the updater is called: no release was downloaded or installed by
them, no server restarted, GitHub was not asked, and the production intervals (an hour, 5
minutes) were not waited for.

## Management API

Under `/api/web/`, apart from `/v1`. Every endpoint but `info` needs an API key when the server
takes no request without one (its `--api-key`, or [stored keys](server.md#api-keys) on a
non-loopback listener). A user key reads `status` and `models` here, each cut down to the
version, the models it can use and their load state, and is refused everything else (403,
`forbidden_for_user_key`).

| Endpoint | |
|---|---|
| `GET /api/web/info` | `{"oxinfer": true, "native": true, "version", "auth_required", "admin", "role", "api_base": "/v1"}`: `auth_required`, a request without a key is refused; `admin`, the server can be managed at all (not read-only); `role`, `admin` or `user` for the key sent with the request (or for a loopback listener's open access), null otherwise |
| `GET /api/web/status` | platform, cores, memory, GPUs, `accelerators` (as in `--models --json`: per accelerator `backend`, `name`, `available`, `used`, `features`, `memory_gb`, `budget_gb`, `unified_memory`, `prefill`, `decode`, `status`), memory budget, the cache's `{path, free, total}`, `admin`, `listen`, `loopback`, `auth_required`, the models (below), the downloads, and `cluster` (the other members of its cluster this server knows; 0 outside one) |
| `GET /api/web/catalog` | `oxinfer --models --json` (hardware and every tested model with its variants), plus per model `cached`, `cache_bytes` (whole folder), `checkpoint_bytes` (selected cached GGUF or named file), `servable` and `server_kind`, and `presets` (the catalog's presets with `base_cached` and `listed`; also `GET /api/web/presets`; `plan` and `downloads` take a preset id and fetch its base model); the CPU kernels are timed once in the background on the first call (`calibrated` false until then, without speed estimates) |
| `GET /api/web/cache` | `{path, free, total, bytes, entries}`: per folder `name`, `repo`, `path`, `bytes`, `files`, `modified`, `last_used`, `ggufs`, `usable`, `specs` (what loads it: `org/name`, `org/name:QUANT` per GGUF file, or the path), `checkpoints` (one `{model, bytes}` per choice), `kind`, `catalog` (the catalog entries it holds), `loaded`, `downloading` |
| `POST /api/web/cache/delete` | `{"name"}` (also `DELETE /api/web/cache/{name}`): the folder `org--name` or repo id `org/name`; 409 while in use or downloading, 404 when not in the cache, 400 for a name that is not one plain folder; answers `freed` bytes |
| `GET /api/web/disk` | `{path, free, total}` |
| `POST /api/web/plan` | Send `{"model":"org/name"}` for `{repo, dir, total, missing, free, fits, changed_files, files: [{name, size, have, cache}]}` |
| `POST /api/web/ggufs` | Send `{"model":"org/name"}` for `{repo, models: [{model, quant, file, parts, bytes, missing, cached, changed_files, curated}]}`. The planner also accepts `"offer_ggufs":true` to return `{model, ggufs}` when a file must be chosen. |
| `POST /api/web/cache/verify` | Send `{"model":"org/name"}` to start a local file check or join a running one. Follow the job under `/api/web/downloads/{id}`. |
| `GET /api/web/downloads` | the jobs (the last 50) |
| `POST /api/web/downloads` | `{"model"}`: starts a job, or returns the one already running for it |
| `GET /api/web/downloads/{id}` | A job includes `operation` (`download` or `verify`), `verification` (results of a completed file check), `status` (`planning`, `downloading`, `verifying`, `done`, `error`, `cancelled`), `done`, `total`, `downloaded` (this run), `speed` (bytes/s over the last seconds), `eta` (s), `file`, `index`, `count`, `files`, `error`, `path` |
| `GET /api/web/downloads/{id}/events` | the job as server-sent events (`data: {...}` every half second) until it ends |
| `POST /api/web/downloads/{id}/cancel` | cancels it (also `DELETE /api/web/downloads/{id}`) |
| `GET /api/web/models` | the models: `id`, `source`, `options`, `kind`, `loaded`, `busy`, `memory`, `state` (`unloaded`, `queued`, `waiting`, `downloading`, `loading`, `ready`, `busy`, `error`), `load` (the stage's details: file and bytes while downloading, the error) |
| `POST /api/web/models/load` | `{"model": SPEC, "id": NAME, "options": {KEY: VALUE}, ["K=V", ...] (as `GET /api/web/models` gives them) or "K=V,..."}`: lists the model and loads it in the background; `{"id", "load"}`. Without `id`, a `model` that is a listed model's id means that model: its source, and its options unless `options` is given (`{"model": "ds"}` for a model listed as `ds=org/name:QUANT`; read as a source, `ds` replaced the listed model by one that does not exist, whose load failed while the answer said `queued`). `load.state` is `queued` only until the load's thread starts, then `loading` (the files are looked for, then read), `waiting`, `downloading`, and `ready` or `error` |
| `POST /api/web/models/unload` | `{"id"}`: unloads it now (409 while a request uses it; a load in progress is cancelled). It stays listed and loads again on its next request. With `"cancel": true` the requests using it are cancelled first and the unload waits for them (up to 10 s); answers `cancelled` (how many) |
| `GET /api/web/activity` | the status page, one object: `version`, `started` (Unix time), `uptime` (s), `listen`, `loopback`, `admin`, `auth_required`; `requests` (below); `videos` (the running video jobs, as `GET /v1/videos/{id}`); `recent` (the last 20 finished, as `requests` plus `outcome`: `ok`, `error` or `cancelled`, and `status`); `served`, `cancelled` (counts since the start); `models` (`id`, `source`, `kind`, `loaded`, `busy`, `state`: `unloaded`, `loading`, `ready`, `busy`; `memory` counted for the budget, `vram` taken on a discrete GPU, `device`, `decode` (null; or `host: no room on the device for the decode plan (N MB free)` while a discrete card that another process, another model or other sessions hold had no memory for this model's decode plan when it was last asked for: its steps run on the host until a plan is built again, tried every 2 s; or `waiting: no room on the device for the decode plan` while its requests wait for that room, up to `plan_room_wait`. Each model's own state: one whose plans were built says nothing beside one that decodes on the host. The Status view shows it under the model's device), `model_type`, `quant`, `format`, `loaded_at`, `load_secs`, `idle_secs`, `requests` in flight, `fingerprint` (what its prompt-cache snapshots are stored under), `stream`: for a model streamed from disk `budget`, `resident_bytes`, `streamed_bytes`, `part_bytes`, `part_cache: {used, cap}`, `bytes_read`, `parts`, `parts_cached`, storage and prediction counters, plus `cold_experts` for split packs and `batching` for chat models [as described in the server guide](server.md#status-cancelling-and-the-caches)); `memory_budget`, `models_memory`, `session_cache` (`bytes` the chat sessions' caches hold, `budget`: see [server.md](server.md#concurrent-requests)), `idle_unload` (s); `process` (`pid`, `cpu_seconds`, `cpu_percent` since the previous read at least a second earlier, 100 = one core; `resident`, `footprint` on Apple systems, `peak_resident`; `open_files`: the descriptors the process has open, files and connections, on Linux, and `open_files_limit`: how many it may have, see [server.md](server.md#connections-and-open-files)); `machine` (`memory`, `memory_available` and `memory_headroom` where the system reports them, `pressure`: on Apple systems `{level: normal/warning/critical, free_percent}`, on Linux `{some_avg10}` from `/proc/pressure/memory`); `gpu` (`backend`, `allocated` on Metal, `working_set`, `device_free` / `device_total` on discrete GPUs); `prompt_cache` (as below) |
| `GET /api/web/requests` | `{data, videos}`: the model requests in flight, oldest first: `id` (`req-N`), `endpoint`, `kind` (`chat`, `completion`, `embedding`, `rerank`, `image`, `transcription`, `speech`), `model`, `stage` (`starting`, `queued`: waiting for the model another request uses, `downloading`, `loading`, `prompt`, `generating`), `stream`, `elapsed` (s), `started`, `prompt: {done, total}` tokens while reading it, `tokens` generated, `tokens_per_sec` since the first token, `step: {done, total}` (image models), `download: {done, total}`, `client` (`IP:PORT`), `user_agent`, `cancelling`, `peer` (the machine it was sent on to), `idle` (seconds since its last sign of progress), `waiting_on` (what it waits on, in a few words), `turn` (null, or while it waits for its model's turn behind other requests of the model: `{"waiting_for": "decoding", "requests": N}` behind the N requests generating, `{"waiting_for": "job"}` behind another request's prompt chunk or round, `{"waiting_for": "room", "requests": N}` for memory on a discrete card that the sessions of N other running requests of its model hold (0: another model's); [server.md](server.md#concurrent-requests)) and `stalled` (seconds since it was marked as making no progress, null otherwise: [cluster.md](cluster.md#a-member-that-takes-a-request-and-produces-nothing)); and the running video jobs |
| `POST /api/web/requests/{id}/cancel` | cancels a request in flight or a video job (also `DELETE /api/web/requests/{id}`); 404 (`request_not_found`) when there is none. A request waiting for its model gives up at once; one running stops at its next token (chat, completions, Anthropic messages; the engine's own stop flag is set too, for the speech models with one), denoising step (images) or streamed write, and frees its model. Its client gets status 499 with code `cancelled`, or, streamed, an error event in the endpoint's format (`data: {"error": ...}` then `data: [DONE]`; `event: error` for images and `/v1/messages`). The prompt is not cut short: a request cancelled while it reads a long prompt stops when that pass ends. Embeddings, transcriptions and speech that is not streamed run to their end (their result is then dropped for the error) |
| `GET /api/web/prompt-cache` | the prompt caches (`--prompt-cache`, and the models' own `prompt_cache` options): `{dirs, entries, bytes, cap}`, per directory `path`, `exists`, `entries`, `bytes`, `models`: per fingerprint `fingerprint`, `model_type`, `ids` (the listed models loaded with it since the start), `entries`, `bytes`, `tokens`, `last_used` |
| `POST /api/web/prompt-cache/clear` | removes snapshots: `{"model": ID}` (a model loaded since the start; 409 otherwise, as its snapshots cannot be told apart), `{"fingerprint": F}`, or `{}` for all of them; `"dir"` (one of the prompt-cache directories, else 400) limits it to that directory. Only `*.oxsnap` files directly in those directories are touched. Loaded idle models forget them too (a model busy meanwhile notices on its next restore). Answers `{removed, bytes}` |
| `POST /api/web/caches/free` | `{"model": ID}` or `{}` (all): the models streamed from disk let go of the experts their part cache keeps between uses (dropped from the page cache in the background; read from storage again when next needed). Answers `{freed}` bytes |
| `GET /api/web/mcp`, `POST /api/web/mcp` | Inspect, add or remove local MCP settings. Requires a direct loopback administrator. POST accepts `{"client":"opencode","action":"install"}` or action `remove`. Clients are `opencode`, `claude`, `cursor` and `gemini`. |
| `GET /api/web/opencode`, `POST /api/web/opencode/add`, `POST /api/web/opencode/remove`, `POST /api/web/opencode/plugin` | opencode's configuration and the chat models' entries in it: see [docs/server.md](server.md#opencode); only for requests from this machine |
| `GET /api/web/update` | `{enabled, state, current, latest, newer, url, checked, checking, error, can_update, why_not, command, job, auto}`: `state` is `checking`, `available`, `up_to_date`, `error`, `unknown`, `disabled` (`--no-update-check`) or `unsupported` (a build without the `update` feature); `url` the release notes; `checked` the Unix time of the answer; `can_update` whether `POST` would install it, else `why_not` and `command` (`oxinfer --update`); `job` the update started from the GUI (or by the server itself), if any; `auto` the update the server makes by itself (see [Updates](#updates)) |
| `POST /api/web/update` | installs the latest release and restarts into it (see [Updates](#updates)); answers the job: `state` (`checking`, `downloading`, `restarting`, `updated`: installed, restart by hand; `up_to_date`, `error`), `version`, `file`, `size`, `message`, `error`, `started`. 403 when read-only (`read_only`) or turned off (`update_check_off`), 409 while busy (`busy`) or when this process cannot replace itself (`cannot_update`); a job already running (or done, waiting for a restart) is returned as it is |

### Security

- **API key.** With `--api-key` (or `$OXINFER_API_KEY`) every endpoint but `/api/web/info`,
  `/health` and the GUI's own files needs `Authorization: Bearer KEY`, compared in constant time.
  KEY is that key or a [stored key](server.md#api-keys): an admin key, which does everything, or
  a user key, which runs inference on the downloaded models and reads `status` and `models` here.
  Once the store holds a key, a non-loopback listener needs one for every request even without
  `--api-key`. Not from the machine the server runs on: a request from there (the GUI at
  `http://localhost:PORT`) needs no key in either case, unless the server was started with
  `--no-local-admin` ([From the machine itself](server.md#from-the-machine-itself)).
- **Non-loopback without a key: read-only.** Bound to an address other than loopback
  (`--host 0.0.0.0`, a LAN address) without an API key (no `--api-key` and no stored key),
  `oxinfer web` prints a warning and the
  management API refuses every change with 403 (`"code": "read_only"`): no downloads, deletions,
  loads, unloads, cancels, prompt-cache clearing or updates, from anyone on the network. Listing
  the catalog, the cache, the status and the requests in flight still works, and so
  do `/v1` and the models listed with `--model`. Set a key to manage models remotely. The
  machine the server runs on manages it without one: for a request from there to
  `http://localhost:PORT` (not to the machine's other addresses) the changes are accepted and
  `admin` of `/api/web/info` and `/api/web/status` is true, which is what the page enables
  its controls by ([From the machine itself](server.md#from-the-machine-itself); the page
  itself was not opened to check).
- **Cross-site requests.** Requests that change something (POST, DELETE) must be JSON (a plain
  HTML form or a `text/plain` fetch from another site cannot set that type without a CORS
  preflight, which the server does not grant unless `--cors` says so), and when the browser sends
  an `Origin` it must be the page's own. On a loopback listener the `Host` of a management request
  must be a loopback name (`localhost`, `127.0.0.1`, `[::1]`), so a site whose name resolves to
  127.0.0.1 (DNS rebinding) cannot reach it.
- **Deletion stays in the cache.** A name is one folder of the cache directory: names with a path
  separator, `..`, a leading dot or a NUL are refused, the folder's resolved path must sit
  directly in the resolved cache directory, and a symbolic link in the cache is removed as a link,
  never followed. Folders of loaded models (or models in use) and of running downloads are refused.
- The GUI's files are served with `X-Content-Type-Options: nosniff` and `Referrer-Policy:
  no-referrer`; the `/v1` API behaves exactly as with `serve` (`--local-media` and
  `--no-remote-media` included).

## The cache from the command line and the libraries

```sh
oxinfer models list            # folders, size, last use, what loads each, the disk's free space
oxinfer models list --json
oxinfer models rm org/name     # asks first; --yes to skip; only folders inside the cache
```

In Rust: `oxinfer::model_cache::{list, entry_at, locate, remove, disk_space, to_json, touch}`,
`oxinfer::hf::plan` (what a download takes) and the server's `ServerOptions::web` (key `web=1`),
`Api::add_model`, `Api::unload`, and the status page's `Api::status` (the `/api/web/activity`
object), `Api::requests`, `Api::cancel`, `Api::clear_prompt_cache`, `Api::free_caches` (with or
without `web=1`). In C (`include/oxinfer.h`): `oxi_cache_list`,
`oxi_cache_remove`, `oxi_download_plan`, `oxi_server_status`, `oxi_server_cancel`,
`oxi_server_unload_model`, `oxi_server_clear_prompt_cache`, `oxi_server_free_caches`, and `web=1` in the options of `oxi_server_new` serves the
GUI and the management API from an embedding application (`update_check=0` there turns the
release check off; such a server never replaces an executable). `oxinfer::server::web::allow_self_update`
is what lets `oxinfer serve` and `oxinfer web` replace and restart themselves, from the GUI and
by themselves (`auto_update=0`: from the GUI only). The engine and the C API make no update
check of their own.

"Last used" is when oxinfer last loaded the model: each load writes the time into a small
`.oxinfer-last-used` file in the model's cache folder (not counted in its size).

## Building

The GUI is `web/` (Vue 3 + Vite). `npm run build:native` in `web/` writes it to
`src/server/webui/` with relative paths and without the wasm module; that folder is committed,
and `build.rs` embeds whatever it holds (`include_bytes!`), so building oxinfer needs no node.
Rebuild it after changing `web/src/` (`npm run build` still builds the GitHub Pages site into
`web/dist/`). Without the folder the binary serves the APIs only and says so at start.

After building the native bundle, run `npm run smoke:native` in `web/` with
Playwright available on `NODE_PATH` and Chromium installed. Set
`PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH` to select an existing executable. The
tests use local API fixtures for signed transfers, model requests, navigation
and authentication.

## Not done yet

- The video page and route were tested with a tiny random MiniMax-H3 release (the real one is
  141 GB of weights, not downloaded here): the pipeline's numerics are the library's, checked
  against the reference as docs/video.md says, but no real video was made through the server.
- No preview images while an image denoises (`partial_images` is accepted, none is sent): a
  preview costs a VAE decode per step; the pipelines report steps only.

