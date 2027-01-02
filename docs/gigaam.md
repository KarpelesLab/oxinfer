# GigaAM (Sber's speech models)

Sber's GigaAM family (MIT, code and weights; [salute-developers/GigaAM](https://github.com/salute-developers/GigaAM),
ported from its `gigaam/` package at commit 323ca69, `src/gigaam/`): Conformer and Zapformer
encoders over 64-bin log-mel features with CTC or RNN-T heads, for Russian speech recognition
(v1 to v4), multilingual recognition, emotion recognition, self-supervised embeddings and voice
activity detection.

```sh
./target/release/oxinfer -m ai-sage/GigaAM-v3@e2e_rnnt --transcribe talk.wav        # punctuated, normalized
./target/release/oxinfer -m ai-sage/GigaAM-v3@ctc --transcribe talk.wav --word-timestamps --json
./target/release/oxinfer -m ai-sage/GigaAM-Multilingual@large_ctc --transcribe talk.wav
./target/release/oxinfer -m gigaam:v2_rnnt --transcribe long.mp3 --timestamps        # Sber's CDN; VAD past 30 s
./target/release/oxinfer -m gigaam:emo --audio talk.wav                              # emotion probabilities
./target/release/oxinfer -m ai-sage/GigaAM-v3@ssl --audio talk.wav                   # embeddings (JSON)
./target/release/oxinfer -m handy-computer/gigaam-v3-e2e-rnnt-gguf:Q8_0 --transcribe talk.wav   # a GGUF conversion
curl -s localhost:8080/v1/audio/transcriptions -F model=gigaam -F file=@talk.wav -F response_format=verbose_json
curl -s localhost:8080/v1/audio/transcriptions -F model=gigaam-emo -F file=@talk.wav  # {"text": "neutral", "emotions": {...}}
```

## The models and how to name them

`org/name@revision` fetches a branch of a Hugging Face repository (into its own cache folder,
`org--name@revision`; listed on huggingface.co only, the mirror carrying main branches);
`gigaam:NAME` fetches one of the reference's checkpoints from Sber's CDN
(`https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM/NAME.ckpt`, with its tokenizer) into
`<cache>/gigaam--NAME/`, with a `config.json` pointing at it. A checkpoint is checked against
the MD5 the reference lists for it (`_MODEL_HASHES`): a download that does not match is fetched
again and refused when it does not match twice, and a cached one that does not match (read once,
then recorded as verified) is fetched again. A local folder of either kind works
as is.

| Model | Name | Encoder | Head | Output |
|---|---|---|---|---|
| v1 | `gigaam:v1_ctc`, `gigaam:v1_rnnt` (SentencePiece), `gigaam:v1_ssl`, `gigaam:emo` | Conformer 240M: conv2d subsampling, relative positions, batch norm | CTC / RNN-T | lower-case Russian |
| v2 | `gigaam:v2_ctc`, `gigaam:v2_rnnt`, `gigaam:v2_ssl` | Conformer: conv2d, rotary, batch norm | CTC / RNN-T (characters) | lower-case Russian |
| v3 | `ai-sage/GigaAM-v3@ctc`, `@rnnt`, `@e2e_ctc`, `@e2e_rnnt` (main), `@ssl` (also `gigaam:v3_*`) | Conformer: conv1d, rotary, layer norm | CTC / RNN-T; e2e with SentencePiece | e2e: punctuated, normalized |
| multilingual | `ai-sage/GigaAM-Multilingual@ctc`, `@large_ctc`, `@ssl`, `@large_ssl` (also `gigaam:multilingual_*`) | Conformer 220M (16 x 768) / 600M (24 x 1024) | charwise CTC | 70+ languages |
| v4 | `ai-sage/GigaAM-v4` (main: RNN-T, `@ctc`, `@ssl`) | Zapformer | dual e2e (SentencePiece) / raw heads | Russian and English; streaming |
| multilingual v2 | `ai-sage/GigaAM-Multilingual-v2` (main: RNN-T, `@ssl`) | Zapformer with language FiLM and late fusion | dual e2e / raw heads | 21 languages; `--language` tags; streaming |
| VAD | `vad.safetensors` of `ai-sage/GigaAM-v4` (`gigaam:vad` on the CDN) | Conformer 5 x 128 | one class | speech probability every 40 ms |

### Community conversions (GGUF)

The GGUF files of the two C++ runtimes that convert GigaAM are read as the checkpoints they were
made from (`src/gigaam/gguf.rs`); `org/name:QUANT` picks a file of a repository (the file whose
name ends in `QUANT.gguf`), a path to a `.gguf` file works too. Block-quantized tensors (Q8_0,
Q4_K, Q5_K, Q6_K) are dequantized to float32 at load: a quantized file takes the memory of the
float32 model and gives the transcripts of its rounded weights.

| Writer | Repositories | What is in the file |
|---|---|---|
| [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) (`general.architecture = gigaam`) | `handy-computer/gigaam-v3-{e2e-rnnt,e2e-ctc,rnnt,ctc}-gguf`, `handy-computer/gigaam-v4-e2e-rnnt-gguf`, `handy-computer/gigaam-multilingual-v2-e2e-rnnt-gguf` (F32, F16, Q8_0, Q6_K, Q5_K_M, Q4_K_M); `alesha-pro/GigaAM-Dev-GGUF` (a fine-tune of v4's prediction network and joint, Q8_0), `egorsok/gigaam-multilingual-v2-ruen-e2e-rnnt-gguf` (multilingual v2 whose `ru` row is the reference's `ru-en` mix) | its own tensor names, the configuration as `stt.*` metadata, the vocabulary as `tokenizer.ggml.*`; one head (the e2e one of v4 and multilingual v2). Read another way than the reference keeps them: the mel filter bank (transposed), the LSTM's biases (summed), the Zapformer's stack projections (stored scaled, F16 in the F16 files: the one lossy step of those files), its input / residual scales and output norm (metadata), multilingual v2's late fusion matrix (split in two), the rotary tables (left out, recomputed exactly as stored) |
| [audio.cpp](https://github.com/0xShug0/audio.cpp) (`audiocpp`, family `gigaam_asr`) | `amx-community/GigaAM-v4-GGUF` (`:rnnt-f16`, `:rnnt-q8_0`, `:ctc-f16`, `:ctc-q8_0`), the GigaAM folder of `audio-cpp/audio.cpp-gguf` | the checkpoint's own names (`audiocpp.tensor_names`), its `config.json` and SentencePiece models embedded: both heads of v4 |

Not read: istupakov's ONNX exports (`istupakov/gigaam-v3-onnx`, `gigaam-v2-onnx`, for onnx-asr):
a graph, not a checkpoint. Their linear layers' weights are anonymous transposed constants
(`onnx::MatMul_26`) known only through the names of the nodes that use them, the LSTM's gates
are in ONNX's order, the `int8` files are dynamically quantized (`MatMulInteger`), and the
weights are those of `ai-sage/GigaAM-v3` / the CDN's v2 checkpoints anyway (a folder of them says
so when given). The MLX and Core ML conversions are for Apple's runtimes and are not read either
(the same weights again).

## What runs

Everything in float32 on the CPU, as the reference does there:

- **Features** (`preprocess.py`): torchaudio's `MelSpectrogram` (periodic Hann window, power 2,
  HTK mel scale, no filter normalization), `ln(clamp(x, 1e-9, 1e9))`; v1 / v2 a centered
  400-sample window (reflection padding), v3 and later 320 samples not centered; every 160
  samples. The checkpoint's own window and filter bank are used.
- **Conformer** (`encoder.py`): the striding subsampling (two stride-2 convolutions with ReLU,
  over time with the mel bins as channels, or over time and frequency then a linear map), then
  macaron blocks: half a SiLU feed-forward, self-attention (rotary positions applied to the
  normalized input before the projections, or after them; or Transformer-XL relative positions
  with their two biases), the convolution module (pointwise, GLU, depthwise, batch norm from the
  running statistics or a layer norm, SiLU, pointwise), the other half feed-forward, a LayerNorm.
- **Heads and decoding** (`decoder.py`, `decoding.py`): CTC greedy (best class per frame, blanks
  and repeats dropped); RNN-T greedy (LSTM prediction network, joint `relu(enc + pred)`, at most
  `max_symbols_per_step` labels per frame, 10 by default); character or SentencePiece decoding.
- **Word timestamps** (`timestamps_utils.py`): tokens grouped into words at `▁` pieces or space
  characters, each word from its first token's encoder frame to one past its last, the frame
  being `samples / 16000 / frames` seconds.
- **Long recordings** (`vad_utils.py`): past 30 s (the reference's `transcribe` limit) the GigaAM
  VAD (fetched from `ai-sage/GigaAM-v4` on first use) gives speech probabilities on independent
  10 s windows; hysteresis (0.5 / 0.35), pieces longer than the limit cut at their least likely
  step, pieces closer than 0.7 s merged and padded by 0.2 s, groups past 30 s split at their
  longest pauses; each segment is transcribed on its own and is one segment of the transcript.
- **Zapformer** (v4, multilingual v2; `src/gigaam/zapformer.rs`, `language.rs`, `stream.rs`):
  a causal convolutional frontend and three stacks of Zapformer layers at their own widths and
  frame rates; full context, or chunks of 4 / 8 / 16 encoder frames (160 / 320 / 640 ms of
  future context) that see 32 frames back. Multilingual v2 mixes its language embeddings by a
  tag (`ru`, `ru-en`, `auto` by default) into a FiLM of every fourth layer and a late fusion of
  the output. Both heads read the same encoder output; the e2e one is the default
  (`--transcript-mode raw` for the other).
- **Streaming** (`streaming.py`): `GigaAm::stream(future_context_ms, language, head)` takes
  audio in pieces of any size and returns each head's new text (the reference's
  `transcribe_partial` / `flush`); the server's `stream=true`.
- **Emotions** (`GigaAMEmo`): the encoder output averaged over time, a linear layer, softmax over
  angry / sad / neutral / positive.
- **Embeddings** (SSL models): the encoder output, one row per 40 ms frame.

## The commands and endpoints

Speech recognition models take the [Whisper](whisper.md#speech-to-text-whisper) command line
and server route, with these differences:

| | |
|---|---|
| `--word-timestamps` | the reference's word grouping (probability 1.0) |
| `--timestamps`, `--format srt\|vtt`, `verbose_json` | one segment up to 30 s, else one per VAD segment |
| `--transcript-mode e2e\|raw` | the head of a dual-head model (v4, multilingual v2; e2e by default) |
| `--language` | multilingual v2's language tag (`ru`, `en`, `ru-en`, ...; `auto` by default); ignored by the other models |
| `stream=true` (server) | `transcript.text.delta` events then `transcript.text.done`: a Zapformer model streams (`future_context_ms` 160, 320 or 640; 160 by default) on 100 ms pieces; the Conformers send a delta per segment |
| `--translate`, `--initial-prompt`, `--prefix`, `--beam`, `--best-of`, `--temp`, `--condition-on-prev` | refused: CTC and RNN-T decode greedily from the audio alone |

The server also handles two other tasks through the transcription loader.

- **Embeddings** of an SSL encoder at `POST /v1/embeddings`, the audio as the chat messages give
  it: `{"model": "gigaam-ssl", "input": [{"type": "input_audio", "input_audio": {"data": BASE64,
  "format": "wav"}}, ...]}`. One `dim`-wide vector per input, the encoder output averaged over
  its 40 ms frames (`pooling: "mean"`, the default, as the emotion head pools it), or the frames
  themselves (`pooling: "none"`: `embedding` is a list of vectors; with `encoding_format:
  base64` their float32 values row after row). Each item has `frames` and `frame_secs`; `usage`
  counts frames. (Any model of the line gives its encoder output there, the ASR ones too.)
- **Emotions** of `gigaam:emo` at `POST /v1/audio/transcriptions`: `text` is the most likely
  emotion and `emotions` the probability of each (`angry`, `sad`, `neutral`, `positive`);
  `verbose_json` adds `task: "classify"` and `duration`, `text` gives the label alone; several
  files give an array.

SSL and emotion models take `--audio FILE` (repeatable): the emotion probabilities as text (JSON
with `--json`), or one JSON line per file with the embeddings (`frames`, `dim`, `frame_secs`,
`embeddings`). In Rust, `oxinfer::gigaam::GigaAm` (`load`, `transcribe`, `transcribe_longform`,
`embed`, `emotions`) and `oxinfer::gigaam::vad::Vad`; `Transcriber::gigaam()` gives the loaded
model behind a `whisper::Transcriber`.

## Speech regions and clips

Use `gigaam:vad` to find speech without loading a recognizer. The detector
runs on the CPU and the download is about 5.4 MB. The web UI has a
[review timeline](web.md#finding-speech) under **Audio → Speech regions**.
In MCP, filter by `voice-activity-detection` and call `oxinfer_detect_speech`.

To cut a recording into short clips on a local server, run
`oxinfer serve --model gigaam:vad --model openai/whisper-tiny` and send

```sh
curl -fsS http://127.0.0.1:8080/v1/audio/segments \
  -F model=gigaam:vad -F file=@meeting.wav -F mode=chunks \
  -F clips=true -F file_mode=reference > regions.json

clip=$(jq -er '.segments[0].file_id' regions.json) &&
  curl -fsS http://127.0.0.1:8080/v1/audio/transcriptions \
    -F model=openai/whisper-tiny -F file_id="$clip"
```

The detector takes up to one hour of audio at 4–384 kHz, subject to
server upload limits. For JSON requests set `file` to base64, a data URL
or a ready temporary file ID. Use the same API key for both calls.
With [background jobs](server.md) add `async:true` and optionally
`callback_url`. The completed job contains the same result with file
references. The caller can also submit a list of clips for transcription.

| Field | Default | Effect |
|---|---|---|
| `mode` | `speech` | Speech intervals. Use `chunks` to merge, pad and split them for transcription |
| `threshold` | 0.5 | Start a region at this probability or higher (0–1) |
| `neg_threshold` | `threshold` minus 0.15, at least zero | End below this probability (0 through `threshold`) |
| `min_speech_duration`, `min_silence_duration` | 0.1 each | Minimum speech and gap in seconds (0–60) |
| `merge_gap`, `pad` | 0.7, 0.2 | Join nearby regions and extend the edges in chunks mode (0–10 seconds) |
| `max_duration` | 30 | Chunk length limit in seconds (1–300). Allow 0.5 seconds beyond both `merge_gap` and twice `pad` |
| `probabilities` | false | Include the per-frame probability array |
| `clips` | false | Include mono 16 kHz PCM16 WAVs as `b64_json`, or `file_id` and `download_url` in reference mode |

`segments` contains each region's `start` and `end` in seconds from the
start of the submitted audio. An empty list means no regions matched.
`duration` is the input length, `seconds` is elapsed processing time and
`step_seconds` is the time between probabilities. In reference mode an
array over 128 KiB moves to `probabilities_file` as a JSON file.

The first page starts at `offset:0` and includes up to 4,096 of the
`total` regions. Use `next_offset` for the next page. With `clips:true`,
`clip_limit` selects 1–32 clips (default 32) from `clip_offset`, an
absolute zero-based index within that page. It defaults to `offset`.
Use `next_clip_offset` to continue. At a page boundary advance both
offsets. A null next offset marks the end. Each call reruns detection.

## Agreement

Against the reference package (CPU, float32) on the same audio: `example.wav` (11.3 s, Russian),
a 14.5 s English clip and `long_example.wav` (71.2 s, through the VAD), with
`tools/gigaam_ref.py` and `gigaam::tests::real_checkpoints`:

| Model | Transcripts | Word times | Long-form segments | Encoder max abs | Head max abs |
|---|---|---|---|---|---|
| v3 `e2e_ctc`, `e2e_rnnt`, `ctc`, `rnnt` | 8/8 identical | identical | 16/16 identical | 1.4e-6 - 3.7e-6 | CTC log-probs 2.7e-5 |
| v3 `ssl` | | | | 8.7e-7 | |
| v1 `ctc`, `rnnt`; v2 `ctc`, `rnnt` | 8/8 identical | identical | 16/16 identical | 3.4e-6 - 2.7e-5 | CTC log-probs 2.3e-5 |
| v1 `ssl`, v2 `ssl` | | | | 5.3e-5 / 8.1e-6 | |
| `emo` | | | | 6.2e-6 | probabilities 1.8e-7 |
| multilingual `ctc` | 2/2 identical | identical | 4/4 identical | 4.1e-6 | log-probs 1.8e-5 |
| multilingual `large_ctc` | 2/2 identical | identical | 4/4 identical | 4.1e-6 | log-probs 2.0e-5 |
| multilingual `ssl`, `large_ssl` | | | | 5.5e-6 / 6.1e-6 | |
| VAD | | | the same boundaries (3/3 files) | | probabilities 1.1e-6 |

The Zapformer models on `example.wav` against the reference's transcripts (`tools/gigaam_zapformer_ref.py`, `gigaam::tests::zapformer_real`): v4 RNN-T, v4 CTC, multilingual v2 (tags `auto` and `ru-kk`): the same e2e and raw transcripts in full context and at 160 / 320 / 640 ms chunks, and the same streamed pieces (114 pushes of 100 ms and the flush) at every context.

The GGUF conversions against their original checkpoints (`gigaam::tests::gguf_conversions`:
encoder outputs and transcripts, here both full context, `example.wav` and `long_example.wav` in
one pass; the Zapformers also streamed at 160 ms). Word differences are word-level edit
distances against the original's transcript (punctuation and case count):

| File | Encoder max abs (of ~2.5-6.6) | 11.3 s | 71.2 s | Streamed 160 ms |
|---|---|---|---|---|
| handy v3 `e2e-rnnt`, `e2e-ctc`, `rnnt`, `ctc` F32 | 0 | same | same | |
| handy v3 `e2e-rnnt` Q8_0 | 6.6e-2 | same | 1 of 124 words (a comma) | |
| handy v3 `e2e-rnnt` Q4_K_M | 0.72 | 4 of 26 (case) | 10 of 124 | |
| handy v3 `e2e-ctc` Q4_K_M | 1.5 | same | 11 of 124 | |
| handy v3 `rnnt` Q8_0, `ctc` Q8_0 | 3.1e-2 / 0.31 | same | same | |
| handy v4 `e2e-rnnt` F16 | 2.3e-3 | same | same | same |
| handy v4 `e2e-rnnt` Q8_0 | 0.12 | same | same | differs on the 71.2 s file |
| handy v4 `e2e-rnnt` Q4_K_M | 1.2 | 1 of 26 | 13 of 124 | |
| `alesha-pro/GigaAM-Dev` Q8_0 (a fine-tune) | 0.12 (the encoder is v4's Q8_0) | same | 4 of 124 | |
| amx v4 `rnnt-f16`, `ctc-f16` (both heads) | 0 | same | same | same |
| amx v4 `rnnt-q8_0` | 0.12 | same | same | differs on the 71.2 s file |
| amx v4 `ctc-q8_0` | 3.1 | same | 1 of 124 | |
| handy multilingual v2 F16 (`auto`, `ru`) | 8.8e-3 | same | same | same |
| handy multilingual v2 Q4_K_M | 2.5 | 3 of 26 | 8 of 124 | |
| egorsok `ru` vs the original's `ru-en` (F16) | 7.1e-3 | same | same | same |

The F32 and F16 files that keep the checkpoint's float16 weights as they are (transcribe.cpp's
F32, audio.cpp's F16) give the original's encoder output bit for bit; transcribe.cpp's F16 files
store the Zapformer's scaled projections rounded to float16 (the 2.3e-3 / 8.8e-3), with the same
transcripts. The rotary tables those files leave out are recomputed equal to the stored ones (all
10000 positions of both widths, `rope_tables_match_the_checkpoints`).

The tiny random checkpoints of `tests/data/gigaam_tiny_*` (`tools/gigaam_tiny.py`, every
encoder variant: rotary before / after the projections, relative positions, conv1d / conv2d,
batch / layer norm; CTC, RNN-T, SSL, the VAD) match within 3.3e-5 (features) and 4.2e-7 (encoder),
with the same tokens and frames.

## Speed

On the CPU (DGX Spark, GB10: 20 Arm cores), whole recordings in one pass, load excluded:

| Model | 11.3 s | 14.5 s | 71.2 s (VAD, 4 segments) |
|---|---|---|---|
| v3 (any head), multilingual 220M | RTF 0.015 | 0.015 | 0.04 |
| v2 | 0.023 | 0.022 | 0.056 |
| v1 (relative positions) | 0.029 | 0.029 | 0.08 - 0.13 |
| multilingual 600M | 0.038 | 0.038 | 0.09 |
| v4 (full context) | 0.017 | | |
| v4 streamed at 160 / 320 / 640 ms | 0.10 / 0.057 / 0.036 | | |
| multilingual v2 (full context; streamed at 160 ms) | 0.042; 0.29 | | |
| VAD alone | 0.0025 | 0.0015 | 0.0013 |

Every model runs faster than real time on the CPU (3x for multilingual v2 streamed at 160 ms, 7x to 65x otherwise): there is no GPU path.

Batching the long-form segments through the encoder (the reference's `batch_size`) is not done
here: it cannot save much. On `long_example.wav` (4 VAD segments, 70.3 s of speech; mizuki,
Threadripper 9970X, busy, `gigaam::tests::longform_batch_probe`, medians of 5) the segments
encoded one by one take 0.98 - 1.02 s (v3), 0.92 - 0.97 s (v4), 2.29 - 2.37 s (multilingual v2),
and the same audio as one sequence (the most a batch could share, with more attention work)
0.99 - 1.05 s, 0.75 - 0.85 s and 2.20 - 2.46 s: nothing for the Conformers and multilingual v2, at
most some 15 % of v4's encoder time, for a padded and masked batch path whose transcripts would
have to be shown equal to these. The VAD takes 0.06 s of it.

## Not here

Streaming Conformers (`use_causal_conv_chunking`): no released checkpoint sets it (none of the 22
CDN checkpoints' configurations, nor the `ai-sage` repositories' `config.json`; the reference
uses it in its tests and its fine-tuning only), so it is refused rather than supported. Also not
here: fine-tuning, ONNX export, the ONNX / MLX / Core ML conversions (above).
