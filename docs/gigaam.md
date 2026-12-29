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
curl -s localhost:8080/v1/audio/transcriptions -F model=gigaam -F file=@talk.wav -F response_format=verbose_json
```

## The models and how to name them

`org/name@revision` fetches a branch of a Hugging Face repository (into its own cache folder,
`org--name@revision`; listed on huggingface.co only, the mirror carrying main branches);
`gigaam:NAME` fetches one of the reference's checkpoints from Sber's CDN
(`https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM/NAME.ckpt`, with its tokenizer) into
`<cache>/gigaam--NAME/`, with a `config.json` pointing at it. A local folder of either kind works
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

SSL and emotion models take `--audio FILE` (repeatable): the emotion probabilities as text (JSON
with `--json`), or one JSON line per file with the embeddings (`frames`, `dim`, `frame_secs`,
`embeddings`). In Rust, `oxinfer::gigaam::GigaAm` (`load`, `transcribe`, `transcribe_longform`,
`embed`, `emotions`) and `oxinfer::gigaam::vad::Vad`; `Transcriber::gigaam()` gives the loaded
model behind a `whisper::Transcriber`.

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

## Not here

The reference's batched long-form inference (and so a VAD long-form of the Zapformer models in one batch) (segments are transcribed one by one; the
reference's batch-of-16 results were the same here), streaming Conformers
(`use_causal_conv_chunking`), fine-tuning, ONNX export. Community repacks (GGUF, ONNX, MLX, Core
ML conversions) are not read: use the original checkpoints.
