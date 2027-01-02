# Speech to text (Whisper)

OpenAI's Whisper checkpoints in the Hugging Face layout (`model_type: whisper`) transcribe or
translate audio of any length (`src/whisper/`): openai/whisper-{tiny, base, small, medium,
large-v3, large-v3-turbo}, the English-only `.en` models, and distil-whisper (the same network
with fewer decoder layers, e.g. distil-whisper/distil-large-v3). Sizes come from `config.json`
(80 mel bins, 128 for v3), special tokens and decoding defaults from `generation_config.json`.
The same commands and endpoints run NVIDIA's Nemotron 3.5 Transcribe, a speech LM, with the
differences listed in [Nemotron 3.5](nemotron.md#speech-to-text-nemotron-35-transcribe), and
Cohere Transcribe 2, with those listed in [Cohere Transcribe 2](cohere-transcribe.md#the-commands-and-endpoints).

```sh
./target/release/oxinfer --model openai/whisper-small --transcribe talk.mp3              # text
./target/release/oxinfer --model openai/whisper-large-v3-turbo --transcribe talk.mp3 --timestamps
./target/release/oxinfer --model openai/whisper-small --transcribe interview.m4a --language fr --translate
./target/release/oxinfer --model openai/whisper-small --transcribe talk.wav --format srt > talk.srt
./target/release/oxinfer --model openai/whisper-small --transcribe talk.wav --word-timestamps --json
./target/release/oxinfer --model openai/whisper-small --transcribe talk.wav --beam 5       # beam search
./target/release/oxinfer --model openai/whisper-small --transcribe a.mp3 --transcribe b.mp3 --transcribe c.wav  # a batch
```

| Flag | Meaning |
|---|---|
| `--transcribe FILE` | audio to transcribe: WAV, MP3, FLAC, AAC/M4A, Ogg Vorbis/Opus, MKV audio (oxideav), resampled to 16 kHz mono. Repeat it for several files: they are decoded together as a batch, with the result each file gets alone |
| `--batch N` | files decoded together at most (default 8); the others take the places of those that finish |
| `--language XX` | spoken language, as a code or a name (default: detected from the first 30 s) |
| `--translate` | translate to English text |
| `--timestamps` | timed segments (always on past 30 s) |
| `--word-timestamps` | also word-level times |
| `--format F` | `text` (default), `json`, `srt`, `vtt` (`--json` is `--format json`) |
| `--initial-prompt TEXT`, `--prefix TEXT` | context for the decoder (names, spelling, style); forced start of the transcript |
| `--fallback` | openai-whisper's temperature fallback: temperatures 0, 0.2, ..., 1.0 while a window's tokens compress better than 2.4 or average below -1 log-probability; a window with a no-speech probability over 0.6 and a low log-probability is skipped as silence |
| `--condition-on-prev` | feed each 30 s window the previous text |
| `--beam N` | beam search with N beams (openai-whisper's `beam_size`) at temperature 0; with `--fallback`, the higher temperatures sample |
| `--patience P` | beam search ends once `round(N * P)` hypotheses have ended (default 1) |
| `--length-penalty A` | rank the ended hypotheses by log-probability over `((5 + length) / 6)^A`, A from 0 to 1 (default: over the length) |
| `--best-of N` | at temperatures above 0 (`--temp T`, `--fallback`), sample N sequences and keep the best ranked |
| `--precision f32\|f16\|bf16` | weight storage (default bf16); `--quant q8\|q4` quantizes the decoder |

What runs, following transformers' `WhisperFeatureExtractor` and
`WhisperForConditionalGeneration.generate`:

- **Features**: 400-sample periodic Hann window, hop 160, reflect padding, power spectrum,
  Slaney mel filterbank, `log10`, clamp to `max - 8`, `(x + 4) / 4`. Clips up to 30 s are
  zero-padded to 30 s first; longer audio is featurized whole (the clamp sees all of it). The DFT
  (a mixed-radix FFT of 400) and the filterbank run in f64.
- **Encoder**: two convolutions (kernel 3, the second with stride 2) with GELU, sinusoidal
  positions, pre-LayerNorm transformer layers, all through the shared matmul (SIMD kernels, GPU
  backends for the big products; biases, GELU and residual adds run in the matmul's own jobs).
  On the CPU the self-attention over the 1500 positions is a kernel of its own (see "On the
  CPU" below). On Metal with matrix units (M5, A19) the whole encoder is one device pass per
  batch of windows (see "On Metal" below).
- **Decoder**: learned positions, causal self-attention over a KV cache, cross-attention over the
  window's encoder output (keys and values computed once per window, kept head-major and attended
  with the keys split across threads, in chunks of 256 positions whatever the thread count and
  the number of hypotheses: until December 19 the chunks went by both, and with them the last
  bits of a transcript's log-probabilities,
  [platforms](platforms.md#a-reply-that-went-by-the-thread-count)), the output projection tied
  to the token embedding. On
  Metal the decoder steps run on the device too, and greedy decoding chains several steps per
  submission.
- **Decoding**: greedy by default (`TranscribeOptions::temperatures` for sampling and fallback);
  language detection from the first-token distribution over the language tokens (`language` then
  holds the code and its probability); `suppress_tokens` and `begin_suppress_tokens`; the rules of
  `WhisperTimeStampLogitsProcessor` (no `<|notimestamps|>`, timestamps in pairs and increasing, a
  timestamp first, at most 1 s in, and a timestamp whenever all timestamps together outweigh every
  text token). Audio over 30 s is decoded in sequential 30 s windows, each moved to the last
  complete segment's end timestamp, as transformers' long-form generation does; `initial_prompt`
  becomes `<|startofprev|>` context; `condition_on_prev_tokens` feeds the last 223 tokens.
- **Beam search** (`beam_size`, `patience`, `length_penalty`; `src/whisper/decode.rs`), as
  openai-whisper's `BeamSearchDecoder` and `MaximumLikelihoodRanker`: every beam proposes its
  `beam_size + 1` most likely tokens after the logit rules above (applied per beam); the
  candidates are walked by decreasing cumulative log-probability until `beam_size` of them that
  go on are kept, those ending in `<|endoftext|>` met on the way are set aside, and the search
  ends once `round(beam_size * patience)` hypotheses have ended or after 224 tokens. The best is
  the one with the highest log-probability over its length (or over `((5 + length) / 6)^a` with
  a length penalty). Each beam has its own self-attention cache: a beam continued once hands its
  cache on, a beam continued several times is copied. Beam search runs at temperature 0; the
  fallback temperatures above it sample, `best_of` sequences each, ranked the same way.
- **Batches**: several inputs are transcribed together (`transcribe_batch`): the current 30 s
  window of each goes through the encoder in one pass (the windows stacked in every matmul, one
  GPU submission per product for all of them; attention per window) and every hypothesis of
  every input is one row of each decoder step (rows share the matmuls seven at a time; attention
  per row over its own caches). Inputs that need another temperature retry together, an input
  that ends leaves its place to the next. The windows of one input stay sequential, since each
  starts at the previous one's last timestamp. A row's values do not depend on the rows computed
  with it (the CPU kernels compute up to seven rows one at a time, and the encoder is stacked on
  a GPU only when the backend takes the same products for one window as for the stack), so each
  transcript is the one the input gets alone: same tokens, times and probabilities, bit for bit.
- **Word timestamps**: openai-whisper's alignment: the cross-attention of the checkpoint's
  `alignment_heads` over the text tokens, normalized and median-filtered, aligned to the audio
  frames by dynamic time warping, tokens grouped into words, punctuation merged. Against
  transformers' pipeline (`return_timestamps="word"`) on a 29 s LibriSpeech clip, the 60 shared
  words start within 16 ms of it on average.

In Rust, `oxinfer::whisper::Transcriber` does all of it (`examples/transcribe.rs`):

```rust
use oxinfer::whisper::{Transcriber, TranscriberOptions, TranscribeOptions};
let asr = Transcriber::load("openai/whisper-small", &TranscriberOptions::default())?;
let mut opts = TranscribeOptions::default();
opts.language = Some("fr".into());
opts.timestamps = true;
let pcm = Transcriber::load_audio(std::path::Path::new("talk.mp3"))?; // or your own 16 kHz samples
let t = asr.transcribe_with(&pcm, &opts, &mut |seg| {
    println!("[{:.2} -> {:.2}] {}", seg.start, seg.end, seg.text); // as each 30 s window finishes
    oxinfer::engine::Flow::Continue                               // Flow::Stop ends it there
})?;
println!("{} ({}, {:.1}x real time)", t.text, t.language, 1.0 / t.stats.rtf);
```

Beam search and batches are options and one more call:

```rust
opts.beam_size = Some(5);          // openai-whisper's beam_size; patience, length_penalty, best_of
opts.batch_size = 8;               // inputs decoded together
let clips: Vec<Vec<f32>> = load_clips();
let refs: Vec<&[f32]> = clips.iter().map(|c| &c[..]).collect();
let transcripts = asr.transcribe_batch(&refs, &opts)?;   // one Transcript per input, in order
// transcribe_batch_with(&refs, &opts, &mut |input, seg| ...) reports each segment with its input;
// transcribe_files(&paths, &opts) decodes the files first.
```

`asr.cancel_handle()` stops a transcription from another thread (it returns the finished
segments with `stopped` set); `transcribe_file` decodes a file first; `detect_language` returns
the language distribution. `TranscribeOptions` deserializes from JSON, which is how the C API
takes it: `oxi_transcriber_load`, `oxi_transcribe_file` / `oxi_transcribe_pcm` (any sample rate)
with a per-segment callback, `oxi_transcriber_cancel`, results as JSON (`include/oxinfer.h`);
`beam_size`, `patience`, `length_penalty` and `best_of` are keys of that JSON (the C API
transcribes one input per call). The server's `/v1/audio/transcriptions` takes the same four as
form fields, and several `file` parts in one request: they are transcribed as a batch and
answered with a JSON array of the per-file results, in order (`response_format` `json` or
`verbose_json`). With several `--transcribe` files the CLI prints each file's text under a
`== file ==` line (or a JSON array with a `file` key each), and writes subtitles next to each
input (`talk.mp3` gives `talk.srt`).

## Language detection and transcription controls

Use a multilingual Whisper checkpoint for language detection. For each
file, the detector scores the first 30 seconds and returns `language`,
`probability`, a ranked `languages` array and processing time in `seconds`.
Set `top_k` between 1 and 100 (default 5). Repeating `file` returns an
ordered array. Use `oxinfer_detect_language` in MCP or the language
detection action in the web UI.

```sh
curl -s localhost:8080/v1/audio/languages -F model=whisper -F file=@talk.wav -F top_k=3
curl -s localhost:8080/v1/audio/transcriptions -F model=whisper -F file=@talk.wav \
  -F 'temperatures=[0,0.2,0.4]' -F compression_ratio_threshold=2.4 \
  -F logprob_threshold=-1 -F no_speech_threshold=0.6 -F seed=42
```

For transcription and translation, supply up to ten `temperatures` in place
of a single `temperature`. The compression and log probability thresholds
control retries. Set `logprob_threshold` when using `no_speech_threshold`.
Use `prompt` for previous context, `prefix` to start the transcript,
`condition_on_prev_tokens` to carry text between windows, `suppress_blank`
and `suppress_tokens` to control suppression. An explicit `[]` clears
the model's default token list. `max_new_tokens` caps generation per window
(up to 448) and `batch_size` sets the batch limit (1–32, default 8).

**Agreement with transformers** (float32 `WhisperForConditionalGeneration` + `WhisperProcessor`,
torch 2.14, transformers 5.20; `tools/ref_whisper.py` on the samples oxinfer decoded; oxinfer with
`--precision f32 --device cpu`). Clips: LibriSpeech test samples (5.9 s; 29.4 s with timestamps),
25 s of French from a LibriVox recording (language detection), and the first 100 s of a LibriVox
reading of Woolf's *Kew Gardens* (long-form: four or five windows):

| Model | Clip | Log-mel max abs diff | Encoder max abs diff (rel L2) | First-step logits max abs diff | Greedy transcript |
|---|---|---|---|---|---|
| whisper-tiny | 5.9 s | 1.2e-5 | 5.4e-4 (6.7e-6) | 1.2e-4 | identical, 21 tokens |
| whisper-tiny | 29.4 s, timestamps | 1.6e-5 | 6.3e-3 (1.3e-5) | 9.3e-5 | identical, 99 tokens with timestamps, same 5 segment times |
| whisper-tiny | 25 s French | 3.1e-5 | 1.6e-3 (6.8e-6) | 1.5e-4 | identical, 77 tokens; `fr` detected |
| whisper-tiny | 100 s long-form | 3.0e-5 | 4.7e-3 (1.2e-5) | 1.2e-4 | identical, 348 tokens, same 21 segment times |
| whisper-small | 5.9 s | 1.2e-5 | 3.1e-3 (1.1e-5) | 3.3e-5 | identical, 22 tokens |
| whisper-small | 29.4 s, timestamps | 1.6e-5 | 2.4e-3 (5.8e-6) | 2.6e-5 | identical, 110 tokens, same 7 segment times |
| whisper-small | 25 s French | 3.1e-5 | 1.8e-3 (5.5e-6) | 3.0e-5 | identical; `fr` detected; translated: identical, 60 tokens |
| whisper-small | 100 s long-form | 3.0e-5 | 5.2e-3 (1.3e-5) | 2.7e-5 | identical, 285 tokens, same 15 segment times |
| whisper-large-v3-turbo | 100 s long-form | 2.7e-5 | 2.5e-2 (1.4e-4) | 2.5e-4 | identical, 300 tokens, same 16 segment times |
| whisper-large-v3-turbo | 25 s French | 3.2e-5 | 1.2e-2 (9.3e-5) | 5.8e-5 | identical, 29 tokens |
| distil-large-v3 | 100 s long-form | 2.7e-5 | 3.8e-2 (1.4e-4) | 7.2e-5 | identical, 350 tokens, same 21 segment times |
| whisper-base | 100 s long-form | 3.0e-5 | 2.9e-3 (7.2e-6) | 4.3e-5 | identical, 361 tokens, same 22 segment times |
| whisper-medium | 29.4 s, timestamps | 1.6e-5 | 4.7e-3 (8.7e-6) | 4.1e-5 | identical, 102 tokens, same 6 segment times |
| whisper-large-v3 | 25 s French | 3.2e-5 | 1.1e-3 (7.1e-6) | 2.7e-5 | identical, 25 tokens; `fr` detected |
| whisper-tiny.en | 100 s long-form | 3.0e-5 | 7.7e-5 (3.3e-6) | 7.7e-5 | identical, 354 tokens, same 24 segment times |

The options agree too (whisper-small): an initial prompt (88 tokens), `condition_on_prev_tokens`
over the 100 s clip (213 tokens, 11 segments), both together, and the fallback settings (no window
falls back on that clip). The log-mel difference is torch's own: its f32 STFT is off from an f64
evaluation of the same pipeline by up to 1.2e-5, where oxinfer's features are within 7e-8 (f32
rounding), so bit-identical features would mean reproducing torch's FFT rounding. Encoder
differences grow with depth (32 layers for large-v3-turbo) but stay at a relative 1e-4.

**Beam search against openai-whisper** (openai-whisper 20250625, torch 2.15 on the CPU, float32,
the `tiny` and `base` checkpoints; `tools/ref_whisper_beam.py`; oxinfer with `--precision f32
--device cpu` on the Hugging Face copies of the same weights, language given as English). Twelve
LibriSpeech clips of 5.9 to 29.4 s (hf-internal-testing/librispeech_asr_dummy), each decoded by
`whisper.decode` with the same options; the tokens compared include the timestamp tokens where
timestamps are on:

| Model | `beam_size` | `patience` | `length_penalty` | Timestamps | Clips with identical tokens | Max abs diff of the average log-probability |
|---|---|---|---|---|---|---|
| whisper-tiny | 5 | | | no | 12 of 12 (492 tokens) | 2.4e-4 |
| whisper-tiny | 5 | | | yes | 12 of 12 (527 tokens) | 2.3e-4 |
| whisper-tiny | 2 | | | no | 12 of 12 (497 tokens) | 2.4e-4 |
| whisper-tiny | 8 | 2 | | yes | 12 of 12 (524 tokens) | 2.4e-4 |
| whisper-tiny | 5 | | 1.0 | yes | 12 of 12 (527 tokens) | 2.3e-4 |
| whisper-tiny | 4 | 1.5 | 0.6 | no | 12 of 12 (493 tokens) | 2.4e-4 |
| whisper-base | 5 | | | no | 12 of 12 (493 tokens) | 2.2e-4 |
| whisper-base | 5 | | | yes | 12 of 12 (547 tokens) | 2.5e-4 |
| whisper-base | 3 | 2 | 0.8 | yes | 12 of 12 (548 tokens) | 2.5e-4 |

The no-speech probabilities are within 5e-7 of the reference. One 29.4 s clip ends its first
window on a timestamp pair at 21.72 s (whisper-tiny, with timestamps): `whisper.decode` stops there, oxinfer
decodes the rest in a second window, and the first window is what the table compares. Long-form,
against whisper's `transcribe()` with `beam_size=5`, `temperature=0` and
`condition_on_previous_text=False`, on two clips of 90.6 and 75.6 s made of those samples end to
end: the text tokens and the segment times are identical for both clips with both models (tiny:
503 text tokens, 16 and 12 segments; base: 496 text tokens, 15 and 12 segments). Only token-level
bookkeeping differs there: oxinfer keeps both timestamps of the pair that closes a window in the
segment's `tokens`, as transformers does, and openai-whisper keeps one. Not compared: sampled
output (`best_of`, the fallback temperatures), which depends on the random number generator.

**Batches against single inputs**. The same 14 inputs (the twelve clips and the two long ones,
19 to 21 windows in all) as one batch and each alone, comparing every segment's tokens, times,
average log-probability, compression ratio and no-speech probability, the words and the detected
language as printed in the JSON output: identical for all 14 with whisper-tiny greedy (bf16, CPU),
whisper-tiny with `--beam 5 --timestamps --batch 5` (bf16, CPU), whisper-base with `--beam 5
--best-of 3 --fallback` and word timestamps (f32, CPU), and whisper-small with `--beam 3` on CUDA
(bf16, RTX 5080: the encoder windows stacked on the GPU). The unit tests check the same on a tiny
random-weight model without downloaded weights (`src/whisper/batch_tests.rs`: batched encoder and
decoder steps bit for bit in f32, bf16, q8 and q4, whole transcripts with beam search, sampling,
fallback and word timestamps, and the beam search against a slow transcription of
openai-whisper's Python). On Metal: see "On Metal" below; not run on WebGPU.

With the default bf16 weights, transcripts stay close but are not always token-identical. On the
100 s clip, whisper-large-v3-turbo in bf16 on Metal gives the f32 transcript token for token;
whisper-small differs in one word of 206, because of the bf16 decoder (bf16 encoder with an f32
decoder, or f16 weights throughout, are token-identical). A q8 decoder: 0 or 1 word of 206 on
whisper-small, 1 of 210 on large-v3-turbo; q4 decoders drift (7 words of 210 on large-v3-turbo,
50 of 206 on whisper-small): not recommended for Whisper.

**Speed against whisper.cpp** (M5 Max, November 2026). The audio is LibriSpeech test-clean
chapter 672-122797 (Andersen's *The Fir Tree*, 77 utterances in order, 496.2 s, 1109 words of
reference transcript), transcribed long-form by both engines with the same settings: greedy, no
temperature fallback, no previous-text conditioning, language fixed to English, timestamps on
(oxinfer `--language en`; whisper.cpp `-l en -bs 1 -bo 1 -nf -mc 0`). oxinfer runs the Hugging
Face checkpoints in bf16, whisper.cpp master 092fa10 (Metal, flash attention on by default) its
ggml f16 files. Times are each engine's own (oxinfer's `total`: features, encoder, decoder;
whisper.cpp's `total time`, which also counts its 40-150 ms model load), the best of two runs
alternated between the engines, after a warm-up run; word error rate against the reference after
lowercasing and stripping punctuation (`mr` read as `mister`), the same normalizer for both.

On Metal:

| Model | oxinfer encoder / decoder | oxinfer total | whisper.cpp encoder / decoder | whisper.cpp total | Speedup | WER oxinfer / whisper.cpp |
|---|---|---|---|---|---|---|
| tiny | 0.06 / 0.58 s | **0.71 s** (703x real time) | 0.09 / 1.39 s | 1.62 s | 2.29x | 6.40% / 7.30% |
| base | 0.12 / 0.89 s | **1.07 s** (466x) | 0.16 / 1.96 s | 2.28 s | 2.13x | 3.70% / 4.33% |
| small | 0.27 / 1.94 s | **2.26 s** (219x) | 0.42 / 3.57 s | 4.22 s | 1.87x | 1.89% / 1.89% |
| large-v3-turbo | 1.38 / 1.36 s | **2.84 s** (175x) | 2.14 / 2.29 s | 4.89 s | 1.72x | 0.90% / 0.90% |
| medium | 0.82 / 4.58 s | **5.45 s** (91x) | 1.19 / 8.07 s | 9.71 s | 1.78x | 1.71% / 1.62% |
| large-v3 | 1.65 / 7.23 s | **8.98 s** (55x) | 2.62 / 10.72 s | 14.13 s | 1.57x | 1.17% / 1.08% |

(whisper.cpp's decoder column is its `decode`, `batchd` and `sample` times together: its token
choice runs on the CPU between steps.) Before the decoder's fused stages and skipped steps (see
below), the decoder took 0.67 / 1.05 / 2.32 / 1.60 / 5.60 / 8.89 s from tiny to large-v3, with
the same transcripts. Before the device sessions, oxinfer took 1.66 / 2.54 / 6.25
/ 10.30 s for tiny / base / small / large-v3-turbo on Metal (encoder 0.59 / 1.02 / 2.63 / 7.43 s,
CPU decoder 1.01 / 1.47 / 3.56 / 2.77 s, in a busier moment of the shared machine).

On the CPU (oxinfer `--device cpu`, 18 threads, decoder steps on 16; whisper.cpp `-ng -t 12`,
its fastest thread count here, with the Accelerate BLAS backend for the encoder):

| Model | oxinfer encoder / decoder | oxinfer total | whisper.cpp encoder / decoder | whisper.cpp total | Speedup |
|---|---|---|---|---|---|
| tiny | 0.48 / 0.64 s | **1.18 s** (421x) | 1.03 / 1.55 s | 2.67 s | 2.26x |
| base | 1.09 / 1.09 s | **2.24 s** (222x) | 2.09 / 2.10 s | 4.29 s | 1.92x |
| small | 3.80 / 3.03 s | **6.88 s** (72x) | 7.07 / 5.00 s | 12.24 s | 1.78x |
| large-v3-turbo | 22.5 / 2.31 s | **24.9 s** (20x) | 38.4 / 3.81 s | 42.6 s | 1.71x |
| medium | 12.6 / 8.24 s | **21.0 s** (24x) | 20.2 / 11.4 s | 31.9 s | 1.52x |
| large-v3 | 28.8 / 13.2 s | **42.2 s** (12x) | 45.9 / 22.0 s | 68.5 s | 1.62x |

**On the CPU** the encoder's self-attention (1500 queries against 1500 keys, 64-wide heads) has
a kernel of its own. With SME (Apple M4 and later; `kernels::sme::attention`) each task takes a
head and 32 queries: the scores of all the keys as 32 x 32 outer-product tiles in one streaming
session, laid out key by key so that they are already the panel the values' product takes, the
softmax of the 32 queries at once on the NEON units (maximum, exponentials and sums along the
keys), then the values times those weights on the SME tiles over all 1500 keys in one product.
Without SME, on aarch64, the NEON prompt-attention kernel of the language models
(`attn_prefill`) runs with every key visible to every query; elsewhere the blocked attention of
before. It replaced the blocked flash attention on the NEON GEMM micro-kernel (scores and
values 8 x 8 tiles over blocks of 64 keys, a scalar `exp` per score), which took a third of a
large-v3-turbo window: 445 -> 197 ms of a 1.34 s window (369 GFLOP of attention, 0.83 -> 1.9
TFLOP/s), one window 1.34 -> 1.09 s (`examples/whisper_enc_bench.rs`, alternated in one
process; the NEON prompt-attention kernel there: 1.34 s). The rest of a window is the GEMMs on
the SME tiles at 2.1-2.9 TFLOP/s (qkv 189 ms, output 76, fc1 244-283, fc2 330), the LayerNorms
(20 ms), the convolutions (10 ms) and, from the decoder's cross-attention keys and values, 15 ms
(large-v3-turbo's 4 decoder layers; 32 for large-v3). The encoder output moves by up to 1.3e-3
(the softmax's exponentials are the vectorized ones, the sums in another order), within the
2.5e-2 it already differs from transformers by; the transcripts of the table are the same,
word for word and timestamp for timestamp, for all six models. Before (same session, alternated
with these runs): encoder 0.67 / 1.47 / 4.78 / 28.8 / 15.3 / 35.4 s from tiny to large-v3, total
1.37 / 2.63 / 7.90 / 31.4 / 23.4 / 48.9 s.

Measured and left for these shapes (1500 tokens; M5 Max, 18 threads): splitting the SME GEMMs'
jobs along the tokens as well (2 to 16 jobs a thread, in row-major or token-major order), 64 to
256 rows a job, 0.5 to 4 MB of weight panels a job, and the NEON f32 GEMM taking a share of the
row blocks beside the SME units (the same bits, but 4-6 tasks on SME and the rest on NEON were
slower at every share, as NEON and SME share the clusters' caches): all within the noise or
slower. The f16 / bf16 outer products (`FMOPA` widening, `BFMOPA`) run at the f32 rate in
FLOP/s here (2.2 TFLOP/s on one thread, 3.3-4 on all), so lower-precision activations would not
pay.

The CPU decoder's matmuls run their bias, GELU and residual add inside the matmul's own pool
jobs, on each block of rows as it is done (the same operations, so the same transcripts), its
one-token matvecs take blocks that shrink as the work runs out, and a step runs on the decode
threads (16 of 18): a large-v3 layer's six matmuls went from 207 to 180 us a token (222 to 255
GB/s of bf16 weights), the output projection from 509 to 457 us (261 to 291 GB/s). Before
(same transcripts, the earlier session of the table), the decoder took 0.65 / 1.15 / 3.34 / 2.43
/ 9.28 / 14.7 s from tiny to large-v3; the encoder is unchanged (large-v3-turbo's moved with the
load of the shared machine: 27.0 s then). Beam search (`--beam 5`, five rows a step, three- and
four-token tiles: see [Performance](performance.md)) on a 60 s clip with large-v3: decoder
4.23-4.33 -> 3.63-3.65 s.

The CPU and Metal transcripts are the same from small up (tiny and base differ by 3 and 1 of the
1109 words; the CPU's tiny scores 6.40% as well). The word error rates match whisper.cpp's within
a word from small up and are lower on tiny and base (whisper.cpp reads f16 weights, oxinfer
bf16, and oxinfer seeks from the last timestamp as transformers does: 19 windows on this clip, 20
with base and large-v3-turbo, 22 with large-v3; whisper.cpp 19 to 23).

**On x86-64** (Threadripper 9970X, December 2026; `--device cpu --threads 16`, bf16, greedy,
`--language en`; a 116.7 s WAV of synthesized speech at 24 kHz; each line two runs alternated
with the build before, under the benchmark lock on a machine shared with other builds):

| | reading the file (`decoded in`) | features, encoder, decoder (`total`) |
|---|---|---|
| tiny, before | 1.73 / 1.74 s | 0.83 / 0.82 s (140x / 142x real time) |
| tiny | 0.01 / 0.01 s | 0.78 / 0.81 s (149x / 144x) |
| base, before | 1.72 / 1.79 s | 1.52 / 1.54 s (77x / 76x) |
| base | 0.01 / 0.01 s | 1.53 / 1.51 s (76x / 77x) |
| small, before | 1.70 / 1.73 s | 5.32 / 5.19 s (22x) |
| small | 0.01 / 0.02 s | 4.95 / 5.82 s (24x / 20x) |

The transcripts are the same, byte for byte, for the three models. Two things changed:

- The resampler every file, upload and recording goes through on its way to 16 kHz
  (`audio::resample`: a Hann-windowed sinc of 65 taps) computed a sine and a cosine in f64 for
  every tap of every output sample, on one thread: 1.77 s for two minutes of 24 kHz audio, twice
  what whisper-tiny then needs to transcribe them. An output's kernel depends only on its index
  modulo the reduced output rate (2 phases from 24 kHz, 160 from 44.1 kHz, 1 from 48 kHz), so
  the normalized kernels are tabulated once and the outputs are dot products over the pool:
  0.8 / 1.3 / 1.3 ms for 120 s from 24 / 44.1 / 48 kHz on 32 threads (`cargo test --profile ci
  --lib resample_speed -- --ignored --nocapture`), the samples identical from 24 and 48 kHz and
  within 6e-8 (176 dB) from 44.1 kHz. The two ends of a clip, where taps are cut, and rate
  pairs with more than 4096 phases keep the formula.
- The encoder's self-attention is the blocked attention of `sd::ops` on this architecture
  (a task per head and 32 queries, the scores and the weighted values as GEMM tiles over
  blocks of 64 keys, an online softmax). With AVX-512 its two products now take 16 rows by 16
  queries a step (`gemm_tiles_avx512`, whose sums are those of the 8 x 8 tiles: the same bits,
  for every model that calls this attention), and for the audio models the softmax's
  exponentials are computed 16 at a time (`sd::ops::attention_fast`: `fast_exp`, relative
  error about 1e-7) instead of one libm call per score. A whisper-small window
  (`whisper_enc_bench openai/whisper-small clip.wav 6 0 1 --threads 16`, best / median of
  six): 422.5 / 434.5 ms before, 404.1 / 411.3 ms, and 419.6 / 434.2 ms in the same build
  with libm's exponentials (kernel `1`); the attention phase 134 -> 102 ms a window over those
  twelve runs. The encoder output moves by up to 1.0e-3 with the exponentials.

Of whisper-small's 5 s here the encoder is 2.0 to 2.5 s (5 windows) and the decoder 2.9 to 3.3
s (560 tokens, 5.1 to 5.8 ms a token: bf16 weights read once per token). whisper.cpp was not
measured on this machine.

**On Metal** (GPUs with matrix units: M5, A19; `crate::gpu::whisper`, `src/metal_whisper.rs`):

- The encoder is one device pass per batch of up to 8 windows: the convolutions as GEMMs over
  unfolded rows, LayerNorms, biases, exact GELU and residual adds in row kernels that write the
  next GEMM's half-precision input, the matrix-unit GEMMs, a fused 64-wide attention on the
  matrix units (`wh_flash64`, its running maximum moved lazily as in `flash_attn128_mma`). The
  same pass makes every decoder layer's cross-attention keys and values and keeps them on the
  device (half precision); the host copy of the encoder output is read only for word
  timestamps. A large-v3-turbo window takes about 76 ms of GPU time (whisper.cpp: 101-107 ms).
- A decoder step is eleven dependent GPU stages per layer, each as short as it can be: a
  LayerNorm kernel (one threadgroup a row), few-row matvecs of the decoder's weights (bf16, q8
  or q4; two output rows a threadgroup, each lane's weight chunks loaded before it reads the
  input) whose epilogue adds the residual and the bias or applies the bias and the exact GELU,
  self-attention over a per-sequence device cache (the attention kernel stores the row's new key
  and value itself), cross-attention over the window's keys and values in chunks of 128
  positions that the last of a head's chunks to finish merges (no stage of its own), the logits
  of the rows asked for.
- Greedy decoding (temperature 0, one sequence per window) chains 8 steps per submission, one
  command buffer per step committed as soon as it is encoded (the GPU runs a step while the next
  ones are encoded): the token choice runs on the GPU after each step (`whc_select`: the
  suppressed tokens, the timestamp rules of `process`, the argmax and its log-probability) and
  the next step's input is gathered from the chosen token there, so a step costs no round trip
  to the host. The steps after the first dispatch indirectly, with sizes that a gate kernel at
  the start of the step zeroes once every row of the chain has chosen the end token: the steps
  past the end of a window cost a few microseconds instead of a whole step. Beam search and
  sampling choose on the host, one step per submission.
- Batches stay exact: every window and every row gets the bits it gets alone (each kernel
  computes a row from that row alone, a window's attention from its own rows). Checked on three
  inputs (90 s, 5 s, 45 s) with whisper-base (bf16, Metal), greedy, `--beam 5`, and `--fallback
  --best-of 3 --word-timestamps`: each file's JSON is the one it gets alone; the unit tests check
  the sessions on a random model (`metal_*` in `src/whisper/batch_tests.rs`).

Without matrix units, with f32 / f16 weights, or with `gpu_exact` set, the per-operation path
runs instead: the encoder's big matmuls go to the GPU (Metal, CUDA, WebGPU) and the rest to the
CPU, and decoding is one token at a time on the CPU (one row per beam and per input of a batch),
where the bf16 / q8 / q4 kernels of the language models apply. Without a GPU (iOS and Android
builds without one, `--device cpu`), everything runs on the SIMD CPU kernels.

Not supported: batching the windows of one long file (they are sequential: each starts at the
previous one's last timestamp), transformers' own beam search (`num_beams`, a different
algorithm from openai-whisper's, which is the one implemented),
voice activity detection or speaker diarization, openai-whisper's word-timing heuristics
(the punctuation merge is there, not the long-word truncation) and `hallucination_silence_threshold`;
the compression ratio of the fallback is computed with a built-in DEFLATE size estimate (greedy
LZ77, fixed Huffman codes) instead of zlib, as no deflate implementation is in the dependency tree.
