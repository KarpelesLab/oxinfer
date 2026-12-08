# Speech to text (Cohere Transcribe 2)

Cohere's CohereLabs/cohere-transcribe-2.0 (`model_type: cohere_asr_v2`, Apache 2.0) is a 2B
encoder-decoder for 14 languages (ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh) with
word timestamps, language detection and verbatim or clean transcripts (`src/cohere_asr.rs`,
`src/cohere_align.rs`). It runs through the same commands, library calls, C API and server
route as [Whisper](whisper.md#speech-to-text-whisper). The Nano sibling
(CohereLabs/cohere-transcribe-2.0-nano) has the same layout and should load the same way, but it
was not run.

```sh
./target/release/oxinfer -m CohereLabs/cohere-transcribe-2.0 --transcribe talk.wav --language en
./target/release/oxinfer -m CohereLabs/cohere-transcribe-2.0 --transcribe talk.mp3              # language detected
./target/release/oxinfer -m CohereLabs/cohere-transcribe-2.0 --transcribe talk.wav --transcript-mode clean
./target/release/oxinfer -m CohereLabs/cohere-transcribe-2.0 --transcribe talk.wav --word-timestamps --json
curl -s localhost:8080/v1/audio/transcriptions -F model=cohere -F file=@talk.wav -F language=de \
     -F transcript_mode=clean -F response_format=verbose_json -F 'timestamp_granularities[]=word'
```

The download takes `model.safetensors` (4.3 GB, bf16), the tokenizer, the configs and
`alignment_tokenizer/` (the word timestamp head's vocabulary); not `fp8_scales.safetensors`
(calibration for another runtime's FP8 GEMMs), the test clips or the images.

What runs, following transformers' `CohereAsrV2ForConditionalGeneration`, its
`CohereAsrFeatureExtractor` and its `CohereAsrV2Processor` (the transformers main branch of
December 2026):

- **Features**: the extractor's deterministic dither (1e-5 times `torch.randn` of a generator
  seeded with the number of samples, PyTorch's CPU generator reproduced by `torch_rng`),
  pre-emphasis 0.97, a centered STFT (512 points, a 400-sample symmetric Hann window every 160
  samples, zero padding), 128 Slaney mel bins of the power spectrum (the filter bank computed in
  float64 as transformers does; the checkpoint's own NeMo `preprocessor.featurizer.*` tensors
  are not read, as in transformers), `ln(x + 2^-24)`, each bin normalized over the
  `samples / 160` valid frames (unbiased deviation plus 1e-5).
- **Encoder** (FastConformer, 1.97B): three stride-2 convolutions over time and frequency (a
  full one, then two depthwise and pointwise pairs; SiLU), a projection of the 256 x 16 values per
  position to 1280 (8 frames, 80 ms, per position), then 48 macaron blocks with pre-RMSNorm: half
  a SwiGLU feed-forward, self-attention (8 heads of 160, RMSNorm on each head's queries and keys,
  rotary positions), a convolution module (pointwise to 2560, GLU, depthwise kernel 9 over time,
  batch norm from the running statistics, SiLU, pointwise), the other half feed-forward; a final
  RMSNorm. The positions past the audio (which transformers masks out of every attention and
  convolution) are dropped.
- **Decoder** (8 layers of 1024): the encoder output projected to 1024; causal grouped-query
  self-attention (8 heads over 4 key-value heads of 128, QK RMSNorm, rotary positions) over a KV
  cache, cross-attention with QK RMSNorm over the projected encoder output (its keys and values
  computed once per chunk), a SwiGLU feed-forward, a final RMSNorm and the output projection
  tied to the embedding.
- **Prompt and decoding**: `▁<|startofcontext|><|startoftranscript|><|pnc|><|verbatim|><|en|>`
  (the chat template's, after the decoder start token `▁`), with `<|clean|>` for the clean mode
  and `<|unklang|>` when no language is given: the model then detects it and transcribes in it,
  without saying which (the transcript's `language` is empty). Greedy decoding (or sampling at
  `--temp`) up to `<|endoftext|>` or 512 tokens with the prompt; the text is decoded without the
  special tokens and trimmed.
- **Long audio**: over 30 s, split as the feature extractor does: each chunk at most 35 s, cut at
  the quietest 100 ms window of the 5 s before the boundary. Each chunk is transcribed on its own
  and is one segment; the texts are joined with a space, without one for Chinese and Japanese (or,
  with the language detected, when most letters are Chinese characters or kana).
- **Word timestamps** (`--word-timestamps`, `timestamp_granularities[]=word`), as
  `align_word_timestamps`: the transcript split into words at the word-start marker of the
  tokenizer's normalized text (into the tokenizer's pieces for Chinese and Japanese), each word
  NFKC-normalized, case-folded and encoded with the alignment tokenizer (its normalizer drops
  punctuation, symbols and control characters, and points that are not between digits: those
  regular expressions run in Rust, the tokenizer library here having no look-behind); the word
  timestamp head (a CTC classifier on encoder block 8, 80 ms frames, each frame split in two
  when there are more labels than frames) force-aligned on the labels by Viterbi with
  torchaudio's tie-breaking; then the word boundary head (block 24 projected to the 10 ms
  frames with per-subframe embeddings, plus a convolution of the features, through four
  dilated convolution blocks with group norms) gives start and end scores, and a dynamic
  program moves each word's start and end to the best-scored frames within 48 frames of the CTC
  times (0.05 per frame moved, words in order and at least 6 frames long). When no placement
  fits, the words keep the CTC times. Words are timed per chunk, offset by the earlier chunks'
  frames. The `probability` of a word is not computed (1.0).

## The commands and endpoints

The same as [Whisper](whisper.md#speech-to-text-whisper), with these differences:

| | |
|---|---|
| `--language XX` | one of the 14 languages (a code or an English name); without it the model detects the language and does not report it |
| `--transcript-mode verbatim\|clean` (`transcript_mode` in the server form, the C API's JSON and `TranscribeOptions`) | verbatim keeps fillers and repetitions (the default); clean leaves them out |
| `--timestamps`, `--format srt\|vtt`, `verbose_json` | one segment per chunk (35 s at most) |
| `--word-timestamps` | the two alignment heads, above |
| `--temp T` | samples at that temperature (the first of `temperatures`) |
| `--translate`, `--initial-prompt`, `--prefix`, `--beam`, `--best-of`, `--fallback`, `--condition-on-prev` | refused: the model only transcribes, and its prompt holds the language and mode only |
| `--quant q8\|q4`, `--precision` | the decoder's matrices (`decoder`), and with `encoder=q8\|q4` (library and C API options) the encoder's; f32 and f16 keep the released bf16 |
| several `--transcribe` files | transcribed one after the other, each as it would be alone |

In Rust, `whisper::Transcriber` loads it (`info().family` is `cohere-transcribe`), and
`Transcriber::cohere()` gives the `cohere_asr::CohereAsr` for direct use (features, encoder,
decoding with a token callback, the aligner).

## Agreement

The release ships 28 FLEURS clips (two per language, 10 and 23-26 s) with transformers'
transcripts in both modes and word times (`tests/samples.json`, float32 on the CPU, the dither
on). oxinfer, bf16 weights with float32 activations, the language given:

| Check | CPU | CUDA |
|---|---|---|
| verbatim transcripts | 28/28 identical | 28/28 identical |
| clean transcripts | 28/28 identical | |
| word times (boundary head), verbatim | 942/942 words with the same start and end | |

Without the language, 26 of the 28 transcripts are the given-language ones; the other two
differ in punctuation (ar) and a word (ja), and the Japanese one is transformers' own
language-detected transcript (checked with transformers main on the same clip).

## Speed

The encoder's matrix products run through the shared matmul: on the CPU's bf16 kernels, or with
a CUDA card on the GPU (the activations go back and forth for every product: no whole-encoder
device pass yet), the rest of the encoder and the decoder steps on the CPU. On a shared
192-core x86 machine (load average around 50-80 from other jobs) with an RTX PRO 6000
Blackwell (otherwise idle), for 294 s of English (the two English clips repeated, 9 chunks):

| | encoder | decoder (786 tokens) | total | real time |
|---|---|---|---|---|
| CPU | 7.6 s | 2.6 s | 10.3 s | 28x (RTF 0.035) |
| CUDA (matmuls) | 6.7 s | 2.6 s | 9.3 s | 31x (RTF 0.032) |

Single 10-25 s clips run 20-30x real time either way.

Not done:

- **A device-resident encoder** for CUDA (and Metal): the GPU does the matrix products in about
  0.6 s of the 6.7 s above; copies and the CPU parts take the rest.
- **Batching**: several recordings are transcribed in turn, not in shared passes.
- **Forced alignment of a given text** (`align_word_timestamps` with a reference transcript,
  across chunks): only the model's own transcripts are timed.
- The Nano model, beam search (`num_beams` in transformers).
