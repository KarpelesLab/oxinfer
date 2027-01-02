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
| word times (boundary head), verbatim | 942/942 words with the same start and end | 942/942 |

Without the language, 26 of the 28 transcripts are the given-language ones; the other two
differ in punctuation (ar) and a word (ja), and the Japanese one is transformers' own
language-detected transcript (checked with transformers main on the same clip).

## Speed

The CPU encoder uses BF16 matrix kernels. CUDA and Metal run all 48 encoder layers in one
pass per chunk and can decode the chunks together on the device in greedy mode. For comparison,
the original timings below used CPU decoder steps.

On a shared 192-core x86 machine (load average around 50-80 from other jobs) with an RTX
PRO 6000 Blackwell (otherwise idle), for 294 s of English (the two English clips repeated, 9
chunks), before the CUDA encoder passes:

| | encoder | decoder (786 tokens) | total | real time |
|---|---|---|---|---|
| CPU | 7.6 s | 2.6 s | 10.3 s | 28x (RTF 0.035) |
| CUDA (matmuls) | 6.7 s | 2.6 s | 9.3 s | 31x (RTF 0.032) |

Single 10-25 s clips run 20-30x real time either way.

### CUDA: whole encoder passes

With a CUDA card the encoder's 48 layers run as one device pass per chunk too (`cuda_cohere.rs`
and `cuda_cohere.cu`, the same `crate::gpu::cohere` interface as Metal's). The normalized
mel frames go up once. CUDA subsamples them into encoder positions and keeps the activations
in device buffers. Only the final states and the two tapped blocks come back. The matrix products are the prefill plans' fast GEMM (`gemmh*_K`, by
stream-K where the tiles would not fill the GPU evenly: f16 input rows, the bf16 weights' values
as f16, f32 sums), its input rows written with a power-of-two scale per row (as Metal's half
GEMMs take them) that the kernel after the GEMM undoes; the rest f32 kernels: the residual steps
fused with the next RMSNorm (and the taps), SwiGLU, the heads' RMSNorm and RoPE, an unmasked
attention for heads of 64, 128 or 160 (`co_attn_*`: 16 queries a block, key tiles of 32 in
shared memory), and the convolution module's GLU, depthwise convolution, batch norm and SiLU in
one kernel. The first chunk also uploads the weights (4.3 GB, ~0.3 s). `OXINFER_COHERE_DEVICE=0`
(any backend) or exact mode (`OXINFER_METAL_MMA=0`) keeps the per-op path;
`OXINFER_GPU_PROFILE=1` with `--profile` times each stage of the passes.

On the release's 28 clips (`--device cuda`, the language given): 28/28 identical verbatim
transcripts and 942/942 identical word times, as before.
`cohere_asr::tests::cuda_device_encoder_matches_host` holds a tiny random checkpoint's encoder
(heads of 160, taps included) within 0.5% of the host path's (4e-4 measured).

The same machine (load average 125-160 from other jobs, the GPU otherwise idle), December 9, the
294 s of English (9 chunks), `--device cuda --language en`, the `ci` profile's binary, three runs
each, alternated:

| | encoder | decoder (786 tokens) | total | real time |
|---|---|---|---|---|
| before (matmuls on the GPU, per op) | 6.49-6.66 s | 2.85-3.00 s | 9.52-9.74 s | 30.2-30.8x (RTF 0.033) |
| after | 0.76-0.82 s | 2.95-3.02 s | 3.79-3.92 s | 75.0-77.4x (RTF 0.013) |

A chunk of ~400 positions takes ~30 ms on the GPU (`OXINFER_GPU_PROFILE`): the GEMMs 22 ms
(1.6 TFLOP, ~72 TFLOP/s: a few hundred rows leave the tiles partly idle), attention 3.8 ms, the
other kernels 4.9 ms. The rest of the encoder's 0.8 s is the first chunk's weight upload and the
subsampling on the CPU (~30 ms a chunk). The decoder's steps on the CPU then took three quarters
of the time.

### Chunks decoded together

With greedy decoding (the default) the chunks of a long recording are decoded in groups of up
to 16: their encoder passes first, then each chunk's prompt, then at each step the unfinished
chunks' next tokens in one decoder pass (`CohereAsr::generate_many`, `Decoder::step_multi`: the
rows go through the decoder's matrices together, each chunk's attention over its own caches),
so the decoder's weights are read once a step for all of them instead of once a token. The
chunks are then reported in order (a group's first chunk comes once the whole group is
decoded). Sampling (`--temp`) keeps one chunk at a time; `OXINFER_COHERE_BATCH=N` sets the group
size (1: one at a time). Each chunk keeps its encoder output and decoder caches (~30 MB) until
its group is done.

The 294 s of English (9 chunks, one group): the same transcript and word times as one chunk at
a time (and the 28 single-chunk clips unchanged). RTX PRO 6000 host, December 9 (load average
50-90), `--device cuda --language en`, three runs each, alternated:

| | encoder | decoder (786 tokens) | total | real time |
|---|---|---|---|---|
| one chunk at a time | 0.82-0.87 s | 3.08-3.59 s | 3.99-4.55 s | 64.5-73.6x |
| chunks decoded together | 0.82-0.88 s | 1.48-1.67 s | 2.40-2.62 s | 112.0-122.4x (RTF 0.008) |

On the CPU alone (one run each): decoder 3.15 -> 1.58 s, total 11.4 -> 10.2 s. A step of the 9
chunks now spends as much in the attention (8 self- and 8 cross-attention calls a chunk, each
small) as in the matrices.

### Metal: whole encoder passes

On Metal the encoder's 48 layers run as one device pass per chunk (`metal_cohere.rs`,
`crate::gpu::cohere`): the input goes up once, the activations stay in device
buffers, and only the final states (and the two blocks the alignment heads read, with word
timestamps) come back. The matrix products are the half GEMMs of the prefill plans (half input
rows with a power-of-two scale, f32 sums; 64- or 32-row tiles, as the plans pick them for a few
hundred rows), the rest f32 kernels: the residual steps fused with the next RMSNorm, the
feed-forwards' SwiGLU, the heads' RMSNorm and RoPE, an unmasked attention for heads of 160
(`ca_attn_*`: a threadgroup takes 4 queries, its SIMD-groups split the keys), and the convolution
module's GLU, depthwise convolution, batch norm and SiLU in one kernel. The December measurements
below used host subsampling (15-30 ms a chunk). [Metal now subsamples on the device](#metal-subsampling-and-decoder-caches).
Exact mode (`OXINFER_METAL_MMA=0`) keeps the per-op path.
`OXINFER_COHERE_PROF=1` prints each chunk's time, `OXINFER_COHERE_SKIP=gemm,attn,conv` leaves
those ops out (timing only).

On the release's 28 clips (the language given, Metal against the reference transcripts): 28/28
identical transcripts in both modes, and 942/942 word times identical, as on the CPU.
`cohere_asr::tests::metal_device_encoder_matches_host` holds a tiny random checkpoint's encoder
(heads of 160, taps included) within 2% of the host path's.

The decoder's one-token steps take the pool's decode threads now (`pool::decode_scope`, as the
LLM decoders do): on this Mac, all but the efficiency cores (see
[performance.md](performance.md#cpu-decode-threads-on-the-m3-ultra-december-2026)).

Mac Studio, M3 Ultra (80-core GPU, no matrix units), macOS 27.2.1, otherwise idle, the 285.6 s
of English above (the two English clips repeated, 9 chunks), the CLI under `caffeinate -d -i
-u`, three runs each, alternated:

| | encoder | decoder (785 tokens) | total | real time |
|---|---|---|---|---|
| before (matmuls on the GPU, per op) | 7.83-7.96 s | 2.54-2.89 s | 10.43-10.91 s | 26.2-27.4x |
| after | 1.65-1.66 s | 1.79-1.85 s | 3.52-3.57 s | 80-81x |

Of which the decode threads (`examples/transcribe`, the encoder passes on the device either
way): decoder 2.69 s on 30 threads, 1.81 s on 16-24.

A chunk of ~400 positions takes ~185 ms on the GPU: the GEMMs ~120 ms (2.0 G weights times
~400 rows, 1.6 TFLOP, at ~12 TFLOP/s: few rows keep the GPU partly idle), attention ~40 ms
(`OXINFER_COHERE_SKIP`), the other kernels ~25. Encoding the next chunk on a thread while the
host decodes the current one (tried) gained nothing: the decoder's threads lost what the overlap saved.

**The decoder on the device** (December 9). Greedy decoding runs the decoder's steps on Metal
(`MetalCohereDec`, `crate::gpu::cohere::DecSession`): the chunks of a group (as the CPU path
groups them, up to 16) are sequences of one session, a step feeds one token to each unfinished
chunk, and every matrix is read once for all the step's rows (the decode plans' multi-token
matvecs, bf16 weights, f32 sums); the per-head RMSNorm and RoPE of the queries and keys and the
caches' stores (`cd_qk`), and both attentions per row over its own chunk's caches (`cd_attn`, f32)
run in the same command buffer. The prompt is fed to every chunk at once, a token a step. The
December build made the cross-attention keys and values on the host and uploaded them once. A single chunk
decoded greedily takes the session too; sampling keeps the host path, and
`OXINFER_COHERE_DEC_DEVICE=0` keeps it for everything. On the 28 clips: 28/28 verbatim and
clean transcripts and 942/942 word times as before; the 285.6 s file gives the same transcript.

| | encoder | decoder (785 tokens) | total | real time |
|---|---|---|---|---|
| before (decoder on the CPU, chunks decoded together) | 1.65 s | 1.02 s | 2.74 s | 104x |
| after | 1.65 s | 0.54-0.55 s | 2.25-2.27 s | 126-127x |

Of the decoder's 0.55 s (`OXINFER_COHERE_PROF=1`): the cross-attention keys on the host 0.10 s,
the prompt 0.045 s, 93 steps 0.40 s (4.1 ms each with 9 rows, 3.1 ms with 4): about 13
barrier-separated stages a layer, each mostly latency at these sizes, not the 266 MB of weights
a step reads.

### Metal subsampling and decoder caches

Metal now starts the encoder from the valid mel frames. It combines the first two
stride-two convolutions, avoiding a full intermediate feature map, and projects
channel-major rows into the encoder’s own buffer. The greedy decoder packs the
chunks together for one bridge projection and writes each layer’s cross-attention
keys and values directly into the cache. On the M3 Ultra this reduced cache setup
from 92 to 10 ms for nine chunks. Unsupported shapes can still use the host for
either stage. The decoder also reads 16 successive value rows per loop, retaining
the original summation order.

The following medians compare the preceding Metal path with all three changes on
an M3 Ultra, macOS 27.2.1, using the `ci` profile and `OXINFER_COHERE_PROF=1`.
A local speech synthesizer produced 20.63 seconds of English. The longer inputs
repeat the same PCM four or fourteen times. Each build ran twice per input in
reverse order on the second pass, with one warm-up and three timed transcriptions
per run. The model used BF16, greedy decoding and an explicit language. Times
exclude loading.

| Audio | Chunks | Tokens | Encoder before → after | Decoder before → after | Total before → after |
|---|---:|---:|---:|---:|---:|
| 20.63 s | 1 | 94 | 144 → 136 ms | 257 → 174 ms | 407 → 315 ms |
| 82.53 s | 3 | 375 | 480 → 445 ms | 552 → 318 ms | 1,053 → 782 ms |
| 288.85 s | 9 | 1,314 | 1,567 → 1,450 ms | 792 → 482 ms | 2,427 → 2,000 ms |

All three transcripts retained their tokens and word times. A separate check
on one synthetic utterance per supported language retained all 495 tokens
and 258 word timings across 14 languages. Scaled half inputs change some
log probabilities. These checks compare the two builds and make no estimate
of word error rate. With a BF16 encoder, the Q8 and Q4 decoders also kept
their previous tokens on 20.63 and 123.79 seconds of English. On the longer
input total time went from 1,274 to 984 ms for Q8 and 1,308 to 1,010 ms
for Q4, each the median of two warm runs.

The encoder's attention kernel now allocates threadgroup storage for each
head width. For the released 160-wide heads, the queries and partial sums
use 12.5 KiB per group, down from 20 KiB. Repeating the same BF16 comparison
with only this change reduced encoder time from 135 to 132 ms for one chunk,
441 to 427 ms for three, and 1,439 to 1,392 ms for nine. The full transcript
JSON matched byte for byte on all three inputs.

### Timing word timestamps and decoder steps

Use the transcribe example to time warm runs without reloading the checkpoint
or decoding the input file on each pass. Timings go to stderr. The final
transcript goes to stdout. Add `--also AUDIO` to time an entire batch.

```sh
cargo run --profile ci --all-features --example transcribe -- \
  CohereLabs/cohere-transcribe-2.0 speech.wav --device metal --precision bf16 \
  --language en --words --json --warmup 1 --reps 3 > transcript.json
```

Each Metal decoder layer now runs one self-attention and one cross-attention
dispatch per step. The corresponding kernel normalizes the query and computes
scores in groups of 16 four-float loads. Each self-attention group rotates
its own query and key. Groups sharing a key use a local copy of the current
row, and only the first writes that row to the cache for the next token.

On an M3 Ultra, a 15.65 s locally synthesized English clip and repetitions of
its PCM gave these times with word timestamps. Each entry averages two run
medians, reversing build order on the second pass. All runs used a BF16
encoder and an explicit language. Decoder times include cache setup. The
total also includes feature extraction and word alignment.

| Decoder | Audio | Tokens | Decoder before → after | Total before → after |
|---|---:|---:|---:|---:|
| BF16 | 15.65 s | 75 | 126 → 115 ms | 235 → 223 ms |
| BF16 | 62.58 s | 300 | 297 → 266 ms | 637 → 606 ms |
| BF16 | 219.03 s | 1,050 | 386 → 366 ms | 1,631 → 1,619 ms |
| Q8 | 62.58 s | 300 | 283 → 252 ms | 622 → 590 ms |
| Q4 | 62.58 s | 300 | 294 → 263 ms | 632 → 601 ms |

All five comparisons retained the transcript, tokens and word timings.
Segment mean log probabilities differed by less than 0.00000001. These
checks measure speed and consistency on repeated speech.

### Metal devices with smaller threadgroups

The encoder accepts 128 threads per group. Subsampling assigns up to two
channels per thread. The row kernels and rotary transforms use the available
threads and reduce over the active SIMD groups. On the same M3 Ultra,
`OXINFER_METAL_THREADS_STRICT=1 OXINFER_METAL_MAX_THREADS=128` exercises
this path. BF16 decoding with word timestamps on one locally synthesized
clip per supported language retained all 493 tokens and 254 word timings
compared with the build before the decoder and threadgroup changes. The
order of sums can change log probabilities. This checks the dispatch limit
on the M3 Ultra. Performance on other chips will vary.

### Projecting the labels in a transcript

When a transcript uses a small part of the BF16 timestamp vocabulary,
the CTC head projects just its distinct labels and the blank. A Viterbi
path takes one score at each frame. Restricting log-softmax to those
labels adds the same constant to each path at that frame. Near-tied paths
can still differ after rounding, so exact mode keeps the full vocabulary.
If a short recording needs two CTC frames per encoder position, both
frames read the same row without copying the score matrix.

For 400 encoder positions, the released 14,965-class head used a 22.8 MiB
score buffer. With 40 distinct labels including the blank it needs 62.5 KiB.
In the M3 Ultra BF16 runs above, comparing the adaptive encoder before
and after this additional change, total time for 15.65, 62.58 and 219.03
seconds of English went from 225 to 220, 604 to 586 and 1,604 to 1,545 ms,
respectively. All transcript fields except timing statistics matched.
The 14-language speech check retained all 254 word times.

On the same machine with `--device cpu` and five timed runs per build,
the 62.58 s input took 2,722 and 2,664 ms, respectively. Encoder and
decoder timings also varied by about 40 ms in total. The wall time
difference includes that variation.

### DGX Spark (GB10)

One DGX Spark (GB10, sm_121, 20 Arm cores), December 9, the machine's cluster server idle; 321.3
s of English (the two English clips repeated to 11 chunks), `--device cuda --language en`, three
runs: encoder 6.17-6.42 s, decoder 2.87-3.03 s (882 tokens), total 9.13-9.53 s (33.7-35.2x real
time); `--device cpu` 18.8 s (17x). Where a chunk of ~400 positions goes on CUDA (an encoder
timing per section, 0.53 s a chunk once the weights are up): the two half feed-forwards 0.27
s, attention on the CPU 0.11 s (0.085 s on the prefill attention's NEON tiles: tried, not kept
alone), the convolution module 0.065 s, the attention's projections 0.05 s, the subsampling
0.05 s. Of the matrix products' time, the GEMMs themselves are about a third (`nsys`: 1.54 s of
the 11 chunks, at ~18 TFLOP/s), synchronization, copies and the host's work between them the
rest; the CPU's element-wise passes and attention about as much again. The first chunk also
uploads the 4.3 GB of weights (+0.4 s). 20 threads are fastest (10: 10.4 s, 14: 10.35 s). The
decoder's 3.4 ms a token is about the CPU's bandwidth over its 264 MB of bf16 weights.

With the whole encoder passes on the GPU and the chunks decoded together (above), the same
machine, December 9 (the cluster server idle, GPU 0% before each run), the 294 s of English (9
chunks), `--device cuda --language en`, the `ci` profile's binary; before is the same binary
with `OXINFER_COHERE_DEVICE=0 OXINFER_COHERE_BATCH=1` (the per-op encoder, one chunk at a time),
three runs each, alternated (one "before" run that another job's start disturbed, 15.7 s, left
out):

| | encoder | decoder (786 tokens) | total | real time |
|---|---|---|---|---|
| before | 5.34-5.51 s | 2.69-2.70 s | 8.11-8.28 s | 35.4-36.2x |
| after | 1.63 s (3.56 s the first run: the weights' first read) | 1.21-1.30 s | 2.91-3.00 s (4.89 s) | 97.9-100.8x (60.1x) |

A chunk's pass takes ~90 ms on the GB10 (GEMMs 69 ms, ~23 TFLOP/s; attention 8.6 ms; the
other kernels 11.3 ms); the subsampling on the CPU ~50 ms a chunk. The transcript is the same.

### Greedy CUDA decoding on GB10

The CUDA decoder keeps each chunk's self-attention and cross-attention caches on the device.
It processes up to 16 chunks together, using one row per unfinished chunk. Each step transfers
only the embeddings, rotary tables and cache indices to CUDA and brings back the logits.
The step reuses a CUDA graph until the number of active chunks changes. To compare with
ordinary launches, set `OXINFER_CUDA_GRAPH=0`. To decode on the host with the same CUDA encoder,
set `OXINFER_COHERE_DEC_DEVICE=0`. Non-greedy decoding stays on the host. If CUDA declines a
group or fails during greedy decoding, the host can restart the group before any text is sent.

On a DGX Spark (GB10, 20 CPU threads), January 2, with BF16 weights and the same repeated
English clips as above, the token IDs matched at all three lengths. Times are warm medians
from two runs of each setting in ABBA order (eight samples for 24 s, six for each
longer input). Both settings used the same whole-pass CUDA encoder.

| Audio | Chunks | Tokens | Host decoder | CUDA decoder | Total with host decoder | Total with CUDA decoder |
|---|---|---|---|---|---|---|
| 24 s | 1 | 79 | 258 ms | 176 ms | 384 ms | 298 ms |
| 150 s | 5 | 421 | 681 ms | 368 ms | 1,276 ms | 1,048 ms |
| 321 s | 11 | 882 | 1,315 ms | 697 ms | 2,738 ms | 2,144 ms |

With a BF16 encoder and quantized decoder, the same comparison on the 321 s input gave
1,260 to 646 ms of decoder time for Q8 and 1,268 to 629 ms for Q4. Tokens matched the host
path at the same quantization. These medians exclude first use, when CUDA may have to compile
the kernels. On BF16 the CUDA decoder matched all 56 reference transcripts (28 clips, both
verbatim and clean) and the start and end times of all 1,883 words.

### Projecting the cross-attention cache on CUDA

The CUDA decoder now projects the encoder states for a group in one batch. It applies the
bridge once, then writes each layer's keys and values directly into the cache. Keys are
normalized per head. This avoids allocating and uploading a host copy of both caches.
For the same 321 s clip, the BF16 decoder including setup took about 460 ms for 882 tokens,
down from 697 ms. The three token sequences and all 56 reference transcripts and word times
still matched. Sessions without this operation can use the original projection path.

### Overlapping the encoder's attention reads on GB10

On the released 160-wide heads, each warp scores six queries
at a time. Once all four warps have finished scoring 32 keys,
they can reuse that tile to fetch the next keys while evaluating
softmax and accumulating the current values. Other head widths
keep the 16-query block.

On one DGX Spark with the BF16 model, the following medians compare
the previous and new encoder paths in ABBA order. Each column
includes eight warm samples for 24 seconds of audio and six per
longer recording.

| Audio | Encoder | Whole request |
|---:|---:|---:|
| 24 s | 73.7 → 72.5 ms | 208.8 → 208.2 ms |
| 150 s | 402.7 → 393.2 ms | 657.1 → 648.0 ms |
| 321 s | 865.2 → 840.5 ms | 1,324.1 → 1,298.4 ms |

The CUDA test compared both kernels bit for bit at ten lengths
from 1 to 431, including partial query and key tiles. All 56
reference transcripts and 1,883 word times also matched.

### BF16 decoder projections on GB10

The 1,024-to-3,072 gate and up matrices now share a CUDA kernel
that reads adjacent 16-byte vectors and transposes them through
shared memory. This lets each warp keep the original reduction
order for one to eight recordings. Larger groups use two sweeps.
Quantized decoders keep their existing kernels.

Warm medians in ABBA order, with eight samples for the short
recording and six for each longer recording, include graph replay.
Both columns compare the earlier and new BF16 paths on a DGX Spark.

| Audio | Decoder | Whole request |
|---:|---:|---:|
| 24 s | 165 → 128 ms | 250 → 213 ms |
| 150 s | 270 → 217 ms | 741 → 687 ms |
| 321 s | 466 → 372 ms | 1,482 → 1,390 ms |

The BF16 output matched all 56 reference transcripts and all 1,883
word times. The CUDA test also compared the gate outputs bit for bit
with the general kernel for group sizes one through 16.

### Subsampling on CUDA

CUDA now accepts the valid mel frames directly for this model's three stages of stride-two
convolution. The first convolution and the first depthwise convolution run together, avoiding
a roughly 100 MiB intermediate buffer per full chunk. Both pointwise convolutions and the final
projection use the encoder's scaled half-input matrix kernels. For other layouts the host
can still supply subsampled positions to the same CUDA encoder.

The final comparison includes both CUDA subsampling and direct cross-attention projection.
The starting point here is the CUDA decoder with host cache setup. The same GB10 and ABBA
procedure as above gave these warm BF16 medians.

| Audio | Encoder before → after | Decoder before → after | Total before → after | Final speed |
|---|---|---|---|---|
| 24 s | 117 → 79 ms | 177 → 162 ms | 301 → 247 ms | 97× real time |
| 150 s | 639 → 429 ms | 365 → 265 ms | 1,043 → 733 ms | 205× real time |
| 321 s | 1,351 → 924 ms | 696 → 457 ms | 2,134 → 1,466 ms | 219× real time |

Tokens matched at all three lengths. With BF16, Q8 and Q4 decoders, all 56 transcript and
timestamp results also matched the preceding CUDA path at the same precision. Against the
BF16 references the transcript counts were 56, 55 and 44 respectively. These runs kept
the encoder at BF16.

To time CUDA subsampling separately from uploads, use `OXINFER_GPU_PROFILE=1` with
`--profile`. With `OXINFER_COHERE_PROF=1`, the decoder waits for the cross-attention
projections before timing the prompt. Both settings add synchronization, so leave them
unset when measuring throughput.

## Remaining work

- Fuse normalization with matrix products and attention in the Metal decoder.
- **Chunks in one encoder pass**: more rows per GEMM (larger tiles, fewer weight reads) and
  fewer barriers.
- **Batching**: several recordings are transcribed in turn, not in shared passes.
- **Forced alignment of a given text** (`align_word_timestamps` with a reference transcript,
  across chunks): only the model's own transcripts are timed.
- The Nano model, beam search (`num_beams` in transformers).
