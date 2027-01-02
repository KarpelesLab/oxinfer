# Music source separation (Demucs)

[Demucs](https://github.com/adefossez/demucs) v4, the Hybrid Transformer Demucs, splits a piece of
music into its stems: a stereo mix at 44.1 kHz in, one stereo waveform per stem out. The three
released Hybrid Transformer models are supported:

| | `htdemucs` | `htdemucs_ft` | `htdemucs_6s` |
|---|---|---|---|
| stems | drums, bass, other, vocals | the same | drums, bass, other, vocals, guitar, piano |
| models | one | a bag of four fine-tuned ones, one per stem (each runs over the whole track: four times the work) | one |
| parameters | 42.0M (84 MB, f16) | 4 x 42.0M (337 MB) | 27.4M (55 MB) |
| transformer width | 512 | 512 | 384 (the branches' own) |
| checkpoint | `955717e8` | `f7e0c4bc`, `d12395a8`, `92cfc3b6`, `04573f0d` | `5c90dfd2` |

`src/demucs.rs` is written from the reference package (`htdemucs.py`, `hdemucs.py`, `demucs.py`,
`transformer.py`, `spec.py`, `apply.py`, `states.py`, `repo.py`): two U-Nets side by side, one
over the STFT of the mix (n_fft 4096, hop 1024, real and imaginary parts as channels,
convolutions over frequency), one over the waveform (convolutions over time), four encoder and
four decoder layers each with DConv residual branches, and between them a transformer of five
layers that alternate self attention within each branch and cross attention from one to the
other. The spectral output goes through the inverse STFT and is added to the time output.

The checkpoints are read as released: `.th` files, `torch.save` archives of a dict with the
model's class, its constructor arguments and its half-precision state. `oxinfer::torch` reads
that pickle without executing anything of it (a class is its name, `Fraction('39/5')` a name and
its arguments), and the architecture comes from those arguments and the tensors' shapes. They
are downloaded from where the reference downloads them,
`https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/<signature>-<hash>.th`, into
`facebookresearch--demucs/` of the [cache](weights.md), and checked against their full SHA-256
digests. The default build also checks existing files on first use and reuses the verification
record while a file stays unchanged. Run `oxinfer --model htdemucs_ft --verify` to inspect a
bag, or use `--refetch` to replace corrupt members. The three models share a cache directory.
The catalog counts only the files in each bag and marks it downloaded once all members have
their expected sizes.

## Use

```sh
# song_stems/drums.wav, bass.wav, other.wav, vocals.wav (stereo float32, 44.1 kHz)
oxinfer separate song.wav
# the voice and the rest, 16-bit, with the fine-tuned models
oxinfer separate song.flac out --model htdemucs_ft --two-stems vocals --pcm16
```

`oxinfer separate IN [OUT_DIR]` takes WAV or any audio file oxideav decodes, at any rate
(resampled to 44.1 kHz with torchaudio's `kaiser_best` filter; the reference resamples with
julius, so a track at another rate is not sample for sample what the reference gives) and any
channel count (a mono track goes on both channels, the first two of a wider one are kept, as the
reference does). It writes `OUT_DIR/STEM.wav` (default `IN_stems/`). Options: `--model`
(`htdemucs`, the default; `htdemucs_ft`; `htdemucs_6s`; a `.th` checkpoint; a `.yaml` bag in the
reference's format with its checkpoints beside it), `--stems A,B` (only these), `--two-stems
STEM` (`STEM.wav` and `no_STEM.wav`, the sum of the other stems), `--shifts N`, `--overlap F`
(0.25), `--segment S` (seconds, at most the model's 7.8), `--no-split`, `--pcm16` with
`--clip-mode rescale|clamp|none` (the reference's `rescale` by default: a stem whose peak would
clip is scaled down as a whole; float32 output is written as it is), `--device`, `--threads`,
`--cache-dir`.

Selecting a subset with `--stems` (or `Demucs::separate_selected_with` in Rust) runs
only the bag members that contribute to those stems. For example, `htdemucs_ft --stems vocals`
uses one network per segment. Asking for the voice and the remainder with `--two-stems vocals`
still runs all four, since the remainder is the sum of the three other predictions.

Library:

```rust
use oxinfer::demucs::{Demucs, DemucsOptions, SeparateOptions};
let dm = Demucs::load("htdemucs", &DemucsOptions::default())?;
let (channels, rate) = oxinfer::demucs::load_audio("song.wav".as_ref())?; // [channel][sample]
let out = dm.separate(&channels, rate, &SeparateOptions::default())?;
let vocals = out.get("vocals").unwrap();          // [channel][sample] at 44.1 kHz
let rest = out.without("vocals").unwrap();        // the other stems summed
std::fs::write("vocals.wav", oxinfer::demucs::wav_bytes(vocals, out.sample_rate, false, Default::default()))?;
```

`Demucs::separate_with` reports each finished segment, `Demucs::cancel_handle` stops a run from
another thread, `Demucs::load_bytes` takes checkpoints held in memory (no file system).

C: `oxi_separator_load` (`device=cpu`, ...), `oxi_separate_pcm` (interleaved samples in, the
stems one after the other out), `oxi_separate_file`, `oxi_separator_info_json`,
`oxi_separator_cancel`, `oxi_separator_free` (see `include/oxinfer.h`).

## Web, HTTP and MCP

Choose **Audio → Separate** to audition the stems at the same point in a recording or
save them as WAV files. Use a recording you have permission to process. The three catalog
models use the same checkpoints as the CLI. A server operator can also list a local
`.th` file or `.yaml` bag under a model ID. Use `kind=separation` to specify the loader.

```sh
oxinfer serve --model htdemucs
```

Send a file as multipart data, or use JSON with `file` set to a base64 string, audio
data URL or [temporary file ID](server.md#reusing-media). For example, to save the
vocals and backing tracks as two signed files, use an authenticated or trusted local
server with temporary files enabled.

```sh
curl -sS localhost:8080/v1/audio/separations -F model=htdemucs \
  -F file=@recording.wav -F two_stems=vocals -F pcm16=true -F file_mode=reference
```

The JSON response includes `model`, `sample_rate`, `channels`, `pcm16`, recording
`duration` and elapsed `seconds`. Each entry of `data` gives the `stem` name and either
`b64_json` (a WAV, by default) or the file descriptor with `file_id` and `download_url`.
Use `async=true` for a [background job](server.md#background-media-jobs). It saves the
files and optionally notifies your HTTPS `callback_url`. A cluster gateway resolves
the input and owns the signed results even if another worker ran the model.

The MCP tool `oxinfer_separate_audio` accepts the same options. Find suitable models with
`oxinfer_models` and `{"capabilities":["source-separation"]}`. Check `sources` on the
model for available stem names. For example, after uploading a recording, ask for just
the guitar in a background job.

```json
{"model":"htdemucs_6s","file":"file-…","stems":["guitar"],"async":true}
```

| Option | Meaning |
|---|---|
| `stems` | Array of distinct names or a comma-separated list in multipart data. Omit to return every stem. |
| `two_stems` | Return the named stem and `no_STEM` with all others summed. Mutually exclusive with `stems`. |
| `pcm16`, `clip_mode` | 16-bit PCM when true, otherwise float32. For PCM choose `rescale` (default), `clamp` or `none`. |
| `split`, `segment`, `overlap` | Split by default. Use 0.25 seconds up to the model's segment length (normally 7.8 seconds). Overlap is a fraction from 0 to 0.9, default 0.25. With splitting off the entire recording including shifts must fit a segment. |
| `shifts` | Average 1–10 shifted passes or use 0 for one unshifted pass (default). |

The server accepts up to ten minutes at 4–384 kHz and limits a request to 4,096 model
segments and 256 MiB of WAV output. The file store's free capacity and the normal upload
limit also apply. Select fewer stems or enable PCM16 for large results. A three-minute
recording with four stereo stems takes about 242 MiB at float32 or 121 MiB at PCM16.

## How a track runs

As the reference's `Separator` and `apply_model` run it: the track is normalized by the mean and
deviation of its mono mix, cut into segments of the training length (7.8 s, 343980 samples) that
advance by three quarters of it, each padded to that length with what surrounds it in the track
(zeros beyond its ends); a segment's output is weighted by a triangular window, the sum divided
by the windows' sum, and the result denormalized. A track shorter than a segment is one forward
pass. A bag runs each of its models over the whole track and averages the stems with the bag's
weights (`htdemucs_ft`: each model gives one stem).

`--shifts N` averages N separations of the track delayed by different amounts within half a
second, which makes the model closer to time-equivariant ("improves SDR by up to 0.2 points",
says the reference) for N times the work. The reference draws the delays at random, and its
command and its `Separator` default to one shift, so two of its runs differ; here the delays are
spread evenly (delay `k` of `N` is `(2k + 1) / 2N` of the half second), a run is reproducible,
and the default is no shift: the track is separated once, as it is, which is the reference's
`--shifts 0`. `SeparateOptions::shift_offsets` gives the delays in samples.

Everything is f32, as the reference on a CPU. The convolutions are matmuls over gathered taps
through the shared driver, the attention uses the shared dot-product and weighted-sum kernels;
with a GPU backend loaded the larger matmuls run on it (`--device cpu` keeps everything on the
CPU), which on the machine below gains nothing (see Speed): this model is a CPU one here.

## Accuracy

Against the reference package (adefossez/demucs at 829d218, torch 2.15 CPU, float32) on a
synthetic stereo clip (`tools/ref_demucs.py clip`: a bass line, a pad, a lead, a sawtooth, kicks,
noise bursts and a noise floor), `--device cpu`, 16 threads. One forward pass of `htdemucs` over
7.8 s, tensor by tensor (the largest difference over the reference's largest value, and the SNR
of the difference):

| | largest difference / largest value | SNR of the difference |
|---|---|---|
| spectrogram | 2.1e-7 | 133.5 dB |
| time encoder layers 1 to 4 | 2.8e-7 to 1.5e-6 | 115.8 to 131.9 dB |
| spectral encoder layers 1 to 4 | 1.9e-6 to 4.1e-6 | 112.6 to 119.3 dB |
| after the transformer (spectral, time) | 2.3e-6, 1.9e-6 | 112.8, 111.5 dB |
| spectral decoder layers 1 to 4 | 2.0e-6 to 4.1e-6 | 110.7 to 118.6 dB |
| time decoder layers 1 to 4 | 2.4e-6 to 5.4e-6 | 114.8 to 127.2 dB |
| the stems | 1.6e-6 | 123.4 dB |

The whole path on 25 s of that clip (five segments), stems against the reference's `apply_model`:

| | largest difference | SNR of the difference, all stems | per stem |
|---|---|---|---|
| `htdemucs` | 2.0e-6 | 121.2 dB | 113.1 (vocals) to 128.5 dB (bass) |
| `htdemucs_ft` (four models) | 1.7e-6 | 123.9 dB | 103.6 (vocals, 40 dB under the drums) to 129.8 dB |
| `htdemucs_6s` | 1.6e-6 | 125.2 dB | 108.6 (guitar) to 128.2 dB |
| `htdemucs`, two shifts (delays 5000 and 17000 on both sides) | 2.1e-6 | 125.9 dB | |
| `htdemucs`, `--overlap 0.5 --segment 5` | 3.1e-6 | 120.6 dB | |
| `htdemucs`, 3.2 s (one padded segment), split or not | 2.5e-6 | 122.7 dB | |
| `htdemucs` with the matmuls on CUDA (RTX 5080) | 1.4e-6 | 123.9 dB | |

The stems peak between 0.006 and 1.3 on that clip; a stem's SNR is lower where the model puts
almost nothing in it. Not compared: real music (none with a known licence was on the machine), a
track at another rate (the resamplers differ), and the Metal and Vulkan backends.

A tiny random model made by the reference with the options the released ones do not use (a
post-norm transformer with GroupNorm instead of LayerNorm, cross attention first, no LayerScale,
ReLU, no `bottom_channels`, GroupNorm in every encoder and decoder layer, a 3x3 rewrite in the
encoder and a 1x1 one in the decoder, undilated DConv, no frequency embedding, three sources)
agrees in every stage within 2e-6 of the stage's largest value.

`tests` in `src/demucs.rs` run a 30k-parameter `HTDemucs` made by the reference
(`tests/data/htdemucs_tiny.th`, read through the same pickle reader) over three segments against
the reference's output, and check the STFT against known values, the positional embeddings, the
transition window, the bag parser, the C API and what is refused; an ignored test separates a
bass line from noise bursts with the released `htdemucs` when it is in the cache. To repeat the
comparison:

```sh
python tools/ref_demucs.py clip clip.f32 --seconds 25
cargo run --release --example demucs_check -- track htdemucs clip.f32 ours.f32 device=cpu
python tools/ref_demucs.py --demucs ~/src/demucs track ~/.cache/oxinfer/hub/facebookresearch--demucs/955717e8-8726e21a.th clip.f32 ours.f32
```

(`stages` instead of `track` compares one forward pass tensor by tensor.)

## Speed

Threadripper 9970X (32 cores), the 25 s clip (five segments), seconds of audio per second, on a
machine shared with other builds (the numbers moved by a few percent between runs):

| | oxinfer, CPU | reference (torch 2.15, CPU) |
|---|---|---|
| `htdemucs`, 8 threads | 4.6x (5.4 s) | 5.1x (4.9 s) |
| `htdemucs`, 16 threads | 5.7x (4.35 s) | 5.8x (4.32 s) |
| `htdemucs`, 32 threads | 6.8x (3.7 s) | 6.5x (3.9 s) |
| `htdemucs_6s`, 16 threads | 5.9x (4.2 s) | 6.4x (3.9 s) |
| `htdemucs_ft`, 16 threads | 1.5x (16.7 s) | 1.7x (14.8 s) |

A segment of 7.8 s takes about 0.9 s on 16 threads whatever it holds, so a track shorter than
that costs one segment. Of that time (`demucs_check ... profile=1`) 44% is the matmuls, 16% the
attention, 10% gathering the convolutions' taps, 7% the activations, 6% the norms and 4% the
STFT and its inverse. With the larger matmuls on the RTX 5080 (`--device cuda`, the default
where a GPU backend loads) the same clip takes 4.3 s on 16 threads and 3.7 s on 32: nothing
gained (0.05 s of GPU work for 0.5 s of copies in and out).

Since then (December 2026, the same machine and clip, `htdemucs`, 16 threads, two runs
alternated with the build before under the benchmark lock): 4.25 / 4.27 s -> 3.92 / 3.78 s (5.9x
-> 6.4x / 6.6x real time), the stems within 2.1e-6 of the ones before (125.8 dB). The
transformer's attention (2688 and 1344 tokens a segment, 64-wide heads) was one query against
every key at a time; it is now the blocked attention of `sd::ops` (a task per head and 32
queries, the scores and the weighted values on the GEMM tiles over blocks of 64 keys, 16 x 16
with AVX-512, the softmax's exponentials at the vector width): 729 -> 442 ms of the clip. The
GLU, the norms' sums and affine steps and the LayerScale are compiled for AVX-512 or AVX2
where the CPU has them (the GLU ran as baseline code with a libm call per value), and the
transposed convolutions along time add their taps over the pool: about 1% together, the same
bits (4.35-4.37 s -> 4.28-4.35 s before the attention changed). Of a clip's 3.96 s now
(`profile=1`): the matmuls 48%, the attention 11%, gathering the taps 10%, the activations
7%, the norms 7%, the STFT and its inverse 5%. The reference was not run again.

Peak memory on that clip: 1.8 GB (the reference process: 1.1 GB); a segment's temporaries are
kept and reused by the next one.

## Not implemented

- The other models of the package: `hdemucs_mmi` (Hybrid Demucs v3, class `HDemucs`), `mdx`,
  `mdx_extra` and the v1 / v2 models (`Demucs`), and the quantized `mdx_q`, `mdx_extra_q`
  (DiffQ). `--model` does not know their names, and a checkpoint of another class is refused
  with its class name.
- `HTDemucs` options no released model uses: `cac=False` (magnitude masks with Wiener
  filtering), `multi_freqs`, sparse attention, the `cape` and `scaled` position embeddings, a
  depth at which the two branches merge. Each is an error at load, as is a checkpoint with
  tensors the loader does not use.
- Training, the reference's `--mp3` / `--flac` outputs and 24-bit WAV, and its parallel `--jobs`
  (one segment at a time here, each on every thread).
- A server endpoint.

## Licence

The reference's code is MIT. Its README says of the weights: "The license of the weights is not
clear: MusDB contains some data that were only usable for research purpose", and that the
6-source model "was trained only on Meta internal dataset, which likely means CC-NC-BY license".
oxinfer downloads them from Meta's server on first use and redistributes none. The tiny
checkpoint in `tests/data` holds random weights.
