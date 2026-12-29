# MAGI-2

## Video VAE

MAGI-2 (and MAGI-2-preview) work in the latent space of the Wan2.2 video VAE (the VAE of
Wan2.2-TI2V-5B): 48 channels, 16x in space, 4x in time (`1 + 4 n` frames are `1 + n` latent
frames). The Wan2.2 VAE encodes the images (I2V's first frame, R2V's references); the clips are
decoded by TurboVAED, a smaller decoder distilled for the same latents. Both are ported from
MAGI-2-preview's code (Apache-2.0, Sand AI): `inference/model/vae2_2.py` and
`inference/model/turbo_vaed.py`. MAGI's `vae2_2.py` has no decode; `WanVae::decode` follows
upstream Wan2.2's `WanVAE_.decode` (Wan-Video/Wan2.2, Apache-2.0).

### Library

```rust
use oxinfer::magi2::wan_vae::{Clip, Latents, WanVae};
use oxinfer::magi2::turbo_vaed::TurboVaed;

// vae/Wan2.2_VAE.pth (a torch.save state dict, read without Python); false: decoder only.
let vae = WanVae::load(Path::new("vae/Wan2.2_VAE.pth"), true)?;
// RGB in [-1, 1], [t, h, w, 3], 1 + 4 n frames, sides multiples of 16.
let clip = Clip::new(1, 512, 896, rgb)?;
let lat: Latents = vae.encode(&clip)?; // [48, 1 + n, h / 16, w / 16], normalized
// The decoders take the same normalized latents.
let video: Clip = vae.decode(&lat, &mut |done, total| {})?; // clamped to [-1, 1]
let turbo = TurboVaed::load_dir(Path::new("turbo_vae"))?; // either release, see below
let video: Clip = turbo.decode(&lat)?;
let rgb8: Vec<u8> = video.to_u8(); // the reference's (x / 2 + 1 / 2) * 255, truncated
// Long clips: frames handed over one at a time (bounded memory).
turbo.decode_with(&lat, &mut |i, frame, h, w| Ok(()))?;
vae.decode_with(&lat, &mut |_, _| {}, &mut |i, frame, h, w| Ok(()))?;
```

`encode` returns what the reference's `Wan2_2_VAE.encode` returns: the posterior mean with the
release's per-channel normalization applied (`(mu - mean) / std`, the 48 constants of
`vae2_2.py`, `wan_vae::MEAN` / `STD`); both decoders undo it first (`z * std + mean`), as
`TurboVAED._sliding_window_decode` does.

### Wan2.2 VAE

A patchify (2x2 pixels to 12 channels, Wan's `c r q` order), then the encoder: causal 3D
convolutions (two zero frames in front, the last two input frames of a chunk cached for the next
one), four down blocks (two residual blocks each, then 2D / 2D+time / 2D+time downsampling
except the last), each with a parameter-free shortcut (`AvgDown3D`: the block's input folded from
time and space into channels and averaged in groups to the output width), a middle block (residual,
single-head attention over a frame's pixels, residual), RMS norm, SiLU and a convolution to 96
channels, of which `conv1` (1x1x1) keeps the first 48 (the mean). The clip goes through in chunks
as the reference's: the first frame alone, then four frames at a time. The decoder mirrors it
(`conv2`, middle, four up blocks of three residual blocks with time+2D / time+2D / 2D upsampling
and `DupUp3D` shortcuts, the head to 12 channels, unpatchify), one latent frame at a time; on the
first latent frame the time upsamplers skip their convolution and the `DupUp3D` shortcuts drop
their first frame, so the first latent frame gives one frame and every other four.

The weights are float32 and the pipeline runs this VAE in float32; the products here are float32
to about 16 significant bits (each weight as two bfloat16 parts on the CPU).

### TurboVAED

Two releases of one network load with `TurboVaed::load_dir` (or `load(config, weights)`):

| | MAGI-2-preview `turbo_vae/` | sand-ai/MAGI-2-TurboVAED |
|---|---|---|
| config | `TurboV3-Wan22-TinyShallow_7_7.json` | `config.json` |
| weights | `checkpoint.ckpt` (1.9 GB training checkpoint) | `model.safetensors` (0.43 GB) |
| tensors | `ema_state_dict.module.decoder.*` (80), plus the raw weights, the discriminator, LPIPS, optimizer state | `decoder.*` (80), float32 |

The released safetensors are exactly the preview checkpoint's EMA decoder weights (all 80
tensors equal bit for bit, checked on the files); `get_turbo_vaed` loads those EMA weights too.
The preview's json adds only `_class_name`, `in_channels`, `scaling_factor` and the training-only
`aligned_feature_projection_*` keys (the projection heads are in the checkpoint, never used to
decode); every architecture key is the same: latent 48, blocks `[64, 128, 256, 512]`, layers
`[2, 2, 2, 3, 3]`, spatio-temporal scaling `[false, true, true, true]`, spatio-only
`[false, true, false, false]`, no depthwise blocks, `use_unpatchify`, windows of 7 then 7.

The network (diffusers' `AutoencoderKLTurboVAED`, LTX-Video's decoder layout with Wan's
resampling): `conv_in` 48 -> 512, three residual blocks, four up blocks (512: 3D upsampler, 3
blocks; 256: 3D, 2; 128: 2D only, 2; 64: none, 2), RMS norm, SiLU, `conv_out` to 12 channels and
the 2x2 unpatchify. Residual blocks are RMS norm (eps 1e-8, no gain), SiLU (ReLU in the blocks
after an upsampler, `is_upsampler_modified`), 3x3x3 convolution, twice, plus the input (through
`norm3` (eps 1e-6) and a 1x1x1 convolution when the width changes). A 3D upsampler is a 3x1x1
time convolution to twice the channels read as two frames (the first chunk's very first frame
dropped), then nearest 2x and a 3x3 convolution.

It is not causal: every 3D convolution repeats the first and last frames for its time padding,
and the latents are decoded in windows (`_sliding_window_decode`): with `t` latent frames padded
(the last repeated) to `7 + 7 k`, the first window is latent frames 0..8 (its last 4 output
frames dropped), then 6..15, 13..22, ... each with one latent frame of context on either side (4
output frames dropped at each end; the last window has no right context). The windows are the
reference's, so the output is the reference's (a different window size would change it). Inside a
window the frames flow through the layers one at a time: a layer emits frame `t` once it has
frame `t + 1`, so at most a few frames per layer are in memory instead of the window's 36 frames
at every layer (at 1088x1920 a 64-channel tensor of a window is 4.8 GB).

The pipeline runs TurboVAED in bfloat16 (weights and activations); here the weights are its
bfloat16 roundings (kernels and biases) and the activations float32.

### Verification

Tiny random weights (`tools/magi2_vae_tiny.py`, run against MAGI-2-preview's own modules on the
CPU, fixtures in `tests/data/magi2_vae/`, 0.74 MB): a Wan2.2 VAE of width 2 / 4 latent
channels as a `.pth` (9- and 1-frame encodes at 32x48, a 3-latent-frame decode), and a TurboVAED
of blocks `[4, 4, 8, 8]` with windows of 3 then 2, as safetensors and as a preview-layout
checkpoint (`ema_state_dict.module.*` with optimizer state), decoding 5 latent frames (two
windows) and 2 (one padded window). `cargo test --lib magi2`: max |diff| over the largest |value|
2.7e-6 (encode), 2.9e-5 (Wan decode, spread over every frame), 2.3e-6 (TurboVAED, both files).

The released weights against the reference on the same weights (`tools/magi2_vae_real.py`, then
`examples/magi2_vae_check.rs`; PyTorch 2.16 CPU, a synthetic 33-frame 256x256 clip, its 9 latent
frames; PSNR on `[0, 1]`):

| | max abs | rel L2 | PSNR |
|---|---|---|---|
| Wan2.2 encode (latents) vs float32 reference | 3.6e-5 | 4.2e-6 | |
| Wan2.2 decode vs float32 reference | 2.0e-5 | 2.2e-6 | 126.4 dB |
| TurboVAED vs float32 reference on the bf16 weights | 6.0e-6 | 7.5e-7 | 135.7 dB |
| TurboVAED vs the pipeline's bfloat16 run | 1.8e-2 | 2.6e-3 | 64.7 dB |
| Wan2.2 encode + Wan2.2 decode vs the input clip | | | 39.6 dB |
| Wan2.2 encode + TurboVAED vs the input clip | | | 38.1 dB |

Both TurboVAED releases give the same numbers.

### On the GPU

On CUDA, TurboVAED's decode runs whole on the device (`cuda_vae`'s engine, the frames
kept on the card, weights as float16 times a power of two per layer (exact for the bf16 weights),
activations as two halves; `OXINFER_MAGI2_VAE_GPU=0` keeps it on the host). The norms are
`vrms` with an epsilon and a ReLU variant. The decode streams its output frames to the caller
one at a time, so neither the device nor the host holds the clip. The Wan2.2 VAE has no
whole-pass device path yet: its convolutions go to the accelerator layer by layer (`Conv::forward`,
float32 products), the rest on the host. On Metal both run that way (no whole-pass Metal engine
for these networks yet): the convolutions on the GPU one layer at a time, the frames on the host.

Device against host on the tiny decoder (`turbo_vaed::dev::tests::device_matches_host`, two
windows and a padded one): max |diff| 3.3e-6. On the released weights at 256x256
(`magi2_vae_check`, RTX 5080): TurboVAED 2.3e-6 max abs against the float32 reference (143.6 dB),
64.7 dB against the pipeline's bfloat16 run; the Wan2.2 encode and decode as on the CPU (3.6e-5,
2.1e-5).

### Speed

mizuki (Threadripper 9970X, RTX 5080 16 GB), `magi2_vae_check`:

| | CPU | CUDA | PyTorch 2.16 CPU (16 threads) |
|---|---|---|---|
| Wan2.2 encode, 33 frames 256x256 | 32.9 s | 8.0 s (per layer) | 4.8 s |
| Wan2.2 decode, 9 latent frames to 256x256 | 100.0 s | 17.0 s (per layer) | 22.4 s |
| TurboVAED, 9 latent frames to 33 frames 256x256 | 39.6 s | 0.80 s | 8.1 s (float32), 6.8 s (bfloat16) |
| Wan2.2 encode, one 512x896 image | | 1.8 s (per layer) | |
| Wan2.2 encode, one 1088x1920 image | | 16.8 s (per layer) | |
| TurboVAED, 15 latent frames to 57 frames 1088x1920 | | 23.7 s | |
| TurboVAED, 63 latent frames to 249 frames 1088x1920 (10 s at 25 fps) | | 79.2 s | |

Mac Studio M3 Ultra, Metal (per layer), against its own CPU path:

| | Metal | CPU | Metal vs CPU |
|---|---|---|---|
| TurboVAED, 3 latent frames to 9 frames 256x256 | 2.13 s | 7.83 s | max abs 5.0e-4, 95.0 dB |
| TurboVAED, 15 latent frames to 57 frames 1088x1920 | 176.9 s | | |
| Wan2.2 encode, 5 frames 256x256 / decode | 0.56 s / 1.10 s | | max abs 4.1e-4 / 3.0e-3 |
| Wan2.2 encode, one 512x896 image / decode | 0.54 s / 1.46 s | | |

The 1088x1920 TurboVAED decodes take 11.9 GB of device buffers (the pass's high-water mark,
whatever the length). `OXINFER_VAE_GPU_HALF=1` (one float16 product a step) is only 10% faster
(21.2 s for the 15 frames) for 1.4e-3 max abs (90.0 dB against the float32 reference), so the
default stays. The Wan2.2 decode of one latent frame at 1088x1920 needs more than 12 GB of host
memory (four frames of 256 channels at 544x960 per tensor); MAGI-2 decodes with TurboVAED.

### Not done

- A whole-pass device path for the Wan2.2 VAE (CUDA: its float32 layers would need the engine's
  float32 kernel, which `Conv::rows_f32` does not hand over for split layers; the `AvgDown3D` /
  `DupUp3D` shortcuts and the attention would go through the host), and Metal engines for both
  networks (Metal runs them layer by layer).
- Spatial tiling for the Wan2.2 decode at 1088x1920 (TurboVAED is MAGI-2's decoder; the Wan2.2
  decode is there for checks and for latents of other Wan2.2 models).
- The CPU path is 4 to 7 times slower than PyTorch's on the same machine (float32 as bf16 pairs
  for the Wan2.2 VAE, unfolded convolutions).

## Audio VAE

Both MAGI-2 models carry their soundtrack as latents of 64 channels; an Oobleck autoencoder
(Stable Audio's convolutional VAE: SnakeBeta activations, weight-normalized convolutions, no
attention in the networks) turns them into stereo 44.1 kHz audio. Code: `src/magi2/audio_vae.rs`,
`src/magi2/ear_vae.rs`, CPU only (fast enough, see Speed).

| Model | Audio VAE | Code ported from (license) | Samples per latent |
|---|---|---|---|
| `sand-ai/MAGI-2-preview` | Stable Audio Open 1.0's autoencoder, `stable-audio-open-1.0/model.safetensors` (`pretransform.model.*` only, 0.62 GB of the 4.9 GB file) + `model_config.json` | MAGI-2-preview `inference/model/sa_audio_vae.py`, `inference/pipeline/audio_decoder.py` (Apache-2.0, from stable-audio-tools) | 2048 |
| `sand-ai/MAGI-2` | εar-VAE, `earlab/EAR_VAE` `pretrained_weight/ear_vae_44k.pyt` (0.59 GB, a `torch.save` state dict) | earlab's own code, `model/{ear_vae,autoencoders,transformer}.py` of github.com/Eps-Acoustic-Revolution-Lab/EAR_VAE (Apache-2.0; read from the copy in the earlab/EAR_VAE model repo, whose card and weights are Apache-2.0 too) | 1024 |

εar-VAE is the same Oobleck encoder / decoder (strides 2, 4, 4, 4, 8 instead of 2, 4, 4, 8, 8)
plus a two-block transformer over the latents before the decoder (width 64, two heads of 32 with
rotary embeddings, bias-free LayerNorms, SwiGLU of 256). The encoders' posterior mean is what
`encode` returns (`encode_posterior` gives the standard deviation as well, for sampling).

API (`oxinfer::magi2`):

```rust
// MAGI-2-preview
let vae = audio_vae::SaoAudioVae::load(Path::new("stable-audio-open-1.0"))?; // or load_decoder
let pcm = vae.decode(&latents)?;          // [64, t] -> [2, t * 2048], channel-major
let pcm = vae.decode_rows(&rows)?;        // [t, 64] (the DiT's audio tokens) -> [2, t * 2048]
let pcm = vae.decode_preview(&rows)?;     // the pipeline's decode_audio: then the 441/512 stretch
let z = vae.encode(&pcm)?;                // [2, n] -> [64, ceil(n / 2048)]
// MAGI-2
let vae = ear_vae::EarVae::load(Path::new("ear_vae/pretrained_weight/ear_vae_44k.pyt"))?;
let pcm = vae.decode(&latents)?;          // [64, t] -> [2, t * 1024]
let pcm = vae.decode_normalized(&x)?;     // x * stats.std + stats.mean first
let z = vae.encode_normalized(&pcm)?;     // (mean - stats.mean) / stats.std
```

Notes:
- The preview's pipeline counts 25 audio latents per second (`audio_latent_fps`), that is
  51 200 decoded samples per second, and shortens the decoded waveform to 44.1 kHz with
  `scipy.signal.resample(audio, int(n * 441 / 512))` (an FFT resampling, ported exactly:
  `audio_vae::resample_fft`). Its `SA_RESCALE_MEAN` / `SA_RESCALE_STD` are 0 / 1, so no rescale.
- MAGI-2's `audio_latent_stats.safetensors` (`mean`, `std`, 64 values each, from sand-ai/MAGI-2)
  is loaded as `ear_vae::LatentStats` (picked up by `EarVae::load` when it sits beside the
  checkpoint or in its parent folder). How MAGI-2 applies it is **inferred**, not read from its
  code (its license keeps it out of this port): per channel, `(z - mean) / std` after encoding and
  `x * std + mean` before decoding, as the preview does with its identity rescale. Whether MAGI-2
  also time-stretches like the preview is unknown.
- The checkpoint of Stable Audio Open holds the whole model (745 tensors, the 4.2 GB diffusion
  transformer included); only the 365 `pretransform.model.*` tensors are read. They are contiguous
  in the file, so the parity run fetched just that byte range (HTTP Range) into a 0.62 GB file of
  the same names.
- Audio given to `encode` is zero-padded to whole latents (the reference's convolutions would drop
  the remainder instead).

Parity, CPU float32:
- Tiny random weights (`tools/magi2_audio_tiny.py` against the preview's `sa_audio_vae.py` and
  earlab's code; fixtures `tests/data/magi2_audio_{sao,ear}_tiny.safetensors`; tests
  `magi2::audio_vae::tests`, `magi2::ear_vae::tests`): decoder, encoder posterior, the 441/512
  stretch against scipy, an ELU / tanh variant, the latent transformer alone, the statistics.
- Real weights on mizuki (`tools/magi2_audio_ref.py`, then
  `cargo run --release --example magi2_audio_check -- sao|ear MODEL DIR`): 9.98 s of a real
  stereo music clip (440 320 samples, 215 SAO latents / 430 εar-VAE latents), encoded, and the
  reference's latents decoded by both:

| | encode vs torch (max abs, SNR) | decode vs torch (max abs, SNR) | round trip vs the clip (SNR) |
|---|---|---|---|
| Stable Audio Open | 2.7e-6, 127.2 dB | 2.8e-6, 120.8 dB | 6.13 dB (torch: 6.13 dB) |
| εar-VAE | 3.0e-4, 96.1 dB | 1.4e-6, 125.2 dB | 11.63 dB (torch: 11.63 dB) |
| `decode_preview` vs torch + scipy | | 2.7e-6, 120.6 dB | |

(Waveform SNR is a harsh measure for GAN-trained VAEs, which do not keep the phase; the point is
that ours equals the reference's.)

Speed (mizuki, Threadripper 9970X, shared with other jobs at a load of ~20; release build, CPU,
the same 9.98 s clip; median of 3): Stable Audio Open decodes in 1.47 s (encodes in 1.29 s),
`decode_preview` of the same latents with the stretch 1.73 s; εar-VAE decodes in 1.55 s (encodes
in 1.34 s). PyTorch 2.16 CPU (32 threads) takes 3.39 s and 3.56 s for the same decodes. Peak RSS
of a check run (both networks loaded, 10 s of audio) is 1.5 GB. At ~0.15 s per second of audio
the decode is a small part of a clip's generation, so there is no CUDA / Metal path; one would
follow `src/cuda_ltx_voc.rs` (the convolutions as GEMMs over device buffers).
