# MAGI-2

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
