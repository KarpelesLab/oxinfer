//! The LTX parts on the accelerator against the CPU path on the same real files and fixed
//! random inputs (rel L2 and timings; `docs/ltx.md`'s CUDA numbers):
//!
//! ```text
//! ltx_cuda_check dit FILE [BLOCKS [LT LH LW NA]]  # a transformer forward: plain, STG, isolated
//! ltx_cuda_check connector FILE                   # the video and audio text connectors
//! ltx_cuda_check vae FILE T H W                   # decode of random latents, encode of a frame
//! ltx_cuda_check diffvae FILE T H W               # LTX-2.5's DiffVAE decode of random latents
//! ltx_cuda_check upsample FILE VAE T H W          # the latent upsampler
//! ltx_cuda_check audio FILE N                     # audio decoder and vocoder on N latent rows
//! ltx_cuda_check text FILE [GEMMA_DIR]            # the text encoder's states and features
//! ltx_cuda_check synth FILE                       # writes a random 2-block full-size transformer
//! ```
//!
//! FILE is a transformer file (LTX-2.5) or a checkpoint (LTX-2.3, every part in it).
//! `LTX_LORA=FILE[:STRENGTH]` attaches a LoRA switched, at that gain (the distilled LoRA's
//! form); `LTX_SKIP_CPU=1` times the device alone.

use anyhow::{Context, Result, bail};
use oxinfer::ltx;
use oxinfer::safetensors::ModelFiles;
use std::path::Path;
use std::time::Instant;

fn compare(name: &str, ours: &[f32], want: &[f32]) {
    if ours.len() != want.len() {
        println!("{name}: length {} vs {}", ours.len(), want.len());
        return;
    }
    let (mut d2, mut w2, mut mx) = (0f64, 0f64, 0f64);
    for (&a, &b) in ours.iter().zip(want) {
        let d = (a - b) as f64;
        d2 += d * d;
        w2 += (b as f64) * (b as f64);
        mx = mx.max(d.abs());
    }
    println!("{name}: rel L2 {:.3e}, max abs {:.3e}", (d2 / w2.max(1e-30)).sqrt(), mx);
}

/// `f` on the CPU (timed), unless `LTX_SKIP_CPU=1`.
fn cpu<T>(name: &str, f: impl FnOnce() -> T) -> Option<T> {
    if std::env::var("LTX_SKIP_CPU").is_ok_and(|v| v == "1") {
        return None;
    }
    let t0 = Instant::now();
    let r = oxinfer::gpu::on_cpu(f);
    println!("{name} on the CPU: {:.2} s", t0.elapsed().as_secs_f64());
    Some(r)
}

fn dev<T>(name: &str, f: impl Fn() -> T) -> T {
    let mut r = None;
    for i in 0..2 {
        let t0 = Instant::now();
        r = Some(f());
        println!(
            "{name} on the device{}: {:.2} s",
            if i == 0 { " (first)" } else { "" },
            t0.elapsed().as_secs_f64()
        );
    }
    r.unwrap()
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        bail!("usage: ltx_cuda_check dit|connector|vae|upsample|audio FILE [ARGS]");
    }
    if a[1] == "synth" {
        // LTX's sizes: video 4096 (32 heads of 128), audio 2048 (32 of 64), bf16 matrices.
        ltx::tiny::write_dit_sized_as(Path::new(&a[2]), true, (4096, 32, 128, 2048), true)?;
        return Ok(());
    }
    oxinfer::gpu::init(&oxinfer::platform::detect(), oxinfer::platform::DevicePref::Auto)?;
    let be = oxinfer::gpu::active().context("no accelerator")?;
    println!("device: {}", be.name());
    let file = Path::new(&a[2]);
    let num = |i: usize, d: usize| a.get(i).and_then(|v| v.parse::<usize>().ok()).unwrap_or(d);
    let mut rng = oxinfer::sd::ops::Rng::new(7);
    match a[1].as_str() {
        "dit" | "connector" => {
            let files = ModelFiles::open_file(file, false)?;
            let mut dit = ltx::dit::Dit::load(&files)?;
            if let Ok(l) = std::env::var("LTX_LORA") {
                let (f, s) = l
                    .rsplit_once(':')
                    .and_then(|(f, s)| Some((f, s.parse::<f32>().ok()?)))
                    .unwrap_or((&l, 1.0));
                let sw = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
                let g = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(s.to_bits()));
                ltx::lora::apply_switched(&mut dit, &[(f.into(), 1.0)], Some(&sw), Some(&g))?;
                dit.lora_switch = Some(sw);
                dit.lora_gain = Some(g);
            }
            let (d, ad) = (dit.cfg.dim(), dit.cfg.audio_dim());
            if a[1] == "connector" {
                for (video, dim) in [(true, d), (false, ad)] {
                    let feats: Vec<f32> = rng.normals(40 * dim);
                    let total = 128;
                    let c = cpu("connector", || dit.connect(video, &feats, total));
                    let g = dev("connector", || dit.connect(video, &feats, total));
                    if let Some(c) = c {
                        compare(if video { "video connector" } else { "audio connector" }, &g, &c);
                    }
                }
                return Ok(());
            }
            let blocks = num(3, dit.cfg.layers);
            dit.truncate_blocks(blocks);
            let (lt, lh, lw, na) = (num(4, 4), num(5, 8), num(6, 12), num(7, 26));
            let nv = lt * lh * lw;
            let (cin, acin) = (dit.cfg.in_channels, dit.cfg.audio_in_channels);
            let vx = rng.normals(nv * cin);
            let ax = rng.normals(na * acin);
            // i2v-style: the first latent frame clean.
            let vt: Vec<f32> = (0..nv).map(|i| if i < lh * lw { 0.0 } else { 0.6 }).collect();
            let at = vec![0.6f32; na];
            let pos = ltx::video_positions(lt, lh, lw, 24.0);
            let apos = ltx::audio_positions(na);
            let vctx = rng.normals(128 * d);
            let actx = rng.normals(128 * ad);
            println!("{blocks} blocks, {nv} video rows ({lt} x {lh} x {lw}), {na} audio rows");
            let si = |x: &'static [f32], t: &'static [f32], pos: &'static [f32], ctx: &'static [f32], kf: usize| ltx::dit::StreamIn {
                x,
                t,
                sigma: 0.6,
                pos,
                ctx,
                keyframe_rows: kf,
                slot_rows: 0..0,
                t64: None,
                sigma64: None,
            };
            let leak = |v: Vec<f32>| -> &'static [f32] { Box::leak(v.into_boxed_slice()) };
            let (vx, ax, vt, at, pos, apos, vctx, actx) = (
                leak(vx),
                leak(ax),
                leak(vt),
                leak(at),
                leak(pos),
                leak(apos),
                leak(vctx),
                leak(actx),
            );
            use ltx::dit::{Blocks, Perturb};
            let passes = [
                ("plain", Perturb::default()),
                (
                    "STG (video self-attention skipped in block 1, audio in block 0)",
                    Perturb {
                        video_self: Blocks::List(vec![1]),
                        audio_self: Blocks::List(vec![0]),
                        cross: false,
                    },
                ),
                (
                    "isolated (no audio-video cross-attention)",
                    Perturb {
                        cross: true,
                        ..Perturb::default()
                    },
                ),
            ];
            let exact = std::env::var("LTX_EXACT_ATTENTION").is_ok_and(|v| v == "1");
            dit.exact_attention = exact;
            for (name, ptb) in &passes {
                println!("-- {name}");
                let run = || dit.forward_with(&si(vx, vt, pos, vctx, lh * lw), &si(ax, at, apos, actx, 0), ptb);
                let c = cpu("forward", run);
                let g = dev("forward", run);
                if let Some((cv, ca)) = c {
                    compare("video velocity", &g.0, &cv);
                    compare("audio velocity", &g.1, &ca);
                    // LTX_JITTER=EPS: the CPU's own sensitivity, its forward with the latents
                    // times 1 +- EPS (alternating signs) against the plain one.
                    if let Some(e) = std::env::var("LTX_JITTER").ok().and_then(|v| v.parse::<f32>().ok()) {
                        let jit = |x: &[f32]| -> &'static [f32] {
                            leak(
                                x.iter()
                                    .enumerate()
                                    .map(|(i, v)| v * (1.0 + if i % 2 == 0 { e } else { -e }))
                                    .collect(),
                            )
                        };
                        let (jv, ja) = (jit(vx), jit(ax));
                        let (j0, j1) =
                            oxinfer::gpu::on_cpu(|| dit.forward_with(&si(jv, vt, pos, vctx, lh * lw), &si(ja, at, apos, actx, 0), ptb));
                        compare(&format!("CPU with the latents jittered by {e:e}, video"), &j0, &cv);
                        compare(&format!("CPU with the latents jittered by {e:e}, audio"), &j1, &ca);
                    }
                }
            }
        }
        "vae" => {
            let (t, h, w) = (num(3, 3), num(4, 4), num(5, 6));
            let files = ModelFiles::open_file(file, false)?;
            let dec = ltx::vae::VideoDecoder::load(&files)?;
            let c = dec.cfg.latent_channels;
            let lat = rng.normals(c * t * h * w);
            let cp = cpu("decode", || dec.decode(&lat, t, h, w, &mut |_, _| {}));
            let g = dev("decode", || dec.decode(&lat, t, h, w, &mut |_, _| {}));
            println!("{} frames of {}x{}", g.t, g.w, g.h);
            if let Some(cp) = &cp {
                compare("decoded frames", &g.data, &cp.data);
            }
            let enc = ltx::vae::VideoEncoder::load(&files)?;
            let n = g.t.min(9);
            let clip = ltx::vae::Vid {
                t: n,
                h: g.h,
                w: g.w,
                c: 3,
                data: g.data[..n * g.h * g.w * 3].to_vec(),
            };
            let cz = cpu("encode", || enc.encode(&clip));
            let z = dev("encode", || enc.encode(&clip));
            if let Some(cz) = cz {
                compare(&format!("encoded {n} frames"), &z.data, &cz.data);
            }
        }
        "diffvae" => {
            // The blocks on the device (`NaSession`) against the CPU's, the same latents and
            // starting noise.
            let (t, h, w) = (num(3, 2), num(4, 4), num(5, 6));
            let files = ModelFiles::open_file(file, false)?;
            let mut dec = ltx::diffvae::DiffDecoder::load(&files)?;
            let lat = rng.normals(dec.cfg.in_channels * t * h * w);
            let noise = rng.normals(dec.noise_len(t, h, w));
            let run = |dec: &ltx::diffvae::DiffDecoder| dec.decode(&lat, t, h, w, &mut |_| noise.clone(), &mut |_, _| {});
            dec.device = false;
            let cp = cpu("decode", || run(&dec));
            dec.device = true;
            let g = dev("decode", || run(&dec));
            println!("{} frames of {}x{}", g.t, g.w, g.h);
            if let Some(cp) = &cp {
                compare("decoded frames", &g.data, &cp.data);
            }
        }
        "upsample" => {
            let vae = Path::new(a.get(3).context("VAE")?);
            let (t, h, w) = (num(4, 3), num(5, 4), num(6, 6));
            let files = ModelFiles::open_file(file, false)?;
            let up = ltx::upsample::LatentUpsampler::load(&files)?;
            let vf = ModelFiles::open_file(vae, false)?;
            let (mean, std) = ltx::vae::stats_of(&vf)?;
            let c = mean.len();
            let mut v = ltx::vae::Vid::new(t, h, w, c);
            v.data = rng.normals(t * h * w * c);
            for row in v.data.chunks_mut(c) {
                for ch in 0..c {
                    row[ch] = row[ch] * std[ch] + mean[ch];
                }
            }
            let cp = cpu("upsample", || up.forward_cpu(&v));
            let g = dev("upsample", || up.forward_device(&v).expect("no device pass"));
            if let Some(cp) = cp {
                compare("upsampled", &g.data, &cp.data);
            }
        }
        "audio" => {
            let n = num(3, 126);
            let files = ModelFiles::open_file(file, false)?;
            let dec = ltx::audio::AudioDecoder::load(&files)?;
            let rows = rng.normals(n * 128);
            let cm = cpu("audio decoder", || dec.decode(&rows)).transpose()?;
            let mel = dev("audio decoder", || dec.decode(&rows).unwrap());
            if let Some(cm) = &cm {
                compare("mel", &mel, cm);
            }
            let t_mel = mel.len() / (2 * dec.mel_bins);
            let voc = ltx::audio::Vocoder::load(&files)?;
            let cw = cpu("vocoder", || voc.forward(&mel, t_mel));
            let w = dev("vocoder", || voc.forward(&mel, t_mel));
            if let Some(cw) = cw {
                compare("waveform", &w.concat(), &cw.concat());
            }
        }
        "text" => {
            // LTX-2.5: FILE the text encoder file; LTX-2.3: FILE the checkpoint, GEMMA_DIR the
            // Gemma 3 folder.
            let files = ModelFiles::open_file(file, false)?;
            let gemma = match a.get(3) {
                Some(d) => Some(ModelFiles::open(Path::new(d), false)?),
                None => None,
            };
            let enc = match (&gemma, a.get(3)) {
                (Some(g), Some(d)) => ltx::text::TextEncoder::load_split(g, Path::new(d), &files)?,
                _ => ltx::text::TextEncoder::load(&files)?,
            };
            let prompt = "A golden retriever running through a sunny meadow toward the camera, its ears flapping, \
                          late afternoon light, shallow depth of field, a gentle breeze moving the tall grass";
            let ids = enc.tokens(prompt)?;
            println!("{} tokens", ids.len());
            let h = enc.model.cfg.hidden_size;
            let c = cpu("text encoder", || enc.hidden_states(&ids));
            let g = dev("text encoder", || enc.hidden_states(&ids));
            if let Some(c) = &c {
                let mut worst = (0f64, 0usize);
                for (l, (a, b)) in g.iter().zip(c).enumerate() {
                    let (mut d, mut w) = (0f64, 0f64);
                    for (&x, &y) in a.iter().zip(b) {
                        d += ((x - y) as f64).powi(2);
                        w += (y as f64).powi(2);
                    }
                    let e = (d / w.max(1e-30)).sqrt();
                    if e > worst.0 {
                        worst = (e, l);
                    }
                }
                println!("{} hidden states: largest rel L2 {:.3e} (state {})", g.len(), worst.0, worst.1);
                let (fc, fg) = (enc.features(c, ids.len(), h), enc.features(&g, ids.len(), h));
                compare("video features", &fg.video, &fc.video);
                compare("audio features", &fg.audio, &fc.audio);
            }
        }
        m => bail!("unknown mode {m}"),
    }
    if let Some(s) = be.stats() {
        println!("{s}");
    }
    Ok(())
}
