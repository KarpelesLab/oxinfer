//! MAGI-2-preview's whole transformer against the reference, one layer at a time, on a real
//! batch (`tools/magi2_layers_ref.py` writes the reference's side):
//!
//! ```text
//! # 1. A real batch: the prompt's and the negative prompt's text rows, and the guided
//! #    sampling's inputs at a few steps (the whole-pass session, Q4 experts), plus the
//! #    session's velocities there.
//! magi2_parity prep RELEASE_DIR steps.safetensors [WxH] [SECONDS] [STEPS] [SAVE_STEPS] [PROMPT]
//! # 2. The reference on step k of it (CPU, one layer loaded at a time).
//! python -I tools/magi2_layers_ref.py --ref MAGI-2-preview --model RELEASE_DIR/preview \
//!     --inputs steps.safetensors --step k --out refk
//! # 3. Ours on the same rows, every layer against the reference's.
//! magi2_parity layers RELEASE_DIR/preview steps.safetensors k refk [q4|q8|bf16] [cpu,layer,session]
//! ```
//!
//! `magi2_parity audio RELEASE_DIR FILE.safetensors [NAME]` decodes an audio latent (`audio` or
//! NAME, `[l, 64]`) with Stable Audio Open's VAE and prints its RMS and peak, next to the same
//! for a latent of unit Gaussian noise of that length.
//!
//! `layers` loads one layer at a time (bounded memory, any `--quant` of the experts) and runs it
//! on each path: `cpu` (the host), `layer` (the layer-by-layer CUDA path: the backend's GEMMs and
//! MoE kernels, the rest on the host), `session` (the whole-pass CUDA session, here over the one
//! layer; chained it is the whole pass: the residual between layers is f32 on both sides). Per
//! layer and path: the error against the reference's output of that layer from the reference's
//! input to it ("teacher-forced": the layer's own error) and from the path's own previous output
//! ("free": what a whole forward accumulates), and for the MoE layers the routed selections'
//! agreement with the reference's and the reference's margins at the head-rows that differ. At the
//! end, the post-adapter's velocities and the guided x0 predictions of each path's free run.

use anyhow::{Context, Result, bail};
use oxinfer::magi2::config::{DitConfig, SampleConfig};
use oxinfer::magi2::data::{self, Dims, Item};
use oxinfer::magi2::dit::Packed;
use oxinfer::magi2::dit::{self, Dit, dev::Opts};
use oxinfer::magi2::pipeline::{NEGATIVE_PROMPT, Noise};
use oxinfer::magi2::sampler::{self, UniPc};
use oxinfer::magi2::text::TextEncoder;
use oxinfer::magi2::tiny::Tensors;
use oxinfer::model::Quant;
use oxinfer::safetensors::ModelFiles;
use std::path::{Path, PathBuf};
use std::time::Instant;

const PROMPT: &str =
    "A red fox trots through fresh snow in a quiet pine forest at dawn, its breath visible in the cold air, soft crunching footsteps.";

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    oxinfer::gpu::init(&oxinfer::platform::detect(), oxinfer::platform::DevicePref::Auto)?;
    eprintln!("[device: {}]", oxinfer::gpu::active().map_or("cpu", |b| b.name()));
    match a.get(1).map(String::as_str) {
        Some("prep") => prep(&a[2..]),
        Some("layers") => layers(&a[2..]),
        Some("audio") => audio(&a[2..]),
        _ => bail!("usage: magi2_parity prep|layers ... (see the source's docs)"),
    }
}

/// The batch's packing (the guided pair: prompt, then negative prompt) and its dims.
struct Batch {
    video: Vec<f32>,
    audio: Vec<f32>,
    text: Vec<f32>,
    null: Vec<f32>,
    t: f32,
    d: Dims,
}

impl Batch {
    fn packed(&self) -> Packed {
        let items = [
            Item {
                video: &self.video,
                audio: &self.audio,
                text: &self.text,
                images: &[],
                t: self.t,
            },
            Item {
                video: &self.video,
                audio: &self.audio,
                text: &self.null,
                images: &[],
                t: self.t,
            },
        ];
        data::pack_preview(&items, &self.d)
    }

    /// The guided video and audio velocities of the packed output `out`, and the x0
    /// predictions `x - sigma v`.
    fn x0(&self, out: &[f32], p: &Packed, sigma: f32) -> (Vec<f32>, Vec<f32>) {
        let s = SampleConfig::preview();
        let cout = self.d.c.max(self.d.audio_c);
        let mut br = data::unpack_preview(out, cout, p, &self.d);
        let (vu, au) = br.pop().unwrap();
        let (vc, ac) = br.pop().unwrap();
        let (vv, va) = (sampler::cfg(&vc, &vu, s.video_cfg), sampler::cfg(&ac, &au, s.audio_cfg));
        (
            self.video.iter().zip(&vv).map(|(x, v)| x - sigma * v).collect(),
            self.audio.iter().zip(&va).map(|(x, v)| x - sigma * v).collect(),
        )
    }
}

fn dims(cfg: &DitConfig, t: usize, h: usize, w: usize) -> Dims {
    Dims {
        c: cfg.video_in,
        t,
        h,
        w,
        audio_c: cfg.audio_in,
        text_dim: cfg.text_in,
        time_channels: cfg.time_channels,
    }
}

fn prep(a: &[String]) -> Result<()> {
    let root = PathBuf::from(a.first().context("RELEASE_DIR")?);
    let out = PathBuf::from(a.get(1).context("OUT")?);
    let (w, h) = a.get(2).map_or(Ok((448, 256)), |s| -> Result<_> {
        let (w, h) = s.split_once('x').context("WxH")?;
        Ok((w.parse()?, h.parse()?))
    })?;
    let seconds: f32 = a.get(3).map_or(Ok(2.0), |s| s.parse())?;
    let steps: usize = a.get(4).map_or(Ok(20), |s| s.parse())?;
    let save: Vec<usize> = a
        .get(5)
        .map_or("0,5,10,15,19", String::as_str)
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect();
    let prompt = a.get(6).map_or(PROMPT, String::as_str);
    let t0 = Instant::now();
    let te = TextEncoder::new(&root.join("text_encoder"))?;
    let mut enc = te.encode(&[prompt, NEGATIVE_PROMPT], Quant::Bf16)?;
    let (null, text) = (enc.pop().unwrap(), enc.pop().unwrap());
    eprintln!(
        "[text: {} and {} rows in {:.1}s]",
        text.len() / 5120,
        null.len() / 5120,
        t0.elapsed().as_secs_f64()
    );
    let files = ModelFiles::open(&root.join("preview"), false)?;
    let cfg = DitConfig::from_files(&files, DitConfig::preview())?;
    let mut s = SampleConfig::preview();
    s.steps = steps;
    let (lt, at) = s.lengths(seconds);
    let d = dims(&cfg, lt, h / s.spatial_stride, w / s.spatial_stride);
    let mut noise = Noise::new(42);
    let mut b = Batch {
        video: noise.gauss(d.c * d.t * d.h * d.w),
        audio: noise.gauss(at * d.audio_c),
        text,
        null,
        t: 0.0,
        d,
    };
    let dit = Dit::load_with(cfg.clone(), &files, Quant::Bf16, Quant::Q4, None)?;
    let mut tens = Tensors::default();
    let (mut sv, mut sa) = (UniPc::new(s.steps, s.shift), UniPc::new(s.steps, s.shift));
    let cout = cfg.video_in.max(cfg.audio_in);
    for i in 0..sv.steps() {
        b.t = sv.timesteps[i] as f32 / 1000.0;
        let p = b.packed();
        let t1 = Instant::now();
        let (out, on) = dit.forward_on(&p, Some(Opts::from_env()))?;
        eprintln!(
            "[step {i}: t {:.4}, {} tokens, session {on}, {:.2}s]",
            b.t,
            p.len(),
            t1.elapsed().as_secs_f64()
        );
        if save.contains(&i) {
            let d = &b.d;
            tens.put(&format!("s{i}.video"), &[d.c, d.t, d.h, d.w], b.video.clone());
            tens.put(&format!("s{i}.audio"), &[b.audio.len() / d.audio_c, d.audio_c], b.audio.clone());
            tens.put(&format!("s{i}.t"), &[1], vec![b.t]);
            tens.put(&format!("s{i}.sigma"), &[1], vec![sv.sigmas[i]]);
            tens.put(&format!("s{i}.out"), &[p.len(), cout], out.clone());
        }
        let s2 = SampleConfig::preview();
        let mut br = data::unpack_preview(&out, cout, &p, &b.d);
        let (vu, au) = br.pop().unwrap();
        let (vc, ac) = br.pop().unwrap();
        b.video = sv.step(&sampler::cfg(&vc, &vu, s2.video_cfg), &b.video);
        b.audio = sa.step(&sampler::cfg(&ac, &au, s2.audio_cfg), &b.audio);
    }
    let d = &b.d;
    tens.put("text", &[b.text.len() / d.text_dim, d.text_dim], b.text.clone());
    tens.put("null", &[b.null.len() / d.text_dim, d.text_dim], b.null.clone());
    tens.put("video", &[d.c, d.t, d.h, d.w], b.video.clone());
    tens.put("audio", &[b.audio.len() / d.audio_c, d.audio_c], b.audio.clone());
    tens.write(&out)?;
    eprintln!("[wrote {} in {:.1}s]", out.display(), t0.elapsed().as_secs_f64());
    Ok(())
}

/// rel L2 of `a` against `b`, its largest |difference| over the largest |b|, and the median
/// over rows of `n` of each row's rel L2.
fn err(a: &[f32], b: &[f32], n: usize) -> (f64, f64, f64) {
    let (mut d, mut w, mut mx, mut mb) = (0f64, 0f64, 0f64, 0f64);
    let mut rows = Vec::with_capacity(a.len() / n);
    for (ra, rb) in a.chunks(n).zip(b.chunks(n)) {
        let (mut rd, mut rw) = (0f64, 0f64);
        for (&x, &y) in ra.iter().zip(rb) {
            let e = (x - y) as f64;
            rd += e * e;
            rw += (y as f64).powi(2);
            mx = mx.max(e.abs());
            mb = mb.max(y.abs() as f64);
        }
        d += rd;
        w += rw;
        rows.push((rd / rw.max(1e-30)).sqrt());
    }
    rows.sort_by(f64::total_cmp);
    (
        (d / w.max(1e-30)).sqrt(),
        mx / mb.max(1e-30),
        rows.get(rows.len() / 2).copied().unwrap_or(0.0),
    )
}

/// The rows `which` of `x` (rows of `n`).
fn rows(x: &[f32], which: &[usize], n: usize) -> Vec<f32> {
    which.iter().flat_map(|&r| x[r * n..(r + 1) * n].iter().copied()).collect()
}

#[derive(Clone, Copy, PartialEq)]
enum Path_ {
    Cpu,
    Layer,
    Session,
}

impl Path_ {
    fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Layer => "layer",
            Self::Session => "session",
        }
    }
}

/// Each head-row's experts (within the head, sorted), token order: `[t][heads]`.
type Sel = Vec<Vec<[u16; 8]>>;

/// One layer on `path` from the residual `s` (token order); its output and its selections (for
/// an MoE layer).
fn run(dit: &Dit, pr: &dit::Probe, s: &[f32], path: Path_, moe: Option<(usize, usize, usize)>) -> Result<(Vec<f32>, Option<Sel>)> {
    let perm = dit.probe_perm(pr);
    let t = perm.len();
    let to_sel = |flat: &[u32], nh: usize, ne: usize, k: usize| -> Sel {
        let mut sel = vec![vec![[u16::MAX; 8]; nh]; t];
        for (r, &tok) in perm.iter().enumerate() {
            for h in 0..nh {
                let mut v: Vec<u16> = flat[(r * nh + h) * k..(r * nh + h + 1) * k]
                    .iter()
                    .map(|&e| (e as usize % ne) as u16)
                    .collect();
                v.sort_unstable();
                sel[tok][h][..k].copy_from_slice(&v);
            }
        }
        sel
    };
    match path {
        Path_::Cpu | Path_::Layer => {
            dit::capture_routes(moe.is_some());
            let (out, _) = if path == Path_::Cpu {
                oxinfer::gpu::on_cpu(|| dit.probe_layers(pr, s, None))
            } else {
                dit.probe_layers(pr, s, None)
            };
            let routes = dit::take_routes();
            dit::capture_routes(false);
            let sel = match (moe, routes) {
                (Some((nh, ne, k)), Some(r)) if !r.is_empty() => {
                    let flat: Vec<u32> = r.iter().flat_map(|row| row.iter().map(|&(e, _)| e as u32)).collect();
                    if flat.len() != t * nh * k {
                        bail!("{} selections for {t} rows", flat.len());
                    }
                    Some(to_sel(&flat, nh, ne, k))
                }
                _ => None,
            };
            Ok((out, sel))
        }
        Path_::Session => {
            let o = Opts {
                on: true,
                chunk: 0,
                split_attention: false,
                ..Opts::from_env()
            };
            let (out, on) = dit.probe_layers(pr, s, Some(o));
            if !on {
                bail!("the session declined the layer");
            }
            let sel = match moe {
                Some((nh, ne, k)) => {
                    // The selections of the whole batch in one chunk (the default chunk keeps only
                    // the last one's); the rows' results do not depend on the chunk.
                    dit::capture_session_routes(true);
                    let (again, one) = dit.probe_layers(pr, s, Some(Opts { chunk: t, ..o }));
                    let flat = dit::take_session_routes().unwrap_or_default();
                    dit::capture_session_routes(false);
                    if !one || flat.len() < t * nh * k {
                        // (One chunk of every row may not fit on the card: no selections then.)
                        eprintln!("  (no session selections: the one-chunk pass declined)");
                        None
                    } else {
                        let (l2, _, _) = err(&again, &out, 1 << 20);
                        if l2 != 0.0 {
                            eprintln!("  (the session over one chunk moved the layer's output by rel L2 {l2:.2e})");
                        }
                        Some(to_sel(&flat[..t * nh * k], nh, ne, k))
                    }
                }
                None => None,
            };
            Ok((out, sel))
        }
    }
}

/// Agreement of `a` with the reference's `r`: head-rows with the same set, slots that differ,
/// and the reference's margins (median, and the median over the differing head-rows).
fn agree(a: &Sel, r: &Sel, margin: &[f32], k: usize) -> (f64, f64, f64, f64) {
    let (mut same, mut rows, mut slots) = (0usize, 0usize, 0usize);
    let (mut all_m, mut diff_m) = (Vec::new(), Vec::new());
    for (t, (ra, rr)) in a.iter().zip(r).enumerate() {
        for (h, (x, y)) in ra.iter().zip(rr).enumerate() {
            rows += 1;
            let m = margin[t * ra.len() + h];
            all_m.push(m);
            let common = x[..k].iter().filter(|e| y[..k].contains(e)).count();
            if common == k {
                same += 1;
            } else {
                slots += k - common;
                diff_m.push(m);
            }
        }
    }
    let med = |v: &mut Vec<f32>| {
        v.sort_by(f32::total_cmp);
        v.get(v.len() / 2).copied().unwrap_or(f32::NAN) as f64
    };
    (
        same as f64 / rows as f64,
        slots as f64 / (rows * k) as f64,
        med(&mut all_m),
        med(&mut diff_m),
    )
}

fn layers(a: &[String]) -> Result<()> {
    let dir = Path::new(a.first().context("PREVIEW_DIR")?);
    let inputs = ModelFiles::open_file(Path::new(a.get(1).context("INPUTS")?), false)?;
    let step: usize = a.get(2).context("STEP")?.parse()?;
    let refdir = PathBuf::from(a.get(3).context("REFDIR")?);
    let q = match a.get(4).map(String::as_str) {
        Some("bf16") => Quant::Bf16,
        Some("q8") => Quant::Q8,
        _ => Quant::Q4,
    };
    let paths: Vec<Path_> = a
        .get(5)
        .map_or("cpu,layer,session", String::as_str)
        .split(',')
        .map(|p| match p {
            "cpu" => Path_::Cpu,
            "layer" => Path_::Layer,
            _ => Path_::Session,
        })
        .collect();
    let files = ModelFiles::open(dir, false)?;
    let cfg = DitConfig::from_files(&files, DitConfig::preview())?;
    let g = |n: &str| inputs.f32(n).with_context(|| n.to_string());
    let vs = inputs.info(&format!("s{step}.video")).context("no such step")?.shape.clone();
    let b = Batch {
        video: g(&format!("s{step}.video"))?,
        audio: g(&format!("s{step}.audio"))?,
        text: g("text")?,
        null: g("null")?,
        t: g(&format!("s{step}.t"))?[0],
        d: dims(&cfg, vs[1], vs[2], vs[3]),
    };
    let sigma = g(&format!("s{step}.sigma"))?[0];
    let p = b.packed();
    let width = cfg.width();
    let base = Dit::load_with(cfg.clone(), &files, Quant::Bf16, q, Some(&[]))?;
    let (pr, s0) = base.probe(&p)?;
    let rf = |name: &str| -> Result<ModelFiles> { ModelFiles::open_file(&refdir.join(name), false) };
    let ref_embed = rf("embed.safetensors")?.f32("x")?;
    let (l2, mx, _) = err(&s0, &ref_embed, width);
    println!(
        "magi2 parity: step {step} (t {:.4}), {} tokens, experts {q:?}; pre-adapter rel L2 {l2:.2e} max {mx:.2e}",
        b.t,
        p.len()
    );
    println!(
        "layer kind path       tf_relL2  tf_max   tf_med   free_relL2 free_max free_med  sel_same slots_diff margin_med margin_flip  ms"
    );
    let audio_rows: Vec<usize> = (0..p.len()).filter(|&t| p.modality[t] == oxinfer::magi2::nn::AUDIO).collect();
    let mut own: Vec<Vec<f32>> = vec![s0.clone(); paths.len()];
    let mut ref_prev = ref_embed;
    for l in 0..cfg.layers {
        let t0 = Instant::now();
        let dit = Dit::load_with(cfg.clone(), &files, Quant::Bf16, q, Some(&[l]))?;
        let load = t0.elapsed().as_secs_f64();
        let r = rf(&format!("layer_{l:02}.safetensors"))?;
        let ref_out = r.f32("x")?;
        let moe = cfg.is_moe(l).then_some((cfg.moe.heads, cfg.moe.experts, cfg.moe.top_k));
        let ref_sel = match moe {
            Some((nh, _, k)) => {
                let flat = r.f32("routes")?;
                let mut sel = vec![vec![[u16::MAX; 8]; nh]; p.len()];
                for (t, row) in sel.iter_mut().enumerate() {
                    for (h, s) in row.iter_mut().enumerate() {
                        let mut v: Vec<u16> = flat[(t * nh + h) * k..(t * nh + h + 1) * k].iter().map(|&e| e as u16).collect();
                        v.sort_unstable();
                        s[..k].copy_from_slice(&v);
                    }
                }
                Some((sel, r.f32("margin")?))
            }
            None => None,
        };
        let kind = if moe.is_some() { "moe" } else { "dense" };
        for (pi, &path) in paths.iter().enumerate() {
            let t1 = Instant::now();
            let (tf, tf_sel) = run(&dit, &pr, &ref_prev, path, moe)?;
            let (fr, fr_sel) = run(&dit, &pr, &own[pi], path, moe)?;
            let ms = t1.elapsed().as_secs_f64() * 500.0;
            let (aud_tf, _, _) = err(&rows(&tf, &audio_rows, width), &rows(&ref_out, &audio_rows, width), width);
            let (aud_fr, _, _) = err(&rows(&fr, &audio_rows, width), &rows(&ref_out, &audio_rows, width), width);
            let (a, bm, c) = err(&tf, &ref_out, width);
            let (d, e, f) = err(&fr, &ref_out, width);
            let routes = match (&ref_sel, &tf_sel, &fr_sel, moe) {
                (Some((rs, m)), Some(ts), Some(fs), Some((_, _, k))) => {
                    let (same, slots, mm, mf) = agree(ts, rs, m, k);
                    let (fsame, fslots, _, ffm) = agree(fs, rs, m, k);
                    format!("{same:.5}/{fsame:.4} {slots:.2e}/{fslots:.2e} {mm:.2e} {mf:.2e}/{ffm:.2e}")
                }
                _ => String::new(),
            };
            println!(
                "{l:5} {kind:5} {:8} {a:9.2e} {bm:8.2e} {c:8.2e} {d:10.2e} {e:8.2e} {f:8.2e}  {routes} {ms:.0} audio {aud_tf:.2e}/{aud_fr:.2e}",
                path.name()
            );
            own[pi] = fr;
        }
        eprintln!("[layer {l}: loaded in {load:.1}s, {:.1}s in all]", t0.elapsed().as_secs_f64());
        ref_prev = ref_out;
    }
    // The post-adapter, the velocities and the guided x0 predictions.
    let ref_v = rf("out.safetensors")?.f32("out")?;
    let cout = cfg.video_in.max(cfg.audio_in);
    let (rx_v, rx_a) = b.x0(&ref_v, &p, sigma);
    let whole = inputs.f32(&format!("s{step}.out")).ok();
    for (pi, &path) in paths.iter().enumerate() {
        let v = base.probe_head(&pr, &own[pi]);
        let (l2, mx, _) = err(&v, &ref_v, cout);
        let (xv, xa) = b.x0(&v, &p, sigma);
        let (lv, _, _) = err(&xv, &rx_v, 1 << 20);
        let (la, _, _) = err(&xa, &rx_a, 1 << 20);
        println!(
            "out {:8}: velocities rel L2 {l2:.3e} (max {mx:.2e}); guided x0 video rel L2 {lv:.3e}, audio {la:.3e}",
            path.name()
        );
        if path == Path_::Session
            && q == Quant::Q4
            && let Some(w) = &whole
        {
            let (l2, mx, _) = err(&v, w, cout);
            println!("  the chained layers' session against the whole pass of `prep`: rel L2 {l2:.3e} max {mx:.2e}");
        }
    }
    if let Some(w) = &whole {
        let (l2, _, _) = err(w, &ref_v, cout);
        let (xv, xa) = b.x0(w, &p, sigma);
        let (lv, _, _) = err(&xv, &rx_v, 1 << 20);
        let (la, _, _) = err(&xa, &rx_a, 1 << 20);
        println!("out whole-pass (prep, Q4): velocities rel L2 {l2:.3e}; guided x0 video {lv:.3e}, audio {la:.3e}");
    }
    Ok(())
}

fn audio(a: &[String]) -> Result<()> {
    let root = PathBuf::from(a.first().context("RELEASE_DIR")?);
    let f = ModelFiles::open_file(Path::new(a.get(1).context("FILE")?), false)?;
    let name = a.get(2).map_or("audio", String::as_str);
    let z = f.f32(name)?;
    let dec = oxinfer::magi2::load_audio_decoder(&root.join("stable-audio-open-1.0"), oxinfer::magi2::AudioDecoderKind::StableAudio)?;
    let l = z.len() / 64;
    let stats = |z: &[f32], what: &str| -> Result<()> {
        let mean = z.iter().map(|&v| v as f64).sum::<f64>() / z.len() as f64;
        let std = (z.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / z.len() as f64).sqrt();
        let au = oxinfer::gpu::on_cpu(|| dec.decode(z, l))?;
        let all: Vec<f32> = au.channels.concat();
        let rms = (all.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / all.len().max(1) as f64).sqrt();
        let peak = all.iter().fold(0f32, |m, v| m.max(v.abs()));
        println!(
            "{what}: latent mean {mean:.3} std {std:.3}; {} channels x {} samples at {} Hz, RMS {rms:.2e} ({:.1} dB), peak {peak:.2e}",
            au.channels.len(),
            au.channels.first().map_or(0, Vec::len),
            au.rate,
            20.0 * rms.max(1e-30).log10()
        );
        Ok(())
    };
    stats(&z, name)?;
    stats(&Noise::new(7).gauss(z.len()), "unit noise")?;
    Ok(())
}
