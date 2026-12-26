//! The LTX transformer and connector passes of `cuda_ltx.rs` against the CPU path of
//! `crate::ltx::dit` on a small random transformer (video 256 wide in two heads of 128, audio 128
//! wide in two heads of 64). They install the CUDA backend for the whole test process, so they
//! run with `OXINFER_LTX_CUDA_TEST=1` only (`cargo test --lib ltx_passes`), and pass without an
//! NVIDIA GPU.

use crate::ltx::dit::{Blocks, Dit, Perturb, StreamIn};
use crate::safetensors::ModelFiles;

fn cuda_on() -> bool {
    if std::env::var_os("OXINFER_LTX_CUDA_TEST").is_none() {
        return false;
    }
    if !crate::gpu::initialized() {
        let plat = crate::platform::detect();
        let Some(g) = plat.gpus.iter().find(|g| g.kind == crate::platform::GpuKind::Cuda) else {
            return false;
        };
        match crate::cuda::CudaBackend::new(g.index) {
            Ok(b) => crate::gpu::install(Some(Box::new(b))),
            Err(e) if e.to_string().starts_with("libnvrtc") => return false,
            Err(e) => panic!("{e}"),
        }
    }
    crate::gpu::active().is_some()
}

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
    fn v(&mut self, n: usize, s: f32) -> Vec<f32> {
        (0..n).map(|_| self.f() * s).collect()
    }
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut d, mut w) = (0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        d += ((x - y) as f64).powi(2);
        w += (y as f64).powi(2);
    }
    (d / w.max(1e-30)).sqrt()
}

/// Video and audio widths (two heads of 128 and of 64; with ConvRot, every projection's inputs a
/// multiple of its 256-wide groups: four heads each).
const D: usize = 256;
const AD: usize = 128;
const D8: usize = 512;
const AD8: usize = 256;

struct Inputs {
    vx: Vec<f32>,
    ax: Vec<f32>,
    vt: Vec<f32>,
    at: Vec<f32>,
    vpos: Vec<f32>,
    apos: Vec<f32>,
    vctx: Vec<f32>,
    actx: Vec<f32>,
    lhw: usize,
}

fn inputs(d: usize, ad: usize) -> Inputs {
    let mut r = Rng(7);
    let (lt, lh, lw) = (3, 4, 6);
    let nv = lt * lh * lw;
    let na = 20;
    // i2v-style: the first latent frame clean, the rest at the step's sigma.
    let vt = (0..nv).map(|i| if i < lh * lw { 0.0 } else { 0.7 }).collect();
    Inputs {
        vx: r.v(nv * 8, 1.0),
        ax: r.v(na * 8, 1.0),
        vt,
        at: vec![0.7; na],
        vpos: crate::ltx::video_positions(lt, lh, lw, 24.0),
        apos: crate::ltx::audio_positions(na),
        vctx: r.v(12 * d, 1.0),
        actx: r.v(12 * ad, 1.0),
        lhw: lh * lw,
    }
}

fn forward(dit: &Dit, i: &Inputs, ptb: &Perturb) -> (Vec<f32>, Vec<f32>) {
    let s = |x, t, pos, ctx, kf| StreamIn {
        x,
        t,
        sigma: 0.7,
        pos,
        ctx,
        keyframe_rows: kf,
        slot_rows: 0..0,
        t64: None,
        sigma64: None,
    };
    dit.forward_with(
        &s(&i.vx, &i.vt, &i.vpos, &i.vctx, i.lhw),
        &s(&i.ax, &i.at, &i.apos, &i.actx, 0),
        ptb,
    )
}

/// The tiny transformer's weights.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Wt {
    F32,
    /// ComfyUI's int8 ConvRot rows.
    Int8,
    /// ComfyUI's scaled FP8 (one scale per matrix).
    Fp8,
}

fn check(v23: bool, lora: bool, wt: Wt) {
    let dir = crate::testdir::path(&format!("cuda-ltx-{v23}-{lora}-{wt:?}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("dit.safetensors");
    let int8 = wt == Wt::Int8;
    let (d, ad, heads) = if int8 { (D8, AD8, 4) } else { (D, AD, 2) };
    match wt {
        Wt::Fp8 => crate::ltx::tiny::write_dit_sized_fp8(&path, v23, (d, heads, 128, ad)).unwrap(),
        _ => crate::ltx::tiny::write_dit_sized_quant(&path, v23, (d, heads, 128, ad), false, int8).unwrap(),
    }
    let files = ModelFiles::open_file(&path, false).unwrap();
    let mut dit = Dit::load(&files).unwrap();
    if lora {
        // Switched, at 0.25 as the HQ pipeline's first stage has it.
        let lp = dir.join("lora.safetensors");
        crate::ltx::tiny::write_lora_sized(&lp, d, ad).unwrap();
        let sw = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let g = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0.25f32.to_bits()));
        crate::ltx::lora::apply_switched(&mut dit, &[(lp, 1.0)], Some(&sw), Some(&g)).unwrap();
        dit.lora_switch = Some(sw);
        dit.lora_gain = Some(g);
    }
    let inp = inputs(d, ad);
    if let (Some(sw), true) = (dit.lora_switch.clone(), lora) {
        // The adapter matters: off, the device's output moves.
        dit.device = true;
        let on = forward(&dit, &inp, &Perturb::default()).0;
        sw.store(false, std::sync::atomic::Ordering::Relaxed);
        let off = forward(&dit, &inp, &Perturb::default()).0;
        sw.store(true, std::sync::atomic::Ordering::Relaxed);
        let e = rel_l2(&off, &on);
        println!("LoRA on against off: {e:.2e}");
        assert!(e > 5e-3, "the LoRA changes little: {e:.2e}");
    }
    let passes = [
        ("plain", Perturb::default()),
        (
            "STG",
            Perturb {
                video_self: Blocks::List(vec![1]),
                audio_self: Blocks::List(vec![0]),
                cross: false,
            },
        ),
        (
            "isolated",
            Perturb {
                cross: true,
                ..Perturb::default()
            },
        ),
    ];
    for exact in [false, true] {
        dit.exact_attention = exact;
        for (name, ptb) in &passes {
            dit.device = false;
            let (cv, ca) = forward(&dit, &inp, ptb);
            dit.device = true;
            let n0 = super::PASSES.load(std::sync::atomic::Ordering::Relaxed);
            let (gv, ga) = forward(&dit, &inp, ptb);
            assert_eq!(
                super::PASSES.load(std::sync::atomic::Ordering::Relaxed),
                n0 + 1,
                "the device pass did not run"
            );
            let (ev, ea) = (rel_l2(&gv, &cv), rel_l2(&ga, &ca));
            println!("v23 {v23} lora {lora} {wt:?} exact attention {exact}, {name}: video {ev:.2e}, audio {ea:.2e}");
            assert!(ev < 3e-3 && ea < 3e-3, "{name}: {ev:.2e} / {ea:.2e}");
        }
    }
    // The connectors: 7 feature rows padded to 8 with the registers.
    let mut r = Rng(3);
    for (video, dim) in [(true, d), (false, ad)] {
        let feats = r.v(7 * dim, 1.0);
        dit.device = false;
        let c = dit.connect(video, &feats, 8);
        dit.device = true;
        let n0 = super::CONN.load(std::sync::atomic::Ordering::Relaxed);
        let g = dit.connect(video, &feats, 8);
        assert_eq!(
            super::CONN.load(std::sync::atomic::Ordering::Relaxed),
            n0 + 1,
            "the device pass did not run"
        );
        let e = rel_l2(&g, &c);
        println!("connector (video {video}): {e:.2e}");
        assert!(e < 3e-3, "connector: {e:.2e}");
    }
    drop(dit);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ltx_passes_match_cpu() {
    if !cuda_on() {
        return;
    }
    check(false, false, Wt::F32);
    check(true, false, Wt::F32);
    check(false, true, Wt::F32);
    // ConvRot int8 rows (the queries' and the gates' inputs rotated), with the LoRA's side paths
    // in the rotated basis.
    check(false, true, Wt::Int8);
    // LTX-2.3's scaled FP8 rows (E4M3 on the device, the scale on the outputs), with a LoRA.
    check(true, true, Wt::Fp8);
}

/// The VAE decoder, encoder and spatial upsampler of the tiny release: their whole CUDA passes
/// (`cuda_ltx_vae.rs`) against the CPU path.
#[test]
fn ltx_vae_passes_match_cpu() {
    use crate::ltx::vae::{Vid, VideoDecoder, VideoEncoder};
    if !cuda_on() {
        return;
    }
    let dir = crate::testdir::path("cuda-ltx-vae");
    let _ = std::fs::remove_dir_all(&dir);
    crate::ltx::tiny::write_tiny_release(&dir).unwrap();
    let vf = ModelFiles::open_file(&dir.join(crate::ltx::files::VIDEO_VAE), false).unwrap();
    let dec = VideoDecoder::load(&vf).unwrap();
    let mut r = Rng(5);
    let c = dec.cfg.latent_channels;
    let (t, h, w) = (3, 2, 3);
    let lat = r.v(c * t * h * w, 1.0);
    let passes = || crate::cuda_vae::ltx::PASSES.load(std::sync::atomic::Ordering::Relaxed);
    let n0 = passes();
    let cpu = crate::gpu::on_cpu(|| dec.decode(&lat, t, h, w, &mut |_, _| {}));
    let dev = dec.decode(&lat, t, h, w, &mut |_, _| {});
    assert_eq!((dev.t, dev.h, dev.w, dev.c), (cpu.t, cpu.h, cpu.w, cpu.c));
    let e = rel_l2(&dev.data, &cpu.data);
    println!("VAE decoder: {e:.2e}");
    assert!(e < 1e-4 && e > 0.0, "decoder: {e:.2e}");

    let enc = VideoEncoder::load(&vf).unwrap();
    let mut x = Vid::new(9, 64, 96, 3);
    x.data = r.v(x.data.len(), 1.0);
    let cpu = crate::gpu::on_cpu(|| enc.encode(&x));
    let dev = enc.encode(&x);
    let e = rel_l2(&dev.data, &cpu.data);
    println!("VAE encoder: {e:.2e}");
    assert!(e < 1e-4 && e > 0.0, "encoder: {e:.2e}");

    let uf = ModelFiles::open_file(&dir.join(crate::ltx::files::SPATIAL_UPSAMPLER), false).unwrap();
    let up = crate::ltx::upsample::LatentUpsampler::load(&uf).unwrap();
    let mut z = Vid::new(3, 4, 6, c);
    z.data = r.v(z.data.len(), 1.0);
    let cpu = crate::gpu::on_cpu(|| up.forward(&z));
    let dev = up.forward_device(&z).expect("the device pass");
    let e = rel_l2(&dev.data, &cpu.data);
    println!("spatial upsampler: {e:.2e}");
    assert!(e < 1e-4 && e > 0.0, "upsampler: {e:.2e}");
    // LTX-2.3's x1.5 one (the rational resampler: 4 x 6 latents to 6 x 9).
    let xp = dir.join("x1_5.safetensors");
    crate::ltx::tiny::write_upsampler_x1_5(&xp).unwrap();
    let xf = ModelFiles::open_file(&xp, false).unwrap();
    let up = crate::ltx::upsample::LatentUpsampler::load(&xf).unwrap();
    let cpu = crate::gpu::on_cpu(|| up.forward(&z));
    let dev = up.forward_device(&z).expect("the x1.5 device pass");
    assert_eq!((dev.t, dev.h, dev.w), (cpu.t, cpu.h, cpu.w));
    let e = rel_l2(&dev.data, &cpu.data);
    println!("spatial x1.5 upsampler: {e:.2e}");
    assert!(e < 1e-4 && e > 0.0, "x1.5 upsampler: {e:.2e}");
    assert_eq!(passes(), n0 + 4, "a device pass did not run");

    // The vocoder (and its bandwidth extension) on random mel frames.
    let af = ModelFiles::open_file(&dir.join(crate::ltx::files::AUDIO_VAE), false).unwrap();
    let adec = crate::ltx::audio::AudioDecoder::load(&af).unwrap();
    let voc = crate::ltx::audio::Vocoder::load(&af).unwrap();
    // The audio decoder's whole pass (12 latent rows: 45 spectrogram rows).
    let rows = r.v(12 * adec.row_width(), 1.0);
    let n0 = passes();
    let cpu = crate::gpu::on_cpu(|| adec.decode(&rows)).unwrap();
    let dev = adec.decode(&rows).unwrap();
    assert_eq!(passes(), n0 + 1, "the audio decoder's device pass did not run");
    let e = rel_l2(&dev, &cpu);
    println!("audio decoder: {e:.2e}");
    assert!(e < 1e-4 && e > 0.0, "audio decoder: {e:.2e}");
    let t_mel = 40;
    let mel = r.v(t_mel * 2 * adec.mel_bins, 1.0);
    let n0 = super::voc::PASSES.load(std::sync::atomic::Ordering::Relaxed);
    let cpu = crate::gpu::on_cpu(|| voc.forward(&mel, t_mel)).concat();
    let dev = voc.forward(&mel, t_mel).concat();
    assert!(
        super::voc::PASSES.load(std::sync::atomic::Ordering::Relaxed) > n0,
        "the vocoder's device pass did not run"
    );
    let e = rel_l2(&dev, &cpu);
    println!("vocoder: {e:.2e} ({} samples)", dev.len());
    // (The device's layers are bf16 copies of the tiny file's float32 weights: 4e-3 of that
    // rounding; the release's weights are bf16 already.)
    assert!(e < 2e-2 && e > 0.0, "vocoder: {e:.2e}");
    let _ = std::fs::remove_dir_all(&dir);
}
