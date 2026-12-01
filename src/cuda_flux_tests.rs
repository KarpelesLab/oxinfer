//! The FLUX passes of `cuda_flux.rs` against the definitions (needs an NVIDIA GPU; passes
//! without one).

use super::*;
use crate::gpu::dit::{FluxDouble, FluxSingle};
use crate::gpu::{Backend, DeviceWeight};

fn rnd(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
}
fn f32s(n: usize, scale: f32, seed: &mut u64) -> Vec<f32> {
    (0..n).map(|_| rnd(seed) * scale).collect()
}

/// A linear layer with bf16 weights on the device.
struct TLin {
    w: Vec<u16>,
    b: Vec<f32>,
    n_out: usize,
    n_in: usize,
    dev: DeviceWeight,
}
impl TLin {
    fn new(be: &CudaBackend, n_out: usize, n_in: usize, seed: &mut u64) -> Self {
        let s = 3.0 / (n_in as f32).sqrt();
        let w: Vec<u16> = (0..n_out * n_in).map(|_| ((rnd(seed) * s).to_bits() >> 16) as u16).collect();
        let dev = be.upload(&WeightRef::Bf16(&w), n_out, n_in).expect("upload");
        Self {
            b: f32s(n_out, 0.2, seed),
            w,
            n_out,
            n_in,
            dev,
        }
    }
    fn lin(&self) -> Lin<'_> {
        Lin {
            w: WeightRef::Bf16(&self.w),
            dev: &self.dev,
            n_out: self.n_out,
            n_in: self.n_in,
            bias: Some(&self.b),
            side: None,
            side_gains: Vec::new(),
            rot: None,
        }
    }
    fn apply(&self, x: &[f64]) -> Vec<f64> {
        let mut y = Vec::with_capacity(x.len() / self.n_in * self.n_out);
        for r in x.chunks(self.n_in) {
            for (o, wr) in self.w.chunks(self.n_in).enumerate() {
                let s: f64 = r.iter().zip(wr).map(|(&a, &b)| a * f32::from_bits((b as u32) << 16) as f64).sum();
                y.push(s + self.b[o] as f64);
            }
        }
        y
    }
}

fn ln_mod(x: &[f64], d: usize, scale: &[f32], shift: &[f32]) -> Vec<f64> {
    let mut y = Vec::with_capacity(x.len());
    for r in x.chunks(d) {
        let mean = r.iter().sum::<f64>() / d as f64;
        let var = r.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / d as f64;
        let inv = 1.0 / (var + 1e-6).sqrt();
        y.extend((0..d).map(|i| (r[i] - mean) * inv * (1.0 + scale[i] as f64) + shift[i] as f64));
    }
    y
}

/// Per-head RMS norm with weights `w`, then the rotation of each pair by the row's angles.
fn rms_rope(x: &mut [f64], d: usize, hd: usize, w: &[f32], cos: &[f32], sin: &[f32], row0: usize) {
    for (r, row) in x.chunks_mut(d).enumerate() {
        for h in row.chunks_mut(hd) {
            let inv = 1.0 / (h.iter().map(|v| v * v).sum::<f64>() / hd as f64 + 1e-6).sqrt();
            for i in (0..hd).step_by(2) {
                let (a, b) = (h[i] * inv * w[i] as f64, h[i + 1] * inv * w[i + 1] as f64);
                let at = (row0 + r) * hd / 2 + i / 2;
                let (c, s) = (cos[at] as f64, sin[at] as f64);
                h[i] = a * c - b * s;
                h[i + 1] = b * c + a * s;
            }
        }
    }
}

fn attention(q: &[f64], k: &[f64], v: &[f64], nt: usize, heads: usize, hd: usize, mask: Option<&[f32]>) -> Vec<f64> {
    let d = heads * hd;
    let mut out = vec![0f64; nt * d];
    for h in 0..heads {
        for i in 0..nt {
            let s: Vec<f64> = (0..nt)
                .map(|j| {
                    let dot: f64 = (0..hd).map(|c| q[i * d + h * hd + c] * k[j * d + h * hd + c]).sum();
                    dot / (hd as f64).sqrt() + mask.map_or(0.0, |m| (m[i] * m[j]) as f64)
                })
                .collect();
            let mx = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = s.iter().map(|v| (v - mx).exp()).collect();
            let sum: f64 = e.iter().sum();
            for c in 0..hd {
                out[i * d + h * hd + c] = (0..nt).map(|j| e[j] * v[j * d + h * hd + c]).sum::<f64>() / sum;
            }
        }
    }
    out
}

fn gelu(x: &mut [f64]) {
    for v in x.iter_mut() {
        *v = 0.5 * *v * (1.0 + (0.7978845608028654 * (*v + 0.044715 * *v * *v * *v)).tanh());
    }
}

fn gated(x: &mut [f64], y: &[f64], gate: &[f32]) {
    let d = gate.len();
    for (i, (a, b)) in x.iter_mut().zip(y).enumerate() {
        *a += gate[i % d] as f64 * b;
    }
}

/// A small FLUX network with random bf16 weights: the device's passes against the definitions
/// in f64, with split and half inputs, with and without a token mask.
#[test]
fn passes_match_definition() {
    let plat = crate::platform::detect();
    let Some(g) = plat.gpus.iter().find(|g| g.kind == crate::platform::GpuKind::Cuda) else {
        return;
    };
    let be: &'static CudaBackend = match CudaBackend::new(g.index) {
        Ok(b) => Box::leak(Box::new(b)),
        Err(e) if e.to_string().starts_with("libnvrtc") => return,
        Err(e) => panic!("{e}"),
    };
    let (heads, hd, dm, cin, cj, co) = (2usize, 128usize, 512usize, 64usize, 96usize, 64usize);
    let d = heads * hd;
    let (nd, ns, nx, ni, n_out) = (2usize, 2usize, 40usize, 90usize, 70usize);
    let nt = nx + ni;
    let seed = &mut 7u64;
    let (x_emb, c_emb, proj) = (TLin::new(be, d, cin, seed), TLin::new(be, d, cj, seed), TLin::new(be, co, d, seed));
    // Per double block: [image, text] x [q, k, v, out, mlp up, mlp down].
    let mut dbl: Vec<[[TLin; 6]; 2]> = Vec::new();
    for _ in 0..nd {
        dbl.push([0, 1].map(|_| [(d, d), (d, d), (d, d), (d, d), (dm, d), (d, dm)].map(|(o, i)| TLin::new(be, o, i, seed))));
    }
    // Per single block: q, k, v, mlp, out.
    let mut sgl: Vec<[TLin; 5]> = Vec::new();
    for _ in 0..ns {
        sgl.push([(d, d), (d, d), (d, d), (dm, d), (d, d + dm)].map(|(o, i)| TLin::new(be, o, i, seed)));
    }
    let norm = |seed: &mut u64| -> Vec<f32> { (0..hd).map(|_| 1.0 + rnd(seed)).collect() };
    let dnorm: Vec<[Vec<f32>; 4]> = (0..nd).map(|_| [norm(seed), norm(seed), norm(seed), norm(seed)]).collect();
    let snorm: Vec<[Vec<f32>; 2]> = (0..ns).map(|_| [norm(seed), norm(seed)]).collect();
    let img = f32s(ni * cin, 2.0, seed);
    let txt = f32s(nx * cj, 2.0, seed);
    let mods = f32s((12 * nd + 3 * ns + 2) * d, 1.0, seed);
    let ang = f32s(nt * hd / 2, 6.0, seed);
    let (cos, sin): (Vec<f32>, Vec<f32>) = ang.iter().map(|a| (a.cos(), a.sin())).unzip();
    let mask: Vec<f32> = (0..nt).map(|i| if i < 9 || i >= nx { 1.0 } else { 0.0 }).collect();

    let reference = |mask: Option<&[f32]>| -> Vec<f64> {
        let f = |v: &[f32]| v.iter().map(|&x| x as f64).collect::<Vec<f64>>();
        // [image, text] streams.
        let mut hs = [x_emb.apply(&f(&img)), c_emb.apply(&f(&txt))];
        let rows0 = [nx, 0];
        for (i, b) in dbl.iter().enumerate() {
            let m = |s: usize, j: usize| &mods[(i * 12 + s * 6 + j) * d..][..d];
            let (mut q, mut k, mut v) = (vec![0f64; nt * d], vec![0f64; nt * d], vec![0f64; nt * d]);
            for s in 0..2 {
                let xn = ln_mod(&hs[s], d, m(s, 1), m(s, 0));
                let (r0, n) = (rows0[s] * d, hs[s].len());
                let (mut qs, mut ks) = (b[s][0].apply(&xn), b[s][1].apply(&xn));
                rms_rope(&mut qs, d, hd, &dnorm[i][2 * s], &cos, &sin, rows0[s]);
                rms_rope(&mut ks, d, hd, &dnorm[i][2 * s + 1], &cos, &sin, rows0[s]);
                q[r0..r0 + n].copy_from_slice(&qs);
                k[r0..r0 + n].copy_from_slice(&ks);
                v[r0..r0 + n].copy_from_slice(&b[s][2].apply(&xn));
            }
            let a = attention(&q, &k, &v, nt, heads, hd, mask);
            for s in 0..2 {
                let (r0, n) = (rows0[s] * d, hs[s].len());
                gated(&mut hs[s], &b[s][3].apply(&a[r0..r0 + n]), m(s, 2));
                let mut up = b[s][4].apply(&ln_mod(&hs[s], d, m(s, 4), m(s, 3)));
                gelu(&mut up);
                gated(&mut hs[s], &b[s][5].apply(&up), m(s, 5));
            }
        }
        let mut h = hs[1].clone();
        h.extend_from_slice(&hs[0]);
        for (i, b) in sgl.iter().enumerate() {
            let m = |j: usize| &mods[(12 * nd + 3 * i + j) * d..][..d];
            let xn = ln_mod(&h, d, m(1), m(0));
            let (mut q, mut k, v, mut up) = (b[0].apply(&xn), b[1].apply(&xn), b[2].apply(&xn), b[3].apply(&xn));
            rms_rope(&mut q, d, hd, &snorm[i][0], &cos, &sin, 0);
            rms_rope(&mut k, d, hd, &snorm[i][1], &cos, &sin, 0);
            let a = attention(&q, &k, &v, nt, heads, hd, mask);
            gelu(&mut up);
            let cat: Vec<f64> = (0..nt)
                .flat_map(|r| a[r * d..(r + 1) * d].iter().chain(&up[r * dm..(r + 1) * dm]).copied())
                .collect();
            gated(&mut h, &b[4].apply(&cat), m(2));
        }
        let mh = &mods[(12 * nd + 3 * ns) * d..];
        proj.apply(&ln_mod(&h[nx * d..(nx + n_out) * d], d, &mh[..d], &mh[d..]))
    };

    fn three(t: &[TLin]) -> [Lin<'_>; 3] {
        [t[0].lin(), t[1].lin(), t[2].lin()]
    }
    let model = |inputs: InputPrecision| FluxModel {
        dim: d,
        heads,
        head_dim: hd,
        x_emb: x_emb.lin(),
        ctx_emb: Some(c_emb.lin()),
        doubles: dbl
            .iter()
            .zip(&dnorm)
            .map(|(b, n)| FluxDouble {
                img_qkv: three(&b[0]),
                txt_qkv: three(&b[1]),
                norms: [&n[0], &n[1], &n[2], &n[3]],
                img_out: b[0][3].lin(),
                txt_out: b[1][3].lin(),
                img_mlp: [b[0][4].lin(), b[0][5].lin()],
                txt_mlp: [b[1][4].lin(), b[1][5].lin()],
            })
            .collect(),
        singles: sgl
            .iter()
            .zip(&snorm)
            .map(|(b, n)| FluxSingle {
                qkv: three(b),
                mlp: b[3].lin(),
                norms: [&n[0], &n[1]],
                out: b[4].lin(),
            })
            .collect(),
        proj_out: proj.lin(),
        half_attention: true,
        split_attention: false,
        inputs: Some(inputs),
    };
    let mut sess = CudaFlux::new(be).expect("the FLUX kernels");
    for (inputs, masked, tol) in [
        (InputPrecision::Split, false, 2e-5),
        (InputPrecision::Split, true, 2e-5),
        (InputPrecision::Half, false, 5e-3),
        (InputPrecision::Half, true, 5e-3),
    ] {
        let mk = masked.then_some(&mask[..]);
        let want = reference(mk);
        let inp = FluxInput {
            img: &img,
            n_img: ni,
            txt: &txt,
            n_txt: nx,
            cos: &cos,
            sin: &sin,
            mods: &mods,
            img_split: ni,
            mods2: &[],
            n_out,
            mask: mk,
        };
        let mut got = Vec::new();
        sess.run(&model(inputs), &inp, &mut got)
            .unwrap_or_else(|e| panic!("{inputs:?} mask {masked}: {e}"));
        assert_eq!(got.len(), want.len());
        let (num, den) = got
            .iter()
            .zip(&want)
            .fold((0f64, 0f64), |(n, d), (&a, &b)| (n + (a as f64 - b).powi(2), d + b * b));
        let rel = (num / den).sqrt();
        eprintln!("{inputs:?} mask {masked}: rel L2 {rel:.2e}");
        assert!(rel < tol, "{inputs:?} mask {masked}: rel L2 {rel:.2e}");
    }
    // The mask changes the result (the kernel reads it).
    let (a, b) = (reference(None), reference(Some(&mask)));
    assert!(a.iter().zip(&b).any(|(x, y)| (x - y).abs() > 1e-3));
}
