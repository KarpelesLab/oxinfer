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
    side: Option<Box<[TLin; 2]>>,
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
            side: None,
        }
    }
    fn set_side(&mut self, be: &CudaBackend, rank: usize, seed: &mut u64) {
        let mut down = Self::new(be, rank, self.n_in, seed);
        let mut up = Self::new(be, self.n_out, rank, seed);
        down.b.fill(0.0);
        up.b.fill(0.0);
        self.side = Some(Box::new([down, up]));
    }
    fn lin(&self) -> Lin<'_> {
        Lin {
            w: WeightRef::Bf16(&self.w),
            dev: &self.dev,
            n_out: self.n_out,
            n_in: self.n_in,
            bias: Some(&self.b),
            side: self.side.as_deref().map(|[down, up]| {
                fn no_bias(mut l: Lin<'_>) -> Box<Lin<'_>> {
                    l.bias = None;
                    Box::new(l)
                }
                (no_bias(down.lin()), no_bias(up.lin()))
            }),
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
        if let Some([down, up]) = self.side.as_deref() {
            for (v, delta) in y.iter_mut().zip(up.apply(&down.apply(x))) {
                *v += delta;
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

/// FLUX.2's SwiGLU over rows of `2 n` (gate values, then values): rows of `n`.
fn swiglu(x: &[f64], n: usize) -> Vec<f64> {
    x.chunks(2 * n)
        .flat_map(|r| (0..n).map(move |i| r[i] / (1.0 + (-r[i]).exp()) * r[n + i]))
        .collect()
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
    check_passes(false, false);
}

/// The same with FLUX.2's SwiGLU MLPs.
#[test]
fn swiglu_passes_match_definition() {
    check_passes(true, false);
}

/// FLUX.1 Fill input width and HunyuanWorld-style adapters on both streams, all QKV
/// projections and the combined attention / MLP output in single blocks.
#[test]
fn lora_passes_match_definition() {
    check_passes(false, true);
}

fn check_passes(glu: bool, lora: bool) {
    let plat = crate::platform::detect();
    let Some(g) = plat.gpus.iter().find(|g| g.kind == crate::platform::GpuKind::Cuda) else {
        return;
    };
    let be: &'static CudaBackend = match CudaBackend::new(g.index) {
        Ok(b) => Box::leak(Box::new(b)),
        Err(e) if e.to_string().starts_with("libnvrtc") => return,
        Err(e) => panic!("{e}"),
    };
    let (heads, hd, dm, cj, co) = (2usize, 128usize, 512usize, 96usize, 64usize);
    let cin = if lora { 384 } else { 64 };
    let d = heads * hd;
    let (nd, ns, nx, ni, n_out) = (2usize, 2usize, 40usize, 90usize, 70usize);
    let nt = nx + ni;
    let seed = &mut 7u64;
    // The MLPs' first layers' width (SwiGLU: gate and value rows).
    let du = if glu { 2 * dm } else { dm };
    let act = |up: &mut Vec<f64>| {
        if glu {
            *up = swiglu(up, dm);
        } else {
            gelu(up);
        }
    };
    let (x_emb, c_emb, proj) = (TLin::new(be, d, cin, seed), TLin::new(be, d, cj, seed), TLin::new(be, co, d, seed));
    // Per double block: [image, text] x [q, k, v, out, mlp up, mlp down].
    let mut dbl: Vec<[[TLin; 6]; 2]> = Vec::new();
    for _ in 0..nd {
        dbl.push([0, 1].map(|_| [(d, d), (d, d), (d, d), (d, d), (du, d), (d, dm)].map(|(o, i)| TLin::new(be, o, i, seed))));
    }
    // Per single block: q, k, v, mlp, out.
    let mut sgl: Vec<[TLin; 5]> = Vec::new();
    for _ in 0..ns {
        sgl.push([(d, d), (d, d), (d, d), (du, d), (d, d + dm)].map(|(o, i)| TLin::new(be, o, i, seed)));
    }
    if lora {
        for layers in dbl.iter_mut().flatten() {
            for l in &mut layers[..4] {
                l.set_side(be, 128, seed);
            }
        }
        for layers in &mut sgl {
            for i in [0, 1, 2, 4] {
                layers[i].set_side(be, 64, seed);
            }
        }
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
                act(&mut up);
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
            act(&mut up);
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
        swiglu: glu,
    };
    let mut sess = CudaFlux::new(be).expect("the FLUX kernels");
    // (Split: 1.7e-7 to 2.0e-7 on a DGX Spark; 1.0e-6 to 1.2e-6 when the GELU was
    // `0.5 a (1 + tanhf(t))`, which the SwiGLU passes never took.)
    for (inputs, masked, tol) in [
        (InputPrecision::Split, false, 6e-7),
        (InputPrecision::Split, true, 6e-7),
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

/// `fx_gelu_w` (the MLP's activation as f32 rows) against the tanh GELU in f64 and the CPU's
/// `kernels::gelu_tanh`, value by value over gates of -8 to 8: to 5e-5 of each value, the
/// negative ones too. (As `0.5 a (1 + tanhf(t))` under the kernels' `--use_fast_math` the
/// values at gates under -2 were off by up to their own size: the sum cancels there, on a
/// tanh good to about 5e-4.)
#[test]
fn gelu_matches_definition() {
    let Some(be) = cuda() else { return };
    let Some(fx) = CudaFlux::new(be) else { return };
    assert!(be.bind());
    let (rows, n) = (3usize, 4096usize);
    let mut seed = 5u64;
    // Gates spread over -8..8, and a share of small ones.
    let x: Vec<f32> = (0..rows * n)
        .map(|i| rnd(&mut seed) * if i % 4 == 0 { 0.5 } else { 16.0 })
        .collect();
    let bias: Vec<f32> = f32s(n, 0.25, &mut seed);
    let bytes = |v: &[f32]| be.upload_bytes(v.as_ptr() as *const u8, std::mem::size_of_val(v)).unwrap();
    let (xd, bd) = (bytes(&x), bytes(&bias));
    let flag = bytes(&[0f32]);
    let mut out = 0u64;
    assert_eq!(unsafe { be.cu.cuMemAlloc_v2(&mut out, rows * n * 4) }, 0);
    assert!(be.launch(
        fx.f.gelu[1],
        ((n as u32 / 2).div_ceil(256), rows as u32),
        256,
        &mut args![xd, n as u64, bd, n as u32, out, n as u64, flag],
    ));
    let mut got = vec![0f32; rows * n];
    assert_eq!(unsafe { be.cu.cuCtxSynchronize() }, 0);
    assert_eq!(
        unsafe { be.cu.cuMemcpyDtoH_v2(got.as_mut_ptr() as *mut c_void, out, rows * n * 4) },
        0
    );
    for p in [xd, bd, out, flag] {
        unsafe { be.cu.cuMemFree_v2(p) };
    }
    let (mut worst, mut worst_cpu) = (0f64, 0f64);
    for (i, &g) in got.iter().enumerate() {
        let a = x[i] + bias[i % n];
        // (The same function as `gelu` above, in the form that keeps a negative gate's digits:
        // 0.5 (1 + tanh t) is 1 / (1 + exp(-2 t)), and in f64 too the sum is 0 from t = -19.)
        let v = a as f64;
        let want = v / (1.0 + (-2.0 * 0.7978845608028654 * (v + 0.044715 * v * v * v)).exp());
        let cpu = crate::kernels::gelu_tanh(a) as f64;
        let rel = |v: f64| (g as f64 - v).abs() / v.abs().max(1e-30);
        worst = worst.max(rel(want));
        worst_cpu = worst_cpu.max(rel(cpu));
        assert!(
            rel(want) < 5e-5,
            "gelu({a}) is {g} on the device, {want} by the definition, {cpu} on the CPU"
        );
    }
    println!("fx_gelu_w: largest relative difference {worst:.2e} from the definition, {worst_cpu:.2e} from the CPU's");
}

fn cuda() -> Option<&'static CudaBackend> {
    let plat = crate::platform::detect();
    let g = plat.gpus.iter().find(|g| g.kind == crate::platform::GpuKind::Cuda)?;
    match CudaBackend::new(g.index) {
        Ok(b) => Some(Box::leak(Box::new(b))),
        Err(e) if e.to_string().starts_with("libnvrtc") => None,
        Err(e) => panic!("{e}"),
    }
}

fn rel_l2(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (num, den) = got
        .iter()
        .zip(want)
        .fold((0f64, 0f64), |(n, d), (&a, &b)| (n + (a as f64 - b).powi(2), d + b * b));
    (num / den).sqrt()
}

/// Qwen-Image's variant of the plan against the definitions in f64: double blocks only, the
/// text tokens already embedded and not a multiple of 64, the image rows from `img_split` on
/// under the second modulation set, the head over the leading image tokens.
#[test]
fn qwen_variant_matches_definition() {
    let Some(be) = cuda() else { return };
    let (heads, hd, dm, cin, co) = (2usize, 128usize, 512usize, 64usize, 64usize);
    let d = heads * hd;
    let (nd, nx, ni, n0) = (3usize, 37usize, 90usize, 50usize);
    let nt = nx + ni;
    let seed = &mut 21u64;
    let (x_emb, proj) = (TLin::new(be, d, cin, seed), TLin::new(be, co, d, seed));
    let mut dbl: Vec<[[TLin; 6]; 2]> = Vec::new();
    for _ in 0..nd {
        dbl.push([0, 1].map(|_| [(d, d), (d, d), (d, d), (d, d), (dm, d), (d, dm)].map(|(o, i)| TLin::new(be, o, i, seed))));
    }
    let norm = |seed: &mut u64| -> Vec<f32> { (0..hd).map(|_| 1.0 + rnd(seed)).collect() };
    let dnorm: Vec<[Vec<f32>; 4]> = (0..nd).map(|_| [norm(seed), norm(seed), norm(seed), norm(seed)]).collect();
    let img = f32s(ni * cin, 2.0, seed);
    let txt = f32s(nx * d, 2.0, seed);
    let mods = f32s((12 * nd + 2) * d, 1.0, seed);
    let mods2 = f32s(6 * nd * d, 1.0, seed);
    let ang = f32s(nt * hd / 2, 6.0, seed);
    let (cos, sin): (Vec<f32>, Vec<f32>) = ang.iter().map(|a| (a.cos(), a.sin())).unzip();
    let f = |v: &[f32]| v.iter().map(|&x| x as f64).collect::<Vec<f64>>();

    // `split`: the first image row under the second set (`ni`: none).
    let reference = |split: usize| -> Vec<f64> {
        let mut hs = [x_emb.apply(&f(&img)), f(&txt)];
        let rows0 = [nx, 0];
        // Stream `s` normalized under its modulations `j` (scale) and `j - 1` (shift): the image
        // rows from `split` on under the second set.
        let norm = |hs: &[Vec<f64>; 2], i: usize, s: usize, j: usize| -> Vec<f64> {
            let m = |j: usize| &mods[(i * 12 + s * 6 + j) * d..][..d];
            let m2 = |j: usize| &mods2[(i * 6 + j) * d..][..d];
            if s == 1 {
                return ln_mod(&hs[1], d, m(j), m(j - 1));
            }
            let mut y = ln_mod(&hs[0][..split * d], d, m(j), m(j - 1));
            y.extend(ln_mod(&hs[0][split * d..], d, m2(j), m2(j - 1)));
            y
        };
        let add = |hs: &mut [Vec<f64>; 2], i: usize, s: usize, j: usize, y: &[f64]| {
            let m = |j: usize| &mods[(i * 12 + s * 6 + j) * d..][..d];
            let m2 = |j: usize| &mods2[(i * 6 + j) * d..][..d];
            if s == 1 {
                return gated(&mut hs[1], y, m(j));
            }
            let (a, b) = hs[0].split_at_mut(split * d);
            gated(a, &y[..split * d], m(j));
            gated(b, &y[split * d..], m2(j));
        };
        for (i, b) in dbl.iter().enumerate() {
            let (mut q, mut k, mut v) = (vec![0f64; nt * d], vec![0f64; nt * d], vec![0f64; nt * d]);
            for s in 0..2 {
                let xn = norm(&hs, i, s, 1);
                let (r0, n) = (rows0[s] * d, hs[s].len());
                let (mut qs, mut ks) = (b[s][0].apply(&xn), b[s][1].apply(&xn));
                rms_rope(&mut qs, d, hd, &dnorm[i][2 * s], &cos, &sin, rows0[s]);
                rms_rope(&mut ks, d, hd, &dnorm[i][2 * s + 1], &cos, &sin, rows0[s]);
                q[r0..r0 + n].copy_from_slice(&qs);
                k[r0..r0 + n].copy_from_slice(&ks);
                v[r0..r0 + n].copy_from_slice(&b[s][2].apply(&xn));
            }
            let a = attention(&q, &k, &v, nt, heads, hd, None);
            for s in 0..2 {
                let (r0, n) = (rows0[s] * d, hs[s].len());
                add(&mut hs, i, s, 2, &b[s][3].apply(&a[r0..r0 + n]));
                let mut up = b[s][4].apply(&norm(&hs, i, s, 4));
                gelu(&mut up);
                add(&mut hs, i, s, 5, &b[s][5].apply(&up));
            }
        }
        let mh = &mods[12 * nd * d..];
        proj.apply(&ln_mod(&hs[0][..n0 * d], d, &mh[..d], &mh[d..]))
    };

    fn three(t: &[TLin]) -> [Lin<'_>; 3] {
        [t[0].lin(), t[1].lin(), t[2].lin()]
    }
    let model = |inputs: InputPrecision| FluxModel {
        dim: d,
        heads,
        head_dim: hd,
        x_emb: x_emb.lin(),
        ctx_emb: None,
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
        singles: Vec::new(),
        proj_out: proj.lin(),
        half_attention: true,
        split_attention: true,
        inputs: Some(inputs),
        swiglu: false,
    };
    let mut sess = CudaFlux::new(be).expect("the FLUX kernels");
    let mut results = Vec::new();
    for (inputs, split, tol) in [
        (InputPrecision::Split, ni, 6e-7),
        (InputPrecision::Split, n0, 6e-7),
        (InputPrecision::Half, n0, 5e-3),
    ] {
        let want = reference(split);
        let inp = FluxInput {
            img: &img,
            n_img: ni,
            txt: &txt,
            n_txt: nx,
            cos: &cos,
            sin: &sin,
            mods: &mods,
            img_split: split,
            mods2: if split < ni { &mods2 } else { &[] },
            n_out: n0,
            mask: None,
        };
        let mut got = Vec::new();
        sess.run(&model(inputs), &inp, &mut got)
            .unwrap_or_else(|e| panic!("{inputs:?} split {split}: {e}"));
        let rel = rel_l2(&got, &want);
        eprintln!("{inputs:?} split {split}: rel L2 {rel:.2e}");
        assert!(rel < tol, "{inputs:?} split {split}: rel L2 {rel:.2e}");
        results.push(want);
    }
    // The second modulation set changes the result (the kernels read it).
    assert!(results[0].iter().zip(&results[1]).any(|(x, y)| (x - y).abs() > 1e-3));
}

/// Per-head RMS norm with weights `w` (no rotation).
fn rms(x: &mut [f64], hd: usize, w: &[f32]) {
    for h in x.chunks_mut(hd) {
        let inv = 1.0 / (h.iter().map(|v| v * v).sum::<f64>() / hd as f64 + 1e-6).sqrt();
        for (v, &g) in h.iter_mut().zip(w) {
            *v = *v * inv * g as f64;
        }
    }
}

/// A small Stable Diffusion 3 network with random bf16 weights against the definitions in f64:
/// a block with the second attention and QK norms, one without norms, and a last block whose
/// text stream gives its queries, keys and values only.
#[test]
fn sd3_passes_match_definition() {
    use crate::gpu::dit::{Sd3Block, Sd3Input, Sd3Model};
    let Some(be) = cuda() else { return };
    let (heads, hd, dm, co) = (4usize, 64usize, 512usize, 64usize);
    let d = heads * hd;
    let (nb, nx, ni) = (3usize, 37usize, 90usize);
    let nt = nx + ni;
    let seed = &mut 33u64;
    let proj = TLin::new(be, co, d, seed);
    // Per block: [image, text] x [q, k, v, out, mlp up, mlp down], then the second attention's
    // q, k, v, out.
    let six = |seed: &mut u64| [(d, d), (d, d), (d, d), (d, d), (dm, d), (d, dm)].map(|(o, i)| TLin::new(be, o, i, seed));
    let blk: Vec<([[TLin; 6]; 2], [TLin; 4])> = (0..nb)
        .map(|_| ([six(seed), six(seed)], [0; 4].map(|_| TLin::new(be, d, d, seed))))
        .collect();
    let norm = |seed: &mut u64| -> Vec<f32> { (0..hd).map(|_| 1.0 + rnd(seed)).collect() };
    let norms: Vec<[Vec<f32>; 6]> = (0..nb).map(|_| [0; 6].map(|_| norm(seed))).collect();
    // Block 0 has the second attention, block 1 no QK norms, the last block no text tail.
    let (has2, has_norm, has_tail) = (|i: usize| i == 0, |i: usize| i != 1, |i: usize| i + 1 < nb);
    let img = f32s(ni * d, 2.0, seed);
    let txt = f32s(nx * d, 2.0, seed);
    let mods = f32s((15 * nb + 2) * d, 1.0, seed);
    let f = |v: &[f32]| v.iter().map(|&x| x as f64).collect::<Vec<f64>>();

    let reference = || -> Vec<f64> {
        let (mut hi, mut ht) = (f(&img), f(&txt));
        for (i, (b, b2)) in blk.iter().enumerate() {
            let mi = |j: usize| &mods[(i * 15 + j) * d..][..d];
            let mt = |j: usize| &mods[(i * 15 + 9 + j) * d..][..d];
            let xi = ln_mod(&hi, d, mi(1), mi(0));
            let xi2 = ln_mod(&hi, d, mi(7), mi(6));
            let xt = ln_mod(&ht, d, mt(1), mt(0));
            let (mut q, mut k, mut v) = (vec![0f64; nt * d], vec![0f64; nt * d], vec![0f64; nt * d]);
            for (s, (x, r0)) in [(&xi, nx), (&xt, 0)].into_iter().enumerate() {
                let (mut qs, mut ks) = (b[s][0].apply(x), b[s][1].apply(x));
                if has_norm(i) {
                    rms(&mut qs, hd, &norms[i][2 * s]);
                    rms(&mut ks, hd, &norms[i][2 * s + 1]);
                }
                let n = x.len();
                q[r0 * d..r0 * d + n].copy_from_slice(&qs);
                k[r0 * d..r0 * d + n].copy_from_slice(&ks);
                v[r0 * d..r0 * d + n].copy_from_slice(&b[s][2].apply(x));
            }
            let a = attention(&q, &k, &v, nt, heads, hd, None);
            let (at, ai) = a.split_at(nx * d);
            gated(&mut hi, &b[0][3].apply(ai), mi(2));
            if has2(i) {
                let (mut q, mut k, v) = (b2[0].apply(&xi2), b2[1].apply(&xi2), b2[2].apply(&xi2));
                if has_norm(i) {
                    rms(&mut q, hd, &norms[i][4]);
                    rms(&mut k, hd, &norms[i][5]);
                }
                let a2 = attention(&q, &k, &v, ni, heads, hd, None);
                gated(&mut hi, &b2[3].apply(&a2), mi(8));
            }
            let mut up = b[0][4].apply(&ln_mod(&hi, d, mi(4), mi(3)));
            gelu(&mut up);
            gated(&mut hi, &b[0][5].apply(&up), mi(5));
            if has_tail(i) {
                gated(&mut ht, &b[1][3].apply(at), mt(2));
                let mut up = b[1][4].apply(&ln_mod(&ht, d, mt(4), mt(3)));
                gelu(&mut up);
                gated(&mut ht, &b[1][5].apply(&up), mt(5));
            }
        }
        let mh = &mods[15 * nb * d..];
        proj.apply(&ln_mod(&hi, d, &mh[..d], &mh[d..]))
    };

    fn three(t: &[TLin]) -> [Lin<'_>; 3] {
        [t[0].lin(), t[1].lin(), t[2].lin()]
    }
    let model = |inputs: InputPrecision| Sd3Model {
        dim: d,
        heads,
        head_dim: hd,
        blocks: blk
            .iter()
            .zip(&norms)
            .enumerate()
            .map(|(i, ((b, b2), n))| Sd3Block {
                img_qkv: three(&b[0]),
                txt_qkv: three(&b[1]),
                norms: has_norm(i).then(|| [&n[0][..], &n[1][..], &n[2][..], &n[3][..]]),
                img_out: b[0][3].lin(),
                txt_tail: has_tail(i).then(|| (b[1][3].lin(), [b[1][4].lin(), b[1][5].lin()])),
                attn2: has2(i).then(|| (three(b2), has_norm(i).then(|| [&n[4][..], &n[5][..]]), b2[3].lin())),
                img_mlp: [b[0][4].lin(), b[0][5].lin()],
            })
            .collect(),
        proj_out: proj.lin(),
        inputs: Some(inputs),
    };
    let want = reference();
    let mut sess = CudaFlux::new(be).expect("the FLUX kernels");
    for (inputs, tol) in [(InputPrecision::Split, 6e-7), (InputPrecision::Half, 5e-3)] {
        let inp = Sd3Input {
            img: &img,
            n_img: ni,
            txt: &txt,
            n_txt: nx,
            mods: &mods,
        };
        let mut got = Vec::new();
        sess.run_sd3(&model(inputs), &inp, &mut got)
            .unwrap_or_else(|e| panic!("{inputs:?}: {e}"));
        let rel = rel_l2(&got, &want);
        eprintln!("sd3 {inputs:?}: rel L2 {rel:.2e}");
        assert!(rel < tol, "sd3 {inputs:?}: rel L2 {rel:.2e}");
    }
}
