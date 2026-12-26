//! LTX-2.5 / LTX-2.3's video VAE on CUDA ([`LtxVaeSession`], `crate::ltx::vae`): the decoder and
//! encoder as whole passes of the convolutional-VAE engine ([`super::Engine`]), the clip's
//! frames in device buffers from the latents to the pixels. Each 3 x 3 x 3 convolution is the
//! engine's convolution over three input frames (the time padding: the first frame repeated
//! in front, the last one behind, or twice in front when causal), its products on the tensor
//! cores with the activations as two halves (about float32); `PixelNorm` + SiLU is the engine's
//! channel norm (`x / |x| sqrt(C)`: the reference's eps of 1e-8 on the mean square left out);
//! the depth-to-space and space-to-depth steps (`cuda_ltx_vae.cu`) rearrange whole frames.
//!
//! The latent upsamplers' group norms span every frame (the engine's statistics summed over
//! the frames' partial sums), their convolutions zero-padded in time; LTX-2.3's x1.5 one's
//! rational resampler is its 3 x 3 convolution, a 3 x 3 depth-to-space and the 5 x 5 blur at
//! stride 2 (`lv_blur`).
//!
//! Declined (the caller runs its CPU path): no CUDA backend, `OXINFER_VAE_GPU=0`, the engine's
//! own refusals (out of device memory, a kernel error).

use super::{DFrame, Engine, F, Kern, Out, Pass};
use crate::gpu::dit::{
    LtxAudioDecoder, LtxAudioRes, LtxGroupNorm, LtxUpsampler, LtxVaeConv, LtxVaeDecoder, LtxVaeEncOp, LtxVaeEncoder, LtxVaeOp,
    LtxVaeSession,
};
use anyhow::{Result, anyhow, bail};
use std::collections::HashMap;
use std::ffi::{CString, c_void};

/// Whole passes run (decodes, encodes, upsamplings) and their time.
pub(crate) static PASSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PASS_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The passes run so far, for `--profile`.
pub(crate) fn report() -> Option<String> {
    use std::sync::atomic::Ordering::Relaxed;
    let n = PASSES.load(Relaxed);
    (n > 0).then(|| {
        format!(
            "ltx vae: {n} whole passes, {:.1} ms each",
            PASS_NS.load(Relaxed) as f64 / 1e6 / n as f64
        )
    })
}

fn counted<T>(t0: std::time::Instant, r: Option<T>) -> Option<T> {
    use std::sync::atomic::Ordering::Relaxed;
    if r.is_some() {
        PASSES.fetch_add(1, Relaxed);
        PASS_NS.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
    }
    r
}

pub(crate) struct LtxVae {
    e: Engine,
    d2s: F,
    s2d: F,
    add_silu: F,
    blur: F,
    a_norm: F,
    a_up: F,
    /// `sqrt(C)` repeated C times, by C (the channel norm's gains).
    gains: HashMap<usize, Vec<f32>>,
}

// SAFETY: the kernels are driver handles of the engine's context; the session is used behind
// its owner's lock.
unsafe impl Send for LtxVae {}

/// [`crate::gpu::Backend::ltx_vae_session`] on CUDA.
pub(crate) fn session() -> Option<Box<dyn LtxVaeSession>> {
    let e = Engine::new("OXINFER_VAE_GPU")?;
    let be = crate::gpu::active()?.as_any()?.downcast_ref::<crate::cuda::CudaBackend>()?;
    let module = match be.cached_module(include_str!("cuda_ltx_vae.cu"), "ltxvae-{sm}", "cuda_ltx_vae.cu") {
        Ok(m) => m,
        Err(err) => {
            super::debug(&format!("ltx vae kernels: {err:#}"));
            return None;
        }
    };
    let get = |name: &str| -> Option<F> {
        let c = CString::new(name).ok()?;
        let mut f = std::ptr::null_mut();
        (unsafe { e.x.cuModuleGetFunction(&mut f, module, c.as_ptr()) } == 0).then_some(f)
    };
    let (d2s, s2d, add_silu, blur) = (get("lv_d2s")?, get("lv_s2d")?, get("lv_add_silu")?, get("lv_blur")?);
    let (a_norm, a_up) = (get("la_norm")?, get("la_up")?);
    Some(Box::new(LtxVae {
        e,
        d2s,
        s2d,
        add_silu,
        blur,
        a_norm,
        a_up,
        gains: HashMap::new(),
    }))
}

/// A convolution's rows as the engine takes them: `[cout][ky][kx][kt][cin]` floats from the
/// session's `[n_out][kt][ky][kx][cin]` bf16, and its bias.
fn rows_of<'a>(c: &'a LtxVaeConv<'a>, kt: usize, k: usize) -> Option<(Vec<f32>, Option<&'a [f32]>)> {
    let (cin, cout) = (c.cin, c.cout);
    let taps = k * k;
    if c.w.len() < cout * kt * taps * cin || c.bias.len() < cout {
        return None;
    }
    let mut w = vec![0f32; cout * taps * kt * cin];
    crate::kernels::for_chunks(&mut w, taps * kt * cin, cout > 16, |o, row| {
        let src = &c.w[o * kt * taps * cin..(o + 1) * kt * taps * cin];
        for t in 0..kt {
            for s in 0..taps {
                let d = &mut row[(s * kt + t) * cin..(s * kt + t + 1) * cin];
                for (v, &b) in d.iter_mut().zip(&src[(t * taps + s) * cin..(t * taps + s + 1) * cin]) {
                    *v = half::bf16::from_bits(b).to_f32();
                }
            }
        }
    });
    Some((w, Some(&c.bias[..cout])))
}

/// How a 3 x 3 x 3 convolution pads in time.
#[derive(Clone, Copy, PartialEq)]
enum TPad {
    Causal,
    Replicate,
    Zero,
}

impl LtxVae {
    fn gain(&mut self, c: usize) {
        self.gains.entry(c).or_insert_with(|| vec![(c as f32).sqrt(); c]);
    }
}

/// `PixelNorm` then SiLU over every frame.
fn norm<'p>(p: &mut Pass<'p, '_>, gains: &HashMap<usize, Vec<f32>>, x: &[DFrame<'p>], c: usize, npix: usize) -> Result<Vec<DFrame<'p>>> {
    let g = gains.get(&c).ok_or_else(|| anyhow!("no gains for {c} channels"))?;
    x.iter().map(|f| p.rms(g, f, npix, true)).collect()
}

/// The 3 x 3 x 3 convolution `c` of frames `x` (h x w) with time padding `pad`; `add`: a frame
/// added to each output frame.
#[allow(clippy::too_many_arguments)]
fn conv3<'p>(
    p: &mut Pass<'p, '_>,
    c: &LtxVaeConv,
    x: &[DFrame<'p>],
    h: usize,
    w: usize,
    pad: TPad,
    add: Option<&[DFrame<'p>]>,
    out: Out,
) -> Result<Vec<DFrame<'p>>> {
    let rows = || rows_of(c, 3, 3);
    let k = Kern {
        key: c.w.as_ptr() as usize,
        k: 3,
        cin: 3 * c.cin,
        cout: c.cout,
        pads: (1, 1),
        rows: &rows,
    };
    let t = x.len();
    let mut y = Vec::with_capacity(t);
    for o in 0..t {
        let taps: [Option<&DFrame>; 3] = match pad {
            TPad::Causal => [Some(&x[o.saturating_sub(2)]), Some(&x[o.saturating_sub(1)]), Some(&x[o])],
            TPad::Replicate => [Some(&x[o.saturating_sub(1)]), Some(&x[o]), Some(&x[(o + 1).min(t - 1)])],
            TPad::Zero => [o.checked_sub(1).map(|i| &x[i]), Some(&x[o]), x.get(o + 1)],
        };
        let (f, _, _) = p.conv_kern(&k, &taps, h, w, 1, false, add.map(|a| &a[o]), out)?;
        y.push(f);
    }
    Ok(y)
}

/// Depth-to-space of frame `x` into output frame `i1` of its time block (`sc`, `st`, `sy`, `sx`:
/// the input channel's steps by output channel, time, y and x).
#[allow(clippy::too_many_arguments)]
fn d2s<'p>(
    p: &mut Pass<'p, '_>,
    f: F,
    x: &DFrame<'p>,
    h: usize,
    w: usize,
    c: usize,
    steps: [usize; 4],
    i1: usize,
    sp: (usize, usize),
    ostride: usize,
) -> Result<DFrame<'p>> {
    let n = h * sp.0 * w * sp.1;
    let y = p.alloc(n * ostride, ostride)?;
    let (xp, xs, hu, wu, cu) = (x.buf.p + 4 * x.off as u64, x.stride as u32, h as u32, w as u32, c as u32);
    let [sc, st, sy, sx] = steps.map(|v| v as u32);
    let (i1, p2, p3, yp, os) = (i1 as u32, sp.0 as u32, sp.1 as u32, y.buf.p, ostride as u32);
    let mut a = [
        &xp as *const _ as *mut c_void,
        &xs as *const _ as *mut c_void,
        &hu as *const _ as *mut c_void,
        &wu as *const _ as *mut c_void,
        &cu as *const _ as *mut c_void,
        &sc as *const _ as *mut c_void,
        &st as *const _ as *mut c_void,
        &sy as *const _ as *mut c_void,
        &sx as *const _ as *mut c_void,
        &i1 as *const _ as *mut c_void,
        &p2 as *const _ as *mut c_void,
        &p3 as *const _ as *mut c_void,
        &yp as *const _ as *mut c_void,
        &os as *const _ as *mut c_void,
    ];
    p.go(f, ((n * ostride).div_ceil(256) as u32, 1), 256, &mut a)?;
    Ok(y)
}

/// Space-to-depth (time `p1`, space `p2` x `p3`) of frames `x0`, `x1` (h x w, c channels) into
/// a frame of `oc` channels; with `group` the channel-group means added to `add` instead.
#[allow(clippy::too_many_arguments)]
fn s2d<'p>(
    p: &mut Pass<'p, '_>,
    f: F,
    x: (&DFrame<'p>, &DFrame<'p>),
    h: usize,
    w: usize,
    c: usize,
    st: [usize; 3],
    group: usize,
    add: Option<&DFrame<'p>>,
    oc: usize,
) -> Result<DFrame<'p>> {
    let ostride = oc.next_multiple_of(32);
    let n = (h / st[1]) * (w / st[2]);
    let y = match add {
        Some(a) => a.clone(),
        None => p.alloc(n * ostride, ostride)?,
    };
    if x.0.stride != x.1.stride || x.0.off != 0 || x.1.off != 0 || add.is_some_and(|a| a.stride != ostride || a.off != 0) {
        bail!("a space-to-depth over frames of another layout");
    }
    let (x0, x1, xs, hu, wu, cu) = (x.0.buf.p, x.1.buf.p, x.0.stride as u32, h as u32, w as u32, c as u32);
    let [p1, p2, p3] = st.map(|v| v as u32);
    let (g, ap, yp, os, ocu) = (group as u32, add.map_or(0, |a| a.buf.p), y.buf.p, ostride as u32, oc as u32);
    let mut a = [
        &x0 as *const _ as *mut c_void,
        &x1 as *const _ as *mut c_void,
        &xs as *const _ as *mut c_void,
        &hu as *const _ as *mut c_void,
        &wu as *const _ as *mut c_void,
        &cu as *const _ as *mut c_void,
        &p1 as *const _ as *mut c_void,
        &p2 as *const _ as *mut c_void,
        &p3 as *const _ as *mut c_void,
        &g as *const _ as *mut c_void,
        &ap as *const _ as *mut c_void,
        &yp as *const _ as *mut c_void,
        &os as *const _ as *mut c_void,
        &ocu as *const _ as *mut c_void,
    ];
    p.go(f, ((n * ostride).div_ceil(256) as u32, 1), 256, &mut a)?;
    Ok(y)
}

/// Group norm over every frame of `x` (each `npix` pixels), then SiLU with `silu`.
fn group_norm<'p>(p: &mut Pass<'p, '_>, n: &LtxGroupNorm, x: &[DFrame<'p>], npix: usize, silu: bool) -> Result<Vec<DFrame<'p>>> {
    let c = n.w.len();
    let stride = c.next_multiple_of(32);
    if n.groups == 0 || !c.is_multiple_of(n.groups) || n.b.len() != c || x.iter().any(|f| f.off != 0 || f.stride != stride) {
        bail!("a group norm over frames of another layout");
    }
    let key = n.w.as_ptr() as usize;
    let gb = match p.st.gains.get(&key) {
        Some(g) => *g,
        None => {
            let mut v = vec![0f32; 2 * stride];
            v[..c].copy_from_slice(n.w);
            v[stride..stride + c].copy_from_slice(n.b);
            let g = p.e.keep(p.st, &v)?;
            p.st.gains.insert(key, g);
            g
        }
    };
    const CHUNK: usize = 4096;
    let per = npix.div_ceil(CHUNK).max(1);
    let nchunk = per * x.len();
    let (part, st) = (p.alloc(nchunk * n.groups * 4, 1)?, p.alloc(n.groups * 2, 1)?);
    let (su, cu, cpg, nu, ch) = (stride as u32, c as u32, (c / n.groups) as u32, npix as u32, CHUNK as u32);
    let (gr, count, eps, sl) = (n.groups as u32, (npix * x.len() * (c / n.groups)) as f64, 1e-5f32, silu as u32);
    for (i, f) in x.iter().enumerate() {
        let pp = part.buf.p + (i * per * n.groups * 16) as u64;
        p.go(
            p.e.gn_part,
            (per as u32, gr),
            256,
            &mut [
                &f.buf.p as *const _ as *mut c_void,
                &su as *const _ as *mut c_void,
                &cpg as *const _ as *mut c_void,
                &nu as *const _ as *mut c_void,
                &ch as *const _ as *mut c_void,
                &pp as *const _ as *mut c_void,
            ],
        )?;
    }
    let nc = nchunk as u32;
    p.go(
        p.e.gn_fin,
        (gr, 1),
        32,
        &mut [
            &part.buf.p as *const _ as *mut c_void,
            &nc as *const _ as *mut c_void,
            &gr as *const _ as *mut c_void,
            &count as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
            &st.buf.p as *const _ as *mut c_void,
        ],
    )?;
    let mut out = Vec::with_capacity(x.len());
    for f in x {
        let y = p.alloc(npix * stride, stride)?;
        p.go(
            p.e.gn,
            (npix.div_ceil(8) as u32, 1),
            256,
            &mut [
                &f.buf.p as *const _ as *mut c_void,
                &st.buf.p as *const _ as *mut c_void,
                &gb as *const _ as *mut c_void,
                &y.buf.p as *const _ as *mut c_void,
                &su as *const _ as *mut c_void,
                &cu as *const _ as *mut c_void,
                &cpg as *const _ as *mut c_void,
                &nu as *const _ as *mut c_void,
                &sl as *const _ as *mut c_void,
            ],
        )?;
        out.push(y);
    }
    Ok(out)
}

impl LtxVaeSession for LtxVae {
    fn decode(
        &mut self,
        m: &LtxVaeDecoder,
        lat: &[f32],
        t: usize,
        h: usize,
        w: usize,
        out: &mut Vec<f32>,
        progress: &mut dyn FnMut(usize, usize),
    ) -> bool {
        let c = m.conv_in.cin;
        if t == 0 || lat.len() != t * h * w * c || m.patch == 0 || !m.conv_out.cout.is_multiple_of(m.patch * m.patch) {
            return false;
        }
        for op in &m.ops {
            if let LtxVaeOp::Res(c1, _) = op {
                self.gain(c1.cin);
            }
        }
        self.gain(m.conv_out.cin);
        let (gains, d2sf) = (&self.gains, self.d2s);
        let pad = if m.causal { TPad::Causal } else { TPad::Replicate };
        let total = m.ops.len() + 2;
        let t0 = std::time::Instant::now();
        let r = self.e.pass(|p| {
            let hw = h * w;
            let mut x: Vec<DFrame> = (0..t)
                .map(|f| p.upload(&lat[f * hw * c..(f + 1) * hw * c], c))
                .collect::<Result<_>>()?;
            x = conv3(p, &m.conv_in, &x, h, w, pad, None, Out::Frame)?;
            progress(1, total);
            let (mut h, mut w) = (h, w);
            for (i, op) in m.ops.iter().enumerate() {
                match op {
                    LtxVaeOp::Res(c1, c2) => {
                        let n = norm(p, gains, &x, c1.cin, h * w)?;
                        let y = conv3(p, c1, &n, h, w, pad, None, Out::Frame)?;
                        drop(n);
                        let n = norm(p, gains, &y, c2.cin, h * w)?;
                        drop(y);
                        x = conv3(p, c2, &n, h, w, pad, Some(&x), Out::Frame)?;
                    }
                    LtxVaeOp::D2s(cv, st) => {
                        let y = conv3(p, cv, &x, h, w, pad, None, Out::Frame)?;
                        let prod = st[0] * st[1] * st[2];
                        let oc = cv.cout / prod;
                        let mut z = Vec::with_capacity(y.len() * st[0]);
                        for (f, yf) in y.iter().enumerate() {
                            for i1 in 0..st[0] {
                                if st[0] == 2 && f == 0 && i1 == 0 {
                                    continue;
                                }
                                let steps = [prod, st[1] * st[2], st[2], 1];
                                z.push(d2s(p, d2sf, yf, h, w, oc, steps, i1, (st[1], st[2]), oc.next_multiple_of(32))?);
                            }
                        }
                        x = z;
                        (h, w) = (h * st[1], w * st[2]);
                    }
                }
                progress(i + 2, total);
            }
            let n = norm(p, gains, &x, m.conv_out.cin, h * w)?;
            drop(x);
            let y = conv3(p, &m.conv_out, &n, h, w, pad, None, Out::Frame)?;
            drop(n);
            let pt = m.patch;
            let oc = m.conv_out.cout / (pt * pt);
            let npix = h * pt * w * pt;
            let mut v = Vec::with_capacity(y.len() * npix * oc);
            for yf in &y {
                // The patch's channels ordered (c, x, y).
                let f = d2s(p, d2sf, yf, h, w, oc, [pt * pt, 0, 1, pt], 0, (pt, pt), oc)?;
                v.extend(p.download(&f, npix, oc)?);
            }
            progress(total, total);
            Ok(v)
        });
        match counted(t0, r) {
            Some(v) => {
                *out = v;
                true
            }
            None => false,
        }
    }

    fn encode(
        &mut self,
        m: &LtxVaeEncoder,
        xin: &[f32],
        t: usize,
        h: usize,
        w: usize,
        out: &mut Vec<f32>,
        _progress: &mut dyn FnMut(usize, usize),
    ) -> bool {
        let c = m.conv_in.cin;
        if t == 0 || xin.len() != t * h * w * c {
            return false;
        }
        for op in &m.ops {
            if let LtxVaeEncOp::Res(c1, _) = op {
                self.gain(c1.cin);
            }
        }
        self.gain(m.conv_out.cin);
        let (gains, s2df) = (&self.gains, self.s2d);
        let lat = m.latent;
        let t0 = std::time::Instant::now();
        let r = self.e.pass(|p| {
            let hw = h * w;
            let mut x: Vec<DFrame> = (0..t)
                .map(|f| p.upload(&xin[f * hw * c..(f + 1) * hw * c], c))
                .collect::<Result<_>>()?;
            x = conv3(p, &m.conv_in, &x, h, w, TPad::Causal, None, Out::Frame)?;
            let (mut h, mut w) = (h, w);
            let mut ch = m.conv_in.cout;
            for op in &m.ops {
                match op {
                    LtxVaeEncOp::Res(c1, c2) => {
                        let n = norm(p, gains, &x, c1.cin, h * w)?;
                        let y = conv3(p, c1, &n, h, w, TPad::Causal, None, Out::Frame)?;
                        drop(n);
                        let n = norm(p, gains, &y, c2.cin, h * w)?;
                        drop(y);
                        x = conv3(p, c2, &n, h, w, TPad::Causal, Some(&x), Out::Frame)?;
                        ch = c2.cout;
                    }
                    LtxVaeEncOp::S2d(cv, st, group) => {
                        if st[0] == 2 {
                            // The first frame repeated in front.
                            let f0 = x[0].clone();
                            x.insert(0, f0);
                        }
                        if !x.len().is_multiple_of(st[0]) || !h.is_multiple_of(st[1]) || !w.is_multiple_of(st[2]) {
                            bail!("a space-to-depth of {} frames of {h} x {w}", x.len());
                        }
                        let y = conv3(p, cv, &x, h, w, TPad::Causal, None, Out::Frame)?;
                        let prod = st[0] * st[1] * st[2];
                        let oc = cv.cout * prod;
                        if oc * group != ch * prod {
                            bail!("a space-to-depth's channel groups");
                        }
                        let mut z = Vec::with_capacity(x.len() / st[0]);
                        for j in 0..x.len() / st[0] {
                            let (a, b) = (j * st[0], j * st[0] + st[0] - 1);
                            let o = s2d(p, s2df, (&y[a], &y[b]), h, w, cv.cout, *st, 0, None, oc)?;
                            z.push(s2d(p, s2df, (&x[a], &x[b]), h, w, ch, *st, *group, Some(&o), oc)?);
                        }
                        x = z;
                        (h, w) = (h / st[1], w / st[2]);
                        ch = oc;
                    }
                }
            }
            let n = norm(p, gains, &x, m.conv_out.cin, h * w)?;
            drop(x);
            let y = conv3(p, &m.conv_out, &n, h, w, TPad::Causal, None, Out::Frame)?;
            let mut v = Vec::with_capacity(y.len() * h * w * lat);
            for f in &y {
                v.extend(p.download(f, h * w, lat)?);
            }
            Ok(v)
        });
        match counted(t0, r) {
            Some(v) => {
                *out = v;
                true
            }
            None => false,
        }
    }

    fn audio_decode(&mut self, m: &LtxAudioDecoder, xin: &[f32], t: usize, mel: usize, out: &mut Vec<f32>) -> bool {
        let z = m.conv_in.cin;
        if t == 0 || mel == 0 || xin.len() != t * mel * z || m.conv_out.cout == 0 {
            return false;
        }
        let mut all = vec![m.conv_in, m.conv_out];
        for r in m.mid.iter().chain(m.levels.iter().flat_map(|l| &l.0)) {
            all.extend([Some(r.c1), Some(r.c2), r.nin].into_iter().flatten());
        }
        all.extend(m.levels.iter().filter_map(|l| l.1));
        if all.iter().any(|c| !matches!(c.k, 1 | 3) || c.pads() != (c.k / 2, c.k / 2)) {
            return false;
        }
        let (nf, up) = (self.a_norm, self.a_up);
        let t0 = std::time::Instant::now();
        let r = self.e.pass(|p| {
            let mut xp = vec![0f32; (t + 1) * mel * z];
            xp[mel * z..].copy_from_slice(xin);
            let x0 = p.upload(&xp, z)?;
            drop(xp);
            let (mut rows, mut w) = (t, mel);
            let mut x = a_conv(p, m.conv_in, &x0, rows, w, None)?;
            drop(x0);
            for b in &m.mid {
                x = a_block(p, nf, b, x, rows, w)?;
            }
            for (blocks, upc) in &m.levels {
                for b in blocks {
                    x = a_block(p, nf, b, x, rows, w)?;
                }
                if let Some(c) = upc {
                    // 2 rows x 2 w, the centered convolution over them: 2 rows - 1 of the
                    // reference's (its first row dropped), the 2 rows allocated.
                    let stride = x.stride;
                    let n = 4 * rows * w * stride;
                    let u = p.alloc(n, stride)?;
                    let (su, tu, wu) = (stride as u32, rows as u32, w as u32);
                    p.go(
                        up,
                        (n.div_ceil(256) as u32, 1),
                        256,
                        &mut [
                            &x.buf.p as *const _ as *mut c_void,
                            &su as *const _ as *mut c_void,
                            &tu as *const _ as *mut c_void,
                            &wu as *const _ as *mut c_void,
                            &u.buf.p as *const _ as *mut c_void,
                        ],
                    )?;
                    drop(x);
                    x = p.conv(c, &[Some(&u)], 2 * rows, 2 * w, 1, false, None, Out::Frame)?.0;
                    (rows, w) = (2 * rows - 1, 2 * w);
                }
            }
            let n = a_norm(p, nf, &x, m.conv_out.cin, rows, w)?;
            drop(x);
            let y = a_conv(p, m.conv_out, &n, rows, w, None)?;
            p.download(&y, rows * w, m.conv_out.cout)
        });
        match counted(t0, r) {
            Some(v) => {
                *out = v;
                true
            }
            None => false,
        }
    }

    fn upsample(
        &mut self,
        m: &LtxUpsampler,
        lat: &[f32],
        t: usize,
        h: usize,
        w: usize,
        out: &mut Vec<f32>,
        _progress: &mut dyn FnMut(usize, usize),
    ) -> bool {
        let c = m.conv_in.cin;
        if t == 0 || lat.len() != t * h * w * c {
            return false;
        }
        let (d2sf, addf, blurf) = (self.d2s, self.add_silu, self.blur);
        let t0 = std::time::Instant::now();
        let r = self.e.pass(|p| {
            let hw = h * w;
            let mut x: Vec<DFrame> = (0..t)
                .map(|f| p.upload(&lat[f * hw * c..(f + 1) * hw * c], c))
                .collect::<Result<_>>()?;
            x = conv3(p, &m.conv_in, &x, h, w, TPad::Zero, None, Out::Frame)?;
            x = group_norm(p, &m.norm_in, &x, hw, true)?;
            for b in &m.pre {
                x = up_res(p, addf, b, x, h, w)?;
            }
            let (mut h, mut w) = (h, w);
            let mut x = if let Some(r) = &m.rational {
                // A 3 x 3 convolution per frame to num^2 times the channels, the num x num pixel
                // shuffle, then the blur at stride den.
                let rows = || rows_of(&m.up, 1, 3);
                let k = Kern {
                    key: m.up.w.as_ptr() as usize,
                    k: 3,
                    cin: m.up.cin,
                    cout: m.up.cout,
                    pads: (1, 1),
                    rows: &rows,
                };
                let (n, nn) = (r.num, r.num * r.num);
                if r.k == 0 || r.den == 0 || r.blur.len() != r.k * r.k || !m.up.cout.is_multiple_of(nn) {
                    bail!("a rational resampler of another form");
                }
                let oc = m.up.cout / nn;
                let stride = oc.next_multiple_of(32);
                let (oh, ow) = (
                    crate::ltx::upsample::rational_size(h, n, r.den, r.k),
                    crate::ltx::upsample::rational_size(w, n, r.den, r.k),
                );
                let key = r.blur.as_ptr() as usize;
                let kp = match p.st.gains.get(&key) {
                    Some(g) => *g,
                    None => {
                        let g = p.e.keep(p.st, r.blur)?;
                        p.st.gains.insert(key, g);
                        g
                    }
                };
                let mut z = Vec::with_capacity(x.len());
                for f in &x {
                    let (y, _, _) = p.conv_kern(&k, &[Some(f)], h, w, 1, false, None, Out::Frame)?;
                    let s = d2s(p, d2sf, &y, h, w, oc, [nn, 0, n, 1], 0, (n, n), stride)?;
                    drop(y);
                    let o = p.alloc(oh * ow * stride, stride)?;
                    let (hu, wu, su, kn, den, ohu, owu) = (
                        (n * h) as u32,
                        (n * w) as u32,
                        stride as u32,
                        r.k as u32,
                        r.den as u32,
                        oh as u32,
                        ow as u32,
                    );
                    p.go(
                        blurf,
                        ((oh * ow * stride).div_ceil(256) as u32, 1),
                        256,
                        &mut [
                            &s.buf.p as *const _ as *mut c_void,
                            &hu as *const _ as *mut c_void,
                            &wu as *const _ as *mut c_void,
                            &su as *const _ as *mut c_void,
                            &kp as *const _ as *mut c_void,
                            &kn as *const _ as *mut c_void,
                            &den as *const _ as *mut c_void,
                            &ohu as *const _ as *mut c_void,
                            &owu as *const _ as *mut c_void,
                            &o.buf.p as *const _ as *mut c_void,
                        ],
                    )?;
                    z.push(o);
                }
                (h, w) = (oh, ow);
                z
            } else if m.spatial {
                // A 3 x 3 convolution per frame, then 2 x 2 depth-to-space.
                let rows = || rows_of(&m.up, 1, 3);
                let k = Kern {
                    key: m.up.w.as_ptr() as usize,
                    k: 3,
                    cin: m.up.cin,
                    cout: m.up.cout,
                    pads: (1, 1),
                    rows: &rows,
                };
                let oc = m.up.cout / 4;
                let mut z = Vec::with_capacity(x.len());
                for f in &x {
                    let (y, _, _) = p.conv_kern(&k, &[Some(f)], h, w, 1, false, None, Out::Frame)?;
                    z.push(d2s(p, d2sf, &y, h, w, oc, [4, 0, 2, 1], 0, (2, 2), oc.next_multiple_of(32))?);
                }
                (h, w) = (2 * h, 2 * w);
                z
            } else {
                // A 3 x 3 x 3 convolution, then depth-to-space in time, the first frame dropped.
                let y = conv3(p, &m.up, &x, h, w, TPad::Zero, None, Out::Frame)?;
                let oc = m.up.cout / 2;
                let mut z = Vec::with_capacity(2 * y.len());
                for (f, yf) in y.iter().enumerate() {
                    for i1 in 0..2 {
                        if f == 0 && i1 == 0 {
                            continue;
                        }
                        z.push(d2s(p, d2sf, yf, h, w, oc, [2, 1, 0, 0], i1, (1, 1), oc.next_multiple_of(32))?);
                    }
                }
                z
            };
            for b in &m.post {
                x = up_res(p, addf, b, x, h, w)?;
            }
            let y = conv3(p, &m.conv_out, &x, h, w, TPad::Zero, None, Out::Frame)?;
            let oc = m.conv_out.cout;
            let mut v = Vec::with_capacity(y.len() * h * w * oc);
            for f in &y {
                v.extend(p.download(f, h * w, oc)?);
            }
            Ok(v)
        });
        match counted(t0, r) {
            Some(v) => {
                *out = v;
                true
            }
            None => false,
        }
    }
}

/// A residual block of the upsamplers: `silu(x + n2(c2(silu(n1(c1(x))))))`.
fn up_res<'p>(
    p: &mut Pass<'p, '_>,
    addf: F,
    b: &crate::gpu::dit::LtxUpRes,
    x: Vec<DFrame<'p>>,
    h: usize,
    w: usize,
) -> Result<Vec<DFrame<'p>>> {
    let y = conv3(p, &b.c1, &x, h, w, TPad::Zero, None, Out::Frame)?;
    let y = group_norm(p, &b.n1, &y, h * w, true)?;
    let y = conv3(p, &b.c2, &y, h, w, TPad::Zero, None, Out::Frame)?;
    let y = group_norm(p, &b.n2, &y, h * w, false)?;
    for (yf, xf) in y.iter().zip(&x) {
        if yf.stride != xf.stride || yf.off != 0 || xf.off != 0 {
            bail!("a residual of another layout");
        }
        let n = (h * w * yf.stride) as u64;
        p.go(
            addf,
            (n.div_ceil(256) as u32, 1),
            256,
            &mut [
                &yf.buf.p as *const _ as *mut c_void,
                &xf.buf.p as *const _ as *mut c_void,
                &n as *const _ as *mut c_void,
            ],
        )?;
    }
    Ok(y)
}

// The audio decoder's grids (`audio_decode`): `rows` data rows of `w` mel columns, a row more
// allocated (each convolution runs over the zero row in front of its input): what a residual's
// sum and the 1 x 1 shortcut read.

/// Pixel norm + SiLU of `x` (`rows` x `w`, `c` channels) into a grid with a zero row in front.
fn a_norm<'p>(p: &mut Pass<'p, '_>, f: F, x: &DFrame<'p>, c: usize, rows: usize, w: usize) -> Result<DFrame<'p>> {
    if x.off != 0 || x.stride < c {
        bail!("a norm over a grid of another layout");
    }
    let y = p.alloc((rows + 1) * w * x.stride, x.stride)?;
    let (su, cu, nu, mu, eps) = (x.stride as u32, c as u32, (rows * w) as u32, w as u32, 1e-6f32);
    p.go(
        f,
        (((rows + 1) * w).div_ceil(8) as u32, 1),
        256,
        &mut [
            &x.buf.p as *const _ as *mut c_void,
            &su as *const _ as *mut c_void,
            &cu as *const _ as *mut c_void,
            &nu as *const _ as *mut c_void,
            &mu as *const _ as *mut c_void,
            &eps as *const _ as *mut c_void,
            &y.buf.p as *const _ as *mut c_void,
        ],
    )?;
    Ok(y)
}

/// A 3 x 3 convolution over a normed grid (the zero row in front: `rows + 1` rows), or a 1 x 1
/// one over every allocated row of `x`.
fn a_conv<'p>(
    p: &mut Pass<'p, '_>,
    c: &crate::sd::ops::Conv,
    x: &DFrame<'p>,
    rows: usize,
    w: usize,
    add: Option<&DFrame<'p>>,
) -> Result<DFrame<'p>> {
    Ok(p.conv(c, &[Some(x)], rows + 1, w, 1, false, add, Out::Frame)?.0)
}

/// A residual block: `c2(pn(c1(pn(x)))) + (nin(x) or x)`.
fn a_block<'p>(p: &mut Pass<'p, '_>, nf: F, b: &LtxAudioRes, x: DFrame<'p>, rows: usize, w: usize) -> Result<DFrame<'p>> {
    let n = a_norm(p, nf, &x, b.c1.cin, rows, w)?;
    let y = a_conv(p, b.c1, &n, rows, w, None)?;
    drop(n);
    let n = a_norm(p, nf, &y, b.c2.cin, rows, w)?;
    drop(y);
    let skip = match b.nin {
        Some(c) => a_conv(p, c, &x, rows, w, None)?,
        None => x,
    };
    a_conv(p, b.c2, &n, rows, w, Some(&skip))
}
