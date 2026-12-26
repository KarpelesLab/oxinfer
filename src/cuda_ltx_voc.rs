//! LTX's vocoder generators (BigVGAN v2, `crate::ltx::audio`) as whole CUDA passes
//! ([`LtxVocSession`]): the signals stay in f32 device buffers (rows of channels after a guard of
//! zero steps); every 1-D convolution is its taps' columns (`lb_cols`) times the bf16 weights on
//! the split GEMM (`gemmi_K`: the f32 columns as pairs of halves, f32 sums: the precision the
//! soundtrack needs, which single half inputs cost 35 dB on Metal), the transposed
//! convolutions one GEMM per output phase (strided rows), the anti-aliased SnakeBeta
//! activations, biases, residuals and the AMP blocks' means in `cuda_ltx.cu`.

use super::F;
use crate::cuda::{CudaBackend, GemmP, GgKernels, Wg};
use crate::gpu::dit::{LtxVocAct, LtxVocGen, LtxVocLin, LtxVocSession};
use std::ffi::{CString, c_void};

/// `LvOffs` of `cuda_ltx.cu`.
#[repr(C)]
#[derive(Clone, Copy)]
struct LvOffs {
    taps: u32,
    off: [i32; 16],
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum B {
    X,
    Y,
    T,
    Z0,
    Z1,
    Z2,
    A,
    Cols,
    W,
    C,
    N,
}

/// The guard of zero steps before (and after) the generator's input.
const G0: usize = 32;

pub(in crate::cuda) struct CudaLtxVoc {
    be: &'static CudaBackend,
    cols: F,
    act: F,
    bias: F,
    mean: F,
    bf16: GgKernels,
    bufs: [(u64, usize); B::N as usize],
}

// SAFETY: as CudaLtx.
unsafe impl Send for CudaLtxVoc {}

impl Drop for CudaLtxVoc {
    fn drop(&mut self) {
        if !self.be.bind() {
            return;
        }
        for b in &self.bufs {
            if b.0 != 0 {
                unsafe { self.be.cu.cuMemFree_v2(b.0) };
            }
        }
    }
}

/// A signal's layout: `t` steps after a guard of `g` rows (and `g` rows after).
#[derive(Clone, Copy)]
struct Sig {
    g: usize,
    t: usize,
}

impl Sig {
    fn rows(&self) -> usize {
        2 * self.g + self.t
    }
}

/// Byte offsets of a layer's weights and float offset of its bias in `W` / `C`.
#[derive(Clone, Copy)]
struct LinAt {
    w: usize,
    b: usize,
}

/// One dilation of an AMP block: its activations' constants and convolutions.
type Res = ((usize, usize), LinAt, (usize, usize), LinAt);

/// A stage: the transposed convolution's phases, the AMP blocks, the stride, the channels.
type Stage = (Vec<LinAt>, Vec<Vec<Res>>, usize, usize);

#[derive(Default)]
struct Pack {
    w: Vec<u8>,
    c: Vec<f32>,
}

impl Pack {
    fn lin(&mut self, l: &LtxVocLin) -> LinAt {
        let w = self.w.len();
        // SAFETY: plain bytes of the u16 weights.
        self.w
            .extend_from_slice(unsafe { std::slice::from_raw_parts(l.w.as_ptr() as *const u8, l.w.len() * 2) });
        self.w.resize(self.w.len().next_multiple_of(256), 0);
        LinAt { w, b: self.put(l.bias) }
    }

    fn put(&mut self, v: &[f32]) -> usize {
        let o = self.c.len();
        self.c.extend_from_slice(v);
        self.c.resize(self.c.len().next_multiple_of(64), 0.0);
        o
    }

    fn act(&mut self, a: &LtxVocAct) -> (usize, usize) {
        (self.put(a.ab), self.put(a.filt))
    }
}

fn lin_ok(l: &LtxVocLin) -> bool {
    let rows = l.cout.next_multiple_of(64);
    !l.offs.is_empty()
        && l.offs.len() <= 16
        && l.cin.is_multiple_of(32)
        && l.cout.is_multiple_of(32)
        && l.w.len() == rows * l.offs.len() * l.cin
        && l.bias.len() == rows
}

impl CudaLtxVoc {
    pub(in crate::cuda) fn new(be: &'static CudaBackend) -> Option<Self> {
        let module = super::module(be)?;
        let get = |name: &str| -> Option<F> {
            let c = CString::new(name).ok()?;
            let mut f = std::ptr::null_mut();
            (unsafe { be.cu.cuModuleGetFunction(&mut f, module, c.as_ptr()) } == 0).then_some(f)
        };
        Some(Self {
            be,
            cols: get("lb_cols")?,
            act: get("lb_act")?,
            bias: get("lb_bias")?,
            mean: get("lb_mean3")?,
            bf16: be.gg_kernels(crate::ggml::GgmlType::BF16)?,
            bufs: [(0, 0); B::N as usize],
        })
    }

    fn at(&self, b: B) -> u64 {
        self.bufs[b as usize].0
    }

    fn ensure(&mut self, b: B, bytes: usize) -> bool {
        let cu = &self.be.cu;
        let e = &mut self.bufs[b as usize];
        if e.0 != 0 && e.1 >= bytes {
            return true;
        }
        if e.0 != 0 {
            unsafe { cu.cuMemFree_v2(e.0) };
            *e = (0, 0);
        }
        let cap = bytes.max(256).next_multiple_of(1 << 16);
        if unsafe { cu.cuMemAlloc_v2(&mut e.0, cap) } != 0 {
            e.0 = 0;
            return false;
        }
        e.1 = cap;
        true
    }

    fn zero(&self, b: B, floats: usize) -> bool {
        unsafe { self.be.cu.cuMemsetD8_v2(self.at(b), 0, floats * 4) == 0 }
    }

    /// `l` over signal `src` (`s`, l.cin channels) into rows of `dst` from row `row0` (`ldy`
    /// floats apart, `s.t` of them), adding to them with `accumulate`.
    #[allow(clippy::too_many_arguments)]
    fn conv(&self, l: &LtxVocLin, at: LinAt, src: B, s: Sig, dst: B, row0: usize, ldy: usize, accumulate: bool) -> bool {
        let be = self.be;
        let taps = l.offs.len();
        let mut o = LvOffs {
            taps: taps as u32,
            off: [0; 16],
        };
        o.off[..taps].copy_from_slice(l.offs);
        let n = s.t * taps * l.cin;
        let (x, c, g, t, cols) = (self.at(src), l.cin as u32, s.g as u32, s.t as u32, self.at(B::Cols));
        let w = Wg {
            q: self.at(B::W) + at.w as u64,
            rb: 2 * (taps * l.cin) as u64,
            f: 1.0,
            sr: 1,
            sc: 1,
            ncb: 1,
            ..Wg::default()
        };
        let p = GemmP {
            x: cols,
            y: self.at(dst) + 4 * (row0 * ldy) as u64,
            n_in: (taps * l.cin) as u32,
            n_out: l.cout as u32,
            rows: s.t as u32,
            xs: (taps * l.cin) as u32,
            ys: ldy as u32,
            mode: accumulate as u32,
            ..GemmP::default()
        };
        be.launch(self.cols, (n.div_ceil(256) as u32, 1), 256, &mut args![x, c, g, t, o, cols]) && be.gemm_gg_p(self.bf16, w, p)
    }

    /// `dst[rows] += bias (+ add)` over the `t` steps of signal `s` (c channels).
    fn bias_add(&self, b: usize, dst: B, s: Sig, c: usize, add: Option<B>) -> bool {
        let off = 4 * (s.g * c) as u64;
        let (y, bp, ap, cu, rows) = (
            self.at(dst) + off,
            self.at(B::C) + 4 * b as u64,
            add.map_or(0, |a| self.at(a) + off),
            c as u32,
            s.t as u32,
        );
        self.be
            .launch(self.bias, ((s.t * c).div_ceil(256) as u32, 1), 256, &mut args![y, bp, ap, cu, rows])
    }

    /// The activation of signal `src` (c channels) into A.
    fn act(&self, src: B, s: Sig, c: usize, (ab, filt): (usize, usize), k: usize) -> bool {
        let (x, o, a, f) = (
            self.at(src),
            self.at(B::A),
            self.at(B::C) + 4 * ab as u64,
            self.at(B::C) + 4 * filt as u64,
        );
        let (t, g, cu, ku, rows) = (s.t as u32, s.g as u32, c as u32, k as u32, s.rows() as u32);
        self.be.launch(
            self.act,
            ((s.rows() * c).div_ceil(256) as u32, 1),
            256,
            &mut args![x, o, a, f, t, g, cu, ku, rows],
        )
    }

    fn run(&mut self, gn: &LtxVocGen, x: &[f32], t: usize, out: &mut Vec<f32>) -> bool {
        let be = self.be;
        let c0 = gn.pre.cin;
        if t == 0 || x.len() != t * c0 || !lin_ok(&gn.pre) || !lin_ok(&gn.post) || !be.bind() {
            return false;
        }
        let mut pack = Pack::default();
        let pre = pack.lin(&gn.pre);
        let (mut s, mut c) = (Sig { g: G0, t }, gn.pre.cout);
        let mut maxf = s.rows() * c0.max(c);
        let mut cols = s.t * gn.pre.offs.len() * c0;
        let mut stages: Vec<Stage> = Vec::new();
        for st in &gn.stages {
            let stride = st.up.len();
            if stride == 0 || st.amps.len() != 3 || st.up.iter().any(|l| !lin_ok(l) || l.cin != c) {
                return false;
            }
            for l in &st.up {
                cols = cols.max(s.t * l.offs.len() * l.cin);
                if l.offs.iter().any(|o| o.unsigned_abs() as usize > s.g) {
                    return false;
                }
            }
            let ups: Vec<LinAt> = st.up.iter().map(|l| pack.lin(l)).collect();
            let co = st.up[0].cout;
            s = Sig {
                g: s.g * stride,
                t: s.t * stride,
            };
            c = co;
            maxf = maxf.max(s.rows() * c);
            let mut amps = Vec::new();
            for amp in &st.amps {
                let mut rs = Vec::new();
                for r in amp {
                    if !lin_ok(&r.conv1) || !lin_ok(&r.conv2) || r.conv1.cin != c || r.conv2.cout != c || r.conv1.cout != r.conv2.cin {
                        return false;
                    }
                    if r.conv1.offs.iter().chain(r.conv2.offs).any(|o| o.unsigned_abs() as usize > s.g) {
                        return false;
                    }
                    maxf = maxf.max(s.rows() * r.conv1.cout);
                    cols = cols
                        .max(s.t * r.conv1.offs.len() * r.conv1.cin)
                        .max(s.t * r.conv2.offs.len() * r.conv2.cin);
                    rs.push((pack.act(&r.act1), pack.lin(&r.conv1), pack.act(&r.act2), pack.lin(&r.conv2)));
                }
                amps.push(rs);
            }
            stages.push((ups, amps, stride, co));
        }
        if gn.post.cin != c || gn.post.offs.iter().any(|o| o.unsigned_abs() as usize > s.g) {
            return false;
        }
        cols = cols.max(s.t * gn.post.offs.len() * c);
        maxf = maxf.max(s.rows() * gn.post.cout);
        let act_post = pack.act(&gn.act_post);
        let post = pack.lin(&gn.post);
        let ok = [B::X, B::Y, B::T, B::Z0, B::Z1, B::Z2, B::A]
            .iter()
            .all(|&b| self.ensure(b, maxf * 4))
            && self.ensure(B::Cols, cols * 4)
            && self.ensure(B::W, pack.w.len())
            && self.ensure(B::C, pack.c.len() * 4);
        if !ok {
            return false;
        }
        let mut xin = vec![0f32; (2 * G0 + t) * c0];
        xin[G0 * c0..(G0 + t) * c0].copy_from_slice(x);
        if !(be.htod(self.at(B::W), &pack.w) && be.htod(self.at(B::C), &pack.c) && be.htod(self.at(B::X), &xin)) {
            return false;
        }
        // conv_pre: X into Y.
        let s0 = Sig { g: G0, t };
        let cp = gn.pre.cout;
        let mut ok = self.zero(B::Y, s0.rows() * cp)
            && self.conv(&gn.pre, pre, B::X, s0, B::Y, s0.g, cp, false)
            && self.bias_add(pre.b, B::Y, s0, cp, None);
        let (mut s, mut c) = (s0, cp);
        // (The stage's input is in Y: the transposed convolution from Y into X.)
        let mut input = B::Y;
        for (st, (ups, amps, stride, co)) in gn.stages.iter().zip(&stages) {
            let (stride, co) = (*stride, *co);
            let so = Sig {
                g: s.g * stride,
                t: s.t * stride,
            };
            let up_out = if input == B::Y { B::X } else { B::Y };
            // Phase ph of input step i is output step i stride + ph.
            ok = ok && self.zero(up_out, so.rows() * co);
            for (ph, (l, at)) in st.up.iter().zip(ups).enumerate() {
                let base = (so.g + ph) * co;
                ok = ok && self.conv_rows(l, *at, input, s, up_out, base, stride * co);
            }
            ok = ok && self.bias_add(ups[0].b, up_out, so, co, None);
            s = so;
            c = co;
            // The AMP blocks, each from the transposed convolution's output into its own Z.
            for (j, (amp, rs)) in st.amps.iter().zip(amps).enumerate() {
                let z = [B::Z0, B::Z1, B::Z2][j];
                for (i, (r, (a1, l1, a2, l2))) in amp.iter().zip(rs).enumerate() {
                    let src = if i == 0 { up_out } else { z };
                    let mid = r.conv1.cout;
                    ok = ok
                        && self.act(src, s, c, *a1, r.act1.k)
                        && self.conv(&r.conv1, *l1, B::A, s, B::T, s.g, mid, false)
                        && self.bias_add(l1.b, B::T, s, mid, None)
                        && self.act(B::T, s, mid, *a2, r.act2.k);
                    if i == 0 {
                        ok = ok
                            && self.zero(z, s.rows() * c)
                            && self.conv(&r.conv2, *l2, B::A, s, z, s.g, c, false)
                            && self.bias_add(l2.b, z, s, c, Some(src));
                    } else {
                        ok = ok && self.conv(&r.conv2, *l2, B::A, s, z, s.g, c, true) && self.bias_add(l2.b, z, s, c, None);
                    }
                }
            }
            // Their mean (guards included: zeros) into the other buffer.
            let mean_out = if up_out == B::X { B::Y } else { B::X };
            let n = (s.rows() * c) as u64;
            let (z0, z1, z2, y) = (self.at(B::Z0), self.at(B::Z1), self.at(B::Z2), self.at(mean_out));
            ok = ok && be.launch(self.mean, (n.div_ceil(256) as u32, 1), 256, &mut args![z0, z1, z2, y, n]);
            input = mean_out;
        }
        let co = gn.post.cout;
        ok = ok
            && self.act(input, s, c, act_post, gn.act_post.k)
            && self.zero(B::T, s.rows() * co)
            && self.conv(&gn.post, post, B::A, s, B::T, s.g, co, false)
            && self.bias_add(post.b, B::T, s, co, None);
        if !ok {
            unsafe { be.cu.cuCtxSynchronize() };
            return false;
        }
        let mut all = vec![0f32; s.rows() * co];
        if !be.dtoh(&mut all, self.at(B::T)) {
            return false;
        }
        out.clear();
        out.extend_from_slice(&all[s.g * co..(s.g + s.t) * co]);
        out.iter().all(|v| v.is_finite())
    }

    /// [`Self::conv`] with its output rows `ys` floats apart from float `base` of `dst`.
    #[allow(clippy::too_many_arguments)]
    fn conv_rows(&self, l: &LtxVocLin, at: LinAt, src: B, s: Sig, dst: B, base: usize, ys: usize) -> bool {
        let be = self.be;
        let taps = l.offs.len();
        let mut o = LvOffs {
            taps: taps as u32,
            off: [0; 16],
        };
        o.off[..taps].copy_from_slice(l.offs);
        let n = s.t * taps * l.cin;
        let (x, c, g, t, cols) = (self.at(src), l.cin as u32, s.g as u32, s.t as u32, self.at(B::Cols));
        let w = Wg {
            q: self.at(B::W) + at.w as u64,
            rb: 2 * (taps * l.cin) as u64,
            f: 1.0,
            sr: 1,
            sc: 1,
            ncb: 1,
            ..Wg::default()
        };
        let p = GemmP {
            x: cols,
            y: self.at(dst) + 4 * base as u64,
            n_in: (taps * l.cin) as u32,
            n_out: l.cout as u32,
            rows: s.t as u32,
            xs: (taps * l.cin) as u32,
            ys: ys as u32,
            mode: 0,
            ..GemmP::default()
        };
        be.launch(self.cols, (n.div_ceil(256) as u32, 1), 256, &mut args![x, c, g, t, o, cols]) && be.gemm_gg_p(self.bf16, w, p)
    }
}

/// Generator passes run and their time (`--profile`).
pub(in crate::cuda) static PASSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PASS_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(in crate::cuda) fn report() -> Option<String> {
    use std::sync::atomic::Ordering::Relaxed;
    let n = PASSES.load(Relaxed);
    (n > 0).then(|| {
        format!(
            "ltx vocoder: {n} generator passes, {:.1} ms each",
            PASS_NS.load(Relaxed) as f64 / 1e6 / n as f64
        )
    })
}

impl LtxVocSession for CudaLtxVoc {
    fn generate(&mut self, g: &LtxVocGen, x: &[f32], t: usize, out: &mut Vec<f32>) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let t0 = std::time::Instant::now();
        let ok = self.run(g, x, t, out);
        if ok {
            PASSES.fetch_add(1, Relaxed);
            PASS_NS.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        }
        ok
    }
}
