//! Whole Cohere Transcribe 2 encoder passes on CUDA ([`crate::gpu::cohere`]): the features
//! (or subsampled positions) of a chunk go up once, every conformer layer runs with the activations in device
//! buffers, and only the final states and the block outputs the alignment heads read come back.
//! The layers' norm weights, biases and convolution weights go up once per model.
//!
//! The matrix products are the fast prefill GEMM of the language models' plans (`gemmh*_K`, by
//! stream-K where the tiles would not fill the GPU evenly: f16 input rows against the weights'
//! values as f16, f32 sums) over the layers' own device copies (bf16 as released, or `--quant`'s
//! formats). Each GEMM's input rows are f16 with a power-of-two scale per row (as Metal's half
//! GEMMs take them), so no activation leaves f16's range; the kernel after a GEMM undoes the
//! scale. The rest (`cuda_cohere.cu`, f32): the residual steps fused with the next RMSNorm (and
//! the alignment heads' taps), the feed-forwards' SwiGLU, the heads' RMSNorm and RoPE, an
//! unmasked attention (`co_attn_*`, heads of 64, 128 or 160), and the convolution module's GLU,
//! depthwise convolution, batch norm and SiLU in one kernel.
//!
//! Declined (the caller runs the per-operation path): `gpu::exact`, heads other than 64, 128 or
//! 160 wide, a layer without a device copy in a format the GEMM takes, not enough device memory.

use super::{F, weight_kernels};
use crate::cuda::{CudaBackend, GemmH, GgKernels, Wg};
use crate::gpu::cohere::{Encoder, Ffn, Lin, Session};
use std::ffi::{CString, c_void};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

macro_rules! args {
    ($($v:expr),* $(,)?) => { [$( &$v as *const _ as *mut c_void ),*] };
}

#[path = "cuda_cohere_sub.rs"]
mod sub;

#[path = "cuda_cohere_dec.rs"]
mod dec;
pub(in crate::cuda) use dec::CudaCohereDec;

static PASSES: AtomicU64 = AtomicU64::new(0);
static PASS_NS: AtomicU64 = AtomicU64::new(0);

/// The stages of a pass's profile.
const STAGES: [&str; 6] = ["upload", "gemm", "attention", "norms / glu / conv", "download", "subsampling"];
static STAGE_NS: [AtomicU64; STAGES.len()] = [const { AtomicU64::new(0) }; STAGES.len()];

/// The passes run so far for `--profile`: their count and time, and with
/// [`crate::gpu::profiling`] the device time per stage (each stage then waits for the device).
pub(in crate::cuda) fn report() -> Option<String> {
    let n = PASSES.load(Relaxed);
    if n == 0 {
        return None;
    }
    let ms = |a: &AtomicU64| a.load(Relaxed) as f64 / 1e6;
    let mut s = format!("cohere encoder: {n} whole passes, {:.1} ms each", ms(&PASS_NS) / n as f64);
    if STAGE_NS.iter().any(|a| a.load(Relaxed) != 0) {
        for (name, a) in STAGES.iter().zip(&STAGE_NS) {
            s.push_str(&format!("\n    {name:18} {:9.1} ms a pass", ms(a) / n as f64));
        }
    }
    Some(s)
}

/// Says once per reason why whole passes are not taken.
fn note(why: &str) {
    static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let mut s = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !s.iter().any(|x| x == why) {
        eprintln!("[cohere cuda: no whole encoder pass ({why}); running operation by operation]");
        s.push(why.to_string());
    }
}

struct Funcs {
    res_norm: F,
    glu: F,
    half: F,
    qk: F,
    /// `co_attn_<hd / 32>` for heads of 64, 128 and 160.
    attn: [F; 3],
    attn5_24: Option<F>,
    conv: F,
    sub_first: F,
    sub_next: F,
    sub_flat: F,
    sub_bias: F,
    dec_cross: F,
    dec_qk: F,
    dec_attn: F,
    dec_gate: Option<F>,
}

/// The session's device buffers.
#[derive(Clone, Copy)]
enum B {
    Const,
    X,
    Xh,
    /// The inverse row scales of the RMSNorms' f16 rows.
    Rs,
    /// Those of the other kernels' f16 rows (SwiGLU, attention, convolution).
    Rs2,
    G,
    U,
    Y,
    Q,
    K,
    V,
    Att,
    A,
    Out,
    Taps,
    Rope,
    Fix,
    SelfK,
    SelfV,
    CrossK,
    CrossV,
    CrossNorm,
    Sub,
    N,
}

/// A layer as the GEMM takes it.
#[derive(Clone, Copy)]
struct L {
    k: GgKernels,
    w: Wg,
    n_out: u32,
    n_in: u32,
}

impl L {
    fn new(be: &CudaBackend, l: &Lin) -> Option<Self> {
        let (k, w) = weight_kernels(be, &l.w, l.dev, l.n_out, l.n_in)?;
        Some(Self {
            k,
            w,
            n_out: l.n_out as u32,
            n_in: l.n_in as u32,
        })
    }
}

/// Float offsets in `B::Const` of a layer's vectors.
struct LayerConsts {
    /// norm_ff1, norm_att, norm_conv, norm_ff2.
    norms: [usize; 4],
    /// ff1 gate / up / down, ff2 gate / up / down biases.
    ffb: [usize; 6],
    /// q, k, v, o biases.
    attb: [usize; 4],
    qn: usize,
    kn: usize,
    /// pw1, pw2 biases.
    pwb: [usize; 2],
    dw: usize,
    dwb: Option<usize>,
    bns: usize,
    bnh: usize,
}

struct Consts {
    /// The addresses of the vectors they were made from (first layer's first norm, final norm),
    /// and the layer count.
    key: (usize, usize, usize),
    layers: Vec<LayerConsts>,
    out_norm: usize,
    zeros: usize,
}

pub(in crate::cuda) struct CudaCohere {
    be: &'static CudaBackend,
    f: Funcs,
    bufs: [(u64, usize); B::N as usize],
    consts: Option<Consts>,
}

// SAFETY: the raw pointers are driver handles; every use binds the context, and the session is
// used behind its owner's lock.
unsafe impl Send for CudaCohere {}

impl Drop for CudaCohere {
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

impl CudaCohere {
    pub(in crate::cuda) fn new(be: &'static CudaBackend) -> Option<Self> {
        if !be.bind() {
            return None;
        }
        let module = match be.cached_module(include_str!("cuda_cohere.cu"), "cohere-{sm}", "cohere.cu") {
            Ok(m) => m,
            Err(e) => {
                note(&format!("its kernels did not compile: {e}"));
                return None;
            }
        };
        let get = |name: &str| -> Option<F> {
            let c = CString::new(name).ok()?;
            let mut f = std::ptr::null_mut();
            (unsafe { be.cu.cuModuleGetFunction(&mut f, module, c.as_ptr()) } == 0).then_some(f)
        };
        let f = Funcs {
            res_norm: get("co_res_norm")?,
            glu: get("co_glu")?,
            half: get("co_half")?,
            qk: get("co_qk")?,
            attn: [get("co_attn_2")?, get("co_attn_4")?, get("co_attn_5")?],
            attn5_24: if be.integrated && be.sm == (12, 1) {
                get("co_attn_5x24")
            } else {
                None
            },
            conv: get("co_conv")?,
            sub_first: get("co_sub_first")?,
            sub_next: get("co_sub_next")?,
            sub_flat: get("co_sub_flat")?,
            sub_bias: get("co_sub_bias")?,
            dec_cross: get("co_dec_cross")?,
            dec_qk: get("co_dec_qk")?,
            dec_attn: get("co_dec_attn")?,
            dec_gate: if be.integrated && be.sm == (12, 1) {
                get("co_dec_gate")
            } else {
                None
            },
        };
        Some(Self {
            be,
            f,
            bufs: [(0, 0); B::N as usize],
            consts: None,
        })
    }

    fn at(&self, b: B) -> u64 {
        self.bufs[b as usize].0
    }

    /// Makes buffer `b` at least `bytes` long (its contents are not kept).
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

    /// The layers' norms, biases and convolution weights in `B::Const` (once per model).
    fn make_consts(&mut self, m: &Encoder) -> bool {
        let key = (
            m.layers.first().map_or(0, |l| l.norm_ff1.as_ptr() as usize),
            m.out_norm.as_ptr() as usize,
            m.layers.len(),
        );
        if self.consts.as_ref().is_some_and(|c| c.key == key) {
            return true;
        }
        self.consts = None;
        fn put(v: &mut Vec<f32>, x: &[f32]) -> usize {
            let o = v.len();
            v.extend_from_slice(x);
            v.resize(v.len().next_multiple_of(64), 0.0);
            o
        }
        let mut v: Vec<f32> = Vec::new();
        let zeros = put(&mut v, &vec![0f32; (2 * m.d).max(m.inter)]);
        let bias = |v: &mut Vec<f32>, l: &Lin| l.bias.map_or(zeros, |b| put(v, b));
        let mut layers = Vec::with_capacity(m.layers.len());
        for l in &m.layers {
            let ffb = [
                bias(&mut v, &l.ff1.gate),
                bias(&mut v, &l.ff1.up),
                bias(&mut v, &l.ff1.down),
                bias(&mut v, &l.ff2.gate),
                bias(&mut v, &l.ff2.up),
                bias(&mut v, &l.ff2.down),
            ];
            let attb = [bias(&mut v, &l.q), bias(&mut v, &l.k), bias(&mut v, &l.v), bias(&mut v, &l.o)];
            let pwb = [bias(&mut v, &l.pw1), bias(&mut v, &l.pw2)];
            layers.push(LayerConsts {
                norms: [
                    put(&mut v, l.norm_ff1),
                    put(&mut v, l.norm_att),
                    put(&mut v, l.norm_conv),
                    put(&mut v, l.norm_ff2),
                ],
                ffb,
                attb,
                qn: put(&mut v, l.q_norm),
                kn: put(&mut v, l.k_norm),
                pwb,
                dw: put(&mut v, l.dw),
                dwb: l.dw_b.map(|b| put(&mut v, b)),
                bns: put(&mut v, l.bn_scale),
                bnh: put(&mut v, l.bn_shift),
            });
        }
        let out_norm = put(&mut v, m.out_norm);
        if !self.ensure(B::Const, v.len() * 4) || !self.be.htod(self.at(B::Const), &v) {
            return false;
        }
        self.consts = Some(Consts {
            key,
            layers,
            out_norm,
            zeros,
        });
        true
    }

    /// `y = W x` over `rows` scaled f16 rows `xh` (`l.n_in` halves apart) into rows of `l.n_out`
    /// floats.
    fn gemm(&self, l: &L, xh: u64, rows: u32, y: u64) -> bool {
        let be = self.be;
        let p = GemmH {
            xh,
            y,
            n_in: l.n_in,
            n_out: l.n_out,
            rows,
            xs: l.n_in,
            ys: l.n_out,
            mode: 0,
        };
        let (w, fix) = (l.w, self.at(B::Fix));
        if let Some((f, g, threads, bm, bn, shm)) = crate::cuda::gemmh_stream_k(&l.k, l.n_out, rows, l.n_in, w.rb) {
            be.launch_shm(f, (g, 1, 1), threads, shm, &mut args![w, p, fix])
                && be.launch(l.k.gemmhk_fix, (g, bm * bn / 1024), 256, &mut args![p, fix, bm, bn])
        } else {
            let (f, bm, bn) = crate::cuda::gemmh_tile(&l.k, l.n_out, rows);
            be.launch(f, (l.n_out.div_ceil(bn), rows.div_ceil(bm)), 256, &mut args![w, p])
        }
    }

    // Without host rows, subsample already wrote the projections to B::X.
    fn run(
        &mut self,
        m: &Encoder,
        x: Option<&[f32]>,
        n: usize,
        taps: &[usize],
        out: &mut Vec<f32>,
        tap_out: &mut Vec<(usize, Vec<f32>)>,
    ) -> Result<(), String> {
        let be = self.be;
        let (d, nh, hd, inter, kc) = (m.d, m.heads, m.head_dim, m.inter, m.kernel);
        if crate::gpu::exact() {
            return Err(String::new());
        }
        let ai = match hd {
            64 => 0,
            128 => 1,
            160 => 2,
            _ => return Err(format!("heads of {hd}")),
        };
        if n == 0
            || x.is_some_and(|rows| rows.len() != n * d)
            || nh * hd != d
            || d > 2048
            || !d.is_multiple_of(32)
            || !inter.is_multiple_of(32)
        {
            return Err(format!("a width of {d} ({nh} heads), {inter} hidden"));
        }
        if kc == 0 || kc.is_multiple_of(2) || m.inv_freq.len() != hd / 2 || n > u32::MAX as usize / 4 {
            return Err("unexpected sizes".into());
        }
        let ok_shapes = m.layers.iter().all(|l| {
            let ff = |f: &Ffn| {
                (f.gate.n_out, f.gate.n_in, f.up.n_out, f.up.n_in, f.down.n_out, f.down.n_in) == (inter, d, inter, d, d, inter)
                    && [&f.gate, &f.up, &f.down].iter().all(|x| x.bias.is_none_or(|b| b.len() == x.n_out))
            };
            ff(&l.ff1)
                && ff(&l.ff2)
                && [&l.q, &l.k, &l.v, &l.o, &l.pw2]
                    .iter()
                    .all(|x| x.n_out == d && x.n_in == d && x.bias.is_none_or(|b| b.len() == d))
                && l.pw1.n_out == 2 * d
                && l.pw1.n_in == d
                && l.pw1.bias.is_none_or(|b| b.len() == 2 * d)
                && l.dw.len() == d * kc
                && l.dw_b.is_none_or(|b| b.len() == d)
                && l.q_norm.len() == hd
                && l.k_norm.len() == hd
                && [l.norm_ff1, l.norm_att, l.norm_conv, l.norm_ff2, l.bn_scale, l.bn_shift]
                    .iter()
                    .all(|v| v.len() == d)
        });
        if !ok_shapes || m.out_norm.len() != d || taps.iter().any(|&t| t >= m.layers.len()) {
            return Err("unexpected layer shapes".into());
        }
        if !be.bind() {
            return Err("no device context".into());
        }
        // The layers as the GEMM takes them: q k v o pw1 pw2, ff1 gate up down, ff2 gate up down.
        let lin = |l: &Lin| L::new(be, l);
        let lins = m
            .layers
            .iter()
            .map(|l| {
                Some([
                    lin(&l.q)?,
                    lin(&l.k)?,
                    lin(&l.v)?,
                    lin(&l.o)?,
                    lin(&l.pw1)?,
                    lin(&l.pw2)?,
                    lin(&l.ff1.gate)?,
                    lin(&l.ff1.up)?,
                    lin(&l.ff1.down)?,
                    lin(&l.ff2.gate)?,
                    lin(&l.ff2.up)?,
                    lin(&l.ff2.down)?,
                ])
            })
            .collect::<Option<Vec<_>>>()
            .ok_or("a layer has no device copy in a format the GEMM takes")?;
        let need = [
            (B::X, n * d * 4),
            (B::Xh, n * inter.max(2 * d) * 2),
            (B::Rs, n * 4),
            (B::Rs2, n * 4),
            (B::G, n * inter * 4),
            (B::U, n * inter * 4),
            (B::Y, n * d * 4),
            (B::Q, n * d * 4),
            (B::K, n * d * 4),
            (B::V, n * d * 4),
            (B::Att, n * d * 4),
            (B::A, n * 2 * d * 4),
            (B::Out, n * d * 4),
            (B::Taps, taps.len().max(1) * n * d * 4),
            (B::Rope, 2 * n * (hd / 2) * 4),
            (B::Fix, crate::cuda::gemmh_fix_floats() * 4),
        ];
        for (b, bytes) in need {
            if !self.ensure(b, bytes) {
                return Err(format!(
                    "no device memory for the activations of {n} positions ({} MB)",
                    need.iter().map(|n| n.1).sum::<usize>() >> 20
                ));
            }
        }
        if !self.make_consts(m) {
            return Err("no device memory for the layers' constants".into());
        }
        let prof = crate::gpu::profiling();
        let mut tl = Instant::now();
        let mut mark = |stage: usize| {
            if prof {
                unsafe { be.cu.cuCtxSynchronize() };
                STAGE_NS[stage].fetch_add(tl.elapsed().as_nanos() as u64, Relaxed);
                tl = Instant::now();
            }
        };
        let t0 = Instant::now();
        let fail = || "a kernel launch or a copy failed".to_string();
        // RoPE tables of positions 0 .. n (as the CPU's `rope_tables`): cos then sin.
        let half = hd / 2;
        let positions: Vec<usize> = (0..n).collect();
        let (cos, sin) = crate::kernels::rope_tables(&positions, m.inv_freq);
        let at = |b: B| self.at(b);
        let rope = at(B::Rope);
        let sin_at = rope + (n * half * 4) as u64;
        if !(x.is_none_or(|rows| be.htod(at(B::X), rows)) && be.htod(rope, &cos) && be.htod(sin_at, &sin)) {
            return Err(fail());
        }
        mark(0);
        let c = self.consts.as_ref().unwrap();
        let f = &self.f;
        let cf = |off: usize| at(B::Const) + 4 * off as u64;
        let (nu, du) = (n as u32, d as u32);
        let (xb, xh, rs, rs2, y) = (at(B::X), at(B::Xh), at(B::Rs), at(B::Rs2), at(B::Y));
        let null = 0u64;
        // x += scale (Y rs2 + b) (with `y`), a copy into tap `tap`, then the RMSNorm of x with
        // weight `w` into Xh / Rs (or into Out, f32, with `to_out`).
        let res_norm = |yv: Option<(usize, f32)>, w: Option<usize>, to_out: bool, tap: Option<usize>| {
            let flags = yv.is_some() as u32 | (w.is_some() as u32) << 1 | (to_out as u32) << 2;
            let (b, s) = yv.unwrap_or((c.zeros, 1.0f32));
            let (bp, wp) = (cf(b), cf(w.unwrap_or(c.zeros)));
            let (out_p, tap_p) = (at(B::Out), tap.map_or(null, |t| at(B::Taps) + (t * n * d * 4) as u64));
            be.launch(
                f.res_norm,
                (nu, 1),
                256,
                &mut args![xb, y, rs2, bp, wp, xh, rs, out_p, tap_p, du, s, m.eps, flags],
            )
        };
        let mut ok = true;
        let ffn = |fl: &[L], gb: usize, ub: usize, mark: &mut dyn FnMut(usize)| {
            let (g, u) = (at(B::G), at(B::U));
            let a = self.gemm(&fl[0], xh, nu, g) && self.gemm(&fl[1], xh, nu, u);
            mark(1);
            let b = be.launch(f.glu, (nu, 1), 256, &mut args![g, u, rs, cf(gb), cf(ub), xh, rs2, inter as u32]);
            mark(3);
            let e = self.gemm(&fl[2], xh, nu, y);
            mark(1);
            a && b && e
        };
        let nl = m.layers.len();
        ok &= res_norm(None, Some(c.layers[0].norms[0]), false, None);
        mark(3);
        let (q, k, v, att, a) = (at(B::Q), at(B::K), at(B::V), at(B::Att), at(B::A));
        for li in 0..nl {
            if !ok {
                break;
            }
            let l = &m.layers[li];
            let lc = &c.layers[li];
            let ls = &lins[li];
            // Half a feed-forward.
            ok &= ffn(&ls[6..9], lc.ffb[0], lc.ffb[1], &mut mark);
            ok &= res_norm(Some((lc.ffb[2], m.ff_scale)), Some(lc.norms[1]), false, None);
            mark(3);
            // Self-attention.
            ok &= self.gemm(&ls[0], xh, nu, q) && self.gemm(&ls[1], xh, nu, k) && self.gemm(&ls[2], xh, nu, v);
            mark(1);
            let has_bias = (l.q.bias.is_some() || l.k.bias.is_some() || l.v.bias.is_some()) as u32;
            let scale = (hd as f32).powf(-0.5);
            ok &= be.launch3(
                f.qk,
                (nu, nh as u32, 3),
                hd as u32,
                &mut args![
                    q,
                    k,
                    v,
                    rs,
                    cf(lc.attb[0]),
                    cf(lc.attb[1]),
                    cf(lc.attb[2]),
                    cf(lc.qn),
                    cf(lc.kn),
                    rope,
                    sin_at,
                    du,
                    hd as u32,
                    m.eps,
                    scale,
                    has_bias
                ],
            );
            mark(3);
            let (attention, queries) = match (ai, f.attn5_24) {
                (2, Some(wide)) => (wide, 24),
                _ => (f.attn[ai], 16),
            };
            ok &= be.launch(attention, (nu.div_ceil(queries), nh as u32), 128, &mut args![q, k, v, att, nu, du]);
            mark(2);
            ok &= be.launch(f.half, (nu, 1), 256, &mut args![att, xh, rs2, du]);
            mark(3);
            ok &= self.gemm(&ls[3], xh, nu, y);
            mark(1);
            ok &= res_norm(Some((lc.attb[3], 1.0)), Some(lc.norms[2]), false, None);
            mark(3);
            // The convolution module.
            ok &= self.gemm(&ls[4], xh, nu, a);
            mark(1);
            let (dwb, has_dwb) = (cf(lc.dwb.unwrap_or(c.zeros)), lc.dwb.is_some() as u32);
            ok &= be.launch(
                f.conv,
                (nu, 1),
                256,
                &mut args![
                    a,
                    rs,
                    cf(lc.pwb[0]),
                    cf(lc.dw),
                    dwb,
                    cf(lc.bns),
                    cf(lc.bnh),
                    xh,
                    rs2,
                    du,
                    nu,
                    kc as u32,
                    has_dwb
                ],
            );
            mark(3);
            ok &= self.gemm(&ls[5], xh, nu, y);
            mark(1);
            ok &= res_norm(Some((lc.pwb[1], 1.0)), Some(lc.norms[3]), false, None);
            mark(3);
            // The other half feed-forward, then the next layer's first norm (or the final one); a
            // tapped block's output is copied out on the way.
            ok &= ffn(&ls[9..12], lc.ffb[3], lc.ffb[4], &mut mark);
            let next = if li + 1 < nl { c.layers[li + 1].norms[0] } else { c.out_norm };
            let tap = taps.iter().position(|&t| t == li);
            ok &= res_norm(Some((lc.ffb[5], m.ff_scale)), Some(next), li + 1 == nl, tap);
            mark(3);
        }
        if !ok {
            return Err(fail());
        }
        out.resize(n * d, 0.0);
        if !be.dtoh(out, at(B::Out)) {
            return Err(fail());
        }
        tap_out.clear();
        for (ti, &li) in taps.iter().enumerate() {
            let mut t = vec![0f32; n * d];
            if !be.dtoh(&mut t, at(B::Taps) + (ti * n * d * 4) as u64) {
                return Err(fail());
            }
            tap_out.push((li, t));
        }
        mark(4);
        PASSES.fetch_add(1, Relaxed);
        PASS_NS.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        Ok(())
    }
}

impl Session for CudaCohere {
    fn subsamples(&self) -> bool {
        true
    }

    fn encode_features(
        &mut self,
        m: &Encoder,
        sub: &crate::gpu::cohere::Subsampler,
        taps: &[usize],
        out: &mut Vec<f32>,
        tap_out: &mut Vec<(usize, Vec<f32>)>,
    ) -> bool {
        let n = (sub.features.len() / 128).div_ceil(8);
        let start = Instant::now();
        let profile = crate::gpu::profiling();
        if self.subsample(sub, m.d, n).is_none() {
            return false;
        }
        // A following upload waits for the convolution kernels. Attribute
        // that wait to subsampling when timing individual encoder stages.
        if profile && unsafe { self.be.cu.cuCtxSynchronize() } != 0 {
            return false;
        }
        let ns = start.elapsed().as_nanos() as u64;
        if self.run(m, None, n, taps, out, tap_out).is_err() {
            return false;
        }
        PASS_NS.fetch_add(ns, Relaxed);
        if profile {
            STAGE_NS[5].fetch_add(ns, Relaxed);
        }
        true
    }

    fn encode(
        &mut self,
        m: &Encoder,
        x: &[f32],
        n: usize,
        taps: &[usize],
        out: &mut Vec<f32>,
        tap_out: &mut Vec<(usize, Vec<f32>)>,
    ) -> bool {
        match self.run(m, Some(x), n, taps, out, tap_out) {
            Ok(()) => true,
            Err(why) => {
                if !why.is_empty() {
                    note(&why);
                }
                false
            }
        }
    }
}

#[test]
fn gb10_encoder_attention_matches_query_and_key_tails() {
    let Some(be) = crate::cuda::tests::backend() else { return };
    if be.sm != (12, 1) || !be.integrated {
        return;
    }
    let module = be
        .cached_module(include_str!("cuda_cohere.cu"), "cohere-{sm}", "cohere.cu")
        .unwrap();
    let base = be.module_kernel(module, "co_attn_5").unwrap();
    let wide = be.module_kernel(module, "co_attn_5x24").unwrap();
    let d = 320u32;
    for n in [1u32, 23, 24, 25, 31, 32, 33, 301, 400, 431] {
        let len = (n * d) as usize;
        let mut seed = 47u64;
        let data = (0..len * 3)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                (seed >> 40) as f32 * 2.0f32.powi(-24) - 0.5
            })
            .collect::<Vec<_>>();
        let q = be.upload_bytes(data.as_ptr().cast(), data.len() * 4).unwrap();
        let (k, v) = (q + 4 * len as u64, q + 8 * len as u64);
        let init = vec![-2.375f32; len + 32];
        let out = be.upload_bytes(init.as_ptr().cast(), init.len() * 4).unwrap();
        let run = |f, width| {
            let mut got = init.clone();
            assert!(be.htod(out, &init));
            assert!(be.launch(f, (n.div_ceil(width), 2), 128, &mut args![q, k, v, out, n, d]));
            assert!(be.dtoh(&mut got, out));
            got
        };
        assert!(
            run(base, 16)
                .into_iter()
                .zip(run(wide, 24))
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{n} rows"
        );
        for p in [q, out] {
            crate::cuda::mem_free(&be.cu, p);
        }
    }
}
